"""`python -m bench profile --mode decode|mtp|prefill [--steps N] [--context L] [--nsys]`

torch.profiler (CUPTI) over N steps after warmup. The trace is parsed from its chrome-trace export (stable across
torch versions) into: top CUDA kernels (total time, count, avg), kernel launches and CUDA runtime calls per token,
and the CPU/GPU gap (wall time of the profiled window vs union of GPU activity). With --nsys the same workload is
re-run under `nsys profile` (cudaProfilerApi capture range) and `nsys stats` summaries are saved next to it."""
from __future__ import annotations

import gzip
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import env, report
from .measure import PAGE, _rup
from .model import CHUNK_SIZE, NUM_DRAFT_TOKENS, load, load_prompts, prompt_ids, workload_ids

PROFILES = report.RESULTS / "profiles"
STEP = "bench_step"
LAUNCH_APIS = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch",
               "cuGraphLaunch", "cudaLaunchCooperativeKernel")


def _short(name: str, n: int = 110) -> str:
    return name if len(name) <= n else name[:n - 3] + "..."


def analyze(trace: dict, tokens: int, steps: int, top: int) -> dict:
    ev = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X"]
    steps_ev = sorted((e for e in ev if e.get("name") == STEP and e.get("cat") in ("user_annotation", "cpu_op")),
                      key = lambda e: e["ts"])
    if steps_ev:
        w0, w1 = steps_ev[0]["ts"], max(e["ts"] + e["dur"] for e in steps_ev)
    else:
        w0, w1 = min(e["ts"] for e in ev), max(e["ts"] + e["dur"] for e in ev)
    wall_us = w1 - w0
    gpu_cats = ("kernel", "gpu_memcpy", "gpu_memset")
    gpu = sorted(((e["ts"], e["ts"] + e["dur"], e) for e in ev if e.get("cat") in gpu_cats
                  and e["ts"] >= w0 and e["ts"] <= w1), key = lambda x: x[0])
    kernels = [g for g in gpu if g[2]["cat"] == "kernel"]

    # Union of GPU activity, and idle gaps between consecutive activity
    busy, gaps = 0.0, []
    cur_s, cur_e = None, None
    for s, e_, _ in gpu:
        if cur_e is None:
            cur_s, cur_e = s, e_
        elif s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e_
        else:
            cur_e = max(cur_e, e_)
    if cur_e is not None:
        busy += cur_e - cur_s
    lead = (gpu[0][0] - w0) if gpu else 0

    agg = defaultdict(lambda: [0.0, 0])
    for s, e_, e in kernels:
        a = agg[e["name"]]
        a[0] += e_ - s
        a[1] += 1
    ktotal = sum(v[0] for v in agg.values())
    topk = sorted(agg.items(), key = lambda kv: -kv[1][0])[:top]

    rt = defaultdict(lambda: [0, 0.0])
    for e in ev:
        if e.get("cat") == "cuda_runtime" and w0 <= e["ts"] <= w1:
            r = rt[e["name"]]
            r[0] += 1
            r[1] += e["dur"]
    launches = sum(rt[n][0] for n in LAUNCH_APIS if n in rt)
    graph_launches = rt.get("cudaGraphLaunch", [0])[0] + rt.get("cuGraphLaunch", [0])[0]

    gap_hist = {"<5us": 0, "5-20us": 0, "20-100us": 0, ">=100us": 0}
    gap_time = {k: 0.0 for k in gap_hist}
    for g in gaps:
        k = "<5us" if g < 5 else "5-20us" if g < 20 else "20-100us" if g < 100 else ">=100us"
        gap_hist[k] += 1
        gap_time[k] += g
    return {
        "tokens": tokens,
        "steps": steps,
        "wall_ms": wall_us / 1000,
        "wall_ms_per_token": wall_us / 1000 / tokens,
        "tok_s_under_profiler": tokens / (wall_us / 1e6),
        "gpu_busy_ms": busy / 1000,
        "gpu_busy_frac": busy / wall_us if wall_us else None,
        "gpu_idle_ms_per_token": (wall_us - busy) / 1000 / tokens,
        "kernel_time_ms_per_token": ktotal / 1000 / tokens,
        "kernels_per_token": len(kernels) / tokens,
        "kernels_per_step": len(kernels) / steps,
        "distinct_kernels": len(agg),
        "launch_api_calls_per_step": launches / steps,
        "graph_launches_per_step": graph_launches / steps,
        "lead_in_us": lead,
        "gap_count_by_size": gap_hist,
        "gap_ms_by_size_per_step": {k: v / 1000 / steps for k, v in gap_time.items()},
        "cuda_runtime_per_step": {k: {"calls": v[0] / steps, "us": round(v[1] / steps, 1)}
                                  for k, v in sorted(rt.items(), key = lambda kv: -kv[1][1])[:15]},
        "top_kernels": [
            {"name": _short(n), "total_ms": round(v[0] / 1000, 3), "count": v[1], "per_token": round(v[1] / tokens, 2),
             "avg_us": round(v[0] / v[1], 2), "pct": round(100 * v[0] / ktotal, 2)}
            for n, (v) in topk
        ],
    }


# ---------------------------------------------------------------------------------------------------------------
# Workloads: each returns (setup(), step() -> tokens produced, teardown())

def wl_decode(L, context: int, seqlen: int = 1):
    model, cache = L.model, L.cache
    ids_all = workload_ids(L.tokenizer, context + 4096)
    st = {"pos": context, "state": None}

    def setup():
        st["state"] = [cache.get_new_state()]
        # Real prefill of the context so attention reads valid KV
        for a in range(0, context, CHUNK_SIZE):
            b = min(a + CHUNK_SIZE, context)
            model.prefill(ids_all[:, a:b], {"attn_mode": "flash_attn", "cache": cache, "past_len": a,
                                            "batch_shape": (1, _rup(context + 2048)), "recurrent_states": st["state"]})
        st["pos"] = context

    def step():
        p = st["pos"]
        logits = model.forward(ids_all[:, p: p + seqlen], {
            "attn_mode": "flash_attn", "cache": cache, "past_len": p, "batch_shape": (1, _rup(context + 2048)),
            "recurrent_states": st["state"], "recurrent_history": seqlen > 1})
        if seqlen > 1:
            st["state"][0].rewind(0)
        torch.argmax(logits, dim = -1).cpu()
        st["pos"] += seqlen
        return seqlen

    def teardown():
        st["state"][0].free()
    return setup, step, teardown


def wl_prefill(L, context: int):
    model, cache = L.model, L.cache
    ids_all = workload_ids(L.tokenizer, context + 64 * CHUNK_SIZE)
    st = {"pos": context, "state": None}

    def setup():
        st["state"] = [cache.get_test_state(context)]
        st["pos"] = context

    def step():
        p = st["pos"]
        if p + CHUNK_SIZE > cache.max_num_tokens:
            # Wrap to the start: the recurrent state must restart with it (its position must match past_len)
            p = st["pos"] = context
            st["state"][0].free()
            st["state"] = [cache.get_test_state(context)]
        model.prefill(ids_all[:, p: p + CHUNK_SIZE], {
            "attn_mode": "flash_attn", "cache": cache, "past_len": p, "batch_shape": (1, cache.max_num_tokens),
            "recurrent_states": st["state"]})
        torch.cuda.synchronize()
        st["pos"] += CHUNK_SIZE
        return CHUNK_SIZE

    def teardown():
        st["state"][0].free()
    return setup, step, teardown


def wl_mtp(L, context: int):
    from exllamav3 import Generator, Job, GreedySampler
    st = {}

    def setup():
        gen = Generator(model = L.model, cache = L.cache, tokenizer = L.tokenizer, max_chunk_size = CHUNK_SIZE,
                        draft_model = L.draft_model, draft_cache = L.draft_cache, num_draft_tokens = NUM_DRAFT_TOKENS)
        ids = prompt_ids(L.tokenizer, load_prompts()[0])
        if context > ids.shape[-1]:
            ids = torch.cat([workload_ids(L.tokenizer, context)[:, : context - ids.shape[-1]], ids], dim = -1)
        job = Job(input_ids = ids, max_new_tokens = 4096, sampler = GreedySampler())
        gen.enqueue(job)
        # Run through prefill and the first few rounds
        n = 0
        while n < 8:
            for r in gen.iterate():
                if "token_ids" in r:
                    n += 1
        st["gen"] = gen

    def step():
        n = 0
        for r in st["gen"].iterate():
            if "token_ids" in r:
                n += r["token_ids"].numel()
        return n

    def teardown():
        st["gen"].clear_queue()
        del st["gen"]
    return setup, step, teardown


def run_workload(mode, L, context, seqlen = 1):
    if mode == "decode":
        return wl_decode(L, context, seqlen)
    if mode == "prefill":
        return wl_prefill(L, context)
    return wl_mtp(L, context)


@torch.inference_mode()
def main(args) -> int:
    nsys_child = os.environ.get("EXL3OPT_NSYS_CHILD") == "1"
    tag = args.tag or f"{args.mode}_ctx{args.context}" + (f"_s{args.seqlen}" if args.seqlen > 1 else "")
    ts = report.timestamp()
    PROFILES.mkdir(parents = True, exist_ok = True)

    if args.nsys and not nsys_child:
        out = PROFILES / f"{ts}_{tag}"
        argv = [a for a in sys.argv[1:] if a != "--nsys"]
        cmd = ["nsys", "profile", "-t", "cuda,nvtx,osrt", "--capture-range=cudaProfilerApi", "--cuda-graph-trace=node",
               "--capture-range-end=stop", "-f", "true", "-o", str(out), sys.executable, "-m", "bench", *argv]
        print("$ " + shlex.join(cmd))
        e = dict(os.environ, EXL3OPT_NSYS_CHILD = "1")
        rc = subprocess.call(cmd, env = e)
        rep = str(out) + ".nsys-rep"
        subprocess.call(["nsys", "stats", "-q", "--force-export=true", "-r", "cuda_gpu_kern_sum,cuda_api_sum",
                         "-f", "csv", "-o", str(out), rep], stdout = subprocess.DEVNULL)
        print(f"nsys report: {rep} (+ {out}_*.csv)")
        return rc

    cache_size = _rup(max(8192, args.context + 4096 + (64 * CHUNK_SIZE if args.mode == "prefill" else 0)))
    if args.mode == "prefill":
        cache_size = _rup(args.context + 4 * CHUNK_SIZE)
    # S > 1 verify steps need the recurrent history buffers that the MTP draft setup allocates
    L = load(cache_size = cache_size, mtp = args.mode == "mtp" or args.seqlen > 1)
    setup, step, teardown = run_workload(args.mode, L, args.context, args.seqlen)

    setup()
    for _ in range(max(3, args.steps // 4)):   # warmup
        step()
    torch.cuda.synchronize()

    if nsys_child:
        torch.cuda.profiler.start()
        for i in range(args.steps):
            torch.cuda.nvtx.range_push(STEP)
            step()
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        teardown()
        return 0

    # Unprofiled timing of the same steps for reference
    t0 = time.perf_counter()
    toks_plain = sum(step() for _ in range(args.steps))
    torch.cuda.synchronize()
    plain_tok_s = toks_plain / (time.perf_counter() - t0)

    from torch.profiler import ProfilerActivity, profile, record_function
    tokens = 0
    with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.steps):
            with record_function(STEP):
                tokens += step()
        torch.cuda.synchronize()
    teardown()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "trace.json"
        prof.export_chrome_trace(str(tp))
        trace = json.loads(tp.read_text())
        if args.trace:
            gz = PROFILES / f"{ts}_{tag}.trace.json.gz"
            with gzip.open(gz, "wt") as f:
                json.dump(trace, f)
            print(f"trace: {gz.relative_to(report.ROOT)}")

    a = analyze(trace, tokens, args.steps, args.top)
    a["tok_s_unprofiled"] = plain_tok_s
    res = {"kind": "profile", "timestamp": ts, "tag": tag, "mode": args.mode, "context": args.context, "seqlen": args.seqlen,
           "steps": args.steps, "env": env.snapshot(), "gpu": env.gpu_state(), "model": L.info, "analysis": a}
    path = report.write_result(res, subdir = "profiles", tag = tag)

    print(f"\nmode={args.mode} context={args.context} steps={args.steps} tokens={tokens}")
    print(f"unprofiled {plain_tok_s:.2f} tok/s | profiled {a['tok_s_under_profiler']:.2f} tok/s | "
          f"wall {a['wall_ms_per_token']:.3f} ms/token, GPU busy {a['gpu_busy_frac'] * 100:.1f}% "
          f"(idle {a['gpu_idle_ms_per_token']:.3f} ms/token)")
    print(f"kernels/token {a['kernels_per_token']:.1f}, kernels/step {a['kernels_per_step']:.1f}, "
          f"launch API calls/step {a['launch_api_calls_per_step']:.1f} (graph launches {a['graph_launches_per_step']:.1f}), "
          f"distinct kernels {a['distinct_kernels']}")
    print(f"GPU gaps per step (ms): {a['gap_ms_by_size_per_step']}  counts: {a['gap_count_by_size']}")
    rows = [[k["name"][:90], f"{k['total_ms']:.2f}", k["count"], f"{k['per_token']:.1f}", f"{k['avg_us']:.1f}", f"{k['pct']:.1f}"]
            for k in a["top_kernels"]]
    print(report._tab(rows, ["kernel", "total ms", "count", "per tok", "avg us", "% GPU"]))
    rows = [[k, f"{v['calls']:.1f}", f"{v['us']:.1f}"] for k, v in a["cuda_runtime_per_step"].items()]
    print(report._tab(rows, ["CUDA runtime API (per step)", "calls", "us"]))
    print(f"wrote {path.relative_to(report.ROOT)}")
    return 0
