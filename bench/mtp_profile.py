"""MTP speculative round breakdown: `python -m bench.mtp_profile [--contexts 0,32768,131072] [--tag T]`

Measure-only instrumentation for HANDOFF 2a (docs/research/13-mtp-profile.md). Loads the production config (target +
built-in MTP head through model_init, 8-bit K/V, 153,600-token cache, draft length 4, bs1), then per context depth runs
one greedy generation through the stock exllamav3 Generator and measures its speculative rounds (one `iterate()` =
4 sequential MTP draft steps + one 5-token target verify + accept/rollback + MTP draft-cache fixup) in three passes:

  1. timer:  perf_counter around the generator phases only (no CUPTI): unperturbed CPU wall per phase and per round.
  2. prof:   torch.profiler (CUPTI) with record_function ranges around the same phases. Every GPU op is attributed to
             the innermost phase range that enclosed its launch API call (graph kernels carry the graph launch's
             correlation id). Per round: GPU busy per phase, GPU idle gaps (charged to the phase of the op that ends
             the gap, i.e. what the GPU was waiting for), host syncs and launch calls per phase.
  3. attrib: as 2 plus ranges around every module forward (target blocks' attn / GDN / MLP, norm, lm_head; MTP
             layer modules) for kernel time per module type; its CPU timing is perturbed, its kernel times are not.

Nothing in exllamav3 is modified: the wrappers are instance / class attribute patches, removed after each pass.
Writes results/profiles/<ts>_<tag>.json (+ optional chrome traces with --trace).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

PHASES = ("round", "draft", "gen", "ckpt", "d.fwd", "d.head", "v.fwd", "v.sample", "v.rewind", "d.fixup")
SYNC_APIS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy",
             "cudaMemcpyAsync", "cuMemcpyDtoHAsync_v2", "cuStreamSynchronize")
LAUNCH_APIS = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch",
               "cuGraphLaunch", "cudaLaunchCooperativeKernel", "cudaMemcpyAsync", "cudaMemsetAsync")

KCATS = [
    ("gemm_m>1", r"exl3_gemm_kernel|exl3_mgemm_kernel|hgemm"),
    ("gemv_m1", r"exl3_gemv|gemv_int8|_sq_kernel"),
    ("attn", r"qattn|flash|attn_|quant_cache|rope_kernel|deinterleave_qg|mul_sigmoid|dequant_cache"),
    ("gdn_rec", r"recurrent_gated_delta_rule|chunk_gated_delta"),
    ("gdn_misc", r"conv1d|gdn_ba_gemv|gated_delta_net_fused|gated_rms_norm"),
    ("rewind", r"rewind"),
    ("norm_elem", r"rms_norm|act_mul|elementwise|add_kernel|CUDAFunctor_add|layer_norm|silu"),
    ("argmax_sample", r"reduce_kernel|argmax|ArgMax|softmax|topk|sort"),
    ("copy", r"copy|Memcpy|memcpy|Memset|memset|cat_|CatArray|fill"),
]


def kcat(name: str) -> str:
    for c, rx in KCATS:
        if re.search(rx, name):
            return c
    return "other"


# ---------------------------------------------------------------------------------------------------------------
# Instrumentation

class Rec:
    """Wraps callables with either perf_counter timers or torch.profiler record_function ranges."""

    def __init__(self, mode: str):
        self.mode = mode
        self.undo = []
        self.times = defaultdict(list)   # timer mode: name -> [seconds]
        self.round_marks = []            # timer mode: per round {phase: seconds}
        self.cur = None
        self.dstep = 0

    def wrap(self, obj, attr, name):
        from torch.profiler import record_function
        orig = getattr(obj, attr)
        had = attr in vars(obj)
        raw = vars(obj).get(attr) if had else None
        rec = self

        def w(*a, **k):
            nm = name() if callable(name) else name
            if rec.mode == "timer":
                t0 = time.perf_counter()
                r = orig(*a, **k)
                dt = time.perf_counter() - t0
                rec.times[nm].append(dt)
                if rec.cur is not None:
                    rec.cur[nm] = rec.cur.get(nm, 0.0) + dt
                return r
            with record_function(nm):
                return orig(*a, **k)
        setattr(obj, attr, w)
        self.undo.append((obj, attr, had, raw))

    def restore(self):
        for obj, attr, had, raw in reversed(self.undo):
            if had:
                setattr(obj, attr, raw)
            else:
                delattr(obj, attr)
        self.undo = []


def instrument(gen, S, mode: str, modules: bool) -> Rec:
    from exllamav3.generator.job import Job
    from exllamav3.modules.gated_delta_net import GDNState, GatedDeltaNet

    rec = Rec(mode)

    def dname(prefix):
        def f():
            n = f"{prefix}{rec.dstep}"
            if prefix == "d.head":
                rec.dstep += 1
            return n
        return f

    orig_iter = gen.iterate

    def round_start():
        rec.dstep = 0
        return "round"
    rec.wrap(gen, "iterate", round_start)
    rec.wrap(gen, "iterate_gen", "gen")
    rec.wrap(gen, "recurrent_checkpoint", "ckpt")
    rec.wrap(S.model, "forward", "v.fwd")
    if S.draft_model is not None:
        rec.wrap(gen, "iterate_draftmodel_mtp_gen", "draft")
        rec.wrap(S.draft_model, "forward", dname("d.fwd"))
        rec.wrap(S.model, "lm_head_argmax", dname("d.head"))
        rec.wrap(S.draft_model, "prefill", "d.fixup")
    # Class-level (bound through the class): rewinds and per-position sampling
    rec.wrap(GDNState, "rewind", "v.rewind")
    rec.wrap(Job, "receive_logits", "v.sample")
    rec.wrap(Job, "receive_sample", "v.sample")

    if modules:
        for pre, model in (("m.", S.model), ("dm.", S.draft_model)):
            if model is None:
                continue
            for m in model.modules:
                if getattr(m, "attn", None) is not None or getattr(m, "mlp", None) is not None:
                    rec.wrap(m, "forward", pre + "block")
                    if getattr(m, "attn", None) is not None:
                        kind = "gdn" if isinstance(m.attn, GatedDeltaNet) else "attn"
                        rec.wrap(m.attn, "forward", pre + kind)
                    if getattr(m, "mlp", None) is not None:
                        rec.wrap(m.mlp, "forward", pre + "mlp")
                else:
                    nm = m.key.split(".")[-1] if m.key else type(m).__name__
                    rec.wrap(m, "forward", pre + nm)
    _ = orig_iter
    return rec


# ---------------------------------------------------------------------------------------------------------------
# Trace analysis

def analyze(trace: dict, nrounds: int) -> dict:
    ev = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X"]
    ranges = sorted(((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev
                     if e.get("cat") in ("user_annotation",) and not e["name"].startswith("ProfilerStep")),
                    key = lambda r: (r[0], -r[1]))
    rt = sorted((e for e in ev if e.get("cat") == "cuda_runtime"), key = lambda e: e["ts"])
    gpu = sorted((e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key = lambda e: e["ts"])

    # Sweep: enclosing range stack at each runtime call
    def labels(stack):
        phase, mod, rnd = "outside", None, None
        for s, e, n, idx in stack:
            if n == "round":
                rnd = idx
            if n.split("[")[0] in PHASES or re.match(r"d\.(fwd|head)\d+$", n):
                phase = n
            elif n.startswith(("m.", "dm.")):
                mod = n
        return phase, mod, rnd

    round_idx = {}
    k = 0
    for r in ranges:
        if r[2] == "round":
            round_idx[(r[0], r[1])] = k
            k += 1
    corr = {}
    rt_info = []
    stack, ri = [], 0
    for e in rt:
        t = e["ts"]
        while ri < len(ranges) and ranges[ri][0] <= t:
            s_, e_, n_ = ranges[ri]
            stack.append((s_, e_, n_, round_idx.get((s_, e_))))
            ri += 1
        stack = [x for x in stack if x[1] >= t]
        stack.sort(key = lambda x: (x[0], -x[1]))
        ph, mod, rnd = labels(stack)
        c = e.get("args", {}).get("correlation")
        if c is not None:
            corr[c] = (ph, mod, rnd)
        rt_info.append((e["name"], e["dur"], ph, rnd))

    # Round windows on the CPU
    rounds_cpu = [r for r in ranges if r[2] == "round"]
    # Rounds that actually ran a draft (skip warm-up rounds without one)
    out = {"rounds_profiled": len(rounds_cpu)}
    if not rounds_cpu:
        return out
    # GPU ops per round, labeled
    ops = []
    for g in gpu:
        c = g.get("args", {}).get("correlation")
        ph, mod, rnd = corr.get(c, ("unattributed", None, None))
        ops.append((g["ts"], g["ts"] + g["dur"], g["name"], ph, mod, rnd, g["cat"]))
    ops = [o for o in ops if o[5] is not None]
    if not ops:
        return out
    # Drop first and last round (edge effects); GPU round period = first op of round r .. first op of round r+1
    first_op = {}
    for o in ops:
        first_op.setdefault(o[5], o[0])
    rids = sorted(first_op)[1:-1]
    use = set(rids)
    n = len(rids)
    busy_ph = defaultdict(float)
    idle_ph = defaultdict(float)
    kt_ph = defaultdict(float)
    kcount_ph = defaultdict(int)
    kcat_ph = defaultdict(lambda: defaultdict(float))
    kname_ph = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    mod_ph = defaultdict(lambda: defaultdict(float))
    modcat = defaultdict(lambda: defaultdict(float))
    gaps_hist = defaultdict(lambda: defaultdict(float))
    period = 0.0
    prev_end = None
    for rid in rids:
        start = first_op[rid]
        nxt = first_op.get(rid + 1)
        if nxt is None:
            continue
        period += nxt - start
    cur_end = None
    for o in ops:
        s, e, name, ph, mod, rnd, cat = o
        if rnd not in use:
            cur_end = max(cur_end or e, e)
            continue
        if cur_end is not None and s > cur_end:
            gap = s - cur_end
            idle_ph[ph] += gap
            b = "<5us" if gap < 5 else "5-20us" if gap < 20 else "20-100us" if gap < 100 else ">=100us"
            gaps_hist[ph][b] += gap
            busy_ph[ph] += e - s
        else:
            busy_ph[ph] += max(0.0, e - max(s, cur_end if cur_end is not None else s))
        cur_end = e if cur_end is None else max(cur_end, e)
        kt_ph[ph] += e - s
        kcount_ph[ph] += 1
        c = kcat(name) if cat == "kernel" else ("copy" if cat == "gpu_memcpy" else "copy")
        kcat_ph[ph][c] += e - s
        kn = kname_ph[ph][name[:120]]
        kn[0] += e - s
        kn[1] += 1
        if mod:
            mod_ph[ph][mod] += e - s
            modcat[(ph, mod)][c] += e - s
    # Host side per phase
    api = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    for name, dur, ph, rnd in rt_info:
        if rnd not in use:
            continue
        a = api[ph][name]
        a[0] += 1
        a[1] += dur
    cpu_round = [r[1] - r[0] for r in rounds_cpu]
    # CPU range durations per phase (rounds in use)
    cpu_ph = defaultdict(float)
    rr = {i: r for i, r in enumerate(rounds_cpu)}
    for s_, e_, n_ in ranges:
        if n_ == "round":
            continue
        for rid in rids:
            r = rr.get(rid)
            if r and r[0] <= s_ <= r[1]:
                cpu_ph[n_] += e_ - s_
                break

    def per(x):
        return round(x / n / 1000, 4)  # us total -> ms per round

    phases = sorted(set(list(busy_ph) + list(idle_ph)), key = lambda p: (PHASES.index(p.rstrip("0123456789"))
                                                                         if p.rstrip("0123456789") in PHASES else 99, p))
    out.update({
        "rounds_used": n,
        "gpu_period_ms": round(period / n / 1000, 4),
        "cpu_round_ms_median": round(statistics.median(cpu_round) / 1000, 4),
        "busy_ms": round(sum(busy_ph.values()) / n / 1000, 4),
        "idle_ms": round(sum(idle_ph.values()) / n / 1000, 4),
        "phases": {p: {
            "gpu_busy_ms": per(busy_ph[p]),
            "gpu_idle_before_ms": per(idle_ph[p]),
            "kernel_ms": per(kt_ph[p]),
            "gpu_ops": round(kcount_ph[p] / n, 1),
            "cpu_range_ms": per(cpu_ph.get(p, 0.0)),
            "idle_gaps_ms": {b: per(v) for b, v in gaps_hist[p].items()},
            "kcat_ms": {c: per(v) for c, v in sorted(kcat_ph[p].items(), key = lambda kv: -kv[1])},
            "launch_calls": round(sum(api[p][a][0] for a in LAUNCH_APIS if a in api[p]) / n, 1),
            "graph_launches": round(sum(api[p][a][0] for a in ("cudaGraphLaunch", "cuGraphLaunch") if a in api[p]) / n, 1),
            "sync_calls": {a: {"calls": round(api[p][a][0] / n, 2), "ms": per(api[p][a][1])}
                           for a in SYNC_APIS if a in api[p]},
            "api_ms_total": per(sum(v[1] for v in api[p].values())),
            "top_kernels": [{"name": k_, "ms": per(v[0]), "count": round(v[1] / n, 2), "avg_us": round(v[0] / v[1], 2)}
                            for k_, v in sorted(kname_ph[p].items(), key = lambda kv: -kv[1][0])[:12]],
            "modules_ms": {m: per(v) for m, v in sorted(mod_ph[p].items(), key = lambda kv: -kv[1])},
            "module_kcat_ms": {m: {c: per(v) for c, v in sorted(modcat[(p, m)].items(), key = lambda kv: -kv[1])}
                               for m in mod_ph[p]},
        } for p in phases},
    })
    return out


# ---------------------------------------------------------------------------------------------------------------

def module_bytes(model) -> dict:
    """GPU-resident bytes per module class (weights only; caches are not module tensors)."""
    from exllamav3.modules.gated_delta_net import GatedDeltaNet
    out = defaultdict(int)

    def tb(m):
        n, seen = 0, set()
        for sm in m:   # Module.__iter__ walks the submodule tree
            for t in sm.get_tensors().values():
                if t is not None and t.is_cuda and t.data_ptr() not in seen:
                    seen.add(t.data_ptr())
                    n += t.numel() * t.element_size()
        return n
    for m in model.modules:
        if getattr(m, "attn", None) is not None or getattr(m, "mlp", None) is not None:
            if getattr(m, "attn", None) is not None:
                out["gdn" if isinstance(m.attn, GatedDeltaNet) else "attn"] += tb(m.attn)
            if getattr(m, "mlp", None) is not None:
                out["mlp"] += tb(m.mlp)
            for nm in ("attn_norm", "mlp_norm"):
                sm = getattr(m, nm, None)
                if sm is not None:
                    out["norms"] += tb(sm)
        else:
            out[(m.key.split(".")[-1] if m.key else type(m).__name__)] += tb(m)
    return dict(out)


def run_context(S, ctx: int, args, prompts) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile
    from exllamav3 import Generator, GreedySampler, Job
    from .model import CHUNK_SIZE
    from .spec import context_prompt
    from . import report

    ids = context_prompt(S.tokenizer, ctx, prompts, args.prompt_index)
    if not isinstance(ids, torch.Tensor):
        ids = S.tokenizer.encode(ids, add_bos = False, encode_special_tokens = True)
    total_rounds = args.warmup + args.timer_rounds + args.prof_rounds + args.attrib_rounds + 8
    kw = {}
    if S.draft_model is not None:
        kw = {"draft_model": S.draft_model, "draft_cache": S.draft_cache, "num_draft_tokens": 4,
              "record_draft_stats": True}
    gen = Generator(model = S.model, cache = S.cache, tokenizer = S.tokenizer, max_chunk_size = CHUNK_SIZE, **kw)
    job = Job(input_ids = ids, max_new_tokens = total_rounds * 6 + 64, sampler = GreedySampler())
    t0 = time.perf_counter()
    gen.enqueue(job)
    toks = 0
    # Prefill + first tokens
    while toks < 4:
        for r in gen.iterate():
            if "token_ids" in r:
                toks += r["token_ids"].numel()
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    def rounds(nr):
        got = 0
        for _ in range(nr):
            for r in gen.iterate():
                if "token_ids" in r:
                    got += r["token_ids"].numel()
        return got

    rounds(args.warmup)
    torch.cuda.synchronize()

    # Pass 1: timers
    rec = instrument(gen, S, "timer", modules = False)
    stats0 = len(job.draft_stats)
    per_round = []
    tok_total = 0
    t_start = time.perf_counter()
    for _ in range(args.timer_rounds):
        rec.cur = {}
        rec.dstep = 0
        t1 = time.perf_counter()
        for r in gen.iterate():
            if "token_ids" in r:
                tok_total += r["token_ids"].numel()
        rec.cur["wall"] = time.perf_counter() - t1
        per_round.append(rec.cur)
    torch.cuda.synchronize()
    t_timer = time.perf_counter() - t_start
    rec.restore()
    st = job.draft_stats[stats0:]
    tau = sum(a + 1 for _, _, a in st) / len(st) if st else 1.0
    keys = sorted(set(k for d in per_round for k in d))
    timer = {
        "rounds": len(per_round),
        "tokens": tok_total,
        "tau": tau,
        "accepted_hist": [sum(1 for _, _, a in st if a == k) for k in range(5)],
        "tok_s": tok_total / t_timer,
        "round_ms_mean": t_timer / len(per_round) * 1000,
        "phase_ms_mean": {k: round(sum(d.get(k, 0.0) for d in per_round) / len(per_round) * 1000, 4) for k in keys},
        "phase_ms_median": {k: round(statistics.median(d.get(k, 0.0) for d in per_round) * 1000, 4) for k in keys},
    }
    print(f"[ctx {ctx}] timer: {timer['round_ms_mean']:.3f} ms/round, tau {tau:.3f}, {timer['tok_s']:.1f} tok/s; "
          f"phases {timer['phase_ms_mean']}")

    res = {"context": ctx, "prompt_tokens": ids.shape[-1], "prefill_s": t_prefill, "timer": timer}

    # Passes 2 and 3: profiler
    for tag, nr, mods in (("prof", args.prof_rounds, False), ("attrib", args.attrib_rounds, True)):
        rec = instrument(gen, S, "prof", modules = mods)
        stats0 = len(job.draft_stats)
        with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            rounds(nr)
            torch.cuda.synchronize()
        rec.restore()
        st = job.draft_stats[stats0:]
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "trace.json"
            prof.export_chrome_trace(str(tp))
            trace = json.loads(tp.read_text())
        if args.trace:
            gz = report.RESULTS / "profiles" / f"{args.ts}_{args.tag}_ctx{ctx}_{tag}.trace.json.gz"
            with gzip.open(gz, "wt") as f:
                json.dump(trace, f)
        a = analyze(trace, nr)
        a["tau"] = sum(x + 1 for _, _, x in st) / len(st) if st else None
        a["accepted_hist"] = [sum(1 for _, _, x in st if x == k) for k in range(5)]
        res[tag] = a
        print(f"[ctx {ctx}] {tag}: period {a.get('gpu_period_ms')} ms, busy {a.get('busy_ms')} idle {a.get('idle_ms')}")
        for p, v in a.get("phases", {}).items():
            print(f"   {p:10s} busy {v['gpu_busy_ms']:.3f} idle {v['gpu_idle_before_ms']:.3f} cpu {v['cpu_range_ms']:.3f} "
                  f"ops {v['gpu_ops']} launches {v['launch_calls']} graphs {v['graph_launches']} kcat {v['kcat_ms']}")
            if mods and v["modules_ms"]:
                print(f"      modules {v['modules_ms']}")

    gen.clear_queue()
    del gen, job
    torch.cuda.synchronize()
    return res


def main(argv = None) -> int:
    p = argparse.ArgumentParser(prog = "python -m bench.mtp_profile")
    p.add_argument("--contexts", default = "0,32768,131072")
    p.add_argument("--cache-size", type = int, default = 153600)
    p.add_argument("--warmup", type = int, default = 24)
    p.add_argument("--timer-rounds", type = int, default = 80)
    p.add_argument("--prof-rounds", type = int, default = 30)
    p.add_argument("--attrib-rounds", type = int, default = 16)
    p.add_argument("--prompt-index", type = int, default = 0)
    p.add_argument("--trace", action = "store_true")
    p.add_argument("--draft", choices = ["mtp", "none"], default = "mtp", help = "none: plain bs1 decode rounds (M=1)")
    p.add_argument("--tag", default = "mtp4-round")
    args = p.parse_args(argv)

    import torch
    from . import env, report
    from .spec import PROMPTS, load_spec
    args.ts = report.timestamp()
    prompts = json.loads(PROMPTS.read_text())["prompts"]
    res = {"kind": "mtp_profile", "timestamp": args.ts, "tag": args.tag, "argv": sys.argv[1:], "env": env.snapshot(),
           "gpu_before": env.gpu_state()}
    if res["gpu_before"].get("compute_apps"):
        print(f" !! other GPU processes present: {res['gpu_before']['compute_apps']}")
    S, acct = load_spec(args.draft, args.cache_size, 4 if args.draft == "mtp" else 0)
    res["vram"] = acct
    res["bytes"] = {"target": module_bytes(S.model),
                    "draft": module_bytes(S.draft_model) if S.draft_model is not None else {}}
    print("module bytes:", json.dumps(res["bytes"]))
    res["contexts"] = []
    with torch.inference_mode():
        for ctx in [int(c) for c in args.contexts.split(",")]:
            res["contexts"].append(run_context(S, ctx, args, prompts))
    res["gpu_after"] = env.gpu_state()
    path = report.write_result(res, subdir = "profiles", tag = args.tag)
    print(f"wrote {path.relative_to(report.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
