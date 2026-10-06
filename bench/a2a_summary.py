"""Summary of the 21-apples-to-apples-4bpw batch (bench/a2a_batch.sh): ours / upstream / ninfer on the same workloads.
`python bench/a2a_summary.py results/a2a [--ours-full F] [--up-full F] [--ours-mtp3 F] [--up-mtp3 F] [--json OUT]`
(stdlib only, runs locally on pulled results). ninfer metrics use our names and definitions:
- prefill_tok_s@N: per process the median of its reps (n_prompt / prefill_seconds), then the median over the rounds;
  the paired per-round ratios are reported as well (rounds alternate the three stacks in rotating order);
- decode_bs1_tok_s@0 / @32768 / @131072: tg128 / pp32768+tg128 / pp131072+tg128 decode rate (G tokens / decode time);
- spec_e2e_tok_s[cfg]: 12 prompts x 512 output tokens (-pg P,511 = 512 outputs incl. the prefill's first token) / summed
  total time (prefill + decode) per rep, median over reps; tau = (accepted + rounds) / rounds over all prompts (rep 0);
- spec_ctx_decode_tok_s@32768[cfg]: 4 prompts (32k workload excerpt + instruction) x 384 outputs, pooled decode rate.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict

PROMPTS = ["code", "prose", "reasoning", "code_lru", "code_refactor", "math_proof", "summarize", "explain_tcp",
           "travel_plan", "json_data", "translate", "logic_puzzle"]
LENGTHS = [2048, 8192, 32768, 131072]


def med(v):
    return statistics.median(v) if v else None


def load(p):
    return json.load(open(p))


def ninfer_prefill(path):
    d = load(path)
    out = {}
    for t in d["tests"]:
        if t["kind"] == "pp":
            out[t["n_prompt"]] = med([t["n_prompt"] / r["timings"]["prefill_seconds"] for r in t["reps"]])
    return out


def prefill(dirp):
    """rounds: list of {stack: {len: tok/s}} from prefill_ab.jsonl"""
    rounds = defaultdict(dict)
    temps = defaultdict(dict)
    cur = None
    for line in open(os.path.join(dirp, "prefill_ab.jsonl")):
        if line.startswith("# round"):
            parts = line.split()
            cur = int(parts[2])
            stack = parts[3].strip("[]")
            temps[cur][stack] = line.rsplit("gpu:", 1)[1].strip()
        elif line.startswith("PREFILL "):
            d = json.loads(line[8:])
            stack = "ours" if d["tag"] == "ours" else "upstream"
            rounds[cur][stack] = {int(k.split("@")[1]): v["median"] for k, v in d["result"].items()}
            rounds[cur][stack + "_peak_alloc_gb"] = d["mem"]["peak_alloc_gb"]
        elif line.startswith("NINFER "):
            _, r, rel = line.split()
            p = os.path.join(dirp, rel)
            if os.path.exists(p):
                rounds[int(r)]["ninfer"] = ninfer_prefill(p)
    res = {"rounds": {r: rounds[r] for r in sorted(rounds)}, "start_temp_c": temps, "median": {}, "paired": {}}
    for s in ("ours", "upstream", "ninfer"):
        res["median"][s] = {L: med([rounds[r][s][L] for r in rounds if s in rounds[r] and L in rounds[r][s]])
                            for L in LENGTHS}
    for a, b in (("ours", "upstream"), ("ninfer", "ours")):
        res["paired"][f"{a}/{b}"] = {}
        for L in LENGTHS:
            q = [rounds[r][a][L] / rounds[r][b][L] for r in rounds if a in rounds[r] and b in rounds[r]]
            res["paired"][f"{a}/{b}"][L] = {"median": med(q), "min": min(q), "max": max(q)} if q else None
    return res


def ninfer_block(dirp, b):
    out = {}
    p = os.path.join(dirp, "ninfer", f"dec_{b}.json")
    if os.path.exists(p):
        for t in load(p)["tests"]:
            depth = t["n_prompt"]
            out[f"decode_bs1_tok_s@{depth}"] = med([r["decode_output_tokens"] / r["timings"]["decode_seconds"]
                                                    for r in t["reps"]])
    cfgs = sorted({os.path.basename(f).split("_")[2] for f in glob.glob(os.path.join(dirp, "ninfer", f"e2e_{b}_*.json"))})
    for cfg in cfgs:
        files = [os.path.join(dirp, "ninfer", f"e2e_{b}_{cfg}_{n}.json") for n in PROMPTS]
        if not all(os.path.exists(f) for f in files):
            out[f"spec_e2e_tok_s[{cfg}]"] = None
            continue
        tests = [load(f)["tests"][0] for f in files]
        nreps = min(len(t["reps"]) for t in tests)
        e2e = []
        for i in range(nreps):
            toks = sum(t["reps"][i]["generated_output_tokens"] for t in tests)
            secs = sum(t["reps"][i]["timings"]["total_seconds"] for t in tests)
            e2e.append(toks / secs)
        out[f"spec_e2e_tok_s[{cfg}]"] = med(e2e)
        out[f"spec_e2e_reps[{cfg}]"] = [round(x, 2) for x in e2e]
        out[f"output_tokens_per_prompt[{cfg}]"] = sorted({t["reps"][0]["generated_output_tokens"] for t in tests})
        if cfg != "plain":
            sp = [t["reps"][0]["speculative"] for t in tests]
            rounds = sum(s["rounds"] for s in sp)
            acc = sum(s["accepted_tokens"] for s in sp)
            drafted = sum(s["drafted_tokens"] for s in sp)
            out[f"spec_tau[{cfg}]"] = (acc + rounds) / rounds
            out[f"spec_acceptance[{cfg}]"] = acc / drafted
            out[f"spec_tau_per_prompt[{cfg}]"] = [round((s["accepted_tokens"] + s["rounds"]) / s["rounds"], 3) for s in sp]
        if cfg == "mtp4":
            mem = load(files[0])["memory"]
            out["memory_mtp4_ctx153600"] = {k: mem[k]["capacity_bytes"] for k in ("weights", "sequence", "workspace")}
            out["memory_mtp4_ctx153600"]["kv_payload_bytes"] = mem.get("kv_payload_bytes")
    ccfgs = sorted({os.path.basename(f).split("_")[2] for f in glob.glob(os.path.join(dirp, "ninfer", f"ctx_{b}_*.json"))})
    for cfg in ccfgs:
        files = sorted(glob.glob(os.path.join(dirp, "ninfer", f"ctx_{b}_{cfg}_*.json")))
        tests = [load(f)["tests"][0] for f in files]
        toks = sum(t["reps"][0]["decode_output_tokens"] for t in tests)
        secs = sum(t["reps"][0]["timings"]["decode_seconds"] for t in tests)
        out[f"spec_ctx_decode_tok_s@32768[{cfg}]"] = toks / secs
        sp = [t["reps"][0]["speculative"] for t in tests]
        out[f"spec_ctx_tau@32768[{cfg}]"] = (sum(s["accepted_tokens"] for s in sp) + sum(s["rounds"] for s in sp)) / \
            sum(s["rounds"] for s in sp)
        out[f"spec_ctx_n@32768[{cfg}]"] = len(tests)
    return out


def ours_metrics(full, mtp3=None):
    out = {}
    if full:
        m = load(full)["metrics"]
        for k, v in m.items():
            out[k] = v["median"]
        out["_model"] = load(full)["model"]
        out["_vram"] = load(full).get("details", {}).get("spec", {}).get("vram")
    if mtp3:
        d = load(mtp3)
        for k, v in d["metrics"].items():
            out[k] = v["median"] if isinstance(v, dict) and "median" in v else v
        out["_vram_prod"] = d.get("vram")
        out["_ctx_mtp3"] = d.get("context")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ours-full")
    ap.add_argument("--up-full")
    ap.add_argument("--ours-mtp3")
    ap.add_argument("--up-mtp3")
    ap.add_argument("--json")
    a = ap.parse_args()
    S = {"prefill": prefill(a.dir), "ninfer": {b: ninfer_block(a.dir, b) for b in ("b1", "b2")},
         "ours": ours_metrics(a.ours_full, a.ours_mtp3), "upstream": ours_metrics(a.up_full, a.up_mtp3)}
    pf = S["prefill"]
    print(f"prefill ({len(pf['rounds'])} rounds), median tok/s; paired ratio median [min, max]")
    for L in LENGTHS:
        po, pn = pf["paired"]["ours/upstream"][L], pf["paired"]["ninfer/ours"][L]
        f = lambda x: f"{x['median']:.3f} [{x['min']:.3f}, {x['max']:.3f}]" if x else "-"
        print(f"  {L:>6}: up {pf['median']['upstream'][L] or 0:8.0f}  ours {pf['median']['ours'][L] or 0:8.0f}  "
              f"ninfer {pf['median']['ninfer'][L] or 0:8.0f}   ours/up {f(po)}   ninfer/ours {f(pn)}")
    keys = ["decode_bs1_tok_s@0", "decode_bs1_tok_s@32768", "decode_bs1_tok_s@131072",
            "spec_e2e_tok_s[plain]", "spec_e2e_tok_s[4]", "spec_e2e_tok_s[mtp4]", "spec_tau[4]", "spec_tau[mtp4]",
            "spec_e2e_tok_s[5]", "spec_e2e_tok_s[3]", "spec_e2e_tok_s[mtp3]", "spec_tau[3]", "spec_tau[mtp3]",
            "spec_e2e_tok_s[mtp3lm]", "spec_tau[mtp3lm]",
            "spec_ctx_decode_tok_s@32768[4]", "spec_ctx_decode_tok_s@32768[mtp4]", "spec_ctx_tau@32768[4]",
            "spec_ctx_tau@32768[mtp4]", "spec_ctx_decode_tok_s@32768[3]", "spec_ctx_decode_tok_s@32768[mtp3]",
            "spec_ctx_tau@32768[3]", "spec_ctx_tau@32768[mtp3]", "spec_ctx_decode_tok_s@32768[mtp3lm]",
            "fwd_s5_per_s@32768", "vram_draft_side_gib[4]"]
    print(f"{'metric':42s} {'upstream':>10s} {'ours':>10s} {'ninfer b1':>10s} {'ninfer b2':>10s}")
    for k in keys:
        vals = [S["upstream"].get(k), S["ours"].get(k), S["ninfer"]["b1"].get(k), S["ninfer"]["b2"].get(k)]
        if any(v is not None for v in vals):
            print(f"{k:42s} " + " ".join(f"{v:10.3f}" if isinstance(v, (int, float)) else f"{'-':>10s}" for v in vals))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(S, fh, indent = 1, default = str)
        print("wrote", a.json)


if __name__ == "__main__":
    main()
