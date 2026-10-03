"""INT8 prefill path, real kernels: end-to-end KL / top-1 / PPL vs the FP16 path (same windows and metrics as
bench/int8_study.py's emulation), per policy, plus a per-layer kernel-vs-emulation check.

`python -m bench.int8_eval [--policies all] [--layer-check 12] [--offs 0,40000,80000,120000]`
  --policies  ';'-separated list of NAME=REGEX|REGEX... (FP16 keep-lists; NAME alone or "all" = everything INT8),
              or @file.json with {"NAME": [regex, ...], ...}
The FP16 reference and each policy run in one process (exl3_int8.set_enabled / set_fp16_patterns), 2048-token
windows (one chunk, so every projection is on the >= 1024-row path), 8-bit KV cache as in production."""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

torch.backends.cuda.matmul.allow_tf32 = False

from bench.model import load, workload_ids
from bench import report
from exllamav3.modules.quant import exl3_int8
from exllamav3.modules.quant import exl3 as exl3mod

WIN = 2048


def parse_policies(spec: str) -> dict:
    if spec.startswith("@"):
        return json.load(open(spec[1:]))
    out = {}
    for item in spec.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            n, pats = item.split("=", 1)
            if pats.startswith("@"):     # NAME=@file.json (exl3_int8 policy file); bare "@" = POLICY_PREFIX + "_NAME.json"
                f = pats[1:] or f"{os.environ.get('POLICY_PREFIX', '')}_{n}.json"
                out[n] = json.load(open(f))["fp16"]
            else:
                out[n] = [p for p in pats.split("|") if p]
        else:
            out["all-int8" if item == "all" else item] = []
    return out


@torch.inference_mode()
def layer_check(L, n_layers: int):
    """Kernel INT8 output vs the exact emulation (h:i8b128:i8b128) on real activations of the first n linears"""
    from bench.int8_study import emulate
    orig = exl3mod.LinearEXL3.reconstruct_hgemm
    res = []

    def hooked(self, x, out_dtype):
        if len(res) < n_layers and self.out_features <= 32768:
            rows = x.numel() // x.shape[-1]
            x2 = x.view(rows, self.in_features)
            exl3_int8.set_enabled(True)
            yk = orig(self, x, None).view(rows, -1).float()
            exl3_int8.set_enabled(False)
            yf = orig(self, x, None).view(rows, -1).float()
            ye = emulate(self, x2, "h:i8b128:i8b128")
            sig = yf.pow(2).mean().item()
            res.append({"key": self.key,
                        "kernel_vs_emu_rel": ((yk - ye).pow(2).mean().item() / max(ye.pow(2).mean().item(), 1e-30)) ** 0.5,
                        "sqnr_kernel_db": 10 * math.log10(sig / max((yk - yf).pow(2).mean().item(), 1e-30)),
                        "sqnr_emu_db": 10 * math.log10(sig / max((ye - yf).pow(2).mean().item(), 1e-30))})
        return orig(self, x, out_dtype)

    exl3mod.LinearEXL3.reconstruct_hgemm = hooked
    try:
        ids = workload_ids(L.tokenizer, WIN + 1)
        state = [L.cache.get_new_state()]
        exl3_int8.set_enabled(False)
        L.model.forward(ids[:, :WIN], {"attn_mode": "flash_attn", "cache": L.cache, "past_len": 0,
                                       "batch_shape": (1, 8192), "recurrent_states": state})
        state[0].free()
    finally:
        exl3mod.LinearEXL3.reconstruct_hgemm = orig
        exl3_int8.set_enabled(None)
    for r in res:
        print(f"  {r['key'][-40:]:40s} kernel vs emulation rel RMS {r['kernel_vs_emu_rel']:.2e}   SQNR vs FP16: "
              f"kernel {r['sqnr_kernel_db']:.1f} dB, emulation {r['sqnr_emu_db']:.1f} dB")
    return res


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default = "all")
    ap.add_argument("--offs", default = "0,40000,80000,120000")
    ap.add_argument("--layer-check", type = int, default = 0)
    ap.add_argument("--tag", default = "")
    args = ap.parse_args()
    offs = [int(o) for o in args.offs.split(",")]
    pols = parse_policies(args.policies)
    L = load(cache_size = 8192, mtp = False, warmup = False)
    vocab = L.config.vocab_size
    out = {"policies": pols, "offsets": offs, "window": WIN, "env": {k: v for k, v in os.environ.items() if k.startswith("EXL3")}}
    if args.layer_check:
        out["layer_check"] = layer_check(L, args.layer_check)
    ids_all = workload_ids(L.tokenizer, max(offs) + WIN + 1)

    def run(ids):
        state = [L.cache.get_new_state()]
        lg = L.model.forward(ids[:, :WIN], {"attn_mode": "flash_attn", "cache": L.cache, "past_len": 0,
                                            "batch_shape": (1, 8192), "recurrent_states": state})[0, :, :vocab]
        state[0].free()
        return lg.float().log_softmax(-1)

    acc = {n: {"kl": [], "top1": [], "nll": [], "nll_ref": []} for n in pols}
    t0 = time.time()
    for off in offs:
        ids = ids_all[:, off: off + WIN + 1]
        tg = ids[0, 1: WIN + 1].cuda()
        exl3_int8.set_enabled(False)
        ref = run(ids)
        pref = ref.exp()
        nll_ref = -ref.gather(1, tg.view(-1, 1)).mean().item()
        for n, pats in pols.items():
            exl3_int8.set_enabled(True)
            exl3_int8.set_fp16_patterns(pats)
            lp = run(ids)
            kl = (pref * (ref - lp)).sum(-1)
            a = acc[n]
            a["kl"].append(kl.cpu()); a["top1"].append((lp.argmax(-1) == ref.argmax(-1)).float().mean().item())
            a["nll"].append(-lp.gather(1, tg.view(-1, 1)).mean().item()); a["nll_ref"].append(nll_ref)
            del lp, kl
        exl3_int8.set_enabled(None); exl3_int8.set_fp16_patterns(None)
        del ref, pref
        torch.cuda.empty_cache()
        print(f"  window {off} done ({time.time() - t0:.0f} s)", flush = True)
    print(f"\nReal INT8 kernels vs FP16 path, {len(offs)} x {WIN} tokens")
    print(f"{'policy':40s} {'meanKL':>9s} {'p99KL':>8s} {'maxKL':>8s} {'top1':>7s} {'PPL':>8s} {'dPPL%':>7s}")
    res = {}
    for n, a in acc.items():
        kl = torch.cat(a["kl"])
        nll, nll_ref = sum(a["nll"]) / len(offs), sum(a["nll_ref"]) / len(offs)
        r = {"mean_kl": kl.mean().item(), "p99_kl": kl.quantile(0.99).item(), "max_kl": kl.max().item(),
             "top1": sum(a["top1"]) / len(offs), "ppl": math.exp(nll), "ppl_ref": math.exp(nll_ref),
             "dppl_pct": 100 * (math.exp(nll - nll_ref) - 1)}
        res[n] = r
        print(f"{n[:40]:40s} {r['mean_kl']:9.2e} {r['p99_kl']:8.4f} {r['max_kl']:8.4f} {r['top1']:7.4f} "
              f"{r['ppl']:8.4f} {r['dppl_pct']:+7.3f}")
    out["e2e"] = res
    d = report.RESULTS / "numerics"
    d.mkdir(parents = True, exist_ok = True)
    f = d / f"{report.timestamp()}_int8_eval{('_' + args.tag) if args.tag else ''}.json"
    f.write_text(json.dumps(out, indent = 1) + "\n")
    print("wrote", f)


if __name__ == "__main__":
    main()
