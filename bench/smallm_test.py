"""`python -m bench.smallm_test [--m 3,4,5,6,8]`: correctness of the small-M int8 GEMV path (EXL3_GEMV_SMALLM) on
real layer tensors: each row of an M-row call vs the same row through separate M=1 calls (the decode path; equal
when both use the same k-slicing, else within int8 rounding), vs the fp16 kernel (relative RMS error), and M=1
outputs before/after small-M calls (the shared workspace must be left clean). Prints one line per (layer, M)."""
from __future__ import annotations

import argparse

import torch

from .kernels import TARGETS, _find_linears
from .model import DEFAULT_MODEL


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default = "3,4,5,6,7,8")
    args = ap.parse_args()
    ms = [int(x) for x in args.m.split(",")]
    from exllamav3 import Config, Model
    config = Config.from_directory(DEFAULT_MODEL)
    model = Model.from_config(config)
    lins = _find_linears(model)
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    bad = 0
    for label, key in TARGETS:
        lin = lins[key]
        lin.load(dev)
        x = torch.randn((1, max(ms), lin.in_features), dtype = torch.half, device = dev) * 0.5
        rows1 = torch.cat([lin.forward(x[:, i:i + 1].clone(), {}) for i in range(max(ms))], dim = 1).float()
        w = lin.inner.get_weight_tensor().float() if hasattr(lin.inner, "get_weight_tensor") else None
        for m in ms:
            y = lin.forward(x[:, :m].clone(), {}).float()
            d1 = (y - rows1[:, :m]).abs().max().item()
            exact = torch.equal(y, rows1[:, :m])
            rel = float("nan")
            if w is not None:
                ref = x[0, :m].float() @ w
                rel = ((y[0] - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
            ok = torch.isfinite(y).all().item() and (rel != rel or rel < 0.03)
            bad += not ok
            print(f"{label:22s} M={m}  rows==M1: {'exact' if exact else f'max|d| {d1:.4g}'}  rel_rms_vs_fp: {rel:.4f}  {'ok' if ok else 'BAD'}")
        rows1b = torch.cat([lin.forward(x[:, i:i + 1].clone(), {}) for i in range(max(ms))], dim = 1).float()
        if not torch.equal(rows1, rows1b):
            bad += 1
            print(f"{label:22s} M=1 output changed after small-M calls: BAD")
        lin.unload()
        torch.cuda.empty_cache()
    print("smallm_test:", "PASS" if not bad else f"FAIL ({bad})")


if __name__ == "__main__":
    main()
