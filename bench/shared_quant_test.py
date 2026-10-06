"""Shared activation quantization across sibling projections (20-int8-gemm-efficiency) on real layers.

`python -m bench.shared_quant_test [--rows 2048] [--iters 30]`
For each sibling group (MLP gate/up, GDN qkv/z, attention q/k/v; layers loaded alone from the model files) and a
Gaussian-mixture input with outlier channels: every sibling's output computed
  - exact:  its own activation quantization (x * suh_s -> H -> INT8) + its own INT8 weights (the production path),
  - shared: the first sibling's activation operand + weights rebuilt with the K-side mix (reconstruct_int8h kmix),
  - math check of the fold in fp32 (no quantization): x_s == x_ref . H diag(d) H,
each vs the FP16-path reference x @ W (original-basis weights). Reports relative RMS errors (shared should match
exact to within the INT8 noise) and the rebuild time with / without the K-side mix."""
from __future__ import annotations

import argparse
import json

import torch

from exllamav3.ext import exllamav3_ext as ext
from .kernels import _find_linears
from .model import DEFAULT_MODEL

GROUPS = {
    "mlp.gate+up": ["model.language_model.layers.0.mlp.gate_proj", "model.language_model.layers.0.mlp.up_proj"],
    "mlp36.gate+up": ["model.language_model.layers.36.mlp.gate_proj", "model.language_model.layers.36.mlp.up_proj"],
    "gdn.qkv+z": ["model.language_model.layers.0.linear_attn.in_proj_qkv",
                  "model.language_model.layers.0.linear_attn.in_proj_z"],
    "attn.q+k+v": ["model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.3.self_attn.k_proj",
                   "model.language_model.layers.3.self_attn.v_proj"],
}


def had128(x):
    n = x.shape[-1]
    h = torch.ones(1, 1, device = x.device)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (x.view(-1, n // 128, 128) @ h / 128 ** 0.5).view(x.shape)


def rel(a, b):
    return ((a.float() - b.float()).pow(2).mean() / b.float().pow(2).mean()).sqrt().item()


def timeit(fn, iters):
    fn(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters * 1e3


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type = int, default = 2048)
    ap.add_argument("--iters", type = int, default = 30)
    args = ap.parse_args()
    from exllamav3 import Config, Model
    model = Model.from_config(Config.from_directory(DEFAULT_MODEL))
    lins = _find_linears(model)
    rows_out = []
    g = torch.Generator(device = "cuda").manual_seed(0)
    for gname, keys in GROUPS.items():
        inners = []
        for k in keys:
            lins[k].load(torch.device("cuda:0"))
            inners.append(lins[k].inner)
        ref = inners[0]
        K = ref.in_features
        x = torch.randn(args.rows, K, device = "cuda", generator = g)
        x[:, torch.randperm(K, device = "cuda", generator = g)[:16]] *= 20.0   # outlier channels
        x = x.half()
        xq_r, sa_r = ref._int8_act_buffers(args.rows, x.device)
        ext.int8_quant_act(x, ref.suh, xq_r, sa_r)
        for lin in inners:
            W = lin._reconstruct_full_had().float()          # original basis [K, N]
            y_ref = x.float() @ W
            N = lin.out_features
            ye = torch.empty(args.rows, N, device = "cuda")
            xq, sa, wq, sw = lin._int8_operands(x)
            assert ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, ye, 1, 0.0, -1)
            r = {"group": gname, "linear": lin.key.split("layers.")[-1], "N": N, "bits": lin.K,
                 "exact_rel_rms": rel(ye, y_ref)}
            if lin is not ref:
                kmix = lin._int8_kmix(ref)
                wq2 = torch.empty((N, K), dtype = torch.int8, device = "cuda")
                sw2 = torch.empty((K // 128, N), dtype = torch.float, device = "cuda")
                ext.reconstruct_int8h(wq2, sw2, lin.trellis, lin.svh, lin.K, lin.mcg, lin.mul1, 0, kmix)
                ys = torch.empty_like(ye)
                assert ext.igemm_tma(xq_r, sa_r, wq2, sw2, None, None, None, None, ys, 1, 0.0, -1)
                r["shared_rel_rms"] = rel(ys, y_ref)
                r["shared_vs_exact_rel_rms"] = rel(ys, ye)
                # fold math in fp32: x * suh_s . H == (x * suh_ref . H) . H diag(d) H
                xs = had128(x.float() * lin.suh.float())
                xr = had128(x.float() * ref.suh.float())
                xf = had128(had128(xr) * (lin.suh.float() / ref.suh.float()))
                r["fold_fp32_rel"] = rel(xf, xs)
                t0 = timeit(lambda: ext.reconstruct_int8h(wq2, sw2, lin.trellis, lin.svh, lin.K, lin.mcg, lin.mul1, 0, None), args.iters)
                t1 = timeit(lambda: ext.reconstruct_int8h(wq2, sw2, lin.trellis, lin.svh, lin.K, lin.mcg, lin.mul1, 0, kmix), args.iters)
                r["rebuild_us"] = round(t0, 1)
                r["rebuild_kmix_us"] = round(t1, 1)
            rows_out.append(r)
            print(json.dumps(r), flush = True)
        for k in keys:
            lins[k].unload()
    print("SHAREDQ " + json.dumps(rows_out))


if __name__ == "__main__":
    main()
