"""INT8 weight reconstruct (reconstruct_int8h): bit-identity between kernel variants + timing on real layers.

`python -m bench.recon_test [--variants 1,2] [--iters 50] [--layers all|gate,down,...]`
Variant v is selected with EXL3_RECON_INT8_V=v (read per call by the extension: 1 = original kernel, 2 = v2);
the first listed variant is the reference. For each real layer (loaded alone from the model files) every
variant's wq / sw are compared bit-for-bit with the reference's, and the per-call time (back-to-back CUDA events, outputs larger than L2 for the big layers) is reported with the
effective DRAM traffic (trellis read + INT8 write)."""
from __future__ import annotations

import argparse
import json
import os

import torch

from exllamav3.ext import exllamav3_ext as ext
from .kernels import TARGETS, _find_linears
from .model import DEFAULT_MODEL

LAYERS = {
    "gdn.qkv.k4": "model.language_model.layers.0.linear_attn.in_proj_qkv",
    "gdn.z": "model.language_model.layers.0.linear_attn.in_proj_z",
    "gdn.out": "model.language_model.layers.0.linear_attn.out_proj",
    "attn.q": "model.language_model.layers.3.self_attn.q_proj",
    "attn.k": "model.language_model.layers.3.self_attn.k_proj",
    "gate.k4": "model.language_model.layers.0.mlp.gate_proj",
    "down": "model.language_model.layers.0.mlp.down_proj",
    "gdn.qkv.k5": "model.language_model.layers.29.linear_attn.in_proj_qkv",
    "gate.k5": "model.language_model.layers.36.mlp.gate_proj",
    "down.k5": "model.language_model.layers.29.mlp.down_proj",
}


def run(inner, variant: int, sliced: bool = False):
    os.environ["EXL3_RECON_INT8_V"] = str(variant)
    k, n = inner.in_features, inner.out_features
    wq = torch.empty((n, k), dtype = torch.int8, device = "cuda")
    sw = torch.empty((k // 128, n), dtype = torch.float, device = "cuda")
    ext.reconstruct_int8h(wq, sw, inner.trellis, inner.svh, inner.K, inner.mcg, inner.mul1, 0, None)
    return wq, sw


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
    ap.add_argument("--variants", default = "1,2")
    ap.add_argument("--iters", type = int, default = 50)
    ap.add_argument("--layers", default = "all")
    ap.add_argument("--no-time", action = "store_true")
    args = ap.parse_args()
    from exllamav3 import Config, Model
    variants = [int(v) for v in args.variants.split(",")]
    config = Config.from_directory(DEFAULT_MODEL)
    model = Model.from_config(config)
    lins = _find_linears(model)
    names = list(LAYERS) if args.layers == "all" else args.layers.split(",")
    ok = True
    rows = []
    for name in names:
        lin = lins[LAYERS[name]]
        lin.load(torch.device("cuda:0"))
        inner = lin.inner
        ref = run(inner, variants[0])
        r = {"layer": name, "N": inner.out_features, "K_in": inner.in_features, "bits": inner.K}
        traffic = inner.trellis.numel() * 2 + inner.in_features * inner.out_features * 1.0
        for v in variants:
            out = run(inner, v)
            same = torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
            if not same:
                nd = (out[0] != ref[0]).sum().item()
                ns = (out[1] != ref[1]).sum().item()
                r[f"v{v}_diff"] = f"wq {nd} sw {ns}"
            ok &= same
            r[f"v{v}_same"] = same
            if not args.no_time:
                us = timeit(lambda: run(inner, v), args.iters)
                r[f"v{v}_us"] = round(us, 1)
                r[f"v{v}_gbps"] = round(traffic / us / 1e3, 0)
        rows.append(r)
        print(json.dumps(r), flush = True)
        lin.unload()
        torch.cuda.empty_cache()
    print("RECON", "PASS" if ok else "FAIL", json.dumps(rows))


if __name__ == "__main__":
    main()
