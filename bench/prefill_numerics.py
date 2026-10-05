"""8-bit prefill GEMM numerics study (emulated in PyTorch, exact dequant-then-FP32-GEMM).

Run in the bench container: `python -m bench.prefill_numerics` (~10 min; env WIN, OFFS, VARIANTS, SQNR_ONLY).
Writes results/numerics/<ts>_prefill_numerics.json. See docs/research/04-prefill-gemm.md.

Variant = basis:act:wt
  basis  o = original basis (fused reconstruct, raw x),  r = EXL3 rotated basis (x*suh -> H128, W_hat, y -> H128 * svh)
  act    f16 | fp8t (E4M3 per token) | fp8mx (E4M3, pow2 scale per 32) | i8t (INT8 per token) |
         i8bNNN (INT8 per token per NNN-K block) | i8ef (INT8 per token + INT8 residual pass)
  wt     f16 | fp8c (E4M3 per out channel) | fp8mx | i8c (INT8 per out channel)
Per-layer SQNR (dB) vs exact FP32-accumulate output on real activations (window 0), then end-to-end
KL / top-1 / PPL vs the current FP16 prefill path (fused reconstruct + hgemm f16acc) on 2048-token windows."""
import math, os, re, json
import torch
torch.backends.cuda.matmul.allow_tf32 = False
from bench.model import load, workload_ids
from bench import report
from exllamav3.modules.quant import exl3 as exl3mod
from exllamav3.ext import exllamav3_ext as ext

LinearEXL3 = exl3mod.LinearEXL3
orig = LinearEXL3.reconstruct_hgemm
FP8MAX = 448.0
WIN = int(os.environ.get("WIN", "2048"))
OFFS = [int(o) for o in os.environ.get("OFFS", "0,40000,80000,120000").split(",")]
VARIANTS = os.environ.get("VARIANTS",
    "o:f16:f16,o:fp8t:fp8c,o:fp8mx:fp8mx,o:i8t:i8c,"
    "r:fp8t:fp8c,r:fp8mx:fp8mx,r:i8t:i8c,r:i8b512:i8c,r:i8b128:i8c,r:i8ef:i8c,"
    "r:f16:i8c,r:i8t:f16,r:i8b128:f16,o:f16:fp8c,o:fp8t:f16").split(",")
SQNR_ONLY = os.environ.get("SQNR_ONLY", "0") == "1"

_H = {}
def hn(dev):
    if dev not in _H:
        h = torch.ones(1, 1, device=dev)
        while h.shape[0] < 128:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[dev] = h / math.sqrt(128)
    return _H[dev]

def had(t):  # [M, K] float32, per-128 block, natural-order Sylvester (symmetric)
    M, K = t.shape
    return (t.view(M, K // 128, 128) @ hn(t.device)).view(M, K)

def q_fp8(t, s):
    return (t / s).to(torch.float8_e4m3fn).float() * s

def q_i8(t, s):
    return torch.round(t / s).clamp_(-127, 127) * s

def rowmax(t):
    return t.abs().amax(-1, keepdim=True).clamp_min(1e-30)

def quant(t, fmt):
    """t [rows, K] float32, quantized along K with a per-row (or per row-block) scale. Returns dequantized."""
    if fmt == "f16":
        return t
    if fmt in ("fp8t", "fp8c"):
        return q_fp8(t, rowmax(t) / FP8MAX)
    if fmt == "fp8mx":
        R, K = t.shape
        tb = t.view(R, K // 32, 32)
        s = torch.exp2(torch.ceil(torch.log2(rowmax(tb) / FP8MAX)))
        return q_fp8(tb, s).view(R, K)
    if fmt in ("i8t", "i8c"):
        return q_i8(t, rowmax(t) / 127)
    if fmt.startswith("i8b"):
        b = int(fmt[3:]); R, K = t.shape
        tb = t.view(R, K // b, b)
        return q_i8(tb, rowmax(tb) / 127).view(R, K)
    if fmt in ("nvfp4", "mxfp4") or fmt.startswith("i4b"):
        return quant4(t, fmt)
    if fmt == "i8ef":
        q1 = q_i8(t, rowmax(t) / 127)
        r = t - q1
        return q1 + q_i8(r, rowmax(r) / 127)
    raise ValueError(fmt)

_E2M1 = {}
def q_e2m1(x):
    """round-to-nearest-even onto the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6} (saturating), sign kept"""
    if x.device not in _E2M1:
        g = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
        _E2M1[x.device] = (g, (g[1:] + g[:-1]) / 2)
    g, mid = _E2M1[x.device]
    a = x.abs().clamp_max(6.0)
    return torch.sign(x) * g[torch.bucketize(a, mid)]

def quant4(t, fmt):
    """4-bit formats along K (19-prefill-gap-ninfer):
    nvfp4  E2M1 values, E4M3 scale per 16 (absmax/6), fp32 per-row second-level scale (dynamic, as ninfer's
           per-tensor input_scale but per row, i.e. no calibration)
    mxfp4  E2M1 values, power-of-two (UE8M0) scale per 32
    i4bNN  INT4 [-7, 7] per NN-K block (fp scale)"""
    R, K = t.shape
    if fmt == "nvfp4":
        tb = t.view(R, K // 16, 16)
        bmax = rowmax(tb)                                        # [R, K/16, 1]
        s_row = rowmax(t).view(R, 1, 1) / (6.0 * FP8MAX)          # second level: block scales fit E4M3
        sb = ((bmax / 6.0) / s_row).to(torch.float8_e4m3fn).float().clamp_min(2.0 ** -9) * s_row
        return (q_e2m1(tb / sb) * sb).view(R, K)
    if fmt == "mxfp4":
        tb = t.view(R, K // 32, 32)
        s = torch.exp2(torch.ceil(torch.log2(rowmax(tb) / 6.0)))
        return (q_e2m1(tb / s) * s).view(R, K)
    if fmt.startswith("i4b"):
        b = int(fmt[3:])
        tb = t.view(R, K // b, b)
        s = rowmax(tb) / 7.0
        return (torch.round(tb / s).clamp_(-7, 7) * s).view(R, K)
    raise ValueError(fmt)

def weights(self, basis):
    K, N = self.in_features, self.out_features
    w = torch.empty((K, N), dtype=torch.half, device=self.trellis.device)
    if basis == "o":
        ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
    else:
        self._reconstruct_inner(w, 0)
    return w.float().t().contiguous()  # [N, K]

def run_variant(self, x2, v, wcache):
    basis, af, wf = v.split(":")
    if basis not in wcache:
        wcache[basis] = weights(self, basis)
    W = wcache[basis]
    xin = x2.float()
    if basis == "r":
        xin = had(xin * self.suh.float())
    Wq = wcache.setdefault((basis, wf), quant(W, wf))
    y = quant(xin, af) @ Wq.t()
    if basis == "r":
        y = had(y) * self.svh.float()
    return y

MODE = {"m": "fp16", "sqnr": None}

def ltype(key):
    return re.sub(r"^.*layers\.\d+\.", "", key or "?")

def patched(self, x, out_dtype):
    m = MODE["m"]
    if self.out_features > 32768:  # LM head stays on the FP16 path
        return orig(self, x, out_dtype)
    shape = x.shape
    rows = x.numel() // shape[-1]
    x2 = x.view(rows, self.in_features)
    if MODE["sqnr"] is not None:
        wc = {}
        yref = orig(self, x, None).view(rows, -1).float()
        ex = run_variant(self, x2, "o:f16:f16", wc)
        sig = ex.pow(2).sum()
        d = MODE["sqnr"].setdefault(ltype(self.key), {})
        def add(name, y):
            d.setdefault(name, []).append(10 * math.log10(sig.item() / max((y - ex).pow(2).sum().item(), 1e-30)))
        add("current_f16acc", yref)
        add("r:f16:f16", run_variant(self, x2, "r:f16:f16", wc))
        for v in VARIANTS:
            if v != "o:f16:f16":
                add(v, run_variant(self, x2, v, wc))
        del wc
    if m == "fp16":
        return orig(self, x, out_dtype)
    y = run_variant(self, x2, m, {}).half()
    if self.bias is not None:
        y += self.bias
    y = y.view(shape[:-1] + (self.out_features,))
    return y.to(out_dtype or self.default_out_dtype)

if __name__ == "__main__":
    LinearEXL3.reconstruct_hgemm = patched


@torch.inference_mode()
def main():
    L = load(cache_size=8192, mtp=False, warmup=False)
    model, cache = L.model, L.cache
    vocab = L.config.vocab_size
    ids_all = workload_ids(L.tokenizer, max(OFFS) + WIN + 1)
    from exllamav3 import Cache
    from exllamav3.cache import CacheLayer_fp16
    model.unload()
    cache16 = Cache(model, max_num_tokens=8192, layer_type=CacheLayer_fp16)
    model.load(progressbar=False, max_chunk_size=2048)

    def run(ids, c):
        state = [c.get_new_state()]
        params = {"attn_mode": "flash_attn", "cache": c, "past_len": 0, "batch_shape": (1, 8192),
                  "recurrent_states": state}
        lg = model.forward(ids[:, :WIN], params)[0, :, :vocab]
        state[0].free()
        return lg.float().log_softmax(-1)

    # Per-layer SQNR on window 0 (real activations of the FP16 path)
    MODE["sqnr"] = {}
    run(ids_all[:, :WIN + 1], cache)
    sq = MODE["sqnr"]
    MODE["sqnr"] = None
    names = list(next(iter(sq.values())).keys())
    print("\nPer-layer output SQNR (dB, mean over layers) vs exact FP32-accumulate original-basis GEMM, M=%d" % WIN)
    print(f"{'layer type':34s} " + " ".join(f"{n[:13]:>13s}" for n in names))
    for lt, d in sorted(sq.items()):
        print(f"{lt[:34]:34s} " + " ".join(f"{sum(d[n])/len(d[n]):13.1f}" for n in names))
    allv = {n: [v for d in sq.values() for v in d[n]] for n in names}
    print(f"{'ALL (mean / min)':34s} " + " ".join(f"{sum(v)/len(v):6.1f}/{min(v):5.1f} " for v in allv.values()))
    out = {"sqnr": {lt: {n: sum(d[n]) / len(d[n]) for n in d} for lt, d in sq.items()},
           "sqnr_all": {n: {"mean": sum(v) / len(v), "min": min(v)} for n, v in allv.items()}}
    if SQNR_ONLY:
        print(json.dumps(out)); return

    acc = {}
    for off in OFFS:
        ids = ids_all[:, off: off + WIN + 1]
        tg = ids[0, 1: WIN + 1].cuda()
        MODE["m"] = "fp16"
        ref = run(ids, cache)
        pref = ref.exp()
        def stats(name, lp):
            kl = (pref * (ref - lp)).sum(-1)
            top1 = (lp.argmax(-1) == ref.argmax(-1)).float().mean().item()
            nll = -lp.gather(1, tg.view(-1, 1)).mean().item()
            a = acc.setdefault(name, {"kl": [], "top1": [], "nll": []})
            a["kl"].append(kl.cpu()); a["top1"].append(top1); a["nll"].append(nll)
        stats("current fp16 path (ref)", ref)
        stats("[yardstick] fp16 KV cache", run(ids, cache16))
        for v in VARIANTS:
            MODE["m"] = v
            stats(v, run(ids, cache))
        MODE["m"] = "fp16"
        del ref, pref
        torch.cuda.empty_cache()
        print("window", off, "done", flush=True)
    base = sum(acc["current fp16 path (ref)"]["nll"]) / len(OFFS)
    print(f"\nEnd-to-end vs current FP16 prefill path, {len(OFFS)} windows x {WIN} tokens (8-bit KV unless noted)")
    print(f"{'variant':28s} {'meanKL':>9s} {'p99KL':>8s} {'maxKL':>8s} {'top1':>7s} {'PPL':>8s} {'dPPL%':>7s}")
    e2e = {}
    for name, a in acc.items():
        kl = torch.cat(a["kl"])
        nll = sum(a["nll"]) / len(OFFS)
        ppl = math.exp(nll)
        r = {"mean_kl": kl.mean().item(), "p99_kl": kl.quantile(0.99).item(), "max_kl": kl.max().item(),
             "top1": sum(a["top1"]) / len(OFFS), "ppl": ppl, "dppl_pct": 100 * (math.exp(nll - base) - 1)}
        e2e[name] = r
        print(f"{name:28s} {r['mean_kl']:9.2e} {r['p99_kl']:8.4f} {r['max_kl']:8.4f} {r['top1']:7.4f} {ppl:8.4f} {r['dppl_pct']:+7.3f}")
    out["e2e"] = e2e
    out["config"] = {"window": WIN, "offsets": OFFS, "variants": VARIANTS}
    d = report.RESULTS / "numerics"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{report.timestamp()}_prefill_numerics.json"
    f.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", f)


if __name__ == "__main__":
    main()
