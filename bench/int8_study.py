"""INT8 prefill: format finalization + partial-quantization (mixed precision) study, emulated in PyTorch.

Same exact emulation as bench/prefill_numerics.py (quantize -> dequantize -> FP32 GEMM, TF32 off), but with a
per-linear POLICY: each prefill EXL3 linear (reconstruct path, LM head excluded) is either FP16 (the real
production kernels) or emulated INT8 in a given format. See docs/research/06-int8-prefill.md.

Run in the bench container:  EXP=fmt,outlier,type,inst,greedy python -m bench.int8_study
  EXP     comma list of experiments (below)
  OFFS    window offsets (default 0,40000,80000,120000), WIN window length (2048)
  CALIB   number of leading OFFS windows used for per-instance sensitivity (default 2; the rest are held out)
  INST    results JSON of an earlier `inst` run (greedy without re-measuring)

Spec = basis:act:wt[:okN]
  basis  r = EXL3 rotated basis (x*suh -> H128, W_hat, y -> H128*svh)
         h = half-rotated: activations rotated as r, weights W_h = W_hat . H128 . diag(svh) (N side un-rotated)
             -> the GEMM output is already in the original basis; svh folds into the per-channel weight scale
         o = original basis (fused reconstruct weights, raw x)
         s = shared: sibling projections (gate/up, q/k/v, GDN qkv/z) quantize ONE activation, rotated with the group
             reference's suh (gate / q / qkv); each sibling's weights absorb the difference along K:
             W_s = (H . diag(suh_self / suh_ref) . H) . W_hat . H . diag(svh)  (the reference itself = h)
  act    f16 | i8t | i8bNNN (INT8 per token per NNN-K block)
  wt     f16 | i8c | i8bNNN (INT8 per output channel per NNN-K block)
  okN    LLM.int8()-style: the N input channels with the largest |x| (per chunk) stay FP16 (exact x and W rows)

Experiments
  fmt      all-INT8 formats (r vs h basis, block sizes)
  outlier  top-k FP16 outlier channels, original vs rotated basis
  type     per layer type: KL when only that type is INT8, for several formats (scale granularity per type)
  inst     per linear instance: KL when only it is INT8 (calibration windows), + additivity check
  layer    per decoder layer: KL when only that layer is INT8 (calibration windows)
  greedy   keep the most sensitive instances (KL per FLOP) at FP16; measured KL at several FP16-FLOP fractions,
           calibration vs held-out windows; also rule-based policies (by type, first/last layers)
"""
import math, os, re, json, time
if __name__ == "__main__":
    os.environ.setdefault("EXL3_PREFILL_EPI", "0")   # route gate/up through reconstruct_hgemm (bit-identical)
    os.environ.setdefault("EXL3_PREFILL_INT8", "0")  # the FP16 path is the reference
import torch
torch.backends.cuda.matmul.allow_tf32 = False
from bench.model import load, workload_ids
from bench import report
from bench.prefill_numerics import had, quant as quant_base
from exllamav3.modules.quant import exl3 as exl3mod
from exllamav3.ext import exllamav3_ext as ext

LinearEXL3 = exl3mod.LinearEXL3
orig = LinearEXL3.reconstruct_hgemm
WIN = int(os.environ.get("WIN", "2048"))
OFFS = [int(o) for o in os.environ.get("OFFS", "0,40000,80000,120000").split(",")]
CALIB = int(os.environ.get("CALIB", "2"))
EXP = os.environ.get("EXP", "fmt,outlier,type").split(",")
BASE = os.environ.get("SPEC", "h:i8b128:i8b128")
# CACHE16=1: FP16 KV cache for every run (production is 8-bit). With the 8-bit cache any perturbation, however small,
# costs ~1.4e-4 KL (cache rounding flips), which swamps single-linear sensitivities; the FP16 cache removes that floor
CACHE16 = os.environ.get("CACHE16", "0") == "1"


def ltype(key):
    return re.sub(r"^.*layers\.\d+\.", "", key or "?")


def lidx(key):
    m = re.search(r"layers\.(\d+)\.", key or "")
    return int(m.group(1)) if m else -1


def quant(t, fmt):
    return quant_base(t, fmt)


# shared-activation groups (basis s): sibling key suffix -> group reference suffix
SHARED_REF = {"mlp.up_proj": "mlp.gate_proj", "self_attn.k_proj": "self_attn.q_proj",
              "self_attn.v_proj": "self_attn.q_proj", "linear_attn.in_proj_z": "linear_attn.in_proj_qkv"}


def shared_ref(self):
    """The group reference linear of a sibling projection (itself if it is a reference or has no siblings)"""
    t = ltype(self.key)
    if t not in SHARED_REF:
        return self
    return S["lin"][self.key[: len(self.key) - len(t)] + SHARED_REF[t]]


def weights(self, basis):
    """[N, K] float32 weights in the given basis"""
    K, N = self.in_features, self.out_features
    if basis == "s":
        ref = shared_ref(self)
        w = torch.empty((K, N), dtype=torch.half, device=self.trellis.device)
        self._reconstruct_inner(w, 0)
        w = w.float()
        if ref is not self:
            d = self.suh.float() / ref.suh.float()
            w = had(had(w.t().contiguous()) * d).t().contiguous()     # (H diag(d) H) . W_hat along K
        w = had(w) * self.svh.float()
        return w.t().contiguous()
    w = torch.empty((K, N), dtype=torch.half, device=self.trellis.device)
    if basis == "o":
        ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
        return w.float().t().contiguous()
    self._reconstruct_inner(w, 0)
    w = w.float()
    if basis == "h":
        w = had(w) * self.svh.float()          # N-side Hadamard + svh: [K, N]
    return w.t().contiguous()


def emulate(self, x2, spec):
    parts = spec.split(":")
    basis, af, wf = parts[:3]
    ok = int(parts[3][2:]) if len(parts) > 3 else 0
    W = weights(self, basis)
    xin = x2.float()
    if basis in "rh":
        xin = had(xin * self.suh.float())
    elif basis == "s":
        xin = had(xin * shared_ref(self).suh.float())
    y_out = None
    if ok:
        idx = xin.abs().amax(0).topk(ok).indices
        y_out = xin[:, idx] @ W[:, idx].t()
        xin = xin.clone(); xin[:, idx] = 0
        W[:, idx] = 0
    y = quant(xin, af) @ quant(W, wf).t()
    if y_out is not None:
        y += y_out
    if basis == "r":
        y = had(y) * self.svh.float()
    return y


S = {"policy": None, "keys": None, "lin": {}}


def patched(self, x, out_dtype):
    S["lin"][self.key] = self
    pol = S["policy"]
    if S["keys"] is not None and self.out_features <= 32768:
        S["keys"].setdefault(self.key, (self.in_features, self.out_features))
    spec = pol(self.key) if (pol is not None and self.out_features <= 32768) else None
    if spec is None:
        return orig(self, x, out_dtype)
    shape = x.shape
    rows = x.numel() // shape[-1]
    y = emulate(self, x.view(rows, self.in_features), spec).half()
    if self.bias is not None:
        y += self.bias
    return y.view(shape[:-1] + (self.out_features,)).to(out_dtype or self.default_out_dtype)


def write_policy(path, layers, keys, meta):
    """Policy file for exl3_int8 (EXL3_PREFILL_INT8_POLICY): FP16 keep-list as one key-prefix regex per decoder layer,
    derived from the measured module keys (no model-specific code)"""
    pre = sorted({re.sub(r"(layers\.\d+\.).*$", r"\1", k) for k in keys if lidx(k) in set(layers)},
                 key=lambda p: int(re.search(r"(\d+)\.$", p).group(1)))
    pol = {"fp16": ["^" + re.escape(p) for p in pre], "source": "bench/int8_study.py layer-greedy", **meta}
    with open(path, "w") as f:
        json.dump(pol, f, indent=1)
    print("wrote policy", path)


def P_all(spec):
    return lambda k: spec


def P_set(spec, keys):
    keys = set(keys)
    return lambda k: spec if k in keys else None


def P_except(spec, keys):
    keys = set(keys)
    return lambda k: None if k in keys else spec


class Evaluator:
    def __init__(self):
        self.L = load(cache_size=8192, mtp=False, warmup=False)
        self.vocab = self.L.config.vocab_size
        self.ids_all = workload_ids(self.L.tokenizer, max(OFFS) + WIN + 1)
        self.model = self.L.model
        self.cache = self.L.cache
        if CACHE16:
            from exllamav3 import Cache
            from exllamav3.cache import CacheLayer_fp16
            self.model.unload()
            self.cache = Cache(self.model, max_num_tokens=8192, layer_type=CacheLayer_fp16)
            self.model.load(progressbar=False, max_chunk_size=2048)

    def run(self, ids):
        state = [self.cache.get_new_state()]
        params = {"attn_mode": "flash_attn", "cache": self.cache, "past_len": 0, "batch_shape": (1, 8192),
                  "recurrent_states": state}
        lg = self.model.forward(ids[:, :WIN], params)[0, :, :self.vocab]
        state[0].free()
        return lg.float().log_softmax(-1)

    def keys(self):
        S["keys"] = {}
        S["policy"] = None
        self.run(self.ids_all[:, :WIN + 1])
        k = S["keys"]
        S["keys"] = None
        return k

    @torch.inference_mode()
    def evaluate(self, policies: dict, offs, full=True, log=""):
        """policies: name -> policy fn. Returns name -> per-window stats lists."""
        acc = {n: {"kl": [], "top1": [], "nll": [], "nll_ref": [], "off": []} for n in policies}
        t0 = time.time()
        for off in offs:
            ids = self.ids_all[:, off: off + WIN + 1]
            tg = ids[0, 1: WIN + 1].cuda()
            S["policy"] = None
            ref = self.run(ids)
            pref = ref.exp()
            nll_ref = -ref.gather(1, tg.view(-1, 1)).mean().item()
            amax = ref.argmax(-1)
            for n, pol in policies.items():
                S["policy"] = pol
                lp = self.run(ids)
                S["policy"] = None
                kl = (pref * (ref - lp)).sum(-1)
                a = acc[n]
                a["kl"].append(kl.cpu() if full else kl.mean().item())
                a["top1"].append((lp.argmax(-1) == amax).float().mean().item())
                a["nll"].append(-lp.gather(1, tg.view(-1, 1)).mean().item())
                a["nll_ref"].append(nll_ref)
                a["off"].append(off)
                del lp, kl
            del ref, pref
            torch.cuda.empty_cache()
            print(f"  [{log}] window {off} done ({len(policies)} policies, {time.time() - t0:.0f} s)", flush=True)
        return acc


def summarize(a):
    if isinstance(a["kl"][0], torch.Tensor):
        kl = torch.cat(a["kl"])
        mean_kl, p99, mx = kl.mean().item(), kl.quantile(0.99).item(), kl.max().item()
    else:
        mean_kl, p99, mx = sum(a["kl"]) / len(a["kl"]), None, None
    n = len(a["nll"])
    nll, nll_ref = sum(a["nll"]) / n, sum(a["nll_ref"]) / n
    return {"mean_kl": mean_kl, "p99_kl": p99, "max_kl": mx, "top1": sum(a["top1"]) / n,
            "ppl": math.exp(nll), "dppl_pct": 100 * (math.exp(nll - nll_ref) - 1)}


def table(rows, title):
    print(f"\n{title}")
    print(f"{'policy':44s} {'meanKL':>9s} {'p99KL':>8s} {'maxKL':>8s} {'top1':>7s} {'PPL':>8s} {'dPPL%':>7s}")
    for name, r in rows.items():
        p99 = f"{r['p99_kl']:8.4f}" if r.get("p99_kl") is not None else f"{'':8s}"
        mx = f"{r['max_kl']:8.4f}" if r.get("max_kl") is not None else f"{'':8s}"
        print(f"{name[:44]:44s} {r['mean_kl']:9.2e} {p99} {mx} {r['top1']:7.4f} {r['ppl']:8.4f} {r['dppl_pct']:+7.3f}")


@torch.inference_mode()
def main():
    E = Evaluator()
    keys = E.keys()                        # key -> (K, N), forward order
    flops = {k: K * N for k, (K, N) in keys.items()}
    tot = sum(flops.values())
    print(f"{len(keys)} prefill linears, {tot * 2 / 1e9:.1f} GFLOP/token; types:",
          sorted(set(ltype(k) for k in keys)))
    out = {"config": {"window": WIN, "offsets": OFFS, "calib": OFFS[:CALIB], "base_spec": BASE, "cache16": CACHE16},
           "keys": {k: list(v) for k, v in keys.items()}}
    calib, held = OFFS[:CALIB], OFFS[CALIB:]
    types = sorted(set(ltype(k) for k in keys))
    d = report.RESULTS / "numerics"
    d.mkdir(parents=True, exist_ok=True)
    fout = d / f"{report.timestamp()}_int8_study.json"

    def save():
        fout.write_text(json.dumps(out, indent=1) + "\n")

    if "fmt" in EXP:
        specs = os.environ.get("FMT_SPECS",
            "r:i8b128:i8b128,h:i8b128:i8b128,h:i8b64:i8b128,h:i8b128:i8b64,h:i8b64:i8b64,h:i8b32:i8b128,"
            "h:i8b128:i8c,h:f16:i8b128,h:i8b128:f16").split(",")
        acc = E.evaluate({s: P_all(s) for s in specs}, OFFS, log="fmt")
        rows = {s: summarize(a) for s, a in acc.items()}
        table(rows, f"All-INT8 formats ({len(OFFS)} x {WIN})")
        out["fmt"] = rows; save()

    if "fp4" in EXP:
        # 19-prefill-gap-ninfer: 4-bit activation/weight formats in the half-rotated basis (all linears, and MLP only
        # with the rest at the production INT8 format)
        specs = os.environ.get("FP4_SPECS", "h:i8b128:i8b128,h:nvfp4:nvfp4,h:mxfp4:mxfp4,h:nvfp4:i8b128,"
                                            "h:i8b128:nvfp4,h:i4b32:i4b32").split(",")
        pols = {s: P_all(s) for s in specs}
        mlp_spec = os.environ.get("FP4_MLP", "h:nvfp4:nvfp4")
        pols[f"mlp={mlp_spec}, rest=h:i8b128:i8b128"] = \
            lambda k: mlp_spec if ".mlp." in k else "h:i8b128:i8b128"
        acc = E.evaluate(pols, OFFS, log="fp4")
        rows = {s: summarize(a) for s, a in acc.items()}
        table(rows, f"4-bit formats ({len(OFFS)} x {WIN})")
        out["fp4"] = rows; save()
    if "outlier" in EXP:
        specs = os.environ.get("OUT_SPECS",
            "o:i8b128:i8b128,o:i8b128:i8b128:ok32,o:i8b128:i8b128:ok128,o:i8b128:i8b128:ok512,"
            "o:i8t:i8c:ok128,h:i8b128:i8b128:ok32,h:i8b128:i8b128:ok128,h:i8b128:i8b128:ok512").split(",")
        acc = E.evaluate({s: P_all(s) for s in specs}, OFFS, log="outlier")
        rows = {s: summarize(a) for s, a in acc.items()}
        table(rows, f"Outlier channels kept FP16 ({len(OFFS)} x {WIN})")
        out["outlier"] = rows; save()

    if "type" in EXP:
        specs = os.environ.get("TYPE_SPECS", "h:i8b128:i8b128,h:i8b64:i8b64,h:i8b64:i8b128").split(",")
        pols = {}
        for s in specs:
            for t in types:
                pols[f"{t}|{s}"] = P_set(s, [k for k in keys if ltype(k) == t])
        acc = E.evaluate(pols, OFFS, log="type")
        rows = {n: summarize(a) for n, a in acc.items()}
        table(rows, "Only one layer type INT8")
        out["type"] = rows; save()

    inst = None
    if "inst" in EXP:
        pols = {k: P_set(BASE, [k]) for k in keys}
        pols["ALL"] = P_all(BASE)
        acc = E.evaluate(pols, calib, full=False, log="inst")
        inst = {n: summarize(a) for n, a in acc.items()}
        s_all = sum(inst[k]["mean_kl"] for k in keys)
        print(f"\nAdditivity (calib windows): sum of single-instance KL {s_all:.3e} vs all-INT8 {inst['ALL']['mean_kl']:.3e}")
        bytype = {}
        for k in keys:
            bytype.setdefault(ltype(k), []).append(inst[k]["mean_kl"])
        print(f"{'type':28s} {'n':>3s} {'sumKL':>9s} {'meanKL':>9s} {'maxKL':>9s} {'FLOP%':>6s} {'KL%/FLOP%':>9s}")
        for t, v in sorted(bytype.items(), key=lambda kv: -sum(kv[1])):
            fl = sum(flops[k] for k in keys if ltype(k) == t) / tot
            print(f"{t:28s} {len(v):3d} {sum(v):9.2e} {sum(v)/len(v):9.2e} {max(v):9.2e} {100*fl:6.1f} "
                  f"{(sum(v)/s_all)/fl:9.2f}")
        byl = {}
        for k in keys:
            byl.setdefault(lidx(k), 0.0)
            byl[lidx(k)] += inst[k]["mean_kl"]
        print("per layer sum KL (top 12):", ", ".join(f"L{l}:{v:.2e}" for l, v in
                                                     sorted(byl.items(), key=lambda kv: -kv[1])[:12]))
        top = sorted(keys, key=lambda k: -inst[k]["mean_kl"])[:20]
        print("top instances:", ", ".join(f"{k}:{inst[k]['mean_kl']:.2e}" for k in top))
        out["inst"] = inst; save()
    elif os.environ.get("INST"):
        inst = json.load(open(os.environ["INST"]))["inst"]

    if "layer" in EXP:
        layers = sorted(set(lidx(k) for k in keys))
        pols = {f"L{l}": P_set(BASE, [k for k in keys if lidx(k) == l]) for l in layers}
        acc = E.evaluate(pols, calib, full=False, log="layer")
        rows = {n: summarize(a) for n, a in acc.items()}
        out["layer"] = rows; save()
        print("per layer KL (top 12):", ", ".join(f"{n}:{r['mean_kl']:.2e}" for n, r in
                                                 sorted(rows.items(), key=lambda kv: -kv[1]["mean_kl"])[:12]))

    if "greedy" in EXP:
        assert inst is not None, "greedy needs inst (run it in the same process or pass INST=<json>)"
        order = sorted(keys, key=lambda k: -inst[k]["mean_kl"] / flops[k])    # most KL per FLOP first
        if os.environ.get("ORDER") == "kl":                                   # most KL first (ignores cost)
            order = sorted(keys, key=lambda k: -inst[k]["mean_kl"])
        fracs = [float(f) for f in os.environ.get("FRACS", "0.025,0.05,0.1,0.15,0.2,0.3").split(",")]
        pols, pred = {"all-int8": P_all(BASE)}, {"all-int8": (0.0, 0)}
        s_all = sum(inst[k]["mean_kl"] for k in keys)
        for f in fracs:
            keep, acc_fl = [], 0
            for k in order:
                if acc_fl + flops[k] > f * tot:
                    break
                keep.append(k); acc_fl += flops[k]
            n = f"greedy fp16 {100*f:.1f}% FLOP ({len(keep)} lin)"
            pols[n] = P_except(BASE, keep)
            pred[n] = (acc_fl / tot, len(keep), s_all - sum(inst[k]["mean_kl"] for k in keep))
        # rule-based policies (layer type / position)
        L = sorted(set(lidx(k) for k in keys))
        rules = {
            "rule: down_proj fp16": [k for k in keys if ltype(k) == "mlp.down_proj"],
            "rule: attn+gdn out fp16": [k for k in keys if ltype(k) in ("self_attn.o_proj", "linear_attn.out_proj")],
            "rule: self_attn.* fp16": [k for k in keys if ltype(k).startswith("self_attn.")],
            "rule: first+last 2 layers fp16": [k for k in keys if lidx(k) in (L[0], L[1], L[-1], L[-2])],
        }
        for n, keep in rules.items():
            pols[n] = P_except(BASE, keep)
            fl = sum(flops[k] for k in keep)
            pred[n] = (fl / tot, len(keep), s_all - sum(inst[k]["mean_kl"] for k in keep))
        acc = E.evaluate(pols, OFFS, log="greedy")
        rows = {}
        for n, a in acc.items():
            rc = summarize({kk: v[:CALIB] for kk, v in a.items()})
            rh = summarize({kk: v[CALIB:] for kk, v in a.items()}) if held else None
            r = summarize(a)
            p = pred[n]
            r.update({"fp16_flop_frac": p[0], "n_fp16": p[1], "pred_kl_calib": p[2] if len(p) > 2 else s_all,
                      "kl_calib": rc["mean_kl"], "kl_held": rh["mean_kl"] if rh else None,
                      "top1_held": rh["top1"] if rh else None, "fp16_keys": None})
            rows[n] = r
        print(f"\nGreedy / rule policies: KL calib (pred additive / measured) vs held-out ({held})")
        print(f"{'policy':44s} {'fp16FLOP':>8s} {'pred':>9s} {'calib':>9s} {'held':>9s} {'all':>9s} {'top1':>7s} {'dPPL%':>7s}")
        for n, r in rows.items():
            print(f"{n[:44]:44s} {100*r['fp16_flop_frac']:7.1f}% {r['pred_kl_calib']:9.2e} {r['kl_calib']:9.2e} "
                  f"{(r['kl_held'] or 0):9.2e} {r['mean_kl']:9.2e} {r['top1']:7.4f} {r['dppl_pct']:+7.3f}")
        out["greedy"] = rows
        out["greedy_order"] = order
        save()
    if "glayer" in EXP:
        # Greedy over whole decoder layers, ranked by per-layer KL per FLOP (from `layer` in this run or LAYERJ=<json>)
        lay = out.get("layer") or json.load(open(os.environ["LAYERJ"]))["layer"]
        lfl = {}
        for k in keys:
            lfl[lidx(k)] = lfl.get(lidx(k), 0) + flops[k]
        order = sorted(lfl, key=lambda l: -lay[f"L{l}"]["mean_kl"] / lfl[l])
        fracs = [float(f) for f in os.environ.get("FRACS", "0.05,0.1,0.2,0.3").split(",")]
        pols, meta = {"all-int8": P_all(BASE)}, {"all-int8": (0.0, [])}
        for f in fracs:
            keep, acc_fl = [], 0
            for l in order:
                if acc_fl + lfl[l] > f * tot:
                    break
                keep.append(l); acc_fl += lfl[l]
            n = f"layer-greedy fp16 {100*f:.0f}% FLOP ({len(keep)} layers)"
            pols[n] = P_except(BASE, [k for k in keys if lidx(k) in keep])
            meta[n] = (acc_fl / tot, keep)
        acc = E.evaluate(pols, OFFS, log="glayer")
        rows = {}
        for n, a in acc.items():
            r = summarize(a)
            rc = summarize({kk: v[:CALIB] for kk, v in a.items()})
            rh = summarize({kk: v[CALIB:] for kk, v in a.items()}) if held else None
            r.update({"fp16_flop_frac": meta[n][0], "fp16_layers": meta[n][1], "kl_calib": rc["mean_kl"],
                      "kl_held": rh["mean_kl"] if rh else None})
            rows[n] = r
        table(rows, "Layer-greedy policies (production cache)")
        for n, r in rows.items():
            print(f"  {n}: calib {r['kl_calib']:.2e} held {(r['kl_held'] or 0):.2e} layers {r['fp16_layers']}")
        out["glayer"] = rows
        save()
        for n, r in rows.items():
            if r["fp16_layers"]:
                write_policy(str(fout).replace("_int8_study.json", f"_int8_policy_l{round(100 * r['fp16_flop_frac'])}.json"),
                             r["fp16_layers"], keys, {"fp16_flop_frac": r["fp16_flop_frac"], "mean_kl": r["mean_kl"],
                                                      "top1": r["top1"], "ranking": os.environ.get("LAYERJ", "this run")})
    print("wrote", fout)


if __name__ == "__main__":
    LinearEXL3.reconstruct_hgemm = patched
    main()
