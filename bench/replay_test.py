"""`python -m bench.replay_test [--timing]`: model-free check of recurrent-state replay (15-recurrent-replay) for
every kernel family that shares GDNLayerState: GDN 128x128 (Qwen3.5/3.8 shape, v-split 4 at bsz 1 and 1 at bsz 2),
KDA (per-channel decay), generic GDN head dims (64) and Mamba2. For each draft window S = 1..8 and slot mapping:

- the legacy history pass (per-token states into history slots) vs the recording pass (state read only, inputs
  recorded): outputs must be bit-identical and the recording pass must leave the state untouched;
- for every accepted length n = 1..S, the replayed state (batched_state_replay over the recorded inputs) must be
  bit-identical to the history state at position n (the final state for n = S), and to a plain in-place pass over
  the first n tokens.

--timing also measures the verify-kernel time (history vs record) and the commit time (state rewind copy vs
replay) at the Qwen3.8-27B shape (48 layers x 48 v-heads x 128 x 128) with CUDA events."""
from __future__ import annotations

import argparse

import torch

from exllamav3.ext import exllamav3_ext as ext

DEV = torch.device("cuda:0")

# name, kind (0 GDN, 1 KDA, 2 Mamba2), num_k_heads, num_v_heads, k_head_dim, v_head_dim
CASES = [
    ("gdn128", 0, 16, 48, 128, 128),
    ("kda128", 1, 8, 8, 128, 128),
    ("gdn64", 0, 4, 8, 64, 64),
    ("gdn64x128", 0, 4, 16, 64, 128),
    ("mamba2", 2, 2, 16, 128, 64),
]


def make_inputs(kind, bsz, S, nk, nv, hk, hv, gen):
    qkv_dim = 2 * nk * hk + nv * hv
    x = (torch.randn((bsz, S, qkv_dim), generator = gen, device = DEV) * 0.7).to(torch.bfloat16)
    if kind == 1:
        g = -torch.rand((bsz, S, nv, hk), generator = gen, device = DEV) * 0.3
    else:
        g = -torch.rand((bsz, S, nv), generator = gen, device = DEV) * 0.5
    beta = torch.rand((bsz, S, nv), generator = gen, device = DEV).to(torch.bfloat16)
    D = torch.randn((nv,), generator = gen, device = DEV)
    return x, g.contiguous(), beta, D


def run_rule(kind, x, g, beta, D, state, slots, history, replay = None):
    bsz, S, _ = x.shape
    nv = beta.shape[-1]
    hv = state.shape[-1]
    hk = state.shape[-2]
    nk = (x.shape[-1] - nv * hv) // (2 * hk)
    out = torch.empty((bsz, S, nv, hv), dtype = torch.bfloat16, device = DEV)
    if kind == 2:
        ext.cuda_recurrent_mamba2(x, g, beta, D, state, out, nk, nv, hk, hv, slots, history, replay)
    else:
        ext.cuda_recurrent_gated_delta_rule(x, g, beta, state, out, nk, nv, hk, hv, slots, history, replay)
    return out


def replay_buf(kind, num_slots, rows, nk, nv, hk, hv):
    qkv_dim = 2 * nk * hk + nv * hv
    g_dim = nv * (hk if kind == 1 else 1)
    rb = ext.gdn_replay_row_bytes(qkv_dim, g_dim, nv)
    return torch.full((num_slots, rows, rb), 0xA5, dtype = torch.uint8, device = DEV)  # poisoned


def replay(kind, state1, buf, slot, n, nk, nv, hk, hv):
    j = ext.StateReplayJob(state1.data_ptr() + slot * state1.stride(0) * 4, buf.data_ptr() + slot * buf.stride(0), n)
    ext.batched_state_replay([j], DEV.index or 0, kind, nk, nv, hk, hv)


def check_case(name, kind, nk, nv, hk, hv, bsz, slots_list, num_slots, gen) -> int:
    bad = 0
    slots = torch.tensor(slots_list, dtype = torch.int32, device = DEV)
    for S in range(1, 9):
        x, g, beta, D = make_inputs(kind, bsz, S, nk, nv, hk, hv, gen)
        s0 = torch.randn((num_slots, 1, nv, hk, hv), generator = gen, device = DEV) * 0.2
        # legacy: history slots
        hist = torch.zeros((num_slots, 8 + 1, nv, hk, hv), device = DEV)
        hist[:, :1] = s0
        out_h = run_rule(kind, x, g, beta, D, hist, slots, True)
        # record
        rec = s0.clone()
        buf = replay_buf(kind, num_slots, 8 + 1, nk, nv, hk, hv)
        out_r = run_rule(kind, x, g, beta, D, rec, slots, True, buf)
        ok_out = torch.equal(out_h, out_r)
        ok_ro = torch.equal(rec, s0)
        fails = []
        if not ok_out:
            fails.append(f"out maxdiff {(out_h.float() - out_r.float()).abs().max().item():.3g}")
        if not ok_ro:
            fails.append("record wrote state")
        for b, slot in enumerate(slots_list):
            for n in range(1, S + 1):
                st = rec.clone()
                replay(kind, st, buf, slot, n, nk, nv, hk, hv)
                ref = hist[slot, 0] if n == S else hist[slot, n]
                # plain in-place pass over the first n tokens of this batch item
                ip = s0[slot:slot + 1].clone()
                run_rule(kind, x[b:b + 1, :n].contiguous(), g[b:b + 1, :n].contiguous(),
                         beta[b:b + 1, :n].contiguous(), D, ip, None, False)
                if not torch.equal(st[slot, 0], ref):
                    fails.append(f"b{b} n={n} vs history maxdiff {(st[slot, 0] - ref).abs().max().item():.3g}")
                if not torch.equal(st[slot, 0], ip[0, 0]):
                    fails.append(f"b{b} n={n} vs in-place maxdiff {(st[slot, 0] - ip[0, 0]).abs().max().item():.3g}")
                # other slots untouched
                others = [i for i in range(num_slots) if i != slot]
                if others and not torch.equal(st[others], rec[others]):
                    fails.append(f"b{b} n={n} touched other slots")
        status = "OK " if not fails else "BAD"
        bad += bool(fails)
        print(f"{status} {name:10s} bsz={bsz} slots={slots_list} S={S}" + ("" if not fails else "  " + "; ".join(fails[:4])))
    return bad


def timing():
    """Qwen3.8-27B shape: 48 layers of [48 v-heads, 128, 128] fp32; verify window 5, bsz 1"""
    L, nk, nv, hk, hv, S = 48, 16, 48, 128, 128, 5
    gen = torch.Generator(device = DEV).manual_seed(1)
    x, g, beta, D = make_inputs(0, 1, S, nk, nv, hk, hv, gen)
    slots = torch.tensor([0], dtype = torch.int32, device = DEV)
    hist = [torch.zeros((1, S, nv, hk, hv), device = DEV) for _ in range(L)]
    one = [torch.zeros((1, 1, nv, hk, hv), device = DEV) for _ in range(L)]
    bufs = [replay_buf(0, 1, S, nk, nv, hk, hv) for _ in range(L)]
    flush = torch.empty(256 << 20, dtype = torch.uint8, device = DEV)

    def ev(fn, reps = 30):
        ts = []
        for _ in range(reps):
            flush.zero_()
            a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            a.record(); fn(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        ts.sort()
        return sum(ts[3:-3]) / len(ts[3:-3])

    t_hist = ev(lambda: [run_rule(0, x, g, beta, D, hist[i], slots, True) for i in range(L)])
    t_rec = ev(lambda: [run_rule(0, x, g, beta, D, one[i], slots, True, bufs[i]) for i in range(L)])
    t_inp = ev(lambda: [run_rule(0, x[:, :1].contiguous(), g[:, :1].contiguous(), beta[:, :1].contiguous(), D,
                                  one[i], slots, False) for i in range(L)])
    rew = [ext.StateRewindJob(hist[i].data_ptr() + 2 * hist[i].stride(1) * 4, hist[i].data_ptr(), nv * hk * hv)
           for i in range(L)]
    t_rew = ev(lambda: ext.batched_state_rewind(rew, 0))
    out = {}
    for n in (1, 3, 5):
        jobs = [ext.StateReplayJob(one[i].data_ptr(), bufs[i].data_ptr(), n) for i in range(L)]
        out[n] = ev(lambda: ext.batched_state_replay(jobs, 0, 0, nk, nv, hk, hv))
    print(f"48 layers, window 5: verify kernel history {t_hist:.3f} ms, record {t_rec:.3f} ms "
          f"(M=1 in-place decode {t_inp:.3f} ms); commit: rewind copy {t_rew:.3f} ms, "
          + ", ".join(f"replay n={n} {t:.3f} ms" for n, t in out.items()))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action = "store_true")
    args = ap.parse_args()
    gen = torch.Generator(device = DEV).manual_seed(0)
    bad = 0
    for name, kind, nk, nv, hk, hv in CASES:
        bad += check_case(name, kind, nk, nv, hk, hv, 1, [0], 1, gen)
        bad += check_case(name, kind, nk, nv, hk, hv, 2, [2, 0], 3, gen)
    print(f"{'ALL OK' if not bad else f'{bad} FAILURES'}")
    if args.timing:
        timing()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
