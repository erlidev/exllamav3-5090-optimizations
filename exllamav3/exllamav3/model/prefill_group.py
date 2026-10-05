from __future__ import annotations
import os
import torch
from ..cache.recurrent_util import advance_recurrent_states
from ..modules.quant import exl3_int8

"""
Layer-major multi-chunk prefill: each module runs over a group of G consecutive prefill chunks before the next
module starts, instead of each chunk running through the whole model. The INT8 prefill path rebuilds every linear's
weights from the trellis once per chunk (reconstruct_int8h, ~11% of chunk-2048 prefill time); inside a group each
linear rebuilds once and reuses the weights for the group's later chunks (exl3_int8.weight_group_scope).

Bit-identical to running the chunks one by one through the model (same chunk size), because every chunk sees exactly
the inputs and state it would have seen:
- a module processes the group's chunks in order, so chunk g's attention reads the K/V that chunks < g wrote to the
  cache at this layer, and a recurrent layer (GDN) reads the state chunk g - 1 left in its slot at this layer;
- every chunk has its own parameter dict, prepared as for a separate forward (attention metadata, cache lengths,
  RoPE, export requests), and the recurrent states' host-side position is set to the chunk's start around each of its
  module calls; positions advance per chunk at the end, in order;
- linears are row-independent and the rebuilt weights are a deterministic function of the trellis.

Only module types whose forward depends on nothing but (chunk input, chunk params, per-layer cache/state) take part
(keyed on module classes, never on the model); any other module type, tensor-parallel or layer-mapped loading,
CPU-hosted experts or prefetching embeddings make the group size 1 (the regular per-chunk path).

Activation memory: G chunk hidden states live at once (G x chunk x hidden), plus at most WCACHE_BUDGET bytes of rebuilt
weights of the current module (one transformer block's linears).

Environment:
  EXL3_PREFILL_GROUP          chunks per group (1 = off, the regular per-chunk prefill). Unset = DEFAULT_GROUP where
                              the INT8 prefill path is on (compute capability 12.x, see exl3_int8.py), else 1
  EXL3_PREFILL_GROUP_BUSY     group size the generator uses while other jobs are decoding (each group is one
                              generator iteration, which delays their next token). Unset = DEFAULT_GROUP_BUSY
  EXL3_PREFILL_GROUP_WCACHE_MB  budget for the rebuilt weights of one module (default 1024)
"""

DEFAULT_GROUP = 4
DEFAULT_GROUP_BUSY = 1
WCACHE_BUDGET = int(os.environ.get("EXL3_PREFILL_GROUP_WCACHE_MB", "1024")) << 20


def _env_int(name: str) -> int | None:
    e = os.environ.get(name)
    if e is None or not e.strip():
        return None
    return max(1, int(e))


def eligible(model) -> bool:
    """Static module-type check (cached on the model)"""
    ok = model.__dict__.get("_prefill_group_ok")
    if ok is None:
        ok = model.__dict__["_prefill_group_ok"] = _check_modules(model)
    return ok


def _check_modules(model) -> bool:
    from ..modules import (TransformerBlock, Attention, GatedDeltaNet, GatedMLP, MLP, RMSNorm, LayerNorm, Linear,
                           Embedding)
    if model.loaded_tp or model.config.layer_map or not model.fwd_modules:
        return False
    if getattr(model.config, "moe_cpu_hosts", None) or model._get_prefetch_layers:
        return False
    for m, instance, _ in model.fwd_modules:
        t = type(m)
        if t is TransformerBlock:
            if m.attn_hc or m.mlp_hc:
                return False
            if m.attn is not None:
                if type(m.attn) is Attention:
                    if m.attn.qsa_indexer is not None:
                        return False
                elif type(m.attn) is not GatedDeltaNet:
                    return False
            if m.mlp is not None and type(m.mlp) not in (GatedMLP, MLP):
                return False
            for n in ("attn_norm", "mlp_norm", "attn_post_norm", "mlp_post_norm"):
                sm = getattr(m, n, None)
                if sm is not None and type(sm) not in (RMSNorm, LayerNorm):
                    return False
        elif t not in (Embedding, RMSNorm, LayerNorm, Linear):
            return False
    return True


def group_size(model, busy: bool = False) -> int:
    """Effective number of chunks per layer-major group for this model (1 = regular per-chunk prefill)"""
    g = _env_int("EXL3_PREFILL_GROUP")
    if g is None:
        # Default only where prefill rebuilds INT8 weights per chunk (compute capability 12.x, EXL3_PREFILL_INT8 on)
        dev = model.output_device if model.output_device is not None else \
            (model.active_devices[0] if model.active_devices else None)
        g = DEFAULT_GROUP if dev is not None and exl3_int8.enabled(torch.device(dev)) else 1
    if busy:
        b = _env_int("EXL3_PREFILL_GROUP_BUSY")
        g = min(g, b if b is not None else DEFAULT_GROUP_BUSY)
    if g > 1 and not eligible(model):
        g = 1
    return g


@torch.inference_mode()
def run(model, chunks: list[tuple[torch.Tensor, dict]], forward: bool = False) -> list:
    """
    Layer-major prefill of consecutive chunks [(input_ids, params), ...] of the same sequence(s), each params dict as
    for its own Model.prefill / Model.forward call. forward = False: stops at the last cache-writing module like
    Model.prefill (returns Nones); True: full forward like Model.forward (returns each chunk's output; honors
    last_tokens_only and export requests per chunk).
    """
    # Recurrent states: the same objects across the chunks (pass them in every chunk's params); each chunk starts
    # where the previous one ends
    states, pos0 = [], []

    def collect(p):
        for r in p.get("recurrent_states") or []:
            if r is not None and all(r is not s for s in states):
                states.append(r)
                pos0.append(r.position)

    def set_pos(offset: int):
        for r, p0 in zip(states, pos0):
            r.position = p0 + offset

    offsets, off = [], 0
    for ids, _ in chunks:
        offsets.append(off)
        off += ids.shape[-1]

    xs, ps = [], []
    for (ids, p), o in zip(chunks, offsets):
        collect(p)
        set_pos(o)
        xs.append(model.prepare_inputs(ids, p))
        collect(p)
        ps.append(p)

    last_kv = model.last_kv_module_idx_instance
    for module, instance, idx in model.fwd_modules:
        pf = not forward and (idx, instance) == last_kv
        is_logits = forward and module.caps.get("logits_output")
        with exl3_int8.weight_group_scope(WCACHE_BUDGET):
            for g, (x, p) in enumerate(zip(xs, ps)):
                set_pos(offsets[g])
                p["layer_instance"] = instance
                if not forward:
                    p["prefill"] = pf
                elif is_logits and (num := p.get("last_tokens_only")):
                    x = x[..., -num:, :].contiguous()
                x = module.prepare_for_device(x, p)
                xs[g] = module.forward(x, p)
        if pf:
            break

    set_pos(0)
    for (ids, p) in chunks:
        if not forward:
            p.pop("prefill", None)
        advance_recurrent_states(ids, p, model)
    return xs if forward else [None] * len(chunks)
