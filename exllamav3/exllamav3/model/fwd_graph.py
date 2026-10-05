from __future__ import annotations
import atexit
import os
import weakref
from collections import OrderedDict
import torch

"""
Model-level CUDA graph for small paged forward passes (bs1 decode, speculative verify windows):
everything after the token embedding, i.e. every block, the final norm and the LM head, replays
as ONE graph instead of launching per-layer BC graphs with eager norms and residual adds between
them. Each graph launch boundary costs the GPU ~2 us of idle time; a 64-layer model has ~320 of
them per forward (0.5-0.7 ms per step on the RTX 5090).

How:
- The BC classes (graph-captured attention / GDN / MLP blocks) detect an outer stream capture and
  launch their kernels directly into it (exllamav3_ext/graph.cuh, stream_is_capturing).
- Inputs that vary per step enter through static device buffers, refreshed before each replay by
  stream-ordered copies: the embedding output, the block table, the cache lengths and the RoPE
  positions (an alias of the cache lengths, or the generator's own position offsets). Recurrent
  slot indices are part of the key (their device copies are persistent).
- Everything the captured kernels bake in (shapes, block-table width, cache, recurrent mode, export
  requests) is part of the key. A key is captured on its third occurrence, after two eager calls
  have run every lazy setup (BC slot configuration, GEMM autotune).
- Only module types whose forward path is known to be capture-safe for these shapes take part
  (keyed on module classes, never on the model): TransformerBlock over Attention (BC path),
  GatedDeltaNet (BC split path), GatedMLP (BC path), RMSNorm and Linear. Anything else, or any
  forward parameter not on the allowlist below, runs the regular eager path.
- Outputs (logits, exported hidden states) are static tensors allocated outside the capture (shapes
  recorded on the last warmup call); the graph copies its results into them as its last nodes. They
  are valid until the next forward through the same graph, which is how the generator consumes them.
- No tensor allocated during the capture outlives it: everything the capture allocates is released
  inside the capture and becomes a free node of the graph. Under the cudaMallocAsync backend
  (TabbyAPI's cuda_malloc_async) any later free of a capture-time allocation makes torch print an
  "uncaptured free of a captured allocation" warning, e.g. when a graph is evicted or at exit.
- Bounded: at most MAX_GRAPHS graphs (LRU), each for at most MAX_ROWS rows; per-key bookkeeping of
  keys not (yet) captured is capped at MAX_KEYS entries.

EXL3_FWD_GRAPH=0 disables.
"""

fwd_graph_enable = os.environ.get("EXL3_FWD_GRAPH", "1") != "0"

WARMUP_CALLS = 2
MAX_GRAPHS = 8
MAX_ROWS = 16
MAX_KEYS = 256

# Forward parameters whose meaning the graph path handles. Any other key -> eager
_ALLOWED_KEYS = {
    "attn_mode", "block_table", "cache", "cache_seqlens", "positions", "position", "position_ids",
    "recurrent_states", "recurrent_slots", "recurrent_history", "indexed_embeddings", "pinned_staging",
    "export_state_norm_keys", "export_state_layers", "last_tokens_only", "dev_cache", "input_ids",
    "layer_instance", "inv_freq",
}


class _Entry:
    __slots__ = ("graph", "x", "block_table", "cache_seqlens", "positions", "y", "export_states", "keepalive", "cache_ref")


def _release(entry: _Entry):
    # All of the entry's tensors are regular (uncaptured) allocations; the graph only owns the
    # allocations it frees itself during replay
    entry.graph.reset()
    entry.keepalive = entry.export_states = entry.y = None


def _bounded_set(d: OrderedDict, key, value):
    d[key] = value
    d.move_to_end(key)
    while len(d) > MAX_KEYS:
        d.popitem(last = False)


def _spec(t: torch.Tensor):
    return tuple(t.shape), t.dtype


_instances = weakref.WeakSet()


@atexit.register
def _release_all():
    for fg in list(_instances):
        fg.reset()


class ForwardGraphs:

    def __init__(self, model):
        self.model = model
        self.graphs = OrderedDict()
        self.counts = OrderedDict()     # key -> eager calls seen (warmup)
        self.specs = OrderedDict()      # key -> output shapes/dtypes from the last warmup call
        self.failed = OrderedDict()     # key -> None (capture refused: eager)
        self.start = None        # index into fwd_modules where the graphed span begins
        self.eligible = None     # static module check, resolved on first use
        _instances.add(self)

    def reset(self):
        for e in self.graphs.values():
            _release(e)
        self.graphs.clear()
        self.counts.clear()
        self.specs.clear()
        self.failed.clear()
        self.start = None
        self.eligible = None

    # -------------------------------------------------------------------------------------------

    def _check_modules(self) -> bool:
        from ..modules import TransformerBlock, Attention, GatedDeltaNet, GatedMLP, RMSNorm, Linear, Embedding
        model = self.model
        if model.loaded_tp or model.config.layer_map:
            return False
        fm = model.fwd_modules
        if not fm or not isinstance(fm[0][0], Embedding):
            return False
        devices = set()
        for m, instance, _ in fm[1:]:
            if instance != 0:
                return False
            t = type(m)
            if t is TransformerBlock:
                if m.attn_hc or m.mlp_hc or m.attn_post_norm or m.mlp_post_norm:
                    return False
                if m.attn is not None:
                    if type(m.attn) is Attention:
                        if m.attn.qsa_indexer is not None or getattr(m.attn, "tp_reduce", False):
                            return False
                    elif type(m.attn) is GatedDeltaNet:
                        if not m.attn.bc_split or m.attn.bc is None:
                            return False
                    else:
                        return False
                if m.mlp is not None:
                    if type(m.mlp) is not GatedMLP or m.mlp.bc is None:
                        return False
                for n in ("attn_norm", "mlp_norm"):
                    sm = getattr(m, n, None)
                    if sm is not None and type(sm) is not RMSNorm:
                        return False
            elif t is RMSNorm or t is Linear:
                pass
            else:
                return False
            if m.device is None or torch.device(m.device).type != "cuda":
                return False
            devices.add(torch.device(m.device))
        if len(devices) != 1:
            return False
        self.start = 1
        return True

    def _key(self, x: torch.Tensor, params: dict):
        if not all(k in _ALLOWED_KEYS for k in params):
            return None
        if params.get("attn_mode") != "flash_attn" or params.get("indexed_embeddings"):
            return None
        if params.get("position_ids") is not None or params.get("inv_freq") is not None:
            return None
        if params.get("position", 0) != 0:
            return None
        bt, sl = params.get("block_table"), params.get("cache_seqlens")
        cache = params.get("cache")
        if bt is None or sl is None or cache is None:
            return None
        pos = params.get("positions")
        pos_mode = None if pos is None else ("alias" if pos is sl else (tuple(pos.shape), pos.dtype))
        bsz, seqlen = x.shape[:2]
        if bsz * seqlen > MAX_ROWS or bt.dim() != 2 or bt.shape[0] != bsz:
            return None
        rs = params.get("recurrent_states")
        slots = None
        if rs:
            slots = tuple(r.slot for r in rs)
            if params.get("recurrent_slots") is None:
                return None
        history = bool(params.get("recurrent_history"))
        replay = history and bool(rs) and bool(getattr(rs[0].cache, "recurrent_replay", False))
        ex_norm = params.get("export_state_norm_keys")
        ex_layers = params.get("export_state_layers")
        return (
            bsz, seqlen, x.dtype, bt.shape[1], id(cache), slots, history, replay, pos_mode,
            frozenset(ex_norm) if ex_norm else None,
            tuple(sorted(ex_layers)) if ex_layers else None,
            params.get("last_tokens_only"),
        )

    # -------------------------------------------------------------------------------------------

    def forward(self, x: torch.Tensor, params: dict):
        """
        Run the forward pass through a graph if possible. Returns the output, or None for the
        caller's eager path (which then runs from the start; nothing has been executed).
        """
        if not fwd_graph_enable:
            return None
        if self.eligible is None:
            self.eligible = self._check_modules()
        if not self.eligible:
            return None
        key = self._key(x, params)
        if key is None or key in self.failed:
            return None

        entry = self.graphs.get(key)
        if entry is not None and entry.cache_ref() is not params["cache"]:
            # A different cache object reusing a dead one's id: the graph bakes the old tensors
            _release(self.graphs.pop(key))
            entry = None
        if entry is None:
            n = self.counts.get(key, 0) + 1
            _bounded_set(self.counts, key, n)
            if n < WARMUP_CALLS:
                return None
            if n == WARMUP_CALLS or key not in self.specs:
                # Last warmup call: run eagerly here and record the output shapes, so the capture
                # can write into static outputs allocated outside the graph
                y = self._eager_rest(x, params, prologue = True)
                ex = params.get("export_states")
                _bounded_set(self.specs, key, (_spec(y), [_spec(t) for t in ex] if ex else None))
                return y

        # Eager prologue (embedding: host-side table, may stay on the CPU)
        model = self.model
        for module, instance, idx in model.fwd_modules[:self.start]:
            params["layer_instance"] = instance
            x = module.prepare_for_device(x, params)
            x = module.forward(x, params)
        first = model.fwd_modules[self.start][0]
        x = first.prepare_for_device(x, params)

        if entry is None:
            entry = self._capture(key, x, params, self.specs.pop(key))
            self.counts.pop(key, None)
            if entry is None:
                # Capture refused: finish this call eagerly from where the prologue left off
                return self._eager_rest(x, params)

        self.graphs.move_to_end(key)
        entry.x.copy_(x, non_blocking = True)
        bt, sl = params["block_table"], params["cache_seqlens"]
        entry.block_table.copy_(bt, non_blocking = bt.device.type == "cpu" and bt.is_pinned())
        entry.cache_seqlens.copy_(sl, non_blocking = sl.device.type == "cpu" and sl.is_pinned())
        if entry.positions is not None:
            ps = params["positions"]
            entry.positions.copy_(ps, non_blocking = ps.device.type == "cpu" and ps.is_pinned())
        entry.graph.replay()
        if entry.export_states is not None:
            params["export_states"] = list(entry.export_states)
        return entry.y

    def _eager_rest(self, x, params, prologue = False):
        y = x
        for module, instance, idx in self.model.fwd_modules[0 if prologue else self.start:]:
            params["layer_instance"] = instance
            if module.caps.get("logits_output") and (num := params.get("last_tokens_only")):
                y = y[..., -num:, :].contiguous()
            y = module.prepare_for_device(y, params)
            y = module.forward(y, params)
        return y

    def _capture_body(self, e: _Entry, cparams: dict, spec) -> str | None:
        # Runs under the capture. Every tensor allocated here must be released before returning
        # (own frame, so no local outlives the capture; errors are returned as text, so no
        # traceback carries capture-time tensors out of it): a capture-time allocation freed later
        # is an "uncaptured free" for the cudaMallocAsync backend, and invalid before the graph's
        # first launch
        try:
            y = self._eager_rest(e.x, cparams)
            ex = cparams.get("export_states") or []
            if _spec(y) != spec[0] or [_spec(t) for t in ex] != (spec[1] or []):
                return "output shapes differ from the warmup call"
            e.y.copy_(y)
            for i in range(len(ex)):
                e.export_states[i].copy_(ex[i])
            return None
        except Exception as ex:
            return repr(ex)
        finally:
            cparams.clear()

    def _capture(self, key, x, params, spec) -> _Entry | None:
        from ..util.tensor import get_for_device
        from ..cache import CacheLayer
        from ..modules import TransformerBlock, Attention
        device = x.device

        # The captured attention blocks must take their BC graph path (an eager fallback could
        # read host-side state): every attention module needs a built BC instance for this cache
        cache = params["cache"]
        for m, _, _ in self.model.fwd_modules[self.start:]:
            if type(m) is TransformerBlock and type(m.attn) is Attention:
                layer = cache if isinstance(cache, CacheLayer) else cache.layers[m.attn.layer_idx, 0]
                if not m.attn.bc_attn.get(id(layer)):
                    _bounded_set(self.failed, key, None)
                    return None

        e = _Entry()
        e.x = torch.empty_like(x)
        bt, sl = params["block_table"], params["cache_seqlens"]
        e.block_table = torch.empty(bt.shape, dtype = bt.dtype, device = device)
        e.cache_seqlens = torch.empty(sl.shape, dtype = sl.dtype, device = device)
        e.x.copy_(x)
        e.block_table.copy_(bt)
        e.cache_seqlens.copy_(sl)

        cparams = dict(params)
        cparams["block_table"] = e.block_table
        cparams["cache_seqlens"] = e.cache_seqlens
        pos = params.get("positions")
        e.positions = None
        if pos is sl:
            cparams["positions"] = e.cache_seqlens
        elif pos is not None:
            e.positions = torch.empty(pos.shape, dtype = pos.dtype, device = device)
            e.positions.copy_(pos)
            cparams["positions"] = e.positions
        cparams["dev_cache"] = {}
        cparams.pop("export_states", None)
        keepalive = []
        if params.get("recurrent_slots") is not None:
            # Persistent device copy (static per slot tuple); keep it alive with the graph
            keepalive.append(get_for_device(cparams, "recurrent_slots", device))
            keepalive.append(params["recurrent_slots"])

        # Static outputs, allocated before the capture (see the module docstring)
        (y_shape, y_dtype), ex_spec = spec
        e.y = torch.empty(y_shape, dtype = y_dtype, device = device)
        e.export_states = [torch.empty(sh, dtype = dt, device = device) for sh, dt in ex_spec] if ex_spec else None

        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                err = self._capture_body(e, cparams, spec)
        except Exception as ex:
            err = repr(ex)
        if err is not None:
            _bounded_set(self.failed, key, None)
            cparams.clear()
            g.reset()
            torch.cuda.synchronize(device)
            if os.environ.get("EXL3_FWD_GRAPH_DEBUG"):
                print(f" -- forward graph: capture failed for {key}: {err}")
            return None

        e.graph = g
        e.keepalive = keepalive
        e.cache_ref = weakref.ref(cache)
        self.graphs[key] = e
        while len(self.graphs) > MAX_GRAPHS:
            _release(self.graphs.popitem(last = False)[1])
        return e
