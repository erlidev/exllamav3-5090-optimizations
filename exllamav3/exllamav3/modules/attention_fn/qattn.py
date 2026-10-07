"""
Attention kernels that read the 8-bit quantized paged cache directly (exllamav3_ext/qattn):

- decode / MTP verify (q_len <= 16): flash-decoding with split ranges taken from the device-side
  sequence lengths, GQA siblings and query positions sharing every K/V byte, QK^T as u8 x s8
  IMMA on the raw cache bytes (q held as 16-bit fixed point, hi/lo int8 halves), PV as f16 MMA.

- causal prefill (chunked; the chunk's K/V already appended): 64 query rows of one head per CTA,
  QK^T as s8 x u8 IMMA (q as 16-bit fixed point, hi/lo halves) on the raw cache bytes, PV as f16
  MMA with fp32 accumulation, no dequantized copy of the cache window.

Enabled by default on compute capability 12.x (measured on the RTX 5090); other devices keep the
Triton kernels. EXL3_QATTN_DECODE=0 / EXL3_QATTN_PREFILL=0 disable the decode / prefill kernels,
=1 enables them on any sm_80+ device.

The prefill path uses the v2 kernel (qattn_prefill_v2.cu: 8 warps per 64 rows, V dequantized once
per tile into shared memory; bit-identical results) for head_dim 256 by default on 12.x;
EXL3_QATTN_PF_V2=0 keeps the v1 kernel, =1 enables v2 wherever the qattn prefill runs.
Where the key range is split (long contexts) it runs the v3 kernel instead (qattn_prefill_v3.cu: 128 rows
per CTA, 8 warps x 16 rows over the whole head dim; bit-identical results); EXL3_QATTN_PF_V3=0 disables it,
=1 enables it wherever the qattn prefill runs. EXL3_QATTN_PF_Q8=row|g32|0 (numerics option, 22 §4; default row since 22 §7): q as one
int8 per row / per (row, 32-group) instead of 16-bit fixed point, one IMMA per 32 keys x 32 dims instead of
two (v3 kernel at every length).
"""

import os
import torch

from ...ext import exllamav3_ext as ext
from ...util.tensor import g_tensor_cache

_env_decode = os.environ.get("EXL3_QATTN_DECODE", "")
_env_prefill = os.environ.get("EXL3_QATTN_PREFILL", "")
_env_pf_v2 = os.environ.get("EXL3_QATTN_PF_V2", "")
_env_pf_v3 = os.environ.get("EXL3_QATTN_PF_V3", "")
# Default "row" (22 §7: no acceptance/quality loss vs exact-path yardsticks); EXL3_QATTN_PF_Q8=0 restores exact q
_env_pf_q8 = os.environ.get("EXL3_QATTN_PF_Q8", "row").lower() or "row"
assert _env_pf_q8 in ("", "0", "row", "g32"), "EXL3_QATTN_PF_Q8 must be row, g32 or 0"
# Numerics experiments only: 1 = single int8 q instead of hi/lo, 2 = f16-accumulate PV, 3 = both
_pf_mode = int(os.environ.get("EXL3_QATTN_PF_MODE", "0") or "0")
# Bound on the split-KV partial buffers of one prefill call (fp32 partial o for every split)
_pf_max_partial_bytes = 128 * 1024 * 1024
_cc = {}


def _capability(device) -> tuple:
    idx = device.index if hasattr(device, "index") else device
    if idx is None:
        idx = torch.cuda.current_device()
    if idx not in _cc:
        _cc[idx] = torch.cuda.get_device_capability(idx)
    return _cc[idx]


def _enabled(env: str, device) -> bool:
    if env == "0":
        return False
    major, minor = _capability(device)
    if env == "1":
        return major >= 8
    return major == 12


def decode_enabled(device) -> bool:
    return _enabled(_env_decode, device)


def prefill_enabled(device) -> bool:
    return _enabled(_env_prefill, device)


def prefill_v2_enabled(device) -> bool:
    return _enabled(_env_pf_v2, device)


def prefill_v3_enabled(device) -> bool:
    return _enabled(_env_pf_v3, device)


def prefill_mode(device) -> int:
    """ext.qattn_prefill mode bits: 1 int8 q, 2 f16-acc PV (EXL3_QATTN_PF_MODE experiments, v1), 4 v2, 8 v3,
    16 int8 q per (row, group)"""
    if _pf_mode:
        return _pf_mode
    mode = 4 if prefill_v2_enabled(device) else 0
    if prefill_v3_enabled(device):
        mode |= 8
        q8 = _env_pf_q8
        if q8 == "row":
            mode |= 1
        elif q8 == "g32":
            mode |= 1 | 16
    return mode


def decode_eligible(
    device,
    head_dim: int,
    v_head_dim: int,
    n_q: int,
    n_kv: int,
    q_len: int,
    k_bits: int,
    v_bits: int,
    window: bool,
    softcap: float,
    sinks,
) -> bool:
    return (
        decode_enabled(device) and
        k_bits == 8 and v_bits == 8 and
        v_head_dim == head_dim and
        not window and not softcap and sinks is None and
        ext.qattn_decode_supported(head_dim, n_q, n_kv, q_len)
    )


def decode_geometry(device, bsz: int, q_len: int, n_q: int, n_kv: int, head_dim: int) -> tuple:
    """(splits cap, partial_o floats, partial_ml floats)"""
    idx = device.index if hasattr(device, "index") else device
    cap, n_o, n_ml = ext.qattn_decode_geometry(bsz, q_len, n_q, n_kv, head_dim, idx)
    return cap, n_o, n_ml


def qattn_decode(
    q: torch.Tensor,
    qk: torch.Tensor,
    sk: torch.Tensor,
    qv: torch.Tensor,
    sv: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    sm_scale: float,
    causal: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eager decode attention over the packed cache; the q_len new tokens must already be in it
    (cache_seqlens counts the keys before them)."""
    bsz, q_len, n_q, hd = q.shape
    n_kv = sk.shape[-1] * 32 // hd
    cap, n_o, n_ml = decode_geometry(q.device, bsz, q_len, n_q, n_kv, hd)
    po = g_tensor_cache.get_bucketed(q.device, n_o, torch.float, "qattn_po")
    pml = g_tensor_cache.get_bucketed(q.device, n_ml, torch.float, "qattn_ml")
    q = q.contiguous()
    if out is None:
        out = torch.empty_like(q)
    ext.qattn_decode(q, qk, qv, sk, sv, block_table, cache_seqlens, po, pml, out, float(sm_scale), bool(causal), cap)
    return out


def prefill_eligible(
    device,
    head_dim: int,
    n_q: int,
    n_kv: int,
    k_bits: int,
    v_bits: int,
    window: bool,
    softcap: float,
    sinks,
    causal: bool,
) -> bool:
    return (
        prefill_enabled(device) and
        causal and
        k_bits == 8 and v_bits == 8 and
        not window and not softcap and sinks is None and
        ext.qattn_prefill_supported(head_dim, n_q, n_kv)
    )


def qattn_prefill(
    q: torch.Tensor,
    qk: torch.Tensor,
    sk: torch.Tensor,
    qv: torch.Tensor,
    sv: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    sm_scale: float,
    out: torch.Tensor | None = None,
    max_kv_len: int | None = None,
) -> torch.Tensor:
    """Causal prefill attention over the packed cache; the chunk's K/V must already be in it
    (cache_seqlens counts the keys before the chunk)."""
    bsz, q_len, n_q, hd = q.shape
    q = q.contiguous()
    if out is None:
        out = torch.empty_like(q)
    max_k = block_table.shape[1] * 256
    if max_kv_len is not None:
        max_k = min(max_k, max_kv_len + q_len)
    idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    splits = ext.qattn_prefill_splits(bsz, q_len, n_q, max_k, idx)
    while splits > 1 and splits * bsz * q_len * n_q * hd * 4 > _pf_max_partial_bytes:
        splits -= 1
    po = pml = None
    if splits > 1:
        po = g_tensor_cache.get_bucketed(q.device, splits * bsz * q_len * n_q * hd, torch.float, "qattn_pf_po")
        pml = g_tensor_cache.get_bucketed(q.device, splits * bsz * q_len * n_q * 2, torch.float, "qattn_pf_ml")
    mode = prefill_mode(q.device)
    ext.qattn_prefill(q, qk, qv, sk, sv, block_table, cache_seqlens, out, float(sm_scale), splits, mode, po, pml)
    return out
