"""
Attention kernels that read the 8-bit quantized paged cache directly (exllamav3_ext/qattn):

- decode / MTP verify (q_len <= 16): flash-decoding with split ranges taken from the device-side
  sequence lengths, GQA siblings and query positions sharing every K/V byte, QK^T as u8 x s8
  IMMA on the raw cache bytes (q held as 16-bit fixed point, hi/lo int8 halves), PV as f16 MMA.

Enabled by default on compute capability 12.x (measured on the RTX 5090); other devices keep the
Triton kernels. EXL3_QATTN_DECODE=0 disables the decode kernels, =1 enables them on any sm_80+
device.
"""

import os
import torch

from ...ext import exllamav3_ext as ext
from ...util.tensor import g_tensor_cache

_env_decode = os.environ.get("EXL3_QATTN_DECODE", "")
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

