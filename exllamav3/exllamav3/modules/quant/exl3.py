from __future__ import annotations
import torch
from ...model.config import Config
from .exl3_lib.quantize import frac_k, preapply_had_l, preapply_had_r, had_k, had_n
from ...ext import exllamav3_ext as ext
from ...util.tensor import g_tensor_cache
import os
from ...util import profile_opt
from . import exl3_int8

AUTO_RECONSTRUCT_THRESHOLD = 144
MAX_RECONSTRUCT_SLICE_N = 32768
RECONSTRUCT_SLICE_GRANULARITY_N = 128

no_fused_reconstruct = os.environ.get("EXL3_NO_FUSED_RECONSTRUCT", "0") != "0"
# Fused prefill GEMM epilogues (SwiGLU into gate/up); results are bit-identical either way. EXL3_PREFILL_EPI=0
# disables them
prefill_epi = os.environ.get("EXL3_PREFILL_EPI", "1") != "0"
# INT8 prefill GEMMs (sm_120, rows >= INT8_MIN_ROWS): see exl3_int8.py
INT8_MIN_ROWS = 1024
int8_swiglu = os.environ.get("EXL3_IGEMM_SWIGLU", "0") == "1"

class LinearEXL3:

    quant_type: str = "exl3"

    def __init__(
        self,
        config: Config | None,
        in_features: int,
        out_features: int,
        scale: torch.Tensor | None = None,
        su: torch.Tensor | None = None,
        sv: torch.Tensor | None = None,
        suh: torch.Tensor | None = None,
        svh: torch.Tensor | None = None,
        trellis: torch.Tensor | None = None,
        mcg: torch.Tensor | None = None,
        mul1: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        transformers_fix: bool = False,
        key: str | None = None
    ):
        assert scale is None, "scale is no longer used"
        assert su is not None or suh is not None, "either su (packed) or suh (unpacked) is required"
        assert sv is not None or svh is not None, "either sv (packed) or svh (unpacked) is required"
        assert trellis is not None, "trellis is required"
        if su is not None: assert su.dtype == torch.int16, "su is wrong datatype"
        if sv is not None: assert sv.dtype == torch.int16, "sv is wrong datatype"
        if suh is not None: assert suh.dtype == torch.half, "suh is wrong datatype"
        if svh is not None: assert svh.dtype == torch.half, "svh is wrong datatype"
        assert trellis.dtype == torch.int16, "trellis is wrong datatype"
        assert len(trellis.shape) == 3, "trellis must have dim = 3"

        if bias is not None and bias.dtype == torch.float: bias = bias.to(torch.half)

        # Not a Module subclass, so the config-or-NullConfig default doesn't apply here; TP imports pass
        # config=None and forward() reads config.infer_params
        if config is None:
            from ...model.config import NullConfig
            config = NullConfig()
        self.config = config
        self.transformers_fix = transformers_fix
        self.key = key

        # self.scale = scale.item()
        self.su = None
        self.sv = None
        self.suh = suh if suh is not None else self.unpack_bf(su)
        self.svh = svh if svh is not None else self.unpack_bf(sv)
        self.trellis = trellis
        # Bitrate from the tile width: 16 * K uint16 per tile, 16 * K + 8 for half-integer K (mul1 only)
        K = trellis.shape[-1] / 16
        self.K = int(K) if float(K).is_integer() else K
        self.frac = frac_k(self.K)
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.swap_device = None
        self.out_dtype = out_dtype
        self.default_out_dtype = out_dtype or torch.half

        self.mcg_tensor = mcg
        self.mul1_tensor = mul1
        self.mcg = self.mcg_tensor is not None
        self.mul1 = self.mul1_tensor is not None
        assert self.frac is None or self.mul1, f"{key}: half-integer bitrate {self.K} requires the mul1 codebook"

        self._fused_reconstruct = None
        self._int8_shape_ok = None
        self._kmix = {}
        self.bsz1_xh_args = (self.trellis.device, (1, self.in_features), self.out_dtype)
        # K is the bitrate (int, or float for the half-integer rates); the C++ side decomposes it
        self.bc = ext.BC_LinearEXL3(
            self.trellis,
            self.suh,
            self.svh,
            self.K,
            self.bias,
            self.mcg,
            self.mul1,
            g_tensor_cache.get(*self.bsz1_xh_args)
        )


    def unload(self):
        # g_tensor_cache.drop(*self.bsz1_xh_args)
        pass


    def get_tensors(self, key: str):
        return {
            f"{key}.{subkey}": tensor.contiguous()
            for subkey, tensor in [
                ("su", self.su),
                ("sv", self.sv),
                ("suh", self.suh),
                ("svh", self.svh),
                ("trellis", self.trellis),
                ("bias", self.bias),
                ("mcg", self.mcg_tensor),
                ("mul1", self.mul1_tensor),
            ] if tensor is not None
        }


    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:

        if "ovr" in params:
            ovr = params["ovr"]
            if self.key in ovr and ovr[self.key].inner is not self:
                return ovr[self.key].forward(x, params, out_dtype)

        # The EXL3 kernels read x as contiguous rows; a strided view (e.g. a head-group slice
        # of a wider tensor) would be silently misread as interleaved garbage. Producers are
        # responsible for contiguity (a silent copy here would hide a hot-path inefficiency
        # and break CUDA-graph address stability)
        assert x.is_contiguous(), f"LinearEXL3 {self.key}: non-contiguous input {tuple(x.shape)}"

        reconstruct = params.get("reconstruct")
        if not reconstruct:
            rows = x.numel() // x.shape[-1]
            if rows <= AUTO_RECONSTRUCT_THRESHOLD or self.config.infer_params.no_reconstruct:
                dtype = out_dtype or self.default_out_dtype
                return self.bc.run_alloc(x, self.out_features, dtype == torch.float)

        return self.reconstruct_hgemm(x, out_dtype)


    def unpack_bf(self, bitfield: torch.Tensor):
        # For some reason this operation causes a GPU assert on Transformers. Running on CPU seems to fix it
        device = bitfield.device
        if self.transformers_fix:
            bitfield = bitfield.cpu()

        # (Only used for full reconstruct and loading old models, not during inference)
        bitfield = bitfield.view(torch.uint16).to(torch.int)
        masks = (1 << torch.arange(16)).to(bitfield.device)
        expanded = (bitfield.unsqueeze(-1) & masks) > 0
        expanded = expanded.flatten()
        # NOT torch.where with CPU scalar tensors: that path misses the device guard when the
        # condition lives on a non-current device (observed on torch 2.11.0+cu130) — the kernel
        # launches on the current device's context, faults there, silently zero-fills the output
        # and leaves every other device in the process unusable. Map bool -> {-1, +1} arithmetically
        expanded = 1.0 - expanded.to(torch.float16) * 2.0
        return expanded.contiguous().to(device)


    def reconstruct_hgemm(self, x: torch.Tensor, out_dtype):

        shape = x.shape
        rows = x.numel() // shape[-1]
        out_shape = shape[:-1] + (self.out_features,)
        x = x.view(rows, self.in_features)
        y = torch.empty(out_shape, dtype = out_dtype or self.default_out_dtype, device = x.device)

        y_ = y.view(rows, self.out_features)

        # INT8 W8A8 path (sm_120, prefill-sized M, per the mixed-precision policy); falls through if not covered
        if self.int8_eligible(rows):
            xq, sa, wq, sw = self._int8_operands(x)
            if ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, y_, 1 if y.dtype == torch.float else 0, 0.0, -1):
                if self.bias is not None:
                    y += self.bias
                return y

        # Fused path: reconstruct emits ORIGINAL-basis weights (both Hadamards + sign
        # vectors folded into the memory-bound reconstruct kernel), so the gemm runs on the
        # raw input and the standalone input/output had_r_128 launches disappear (~14% of
        # long-chunk prefill GPU time). Requires 128-divisible dims (always true for EXL3
        # tensors: both sides are had-transformed at quant time)
        if self._fused_reconstruct is None:
            self._fused_reconstruct = (
                self.in_features % 128 == 0 and self.out_features % 128 == 0
                and not no_fused_reconstruct
            )

        # The fused kernel costs ~4x plain reconstruct (k*n-proportional) while the saved
        # had launches scale with rows*(k+n); breakeven is rows ~400-900 across shapes
        use_fused = self._fused_reconstruct and rows >= 1024

        if use_fused:
            xh = x
        else:
            xh = torch.empty_like(x)
            ext.had_r_128(x, xh, self.suh, None, 1.0)

        if self.out_features <= MAX_RECONSTRUCT_SLICE_N:
            w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
            if use_fused:
                ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
            else:
                self._reconstruct_inner(w, 0)
            ext.hgemm_recon(xh, w, y_)
        else:
            numel_ = self.in_features * MAX_RECONSTRUCT_SLICE_N
            w_ = torch.empty((numel_,), dtype = torch.half, device = self.trellis.device)
            for n_start in range(0, self.out_features, MAX_RECONSTRUCT_SLICE_N):
                n_end = min(n_start + MAX_RECONSTRUCT_SLICE_N, self.out_features)
                numel = self.in_features * (n_end - n_start)
                w = w_[:numel].view(self.in_features, n_end - n_start)
                if use_fused:
                    ext.reconstruct_had_slice(
                        w, self.trellis, self.suh, self.svh[n_start:], self.K, self.mcg, self.mul1, n_start)
                else:
                    self._reconstruct_inner(w, n_start)
                ext.hgemm_recon(xh, w, y_[:, n_start:n_end])

        if not use_fused:
            ext.had_r_128(y_, y_, None, self.svh, 1.0)

        if self.bias is not None:
            y += self.bias
        return y


    def epi_eligible(self, rows: int) -> bool:
        """True if a prefill GEMM of `rows` rows takes the fused original-basis reconstruct path with one
        whole-matrix weight, the precondition for the fused epilogues (forward_swiglu)"""
        if not prefill_epi or self.bias is not None or self.config.infer_params.no_reconstruct:
            return False
        if self._fused_reconstruct is None:
            self._fused_reconstruct = (
                self.in_features % 128 == 0 and self.out_features % 128 == 0
                and not no_fused_reconstruct
            )
        return self._fused_reconstruct and rows >= 1024 and self.out_features <= MAX_RECONSTRUCT_SLICE_N


    def int8_eligible(self, rows: int) -> bool:
        """True if a reconstruct-path GEMM of `rows` rows runs on the INT8 prefill path (exl3_int8.py)"""
        if rows < INT8_MIN_ROWS:
            return False
        if self._int8_shape_ok is None:
            self._int8_shape_ok = (
                self.in_features % 128 == 0 and self.out_features % 128 == 0 and
                self.out_features <= MAX_RECONSTRUCT_SLICE_N
            )
        return self._int8_shape_ok and exl3_int8.enabled(self.trellis.device) and exl3_int8.int8_for_key(self.key)


    def _int8_act_buffers(self, rows: int, dev):
        k = self.in_features
        xq = torch.empty((rows, k), dtype = torch.int8, device = dev)
        # scale rows padded to whole 128-row tiles (fragment-ordered block-scale layout, see igemm_layout.cuh)
        sa = torch.empty((k // 128, (rows + 127) // 128 * 128), dtype = torch.float, device = dev)
        return xq, sa


    def _int8_kmix(self, ref: LinearEXL3) -> torch.Tensor | None:
        """K-side mix for weights consumed with an activation quantized in ref's basis (shared activation
        quantization): kmix = (suh_self / suh_ref) / 128, None if ref's suh has zeros"""
        e = self._kmix.get(id(ref))
        if e is None or e[0] is not ref.suh:
            d = None
            if self.in_features == ref.in_features and bool((ref.suh != 0).all()):
                d = (self.suh.float() / ref.suh.float() / 128.0).contiguous()
                if not bool(torch.isfinite(d).all()):
                    d = None
            e = (ref.suh, d)
            self._kmix[id(ref)] = e
        return e[1]


    def _int8_weights(self, ref: LinearEXL3 | None = None):
        """INT8 weights (W_hat . H . diag(svh), per channel per 128-K block) with their fp32 scales; with ref (a sibling
        sharing the input), premultiplied along K so they consume an activation quantized in ref's basis"""
        k, n = self.in_features, self.out_features
        dev = self.trellis.device
        kmix = None
        if ref is not None and ref is not self:
            kmix = self._int8_kmix(ref)
            assert kmix is not None
        tag = 0 if kmix is None else id(ref)
        # Layer-major multi-chunk prefill: reuse this group's reconstruct (exl3_int8.weight_group_scope)
        wg = exl3_int8.weight_group
        w = wg.get(self, tag) if wg is not None else None
        if w is not None:
            return w
        wq = torch.empty((n, k), dtype = torch.int8, device = dev)
        sw = torch.empty((k // 128, n), dtype = torch.float, device = dev)
        ext.reconstruct_int8h(wq, sw, self.trellis, self.svh, self.K, self.mcg, self.mul1, 0, kmix)
        if wg is not None:
            wg.put(self, wq, sw, tag)
        return wq, sw


    def _int8_act(self, x2: torch.Tensor):
        """INT8 activations of x2 [rows, K] in this linear's basis (rotated, per token per 128-K block): emitted by
        the producer of x2 (exl3_int8.prequant, fusion NORM_Q8) or quantized here"""
        op = exl3_int8.lookup_act(x2, self)
        if op is not None:
            return op
        xq, sa = self._int8_act_buffers(x2.shape[0], x2.device)
        ext.int8_quant_act(x2, self.suh, xq, sa)
        return xq, sa


    def _int8_operands(self, x2: torch.Tensor):
        """INT8 activations (rotated basis, per token per 128-K block) and INT8 weights with their fp32 scales"""
        return *self._int8_act(x2), *self._int8_weights()


    def forward_int8_q(self, xq: torch.Tensor, sa: torch.Tensor, out_shape, out_dtype = None,
                       resid: torch.Tensor | None = None) -> torch.Tensor | None:
        """INT8 GEMM on an activation operand produced elsewhere (a fused producer, exl3_int8.FUSIONS) in this
        linear's basis; equals reconstruct_hgemm(x) for the x the operand was quantized from. With resid (fp32, no
        bias): resid += the product in the GEMM epilogue (fusion RESID_EPI; bit-identical to resid += y for an fp32
        y) and returns resid. None = not covered (nothing written)"""
        rows = xq.shape[0]
        wq, sw = self._int8_weights()
        if resid is not None:
            assert self.bias is None and resid.dtype == torch.float
            if not ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, resid.view(rows, self.out_features), 2, 0.0, -1):
                return None
            return resid
        y = torch.empty(out_shape, dtype = out_dtype or self.default_out_dtype, device = xq.device)
        if not ext.igemm_tma(xq, sa, wq, sw, None, None, None, None, y.view(rows, self.out_features),
                             1 if y.dtype == torch.float else 0, 0.0, -1):
            return None
        if self.bias is not None:
            y += self.bias
        return y


    def forward_swiglu_q8(self, up: LinearEXL3, x: torch.Tensor, act_limit: float, down: LinearEXL3):
        """silu(x @ W_self) * (x @ W_up) (self = gate) quantized to down's INT8 activation operand in the GEMM
        epilogue (fusion SWIGLU_Q8): (xq, sa) bit-identical to forward_swiglu() + down's int8_quant_act, or None if
        not covered. Requires int8_eligible(rows) on all three linears."""
        rows = x.numel() // x.shape[-1]
        x2 = x.view(rows, self.in_features)
        if not int8_group_on or not int8_shared_on or self.bias is not None or up.bias is not None:
            return None
        if self.out_features != up.out_features or down.in_features != self.out_features:
            return None
        ref = up if int8_shared_ref_last else self
        if any(l is not ref and l._int8_kmix(ref) is None for l in (self, up)):
            return None
        xq, sa = ref._int8_act(x2)
        wg, swg = self._int8_weights(ref)
        wu, swu = up._int8_weights(ref)
        dq, dsa = down._int8_act_buffers(rows, x.device)
        if not ext.igemm_grp_swiglu_q(xq, sa, wg, swg, wu, swu, dq, dsa, down.suh, act_limit, -1):
            return None
        return dq, dsa


    def _reconstruct_full_had(self) -> torch.Tensor:
        w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
        ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh, self.K, self.mcg, self.mul1, 0)
        return w


    def forward_swiglu(self, up: LinearEXL3, x: torch.Tensor, act_limit: float) -> torch.Tensor:
        """silu(x @ W_self) * (x @ W_up) in fp16 (self = gate) with SwiGLU in the GEMM epilogue when the kernel
        covers it; bit-identical to two fp16 reconstruct_hgemm calls + ext.silu_mul. Requires epi_eligible(rows)
        on both linears."""
        rows = x.numel() // x.shape[-1]
        x2 = x.view(rows, self.in_features)
        g8, u8 = self.int8_eligible(rows), up.int8_eligible(rows)
        if g8 or u8:
            z = torch.empty((rows, self.out_features), dtype = torch.half, device = x.device)
            # Sibling GEMMs (20-int8-gemm-efficiency): one activation quantization in the gate's basis + one GEMM with
            # SwiGLU in the epilogue (shared), or one multi-basis quantization + one two-segment launch + silu_mul
            if g8 and u8 and self.bias is None and up.bias is None:
                if int8_group_forward([self, up], x2, [z], act_limit = act_limit) is not None:
                    return z.view(x.shape[:-1] + (self.out_features,))
            # The fused INT8 SwiGLU kernel needs two activation operands (gate and up have different suh) and runs
            # slower than two plain INT8 GEMMs + silu_mul; EXL3_IGEMM_SWIGLU=1 enables it (experiments)
            if g8 and u8 and int8_swiglu and \
                    ext.igemm_tma(*self._int8_operands(x2), *up._int8_operands(x2), z, 3, act_limit, -1):
                return z.view(x.shape[:-1] + (self.out_features,))
            # mixed precision (policy) or not covered: each projection on its own path
            g = self.reconstruct_hgemm(x2, torch.half)
            u = up.reconstruct_hgemm(x2, torch.half)
            ext.silu_mul(g, u, z, act_limit)
            return z.view(x.shape[:-1] + (self.out_features,))
        wg = self._reconstruct_full_had()
        wu = up._reconstruct_full_had()
        z = torch.empty((rows, self.out_features), dtype = torch.half, device = x.device)
        if not ext.hgemm_tma_epi(x2, wg, wu, z, 3, act_limit):
            u = torch.empty_like(z)
            ext.hgemm_recon(x2, wg, z)
            ext.hgemm_recon(x2, wu, u)
            ext.silu_mul(z, u, z, act_limit)
        return z.view(x.shape[:-1] + (self.out_features,))


    def _reconstruct_inner(self, w: torch.Tensor, n_start: int):
        """Rotated-basis weight slice (in_features, w.shape[1]) from packed columns n_start.."""
        if n_start == 0 and w.shape[1] == self.out_features:
            ext.reconstruct(w, self.trellis, self.K, self.mcg, self.mul1)
        else:
            ext.reconstruct_slice(w, self.trellis, self.K, self.mcg, self.mul1, n_start)

    def get_inner_weight_tensor(self, n_offset: int = 0, n_features: int | None = None):
        w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.trellis.device)
        self._reconstruct_inner(w, 0)
        return w


    def get_weight_tensor(self):
        # suh = self.unpack_bf(self.su).unsqueeze(1)
        suh = self.unpack_bf(self.su).unsqueeze(1) if self.su else self.suh.unsqueeze(1)
        svh = self.unpack_bf(self.sv).unsqueeze(0) if self.sv else self.svh.unsqueeze(0)
        w = self.get_inner_weight_tensor()
        w = preapply_had_l(w, had_k)
        w *= suh
        w = preapply_had_r(w, had_n)
        w *= svh
        # w *= self.scale
        return w


    def get_bias_tensor(self) -> torch.Tensor | None:
        return self.bias


    # Swap tensors to CPU (to free some space while quantizing)
    def swap_cpu(self):
        if self.swap_device is not None:
            return
        self.swap_device = self.trellis.device
        if self.su is not None: self.su = self.su.cpu()
        if self.sv is not None: self.sv = self.sv.cpu()
        if self.suh is not None: self.suh = self.suh.cpu()
        if self.svh is not None: self.svh = self.svh.cpu()
        if self.trellis is not None: self.trellis = self.trellis.cpu()
        if self.bias is not None: self.bias = self.bias.cpu()


    def unswap_cpu(self):
        if self.swap_device is None:
            return
        if self.su is not None: self.su = self.su.to(self.swap_device)
        if self.sv is not None: self.sv = self.sv.to(self.swap_device)
        if self.suh is not None: self.suh = self.suh.to(self.swap_device)
        if self.svh is not None: self.svh = self.svh.to(self.swap_device)
        if self.trellis is not None: self.trellis = self.trellis.to(self.swap_device)
        if self.bias is not None: self.bias = self.bias.to(self.swap_device)
        self.swap_device = None


    def tp_export(self, plan, producer):
        return {
            "cls": LinearEXL3,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "suh": producer.send(self.suh),
            "svh": producer.send(self.svh),
            "trellis": producer.send(self.trellis),
            "bias": producer.send(self.bias),
            "mcg": producer.send(self.mcg_tensor),
            "mul1": producer.send(self.mul1_tensor),
            "out_dtype": self.out_dtype,
        }


    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        consumer = local_context["consumer"]
        device = local_context["device"]
        id_suh = exported["suh"]
        id_svh = exported["svh"]
        id_trellis = exported["trellis"]
        id_bias = exported["bias"]
        mcg = consumer.recv(exported["mcg"], cuda = True)
        mul1 = consumer.recv(exported["mul1"], cuda = True)

        if split is not None:
            split_out, first, last = split
        else:
            split_out, first, last = True, 0, exported["out_features"]

        if split_out:
            suh = consumer.recv(id_suh, cuda = True)
            svh = consumer.recv(id_svh, cuda = True, slice_dim = 0, first = first, last = last)
            trellis = consumer.recv(id_trellis, cuda = True, slice_dim = 1, first = first // 16, last = last // 16)
            bias = consumer.recv(id_bias, cuda = True, slice_dim = 0, first = first, last = last)
            in_features = exported["in_features"]
            out_features = last - first
        else:
            suh = consumer.recv(id_suh, cuda = True, slice_dim = 0, first = first, last = last)
            svh = consumer.recv(id_svh, cuda = True)
            trellis = consumer.recv(id_trellis, cuda = True, slice_dim = 0, first = first // 16, last = last // 16)
            bias = consumer.recv(id_bias, cuda = True) if first == 0 else None
            in_features = last - first
            out_features = exported["out_features"]

        module = LinearEXL3(
            config = None,
            in_features = in_features,
            out_features = out_features,
            scale = None,
            su = None,
            sv = None,
            suh = suh,
            svh = svh,
            trellis = trellis,
            mcg = mcg,
            mul1 = mul1,
            bias = bias,
            out_dtype = exported["out_dtype"],
        )
        return module


    @staticmethod
    def tp_import_split_3(local_context, exported, plan, split_0, split_1, split_2, dbg = False):
        return LinearEXL3.tp_import_split_n(local_context, exported, plan, [split_0, split_1, split_2], dbg)


    @staticmethod
    def tp_import_split_n(local_context, exported, plan, splits, dbg = False):
        consumer = local_context["consumer"]
        device = local_context["device"]
        id_suh = exported["suh"]
        id_svh = exported["svh"]
        id_trellis = exported["trellis"]
        id_bias = exported["bias"]
        mcg = consumer.recv(exported["mcg"], cuda = True)
        mul1 = consumer.recv(exported["mul1"], cuda = True)

        svh_ = []
        trellis_ = []
        bias_ = []
        in_features = 0
        out_features = 0

        for split in splits:
            assert split is not None
            split_out, first, last = split
            assert split_out

            suh = consumer.recv(id_suh, cuda = True)
            svh = consumer.recv(id_svh, cuda = True, slice_dim = 0, first = first, last = last)
            trellis = consumer.recv(id_trellis, cuda = True, slice_dim = 1, first = first // 16, last = last // 16)
            bias = consumer.recv(id_bias, cuda = True, slice_dim = 0, first = first, last = last)
            in_features = exported["in_features"]
            out_features += last - first
            svh_.append(svh)
            trellis_.append(trellis)
            bias_.append(bias)

        svh = torch.cat(svh_, dim = 0)
        trellis = torch.cat(trellis_, dim = 1)
        bias = torch.cat(bias_, dim = 0) if bias_[0] is not None else None

        module = LinearEXL3(
            config = None,
            in_features = in_features,
            out_features = out_features,
            scale = None,
            su = None,
            sv = None,
            suh = suh,
            svh = svh,
            trellis = trellis,
            mcg = mcg,
            mul1 = mul1,
            bias = bias,
            out_dtype = exported["out_dtype"],
        )
        return module


# ---------------------------------------------------------------------------------------------------------------
# Sibling INT8 GEMMs (fork note 20-int8-gemm-efficiency): projections that read the same input run as ONE grouped GEMM
# launch (ext.igemm_grp) on sm_12x: MLP gate/up always (one GEMM with SwiGLU in the epilogue when shared), other
# sibling sets (q/k/v, GDN qkv/z) when one launch needs fewer tile waves than separate ones (_group_saves_waves).
#   EXL3_IGEMM_GROUP=0   off (each projection quantizes its input and runs its own GEMM, as before)
#   EXL3_IGEMM_SHARED    1 (default) = one activation quantization in the first sibling's basis; the other siblings'
#                        weights absorb the basis change along K at rebuild time (H diag(suh_s / suh_ref) H, exact in
#                        real arithmetic, not bit-identical: emulated / measured KL vs FP16 within noise of the
#                        per-projection INT8 path). Gate/up then take one GEMM with SwiGLU in the epilogue.
#                        0 = exact grouping: one multi-basis quantization (x read once, one INT8 operand per
#                        sibling) + one launch, bit-identical to separate projections (gate/up + silu_mul).

int8_group_on = os.environ.get("EXL3_IGEMM_GROUP", "1") != "0"
int8_shared_on = os.environ.get("EXL3_IGEMM_SHARED", "1") != "0"
# experiments (numerics noise baseline): which sibling's basis the shared quantization uses, first (default) or last
int8_shared_ref_last = os.environ.get("EXL3_IGEMM_SHARED_REF", "first") == "last"


_sm_count: dict = {}


def _group_saves_waves(rows: int, ns: list[int], dev) -> bool:
    """A plain (non-SwiGLU) sibling group pays only where one launch fills the GPU better than separate launches: the
    grouped GEMM's per-tile efficiency is slightly below the v1 kernel's, and a shared operand costs extra rebuild
    work. True if the grouped launch needs fewer 128 x 128 tile waves than the separate ones (e.g. attention k / v
    with 1024 columns fill under one wave on their own)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _sm_count.get(idx)
    if sms is None:
        sms = _sm_count[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    mt = (rows + 127) // 128
    ctas = [mt * (n // 128) for n in ns]
    return -(-sum(ctas) // sms) < sum(-(-c // sms) for c in ctas)


def int8_group_forward(inners: list, x2: torch.Tensor, outs: list, act_limit: float | None = None):
    """Run sibling LinearEXL3s (same input x2 [rows, K], each int8_eligible(rows), no bias) as one grouped INT8 GEMM.
    outs: one preallocated [rows, N_i] output per sibling (fp16 or fp32), or, with act_limit (gate, up), one fp16
    [rows, N] output for silu(gate) * up. Returns outs, or None if not covered (outs untouched; the caller runs the
    projections separately)."""
    if not int8_group_on or len(inners) < 2 or len(inners) > 4:
        return None
    swiglu = act_limit is not None
    ref = inners[-1] if int8_shared_ref_last else inners[0]
    shared = int8_shared_on and all(l is ref or l._int8_kmix(ref) is not None for l in inners)
    if not (swiglu and shared) and not _group_saves_waves(x2.shape[0], [l.out_features for l in inners], x2.device):
        return None

    if shared:
        # one activation operand in ref's basis; the other siblings' weights premultiplied along K
        xq, sa = ref._int8_act(x2)
        xqs, sas = [xq] * len(inners), [sa] * len(inners)
        ws = [l._int8_weights(ref) for l in inners]
    else:
        # exact: one multi-basis quantization, each sibling its own operand and weights
        bufs = [exl3_int8.lookup_act(x2, l) for l in inners]
        todo = [i for i, b in enumerate(bufs) if b is None]
        for i in todo:
            bufs[i] = inners[i]._int8_act_buffers(x2.shape[0], x2.device)
        if todo:
            ext.int8_quant_act_multi(x2, [inners[i].suh for i in todo], [bufs[i][0] for i in todo],
                                     [bufs[i][1] for i in todo])
        xqs, sas = [b[0] for b in bufs], [b[1] for b in bufs]
        ws = [l._int8_weights() for l in inners]
    wqs, sws = [w[0] for w in ws], [w[1] for w in ws]

    if swiglu and shared:
        # gate + up of the same output columns in one CTA, SwiGLU in registers
        ok = ext.igemm_grp(xqs[:1], sas[:1], wqs[:1], sws[:1], wqs[1:], sws[1:], outs, [3], act_limit, -1)
        return outs if ok else None
    if swiglu:
        z = outs[0]
        gu = [torch.empty_like(z), torch.empty_like(z)]
        if not ext.igemm_grp(xqs, sas, wqs, sws, wqs, sws, gu, [0, 0], 0.0, -1):
            return None
        ext.silu_mul(gu[0], gu[1], z, act_limit)
        return outs
    epis = [1 if o.dtype == torch.float else 0 for o in outs]
    ok = ext.igemm_grp(xqs, sas, wqs, sws, wqs, sws, outs, epis, 0.0, -1)
    return outs if ok else None
