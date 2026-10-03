"""VRAM headroom with the production config (153,600-token 8-bit cache, MTP draft), after an 8k prefill, and the size
of all INT8 prefill weights (07 §4). `python -m bench.vram_check`"""
import json, torch
from bench.model import load
from bench.measure import prefill_pass
from bench.kernels import _find_linears
L = load(cache_size = 153600, mtp = True)
prefill_pass(L, 8192, [8192])
torch.cuda.synchronize()
free, total = torch.cuda.mem_get_info()
lins = [l for l in _find_linears(L.model).values() if getattr(l, "inner", None) is not None and hasattr(l.inner, "trellis")]
int8_bytes = sum(l.in_features * l.out_features for l in lins if l.out_features <= 32768 and "lm_head" not in l.key)
print("VRAM " + json.dumps({
    "total_gb": round(total / 1024**3, 2), "free_gb": round(free / 1024**3, 2),
    "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
    "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
    "int8_weights_all_linears_gb": round(int8_bytes / 1024**3, 2), "n_linears": len(lins)}))
