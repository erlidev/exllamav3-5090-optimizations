import torch
from exllamav3.ext import exllamav3_ext as ext
from bench.igemm_test import timeit
from bench.fusion_test import act_buffers, rand_suh
M, dim = 2048, 5120
x = torch.randn((M, dim), device="cuda")
r = torch.randn((M, dim), device="cuda")
w = torch.ones(dim, device="cuda").bfloat16()
y = torch.empty((M, dim), dtype=torch.half, device="cuda")
suh = rand_suh(dim)
q, sa = act_buffers(M, dim)
# big buffers to flush L2 between calls
flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
def T(f, name):
    def g():
        flush.zero_()
        f()
    tf = timeit(lambda: flush.zero_(), 0.5)
    t = timeit(g, 0.5) - tf
    print(f"{name:40s} {t:7.1f} us (cold L2)   hot {timeit(f, 0.5):7.1f} us")
T(lambda: ext.rms_norm(x, w, y, 1e-6, 0.0, 1.0, False, False), "rms_norm")
T(lambda: ext.rms_norm_res_in(x, w, y, r, 1e-6, 0.0, 1.0), "rms_norm_res_in")
T(lambda: ext.int8_quant_act(y, suh, q, sa), "quant")
T(lambda: ext.rms_norm_q8(x, w, y, None, 1e-6, 0.0, 1.0, [suh], [q], [sa]), "q8 plain +y")
T(lambda: ext.rms_norm_q8(x, w, None, None, 1e-6, 0.0, 1.0, [suh], [q], [sa]), "q8 plain no y")
T(lambda: ext.rms_norm_q8(x, w, y, r, 1e-6, 0.0, 1.0, [suh], [q], [sa]), "q8 res +y")
T(lambda: ext.rms_norm_q8(x, w, None, r, 1e-6, 0.0, 1.0, [suh], [q], [sa]), "q8 res no y")
q2, sa2 = act_buffers(M, dim)
T(lambda: ext.rms_norm_q8(x, w, y, None, 1e-6, 0.0, 1.0, [suh, suh], [q, q2], [sa, sa2]), "q8 plain +y 2 bases")
T(lambda: ext.int8_quant_act_multi(y, [suh, suh], [q, q2], [sa, sa2]), "quant multi 2")
