# usage: python opcmp.py A.json B.json  -> per op (summed over layer types) ms/chunk A vs B
import json, sys
from collections import defaultdict
def load(p):
    d = json.load(open(p))
    ops = d["ops"]
    agg = defaultdict(float)
    # ops: {ltype: {op: {...}}} or list
    if isinstance(ops, dict):
        for lt, od in ops.items():
            for op, v in od.items():
                ms = v["us_per_chunk"] / 1000.0
                agg[op] += ms
    return d, agg
da, a = load(sys.argv[1]); db, b = load(sys.argv[2])
print(f"span/chunk: {da['span_ms']/da['nchunks']:.2f} -> {db['span_ms']/db['nchunks']:.2f} ms; kernels/chunk {da['kernels']/da['nchunks']:.0f} -> {db['kernels']/db['nchunks']:.0f}")
keys = sorted(set(a) | set(b), key=lambda k: -max(a.get(k, 0), b.get(k, 0)))
for k in keys:
    x, y = a.get(k, 0), b.get(k, 0)
    if max(x, y) < 0.05: continue
    print(f"  {k:32s} {x:8.3f} {y:8.3f} {y-x:+8.3f}")
