"""`python -m bench.spec_ident A.json B.json`: are two `bench spec` runs token-identical, with the same round counts?

Compares per draft length and prompt the output token hash / tokens and the verify-round count (runs locally, no torch).
"""
import json
import sys


def main(argv = None) -> int:
    a, b = (json.load(open(p)) for p in (argv or sys.argv[1:]))
    ok = True
    for ndt, ga in a["details"]["generate"].items():
        gb = b["details"]["generate"].get(ndt)
        if gb is None:
            continue
        pa, pb = ga["prompts"], gb["prompts"]
        names = pa.keys() if isinstance(pa, dict) else range(len(pa))
        same_tok = same_rounds = n = 0
        for k in names:
            xa, xb = pa[k], pb[k]
            ta = xa.get("tokens", xa.get("hash")); tb = xb.get("tokens", xb.get("hash"))
            same_tok += ta == tb
            same_rounds += xa.get("rounds") == xb.get("rounds")
            n += 1
        ra, rb = ga["summary"]["rounds"], gb["summary"]["rounds"]
        print(f"ndt {ndt}: tokens identical {same_tok}/{n}, per-prompt rounds identical {same_rounds}/{n}, "
              f"total rounds {ra} vs {rb}")
        ok &= same_tok == n and ra == rb
    print("IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
