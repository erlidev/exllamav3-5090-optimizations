"""Token-id corpora for ninfer_bench (`--corpus`), so ninfer runs on exactly the ids our harness feeds exllamav3
(21-apples-to-apples-4bpw). Tokenizer and chat template come from the bench model (`EXL3OPT_MODEL`); no weights load.

`python -m bench.ninfer_corpus --out DIR [--ctx 32768] [--ctx-prompts 4]` writes, one whitespace-separated id file each:
- `workload_ids.txt`: the prefill workload (bench/data/workload.txt, as `model.workload_ids`, no BOS), for `-p N`;
- `spec_<name>.txt`: the 12 `bench spec` / full-suite e2e prompts (`spec_prompts.json`, chat formatted);
- `ctx<L>_<i>.txt`: the context-sweep prompts (`spec.context_prompt`: workload excerpt of L tokens + instruction i);
- `manifest.json`: file -> token count (ninfer's `-pg P,G` needs P = the file's length).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required = True)
    ap.add_argument("--ctx", default = "32768", help = "comma-separated context-sweep depths ('' = none)")
    ap.add_argument("--ctx-prompts", type = int, default = 4)
    args = ap.parse_args()

    from exllamav3 import Config, Tokenizer
    from .model import DEFAULT_MODEL, workload_ids, prompt_ids
    from . import spec as specmod

    tok = Tokenizer.from_config(Config.from_directory(DEFAULT_MODEL))
    out = Path(args.out)
    out.mkdir(parents = True, exist_ok = True)
    manifest = {"model_dir": DEFAULT_MODEL, "files": {}}

    def write(name: str, ids):
        ids = ids.view(-1).tolist()
        (out / name).write_text(" ".join(map(str, ids)) + "\n")
        manifest["files"][name] = len(ids)

    write("workload_ids.txt", workload_ids(tok, 0))
    prompts = json.loads(specmod.PROMPTS.read_text())["prompts"]
    for p in prompts:
        write(f"spec_{p['name']}.txt", prompt_ids(tok, p))
    for ctx in [int(x) for x in args.ctx.split(",") if x]:
        for i in range(args.ctx_prompts):
            write(f"ctx{ctx}_{i}.txt", specmod.context_prompt(tok, ctx, prompts, i))
    (out / "manifest.json").write_text(json.dumps(manifest, indent = 1) + "\n")
    print(json.dumps(manifest["files"]))


if __name__ == "__main__":
    main()
