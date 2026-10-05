"""Model loading (mirrors the production TabbyAPI config) and the deterministic token workload."""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DEFAULT_MODEL = os.environ.get("EXL3OPT_MODEL", "/models/Swift-1.5-Qwen3.8-27B-exl3-SC-4.50bpw")

# Production TabbyAPI: cache_mode 8,8, chunk_size 2048, draft_mode mtp, draft_num_tokens 4, vision offloaded
# (we never load the vision component: Model.from_config defaults to component="text").
CACHE_QUANT = "8,8"
CHUNK_SIZE = int(os.environ.get("EXL3OPT_CHUNK", "2048"))  # override only for chunk-size experiments
NUM_DRAFT_TOKENS = 4


@dataclass
class Loaded:
    model: object
    config: object
    cache: object
    tokenizer: object
    draft_model: object | None
    draft_cache: object | None
    args: argparse.Namespace
    load_time_s: float
    warmup_time_s: float = 0.0
    info: dict = field(default_factory = dict)


def load(
    model_dir: str = DEFAULT_MODEL,
    cache_size: int = 40960,
    mtp: bool = True,
    max_batch_size: int = 1,
    warmup: bool = True,
    quiet: bool = True,
) -> Loaded:
    """Load model + 8-bit quantized cache (+ MTP draft head) through exllamav3's own model_init."""
    import torch
    from exllamav3 import model_init

    parser = argparse.ArgumentParser()
    model_init.add_args(parser, add_draft_model_args = True, default_chunk_size = CHUNK_SIZE)
    argv = ["-m", model_dir, "-cs", str(cache_size), "-cq", CACHE_QUANT, "-chunk_size", str(CHUNK_SIZE),
            "-ambs", str(max_batch_size), "-nw"]
    if mtp:
        argv += ["--mtp", "-ndt", str(NUM_DRAFT_TOKENS)]
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(
        args, quiet = quiet, progress = not quiet
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    # Same warmup model_init would run (Triton compile, GEMM autotune, graph workspaces), timed separately
    if warmup:
        model.warmup(cache = cache, max_chunk_size = CHUNK_SIZE)
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    info = model_info(model, model_dir, cache_size, mtp, NUM_DRAFT_TOKENS if mtp else 0, max_batch_size, t1 - t0, t2 - t1)
    return Loaded(model, config, cache, tokenizer, draft_model, draft_cache, args, t1 - t0, t2 - t1, info)


def model_info(model, model_dir: str, cache_size: int, mtp: bool, ndt: int, slots: int, t_load: float,
               t_warm: float, max_history: int | None = None) -> dict:
    import torch
    bpw_layer, bpw_head, vram_bits = model.get_storage_info()
    return {
        "model_dir": model_dir,
        "cache_size": cache_size,
        "cache_quant": CACHE_QUANT,
        "chunk_size": CHUNK_SIZE,
        "mtp": mtp,
        "num_draft_tokens": ndt,
        "max_history": max_history if max_history is not None else ndt,
        "recurrent_slots": slots,
        "bpw_layer": round(bpw_layer, 3),
        "bpw_head": round(bpw_head, 3),
        "vram_gb_weights": round(vram_bits / 8 / 1024**3, 3),
        "vram_gb_allocated": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "load_time_s": round(t_load, 2),
        "warmup_time_s": round(t_warm, 2),
        "malloc_backend": torch.cuda.get_allocator_backend(),
    }


_workload = None


def workload_ids(tokenizer, needed: int):
    """Fixed token stream from the bundled public-domain text (repeated if needed). Returns [1, n] long."""
    global _workload
    import torch
    if _workload is None:
        text = (DATA / "workload.txt").read_text(encoding = "utf-8")
        _workload = tokenizer.encode(text)
    ids = _workload
    if ids.shape[-1] < needed:
        ids = ids.repeat(1, -(-needed // ids.shape[-1]))
    return ids


def load_prompts() -> list[dict]:
    import json
    return json.loads((DATA / "prompts.json").read_text())["prompts"]


def prompt_ids(tokenizer, prompt: dict):
    return tokenizer.hf_chat_template(
        messages = prompt["messages"],
        add_generation_prompt = True,
        enable_thinking = prompt.get("enable_thinking", False),
    )
