# exl3opt bench image: CUDA 13.2 devel toolchain + torch 2.11 (cu130) + exllamav3 runtime deps.
# exllamav3 itself is NOT installed: it is imported from the bind-mounted /workspace/exllamav3
# and its C++/CUDA extension is JIT-built by torch.utils.cpp_extension into /cache (a named
# volume), so source edits only recompile the touched translation units (ninja incremental).
FROM nvidia/cuda:13.2.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv git rsync curl ca-certificates \
        build-essential ninja-build less procps \
    && rm -rf /var/lib/apt/lists/*

# Profilers. nsys (timeline) works in the rootless container; ncu (HW counters) needs the host
# driver option NVreg_RestrictProfilingOnRootUsers=0 (currently RmProfilingAdminOnly=1).
RUN apt-get update && (apt-get install -y --no-install-recommends cuda-nsight-systems-13-2 cuda-nsight-compute-13-2 \
        || apt-get install -y --no-install-recommends nsight-systems-cli cuda-nsight-compute-13-2 || true) \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH UV_LINK_MODE=copy
RUN uv venv /opt/venv --python /usr/bin/python3.12 \
    && uv pip install --no-cache torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130 \
    && uv pip install --no-cache \
        "flash-linear-attention==0.5.2" "tokenizers>=0.21.1" "numpy>=2.1.0" rich typing_extensions \
        "safetensors>=0.3.2" ninja pillow pyyaml marisa_trie pydantic "llguidance>=1.7.0" \
        transformers nvtx pytest pandas tabulate

# Build only for the 5090 (sm_120). JIT extension cache lives on the /cache volume.
ENV TORCH_CUDA_ARCH_LIST=12.0 \
    MAX_JOBS=12 \
    TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
    TRITON_CACHE_DIR=/cache/triton \
    HF_HOME=/cache/hf \
    PYTHONPATH=/workspace/exllamav3:/workspace \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
CMD ["sleep", "infinity"]
