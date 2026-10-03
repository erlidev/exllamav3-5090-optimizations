#!/bin/bash
# INT8 prefill validation batch (docs/research/06-int8-prefill.md); run from /workspace in the bench container.
# Writes results/prefill_ab/int8_*.jsonl, results/numerics/*int8_eval*, results/scratch/int8_val_*.log
set -x
P=results/numerics/20261003T113616Z_int8_policy
mkdir -p results/prefill_ab results/scratch
POLICY_PREFIX=$P python -m bench.int8_eval --policies "all;l5=@;l9=@;l19=@;l30=@" --offs 0,40000,80000,120000 --tag policies \
    > results/scratch/int8_val_eval.log 2>&1 || true
python -m bench correctness --strict --tag int8-final > results/scratch/int8_val_corr.log 2>&1
python -m bench.chunk_numerics --chunks 2048 --int8-ab --context 8192,16384 --tail 256 > results/scratch/int8_val_cn256.log 2>&1
python -m bench.chunk_numerics --chunks 2048 --int8-ab --context 8192 --tail 2048 > results/scratch/int8_val_cn2048.log 2>&1
python -m bench.int8_gen --contexts 4096,16384 > results/scratch/int8_val_gen.log 2>&1
bash bench/prefill_ab.sh results/prefill_ab/int8_policy_ab.jsonl 2048,8192,32768 2 3 \
    "EXL3_PREFILL_INT8=0" "EXL3_PREFILL_INT8=1" "EXL3_PREFILL_INT8_POLICY=${P}_l9.json" "EXL3_PREFILL_INT8_POLICY=${P}_l19.json"
bash bench/prefill_ab.sh results/prefill_ab/int8_128k_ab.jsonl 131072 1 2 "EXL3_PREFILL_INT8=0" "EXL3_PREFILL_INT8=1" "EXL3_PREFILL_INT8_POLICY=${P}_l9.json"
bash bench/prefill_ab.sh results/prefill_ab/int8_chunk_ab.jsonl 8192,32768,131072 1 3 "EXL3OPT_CHUNK=2048" "EXL3OPT_CHUNK=4096"
EXL3OPT_CHUNK=4096 python -m bench.chunk_numerics --chunks 2048,4096 --context 16384 > results/scratch/int8_val_chunknum.log 2>&1
EXL3_PREFILL_INT8=0 python -m bench run --suite full --tag fp16-full > results/scratch/int8_val_full_fp16.log 2>&1
python -m bench run --suite full --tag int8-full > results/scratch/int8_val_full_int8.log 2>&1
echo VALIDATE_DONE
