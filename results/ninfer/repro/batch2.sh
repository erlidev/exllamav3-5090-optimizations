#!/usr/bin/env bash
# Runs inside the ninfer-ref container (cwd = ninfer source tree).
set -u
R=/ninfer/src/results
W=/ninfer/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer
B=./build/bench/ninfer_bench
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,clocks_throttle_reasons.active --format=csv -l 1 > $R/smi_batch2.csv &
SMI=$!
$B --weights $W --corpus /ninfer/src/workload_ids.txt -p 2048,7680,8192,32768,131072 -r 3 --warmup 1 --kv-dtype fp8 --max-ctx 135168 --prefill-chunk 2048 -o json --output-file $R/c2048_fp8.json > $R/c2048_fp8.log 2>&1
$B --weights $W --corpus /ninfer/src/workload_ids.txt -p 8192 -r 3 --warmup 1 --kv-dtype bf16 --max-ctx 12288 --prefill-chunk 1024 -o json --output-file $R/c1024_bf16_pp8192.json > $R/c1024_bf16.log 2>&1
for P in code:77 prose:74 reasoning:128; do
  name=${P%%:*}; n=${P##*:}
  for spec in "none" "mtp 3" "mtp 4" "mtp 3 lm" "mtp 4 lm"; do
    set -- $spec
    args=""; tag=mtp0
    if [ "$1" = mtp ]; then args="--spec mtp --draft-tokens $2"; tag=mtp$2; if [ "${3:-}" = lm ]; then args="$args --lm-head-draft"; tag=${tag}_lmhd; fi; fi
    $B --weights $W --corpus /ninfer/src/prompt_$name.txt -pg "$n,256" -r 3 --warmup 1 --kv-dtype fp8 --max-ctx 4096 $args -o json --output-file $R/prompt_${name}_${tag}.json > $R/prompt_${name}_${tag}.log 2>&1
  done
done
kill $SMI
echo BATCH2-DONE > $R/batch2.done
