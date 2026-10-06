#!/usr/bin/env bash
# Paired acceptance / quality study of prefill attention variants (22 sec. 7), run detached in the container:
#   scripts/dexec.sh 'nohup bash bench/accept_study.sh > results/accept/r22b.log 2>&1 &'
# Stages (STAGES, default all): gen short / long / needle (MTP4 greedy, all variants paired per prompt), then the
# teacher-forced KL over each set's exact-path continuations. Resumable (each stage skips prompts already written).
set -u
cd /workspace
OUT=${OUT:-results/accept}
TAG=${TAG:-r22b}
STAGES=${STAGES:-"gen_short gen_long gen_needle kl_short kl_long kl_needle"}
mkdir -p "$OUT"
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv -l 5 \
  > "$OUT/${TAG}_smi.csv" 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
for s in $STAGES; do
  echo "=== $s $(date -u +%FT%TZ)"
  case $s in
    gen_short)  python -m bench.accept_study gen --set short --variants exact,row,triton,altsplit,exact2 --tokens 512 --out "$OUT/${TAG}_short.jsonl" ;;
    gen_long)   python -m bench.accept_study gen --set long --variants exact,row,triton,altsplit --tokens 512 --out "$OUT/${TAG}_long.jsonl" ;;
    gen_needle) python -m bench.accept_study gen --set needle --variants exact,row,triton,altsplit --tokens 48 --out "$OUT/${TAG}_needle.jsonl" ;;
    kl_short)   python -m bench.accept_study kl --gen "$OUT/${TAG}_short.jsonl" --variants exact2,row,triton,altsplit --out "$OUT/${TAG}_short_kl.jsonl" ;;
    kl_long)    python -m bench.accept_study kl --gen "$OUT/${TAG}_long.jsonl" --variants exact2,row,triton,altsplit --out "$OUT/${TAG}_long_kl.jsonl" ;;
    kl_needle)  python -m bench.accept_study kl --gen "$OUT/${TAG}_needle.jsonl" --variants row,triton,altsplit --tokens 48 --out "$OUT/${TAG}_needle_kl.jsonl" ;;
  esac
done
echo "=== done $(date -u +%FT%TZ)"
