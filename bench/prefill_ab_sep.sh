#!/bin/bash
# Alternating prefill processes, each length its own prefill (prefill_ab --separate); run from /workspace in the bench
# container. usage: prefill_ab_sep.sh OUT LENGTHS REPS ROUNDS "envA" "envB" ...  (env strings as in prefill_ab.sh;
# "-" = no extra env). Summarize with python bench/ab_summary.py OUT.
OUT=$1; LEN=$2; REPS=$3; ROUNDS=$4; shift 4
: > $OUT
for r in $(seq $ROUNDS); do
  for e in "$@"; do
    nvidia-smi --query-gpu=temperature.gpu,utilization.gpu --format=csv,noheader | sed "s/^/# round $r [$e] gpu: /" >> $OUT
    if [ "$e" = "-" ]; then
      python -m bench.prefill_ab --lengths $LEN --reps $REPS --separate --tag "$e" 2>/dev/null | grep '^PREFILL' >> $OUT
    else
      env $e python -m bench.prefill_ab --lengths $LEN --reps $REPS --separate --tag "$e" 2>/dev/null | grep '^PREFILL' >> $OUT
    fi
  done
done
echo DONE >> $OUT
