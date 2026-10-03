#!/bin/bash
# Alternating (ABAB...) prefill_ab processes to cancel thermal drift; run from /workspace in the bench container.
# usage: ab.sh OUT LENGTHS REPS ROUNDS "envA" "envB" ...   (each env string is e.g. "EXL3_FOO=0 EXL3OPT_CHUNK=4096")
OUT=$1; LEN=$2; REPS=$3; ROUNDS=$4; shift 4
: > $OUT
for r in $(seq $ROUNDS); do
  for e in "$@"; do
    env $e python -m bench.prefill_ab --lengths $LEN --reps $REPS --tag "$e" 2>/dev/null | grep '^PREFILL' >> $OUT
  done
done
echo DONE >> $OUT
