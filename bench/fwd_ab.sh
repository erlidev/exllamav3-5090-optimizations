#!/bin/bash
# Alternating (ABAB...) fwd_ab processes to cancel thermal drift; run from /workspace in the bench container.
# usage: fwd_ab.sh OUT "ARGS" ROUNDS "envA" "envB" ...   (ARGS e.g. "--seqlens 1,5 --depths 0"; env e.g. "EXL3_FOO=0")
OUT=$1; ARGS=$2; ROUNDS=$3; shift 3
: > $OUT
for r in $(seq $ROUNDS); do
  for e in "$@"; do
    env $e python -m bench.fwd_ab $ARGS --tag "$e" 2>/dev/null | grep '^FWD' >> $OUT
  done
done
echo DONE >> $OUT
