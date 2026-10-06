cd /workspace
while ! grep -q DONE results/prefill_ab/r20_grp_ab.jsonl; do sleep 10; done
set -x
bash bench/prefill_ab_sep.sh results/prefill_ab/r20_grp_ab2.jsonl 2048,8192,32768,131072 2 3 "-" "EXL3_IGEMM_GROUP=0"
: > results/r20/clock_probe.jsonl
for r in 1 2; do for e in EXL3_IGEMM_GROUP=0 EXL3_IGEMM_GROUP=1; do
  env $e python -m bench.clock_probe --length 32768 --tag $e 2>/dev/null | grep CLOCKPROBE >> results/r20/clock_probe.jsonl
done; done
python -m bench.igemm_grp_test --m 2048 --no-check --sustain 2 2>&1 | grep "^{" > results/r20/grp_tops_final.jsonl
python -m bench run --suite quick --tag r20-final --compare results/baseline_v154.json
echo BATCH4DONE
