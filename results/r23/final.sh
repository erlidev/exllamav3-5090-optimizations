set -x
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used --format=csv,noheader
EXL3_PF_FUSE=0 python -m bench.chunk_numerics --chunks 2048 --context 16384 --tail 2048 --save results/r23/ref_q8row_off_16k_t2048.pt 2>&1 | grep CHUNKNUM
python -m bench.chunk_numerics --chunks 2048 --context 16384 --tail 2048 --against results/r23/ref_q8row_off_16k_t2048.pt 2>&1 | grep CHUNKNUM
for f in SWIGLU_Q8 NORM_Q8 GNORM_Q8 RESID_EPI; do
  env EXL3_FUSE_$f=0 python -m bench.chunk_numerics --chunks 2048 --context 16384 --tail 2048 --against results/r23/ref_q8row_off_16k_t2048.pt 2>&1 | grep CHUNKNUM | sed "s/^/$f=0 /"
done
python -m bench.chunk_numerics --chunks 2048 --int8-ab --context 8192 --tail 2048 2>&1 | grep -E "CHUNKNUM|PASS|FAIL" | tail -2
bash results/r23/prof.sh off EXL3_PF_FUSE=0
bash results/r23/prof.sh on EXL3_PF_FUSE=1
python -m bench run --suite quick --tag r23-fusions --compare results/baseline_v154.json 2>&1 | tail -40
python -m bench run --suite quick --tag r23-fusions-off --compare results/baseline_v154.json 2>&1 | tail -5
echo FINAL_DONE
