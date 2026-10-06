set -x
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader
EXL3_IGEMM_SHARED_REF=last python -m bench.int8_eval --policies all --tag r20-shared-reflast
python -m bench.chunk_numerics --chunks 2048 --int8-ab --context 8192 --tail 2048
EXL3_IGEMM_GROUP=0 python -m bench.chunk_numerics --chunks 2048 --int8-ab --context 8192 --tail 2048
bash bench/prefill_ab_sep.sh results/prefill_ab/r20_grp_ab.jsonl 2048,8192,32768,131072 2 3 "EXL3_IGEMM_GROUP=0" "-" "EXL3_IGEMM_SHARED=0"
