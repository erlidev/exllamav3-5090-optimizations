set -x
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader
EXL3_IGEMM_SHARED=0 python -m bench.chunk_numerics --chunks 2048 --context 16384 --against results/r20/main_cn16k.pt
EXL3_IGEMM_GROUP=0 python -m bench.chunk_numerics --chunks 2048 --context 16384 --against results/r20/main_cn16k.pt
python -m bench.chunk_numerics --chunks 2048 --context 16384 --against results/r20/main_cn16k.pt
python -m bench.int8_eval --policies all --tag r20-shared
EXL3_IGEMM_SHARED=0 python -m bench.int8_eval --policies all --tag r20-exactgrp
python -m bench correctness --strict --tag r20-shared
