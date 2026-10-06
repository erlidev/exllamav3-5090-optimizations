set -x
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader
python -m bench.chunk_numerics --chunks 2048 --context 16384 --save results/r20/main_cn16k.pt
python -m bench.int8_eval --policies all --tag r20-main
python -m bench.igemm_test --m 2048 --cfgs 0 --sustain 2 --no-time
