# usage (in /workspace, detached): bash results/r23/ab.sh NAME OUT LENGTHS REPS ROUNDS "envA" "envB" ...
# Snapshots the current exllamav3 package into results/scratch/r23ab_NAME (own extension build dir), so /workspace can be
# re-synced / rebuilt while the A/B runs.
set -x
NAME=$1; shift
S=/workspace/results/scratch/r23ab_$NAME
rm -rf $S && mkdir -p $S && cp -r /workspace/exllamav3/exllamav3 $S/
export PYTHONPATH=$S:/workspace TORCH_EXTENSIONS_DIR=/cache/torch_extensions_r23ab
python -c "import exllamav3, exllamav3.ext; print(exllamav3.__file__)" 2>&1 | tail -1
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used --format=csv,noheader
bash bench/prefill_ab_sep.sh "$@"
