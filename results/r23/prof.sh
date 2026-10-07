# usage: bash results/r23/prof.sh TAG [ENV=..]...   (nsys op breakdown at ctx 0 (4 chunks) and 32k (8 chunks, skip 1 group))
set -x
TAG=$1; shift
D=results/r23/nsys; mkdir -p $D
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader
for P in 0 32768; do
  if [ $P = 0 ]; then C=4; S=0; else C=8; S=1; fi
  env "$@" nsys profile -f true -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o $D/${TAG}_p$P python -m bench.opbreak capture --past $P --chunks $C > $D/${TAG}_p$P.log 2>&1
  nsys export --type sqlite -f true -o $D/${TAG}_p$P.sqlite $D/${TAG}_p$P.nsys-rep > /dev/null 2>&1
  python bench/nsys_ops.py $D/${TAG}_p$P.sqlite --stack ours --nchunks $((C - 4*S)) --skip-groups $S --json $D/ops_${TAG}_p$P.json > $D/ops_${TAG}_p$P.txt 2>&1
  rm -f $D/${TAG}_p$P.sqlite
done
