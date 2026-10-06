cd /workspace
for v in "g0:EXL3_IGEMM_GROUP=0" "sh:EXL3_IGEMM_GROUP=1" "ex:EXL3_IGEMM_SHARED=0"; do
  n=${v%%:*}; e=${v#*:}
  env $e nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o results/r20/nsys/$n python -m bench.opbreak capture --past 8192 --chunks 8 > results/r20/nsys/$n.log 2>&1
  nsys export --type sqlite -f true -o results/r20/nsys/$n.sqlite results/r20/nsys/$n.nsys-rep >> results/r20/nsys/$n.log 2>&1
  python bench/nsys_ops.py results/r20/nsys/$n.sqlite --stack ours --nchunks 8 --skip-groups 1 --json results/r20/nsys/ops_$n.json > results/r20/nsys/ops_$n.txt 2>&1
done
echo DONE > results/r20/nsys/done
