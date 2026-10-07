set -x
R=/workspace/results/scratch/r23stage
export TORCH_EXTENSIONS_DIR=/cache/torch_extensions_r23stage
for st in A:swiglu_q8 B:swiglu_q8,norm_q8 C:swiglu_q8,norm_q8,gnorm_q8; do
  x=${st%%:*}; tests=${st#*:}
  rm -rf $R && mkdir -p $R && cp -r /workspace/exllamav3 $R/ && tar xf /workspace/results/r23/stage$x.tar -C $R
  export PYTHONPATH=$R/exllamav3:/workspace
  python -c "import exllamav3; print(exllamav3.__file__)"
  python -m bench.fusion_test --tests $tests --m 2048,1500 --no-time 2>&1 | grep -E "OK|FAIL|Error" | sed "s/^/stage$x /" | tail -4
  python -m bench.chunk_numerics --chunks 2048 --context 16384 --tail 2048 --against results/r23/ref_q8row_off_16k_t2048.pt 2>&1 | grep -E "CHUNKNUM|Error" | sed "s/^/stage$x /"
  python -m bench correctness --strict --tag r23-stage$x 2>&1 | grep "correctness:" | sed "s/^/stage$x /"
done
echo STAGES_DONE
