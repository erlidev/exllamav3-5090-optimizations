#!/usr/bin/env bash
# 21-apples-to-apples-4bpw: ours (main) vs pristine upstream v1.5.4 vs ninfer NVFP4 on the same workloads, alternating.
# Runs ON THE SERVER HOST (not in a container), detached:
#   scripts/remote.sh 'cd /opt/stacks/exl3opt-dev && nohup bash bench/a2a_batch.sh > results/a2a/batch.log 2>&1 &'
# Our stack runs in the exl3opt-drafts container (EXL3OPT_MODEL = the 4.00 bpw model under /drafts); upstream = the
# pristine scratch tree results/scratch/up154 with its own extension build dir (as the v1.5.4 re-baseline); ninfer =
# throwaway ninfer-ref:local containers (docs/research/03, 19). Inputs: bench.ninfer_corpus ids in results/a2a/corpus.
# STAGES (default all): prefill ours_full ninfer1 up_full ours_mtp3 up_mtp3 ninfer2
set -uo pipefail
W=/opt/stacks/exl3opt-dev
OUT=$W/results/a2a
MODEL=${MODEL:-/drafts/Qwen3.8-27B-exl3-SC_4.00bpw_H5_V6}
STAGES=${STAGES:-"prefill ours_full ninfer1 up_full ours_mtp3 up_mtp3 ninfer2"}
ROUNDS=${ROUNDS:-3}
C=$(docker ps -q --filter label=exl3opt.role=drafts | head -1)
[ -n "$C" ] || { echo "drafts container not running"; exit 1; }
UPENV="PYTHONPATH=/workspace/results/scratch/up154:/workspace TORCH_EXTENSIONS_DIR=/cache/torch_extensions_up154"
mkdir -p $OUT/ninfer
ev() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a $OUT/events.log; }
idle() {
  local apps; apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  [ -z "$apps" ] || { ev "GPU BUSY: $apps"; return 1; }
  nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,power.draw --format=csv,noheader | sed 's/^/    gpu: /' | tee -a $OUT/events.log
}
ours() { docker exec -w /workspace -e EXL3OPT_MODEL=$MODEL $C bash -lc "$*"; }
up() { docker exec -w /workspace -e EXL3OPT_MODEL=$MODEL $C bash -lc "env $UPENV $*"; }
NB="./build/bench/ninfer_bench --weights /ninfer/Qwen3.8-27B-nvfp4-NInfer/qwen3_8_27b_nvfp4.ninfer --kv-dtype fp8 --prefill-chunk 2048 -o json"
nf() {  # nf <name> <ninfer_bench args...>
  local name=$1; shift
  docker run --rm --gpus all --memory 44g --shm-size 2g -v /opt/models/ninfer:/ninfer -v $OUT:/a2a \
    -w /ninfer/src/ninfer ninfer-ref:local bash -lc "$NB $* --output-file /a2a/ninfer/$name.json" > $OUT/ninfer/$name.log 2>&1 \
    || ev "ninfer $name FAILED"
}
ntok() { python3 -c "import json;print(json.load(open('$OUT/corpus/manifest.json'))['files']['$1'])"; }
PROMPTS="code prose reasoning code_lru code_refactor math_proof summarize explain_tcp travel_plan json_data translate logic_puzzle"
spec_args() { case $1 in plain) echo "";; mtp3lm) echo "--spec mtp --draft-tokens 3 --lm-head-draft";; mtp*) echo "--spec mtp --draft-tokens ${1#mtp}";; esac; }

ninfer_block() {  # ninfer_block <tag> <e2e configs> <ctx configs>
  local b=$1 cfgs=$2 ctxcfgs=$3
  idle; ev "ninfer $b decode"
  nf dec_$b "--corpus /a2a/corpus/workload_ids.txt -n 128 -pg '32768,128;131072,128' -r 3 --warmup 1 --max-ctx 135168"
  for cfg in $cfgs; do
    ev "ninfer $b e2e $cfg"
    for p in $PROMPTS; do
      n=$(ntok spec_$p.txt)
      nf e2e_${b}_${cfg}_$p "--corpus /a2a/corpus/spec_$p.txt -pg $n,511 -r 3 --warmup 1 --max-ctx 153600 $(spec_args $cfg)"
    done
  done
  for cfg in $ctxcfgs; do
    ev "ninfer $b ctx32k $cfg"
    for i in 0 1 2 3; do
      n=$(ntok ctx32768_$i.txt)
      nf ctx_${b}_${cfg}_$i "--corpus /a2a/corpus/ctx32768_$i.txt -pg $n,383 -r 1 --warmup 1 --max-ctx 153600 $(spec_args $cfg)"
    done
  done
}

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv -l 1 > $OUT/smi_$(date -u +%Y%m%dT%H%M%SZ).csv &
SMI=$!
trap "kill $SMI 2>/dev/null" EXIT
ev "start stages: $STAGES"; idle || exit 3

for s in $STAGES; do case $s in
prefill)
  PF=$OUT/prefill_ab.jsonl
  for r in $(seq $ROUNDS); do
    case $(( (r - 1) % 3 )) in 0) order="ours up ninfer";; 1) order="up ninfer ours";; 2) order="ninfer ours up";; esac
    for v in $order; do
      idle; ev "prefill round $r $v"
      echo "# round $r [$v] $(date -u +%H:%M:%S) gpu: $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" >> $PF
      case $v in
        ours) ours "python -m bench.prefill_ab --lengths 2048,8192,32768,131072 --reps 2 --separate --tag ours 2>/dev/null | grep '^PREFILL'" >> $PF;;
        up) up "python -m bench.prefill_ab --lengths 2048,8192,32768,131072 --reps 2 --separate --tag upstream 2>/dev/null | grep '^PREFILL'" >> $PF;;
        ninfer) nf prefill_r$r "--corpus /a2a/corpus/workload_ids.txt -p 2048,8192,32768,131072 -r 2 --warmup 1 --max-ctx 135168"
                echo "NINFER $r ninfer/prefill_r$r.json" >> $PF;;
      esac
    done
  done;;
ours_full) idle; ev "ours full suite"
  ours "python -m bench run --suite full --tag a2a4_ours_full 2>&1 | grep -v 'Warn\|technically' | tail -80" > $OUT/ours_full.log 2>&1;;
up_full) idle; ev "upstream full suite"
  up "python -m bench run --suite full --tag a2a4_upstream_full 2>&1 | grep -v 'Warn\|technically' | tail -80" > $OUT/up_full.log 2>&1;;
ours_mtp3) idle; ev "ours spec MTP3 (production cache)"
  ours "python -m bench spec --draft mtp --ndt 3 --tokens 512 --reps 3 --contexts 32768 --ctx-ndt 3 --ctx-tokens 384 --ctx-prompts 4 --tag a2a4_ours_mtp3 2>&1 | grep -v 'Warn\|technically' | tail -40" > $OUT/ours_mtp3.log 2>&1;;
up_mtp3) idle; ev "upstream spec MTP3 (production cache)"
  up "python -m bench spec --draft mtp --ndt 3 --tokens 512 --reps 3 --contexts 32768 --ctx-ndt 3 --ctx-tokens 384 --ctx-prompts 4 --tag a2a4_upstream_mtp3 2>&1 | grep -v 'Warn\|technically' | tail -40" > $OUT/up_mtp3.log 2>&1;;
ninfer1) ninfer_block b1 "plain mtp4 mtp3 mtp3lm" "mtp4 mtp3 mtp3lm";;
ninfer2) ninfer_block b2 "plain mtp4" "mtp4";;
esac; done
idle; ev "DONE"
