#!/usr/bin/env bash
# DFlash2 Phase A sweep (docs/research/11-dflash2-phaseA.md): plain reference, MTP draft lengths, DFlash2 drafts
# (bf16 + EXL3 8/6/5/4 bpw) x draft lengths, all at the production cache (153,600 tokens, 8-bit K/V).
# Run detached inside a container that mounts the drafts at /drafts:
#   EXL3OPT_ROLE=drafts scripts/dexec.sh 'nohup bash bench/spec_sweep.sh > results/scratch/spec_sweep.log 2>&1 &'
# STAGES (default "plain mtp dflash") selects parts; DRAFTS overrides the DFlash2 list.
set -euo pipefail
cd /workspace
TOK=${TOK:-512}
REPS=${REPS:-3}
STAGES=${STAGES:-plain mtp dflash}
DRAFTS=${DRAFTS:-/drafts/Qwen3.8-27B-DFlash2 /drafts/Qwen3.8-27B-DFlash2-exl3-8.0bpw /drafts/Qwen3.8-27B-DFlash2-exl3-6.0bpw /drafts/Qwen3.8-27B-DFlash2-exl3-5.0bpw /drafts/Qwen3.8-27B-DFlash2-exl3-4.0bpw}
COMMON="--tokens $TOK --reps $REPS"

nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
for st in $STAGES; do
  case $st in
    plain)
      python -m bench spec --draft none $COMMON --contexts 0,8192,32768,131072 --ctx-tokens 256 --tag plain ;;
    mtp)
      REF=$(ls -t results/spec/*_plain.json | head -1)
      python -m bench spec --draft mtp --ndt 3,4,5,6 $COMMON --ref "$REF" --contexts "" --tag mtp ;;
    dflash)
      REF=$(ls -t results/spec/*_plain.json | head -1)
      for d in $DRAFTS; do
        n=$(basename "$d"); n=${n#Qwen3.8-27B-DFlash2}; n=dflash2${n:-"-bf16"}
        python -m bench spec --draft "$d" --ndt 4,5,6,7,dyn7 $COMMON --ref "$REF" --contexts "" --tag "$n"
      done ;;
  esac
done
echo "sweep done $(date -u)"
