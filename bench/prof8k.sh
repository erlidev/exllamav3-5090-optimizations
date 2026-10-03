#!/bin/bash
# usage: prof.sh TAG [env...]  -- nsys 8k prefill + categories (run in the container from /workspace)
TAG=$1; shift
env "$@" timeout 900 python -m bench profile --mode prefill --context 0 --steps 4 --nsys --tag $TAG > /dev/null 2>&1
R=$(ls -t results/profiles/*_$TAG.nsys-rep | head -1)
nsys export -t sqlite -f true -o ${R%.nsys-rep}.sqlite $R >/dev/null 2>&1
python bench/nsys_categories.py ${R%.nsys-rep}.sqlite --tokens 8192 --json ${R%.nsys-rep}_categories.json --top ${TOP:-12}
rm -f ${R%.nsys-rep}.sqlite
