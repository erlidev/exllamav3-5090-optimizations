#!/bin/bash
# usage: sass_hist.sh OBJ FUNC_PATTERN  -> loop histogram (largest backward-branch body)
OBJ=$1; PAT=$2
cuobjdump -sass $OBJ > /tmp/all.sass
awk -v pat="$PAT" '/Function :/{f=($0 ~ pat)} f' /tmp/all.sass > /tmp/fn.sass
python3 - <<'PY'
import re
L=open('/tmp/fn.sass').read().splitlines()
ins=[]
for l in L:
    m=re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+(.*?);',l)
    if m: ins.append((int(m.group(1),16),m.group(2).strip()))
# find backward branches
best=None
for a,t in ins:
    m=re.search(r'BRA(?:\.U)?\s+(?:!?U?P\d+,\s*)?0x([0-9a-f]+)',t)
    if m:
        tgt=int(m.group(1),16)
        if tgt<a and any('HMMA' in t2 for a2,t2 in ins if tgt<=a2<=a) and (best is None or a-tgt>best[1]-best[0]): best=(tgt,a)
lo,hi=best
body=[t for a,t in ins if lo<=a<=hi]
from collections import Counter
c=Counter()
for t in body:
    op=re.sub(r'^@!?U?P\w+\s+','',t).split()[0].split('.')[0]
    c[op]+=1
print('loop', hex(lo), hex(hi), 'instrs', len(body))
print(' '.join(f'{k}:{v}' for k,v in c.most_common()))
print('spill in loop: STL', sum(1 for t in body if 'STL' in t), 'LDL', sum(1 for t in body if 'LDL' in t))
PY
