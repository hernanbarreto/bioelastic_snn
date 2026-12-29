export BIOELASTIC_NUCLEO=1 OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; cd /home/claude/wt/compite
until grep -q MONTANA /tmp/rec/riv.log; do sleep 5; done
nice -n 15 python3 - <<'P'
import sys,json; sys.path.insert(0,'experiments')
import exp_rival as R
from pathlib import Path
D=Path('/tmp/rec/riv/acrobot/hr/nadie'); T={s:R.tarda(json.loads((D/f's{s}.json').read_text()),200000) for s in range(28000,28100)}
tr=[s for s in T if T[s]>130]; no=[s for s in T if T[s]<=130][:16]
json.dump({'trabadas':tr,'normales':no},open('/tmp/rec/riv/acrobot_grupos.json','w')); print(len(tr),tr,flush=True)
for a,b in zip(tr+[None]*99,no+[None]*99):
    for s in (a,b):
        if s is not None: R.correr('acrobot',[s],['hr'],Path('/tmp/rec/riv'))
P
echo ACROBOT
cd /home/claude/wt/compite; nice -n 15 python3 experiments/exp_rival.py correr montana 28000 28012 hr_todo /tmp/rec/riv
echo TODO
