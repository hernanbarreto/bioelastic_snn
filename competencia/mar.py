import sys,os,json; f=sys.argv[1]; 
if f!='no': os.environ['MARCA']=f
os.environ['BIOELASTIC_NUCLEO']='1'
sys.path.insert(0,'/home/claude/wt/compite/experiments')
import exp_rival as R, numpy as np
from pathlib import Path
j,S,out=sys.argv[2],[int(x) for x in sys.argv[3].split(',')],Path(f'/tmp/rec/mar/{f}')
for s in S:
    p=out/j/f's{s}.json'
    if not p.exists(): R.EN._guardar(p,R.vida(j,'hr',s,[(0,0)]))
    r=json.loads(p.read_text()); b=json.load(open(f'/tmp/rec/riv/{j}/hr/nadie/s{s}.json')); a,c=R.medir(j,r),R.medir(j,b)
    h=[(x[0],x[1]) for x in r['ramas'] if x[1] in('guarda','adopta','no mejora','descarta la copia','practica')]
    print(f,s,'igual' if r['ep']==b['ep'] else '',f"tarda {c['tarda_antes']:.0f}->{c['tarda']:.0f} | {a['tarda_antes']:.0f}->{a['tarda']:.0f} llega {a['llega_antes']:.3f} {a['llega']:.3f} peor {a['llega_peor']:.2f} energía {c['energia']:.3f}|{a['energia']:.3f}",h[:9],flush=True)
