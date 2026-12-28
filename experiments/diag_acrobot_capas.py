"""Piloto: por qué la vuelta que aprende daña Acrobot. Separa la tasa, la forma y la exploración (README 6.37)."""
import sys;from pathlib import Path;sys.path.insert(0,str(Path(__file__).resolve().parent))
import juegos_capas as J, numpy as np
from bioelastic.mundo import nucleo, pong
pong.base_anterior("0.3.0")      # medido contra ese default
sus=dict(explorar=1000.,silencio=True,sustento=True)
A={"default":{},"default@.1":{"eta":.1},"capv@.3":{"retro":0.},"capv@.1":{"retro":0.,"eta":.1},"sus":sus,"sus+capv@.1":{**sus,"retro":0.,"eta":.1},"sus+cap@.1":{**sus,"profundidad":{},"eta":.1}}
S=range(12000,12010)
for n,k in A.items():
    R=[]
    for s in S:
        r=nucleo.vida("acrobot",s,200000,cerebro=dict(k)); E=r["episodios"]; R.append((np.mean([e[2] for e in E if e[1]>160000]),sum(e[4] for e in E),r["cuenta"].get("necesidad_explorar",0)))
    R=np.array(R,float); print(n,'final %.0f'%R[:,0].mean(),'exitos',np.round(R[:,1]).astype(int).tolist(),'finales',np.round(R[:,0]).astype(int).tolist(),flush=True)
