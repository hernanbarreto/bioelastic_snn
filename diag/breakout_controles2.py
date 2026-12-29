import sys; sys.path[:0]=['/home/claude/wt/videos060']
import numpy as np
from bioelastic.mundo import breakout as BK
# Planificador que solo ve lo que ve la red: ladrillos por columna (supone que faltan los de abajo) y la direccion inferida sin memoria
class Ve(BK.AgenteSeguidor):
    def __init__(s,azar=0.0,sem=0,exacto=None): super().__init__(); s.a=azar; s.r=np.random.default_rng(sem); s.m=exacto
    def paso(s,o):
        if s.r.random()<s.a: return int(s.r.integers(3))
        if s.m is not None:
            g=s.m.env.env; return s._ir(BK.columna_llegada(int(g.ball_x),int(g.ball_y),int(g.ball_dir),g.brick_map,bool(g.strike)),o.pos)
        b=np.zeros((10,10))
        for c in range(10): b[1:1+int(o.columnas[c]),c]=1
        return s._ir(BK.columna_llegada(o.bx,o.by,BK.direccion_sin_memoria(o),b,False),o.pos)
def corre(n,mk,peg,T=15000):
    R=[]
    for s in range(150200,150203):
        m=BK.MundoBreakout(BK.ConfigBreakout(pegajosa=peg),s); a=mk(m,s); o=m.observar(); c=0
        for _ in range(T):
            o=m.paso(a.paso(o)); c+=o.ladrillos
            if o.fin: R.append(c); c=0
    print(n,'pegajosa',peg,'partidas',len(R),'media',round(float(np.mean(R)),1) if R else None,'mediana',np.median(R) if R else None,flush=True)
for p in (0.1,0.0): corre('ve lo que ve la red',lambda m,s:Ve(0,s),p)
for z in (0.02,0.05,0.1): corre(f'exacto con azar {z}',lambda m,s:Ve(z,s,m),0.1,8000)
