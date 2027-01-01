"""¿Alcanza lo que la red lee para elegir bien? Un lector lineal de las mismas líneas (sin ocultas), enseñado por la regla, y por el planificador."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np, time
from bioelastic.mundo import pacman as P
it=P.Interfaz(P.J1); rng=np.random.default_rng(0)
def junta(W,s,T,maestro):
    m=P.MundoPacman(P.J1,s); pr=maestro(m,s); o=m.observar(); a=-1; X=[];Y=[]
    for t in range(T):
        x=it.codificar(o,a); x=np.append(3*x/np.linalg.norm(x),1); y=pr.paso(o); X.append(x);Y.append(y)
        a=y if W is None or rng.random()<.3 else int(np.argmax(W@x)); o=m.paso(a)
    return X,Y
def juega(W,s,T=6000):
    m=P.MundoPacman(P.J1,s); o=m.observar(); a=-1
    for t in range(T):
        x=it.codificar(o,a); x=np.append(3*x/np.linalg.norm(x),1); a=int(np.argmax(W@x+1e-6*rng.random(5))); o=m.paso(a)
    return {k:round(v,3) for k,v in P.resumen(m.episodios,m.total).items()}
for n in ('regla','planifica'):
    X,Y,W=[],[],None
    for v in range(5):
        x,y=junta(W,549100+v,5000,P.PROGRAMAS[n]); X+=x;Y+=y
        A=np.array(X);B=np.eye(5)[Y]; W=np.zeros((5,A.shape[1])) if W is None else W
        vel=0
        for k in range(300):
            z=A@W.T; p=np.exp(z-z.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
            vel=.9*vel+(B-p).T@A/len(A)-1e-5*W; W=W+1.0*vel
    print(n,'acierta',round(float((( A@W.T).argmax(1)==Y).mean()),3),juega(W,549200),flush=True)
