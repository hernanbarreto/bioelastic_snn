"""Diagnóstico de L3 (validación, 3000 episodios por defecto): confusión de la percepción por dígito y entradas
de la regla (ChainRule) mal con el código-oráculo. Uso: python3 -I experiments/diag_l3.py RAIZ SEMILLA [EPISODIOS];
con HL=<episodios>, la regla olvida sus cuentas con esa vida media (prueba causal)."""
import sys
R = sys.argv[1]; sys.path[:0] = [R + "/experiments", R]
import numpy as np
import exp_posterior as P, exp_integration3 as e3
P.SPLIT[0] = "pre"; P.TAM["completa"]["ep"] = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
cap = {}
orig = e3.construir
def construir(*a, **k):
    r = orig(*a, **k); cap["v"], cap["per"], cap["th"], cap["cfg"] = r; return r
e3.construir = construir
import os
if os.environ.get("HL"): e3.VARIANTES_F1C["aprendida_eq"] = dict(e3.VARIANTES_F1C["aprendida_eq"], regla_kw=dict(half_life=float(os.environ["HL"])))
filas = []
P.fase_l3(int(sys.argv[2]), P.TAM["completa"], lambda *r: filas.append(r), "red2_k3")
v = {r[2]: r[3] for r in filas}
print({k: round(float(v[k]), 3) for k in ("exacta n=3 (test)", "pureza percepción (test)", "Thinker con código-oráculo: exacta n=3")})
th = cap["th"]
datos, Xt, yt, Xc, yc = None, None, None, None, None
# la regla: T[a, b, c, d, c'] -> respuesta más probable por (a, b, c)
T = th.T
pi_conf = None
try:
    t3 = dict(e3.TAM["rapida"]); t3["ep"] = P.TAM["completa"]["ep"]
except Exception:
    pass
# código de la percepción en validación
conf = cap["v"].confusion(*e3.preparar(int(sys.argv[2]), dict(e3.TAM["completa"], ep=P.TAM["completa"]["ep"]))[3:5])
pi = e3.codigo(conf)
print("pureza por dígito:", np.round(conf.diagonal() / conf.sum(1), 2) if False else np.round(conf[np.arange(10), pi] / conf.sum(1), 2))
inv = np.argsort(pi)
for d_ in range(10):
    r_ = conf[d_] / conf[d_].sum()
    if r_[pi[d_]] < 0.85: print("dígito", d_, "-> símbolos (como dígito del código):", {int(inv[j]): round(float(r_[j]), 2) for j in np.argsort(-r_)[:3]})
mal = []
for a in range(10):
    for b in range(10):
        for c in range(2):
            d_ = int(np.argmax(T[pi[a], pi[b], c].sum(-1)))
            want = pi[(a + b + c) % 10]
            cn = int(np.argmax(T[pi[a], pi[b], c, d_]))
            wc = int(a + b + c >= 10)
            if d_ != want or cn != wc:
                mal.append((a, b, c, int(inv[d_]), cn))
print(len(mal), "entradas de la regla mal (dígitos a,b,acarreo -> dígito, acarreo):", mal[:40])
print("E (acarreo final -> fin):", np.round(th.E / th.E.sum(1, keepdims=True), 2).tolist())
