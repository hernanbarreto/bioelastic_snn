"""Parte 1: ¿por qué la percepción confunde un par con 3 anclas? Curvas por votante y por dígito.
Uso: python3 -I experiments/diag_l3_p1.py RAIZ SEMILLA EPISODIOS SALIDA.json
Entorno: REGLA=conocida (Thinker oráculo + posterior conjunto con la regla conocida, muestreo, eq),
CRED=oraculo (el crédito enseña el dígito verdadero), HL=<vida media de ChainRule>,
CORTEX=json (Cortex), EVID=<TV mínima> (crédito por muestreo con chequeo de evidencia),
GATE=<g> (compuerta de ChainRule), NM=json (neuromod de ChainRule), GAMMA=<g> (gamma del posterior)."""
import sys, os, json
R = sys.argv[1]; sys.path[:0] = [R + "/experiments", R]
import numpy as np
import exp_posterior as P, exp_integration3 as e3
P.SPLIT[0] = "pre"; P.TAM["completa"]["ep"] = int(sys.argv[3])
seed = int(sys.argv[2]); OUT = sys.argv[4]
vc = dict(e3.VARIANTES_F1C["aprendida_eq"])
if os.environ.get("REGLA") == "conocida":
    vc = dict(thinker="oraculo", h=0.0, cadena=dict(regla="conocida", modo="muestreo", equiparticion=1.0))
rk = {}
if os.environ.get("HL"): rk["half_life"] = float(os.environ["HL"])
if os.environ.get("GATE"): rk["gate"] = float(os.environ["GATE"])
if os.environ.get("NM"): rk["neuromod"] = json.loads(os.environ["NM"])
if rk: vc["regla_kw"] = rk
if os.environ.get("GAMMA"): vc["cadena"] = dict(vc["cadena"], gamma=float(os.environ["GAMMA"]))
if os.environ.get("CORTEX"):
    vc["cortex_kw"] = json.loads(os.environ["CORTEX"])
e3.VARIANTES_F1C["aprendida_eq"] = vc
if os.environ.get("EVID"):
    # el crédito por muestreo pasa por el mismo chequeo de evidencia que el objetivo blando:
    # mensaje m ∝ q / prior (el prior del posterior, después de la equipartición)
    EV = float(os.environ["EVID"]); CNT = [0, 0]
    from bioelastic.posterior import tempered
    cls = e3.Percepcion3
    def _patch_fin(post):
        orig_fin = post.fin
        def fin(th, y, st=None):
            per = post._per; ens = per.ensenar
            pri = {}
            for (imgs, priors, _, _, _) in post.cols:
                for im, p in zip(imgs, priors):
                    pri[id(im)] = p
            eq = post.eq
            def ensenar(img, sym, inferida=False):
                return ens(img, sym, inferida=inferida)
            # se reemplaza el bucle: se recalcula como en CreditoCadena.fin
            from bioelastic.posterior import chain_posterior
            th.feedback(target=y)
            if not post.cols:
                return
            pa = [c[1][0] for c in post.cols]; pb = [c[1][1] for c in post.cols]
            if eq is not None:
                pa = [eq(x) for x in pa]; pb = [eq(x) for x in pb]
            digs = [c[2] for c in post.cols]
            qa, qb, _, _, lik = th.learn(pa, pb, digs, int(y), post.gamma)
            for (imgs, _, _, digitos, syms), xa, xb, ya, yb in zip(post.cols, qa, qb, pa, pb):
                for img, q, dg, pr in zip(imgs, (xa, xb), digitos, (ya, yb)):
                    m = np.asarray(q) / tempered(pr, post.gamma); m = m / m.sum()
                    if 0.5 * float(np.abs(m - 0.1).sum()) < EV:
                        CNT[0] += 1; continue
                    CNT[1] += 1
                    j = int(post.rng.choice(10, p=q / q.sum()))
                    per.ensenar(img, j, inferida=True)
                    if st is not None:
                        st["creditos"] = st.get("creditos", 0) + 1
                        st["creditos_bien"] = st.get("creditos_bien", 0) + int(j == int(dg))
                        st.setdefault("pares", []).append((int(dg), j))
            post.cols = []
        post.fin = fin
    _EVPATCH = _patch_fin
cap = {}
orig = e3.construir
def construir(*a, **k):
    r = orig(*a, **k); cap["v"], cap["per"], cap["th"], cap["cfg"] = r
    if os.environ.get("EVID"):
        _EVPATCH(r[3]["posterior"])
    if os.environ.get("CRED") == "oraculo":
        per = r[1]; post = r[3]["posterior"]
        ens = per.ensenar
        def ensenar(img, sym, inferida=False):
            if inferida:
                for imgs, _, _, digitos, _ in post.cols:
                    for im, d in zip(imgs, digitos):
                        if im is img:
                            sym = int(d)
            return ens(img, sym, inferida=inferida)
        per.ensenar = ensenar
    return r
e3.construir = construir
# curvas: se enganchan a entrenar (al_episodio)
ent = e3.entrenar
reg = []
def entrenar(th, per, datos, rng, episodios, cfg, st, objetivo=None, curva=None, cada=500, Xc=None, yc=None, **kw):
    al = kw.pop("al_episodio", None)
    v = cap["v"]; net = v.net; E = v._E
    def medir(e):
        Z = []; yy = []
        for x, t in zip(Xc, yc):
            net.forward(E(x)); Z.append(P._logp_votantes(net).argmax(1)); yy.append(int(t))
        Z = np.array(Z); yy = np.array(yy)
        conf = np.zeros((10, 10), int)
        for t, s in zip(yy, Z[:, -1]): conf[t, s] += 1
        pi = e3.codigo(conf)
        acc = {nm: [float(np.mean(Z[yy == d, i] == pi[d])) for d in range(10)] for i, nm in enumerate(P.nombres_votantes(net))}
        mem = net.heads[0]; k = mem.layer.n
        lab = mem.readout.preferred(np.arange(k))
        pares = st.get("pares", [])[reg[-1]["np"] if reg else 0:]
        cp = np.zeros((10, 10), int)
        for d, j in pares: cp[d, j] += 1
        reg.append(dict(ep=e, np=len(st.get("pares", [])), conf=conf.tolist(), pi=pi.tolist(), acc=acc,
                        mem_n=int(k), mem_lab=np.bincount(lab[lab >= 0], minlength=10).tolist(),
                        cred=cp.tolist(), beta=None if net.beta is None else net.beta.tolist()))
        a = acc["decisión conjunta"]
        print(e, "conj", np.round(a, 2).tolist(), "mem", np.round(acc["área de asociación 0"], 2).tolist(), flush=True)
    medir(0)
    def al_ep(e, r):
        if al is not None: al(e, r)
        if (e + 1) % 250 == 0: medir(e + 1)
    return ent(th, per, datos, rng, episodios, cfg, st, objetivo, curva, cada, Xc, yc, al_episodio=al_ep, **kw)
e3.entrenar = entrenar
filas = []
P.fase_l3(seed, P.TAM["completa"], lambda *r: filas.append([str(x) for x in r]), "red2_k3")
v = {r[2]: r[3] for r in filas}
fin = {k: v.get(k) for k in ("exacta n=3 (test)", "pureza percepción (test)", "Thinker con código-oráculo: exacta n=3")}
print(fin)
if os.environ.get("EVID"): print("sin evidencia / con evidencia:", CNT)
json.dump(dict(fin=fin, reg=reg, filas=filas), open(OUT, "w"))
