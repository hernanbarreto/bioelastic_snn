"""Escalón B, crédito posterior entre percepción y razonamiento: menos imágenes nombradas.

Punto de partida (README, `exp_integration3.py f1a`): con la regla de la suma DESCONOCIDA
(`ChainRule`) y k imágenes nombradas por dígito, k = 10 da 0.757 ± 0.209 de suma exacta
(n = 3, test); k = 3 y k = 5 no llegan (validación: 0.064 y 0.004). Causa medida (`f0g`):
desde cero, enseñar una imagen generaliza igual a su dígito que a los demás (g = h = 1);
con 10 anclas, g = 0.335 y h = 0.153.

Fases (cada una escribe results/posterior_<fase>[_<variante>]_seed<S>.csv, formato largo):

  gvot   diagnóstico de `f0g` por votante del Cortex (área de asociación, proyección,
         lector local de V1 y la decisión conjunta): ¿de dónde sale h? Estados: desde
         cero, 3 y 10 anclas por dígito y 2000 imágenes observadas sin etiqueta. Además,
         la estructura de parecido de las representaciones candidatas (píxeles codificados,
         código de V1, con y sin centrar): coseno medio dentro y entre dígitos y acierto
         del vecino más cercano, como cota de cuán específica puede ser una generalización
         por parecido.

         Con --variante c<tasa> (p. ej. c0.001), lo mismo con las lecturas lineales
         centradas (`Cortex(center=tasa)`, regla de covarianza); se agrega el estado
         "2000 observadas + 3 anclas" (la etapa sin etiquetas antes de nombrar).

  l3     L3 con la regla DESCONOCIDA (`ChainRule`, posterior conjunto, equipartición,
         objetivo muestreado: como `exp_integration3 f1a`) y k imágenes nombradas por
         dígito, con las opciones de `VARIANTES_L3`: lecturas centradas (`center`), etapa
         sin etiquetas antes de nombrar (`obs` imágenes observadas), percepción congelada
         después de nombrar (`congelada`: cota de la percepción con sólo las anclas).
         --val evalúa en validación (train[:n_pre], que L3 no usa); sin --val, en test.
         Variantes *_diag: `Censo` (origen, etiqueta, deriva, parte del repaso e imágenes
         ganadas de cada neurona del almacén, y acierto por votante, en el tiempo).
         credito_sin_memoria y repaso_nombrado: pruebas causales con parches en el
         experimento; red2 y anclas_obs2: la red por defecto con store_inferred=False.

  solo   líneas base sin aprendizaje conjunto, con las mismas imágenes nombradas: vecino
         más cercano sobre píxeles codificados y sobre el código de V1 (congelado después de
         observar sin etiqueta, centrado y sin centrar), y el Cortex al que sólo se le
         enseñan las anclas; la suma de n = 3 cifras se calcula con la regla CONOCIDA sobre
         los dígitos que da cada lector.

  python experiments/exp_posterior.py <fase> [--seed S] [--variante V] [--val] [--ep N] [--rapida]
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np

import exp_integration as ei
import exp_integration3 as e3
from common import RESULTS, CsvLog

HEADER = ["prueba", "variante", "semilla", "metrica", "valor", "referencia", "nota"]

TAM = dict(
    completa=dict(n_pre=10000, g_ref=20, g_sondas=3, g_obs=2000, n_sim=1000, ep=8000),
    rapida=dict(n_pre=300, g_ref=3, g_sondas=1, g_obs=50, n_sim=60, ep=30),
)
SPLIT = ["test"]                  # "pre" con --val


# ====================================================================== diagnóstico por votante
def _logp_votantes(net) -> np.ndarray:
    """log p de cada votante (filas) y de la decisión conjunta (última fila), del último pase."""
    rows = []
    for z, T in net._votes_last:
        a = np.asarray(z, dtype=np.float64) / float(T)
        a = a - a.max()
        rows.append(a - np.log(np.exp(a).sum()))
    p = np.asarray(net._p(), dtype=np.float64)
    rows.append(np.log(np.maximum(p, 1e-12)))
    return np.stack(rows)


def nombres_votantes(net) -> list:
    n = [f"área de asociación {i}" for i in range(len(net.heads))]
    if net.proj is not None:
        n.append("proyección")
    n += [f"lector local V{i + 1}" for i, z in enumerate(net._zs) if z is not None]
    return n + ["decisión conjunta"]


def gh_por_votante(net, E, X, ref, yr, sondas, ys, rng) -> dict:
    """g y h de `f0g` para cada votante: se enseña UNA imagen (sonda) con un objetivo t al
    azar distinto de la decisión conjunta y se mide el cambio de log p_v(t) en las imágenes
    de referencia del mismo dígito y de los otros, relativo al cambio en la propia imagen,
    para cada votante v por separado (cada uno con su propia competencia softmax)."""
    base = copy.deepcopy(net)
    P0 = []
    for i in ref:
        base.forward(E(X[int(i)])); P0.append(_logp_votantes(base))
    P0 = np.stack(P0)                                          # (ref, votantes, 10)
    nv = P0.shape[1]
    G = [[] for _ in range(nv)]; H = [[] for _ in range(nv)]
    for i, yi in zip(sondas, ys):
        n2 = copy.deepcopy(net)
        n2.forward(E(X[int(i)])); l0 = _logp_votantes(n2)
        t = int((int(np.argmax(l0[-1])) + 1 + rng.integers(9)) % 10)
        n2.teach(t)
        n2.forward(E(X[int(i)])); l1 = _logp_votantes(n2)
        P1 = []
        for j in ref:
            n2.forward(E(X[int(j)])); P1.append(_logp_votantes(n2))
        P1 = np.stack(P1)
        mismo = yr == yi
        for v in range(nv):
            d_self = l1[v, t] - l0[v, t]
            if d_self <= 1e-6:
                continue
            dl = P1[:, v, t] - P0[:, v, t]
            G[v].append(dl[mismo].mean() / d_self); H[v].append(dl[~mismo].mean() / d_self)
    return dict(G=G, H=H)


def estructura(F: np.ndarray, y: np.ndarray) -> dict:
    """Coseno medio dentro y entre dígitos y acierto del vecino más cercano (coseno, sin
    la propia imagen) de las representaciones F (filas)."""
    Fn = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
    S = Fn @ Fn.T
    np.fill_diagonal(S, np.nan)
    mismo = y[:, None] == y[None, :]
    dentro = float(np.nanmean(np.where(mismo, S, np.nan)))
    entre = float(np.nanmean(np.where(~mismo, S, np.nan)))
    S2 = np.where(np.isnan(S), -np.inf, S)
    nn = y[np.argmax(S2, axis=1)]
    k = 10
    top = np.argsort(-S2, axis=1)[:, :k]
    return dict(dentro=dentro, entre=entre, nn=float(np.mean(nn == y)),
                knn_mismo=float(np.mean(y[top] == y[:, None])))


def fase_gvot(seed, tam, out, variante):
    from exp_vision import encoder
    datos = ei.Digitos(tam["n_pre"])
    E = encoder()
    rng = np.random.default_rng(9000 + seed)
    X, y = datos.X["train"], datos.y["train"]
    ref = np.concatenate([rng.choice(datos.por["train"][d], tam["g_ref"], replace=False) for d in range(10)])
    usados = set(ref.tolist())
    sondas = []
    for d in range(10):
        libres = np.array([i for i in datos.por["train"][d][:5000] if i not in usados])
        sondas += [int(i) for i in rng.choice(libres, tam["g_sondas"], replace=False)]
    usados |= set(sondas)
    ys = y[np.array(sondas)]
    yr = y[ref]
    vc = dict(e3.VARIANTES_F1C["aprendida_eq"])
    centro = float(variante[1:]) if variante and variante.startswith("c") else 0.0
    if centro:
        vc["cortex_kw"] = dict(center=centro)
    v, per, th, cfg = e3.construir(vc, seed, dict(homeostasis=0.0))
    estados = {"desde cero": copy.deepcopy(v.net)}
    for k in (3, 10):
        ra = np.random.default_rng(7000 + seed)
        net_a = copy.deepcopy(v.net)
        for d in range(10):
            libres = np.array([i for i in datos.por["train"][d][:5000] if i not in usados])
            for i in ra.choice(libres, k, replace=False):
                net_a.forward(E(X[int(i)])); net_a.teach(d)
        estados[f"{k} anclas por dígito"] = net_a
    net_o = copy.deepcopy(v.net)
    for i in rng.choice(len(X), tam["g_obs"], replace=False):
        net_o.observe(E(X[int(i)]))
    estados[f"{tam['g_obs']} observadas sin etiqueta"] = net_o
    if centro:                                                # etapa sin etiquetas y después nombrar
        net_oa = copy.deepcopy(net_o)
        ra = np.random.default_rng(7000 + seed)
        for d in range(10):
            libres = np.array([i for i in datos.por["train"][d][:5000] if i not in usados])
            for i in ra.choice(libres, 3, replace=False):
                net_oa.forward(E(X[int(i)])); net_oa.teach(d)
        estados[f"{tam['g_obs']} observadas + 3 anclas"] = net_oa
    for nombre, net in estados.items():
        net.forward(E(X[int(ref[0])]))
        nv = nombres_votantes(net)
        r = gh_por_votante(net, E, X, ref, yr, sondas, ys, rng)
        for vn, G, H in zip(nv, r["G"], r["H"]):
            G, H = np.array(G), np.array(H)
            if not len(G):
                out("gvot", nombre, f"{vn}: sondas con efecto", 0, len(sondas), "")
                continue
            out("gvot", nombre, f"{vn}: g", float(G.mean()), float(G.std()), "desvío entre sondas en referencia")
            out("gvot", nombre, f"{vn}: h", float(H.mean()), float(H.std()), "desvío entre sondas en referencia")
            out("gvot", nombre, f"{vn}: sondas con efecto", len(G), len(sondas), "")
        if net.beta is not None:
            out("gvot", nombre, "pesos del árbitro", " ".join(f"{b:.3f}" for b in net.beta), "", "")
    if centro:
        return
    # estructura de parecido de las representaciones candidatas
    rs = np.random.default_rng(11000 + seed)
    idx = np.concatenate([rs.choice(datos.por["train"][d], tam["n_sim"] // 10, replace=False) for d in range(10)])
    ysim = y[idx]
    for nombre, net in (("desde cero", estados["desde cero"]),
                        (f"{tam['g_obs']} observadas sin etiqueta", estados[f"{tam['g_obs']} observadas sin etiqueta"]),
                        ("10 anclas por dígito", estados["10 anclas por dígito"])):
        Fp, Fv = [], []
        for i in idx:
            e = E(X[int(i)])
            Fp.append(np.asarray(e, dtype=np.float64).ravel())
            net.forward(e)
            Fv.append(np.concatenate([np.asarray(c, dtype=np.float64).ravel() for c in net._codes]) if net._codes
                      else np.zeros(1))
        for rep, F in (("píxeles codificados", np.array(Fp)), ("código de V1", np.array(Fv))):
            if rep == "píxeles codificados" and nombre != "desde cero":
                continue
            for cen in (False, True):
                G = F - F.mean(0, keepdims=True) if cen else F
                s = estructura(G, ysim)
                tag = f"{rep}{' centrado' if cen else ''} | {nombre}"
                out("gvot", tag, "coseno medio dentro del dígito", s["dentro"], "", "")
                out("gvot", tag, "coseno medio entre dígitos", s["entre"], "", "")
                out("gvot", tag, "acierto del vecino más cercano", s["nn"], 0.1, "azar")
                out("gvot", tag, "fracción de los 10 vecinos del mismo dígito", s["knn_mismo"], 0.1, "azar")

# ====================================================================== L3 con k anclas
VARIANTES_L3 = {
    "base": dict(),                                   # f1a con la red por defecto (desde c9d525e, centrada)
    "red": dict(),                                    # ídem (nombre de los resultados con la red por defecto)
    # la red por defecto (conteos en la regla), con las curvas de diagnóstico
    "conteos": dict(),
    # (descartada) "em": EM en línea en la regla (ChainRule con g_n = n^-0.75, Cappé y
    # Moulines 2009), probado sin commit de código; results/posterior_l3val_em_k3_seed{0,1,2}.csv
    "sin_centro": dict(center=0.0),                   # la red de antes (lecturas sin centrar)
    # los nombres llegan dentro del flujo (uno cada `cada_ancla` episodios desde el principio,
    # el mismo ciclo que el renombrado) y no todos antes de ver nada: sin etapa separada
    "flujo": dict(en_flujo=True),
    # (descartada) "madurez": compuerta por madurez perceptiva (deriva del diccionario de V1,
    # `Cortex.credit`), probada sin commit de código; resultados en
    # results/posterior_l3val_madurez_k3_seed{0,1,2}.csv
    # (descartada) "compuerta": compuerta del lado perceptivo de 9a8a1b8, revertida; sus
    # resultados quedan en results/posterior_l3val_compuerta_k3_seed{0,1}.csv
    "c": dict(center=0.001),                          # lecturas centradas
    "obs": dict(obs=2000),                            # etapa sin etiquetas (2000 imágenes)
    "c_obs": dict(center=0.001, obs=2000),            # las dos
    # prueba causal del techo de pureza (red por defecto): primero las anclas y después las
    # 2000 observadas sin crédito (el mismo total que obs, otro orden)
    "anclas_obs": dict(obs=2000, obs_despues=True),
    # ídem con el repaso también al observar (Cortex por defecto desde este cambio)
    "anclas_obs_repaso": dict(obs=2000, obs_despues=True),
    # control sobre el mismo código: sin el repaso al observar (parche sólo en el experimento)
    "anclas_obs_sin_repaso": dict(obs=2000, obs_despues=True, sin_repaso_obs=True),
    # diagnóstico (`Censo`): la red por defecto y anclas -> 2000 observadas, instrumentadas
    "red_diag": dict(diag=True),
    "anclas_obs_diag": dict(obs=2000, obs_despues=True, diag=True),
    # pruebas causales sobre la red por defecto (parches sólo en el experimento)
    "credito_sin_memoria": dict(credito_sin_memoria=True),
    "repaso_nombrado": dict(repaso_nombrado=True),
    "repaso_nombrado_original": dict(repaso_nombrado="original"),
    "credito_sin_memoria_diag": dict(credito_sin_memoria=True, diag=True),
    # en el Cortex (`teach(inferred=True)` desde el crédito): repaso de lo nombrado
    # (`replay_named`) y almacén sin pseudoetiquetas (`store_inferred=False`)
    "nombrado": dict(cortex_kw=dict(replay_named=1.0)),
    "nombrado_0.5": dict(cortex_kw=dict(replay_named=0.5)),
    "almacen_nombrado": dict(cortex_kw=dict(store_inferred=False)),
    # red por defecto desde que el almacén no escribe pseudoetiquetas duras (store_inferred=False)
    "red2": dict(),
    "anclas_obs2": dict(obs=2000, obs_despues=True),
    # control con el mismo código: el almacén vuelve a escribir las pseudoetiquetas
    "almacen_inferido": dict(cortex_kw=dict(store_inferred=True)),
    "congelada": dict(congelada=True),                # cota: percepción sólo con las anclas
    "c_obs_congelada": dict(center=0.001, obs=2000, congelada=True),
}


def _anclas(datos, seed, k):
    """Las mismas k imágenes nombradas por dígito que `exp_integration3 f1a` (de train)."""
    ra = np.random.default_rng(7000 + seed)
    anclas = [(int(d), int(i)) for d in range(10) for i in ra.choice(datos.por["train"][d], k, replace=False)] if k else []
    ra.shuffle(anclas)
    return anclas


def _observar(net, E, datos, seed, n):
    """Etapa sin etiquetas: n imágenes de train (orden de la semilla), `Cortex.observe`."""
    idx = np.random.default_rng(5000 + seed).permutation(len(datos.y["train"]))[:n]
    for i in idx:
        net.observe(E(datos.X["train"][int(i)]))


def redundancia_v1(net) -> dict:
    """Redundancia del diccionario de cada área sensorial: coseno de cada rasgo vivo con su
    vecino más cercano (mediana y fracción > 0.95)."""
    res = {}
    for j, a in enumerate(net.areas):
        idx = np.flatnonzero(a.alive[:a.n]) if hasattr(a, "alive") else np.arange(a.n)
        W = a.W[idx].astype(np.float64)
        W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        S = W @ W.T
        np.fill_diagonal(S, -np.inf)
        m = S.max(1)
        res[j] = dict(mediana=float(np.median(m)), frac95=float(np.mean(m > 0.95)), rasgos=int(len(idx)))
    return res


def _log_red(out, variante, net, cuando):
    for j, r in redundancia_v1(net).items():
        out("l3", variante, f"V{j + 1}: coseno mediano con el vecino más cercano | {cuando}", r["mediana"], "",
            f"{r['rasgos']} rasgos vivos")
        out("l3", variante, f"V{j + 1}: fracción de rasgos con vecino > 0.95 | {cuando}", r["frac95"], "", "")


class Censo:
    """Diagnóstico del flujo de L3 (variantes con diag=True): de dónde sale cada neurona del
    área de asociación (nombre = ancla, crédito = pseudoetiqueta muestreada del posterior,
    novedad), con qué dígito verdadero nació, qué etiqueta tiene ahora, cuánto se movió su
    prototipo desde que nació, qué parte de las imágenes gana y qué parte del repaso le toca;
    y el acierto de cada votante del Cortex contra el código actual (mejor biyección) y contra
    la identidad (los nombres). Se engancha a los hooks de la capa (`on_add`, `on_remove`) y
    a `Percepcion.ensenar` (el crédito); no toca el rng de la red ni el del episodio."""

    ORIG = ("ancla", "credito", "otro")

    def __init__(self, net, per, cfg, E, Xc, yc, out, variante):
        self.net, self.E, self.Xc, self.yc, self.out, self.var = net, E, Xc, yc, out, variante
        self.mem = net.heads[0]; L = self.mem.layer
        self.ctx = [2, -1]                                   # origen y dígito de lo que se enseña ahora
        self.org = np.zeros(0, dtype=np.int8); self.dig = np.zeros(0, dtype=np.int16)
        self.w0: list = []
        add, rem = L.on_add, L.on_remove

        def on_add(j):
            add(j)
            if j >= len(self.org):
                m = max(256, 2 * len(self.org))
                self.org = np.resize(self.org, m); self.dig = np.resize(self.dig, m)
                self.w0 += [None] * (m - len(self.w0))
            self.org[j] = self.ctx[0]; self.dig[j] = self.ctx[1]; self.w0[j] = L.dense(j).astype(np.float32)

        def on_remove(j, last):
            rem(j, last)
            self.org[j] = self.org[last]; self.dig[j] = self.dig[last]; self.w0[j] = self.w0[last]
        L.on_add, L.on_remove = on_add, on_remove
        ens = per.ensenar
        post = cfg.get("posterior")

        def ensenar(img, sym, **kw):
            dg = -1
            for imgs, _, _, digitos, _ in (post.cols if post is not None else []):
                for im, d in zip(imgs, digitos):
                    if im is img:
                        dg = int(d)
            self.ctx[:] = [1, dg]
            try:
                return ens(img, sym, **kw)
            finally:
                self.ctx[:] = [2, -1]
        per.ensenar = ensenar

    def nombrar(self, d):
        """Contexto de una enseñanza con nombre (ancla del dígito d)."""
        self.ctx[:] = [0, int(d)]

    def fin_nombre(self):
        self.ctx[:] = [2, -1]

    def medir(self, cuando):
        out, var, net, mem, L = self.out, self.var, self.net, self.mem, self.mem.layer
        nv = None; ok_c = ok_i = None
        conf = np.zeros((10, 10), dtype=np.int64)
        gana = []
        for x, t in zip(self.Xc, self.yc):
            s = int(net.forward(self.E(x)))
            conf[int(t), s] += 1
            if nv is None:
                nv = nombres_votantes(net); ok_c = np.zeros(len(nv)); ok_i = np.zeros(len(nv))
            vt = _logp_votantes(net).argmax(1)
            ok_i += vt == int(t)
            gana.append((vt, int(t), -1 if mem._last.v.novel or not len(mem._last.v.winners)
                         else int(mem._last.v.winners[0])))
        pi = e3.codigo(conf)
        for (vt, t, _) in gana:
            ok_c += vt == pi[t]
        n = len(self.yc)
        for vn, a, b in zip(nv, ok_c / n, ok_i / n):
            out("l3", var, f"diag acierto {vn} (código) | {cuando}", float(a), 0.1, f"{n} imágenes")
            out("l3", var, f"diag acierto {vn} (nombres) | {cuando}", float(b), 0.1, "")
        out("l3", var, f"diag dígitos con símbolo ajeno | {cuando}", " ".join(f"{d}->{pi[d]}" for d in range(10)
                                                                          if pi[d] != d) or "-", "", "")
        k = L.n
        lab = mem.readout.preferred(np.arange(k))
        org, dig = self.org[:k], self.dig[:k]
        for o, nom in enumerate(self.ORIG):
            m = org == o
            out("l3", var, f"diag neuronas {nom} | {cuando}", int(m.sum()), "", f"de {k}")
            if not m.any():
                continue
            dd = dig[m]; ll = lab[m]; ok = dd >= 0
            if ok.any():
                out("l3", var, f"diag pureza etiqueta {nom}, código | {cuando}", float(np.mean(ll[ok] == pi[dd[ok]])), "",
                    "etiqueta de la lectura == código(dígito con que nació)")
                out("l3", var, f"diag pureza etiqueta {nom}, nombres | {cuando}", float(np.mean(ll[ok] == dd[ok])), "", "")
            cs = []
            for j in np.flatnonzero(m):
                a, b = L.dense(int(j)), self.w0[int(j)]
                cs.append(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))
            cs = np.array(cs)
            out("l3", var, f"diag deriva {nom}: coseno mediano con el original | {cuando}", float(np.median(cs)), "", "")
            out("l3", var, f"diag deriva {nom}: coseno mínimo | {cuando}", float(cs.min()), "", "")
            # parte del repaso: clase pareja entre las etiquetas, neurona pareja dentro de la clase
            cl = np.unique(lab[lab >= 0])
            rep = np.mean([np.mean(m[lab == c]) for c in cl]) if len(cl) else 0.0
            out("l3", var, f"diag parte del repaso {nom} | {cuando}", float(rep), "", "")
            g = [(vt, t) for vt, t, j in gana if j >= 0 and org[j] == o]
            out("l3", var, f"diag imágenes ganadas {nom} | {cuando}", len(g) / n, "", f"de {n}")
            if g:
                out("l3", var, f"diag acierto área de asociación donde gana {nom} (código) | {cuando}",
                    float(np.mean([vt[0] == pi[t] for vt, t in g])), "", "")
                jj = [j for _, _, j in gana if j >= 0 and org[j] == o]
                tt = [t for _, t, j in gana if j >= 0 and org[j] == o]
                out("l3", var, f"diag etiqueta de la ganadora {nom} == código | {cuando}",
                    float(np.mean([lab[j] == pi[t] for j, t in zip(jj, tt)])), "", "")


def _mus(net):
    return [r.mu[:r.n].copy() for r in net._linear_readouts()] if getattr(net, "center", 0.0) > 0 else []


def fase_l3(seed, tam, out, variante):
    """L3 con la regla desconocida y k anclas; variante = "<nombre de VARIANTES_L3>_k<k>"."""
    from exp_vision import encoder
    nombre, k = variante.rsplit("_k", 1)
    k = int(k); op = VARIANTES_L3[nombre]
    e3.SPLIT_EVAL[0] = SPLIT[0]
    t3 = dict(e3.TAM["completa"] if tam is TAM["completa"] else e3.TAM["rapida"])
    t3["ep"] = tam["ep"]
    datos, Xt, yt, Xc, yc = e3.preparar(seed, t3)
    E = encoder()
    rng = np.random.default_rng(2000 + seed)
    ei.muestra_test(datos, rng, t3["n_test_pureza"])          # mismo estado del rng que f1a
    vc = dict(e3.VARIANTES_F1C["aprendida_eq"])
    if "center" in op:
        vc["cortex_kw"] = dict(center=op["center"])
    if "cortex_kw" in op:
        vc["cortex_kw"] = dict(vc.get("cortex_kw", {}), **op["cortex_kw"])
    v, per, th, cfg = e3.construir(vc, seed, t3)
    if op.get("sin_repaso_obs"):                       # control: observar sin el repaso
        orig = v.net.observe

        def _obs(x, net=v.net, orig=orig):
            r = net.replay; net.replay = 0.0
            try:
                orig(x)
            finally:
                net.replay = r
        v.net.observe = _obs
    t0 = time.time()
    anclas = _anclas(datos, seed, k)
    marcas = op.get("diag") or op.get("repaso_nombrado") or op.get("credito_sin_memoria")
    censo = Censo(v.net, per, cfg, E, Xc, yc, out, variante) if marcas else None
    medir_censo = bool(op.get("diag"))
    if op.get("credito_sin_memoria"):                  # prueba causal: el crédito no escribe el almacén
        mem = v.net.heads[0]; tm = mem.teach
        mem.teach = lambda *a, tm=tm, **kw: tm(*a, **(dict(kw, grow=False) if censo.ctx[0] == 1 else kw))
    if op.get("repaso_nombrado"):                      # prueba causal: el repaso sólo de lo nombrado
        lb = v.net._labels

        def _lab(mem, lb=lb):
            y = lb(mem)
            return np.where(censo.org[:len(y)] == 0, y, -1)
        v.net._labels = _lab
        if op["repaso_nombrado"] == "original":        # ... y con el patrón con que nació, sin deriva
            ep_ = v.net.heads[0].episode
            v.net.heads[0].episode = lambda j, ep_=ep_: censo.w0[j] / max(float(censo.w0[j].max()), 1e-8)

    def ensenar_nombre(d, i):
        if censo is not None:
            censo.nombrar(d)
        v.net.forward(E(datos.X["train"][i])); v.net.teach(d)
        if censo is not None:
            censo.fin_nombre()

    def nombrar():
        for d, i in ([] if op.get("en_flujo") else anclas):   # nombrar (todas al principio)
            ensenar_nombre(d, i)
    if op.get("obs_despues"):
        nombrar()
    if op.get("obs"):
        _observar(v.net, E, datos, seed, op["obs"] if tam is TAM["completa"] else 50)
        out("l3", variante, "segundos etapa sin etiquetas", round(time.time() - t0, 1), "", f"{op['obs']} imágenes")
        _log_red(out, variante, v.net, "después de observar")
    mu0 = _mus(v.net)
    if not op.get("obs_despues"):
        nombrar()
    mu1 = _mus(v.net)
    _log_red(out, variante, v.net, "al empezar los episodios")
    if medir_censo:
        censo.medir("ep=0")
    if op.get("congelada"):
        per = e3.Congelada(v)
    ciclo = [0]

    def renombrar(e, r):
        if (e + 1) % 2000 == 0:
            _log_red(out, variante, v.net, f"ep={e + 1}")
        if (e + 1) % 1000 == 0 and Xc is not None:       # la regla sola, con el código actual perfecto
            pi = e3.codigo(v.confusion(Xc, yc))
            mo = e3.evaluar(th, e3.OraculoP(pi), datos, np.random.default_rng(31_000 + seed + e), 3, 300)
            out("l3", variante, f"curva regla con código-oráculo: exacta n=3 ep={e + 1}", mo["exacta"], "",
                "300 episodios, código = mejor biyección actual")
        if anclas and not op.get("congelada") and (e + 1) % t3["cada_ancla"] == 0:
            d, i = anclas[ciclo[0] % len(anclas)]; ciclo[0] += 1
            ensenar_nombre(d, i)
        if medir_censo and ((e + 1) in (100, 250, 500) or (e + 1) % 1000 == 0):
            censo.medir(f"ep={e + 1}")
    st: dict = {}; curva: list = []
    e3.entrenar(th, per, datos, rng, t3["ep"], cfg, st, None, curva, t3["cada"], Xc, yc, al_episodio=renombrar)
    out("l3", variante, "segundos", round(time.time() - t0, 1), "", f"{10 * k} anclas, {t3['ep']} episodios")
    out("l3", variante, "imágenes nombradas (total, con repeticiones)",
        (0 if op.get("en_flujo") else len(anclas)) + ciclo[0], "", "")
    for nm, a, b in (("etapa sin etiquetas -> después de nombrar", mu0, mu1), ("etapa sin etiquetas -> final", mu0, _mus(v.net)),
                     ("después de nombrar -> final", mu1, _mus(v.net))):
        for j, (x, z) in enumerate(zip(a, b)):
            if np.linalg.norm(x) > 0:
                out("l3", variante, f"mu lectura {j}: cambio relativo {nm}", float(np.linalg.norm(z - x) / np.linalg.norm(x)),
                    "", "|mu_b - mu_a| / |mu_a| (0 = no se movió)")
                out("l3", variante, f"mu lectura {j}: coseno {nm}",
                    float(z @ x / max(np.linalg.norm(z) * np.linalg.norm(x), 1e-12)), "", "")
    e3.medir(out, "l3", variante, th, v, per, datos, rng, t3, st, {}, curva, seed, congelada=False)


# ====================================================================== líneas base sólo con las anclas
def _exacta_conocida(pred_img, datos, split, rng, n, episodios):
    """Suma exacta de n cifras con la regla CONOCIDA sobre los dígitos que da `pred_img(i)`
    (índice de imagen del split): el acarreo final también cuenta, como en L3."""
    ok = 0
    for _ in range(episodios):
        a = rng.integers(10, size=n); b = rng.integers(10, size=n)
        pa = [pred_img(int(datos.por[split][x][int(rng.integers(len(datos.por[split][x])))])) for x in a]
        pb = [pred_img(int(datos.por[split][x][int(rng.integers(len(datos.por[split][x])))])) for x in b]
        pot = 10 ** np.arange(n)
        ok += int(np.array(pa) @ pot + np.array(pb) @ pot == int(a @ pot + b @ pot))
    return ok / episodios


def fase_solo(seed, tam, out, variante):
    from exp_vision import encoder
    from bioelastic import Cortex
    from exp_vision import CONFIGS
    k = int(variante or 3)
    datos = ei.Digitos(tam["n_pre"])
    split = SPLIT[0]
    E = encoder()
    anclas = _anclas(datos, seed, k)
    Xa = [datos.X["train"][i] for _, i in anclas]; ya = np.array([d for d, _ in anclas])
    rs = np.random.default_rng(12000 + seed)
    ev = rs.choice(len(datos.y[split]), size=2000 if tam is TAM["completa"] else 60, replace=False)
    Xe, ye = datos.X[split][ev], datos.y[split][ev]
    n_ep = 500 if tam is TAM["completa"] else 10

    def informar(nombre, f_img):
        cache = {}

        def pred(i):
            if i not in cache:
                cache[i] = f_img(datos.X[split][i])
            return cache[i]
        acc = float(np.mean([pred(int(i)) == t for i, t in zip(ev, ye)]))
        out("solo", nombre, "acierto por imagen", acc, 0.1, f"{len(ev)} imágenes")
        out("solo", nombre, "exacta n=3 con la regla conocida", _exacta_conocida(pred, datos, split, np.random.default_rng(
            13000 + seed), 3, n_ep), acc ** 6, "acierto^6 en referencia")

    def vecino(F_a, f):
        Fa = np.array(F_a); Fa = Fa / np.maximum(np.linalg.norm(Fa, axis=1, keepdims=True), 1e-9)
        return lambda x: int(ya[int(np.argmax(Fa @ (f(x) / max(np.linalg.norm(f(x)), 1e-9))))])
    pix = lambda x: np.asarray(E(x), dtype=np.float64).ravel()        # noqa: E731
    informar(f"vecino más cercano, píxeles codificados | k={k}", vecino([pix(x) for x in Xa], pix))
    net = Cortex((28, 28, 1), 10, seed=seed, **CONFIGS["depth2"])
    _observar(net, E, datos, seed, 2000 if tam is TAM["completa"] else 50)

    def v1(x):
        net.forward(E(x))
        return np.concatenate([np.asarray(c, dtype=np.float64).ravel() for c in net._codes])
    Fobs = np.array([v1(datos.X["train"][int(i)]) for i in np.random.default_rng(5000 + seed).permutation(
        len(datos.y["train"]))[:2000 if tam is TAM["completa"] else 50]])
    mu = Fobs.mean(0)
    informar(f"vecino más cercano, código de V1 tras observar | k={k}", vecino([v1(x) for x in Xa], v1))
    informar(f"vecino más cercano, código de V1 centrado tras observar | k={k}",
             vecino([v1(x) - mu for x in Xa], lambda x: v1(x) - mu))
    for nombre, kw, obs in (("Cortex con sólo las anclas", {}, 0), ("Cortex con sólo las anclas, centrado", dict(center=0.001), 0),
                            ("Cortex observa 2000 y después las anclas, centrado", dict(center=0.001), 2000)):
        c = Cortex((28, 28, 1), 10, seed=seed, **dict(CONFIGS["depth2"], **kw))
        if obs:
            _observar(c, E, datos, seed, obs if tam is TAM["completa"] else 50)
        for d, i in anclas:
            c.forward(E(datos.X["train"][i])); c.teach(d)
        informar(f"{nombre} | k={k}", lambda x, c=c: int(c.forward(E(x))))


def fase_orden(seed, tam, out, variante):
    """Prueba causal del orden (sin episodios): las mismas 3 anclas por dígito de L3 y las
    mismas 2000 imágenes observadas, en tres estados: (a) sólo anclas, (b) observar y
    después nombrar, (c) nombrar y después observar. Acierto por votante (argmax de cada
    lector contra el dígito) en imágenes de validación o test, y redundancia de V1."""
    from exp_vision import encoder
    datos = ei.Digitos(tam["n_pre"])
    E = encoder()
    k = int(variante or 3)
    vc = dict(e3.VARIANTES_F1C["aprendida_eq"])
    v, per, th, cfg = e3.construir(vc, seed, dict(homeostasis=0.0))
    anclas = _anclas(datos, seed, k)
    n_obs = tam["g_obs"]

    def nombrar(net):
        for d, i in anclas:
            net.forward(E(datos.X["train"][i])); net.teach(d)
    estados = {}
    a = copy.deepcopy(v.net); nombrar(a); estados["(a) anclas"] = a
    b = copy.deepcopy(v.net); _observar(b, E, datos, seed, n_obs); nombrar(b)
    estados[f"(b) {n_obs} observadas -> anclas"] = b
    c = copy.deepcopy(v.net); nombrar(c); _observar(c, E, datos, seed, n_obs)
    estados[f"(c) anclas -> {n_obs} observadas"] = c
    # (d) como (c), con el repaso del Cortex (`_replay_one`, a su tasa `replay`) también al
    # observar: los recuerdos nombrados (en el espacio de la entrada) se recodifican con el V1
    # actual y vuelven a entrenar las lecturas (diagnóstico: hoy el repaso sólo ocurre al enseñar)
    dd = copy.deepcopy(v.net); nombrar(dd)
    deuda = 0.0
    for i in np.random.default_rng(5000 + seed).permutation(len(datos.y["train"]))[:n_obs]:
        dd.observe(E(datos.X["train"][int(i)]))
        deuda += dd.replay
        while deuda >= 1.0:
            deuda -= 1.0
            dd._replay_one()
    estados[f"(d) anclas -> {n_obs} observadas con repaso"] = dd
    split = SPLIT[0]
    ev = np.random.default_rng(12000 + seed).choice(len(datos.y[split]), size=1000 if tam is TAM["completa"] else 60,
                                                   replace=False)
    for nombre, net in estados.items():
        net.forward(E(datos.X[split][int(ev[0])]))
        nv = nombres_votantes(net)
        ok = np.zeros(len(nv))
        for i in ev:
            net.forward(E(datos.X[split][int(i)]))
            ok += _logp_votantes(net).argmax(1) == int(datos.y[split][int(i)])
        for vn, x in zip(nv, ok / len(ev)):
            out("orden", nombre, f"acierto {vn}", float(x), 0.1, f"{len(ev)} imágenes")
        if net.beta is not None:
            out("orden", nombre, "pesos del árbitro", " ".join(f"{b_:.3f}" for b_ in net.beta), "", "")
        for j, r in redundancia_v1(net).items():
            out("orden", nombre, f"V{j + 1}: coseno mediano con el vecino más cercano", r["mediana"], "", "")


FASES = dict(gvot=fase_gvot, l3=fase_l3, solo=fase_solo, orden=fase_orden)


def resumen():
    """Media, desvío, mínimo y máximo por (fase, variante, métrica) sobre las semillas de
    results/posterior_*_seed*.csv, en results/posterior_resumen.csv."""
    import csv
    filas = {}
    for p in sorted(RESULTS.glob("posterior_*_seed*.csv")):
        with p.open() as f:
            for r in csv.DictReader(f):
                try:
                    v = float(r["valor"])
                except ValueError:
                    continue
                k = (r["prueba"], r["variante"], r["metrica"])
                filas.setdefault(k, dict(v=[], s=[], ref=r["referencia"], nota=r["nota"]))
                filas[k]["v"].append(v); filas[k]["s"].append(int(r["semilla"]))
    log = CsvLog("posterior_resumen", ["fase", "variante", "metrica", "media", "desvio", "min", "max", "semillas",
                                       "por_semilla", "referencia", "nota"])
    for (fa, var, met), d in sorted(filas.items()):
        v = np.array(d["v"])
        log.row(fa, var, met, float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, float(v.min()),
                float(v.max()), len(v), " ".join(f"{x:.4f}" for x in v), d["ref"], d["nota"])
    log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=list(FASES) + ["resumen"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variante", default=None)
    ap.add_argument("--rapida", action="store_true", help="tamaños mínimos (humo), sólo imprime")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--val", action="store_true", help="evaluar en validación (train[:n_pre]) y no en test")
    ap.add_argument("--ep", type=int, default=0, help="episodios de L3 (0 = los de TAM)")
    a = ap.parse_args()
    if a.fase == "resumen":
        resumen()
        return
    if a.val:
        SPLIT[0] = "pre"
    if a.ep:
        TAM["completa"]["ep"] = a.ep
    t0 = time.time()
    if a.rapida:
        FASES[a.fase](a.seed, TAM["rapida"], lambda *r: print(*r, sep="  ", flush=True), a.variante)
        print("segundos", round(time.time() - t0, 1))
        return
    nombre = (f"posterior_{a.fase}{'val' if a.val else ''}" + (f"_{a.variante}" if a.variante else "")
              + (f"_ep{a.ep}" if a.ep else "") + f"_seed{a.seed}")
    if a.skip_existing and e3.completo(RESULTS / f"{nombre}.csv"):
        print("ya está:", nombre)
        return
    log = CsvLog(nombre, HEADER)
    suf = "val" if a.val else ""
    FASES[a.fase](a.seed, TAM["completa"], lambda *r: log.row(r[0] + suf, r[1], a.seed, *r[2:]), a.variante)
    log.row(a.fase + suf, "total", a.seed, "segundos", round(time.time() - t0, 1), "", "")
    log.close()


if __name__ == "__main__":
    main()
