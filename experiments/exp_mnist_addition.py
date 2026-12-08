"""MNIST-addition (Manhaeve et al., 2018, DeepProbLog): pares de imágenes, sólo la suma
(0-18) como etiqueta y la regla de la suma conocida. La percepción nunca ve una etiqueta
de dígito.

Equivalente local de lo que hace DeepProbLog (marginalizar sobre las asignaciones
conjuntas de dígitos y entrenar la percepción con esa probabilidad): el razonamiento
calcula, como inferencia interna acotada, el posterior conjunto

    q(a, b) ∝ p(a | x1)^gamma p(b | x2)^gamma 1[a + b = y]

y la percepción (Cortex) aprende de cada imagen con su marginal como objetivo blando:
aprende de [p + q - p^gamma/Z]_+ (`Cortex.teach(soft=q, gamma=gamma)`, `posterior.credit_target`:
lo que la evidencia movió la creencia templada; con gamma = 1, q - p como DeepProbLog). Online, una sola
pasada, test-then-train (la suma predicha se mide antes de aprender del par).

Referencias publicadas: DeepProbLog 97.2 ± 0.45 % de exactitud en la suma con 30 000
pares, 92.2 ± 1.6 % con 3 000 (varias épocas, backprop). Criterio del proyecto: >= 95 %
por dígito sin etiquetas de dígito.

Protocolo: entrenamiento = pares de MNIST train[:55000] (cada imagen una vez, en el
orden de la semilla); validación = pares de train[55000:] (elige hiperparámetros); test =
pares de t10k, tocado sólo en las corridas finales (--test).

  python experiments/exp_mnist_addition.py --seed S [--variante V] [--pares N] [--test]
Escribe results/integracion3_suma_mnist[val]_<variante>_seed<S>.csv (formato largo).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from common import RESULTS, CsvLog
from bioelastic import Cortex
from bioelastic.datasets import load_mnist
from bioelastic.posterior import SymbolReliability, credit_target, tempered
from exp_vision import CONFIGS, encoder

HEADER = ["prueba", "variante", "semilla", "metrica", "valor", "referencia", "nota"]
A = np.arange(10)
REGLA = (A[:, None] + A[None, :])                 # la suma conocida: a + b


VARIANTES = {
    # gamma: cuánto pesa la percepción en el posterior; h: homeostasis de las salidas
    "base": dict(config="depth2", gamma=1.0, h=0.0),
    "g0.5": dict(config="depth2", gamma=0.5, h=0.0),
    "h": dict(config="depth2", gamma=1.0, h=0.02),
    "d1": dict(config="depth1", gamma=1.0, h=0.0),
    # control: objetivo duro (el máximo del posterior) en vez del blando
    "duro": dict(config="depth2", gamma=1.0, h=0.0, duro=True),
    # ablación del ensayo de conceptos (repaso de la memoria a la proyección: Marconato et al. 2023)
    "sin_repaso": dict(config="depth2", gamma=1.0, h=0.0, kw=dict(replay=0.0)),
    # ACh: gamma sigue a la fiabilidad medida de la percepción (cuán a menudo el par más
    # probable es consistente con la suma) frente a la que declara (contra la
    # auto-confirmación que sostiene los atajos de desplazamientos compensados)
    "ach": dict(config="depth2", gamma=1.0, h=0.0, ach=dict(rate=0.01, lo=0.05, hi=1.0)),
    # EM estocástico: el objetivo es una muestra de la marginal (sale de óptimos locales)
    "muestreo": dict(config="depth2", gamma=1.0, h=0.0, muestreo=True),
    "ach+muestreo": dict(config="depth2", gamma=1.0, h=0.0, muestreo=True, ach=dict(rate=0.01, lo=0.05, hi=1.0)),
    # fiabilidad: gamma = r^2, con r = cuán a menudo el par más probable acertó la suma (por
    # encima del azar). Mientras la percepción no demuestra que acierta, su evidencia casi no
    # pesa en el posterior (no se compromete temprano); un error sostenido en la suma (el
    # código está mal) le baja el peso y reabre el código en vez de consolidarlo. Exponente
    # y piso elegidos en el modelo tabular de prototipos (sale de la trampa d+-1 en 6/6).
    "fiab": dict(config="depth2", gamma=1.0, h=0.0, ach=dict(modo="potencia", k=2.0, rate=0.01, lo=0.02, hi=1.0)),
}
# reapertura: los primeros 2500 pares sin la compuerta (gamma = 1: con la semilla 2 el código
# cae en el atajo) y después con ella: ¿el error sostenido en la suma reabre un código ya
# consolidado?
VARIANTES["fiab_tardia"] = dict(VARIANTES["fiab"], desde=2500)
# + reconsolidación: mientras la fiabilidad medida es baja, lo consolidado se libera
# (Cortex.labilize) y la tasa sube: tasa x (1 + 3 (1 - gamma)), liberación 0.01 (1 - gamma) por par
VARIANTES["fiab_labil"] = dict(VARIANTES["fiab"], labil=dict(tasa=3.0, libera=0.01))
VARIANTES["fiab_tardia_labil"] = dict(VARIANTES["fiab_labil"], desde=2500)
# --- crédito a la percepción (posterior4). Por defecto "delta": la percepción aprende de
# [p + q^g - p^g/Z]_+ (`Cortex.teach(soft=q, gamma=g)`, `posterior.credit_target`): lo que la
# evidencia movió la creencia templada, aplicado a la creencia actual; sin información sobre
# una imagen (cifras bajas de una suma de N cifras con la percepción todavía uniforme) no
# cambia nada. Controles:
#   "objetivo": q^g (lo anterior: con g < 1 empuja hacia p^g/Z, casi plano)
#   "delta_aprox": lo mismo que "delta", calculado en el experimento (la prueba causal)
#   "templado_local" (registro, ya no está en el código): q^g - p_r^g/Z en cada lectura con
#   su propio p_r y sin recorte: sin punto fijo acotado, el código se compromete temprano
VARIANTES["fiab_objetivo"] = dict(VARIANTES["fiab"], credito="objetivo")
# sólo la columna más significativa enseña (con el crédito anterior): ¿los objetivos
# casi planos de las columnas bajas frenan a la percepción?
VARIANTES["fiab_top"] = dict(VARIANTES["fiab_objetivo"], solo_top=True)
VARIANTES["fiab_delta"] = dict(VARIANTES["fiab"], credito="delta_aprox")
# razón de evidencia: p * (q^g / p^g/Z), la creencia propia sin templar actualizada con el
# mensaje del resto (calculado con las creencias templadas de las otras cifras)
VARIANTES["fiab_razon"] = dict(VARIANTES["fiab"], credito="razon")
# sin evidencia no se enseña: si lo que la evidencia movió la creencia (distancia de
# variación total entre el objetivo y la creencia) es menor que ev_min, esa imagen no
# aprende nada (tampoco estructura ni repaso). fiab_ev: la prueba causal, en el
# experimento; ahora es la red por defecto (`Cortex(evidence_min=1/(2C))`). Control:
# fiab_sin_ev, la red sin esa regla.
VARIANTES["fiab_ev"] = dict(VARIANTES["fiab"], ev_min=0.05)
VARIANTES["fiab_sin_ev"] = dict(VARIANTES["fiab"], kw=dict(evidence_min=0.0))
VARIANTES["fiab_top_delta"] = dict(VARIANTES["fiab"], solo_top=True)
# fiabilidad por símbolo (`posterior.SymbolReliability`): cada columna es un desenlace
# observable; la precisión de cada símbolo se estima con EM en línea (Dawid y Skene) y cada
# imagen pesa en el posterior con el gamma de su símbolo más probable
VARIANTES["simbolo"] = dict(VARIANTES["fiab"], simbolo=dict(k=2.0, rate=0.05, lo=0.02, hi=1.0, mode="power"))
# k = 1: gamma_c = rho_c^2 (con k = 2, rho^4: la compuerta global de N = 1, donde r = rho^2 por par)
VARIANTES["simbolo_k1"] = dict(VARIANTES["simbolo"], simbolo=dict(k=1.0, rate=0.05, lo=0.02, hi=1.0, mode="power"))
# calibración: gamma lleva la certeza declarada a la precisión medida del símbolo. LA RED POR
# DEFECTO desde posterior5 (antes "fiab", la compuerta global, que queda como control)
VARIANTES["simbolo_cal"] = dict(VARIANTES["simbolo"], simbolo=dict(rate=0.05, lo=0.02, hi=1.0, mode="calibrate"))
DEFECTO = "simbolo_cal"     # la red por defecto: la usan todas las pruebas (exp_estabilidad incluida)


AZAR_PAR = 0.067        # P(dos dígitos al azar sumen lo observado) = sum_y P(y)^2


class Fiabilidad:
    """ACh: incertidumbre esperada del canal perceptivo. Lleva, con promedios móviles, la
    frecuencia con que el par de dígitos más probable es consistente con la suma
    observada (r_par: evidencia que no pasa por el prior de la percepción) y la certeza
    que la percepción declara; gamma es el exponente que lleva una a la otra
    (`bioelastic.posterior.gamma_for`) y descuenta la evidencia perceptiva en el
    posterior cuando la percepción es menos fiable de lo que cree."""

    def __init__(self, rate=0.01, lo=0.05, hi=1.0, modo="calibracion", k=2.0):
        self.rate, self.lo, self.hi = float(rate), float(lo), float(hi)
        self.modo, self.k = modo, float(k)
        self.r = None; self.d = None; self.gamma = 1.0 if modo == "calibracion" else self.lo
        from bioelastic.posterior import ReliabilityGate
        self.compuerta = ReliabilityGate(AZAR_PAR, self.k, self.rate, self.lo, self.hi)   # modo "potencia"

    def actualizar(self, p1, p2, y):
        from bioelastic.posterior import gamma_for
        ok = float(int(np.argmax(p1)) + int(np.argmax(p2)) == int(y))
        dec = 0.5 * (float(p1.max()) + float(p2.max()))
        if self.r is None:
            self.r, self.d = (ok, dec) if self.modo == "calibracion" else (AZAR_PAR, dec)
        if self.modo != "calibracion":                   # `bioelastic.posterior.ReliabilityGate`
            g = self.compuerta.update(bool(ok))
            self.r, self.gamma = self.compuerta.r, self.compuerta.gamma
            return g
        self.r += self.rate * (ok - self.r); self.d += self.rate * (dec - self.d)
        self.gamma = float(np.clip(gamma_for(self.d, max(self.r, 1e-3) ** 0.5), self.lo, self.hi))
        return self.gamma


def posterior_suma(p1, p2, y, gamma=1.0):
    """Posterior conjunto sobre (a, b) dada la suma y; marginales de cada imagen. `gamma`:
    uno solo o uno por imagen, (g1, g2)."""
    g1, g2 = (gamma, gamma) if np.isscalar(gamma) else gamma
    q = (p1[:, None] ** g1) * (p2[None, :] ** g2) * (REGLA == int(y))
    z = q.sum()
    if z <= 0:
        q = (REGLA == int(y)).astype(float); z = q.sum()
    q = q / z
    return q, q.sum(1), q.sum(0)


def suma_predicha(p1, p2) -> int:
    """La suma más probable bajo la percepción: argmax_y sum_{a+b=y} p(a) p(b)."""
    J = p1[:, None] * p2[None, :]
    return int(np.argmax(np.bincount(REGLA.ravel(), weights=J.ravel(), minlength=19)))


class Red:
    def __init__(self, cfg, seed):
        self.net = Cortex((28, 28, 1), 10, seed=seed, homeostasis=cfg["h"],
                          **dict(CONFIGS[cfg["config"]], **cfg.get("kw", {})))
        self.E = encoder()

    def p(self, img):
        self.net.forward(self.E(img))
        return self.net._p().astype(np.float64)

    def aprender(self, img, q, duro=False, gain=1.0, gamma=1.0, belief=None):
        """`gamma`: con qué exponente de la percepción se calculó el posterior q, y `belief`
        la creencia con la que se calculó (`Cortex.teach(gamma=..., belief=...)`,
        `posterior.credit_target`; gamma = 1: q)."""
        self.net.forward(self.E(img))
        if duro:
            self.net.teach(int(np.argmax(q)), gain=gain, inferred=True)
        else:
            self.net.teach(soft=q, gain=gain, inferred=True, gamma=gamma, belief=belief)


def evaluar(red, X, y, pares, meta=None):
    """Suma (par) y dígito (imagen) en `pares` pares de (X, y), sin aprender. Con `meta`
    (dict) guarda confianza y acierto de cada dígito y de cada suma (metacognición)."""
    ok_s = ok_d = 0; conf = np.zeros((10, 10), dtype=np.int64)
    for i in range(pares):
        a, b = 2 * i, 2 * i + 1
        p1, p2 = red.p(X[a]), red.p(X[b])
        s_hat = suma_predicha(p1, p2)
        ok_s += s_hat == int(y[a]) + int(y[b])
        for p, t in ((p1, y[a]), (p2, y[b])):
            conf[int(t), int(np.argmax(p))] += 1
            if meta is not None:
                meta.setdefault("pd", []).append(float(p.max())); meta.setdefault("okd", []).append(int(np.argmax(p)) == int(t))
        if meta is not None:
            J = p1[:, None] * p2[None, :]
            ps = np.bincount(REGLA.ravel(), weights=J.ravel(), minlength=19)
            meta.setdefault("ps", []).append(float(ps[s_hat])); meta.setdefault("oks", []).append(s_hat == int(y[a]) + int(y[b]))
    return ok_s / pares, float(np.trace(conf) / conf.sum()), conf


def correr(var, seed, n_pares, test, out, extra, cada=2500, diag=0):
    """`diag` > 0: cada `diag` pares mide, sobre 300 imágenes fijas de validación, la
    fracción en la identidad y en d+-1, la certeza declarada y cuántas sumas ancla (0 y 18:
    una sola explicación) y casi ancla (1 y 17) hubo: cuándo se compromete el código."""
    cfg = VARIANTES[var]
    Xtr, ytr, Xte, yte = load_mnist()
    orden = np.random.default_rng(seed).permutation(55000)
    Xf, yf = Xtr[orden], ytr[orden]
    if test:
        Xe, ye = Xte, yte; n_eval = 5000
    else:
        Xe, ye = Xtr[55000:], ytr[55000:]; n_eval = 2500
    red = Red(cfg, seed)
    sim = SymbolReliability(**cfg["simbolo"]) if cfg.get("simbolo") else None
    fia = Fiabilidad(**cfg["ach"]) if cfg.get("ach") and sim is None else None
    rng = np.random.default_rng(30_000 + seed)
    hits = []; gam = []; t0 = time.time()
    anclas = [0, 0]
    Xd, yd = Xtr[55000:55300], ytr[55000:55300].astype(int)
    for i in range(n_pares):
        x1, x2 = Xf[2 * i], Xf[2 * i + 1]
        s = int(yf[2 * i]) + int(yf[2 * i + 1])
        p1, p2 = red.p(x1), red.p(x2)
        hits.append(suma_predicha(p1, p2) == s)              # test-then-train
        g = fia.actualizar(p1, p2, s) if fia is not None else cfg["gamma"]
        if i < cfg.get("desde", 0):
            g = 1.0
        g1 = g2 = g
        if sim is not None:                     # un exponente por imagen (`SymbolReliability`)
            g1, g2 = sim.gamma(p1), sim.gamma(p2)
            sim.observe_sum([p1], [p2], [s % 10], s // 10)   # una columna: a + b = s
            g = 0.5 * (g1 + g2)
        gam.append(g)
        _, q1, q2 = posterior_suma(p1, p2, s, (g1, g2))
        if cfg.get("muestreo"):
            q1 = np.eye(10)[int(rng.choice(10, p=q1 / q1.sum()))]
            q2 = np.eye(10)[int(rng.choice(10, p=q2 / q2.sum()))]
        gan = 1.0
        if cfg.get("labil") and i >= cfg.get("desde", 0):
            lb = cfg["labil"]
            gan = 1.0 + lb["tasa"] * (1.0 - g)
            red.net.labilize(lb["libera"] * (1.0 - g))
        dl = cfg.get("credito", "delta") == "delta" and not cfg.get("muestreo")
        red.aprender(x1, q1, cfg.get("duro", False), gan, g1 if dl else 1.0, p1)
        red.aprender(x2, q2, cfg.get("duro", False), gan, g2 if dl else 1.0, p2)
        if diag:
            anclas[0] += s in (0, 18); anclas[1] += s in (1, 17)
            if (i + 1) % diag == 0:
                ps = [red.p(x) for x in Xd]
                arg = np.array([int(np.argmax(x)) for x in ps])
                out("suma_mnist", var, f"diag identidad par={i + 1}", float(np.mean(arg == yd)), "", "")
                out("suma_mnist", var, f"diag vecinos d+-1 par={i + 1}", float(np.mean(np.abs(arg - yd) == 1)), "", "")
                out("suma_mnist", var, f"diag certeza declarada par={i + 1}", float(np.mean([x.max() for x in ps])), "", "")
                out("suma_mnist", var, f"diag suma prequential par={i + 1}", float(np.mean(hits[-diag:])), "", "")
                out("suma_mnist", var, f"diag gamma par={i + 1}", float(np.mean(gam[-diag:])), "", "")
                out("suma_mnist", var, f"diag anclas (0, 18) acumuladas par={i + 1}", anclas[0], anclas[1], "casi anclas (1, 17) en referencia")
        if (i + 1) % cada == 0:
            out("suma_mnist", var, f"curva suma prequential par={i + 1}", float(np.mean(hits[-cada:])), "", "")
            if fia is not None:
                out("suma_mnist", var, f"curva gamma par={i + 1}", float(np.mean(gam[-cada:])), "", "ACh")
    out("suma_mnist", var, "segundos entrenamiento", round(time.time() - t0, 1), "", f"{n_pares} pares")
    meta: dict = {}
    acc_s, acc_d, conf = evaluar(red, Xe, ye, n_eval, meta)
    nombre = "test" if test else "validación"
    from bioelastic.metacog import auroc, ece
    for k, (c_, o_) in (("dígito", ("pd", "okd")), ("suma", ("ps", "oks"))):
        cc, oo = np.array(meta[c_]), np.array(meta[o_], dtype=bool)
        out("suma_mnist", var, f"AUROC error {k} ({nombre}): 1-confianza", auroc(1 - cc, ~oo), 0.85, "criterio >= 0.85")
        out("suma_mnist", var, f"ECE {k} ({nombre})", ece(cc, oo)[0], 0.05, "criterio <= 0.05")
    out("suma_mnist", var, f"exactitud suma ({nombre})", acc_s, 0.972 if test else "", "DeepProbLog 30k pares: 0.972")
    out("suma_mnist", var, f"exactitud dígito ({nombre})", acc_d, 0.95, "criterio del proyecto")
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-conf)
    out("suma_mnist", var, f"pureza dígito ({nombre})", float(conf[r, c].sum() / conf.sum()), "", "mejor biyección")
    out("suma_mnist", var, "neuronas", red.net.stats()["neurons"], "", "")
    extra[var] = dict(confusion=conf.tolist())


def diag_percepcion(red, Xd, yd, out) -> float:
    """Sobre imágenes fijas de validación (las etiquetas sólo miden): exactitud por clase,
    pureza con la mejor biyección (¿separa los dígitos aunque no los nombre bien?), uso de
    las salidas, certeza declarada y 1-NN dejando uno afuera sobre el código del área
    sensorial más alta (¿la representación ya separa los dígitos?). Devuelve la exactitud."""
    from scipy.optimize import linear_sum_assignment
    ps, codes = [], []
    for x in Xd:
        ps.append(red.p(x))
        codes.append(red.net._codes[-1].ravel().astype(np.float64) if red.net._codes else red.E(x).ravel())
    arg = np.array([int(np.argmax(p)) for p in ps])
    conf = np.zeros((10, 10)); np.add.at(conf, (yd, arg), 1)
    r, c = linear_sum_assignment(-conf)
    out("pureza", float(conf[r, c].sum() / conf.sum()), "mejor biyección dígito -> salida")
    por = conf.diagonal() / np.maximum(conf.sum(1), 1)
    out("min por clase", float(por.min()), " ".join(f"{v:.2f}" for v in por))
    pre = conf.diagonal() / np.maximum(conf.sum(0), 1)
    out("precisión por salida", float(pre.mean()), " ".join(f"{v:.2f}" for v in pre))
    u = conf.sum(0) / conf.sum(); u = u[u > 0]
    out("uso salidas (entropía/ln10)", float(-(u * np.log(u)).sum() / np.log(10)), "")
    out("certeza", float(np.mean([p.max() for p in ps])), "")
    C = np.array(codes); C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    S = C @ C.T; np.fill_diagonal(S, -np.inf)
    out("1-NN código", float(np.mean(yd[np.argmax(S, 1)] == yd)), "código del área más alta, coseno")
    return float(np.mean(arg == yd))


def correr_n(var, seed, N, test, out, extra, cada=500, max_ej=None, diag=0):
    """MNIST-addition de N cifras (protocolo de DeepProbLog y sucesores): dos números de N
    cifras, cada cifra una imagen; la etiqueta es la suma entera. Una sola pasada: cada
    imagen de train[:55000] se usa una vez (55000 // (2N) ejemplos). El razonamiento
    calcula el posterior conjunto sobre todas las cifras y los acarreos dada la suma
    (`chain_posterior` con la suma conocida: las cifras de la suma y el acarreo final) y la
    percepción aprende cada imagen con su marginal (objetivo blando). Predicción: la suma de
    los dígitos más probables. Test: t10k en grupos de 2N imágenes."""
    from bioelastic.posterior import chain_posterior, known_sum_factor
    cfg = VARIANTES[var]
    Xtr, ytr, Xte, yte = load_mnist()
    orden = np.random.default_rng(seed).permutation(55000)
    Xf, yf = Xtr[orden], ytr[orden]
    Xe, ye = (Xte, yte) if test else (Xtr[55000:], ytr[55000:])
    red = Red(cfg, seed)
    n_ej = 55000 // (2 * N) if max_ej is None else int(max_ej)
    pot = 10 ** np.arange(N)
    hits = []; t0 = time.time()
    ach = cfg.get("ach") if (cfg.get("ach") or {}).get("modo") == "potencia" else None
    r_ej = 0.0; gamma = ach["lo"] if ach else cfg["gamma"]
    sim = SymbolReliability(**cfg["simbolo"]) if cfg.get("simbolo") else None
    cada = int(diag) if diag else cada
    Xd, yd = Xtr[55000:55300], ytr[55000:55300].astype(int)
    cred = np.zeros((N, 3)); gam = []; saltos = np.zeros(N); evid = np.zeros((N, 3))
    for k in range(n_ej):
        idx = np.arange(2 * N * k, 2 * N * (k + 1))
        da, db = yf[idx[:N]].astype(int), yf[idx[N:]].astype(int)       # cifra menos significativa primero
        s = int(da @ pot + db @ pot)
        pa = [red.p(Xf[i]) for i in idx[:N]]; pb = [red.p(Xf[i]) for i in idx[N:]]
        pred = int(np.array([int(np.argmax(x)) for x in pa]) @ pot + np.array([int(np.argmax(x)) for x in pb]) @ pot)
        hits.append(pred == s)                                            # test-then-train
        digs = [(s // 10 ** i) % 10 for i in range(N)]
        ps_all = pa + pb
        if sim is not None:                     # un exponente por imagen: el de su símbolo más probable
            g_img = [sim.gamma(x) for x in ps_all]
            gamma = (g_img[:N], g_img[N:])
            sim.observe_sum(pa, pb, digs, s // 10 ** N)     # desenlace observable de cada columna
        else:
            g_img = [gamma] * (2 * N)
        qa, qb, _, _, _ = chain_posterior(pa, pb, [known_sum_factor(d) for d in digs], np.eye(2)[s // 10 ** N],
                                          gamma)
        credito = cfg.get("credito", "delta")
        if credito == "delta_aprox":            # q^g - pi^g sobre el p global (prueba causal)
            tg = []
            for p_, q_, g_ in zip(ps_all, list(qa) + list(qb), g_img):
                t_ = np.maximum(p_ + q_ - tempered(p_, g_), 0.0)
                tg.append(t_ / t_.sum())
        elif credito == "razon":
            tg = []
            for p_, q_, g_ in zip(ps_all, list(qa) + list(qb), g_img):
                t_ = np.maximum(p_, 1e-12) * q_ / tempered(p_, g_)
                tg.append(t_ / t_.sum())
        else:
            tg = list(qa) + list(qb)
        if diag:                                # crédito por posición (las etiquetas sólo miden)
            for j, (p_, q_, t_) in enumerate(zip(ps_all, list(qa) + list(qb), tg)):
                d_ = int(yf[idx[j]]); col = j % N
                cr = (credit_target(p_, q_, g_img[j])[d_] if credito == "delta" else t_[d_]) - p_[d_]
                cred[col] += (q_[d_], cr, 1.0)
                m_ = q_ / tempered(p_, g_img[j]); m_ = m_ / m_.sum()     # el mensaje (`Cortex.teach`)
                tv = 0.5 * float(np.abs(m_ - 0.1).sum())
                evid[col] += (tv, float(tv >= red.net.evidence_min), float(m_[d_]))
        gam.append(float(np.mean(g_img)))
        if ach and sim is None:                                 # fiabilidad por par de cifras: r_ej^(1/N); gamma = eso^k
            r_ej += ach["rate"] * (float(pred == s) - r_ej)
            gamma = float(np.clip(max(r_ej, 0.0) ** (ach["k"] / N), ach["lo"], ach["hi"]))
        for j, (i, q) in enumerate(zip(idx, tg)):
            if cfg.get("solo_top") and j % N != N - 1:
                continue
            if cfg.get("ev_min"):
                t_ = credit_target(ps_all[j], q, g_img[j]) if credito == "delta" else q
                if 0.5 * float(np.abs(t_ - ps_all[j]).sum()) < cfg["ev_min"]:
                    saltos[j % N] += 1
                    continue
            red.aprender(Xf[i], q, cfg.get("duro", False), gamma=g_img[j] if credito == "delta" else 1.0,
                         belief=ps_all[j])
        if (k + 1) % cada == 0:
            out("suma_mnist", var, f"N={N} curva suma prequential ej={k + 1}", float(np.mean(hits[-cada:])), "", "")
            if diag:
                acc = diag_percepcion(red, Xd, yd, lambda m, v, n="": out("suma_mnist", var, f"N={N} diag {m} ej={k + 1}", v, "", n))
                out("suma_mnist", var, f"N={N} diag dígito ej={k + 1}", acc, "", "300 imágenes de validación")
                out("suma_mnist", var, f"N={N} diag gamma ej={k + 1}", float(np.mean(gam[-cada:])), "", "")
                if sim is not None:
                    out("suma_mnist", var, f"N={N} diag rho min ej={k + 1}", float(sim.rho.min()), "",
                        " ".join(f"{v:.2f}" for v in sim.rho))
                for col in range(N):
                    e_ = evid[col] / max(cred[col, 2], 1.0)
                    out("suma_mnist", var, f"N={N} diag col{col} evidencia TV ej={k + 1}", float(e_[0]), "",
                        "variación total media del mensaje q / p^g respecto del uniforme")
                    out("suma_mnist", var, f"N={N} diag col{col} con evidencia ej={k + 1}", float(e_[1]), "",
                        "fracción de imágenes con mensaje >= evidence_min (las que aprenden)")
                    out("suma_mnist", var, f"N={N} diag col{col} mensaje[verdad] ej={k + 1}", float(e_[2]), "",
                        "masa del mensaje en la cifra verdadera (azar 0.1)")
                evid[:] = 0.0
                for col in range(N):
                    c_ = cred[col] / max(cred[col, 2], 1.0)
                    out("suma_mnist", var, f"N={N} diag col{col} q[verdad] ej={k + 1}", float(c_[0]), "", "objetivo en la cifra verdadera")
                    out("suma_mnist", var, f"N={N} diag col{col} crédito ej={k + 1}", float(c_[1]), "",
                        "media de (objetivo - p)[verdad]: > 0 empuja hacia la cifra verdadera")
                cred[:] = 0.0
                if cfg.get("ev_min"):
                    for col in range(N):
                        out("suma_mnist", var, f"N={N} diag col{col} sin evidencia ej={k + 1}",
                            float(saltos[col] / (2 * cada)), "", "fracción de imágenes que no aprenden")
                    saltos[:] = 0.0
    out("suma_mnist", var, f"N={N} segundos entrenamiento", round(time.time() - t0, 1), "", f"{n_ej} ejemplos")
    n_t = len(ye) // (2 * N) if test else 2500 // N
    if max_ej is not None:
        n_t = min(n_t, int(max_ej))
    ok = 0; okd = 0; nd = 0
    for k in range(n_t):
        idx = np.arange(2 * N * k, 2 * N * (k + 1))
        da, db = ye[idx[:N]].astype(int), ye[idx[N:]].astype(int)
        ps = [int(np.argmax(red.p(Xe[i]))) for i in idx]
        ok += int(np.array(ps[:N]) @ pot + np.array(ps[N:]) @ pot) == int(da @ pot + db @ pot)
        okd += sum(int(a == b) for a, b in zip(ps, ye[idx])); nd += 2 * N
    nombre = "test" if test else "validación"
    out("suma_mnist", var, f"N={N} exactitud suma ({nombre})", ok / n_t, "", f"{n_t} ejemplos")
    out("suma_mnist", var, f"N={N} exactitud dígito ({nombre})", okd / nd, "", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variante", default=DEFECTO, help=f"{DEFECTO} = la red por defecto")
    ap.add_argument("--pares", type=int, default=27500)
    ap.add_argument("--test", action="store_true", help="evaluar en test (sólo corridas finales)")
    ap.add_argument("--skip-existing", action="store_true", help="no correr si la salida ya está completa")
    ap.add_argument("--cifras", type=int, default=1, help="cifras de cada sumando (1 = el par original)")
    ap.add_argument("--diag", type=int, default=0, help="diagnóstico del compromiso cada tantos pares")
    ap.add_argument("--ejemplos", type=int, default=None, help="N cifras: tope de ejemplos (validación corta)")
    ap.add_argument("--cadena", action="store_true", help="N = 1 con el flujo de N cifras (diagnóstico comparable)")
    a = ap.parse_args()
    tag = "" if a.test else "val"
    nombre = f"integracion3_suma_mnist{tag}_{a.variante}_p{a.pares}_seed{a.seed}" if a.cifras == 1 and not a.cadena else \
        f"integracion3_suma_mnist{tag}_{a.variante}_N{a.cifras}" + (f"_e{a.ejemplos}" if a.ejemplos else "") + f"_seed{a.seed}"
    if a.diag:
        nombre = nombre.replace("suma_mnist", "suma_mnistdiag", 1)
    from exp_integration3 import completo
    if a.skip_existing and completo(RESULTS / f"{nombre}.csv"):
        print("ya está:", nombre)
        return
    log = CsvLog(nombre, HEADER)
    extra: dict = {}
    t0 = time.time()
    fn = lambda *r: log.row(r[0] + tag, r[1], a.seed, *r[2:])  # noqa: E731
    if a.cifras == 1 and not a.cadena:
        correr(a.variante, a.seed, a.pares, a.test, fn, extra, diag=a.diag)
    else:
        correr_n(a.variante, a.seed, a.cifras, a.test, fn, extra, max_ej=a.ejemplos, diag=a.diag)
    log.row("suma_mnist" + tag, "total", a.seed, "segundos", round(time.time() - t0, 1), "", "")
    log.close()
    (RESULTS / f"{nombre}.json").write_text(json.dumps(extra))


if __name__ == "__main__":
    main()
