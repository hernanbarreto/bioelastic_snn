"""Líneas exploratorias: cambios de dominio (README 8.5). Pruebas de concepto chicas, fuera del
default, con semillas piloto (100 en adelante): 100 y 101 eligen la tasa de cada aprendiz y las
siguientes miden. Ningún resultado de acá pasa al default sin una prueba formal preinscrita.

Tres bancos, uno por concepto con prueba propia:

  laplace    Historia en el dominio de Laplace (Shankar y Howard 2012). Una fuente con reglas de
             orden 2 (s_{t+1} = T[s_{t-1}, s_t]) cuyo atractor es un ciclo, como en W2; la regla
             cambia cada C pasos. Condiciones: «nuevas12» (ciclos nuevos de largo 12, como W2),
             «nuevasL» (largo al azar en {8, 10, 12, 14, 16}) y «vuelven» (3 tablas que se
             repiten en orden). Entradas de la misma red H3c (ocultas 32 y 32):
               base      símbolo actual y anterior (8 líneas): la entrada vigente
               retardoD  los últimos D símbolos, una línea por símbolo y retardo (4D líneas)
               laplaceN  símbolo actual más N trazas por símbolo, F_j = (1 - r_j) sum_k r_j^k x_{t-k},
                         r_j = exp(-1/tau_j), tau_j geométricas de 1 a 64 pasos (4 + 4N líneas)
               tabla     la tabla de pares (techo descriptivo, como el aprendiz mínimo)
               <x>_logit la misma entrada con la salida en el dominio log-odds (ver expansion)
             Pares del mismo tamaño: retardo5 contra laplace4 (20 líneas) y retardo17 contra
             laplace16 (68 líneas).

  expansion  Expansión a más dimensiones (Cover 1965; Poirazi, Brannon y Mel 2003; Plate 1995;
             Kanerva 2009). El banco de conjunciones (exp_conjunciones.flujo), con las tablas fijas
             («fijo») o cambiadas a la mitad («cambio»). Todos con la regla de salida de H3c:
               h3c       ocultas 32 y 32 que aprenden (el default)
               h3c128    una oculta de 128 que aprende (control de tamaño)
               res128    una capa fija al azar de 128 sigmoides (expansión de Cover)
               kwta128   la misma proyección con las 16 más activas en 1 y el resto en 0
                         (expansión rala, como las células de Kenyon o los granos del cerebelo)
               ramas128  4 neuronas de salida con 32 ramas dendríticas sigmoides cada una; ramas y
                         soma aprenden con el error de su propia neurona (crédito dentro de la neurona)
               fase128   64 fasores: cos y sin de Theta x, con Theta al azar en [0, 2 pi). Con
                         entrada one-hot es la unión de FHRR (Plate 1995): las fases de los ítems
                         activos se suman, es decir, la convolución circular hecha como producto en el
                         dominio de Fourier; también son rasgos de Fourier al azar
               tabla32   una línea por conjunción (fuente, anterior, actual): el código tabular,
                         referencia hecha a mano
               <x>_logit la misma con la salida que aprende con el error en el dominio log-odds,
                         d = t - e (hallazgo derivado: con la regla de salida de H3c, una salida
                         saturada no desaprende, porque su ganancia gain (1 - e) se anula)

  modos      Diagonalizar el aprendizaje en modos (Saxe, McClelland y Ganguli 2013). MNIST
             permutado corto: 5 tareas de 10 000 imágenes, una pasada, lotes de 10, red
             784-256-256-10, test de 2 000 imágenes por tarea. Cada capa cambia la traza
             presináptica x por x P antes de aplicar la regla H3c:
               h3c       P = I (el default, sin protección)
               vel       P = media(diag S) (S + eps I)^-1, S la covarianza móvil de la entrada:
                         velocidad propia por modo (cada modo aprende en el mismo tiempo)
               duro      P = I - U U^T, U los modos propios de las tareas anteriores que explican la
                         fracción tau de su energía (la proyección de HLOP y GPM, idealizada)
               suave     P = (I + R / alfa)^-1, R la correlación acumulada de las tareas anteriores:
                         en la base propia, cada modo se protege con el factor 1 / (1 + lambda / alfa)
                         (OWM, Zeng et al. 2019)
               logit, vel_logit   h3c y vel con la salida en log-odds (d = t - e; ver expansion)
             duro y suave reciben el fin de cada tarea como dato (oráculo) y calculan los modos con
             álgebra lineal exacta: es la versión idealizada, para separar el concepto del disparo
             por sorpresa y del circuito hebbiano. Control de velocidad: h3c_rapida, la misma h3c
             con la tasa de su grilla de mejor acierto en línea. Referencia no bioplausible: van,
             SGD con ReLU y softmax (exp_externo.MLPRelu), elegido por el acierto en línea.

Uso: python experiments/exploracion_dominios.py <banco> calibrar | medir [s0-s1] | resumen
     python experiments/exploracion_dominios.py todo
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "experiments"))

from bioelastic.dendritas.rate import RateNet  # noqa: E402

SALIDA = RAIZ / "results" / "exploracion" / "dominios"
PILOTO_CAL = (100, 101)
PILOTO_MED = tuple(range(102, 122))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# ============================================================================ regla H3c
class H3c(RateNet):
    """H3c en tasas (exp_conjunciones.RateSym): pb 0.5, p = clip(pb + amp h u), d = (p - pb) e / amp.
    fijas: número de capas de abajo que no aprenden (1 = reservorio de una capa)."""

    def __init__(self, sizes, eta, seed, amp=0.125, fijas=0, salida="h3c"):
        super().__init__(sizes, mode="burst", eta=eta, seed=seed, pb=0.5, alpha=4.0)
        self.amp, self.fijas, self.salida = amp, fijas, salida

    def deltas(self, e, target, mode=None):
        L, amp, pb = self.L, self.amp, self.pb
        d = [None] * (L + 1)
        if self.salida == "logit":
            # error en el dominio log-odds: d = t - e, el cambio del potencial que pide la entropía
            # cruzada; sin los factores e y gain (1 - e), que se anulan cuando la salida satura
            d[L] = (target - e[L]).astype(e[L].dtype)
        else:
            h = self.gain * (1 - e[L])
            p = np.clip(pb + amp * h * (target - e[L]), 0.0, 1.0)
            d[L] = (p - pb) * e[L] / amp
        for l in range(L - 1, self.fijas, -1):
            h = self.gain * (1 - e[l])
            p = np.clip(pb + amp * h * (self.Y[l] @ d[l + 1]), 0.0, 1.0)
            d[l] = (p - pb) * e[l] / amp
        return d

    def step(self, x, target):
        e = self.forward(x)
        d = self.deltas(e, target)
        for l in range(self.fijas + 1, self.L + 1):
            self.W[l] += self.eta * np.outer(d[l], e[l - 1])
            self.b[l] += self.eta * d[l]
        return e


class Lectura:
    """Rasgos fijos phi(x) y una capa de salida con la regla de H3c (lo único que aprende)."""

    def __init__(self, rasgos, D, K, eta, seed, salida="h3c"):
        self.rasgos = rasgos
        self.net = H3c([D, K], eta, seed, salida=salida)

    def step(self, x, target):
        return self.net.step(self.rasgos(x), target)


class Ramas:
    """K neuronas de salida con B ramas dendríticas sigmoides cada una (Poirazi, Brannon y Mel
    2003: la piramidal como red de dos capas). La rama b de la neurona k: a = sig(g (V_kb x + c) - 2);
    el soma: e_k = sig(g (w_k a_k + b_k) - 2). El soma aprende con la regla de salida de H3c y cada
    rama con el error de su propia neurona, que le llega por su peso hacia el soma (crédito
    dentro de la neurona: ninguna señal cruza a otra neurona)."""

    def __init__(self, n, K, B, eta, seed, amp=0.125, gain=4.0):
        rng = np.random.default_rng(seed)
        f32 = np.float32
        self.K, self.B, self.eta, self.amp, self.gain, self.pb = K, B, eta, amp, gain, 0.5
        self.V = (rng.standard_normal((K, B, n)) / np.sqrt(n)).astype(f32)
        self.c = np.zeros((K, B), f32)
        self.w = (rng.standard_normal((K, B)) / np.sqrt(B)).astype(f32)
        self.b = np.zeros(K, f32)

    def step(self, x, target):
        x = np.asarray(x, np.float32)
        g = self.gain
        a = _sig(g * (self.V @ x + self.c) - 2.0)                 # K x B
        e = _sig(g * ((self.w * a).sum(1) + self.b) - 2.0)         # K
        h = g * (1 - e)
        p = np.clip(self.pb + self.amp * h * (target - e), 0.0, 1.0)
        d = (p - self.pb) * e / self.amp                           # el delta del soma (H3c)
        da = d[:, None] * self.w * g * a * (1 - a)                 # rama: su peso hacia el soma
        self.w += self.eta * d[:, None] * a
        self.b += self.eta * d
        self.V += self.eta * da[:, :, None] * x[None, None, :]
        self.c += self.eta * da
        return [x, a.ravel(), e]


def red_secuencias(nombre, n, K, eta, seed):
    """Aprendiz H3c de 32 y 32 sobre n líneas de entrada (<x>_logit: salida en log-odds)."""
    return H3c([n, 32, 32, K], eta, seed, salida="logit" if nombre.endswith("_logit") else "h3c")


# ============================================================================ banco laplace
TAUS_MAX = 64.0
CONDICIONES_LAPLACE = ("nuevas12", "nuevasL", "vuelven")
ENTRADAS_LAPLACE = ("base", "retardo5", "laplace4", "retardo17", "laplace16", "tabla",
                    "base_logit", "laplace16_logit")
GRILLA_LAPLACE = (0.003, 0.01, 0.03, 0.1, 0.3)
N_LAPLACE, C_LAPLACE = 60_000, 3_000
LARGOS = (8, 10, 12, 14, 16)


def ciclo(L, rng, max_orden1=0.34):
    """Tabla de orden 2 cuyo atractor es un ciclo de largo L con los 4 símbolos y L pares distintos
    (el algoritmo de Mundo.tabla_ciclo). Si no hay ciclo con acierto de orden 1 <= max_orden1, se
    relaja el tope de a 0.04."""
    from bioelastic.mundo.mundo import acierto_orden1
    tope = max_orden1
    while True:
        for _ in range(20_000):
            c = rng.integers(0, 4, L)
            pares = {(int(c[i]), int(c[(i + 1) % L])) for i in range(L)}
            if len(pares) < L or len(set(c.tolist())) < 4:
                continue
            if acierto_orden1(c) <= tope + 1e-12:
                break
        else:
            tope += 0.04
            continue
        break
    T = np.empty((4, 4), dtype=int)
    sig = {(int(c[i]), int(c[(i + 1) % L])): int(c[(i + 2) % L]) for i in range(L)}
    for a in range(4):
        for b in range(4):
            if (a, b) in sig:
                T[a, b] = sig[(a, b)]
            else:
                suc = [int(c[(i + 1) % L]) for i in range(L) if c[i] == b]
                T[a, b] = suc[int(rng.integers(len(suc)))]
    return T


def secuencia(semilla, condicion, n=N_LAPLACE, C=C_LAPLACE):
    """(s, cambios): la secuencia de símbolos s[0..n] y los pasos de cambio de regla. s[t+1] es el
    objetivo en el paso t."""
    rng = np.random.default_rng(7_919 * (semilla + 1) + len(condicion))
    nseg = -(-n // C)
    if condicion == "nuevas12":
        tablas = [ciclo(12, rng) for _ in range(nseg)]
    elif condicion == "nuevasL":
        tablas = [ciclo(int(rng.choice(LARGOS)), rng) for _ in range(nseg)]
    elif condicion == "vuelven":
        tres = [ciclo(int(rng.choice(LARGOS)), rng) for _ in range(3)]
        tablas = [tres[i % 3] for i in range(nseg)]
    else:
        raise ValueError(condicion)
    s = np.zeros(n + 1, np.int64)
    s[0], s[1] = rng.integers(4), rng.integers(4)
    for t in range(1, n):
        T = tablas[t // C]
        s[t + 1] = T[s[t - 1], s[t]]
    return s, list(range(C, n, C))


def taus(N):
    return np.geomspace(1.0, TAUS_MAX, N)


def entradas(nombre, s):
    """Matriz (n, lineas) de la entrada en cada paso t (predecir s[t+1] con lo visto hasta t)."""
    n = len(s) - 1
    oh = np.eye(4, dtype=np.float32)[s[:n]]
    if nombre == "base":
        prev = np.vstack([np.zeros((1, 4), np.float32), oh[:-1]])
        return np.hstack([oh, prev])
    if nombre.startswith("retardo"):
        D = int(nombre[7:])
        cols = [np.vstack([np.zeros((k, 4), np.float32), oh[: n - k]]) for k in range(D)]
        return np.hstack(cols)
    if nombre.startswith("laplace"):
        N = int(nombre[7:])
        r = np.exp(-1.0 / taus(N))
        F = np.zeros((n, N, 4), np.float64)
        f = np.zeros((N, 4))
        for t in range(n):
            f = r[:, None] * f + (1 - r)[:, None] * oh[t][None, :]
            F[t] = f
        # escala fija por traza: desvío de una media móvil de un símbolo con frecuencia 1/4, y 0.5
        # para que la norma de la entrada sea la de las líneas one-hot
        sd = np.sqrt(0.1875 * (1 - r) / (1 + r))
        Z = np.clip(0.5 * (F - 0.25) / sd[None, :, None], -2.0, 2.0)
        return np.hstack([oh, Z.reshape(n, 4 * N).astype(np.float32)])
    raise ValueError(nombre)


def recuperacion(ok, cambios, C, ventana=100, previo=500):
    """Pasos desde cada cambio hasta que el acierto medio en una ventana (dentro del segmento nuevo)
    vuelve al 90 % del acierto de los últimos `previo` pasos antes del cambio. Censura: C."""
    cs = np.concatenate([[0], np.cumsum(ok, dtype=np.float64)])
    out, llega = [], []
    for c in cambios:
        pre = (cs[c] - cs[c - previo]) / previo
        fin = min(c + C, len(ok))
        j = np.arange(c + ventana, fin + 1)
        m = (cs[j] - cs[j - ventana]) / ventana
        i = np.flatnonzero(m >= 0.9 * pre)
        out.append(int(j[i[0]] - c) if len(i) else C)
        llega.append(bool(len(i)))
    return out, llega


def correr_laplace(entrada, condicion, semilla, eta):
    s, cambios = secuencia(semilla, condicion)
    n = len(s) - 1
    t0 = time.process_time()
    ok = np.zeros(n, np.int8)
    if entrada == "tabla":
        tab = np.zeros((4, 4), np.int64)
        prev = 0
        for t in range(n):
            ok[t] = int(tab[prev, s[t]] == s[t + 1])
            tab[prev, s[t]] = s[t + 1]
            prev = s[t]
        lineas = 0
    else:
        X = entradas(entrada.removesuffix("_logit"), s)
        lineas = X.shape[1]
        net = red_secuencias(entrada, lineas, 4, eta, 20_000 + semilla)
        tgt = np.eye(4, dtype=np.float32)
        for t in range(n):
            e = net.step(X[t], tgt[s[t + 1]])
            ok[t] = int(np.argmax(e[-1]) == s[t + 1])
    rec, llega = recuperacion(ok, cambios, C_LAPLACE)
    seg = ok[: n - n % C_LAPLACE].reshape(-1, C_LAPLACE)
    return {"banco": "laplace", "entrada": entrada, "condicion": condicion, "semilla": semilla,
            "eta": eta, "lineas": lineas, "en_linea": float(ok.mean()),
            "fin_de_segmento": float(seg[:, -500:].mean()),
            "recuperacion": rec, "recupera": llega,
            "recuperacion_mediana": float(np.median(rec)), "fraccion_recupera": float(np.mean(llega)),
            "cpu_s": time.process_time() - t0}


# ============================================================================ banco expansion
APRENDICES_EXP = ("h3c", "h3c128", "res128", "kwta128", "ramas128", "fase128", "tabla32",
                  "h3c_logit", "kwta128_logit", "fase128_logit", "tabla32_logit")
CONDICIONES_EXP = ("fijo", "cambio")
GRILLA_EXP = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
N_EXP, VENTANA_EXP = 48_000, 2_400


def flujo_cambio(semilla, n=N_EXP):
    """El flujo del banco de conjunciones con las tablas de las dos fuentes reales cambiadas a
    la mitad (tablas de otro mundo con la misma configuración); la corriente sigue igual."""
    from exp_conjunciones import MUNDO_W2
    from bioelastic.mundo import Mundo, config
    m1 = Mundo(config(**MUNDO_W2), semilla=semilla)
    m2 = Mundo(config(**MUNDO_W2), semilla=semilla + 50_000)
    rng = np.random.default_rng(semilla + 31)
    tablas = [[m1.tabla[0, 0], m1.tabla[1, 0]], [m2.tabla[0, 0], m2.tabla[1, 0]]]
    prev = [int(rng.integers(4)), int(rng.integers(4))]
    cur = [int(rng.integers(4)), int(rng.integers(4))]
    T = tablas[0]
    for _ in range(30):
        for k in (0, 1):
            prev[k], cur[k] = cur[k], int(T[k][prev[k], cur[k]])
    k = 0
    X = np.zeros((n, 17), np.float32)
    Y = np.zeros(n, np.int64)
    for t in range(n):
        T = tablas[int(t >= n // 2)]
        if rng.random() < 0.05:
            k = 1 - k
        X[t, k] = 1.0
        X[t, 3 + cur[k]] = 1.0
        X[t, 7 + prev[k]] = 1.0
        X[t, 15] = 1.0
        Y[t] = int(T[k][prev[k], cur[k]])
        for j in (0, 1):
            prev[j], cur[j] = cur[j], int(T[j][prev[j], cur[j]])
    return X, Y


def rasgos_fijos(nombre, n, seed, D=128):
    rng = np.random.default_rng(seed + 9_001)
    if nombre in ("res128", "kwta128"):
        W = (rng.standard_normal((D, n)) / np.sqrt(n)).astype(np.float32)
        if nombre == "res128":
            return lambda x: _sig(4.0 * (W @ x) - 2.0).astype(np.float32), D
        k = D // 8

        def kwta(x):
            a = W @ x
            z = np.zeros(D, np.float32)
            z[np.argpartition(a, -k)[-k:]] = 1.0
            return z
        return kwta, D
    if nombre == "fase128":
        Th = rng.uniform(0.0, 2 * np.pi, (D // 2, n)).astype(np.float32)

        def fase(x):
            ph = Th @ x
            return np.concatenate([np.cos(ph), np.sin(ph)]).astype(np.float32)
        return fase, D
    if nombre == "tabla32":
        def tabla(x):
            z = np.zeros(32, np.float32)
            k = int(np.argmax(x[0:3]))
            z[16 * min(k, 1) + 4 * int(np.argmax(x[7:11])) + int(np.argmax(x[3:7]))] = 1.0
            return z
        return tabla, 32
    raise ValueError(nombre)


def construir_exp(nombre, eta, seed, n=17, K=4):
    salida = "logit" if nombre.endswith("_logit") else "h3c"
    nombre = nombre.removesuffix("_logit")
    if nombre == "h3c":
        return H3c([n, 32, 32, K], eta, seed, salida=salida)
    if nombre == "h3c128":
        return H3c([n, 128, K], eta, seed)
    if nombre == "ramas128":
        return Ramas(n, K, 32, eta, seed)
    f, D = rasgos_fijos(nombre, n, seed)
    return Lectura(f, D, K, eta, seed, salida=salida)


def correr_expansion(nombre, condicion, semilla, eta):
    if condicion == "fijo":
        from exp_conjunciones import flujo
        X, Y = flujo(semilla, N_EXP)
    else:
        X, Y = flujo_cambio(semilla, N_EXP)
    n = len(Y)
    net = construir_exp(nombre, eta, 20_000 + semilla)
    tgt = np.eye(4, dtype=np.float32)
    ok = np.zeros(n, np.int8)
    t0 = time.process_time()
    for t in range(n):
        e = net.step(X[t], tgt[Y[t]])
        ok[t] = int(np.argmax(e[-1]) == Y[t])
    v = ok.reshape(-1, VENTANA_EXP).mean(1)
    out = {"banco": "expansion", "aprendiz": nombre, "condicion": condicion, "semilla": semilla,
           "eta": eta, "ventanas": v.round(4).tolist(), "en_linea": float(ok.mean()),
           "cpu_s": time.process_time() - t0}
    if condicion == "fijo":
        llega = np.flatnonzero(v >= 0.9)
        out["acierto_final"] = float(v[-2:].mean())
        out["presentaciones_hasta_0.9"] = int((llega[0] + 1) * VENTANA_EXP) if len(llega) else None
    else:
        mitad = n // 2
        rec, ll = recuperacion(ok, [mitad], mitad, ventana=200, previo=VENTANA_EXP)
        out["recuperacion"] = rec[0]
        out["recupera"] = ll[0]
        out["acierto_antes"] = float(ok[mitad - VENTANA_EXP: mitad].mean())
        out["acierto_final"] = float(v[-2:].mean())
    return out


# ============================================================================ banco modos
APRENDICES_MODOS = ("h3c", "vel", "duro", "suave", "van", "logit", "vel_logit")
GRILLA_MODOS = {"h3c": [{"eta": e} for e in (0.01, 0.03, 0.1, 0.3)],
                "vel": [{"eta": e, "eps": c} for e in (0.01, 0.03, 0.1) for c in (0.3, 3.0)]
                + [{"eta": e, "eps": c} for e, c in ((0.3, 0.3), (0.3, 3.0), (0.1, 0.1), (0.3, 0.1), (1.0, 0.3))],
                "duro": [{"eta": 0.03, "tau": t} for t in (0.5, 0.7, 0.9, 0.97)],
                "suave": [{"eta": 0.03, "alfa": a} for a in (0.1, 1.0, 10.0, 100.0)],
                "van": [{"eta": l} for l in (0.01, 0.03, 0.1, 0.3)],
                "logit": [{"eta": e} for e in (0.01, 0.03, 0.1, 0.3)],
                "vel_logit": [{"eta": e, "eps": 0.3} for e in (0.1, 0.3, 1.0)]}
MODOS = dict(n_tareas=5, por_tarea=10_000, n_test=2_000, lote=10, ocultas=(256, 256))
PILOTO_MED_MODOS = tuple(range(102, 112))


class RedModos:
    """Red en tasas 784-256-256-10 con la regla H3c en lotes (exp_externo.RedTasas) y la traza
    presináptica de cada capa transformada por P_l (ver el encabezado)."""

    def __init__(self, sizes, tipo, hp, seed):
        from exp_externo import RedTasas
        self.red = RedTasas(sizes, "h3c", hp["eta"], seed)
        # <tipo>_logit (o logit solo): la salida aprende con el error en log-odds, d = t - e
        self.logit = tipo.endswith("logit")
        tipo = "h3c" if tipo == "logit" else tipo.removesuffix("_logit")
        self.tipo, self.hp, self.eta = tipo, hp, hp["eta"]
        L = self.red.L
        dims = [None] + [sizes[l - 1] + 1 for l in range(1, L + 1)]
        f64 = np.float64
        self.P = [None] + [None] * L                       # None = identidad
        self.S = [None] + [np.zeros((d, d), f64) for d in dims[1:]]     # covarianza móvil (vel)
        self.R = [None] + [np.zeros((d, d), f64) for d in dims[1:]]     # correlación de tareas viejas
        self.Rt = [None] + [np.zeros((d, d), f64) for d in dims[1:]]    # la de la tarea en curso
        self.U = [None] + [np.zeros((d, 0), f64) for d in dims[1:]]     # modos consolidados (duro)
        self.nt, self.nlotes, self.dims = 0, 0, dims

    def salida(self, X):
        return self.red.salida(X)

    def actividad(self, X):
        return self.red.actividad(X)

    def train_batch(self, X, y):
        red = self.red
        E = red.forward(X)
        n = len(y)
        T = np.zeros((n, red.sizes[-1]), np.float32)
        T[np.arange(n), y] = 1.0
        D = red.deltas(E, T)
        if self.logit:
            D[red.L] = T - E[red.L]
            for l in range(red.L - 1, 0, -1):
                h = red.gain * (1 - E[l])
                p = np.clip(red.pb + red.amp * h * (D[l + 1] @ red.Y[l].T), 0.0, 1.0)
                D[l] = (p - red.pb) * E[l] / red.amp
        self.nlotes += 1
        for l in range(1, red.L + 1):
            Xa = np.hstack([E[l - 1], np.ones((n, 1), np.float32)]).astype(np.float64)
            C = Xa.T @ Xa / n
            if self.tipo == "vel":
                a = 1.0 / 2000.0 * n
                self.S[l] += a * (C - self.S[l]) if self.nlotes > 1 else C - self.S[l]
                if self.nlotes % 50 == 1:
                    S = self.S[l]
                    m = np.trace(S) / len(S)
                    self.P[l] = (m * np.linalg.inv(S + self.hp["eps"] * m * np.eye(len(S)))).astype(np.float32)
            elif self.tipo in ("duro", "suave"):
                self.Rt[l] += C * n
            Xp = Xa.astype(np.float32) if self.P[l] is None else Xa.astype(np.float32) @ self.P[l]
            U = (self.eta / n) * (D[l].T @ Xp)
            red.W[l] += U[:, :-1]
            red.b[l] += U[:, -1]
        if self.tipo in ("duro", "suave"):
            self.nt += n
        return np.argmax(E[-1], 1)

    def fin_tarea(self):
        if self.tipo not in ("duro", "suave"):
            return
        for l in range(1, self.red.L + 1):
            Rt = self.Rt[l] / max(self.nt, 1)
            if self.tipo == "suave":
                self.R[l] += Rt
                m = np.trace(Rt) / len(Rt)
                self.P[l] = np.linalg.inv(np.eye(len(Rt)) + self.R[l] / (self.hp["alfa"] * m)).astype(np.float32)
            else:
                # GPM: agrega los modos del residuo hasta explicar la fracción tau de la energía
                U = self.U[l]
                Pu = np.eye(len(Rt)) - U @ U.T
                Rr = Pu @ Rt @ Pu if U.shape[1] else Rt
                tot = np.trace(Rt)
                ya = tot - np.trace(Rr)
                w, V = np.linalg.eigh(Rr)
                w, V = w[::-1], V[:, ::-1]
                k = 0
                while k < len(w) and ya + w[:k].sum() < self.hp["tau"] * tot:
                    k += 1
                if k:
                    Unew = np.hstack([U, V[:, :k]])
                    Q, _ = np.linalg.qr(Unew)
                    self.U[l] = Q
                self.P[l] = (np.eye(len(Rt)) - self.U[l] @ self.U[l].T).astype(np.float32)
            self.Rt[l][:] = 0.0
        self.nt = 0

    def modos_consolidados(self):
        return [int(self.U[l].shape[1]) for l in range(1, self.red.L + 1)]


def tareas_modos(semilla, ytr, yte):
    rng = np.random.default_rng(1_000_003 * (semilla + 1) + 5)
    out = []
    for _ in range(MODOS["n_tareas"]):
        perm = rng.permutation(784)
        out.append(dict(perm=perm, orden=rng.choice(len(ytr), MODOS["por_tarea"], replace=False),
                        test=np.arange(MODOS["n_test"])))
    return out


def correr_modos(tipo, hp, semilla):
    from exp_externo import mnist, bwt, olvido
    Xtr, ytr, Xte, yte = mnist()
    ev = tareas_modos(semilla, ytr, yte)
    sizes = [784, *MODOS["ocultas"], 10]
    if tipo == "van":       # referencia: SGD con ReLU y softmax (exp_externo.MLPRelu); eta es su lr
        from exp_externo import MLPRelu
        net = MLPRelu(sizes, hp["eta"], 20_000 + semilla)
        net.modos_consolidados = lambda: [0, 0, 0]
    else:
        net = RedModos(sizes, tipo, hp, 20_000 + semilla)
    K, B = len(ev), MODOS["lote"]
    acc = np.full((K, K), np.nan)
    oks = []
    t0 = time.process_time()

    def evaluar(t):
        Xb = Xte[t["test"]][:, t["perm"]]
        return float((np.argmax(net.salida(Xb), 1) == yte[t["test"]]).mean())

    for k, t in enumerate(ev):
        ok = np.zeros(len(t["orden"]), np.int8)
        for i in range(0, len(t["orden"]), B):
            j = t["orden"][i:i + B]
            ok[i:i + B] = net.train_batch(Xtr[j][:, t["perm"]], ytr[j]) == ytr[j]
        net.fin_tarea()
        oks.append(ok)
        for jj in range(k + 1):
            acc[k, jj] = evaluar(ev[jj])
    return {"banco": "modos", "aprendiz": tipo, "hp": hp, "semilla": semilla,
            "acc": np.round(acc, 4).tolist(), "A": float(np.mean(acc[K - 1])), "F": olvido(acc),
            "BWT": bwt(acc), "en_linea": float(np.mean(np.concatenate(oks))),
            "en_linea_primera": float(oks[0].mean()),
            "en_linea_por_tarea": [round(float(o.mean()), 4) for o in oks],
            "modos_consolidados": net.modos_consolidados(), "cpu_s": time.process_time() - t0}


# ============================================================================ caché
def _archivo(banco, nombre):
    return SALIDA / banco / f"{nombre}.json"


def _hecho(banco, nombre):
    f = _archivo(banco, nombre)
    return json.loads(f.read_text()) if f.exists() else None


def _guardar(banco, nombre, d):
    f = _archivo(banco, nombre)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, f)


def _cache(banco, nombre, fn):
    r = _hecho(banco, nombre)
    if r is None:
        r = fn()
        _guardar(banco, nombre, r)
        print(banco, nombre, {k: r[k] for k in ("en_linea", "cpu_s") if k in r}, flush=True)
    return r


def _hpstr(hp):
    return "_".join(f"{k}{v:g}" for k, v in sorted(hp.items()))


# ============================================================================ calibrar y medir
def calibrar(banco):
    """Por aprendiz, el valor de la grilla con mayor acierto en línea medio en las semillas 100 y
    101 (laplace: condición nuevas12; expansion: fijo) o, en modos, con mayor acierto final medio."""
    elegidas = {}
    if banco == "laplace":
        for a in ENTRADAS_LAPLACE:
            if a == "tabla":
                elegidas[a] = 0.0
                continue
            res = [(np.mean([_cache(banco, f"cal_{a}_nuevas12_eta{e:g}_s{s}",
                                    lambda e=e, s=s: correr_laplace(a, "nuevas12", s, e))["en_linea"]
                             for s in PILOTO_CAL]), e) for e in GRILLA_LAPLACE]
            elegidas[a] = max(res)[1]
    elif banco == "expansion":
        for a in APRENDICES_EXP:
            res = [(np.mean([_cache(banco, f"cal_{a}_fijo_eta{e:g}_s{s}",
                                    lambda e=e, s=s: correr_expansion(a, "fijo", s, e))["en_linea"]
                             for s in PILOTO_CAL]), e) for e in GRILLA_EXP]
            elegidas[a] = max(res)[1]
    elif banco == "modos":
        # h3c, duro y suave: por el acierto final; vel y h3c_rapida (el control de velocidad, la
        # misma h3c con la tasa de mejor acierto en línea): por el acierto en línea
        for a in APRENDICES_MODOS:
            res = []
            for hp in GRILLA_MODOS[a]:
                R = [_cache(banco, f"cal_{a}_{_hpstr(hp)}_s{s}", lambda hp=hp, s=s: correr_modos(a, hp, s))
                     for s in PILOTO_CAL]
                res.append((float(np.mean([r["A"] for r in R])), float(np.mean([r["en_linea"] for r in R])), hp))
            if a in ("vel", "van", "logit", "vel_logit"):
                elegidas[a] = max(res, key=lambda z: z[1])[2]
            else:
                elegidas[a] = max(res, key=lambda z: z[0])[2]
            if a == "h3c":
                elegidas["h3c_rapida"] = max(res, key=lambda z: z[1])[2]
    _guardar(banco, "calibracion", {"semillas": list(PILOTO_CAL), "elegidas": elegidas})
    return elegidas


def medir(banco, semillas=None):
    el = _hecho(banco, "calibracion")["elegidas"]
    if banco == "laplace":
        for s in semillas or PILOTO_MED:
            for c in CONDICIONES_LAPLACE:
                for a in ENTRADAS_LAPLACE:
                    _cache(banco, f"med_{a}_eta{el[a]:g}_{c}_s{s}",
                           lambda a=a, c=c, s=s: correr_laplace(a, c, s, el[a]))
    elif banco == "expansion":
        for s in semillas or PILOTO_MED:
            for c in CONDICIONES_EXP:
                for a in APRENDICES_EXP:
                    _cache(banco, f"med_{a}_eta{el[a]:g}_{c}_s{s}",
                           lambda a=a, c=c, s=s: correr_expansion(a, c, s, el[a]))
    elif banco == "modos":
        for s in semillas or PILOTO_MED_MODOS:
            for a in (*APRENDICES_MODOS, "h3c_rapida"):
                t = a.removesuffix("_rapida")
                _cache(banco, f"med_{t}_{_hpstr(el[a])}_s{s}", lambda t=t, a=a, s=s: correr_modos(t, el[a], s))


def ic_pareado(a, b):
    """Media de a - b e IC 95 % t pareado."""
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2:
        return float(d.mean()), [float("nan")] * 2
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), [float(d.mean() - h), float(d.mean() + h)]


def resumen(banco):
    out = {}
    if banco == "laplace":
        for c in CONDICIONES_LAPLACE:
            el = _hecho(banco, "calibracion")["elegidas"]
            R = {a: [_hecho(banco, f"med_{a}_eta{el[a]:g}_{c}_s{s}") for s in PILOTO_MED] for a in ENTRADAS_LAPLACE}
            R = {a: [r for r in v if r] for a, v in R.items()}
            fila = {}
            for a, v in R.items():
                if not v:
                    continue
                rec = np.concatenate([r["recuperacion"] for r in v])
                fila[a] = {"n": len(v), "en_linea": float(np.mean([r["en_linea"] for r in v])),
                           "fin_de_segmento": float(np.mean([r["fin_de_segmento"] for r in v])),
                           "recuperacion_mediana": float(np.median(rec)),
                           "fraccion_recupera": float(np.mean(np.concatenate([r["recupera"] for r in v]))),
                           "lineas": v[0]["lineas"]}
            pares = [("laplace4", "retardo5"), ("laplace16", "retardo17"), ("laplace16", "base"),
                     ("retardo17", "base"), ("laplace4", "base"), ("base_logit", "base"),
                     ("laplace16_logit", "laplace16"), ("laplace16_logit", "base_logit")]
            for a, b in pares:
                if R.get(a) and R.get(b) and len(R[a]) == len(R[b]):
                    fila[f"{a}-{b}"] = {
                        "en_linea": ic_pareado([r["en_linea"] for r in R[a]], [r["en_linea"] for r in R[b]]),
                        "recuperacion_mediana_por_semilla": ic_pareado(
                            [r["recuperacion_mediana"] for r in R[a]], [r["recuperacion_mediana"] for r in R[b]])}
            out[c] = fila
    elif banco == "expansion":
        for c in CONDICIONES_EXP:
            el = _hecho(banco, "calibracion")["elegidas"]
            R = {a: [_hecho(banco, f"med_{a}_eta{el[a]:g}_{c}_s{s}") for s in PILOTO_MED] for a in APRENDICES_EXP}
            R = {a: [r for r in v if r] for a, v in R.items()}
            fila = {}
            for a, v in R.items():
                if not v:
                    continue
                d = {"n": len(v), "en_linea": float(np.mean([r["en_linea"] for r in v])),
                     "acierto_final": float(np.mean([r["acierto_final"] for r in v])),
                     "eta": v[0]["eta"]}
                if c == "fijo":
                    p = [r["presentaciones_hasta_0.9"] for r in v]
                    d["llegan_0.9"] = int(sum(x is not None for x in p))
                    d["presentaciones_hasta_0.9_media"] = float(np.mean([x if x is not None else N_EXP + VENTANA_EXP
                                                                         for x in p]))
                else:
                    d["recuperacion_mediana"] = float(np.median([r["recuperacion"] for r in v]))
                    d["fraccion_recupera"] = float(np.mean([r["recupera"] for r in v]))
                    d["acierto_antes"] = float(np.mean([r["acierto_antes"] for r in v]))
                fila[a] = d
            for a in APRENDICES_EXP:
                if a != "h3c" and R.get(a) and R.get("h3c") and len(R[a]) == len(R["h3c"]):
                    fila[f"{a}-h3c"] = {"en_linea": ic_pareado([r["en_linea"] for r in R[a]],
                                                               [r["en_linea"] for r in R["h3c"]])}
                    if c == "cambio":
                        fila[f"{a}-h3c"]["recuperacion"] = ic_pareado([r["recuperacion"] for r in R[a]],
                                                                      [r["recuperacion"] for r in R["h3c"]])
            out[c] = fila
    elif banco == "modos":
        el = _hecho(banco, "calibracion")["elegidas"]
        R = {a: [_hecho(banco, f"med_{a.removesuffix('_rapida')}_{_hpstr(el[a])}_s{s}") for s in PILOTO_MED_MODOS]
             for a in (*APRENDICES_MODOS, "h3c_rapida")}
        R = {a: [r for r in v if r] for a, v in R.items()}
        for a, v in R.items():
            if v:
                out[a] = {"n": len(v), "hp": v[0]["hp"], "A": float(np.mean([r["A"] for r in v])),
                          "BWT": float(np.mean([r["BWT"] for r in v])),
                          "en_linea": float(np.mean([r["en_linea"] for r in v])),
                          "en_linea_primera": float(np.mean([r["en_linea_primera"] for r in v])),
                          "modos_consolidados": v[0]["modos_consolidados"]}
        for a, b in (("vel", "h3c_rapida"), ("vel", "h3c"), ("duro", "h3c"), ("suave", "h3c"), ("suave", "duro"),
                     ("van", "h3c_rapida"), ("van", "vel"), ("logit", "h3c_rapida"), ("vel_logit", "vel"),
                     ("vel_logit", "h3c_rapida"), ("van", "vel_logit")):
            if R.get(a) and R.get(b) and len(R[a]) == len(R[b]):
                out[f"{a}-{b}"] = {k: ic_pareado([r[k] for r in R[a]], [r[k] for r in R[b]])
                                   for k in ("A", "en_linea", "en_linea_primera")}
    _guardar(banco, "resumen", out)
    return out


def _sem(txt):
    a, b = txt.split("-")
    return tuple(range(int(a), int(b) + 1))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "todo":
        for b in ("expansion", "laplace", "modos"):
            calibrar(b)
            medir(b)
            print(json.dumps(resumen(b), indent=1))
    elif len(args) >= 2:
        b, fase = args[0], args[1]
        if fase == "calibrar":
            print(calibrar(b))
        elif fase == "medir":
            medir(b, _sem(args[2]) if len(args) > 2 else None)
        elif fase == "resumen":
            print(json.dumps(resumen(b), indent=1))
    else:
        print(__doc__)
