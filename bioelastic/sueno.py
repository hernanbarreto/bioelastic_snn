"""Reorganización tipo sueño: piezas independientes de la red que las usa.

Cada función recibe arreglos y devuelve arreglos o decisiones; no conoce `Cortex`. Así la
misma pieza se puede probar en otra red (p. ej. la de neuronas de dos compartimentos de
`agent/dendritas`, donde las representaciones ocultas se aprenden y la interferencia es real).

  escalado_selectivo   C: w <- w - lambda_o w (1 - kappa_w) por neurona de salida, con kappa = 1
                       para sus sinapsis por encima del percentil `spare` (de Vivo et al. 2017);
                       lambda_o en [0, lam_max] es el más chico que devuelve la tasa de la neurona
                       en una sonda a su punto fijo, sólo hacia abajo (Torrado Pacheco et al. 2021)
  pesos_prioridad      D: (1 - margen) x (0.5 + saliencia) / (1 + evocaciones exitosas)
  plan_ciclos          E: ciclos NREM decreciente / REM creciente
  relajar              E: relajación de una memoria de episodios desde un estado inicial
                       (atractor = suma de los k más parecidos pesada por softmax(coseno / tau))

Estado (agent/sueno, 11 de diciembre): medidas en `Cortex` (CD, chainF, cambio de etiqueta y
una regla oculta tipo Wagner), ninguna pieza cumplió su criterio fijado antes de medir y el
sueño se borró de `Cortex`. Estas funciones quedan para la red nueva. Lección de causa: todo
el sueño probado era repaso supervisado más escalado, y ninguna pieza aprendía por
correlación. El insight (Wagner et al. 2004) necesita conocimiento implícito previo (Verleger
et al. 2013), que es aprendizaje no supervisado de correlaciones; la regla delta no lo da,
porque una clave redundante no deja error que corregir (bloqueo).

REQUISITO para enchufar el sueño en otra red (`faltantes` y `aprende_por_correlacion`): la
red tiene que ofrecer, además de `repasar(x, etiqueta)` (repaso con error), una
`plasticidad_sin_etiqueta(x)` (hebbiana o por ráfagas, sin etiqueta) que se aplique sobre lo
repasado y que fortalezca una clave redundante que el error ya no corrige.
"""
from __future__ import annotations

import numpy as np


def mascara_respetada(W: np.ndarray, rows, spare: float) -> np.ndarray:
    """kappa = 1 (True) para las sinapsis de cada fila en `rows` con |w| >= el percentil
    `spare` de los |w| no nulos de esa fila."""
    top = np.zeros(W.shape, dtype=bool)
    for o in rows:
        a = np.abs(W[o])
        nz = a > 0
        if nz.any():
            top[o] = a >= np.quantile(a[nz], spare)
    return top


def escalado_selectivo(Vt: np.ndarray, Vr: np.ndarray, T: float, lam_max: float,
                       target: float | None = None, rounds: int = 3, grid: int = 21) -> np.ndarray:
    """lambda por neurona de salida. Vt, Vr: (sonda, K) potenciales que aportan las sinapsis
    respetadas y las demás; la tasa de la neurona i es su probabilidad media en la
    competencia softmax(V / T) sobre la sonda, con V = Vt + (1 - lambda) Vr. Punto fijo:
    `target` (por defecto 1 / K, la parte de cada una). Coordenada a coordenada, con las
    demás fijas; si ningún lambda la devuelve al punto fijo, el que más la baja."""
    K = Vt.shape[1]
    target = 1.0 / K if target is None else float(target)
    lam = np.zeros(K)
    g = np.linspace(0.0, lam_max, grid)

    def rates(l):
        Z = (Vt + (1.0 - l)[None, :] * Vr) / T
        Z = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        return P.mean(axis=0)
    for _ in range(rounds):
        for i in range(K):
            if rates(lam)[i] <= target:
                continue
            best, low = None, None
            for x in g:
                l2 = lam.copy(); l2[i] = x
                r = rates(l2)[i]
                if r <= target:
                    best = x
                    break
                if low is None or r < low[1]:
                    low = (x, r)
            lam[i] = best if best is not None else low[0]
    return lam


def podar(W: np.ndarray, frac: float) -> int:
    """|w| < frac x el máximo de su fila -> 0. Devuelve cuántas sinapsis podó."""
    if frac <= 0.0 or W.size == 0:
        return 0
    mx = np.abs(W).max(axis=1, keepdims=True)
    small = (np.abs(W) < frac * mx) & (W != 0.0)
    W[small] = 0.0
    return int(small.sum())


def pesos_prioridad(m: np.ndarray, s: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """Probabilidad de repaso dentro de una clase: lo débil (margen bajo; nunca medido = -1),
    lo que sorprendió al escribirse y lo que todavía no se evocó con éxito, primero."""
    w = (1.0 - np.clip(m, -1.0, 1.0)) * (0.5 + np.clip(s, 0.0, 1.0)) / (1.0 + ev) + 1e-3
    return w / w.sum()


def plan_ciclos(n_nrem: int, n_rem: int, cycles: int) -> list:
    """[["N", k], ["R", k], ...]: `cycles` ciclos, la parte NREM decrece (pesos k, k-1, ..., 1)
    y la REM crece (1, 2, ..., k), como a lo largo de una noche."""
    k = max(1, int(cycles))
    wn = np.arange(k, 0, -1, dtype=np.float64); wr = np.arange(1, k + 1, dtype=np.float64)
    split = lambda n, w: np.diff(np.round(np.concatenate([[0], np.cumsum(w)]) / w.sum() * n)).astype(int)
    nn, nr = split(n_nrem, wn), split(n_rem, wr)
    return [x for i in range(k) for x in (["N", int(nn[i])], ["R", int(nr[i])]) if x[1] > 0]


def relajar(x: np.ndarray, recall, episodios: np.ndarray, iters: int = 6, tau: float = 0.05):
    """Relajación desde x: x <- suma de los episodios que devuelve `recall(idx, val)` (ids,
    coseno), pesados por softmax(coseno / tau), hasta que el conjunto no cambia.
    Devuelve (atractor, ids, pesos) o None si no hay de dónde recuperar."""
    ids = None; new = w = None
    for _ in range(iters):
        idx = np.flatnonzero(x > 0)
        if len(idx) == 0:
            return None
        new, sim = recall(idx, x[idx])
        if len(new) == 0:
            return None
        w = np.exp((sim - sim.max()) / max(tau, 1e-6)); w /= w.sum()
        x = (w[:, None] * episodios[new].astype(np.float32)).sum(axis=0)
        x /= max(float(x.max()), 1e-6)
        if ids is not None and np.array_equal(np.sort(ids), np.sort(new)):
            break
        ids = new
    return x, new, w


REQUISITOS = ("repasar", "plasticidad_sin_etiqueta")


def faltantes(red) -> list:
    """Métodos que le faltan a `red` para que el período fuera de línea pueda hacer algo que
    la vigilia supervisada no hace (ver el docstring del módulo)."""
    return [m for m in REQUISITOS if not callable(getattr(red, m, None))]


def aprende_por_correlacion(red, patrones, etiquetas, peso_clave, veces: int = 20) -> bool:
    """Prueba funcional del requisito. `patrones` llevan una clave redundante con la etiqueta;
    `peso_clave()` mide lo que la red asocia la clave a su etiqueta. Primero se repasa con
    error hasta que deja de cambiar (la clave queda bloqueada); después, la plasticidad sin
    etiqueta sobre los mismos patrones tiene que subir `peso_clave()` y el repaso con error,
    por sí solo, no."""
    for _ in range(veces):
        for x, y in zip(patrones, etiquetas):
            red.repasar(x, y)
    w0 = peso_clave()
    for x, y in zip(patrones, etiquetas):
        red.repasar(x, y)
    solo_error = peso_clave() - w0
    w1 = peso_clave()
    for x in patrones:
        red.plasticidad_sin_etiqueta(x)
    return bool(peso_clave() - w1 > max(10 * abs(solo_error), 1e-6))
