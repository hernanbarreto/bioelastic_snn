"""Los bancos de profundidad en Rust (nucleo/tasas/src/capas.rs): la `Pila` de experiments/pila_capas.py aprende el flujo entero en el
núcleo, sobre sus propios arreglos, y queda como la habría dejado `Pila.aprender` muestra por muestra, bit a bit. Lo demás (examen, crédito,
sondas) lo sigue haciendo la referencia con esa misma Pila.

    ok = nucleo_capas.vivir(p, f)                                  # (muestras, miembros): los aciertos de cada muestra, antes de aprenderla
    ok = nucleo_capas.vivir(p, f, marcas, lambda i: ...)           # y llama a la función después de cada muestra marcada

Tiene lote 1, capas completas, las reglas h3c, bp y res, la vuelta que aprende, la columna, la velocidad por modo, la dirección y el tamaño por
separado, la capa de abajo, las vueltas y las dos lecturas. Las capas de campo local y `siguiente` dan `SinNucleo`.
"""
from __future__ import annotations

import ctypes
import itertools
import json

import numpy as np

from bioelastic.mundo.nucleo import SinNucleo, _lazos, _Lazos, _leer, biblioteca

F = np.float32
_AL_DIA = ctypes.CFUNCTYPE(None, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int)


def _lib():
    L = biblioteca()
    L.tasas_capas.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, _Lazos, _AL_DIA]
    L.tasas_capas.restype = ctypes.c_void_p
    L.tasas_hojas.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    L.tasas_hojas.restype = None
    return L


# ---------------------------------------------------------------------- el circuito lateral
def _al_dia(m, U, M, buf, s, hebb):
    """Lo que hace `ModosApilados.traza` cuando se llena el lote y cuando le falta la base, para el miembro s: las mismas líneas."""
    H = m.H[s:s + 1]
    if hebb:
        R = buf[s:s + 1]
        Y = R @ H.transpose(0, 2, 1)
        C = np.tril(Y.transpose(0, 2, 1) @ Y)
        H += ((Y.transpose(0, 2, 1) @ R - C @ H) * (m.alfa / m.P[s:s + 1] / R.shape[1])[:, None, None]).astype(F)
        norma = np.linalg.norm(H, axis=2)
        if norma.max() > m.tope:
            H *= np.minimum(1.0, m.tope / np.maximum(norma, 1e-12)).astype(F)[:, :, None]
            m.acotados[s] += 1
        if s == 0:
            m.pasos += 1
    H = H.astype(np.float64)
    U[s:s + 1] = H / (np.linalg.norm(H, axis=2, keepdims=True) + 1e-12)
    A = np.tril(U[s:s + 1] @ U[s:s + 1].transpose(0, 2, 1), -1) + np.eye(H.shape[1])
    M[s:s + 1] = np.linalg.solve(A, U[s:s + 1])


class _Lateral:
    """Los arreglos de un ModosApilados mientras vive en el núcleo."""

    def __init__(self, m, S):
        k, n = m.H.shape[1:]
        self.m, self.k = m, k
        self.con_estadistica, self.al_dia, self.espera = m.lam is not None, m.U is not None, int(m.nbuf)
        m.H = np.ascontiguousarray(m.H)
        self.U, self.M = np.zeros((S, k, n)), np.zeros((S, k, n))
        if self.al_dia:
            self.U[:], self.M[:] = m.U, m.M.transpose(0, 2, 1)
        if self.con_estadistica:
            m.lam, m.pot, m.P = (np.array(v, np.float64) for v in (m.lam, m.pot, m.P))
        else:
            m.lam, m.pot, m.P = np.zeros((S, k)), np.zeros(S), np.zeros(S)
        self.buf = np.zeros((S, m.lote, n), F)
        if self.espera:
            self.buf[:, :self.espera] = np.concatenate(m.buf, 1)

    def arreglos(self):
        return self.U, self.M, self.m.lam, self.m.pot, self.m.P, self.buf

    def devolver(self, espera, con_estadistica, al_dia):
        m = self.m
        m.U, m.M = (self.U, self.M.transpose(0, 2, 1)) if al_dia else (None, None)
        if not con_estadistica:
            m.lam = m.pot = m.P = None
        m.nbuf, m.buf = espera, [self.buf[:, :espera].copy()] if espera else []


# ---------------------------------------------------------------------- aprender
def _comprobar(p):
    if any(c.idx is not None for c in (*p.con, p.sal)):
        raise SinNucleo("capas de campo local")
    if getattr(p, "con_siguiente", False):
        raise SinNucleo("siguiente")
    if p.lectura not in ("ultima", "todas"):
        raise SinNucleo(f"lectura {p.lectura!r}")


def _en_su_lugar(p):
    """Los arreglos de pesos de la Pila, en el orden de `capas.rs`, contiguos y puestos de vuelta en ella."""
    A = []
    c_ = np.ascontiguousarray
    for c in (*p.con, p.sal):
        c.W, c.b = c_(c.W), c_(c.b)
        A += [c.W, c.b]
    listas = [p.Y, p.F_]
    if p.con_abajo:
        listas.append(None)
    if p.vueltas > 1:
        listas.append(p.R)
    if p.control is not None:
        p.F0 = c_(p.F0)
        listas.append(p.Y0)
    for q in listas:
        if q is None:
            for l in range(p.L):
                p.P[l], p.c[l], p.Q[l] = c_(p.P[l]), c_(p.c[l]), c_(p.Q[l])
                A += [p.P[l], p.c[l], p.Q[l]]
        else:
            q[:] = [c_(v) for v in q]
            A += q
    return A + ([p.F0] if p.control is not None else [])


def aprender(p, X, y, hilos: int = 1) -> np.ndarray:
    """Lo que darían len(X[0]) llamadas a `p.aprender` con lote 1. X (S, N, entradas) y y (S, N); devuelve los aciertos (S, N)."""
    _comprobar(p)
    L = _lib()
    X, y = np.ascontiguousarray(X, F), np.ascontiguousarray(y, np.int64)
    S, N, n_in = X.shape
    if (S, n_in) != (p.S, p.con[0].n_in) or y.shape != (S, N) or (N and not 0 <= y.min() <= y.max() < p.sal.C):
        raise ValueError("X (S, N, entradas) y y (S, N), con clases de la salida")
    ok = np.zeros((S, N), np.uint8)
    A = _en_su_lugar(p)
    if any(a.dtype != F for a in A):
        raise ValueError("los pesos van en float32")
    lat = [] if p.modos is None else [_Lateral(m, S) for m in p.modos]
    A += [a for q in lat for a in q.arreglos()] + [X, y, ok]
    v = lambda x: [float(q) for q in np.asarray(x).ravel()]
    conf = dict(n_in=n_in, n=[int(n) for n in p.n], n_out=int(p.sal.C), muestras=N, regla={"h3c": "h3c", "bp": "bp", "res": "res"}.get(p.regla, "lineal"),
                amp=float(p.amp), gain=float(p.gain), lee_todas=p.lectura == "todas", con_directo=p.con_directo, con_relevo=p.con_relevo,
                con_abajo=p.con_abajo, entrada_lineal=p.entrada_lineal, espejo=p.espejo, vueltas=int(p.vueltas), control=p.control,
                eta=v(p.eta), relevo=v(p.relevo), directo=v(p.directo), abajo=v(p.abajo), kp=None if p.kp is None else v(p.kp), modos=None)
    if lat:
        m = p.modos[0]
        conf["modos"] = dict(eps=float(m.eps), a=float(m.a), lote=int(m.lote), k=[q.k for q in lat], espera=[q.espera for q in lat],
                             con_estadistica=[q.con_estadistica for q in lat], al_dia=[q.al_dia for q in lat])
    punteros = np.array([[a.ctypes.data + s * (a.nbytes // S) for a in A] for s in range(S)], np.uintp)
    fallas = []

    @_AL_DIA
    def pedir(s, j, hebb):
        try:
            _al_dia(lat[j].m, lat[j].U, lat[j].M, lat[j].buf, s, bool(hebb))
        except BaseException as e:                      # una excepción no cruza la frontera: se guarda y se vuelve a lanzar
            fallas.append(e)

    d = json.dumps(conf).encode()
    r = _leer(L.tasas_capas(d, len(d), punteros.ctypes.data, len(A), int(hilos), _lazos(True), pedir))
    if fallas:
        raise fallas[0]
    if isinstance(r, dict):
        raise RuntimeError(f"núcleo: {r['error']}")
    for q, e in zip(lat, r):
        q.devolver(*e)
    return ok.astype(bool)


# ---------------------------------------------------------------------- los flujos, de a tramos
def _hojas(f, arbol, azar, n):
    """`FlujoPercibido._lote(arbol, azar, 1)`, n veces."""
    h = np.ascontiguousarray(arbol.azar.integers(4, size=(n, arbol.hojas)), np.int64)
    X, por = f.banco[0]
    b = azar.bit_generator
    e = b.state
    if e["bit_generator"] != "PCG64" or max(map(len, por)) >= 2 ** 32:
        raise SinNucleo("azar")
    u = lambda v: [v >> 64, v & (2 ** 64 - 1)]
    pal = np.array([*u(e["state"]["state"]), *u(e["state"]["inc"]), e["has_uint32"], e["uinteger"]], np.uint64)
    j, cuantos = np.zeros_like(h), np.array([len(q) for q in por], np.uint64)
    _lib().tasas_hojas(pal.ctypes.data, h.ctypes.data, n, arbol.hojas, cuantos.ctypes.data, j.ctypes.data)
    q = [int(v) for v in pal]
    b.state = {**e, "state": {"state": q[0] << 64 | q[1], "inc": q[2] << 64 | q[3]}, "has_uint32": q[4], "uinteger": q[5]}
    k = np.zeros_like(j)
    for c in range(4):
        m = h == c
        k[m] = por[c][j[m]]
    return X[k].reshape(n, -1), arbol.nodos(h)[-1][:, 0]


def tramos(f, cortes):
    """El flujo `f.lotes(1)` hasta el último corte, en tramos (X, y) que terminan en cada uno."""
    tipo, antes, uno = type(f).__name__, 0, None
    for c in cortes:
        n = c - antes
        if tipo == "FlujoArbol":
            P = [a.lote(n) for a in f.arboles]
        elif tipo == "FlujoPercibido":
            P = [_hojas(f, a, z, n) for a, z in zip(f.arboles, f.azar)]
        else:
            uno = f.lotes(1) if uno is None else uno
            Q = list(itertools.islice(uno, n))
            if len(Q) < n or len(Q[0]) != 2:
                raise SinNucleo(f"el flujo {tipo}")
            P = [(np.concatenate([q[0][s] for q in Q]), np.concatenate([q[1][s] for q in Q])) for s in range(len(Q[0][0]))]
        antes = c
        yield np.stack([q[0] for q in P]), np.stack([q[1] for q in P])


def vivir(p, f, marcas=(), en_marca=None, hilos: int = 1, tramo: int = 4000) -> np.ndarray:
    """El bucle `for i, (X, y) in enumerate(f.lotes(1)): ok.append(p.aprender(X, y)[:, 0])`, con `en_marca(i)` después de cada muestra i
    de `marcas`. Devuelve los aciertos (muestras, miembros)."""
    _comprobar(p)
    cortes = sorted({*range(tramo, f.n, tramo), f.n, *(int(i) + 1 for i in marcas if i < f.n)})
    marcas, ok = {int(i) for i in marcas}, []
    for c, (X, y) in zip(cortes, tramos(f, cortes)):
        ok.append(aprender(p, X, y, hilos).T)
        if en_marca is not None and c - 1 in marcas:
            en_marca(c - 1)
    return np.concatenate(ok)
