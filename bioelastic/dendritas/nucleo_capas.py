"""Los bancos de profundidad en Rust (nucleo/tasas/src/capas.rs): la `Pila` de experiments/pila_capas.py aprende el flujo entero en el
núcleo, sobre sus propios arreglos, y queda como la habría dejado `Pila.aprender` muestra por muestra, bit a bit. Lo demás (examen, crédito,
sondas) lo sigue haciendo la referencia con esa misma Pila.

    ok = nucleo_capas.vivir(p, f)                                  # (muestras, miembros): los aciertos de cada muestra, antes de aprenderla
    ok = nucleo_capas.vivir(p, f, marcas, lambda i: ...)           # y llama a la función después de cada muestra marcada

    ok = nucleo_capas.vivir(p, f, llega=L)                         # L (miembros, muestras): dónde llega la consecuencia

    ok = nucleo_capas.vivir(p, f, lote=10)                         # el bucle de f.lotes(10); ok sigue siendo (muestras, miembros)

Las capas de campo local y los lotes de más de una muestra (nucleo/tasas/src/locales.rs) tienen las reglas h3c, bp, res y la lineal, la vuelta
que aprende, la directa, el costo por spike y las dos lecturas; lo demás, con ellas, da `SinNucleo`. Sus productos los hace el OpenBLAS de NumPy.

Con lote 1 y capas completas (capas.rs) están las reglas h3c, bp y res, la vuelta que aprende, la columna, la velocidad por modo, la dirección y el tamaño por
separado, la capa de abajo, el costo por spike, el estado que viene (`siguiente`), las vueltas y las dos lecturas.
"""
from __future__ import annotations

import ctypes
import itertools
import json

import numpy as np

from bioelastic.mundo.nucleo import SinNucleo, _lazo, _lazos, _Lazos, _leer, biblioteca

F = np.float32
_AL_DIA = ctypes.CFUNCTYPE(None, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int)


def _lib():
    L = biblioteca()
    L.tasas_capas.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, _Lazos, _AL_DIA]
    L.tasas_capas.restype = ctypes.c_void_p
    L.tasas_locales.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, _Lazos, ctypes.c_void_p]
    L.tasas_locales.restype = ctypes.c_void_p
    L.tasas_hojas.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    L.tasas_hojas.restype = None
    L.tasas_relato.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_double, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    L.tasas_relato.restype = None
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
def _por_lotes(p, lote):
    return lote > 1 or any(c.idx is not None for c in p.con)


def _comprobar(p, lote=1):
    if _por_lotes(p, lote):
        no = {"velocidad por modo": p.modos, "la capa de abajo": p.con_abajo, "vueltas": p.vueltas > 1, "siguiente": p.con_siguiente,
              "control": p.control, "una neurona por posición": any(c.C < 2 or c.fan < 2 for c in (*p.con, p.sal))}
        if hay := [k for k, v in no.items() if v]:
            raise SinNucleo(f"campo local o lotes, con {', '.join(hay)}")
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


_GUARDA = 200


class _Tiempo:
    """Los arreglos de `siguiente` mientras vive en el núcleo: por capa A, PS, cs y QS, el estado de antes y los guardados del barajado."""

    def __init__(self, p, N, sigue):
        S, c_ = p.S, np.ascontiguousarray
        self.p, self.tam = p, [p.con[0].n_in, *p.n]
        total, junto = sum(self.tam), lambda E: np.concatenate([e[:, 0] for e in E], 1)
        for l in range(p.L):
            p.A[l], p.PS[l], p.cs[l], p.QS[l] = c_(p.A[l]), c_(p.PS[l]), c_(p.cs[l]), c_(p.QS[l])
        self.antes = np.zeros((S, total), F) if p.antes is None else junto(p.antes[0]).astype(F)
        self.guardados = np.zeros((S, _GUARDA if p.blanco == "barajado" else 0, total), F)
        k = len(p.guardados)
        for i, E in enumerate(p.guardados):
            self.guardados[:, i] = junto(E)
        # el azar del control es uno solo para todos los miembros: se sortea acá, en el mismo orden
        self.baraja = np.full(N, -1, np.int64)
        for i in np.flatnonzero(sigue.any(0)):
            if i or p.antes is not None:
                k = min(k + 1, _GUARDA)
                self.baraja[i] = p.azar_b.integers(k) if p.blanco == "barajado" else 0
        self.conf = dict(blanco=p.blanco, eta_p=float(p.eta_p), peso=[float(v) for v in p.siguiente.ravel()], con_antes=p.antes is not None,
                         guardados=len(p.guardados))

    def arreglos(self):
        p = self.p
        A = [a for l in range(p.L) for a in (p.A[l], p.PS[l], p.cs[l], p.QS[l])] + [self.antes]
        return A + ([self.guardados] if p.blanco == "barajado" else [])

    def devolver(self, con_antes, k):
        p, corte = self.p, np.cumsum(self.tam)[:-1]
        partir = lambda v: [q[:, None].copy() for q in np.split(v, corte, 1)]
        if con_antes:
            E = partir(self.antes)
            lee = np.concatenate(E[1:], 2) if p.lectura == "todas" else E[-1]
            p.antes = (E, [e[:, None] for e in (*E[:-1], lee)])
        p.guardados = [partir(self.guardados[:, i]) for i in range(k)]


def _aprender_locales(p, X, y, llega, lote, hilos):
    from bioelastic.dendritas.nucleo_externo import _blas
    S, N, _ = X.shape
    ok, v = np.zeros((S, N), np.uint8), lambda x: [float(q) for q in np.asarray(x).ravel()]
    A = [*_en_su_lugar(p), X, y, llega, ok]
    punteros = [[a.ctypes.data + s * (a.nbytes // S) for a in A] for s in range(S)]
    idx = [np.ascontiguousarray(c.idx, np.int64) for c in p.con if c.idx is not None]
    punteros = np.array([[*q, *(i.ctypes.data for i in idx)] for q in punteros], np.uintp)
    conf = dict(capas=[dict(n_in=int(c.n_in), pos=int(c.pos), c=int(c.C), fan=int(c.fan), local=c.idx is not None) for c in (*p.con, p.sal)],
                lote=int(lote), muestras=N, regla=p.regla if p.regla in ("h3c", "bp", "res") else "lineal", amp=float(p.amp), gain=float(p.gain),
                lee_todas=p.lectura == "todas", con_directo=p.con_directo, con_relevo=p.con_relevo, eta=v(p.eta), relevo=v(p.relevo),
                directo=v(p.directo), kp=None if p.kp is None else v(p.kp), costo=v(p.costo) if getattr(p, "con_costo", False) else None)
    # por lotes, los productos son los de este mismo proceso y el orden de sumas da igual; de a una, son los del núcleo y se comprueba
    lazos = _lazos(True) if lote == 1 else _Lazos(_lazo(np.exp, "f->f"))
    d = json.dumps(conf).encode()
    r = _leer(_lib().tasas_locales(d, len(d), punteros.ctypes.data, punteros.shape[1], int(hilos), lazos, ctypes.addressof(_blas())))
    if isinstance(r, dict):
        raise RuntimeError(f"núcleo: {r['error']}")
    return ok.astype(bool)


def aprender(p, X, y, llega=None, sigue=None, hilos: int = 1, lote: int = 1) -> np.ndarray:
    """Lo que darían len(X[0]) // lote llamadas a `p.aprender`. X (S, N, entradas); y, llega y sigue (S, N). Devuelve los aciertos (S, N)."""
    _comprobar(p, lote)
    L = _lib()
    X, y = np.ascontiguousarray(X, F), np.ascontiguousarray(y, np.int64)
    S, N, n_in = X.shape
    if (S, n_in) != (p.S, p.con[0].n_in) or y.shape != (S, N) or (N and not 0 <= y.min() <= y.max() < p.sal.C):
        raise ValueError("X (S, N, entradas) y y (S, N), con clases de la salida")
    ok = np.zeros((S, N), np.uint8)
    si = lambda v: np.ones((S, N), np.uint8) if v is None else np.ascontiguousarray(np.broadcast_to(np.asarray(v, bool), (S, N)), np.uint8)
    llega, sigue = si(llega), si(sigue)
    if N % lote:
        raise ValueError(f"{N} muestras no son lotes enteros de {lote}")
    if _por_lotes(p, lote):
        return _aprender_locales(p, X, y, llega, lote, hilos)
    A = _en_su_lugar(p)
    if any(a.dtype != F for a in A):
        raise ValueError("los pesos van en float32")
    lat = [] if p.modos is None else [_Lateral(m, S) for m in p.modos]
    A += [a for q in lat for a in q.arreglos()]
    tiempo = _Tiempo(p, N, sigue) if p.con_siguiente else None
    if tiempo is not None:
        A += tiempo.arreglos()
    baraja = np.zeros(N, np.int64) if tiempo is None else tiempo.baraja
    A += [X, y, sigue, llega, np.ascontiguousarray(np.broadcast_to(baraja, (S, N))), ok]
    v = lambda x: [float(q) for q in np.asarray(x).ravel()]
    conf = dict(n_in=n_in, n=[int(n) for n in p.n], n_out=int(p.sal.C), muestras=N, regla={"h3c": "h3c", "bp": "bp", "res": "res"}.get(p.regla, "lineal"),
                amp=float(p.amp), gain=float(p.gain), lee_todas=p.lectura == "todas", con_directo=p.con_directo, con_relevo=p.con_relevo,
                con_abajo=p.con_abajo, entrada_lineal=p.entrada_lineal, espejo=p.espejo, vueltas=int(p.vueltas), control=p.control,
                eta=v(p.eta), relevo=v(p.relevo), directo=v(p.directo), abajo=v(p.abajo), kp=None if p.kp is None else v(p.kp), modos=None, siguiente=None if tiempo is None else tiempo.conf,
                costo=v(p.costo) if getattr(p, "con_costo", False) else None)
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
    for q, e in zip(lat, r[0]):
        q.devolver(*e)
    if tiempo is not None:
        tiempo.devolver(*r[1:])
    return ok.astype(bool)


# ---------------------------------------------------------------------- los flujos, de a tramos
def _palabras(azar) -> np.ndarray:
    """El estado de un Generator con PCG64, como lo lee `Azar::de_estado`."""
    e = azar.bit_generator.state
    if e["bit_generator"] != "PCG64":
        raise SinNucleo(f"azar {e['bit_generator']}")
    u = lambda v: [v >> 64, v & (2 ** 64 - 1)]
    return np.array([*u(e["state"]["state"]), *u(e["state"]["inc"]), e["has_uint32"], e["uinteger"]], np.uint64)


def _devolver_palabras(azar, pal) -> None:
    q = [int(v) for v in pal]
    b = azar.bit_generator
    b.state = {**b.state, "state": {"state": q[0] << 64 | q[1], "inc": q[2] << 64 | q[3]}, "has_uint32": q[4], "uinteger": q[5]}


def _relato(f, s, n):
    """`FlujoRelato._paso`, n veces, para el miembro s: (X, y)."""
    if f.h != 8:
        raise SinNucleo("relato con otra cantidad de hojas")
    plano = lambda T: np.concatenate([np.asarray(t, np.int64).ravel() for t in T])
    propias = plano(f.arboles[s].tablas)
    otras = plano(f.fin[s].tablas) if f.fin[s] else np.concatenate([np.zeros(96, np.int64), np.asarray(f.raiz[s], np.int64).ravel()])
    pal, v = _palabras(f.azar[s]), np.array(f.v[s], np.int64)
    visto, y = np.zeros((n, 8), np.int64), np.zeros(n, np.int64)
    _lib().tasas_relato(pal.ctypes.data, v.ctypes.data, propias.ctypes.data, otras.ctypes.data, int(bool(f.fin[s])), float(f.ruido), n,
                        visto.ctypes.data, y.ctypes.data)
    _devolver_palabras(f.azar[s], pal)
    f.v[s] = v
    X = np.zeros((n, 32), F)
    X[np.arange(n)[:, None], np.arange(8) * 4 + visto] = 1.0
    return X, y


def _hojas(f, arbol, azar, n):
    """`FlujoPercibido._lote(arbol, azar, 1)`, n veces."""
    h = np.ascontiguousarray(arbol.azar.integers(4, size=(n, arbol.hojas)), np.int64)
    X, por = f.banco[0]
    pal = _palabras(azar)
    j, cuantos = np.zeros_like(h), np.array([len(q) for q in por], np.uint64)
    _lib().tasas_hojas(pal.ctypes.data, h.ctypes.data, n, arbol.hojas, cuantos.ctypes.data, j.ctypes.data)
    _devolver_palabras(azar, pal)
    k = np.zeros_like(j)
    for c in range(4):
        m = h == c
        k[m] = por[c][j[m]]
    return X[k].reshape(n, -1), arbol.nodos(h)[-1][:, 0]


def tramos(f, cortes, lote=1):
    """El flujo `f.lotes(lote)` hasta el último corte, en tramos que terminan en cada uno: (X, y, llega, sigue), los dos últimos o None."""
    tipo, antes, uno = type(f).__name__, 0, None
    for c in cortes:
        n, llega, sigue = c - antes, None, None
        if lote > 1:
            uno = f.lotes(lote) if uno is None else uno
            Q = list(itertools.islice(uno, n // lote))
            if len(Q) * lote < n or len(Q[0]) != 2:
                raise SinNucleo(f"el flujo {tipo} por lotes")
            P = [(np.concatenate([q[0][s] for q in Q]), np.concatenate([q[1][s] for q in Q])) for s in range(len(Q[0][0]))]
        elif tipo == "FlujoArbol":
            P = [a.lote(n) for a in f.arboles]
        elif tipo == "FlujoPercibido":
            P = [_hojas(f, a, z, n) for a, z in zip(f.arboles, f.azar)]
        elif tipo == "FlujoRelato":
            P = [_relato(f, s, n) for s in range(len(f.arboles))]
        elif tipo == "FlujoVentanas":
            w, k = np.divmod(np.arange(antes, c), f.pasos)
            P = [(f.V[o[w], k], f.ya[o[w]]) for o in f.orden]
            llega, sigue = np.stack([q[w] for q in f.con]), np.broadcast_to(k > 0, (f.S, n))
        else:
            uno = f.lotes(1) if uno is None else uno
            Q = list(itertools.islice(uno, n))
            if len(Q) < n or len(Q[0]) != 2:
                raise SinNucleo(f"el flujo {tipo}")
            P = [(np.concatenate([q[0][s] for q in Q]), np.concatenate([q[1][s] for q in Q])) for s in range(len(Q[0][0]))]
        antes = c
        yield np.stack([q[0] for q in P]), np.stack([q[1] for q in P]), llega, sigue


def vivir(p, f, marcas=(), en_marca=None, llega=None, hilos: int = 1, tramo: int = 4000,
          lote: int = 1) -> np.ndarray:
    """El bucle `for i, l in enumerate(f.lotes(lote)): ok.append(p.aprender(*l))`, con `en_marca(i)` después de cada lote i de `marcas`. llega (miembros, muestras): dónde llega la consecuencia, si el flujo no lo dice. Devuelve los aciertos (muestras, miembros)."""
    _comprobar(p, lote)
    N, tramo = f.n // lote, max(1, tramo // lote)
    cortes = [c * lote for c in sorted({*range(tramo, N, tramo), N, *(int(i) + 1 for i in marcas if i < N)})]
    marcas, ok, antes = {int(i) for i in marcas}, [], 0
    for c, (X, y, ll, si) in zip(cortes, tramos(f, cortes, lote)):
        if ll is None and llega is not None:
            ll = llega[:, antes:c]
        antes = c
        ok.append(aprender(p, X, y, ll, si, hilos, lote).T)
        if en_marca is not None and c // lote - 1 in marcas:
            en_marca(c // lote - 1)
    return np.concatenate(ok)
