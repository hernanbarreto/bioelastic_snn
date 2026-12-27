"""Bancos para medir si la profundidad paga en una sola pasada. Cada uno da un flujo por semilla y un examen aparte.

arbol   anticipar un símbolo que depende de otros por niveles: hojas de 4 símbolos, y en cada nodo una tabla propia de 4 x 4 a
        4 símbolos, al azar y con los 4 símbolos igual de frecuentes. Es la conjunción del mundo, repetida por niveles. El flujo no
        se repite: con 8 hojas hay 65 536 combinaciones.
cifar   CIFAR-10 en grises, cada imagen una sola vez (45 000), con campo receptivo local; examen: las últimas 5 000 de entrenamiento.
cifras  el árbol sobre lo percibido, con imágenes: cada una de las 4 hojas es una cifra manuscrita de 0 a 3 (MNIST, 7 x 7) y no su
        símbolo. Hay que percibir y después combinar por niveles. Cada combinación de imágenes es nueva; examen con imágenes no vistas.
habla   lo mismo con palabras habladas (FSDD, espectrograma de 6 x 8). Examen con grabaciones no oídas.
relato  un flujo con tiempo: se ven los últimos 8 símbolos y el que sigue sale del árbol de esos 8 (con 1 de cada 4 al azar). La
        consecuencia que hay que anticipar es otra raíz sobre los mismos nodos, y puede llegar solo a veces. relato_ajeno es el control: la
        consecuencia sale de otro árbol, que lo que viene no enseña.
ventanas  palabras habladas por ventanas de 6 cuadros de 16 bandas que avanzan de a 2; la consecuencia, qué dígito era, llega en algunas
        palabras. Un flujo natural, con tiempo.
fsdd    dígitos hablados, el espectrograma de la palabra (24 x 32); examen: las grabaciones 0 a 4 de cada locutor.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
F = np.float32
_D = {}


class Arbol:
    def __init__(self, semilla, niveles=3, k=4):
        self.k, self.niveles, self.hojas = k, niveles, 2 ** niveles
        a = np.random.default_rng([int(semilla), 41])
        base = np.repeat(np.arange(k), k)
        self.tablas = [np.stack([a.permutation(base).reshape(k, k) for _ in range(self.hojas >> (i + 1))])
                       for i in range(niveles)]
        self.azar = np.random.default_rng([int(semilla), 43])

    def nodos(self, h):
        """Símbolos de cada nivel, del primero a la raíz."""
        out = []
        for T in self.tablas:
            h = T[np.arange(T.shape[0]), h[:, 0::2], h[:, 1::2]]
            out.append(h)
        return out

    def lote(self, n):
        h = self.azar.integers(self.k, size=(n, self.hojas))
        X = np.zeros((n, self.hojas * self.k), F)
        X[np.arange(n)[:, None], np.arange(self.hojas) * self.k + h] = 1.0
        N = self.nodos(h)
        return X, N[-1][:, 0], N


class FlujoArbol:
    entrada, clases = None, 4

    def __init__(self, semillas, n, niveles=3, examen=4000):
        self.arboles = [Arbol(s, niveles) for s in semillas]
        self.entrada = self.arboles[0].hojas * 4
        self.n = n
        P = [a.lote(2 * examen) for a in self.arboles]
        self.X, self.y = np.stack([p[0] for p in P]), np.stack([p[1] for p in P])
        self.nodos = [np.stack([p[2][i] for p in P]) for i in range(niveles)]
        self.examen = examen

    def lotes(self, B):
        for _ in range(0, self.n, B):
            P = [a.lote(B) for a in self.arboles]
            yield np.stack([p[0] for p in P]), np.stack([p[1] for p in P])


class FlujoDatos:
    def __init__(self, semillas, Xtr, ytr, Xte, yte, forma, pasadas=1, n=None, vista=None):
        self.Xtr, self.ytr, self.vista = Xtr, ytr, vista
        self.entrada, self.clases = forma, int(ytr.max()) + 1
        n = len(ytr) if n is None else n
        self.orden = [np.concatenate([np.random.default_rng([int(s), 47, p]).permutation(len(ytr))[:n] for p in range(pasadas)])
                      for s in semillas]
        self.azar = [np.random.default_rng([int(s), 53]) for s in semillas]
        self.n = len(self.orden[0])
        a = np.random.default_rng(59).permutation(len(ytr))[:5000]
        # sonda: se ajusta con datos del flujo y se examina aparte
        self.X, self.y, self.examen = np.concatenate([Xtr[a], Xte]), np.concatenate([ytr[a], yte]), len(a)

    def lotes(self, B):
        for i in range(0, self.n - B + 1, B):
            j = [o[i:i + B] for o in self.orden]
            X = np.stack([self.Xtr[k] for k in j])
            if self.vista is not None:
                X = np.stack([self.vista(x, a) for x, a in zip(X, self.azar)])
            yield X, np.stack([self.ytr[k] for k in j])


def cifar():
    if "cifar" not in _D:
        from bioelastic.datasets import load_cifar10
        X, y, _, _ = load_cifar10()
        X = X.astype(F).mean(3).reshape(len(X), -1) / 255.0
        m, s = X[:45000].mean(0), X[:45000].std(0)          # adaptación de luminancia y contraste, por línea
        X = (X - m) / s
        _D["cifar"] = (X[:45000], y[:45000].astype(np.int64), X[45000:], y[45000:].astype(np.int64))
    return _D["cifar"]


def vista_cifar(X, azar):
    """Desplazamiento de hasta 2 píxeles y espejo, uno por imagen."""
    I = X.reshape(len(X), 32, 32)
    out = np.zeros_like(I)
    for i, im in enumerate(I):
        dy, dx = azar.integers(-2, 3, 2)
        out[i, max(0, -dy):32 - max(0, dy), max(0, -dx):32 - max(0, dx)] = im[max(0, dy):32 - max(0, -dy),
                                                                              max(0, dx):32 - max(0, -dx)]
        if azar.random() < 0.5:
            out[i] = out[i, :, ::-1]
    return out.reshape(len(X), -1)


def fsdd():
    if "fsdd" not in _D:
        from bioelastic import AudioEncoder
        from bioelastic.datasets import load_fsdd
        r, sr = load_fsdd()
        enc = AudioEncoder(sr=sr, n_bands=32, n_frames=24, dyn_range_db=35)
        X = np.stack([np.asarray(enc(q[0]), F).ravel() for q in r])
        y, k = np.array([q[1] for q in r], np.int64), np.array([q[3] for q in r])
        te = k < 5
        m, s = X[~te].mean(0), X[~te].std(0) + 1e-3
        X = ((X - m) / s).astype(F)
        _D["fsdd"] = (X[~te], y[~te], X[te], y[te])
    return _D["fsdd"]


def _percibidos(banco):
    """(entrenamiento, examen) de una hoja: (X, y) reducidos a la cuarta parte por lado y normalizados."""
    if banco not in _D:
        if banco == "cifras":
            from bioelastic.datasets import load_mnist
            Xa, ya, Xb, yb = load_mnist()
            Xa, Xb = (x.astype(F) / 255.0 for x in (Xa, Xb))
        else:
            Xa, ya, Xb, yb = fsdd()
            Xa, Xb = Xa.reshape(-1, 24, 32), Xb.reshape(-1, 24, 32)
        r = lambda x: x.reshape(len(x), x.shape[1] // 4, 4, x.shape[2] // 4, 4).mean((2, 4)).reshape(len(x), -1)
        Xa, Xb = r(Xa), r(Xb)
        m, s = Xa.mean(), Xa.std()                       # una sola escala: las líneas mudas quedan mudas
        _D[banco] = ((Xa - m) / s, ya.astype(np.int64), (Xb - m) / s, yb.astype(np.int64))
    return _D[banco]


class FlujoPercibido:
    """El árbol de conjunciones con las hojas percibidas: cada hoja es una cifra de 0 a 3, vista u oída, y no su símbolo."""

    def __init__(self, banco, semillas, n, niveles=2, examen=4000):
        Xa, ya, Xb, yb = _percibidos(banco)
        self.banco = [(Xa, [np.flatnonzero(ya == c) for c in range(4)]), (Xb, [np.flatnonzero(yb == c) for c in range(4)])]
        self.arboles = [Arbol(s, niveles) for s in semillas]
        self.azar = [np.random.default_rng([int(s), 61]) for s in semillas]
        self.entrada, self.clases, self.n, self.examen = self.arboles[0].hojas * Xa.shape[1], 4, n, examen
        P = [[self._lote(a, z, examen, k) for a, z in zip(self.arboles, self.azar)] for k in (0, 1)]
        self.X, self.y = (np.concatenate([np.stack([q[i] for q in p]) for p in P], 1) for i in (0, 1))
        self.nodos = [np.concatenate([np.stack([q[2][i] for q in p]) for p in P], 1) for i in range(niveles + 1)]

    def _lote(self, arbol, azar, n, k=0):
        h = arbol.azar.integers(4, size=(n, arbol.hojas))
        X, por = self.banco[k]
        j = np.zeros_like(h)
        for c in range(4):
            m = h == c
            j[m] = por[c][azar.integers(len(por[c]), size=int(m.sum()))]
        N = arbol.nodos(h)
        return X[j].reshape(n, -1), N[-1][:, 0], [h, *N]

    def lotes(self, B):
        for _ in range(0, self.n, B):
            P = [self._lote(a, z, B) for a, z in zip(self.arboles, self.azar)]
            yield np.stack([p[0] for p in P]), np.stack([p[1] for p in P])


class FlujoRelato:
    """lotes da (X, y, sigue). En cada paso, sigue dice si X viene después del X anterior del mismo flujo."""

    def __init__(self, semillas, n, ajeno=False, niveles=3, ruido=0.25, examen=3000):
        self.arboles = [Arbol(s, niveles) for s in semillas]
        otros = [Arbol(int(s) + 500_000, niveles) for s in semillas]
        self.fin = [o if ajeno else None for o in otros]
        self.raiz = [o.tablas[-1] for o in otros]
        self.azar = [np.random.default_rng([int(s), 79]) for s in semillas]
        self.h = self.arboles[0].hojas
        self.entrada, self.clases, self.n, self.ruido, self.examen = 4 * self.h, 4, n, ruido, examen
        self.v = np.stack([z.integers(4, size=self.h) for z in self.azar])
        P = [self._paso() for _ in range(2 * examen)]
        self.X, self.y = np.concatenate([p[0] for p in P], 1), np.concatenate([p[1] for p in P], 1)
        self.nodos = [np.concatenate([p[2][i] for p in P], 1) for i in range(niveles)]

    def _paso(self):
        S = len(self.arboles)
        X = np.zeros((S, 1, self.entrada), F)
        y, N = np.zeros((S, 1), np.int64), []
        for s, (a, z) in enumerate(zip(self.arboles, self.azar)):
            v = self.v[s]
            X[s, 0, np.arange(self.h) * 4 + v] = 1.0
            nod = a.nodos(v[None])
            y[s, 0] = self.fin[s].nodos(v[None])[-1][0, 0] if self.fin[s] else self.raiz[s][0, nod[-2][0, 0], nod[-2][0, 1]]
            sig = int(z.integers(4)) if z.random() < self.ruido else int(nod[-1][0, 0])
            self.v[s] = np.append(v[1:], sig)
            N.append(nod)
        return X, y, [np.stack([q[i] for q in N]) for i in range(len(N[0]))]

    def lotes(self, B=1):
        si = np.ones(len(self.arboles), bool)
        for _ in range(self.n):
            X, y, _ = self._paso()
            yield X, y, si


class FlujoVentanas:
    """El flujo de palabras por ventanas. llega se sortea por palabra (fraccion), no por ventana."""
    CUADROS, SALTO, BANDAS = 6, 2, 16

    def __init__(self, semillas, n=None, fraccion=1.0):
        Xa, ya, Xb, yb = fsdd()
        v = lambda X: np.stack([X.reshape(-1, 24, 32).reshape(-1, 24, 16, 2).mean(3)[:, i:i + self.CUADROS].reshape(len(X), -1)
                                for i in range(0, 24 - self.CUADROS + 1, self.SALTO)], 1).astype(F)
        self.V, self.ya, Vb = v(Xa), ya, v(Xb)
        self.pasos = self.V.shape[1]
        self.entrada, self.clases, self.S = self.V.shape[2], 10, len(semillas)
        self.orden = [np.random.default_rng([int(s), 47, 0]).permutation(len(ya)) for s in semillas]
        self.con = [np.random.default_rng([int(s), 83]).random(len(ya)) < fraccion for s in semillas]
        self.n = len(ya) * self.pasos if n is None else min(n, len(ya) * self.pasos)
        a = np.random.default_rng(59).permutation(len(ya))[:300]
        self.X = np.concatenate([self.V[a].reshape(-1, self.entrada), Vb.reshape(-1, self.entrada)])
        self.y, self.examen = np.concatenate([np.repeat(ya[a], self.pasos), np.repeat(yb, self.pasos)]), 300 * self.pasos
        self.nodos = []

    def lotes(self, B=1):
        """Da además llega, la consecuencia de esa palabra."""
        for t in range(self.n):
            w, k = divmod(t, self.pasos)
            j = [o[w] for o in self.orden]
            yield (np.stack([self.V[q, k] for q in j])[:, None], np.array([[self.ya[q]] for q in j]), np.full(self.S, k > 0),
                   np.array([[c[w]] for c in self.con]))


def flujo(banco, semillas, n=None, pasadas=1, vistas=False, niveles=3):
    if banco == "arbol":
        return FlujoArbol(semillas, n or 60000, niveles)
    if banco == "cifar":
        return FlujoDatos(semillas, *cifar(), (32, 32, 1), pasadas, n, vista_cifar if vistas else None)
    if banco == "fsdd":
        return FlujoDatos(semillas, *fsdd(), (24, 32, 1), pasadas, n)
    if banco in ("cifras", "habla"):
        return FlujoPercibido(banco, semillas, n or 60000)
    if banco in ("relato", "relato_ajeno"):
        return FlujoRelato(semillas, n or 60000, banco == "relato_ajeno")
    raise ValueError(banco)
