"""Los bancos externos (experiments/exp_externo.py) con lo pesado en Rust (nucleo/tasas/src/externo.rs): la ida, los deltas y la plasticidad con
la velocidad por modo, por lotes. El flujo, el sueño, el repaso sin dormir y las ramas siguen siendo los de Python, sobre los mismos arreglos.

    net = nucleo_externo.acelerar(net)            # una RedTasas o una clase que la extienda; la misma red, con otros brazos

El resultado es el de la referencia bit a bit: los productos de matrices los hace el mismo OpenBLAS de NumPy y de SciPy, con los mismos
argumentos. Lo que el núcleo no tiene (otra regla, la proyección, la consolidación, la plasticidad con la vuelta que aprende, un lote de una muestra) lo hace la referencia.

Los spikes laterales de los circuitos (`spk_laterales`, `spk_sin_observar`) no entran en ninguna medida de estos bancos y cuestan un producto por
capa y por lote: sin `contar=True` no se calculan, y quedan en nan para que nadie los lea por error.
"""
from __future__ import annotations

import ctypes

import numpy as np

from bioelastic.mundo.nucleo import _lazo, _Lazos, biblioteca

F = np.float32
_P, _S, _I, _D = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_double


class _Blas(ctypes.Structure):
    _fields_ = [(k, _P) for k in ("sgemm", "dgemm", "sdot", "dtrtrs")]


class _Capa(ctypes.Structure):
    _fields_ = [*((k, _S) for k in ("lote", "n", "n_l", "k")), *((k, _I) for k in ("x_col", "con_estadistica", "observar", "medir", "contar")),
                *((k, _D) for k in ("eps", "w", "w_p", "eta")), *((k, _P) for k in ("x", "d", "u", "a", "h", "lam", "pesos", "sesgos")),
                *((k, _D) for k in ("pot", "p", "cambio", "spk"))]


_BLAS = None


def _blas() -> _Blas:
    """Las funciones del OpenBLAS que ya cargaron NumPy y SciPy en este proceso."""
    global _BLAS
    if _BLAS is None:
        import scipy.linalg  # noqa: F401
        rutas = {q.split()[-1] for q in open("/proc/self/maps") if "openblas" in q}
        libs = [ctypes.CDLL(r) for r in sorted(rutas)]

        def busca(*nombres):
            for L in libs:
                for q in nombres:
                    if hasattr(L, q):
                        return ctypes.cast(getattr(L, q), _P).value
            raise RuntimeError(f"no encuentro {nombres[0]} en el OpenBLAS de NumPy y SciPy: {sorted(rutas)}")
        _BLAS = _Blas(busca("scipy_cblas_sgemm64_"), busca("scipy_cblas_dgemm64_"), busca("scipy_cblas_sdot64_"), busca("scipy_dtrtrs_"))
    return _BLAS


def _lib():
    L = biblioteca()
    if L.externo_ida.argtypes is None:
        L.externo_ida.argtypes = [_P, _Lazos, _S, _P, _S, _I, _D, _P, _P, _P]
        L.externo_deltas.argtypes = [_P, _S, _P, _S, _D, _D, _D, _P, _P, _P]
        L.externo_capa.argtypes = [_P, _P]
        for f in (L.externo_ida, L.externo_deltas, L.externo_capa):
            f.restype = None
    return L


def _dir(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


def _dirs(A):
    return (_P * len(A))(*map(_dir, A))


class _EnRust:
    """Los métodos de RedTasas que cambian de motor."""

    def _listo(self, X) -> bool:
        return X.ndim == 2 and len(X) > 1 and self.capa_rala is None and (X.flags.c_contiguous or X.flags.f_contiguous)

    def _ida(self, X, E):
        n = (_S * (self.L + 1))(*self.sizes)
        _lib().externo_ida(ctypes.byref(_blas()), _Lazos(_lazo(np.exp, "f->f")), self.L, n, len(X), int(not X.flags.c_contiguous), float(self.gain),
                           _dirs(self.W[1:]), _dirs(self.b[1:]), _dirs(E))
        return E

    def forward(self, X):
        X = np.asarray(X, F)
        if not self._listo(X):
            return super().forward(X)
        return self._ida(X, [X, *(np.empty((len(X), n), F) for n in self.sizes[1:])])

    def salida(self, X):
        """La salida sola: las ocultas van a un lugar de trabajo que se reusa."""
        X = np.asarray(X, F)
        propia = any("salida" in q.__dict__ for q in type(self).__mro__ if q.__name__ not in ("RedTasas", "_EnRust") and q is not type(self))
        if propia or not self._listo(X):
            return super().salida(X)
        t = getattr(self, "_taller", None)
        if t is None or len(t[0]) < len(X):
            t = self._taller = [np.empty((len(X), n), F) for n in self.sizes[1:-1]]
        return self._ida(X, [X, *(q[:len(X)] for q in t), np.empty((len(X), self.sizes[-1]), F)])[-1]

    def deltas(self, E, T):
        if self.regla not in ("h3c", "res") or self.regla_salida != "logodds" or len(T) < 2 or not all(e.flags.c_contiguous for e in E[1:]):
            return super().deltas(E, T)
        D = [None, *(np.empty_like(e) for e in E[1:-1]), (T - E[-1]).astype(F)]
        _lib().externo_deltas(ctypes.byref(_blas()), self.L, (_S * self.L)(*self.sizes[1:]), len(T), float(self.amp), float(self.pb), float(self.gain),
                              _dirs(E[1:]), _dirs(self.Y[1:]), _dirs(D[1:]))
        return D

    def _plasticidad(self, E, T, despierto=True, medir=False, **kw):
        n, vm = len(T), self.vm
        if vm is None or n < 2 or self.cadenas or self.ph is not None or self.prof is not None:        # la vuelta aprende con el dW de la ida, que Rust no devuelve
            return super()._plasticidad(E, T, despierto=despierto, medir=medir, **kw)
        D = self.deltas(E, T)
        episodios = kw.pop("episodios", None)
        if kw:
            raise TypeError(f"_plasticidad: {sorted(kw)}")
        if episodios is not None:
            D = self.rest.deltas(D, E, episodios)
        cambio, L = 0.0, _lib()
        for l in range(self.L if self.regla == "res" else 1, self.L + 1):
            c, Xa = vm.circ[l], vm.aumentar(E[l - 1])
            U, A = vm._base(l)
            con, d = vm.lam[l] is not None, np.ascontiguousarray(D[l], F)
            lam = vm.lam[l] if con else np.empty(c.k)
            q = _Capa(n, c.n, self.sizes[l], c.k, int(not Xa.flags.c_contiguous), int(con), int(despierto), int(medir), int(self.contar), vm.eps,
                      1.0 - (1.0 - vm.a) ** n, 1.0 - (1.0 - 1e-3) ** n, self.eta / n, _dir(Xa), _dir(d), _dir(U), _dir(A), _dir(c.H), _dir(lam),
                      _dir(self.W[l]), _dir(self.b[l]), vm.pot[l] if con else 0.0, c.P if con else 0.0, 0.0, 0.0)
            L.externo_capa(ctypes.byref(_blas()), ctypes.byref(q))
            cambio += q.cambio
            if not despierto:
                vm.spk_sin_observar += q.spk if self.contar else np.nan
                continue
            vm.lam[l], vm.pot[l], c.P = lam, q.pot, q.p
            c.spk_laterales += q.spk if self.contar else np.nan
            c.muestras += n
            c._buf.append(Xa)
            c._nbuf += n
            if c._nbuf >= c.lote_hebb:
                c.hebb(np.concatenate(c._buf))
                c._buf, c._nbuf = [], 0
        return cambio


_CLASES = {}


def acelerar(net, contar: bool = False):
    """La misma red, con los métodos pesados en Rust. No copia nada: cambia la clase del objeto."""
    if not isinstance(net, _EnRust) and net.f32 is F and hasattr(net, "vm"):
        c = type(net)
        net.contar = bool(contar)
        net.__class__ = _CLASES.setdefault(c, type(c.__name__ + "EnRust", (_EnRust, c), {}))
    return net
