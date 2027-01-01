"""La red de los bancos de imágenes que repasa despierta: la alarma, la revisión y los repasos por paso del sueño, sin parar de aprender. Es la del default, que con ramas
no duerme (registro 6.38 y 6.41).

  goteo         repasar sin dormir (CerebroTasas._gotear)
  rho           tantos repasos por muestra, fijos
  ramas         en la red entera (tod) o en la salida, con las ocultas compartidas (sal)
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import exp_externo as XE  # noqa: E402

from bioelastic.dendritas.proyeccion import error_de_anticipacion  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402
from bioelastic.mundo.ramas import Ramas  # noqa: E402
from bioelastic.mundo.suficiencia import Suficiencia  # noqa: E402


# ---------------------------------------------------------------------- redes de los bancos
class ConRepaso(XE.RedTasas):
    """rho: repasos por muestra, fijos; goteo: los decide la red. ramas: None, "sal" o "tod"; cada imagen es un paso y errarla, un fallo."""

    def __init__(self, sizes, *a, rho: float = 0.0, goteo: bool = False, ramas: str | None = None, reconoce=None, **kw):
        super().__init__(sizes, *a, **kw)
        self.rho, self.goteo, self.cuota = float(rho), bool(goteo), 0.0
        self.alarma, self.hechos, self.desde = False, 0, 0
        self.ram = None
        if ramas:
            L = self.L
            vivos = [self.W[L], self.b[L]] if ramas == "sal" else [*self.W[1:], *self.b[1:]]
            self.suf, self.ram = Suficiencia(), Ramas(vivos, sizes[0], maximo=32, reconoce=reconoce)      # sin que el tope de 8 decida nada

    def _ver(self, X, y, dicho) -> int:
        """Las ramas miran cada imagen y su resultado. Devuelve desde cuál se aprende, y corrige lo dicho si se abrió otra."""
        i0 = 0
        for i in range(len(y)):
            antes = self.suf.cerrada
            self.ram.ver(X[i].astype(float))
            # acertar paga 1 y errar cuesta 1; cada imagen cuesta 1: una oportunidad por imagen
            self.suf.paso(0.0 if dicho[i] == y[i] else -2.0, 1.0)
            _, otra = self.ram.paso(self.suf, antes, self.suf.cerrada)
            if otra:
                i0 = i + 1
                if i0 < len(y):
                    dicho[i0:] = np.argmax(self.forward(X[i0:])[-1], 1)
        return i0

    def train_batch(self, X, y):
        E = self.forward(X)
        dicho, su = np.argmax(E[-1], 1), self.sueno
        i0 = self._ver(X, y, dicho) if self.ram is not None else 0
        aprende = i0 < len(y) and (self.ram is None or not self.suf.cerrada)
        if aprende:
            if i0:
                E = self.forward(X[i0:])
            n, yb = len(y) - i0, y[i0:]
            T = np.zeros((n, self.sizes[-1]), self.f32)
            T[np.arange(n), yb] = 1.0
            if su is not None:
                su.vigilia(E[0], yb)
                su.hip.error_real(yb, error_de_anticipacion(E[-1], yb))
            cambio = self._plasticidad(E, T, despierto=True, medir=True)
            if su is not None:
                toca = su.vig.vigilia(n, cambio)
                if self.goteo:
                    if toca and not self.alarma and su.vig.sondear(su.hip, self._error_sonda):
                        self.alarma, self.hechos, self.desde = True, 0, 0
                        su.suenos += 1
                else:
                    self.cuota += self.rho * n
        if su is not None:
            if self.goteo and self.alarma:
                self._gotear(len(y))
            while self.cuota >= len(y) and self._un_lote(len(y)):
                self.cuota -= len(y)
        return dicho

    def _un_lote(self, lote: int) -> bool:
        """Falso si todavía no hay nada maduro que repasar: queda debiendo."""
        g = self.sueno.generar(lote)
        if g is None:
            return False
        self._repasar(*g)
        self.sueno.repasos += lote
        return True

    def _gotear(self, lote: int) -> None:
        """CerebroTasas._gotear en lotes: los repasos por paso del sueño por cada muestra vivida, hasta que la revisión da por reparado. Un
        banco no tiene energía: la reserva está siempre llena."""
        vig = self.sueno.vig
        for _ in range(SUENO_DEFECTO["repasos_por_paso"]):
            if not self._un_lote(lote):
                return
            self.hechos += lote
            self.desde += lote
            tope = self.hechos >= vig.max_repasos
            if self.desde >= vig.chequeo or tope:
                self.desde = 0
                if vig.rechequear(self._error_sonda):
                    self.alarma = False
                elif tope:
                    vig.habituar()
                    self.alarma = False
                if not self.alarma:
                    return

    def descansar(self, lote: int) -> None:
        """Terminó la corriente: en reposo, termina lo pendiente."""
        while self.goteo and self.alarma:
            self._gotear(lote)

    # -------------------------------------------------- examen con ramas: sin etiqueta y sin fallos, la elige lo que se ve
    def salida(self, X):
        if self.ram is None or not self.ram.R:
            return super().salida(X)
        S, V = self.por_rama(X)
        return S[V.argmax(1), np.arange(len(X))]

    def por_rama(self, X):
        R, g = self.ram.R, [w.copy() for w in self.ram.vivos]
        S = []
        for r in R:
            for w, a in zip(self.ram.vivos, r.pesos):
                w[...] = a
            S.append(self.forward(X)[-1])
        for w, a in zip(self.ram.vivos, g):
            w[...] = a
        V = np.stack([r.visto / max(float(np.linalg.norm(r.visto)), 1e-9) for r in R])
        return np.stack(S), X @ V.T

    def cerrar(self):
        """Fin de la corriente: lo que sabe la rama abierta cuenta."""
        r = self.ram.actual
        if r is None:
            self.ram.guardar(self.suf.cerrada)
        else:
            for a, w in zip(r.pesos, self.ram.vivos):
                a[...] = w


# ---------------------------------------------------------------------- W4


# ---------------------------------------------------------------------- lectura, con la regla 9
