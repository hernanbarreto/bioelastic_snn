"""Comparación externa: aprendizaje continuo online en bancos públicos de una sola pasada.

Criterios preinscritos en results/externo/criterios_comparacion_1.json. Tres bancos con el protocolo
de la publicación de origen (cada imagen de entrenamiento se ve una vez, sin reentrenar, con el
olvido medido sobre el test de cada tarea):

  pmnist_agem  MNIST permutado, protocolo de A-GEM (Chaudhry et al. 2019, ICLR): 20 permutaciones
               al azar; las 3 primeras solo para calibrar y las 17 restantes para medir; las 60 000
               imágenes de entrenamiento por tarea, una pasada, lotes de 10; red 784-256-256-10 con
               cabeza única de 10 clases.
  pmnist_hlop  MNIST permutado, protocolo de HLOP (Xiao et al. 2024, ICLR): 10 permutaciones, 60 000
               imágenes por tarea, una pasada, lotes de 64; red 784-800-800-10, cabeza única
               (dominio incremental). Calibración con las 3 primeras tareas de las semillas piloto.
  smnist_mir   MNIST dividido por clases, protocolo de MIR (Aljundi et al. 2019, NeurIPS): 5 tareas
               (0-1, 2-3, 4-5, 6-7, 8-9) con 1 000 imágenes de entrenamiento al azar por tarea, una
               pasada, lotes de 10; red 784-400-400-10 con cabeza única de 10 clases (clase
               incremental).

Aprendices (mismo tamaño en cada banco):
  h3c      la red del proyecto en su mejor configuración vigente: red en tasas de dos
           compartimentos con la regla de ráfagas en valor esperado, punto de trabajo simétrico
           (pb 0.5) y meseta sin recorte (H3c; exp_conjunciones.RateSym, el cerebro en tasas de
           492430a). El apical de cada capa oculta recibe la ráfaga de la capa de arriba por pesos
           fijos al azar; la enseñanza es local. El lote suma la regla local de cada muestra
           (media de los cambios de las muestras del lote).
  h3c_b1   la misma, muestra por muestra (lote 1)
  res      reservorio del mismo tamaño: H3c con las ocultas fijas (solo aprende la salida)
  fa       alineamiento de feedback (Lillicrap et al. 2016) en la misma red en tasas
  dfa      alineamiento directo (Nøkland 2016): el error de salida llega a cada oculta por una
           matriz fija al azar
  bp       retropropagación online en la misma red en tasas (referencia no bioplausible)
  van      perceptrón multicapa ReLU con softmax y SGD, el modelo de las publicaciones
           (referencia no bioplausible; valida el banco contra la cifra publicada)
  ewc      el mismo con consolidación elástica (Kirkpatrick et al. 2017); Fisher empírica
           diagonal acumulada durante la única pasada de cada tarea
  si       el mismo con inteligencia sináptica (Zenke, Poole y Ganguli 2017)
  h3c_mc   etapa 5, primera prueba (criterios_etapa5_1.json): h3c con consolidación por marcado y
           captura (bioelastic/dendritas/consolidacion.py); la captura la dispara la sorpresa del
           detector de g3 sobre el error de anticipación de cada muestra, sin aviso de cambio de tarea
  h3c_iid, van_iid   (solo smnist_mir) la misma corriente de 5 000 imágenes barajada: techo de una
           pasada sin cambio de distribución, como el «iid online» de MIR

Uso: python experiments/exp_externo.py calibrar <banco> <aprendices|todos>
                                      fijar
                                      medir <banco> <aprendices|todos>
                                      resumen
     etapa 5, primera prueba (consolidación por marcado y captura, h3c_mc):
                                      calibrar_e5 <banco> | fijar_e5 | medir_e5 <banco> [s0-s1] | resumen_e5
                                      diagnostico_e5 <banco>  (posterior, semillas piloto)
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

SALIDA = RAIZ / "results" / "externo"
CRITERIOS = SALIDA / "criterios_comparacion_1.json"
HIPER = SALIDA / "hiperparametros_1.json"

SEMILLAS_PILOTO = (100, 101)
SEMILLAS_MEDICION = tuple(range(10))

BANCOS = {
    "pmnist_agem": dict(tipo="permutado", n_tareas=20, cal=(0, 3), med=(3, 20), lote=10,
                        ocultas=(256, 256), por_tarea=None, ventana=1000, criterio=0.9, lca=True,
                        xi_si=0.1),
    "pmnist_hlop": dict(tipo="permutado", n_tareas=10, cal=(0, 3), med=(0, 10), lote=64,
                        ocultas=(800, 800), por_tarea=None, ventana=1000, criterio=0.9, lca=False,
                        xi_si=0.1),
    "smnist_mir": dict(tipo="dividido", n_tareas=5, cal=(0, 5), med=(0, 5), lote=10,
                       ocultas=(400, 400), por_tarea=1000, ventana=100, criterio=0.9, lca=True,
                       xi_si=1e-3),
}

# grillas de calibración (las mismas que en los criterios preinscritos; un test lo verifica)
GRILLAS = {
    "pmnist_agem": {
        "h3c": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "h3c_b1": {"eta": [0.003, 0.01, 0.03, 0.1]},
        "res": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "fa": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "dfa": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "bp": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "van": {"lr": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]},
        "ewc": {"lr": [0.03, 0.1], "lam": [1, 10, 100, 1000, 10000]},
        "si": {"lr": [0.03, 0.1], "c": [0.01, 0.1, 1, 10]},
    },
    "pmnist_hlop": {
        "h3c": {"eta": [0.03, 0.1, 0.3, 1.0]},
        "res": {"eta": [0.03, 0.1, 0.3, 1.0]},
        "fa": {"eta": [0.03, 0.1, 0.3, 1.0]},
        "dfa": {"eta": [0.03, 0.1, 0.3, 1.0]},
        "bp": {"eta": [0.03, 0.1, 0.3, 1.0]},
        "van": {"lr": [0.1]},
        "ewc": {"lr": [0.1], "lam": [10, 100, 1000, 10000]},
        "si": {"lr": [0.1], "c": [0.1, 1, 10]},
    },
    "smnist_mir": {
        "h3c": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "h3c_b1": {"eta": [0.003, 0.01, 0.03, 0.1, 0.3]},
        "res": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "fa": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "dfa": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "bp": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "van": {"lr": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]},
        "ewc": {"lr": [0.01, 0.03, 0.1], "lam": [1, 10, 100, 1000, 10000]},
        "si": {"lr": [0.01, 0.03, 0.1], "c": [0.01, 0.1, 1, 10]},
        "h3c_iid": {"eta": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "van_iid": {"lr": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]},
    },
}

# etapa 5, primera prueba (criterios en results/externo/criterios_etapa5_1.json): la red del proyecto
# con consolidación por marcado y captura. eta es la de h3c en la comparación 1 (hiperparametros_1.json);
# se calibra solo c, la fuerza de la consolidación; xi es el de SI en cada banco.
CRITERIOS_E5 = SALIDA / "criterios_etapa5_1.json"
HIPER_E5 = SALIDA / "hiperparametros_etapa5_1.json"
GRILLAS_E5 = {
    "pmnist_agem": {"h3c_mc": {"eta": [0.03], "c": [0.01, 0.1, 1, 10, 100]}},
    "pmnist_hlop": {"h3c_mc": {"eta": [0.03], "c": [0.01, 0.1, 1, 10, 100]}},
    "smnist_mir": {"h3c_mc": {"eta": [0.1], "c": [0.01, 0.1, 1, 10, 100]}},
}

SPK_POR_UNIDAD = 25.0     # spikes esperados por unidad con tasa 1: 10 eventos + 3 pb de ráfaga, pb 0.5


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _acumular(W, alpha, D, E):
    """W += alpha D^T E en el lugar (BLAS gemm sobre W^T, que es contiguo por columnas)."""
    from scipy.linalg import blas
    gemm = blas.sgemm if W.dtype == np.float32 else blas.dgemm
    r = gemm(alpha, E, D, beta=1.0, c=W.T, trans_a=1, overwrite_c=1)
    if not np.shares_memory(r, W):
        W += alpha * (D.T @ E)


# ============================================================================ datos
_DATOS = {}


def mnist():
    """(Xtr, ytr, Xte, yte) con X en float32 [0, 1] de 784 líneas."""
    if "mnist" not in _DATOS:
        from bioelastic.datasets import load_mnist
        Xtr, ytr, Xte, yte = load_mnist()
        f = lambda X: (X.reshape(len(X), -1).astype(np.float32) / 255.0)
        _DATOS["mnist"] = (f(Xtr), ytr.astype(np.int64), f(Xte), yte.astype(np.int64))
    return _DATOS["mnist"]


def tareas(banco: str, semilla: int, ytr=None, yte=None):
    """Lista de tareas del banco para una semilla: dict(perm, orden, test, clases).

    perm: permutación de píxeles (None en el dividido); orden: índices de entrenamiento en el
    orden de presentación; test: índices del test de la tarea."""
    spec = BANCOS[banco]
    if ytr is None:
        _, ytr, _, yte = mnist()
    rng = np.random.default_rng(1_000_003 * (semilla + 1) + len(banco))
    out = []
    if spec["tipo"] == "permutado":
        for _ in range(spec["n_tareas"]):
            perm = rng.permutation(784)
            out.append(dict(perm=perm, orden=rng.permutation(len(ytr)), test=np.arange(len(yte)),
                            clases=list(range(10))))
    else:
        for t in range(spec["n_tareas"]):
            par = [2 * t, 2 * t + 1]
            pool = np.flatnonzero(np.isin(ytr, par))
            orden = rng.choice(pool, size=spec["por_tarea"], replace=False)
            out.append(dict(perm=None, orden=orden, test=np.flatnonzero(np.isin(yte, par)), clases=par))
    return out


# ============================================================================ aprendices
class RedTasas:
    """Red en tasas de rate.RateNet (misma inicialización y misma dinámica), con la regla en lotes.

      e_l = sig(gain (W_l e_{l-1} + b_l) - 2)
      h3c/res: salida  p = clip(pb + amp h (y - e)),          d = (p - pb) e / amp,  h = gain (1 - e)
               oculta  p = clip(pb + amp h (Y_l d_{l+1})),    d = (p - pb) e / amp
      fa:      d_L = (y - e) f',  d_l = (Y_l d_{l+1}) f'
      dfa:     d_L = (y - e) f',  d_l = (B_l d_L) f'
      bp:      d_L = (y - e) f',  d_l = (W_{l+1}^T d_{l+1}) f'
      cambio:  W_l += eta media_lote(d_l e_{l-1}^T),  b_l += eta media_lote(d_l)
    Con lote 1, h3c es exp_conjunciones.RateSym.step y fa/bp son rate.RateNet.step (tests)."""

    def __init__(self, sizes, regla="h3c", eta=0.1, seed=0, amp=0.125, pb=0.5, gain=4.0, y0=1.0,
                 c_mc=None, xi_mc=0.1):
        if regla not in ("h3c", "res", "fa", "dfa", "bp"):
            raise ValueError(regla)
        rng = np.random.default_rng(seed)
        f32 = np.float32
        L = len(sizes) - 1
        self.sizes, self.L, self.regla, self.eta = sizes, L, regla, eta
        self.amp, self.pb, self.gain = amp, pb, gain
        self.W = [None] + [(rng.standard_normal((sizes[l], sizes[l - 1])) / np.sqrt(sizes[l - 1])).astype(f32)
                           for l in range(1, L + 1)]
        self.b = [None] + [np.zeros(sizes[l], f32) for l in range(1, L + 1)]
        self.Y = [None] + [(rng.standard_normal((sizes[l], sizes[l + 1])) * y0 / np.sqrt(sizes[l])).astype(f32)
                           for l in range(1, L)]
        if regla == "dfa":
            r2 = np.random.default_rng(seed + 5003)
            self.B = [None] + [(r2.standard_normal((sizes[l], sizes[L])) * y0 / np.sqrt(sizes[l])).astype(f32)
                               for l in range(1, L)]
        self.f32 = f32
        # etapa 5: consolidación por marcado y captura (consolidacion.py), con la captura disparada
        # por la sorpresa del detector de g3 sobre el error de anticipación de cada muestra
        self.mc = None
        if c_mc is not None:
            from bioelastic.dendritas.consolidacion import MarcadoCaptura, Sorpresa
            capas = range(L if regla == "res" else 1, L + 1)
            self.mc = MarcadoCaptura(self.W, self.b, capas, c_mc, xi_mc)
            self.sorpresa = Sorpresa(sizes[-1])
            self._U = {l: np.empty_like(self.W[l]) for l in capas}

    def forward(self, X):
        E = [np.asarray(X, self.f32)]
        for l in range(1, self.L + 1):
            E.append(_sig(self.gain * (E[-1] @ self.W[l].T + self.b[l]) - 2.0).astype(self.f32))
        return E

    def salida(self, X):
        return self.forward(X)[-1]

    def deltas(self, E, T):
        L, g = self.L, self.gain
        D = [None] * (L + 1)
        if self.regla in ("h3c", "res"):
            amp, pb = self.amp, self.pb
            h = g * (1 - E[L])
            p = np.clip(pb + amp * h * (T - E[L]), 0.0, 1.0)
            D[L] = (p - pb) * E[L] / amp
            for l in range(L - 1, 0, -1):
                h = g * (1 - E[l])
                p = np.clip(pb + amp * h * (D[l + 1] @ self.Y[l].T), 0.0, 1.0)
                D[l] = (p - pb) * E[l] / amp
            return D
        fp = lambda a: g * a * (1 - a)
        D[L] = (T - E[L]) * fp(E[L])
        for l in range(L - 1, 0, -1):
            if self.regla == "fa":
                D[l] = (D[l + 1] @ self.Y[l].T) * fp(E[l])
            elif self.regla == "dfa":
                D[l] = (D[L] @ self.B[l].T) * fp(E[l])
            else:
                D[l] = (D[l + 1] @ self.W[l + 1]) * fp(E[l])
        return D

    def train_batch(self, X, y):
        E = self.forward(X)
        n = len(y)
        T = np.zeros((n, self.sizes[-1]), self.f32)
        T[np.arange(n), y] = 1.0
        if self.mc is not None:
            from bioelastic.dendritas.consolidacion import error_de_anticipacion
            captura = False
            for err in error_de_anticipacion(E[-1], y):
                captura |= self.sorpresa.paso(float(err))
            if captura:
                self.mc.capturar(self.W, self.b)
        D = self.deltas(E, T)
        first = self.L if self.regla == "res" else 1
        for l in range(first, self.L + 1):
            if self.mc is None:
                _acumular(self.W[l], self.eta / n, D[l], E[l - 1])
                self.b[l] += self.eta * D[l].mean(0)
                continue
            mc, eta = self.mc, self.eta
            U = self._U[l]
            U[...] = 0.0
            _acumular(U, eta / n, D[l], E[l - 1])
            if mc._hay:
                dW = mc.cambio(l, self.W[l], U, eta)
                self.W[l] += dW
            else:                       # sin importancia: el mismo cálculo que h3c, bit a bit
                dW = U
                _acumular(self.W[l], eta / n, D[l], E[l - 1])
            mc.marcar(l, U, dW, eta)
            ub = (eta * D[l].mean(0)).astype(self.f32)
            db = mc.cambio(l, self.b[l], ub, eta, sesgo=True)
            mc.marcar(l, ub, db, eta, sesgo=True)
            self.b[l] += db
        return np.argmax(E[-1], 1)

    def actividad(self, X):
        """Spikes esperados por inferencia (ocultas y salida), con el conteo del proyecto."""
        E = self.forward(X)
        return SPK_POR_UNIDAD * float(sum(e.sum(1).mean() for e in E[1:]))

    def fin_tarea(self):
        pass


class MLPRelu:
    """Perceptrón multicapa ReLU con softmax y entropía cruzada, SGD sobre la media del lote.

    reg="ewc": + lam/2 sum_t F_t (theta - theta*_t)^2, F_t la Fisher empírica diagonal (media de los
    gradientes por muestra al cuadrado) acumulada durante la única pasada de la tarea t.
    reg="si": + c sum Omega (theta - theta*)^2 (Zenke et al. 2017): omega acumula -g dtheta con el
    gradiente sin regularizar; al final de cada tarea Omega += omega / (Delta^2 + xi)."""

    def __init__(self, sizes, lr=0.03, seed=0, reg=None, lam=0.0, c=0.0, xi=0.1, dtype=np.float32):
        rng = np.random.default_rng(seed)
        f32 = dtype
        L = len(sizes) - 1
        self.sizes, self.L, self.lr, self.reg, self.lam, self.c, self.xi = sizes, L, lr, reg, lam, c, xi
        self.W, self.b = [None], [None]
        for l in range(1, L + 1):
            k = 1.0 / np.sqrt(sizes[l - 1])
            self.W.append(rng.uniform(-k, k, (sizes[l], sizes[l - 1])).astype(f32))
            self.b.append(rng.uniform(-k, k, sizes[l]).astype(f32))
        self.f32 = f32
        z = lambda: [None] + [np.zeros_like(w) for w in self.W[1:]]
        zb = lambda: [None] + [np.zeros_like(v) for v in self.b[1:]]
        if reg == "ewc":
            self.Fa, self.Fab = z(), zb()           # Fisher de la tarea en curso (suma)
            self.n_f = 0
            self.Fs, self.Fsb = z(), zb()           # suma de Fisher de las tareas cerradas
            self.FT, self.FTb = z(), zb()           # suma de F_t theta*_t
        elif reg == "si":
            self.om, self.omb = z(), zb()
            self.Om, self.Omb = z(), zb()
            self.ref = [None] + [w.copy() for w in self.W[1:]]
            self.refb = [None] + [v.copy() for v in self.b[1:]]

    def _forward(self, X):
        A = [np.asarray(X, self.f32)]
        for l in range(1, self.L):
            A.append(np.maximum(A[-1] @ self.W[l].T + self.b[l], 0.0))
        return A, A[-1] @ self.W[self.L].T + self.b[self.L]

    def salida(self, X):
        return self._forward(X)[1]

    def grads(self, X, y, fisher=False):
        """Gradientes de la entropía cruzada media (y, si fisher, la suma de los gradientes por
        muestra al cuadrado)."""
        A, z = self._forward(X)
        n = len(y)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        d = p.astype(self.f32)
        d[np.arange(n), y] -= 1.0                    # delta por muestra en la salida
        gW, gb, fW, fb = [None] * (self.L + 1), [None] * (self.L + 1), [None] * (self.L + 1), [None] * (self.L + 1)
        for l in range(self.L, 0, -1):
            gW[l] = (d.T @ A[l - 1]) / n
            gb[l] = d.mean(0)
            if fisher:
                fW[l] = (d * d).T @ (A[l - 1] * A[l - 1])
                fb[l] = (d * d).sum(0)
            if l > 1:
                d = (d @ self.W[l]) * (A[l - 1] > 0)
        return gW, gb, fW, fb, np.argmax(z, 1)

    def train_batch(self, X, y):
        A, z = self._forward(X)
        n = len(y)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        d = p.astype(self.f32)
        d[np.arange(n), y] -= 1.0
        pred = np.argmax(z, 1)
        lr, reg = self.lr, self.reg
        for l in range(self.L, 0, -1):
            a = A[l - 1]
            gb = d.mean(0)
            d_abajo = (d @ self.W[l]) * (a > 0) if l > 1 else None
            if reg is None:
                _acumular(self.W[l], -lr / n, d, a)
                self.b[l] -= (lr * gb).astype(self.f32)
            elif reg == "ewc":
                _acumular(self.Fa[l], 1.0, d * d, a * a)
                self.Fab[l] += (d * d).sum(0)
                pen = self.lam * (self.Fs[l] * self.W[l] - self.FT[l])
                penb = self.lam * (self.Fsb[l] * self.b[l] - self.FTb[l])
                _acumular(self.W[l], -lr / n, d, a)
                self.W[l] -= (lr * pen).astype(self.f32)
                self.b[l] -= (lr * (gb + penb)).astype(self.f32)
            else:
                gW = (d.T @ a) / n
                dW = -lr * (gW + 2 * self.c * self.Om[l] * (self.W[l] - self.ref[l]))
                db = -lr * (gb + 2 * self.c * self.Omb[l] * (self.b[l] - self.refb[l]))
                self.om[l] -= gW * dW
                self.omb[l] -= gb * db
                self.W[l] += dW.astype(self.f32)
                self.b[l] += db.astype(self.f32)
            d = d_abajo
        if reg == "ewc":
            self.n_f += n
        return pred

    def fin_tarea(self):
        if self.reg == "ewc" and self.n_f:
            for l in range(1, self.L + 1):
                F, Fb = self.Fa[l] / self.n_f, self.Fab[l] / self.n_f
                self.Fs[l] += F
                self.Fsb[l] += Fb
                self.FT[l] += F * self.W[l]
                self.FTb[l] += Fb * self.b[l]
                self.Fa[l][...] = 0.0
                self.Fab[l][...] = 0.0
            self.n_f = 0
        elif self.reg == "si":
            for l in range(1, self.L + 1):
                self.Om[l] += self.om[l] / ((self.W[l] - self.ref[l]) ** 2 + self.xi)
                self.Omb[l] += self.omb[l] / ((self.b[l] - self.refb[l]) ** 2 + self.xi)
                self.om[l][...] = 0.0
                self.omb[l][...] = 0.0
                self.ref[l] = self.W[l].copy()
                self.refb[l] = self.b[l].copy()

    def actividad(self, X):
        return None


def base(aprendiz: str) -> str:
    return aprendiz[:-4] if aprendiz.endswith("_iid") else aprendiz


def construir(aprendiz: str, sizes, hp: dict, seed: int, xi: float = 0.1):
    a = base(aprendiz)
    if a in ("h3c", "h3c_b1"):
        return RedTasas(sizes, "h3c", hp["eta"], seed)
    if a == "h3c_mc":
        return RedTasas(sizes, "h3c", hp["eta"], seed, c_mc=hp["c"], xi_mc=xi)
    if a in ("res", "fa", "dfa", "bp"):
        return RedTasas(sizes, a, hp["eta"], seed)
    if a == "van":
        return MLPRelu(sizes, hp["lr"], seed)
    if a == "ewc":
        return MLPRelu(sizes, hp["lr"], seed, reg="ewc", lam=hp["lam"])
    if a == "si":
        return MLPRelu(sizes, hp["lr"], seed, reg="si", c=hp["c"], xi=xi)
    raise ValueError(aprendiz)


# ============================================================================ medidas
def olvido(acc):
    """Olvido de A-GEM: media sobre las tareas j < K de max_{l < K} a_{l,j} - a_{K,j}."""
    K = acc.shape[0]
    if K < 2:
        return float("nan")
    return float(np.mean([np.nanmax(acc[j:K - 1, j]) - acc[K - 1, j] for j in range(K - 1)]))


def bwt(acc):
    """Transferencia hacia atrás (HLOP, GEM): media sobre j < K de a_{K,j} - a_{j,j}."""
    K = acc.shape[0]
    if K < 2:
        return float("nan")
    return float(np.mean([acc[K - 1, j] - acc[j, j] for j in range(K - 1)]))


def muestras_hasta(ok, ventana, criterio):
    """Imágenes de la tarea hasta el final de la primera ventana de acierto en línea >= criterio;
    la que no llega cuenta una ventana después del final (censura)."""
    n = len(ok)
    m = n - n % ventana
    if m == 0:
        return n + ventana, False
    v = ok[:m].reshape(-1, ventana).mean(1)
    i = np.flatnonzero(v >= criterio)
    return (int((i[0] + 1) * ventana), True) if len(i) else (n + ventana, False)


# ============================================================================ corrida
def evaluar(net, Xte, yte, t, actividad=False, trozo=2500):
    idx = t["test"]
    ok, act = 0, 0.0
    for i in range(0, len(idx), trozo):
        Xb = Xte[idx[i:i + trozo]]
        if t["perm"] is not None:
            Xb = Xb[:, t["perm"]]
        ok += int((np.argmax(net.salida(Xb), 1) == yte[idx[i:i + trozo]]).sum())
        if actividad:
            a = net.actividad(Xb)
            act += (a or 0.0) * len(Xb)
    return ok / len(idx), (act / len(idx) if actividad else None)


def correr(banco: str, aprendiz: str, hp: dict, semilla: int, fase: str = "med", datos=None) -> dict:
    spec = BANCOS[banco]
    Xtr, ytr, Xte, yte = datos or mnist()
    todas = tareas(banco, semilla, ytr, yte)
    a0, a1 = spec["cal"] if fase == "cal" else spec["med"]
    ev = todas[a0:a1]
    sizes = [784, *spec["ocultas"], 10]
    net = construir(aprendiz, sizes, hp, 20_000 + semilla, xi=spec["xi_si"])
    B = 1 if base(aprendiz) == "h3c_b1" else spec["lote"]
    K = len(ev)
    t0 = time.process_time()
    if aprendiz.endswith("_iid"):
        # la misma corriente de imágenes, barajada: una pasada sin cambio de distribución
        rng = np.random.default_rng(semilla + 77)
        orden = rng.permutation(np.concatenate([t["orden"] for t in ev]))
        for i in range(0, len(orden), B):
            j = orden[i:i + B]
            net.train_batch(Xtr[j], ytr[j])
        fin = [evaluar(net, Xte, yte, t)[0] for t in ev]
        return {"banco": banco, "aprendiz": aprendiz, "hp": hp, "semilla": semilla, "fase": fase,
                "A": float(np.mean(fin)), "acc_final": [round(x, 4) for x in fin],
                "cpu_s": time.process_time() - t0}
    acc = np.full((K, K), np.nan)
    lca = np.full((K, 11), np.nan) if spec["lca"] else None
    oks, muestras, llegan, capturas = [], [], [], []
    mc = getattr(net, "mc", None)
    for k, t in enumerate(ev):
        orden = t["orden"]
        ok = np.zeros(len(orden), np.int8)
        if lca is not None:
            lca[k, 0] = evaluar(net, Xte, yte, t)[0]
        visto = 0
        for i in range(0, len(orden), B):
            j = orden[i:i + B]
            Xb = Xtr[j] if t["perm"] is None else Xtr[j][:, t["perm"]]
            ok[i:i + B] = net.train_batch(Xb, ytr[j]) == ytr[j]
            visto += len(j)
            if lca is not None and visto % spec["lote"] == 0 and visto // spec["lote"] <= 10:
                lca[k, visto // spec["lote"]] = evaluar(net, Xte, yte, t)[0]
        net.fin_tarea()
        if mc is not None:
            capturas.append(mc.capturas)
        ult = k == K - 1
        spk = []
        for jj in range(k + 1):
            acc[k, jj], s = evaluar(net, Xte, yte, ev[jj], actividad=ult)
            spk.append(s)
        oks.append(ok)
        m, ll = muestras_hasta(ok, spec["ventana"], spec["criterio"])
        muestras.append(m)
        llegan.append(ll)
    spk = [s for s in spk if s is not None]
    return {"banco": banco, "aprendiz": aprendiz, "hp": hp, "semilla": semilla, "fase": fase,
            "n_tareas": K, "acc": np.round(acc, 4).tolist(),
            "A": float(np.mean(acc[K - 1])), "F": olvido(acc), "BWT": bwt(acc),
            "A_diag": float(np.mean(np.diag(acc))),
            "en_linea": float(np.mean(np.concatenate(oks))),
            "en_linea_por_tarea": [round(float(o.mean()), 4) for o in oks],
            "muestras_por_tarea": muestras, "muestras_media": float(np.mean(muestras)),
            "tareas_que_llegan": int(sum(llegan)),
            "lca_Z": (np.round(np.nanmean(lca, 0), 4).tolist() if lca is not None else None),
            "LCA10": (float(np.mean(np.nanmean(lca, 0))) if lca is not None else None),
            "spikes_por_inferencia": (float(np.mean(spk)) if spk and spk[0] else None),
            "capturas_acumuladas_por_tarea": capturas if mc is not None else None,
            "cpu_s": time.process_time() - t0}


# ============================================================================ caché, calibración, medición
def _hpstr(hp):
    return "_".join(f"{k}{v:g}" for k, v in sorted(hp.items()))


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


def combinaciones(grilla: dict):
    claves = sorted(grilla)
    out = [{}]
    for k in claves:
        out = [dict(o, **{k: v}) for o in out for v in grilla[k]]
    return out


def lista_aprendices(banco, arg):
    return list(GRILLAS[banco]) if arg == "todos" else arg.split(",")


def _grilla(banco, aprendiz):
    """La grilla preinscrita del aprendiz: la de la comparación 1 o la de la etapa 5."""
    return GRILLAS_E5[banco][aprendiz] if aprendiz in GRILLAS_E5.get(banco, {}) else GRILLAS[banco][aprendiz]


def _paso(clave, v, abajo):
    """Valor siguiente fuera de la grilla: tasas en pasos de ~3 (0.03 -> 0.01 -> 0.003; 1 -> 3),
    lam y c en décadas."""
    if clave in ("lam", "c"):
        return float(f"{v / 10 if abajo else v * 10:.3g}")
    return float(f"{v / 3 if abajo else v * 3:.1g}")


def _ext_nombre(banco, aprendiz=None):
    return "extensiones_etapa5" if aprendiz in GRILLAS_E5.get(banco, {}) else "extensiones"


def _extensiones(banco, aprendiz=None):
    f = SALIDA / banco / f"{_ext_nombre(banco, aprendiz)}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def configuraciones(banco, aprendiz):
    """La grilla preinscrita más los puntos agregados por la regla del borde (enmienda 1)."""
    out = combinaciones(_grilla(banco, aprendiz))
    for hp in _extensiones(banco, aprendiz).get(aprendiz, []):
        if hp not in out:
            out.append(hp)
    return out


def _correr_cal(banco, a, hp):
    for s in SEMILLAS_PILOTO:
        nom = f"cal_{a}_{_hpstr(hp)}_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, a, hp, s, "cal")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "cpu %.0f" % r["cpu_s"], flush=True)


def extender(banco, aprendiz, max_pasos=2):
    """Enmienda 1, regla del borde: si el valor elegido de un hiperparámetro queda en el extremo
    de los valores probados (y la grilla preinscrita tiene más de un valor), se prueba el valor
    siguiente hacia afuera con los demás fijos en los elegidos; hasta 2 pasos por lado."""
    for _ in range(4 * max_pasos):
        e = elegir(banco, aprendiz)
        if e is None:
            return
        hp = e["hp"]
        nuevo = None
        for clave, base_vals in _grilla(banco, aprendiz).items():
            if len(base_vals) < 2:
                continue
            probados = sorted({c[clave] for c in configuraciones(banco, aprendiz)
                               if all(c[k] == hp[k] for k in hp if k != clave)})
            v = hp[clave]
            for abajo, borde, extremo in ((True, probados[0], min(base_vals)), (False, probados[-1], max(base_vals))):
                pasos = sum(1 for x in probados if (x < extremo if abajo else x > extremo))
                if v == borde and pasos < max_pasos:
                    nuevo = dict(hp, **{clave: _paso(clave, v, abajo)})
                    break
            if nuevo:
                break
        if nuevo is None:
            return
        ext = _extensiones(banco, aprendiz)
        ext.setdefault(aprendiz, []).append(nuevo)
        _guardar(banco, _ext_nombre(banco, aprendiz), ext)
        _correr_cal(banco, aprendiz, nuevo)


def calibrar(banco, aprendices):
    for a in aprendices:
        for hp in combinaciones(_grilla(banco, a)):
            _correr_cal(banco, a, hp)
        extender(banco, a)


def elegir(banco, aprendiz):
    """Mayor A medio en los pilotos; empate dentro de 0.005, menos muestras medias hasta el
    criterio; después, menos spikes por inferencia; después, el primero probado."""
    filas = []
    for i, hp in enumerate(configuraciones(banco, aprendiz)):
        R = [_hecho(banco, f"cal_{aprendiz}_{_hpstr(hp)}_s{s}") for s in SEMILLAS_PILOTO]
        if any(r is None for r in R):
            return None
        filas.append((float(np.mean([r["A"] for r in R])),
                      float(np.mean([r.get("muestras_media", 0.0) for r in R])),
                      float(np.mean([r.get("spikes_por_inferencia") or 0.0 for r in R])), i, hp))
    mejor = max(f[0] for f in filas)
    cand = sorted([f for f in filas if f[0] >= mejor - 0.005], key=lambda f: (f[1], f[2], f[3]))
    f = cand[0]
    return {"hp": f[4], "A_piloto": f[0], "muestras_piloto": f[1],
            "grilla": {_hpstr(x[4]): round(x[0], 4) for x in filas}}


def fijar():
    out = {}
    for banco in BANCOS:
        out[banco] = {}
        for a in GRILLAS[banco]:
            e = elegir(banco, a)
            if e is not None:
                out[banco][a] = e
    HIPER.parent.mkdir(parents=True, exist_ok=True)
    HIPER.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: {a: v["hp"] for a, v in d.items()} for b, d in out.items()}, indent=1))
    return out


def medir(banco, aprendices):
    hip = json.loads(HIPER.read_text())[banco]
    for s in SEMILLAS_MEDICION:
        for a in aprendices:
            nom = f"med_{a}_s{s}"
            if _hecho(banco, nom) is None:
                r = correr(banco, a, hip[a]["hp"], s, "med")
                _guardar(banco, nom, r)
                print(banco, nom, "A %.4f" % r["A"], "cpu %.0f" % r["cpu_s"], flush=True)


# ============================================================================ resumen
def _ic(d):
    from scipy import stats
    d = np.asarray(d, float)
    if len(d) < 2 or np.all(d == d[0]):
        return [float(d.mean()), float(d.mean())]
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean() - h), float(d.mean() + h)]


def resumen():
    crit = json.loads(CRITERIOS.read_text())
    out = {}
    for banco in BANCOS:
        R = {}
        for a in GRILLAS[banco]:
            L = [_hecho(banco, f"med_{a}_s{s}") for s in SEMILLAS_MEDICION]
            if all(r is not None for r in L):
                R[a] = L
        if not R:
            continue
        tab = {}
        for a, L in R.items():
            fila = {}
            for m in ("A", "F", "BWT", "A_diag", "en_linea", "muestras_media", "tareas_que_llegan", "LCA10",
                      "spikes_por_inferencia"):
                v = [r.get(m) for r in L]
                if v[0] is None:
                    continue
                v = np.array(v, float)
                fila[m] = {"media": float(v.mean()), "de": float(v.std(ddof=1)), "ic95": _ic(v),
                           "min": float(v.min()), "max": float(v.max())}
            fila["cpu_s_medio"] = float(np.mean([r["cpu_s"] for r in L]))
            tab[a] = fila
        comp = {}
        if "h3c" in R:
            for a, L in R.items():
                if a == "h3c" or a.endswith("_iid"):
                    continue
                c = {}
                for m in ("A", "F", "en_linea", "muestras_media", "spikes_por_inferencia"):
                    if R["h3c"][0].get(m) is None or L[0].get(m) is None:
                        continue
                    d = [x[m] - y[m] for x, y in zip(R["h3c"], L)]
                    c[m] = {"h3c_menos": float(np.mean(d)), "ic95": _ic(d)}
                comp[a] = c
        pub = {}
        if "h3c" in tab:
            A = tab["h3c"]["A"]
            for nombre, v in crit["bancos"][banco]["publicado"].items():
                if v.get("A") is None:
                    continue
                ref = v["A"] / 100.0
                lo, hi = A["ic95"]
                pub[nombre] = {"publicado_A": ref, "h3c_menos": A["media"] - ref,
                               "lectura": "por encima" if lo > ref else ("por debajo" if hi < ref else "dentro del IC")}
        val = {}
        vref = crit["bancos"][banco].get("validacion")
        if vref and "van" in tab:
            d = tab["van"]["A"]["media"] - vref["A"] / 100.0
            val = {"referencia": vref["fila"], "publicado_A": vref["A"] / 100.0, "van_A": tab["van"]["A"]["media"],
                   "diferencia": d, "reproduce": abs(d) <= crit["validacion_tolerancia_puntos"] / 100.0}
        out[banco] = {"tabla": tab, "h3c_contra_locales": comp, "h3c_contra_publicado": pub,
                      "validacion_del_banco": val}
    (SALIDA / "resumen_1.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for banco, d in out.items():
        print(f"\n== {banco}")
        for a, f in d["tabla"].items():
            s = "  ".join(f"{m} {v['media']:.4f}" for m, v in f.items() if isinstance(v, dict))
            print(f"{a:8s} {s}")
        for a, c in d["h3c_contra_locales"].items():
            print("  h3c -", a, {m: (round(v['h3c_menos'], 4), [round(x, 4) for x in v['ic95']]) for m, v in c.items()})
        print("  publicado:", d["h3c_contra_publicado"])
        print("  validación:", d["validacion_del_banco"])
    return out


# ============================================================================ etapa 5, primera prueba
def fijar_e5():
    out = {}
    for banco, g in GRILLAS_E5.items():
        out[banco] = {}
        for a in g:
            e = elegir(banco, a)
            if e is not None:
                out[banco][a] = e
    HIPER_E5.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: {a: v["hp"] for a, v in d.items()} for b, d in out.items()}, indent=1))
    return out


def medir_e5(banco, semillas=SEMILLAS_MEDICION):
    hip = json.loads(HIPER_E5.read_text())[banco]
    for s in semillas:
        for a in GRILLAS_E5[banco]:
            nom = f"med_{a}_s{s}"
            if _hecho(banco, nom) is None:
                r = correr(banco, a, hip[a]["hp"], s, "med")
                _guardar(banco, nom, r)
                print(banco, nom, "A %.4f" % r["A"], "capturas", r["capturas_acumuladas_por_tarea"][-1],
                      "cpu %.0f" % r["cpu_s"], flush=True)


DIAG_E5_C = (0.1, 1, 10)


def diagnostico_e5(banco, semillas=SEMILLAS_PILOTO):
    """Diagnóstico posterior al veredicto (descriptivo, solo semillas piloto): la corriente completa
    de medición (17 tareas en pmnist_agem, 10 en pmnist_hlop) con h3c y con h3c_mc para varios c.
    Pregunta si la calibración con 3 tareas eligió bien la fuerza de la consolidación."""
    eta = json.loads(HIPER.read_text())[banco]["h3c"]["hp"]["eta"]
    for s in semillas:
        for a, hp in [("h3c", {"eta": eta})] + [("h3c_mc", {"eta": eta, "c": c}) for c in DIAG_E5_C]:
            nom = f"diag5_{a}_{_hpstr(hp)}_s{s}"
            if _hecho(banco, nom) is None:
                r = correr(banco, a, hp, s, "med")
                _guardar(banco, nom, r)
                print(banco, nom, "A %.4f" % r["A"], "cpu %.0f" % r["cpu_s"], flush=True)
    out = {}
    for a, hp in [("h3c", {"eta": eta})] + [("h3c_mc", {"eta": eta, "c": c}) for c in DIAG_E5_C]:
        R = [_hecho(banco, f"diag5_{a}_{_hpstr(hp)}_s{s}") for s in semillas]
        if all(r is not None for r in R):
            out[f"{a}_{_hpstr(hp)}"] = {m: float(np.mean([r[m] for r in R])) for m in ("A", "F", "A_diag", "en_linea")}
            out[f"{a}_{_hpstr(hp)}"]["capturas"] = float(np.mean([r["capturas_acumuladas_por_tarea"][-1] for r in R])) \
                if a == "h3c_mc" else None
    _guardar(banco, "diag5_resumen", out)
    print(json.dumps(out, indent=1))
    return out


def _sem(txt):
    a, b = txt.split("-") if "-" in txt else (txt, txt)
    return tuple(range(int(a), int(b) + 1))


def _pareada(A, B, clave, idx=None):
    v = lambda r: r[clave][idx] if idx is not None else r[clave]
    d = [v(x) - v(y) for x, y in zip(A, B)]
    return {"media": float(np.mean(d)), "ic95": _ic(d), "gana": int(sum(x > 0 for x in d)),
            "pierde": int(sum(x < 0 for x in d)), "por_semilla": [round(x, 4) for x in d]}


def resumen_e5():
    """Veredicto de la etapa 5, primera prueba, con las reglas de criterios_etapa5_1.json."""
    crit = json.loads(CRITERIOS_E5.read_text())
    c1 = json.loads(CRITERIOS.read_text())
    margen = crit["control_de_dano"]["margen_puntos"] / 100.0
    out = {}
    for banco in BANCOS:
        L = {a: [_hecho(banco, f"med_{a}_s{s}") for s in SEMILLAS_MEDICION]
             for a in ("h3c_mc", "h3c", "ewc", "si", "van")}
        if any(r is None for r in L["h3c_mc"]) or any(r is None for r in L["h3c"]):
            continue
        tab = {}
        for a, R in L.items():
            if any(r is None for r in R):
                continue
            fila = {}
            for m in ("A", "F", "BWT", "A_diag", "en_linea", "muestras_media", "spikes_por_inferencia"):
                if R[0].get(m) is None:
                    continue
                v = np.array([r[m] for r in R], float)
                fila[m] = {"media": float(v.mean()), "ic95": _ic(v)}
            v = np.array([r["en_linea_por_tarea"][0] for r in R], float)
            fila["en_linea_primera_tarea"] = {"media": float(v.mean()), "ic95": _ic(v)}
            fila["cpu_s_medio"] = float(np.mean([r["cpu_s"] for r in R]))
            tab[a] = fila
        mc, h = L["h3c_mc"], L["h3c"]
        caps = [r["capturas_acumuladas_por_tarea"] for r in mc]
        principal = _pareada(mc, h, "A")
        control = _pareada(mc, h, "en_linea_por_tarea", 0)
        d = {"tabla": tab,
             "hp": json.loads(HIPER_E5.read_text())[banco]["h3c_mc"]["hp"],
             "mc_menos_h3c": {m: _pareada(mc, h, m) for m in ("A", "F", "A_diag", "en_linea")},
             "control_primera_tarea": control,
             "capturas": {"total_media": float(np.mean([c[-1] for c in caps])),
                          "tareas": len(caps[0]),
                          "por_semilla": [c[-1] for c in caps],
                          "en_la_primera_tarea": [c[0] for c in caps]},
             "distancia": {a: _pareada(mc, L[a], "A") for a in ("ewc", "si", "van")
                           if all(r is not None for r in L[a])},
             "publicado": {n: {"publicado_A": v["A"], "mc_menos": 100 * tab["h3c_mc"]["A"]["media"] - v["A"]}
                           for n, v in c1["bancos"][banco]["publicado"].items() if v.get("A") is not None}}
        if banco in crit["criterio_principal"]["bancos"]:
            d["criterio_principal"] = bool(principal["ic95"][0] > 0 and principal["gana"] == len(SEMILLAS_MEDICION))
            d["control_cumple"] = bool(control["ic95"][0] > -margen)
        out[banco] = d
    perm = crit["criterio_principal"]["bancos"]
    if all(b in out for b in perm):
        gana = all(out[b]["criterio_principal"] for b in perm)
        dano = all(out[b]["control_cumple"] for b in perm)
        out["veredicto"] = {"criterio_principal": gana, "control_de_dano": dano,
                            "entra_al_default": bool(gana and dano),
                            "prueba_en_el_mundo": bool(gana and dano)}
    (SALIDA / "resumen_etapa5_1.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for banco, d in out.items():
        if banco == "veredicto":
            print("\nveredicto:", d)
            continue
        print(f"\n== {banco}  hp {d['hp']}  capturas medias {d['capturas']['total_media']:.1f}")
        for a, f in d["tabla"].items():
            print(f"{a:7s} A {f['A']['media']:.4f} {[round(x, 4) for x in f['A']['ic95']]}  "
                  f"en línea 1.ª tarea {f['en_linea_primera_tarea']['media']:.4f}")
        print("  mc - h3c A:", round(d["mc_menos_h3c"]["A"]["media"], 4), [round(x, 4) for x in d["mc_menos_h3c"]["A"]["ic95"]],
              d["mc_menos_h3c"]["A"]["gana"], "de 10")
        print("  control 1.ª tarea:", round(d["control_primera_tarea"]["media"], 4),
              [round(x, 4) for x in d["control_primera_tarea"]["ic95"]])
        print("  distancia:", {a: round(v["media"], 4) for a, v in d["distancia"].items()})
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "calibrar":
        calibrar(sys.argv[2], lista_aprendices(sys.argv[2], sys.argv[3]))
    elif cmd == "extender":
        for a in lista_aprendices(sys.argv[2], sys.argv[3]):
            extender(sys.argv[2], a)
    elif cmd == "fijar":
        fijar()
    elif cmd == "medir":
        medir(sys.argv[2], lista_aprendices(sys.argv[2], sys.argv[3]))
    elif cmd == "resumen":
        resumen()
    elif cmd == "calibrar_e5":
        calibrar(sys.argv[2], list(GRILLAS_E5[sys.argv[2]]))
    elif cmd == "fijar_e5":
        fijar_e5()
    elif cmd == "medir_e5":
        medir_e5(sys.argv[2], _sem(sys.argv[3]) if len(sys.argv) > 3 else SEMILLAS_MEDICION)
    elif cmd == "resumen_e5":
        resumen_e5()
    elif cmd == "diagnostico_e5":
        diagnostico_e5(sys.argv[2])
    else:
        raise SystemExit(__doc__)
