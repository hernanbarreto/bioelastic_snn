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
  h3c_hlop etapa 5, segunda prueba (criterios_etapa5_2.json): h3c con proyección ortogonal hebbiana
           (bioelastic/dendritas/proyeccion.py): circuitos laterales que aprenden el subespacio de la
           entrada de cada capa y proyectan la traza de la plasticidad fuera de lo consolidado; la
           captura la disparan el error inesperado de g3 y la novedad sensorial, sin aviso de tarea
  h3c_lo   h3c con la salida en log-odds, d = t - e (prueba formal, criterios_logodds.json)
  h3c_lo_vm    h3c_lo con la velocidad propia por modo, local (criterios_modos.json)
  h3c_lo_hlopn  etapa 5, séptima prueba (criterios_etapa5_lo_hlopn.json, que la llama sexta): la
           salida en log-odds con la proyección ortogonal hebbiana con necesidad de h3c_hlopn
  h3c_iid, van_iid   (solo smnist_mir) la misma corriente de 5 000 imágenes barajada: techo de una
           pasada sin cambio de distribución, como el «iid online» de MIR
  h3c_sueno  etapa 5, sexta prueba (criterios_etapa5_sueno_1.json, que la llaman cuarta): h3c con sueño con repaso
           generativo (bioelastic/dendritas/repaso.py): un hipocampo de asambleas por clase y contexto
           que aprenden con reglas hebbianas un modelo generativo de la entrada, sin guardar
           ejemplos; la presión de sueño crece con el error de anticipación y, al superar el umbral, la
           red repasa muestras generadas con la clase de la asamblea como enseñanza
  h3c_sueno_hlopn  el mismo sueño con la proyección ortogonal hebbiana con necesidad (combinación)
  h3c_er   control: el mismo sueño con 50 ejemplos crudos por clase en lugar del hipocampo generativo
  h3c_lo_sueno  diagnóstico posterior, no preinscrito: el sueño con la salida en log-odds del default
           (README 6.12), con la tasa de h3c_lo (hiperparametros_logodds.json)
  h3c_lo_vm_se  etapa 5, décima prueba (criterios_etapa5_se.json): el mismo sueño por necesidad con el
           hipocampo de episodios reales (repaso.HipocampoEpisodico)
  h3c_lo_vm_sn  etapa 5, novena prueba (criterios_etapa5_sn.json): el default vigente (h3c_lo_vm) con el
           sueño por necesidad (repaso.SuenoPorNecesidad): duerme cuando detecta el olvido de lo
           ausente, sondeándose con muestras generadas por el hipocampo

Uso: python experiments/exp_externo.py calibrar <banco> <aprendices|todos>
                                      fijar
                                      medir <banco> <aprendices|todos>
                                      resumen
     etapa 5, segunda prueba (h3c_hlop): calibrar_e5b <banco> | fijar_e5b | medir_e5b <banco> [s0-s1]
                                      | resumen_e5b
     salida en log-odds (h3c_lo): calibrar_lo <banco> | fijar_lo | medir_lo <banco> [s0-s1] | resumen_lo
     velocidad por modo (h3c_lo_vm): fijar_vm | medir_vm <banco> [s0-s1] | resumen_vm
     etapa 5, tercera prueba (h3c_hlopn, el circuito lateral sujeto a la necesidad):
                                      medir_e5c <banco> [s0-s1] | resumen_e5c
     etapa 5, sexta prueba (sueño con repaso generativo):
                                      calibrar_sueno | fijar_sueno | medir_sueno <banco> <aprendiz> [s0-s1]
                                      | resumen_sueno
     etapa 5, séptima prueba (h3c_lo_hlopn): calibrar_lohl <banco> | fijar_lohl | medir_lohl <banco>
                                      [s0-s1] | resumen_lohl
     etapa 5, décima prueba (h3c_lo_vm_se, sueño de episodios): calibrar_se | medir_se <banco> [s0-s1]
                                      | resumen_se
     etapa 5, novena prueba (h3c_lo_vm_sn, sueño por necesidad): calibrar_sn | medir_sn <banco> [s0-s1]
                                      | resumen_sn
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

# etapa 5, segunda prueba (criterios en results/externo/criterios_etapa5_2.json): la red del proyecto
# con proyección ortogonal hebbiana (h3c_hlop). eta es la de h3c en la comparación 1; se calibra solo
# tau, la fracción de energía que consolida cada captura, con la secuencia completa de las semillas
# piloto.
CRITERIOS_E5B = SALIDA / "criterios_etapa5_2.json"
HIPER_E5B = SALIDA / "hiperparametros_etapa5_2.json"
GRILLAS_E5B = {
    "pmnist_agem": {"eta": 0.03, "tau": [0.90, 0.95, 0.97, 0.99]},
    "pmnist_hlop": {"eta": 0.03, "tau": [0.90, 0.95, 0.97, 0.99]},
    "smnist_mir": {"eta": 0.1, "tau": [0.90, 0.95, 0.97, 0.99]},
}
BORDE_E5B = {"abajo": [0.80, 0.70], "arriba": [0.995, 0.998]}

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
                 hlop_tau=None, salida="h3c", sueno=None, modos_eps=None, rala=None, repaso=None,
                 consolidacion=None, retro=None, profundidad=None):
        if regla not in ("h3c", "res", "fa", "dfa", "bp"):
            raise ValueError(regla)
        if salida not in ("h3c", "logodds"):
            raise ValueError(salida)
        # salida "logodds" (README 3.9 y 6.12): la salida de h3c y res aprende con d = t - e
        self.regla_salida = salida
        rng = np.random.default_rng(seed)
        f32 = np.float32
        # capa rala fija (README 6.20; bioelastic/dendritas/rala.py): rala = (N, k), la entrada pasa por
        # la expansión a N unidades con k activas antes de las ocultas; sizes[0] pasa a ser N
        self.capa_rala = None
        if rala is not None:
            from bioelastic.dendritas.rala import CapaRala
            self.capa_rala = CapaRala(sizes[0], int(rala[0]), int(rala[1]), seed, dtype=f32)
            sizes = [int(rala[0]), *sizes[1:]]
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
        # la vuelta que aprende y el nacimiento en columna (bioelastic/dendritas/profunda.py)
        from bioelastic.dendritas.profunda import armar
        self.prof = armar(self, profundidad, retro)
        if self.prof is not None and (regla != "h3c" or modos_eps is None):
            raise ValueError("la vuelta que aprende va con h3c y la velocidad por modo")
        # etapa 5, segunda prueba: proyección ortogonal hebbiana (proyeccion.py) con la captura
        # disparada por la sorpresa (error inesperado de g3 y novedad sensorial)
        self.ph = None
        if hlop_tau is not None:
            from bioelastic.dendritas.proyeccion import ProyeccionHebbiana, Sorpresa
            capas = range(L if regla == "res" else 1, L + 1)
            self.ph = ProyeccionHebbiana(sizes, capas, hlop_tau, seed, dtype=f32)
            self.sorpresa = Sorpresa(sizes[-1])
        # etapa 5, sexta prueba: sueño con repaso generativo gobernado por la presión de sueño
        # (bioelastic/dendritas/repaso.py)
        self.sueno = None
        self.sn = False
        if sueno is not None:
            from bioelastic.dendritas.repaso import Sueno, SuenoPorNecesidad
            if "theta_on" in sueno:
                # etapa 5, novena prueba (README 6.23): el sueño lo dispara el olvido detectado
                from bioelastic.dendritas.tope import bytes_corteza
                self.rest = None
                if sueno.get("restituye"):          # el sueño devuelve la actividad de las ocultas (candidata; restituir.py)
                    from bioelastic.dendritas.restituir import Restitucion
                    if sueno["restituye"] == "leidas":
                        raise ValueError("en los bancos no hay acción que lea: todas o ultima")
                    self.rest = Restitucion(sizes, sueno["restituye"], sueno.get("sonda_actividad", False))
                    sueno = {**{k: v for k, v in sueno.items() if k not in ("restituye", "sonda_actividad")}, "n_act": self.rest.n_act}
                self.sueno = SuenoPorNecesidad(sizes[0], seed, bytes_corteza=bytes_corteza(self), **sueno)
                self.sn = True
            else:
                self.sueno = Sueno(sizes[0], seed, **sueno)
        # velocidad propia por modo, local (README 6.14; modos.py): la traza de la plasticidad en la
        # base que estima el circuito lateral de cada capa
        self.vm = None
        if modos_eps is not None:
            from bioelastic.dendritas.modos import VelocidadPorModo
            capas = range(L if regla == "res" else 1, L + 1)
            self.vm = VelocidadPorModo(sizes, capas, modos_eps, seed, dtype=f32)

        # repaso despierto (README 6.25, H1): la red pide repasar cuando el error de anticipación de una
        # muestra supera kappa veces su media lenta (tau 1 000 muestras), con un período refractario de `largo`
        # muestras; el flujo de datos (correr) guarda las últimas `largo` muestras y se las re-presenta
        self.rd = None
        if repaso:
            self.rd = {"kappa": float(repaso.get("kappa", 3.0)), "largo": int(repaso.get("largo", 32)),
                       "tau": float(repaso.get("tau", 1000.0))}
            self._esc_err, self._z_err, self._refractario = 0.9, 0.0, 0
            self.repasadas = self.barridos = 0
        # consolidación en la sinapsis (bioelastic/dendritas/consolidacion.py) en todos los pesos plásticos;
        # cada muestra es un paso de tiempo
        self.cadenas = []
        if consolidacion:
            from bioelastic.dendritas.consolidacion import Cadena
            co = {k: v for k, v in consolidacion.items() if k != "donde"}
            self.cadenas = [(x, Cadena(x, **co)) for l in range(L if regla == "res" else 1, L + 1)
                            for x in (self.W[l], self.b[l])]

    def forward(self, X):
        E = [np.asarray(X, self.f32) if self.capa_rala is None else self.capa_rala(X)]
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
            if self.regla_salida == "logodds":
                D[L] = (T - E[L]).astype(E[L].dtype)
            else:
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
        ph = self.ph
        if ph is not None:
            from bioelastic.dendritas.proyeccion import error_de_anticipacion
            err = error_de_anticipacion(E[-1], y)
            rho = ph.novedad(ph.aumentar(E[0]))
            captura = False
            for e_i, r_i in zip(err, rho):
                captura |= ph.paso(self.sorpresa.paso(float(e_i)), float(r_i))
            if captura:
                ph.capturar()
        if self.sn:
            # sueño por necesidad (README 6.23): codifica, aprende y, cada n_sonda muestras, sondea el
            # olvido; el cambio sináptico relativo se lleva como medida descriptiva
            from bioelastic.dendritas.proyeccion import error_de_anticipacion
            self.sueno.vigilia(E[0], y)
            if self.rest is not None:
                self.sueno.hip.actividad(self.rest.actividad(E))
            self.sueno.hip.error_real(y, error_de_anticipacion(E[-1], y))
            cambio = self._plasticidad(E, T, despierto=True, medir=True)
            if self.sueno.vig.vigilia(n, cambio) and self.sueno.vig.sondear(self.sueno.hip, self._error_sonda):
                self.dormir_por_necesidad(n)
            return np.argmax(E[-1], 1)
        dormir = False
        if self.sueno is not None:
            from bioelastic.dendritas.proyeccion import error_de_anticipacion
            dormir = self.sueno.vigilia(E[0], y, error_de_anticipacion(E[-1], y))
        if self.rd is not None:
            from bioelastic.dendritas.proyeccion import error_de_anticipacion
            # cada muestra es una experiencia, como un paso del mundo: la sorpresa del lote es la de su
            # muestra más sorprendente, contra la media lenta del error antes del lote
            err = error_de_anticipacion(E[-1], y)
            self._z_err = float(err.max()) / max(self._esc_err, 1e-3)
            self._esc_err += (1.0 - (1.0 - 1.0 / self.rd["tau"]) ** n) * (float(err.mean()) - self._esc_err)
            self._refractario = max(0, self._refractario - n)
        self._plasticidad(E, T, despierto=True)
        if dormir:
            self.dormir(n)
        return np.argmax(E[-1], 1)

    def quiere_repasar(self) -> int:
        """Muestras recientes que pide repasar (0 si ninguna): el lote la sorprendió y no está en el
        período refractario (README 6.25)."""
        rd = self.rd
        if rd is None or self._refractario > 0 or self._z_err < rd["kappa"]:
            return 0
        self._refractario = rd["largo"]
        return rd["largo"]

    def repasar(self, X, y, lote):
        """Re-exposición a las muestras dadas (lo más reciente primero), en lotes, con la misma
        plasticidad y sin observar: el circuito lateral de la velocidad por modo no cambia."""
        self.barridos += 1
        for i in range(0, len(y), lote):
            Xb, yb = X[i:i + lote], y[i:i + lote]
            E = self.forward(Xb)
            T = np.zeros((len(yb), self.sizes[-1]), self.f32)
            T[np.arange(len(yb)), yb] = 1.0
            D = self.deltas(E, T)
            first = self.L if self.regla == "res" else 1
            for l in range(first, self.L + 1):
                if self.vm is not None:
                    Xa = self.vm.traza(l, self.vm.aumentar(E[l - 1]), observar=False)
                    U = (self.eta / len(yb)) * (D[l].T @ Xa)
                    self.W[l] += U[:, :-1]
                    if self.prof is not None:
                        self.prof.aprende(l, U[:, :-1], len(yb))
                    self.b[l] += U[:, -1]
                else:
                    _acumular(self.W[l], self.eta / len(yb), D[l], E[l - 1])
                    self.b[l] += self.eta * D[l].mean(0)
            self.repasadas += len(yb)

    def _error_sonda(self, X, y):
        """Error de anticipación de la corteza sobre muestras generadas, sin plasticidad."""
        from bioelastic.dendritas.proyeccion import error_de_anticipacion
        E = self.forward(np.asarray(X, self.f32))
        err = error_de_anticipacion(E[-1], y)
        if self.sn and self.rest is not None and self.rest.sonda:
            err = err + self.rest.distancia(E, self.sueno.hip.tocados)
        return err

    def _plasticidad(self, E, T, despierto=True, medir=False, episodios=None):
        """La regla de la capa (H3c, fa, dfa, bp) con la traza proyectada si hay proyección. Dormida,
        la red no observa: el circuito lateral no aprende ni cambia sus estadísticas (tampoco el de
        la velocidad por modo). Con medir, devuelve el cambio sináptico relativo sum_l |dW_l| / |W_l|."""
        n = len(T)
        for x, cad in self.cadenas:
            cad.paso(x, n)
        ph = self.ph
        D = self.deltas(E, T)
        if episodios is not None:
            D = self.rest.deltas(D, E, episodios)
        first = self.L if self.regla == "res" else 1
        cambio = 0.0
        if self.vm is not None:
            vm = self.vm
            for l in range(first, self.L + 1):
                U = (self.eta / n) * (D[l].T @ vm.traza(l, vm.aumentar(E[l - 1]), observar=despierto))
                if medir:
                    cambio += float(np.linalg.norm(U[:, :-1]) / (np.linalg.norm(self.W[l]) + 1e-12))
                self.W[l] += U[:, :-1]
                if self.prof is not None:
                    self.prof.aprende(l, U[:, :-1], n)
                self.b[l] += U[:, -1]
            return cambio
        for l in range(first, self.L + 1):
            if medir:
                cambio += float((self.eta / n) * np.linalg.norm(D[l].T @ E[l - 1]) /
                                (np.linalg.norm(self.W[l]) + 1e-12))
            if ph is None or not len(ph.circ[l].M):
                _acumular(self.W[l], self.eta / n, D[l], E[l - 1])
                self.b[l] += self.eta * D[l].mean(0)
                if ph is not None and despierto:
                    Xa = ph.aumentar(E[l - 1])
                    ph.circ[l].observar(Xa, Xa, None, aprende=not self.sorpresa.aprendiendo)
                continue
            c = ph.circ[l]
            Xa = ph.aumentar(E[l - 1])
            Xh, MX = c.proyectar(Xa)
            U = (self.eta / n) * (D[l].T @ Xh)
            self.W[l] += U[:, :-1]
            self.b[l] += U[:, -1]
            if despierto:
                c.observar(Xa, Xh, MX, aprende=not self.sorpresa.aprendiendo)
        return cambio

    def _repasar(self, Xg, yg):
        E = self.forward(Xg.astype(self.f32))
        from bioelastic.dendritas.proyeccion import error_de_anticipacion
        err, eps = error_de_anticipacion(E[-1], yg), None
        if self.sn and self.rest is not None:
            eps = self.sueno.hip.elegidos
            if self.rest.sonda:
                err = err + self.rest.distancia(E, eps)
        self.sueno.hip.repaso_error(err)
        T = np.zeros((len(yg), self.sizes[-1]), self.f32)
        T[np.arange(len(yg)), yg] = 1.0
        self._plasticidad(E, T, despierto=False, episodios=eps)

    def dormir_por_necesidad(self, lote):
        """Un sueño por necesidad (README 6.23): repasa en lotes, rechequea el olvido de la alarma
        cada `chequeo` repasos y despierta cuando baja a theta_off (histéresis) o al tope de repasos;
        en el tope, la vigilancia se habitúa a lo no reparado."""
        su = self.sueno
        vig = su.vig
        su.suenos += 1
        hechos = desde = 0
        reparado = False
        while hechos < vig.max_repasos:
            g = su.generar(min(lote, vig.max_repasos - hechos))
            if g is None:
                reparado = True
                break
            self._repasar(*g)
            hechos += len(g[1])
            desde += len(g[1])
            if desde >= vig.chequeo:
                desde = 0
                if vig.rechequear(self._error_sonda):
                    reparado = True
                    break
        if not reparado:
            vig.rechequear(self._error_sonda)
            vig.habituar()
        su.repasos += hechos

    def dormir(self, lote):
        """Un sueño: r P muestras generadas por el hipocampo, en lotes, con la clase de la asamblea
        como enseñanza del apical de salida y la misma plasticidad; sin entrada sensorial."""
        n = self.sueno.presion.dormir()
        for i in range(0, n, lote):
            g = self.sueno.hip.generar(min(lote, n - i))
            if g is None:
                return
            Xg, yg = g
            E = self.forward(Xg.astype(self.f32))
            if hasattr(self.sueno.hip, "repaso_error"):
                from bioelastic.dendritas.proyeccion import error_de_anticipacion
                self.sueno.hip.repaso_error(error_de_anticipacion(E[-1], yg))
            T = np.zeros((len(yg), self.sizes[-1]), self.f32)
            T[np.arange(len(yg)), yg] = 1.0
            self._plasticidad(E, T, despierto=False)

    def actividad(self, X):
        """Spikes esperados por inferencia (ocultas y salida), con el conteo del proyecto."""
        E = self.forward(X)
        if self.capa_rala is not None:      # las unidades activas de la capa rala, con tasa 1
            return SPK_POR_UNIDAD * float(sum(e.sum(1).mean() for e in E))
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


CLAVES_SN = ("k", "memoria", "por_asamblea", "n_dg", "k_dg", "n_sonda", "theta_on", "theta_off", "muestras", "max_ausentes", "n_ausente", "max_repasos",
             "chequeo", "margen_fiel", "acotado", "restituye", "sonda_actividad", "theta_ctx", "prioridad", "separacion", "indice")


def base(aprendiz: str) -> str:
    return aprendiz[:-4] if aprendiz.endswith("_iid") else aprendiz


def construir(aprendiz: str, sizes, hp: dict, seed: int, xi: float = 0.1):
    a = base(aprendiz)
    if a in ("h3c", "h3c_b1"):
        return RedTasas(sizes, "h3c", hp["eta"], seed)
    if a == "h3c_lo":            # prueba formal de la salida en log-odds (criterios_logodds.json)
        return RedTasas(sizes, "h3c", hp["eta"], seed, salida="logodds")
    if a == "h3c_lo_vm":         # velocidad por modo local con salida en log-odds (criterios_modos.json)
        return RedTasas(sizes, "h3c", hp["eta"], seed, salida="logodds", modos_eps=hp["eps"], retro=hp.get("retro"),
                        profundidad=hp.get("profundidad"))
    if a in ("h3c_lo_vm_se", "h3c_lo_vm_go"):      # el default con sueño por necesidad de episodios (criterios_etapa5_se.json), o con ese repaso repartido
        su = dict({k: hp[k] for k in CLAVES_SN if k in hp}, memoria="episodica")
        red, kw = RedTasas, {}
        if a == "h3c_lo_vm_go":
            from exp_repaso import ConRepaso
            red, kw = ConRepaso, {"goteo": True}
        return red(sizes, "h3c", hp["eta"], seed, salida="logodds", modos_eps=hp["eps"], sueno=su,
                   retro=hp.get("retro"), profundidad=hp.get("profundidad"), **kw)
    if a == "h3c_lo_vm_rd":      # el default con el repaso despierto (README 6.25, H1)
        return RedTasas(sizes, "h3c", hp["eta"], seed, salida="logodds", modos_eps=hp["eps"],
                        repaso={"kappa": hp["kappa"], "largo": int(hp["largo"])})
    if a == "h3c_lo_vm_co":      # el default con la consolidación en la sinapsis, en toda la red
        return RedTasas(sizes, "h3c", hp["eta"], seed, salida="logodds", modos_eps=hp["eps"],
                        consolidacion={k: hp[k] for k in ("variables", "tau")})
    if a == "h3c_lo_vm_sn":      # el default con sueño por necesidad (criterios_etapa5_sn.json)
        su = {k: hp[k] for k in CLAVES_SN if k in hp}
        return RedTasas(sizes, "h3c", hp["eta"], seed, salida="logodds", modos_eps=hp["eps"], sueno=su)
    if a == "h3c_lo_vm_ra":      # el default con la capa rala fija (criterios_rala.json)
        return RedTasas(sizes, "h3c", hp["eta"], seed, salida="logodds", modos_eps=hp["eps"],
                        rala=(int(hp["N"]), int(hp["k"])))
    if a in ("h3c_hlop", "h3c_hlopn"):
        return RedTasas(sizes, "h3c", hp["eta"], seed, hlop_tau=hp["tau"])
    if a == "h3c_lo_hlopn":      # etapa 5, séptima prueba (criterios_etapa5_lo_hlopn.json)
        return RedTasas(sizes, "h3c", hp["eta"], seed, hlop_tau=hp["tau"], salida="logodds")
    if a in ("h3c_sueno", "h3c_sueno_hlopn", "h3c_er", "h3c_lo_sueno"):
        su = {k: hp[k] for k in ("k", "umbral", "repasos_por_unidad", "prioridad") if k in hp}
        if a == "h3c_er":
            su = dict(su, memoria="ejemplos", por_clase=int(hp.get("por_clase", 50)))
            su.pop("k", None)
        return RedTasas(sizes, "h3c", hp["eta"], seed, hlop_tau=hp.get("tau") if a == "h3c_sueno_hlopn" else None,
                        salida="logodds" if a == "h3c_lo_sueno" else "h3c", sueno=su)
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


def correr(banco: str, aprendiz: str, hp: dict, semilla: int, fase: str = "med", datos=None,
           al_fin_de_tarea=None) -> dict:
    spec = BANCOS[banco]
    Xtr, ytr, Xte, yte = datos or mnist()
    todas = tareas(banco, semilla, ytr, yte)
    a0, a1 = spec["cal"] if fase == "cal" else spec["med"]
    ev = todas[a0:a1]
    sizes = [784, *spec["ocultas"], 10]
    net = construir(aprendiz, sizes, hp, 20_000 + semilla, xi=spec["xi_si"])
    if os.environ.get("BIOELASTIC_NUCLEO") == "1" and isinstance(net, RedTasas):        # la misma red, con lo pesado en Rust
        from bioelastic.dendritas.nucleo_externo import acelerar
        net = acelerar(net)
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
    # repaso despierto (README 6.25): el flujo guarda las últimas muestras y se las re-presenta a la red
    # cuando la red lo pide; el acierto en línea se mide antes de aprender de cada lote, como siempre
    rd = getattr(net, "rd", None)
    memX, memy = [], []
    oks, muestras, llegan, capturas = [], [], [], []
    ph = getattr(net, "ph", None)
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
            if rd is not None:
                memX.append(Xb)
                memy.append(ytr[j])
                while sum(len(v) for v in memy) - len(memy[0]) >= rd["largo"]:
                    memX.pop(0)
                    memy.pop(0)
                n_r = net.quiere_repasar()
                if n_r:
                    ym = np.concatenate([v[::-1] for v in memy[::-1]])[:n_r]
                    Xm = np.concatenate([v[::-1] for v in memX[::-1]])[:n_r]
                    net.repasar(Xm, ym, B)
            if lca is not None and visto % spec["lote"] == 0 and visto // spec["lote"] <= 10:
                lca[k, visto // spec["lote"]] = evaluar(net, Xte, yte, t)[0]
        net.fin_tarea()
        if ph is not None:
            capturas.append(ph.capturas)
        if al_fin_de_tarea is not None:          # diagnósticos (no cambia la corrida)
            al_fin_de_tarea(net, k, ev, Xte, yte)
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
            "capturas_acumuladas_por_tarea": capturas if ph is not None else None,
            "sorpresas_error": ph.sorpresas_error if ph is not None else None,
            "laterales": ph.lateral() if ph is not None else None,
            "spikes_laterales_por_muestra": ph.spikes_laterales_por_muestra() if ph is not None else None,
            "sueno": net.sueno.resumen() if getattr(net, "sueno", None) is not None else None,
            "repaso": ({"barridos": net.barridos, "repasadas": net.repasadas,
                        "repasadas_por_muestra": net.repasadas / max(1, sum(len(o) for o in oks))}
                       if rd is not None else None),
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


def _paso(clave, v, abajo):
    """Valor siguiente fuera de la grilla: tasas en pasos de ~3 (0.03 -> 0.01 -> 0.003; 1 -> 3),
    lam y c en décadas."""
    if clave in ("lam", "c"):
        return float(f"{v / 10 if abajo else v * 10:.3g}")
    return float(f"{v / 3 if abajo else v * 3:.1g}")


def _extensiones(banco):
    f = SALIDA / banco / "extensiones.json"
    return json.loads(f.read_text()) if f.exists() else {}


def configuraciones(banco, aprendiz):
    """La grilla preinscrita más los puntos agregados por la regla del borde (enmienda 1)."""
    out = combinaciones(GRILLAS[banco][aprendiz])
    for hp in _extensiones(banco).get(aprendiz, []):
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
        for clave, base_vals in GRILLAS[banco][aprendiz].items():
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
        ext = _extensiones(banco)
        ext.setdefault(aprendiz, []).append(nuevo)
        _guardar(banco, "extensiones", ext)
        _correr_cal(banco, aprendiz, nuevo)


def calibrar(banco, aprendices):
    for a in aprendices:
        for hp in combinaciones(GRILLAS[banco][a]):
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


# ============================================================================ salida en log-odds
# Prueba formal del error de salida en el dominio log-odds (README 3.9 y 6.12), criterios en
# results/externo/criterios_logodds.json: h3c_lo es h3c con la salida que aprende con d = t - e. La tasa
# se elige con la regla de la comparación 1 (grilla de h3c, semillas piloto, tareas de calibración,
# regla del borde) y se mide con las semillas 0 a 9 contra med_h3c de la comparación 1.
CRITERIOS_LO = SALIDA / "criterios_logodds.json"
HIPER_LO = SALIDA / "hiperparametros_logodds.json"


def _con_grilla_lo(banco):
    """La grilla de h3c_lo es la de h3c en la comparación 1."""
    GRILLAS[banco].setdefault("h3c_lo", dict(GRILLAS[banco]["h3c"]))


def calibrar_lo(banco):
    _con_grilla_lo(banco)
    calibrar(banco, ["h3c_lo"])
    return elegir(banco, "h3c_lo")


def fijar_lo():
    out = {}
    for banco in BANCOS:
        _con_grilla_lo(banco)
        e = elegir(banco, "h3c_lo")
        if e is not None:
            out[banco] = e
    HIPER_LO.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: v["hp"] for b, v in out.items()}, indent=1))
    return out


def medir_lo(banco, semillas=SEMILLAS_MEDICION):
    hp = json.loads(HIPER_LO.read_text())[banco]["hp"]
    for s in semillas:
        nom = f"med_h3c_lo_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, "h3c_lo", hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "cpu %.0f" % r["cpu_s"], flush=True)


def resumen_lo():
    """h3c_lo contra h3c (comparación 1), pareadas por semilla, y contra las cifras publicadas."""
    crit = json.loads(CRITERIOS.read_text())
    out = {}
    for banco in BANCOS:
        L = [_hecho(banco, f"med_h3c_lo_s{s}") for s in SEMILLAS_MEDICION]
        H = [_hecho(banco, f"med_h3c_s{s}") for s in SEMILLAS_MEDICION]
        if any(r is None for r in L + H):
            continue
        fila = {}
        for m in ("A", "F", "BWT", "en_linea", "muestras_media", "spikes_por_inferencia"):
            if L[0].get(m) is None:
                continue
            a = np.array([r[m] for r in L], float)
            b = np.array([r[m] for r in H], float)
            fila[m] = {"h3c_lo": float(a.mean()), "h3c": float(b.mean()), "diferencia": float((a - b).mean()),
                       "ic95": _ic(a - b), "lo_mejor_en": int((a > b).sum())}
        pub = {n: v["A"] / 100.0 for n, v in crit["bancos"][banco]["publicado"].items() if v.get("A") is not None}
        out[banco] = {"tasa": L[0]["hp"], "comparacion": fila, "publicado_A": pub}
    (SALIDA / "resumen_logodds.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def diagnostico_lo(banco, eta, semillas=SEMILLAS_MEDICION):
    """Diagnóstico posterior, no preinscrito (README 6.12): h3c_lo con otra tasa, para separar la regla
    de la salida de la tasa elegida. Se guarda como dx_h3c_lo_eta<eta>_s<semilla>."""
    for s in semillas:
        nom = f"dx_h3c_lo_eta{eta:g}_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, "h3c_lo", {"eta": eta}, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "cpu %.0f" % r["cpu_s"], flush=True)


# ============================================================================ velocidad por modo
# Prueba formal de la velocidad propia por modo, local, con salida en log-odds (README 6.14), criterios
# en results/externo/criterios_modos.json. Candidato h3c_lo_vm; control h3c_lo (el default vigente).
# Los dos se calibran igual, con la secuencia completa de tareas en las semillas piloto.
CRITERIOS_VM = SALIDA / "criterios_modos.json"
HIPER_VM = SALIDA / "hiperparametros_modos.json"
GRILLAS_VM = {"h3c_lo": {"eta": [0.01, 0.03, 0.1, 0.3]}, "h3c_lo_vm": {"eta": [0.03, 0.1, 0.3], "eps": [0.3]}}
MARGEN_VM = 0.02


def _hp_vm(aprendiz, eta):
    return {"eta": eta, "eps": GRILLAS_VM[aprendiz]["eps"][0]} if "eps" in GRILLAS_VM[aprendiz] else {"eta": eta}


def _cal_vm(banco, aprendiz, eta):
    hp = _hp_vm(aprendiz, eta)
    R = []
    for s in SEMILLAS_PILOTO:
        nom = f"calsc_{aprendiz}_{_hpstr(hp)}_s{s}"
        r = _hecho(banco, nom)
        if r is None:
            r = correr(banco, aprendiz, hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "cpu %.0f" % r["cpu_s"], flush=True)
        R.append(r)
    return {"eta": eta, "A": float(np.mean([r["A"] for r in R])), "en_linea": float(np.mean([r["en_linea"] for r in R]))}


def elegir_vm(filas):
    """Mayor acierto en línea medio entre las tasas cuyo A medio queda a menos de MARGEN_VM del mejor A."""
    mejor = max(f["A"] for f in filas)
    cand = [f for f in filas if f["A"] >= mejor - MARGEN_VM]
    return max(cand, key=lambda f: f["en_linea"])["eta"]


def calibrar_vm(banco, aprendiz, max_pasos=2):
    """Secuencia completa en las semillas piloto; regla de elegir_vm; regla del borde en la tasa."""
    base = sorted(GRILLAS_VM[aprendiz]["eta"])
    probados = list(base)
    while True:
        filas = [_cal_vm(banco, aprendiz, e) for e in sorted(probados)]
        el = elegir_vm(filas)
        nuevo = None
        if el == min(probados) and sum(v < base[0] for v in probados) < max_pasos:
            nuevo = _paso("eta", el, True)
        elif el == max(probados) and sum(v > base[-1] for v in probados) < max_pasos:
            nuevo = _paso("eta", el, False)
        if nuevo is None or nuevo in probados:
            return {"hp": _hp_vm(aprendiz, el), "filas": filas, "probados": sorted(probados)}
        probados.append(nuevo)


def fijar_vm():
    out = {b: {a: calibrar_vm(b, a) for a in GRILLAS_VM} for b in BANCOS}
    HIPER_VM.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: {a: v["hp"] for a, v in d.items()} for b, d in out.items()}, indent=1))
    return out


def _med_vm(banco, aprendiz, hp, s):
    nom = f"medsc_{aprendiz}_{_hpstr(hp)}_s{s}"
    r = _hecho(banco, nom)
    if r is None and aprendiz == "h3c_lo" and HIPER_LO.exists():
        # la misma corrida ya medida en la prueba de la salida en log-odds (mismo aprendiz, tasa y semilla)
        if json.loads(HIPER_LO.read_text())[banco]["hp"] == hp:
            r = _hecho(banco, f"med_h3c_lo_s{s}")
    if r is None:
        r = correr(banco, aprendiz, hp, s, "med")
        print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "cpu %.0f" % r["cpu_s"], flush=True)
    if _hecho(banco, nom) is None:
        _guardar(banco, nom, r)
    return r


def medir_vm(banco, aprendices=("h3c_lo", "h3c_lo_vm"), semillas=SEMILLAS_MEDICION):
    hip = json.loads(HIPER_VM.read_text())[banco]
    for s in semillas:
        for a in aprendices:
            _med_vm(banco, a, hip[a]["hp"], s)


def resumen_vm():
    crit = json.loads(CRITERIOS_VM.read_text())
    hip = json.loads(HIPER_VM.read_text())
    out = {}
    for banco in BANCOS:
        R = {a: [_hecho(banco, f"medsc_{a}_{_hpstr(hip[banco][a]['hp'])}_s{s}") for s in SEMILLAS_MEDICION]
             for a in ("h3c_lo", "h3c_lo_vm")}
        if any(r is None for v in R.values() for r in v):
            continue
        comp = {}
        for m in ("A", "F", "BWT", "en_linea", "muestras_media", "spikes_por_inferencia"):
            a = np.array([r[m] for r in R["h3c_lo_vm"]], float)
            b = np.array([r[m] for r in R["h3c_lo"]], float)
            comp[m] = {"h3c_lo_vm": float(a.mean()), "h3c_lo": float(b.mean()), "diferencia": float((a - b).mean()),
                       "ic95": _ic(a - b), "vm_mejor_en": int((a > b).sum())}
        fila = {"tasas": {a: hip[banco][a]["hp"] for a in R}, "comparacion": comp,
                "en_linea_gana": bool(comp["en_linea"]["ic95"][0] > 0),
                "A_no_inferior": bool(comp["A"]["ic95"][0] > -MARGEN_VM)}
        out[banco] = fila
    perm = [b for b in ("pmnist_agem", "pmnist_hlop") if b in out]
    out["veredicto"] = {"en_linea_gana_en_los_permutados": bool(len(perm) == 2 and all(out[b]["en_linea_gana"] for b in perm)),
                        "A_no_inferior_en_todos": bool(len(out) >= 3 and all(out[b]["A_no_inferior"] for b in BANCOS if b in out)),
                        "margen": MARGEN_VM, "criterios": crit.get("criterios")}
    out["veredicto"]["pasa_a_W4"] = bool(out["veredicto"]["en_linea_gana_en_los_permutados"]
                                          and out["veredicto"]["A_no_inferior_en_todos"])
    (SALIDA / "resumen_modos.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["veredicto"], indent=1, ensure_ascii=False))
    return out


# ============================================================================ capa rala fija (README 6.20)
# Medición en los bancos del default vigente (h3c_lo_vm) con la capa rala fija (h3c_lo_vm_ra), en
# results/externo/criterios_rala.json. N = 1024 unidades en los tres bancos; k = la fracción activa
# fijada en W4 (rala_k / 128) por 1024. La tasa se calibra como la del default (secuencia completa en
# las semillas piloto, regla de elegir_vm y la del borde) en una grilla centrada en la tasa del default.
# Control: h3c_lo_vm con sus tasas (hiperparametros_modos.json) y sus corridas de las semillas 0 a 9.
CRITERIOS_RA = SALIDA / "criterios_rala.json"
HIPER_RA = SALIDA / "hiperparametros_rala.json"
N_RA = 1024


def _hp_ra(eta):
    c = json.loads(CRITERIOS_RA.read_text())
    return {"eta": float(eta), "eps": 0.3, "N": N_RA, "k": int(c["k_bancos"])}


def _cal_ra(banco, eta):
    hp = _hp_ra(eta)
    R = []
    for s in SEMILLAS_PILOTO:
        nom = f"calsc_h3c_lo_vm_ra_{_hpstr(hp)}_s{s}"
        r = _hecho(banco, nom)
        if r is None:
            r = correr(banco, "h3c_lo_vm_ra", hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "cpu %.0f" % r["cpu_s"], flush=True)
        R.append(r)
    return {"eta": float(eta), "A": float(np.mean([r["A"] for r in R])),
            "en_linea": float(np.mean([r["en_linea"] for r in R]))}


def calibrar_ra(banco, max_pasos=2):
    """La tasa de h3c_lo_vm_ra: grilla preinscrita del banco, regla de elegir_vm y la del borde."""
    base = sorted(json.loads(CRITERIOS_RA.read_text())["grillas_eta"][banco])
    probados = list(base)
    while True:
        filas = [_cal_ra(banco, e) for e in sorted(probados)]
        el = elegir_vm(filas)
        nuevo = None
        if el == min(probados) and sum(v < base[0] for v in probados) < max_pasos:
            nuevo = _paso("eta", el, True)
        elif el == max(probados) and sum(v > base[-1] for v in probados) < max_pasos:
            nuevo = _paso("eta", el, False)
        if nuevo is None or nuevo in probados:
            return {"hp": _hp_ra(el), "filas": filas, "probados": sorted(probados)}
        probados.append(nuevo)


def fijar_ra(bancos=None):
    out = json.loads(HIPER_RA.read_text()) if HIPER_RA.exists() else {}
    for b in (bancos or list(BANCOS)):
        if b not in out:
            out[b] = calibrar_ra(b)
            HIPER_RA.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: v["hp"] for b, v in out.items()}, indent=1))
    return out


def medir_ra(banco, semillas=SEMILLAS_MEDICION):
    hp = json.loads(HIPER_RA.read_text())[banco]["hp"]
    for s in semillas:
        nom = f"medsc_h3c_lo_vm_ra_{_hpstr(hp)}_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, "h3c_lo_vm_ra", hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "cpu %.0f" % r["cpu_s"], flush=True)


def resumen_ra():
    """Medición, sin criterio: h3c_lo_vm_ra contra h3c_lo_vm en las semillas 0 a 9, t pareada."""
    hip = json.loads(HIPER_RA.read_text())
    hvm = json.loads(HIPER_VM.read_text())
    out = {}
    for banco in BANCOS:
        if banco not in hip:
            continue
        R = {"h3c_lo_vm_ra": [_hecho(banco, f"medsc_h3c_lo_vm_ra_{_hpstr(hip[banco]['hp'])}_s{s}") for s in SEMILLAS_MEDICION],
             "h3c_lo_vm": [_hecho(banco, f"medsc_h3c_lo_vm_{_hpstr(hvm[banco]['h3c_lo_vm']['hp'])}_s{s}")
                           for s in SEMILLAS_MEDICION]}
        if any(r is None for v in R.values() for r in v):
            continue
        comp = {}
        for m in ("A", "F", "BWT", "en_linea", "A_diag", "muestras_media", "spikes_por_inferencia", "cpu_s"):
            a = np.array([r[m] for r in R["h3c_lo_vm_ra"]], float)
            b = np.array([r[m] for r in R["h3c_lo_vm"]], float)
            comp[m] = {"h3c_lo_vm_ra": float(a.mean()), "h3c_lo_vm": float(b.mean()), "diferencia": float((a - b).mean()),
                       "ic95": _ic(a - b), "ra_mayor_en": int((a > b).sum())}
        out[banco] = {"hp": {"h3c_lo_vm_ra": hip[banco]["hp"], "h3c_lo_vm": hvm[banco]["h3c_lo_vm"]["hp"]},
                      "comparacion": comp}
    (SALIDA / "resumen_rala.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: {m: [round(v["diferencia"], 4), [round(x, 4) for x in v["ic95"]]]
                          for m, v in o["comparacion"].items()} for b, o in out.items()}, indent=1, ensure_ascii=False))
    return out


# ============================================================================ etapa 5, tercera prueba
# HLOP con el circuito lateral sujeto a la necesidad (h3c_hlopn), con el tau de la segunda prueba
CRITERIOS_E5C = SALIDA / "criterios_etapa5_3.json"


def medir_e5c(banco, semillas=SEMILLAS_MEDICION):
    hp = json.loads(HIPER_E5B.read_text())[banco]["hp"]
    for s in semillas:
        nom = f"med_h3c_hlopn_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, "h3c_hlopn", hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "capturas", r["capturas_acumuladas_por_tarea"][-1],
                  "cpu %.0f" % r["cpu_s"], flush=True)


# ============================================================================ etapa 5, segunda prueba
def _sem(txt):
    a, b = txt.split("-") if "-" in txt else (txt, txt)
    return tuple(range(int(a), int(b) + 1))


def _cal_e5b(banco, tau, s):
    hp = {"eta": GRILLAS_E5B[banco]["eta"], "tau": tau}
    nom = f"cal5b_h3c_hlop_{_hpstr(hp)}_s{s}"
    r = _hecho(banco, nom)
    if r is None:
        r = correr(banco, "h3c_hlop", hp, s, "med")
        _guardar(banco, nom, r)
        print(banco, nom, "A %.4f" % r["A"], "capturas", r["capturas_acumuladas_por_tarea"][-1],
              "laterales", {l: v["consolidadas"] for l, v in r["laterales"].items()}, "cpu %.0f" % r["cpu_s"],
              flush=True)
    return r


def elegir_e5b(banco, probados):
    """Mayor A medio en las semillas piloto con la secuencia completa; empate dentro de 0.005, el
    tau menor (menos neuronas laterales)."""
    filas = []
    for tau in probados:
        R = [_hecho(banco, f"cal5b_h3c_hlop_{_hpstr({'eta': GRILLAS_E5B[banco]['eta'], 'tau': tau})}_s{s}")
             for s in SEMILLAS_PILOTO]
        if any(r is None for r in R):
            return None
        filas.append((float(np.mean([r["A"] for r in R])), tau))
    mejor = max(f[0] for f in filas)
    tau = min(f[1] for f in filas if f[0] >= mejor - 0.005)
    return {"hp": {"eta": GRILLAS_E5B[banco]["eta"], "tau": tau}, "A_piloto": dict((str(t), a) for a, t in filas)}


def calibrar_e5b(banco):
    """La grilla preinscrita y la regla del borde: si el elegido es el extremo, se prueba el valor
    siguiente hacia afuera (0.80 y 0.70 abajo; 0.995 y 0.998 arriba), hasta 2 pasos."""
    probados = list(GRILLAS_E5B[banco]["tau"])
    for tau in probados:
        for s in SEMILLAS_PILOTO:
            _cal_e5b(banco, tau, s)
    for _ in range(2):
        e = elegir_e5b(banco, probados)
        t = e["hp"]["tau"]
        if t == min(probados):
            sig = [x for x in BORDE_E5B["abajo"] if x not in probados]
        elif t == max(probados):
            sig = [x for x in BORDE_E5B["arriba"] if x not in probados]
        else:
            break
        if not sig:
            break
        probados.append(sig[0])
        for s in SEMILLAS_PILOTO:
            _cal_e5b(banco, sig[0], s)
    return elegir_e5b(banco, probados), probados


def fijar_e5b():
    out = {}
    for banco in GRILLAS_E5B:
        e, probados = calibrar_e5b(banco)
        out[banco] = dict(e, probados=probados)
    HIPER_E5B.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1))
    return out


def medir_e5b(banco, semillas=SEMILLAS_MEDICION):
    hp = json.loads(HIPER_E5B.read_text())[banco]["hp"]
    for s in semillas:
        nom = f"med_h3c_hlop_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, "h3c_hlop", hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "capturas", r["capturas_acumuladas_por_tarea"][-1],
                  "cpu %.0f" % r["cpu_s"], flush=True)


def _pareada(A, B, clave, idx=None):
    v = lambda r: r[clave][idx] if idx is not None else r[clave]
    d = [v(x) - v(y) for x, y in zip(A, B)]
    return {"media": float(np.mean(d)), "ic95": _ic(d), "gana": int(sum(x > 0 for x in d)),
            "pierde": int(sum(x < 0 for x in d)), "por_semilla": [round(x, 4) for x in d]}


def resumen_e5b(apr="h3c_hlop", criterios=None, hiper=None, nombre="resumen_etapa5_2"):
    """Veredicto de la etapa 5, segunda prueba (o tercera, con apr h3c_hlopn), con las reglas de sus
    criterios."""
    crit = json.loads((criterios or CRITERIOS_E5B).read_text())
    hiper = hiper or HIPER_E5B
    c1 = json.loads(CRITERIOS.read_text())
    margen = crit["control_de_dano"]["margen_puntos"] / 100.0
    out = {}
    for banco in BANCOS:
        L = {a: [_hecho(banco, f"med_{a}_s{s}") for s in SEMILLAS_MEDICION]
             for a in (apr, "h3c", "ewc", "si", "van")}
        if any(r is None for r in L[apr]) or any(r is None for r in L["h3c"]):
            continue
        tab = {}
        for a, R in L.items():
            if any(r is None for r in R):
                continue
            fila = {}
            for m in ("A", "F", "BWT", "A_diag", "en_linea", "muestras_media", "spikes_por_inferencia",
                      "spikes_laterales_por_muestra"):
                if R[0].get(m) is None:
                    continue
                v = np.array([r[m] for r in R], float)
                fila[m] = {"media": float(v.mean()), "ic95": _ic(v)}
            v = np.array([r["en_linea_por_tarea"][0] for r in R], float)
            fila["en_linea_primera_tarea"] = {"media": float(v.mean()), "ic95": _ic(v)}
            fila["cpu_s_medio"] = float(np.mean([r["cpu_s"] for r in R]))
            tab[a] = fila
        hl, h = L[apr], L["h3c"]
        caps = [r["capturas_acumuladas_por_tarea"] for r in hl]
        principal = _pareada(hl, h, "A")
        control = _pareada(hl, h, "en_linea_por_tarea", 0)
        lat = {l: {"consolidadas_media": float(np.mean([r["laterales"][l]["consolidadas"] for r in hl])),
                   "nuevas": hl[0]["laterales"][l]["nuevas"], "entrada": hl[0]["laterales"][l]["entrada"]}
               for l in hl[0]["laterales"]}
        d = {"tabla": tab,
             "hp": json.loads(hiper.read_text())[banco]["hp"],
             "hlop_menos_h3c": {m: _pareada(hl, h, m) for m in ("A", "F", "A_diag", "en_linea")},
             "control_primera_tarea": control,
             "capturas": {"total_media": float(np.mean([c[-1] for c in caps])), "tareas": len(caps[0]),
                          "por_semilla": [c[-1] for c in caps], "en_la_primera_tarea": [c[0] for c in caps],
                          "sorpresas_error_media": float(np.mean([r["sorpresas_error"] for r in hl]))},
             "costo": {"neuronas_laterales": lat,
                       "spikes_laterales_por_muestra_aprendida": tab[apr]["spikes_laterales_por_muestra"]["media"],
                       "spikes_por_inferencia_red": tab[apr]["spikes_por_inferencia"]["media"],
                       "cpu_s_medio": tab[apr]["cpu_s_medio"], "cpu_s_medio_h3c": tab["h3c"]["cpu_s_medio"]},
             "distancia": {a: _pareada(hl, L[a], "A") for a in ("ewc", "si", "van")
                           if all(r is not None for r in L[a])},
             "publicado": {n: {"publicado_A": v["A"], "hlop_menos": 100 * tab[apr]["A"]["media"] - v["A"]}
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
                            "prueba_en_el_mundo": bool(gana and dano)}
    (SALIDA / f"{nombre}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for banco, d in out.items():
        if banco == "veredicto":
            print("\nveredicto:", d)
            continue
        print(f"\n== {banco}  hp {d['hp']}  capturas {d['capturas']['total_media']:.1f}  costo {d['costo']}")
        for a, f in d["tabla"].items():
            print(f"{a:9s} A {f['A']['media']:.4f} {[round(x, 4) for x in f['A']['ic95']]}  "
                  f"en línea 1.ª tarea {f['en_linea_primera_tarea']['media']:.4f}")
        x = d["hlop_menos_h3c"]["A"]
        print("  hlop - h3c A:", round(x["media"], 4), [round(v, 4) for v in x["ic95"]], x["gana"], "de 10")
        print("  control:", round(d["control_primera_tarea"]["media"], 4), [round(v, 4) for v in d["control_primera_tarea"]["ic95"]])
        print("  distancia:", {a: round(v["media"], 4) for a, v in d["distancia"].items()})
        print("  publicado:", {n: round(v["hlop_menos"], 2) for n, v in d["publicado"].items()})
    return out


# ============================================================================ etapa 5, sexta prueba
# sueño con repaso generativo gobernado por la presión de sueño (criterios_etapa5_sueno_1.json)
CRITERIOS_SUENO = SALIDA / "criterios_etapa5_sueno_1.json"
HIPER_SUENO = SALIDA / "hiperparametros_etapa5_sueno_1.json"
SEMILLAS_CAL_SUENO = tuple(range(110, 120))
GRILLA_SUENO = {"umbral": [3, 10, 30], "repasos_por_unidad": [4, 8, 16]}
FIJOS_SUENO = {"k": 12, "prioridad": True}


def _hp_sueno(banco, umbral, r):
    return dict(FIJOS_SUENO, eta=json.loads(HIPER.read_text())[banco]["h3c"]["hp"]["eta"], umbral=umbral,
                repasos_por_unidad=r)


def _nom_sueno(hp):
    return f"calsueno_h3c_sueno_U{hp['umbral']:g}_r{hp['repasos_por_unidad']:g}"


def calibrar_sueno(banco="smnist_mir"):
    """La grilla preinscrita en las semillas piloto 110 a 119, solo en el banco principal."""
    for U in GRILLA_SUENO["umbral"]:
        for r in GRILLA_SUENO["repasos_por_unidad"]:
            hp = _hp_sueno(banco, U, r)
            for s in SEMILLAS_CAL_SUENO:
                nom = f"{_nom_sueno(hp)}_s{s}"
                if _hecho(banco, nom) is None:
                    res = correr(banco, "h3c_sueno", hp, s, "med")
                    _guardar(banco, nom, res)
                    print(banco, nom, "A %.4f" % res["A"], "repasos/muestra %.2f" % res["sueno"]["repasos_por_muestra"],
                          "cpu %.1f" % res["cpu_s"], flush=True)


def elegir_sueno(banco="smnist_mir"):
    """Mayor A medio en las semillas piloto; empate dentro de 0.005, menos repasos por muestra."""
    filas = []
    for U in GRILLA_SUENO["umbral"]:
        for r in GRILLA_SUENO["repasos_por_unidad"]:
            hp = _hp_sueno(banco, U, r)
            R = [_hecho(banco, f"{_nom_sueno(hp)}_s{s}") for s in SEMILLAS_CAL_SUENO]
            if any(x is None for x in R):
                return None
            filas.append((float(np.mean([x["A"] for x in R])),
                          float(np.mean([x["sueno"]["repasos_por_muestra"] for x in R])), U, r))
    mejor = max(f[0] for f in filas)
    f = sorted([f for f in filas if f[0] >= mejor - 0.005], key=lambda f: f[1])[0]
    return {"umbral": f[2], "repasos_por_unidad": f[3], "A_piloto": f[0], "repasos_por_muestra_piloto": f[1],
            "grilla": {f"U{x[2]:g}_r{x[3]:g}": {"A": round(x[0], 4), "repasos_por_muestra": round(x[1], 2)}
                       for x in filas}}


def fijar_sueno():
    e = elegir_sueno()
    out = {"elegido": e, "fijos": FIJOS_SUENO, "semillas_piloto": list(SEMILLAS_CAL_SUENO),
           "bancos": {b: _hp_sueno(b, e["umbral"], e["repasos_por_unidad"]) for b in BANCOS},
           "tau_hlopn": {b: json.loads(HIPER_E5B.read_text())[b]["hp"]["tau"] for b in BANCOS}}
    HIPER_SUENO.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def hp_medicion_sueno(banco, aprendiz):
    h = json.loads(HIPER_SUENO.read_text())
    hp = dict(h["bancos"][banco])
    if aprendiz == "h3c_sueno_hlopn":
        hp["tau"] = h["tau_hlopn"][banco]
    if aprendiz == "h3c_er":
        hp = {k: v for k, v in hp.items() if k not in ("k", "prioridad")}
        hp["por_clase"] = 50
    # h3c_lo_sueno: la misma tasa que el sueño con la salida de H3c (la de h3c en cada banco), para
    # que la única diferencia sea la regla de la salida (criterios_etapa5_sueno_2.json). En smnist_mir
    # coincide con la de h3c_lo (0.1).
    return hp


def medir_sueno(banco, aprendiz="h3c_sueno", semillas=SEMILLAS_MEDICION):
    hp = hp_medicion_sueno(banco, aprendiz)
    for s in semillas:
        nom = f"med_{aprendiz}_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, aprendiz, hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "repasos/muestra %.2f" % r["sueno"]["repasos_por_muestra"],
                  "contextos", r["sueno"]["contextos_abiertos"], "cpu %.0f" % r["cpu_s"], flush=True)


def resumen_sueno():
    """Veredicto de la sexta prueba con las reglas de criterios_etapa5_sueno_1.json."""
    crit = json.loads(CRITERIOS_SUENO.read_text())
    c1 = json.loads(CRITERIOS.read_text())
    margen = crit["control_de_dano"]["margen_puntos"] / 100.0
    out = {}
    for banco in BANCOS:
        L = {a: [_hecho(banco, f"med_{a}_s{s}") for s in SEMILLAS_MEDICION]
             for a in ("h3c_sueno", "h3c", "h3c_sueno_hlopn", "h3c_hlopn", "h3c_er", "h3c_lo", "h3c_lo_sueno",
                       "ewc", "si", "van")}
        L = {a: R for a, R in L.items() if all(r is not None for r in R)}
        if "h3c_sueno" not in L or "h3c" not in L:
            continue
        tab = {}
        for a, R in L.items():
            fila = {}
            for m in ("A", "F", "BWT", "A_diag", "en_linea", "muestras_media", "spikes_por_inferencia"):
                if R[0].get(m) is None:
                    continue
                v = np.array([r[m] for r in R], float)
                fila[m] = {"media": float(v.mean()), "ic95": _ic(v), "min": float(v.min()), "max": float(v.max())}
            if R[0].get("sueno"):
                for m in ("repasos_por_muestra", "suenos", "asambleas", "contextos_abiertos", "floats_memoria"):
                    v = np.array([r["sueno"][m] for r in R], float)
                    fila[m] = {"media": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
            fila["acc_final_por_tarea"] = np.round(np.mean([r["acc"][-1] for r in R], 0), 4).tolist()
            fila["cpu_s_medio"] = float(np.mean([r["cpu_s"] for r in R]))
            tab[a] = fila
        d = {"tabla": tab, "hp": L["h3c_sueno"][0]["hp"],
             "sueno_menos_h3c": {m: _pareada(L["h3c_sueno"], L["h3c"], m) for m in ("A", "F", "A_diag", "en_linea")},
             "distancia": {a: _pareada(L["h3c_sueno"], L[a], "A") for a in L if a not in ("h3c_sueno",)},
             "publicado": {n: {"publicado_A": v["A"], "sueno_menos": 100 * tab["h3c_sueno"]["A"]["media"] - v["A"]}
                           for n, v in c1["bancos"][banco]["publicado"].items() if v.get("A") is not None}}
        parcial = [_hecho(banco, f"med_h3c_sueno_hlopn_s{x}") for x in (0, 1, 2)]
        if "h3c_sueno_hlopn" not in L and all(r is not None for r in parcial):
            # enmienda 1: la combinación en los permutados se mide con las semillas 0 a 2
            d["combinacion_semillas_0_2"] = {
                "A": [r["A"] for r in parcial], "A_media": float(np.mean([r["A"] for r in parcial])),
                "A_diag_media": float(np.mean([r["A_diag"] for r in parcial])),
                "BWT_media": float(np.mean([r["BWT"] for r in parcial])),
                "capturas": [r["capturas_acumuladas_por_tarea"][-1] for r in parcial],
                "repasos_por_muestra": float(np.mean([r["sueno"]["repasos_por_muestra"] for r in parcial])),
                "cpu_s_medio": float(np.mean([r["cpu_s"] for r in parcial])),
                "menos": {a: _pareada(parcial, L[a][:3], "A") for a in ("h3c", "h3c_sueno", "h3c_hlopn") if a in L}}
        if "h3c_sueno_hlopn" in L:
            d["combinacion_menos_h3c"] = _pareada(L["h3c_sueno_hlopn"], L["h3c"], "A")
            if "h3c_hlopn" in L:
                d["combinacion_menos_hlopn"] = _pareada(L["h3c_sueno_hlopn"], L["h3c_hlopn"], "A")
        if banco == crit["criterio_principal"]["banco"]:
            p = d["sueno_menos_h3c"]["A"]
            d["criterio_principal"] = bool(p["ic95"][0] > 0 and p["gana"] == len(SEMILLAS_MEDICION))
        if banco in crit["control_de_dano"]["bancos"]:
            p = d["sueno_menos_h3c"]["A"]
            d["control_cumple"] = bool(p["ic95"][0] > -margen)
        out[banco] = d
    b0 = crit["criterio_principal"]["banco"]
    if b0 in out and all(b in out for b in crit["control_de_dano"]["bancos"]):
        gana = out[b0]["criterio_principal"]
        dano = all(out[b]["control_cumple"] for b in crit["control_de_dano"]["bancos"])
        out["veredicto"] = {"criterio_principal": gana, "control_de_dano": dano,
                            "queda_como_candidata": bool(gana and dano)}
    (SALIDA / "resumen_etapa5_sueno_1.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for banco, d in out.items():
        if banco == "veredicto":
            print("\nveredicto:", d)
            continue
        print(f"\n== {banco}  hp {d['hp']}")
        for a, f in d["tabla"].items():
            extra = f"  repasos/muestra {f['repasos_por_muestra']['media']:.2f}" if "repasos_por_muestra" in f else ""
            print(f"{a:16s} A {f['A']['media']:.4f} {[round(x, 4) for x in f['A']['ic95']]}  diag "
                  f"{f['A_diag']['media']:.4f}  cpu {f['cpu_s_medio']:.0f}{extra}")
        x = d["sueno_menos_h3c"]["A"]
        print("  sueño - h3c A:", round(x["media"], 4), [round(v, 4) for v in x["ic95"]], x["gana"], "de 10")
        print("  publicado:", {n: round(v["sueno_menos"], 2) for n, v in d["publicado"].items()})
    return out


# ---------------------------------------------------------------------------- sueño con salida en log-odds
CRITERIOS_SUENO2 = SALIDA / "criterios_etapa5_sueno_2.json"


def resumen_sueno2():
    """El sueño con la salida en log-odds (h3c_lo_sueno) contra el sueño con la salida de H3c
    (h3c_sueno), pareados por semilla, con las reglas de criterios_etapa5_sueno_2.json."""
    crit = json.loads(CRITERIOS_SUENO2.read_text())
    out = {}
    for banco, sem in crit["semillas"].items():
        sem = list(range(sem[0], sem[1] + 1))
        L = {a: [_hecho(banco, f"med_{a}_s{x}") for x in sem] for a in ("h3c_lo_sueno", "h3c_sueno")}
        if any(r is None for R in L.values() for r in R):
            continue
        lo, su = L["h3c_lo_sueno"], L["h3c_sueno"]
        fila = {}
        for a, R in L.items():
            fila[a] = {m: float(np.mean([r[m] for r in R])) for m in ("A", "F", "BWT", "A_diag", "en_linea")}
            fila[a]["ultima_tarea"] = float(np.mean([r["acc"][-1][-1] for r in R]))
            fila[a]["acc_final_por_tarea"] = np.round(np.mean([r["acc"][-1] for r in R], 0), 4).tolist()
            fila[a]["repasos_por_muestra"] = float(np.mean([r["sueno"]["repasos_por_muestra"] for r in R]))
            fila[a]["cpu_s"] = float(np.mean([r["cpu_s"] for r in R]))
            fila[a]["A_ic95"] = _ic([r["A"] for r in R])
        d = {"semillas": [sem[0], sem[-1]], "tabla": fila,
             "lo_menos_h3c": {m: _pareada(lo, su, m) for m in ("A", "F", "A_diag", "en_linea")}}
        u = [x["acc"][-1][-1] - y["acc"][-1][-1] for x, y in zip(lo, su)]
        d["lo_menos_h3c"]["ultima_tarea"] = {"media": float(np.mean(u)), "ic95": _ic(u)}
        p = d["lo_menos_h3c"]["A"]
        if banco == crit["criterio_principal"]["banco"]:
            d["criterio_principal"] = bool(p["ic95"][0] > 0)
        if banco in crit["no_inferioridad"]["bancos"]:
            d["no_inferior"] = bool(p["ic95"][0] > -crit["no_inferioridad"]["margen_puntos"] / 100.0)
        out[banco] = d
    b0 = crit["criterio_principal"]["banco"]
    if b0 in out and all(b in out for b in crit["no_inferioridad"]["bancos"]):
        ok = out[b0]["criterio_principal"] and all(out[b]["no_inferior"] for b in crit["no_inferioridad"]["bancos"])
        out["veredicto"] = {"criterio_principal": out[b0]["criterio_principal"],
                            "no_inferior_en_los_permutados": all(out[b]["no_inferior"]
                                                                 for b in crit["no_inferioridad"]["bancos"]),
                            "version_candidata": "salida en log-odds" if ok else "salida de H3c"}
    (SALIDA / "resumen_etapa5_sueno_2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out.get("veredicto"), ensure_ascii=False))
    for b, d in out.items():
        if b != "veredicto":
            x = d["lo_menos_h3c"]["A"]
            print(b, {a: round(f["A"], 4) for a, f in d["tabla"].items()}, "dif", round(x["media"], 4),
                  [round(v, 4) for v in x["ic95"]])
    return out


# ============================================================================ etapa 5, séptima prueba
# Proyección con necesidad y salida en log-odds (h3c_lo_hlopn), criterios en
# results/externo/criterios_etapa5_lo_hlopn.json. Calibración de eta y tau con la secuencia completa
# de las semillas piloto, regla del borde de un paso; chequeo del disparador antes de medir.
CRITERIOS_LOHL = SALIDA / "criterios_etapa5_lo_hlopn.json"
HIPER_LOHL = SALIDA / "hiperparametros_etapa5_lo_hlopn.json"
GRILLA_LOHL = {"eta": [0.01, 0.03, 0.1], "tau": [0.70, 0.80, 0.90, 0.95]}
BORDE_LOHL = {"eta": [0.003, 0.3], "tau": [0.60, 0.98]}
CAMBIOS_LOHL = {"pmnist_agem": 16, "pmnist_hlop": 9}
SMNIST_LOHL = {"eta": 0.1, "tau": 0.70}     # control descriptivo, sin calibrar
H3C_LO_003 = {"pmnist_agem": "med_h3c_lo", "pmnist_hlop": "dx_h3c_lo_eta0.03", "smnist_mir": "med_h3c_lo"}


def _cal_lohl(banco, hp, s):
    nom = f"cal6_h3c_lo_hlopn_{_hpstr(hp)}_s{s}"
    r = _hecho(banco, nom)
    if r is None:
        r = correr(banco, "h3c_lo_hlopn", hp, s, "med")
        _guardar(banco, nom, r)
        print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "capturas",
              r["capturas_acumuladas_por_tarea"][-1], "cpu %.0f" % r["cpu_s"], flush=True)
    return r


def elegir_lohl(banco, probados):
    """Mayor A medio de las semillas piloto; empate dentro de 0.005, el menor tau; si sigue el
    empate, el mayor acierto en línea medio."""
    filas = []
    for hp in probados:
        R = [_hecho(banco, f"cal6_h3c_lo_hlopn_{_hpstr(hp)}_s{s}") for s in SEMILLAS_PILOTO]
        if any(r is None for r in R):
            return None
        filas.append({"hp": hp, "A": float(np.mean([r["A"] for r in R])),
                      "en_linea": float(np.mean([r["en_linea"] for r in R])),
                      "capturas": [r["capturas_acumuladas_por_tarea"][-1] for r in R]})
    mejor = max(f["A"] for f in filas)
    cand = [f for f in filas if f["A"] >= mejor - 0.005]
    tmin = min(f["hp"]["tau"] for f in cand)
    f = max((f for f in cand if f["hp"]["tau"] == tmin), key=lambda f: f["en_linea"])
    return {"hp": f["hp"], "A_piloto": f["A"], "en_linea_piloto": f["en_linea"],
            "grilla": {_hpstr(x["hp"]): {"A": round(x["A"], 4), "en_linea": round(x["en_linea"], 4),
                                         "capturas": x["capturas"]} for x in filas}}


def calibrar_lohl(banco):
    """La grilla preinscrita y la regla del borde de un paso por lado y por dimensión (primero eta,
    después tau, eligiendo de nuevo después de cada extensión)."""
    probados = [{"eta": e, "tau": t} for e in GRILLA_LOHL["eta"] for t in GRILLA_LOHL["tau"]]
    for hp in probados:
        for s in SEMILLAS_PILOTO:
            _cal_lohl(banco, hp, s)
    extendidos = []
    for clave in ("eta", "tau"):
        e = elegir_lohl(banco, probados)
        v = e["hp"][clave]
        g = GRILLA_LOHL[clave]
        nuevo = None
        if v == min(g):
            nuevo = dict(e["hp"], **{clave: BORDE_LOHL[clave][0]})
        elif v == max(g):
            nuevo = dict(e["hp"], **{clave: BORDE_LOHL[clave][1]})
        if nuevo is not None and nuevo not in probados:
            probados.append(nuevo)
            extendidos.append(nuevo)
            for s in SEMILLAS_PILOTO:
                _cal_lohl(banco, nuevo, s)
    return elegir_lohl(banco, probados), probados, extendidos


def disparador_lohl(banco, hp):
    """Chequeo preinscrito del disparador en las semillas piloto de la configuración elegida: falla
    si alguna corrida da 0 capturas o más del doble de los cambios reales de tarea."""
    R = [_hecho(banco, f"cal6_h3c_lo_hlopn_{_hpstr(hp)}_s{s}") for s in SEMILLAS_PILOTO]
    caps = [r["capturas_acumuladas_por_tarea"][-1] for r in R]
    n = CAMBIOS_LOHL[banco]
    falla = any(c == 0 or c > 2 * n for c in caps)
    return {"capturas_por_corrida": caps, "cambios": n, "sorpresas_error": [r["sorpresas_error"] for r in R],
            "en_la_primera_tarea": [r["capturas_acumuladas_por_tarea"][0] for r in R],
            "falla": bool(falla)}


def fijar_lohl():
    out = {}
    for banco in CAMBIOS_LOHL:
        e, probados, ext = calibrar_lohl(banco)
        out[banco] = dict(e, probados=probados, extendidos=ext, disparador=disparador_lohl(banco, e["hp"]))
    out["smnist_mir"] = {"hp": SMNIST_LOHL, "nota": "control descriptivo, sin calibrar"}
    HIPER_LOHL.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({b: {k: v[k] for k in ("hp", "disparador") if k in v} for b, v in out.items()}, indent=1))
    return out


def medir_lohl(banco, semillas=SEMILLAS_MEDICION):
    hp = json.loads(HIPER_LOHL.read_text())[banco]["hp"]
    for s in semillas:
        nom = f"med_h3c_lo_hlopn_s{s}"
        if _hecho(banco, nom) is None:
            r = correr(banco, "h3c_lo_hlopn", hp, s, "med")
            _guardar(banco, nom, r)
            print(banco, nom, "A %.4f" % r["A"], "en línea %.4f" % r["en_linea"], "capturas",
                  r["capturas_acumuladas_por_tarea"][-1], "cpu %.0f" % r["cpu_s"], flush=True)


def resumen_lohl():
    """Veredicto de la séptima prueba con las reglas de criterios_etapa5_lo_hlopn.json."""
    c1 = json.loads(CRITERIOS.read_text())
    hip = json.loads(HIPER_LOHL.read_text())
    out = {}
    for banco in BANCOS:
        L = {"h3c_lo_hlopn": [_hecho(banco, f"med_h3c_lo_hlopn_s{s}") for s in SEMILLAS_MEDICION],
             "h3c": [_hecho(banco, f"med_h3c_s{s}") for s in SEMILLAS_MEDICION],
             "h3c_hlopn": [_hecho(banco, f"med_h3c_hlopn_s{s}") for s in SEMILLAS_MEDICION],
             "h3c_lo": [_hecho(banco, f"{H3C_LO_003[banco]}_s{s}") for s in SEMILLAS_MEDICION]}
        for a in ("ewc", "si", "van"):
            L[a] = [_hecho(banco, f"med_{a}_s{s}") for s in SEMILLAS_MEDICION]
        L = {a: R for a, R in L.items() if all(r is not None for r in R)}
        if "h3c_lo_hlopn" not in L:
            continue
        tab = {}
        for a, R in L.items():
            fila = {}
            for m in ("A", "F", "BWT", "A_diag", "en_linea", "muestras_media", "spikes_por_inferencia",
                      "spikes_laterales_por_muestra"):
                if R[0].get(m) is None:
                    continue
                v = np.array([r[m] for r in R], float)
                fila[m] = {"media": float(v.mean()), "ic95": _ic(v)}
            v = np.array([r["en_linea_por_tarea"][0] for r in R], float)
            fila["en_linea_primera_tarea"] = {"media": float(v.mean()), "ic95": _ic(v)}
            fila["cpu_s_medio"] = float(np.mean([r["cpu_s"] for r in R]))
            if R[0].get("capturas_acumuladas_por_tarea") is not None:
                fila["capturas_media"] = float(np.mean([r["capturas_acumuladas_por_tarea"][-1] for r in R]))
            tab[a] = fila
        X_ = L["h3c_lo_hlopn"]
        comp = {}
        for a in L:
            if a == "h3c_lo_hlopn":
                continue
            comp[a] = {m: _pareada(X_, L[a], m) for m in ("A", "F", "A_diag", "en_linea", "muestras_media")
                       if X_[0].get(m) is not None and L[a][0].get(m) is not None}
            comp[a]["en_linea_primera_tarea"] = _pareada(X_, L[a], "en_linea_por_tarea", 0)
        lat = {l: {"consolidadas_media": float(np.mean([r["laterales"][l]["consolidadas"] for r in X_])),
                   "nuevas": X_[0]["laterales"][l]["nuevas"], "entrada": X_[0]["laterales"][l]["entrada"]}
               for l in X_[0]["laterales"]}
        caps = [r["capturas_acumuladas_por_tarea"] for r in X_]
        d = {"hp": hip[banco]["hp"], "tabla": tab, "comparaciones": comp,
             "capturas": {"media": float(np.mean([c[-1] for c in caps])), "por_semilla": [c[-1] for c in caps],
                          "cambios": len(caps[0]) - 1, "en_la_primera_tarea": [c[0] for c in caps],
                          "sorpresas_error_media": float(np.mean([r["sorpresas_error"] for r in X_]))},
             "laterales": lat,
             "publicado": {n: {"publicado_A": v["A"], "menos": 100 * tab["h3c_lo_hlopn"]["A"]["media"] - v["A"]}
                           for n, v in c1["bancos"][banco]["publicado"].items() if v.get("A") is not None}}
        if banco in CAMBIOS_LOHL and "h3c_hlopn" in comp and "h3c_lo" in comp:
            ch, cl = comp["h3c_hlopn"]["A"], comp["h3c_lo"]["A"]
            fl = comp["h3c_lo"]["F"]
            dn = comp["h3c_lo"]["en_linea_primera_tarea"]
            d["criterios"] = {"1_supera_a_h3c_hlopn": bool(ch["ic95"][0] > 0 and ch["gana"] >= 8),
                              "2_supera_a_h3c_lo": bool(cl["ic95"][0] > 0 and cl["gana"] == 10 and fl["ic95"][1] < 0),
                              "3_control_de_dano": bool(dn["ic95"][0] > -0.02)}
        out[banco] = d
    if all(b in out and "criterios" in out[b] for b in CAMBIOS_LOHL):
        out["veredicto"] = {k: all(out[b]["criterios"][k] for b in CAMBIOS_LOHL)
                            for k in out["pmnist_agem"]["criterios"]}
        out["veredicto"]["gana"] = all(out["veredicto"].values())
    (SALIDA / "resumen_etapa5_lo_hlopn.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for banco, d in out.items():
        if banco == "veredicto":
            print("\nveredicto:", d)
            continue
        print(f"\n== {banco} hp {d['hp']} capturas {d['capturas']['media']:.1f}")
        for a, f in d["tabla"].items():
            print(f"  {a:13s} A {f['A']['media']:.4f}  F {f.get('F', {}).get('media', float('nan')):.3f}  "
                  f"en línea {f['en_linea']['media']:.4f}" if 'en_linea' in f else f"  {a} A {f['A']['media']:.4f}")
        for a, c in d["comparaciones"].items():
            print("   menos", a, {m: (round(v["media"], 4), [round(x, 4) for x in v["ic95"]], v["gana"]) for m, v in c.items()})
        print("  criterios:", d.get("criterios"))
    return out


def diag_lohl(banco, aprendiz, hp, semilla=100, n_test=1000):
    """Diagnóstico de la séptima prueba (no elige nada; semillas piloto): al final de cada tarea,
    (1) la energía residual de la entrada de cada capa plástica, |x - M^T M x|^2 / |x|^2, sobre el
    test de cada tarea vista y de la siguiente (cuánto protege lo consolidado y cuánto espacio queda
    para aprender); (2) la fracción de ocultas saturadas o apagadas (media sobre el test de la tarea
    > 0.95 o < 0.01) por capa; (3) las neuronas consolidadas y las capturas."""
    filas = []

    def fin(net, k, ev, Xte, yte):
        ph = net.ph

        def entradas(t):
            idx = t["test"][:n_test]
            X = Xte[idx] if t["perm"] is None else Xte[idx][:, t["perm"]]
            return net.forward(X)
        fila = {"tarea": k, "capturas": ph.capturas if ph is not None else None,
                "consolidadas": {l: int(len(c.M)) for l, c in ph.circ.items()} if ph is not None else None,
                "residuo": {}, "saturadas": None}
        for j in list(range(k + 1)) + ([k + 1] if k + 1 < len(ev) else []):
            E = entradas(ev[j])
            if j == k:
                fila["saturadas"] = [float(np.mean((e.mean(0) > 0.95) | (e.mean(0) < 0.01))) for e in E[1:-1]]
            if ph is not None:
                r = {}
                for l, c in ph.circ.items():
                    Xa = ph.aumentar(E[l - 1]).astype(np.float64)
                    Xh = Xa if not len(c.M) else Xa - (Xa @ c.M.T.astype(np.float64)) @ c.M.astype(np.float64)
                    r[l] = float((Xh ** 2).sum() / (Xa ** 2).sum())
                fila["residuo"]["siguiente" if j == k + 1 else str(j)] = r
        filas.append(fila)
    r = correr(banco, aprendiz, hp, semilla, "med", al_fin_de_tarea=fin)
    r["diagnostico"] = filas
    _guardar(banco, f"dx7_{aprendiz}_{_hpstr(hp)}_s{semilla}", r)
    print(banco, aprendiz, hp, "A %.4f" % r["A"], "cpu %.0f" % r["cpu_s"], flush=True)
    return r


# ============================================================================ sueño por necesidad
# etapa 5, novena prueba (README 6.23; criterios_etapa5_sn.json): el default vigente (h3c_lo_vm, con la
# tasa de cada banco de hiperparametros_modos.json) con el sueño que dispara el olvido detectado
CRITERIOS_SN = SALIDA / "criterios_etapa5_sn.json"
HIPER_SN = SALIDA / "hiperparametros_etapa5_sn.json"
# prueba -> (criterios, hiperparámetros, aprendiz, prefijo de calibración, prefijo de medición, resumen).
# "se": etapa 5, décima prueba (README 6.26; criterios_etapa5_se.json), el sueño de episodios
PRUEBAS_SN = {"sn": (CRITERIOS_SN, HIPER_SN, "h3c_lo_vm_sn", "calsn", "medsn", "resumen_etapa5_sn.json"),
              "se": (SALIDA / "criterios_etapa5_se.json", SALIDA / "hiperparametros_etapa5_se.json",
                     "h3c_lo_vm_se", "calse", "medse", "resumen_etapa5_se.json")}


def _hp_sn(banco, theta_on=None, prueba="sn"):
    """Los hiperparámetros del aprendiz de la prueba en un banco: la tasa y eps del default y el sueño
    de los criterios; theta_on el de la calibración (o el dado)."""
    CR, HI = PRUEBAS_SN[prueba][:2]
    crit = json.loads(CR.read_text())
    hp = dict(json.loads(HIPER_VM.read_text())[banco]["h3c_lo_vm"]["hp"])
    hp.update(crit["sueno_fijo"])
    if theta_on is None:
        theta_on = json.loads(HI.read_text())["theta_on"]
    hp["theta_on"] = float(theta_on)
    return hp


def calibrar_sn(prueba="sn"):
    """theta_on en smnist_mir, semillas piloto de los criterios: mayor acierto final medio; empate
    dentro de la tolerancia, menos repasos por muestra (el tercer nivel del principio de prioridad)."""
    CR, HI, AP, PC = PRUEBAS_SN[prueba][:4]
    crit = json.loads(CR.read_text())
    K = crit["calibracion"]
    banco = K["banco"]
    filas = []
    base_hp = dict(json.loads(HIPER_VM.read_text())[banco]["h3c_lo_vm"]["hp"])
    Rd = []
    for s in K["semillas"]:
        nom = f"{PC}_h3c_lo_vm_s{s}"
        r = _hecho(banco, nom)
        if r is None:
            r = correr(banco, "h3c_lo_vm", base_hp, s, "med")
            _guardar(banco, nom, r)
        Rd.append(r)
    for th in K["grilla_theta_on"]:
        hp = _hp_sn(banco, th, prueba)
        R = []
        for s in K["semillas"]:
            nom = f"{PC}_{AP}_th{th:g}_s{s}"
            r = _hecho(banco, nom)
            if r is None:
                r = correr(banco, AP, hp, s, "med")
                _guardar(banco, nom, r)
                print(banco, nom, "A %.4f" % r["A"], "repasos/muestra %.2f" % r["sueno"]["repasos_por_muestra"],
                      flush=True)
            R.append(r)
        filas.append({"theta_on": th, "A": float(np.mean([r["A"] for r in R])),
                      "repasos_por_muestra": float(np.mean([r["sueno"]["repasos_por_muestra"] for r in R])),
                      "suenos": float(np.mean([r["sueno"]["suenos"] for r in R])),
                      "habituaciones": float(np.mean([r["sueno"]["habituaciones"] for r in R])),
                      "sonda_por_muestra": float(np.mean([r["sueno"]["sonda_por_muestra"] for r in R]))})
    mejor = max(f["A"] for f in filas)
    elegido = min((f for f in filas if f["A"] >= mejor - K["tolerancia_A"]), key=lambda f: f["repasos_por_muestra"])
    out = {"banco": banco, "semillas": K["semillas"], "A_default": float(np.mean([r["A"] for r in Rd])),
           "filas": filas, "theta_on": elegido["theta_on"], "sueno_fijo": crit["sueno_fijo"]}
    HI.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1))
    return out


def medir_sn(banco, semillas=None, prueba="sn"):
    """El default (h3c_lo_vm) y el candidato de la prueba en las semillas de medición del banco."""
    CR, HI, AP, PC, PM = PRUEBAS_SN[prueba][:5]
    crit = json.loads(CR.read_text())
    semillas = semillas or crit["semillas_medicion"][banco]
    hp_d = json.loads(HIPER_VM.read_text())[banco]["h3c_lo_vm"]["hp"]
    hp_c = _hp_sn(banco, prueba=prueba)
    for s in semillas:
        for a, hp in (("h3c_lo_vm", hp_d), (AP, hp_c)):
            nom = f"{PM}_{a}_s{s}"
            if _hecho(banco, nom) is None:
                r = correr(banco, a, hp, s, "med")
                _guardar(banco, nom, r)
                extra = (" repasos/muestra %.2f suenos %d" % (r["sueno"]["repasos_por_muestra"], r["sueno"]["suenos"])
                         if r.get("sueno") else "")
                print(banco, nom, "A %.4f" % r["A"], "cpu %.0f" % r["cpu_s"] + extra, flush=True)


def resumen_sn(prueba="sn"):
    """Veredicto de los bancos (criterios de la prueba), regla simétrica: en cada banco, el IC 95 %
    de A(candidato) - A(default), pareado por semilla, da «gana» si su límite inferior > 0, «pierde»
    si su límite superior < 0 y «empata» si contiene el 0. Victoria en los bancos: gana en al menos
    uno y no pierde en ninguno."""
    CR, HI, AP, PC, PM, RS = PRUEBAS_SN[prueba]
    crit = json.loads(CR.read_text())
    out = {"bancos": {}}
    for banco in BANCOS:
        sem = crit["semillas_medicion"][banco]
        L = {a: [_hecho(banco, f"{PM}_{a}_s{x}") for x in sem] for a in (AP, "h3c_lo_vm")}
        if any(r is None for v in L.values() for r in v):
            out["bancos"][banco] = {"faltan": {a: sum(r is None for r in v) for a, v in L.items()}}
            continue
        sn, de = L[AP], L["h3c_lo_vm"]
        dA = _pareada(sn, de, "A")
        lo_, hi_ = dA["ic95"]
        fila = {"semillas": [sem[0], sem[-1], len(sem)],
                "A": {a: {"media": float(np.mean([r["A"] for r in v])), "ic95": _ic([r["A"] for r in v])}
                      for a, v in L.items()},
                "A_sn_menos_default": dA,
                "resultado": "gana" if lo_ > 0 else ("pierde" if hi_ < 0 else "empata"),
                "F": {a: float(np.mean([r["F"] for r in v])) for a, v in L.items()},
                "F_sn_menos_default": _pareada(sn, de, "F"),
                "A_diag": {a: float(np.mean([r["A_diag"] for r in v])) for a, v in L.items()},
                "en_linea": {a: float(np.mean([r["en_linea"] for r in v])) for a, v in L.items()},
                "en_linea_sn_menos_default": _pareada(sn, de, "en_linea"),
                "acierto_final_por_tarea": {a: np.mean([r["acc"][-1] for r in v], 0).round(4).tolist()
                                            for a, v in L.items()},
                "cpu_s": {a: float(np.mean([r["cpu_s"] for r in v])) for a, v in L.items()},
                "spikes_por_inferencia": {a: float(np.mean([r["spikes_por_inferencia"] or np.nan for r in v]))
                                          for a, v in L.items()}}
        S = [r["sueno"] for r in sn]
        fila["sueno"] = {k: float(np.mean([x[k] for x in S])) for k in
                         ("suenos", "repasos", "repasos_por_muestra", "sondas", "sonda_por_muestra", "alarmas",
                          "habituaciones", "asambleas", "contextos_abiertos", "floats_memoria",
                          "cambio_sinaptico_por_muestra") + tuple(k for k in ("bytes_memoria", "episodios",
                                                                                "confirmados", "refutados")
                                                                    if S[0].get(k) is not None)}
        b = [x["brecha_fidelidad"] for x in S if x["brecha_fidelidad"] is not None]
        fila["sueno"]["brecha_fidelidad"] = float(np.mean(b)) if b else None
        fila["sueno"]["corridas_fieles"] = int(sum(bool(x["fiel"]) for x in S))
        pub = crit.get("publicado", {}).get(banco, {})
        fila["distancia_publicada"] = {n: round(100 * fila["A"][AP]["media"] - v, 2) for n, v in pub.items()}
        out["bancos"][banco] = fila
    R = [f.get("resultado") for f in out["bancos"].values()]
    out["victoria_en_bancos"] = bool(None not in R and "gana" in R and "pierde" not in R)
    (SALIDA / RS).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for b, f in out["bancos"].items():
        if "resultado" in f:
            print(b, f["resultado"], "A sn %.4f default %.4f" % (f["A"][AP]["media"], f["A"]["h3c_lo_vm"]["media"]),
                  "dif", round(f["A_sn_menos_default"]["media"], 4), f["A_sn_menos_default"]["ic95"],
                  "repasos/muestra %.2f" % f["sueno"]["repasos_por_muestra"])
        else:
            print(b, f)
    print("victoria en los bancos:", out["victoria_en_bancos"])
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
    elif cmd == "calibrar_e5b":
        print(calibrar_e5b(sys.argv[2]))
    elif cmd == "fijar_e5b":
        fijar_e5b()
    elif cmd == "medir_e5b":
        medir_e5b(sys.argv[2], _sem(sys.argv[3]) if len(sys.argv) > 3 else SEMILLAS_MEDICION)
    elif cmd == "resumen_e5b":
        resumen_e5b()
    elif cmd == "medir_e5c":
        medir_e5c(sys.argv[2], _sem(sys.argv[3]) if len(sys.argv) > 3 else SEMILLAS_MEDICION)
    elif cmd == "resumen_e5c":
        resumen_e5b("h3c_hlopn", CRITERIOS_E5C, HIPER_E5B, "resumen_etapa5_3")
    elif cmd == "calibrar_sueno":
        calibrar_sueno()
    elif cmd == "fijar_sueno":
        fijar_sueno()
    elif cmd == "medir_sueno":
        medir_sueno(sys.argv[2], sys.argv[3], _sem(sys.argv[4]) if len(sys.argv) > 4 else SEMILLAS_MEDICION)
    elif cmd == "resumen_sueno":
        resumen_sueno()
    elif cmd == "resumen_sueno2":
        resumen_sueno2()
    elif cmd in ("calibrar_sn", "calibrar_se"):
        calibrar_sn(cmd[-2:])
    elif cmd in ("medir_sn", "medir_se"):
        medir_sn(sys.argv[2], _sem(sys.argv[3]) if len(sys.argv) > 3 else None, cmd[-2:])
    elif cmd in ("resumen_sn", "resumen_se"):
        resumen_sn(cmd[-2:])
    elif cmd == "calibrar_lo":
        print(calibrar_lo(sys.argv[2]))
    elif cmd == "fijar_lo":
        fijar_lo()
    elif cmd == "medir_lo":
        medir_lo(sys.argv[2], _sem(sys.argv[3]) if len(sys.argv) > 3 else SEMILLAS_MEDICION)
    elif cmd == "resumen_lo":
        resumen_lo()
    elif cmd == "fijar_vm":
        fijar_vm()
    elif cmd == "medir_vm":
        medir_vm(sys.argv[2], semillas=_sem(sys.argv[3]) if len(sys.argv) > 3 else SEMILLAS_MEDICION)
    elif cmd == "resumen_vm":
        resumen_vm()
    elif cmd == "fijar_ra":
        fijar_ra(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    elif cmd == "medir_ra":
        medir_ra(sys.argv[2])
    elif cmd == "resumen_ra":
        resumen_ra()
    elif cmd == "diagnostico_lo":
        diagnostico_lo(sys.argv[2], float(sys.argv[3]))
    elif cmd == "calibrar_lohl":
        print(calibrar_lohl(sys.argv[2]))
    elif cmd == "fijar_lohl":
        fijar_lohl()
    elif cmd == "medir_lohl":
        medir_lohl(sys.argv[2], _sem(sys.argv[3]) if len(sys.argv) > 3 else SEMILLAS_MEDICION)
    elif cmd == "resumen_lohl":
        resumen_lohl()
    elif cmd == "diag_lohl":
        # diag_lohl <banco> <aprendiz> eta=<v>,tau=<v> [semilla]
        hp = {k: float(v) for k, v in (x.split("=") for x in sys.argv[4].split(","))}
        diag_lohl(sys.argv[2], sys.argv[3], hp, int(sys.argv[5]) if len(sys.argv) > 5 else 100)
    else:
        raise SystemExit(__doc__)
