"""Cerebro del agente con piramidales de dos compartimentos: anticipa lo que viene y consolida lo
aprendido sólo cuando hay necesidad.

Es un `AprendizTresFactores` (la misma interfaz que el aprendiz mínimo: percibir, aprender, actuar,
actividad) con dos agregados que el agente usa si existen: `predice` (su predicción del próximo
símbolo reemplaza a la tabla del modelo del mundo) y `resultado` (llega el símbolo anticipado y la
necesidad del momento).

Capas (núcleo Rust de bioelastic/dendritas, sin cambios): entrada de Poisson con la observación,
ocultas de dos compartimentos y una salida de 4 grupos que anticipa el próximo símbolo de la fuente
atendida. Cada paso del mundo tiene una o dos presentaciones de T ms:

  percibir   la observación de ahora, sin plasticidad: da la predicción del próximo símbolo (con la
             que el agente apuesta), los conteos de las ocultas (rasgos del actor y del crítico) y V.
  aprender   la observación del paso anterior otra vez, con el símbolo que efectivamente llegó en el
             apical de la salida: la ráfaga marca el error de predicción y llega a las ocultas por la
             retroalimentación directa. La elegibilidad es local (traza presináptica x (ráfaga - pb),
             la regla del núcleo); el cambio de W de esa presentación es la huella que se consolida.

Tercer factor de necesidad. N(t) = hambre en [0, 1] (déficit de energía normalizado, senales.py). El
evento neuromodulador que habilita la plasticidad ocurre con probabilidad N(t); sólo entonces corre
la presentación de aprender y su huella se consolida. En esperanza, la consolidación es N(t) x
(cambio de la regla local), y el gasto de aprender también es proporcional a N(t): sin déficit no
se gasta en aprender. Sin evento, W no cambia (se restituye el valor previo a la presentación si
alguna corrió) y tampoco la homeostasis ni la SST de las capas plásticas.

Modos (mismo tamaño, mismo costo por spike):
  necesidad   lo de arriba
  siempre     el evento ocurre en cada paso con objetivo: aprende porque sí
  azar        el evento ocurre con una probabilidad fija p_azar (la tasa media de `necesidad`),
              independiente del estado: la misma cantidad de aprendizaje, sin la compuerta
  congelado   sin plasticidad (ni presentación de aprender, ni lecturas)
  reservorio  ocultas fijas al azar (ni W ni homeostasis); la salida y las lecturas como en necesidad

Actor y crítico: lecturas lineales de [entrada, conteos de las ocultas], con la regla de tres
factores del aprendiz mínimo (elegibilidad x delta TD que entrega el agente), iguales en todos los
modos plásticos.

Gasto contado (el mundo lo cobra): spikes de las dos presentaciones y cada sinapsis cambiada. Por
separado, para medir: spikes de percibir, spikes de aprender, sinapsis de la red y de las lecturas.
"""
from __future__ import annotations

import numpy as np

from ..dendritas.net import DendriticNet, Params
from ..dendritas.rate import RateNet
from .aprendiz import AprendizTresFactores, _Plastica

MODOS = ("necesidad", "siempre", "azar", "congelado", "reservorio")


def params_cerebro(**kw) -> Params:
    """Parámetros de la red del cerebro: los de la red por defecto salvo lo que se pase."""
    return Params(**kw)


class CerebroDendritico(AprendizTresFactores):
    predice = True

    def __init__(self, n_entrada: int, n_acciones: int, genoma, rng: np.random.Generator,
                 modo: str = "necesidad", ocultas=(32, 32), por_clase: int = 4,
                 params: Params | None = None, resolucion: float = 1e-6, semilla: int = 0,
                 alfa_pred: float = 0.5, escala_rasgos: float = 0.5, p_azar: float = 0.0,
                 sentidos=None):
        if modo not in MODOS:
            raise ValueError(f"modo {modo!r}: uno de {MODOS}")
        self.n_entrada = n_entrada
        self.n_acciones = n_acciones
        self.g = genoma
        self.rng = rng
        self.azar_evento = np.random.default_rng(semilla + 7919)   # sorteo del evento neuromodulador
        self.modo = modo
        self.p_azar = float(p_azar)
        self.resolucion = resolucion
        self.alfa_pred = alfa_pred
        self.escala_rasgos = escala_rasgos
        self.p = params or params_cerebro()
        # la red recibe la corriente sensorial (sentidos: índices en la entrada; todo si es None)
        self.sentidos = np.arange(n_entrada) if sentidos is None else np.asarray(sentidos)
        self.net = DendriticNet([len(self.sentidos), *ocultas, 4 * por_clase], 4, self.p, seed=semilla,
                                reservoir=(modo == "reservorio"))
        L = self.net.L
        self.capas = [] if modo == "congelado" else ([L] if modo == "reservorio" else list(range(1, L + 1)))
        self.n_ocultas = int(sum(ocultas))
        nf = n_entrada + self.n_ocultas
        self.nf = nf
        self.W_a = _Plastica(np.zeros((n_acciones, nf)))
        self.w_c = _Plastica(np.zeros((1, nf)))
        self.phi = np.zeros(nf)
        self.pi = np.ones(n_acciones) / n_acciones
        self.valor = 0.0
        self.pred = np.full(4, 0.25)
        self._x_prev = None
        self._spk = 0
        self._syn = 0
        self.cuenta = dict(spk_percibir=0.0, spk_aprender=0.0, syn_red=0.0, syn_lectura=0.0,
                           eventos=0, necesidad=0.0, pasos=0, validos=0)

    # ------------------------------------------------------------------ aprender a anticipar
    def probabilidad_evento(self, necesidad: float) -> float:
        if self.modo == "siempre":
            return 1.0
        if self.modo == "azar":
            return self.p_azar
        return float(np.clip(necesidad, 0.0, 1.0))

    def resultado(self, simbolo: int, valido: bool, necesidad: float) -> None:
        """Llegó el símbolo que la presentación anterior debía anticipar (valido: la fuente es la
        misma). Si ocurre el evento neuromodulador, aprende y consolida."""
        self._spk = 0
        self._syn = 0
        c = self.cuenta
        c["pasos"] += 1
        c["necesidad"] += float(np.clip(necesidad, 0.0, 1.0))
        if not self.capas or not valido or self._x_prev is None:
            return
        c["validos"] += 1
        p = self.probabilidad_evento(necesidad)
        if p <= 0.0 or (p < 1.0 and self.azar_evento.random() >= p):
            return
        net = self.net
        antes = [net.W[l].copy() for l in self.capas]
        net.step(self._x_prev, int(simbolo), learn=True)
        s = int(round(net.spikes()))
        self._spk += s
        c["spk_aprender"] += s
        c["eventos"] += 1
        for l, w0 in zip(self.capas, antes):
            d = net.W[l] - w0
            m = np.abs(d) >= self.resolucion
            net.W[l][...] = np.where(m, net.W[l], w0)    # un cambio menor que la resolución no ocurre
            n = int(m.sum())
            self._syn += n
            c["syn_red"] += n

    def prediccion(self) -> np.ndarray:
        return self.pred

    # ------------------------------------------------------------------ interfaz
    def percibir(self, x: np.ndarray, ctx: np.ndarray) -> float:
        net = self.net
        xr = np.clip(np.asarray(x, np.float32)[self.sentidos], 0.0, 1.0)
        cnt = net.step(xr, -1, learn=False)
        s = int(round(net.spikes()))
        self._spk += s
        self.cuenta["spk_percibir"] += s
        self._x_prev = xr
        self.pred = (cnt + self.alfa_pred) / (cnt.sum() + 4 * self.alfa_pred)
        h = np.concatenate([net.unit_counts(l)[0] for l in range(1, net.L)])
        xn = x / (np.linalg.norm(x) + 1e-9)
        self.phi = np.concatenate([3.0 * xn, self.escala_rasgos * np.minimum(h, 2.0)])
        self.valor = float(self.w_c.w[0] @ self.phi)
        return self.valor

    def _aplicar(self, M: _Plastica, d: np.ndarray):
        if self.modo == "congelado":
            return
        m = np.abs(d) >= self.resolucion
        n = int(m.sum())
        if n:
            M.w += d * m
            self._syn += n
            self.cuenta["syn_lectura"] += n

    def aprender(self, delta: float, ganancia: float) -> None:
        g = self.g
        delta = float(np.clip(delta, -5.0, 5.0))
        if delta == 0.0:
            return
        k = ganancia * delta / (1.0 + float(self.phi @ self.phi))
        self._aplicar(self.w_c, g.eta_critico * k * self.w_c.eleg)
        self._aplicar(self.W_a, g.eta_actor * k * self.W_a.eleg)

    def actuar(self, sesgo: np.ndarray, temperatura: float) -> int:
        g = self.g
        logit = self.W_a.w @ self.phi + sesgo
        z = logit / max(temperatura, 1e-3)
        z = z - z.max()
        pi = np.exp(z)
        pi /= pi.sum()
        a = int(np.searchsorted(np.cumsum(pi), self.rng.random() * (1 - 1e-12)))
        self.pi = pi
        gl = g.gamma * g.lam
        oh = np.zeros(self.n_acciones)
        oh[a] = 1.0
        self.w_c.eleg *= gl
        self.w_c.eleg[0] += self.phi
        self.W_a.eleg *= gl
        self.W_a.eleg += np.outer(oh - pi, self.phi)
        return a

    def actividad(self) -> tuple[int, int]:
        return self._spk, self._syn


# ============================================================================ cerebro en tasas
class _RedH3c(RateNet):
    """Red en tasas con la regla de ráfagas en valor esperado, punto de trabajo simétrico (pb 0.5) y
    meseta lineal sin recorte en su régimen (H3c; README 6.3 y 6.4):
        salida:  p = clip(pb + amp h g (y - e)),  d = (p - pb) e / amp
        ocultas: p = clip(pb + amp h (Y d_arriba)), d = (p - pb) e / amp,   h = gain (1 - e)
    La misma inicialización que rate.RateNet."""

    def __init__(self, sizes, eta, seed, amp=0.125):
        super().__init__(sizes, mode="burst", eta=eta, seed=seed, pb=0.5, alpha=4.0)
        self.amp = amp

    def deltas(self, e, target, mode=None):
        L, amp, pb = self.L, self.amp, self.pb
        d = [None] * (L + 1)
        h = self.gain * (1 - e[L])
        p = np.clip(pb + amp * h * self.g * (target - e[L]), 0.0, 1.0)
        d[L] = (p - pb) * e[L] / amp
        for l in range(L - 1, 0, -1):
            h = self.gain * (1 - e[l])
            p = np.clip(pb + amp * h * (self.Y[l] @ d[l + 1]), 0.0, 1.0)
            d[l] = (p - pb) * e[l] / amp
        return d


class CerebroTasas(CerebroDendritico):
    """El mismo cerebro con la red en tasas (valor esperado de la ráfaga, H3c): misma compuerta de
    necesidad, mismas lecturas y mismos modos. La energía se cobra por los spikes esperados, con el
    conteo de net.spikes() en spikes: cada unidad oculta o de salida con tasa e en [0, 1] da 10 e
    eventos por presentación (0.5 eventos por ms en 20 ms) y 3 pb spikes extra por evento (la ráfaga
    graduada de K = 3 con fracción pb): 25 e spikes con pb 0.5, en percibir y en aprender."""

    SPK_POR_UNIDAD = 10.0

    def __init__(self, n_entrada: int, n_acciones: int, genoma, rng: np.random.Generator,
                 modo: str = "necesidad", ocultas=(32, 32), eta: float = 0.1, amp: float = 0.125,
                 resolucion: float = 1e-6, semilla: int = 0, escala_rasgos: float = 1.0,
                 p_azar: float = 0.0, sentidos=None, eps_pred: float = 0.05):
        if modo not in MODOS:
            raise ValueError(f"modo {modo!r}: uno de {MODOS}")
        self.n_entrada = n_entrada
        self.n_acciones = n_acciones
        self.g = genoma
        self.rng = rng
        self.azar_evento = np.random.default_rng(semilla + 7919)
        self.modo = modo
        self.p_azar = float(p_azar)
        self.resolucion = resolucion
        self.escala_rasgos = escala_rasgos
        self.eps_pred = eps_pred
        self.sentidos = np.arange(n_entrada) if sentidos is None else np.asarray(sentidos)
        self.red = _RedH3c([len(self.sentidos), *ocultas, 4], eta=eta, seed=semilla, amp=amp)
        self.k_spk = self.SPK_POR_UNIDAD * (1 + 3 * self.red.pb)
        L = self.red.L
        self.capas = [] if modo == "congelado" else ([L] if modo == "reservorio" else list(range(1, L + 1)))
        self.n_ocultas = int(sum(ocultas))
        nf = n_entrada + self.n_ocultas
        self.nf = nf
        self.W_a = _Plastica(np.zeros((n_acciones, nf)))
        self.w_c = _Plastica(np.zeros((1, nf)))
        self.phi = np.zeros(nf)
        self.pi = np.ones(n_acciones) / n_acciones
        self.valor = 0.0
        self.pred = np.full(4, 0.25)
        self._x_prev = None
        self._spk = 0
        self._syn = 0
        self.cuenta = dict(spk_percibir=0.0, spk_aprender=0.0, syn_red=0.0, syn_lectura=0.0,
                           eventos=0, necesidad=0.0, pasos=0, validos=0)
        self._T = np.eye(4, dtype=np.float32)

    def _spikes(self, e) -> int:
        return int(round(self.k_spk * float(sum(x.sum() for x in e[1:]))))

    def resultado(self, simbolo: int, valido: bool, necesidad: float) -> None:
        self._spk = 0
        self._syn = 0
        c = self.cuenta
        c["pasos"] += 1
        c["necesidad"] += float(np.clip(necesidad, 0.0, 1.0))
        if not self.capas or not valido or self._x_prev is None:
            return
        c["validos"] += 1
        p = self.probabilidad_evento(necesidad)
        if p <= 0.0 or (p < 1.0 and self.azar_evento.random() >= p):
            return
        red = self.red
        e = red.forward(self._x_prev)
        s = self._spikes(e)
        self._spk += s
        c["spk_aprender"] += s
        c["eventos"] += 1
        d = red.deltas(e, self._T[int(simbolo)])
        for l in self.capas:
            dW = (red.eta * np.outer(d[l], e[l - 1])).astype(red.W[l].dtype)
            m = np.abs(dW) >= self.resolucion
            n = int(m.sum())
            red.W[l] += dW * m
            red.b[l] += (red.eta * d[l]).astype(red.b[l].dtype)
            self._syn += n
            c["syn_red"] += n

    def percibir(self, x: np.ndarray, ctx: np.ndarray) -> float:
        xr = np.clip(np.asarray(x, np.float32)[self.sentidos], 0.0, 1.0)
        e = self.red.forward(xr)
        s = self._spikes(e)
        self._spk += s
        self.cuenta["spk_percibir"] += s
        self._x_prev = xr
        y = e[-1].astype(np.float64)
        self.pred = (y + self.eps_pred) / (y.sum() + 4 * self.eps_pred)
        h = np.concatenate([e[l] for l in range(1, self.red.L)]).astype(np.float64)
        xn = x / (np.linalg.norm(x) + 1e-9)
        self.phi = np.concatenate([3.0 * xn, self.escala_rasgos * h])
        self.valor = float(self.w_c.w[0] @ self.phi)
        return self.valor
