"""Aprendiz mínimo: neuronas LIF con trazas y una regla local de tres factores.

    peso = tardío + temprano
    Δtemprano = η · ganancia · tercer_factor · elegibilidad        (sólo si |Δ| >= resolución)
    elegibilidad = traza local pre x post (la sinapsis no sabe nada más)

Capa oculta: LIF estocástica con umbral adaptativo (plasticidad intrínseca hacia una tasa objetivo)
y un sesgo fijo de contexto que asigna ensambles distintos a A y B (remapeo). Elegibilidad
(spike - probabilidad) x traza presináptica; más un término hebbiano de Oja.
Salidas: un actor (6 neuronas de acción, elegibilidad (elegida - probabilidad) x presináptica) y un
crítico (elegibilidad = presináptica), ambos leyendo [entrada, traza oculta].

Marcado y captura (Redondo y Morris 2011): todo cambio (de tres factores o hebbiano) va al peso
temprano, que decae, y deja en la sinapsis una marca con su huella firmada (la marca decae); la
captura convierte en tardía esa huella, no lo que el peso temprano haga después. Capa oculta escasa
(k-WTA, inhibición tipo PV) con ensambles separados por el contexto. Las proteínas de plasticidad (PRP) se sintetizan sólo
cuando la relevancia supera un umbral, en las neuronas activas en ese momento (por eso la captura
depende del ensamble, y del contexto). Una sinapsis marcada en una neurona con PRP convierte su
cambio temprano en tardío, aunque la marca se haya puesto antes del evento relevante.

El gasto se cuenta aquí: spikes emitidos y sinapsis efectivamente modificadas. El mundo lo cobra.

Interfaz (la usa el agente; la neurona de dos compartimentos de la rama agent/dendritas puede
implementar la misma):
    percibir(x, ctx) -> V            calcula la actividad y el valor del estado
    aprender(delta, ganancia)        aplica el tercer factor a las elegibilidades acumuladas
    actuar(sesgo, temperatura) -> a  elige y actualiza las elegibilidades
    consolidar(exceso_relevancia)    síntesis de PRP, captura y decaimiento
    actividad() -> (spikes, sinapsis)
"""
from __future__ import annotations

import numpy as np


class AprendizTresFactores:
    """Contrato mínimo. Cualquier implementación debe contar su propio gasto."""

    n_entrada: int
    n_acciones: int

    def percibir(self, x: np.ndarray, ctx: np.ndarray) -> float: ...

    def aprender(self, delta: float, ganancia: float) -> None: ...

    def actuar(self, sesgo: np.ndarray, temperatura: float) -> int: ...

    def consolidar(self, exceso: float) -> None: ...

    def actividad(self) -> tuple[int, int]: ...


class _Plastica:
    """Matriz de pesos con parte temprana, tardía, marca y elegibilidad. `w` = tardío + temprano
    se mantiene al día en cada cambio."""

    __slots__ = ("tardio", "temprano", "marca", "eleg", "w", "marca_h", "capt_3f", "capt_h")

    def __init__(self, w0: np.ndarray):
        self.tardio = w0.copy()
        self.temprano = np.zeros_like(w0)
        self.marca = np.zeros_like(w0)       # marca de cambios de tres factores
        self.marca_h = np.zeros_like(w0)     # marca de cambios hebbianos (Oja)
        self.eleg = np.zeros_like(w0)
        self.w = w0.copy()
        self.capt_3f = np.zeros_like(w0)     # contabilidad: lo capturado según el origen de la marca
        self.capt_h = np.zeros_like(w0)


class AprendizLIF(AprendizTresFactores):
    def __init__(self, n_entrada: int, n_acciones: int, genoma, rng: np.random.Generator,
                 n_oculta: int = 64, tasa_objetivo: float = 0.1, resolucion: float = 1e-6,
                 congelado: bool = False):
        self.n_entrada = n_entrada
        self.n_acciones = n_acciones
        self.n_oculta = n_oculta
        self.g = genoma
        self.rng = rng
        self.resolucion = resolucion
        self.congelado = congelado
        nf = n_entrada + n_oculta
        self.nf = nf
        w0 = rng.normal(0, 1.0, (n_oculta, n_entrada))
        self.W_in = _Plastica(w0 / np.linalg.norm(w0, axis=1, keepdims=True))
        self.ganancia_in = 4.0
        # el contexto entra como sesgo fuerte que separa ensambles: cada neurona prefiere A o B
        pref = rng.permutation(np.arange(n_oculta) % 2)
        self.G_ctx = np.where(np.eye(2)[pref] > 0, 1.5, -1.5)
        self.k = max(1, int(round(tasa_objetivo * n_oculta)))
        self.W_a = _Plastica(np.zeros((n_acciones, nf)))
        self.w_c = _Plastica(np.zeros((1, nf)))
        self.V = np.zeros(n_oculta)
        self.theta = np.full(n_oculta, 1.0)
        self.tasa_obj = tasa_objetivo
        self.h = np.zeros(n_oculta)        # traza de spikes ocultos
        self.xbar = np.zeros(n_entrada)    # traza presináptica
        self.s = np.zeros(n_oculta)
        self.p = np.zeros(n_oculta)
        self.phi = np.zeros(nf)
        self.prp = np.zeros(nf)            # PRP por unidad (entrada u oculta)
        self.e_post = np.zeros(n_oculta)
        self.e_pre = np.zeros(n_entrada)
        self.pi = np.ones(n_acciones) / n_acciones
        self.valor = 0.0
        self._spk = 0
        self._syn = 0
        self._paso = 0
        self.cada = 10                     # la consolidación (lenta) se integra cada 10 pasos
        self.leak = 0.6
        self.ruido = 0.25

    # ------------------------------------------------------------------ dinámica
    def percibir(self, x: np.ndarray, ctx: np.ndarray) -> float:
        xn = x / (np.linalg.norm(x) + 1e-9)               # normalización divisiva de la entrada
        self.xbar = 0.5 * self.xbar + xn
        self.xn = xn
        I = self.ganancia_in * (self.W_in.w @ xn) + self.G_ctx @ ctx
        self.V = self.leak * self.V + I
        z = np.clip((self.V - self.theta) / self.ruido, -30, 30)
        self.p = 1.0 / (1.0 + np.exp(-z))
        self.s = (self.rng.random(self.n_oculta) < self.p).astype(np.float64)
        # inhibición tipo PV (k-WTA): a lo sumo k neuronas disparan por paso, las de mayor potencial
        if self.s.sum() > self.k:
            cand = np.nonzero(self.s)[0]
            gan = cand[np.argsort(self.V[cand])[-self.k:]]
            self.s[:] = 0.0
            self.s[gan] = 1.0
        self.V -= self.s * self.theta
        self.theta += 0.02 * (self.s - self.tasa_obj)
        np.clip(self.theta, 0.05, 20.0, out=self.theta)
        self.h = 0.5 * self.h + self.s
        self.phi = np.concatenate([3.0 * xn, 0.5 * self.h])
        self.valor = float(self.w_c.w[0] @ self.phi)
        self._spk = int(self.s.sum()) + 1
        self._syn = 0
        return self.valor

    def sondear(self, x: np.ndarray, ctx: np.ndarray) -> float:
        """Valor de una entrada sin tocar el estado (oculta determinista: probabilidad de disparo
        de una neurona en reposo)."""
        xn = x / (np.linalg.norm(x) + 1e-9)
        I = self.ganancia_in * (self.W_in.w @ xn) + self.G_ctx @ ctx
        z = np.clip((I / (1 - self.leak) - self.theta) / self.ruido, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        phi = np.concatenate([3.0 * xn, 0.5 * 2 * p])
        return float(self.w_c.w[0] @ phi)

    def _aplicar(self, M: _Plastica, d: np.ndarray):
        """Cambio sináptico: va al peso temprano y deja una marca con la huella firmada
        de ese cambio (lo que se capturará es la huella del momento, no lo que el peso temprano
        haga después)."""
        if self.congelado:
            return
        m = np.abs(d) >= self.resolucion
        n = int(m.sum())
        if n:
            d = d * m
            M.temprano += d
            M.w += d
            M.marca += d
            self._syn += n

    def aprender(self, delta: float, ganancia: float) -> None:
        g = self.g
        delta = float(np.clip(delta, -5.0, 5.0))
        if delta == 0.0:
            return
        # paso normalizado por la actividad presináptica (sin esto, con trazas largas, el crítico
        # diverge: el paso efectivo ~ eta * |phi|^2 / (1 - gamma*lambda) supera 1)
        k = ganancia * delta / (1.0 + float(self.phi @ self.phi))
        self._aplicar(self.w_c, g.eta_critico * k * self.w_c.eleg)
        self._aplicar(self.W_a, g.eta_actor * k * self.W_a.eleg)
        k_in = g.eta_oculta * ganancia * delta
        # sólo si el cambio mayor supera la resolución sináptica (si no, no hay cambio ni gasto)
        if abs(k_in) * np.abs(self.e_post).max() * np.abs(self.e_pre).max() >= self.resolucion:
            self._aplicar(self.W_in, k_in * np.outer(self.e_post, self.e_pre))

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
        # elegibilidad de la capa oculta factorizada (traza post x traza pre, como en e-prop)
        self.e_post = gl * self.e_post + (self.s - self.p)
        self.e_pre = gl * self.e_pre + self.xbar
        # Oja (y = proyección): las neuronas que dispararon giran hacia su entrada, norma ~1
        if g.hebb > 0 and not self.congelado:
            act = np.nonzero(self.s)[0]
            if len(act):
                M = self.W_in
                wa = M.w[act]
                y = wa @ self.xn
                ltp = g.hebb * 10.0 * np.broadcast_to(self.xn, wa.shape)     # término hebbiano: LTP
                norma = -g.hebb * 10.0 * y[:, None] * wa                     # normalización de Oja
                d = ltp + norma
                m = np.abs(d) >= self.resolucion
                d *= m
                M.temprano[act] += d
                M.w[act] += d
                # sólo la LTP marca; la normalización mantiene la norma, no es una huella (sin esto
                # la proteína ambiental capturaba el olvido: retención negativa, semillas 1, 3 y 10)
                M.marca_h[act] += ltp * m
                self._syn += int(m.sum())
        return a

    def consolidar(self, exceso: float) -> None:
        g = self.g
        self.prp *= np.exp(-1.0 / g.tau_prp)
        if exceso > 0:
            act = np.clip(self.phi, 0.0, 1.0)
            self.prp = np.minimum(self.prp + exceso * act, 1.0)
        self._paso += 1
        if self._paso % self.cada:
            return
        k = self.cada
        de = np.exp(-k / g.tau_temprano)
        dm = np.exp(-k / g.tau_marca)
        kap = min(1.0, g.captura * k)
        q_out = self.prp[None, :]                       # lectura: PRP del ensamble presináptico
        q_in = self.prp[self.n_entrada:, None]          # oculta: PRP de la neurona postsináptica
        for M, q in ((self.w_c, q_out), (self.W_a, q_out), (self.W_in, q_in)):
            if kap > 0:
                t3 = kap * q * M.marca                     # se captura la huella marcada
                th = kap * q * M.marca_h
                M.tardio += t3 + th
                M.temprano -= t3 + th
                M.marca -= t3
                M.marca_h -= th
                M.capt_3f += t3
                M.capt_h += th
            M.marca_h *= dm
            M.w -= M.temprano * (1.0 - de)
            M.temprano *= de
            M.marca *= dm

    def actividad(self) -> tuple[int, int]:
        return self._spk, self._syn
