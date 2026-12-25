"""Proyección ortogonal hebbiana con captura por sorpresa, sujeta a la necesidad (etapa 5, tercera
prueba; README 3.8, 6.8 y 6.9).

Versión de HLOP (Xiao et al. 2024) para la red en tasas, sin aviso de cambio de tarea. Cada capa
plástica l tiene un circuito lateral sobre su entrada x = [e_{l-1}, 1] (el 1 es la entrada del sesgo):

  M   neuronas laterales consolidadas (m x n, filas ortonormales): el subespacio de lo aprendido.
  H   neuronas laterales nuevas (k x n): aprenden, con la regla hebbiana generalizada de Sanger
      (Hebbiana con inhibición lateral ordenada), las componentes principales del residuo
      r = x - M^T M x, la parte de la entrada que lo consolidado no explica:
          y = H r,   dH = (alpha / P) (y r^T - LT(y y^T) H)   (media sobre 64 muestras)
      con P la media móvil de |r|^2 (ganancia normalizada por la potencia de la entrada).

La traza presináptica que usa la plasticidad de la capa es la entrada menos su proyección en lo
consolidado, x_hat = x - M^T M x; el cambio es dW = eta d x_hat^T (la columna del 1 es el sesgo). Así
el cambio no altera la respuesta de la capa a entradas del subespacio consolidado. El circuito lateral
no interviene en la propagación hacia adelante.

Captura: la sorpresa, la transición de «consolidado» a «aprender» del detector de g3 (Sorpresa), agrega
a M las primeras neuronas nuevas hasta que lo consolidado explique la fracción tau de la energía de la
entrada reciente (regla de umbral de energía de GPM): se agregan en orden mientras
E_M + sum(lambda_i) < tau E_x, incluida la que cruza; lambda_i es la media móvil de y_i^2, E_x la de |x|^2
y E_M la de |M x|^2. Las filas agregadas se ortonormalizan (QR) y H se reinicia.

Necesidad (tercera prueba): las neuronas nuevas aprenden, actualizan sus estadísticas y disparan solo
en el modo «consolidado» de g3, cuando hay algo estable que proteger; en el modo «aprender» solo
actúan las consolidadas, que proyectan la traza.
"""
from __future__ import annotations

import numpy as np

SPK_POR_UNIDAD = 25.0       # el conteo de 4.1: spikes esperados por unidad con tasa 1
# cota del paso de la regla de Sanger (README 6.25, divergencia del circuito lateral). Sobre un modo de
# potencia q, la norma h de una fila sigue h <- h (1 + a (1 - h^2)), con a = paso q. Ese mapa queda
# encerrado en |h| <= sqrt((a + 2) / a) solo si a <= 2; con a mayor, un h apenas mayor que 1 se va a
# infinito. A_MAX 1.5 deja encerrada toda fila de norma <= 1.53
A_MAX = 1.5


class Sorpresa:
    """El detector de la compuerta g3 (cerebro.CerebroTasas): medias del error de anticipación y
    modo aprender/consolidado con histéresis. paso(err) devuelve True en la transición de
    consolidado a aprender (la sorpresa que dispara la captura)."""

    def __init__(self, K: int, theta: float = 0.7, delta: float = 0.05, tau_error: float = 100.0,
                 tau_lento: float = 1000.0):
        self.theta, self.delta = float(theta), float(delta)
        self.a_err, self.a_lento = 1.0 / float(tau_error), 1.0 / float(tau_lento)
        self.error = self.error_lento = 1.0 - 1.0 / K     # azar con K símbolos
        self.aprendiendo = True

    def paso(self, err: float) -> bool:
        self.error += self.a_err * (err - self.error)
        self.error_lento += self.a_lento * (err - self.error_lento)
        dif = self.error - self.error_lento
        antes = self.aprendiendo
        if self.aprendiendo:
            self.aprendiendo = not (self.error < self.theta and abs(dif) < self.delta)
        else:
            self.aprendiendo = self.error > self.theta + self.delta or dif > self.delta
        return (not antes) and self.aprendiendo


def error_de_anticipacion(o: np.ndarray, y, eps: float = 0.05) -> np.ndarray:
    """1 - p(y), con p = (o + eps) / (suma de o + K eps): la predicción del cerebro (cerebro.py)."""
    o = np.atleast_2d(np.asarray(o, np.float64))
    y = np.atleast_1d(y)
    p = (o[np.arange(len(y)), y] + eps) / (o.sum(1) + o.shape[1] * eps)
    return 1.0 - p


class CircuitoLateral:
    """El circuito lateral de una capa: entrada de dimensión n (incluido el 1 del sesgo)."""

    def __init__(self, n: int, k: int, tau: float, rng: np.random.Generator, alfa: float = 0.5,
                 lote_hebb: int = 64, tau_media: float = 5000.0, dtype=np.float32):
        self.n, self.k, self.tau, self.alfa = n, k, float(tau), float(alfa)
        self.lote_hebb = lote_hebb
        self.a_media = 1.0 / float(tau_media)
        self.rng, self.dtype = rng, dtype
        self.M = np.zeros((0, n), dtype)
        self._buf, self._nbuf = [], 0
        self.P = None                       # potencia media del residuo
        self.capturas = 0
        self.spk_laterales = 0.0            # spikes laterales esperados acumulados
        self.syn_hebb = 0                   # sinapsis laterales cambiadas por la regla hebbiana
        self.muestras = 0
        self.pasos_acotados = 0             # cuántas veces actuó la cota del paso de Sanger
        self._nuevas()

    def _nuevas(self):
        H = self.rng.standard_normal((self.k, self.n))
        H /= np.linalg.norm(H, axis=1, keepdims=True)
        self.H = H.astype(self.dtype)
        self.lam = np.zeros(self.k)
        self.Ex = None
        self.EM = 0.0

    def proyectar(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(x_hat, MX): la traza presináptica proyectada y las respuestas de las consolidadas."""
        if not len(self.M):
            return X, None
        MX = X @ self.M.T
        return X - MX @ self.M, MX

    def observar(self, X: np.ndarray, Xh: np.ndarray, MX: np.ndarray | None, aprende: bool = True) -> None:
        """Estadísticas y aprendizaje hebbiano de las neuronas nuevas con el lote X (B x n); Xh es el
        residuo x - M^T M x (la traza proyectada). Con aprende False (etapa 5, tercera prueba: modo
        «aprender» de g3), las neuronas nuevas no aprenden ni disparan; solo las consolidadas, que
        proyectan la traza, disparan y se cobran."""
        B = len(X)
        if not aprende:
            if MX is not None:
                nx = np.sqrt((X.astype(np.float64) ** 2).sum(1)) + 1e-12
                self.spk_laterales += SPK_POR_UNIDAD * float((np.abs(MX).sum(1) / nx).sum())
            self.muestras += B
            return
        a = self.a_media
        ex = float((X.astype(np.float64) ** 2).sum(1).mean())
        em = float((MX.astype(np.float64) ** 2).sum(1).mean()) if MX is not None else 0.0
        Y = Xh @ self.H.T
        lam = (Y.astype(np.float64) ** 2).mean(0)
        pr = float((Xh.astype(np.float64) ** 2).sum(1).mean())
        if self.Ex is None:
            self.Ex, self.EM, self.lam = ex, em, lam
        else:
            w = 1.0 - (1.0 - a) ** B
            self.Ex += w * (ex - self.Ex)
            self.EM += w * (em - self.EM)
            self.lam += w * (lam - self.lam)
        self.P = pr if self.P is None else self.P + (1.0 - (1.0 - 1e-3) ** B) * (pr - self.P)
        # actividad lateral: tasa de cada neurona acotada en [0, 1] con la entrada normalizada
        nx = np.sqrt((X.astype(np.float64) ** 2).sum(1)) + 1e-12
        act = np.abs(Y).sum(1)
        if MX is not None:
            act = act + np.abs(MX).sum(1)
        self.spk_laterales += SPK_POR_UNIDAD * float((act / nx).sum())
        self.muestras += B
        self._buf.append(Xh)
        self._nbuf += B
        if self._nbuf >= self.lote_hebb:
            self.hebb(np.concatenate(self._buf))
            self._buf, self._nbuf = [], 0

    def hebb(self, R: np.ndarray) -> None:
        """Un paso de la regla hebbiana generalizada (Sanger 1989) sobre el residuo R. El paso es
        alfa / P, con P la media lenta de la potencia de la entrada, salvo cuando la potencia q del lote,
        la de la entrada o la de las salidas laterales (la mayor), salta tan por encima de P que
        paso q > A_MAX: entonces el paso es A_MAX / q. Mientras q <= (A_MAX / alfa) P, el cálculo es el
        mismo, bit a bit."""
        if not self.P:
            return
        Y = R @ self.H.T
        P = self.P
        q = max(float((R.astype(np.float64) ** 2).sum(1).mean()), float((Y.astype(np.float64) ** 2).sum(1).mean()))
        if self.alfa * q > A_MAX * P:
            P = self.alfa * q / A_MAX
            self.pasos_acotados += 1
        eta = self.alfa / P
        C = np.tril(Y.T @ Y)
        dH = (Y.T @ R - C @ self.H) * (eta / len(R))
        self.H += dH.astype(self.dtype)
        self.syn_hebb += self.H.size

    def capturar(self) -> int:
        """Consolida las primeras neuronas nuevas hasta la fracción tau de la energía. Devuelve
        cuántas se agregaron."""
        self._buf, self._nbuf = [], 0
        if self.Ex is None:
            self._nuevas()
            return 0
        falta = self.tau * self.Ex - self.EM
        m = 0
        if falta > 0 and len(self.M) < self.n:
            acum = np.cumsum(self.lam)
            m = int(np.searchsorted(acum, falta) + 1)
            m = min(m, self.k, self.n - len(self.M))
        if m > 0:
            nuevas = self.H[:m].astype(np.float64)
            if len(self.M):
                Mm = self.M.astype(np.float64)
                nuevas = nuevas - (nuevas @ Mm.T) @ Mm
            q, rr = np.linalg.qr(nuevas.T)
            ok = np.abs(np.diag(rr)) > 1e-6 * max(1.0, float(np.abs(np.diag(rr)).max(initial=0.0)))
            q = q[:, ok].T
            self.M = np.concatenate([self.M, q.astype(self.dtype)])
            m = len(q)
        self.capturas += 1
        self._nuevas()
        return m


class ProyeccionHebbiana:
    """Los circuitos laterales de las capas plásticas de una red y el disparador de la captura.

    La captura exige las dos sorpresas que reconoce el locus coeruleus en la novedad «distinta»: el
    error inesperado (la transición de g3, que llega de afuera) y la novedad sensorial, que el
    circuito lateral de la primera capa mide como la fracción de la entrada que ni lo consolidado ni
    las neuronas nuevas explican, rho = |r - H^T H r|^2 / |x|^2. Hay novedad cuando su media rápida
    supera a la lenta en delta (las constantes de g3: 100 y 1 000 muestras, delta 0.05). Captura la
    primera muestra con novedad dentro de las 1 000 que siguen a un error inesperado posterior a la
    última captura."""

    def __init__(self, sizes, capas, tau: float, semilla: int, alfa: float = 0.5, lote_hebb: int = 64,
                 delta: float = 0.05, tau_rapido: float = 100.0, tau_lento: float = 1000.0,
                 ventana: int = 1000, dtype=np.float32):
        rng = np.random.default_rng(semilla + 9001)
        self.capas = list(capas)
        self.circ = {l: CircuitoLateral(sizes[l - 1] + 1, int(np.ceil((sizes[l - 1] + 1) / 4)), tau, rng,
                                        alfa=alfa, lote_hebb=lote_hebb, dtype=dtype) for l in self.capas}
        self.delta, self.ventana = float(delta), int(ventana)
        self.a_r, self.a_l = 1.0 / tau_rapido, 1.0 / tau_lento
        self.rho_r = self.rho_l = None
        self.t, self.t_err, self.t_cap = 0, -10 ** 12, -10 ** 12
        self.capturas = 0
        self.sorpresas_error = 0

    @staticmethod
    def aumentar(X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.concatenate([X, np.ones((len(X), 1), X.dtype)], 1)

    def novedad(self, Xa: np.ndarray) -> np.ndarray:
        """rho por muestra con el circuito de la primera capa plástica (Xa con el 1 agregado)."""
        c = self.circ[self.capas[0]]
        Xh, _ = c.proyectar(Xa)
        rec = Xh - (Xh @ c.H.T) @ c.H
        return (rec.astype(np.float64) ** 2).sum(1) / ((Xa.astype(np.float64) ** 2).sum(1) + 1e-12)

    def paso(self, sorpresa_error: bool, rho: float) -> bool:
        """Una muestra: actualiza la novedad y decide la captura (no la ejecuta)."""
        self.t += 1
        if sorpresa_error:
            self.t_err = self.t
            self.sorpresas_error += 1
        if self.rho_r is None:
            self.rho_r = self.rho_l = float(rho)
        self.rho_r += self.a_r * (rho - self.rho_r)
        self.rho_l += self.a_l * (rho - self.rho_l)
        nov = self.rho_r - self.rho_l > self.delta
        if nov and self.t_err > self.t_cap and self.t - self.t_err <= self.ventana:
            self.t_cap = self.t
            return True
        return False

    def capturar(self) -> int:
        self.capturas += 1
        return sum(c.capturar() for c in self.circ.values())

    def lateral(self) -> dict:
        return {l: {"consolidadas": int(len(c.M)), "nuevas": int(c.k), "entrada": int(c.n)}
                for l, c in self.circ.items()}

    def spikes_laterales_por_muestra(self) -> float:
        m = max(1, max(c.muestras for c in self.circ.values()))
        return float(sum(c.spk_laterales for c in self.circ.values()) / m)
