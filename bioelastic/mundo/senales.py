"""Señales internas: el cuerpo fabrica el tercer factor.

Ninguna señal viene de afuera. Todas se calculan con circuitos de parámetros genéticos (no aprendidos)
a partir de lo que el cuerpo reporta, salvo las predicciones explícitamente aprendidas (ínsula,
Pavlov, modelo del mundo), que tampoco pueden escribir el cuerpo.

* Homeostasis (Keramati y Gutkin 2014): D(H) = (sum w_i |h*_i - h_i|^n)^(1/m); r = D(t) - D(t+1),
  con techo en el déficit actual D(t).
* Valor en dos escalas: al probar un bocado la ínsula (Livneh 2020) predice su valor nutritivo K^
  y entrega en el acto r^ = D(E) - D(E + K^) (la inhibición sensorial rápida de AgRP: Chen 2015,
  Betley 2015). La reducción real llega con la absorción (Su 2017; Grove 2022: dopamina
  post-ingestiva); se entrega la diferencia entre lo absorbido y lo que la ínsula había predicho.
  K^ se corrige con esa diferencia (LMS sobre trazas con la cinética intestinal).
* Pavlov: predicciones de malestar y de dolor por modalidad, con elegibilidad de demora genética y
  aprendizaje escalado por la matriz de preparación (Garcia y Koelling 1966; Dunlap y Stephens
  2014). La adquisición es independiente del contexto; la extinción es aprendizaje nuevo,
  inhibitorio y conjuntivo con el contexto (Milad y Quirk 2012): de ahí la renovación ABA.
* Amenaza innata (Yilmaz y Meister 2013; Evans 2018): un integrador fijo de la expansión visual
  que, al cruzar un umbral, sesga la acción hacia la huida. No se aprende.
* Progreso de aprendizaje (Oudeyer 2018; Gottlieb y Oudeyer 2018): descenso suavizado del error
  de predicción por zona; la zona de ruido tiene error alto y progreso nulo.
* Relevancia S = combinación de |r|, amenaza y novedad: abre la ventana de consolidación.
* Estado emocional: valencia y activación, lentas; modulan temperatura, ganancia de plasticidad y
  umbrales (de relevancia y de huida; McGaugh 2004).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cuerpo import N_SABORES, impulso

K_REF = 0.08       # bocado de referencia para normalizar la palatabilidad


@dataclass
class Senales:
    """Todo lo que el agente fabrica en un paso; la interfaz única hacia el aprendiz."""
    D: float = 0.0
    hambre: float = 0.0
    r_homeo: float = 0.0       # reducción real del impulso (sin la absorción predicha)
    r_rapida: float = 0.0      # predicción de la ínsula al probar
    r_correccion: float = 0.0  # absorción real - absorción predicha (convertido a impulso)
    r_amenaza: float = 0.0
    r_lp: float = 0.0
    r_social: float = 0.0
    r_total: float = 0.0
    expansion: float = 0.0
    integrador: float = 0.0
    huida: float = 0.0
    p_malestar: float = 0.0
    p_dolor: float = 0.0
    lp: float = 0.0
    error_pred: float = 0.0
    novedad: float = 0.0
    relevancia: float = 0.0
    exceso: float = 0.0
    valencia: float = 0.0
    activacion: float = 0.0
    temperatura: float = 1.0
    ganancia: float = 1.0


class Homeostasis:
    def __init__(self, g):
        self.g = g

    def D(self, E, H, T) -> float:
        g = self.g
        return impulso(E, H, T, g.E_eq, g.imp_n, g.imp_m, g.w_integridad, g.w_toxina)

    def r(self, prev, now) -> tuple[float, float]:
        """r = D(t) - D(t+1), con techo D(t)."""
        Dp = self.D(prev.E, prev.H, prev.T)
        Dn = self.D(now.E, now.H, now.T)
        return min(Dp - Dn, Dp), Dn


class Insula:
    """Valor nutritivo aprendido de lo que se prueba. Rasgos: 'sabe a comida' (compartido),
    sabor (4), señal (2), contexto (2). La columna 'nutriente' de la preparación escala el
    aprendizaje de cada modalidad."""

    def __init__(self, g, kin=(4.0, 8.0)):
        self.g = g
        self.w = np.zeros(1 + N_SABORES + 4)
        self.w[0] = g.Khat_innato
        prep = g.prep()[:, 2]
        self.prep = np.concatenate([[prep[0]], np.full(N_SABORES, prep[0]), np.full(2, prep[1]),
                                    np.full(2, prep[2])])
        self.t1, self.t2 = kin
        self.est = np.zeros_like(self.w)      # trazas de rasgos en el intestino predicho
        self.inte = np.zeros_like(self.w)
        self.est_K = 0.0                      # K^ en tránsito (para la corrección)
        self.int_K = 0.0

    def rasgos(self, sabor: int, senal, ctx) -> np.ndarray:
        f = np.zeros_like(self.w)
        f[0] = 1.0
        f[1 + sabor] = 1.0
        f[1 + N_SABORES:3 + N_SABORES] = senal
        f[3 + N_SABORES:] = ctx
        return f

    def K(self, f) -> float:
        return float(np.clip(self.w @ f, -0.1, 0.3))

    def probar(self, f) -> float:
        k = self.K(f)
        self.est += f
        self.est_K += k
        return k

    def absorber(self, absorbido: float) -> tuple[float, float]:
        """Avanza la cinética predicha; aprende de la diferencia; devuelve (pred, real)."""
        a1 = self.est / self.t1
        u = self.inte / self.t2
        self.est -= a1
        self.inte += a1 - u
        k1 = self.est_K / self.t1
        pK = self.int_K / self.t2
        self.est_K -= k1
        self.int_K += k1 - pK
        nu = float(u @ u)
        if nu > 1e-8 and self.g.eta_insula > 0:
            err = absorbido - float(self.w @ u)
            self.w += self.g.eta_insula * self.prep * err * u / (nu + 1e-3)
            np.clip(self.w, -0.3, 0.4, out=self.w)
        return pK, absorbido

    def cultura(self, aliento, peso: float):
        if aliento.any() and peso > 0:
            idx = 1 + int(np.argmax(aliento))
            self.w[idx] += 0.002 * peso
            np.clip(self.w, -0.3, 0.4, out=self.w)


class Pavlov:
    """Predicciones de malestar (c=0) y de dolor (c=1) a partir de estímulos z = [gusto(4),
    señal(2), contexto(2)]. TD por consecuencia; adquisición excitatoria independiente del
    contexto; extinción inhibitoria conjuntiva estímulo x contexto."""

    MOD = np.array([0, 0, 0, 0, 1, 1, 2, 2])

    def __init__(self, g):
        self.g = g
        P = g.prep()
        self.prep = np.stack([P[self.MOD, 0], P[self.MOD, 1]])          # (2, 8)
        self.lam = np.array([np.exp(-1.0 / g.tau_malestar), np.exp(-1.0 / g.tau_dolor)])
        self.gam = np.array([0.5, 0.7])
        self.Wa = np.zeros((2, 8))
        self.We = np.zeros((2, 8, 2))
        self.e = np.zeros((2, 8))
        self.P = np.zeros(2)

    def predecir(self, z, ctx) -> np.ndarray:
        inh = np.einsum("cij,i,j->c", self.We, z, ctx)
        return np.maximum(0.0, self.Wa @ z - inh)

    def paso(self, z, ctx, us: np.ndarray, ganancia: float) -> np.ndarray:
        g = self.g
        Pn = self.predecir(z, ctx)
        d = us + self.gam * Pn - self.P
        for c in range(2):
            if d[c] > 0:
                self.Wa[c] += g.eta_pavlov * ganancia * self.prep[c] * d[c] * self.e[c]
            elif d[c] < 0:
                self.We[c] += g.eta_extincion * self.prep[c][:, None] * (-d[c]) * np.outer(self.e[c], ctx)
        np.clip(self.Wa, 0.0, 3.0, out=self.Wa)
        np.clip(self.We, 0.0, 3.0, out=self.We)
        self.e = self.lam[:, None] * self.e + z[None, :]
        self.P = self.predecir(z, ctx)
        return self.P


class Curiosidad:
    """Modelo del mundo tabular de las pantallas (tinte x símbolo anterior x símbolo x acción ->
    símbolo siguiente)
    y progreso de aprendizaje por zona.

    LP = max(0, error_lento - error_rapido - 2 * error_estandar_del_rapido). Sin el último término,
    el ruido del propio error (finito, fluctuante) produce un "progreso" rectificado positivo en la
    zona de ruido: un descenso aparente que no es aprendizaje. El descenso tiene que superar lo que
    la fluctuación del error explicaría por azar."""

    TAU_R, TAU_L = 30.0, 150.0

    def __init__(self, g, n_acciones=6):
        self.g = g
        self.T = np.full((3, 4, 4, n_acciones, 4), 0.25)
        self.ultimo = np.zeros(3, dtype=int)
        self.rapido = np.full(3, 0.75)
        self.lento = np.full(3, 0.75)
        self.var = np.full(3, 0.19)
        self.prev = None
        self.lp = np.zeros(3)

    def paso(self, tinte, pantalla, accion_prev) -> tuple[float, float, int]:
        """Evalúa la predicción hecha en el paso anterior; devuelve (lp, error, zona)."""
        z = int(np.argmax(tinte)) if tinte.any() else -1
        s = int(np.argmax(pantalla)) if pantalla.any() else -1
        err = 0.0
        if self.prev is not None and z >= 0 and self.prev[0] == z:
            pz, pp, ps, pa = self.prev
            p = self.T[pz, pp, ps, pa]
            err = 1.0 - p[s]
            oh = np.zeros(4)
            oh[s] = 1.0
            self.T[pz, pp, ps, pa] = p + self.g.eta_pred * (oh - p)
            self.var[z] += ((err - self.rapido[z]) ** 2 - self.var[z]) / self.TAU_R
            self.rapido[z] += (err - self.rapido[z]) / self.TAU_R
            self.lento[z] += (err - self.lento[z]) / self.TAU_L
            ee = 2.0 * np.sqrt(self.var[z] / self.TAU_R)
            self.lp[z] = max(0.0, self.lento[z] - self.rapido[z] - ee)
        self.prev = None
        lp = float(self.lp[z]) if z >= 0 else 0.0
        return lp, err, z

    def recordar(self, tinte, pantalla, accion):
        if tinte.any() and pantalla.any():
            z, s = int(np.argmax(tinte)), int(np.argmax(pantalla))
            self.prev = (z, int(self.ultimo[z]), s, int(accion))
            self.ultimo[z] = s


class Novedad:
    def __init__(self):
        self.cuenta: dict = {}

    def __call__(self, clave) -> float:
        n = self.cuenta.get(clave, 0)
        self.cuenta[clave] = n + 1
        return 1.0 / np.sqrt(1.0 + n)


class Emocion:
    def __init__(self, g):
        self.g = g
        self.v = 0.0
        self.a = 0.0

    def paso(self, r_total: float, excitacion: float):
        g = self.g
        self.v += (np.tanh(r_total) - self.v) / g.tau_valencia
        self.a += (min(excitacion, 5.0) - self.a) / g.tau_activacion

    def temperatura(self) -> float:
        g = self.g
        t = g.temperatura * np.exp(g.k_temp_valencia * max(-self.v, 0.0) * 5.0 - g.k_temp_activacion * self.a)
        return float(np.clip(t, 0.05, 3.0))

    def ganancia(self) -> float:
        return 1.0 + self.g.k_plast_activacion * self.a

    def umbral(self, base: float) -> float:
        return base * float(np.exp(-self.a))
