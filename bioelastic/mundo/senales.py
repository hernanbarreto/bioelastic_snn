"""Señales internas: los recursos propios fabrican el tercer factor.

Ninguna señal viene de afuera. Todas se calculan con circuitos de parámetros genéticos (no aprendidos)
a partir de lo que reportan las variables vitales, salvo las predicciones explícitamente aprendidas
(ínsula, Pavlov, modelo del mundo), que tampoco pueden escribir los recursos.

* Homeostasis (Keramati y Gutkin 2014): D(H) = (sum w_i |h*_i - h_i|^n)^(1/m) sobre energía,
  memoria ocupada y corrupción; r = D(t) - D(t+1), con techo en el déficit actual D(t).
* Valor en dos escalas: al apostar, el acuse trae una firma; la ínsula (Livneh 2020) predice con
  ella el pago K^ y entrega en el acto r^ = D(E) - D(E + K^) (análogo de la inhibición sensorial
  rápida de AgRP: Chen 2015, Betley 2015). El pago real llega con la liquidación (análogo
  post-ingestivo: Su 2017; Grove 2022); se entrega la diferencia entre lo liquidado y lo que la
  ínsula había predicho. K^ se corrige con esa diferencia (LMS sobre trazas con la cinética de la
  liquidación, que es innata).
* Pavlov: predicciones de malestar y de dolor por modalidad, con elegibilidad de demora genética y
  aprendizaje escalado por la matriz de preparación (Garcia y Koelling 1966; Dunlap y Stephens
  2014). La adquisición es independiente del contexto; la extinción es aprendizaje nuevo,
  inhibitorio y conjuntivo con el contexto (Milad y Quirk 2012): de ahí la renovación ABA.
* Amenaza innata (Yilmaz y Meister 2013; Evans 2018): un integrador fijo de la expansión visual
  que, al cruzar un umbral, sesga la acción hacia la huida. No se aprende.
* Progreso de aprendizaje (Oudeyer 2018; Gottlieb y Oudeyer 2018): descenso suavizado del error
  de predicción por zona; la zona de ruido tiene error alto y progreso nulo.
* Relevancia S = combinación de |r|, amenaza y novedad, relativa a lo habitual: potencia el
  aprendizaje pavloviano en un ensayo. (Abría además una ventana de marcado y captura en el
  aprendiz; ese mecanismo se borró el 11 dic por falta de evidencia.)
* Estado emocional: valencia y activación, lentas; modulan temperatura, ganancia de plasticidad y
  umbrales (de relevancia y de huida; McGaugh 2004).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vitales import N_FIRMAS, impulso

N_SABORES = N_FIRMAS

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

    def D(self, E, ocupacion, C) -> float:
        g = self.g
        return impulso(E, ocupacion, C, g.E_eq, g.M_eq, g.imp_n, g.imp_m, g.w_memoria, g.w_corrupcion)

    def r(self, prev, now) -> tuple[float, float]:
        """r = D(t) - D(t+1), con techo D(t)."""
        Dp = self.D(prev.E, prev.ocupacion, prev.C)
        Dn = self.D(now.E, now.ocupacion, now.C)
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
    """Predicciones de malestar (c=0) y de dolor (c=1) a partir de los estímulos presentes
    z = [firma(4), señal(2), contexto(2)].

    P_c(t) = Wa_c . z(t) - inhibición: la consecuencia descontada que se espera dentro de una
    ventana H_c = 3 tau_c (tau genético: la demora que la preparación tolera; larga para
    firma -> malestar, corta para señal -> dolor). El aprendizaje compara cada predicción con lo
    que efectivamente llegó en su ventana (Monte Carlo, gamma_c = exp(-1/tau_c)), cuando la ventana
    se cierra. Así una demora larga se puentea sin estado intermedio y la desaparición del
    estímulo no cuenta como omisión (con TD de un paso sobre trazas, cada final de estímulo
    extinguía la asociación).

    Adquisición excitatoria independiente del contexto, escalada por la preparación y potenciada
    por la relevancia. Extinción: una parte (gen ext_contexto) es inhibición nueva conjuntiva
    estímulo x contexto (Milad y Quirk 2012: de ahí la renovación ABA) y el resto desaprende la
    asociación misma. Sin esa parte, con refuerzo parcial (una firma inocua probada cerca de una
    tóxica) la excitación sólo crece y en un contexto nuevo la comida buena se vuelve aversiva."""

    MOD = np.array([0, 0, 0, 0, 1, 1, 2, 2])

    def __init__(self, g):
        self.g = g
        P = g.prep()
        self.prep = np.stack([P[self.MOD, 0], P[self.MOD, 1]])          # (2, 8)
        self.tau = np.array([g.tau_malestar, g.tau_dolor])
        self.gam = np.exp(-1.0 / self.tau)
        self.H = [int(3 * t) + 1 for t in self.tau]
        self.Wa = np.zeros((2, 8))
        self.We = np.zeros((2, 8, 2))
        self.P = np.zeros(2)
        # ventanas abiertas por consecuencia: estímulos, contexto, predicción, desenlace, edad
        self._z = [np.zeros((h, 8)) for h in self.H]
        self._c = [np.zeros((h, 2)) for h in self.H]
        self._p = [np.zeros(h) for h in self.H]
        self._g = [np.zeros(h) for h in self.H]        # ganancia (relevancia) de cada entrada
        self._o = [np.zeros(h) for h in self.H]
        self._edad = [np.full(h, -1) for h in self.H]
        self._pos = [0, 0]

    def _pred_c(self, c, z, ctx) -> float:
        return float(max(0.0, self.Wa[c] @ z - np.einsum("ij,i,j->", self.We[c], z, ctx)))

    def malestar_de_firma(self, firma: int, ctx) -> float:
        """Malestar que predice una firma sola, en este contexto (la palatabilidad aprendida)."""
        z = np.zeros(8)
        z[firma] = 1.0
        z[6:] = ctx
        return self._pred_c(0, z, ctx) - self._pred_c(0, np.concatenate([np.zeros(6), ctx]), ctx)

    def predecir(self, z, ctx) -> np.ndarray:
        return np.array([self._pred_c(0, z, ctx), self._pred_c(1, z, ctx)])

    def paso(self, z, ctx, us: np.ndarray, ganancia: float) -> np.ndarray:
        """us: consecuencia de este paso; ganancia: relevancia de este paso (la ventana guarda la
        mayor que vio: el evento relevante potencia lo que lo precedió)."""
        g = self.g
        for c in range(2):
            edad = self._edad[c]
            vivas = edad >= 0
            self._o[c][vivas] += us[c] * self.gam[c] ** edad[vivas]
            self._g[c][vivas] = np.maximum(self._g[c][vivas], ganancia)
            edad[vivas] += 1
            j = self._pos[c]
            if edad[j] >= self.H[c]:                      # se cierra la ventana más vieja
                zz, cc, d = self._z[c][j], self._c[c][j], self._o[c][j] - self._p[c][j]
                # cada consecuencia cae en todas las ventanas abiertas: se reparte entre las
                # ventanas en que estuvo cada estímulo (un estímulo breve se lleva todo; el
                # contexto, siempre presente, se reparte entre muchas)
                zz = zz / np.maximum(1.0, self._z[c][edad >= 0].sum(0))
                if d > 0 and g.eta_pavlov > 0:
                    # la relevancia potencia la tasa ya ponderada por la preparación: un apareamiento
                    # no preparado (firma -> dolor) no se vuelve aprendible por un choque fuerte
                    pr = self.prep[c]
                    self.Wa[c] += g.eta_pavlov * pr * (1.0 + (self._g[c][j] - 1.0) * pr) * d * zz
                elif d < 0 and g.eta_extincion > 0:
                    dd = g.eta_extincion * self.prep[c] * (-d) * zz
                    self.We[c] += g.ext_contexto * np.outer(dd, cc)
                    self.Wa[c] -= (1.0 - g.ext_contexto) * dd
                np.clip(self.Wa[c], 0.0, 1.5, out=self.Wa[c])
                np.clip(self.We[c], 0.0, 1.5, out=self.We[c])
            self.P[c] = self._pred_c(c, z, ctx)
            self._z[c][j] = z
            self._c[c][j] = ctx
            self._p[c][j] = self.P[c]
            self._o[c][j] = us[c]
            self._g[c][j] = ganancia
            edad[j] = 0
            self._pos[c] = (j + 1) % self.H[c]
        return self.P.copy()


class Curiosidad:
    """Modelo del mundo: tabla plástica (fuente x símbolo anterior x símbolo -> siguiente). Da la
    predicción con la que se apuesta y el progreso de aprendizaje por fuente.

    LP = max(0, error_lento - error_rapido - 2 * error_estandar_del_rapido). Sin el último término,
    el ruido del propio error (finito, fluctuante) produce un "progreso" rectificado positivo en la
    fuente de ruido: un descenso aparente que no es aprendizaje. El descenso tiene que superar lo que
    la fluctuación del error explicaría por azar."""

    TAU_R, TAU_L = 30.0, 150.0

    def __init__(self, g, K: int):
        self.g = g
        self.T = np.full((K, 4, 4, 4), 0.25)
        self.rapido = np.full(K, 0.75)
        self.lento = np.full(K, 0.75)
        self.var = np.full(K, 0.19)
        self.prev = None
        self.lp = np.zeros(K)
        self.actualizaciones = 0

    def paso(self, k: int, previo: int, simbolo: int, p_cerebro=None) -> tuple[float, float]:
        """Evalúa la predicción hecha en el paso anterior sobre la misma fuente; devuelve (lp, error).
        p_cerebro: la predicción que hizo el cerebro (si el cerebro predice, cerebro.py); entonces el
        error y el progreso son los del cerebro y la tabla no se usa ni aprende."""
        err = 0.0
        if self.prev is not None and self.prev[0] == k:
            _, pp, ps = self.prev
            p = self.T[k, pp, ps] if p_cerebro is None else p_cerebro
            err = 1.0 - p[simbolo]
            if self.g.eta_pred > 0 and p_cerebro is None:
                oh = np.zeros(4)
                oh[simbolo] = 1.0
                self.T[k, pp, ps] = p + self.g.eta_pred * (oh - p)
                self.actualizaciones += 4
            self.var[k] += ((err - self.rapido[k]) ** 2 - self.var[k]) / self.TAU_R
            self.rapido[k] += (err - self.rapido[k]) / self.TAU_R
            self.lento[k] += (err - self.lento[k]) / self.TAU_L
            ee = 2.0 * np.sqrt(self.var[k] / self.TAU_R)
            self.lp[k] = max(0.0, self.lento[k] - self.rapido[k] - ee)
        self.prev = (k, previo, simbolo)
        return float(self.lp[k]), err

    def prediccion(self, k: int, previo: int, simbolo: int) -> np.ndarray:
        return self.T[k, previo, simbolo]


class Novedad:
    def __init__(self):
        self.cuenta: dict = {}

    def __call__(self, clave) -> float:
        n = self.cuenta.get(clave, 0)
        self.cuenta[clave] = n + 1
        return 1.0 / np.sqrt(1.0 + n)


class Logro:
    """El resultado del propio desafío como premio, aparte del hambre (README 6.38; candidata, apagada).

    El premio del default es lo que baja el impulso de energía: con la reserva llena, acertar no premia. Acá el resultado se lee en lo que la
    red ya siente, su energía y su gasto, como en suficiencia.py: ingreso = cambio de energía + gasto propio.
      cobró     ingreso > 0. Con la reserva llena el mundo recorta el pago: se sabe que cobró, porque gastó y la energía no bajó, y no cuánto;
                vale lo último que se recuerda que paga un acierto.
      golpe     ingreso < 0.
      sequía    gastó sin cobrar el doble de lo que está en juego: no llegó nada.
    u = lo cobrado o lo perdido sobre lo que está en juego, el mayor entre lo que paga un acierto y lo que cuesta un fallo. No tiene unidades.
    Ningún mundo avisa que se acertó, y que un intento termine sin golpe ni pago no se siente.

    piso = a > 0       cobrar premia por lo menos a u, aunque no haya hambre.
    contra = b > 0     suma b (u - m), con m la media de los últimos resultados (1 / alfa): premia acertar más de lo que venía acertando y castiga
                       fallar cuando ya acertaba. Se apaga sola al dominar y vuelve si el mundo cambia.
    """

    def __init__(self, precios, piso: float = 0.0, contra: float = 0.0, alfa: float = 0.05, sequia: float = 2.0, olvido: float = 0.02,
                 en_juego: float = 0.0, bastante: float = 0.0):
        self.precios = tuple(float(v) for v in precios)
        self.piso, self.contra = float(piso), float(contra)
        self.alfa, self.sequia, self.memoria = float(alfa), float(sequia), 1.0 - float(olvido)
        self.E_prev = None
        self.tope = 0.0             # la mayor energía que tuvo: su reserva llena
        self.premio = self.costo = self.sin_cobrar = self.m = 0.0
        # en_juego = tau > 0: lo que paga un acierto se olvida con el tiempo y no con cada cobro, así una lluvia de migajas no pasa a ser lo que está en
        # juego; y con la reserva llena un cobro vale lo último que cobró, no lo mayor. Donde todos los aciertos pagan lo mismo no cambia nada
        self.dura, self.ultimo = 1.0 - 1.0 / float(en_juego) if en_juego else 0.0, 0.0
        # bastante = k > 0: solo es un resultado lo que da o quita más de k veces lo de un paso cualquiera (la consecuencia de cerebro.py)
        self.bastante, self.comun, self.peso = float(bastante), 0.0, 0.0
        self.u = 0.0
        self.evento = False
        self.cobros = self.golpes = self.sequias = 0

    def paso(self, E: float, spikes: float, sinapsis: float, r: float) -> float:
        """El premio de este paso: el del impulso, r, y el del resultado. spikes y sinapsis: lo que gastó en el paso anterior."""
        antes, self.E_prev = self.E_prev, E
        self.u, self.evento = 0.0, False
        if antes is None:
            self.tope = E
            return r
        b, s, y = self.precios
        gasto = b + s * spikes + y * sinapsis
        ingreso = E - antes + gasto
        tol = 0.01 * gasto
        self.sin_cobrar += gasto
        if self.bastante > 0.0:
            da = abs(ingreso) if abs(ingreso) > tol else 0.0
            self.comun += (da - self.comun) / 1000.0
            self.peso += (1.0 - self.peso) / 1000.0         # la media es la de lo vivido desde que nació: el primer cobro de una vida que cobra en cada
            tol = max(tol, self.bastante * self.comun / self.peso)          # paso no es una consecuencia
        if self.dura:
            self.premio *= self.dura
        if ingreso > tol:
            lleno = E >= self.tope
            if self.dura:
                cobro = max(ingreso, self.ultimo) if lleno else ingreso
                self.ultimo, self.premio = cobro, max(cobro, self.premio)
            else:
                cobro = max(ingreso, self.premio) if lleno else ingreso
                self.premio = cobro if lleno else max(ingreso, self.premio * self.memoria)
            self.sin_cobrar = 0.0
            self.u, self.evento = cobro / max(self.premio, self.costo), True
            self.cobros += 1
        elif ingreso < -tol:
            self.costo = -ingreso if self.costo == 0.0 else self.costo + 0.1 * (-ingreso - self.costo)
            self.sin_cobrar = 0.0
            self.u, self.evento = max(ingreso / max(self.premio, self.costo), -1.0), True
            self.golpes += 1
        elif self.premio > 0.0 and self.sin_cobrar > self.sequia * max(self.premio, self.costo):
            self.sin_cobrar = 0.0
            self.evento = True
            self.sequias += 1
        self.tope = max(self.tope, E)
        if self.u > 0.0:
            r = max(r, self.piso * self.u)
        if self.evento and self.contra > 0.0:
            r = r + self.contra * (self.u - self.m)
            self.m += self.alfa * (self.u - self.m)
        return r


class Emocion:
    """Valencia v (media móvil de tanh(r), tau_valencia) y activación a (de la excitación,
    tau_activacion). Fijan la temperatura de la política, la ganancia de la plasticidad y los umbrales.

    Temperatura (README 6.23): con tendencia = 0, la del default, T = T0 exp(5 k_v max(-v, 0) - k_a a):
    sube con el nivel de la valencia negativa, y una deuda de energía la sube aunque la política
    funcione. Con tendencia = tau_u > 0, la temperatura por la tendencia de la utilidad (ganancia
    adaptativa del locus coeruleus, Aston-Jones y Cohen 2005; McClure, Gilzenrat y Cohen 2005;
    Schweighofer y Doya 2003): una segunda media de tanh(r), lenta (tau_u), da la utilidad esperada
    v_l, y T = T0 exp(5 k_v max(v_l - v, 0) - k_a a). La exploración sube cuando la utilidad cae en el
    tiempo (v < v_l), no por su nivel. La valencia sigue igual (llega al actor en W4) y la deuda sigue
    pesando en el impulso y en la recompensa."""

    def __init__(self, g, tendencia: float = 0.0):
        self.g = g
        self.v = 0.0
        self.a = 0.0
        self.tendencia = float(tendencia)
        self.v_lento = 0.0

    def paso(self, r_total: float, excitacion: float):
        g = self.g
        u = np.tanh(r_total)
        self.v += (u - self.v) / g.tau_valencia
        self.a += (min(excitacion, 5.0) - self.a) / g.tau_activacion
        if self.tendencia > 0:
            self.v_lento += (u - self.v_lento) / self.tendencia

    def caida(self) -> float:
        """Lo que la temperatura lee de la valencia: su nivel negativo (default) o su caída respecto de
        la utilidad esperada (con tendencia)."""
        return max(self.v_lento - self.v, 0.0) if self.tendencia > 0 else max(-self.v, 0.0)

    def temperatura(self) -> float:
        g = self.g
        t = g.temperatura * np.exp(g.k_temp_valencia * self.caida() * 5.0 - g.k_temp_activacion * self.a)
        return float(np.clip(t, 0.05, 3.0))

    def ganancia(self) -> float:
        return 1.0 + self.g.k_plast_activacion * self.a

    def umbral(self, base: float) -> float:
        return base * float(np.exp(-self.a))
