"""El agente: una sola red con todas las señales internas encendidas a la vez.

Recibe una `Observacion`, fabrica sus señales internas, calcula el tercer factor
(delta = r_total + gamma V(t) - V(t-1)), lo entrega al aprendiz, y elige una acción mezclando lo
aprendido con los reflejos innatos (huida, aproximación e ingesta por hambre, rechazo, parálisis).
Devuelve una `Salida` con la acción y el gasto contado por el aprendiz.

No tiene referencia al mundo ni al cuerpo, ni importa nada que toque archivos, red o reloj.
"""
from __future__ import annotations

import numpy as np

from .aprendiz import AprendizLIF
from .cuerpo import N_SABORES
from .genoma import Genoma
from .mundo import N_ACCIONES, Observacion, Salida
from .senales import (K_REF, Curiosidad, Emocion, Homeostasis, Insula, Novedad, Pavlov,
                      Senales)

N_ENTRADA = 6 * 25 + 4 + 1 + 4 + 2 + N_SABORES + 2 + 4 + 3 + N_SABORES + 16 + 5 + 6 + 2 + 2 + 1


class Agente:
    def __init__(self, genoma: Genoma | None = None, semilla: int = 0, n_oculta: int = 64,
                 recompensa: str = "interna", congelado: bool = False, registrar: bool = False,
                 aprendiz=None, curiosidad: str = "progreso"):
        """recompensa: 'interna' (señales del cuerpo) o 'aptitud' (control de Singh, Lewis y Barto:
        recompensa = +1 por cada reproducción; los reflejos innatos siguen).
        aprendiz: fábrica (n_entrada, n_acciones, genoma, rng) -> AprendizTresFactores; por defecto
        el LIF mínimo. Aquí se enchufa la neurona de dos compartimentos (rama agent/dendritas).
        curiosidad: 'progreso' (Oudeyer) o 'error' (diagnóstico: premia el error crudo; es el
        reemplazo que cae en el televisor con estática)."""
        self.modo_curiosidad = curiosidad
        self.genoma = genoma or Genoma.defecto()
        self.g = g = self.genoma.valores()
        self.rng = np.random.default_rng(semilla)
        if aprendiz is None:
            self.red = AprendizLIF(N_ENTRADA, N_ACCIONES, g, self.rng, n_oculta=n_oculta, congelado=congelado)
        else:
            self.red = aprendiz(N_ENTRADA, N_ACCIONES, g, self.rng)
        self.homeo = Homeostasis(g)
        self.insula = Insula(g)
        self.pavlov = Pavlov(g)
        self.curio = Curiosidad(g, N_ACCIONES)
        self.novedad = Novedad()
        self.emo = Emocion(g)
        self.recompensa = recompensa
        self.congelado = congelado
        if congelado:
            self.insula.g = self.pavlov.g = self.curio.g = g.con(
                eta_insula=0.0, eta_pavlov=0.0, eta_extincion=0.0, eta_pred=0.0)
        self.prev = None           # interocepción previa
        self.V_prev = None
        self.exp_prev = 0.0
        self.integ = 0.0
        self.gusto_traza = np.zeros(N_SABORES)
        self.K_actual = 0.0        # palatabilidad del sabor que se está probando
        self.accion = 0
        self.repro_prev = 0
        self.s = Senales()
        self.registrar = registrar
        self.hist: list = []
        # descriptor de conducta (para medir desarrollo abierto)
        self._cuenta = np.zeros(N_ACCIONES)
        self._zona = np.zeros(4)
        self._huidas = 0
        self._social = 0
        self._bocados = 0
        self._spk = 0
        self._pasos = 0
        self._E = 0.0

    # ------------------------------------------------------------------ señales
    def _senales(self, o: Observacion) -> Senales:
        g = self.g
        s = Senales()
        it = o.intero
        ctx = o.contexto
        if self.prev is None:
            self.prev = it
        r_h, D = self.homeo.r(self.prev, it)
        s.D = D
        s.hambre = float(np.clip(2.0 * (g.E_eq - it.E) / g.E_eq, 0.0, 1.0))
        # dos escalas: predicción al probar y corrección al absorber
        r_rap = 0.0
        if o.gusto.any():
            sab = int(np.argmax(o.gusto))
            f = self.insula.rasgos(sab, o.senal, ctx)
            k = self.insula.probar(f)
            self.K_actual = k
            r_rap = self.homeo.D(it.E, it.H, it.T) - self.homeo.D(it.E + k, it.H, it.T)
            r_rap = min(r_rap, self.homeo.D(it.E, it.H, it.T))
        pK, real = self.insula.absorber(it.absorbido)
        Dp = self.homeo.D(self.prev.E, self.prev.H, self.prev.T)
        r_corr = (Dp - self.homeo.D(self.prev.E + real, self.prev.H, self.prev.T)) - \
                 (Dp - self.homeo.D(self.prev.E + pK, self.prev.H, self.prev.T))
        # r_homeo incluye la absorción real; se le resta la parte ya acreditada como predicción
        r_abs_real = Dp - self.homeo.D(self.prev.E + real, self.prev.H, self.prev.T)
        s.r_homeo = r_h - r_abs_real
        s.r_rapida = r_rap
        s.r_correccion = r_corr
        self.insula.cultura(o.aliento, g.w_cultura)
        # amenaza innata: integrador de la expansión hasta un umbral
        dexp = max(0.0, o.expansion - self.exp_prev)
        self.exp_prev = o.expansion
        self.integ = g.huida_fuga * self.integ + dexp
        s.expansion = dexp
        s.integrador = self.integ
        thr = self.emo.umbral(g.huida_umbral)
        s.huida = float(1.0 / (1.0 + np.exp(-(self.integ - thr) / 0.02)))
        s.r_amenaza = -g.w_amenaza * dexp * 5.0
        # Pavlov
        self.gusto_traza = 0.5 * self.gusto_traza + o.gusto
        z = np.concatenate([np.minimum(self.gusto_traza, 1.0), o.senal, ctx])
        us = np.array([min(it.malestar * 30.0, 1.0), min(it.dolor / 0.15, 1.0)])
        gan_pav = 1.0 + g.g_relevancia * self.s.exceso
        P = self.pavlov.paso(z, ctx, us, gan_pav)
        s.p_malestar, s.p_dolor = float(P[0]), float(P[1])
        # curiosidad
        lp, err, zona = self.curio.paso(o.tinte, o.pantalla, self.accion)
        s.lp, s.error_pred = lp, err
        s.r_lp = g.w_lp * (lp if self.modo_curiosidad == "progreso" else 0.2 * err)
        # social
        r = (o.vision.shape[1] - 1) // 2
        vecinos = float(o.vision[3, r - 1:r + 2, r - 1:r + 2].sum())
        s.r_social = g.w_social * vecinos * 0.1
        # total
        if self.recompensa == "aptitud":
            s.r_total = float(it_repro(self, o))
        else:
            s.r_total = g.g_recompensa * (s.r_homeo + s.r_rapida + s.r_correccion) + s.r_amenaza + \
                s.r_lp + s.r_social
        # relevancia, novedad, emoción
        clave = (int(np.argmax(o.lugar)), int(o.vision[0].sum()), int(o.vision[1].sum() > 0),
                 int(np.argmax(o.tinte)) if o.tinte.any() else -1,
                 int(np.argmax(o.gusto)) if o.gusto.any() else -1, int(o.senal @ [1, 2]), int(ctx[1]))
        s.novedad = self.novedad(clave)
        s.relevancia = g.s_r * abs(s.r_total) + g.s_amenaza * (self.integ + s.p_dolor) + g.s_novedad * s.novedad
        s.exceso = max(0.0, s.relevancia - self.emo.umbral(g.s_umbral))
        self.emo.paso(s.r_total, abs(s.r_total) + 5 * self.integ + s.p_dolor + s.p_malestar + 30 * it.malestar)
        s.valencia, s.activacion = self.emo.v, self.emo.a
        s.temperatura = self.emo.temperatura()
        s.ganancia = self.emo.ganancia()
        self.prev = it
        return s

    def _entrada(self, o: Observacion, s: Senales) -> np.ndarray:
        it = o.intero
        cE = np.exp(-((it.E - np.linspace(0, 1, 5)) / 0.15) ** 2)
        intero = np.array([it.H, min(it.T * 3, 1), min(it.lleno * 5, 1), min(it.dolor * 5, 1),
                           min(it.malestar * 30, 1), s.hambre])
        return np.concatenate([o.vision.ravel(), o.olfato, [o.expansion], o.dir_amenaza, o.senal,
                               np.minimum(self.gusto_traza, 1.0), o.contexto, o.pantalla, o.tinte,
                               o.aliento, o.lugar, cE, intero, [s.valencia * 5, s.activacion],
                               [s.p_malestar, s.p_dolor], [1.0]])

    def _sesgo(self, o: Observacion, s: Senales) -> np.ndarray:
        """Reflejos innatos: no se aprenden; su fuerza es genética."""
        g = self.g
        b = np.zeros(N_ACCIONES)
        r = (o.vision.shape[1] - 1) // 2
        # aproximación al olor de comida, proporcional al hambre
        ol = o.olfato
        if ol.max() > 0:
            b[1:5] += g.innato_aprox * s.hambre * (ol - ol.mean()) / ol.max()
        # ingesta: comida aquí, hambre, y palatabilidad del sabor que se está probando
        aqui = o.vision[0, r, r]
        pal = self.K_actual / K_REF if self.gusto_traza.max() > 0.2 else self.insula.w[0] / K_REF
        b[5] += g.innato_ingesta * s.hambre * aqui * np.clip(0.5 + pal, -2.0, 2.0)
        # rechazo (asco condicionado) y parálisis (miedo condicionado)
        b[5] -= g.innato_rechazo * s.p_malestar
        b[0] += g.innato_paralisis * s.p_dolor
        b[5] -= g.innato_paralisis * s.p_dolor
        # huida: lejos de la amenaza y hacia el refugio visible
        if s.huida > 0.01:
            d = o.dir_amenaza
            lejos = np.array([d[1] - d[0], d[0] - d[1], d[3] - d[2], d[2] - d[3]])
            ref = o.vision[4]
            hacia = np.array([ref[:r].sum(), ref[r + 1:].sum(), ref[:, r + 1:].sum(), ref[:, :r].sum()])
            b[1:5] += g.huida_fuerza * s.huida * (lejos + 0.5 * np.tanh(hacia))
            b[0] -= g.huida_fuerza * s.huida
            b[5] -= g.huida_fuerza * s.huida
        return b

    # ------------------------------------------------------------------ paso
    def paso(self, o: Observacion) -> Salida:
        s = self._senales(o)
        x = self._entrada(o, s)
        self.x = x
        V = self.red.percibir(x, o.contexto)
        if self.V_prev is not None:
            delta = s.r_total + self.g.gamma * V - self.V_prev
            self.red.aprender(delta, s.ganancia)
            self.delta = delta
        else:
            self.delta = 0.0
        self.V_prev = V
        a = self.red.actuar(self._sesgo(o, s), s.temperatura)
        self.red.consolidar(s.exceso)
        self.curio.recordar(o.tinte, o.pantalla, a)
        self.accion = a
        self.s = s
        spk, syn = self.red.actividad()
        # descriptor
        self._pasos += 1
        self._cuenta[a] += 1
        z = int(np.argmax(o.tinte)) if o.tinte.any() else 3
        self._zona[z] += 1
        self._huidas += int(s.huida > 0.5)
        self._social += int(s.r_social != 0)
        self._bocados += int(o.gusto.any())
        self._spk += spk
        self._E += o.intero.E
        if self.registrar:
            self.hist.append((a, o.intero.E, s.r_total, self.delta, s.hambre, s.lp, s.huida,
                              s.p_dolor, s.p_malestar, spk, syn, s.relevancia, s.valencia, s.activacion,
                              self.K_actual, z))
        return Salida(int(a), int(spk), int(syn))

    def descriptor(self) -> np.ndarray:
        """Conducta de toda la vida, en 12 números en [0, 1] (para diversidad y novedad)."""
        n = max(self._pasos, 1)
        c = self._cuenta / n
        return np.concatenate([c, self._zona[:3] / n,
                               [self._huidas / n, self._bocados / n, min(self._spk / n / 20.0, 1.0)]])


def it_repro(ag: Agente, o: Observacion) -> float:
    """Control de aptitud directa: +1 cuando el cuerpo acaba de reproducirse (la energía cae de golpe
    por el costo de la cría; el agente no ve ningún contador del mundo)."""
    it = o.intero
    if ag.prev is not None and ag.prev.E - it.E > 0.3:
        return 1.0
    return 0.0
