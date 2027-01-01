"""El agente: una sola red con todas las señales internas encendidas a la vez.

Recibe una `Observacion`, fabrica sus señales internas, calcula el tercer factor
(delta = r_total + gamma V(t) - V(t-1)), lo entrega al aprendiz, y elige un acto mezclando lo
aprendido con los reflejos innatos (ir a donde hay pago, apostar por déficit, rechazo, parálisis,
huida, guardar y reorganizar). El contenido de la apuesta sale de la memoria explícita si tiene la
transición, y si no del modelo del mundo (plástico). Devuelve una `Salida` con el acto, la
respuesta y el gasto contado.

No tiene referencia al mundo ni a sus recursos, ni importa nada que toque archivos, red o reloj.
"""
from __future__ import annotations

import numpy as np

from .aprendiz import AprendizLIF
from .cerebro import CerebroTasas
from .genoma import Genoma
from .mundo import Observacion, Salida
from .repaso_despierto import MemoriaReciente
from .senales import (K_REF, Curiosidad, Emocion, Homeostasis, Insula, Logro, Novedad, Pavlov,
                      Senales)
from .vitales import N_FIRMAS


def n_entrada(K: int) -> int:
    return 5 * K + 4 * 4 + 4 + 1 + 2 + N_FIRMAS + 2 + N_FIRMAS + 5 + 7 + 2 + 2 + 1


def indices_sentidos(K: int) -> np.ndarray:
    """Posiciones de la corriente sensorial en la entrada (`_entrada`): fuente atendida, símbolo
    actual y anterior, recuerdo de la memoria explícita y contexto. Es lo que la corteza sensorial
    del cerebro que predice (cerebro.py) recibe y aprende a anticipar; la interocepción, las ofertas
    y el resto llegan al actor y al crítico."""
    return np.r_[0:K + 12, 5 * K + 27:5 * K + 29]


class Agente:
    def __init__(self, genoma: Genoma | None = None, semilla: int = 0, K: int = 7, n_oculta: int = 64,
                 recompensa: str = "interna", congelado: bool = False, registrar: bool = False,
                 aprendiz=None, curiosidad: str = "progreso", tendencia: float = 0.0, logro: dict | None = None):
        """recompensa: 'interna' (señales de los recursos) o 'aptitud' (control de Singh, Lewis y
        Barto: +1 por cada reproducción; los reflejos innatos siguen).
        congelado: control de Baldwin; ninguna plasticidad en vida (pesos, ínsula, Pavlov, modelo).
        aprendiz: None (por defecto) es el cerebro en tasas que anticipa (cerebro.py: plasticidad
        completa, período crítico, compuerta g3, salida en log-odds y velocidad por modo; README 6.2.9,
        6.12 y 6.14); "minimo" es el
        aprendiz LIF mínimo con la tabla de pares del modelo del mundo, con el que se midieron las
        fases 1 a 4 y que queda como techo descriptivo; o una fábrica (n_entrada, n_acciones,
        genoma, rng) -> AprendizTresFactores.
        curiosidad: 'progreso' (Oudeyer) o 'error' (diagnóstico: premia el error crudo; es el
        reemplazo que cae en el televisor con estática).
        logro: None (default), lo que diga el cerebro, o los argumentos de senales.Logro, el resultado como premio (README 6.42).
        tendencia: 0 (default) o tau_u > 0, la temperatura por la tendencia de la utilidad de
        `Emocion` (README 6.23)."""
        self.genoma = genoma or Genoma.defecto()
        g = self.genoma.valores()
        if congelado:
            g = g.con(eta_actor=0.0, eta_critico=0.0, eta_oculta=0.0, hebb=0.0, eta_insula=0.0,
                      eta_pavlov=0.0, eta_extincion=0.0, eta_pred=0.0)
        self.g = g
        self.K = K
        self.n_acc = K + 4
        self.A_APOSTAR, self.A_GUARDAR, self.A_REORG = K + 1, K + 2, K + 3
        self.rng = np.random.default_rng(semilla)
        self.n_in = n_entrada(K)
        if aprendiz is None:
            self.red = CerebroTasas(self.n_in, self.n_acc, g, self.rng,
                                    plasticidad="congelada" if congelado else "completa",
                                    semilla=semilla, sentidos=indices_sentidos(K),
                                    **(dict(explorar=0.0, silencio=False, sustento=False) if congelado else {}))
        elif aprendiz == "minimo":
            self.red = AprendizLIF(self.n_in, self.n_acc, g, self.rng, n_oculta=n_oculta, congelado=congelado)
        else:
            self.red = aprendiz(self.n_in, self.n_acc, g, self.rng)
        # un cerebro que predice (cerebro.py) reemplaza a la tabla del modelo del mundo: su
        # predicción del próximo símbolo da el contenido y la confianza de la apuesta y el progreso
        # de aprendizaje; recibe el símbolo que llegó y la necesidad en `resultado`
        self.predice = bool(getattr(self.red, "predice", False))
        # repaso despierto (README 6.25): la memoria reciente la guarda el mundo, no el cerebro
        self.memoria = MemoriaReciente.para(self.red)
        self._pred = np.full(4, 0.25)
        self._k_prev = -1
        self.homeo = Homeostasis(g)
        self.insula = Insula(g)
        self.pavlov = Pavlov(g)
        self.curio = Curiosidad(g, K)
        self.novedad = Novedad()
        self.emo = Emocion(g, tendencia=tendencia)
        logro = None if recompensa == "aptitud" else logro or getattr(self.red, "logro", None)      # el control premia solo la aptitud
        self.logro = Logro(self.red.precios, **logro) if logro else None
        self.recompensa = recompensa
        self.modo_curiosidad = curiosidad
        self.prev = None
        self.V_prev = None
        self.exp_prev = 0.0
        self.integ = 0.0
        self.gusto_traza = np.zeros(N_FIRMAS)
        self.firma_vista = np.full(K, -1)     # última firma recibida de cada fuente (memoria propia)
        self.K_actual = 0.0
        self._apuesta = None       # respuesta de la última apuesta (para saber si fue correcta)
        # teorema del valor marginal (Charnov 1976; Hayden, Pearson y Platt 2011): ingreso reciente
        # en cada fuente frente al ingreso medio del ambiente; se deja la fuente que rinde menos
        self.tasa = np.full(K, np.nan)
        self.tasa_global = 0.0
        self.visita = 0
        self._S_m, self._S_v = 0.5, 0.25
        self.accion = 0
        self.delta = 0.0
        self.x = np.zeros(self.n_in)
        self.s = Senales()
        self.registrar = registrar
        self.hist: list = []
        # descriptor de conducta (para medir desarrollo abierto)
        self._cuenta = np.zeros(5)
        self._atencion = np.zeros(K)
        self._pagante = 0
        self._huidas = 0
        self._ocup = 0.0
        self._spk = 0
        self._pasos = 0

    # ------------------------------------------------------------------ señales
    def _senales(self, o: Observacion, k: int, prev_s: int, sim: int) -> Senales:
        g = self.g
        s = Senales()
        it = o.intero
        ctx = o.contexto
        if self.prev is None:
            self.prev = it
        r_h, D = self.homeo.r(self.prev, it)
        s.D = D
        s.hambre = float(np.clip(2.0 * (g.E_eq - it.E) / g.E_eq, 0.0, 1.0))
        # dos escalas: predicción al recibir el acuse y corrección al liquidarse el pago
        # el acuse trae la firma; el símbolo que llega dice en el acto si la respuesta fue correcta.
        # Sólo una respuesta correcta puede cobrarse: la ínsula predice (y aprende) el pago de una
        # transacción correcta con esa firma. Sin esto, los errores propios devalúan la fuente real.
        r_rap = 0.0
        ingreso = 0.0
        if o.gusto.any():
            f_id = int(np.argmax(o.gusto))
            self.firma_vista[k] = f_id
            self.K_actual = self.insula.K(self.insula.rasgos(f_id, o.senal, ctx))
            if self._apuesta is not None and self._apuesta == sim:
                f = self.insula.rasgos(f_id, o.senal, ctx)
                kk = self.insula.probar(f)
                D0 = self.homeo.D(it.E, it.ocupacion, it.C)
                r_rap = min(D0 - self.homeo.D(it.E + kk, it.ocupacion, it.C), D0)
                ingreso = max(kk, 0.0)
        # ingreso de este paso en la fuente atendida (lo que la ínsula predice de lo cobrado)
        if np.isnan(self.tasa[k]):
            self.tasa[k] = self.tasa_global
        self.tasa[k] += (ingreso - self.tasa[k]) / 30.0
        self.tasa_global += (ingreso - self.tasa_global) / 300.0
        pK, real = self.insula.absorber(it.absorbido)
        p = self.prev
        Dp = self.homeo.D(p.E, p.ocupacion, p.C)
        r_abs_real = Dp - self.homeo.D(p.E + real, p.ocupacion, p.C)
        r_abs_pred = Dp - self.homeo.D(p.E + pK, p.ocupacion, p.C)
        s.r_homeo = r_h - r_abs_real
        s.r_rapida = r_rap
        s.r_correccion = r_abs_real - r_abs_pred
        self.insula.cultura(o.aliento, g.w_cultura)
        # amenaza innata: integrador de la expansión de la alarma hasta un umbral
        dexp = max(0.0, o.expansion - self.exp_prev)
        self.exp_prev = o.expansion
        self.integ = g.huida_fuga * self.integ + dexp
        s.expansion = dexp
        s.integrador = self.integ
        thr = self.emo.umbral(g.huida_umbral)
        s.huida = float(1.0 / (1.0 + np.exp(-(self.integ - thr) / 0.02)))
        s.r_amenaza = -g.w_amenaza * dexp * 5.0
        # Pavlov: malestar y dolor
        self.gusto_traza = 0.5 * self.gusto_traza + o.gusto
        z = np.concatenate([np.minimum(self.gusto_traza, 1.0), o.senal, ctx])
        us = np.array([min(it.malestar * 3.0, 1.0), min(it.dolor / 0.1, 1.0)])
        # la relevancia del propio evento (dolor, cambio brusco de los recursos) abre la plasticidad
        # en el mismo paso: aprendizaje en un ensayo
        S_ev = g.s_amenaza * (us[1] + self.integ) + g.s_r * abs(g.g_recompensa * r_h)
        z_ev = (S_ev - self._S_m) / (np.sqrt(self._S_v) + 0.05)
        gan_pav = 1.0 + g.g_relevancia * min(1.0, max(0.0, z_ev - self.emo.umbral(g.s_umbral)) / 4.0)
        P = self.pavlov.paso(z, ctx, us, gan_pav)
        s.p_malestar, s.p_dolor = float(P[0]), float(P[1])
        # curiosidad: progreso de aprendizaje de la fuente atendida (del cerebro, si predice)
        lp, err = self.curio.paso(k, prev_s, sim, self._pred if self.predice else None)
        s.lp, s.error_pred = lp, err
        # las motivaciones no homeostáticas compiten con el déficit: con hambre pesan menos
        saciedad = 1.0 - s.hambre
        s.r_lp = g.w_lp * saciedad * (lp if self.modo_curiosidad == "progreso" else 0.2 * err)
        s.r_social = g.w_social * saciedad * float(o.otros[k])
        if self.recompensa == "aptitud":
            s.r_total = 1.0 if (self.prev.E - it.E > 0.3) else 0.0
        else:
            s.r_total = g.g_recompensa * (s.r_homeo + s.r_rapida + s.r_correccion) + s.r_amenaza + \
                s.r_lp + s.r_social
        if self.logro is not None:
            s.r_total = self.logro.paso(it.E, *self.red.actividad(), s.r_total)
            self.red.bien = max(self.logro.u, 0.0)
        clave = (k, prev_s, sim, int(np.argmax(o.gusto)) if o.gusto.any() else -1,
                 int(o.senal @ [1, 2]), int(ctx[1]))
        s.novedad = self.novedad(clave)
        s.relevancia = g.s_r * abs(s.r_total) + g.s_amenaza * (self.integ + s.p_dolor) + g.s_novedad * s.novedad
        # relevante = inusual para esta vida: z de S contra su media y dispersión lentas (lo que
        # pasa a diario, como cada cobro, no abre la ventana de consolidación)
        z = (s.relevancia - self._S_m) / (np.sqrt(self._S_v) + 0.05)
        s.exceso = max(0.0, z - self.emo.umbral(g.s_umbral)) / 4.0
        self._S_v += ((s.relevancia - self._S_m) ** 2 - self._S_v) / 500.0
        self._S_m += (s.relevancia - self._S_m) / 500.0
        self.emo.paso(s.r_total, abs(s.r_total) + 5 * self.integ + s.p_dolor + s.p_malestar + 30 * it.malestar)
        s.valencia, s.activacion = self.emo.v, self.emo.a
        s.temperatura = self.emo.temperatura()
        s.ganancia = self.emo.ganancia()
        self.prev = it
        return s

    def _entrada(self, o: Observacion, s: Senales, k: int, pred: np.ndarray) -> np.ndarray:
        it = o.intero
        cE = np.exp(-((it.E - np.linspace(0, 1, 5)) / 0.15) ** 2)
        intero = np.array([it.ocupacion, min(it.C * 3, 1), min(it.pendiente * 5, 1), min(it.dolor * 10, 1),
                           min(it.malestar * 30, 1), s.hambre, float(o.recuerdo.any())])
        aten = np.array([o.formato[k], o.ofertas[k], float(pred.max()), float(o.recuerdo.any())])
        return np.concatenate([o.fuente, o.simbolo, o.previo, o.recuerdo, pred, o.formato, o.ofertas,
                               o.alarma, o.otros, aten, [o.expansion], o.senal,
                               np.minimum(self.gusto_traza, 1.0), o.contexto, o.aliento, cE, intero,
                               [s.valencia * 5, s.activacion], [s.p_malestar, s.p_dolor], [1.0]])

    def _sesgo(self, o: Observacion, s: Senales, k: int) -> np.ndarray:
        """Reflejos innatos: no se aprenden; su fuerza es genética."""
        g = self.g
        K = self.K
        b = np.zeros(self.n_acc)
        # palatabilidad de cada fuente: pago que predice la ínsula para la firma vista allí, menos el
        # malestar que esa firma predice (el giro hedónico de la aversión condicionada); sin firma
        # conocida, el valor innato
        ins = self.insula
        pal = np.full(K, ins.w[0] / K_REF)
        for j in range(K):
            f = int(self.firma_vista[j])
            if f >= 0:
                pal[j] = ins.K(ins.rasgos(f, o.senal, o.contexto)) / K_REF - \
                    0.5 * g.innato_rechazo * self.pavlov.malestar_de_firma(f, o.contexto)
        pal_k = self.K_actual / K_REF if self.gusto_traza.max() > 0.2 else pal[k]
        # ir (o quedarse) donde hay pago a la vista y valor esperado, proporcional al déficit
        ol = o.ofertas * o.formato * np.clip(0.5 + pal, 0.0, 2.0)
        if ol.max() > 0:
            b[1:K + 1] += g.innato_aprox * s.hambre * (ol - ol.mean()) / ol.max()
        b[1 + k] += g.innato_inercia
        # valor marginal: con déficit, tras un rato en una fuente que rinde menos que el ambiente, irse
        if self.tasa_global > 0:
            peor = max(0.0, 1.0 - self.tasa[k] / self.tasa_global)
            b[1 + k] -= (g.innato_inercia + g.innato_aprox) * s.hambre * min(1.0, self.visita / 20.0) * peor
        # apostar: fuente con formato pagante y pago a la vista, por déficit y valor de su firma;
        # sólo se responde lo que se sabe (confianza de la memoria o del modelo del mundo)
        aqui = o.formato[k] * float(o.ofertas[k] > 0)
        conf = 1.0 if o.recuerdo.any() else max(0.0, (float(self._pred.max()) - 0.25) / 0.75)
        b[self.A_APOSTAR] += g.innato_ingesta * s.hambre * aqui * conf * np.clip(0.5 + pal_k, -2.0, 2.0)
        # rechazo (aversión condicionada) y parálisis (miedo condicionado)
        b[self.A_APOSTAR] -= g.innato_rechazo * s.p_malestar
        b[0] += g.innato_paralisis * s.p_dolor
        b[self.A_APOSTAR] -= g.innato_paralisis * s.p_dolor
        # memoria: guardar lo que falta en fuentes pagantes; reorganizar al pasar el equilibrio
        oc = o.intero.ocupacion
        b[self.A_GUARDAR] += g.innato_guardar * o.formato[k] * (1.0 - float(o.recuerdo.any())) * \
            max(0.0, 1.0 - oc / g.M_eq)
        b[self.A_REORG] += g.innato_reorg * max(0.0, oc - g.M_eq) * 4.0 - 1.0
        # huida: cambiar a una fuente sin alarma
        if s.huida > 0.01:
            lejos = 1.0 - o.alarma * 3.0
            lejos[k] = -1.0
            b[1:K + 1] += g.huida_fuerza * s.huida * lejos
            b[0] -= g.huida_fuerza * s.huida
            b[self.A_APOSTAR] -= g.huida_fuerza * s.huida
        return b

    # ------------------------------------------------------------------ paso
    def paso(self, o: Observacion) -> Salida:
        k = int(np.argmax(o.fuente))
        sim = int(np.argmax(o.simbolo))
        prev_s = int(np.argmax(o.previo))
        u0 = self.curio.actualizaciones
        s = self._senales(o, k, prev_s, sim)
        if self.predice:
            x = self._entrada(o, s, k, np.zeros(4))
            if self.red.invierte:
                it, antes = o.intero, self.red.suspenso
                E0 = it.E if self.red._E_prev is None else self.red._E_prev
                self.red.mira_gasto(x, it.E)
                D = lambda E: self.homeo.D(E, it.ocupacion, it.C)  # noqa: E731
                s.r_total += self.g.g_recompensa * ((D(E0 + antes) - D(it.E + self.red.suspenso)) - (D(E0) - D(it.E)))     # lo gastado que va a volver todavía no duele
            self.red.resultado(sim, k == self._k_prev, s.hambre, E=o.intero.E)
            self.x = x
            V = self.red.percibir(x, o.contexto)
            pred = self.red.prediccion()
            self._k_prev = k
        else:
            pred = self.curio.prediccion(k, prev_s, sim)
            x = self._entrada(o, s, k, pred)
            self.x = x
            V = self.red.percibir(x, o.contexto)
        self._pred = pred
        if self.V_prev is not None:
            self.delta = s.r_total + getattr(self.red, "gamma", self.g.gamma) * V - self.V_prev
            self.red.aprender(self.delta, s.ganancia)
        self.V_prev = V
        if self.memoria is not None:
            self.memoria.tras_aprender(self.red, x, s.r_total, s.ganancia)
        sesgo = self._sesgo(o, s, k)
        a = self.red.actuar(sesgo, s.temperatura)
        if self.memoria is not None:
            self.memoria.tras_actuar(x, sesgo, s.temperatura, a)
        if o.recuerdo.any():
            resp = int(np.argmax(o.recuerdo))
        else:
            mx = np.flatnonzero(pred >= pred.max() - 1e-12)
            resp = int(mx[0] if len(mx) == 1 else mx[int(self.rng.integers(len(mx)))])
        self.visita = self.visita + 1 if (a == 1 + k or a == 0 or a > self.K) else 0
        self.accion = a
        self._apuesta = resp if a == self.A_APOSTAR else None
        self.s = s
        spk, syn = self.red.actividad()
        syn += self.curio.actualizaciones - u0
        # descriptor
        self._pasos += 1
        grupo = 0 if a == 0 else (1 if a <= self.K else a - self.K + 1)
        self._cuenta[grupo] += 1
        self._atencion[k] += 1
        self._pagante += int(o.formato[k] > 0)
        self._huidas += int(s.huida > 0.5)
        self._ocup += o.intero.ocupacion
        self._spk += spk
        if self.registrar:
            self.hist.append((a, o.intero.E, s.r_total, self.delta, s.hambre, s.lp, s.huida,
                              s.p_dolor, s.p_malestar, spk, syn, s.relevancia, s.valencia, s.activacion,
                              self.K_actual, k, o.intero.ocupacion, o.intero.C, s.error_pred))
        return Salida(int(a), resp, int(spk), int(syn))

    def descriptor(self) -> np.ndarray:
        """Conducta de toda la vida, en 10 números en [0, 1] (para diversidad y novedad)."""
        n = max(self._pasos, 1)
        p = self._atencion / n
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(self.K))
        return np.concatenate([self._cuenta / n,
                               [self._pagante / n, ent, self._huidas / n, self._ocup / n,
                                min(self._spk / n / 20.0, 1.0)]])
