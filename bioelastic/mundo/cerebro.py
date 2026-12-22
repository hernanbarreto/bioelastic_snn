"""Cerebro del agente: una red en tasas que anticipa el próximo símbolo con la regla de ráfagas en
valor esperado (H3c), y una compuerta que decide cuándo aprender.

Es un `AprendizTresFactores` (la misma interfaz que el aprendiz mínimo: percibir, aprender, actuar,
actividad) con dos agregados que el agente usa si existen: `predice` (su predicción del próximo
símbolo reemplaza a la tabla del modelo del mundo) y `resultado` (llega el símbolo anticipado, la
necesidad del momento y la energía).

Sustrato (README 6.2, banco de conjunciones, ronda 3): tasas. Entrada: la corriente sensorial
(fuente, símbolo actual y anterior, recuerdo y contexto); ocultas 32 y 32; salida de 4 grupos. En cada
paso, `percibir` calcula la predicción con la observación de ahora; si la compuerta abre, `resultado`
aprende con la observación anterior y el símbolo que llegó:

    salida:  p = clip(pb + amp h g (y - e)),  d = (p - pb) e / amp       (pb 0.5; H3c)
    ocultas: p = clip(pb + amp h (Y d_arriba)), d = (p - pb) e / amp,   h = gain (1 - e)
    W_l <- W_l + eta d_l e_{l-1}^T,  con retroalimentación fija al azar Y

Plasticidad: "completa" (todas las capas), "reservorio" (sólo la salida; las ocultas quedan al azar)
o "congelada" (nada; tampoco las lecturas).

Compuerta (el evento que habilita la plasticidad ocurre con probabilidad N):
  siempre               N = 1 en cada paso con objetivo
  deficit               N = hambre(E): el déficit de energía presente, en [0, 1]
  azar                  N = p_azar, fija
  alostatica            N = max(hambre(E), hambre(E + tau b)): el déficit presente o el que traería
                        el balance propio de energía b (media móvil de dE por paso) en tau pasos
  alostatica_sorpresa   N = min(1, alostatica + kappa err): además, la necesidad de información,
                        que crece con el error de anticipación reciente err (media móvil de 1 - p del
                        símbolo que llegó)
  alostatica_informacion
                        N = max(alostatica, N_inf): la necesidad de información manda mientras hay
                        mucho por aprender. N_inf = 1 en modo «aprender»; en modo «consolidado»,
                        min(1, kappa err). Con err (rápida, tau_error) y err_l (lenta, tau_lento):
                        aprender -> consolidado si err < theta y |err - err_l| < delta (error bajo y
                        estable); consolidado -> aprender si err > theta + delta o si
                        err - err_l > delta (error inesperado). Nace en «aprender»
con hambre(E) = clip(2 (E_eq - E) / E_eq, 0, 1), la misma de senales.py. Con periodo_critico P > 0,
cualquier compuerta queda abierta del todo (N = 1) en los primeros P pasos de la vida: el período
crítico del desarrollo (Hensch 2005); después actúa sin cambios.

Por defecto (README 6.2, necesidad 6, y 6.12): plasticidad completa, período crítico de 4 000 pasos
(la crianza del diseño de la etapa 4) y después la compuerta alostatica_informacion (g3) con theta
0.7, delta 0.05, tau_lento 1000, tau 1000 y kappa 0.5. Con 272 semillas nuevas cumple los 4 criterios
de salida de la etapa 4 contra aprender siempre: la misma vida y la misma anticipación con 23 % menos
de energía de aprender. g2 y g3 sin período crítico anticiparon peor (necesidad 4 y 5). Desde la
prueba formal de 6.12, la salida aprende en el dominio log-odds (salida="logodds"): en W4, con 272
semillas nuevas, anticipa 0.187 más, vuelve a anticipar tras reglas nuevas en 609 pasos contra
1 061 y vive 7 592 pasos más que la misma red con la salida de H3c. Desde la prueba formal de 6.14, la
plasticidad usa la velocidad propia por modo (modos=0.3) con la tasa 0.3: en W4, con 272 semillas
nuevas, anticipa 0.952 contra 0.830 y vive 9 986 pasos más que el default anterior (salida en log-odds
con la tasa 0.1, sin modos). Es el cerebro por defecto del agente.

Proyección ortogonal hebbiana (etapa 5, segunda prueba; proyeccion.py): con proyeccion = tau > 0, cada
capa plástica tiene un circuito lateral que aprende con la regla hebbiana generalizada el subespacio de
su entrada; la plasticidad usa la traza presináptica proyectada fuera del subespacio consolidado. La
captura (consolidar las neuronas laterales nuevas hasta la fracción tau de la energía) la disparan la
transición de g3 a «aprender» y la novedad sensorial. Los spikes laterales y las sinapsis laterales
que cambian se cobran.

Salida (README 3.9 y 6.12): salida="logodds" (por defecto), d = t - e en la salida, o "h3c", la regla
de arriba (el default hasta la prueba formal de 6.12); las ocultas no cambian.

Velocidad propia por modo (README 6.14; modos.py): con modos = eps > 0, cada capa plástica tiene el
circuito lateral de la proyección, que estima los modos de su entrada con la regla de Sanger, y la
plasticidad usa la traza con los modos fuertes frenados. Los spikes y las sinapsis laterales se cobran.

Capa rala fija (README 6.20; rala.py): con rala = N > 0, la entrada sensorial pasa por una expansión
fija a N unidades con k = rala_activas activas (inhibición global) antes de las ocultas; las ocultas y
la plasticidad ven el código ralo. Los spikes de las unidades activas se cobran en cada propagación.

Sueño (README 6.13, 6.18 y 6.23; dendritas/repaso.py): con sueno = {...} el cerebro tiene el hipocampo
generativo. Con "umbral" y "repasos_por_unidad", duerme por presión (6.18). Con "theta_on", duerme por
necesidad (6.23): cada n_sonda eventos de aprendizaje se sondea a sí mismo con muestras generadas, y
duerme si detecta el olvido de lo ausente (VigilanciaOlvido), con disparo de Schmitt y control de
realidad. Las sondas se cobran como aprender (spk_sonda); dormida, la traza de la velocidad por modo
no actualiza sus estadísticas y sus spikes laterales se cobran.

Energía (la cobra el mundo): spikes esperados con el conteo de net.spikes() en spikes, 10 e eventos
por unidad oculta o de salida y presentación (0.5 eventos por ms en 20 ms) y 3 pb spikes extra por
evento (25 e con pb 0.5), en percibir y en aprender; y cada sinapsis cambiada (red y lecturas).

Hipótesis C, la necesidad de saber mueve la acción (README 6.24; curiosidad = w > 0): la novedad de lo
que se percibe entra como premio intrínseco al error de TD del actor y del crítico, el alimento
epistémico. Cada línea sensorial lleva su habituación, la suma de su actividad en la vida, n_i (la
depresión de la sinapsis sensorial sobre el detector de novedad; Kakade y Dayan 2002, los conteos de
Bellemare et al. 2016 factorizados por línea). La novedad del percepto x es nu = sum_i x_i (1 + n_i)^-1/2
/ sum_i x_i, en [0, 1]: 1 al nacer y hacia 0 cuando todo lo que llega ya se conoce. Se mide antes de
habituar. Por necesidad: el premio es r_int = w N_exp nu, con N_exp = clip(-tau b / E_eq, 0, 1), donde b
es la media móvil del balance de energía por paso (la interocepción de g3) y tau la de g3: la necesidad
de saber crece cuando lo que se sabe no sostiene la vida y se apaga cuando la sostiene. Cada línea que
se habitúa en un paso es una sinapsis cambiada y se cobra.

Hipótesis D, predecir más lejos que el paso siguiente (README 6.24; prospectiva = (gamma_1, ...)): la
salida suma, por cada gamma_k, un grupo de 4 unidades que anticipa la ocupación futura descontada del
símbolo, P_k(x_t) ~ (1 - gamma_k) sum_j gamma_k^j onehot(s_{t+1+j}): la representación sucesora del
símbolo (Dayan 1993; Stachenfeld, Botvinick y Gershman 2017) con varias escalas de tiempo, como las
funciones de valor generales de Horde (Sutton et al. 2011) y los descuentos diversos de las neuronas de
dopamina (Masset et al. 2025). Cada grupo aprende por TD, en el dominio log-odds, con su propio objetivo
y = (1 - gamma_k) onehot(s_{t-1}) + gamma_k P_k(x_{t-1}), sin aviso del mundo, y su error baja a las
ocultas por la retroalimentación fija al azar, como el de la anticipación: las ocultas aprenden rasgos
que predicen lo que viene, no solo el próximo paso. Como el objetivo de x_{t-2} necesita la predicción de
x_{t-1}, el error de cada grupo llega con un paso de retraso: en el evento de plasticidad del paso t, el
cambio de cada sinapsis suma el término de la anticipación de x_{t-1} (como el default) y el de los
grupos prospectivos de x_{t-2}, con la actividad y la traza presináptica que dejó el evento del paso
anterior (una elegibilidad de dos pasos; sin evento en el paso anterior, solo la anticipación); cada
sinapsis se cobra una vez por evento. Los pesos de los grupos nuevos salen de su propio azar: con
prospectiva vacía la red es la del default, bit a bit. Las unidades nuevas disparan y se cobran.
"""
from __future__ import annotations

import numpy as np

from ..dendritas.modos import VelocidadPorModo
from ..dendritas.proyeccion import SPK_POR_UNIDAD as SPK_LATERAL
from ..dendritas.proyeccion import ProyeccionHebbiana
from ..dendritas.rala import CapaRala
from ..dendritas.rate import RateNet
from .aprendiz import AprendizTresFactores, _Plastica

PLASTICIDADES = ("completa", "reservorio", "congelada")
COMPUERTAS = ("siempre", "deficit", "azar", "alostatica", "alostatica_sorpresa", "alostatica_informacion")


SALIDAS = ("h3c", "logodds")


class _RedH3c(RateNet):
    """Red en tasas con H3c (la misma inicialización que rate.RateNet).

    salida="h3c": la salida aprende con la regla de ráfagas, d = (p - pb) e / amp. Con pb 0.5, amp
    0.125 y gain 4 el recorte no actúa en la salida, y d = gain e (1 - e) (t - e): exactamente menos el
    gradiente del error cuadrático (t - e)^2 / 2 respecto de la entrada sináptica z = W x + b.
    salida="logodds": d = t - e, el error en el dominio log-odds: menos el gradiente de la entropía
    cruzada binaria de cada unidad logística de salida, dividido por gain (README 3.9). Las ocultas no
    cambian."""

    def __init__(self, sizes, eta, seed, amp=0.125, salida="h3c"):
        super().__init__(sizes, mode="burst", eta=eta, seed=seed, pb=0.5, alpha=4.0)
        if salida not in SALIDAS:
            raise ValueError(f"salida {salida!r}: una de {SALIDAS}")
        self.amp, self.salida = amp, salida

    def deltas(self, e, target, mode=None):
        L, amp, pb = self.L, self.amp, self.pb
        d = [None] * (L + 1)
        if self.salida == "logodds":
            d[L] = (target - e[L]).astype(e[L].dtype)
        else:
            h = self.gain * (1 - e[L])
            p = np.clip(pb + amp * h * self.g * (target - e[L]), 0.0, 1.0)
            d[L] = (p - pb) * e[L] / amp
        for l in range(L - 1, 0, -1):
            h = self.gain * (1 - e[l])
            p = np.clip(pb + amp * h * (self.Y[l] @ d[l + 1]), 0.0, 1.0)
            d[l] = (p - pb) * e[l] / amp
        return d


class CerebroTasas(AprendizTresFactores):
    predice = True
    SPK_POR_UNIDAD = 10.0

    def __init__(self, n_entrada: int, n_acciones: int, genoma, rng: np.random.Generator,
                 plasticidad: str = "completa", compuerta: str = "alostatica_informacion", ocultas=(32, 32),
                 eta: float = 0.3, amp: float = 0.125, resolucion: float = 1e-6, semilla: int = 0,
                 escala_rasgos: float = 1.0, p_azar: float = 0.0, tau: float = 1000.0,
                 kappa: float = 0.5, tau_balance: float = 100.0, tau_error: float = 100.0,
                 sentidos=None, eps_pred: float = 0.05, theta: float = 0.7, delta: float = 0.05,
                 tau_lento: float = 1000.0, periodo_critico: int = 4000, proyeccion: float = 0.0,
                 salida: str = "logodds", modos: float = 0.3, sueno: dict | None = None, rala: int = 0,
                 rala_activas: int = 16, curiosidad: float = 0.0, prospectiva=()):
        if plasticidad not in PLASTICIDADES:
            raise ValueError(f"plasticidad {plasticidad!r}: una de {PLASTICIDADES}")
        if compuerta not in COMPUERTAS:
            raise ValueError(f"compuerta {compuerta!r}: una de {COMPUERTAS}")
        self.n_entrada = n_entrada
        self.n_acciones = n_acciones
        self.g = genoma
        self.rng = rng
        self.azar_evento = np.random.default_rng(semilla + 7919)
        self.plasticidad = plasticidad
        self.compuerta = compuerta
        self.p_azar = float(p_azar)
        self.tau = float(tau)
        self.kappa = float(kappa)
        self.a_bal = 1.0 / float(tau_balance)
        self.a_err = 1.0 / float(tau_error)
        self.a_lento = 1.0 / float(tau_lento)
        self.theta = float(theta)
        self.delta = float(delta)
        self.periodo_critico = int(periodo_critico)
        self.resolucion = resolucion
        self.escala_rasgos = escala_rasgos
        self.eps_pred = eps_pred
        self.sentidos = np.arange(n_entrada) if sentidos is None else np.asarray(sentidos)
        # capa rala fija (README 6.20; rala.py) entre la entrada sensorial y las ocultas, con rala = N > 0
        self.capa_rala = (CapaRala(len(self.sentidos), int(rala), int(rala_activas), semilla)
                          if rala and rala > 0 else None)
        n_red = self.capa_rala.N if self.capa_rala is not None else len(self.sentidos)
        self.red = _RedH3c([n_red, *ocultas, 4], eta=eta, seed=semilla, amp=amp, salida=salida)
        self.k_spk = self.SPK_POR_UNIDAD * (1 + 3 * self.red.pb)
        L = self.red.L
        # hipótesis D (README 6.24): grupos prospectivos de la salida, uno por gamma, con su propio azar
        # (la red común queda igual a la del default)
        self.gammas_p = tuple(float(x) for x in (prospectiva or ()))
        if any(not 0.0 < x < 1.0 for x in self.gammas_p):
            raise ValueError("prospectiva: cada gamma en (0, 1)")
        if self.gammas_p:
            if sueno or proyeccion > 0:
                raise ValueError("prospectiva no se combina con el sueño ni con la proyección")
            red = self.red
            rp = np.random.default_rng([semilla, 6230])
            n_ant, nk = red.sizes[L - 1], 4 * len(self.gammas_p)
            f32 = red.W[L].dtype
            red.W[L] = np.concatenate([red.W[L], (rp.standard_normal((nk, n_ant)) / np.sqrt(n_ant)).astype(f32)])
            red.b[L] = np.concatenate([red.b[L], np.zeros(nk, f32)])
            red.Y[L - 1] = np.concatenate([red.Y[L - 1], (rp.standard_normal((n_ant, nk)) / np.sqrt(n_ant)).astype(f32)],
                                          axis=1)
            red.sizes = list(red.sizes)
            red.sizes[L] = 4 + nk
        self._ev_ant = None        # (paso, actividad, trazas) de la muestra del último evento (D)
        self._s_ant = -1           # símbolo que llegó en el paso anterior y si su transición valía (D)
        self._valido_ant = False
        # hipótesis C (README 6.24): habituación de cada línea sensorial y premio intrínseco por necesidad
        self.w_cur = float(curiosidad)
        self.conteo = np.zeros(len(self.sentidos)) if self.w_cur > 0 else None
        self.novedad = 0.0
        self.r_int = 0.0
        self.capas = {"completa": list(range(1, L + 1)), "reservorio": [L], "congelada": []}[plasticidad]
        # etapa 5, segunda prueba: proyección ortogonal hebbiana (proyeccion.py) con tau = proyeccion > 0;
        # la captura la disparan la transición de g3 a «aprender» y la novedad sensorial
        self.ph = (ProyeccionHebbiana(self.red.sizes, self.capas, proyeccion, semilla)
                   if proyeccion > 0 and self.capas else None)
        # velocidad propia por modo, local (README 6.14; modos.py), con eps = modos > 0
        self.vm = (VelocidadPorModo(self.red.sizes, self.capas, modos, semilla)
                   if modos > 0 and self.capas else None)
        if self.vm is not None and self.ph is not None:
            raise ValueError("modos y proyeccion no se combinan en el cerebro")
        # etapa 5, octava prueba (README 6.18): sueño con repaso generativo (dendritas/repaso.py). El
        # hipocampo codifica y la presión crece solo en los eventos de aprendizaje, que abre la
        # necesidad; dormida, la red no actúa, no percibe ni aprende del mundo y repasa
        # repasos_por_paso muestras generadas por paso, que se cobran como aprender
        self.hip = self.presion = self.sn = None
        self.pendientes = 0
        self._chequeo = 0
        if sueno:
            from ..dendritas.repaso import Hipocampo, PresionSueno, SuenoPorNecesidad
            su = dict(sueno)
            # el hipocampo guarda y genera la entrada de la red: el código ralo si hay capa rala
            kw_hip = {x: su[x] for x in ("n_max", "n_min", "theta_ctx") if x in su}
            if "theta_on" in su:
                # etapa 5, novena prueba (README 6.23): el sueño lo dispara el olvido detectado
                self.sn = SuenoPorNecesidad(self.red.sizes[0], semilla, k=int(su.get("k", 12)),
                                            **{x: su[x] for x in ("n_sonda", "theta_on", "theta_off",
                                                                  "muestras", "max_ausentes", "n_ausente",
                                                                  "max_repasos", "chequeo", "margen_fiel")
                                               if x in su},
                                            **kw_hip)
                self.hip = self.sn.hip
            else:
                self.hip = Hipocampo(self.red.sizes[0], int(su.get("k", 12)), semilla, **kw_hip)
                self.presion = PresionSueno(float(su["umbral"]), float(su["repasos_por_unidad"]))
            self.repasos_por_paso = int(su.get("repasos_por_paso", 10))
        nf = n_entrada + int(sum(ocultas))
        self.nf = nf
        self.W_a = _Plastica(np.zeros((n_acciones, nf)))
        self.w_c = _Plastica(np.zeros((1, nf)))
        self.phi = np.zeros(nf)
        self.pi = np.ones(n_acciones) / n_acciones
        self.valor = 0.0
        self.pred = np.full(4, 0.25)
        self._x_prev = None
        self.h = np.zeros(sum(ocultas))      # actividad de las ocultas en la última percepción
        self._E_prev = None
        self.balance = 0.0          # media móvil de dE por paso (interocepción)
        self.error = 0.75           # media móvil del error de anticipación (azar con 4 símbolos)
        self.error_lento = 0.75     # la misma, lenta: el error esperado en este contexto
        self.aprendiendo = True     # modo de la necesidad de información (alostatica_informacion)
        self._spk = 0
        self._syn = 0
        self._T = np.eye(4, dtype=np.float32)
        self.cuenta = dict(spk_percibir=0.0, spk_aprender=0.0, syn_red=0.0, syn_lectura=0.0,
                           eventos=0, necesidad=0.0, compuerta=0.0, pasos=0, validos=0,
                           modo_aprender=0, capturas=0, syn_lateral=0.0, spk_lateral=0.0,
                           suenos=0, repasos=0, pasos_dormido=0, spk_sueno=0.0, syn_sueno=0.0,
                           spk_sonda=0.0, sondas=0, alarmas=0,
                           spk_rala_percibir=0.0, spk_rala_aprender=0.0, syn_novedad=0.0, r_int=0.0,
                           novedad=0.0, necesidad_explorar=0.0, eventos_prospectivos=0)

    # ------------------------------------------------------------------ compuerta
    def _hambre(self, E: float) -> float:
        E_eq = self.g.E_eq
        return float(np.clip(2.0 * (E_eq - E) / E_eq, 0.0, 1.0))

    def probabilidad_evento(self, necesidad: float, E: float | None = None) -> float:
        c = self.compuerta
        if c == "siempre" or 0 < self.cuenta["pasos"] <= self.periodo_critico:
            return 1.0
        if c == "azar":
            return self.p_azar
        if c == "deficit" or E is None:
            return float(np.clip(necesidad, 0.0, 1.0))
        N = max(self._hambre(E), self._hambre(E + self.tau * self.balance))
        if c == "alostatica_sorpresa":
            N = min(1.0, N + self.kappa * self.error)
        elif c == "alostatica_informacion":
            N = max(N, 1.0 if self.aprendiendo else min(1.0, self.kappa * self.error))
        return float(N)

    def resultado(self, simbolo: int, valido: bool, necesidad: float, E: float | None = None) -> None:
        """Llegó el símbolo que la presentación anterior debía anticipar (valido: la fuente es la
        misma); necesidad: hambre del momento; E: energía (interocepción)."""
        hubo = self._x_prev is not None and self.pendientes <= 0
        self._resultado(simbolo, valido, necesidad, E)
        # para los grupos prospectivos (D): el símbolo de este paso y si su transición valía
        self._s_ant = int(simbolo)
        self._valido_ant = bool(valido) and hubo

    def _resultado(self, simbolo: int, valido: bool, necesidad: float, E: float | None = None) -> None:
        self._spk = 0
        self._syn = 0
        c = self.cuenta
        c["pasos"] += 1
        c["necesidad"] += float(np.clip(necesidad, 0.0, 1.0))
        if E is not None:
            if self._E_prev is not None:
                self.balance += self.a_bal * ((E - self._E_prev) - self.balance)
            self._E_prev = E
        if self.pendientes > 0:
            self._dormir_paso()
            return
        if valido and self._x_prev is not None:
            err = 1.0 - float(self.pred[int(simbolo)])
            self.error += self.a_err * (err - self.error)
            self.error_lento += self.a_lento * (err - self.error_lento)
            dif = self.error - self.error_lento
            antes = self.aprendiendo
            if self.aprendiendo:
                self.aprendiendo = not (self.error < self.theta and abs(dif) < self.delta)
            else:
                self.aprendiendo = self.error > self.theta + self.delta or dif > self.delta
            c["modo_aprender"] += int(self.aprendiendo)
            if self.ph is not None:
                ph = self.ph
                rho = float(ph.novedad(ph.aumentar(self._x_prev[None]))[0])
                if ph.paso((not antes) and self.aprendiendo, rho):
                    # la captura fija las sinapsis de las neuronas laterales consolidadas
                    n = ph.capturar() * (self.red.sizes[0] + 1)
                    c["capturas"] += 1
                    c["syn_lateral"] += n
                    self._syn += n
        if not self.capas or not valido or self._x_prev is None:
            return
        c["validos"] += 1
        p = self.probabilidad_evento(necesidad, E)
        c["compuerta"] += p
        if p <= 0.0 or (p < 1.0 and self.azar_evento.random() >= p):
            return
        red = self.red
        e = red.forward(self._x_prev)
        s = self._spikes(e, "aprender")
        self._spk += s
        c["spk_aprender"] += s
        c["eventos"] += 1
        if self.sn is not None:
            self.sn.vigilia(self._x_prev[None].astype(np.float64), np.array([int(simbolo)]))
            self.hip.error_real([int(simbolo)], [1.0 - float(self.pred[int(simbolo)])])
        elif self.hip is not None:
            self.hip.observar(self._x_prev[None].astype(np.float64), np.array([int(simbolo)]))
            if self.presion.vigilia([1.0 - float(self.pred[int(simbolo)])]):
                self.pendientes = self.presion.dormir()
                if self.pendientes > 0:
                    c["suenos"] += 1
        L = red.L
        t1 = self._T[int(simbolo)]
        d2 = e2 = tr2 = None
        if self.gammas_p:
            # la anticipación de x_{t-1} (los grupos prospectivos sin error: su objetivo todavía no se
            # conoce) y, con un paso de retraso, los grupos prospectivos de x_{t-2}, con la predicción
            # fresca de x_{t-1} como continuación (TD en el dominio log-odds). x_{t-2} es la muestra del
            # evento del paso anterior: su actividad y su traza quedaron en la elegibilidad
            t1 = np.concatenate([t1, e[L][4:]]).astype(e[L].dtype)
            ev = self._ev_ant
            if ev is not None and ev[0] == c["pasos"] - 1 and self._valido_ant and self._s_ant >= 0:
                e2, tr2 = ev[1], ev[2]
                y2 = [e2[L][:4]]
                for k, gk in enumerate(self.gammas_p):
                    y2.append((1.0 - gk) * self._T[self._s_ant] + gk * e[L][4 + 4 * k:8 + 4 * k])
                d2 = red.deltas(e2, np.concatenate(y2).astype(e[L].dtype))
                c["eventos_prospectivos"] += 1
            self._ev_ant = (c["pasos"], e, {})
        d = red.deltas(e, t1)
        ph = self.ph
        vm = self.vm
        cambio = 0.0
        for l in self.capas:
            if vm is not None:
                ci = vm.circ[l]
                s0, h0 = ci.spk_laterales, ci.syn_hebb
                Xp = vm.traza(l, vm.aumentar(e[l - 1][None]))
                u = (red.eta * np.outer(d[l], Xp[0])).astype(red.W[l].dtype)
                if self.gammas_p:
                    if d2 is not None:
                        u = u + (red.eta * np.outer(d2[l], tr2[l])).astype(red.W[l].dtype)
                    self._ev_ant[2][l] = Xp[0]
                dW, db = u[:, :-1], u[:, -1]
                Xa = Xh = MX = None
                s1 = int(round(ci.spk_laterales - s0))
                self._spk += s1
                c["spk_aprender"] += s1
                c["spk_lateral"] += s1
                self._syn += ci.syn_hebb - h0
                c["syn_lateral"] += ci.syn_hebb - h0
            elif ph is None or not len(ph.circ[l].M):
                dW = (red.eta * np.outer(d[l], e[l - 1])).astype(red.W[l].dtype)
                db = (red.eta * d[l]).astype(red.b[l].dtype)
                if d2 is not None:
                    dW = dW + (red.eta * np.outer(d2[l], e2[l - 1])).astype(red.W[l].dtype)
                    db = db + (red.eta * d2[l]).astype(red.b[l].dtype)
                Xa = Xh = MX = None
            else:
                Xa = ph.aumentar(e[l - 1][None])
                Xh, MX = ph.circ[l].proyectar(Xa)
                u = (red.eta * np.outer(d[l], Xh[0])).astype(red.W[l].dtype)
                dW, db = u[:, :-1], u[:, -1]
            m = np.abs(dW) >= self.resolucion
            n = int(m.sum())
            if self.sn is not None:
                # cambio sináptico relativo de la capa (descriptivo: la presión de homeostasis sináptica)
                cambio += float(np.sqrt(((dW * m).astype(np.float64) ** 2).sum()) /
                                (np.sqrt((red.W[l].astype(np.float64) ** 2).sum()) + 1e-12))
            red.W[l] += dW * m
            red.b[l] += db
            self._syn += n
            c["syn_red"] += n
            if ph is not None:
                ci = ph.circ[l]
                if Xa is None:
                    Xa = Xh = ph.aumentar(e[l - 1][None])
                s0, h0 = ci.spk_laterales, ci.syn_hebb
                ci.observar(Xa, Xh, MX, aprende=not self.aprendiendo)
                s1 = int(round(ci.spk_laterales - s0))
                self._spk += s1
                c["spk_aprender"] += s1
                c["spk_lateral"] += s1
                self._syn += ci.syn_hebb - h0
                c["syn_lateral"] += ci.syn_hebb - h0
        if self.sn is not None and self.sn.vig.vigilia(1, cambio):
            # sueño por necesidad (README 6.23): la sonda del olvido; si hace falta, se duerme ya
            c["sondas"] += 1
            if self.sn.vig.sondear(self.hip, self._error_sonda):
                c["alarmas"] += 1
                c["suenos"] += 1
                self.sn.suenos += 1
                self.pendientes = self.sn.vig.max_repasos
                self._chequeo = 0

    def _error_sonda(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Sonda del sueño por necesidad: error de anticipación 1 - p(y) de la corteza sobre muestras
        generadas, sin plasticidad, con la normalización de la predicción. Sus spikes se cobran como
        aprender y se anotan en spk_sonda."""
        err = np.empty(len(y))
        for j, (x, t) in enumerate(zip(np.asarray(X, np.float32), y)):
            e = self.red.forward(x)
            s = self._spikes(e, "aprender")
            self._spk += s
            self.cuenta["spk_aprender"] += s
            self.cuenta["spk_sonda"] += s
            o = e[-1].astype(np.float64)
            err[j] = 1.0 - (o[int(t)] + self.eps_pred) / (o.sum() + 4 * self.eps_pred)
        return err

    @property
    def durmiendo(self) -> bool:
        return self.pendientes > 0

    def _dormir_paso(self) -> None:
        """Un paso de sueño: hasta repasos_por_paso muestras generadas por el hipocampo, con el
        símbolo de la asamblea como enseñanza del apical de salida y la misma plasticidad; sin
        entrada sensorial ni detectores. Los spikes y las sinapsis se cobran como aprender."""
        c = self.cuenta
        c["pasos_dormido"] += 1
        m = min(self.repasos_por_paso, self.pendientes)
        g = self.sn.generar(m) if self.sn is not None else self.hip.generar(m)
        if g is None:
            self.pendientes = 0
            return
        Xg, yg = g
        red = self.red
        errores = []
        for x, y in zip(Xg.astype(np.float32), yg):
            e = red.forward(x)
            sp = self._spikes(e, "aprender")
            o = e[-1].astype(np.float64)
            errores.append(1.0 - float((o[int(y)] + self.eps_pred) / (o.sum() + 4 * self.eps_pred)))
            d = red.deltas(e, self._T[int(y)])
            n_syn = 0
            for l in self.capas:
                dW = (red.eta * np.outer(d[l], e[l - 1])).astype(red.W[l].dtype)
                db = (red.eta * d[l]).astype(red.b[l].dtype)
                vm = getattr(self, "vm", None)
                if vm is not None:
                    # la traza de la velocidad por modo, sin actualizar sus estadísticas: dormida, la
                    # red no observa. Los spikes laterales de la traza se cobran
                    s0 = vm.spk_sin_observar
                    Xp = vm.traza(l, vm.aumentar(e[l - 1][None]), observar=False)
                    s1 = int(round(vm.spk_sin_observar - s0))
                    sp += s1
                    c["spk_lateral"] += s1
                    u = (red.eta * np.outer(d[l], Xp[0])).astype(red.W[l].dtype)
                    dW, db = u[:, :-1], u[:, -1]
                elif self.ph is not None and len(self.ph.circ[l].M):
                    Xh, _ = self.ph.circ[l].proyectar(self.ph.aumentar(e[l - 1][None]))
                    u = (red.eta * np.outer(d[l], Xh[0])).astype(red.W[l].dtype)
                    dW, db = u[:, :-1], u[:, -1]
                mk = np.abs(dW) >= self.resolucion
                n_syn += int(mk.sum())
                red.W[l] += dW * mk
                red.b[l] += db
            self._spk += sp
            self._syn += n_syn
            c["spk_aprender"] += sp
            c["syn_red"] += n_syn
            c["spk_sueno"] += sp
            c["syn_sueno"] += n_syn
        self.hip.repaso_error(errores)
        c["repasos"] += m
        self.pendientes -= m
        if self.sn is not None:
            self.sn.repasos += m
            vig = self.sn.vig
            self._chequeo += m
            if self.pendientes <= 0:
                # tope de repasos: si la necesidad sigue en el nivel de disparo, se habitúa
                vig.rechequear(self._error_sonda)
                vig.habituar()
            elif self._chequeo >= vig.chequeo:
                self._chequeo = 0
                if vig.rechequear(self._error_sonda):
                    self.pendientes = 0    # histéresis: la necesidad bajó a theta_off
        if self.pendientes <= 0:
            self.pendientes = 0
            self._x_prev = None        # al despertar, la percepción anterior al sueño no se enseña

    # ------------------------------------------------------------------ interfaz
    def _spikes(self, e, donde: str | None = None) -> int:
        """Spikes de una propagación: ocultas y salida, y las unidades activas de la capa rala (e[0]
        es su código cuando hay capa rala), que se anotan también aparte en spk_rala_<donde>."""
        s = float(sum(x.sum() for x in e[1:]))
        if self.capa_rala is not None and donde is not None:
            r = float(e[0].sum())
            self.cuenta[f"spk_rala_{donde}"] += self.k_spk * r
            s += r
        return int(round(self.k_spk * s))

    def prediccion(self) -> np.ndarray:
        return self.pred

    def percibir(self, x: np.ndarray, ctx: np.ndarray) -> float:
        if self.pendientes > 0:          # dormida: sin percepción
            self._x_prev = None
            return self.valor
        xr = np.clip(np.asarray(x, np.float32)[self.sentidos], 0.0, 1.0)
        if self.conteo is not None:
            # hipótesis C: novedad del percepto antes de habituar; cada línea activa se habitúa
            a = xr.astype(np.float64)
            sa = float(a.sum())
            self.novedad = float((a / np.sqrt(1.0 + self.conteo)).sum() / sa) if sa > 0 else 0.0
            self.conteo += a
            n = int(np.count_nonzero(a))
            self._syn += n
            self.cuenta["syn_novedad"] += n
            self.cuenta["novedad"] += self.novedad
        if self.capa_rala is not None:
            xr = self.capa_rala(xr)
        e = self.red.forward(xr)
        s = self._spikes(e, "percibir")
        self._spk += s
        self.cuenta["spk_percibir"] += s
        self._x_prev = xr
        y = e[-1][:4].astype(np.float64)
        self.pred = (y + self.eps_pred) / (y.sum() + 4 * self.eps_pred)
        h = np.concatenate([e[l] for l in range(1, self.red.L)]).astype(np.float64)
        xn = x / (np.linalg.norm(x) + 1e-9)
        self.h = h
        self.phi = np.concatenate([3.0 * xn, self.escala_rasgos * h])
        self.valor = float(self.w_c.w[0] @ self.phi)
        return self.valor

    def _aplicar(self, M: _Plastica, d: np.ndarray):
        if self.plasticidad == "congelada":
            return
        m = np.abs(d) >= self.resolucion
        n = int(m.sum())
        if n:
            M.w += d * m
            self._syn += n
            self.cuenta["syn_lectura"] += n

    def aprender(self, delta: float, ganancia: float) -> None:
        if self.pendientes > 0:          # dormida: el actor y el crítico no aprenden
            return
        g = self.g
        if self.w_cur > 0:
            # hipótesis C: el premio intrínseco por la novedad del percepto, por necesidad
            n_exp = float(np.clip(-self.tau * self.balance / self.g.E_eq, 0.0, 1.0))
            self.r_int = self.w_cur * n_exp * self.novedad
            delta = float(delta) + self.r_int
            self.cuenta["r_int"] += self.r_int
            self.cuenta["necesidad_explorar"] += n_exp
        delta = float(np.clip(delta, -5.0, 5.0))
        if delta == 0.0:
            return
        k = ganancia * delta / (1.0 + float(self.phi @ self.phi))
        self._aplicar(self.w_c, g.eta_critico * k * self.w_c.eleg)
        self._aplicar(self.W_a, g.eta_actor * k * self.W_a.eleg)

    def actuar(self, sesgo: np.ndarray, temperatura: float) -> int:
        if self.pendientes > 0:          # dormida: espera (acción 0), sin trazas de elegibilidad
            return 0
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
