"""Área sensorial con campos receptivos locales (un nivel de la jerarquía cortical).

Entrada y salida son *láminas* (alto, ancho, canales) de fuerzas de spike en [0, 1].
Para una imagen los ejes son espacio; para audio, tiempo x frecuencia.

Microcircuito (simplificación del canónico):
  lámina 4    células simples: cada posición compara su parche local con un
              diccionario elástico de rasgos (coseno = potencial final de una IF).
              El diccionario se comparte entre posiciones (todas las columnas del
              área aprenden la misma estadística), lo que da equivarianza a traslación.
  láminas 2/3 inhibición lateral (k-WTA entre rasgos en cada posición) y células
              complejas (máximo sobre un vecindario): tolerancia a desplazamientos.
              Su salida es la proyección feedforward al área siguiente.

Aprendizaje no supervisado y online: cada rasgo se mueve hacia los parches que gana
(STDP promediado sobre la lámina, con tasa que decae con el uso) y un parche que
ningún rasgo reconoce crea un rasgo nuevo. Un rasgo que no se reutiliza en su
período crítico muere y su lugar queda libre.

A diferencia de `ElasticLayer`, aquí la latencia de salida se calcula desde el
potencial final (no desde el cruce exacto del umbral): es lo que permite resolver
toda la lámina con un producto de matrices.

Error local (opcional, `local=dict(...)` y `n_classes`): el área tiene su propio lector
de clase (lámina 5/6 local) que aprende con la regla de 3 factores sobre su propio
código, y le devuelve a cada célula compleja activa un error dendrítico
g = U^T (objetivo - p). Cada rasgo se mueve hacia (g > 0) o se aleja de (g < 0) el parche
que lo hizo ganar en su vecindario: tres factores (presináptico = parche, postsináptico =
ganadora del pooling, modulador = error local). El error nunca cruza de un área a otra
(no hay backprop entre áreas; es el esquema de clasificadores locales de Nøkland y
Eidnes 2019 y Mostafa et al. 2018). Con `feedback="random"` el lector local es fijo y
aleatorio y no aprende.

Predicción descendente (opcional, `predictive=dict(...)`; apagada por defecto): el área
aprende pesos generativos G (uno por rasgo, con la forma de su campo receptivo) que predicen
su lámina de entrada a partir de su propio código, como en la codificación predictiva de Rao y
Ballard (1999). Cada célula compleja activa proyecta c * G_f sobre el parche de la célula
simple que ganó su pooling (los "switches" del pooling); las predicciones se suman. El residuo
R = entrada - predicción lo calcula la lámina inferior, y G aprende con la regla delta sobre
ese residuo (presináptico = célula compleja de arriba, postsináptico = residuo de la unidad de
abajo): dG_f = lr * sum_q c_q R_q / max(sum_q c_q^2, 1). `pe` es la fracción de la energía
de la entrada que la predicción no explica.

WTA blando (`soft=dict(eta, tau, q, R, power, anti, birth)`; SoftHebb, Journé et al. 2023,
arXiv 2209.11883; el área visual de la red por defecto): la competencia dura (k rasgos por
posición sobre un piso fijo) se reemplaza por el código «triángulo» de Coates, Lee y Ng (2011):
u = W x (el parche sin normalizar), menos la media de u entre los rasgos vivos de esa posición,
rectificado y elevado a `power`. Es un código graduado y denso (pasa ~la mitad de los rasgos).
El diccionario aprende con la regla de Hebb de WTA blando: y = softmax(u / tau) entre los rasgos
de cada posición, el signo de y se invierte para todos menos el que más responde (`anti`), y
dW_k = eta_k * sum_p y_pk (x_p - u_pk W_k), con el paso dividido por su máximo absoluto y
eta_k = eta * |r_k - 1|^q, r_k = |W_k| (W = gn * Ŵ, con Ŵ de norma 1 en `W` y la norma en `gn`).
Un rasgo nace con norma `R` (joven y plástico) y se estabiliza al converger a norma 1: es un
período crítico por rasgo. Con `birth="random"` nace con sinapsis al azar en vez de copiar el
parche novedoso: copiados de los parches, sin blanqueo, los rasgos repiten la componente de baja
frecuencia (Coates et al. 2011: k-means sin blanqueo) y el triángulo sobre ese diccionario pierde
contra uno aleatorio (criba f10c). El error local no toca este diccionario: sólo aprende el lector
local del área. La neurogénesis por novedad y la poda siguen igual.

Criba f10c (CIFAR-10, 5 000 imágenes, una pasada, ridge 2000 / val 1000, sonda V1 / V2):
  k-WTA aprendido (red de antes)                     0.462 / 0.422
  + pooling 4x4/2 con solapamiento                   0.464 / 0.429
  + triángulo y BN, diccionario aprendido por STDP   0.399 / 0.384
  + triángulo y BN, diccionario aleatorio fijo        0.513 / 0.536
  + triángulo y BN, aprendido con WTA blando          0.536 / 0.554 (nace vacío y crece)

Período crítico (opcional, `critical=N`): después de N láminas el diccionario del área deja
de cambiar (ni STDP, ni error local sobre los rasgos, ni nacimientos, ni poda) y sólo sigue
aprendiendo su lector local. Con períodos escalonados (V1 cierra antes que V2) cada área
aprende sobre una entrada que ya no se mueve.

Consolidación con reapertura (opcional, `consolidate=dict(...)`): la plasticidad del
diccionario es una ganancia phi en [floor, 1] que multiplica la tasa de STDP, la del error
local sobre los rasgos y el cupo de nacimientos (el lector local aprende siempre). La decide
una señal medida, el error de cuantización del área e = 1 - coseno medio del mejor rasgo en
cada parche (o `pe` con signal="pe"), con dos medias móviles (rápida y lenta):
  rápida < lenta * (1 - improve)   el diccionario todavía reduce el error (más que `eps`
                                   en valor absoluto): phi se mantiene
  dentro de la banda               ya no mejora: phi decae con constante tau_close hasta
                                   `floor` (plasticidad adulta, nunca cero)
  rápida > lenta * (1 + open)      error sostenido por encima de su media: phi vuelve a 1
                                   (reapertura, tipo noradrenalina) y `reopened` avisa
También reabre si el lector local del área empieza a fallar de golpe: la probabilidad que le
da a la clase correcta cae `err_open` por debajo de su media lenta (sorpresa de resultado).
Un área no cierra mientras la de abajo siga abierta (`hold`), y si la de abajo reabre, la de
arriba también (su entrada cambió): lo coordina `Cortex`.

Predicción contrastiva local (opcional, `clapp=dict(lr, lr_pred, margin)`; CLAPP, Illing et
al. 2021, de la familia de Greedy InfoMax y LPL): el área aprende pesos laterales P que
predicen el código de la célula compleja de abajo (q + una fila) desde el de q,
u = z_{q'}^T P c_q. Pares de la misma imagen son positivos (y = +1); como negativos se usa
la predicción dendrítica que dejó la imagen anterior (tras una «sacada», y = -1). Con la
bisagra max(0, margin - y u) activa:
  dP    = lr_pred * y * z c^T                               (Hebb con compuerta)
  dW_j  = lr * y * (P c)_j * (x̂_j - a_j W_j)                (pre, post, predicción dendrítica
                                                            y un factor difundido y)
y lo simétrico para las células de contexto con P^T z (sólo en los positivos). El objetivo
no se satisface copiando la entrada: pide rasgos que el vecindario pueda predecir y que
distingan una imagen de otra.

Regla de traza (opcional, `trace=dict(lr, decay)`; Földiák 1991): cada célula compleja
guarda una traza de su actividad en las vistas anteriores de la misma secuencia (micro-
sacadas sobre una imagen). Un rasgo que estuvo activo en q aprende también del parche que
mejor le responde ahora en el vecindario 3x3 de q: dW_f ∝ traza * (x̂ - W_f). Así las vistas
transformadas de lo mismo quedan en el mismo rasgo (invariancia por continuidad temporal).
`reset_trace()` marca el comienzo de otra secuencia.

Pesos no negativos (opcional, `nonneg=True`; apagado por defecto): después de cada
aprendizaje del diccionario, los rasgos con algún peso negativo se proyectan a W >= 0 y se
renormalizan, la misma restricción que la ElasticLayer aplica en su anti-STDP (una sinapsis
excitatoria no cambia de signo). Sin ella, el error local que aleja un rasgo de parches no
negativos le crea pesos negativos sobre el soporte de la entrada; con el tiempo el rasgo
queda bajo el piso en todas partes, deja de activarse (y de aprender) y, con el diccionario
lleno, la poda no lo libera: en CIFAR-10 con 45 000 imágenes el V2 por defecto termina con
código nulo (diagnóstico f7g).

Reciclado de rasgos silenciosos (opcional, `recycle=N`; apagado por defecto): en el
mantenimiento muere también todo rasgo que lleva N láminas sin activarse en ninguna posición,
aunque sea viejo y haya ganado mucho. Su lugar queda libre y la neurogénesis vuelve. Sin esto
la poda sólo libera rasgos jóvenes y, con el diccionario lleno, un rasgo muerto lo ocupa para
siempre (en el diagnóstico f7g, reciclar con N = 1000 frenó el colapso de V2).

Lectura decorrelacionada (`decor=dict(eta, every, rate, warm)`): las lecturas lineales (el lector
local y la proyección de Cortex) no leen el código tal cual sino y_p = R (c_p - mu) / s en cada
posición p, con R una matriz lateral entre los canales del área (compartida entre posiciones)
que aprende en línea a blanquearlos, R <- R + eta (I - <y y^T>) R (Dalm et al. 2024, por parche
en capas convolucionales; inhibición lateral anti-Hebbiana, Földiák 1990). La regla delta de
una lectura converge lento cuando su entrada está correlacionada (LeCun et al. 1998): sobre el
código triángulo, denso, la lectura en línea de una pasada pierde lo que una ridge sí encuentra
(Fashion, V1: ridge 0.867, lectura centrada 0.866, decorrelacionada 0.889; f10l). Cada canal
se centra y se escala por su desvío antes de R (un canal recién nacido entra sin mezcla). Lo que sube
al área siguiente sigue siendo el código.

Pooling con solapamiento (`pool_stride`, `pool_pad`): ventanas de `pool` con paso
`pool_stride` y relleno `pool_pad` (el relleno no cuenta para el máximo). SoftHebb usa 4x4 con
paso 2; con el triángulo, contra 2x2 sin solapamiento: +5.0 / +6.3 en la criba f10c.

Entrada estandarizada por canal (`bn=dict(tau, eps)`; en el área visual por defecto): antes de
cortar los parches, cada canal de la lámina de entrada se centra y se escala con su media y su
varianza móviles (sobre posiciones e imágenes, constante `tau`), como el BatchNorm que SoftHebb
pone antes de cada capa (sin BN, V2 pierde 4.1 puntos en la criba f10c). Sobre un código
graduado y denso de abajo, todos los parches comparten
una componente común: sin centrar, el mejor rasgo de V2 da coseno 0.91 en la mediana, ningún
parche es novedoso y V2 no crece (35 rasgos de 1024 en Fashion). Qué posiciones tienen señal se
decide sobre la entrada cruda: centrado, el fondo vacío sería un mismo vector -mu/sd en todas
partes y cualquier rasgo lo explicaría. Las estadísticas se actualizan
sólo al aprender (evaluar no cambia el área). Con entrada centrada el diccionario tiene pesos con
signo: no se combina con `nonneg`.

Plasticidad dirigida por el error de predicción (opcional, dentro de `predictive`):
  modulate  exponente b: la tasa del diccionario (STDP y error local) se multiplica por
            g = clip((s / s_media)^b, gain_min, gain_max), donde s es la sorpresa (por defecto
            `pe` del área) y s_media su media móvil (constante `tau`). Mucho error: más
            aprendizaje; poco error: estabilidad.
  neuro     exponente de la misma ganancia sobre la neurogénesis: el número de rasgos que
            pueden nacer en el paso es recruit_per_step * g (con acarreo), y los candidatos se
            ordenan por la energía del residuo en su parche en vez de por la del parche.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .readout import Readout


def _pair(x):
    return (int(x), int(x)) if np.isscalar(x) else (int(x[0]), int(x[1]))


def _segment_sum(keys: np.ndarray, rows: np.ndarray, weights: np.ndarray | None = None):
    """Suma (ponderada) de filas por clave: (claves únicas, sumas). Equivale a `np.add.at`
    sobre un arreglo de ceros, pero como producto disperso (mucho más rápido)."""
    u, inv = np.unique(keys, return_inverse=True)
    w = np.ones(len(keys), dtype=np.float32) if weights is None else weights.astype(np.float32)
    S = sparse.csr_matrix((w, (inv, np.arange(len(keys)))), shape=(len(u), len(keys)))
    return u, np.asarray(S @ rows, dtype=np.float32)


class FeatureArea:
    def __init__(self, in_shape, *, rf=5, stride=1, pool=2, max_features: int = 64,
                 theta: float = 0.8, floor: float = 0.5, k: int = 2, lr: float = 0.2,
                 lr_min: float = 0.002, lr_half: float = 20.0, min_energy: float = 0.2,
                 recruit_per_step: int = 2, probation: int = 2000, survival_hits: int = 5,
                 maintain_every: int = 500, neurogenesis: bool = True,
                 local: dict | None = None, n_classes: int = 0, seed: int = 0,
                 predictive: dict | None = None, lateral: dict | None = None,
                 support: int = 0, passthrough: bool = False, trace: dict | None = None,
                 soft: dict | None = None, critical: int = 0, consolidate: dict | None = None,
                 clapp: dict | None = None, nonneg: bool = False, recycle: int = 0,
                 bn: dict | None = None, pool_stride=None, pool_pad: int = 0,
                 decor: dict | None = None):
        H, W, C = (int(v) for v in in_shape)
        self.in_shape = (H, W, C)
        self.rf = _pair(rf); self.stride = _pair(stride); self.pool = _pair(pool)
        self.pool_stride = self.pool if pool_stride is None else _pair(pool_stride)
        self.pool_pad = int(pool_pad)
        self._overlap = self.pool_stride != self.pool or self.pool_pad > 0
        if self.pool_pad >= min(self.pool):
            raise ValueError("pool_pad debe ser menor que el tamaño del pooling")
        self.oh = (H - self.rf[0]) // self.stride[0] + 1
        self.ow = (W - self.rf[1]) // self.stride[1] + 1
        if self._overlap:                                         # pooling con solapamiento y relleno
            self.ph = (self.oh + 2 * self.pool_pad - self.pool[0]) // self.pool_stride[0] + 1
            self.pw = (self.ow + 2 * self.pool_pad - self.pool[1]) // self.pool_stride[1] + 1
        else:
            self.ph = self.oh // self.pool[0]; self.pw = self.ow // self.pool[1]
        if min(self.ph, self.pw) < 1:
            raise ValueError(f"lámina {in_shape} demasiado chica para rf={rf}, pool={pool}")
        self.F = int(max_features)
        self.passthrough = bool(passthrough)  # además, la entrada agrupada (células complejas de abajo)
        self.Fo = self.F + (C if self.passthrough else 0)          # canales de salida
        self.out_shape = (self.ph, self.pw, self.Fo)
        self.D = self.rf[0] * self.rf[1] * C
        self.theta = float(theta); self.floor = float(floor); self.k = int(k)
        self.lr = float(lr); self.lr_min = float(lr_min); self.lr_half = float(lr_half)
        self.min_energy = float(min_energy)
        self.recruit_per_step = int(recruit_per_step)
        self.probation = int(probation); self.survival_hits = int(survival_hits)
        self.maintain_every = int(maintain_every)
        self.neurogenesis = bool(neurogenesis)   # False: no nacen rasgos nuevos
        self.critical = int(critical)    # > 0: período crítico; después el diccionario no cambia
        self.nonneg = bool(nonneg)       # W >= 0 (ver docstring del módulo)
        self.projected = 0               # rasgos proyectados a W >= 0
        self.recycle = int(recycle)      # > 0: muere el rasgo que pasa tantas láminas en silencio
        self.recycled = 0
        self.last_on = np.zeros(self.F, dtype=np.int64) if self.recycle else None

        self.W = np.zeros((self.F, self.D), dtype=np.float32)     # diccionario (lámina 4)
        self.S = int(support)            # > 0: cada rasgo es una conjunción de S aferentes
        if self.S:
            if self.floor < 0.0:
                raise ValueError("support requiere floor >= 0")
            self.M = np.zeros((self.F, self.D), dtype=bool)       # soporte de cada rasgo
            self.Si = np.zeros((self.F, self.S), dtype=np.int32)  # sus índices (para productos dispersos)
            self.Sv = np.zeros((self.F, self.S), dtype=bool)      # cuáles de esos índices valen
            self._den = None
        self.alive = np.zeros(self.F, dtype=bool)
        self.wins = np.zeros(self.F, dtype=np.int64)
        self.born = np.zeros(self.F, dtype=np.int64)
        self.n = 0                       # marca de agua: rasgos alguna vez usados
        self.free: list[int] = []        # lugares de rasgos muertos
        self.t = 0
        self.created = 0; self.pruned = 0; self.grown = 0
        self.plastic = True
        self.on_reuse = None             # hook(f): el lugar f pasa a significar otra cosa

        ys = np.arange(self.oh) * self.stride[0]; xs = np.arange(self.ow) * self.stride[1]
        base = (ys[:, None] * W + xs[None, :]).ravel()
        off = (np.arange(self.rf[0])[:, None] * W + np.arange(self.rf[1])[None, :]).ravel()
        self._gather = base[:, None] + off[None, :]               # (P, rf_h*rf_w)
        self._cache = None

        # posición (en la lámina de células simples) de cada desplazamiento dentro del pooling
        a, b = self.pool
        sa, sb = self.pool_stride; pp = self.pool_pad
        qy, qx = np.meshgrid(np.arange(self.ph) * sa - pp, np.arange(self.pw) * sb - pp, indexing="ij")
        my, mx = np.divmod(np.arange(a * b), b)
        # el relleno se recorta al borde: la posición repetida ya está en la ventana (mismo máximo)
        yy = np.clip(qy[:, :, None] + my, 0, self.oh - 1); xx = np.clip(qx[:, :, None] + mx, 0, self.ow - 1)
        self._pool_pos = (yy * self.ow + xx).reshape(-1, a * b)
        if self.passthrough:                                      # entradas que ve cada célula compleja
            self._pass_idx = np.stack([np.unique(self._gather[pp].ravel()) for pp in self._pool_pos])

        self.con = None; self.phi = 1.0; self.hold = False; self.reopened = False; self.reopens = 0
        if consolidate:
            spec = dict(tau_fast=200.0, tau_slow=1000.0, tau_close=1000.0, floor=0.02, open=0.3,
                        improve=0.02, eps=0.002, warmup=300, signal="match", err_open=0.15)
            unknown = set(consolidate) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `consolidate` desconocidas: {sorted(unknown)}")
            spec.update(consolidate)
            if spec["signal"] not in ("match", "pe"):
                raise ValueError(f"signal desconocida: {spec['signal']}")
            self.con = spec
            self._e_fast = 0.0; self._e_slow = 0.0; self._con_n = 0; self._cdebt = 0.0
            self._m_fast = 0.0; self._m_slow = 0.0; self._m_n = 0; self._lmiss = None

        self.cl = None
        if clapp:
            spec = dict(lr=0.02, lr_pred=0.05, margin=1.0)
            unknown = set(clapp) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `clapp` desconocidas: {sorted(unknown)}")
            spec.update(clapp)
            if self.ph < 2:
                raise ValueError("clapp necesita al menos dos filas de células complejas")
            self.cl = spec
            self.Pp = np.zeros((self.F, self.F), dtype=np.float32)   # predicción lateral q -> q + fila
            self._cl_prev = None                                     # (contexto, predicción) anteriores
            self.cl_loss = 0.0

        self.bn = None; self._bnx = None
        if bn is not None:
            spec = dict(tau=1000.0, eps=1e-4)
            unknown = set(bn) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `bn` desconocidas: {sorted(unknown)}")
            spec.update(bn)
            if nonneg or self.S or passthrough:
                raise ValueError("bn no se combina con nonneg, support ni passthrough")
            self.bn = spec
            self.bn_mu = np.zeros(C, dtype=np.float32)
            self.bn_m2 = np.ones(C, dtype=np.float32)            # media móvil de x^2
            self.bn_n = 0

        self.dec = None
        if decor is not None:
            spec = dict(eta=1e-3, every=0, rate=1e-3, warm=50)
            unknown = set(decor) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `decor` desconocidas: {sorted(unknown)}")
            spec.update(decor)
            if not spec["every"]:                                 # costo F^3 por actualización
                spec["every"] = 1 if self.Fo <= 256 else 8
            self.dec = spec
            self.Rd = np.eye(self.Fo, dtype=np.float32)
            self.dmu = np.zeros(self.Fo, dtype=np.float32)
            self.dvar = np.zeros(self.Fo, dtype=np.float32)
            self._dsc = np.zeros(self.Fo, dtype=np.float32); self._dn = 0
            self._dacc = np.zeros((self.Fo, self.Fo), dtype=np.float32); self._dk = 0

        self.soft = None; self.gn = None
        if soft is not None:
            spec = dict(eta=0.08, tau=1.0, q=0.5, R=25.0, power=1.0, anti=True, birth="random")
            unknown = set(soft) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `soft` desconocidas: {sorted(unknown)}")
            spec.update(soft)
            if self.floor < 0.0 or lateral or support:
                raise ValueError("soft no se combina con floor < 0, lateral ni support")
            if spec["birth"] not in ("random", "smooth", "patch"):
                raise ValueError(f"birth desconocido: {spec['birth']}")
            self.soft = spec
            self.gn = np.ones(self.F, dtype=np.float32)             # norma de cada rasgo (W = gn * Ŵ)
            self._soft_rng = np.random.default_rng(seed + 4242)

        # regla de traza: vecindario 3x3 de cada célula compleja (en células simples)
        self.tr = None
        if trace:
            spec = dict(lr=0.05, decay=0.5)
            unknown = set(trace) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `trace` desconocidas: {sorted(unknown)}")
            spec.update(trace)
            self.tr = spec
            self._trace = np.zeros((self.ph * self.pw, self.F), dtype=np.float32)
            nb = []
            for qy_ in range(self.ph):
                for qx_ in range(self.pw):
                    cells = [self._pool_pos[yy * self.pw + xx]
                             for yy in range(max(qy_ - 1, 0), min(qy_ + 2, self.ph))
                             for xx in range(max(qx_ - 1, 0), min(qx_ + 2, self.pw))]
                    nb.append(np.concatenate(cells))
            width = max(len(c) for c in nb)                       # se rellena repitiendo (bordes)
            self._tr_nb = np.stack([np.resize(c, width) for c in nb])

        # error local: lector de clase propio del área
        self.local = None
        if local and n_classes:
            spec = dict(lr=0.02, lr_readout=0.5, temperature=0.25, feedback="sym", residual=False,
                        grow=0)
            spec.update(local)
            self.local = spec
            n_out = self.ph * self.pw * self.Fo
            self.clf = Readout(int(n_classes), capacity=n_out, consolidation=0.0,
                               lr=float(spec["lr_readout"]), temperature=float(spec["temperature"]))
            self.clf.n = n_out
            if spec["feedback"] == "random":
                rng = np.random.default_rng(seed)
                self.clf.W[:] = rng.standard_normal(self.clf.W.shape).astype(np.float32)
            elif spec["feedback"] != "sym":
                raise ValueError(f"feedback desconocido: {spec['feedback']}")
        self.local_hits = 0; self.local_seen = 0
        self._lerr = None                # (¿falló el lector local?, error por célula compleja)

        # predicción descendente: pesos generativos del área sobre su entrada
        self.pc = None
        self._x = None; self._pred = None; self._pinfo = None
        self.pe = float("nan"); self.gain = 1.0; self.pe_parts = (float("nan"), float("nan"))
        if predictive:
            spec = dict(lr=0.1, init=0.0, modulate=0.0, neuro=0.0, tau=500.0, warmup=100,
                        gain_min=0.25, gain_max=4.0, dict_res=0.0)
            unknown = set(predictive) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `predictive` desconocidas: {sorted(unknown)}")
            spec.update(predictive)
            self.pc = spec
            self.G = np.zeros((self.F, self.D), dtype=np.float32)
            self.sur_avg = 0.0; self.sur_n = 0               # media móvil de la sorpresa
            self.gain_avg = 1.0; self._rdebt = 0.0
            self.pred_macs = 0

        # inhibición lateral plástica anti-Hebbiana entre rasgos (Földiák 1990)
        self.lat = None; self._lat_y = None
        if lateral:
            spec = dict(lr=0.05, cand=2, tau=1000.0, vmax=1.0, homeo=0.0)
            unknown = set(lateral) - set(spec)
            if unknown:
                raise ValueError(f"opciones de `lateral` desconocidas: {sorted(unknown)}")
            spec.update(lateral)
            self.lat = spec
            self.V = np.zeros((self.F, self.F), dtype=np.float32)   # inhibición j <- k (>= 0)
            self.lat_m = np.zeros(self.F, dtype=np.float32)         # actividad media por posición
            self.lat_n = 0
            self.lat_b = np.zeros(self.F, dtype=np.float32)         # umbral adaptativo (Földiák)

    # ------------------------------------------------------------------ pase
    def encode(self, X: np.ndarray) -> np.ndarray:
        """Lámina de entrada (H, W, C) -> código disperso (ph, pw, F).

        Las posiciones sin energía suficiente (`valid` falso) dan código nulo: la
        competencia, el umbral y el pooling se calculan sólo sobre las válidas. El
        producto con el diccionario se hace completo, como siempre: un producto sobre un
        subconjunto de filas puede cambiar los bits del resultado según la ruta de BLAS.
        """
        H, W, C = self.in_shape
        P = self.oh * self.ow
        if self.lat is not None:
            self._lat_y = None
        Xs = np.asarray(X, dtype=np.float32).reshape(H * W, C)
        raw = None
        if self.bn is not None:                                   # entrada estandarizada por canal
            raw = Xs[self._gather].reshape(P, self.D)             # (la validez, sobre la cruda)
            m = Xs.mean(axis=0); m2 = (Xs * Xs).mean(axis=0)
            self._bnx = (m, m2)
            mu, sq = (self.bn_mu, self.bn_m2) if self.bn_n else (m, m2)
            sd = np.sqrt(np.maximum(sq - mu * mu, 0.0) + np.float32(self.bn["eps"]))
            Xs = (Xs - mu) / sd
        Pm = Xs[self._gather].reshape(P, self.D)
        norms = np.sqrt(np.einsum("pd,pd->p", Pm, Pm))
        mx = float(norms.max())
        if raw is None:
            valid = norms >= max(self.min_energy * mx, 1e-6)
        else:                                                     # sin señal abajo, sin código
            rn = np.sqrt(np.einsum("pd,pd->p", raw, raw))
            valid = (rn >= max(self.min_energy * float(rn.max()), 1e-6)) & (norms > 1e-6)
        vr = np.flatnonzero(valid)
        n = self.n
        act = None; arg = None
        code = np.zeros(self.out_shape, dtype=np.float32)
        if n and mx > 0 and self.S:                               # conjunciones: coseno sobre el soporte
            Si = self.Si[:n]; Sv = self.Sv[:n]                    # CSR directo desde el soporte: sin
            ptr = np.arange(0, n * self.S + 1, self.S)            # recorrer el diccionario denso
            wv = np.where(Sv, self.W[np.arange(n)[:, None], Si], np.float32(0.0)).astype(np.float32)
            Ws = sparse.csr_matrix((wv.ravel(), Si.ravel(), ptr), shape=(n, self.D))
            Ms = sparse.csr_matrix((Sv.astype(np.float32).ravel(), Si.ravel(), ptr), shape=(n, self.D))
            num = np.asarray((Ws @ Pm[vr].T).T, dtype=np.float32)
            den = np.sqrt(np.asarray((Ms @ (Pm[vr] * Pm[vr]).T).T, dtype=np.float32))
            self._den = np.zeros((P, n), dtype=np.float32); self._den[vr] = den
            full = None; rows = vr
            act = a_rows = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
        elif n and mx > 0:
            full = Pm @ self.W[:n].T
            rows = vr
        if n and mx > 0:
            if self.S:
                pass
            elif self.floor < 0.0:                                # el código no es nulo fuera de `valid`
                full /= np.maximum(norms, 1e-6)[:, None]
                full[~valid] = 0.0
                rows = np.arange(P); a_rows = full; act = full[vr]
            else:
                act = a_rows = full[vr] / np.maximum(norms[vr], 1e-6)[:, None]
            gain = np.float32(1.0 / (1.0 - self.floor))
            if self.soft is not None:                             # triángulo sobre u = W x
                live = self.alive[:n]
                u = a_rows * (norms[rows][:, None] * self.gn[:n])
                out = u - u[:, live].mean(axis=1, keepdims=True) if live.any() else np.zeros_like(u)
                np.maximum(out, 0.0, out=out)
                out[:, ~live] = 0.0
                if self.soft["power"] != 1.0:
                    out = out ** np.float32(self.soft["power"])
            elif self.floor >= 0.0:                               # mismas operaciones, sin temporales
                if self.lat is not None and n > self.k:           # inhibición lateral plástica
                    out = self._lateral(a_rows, gain)
                else:
                    out = a_rows - np.float32(self.floor)
                    np.maximum(out, 0.0, out=out)
                    out *= gain
                if n > self.k and self.lat is None:               # inhibición lateral: k rasgos por posición
                    kth = np.partition(a_rows, n - self.k, axis=1)[:, n - self.k]
                    out[~(a_rows >= kth[:, None])] = 0.0          # (perdedoras: max(0 - floor, 0) = 0)
            if self.soft is not None or self.floor >= 0.0:
                pass
            else:
                out = a_rows
                if n > self.k:
                    kth = np.partition(a_rows, n - self.k, axis=1)[:, n - self.k]
                    out = np.where(a_rows >= kth[:, None], a_rows, 0.0)
                out = np.maximum(out - self.floor, 0.0) * gain
            if len(rows) < P:
                sheet = np.zeros((P, n), dtype=np.float32)
                sheet[rows] = out
            else:
                sheet = out
            ph, pw = self.ph, self.pw; a, b = self.pool
            if self._overlap:                                     # ventanas solapadas: por índice
                o = sheet[self._pool_pos]                         # (ph*pw, a*b, n)
                arg = o.argmax(axis=1)
                code[:, :, :n] = np.take_along_axis(o, arg[:, None, :], axis=1).reshape(ph, pw, n)
            elif self.local is None and self.pc is None and self.tr is None and self.cl is None:
                o = sheet.reshape(self.oh, self.ow, n)[:ph * a, :pw * b].reshape(ph, a, pw * b * n)
                code[:, :, :n] = o.max(axis=1).reshape(ph, pw, b, n).max(axis=2)   # células complejas
            else:                                                 # se recuerda qué célula simple ganó
                o = sheet.reshape(self.oh, self.ow, n)[:ph * a, :pw * b].reshape(ph, a, pw, b, n)
                o = o.transpose(0, 2, 1, 3, 4).reshape(ph * pw, a * b, n)
                arg = o.argmax(axis=1)                            # (ph*pw, n)
                code[:, :, :n] = np.take_along_axis(o, arg[:, None, :], axis=1).reshape(ph, pw, n)
        if self.passthrough:                                      # máximo de la entrada en el campo de cada compleja
            code[:, :, self.F:] = np.asarray(X, dtype=np.float32).reshape(H * W, C)[self._pass_idx] \
                .max(axis=1).reshape(self.ph, self.pw, C)
        self._cache = (Pm, norms, vr, act, arg, code)
        if self.pc is not None:
            self._x = np.asarray(X, dtype=np.float32).reshape(H * W, C)
            self._pred = None
        return code

    def _lateral(self, a: np.ndarray, gain) -> np.ndarray:
        """k-WTA con inhibición lateral aprendida: entre las `cand`*k candidatas de cada
        posición, cada una recibe -sum_k V[j, k] y_k de las demás (y = actividad antes de la
        inhibición) y ganan las k con más potencial inhibido. Los rasgos que suelen
        dispararse juntos se inhiben y la posición se describe con rasgos distintos."""
        n = a.shape[1]; k = self.k
        if self.lat["homeo"] > 0.0:                               # umbral adaptativo por rasgo
            a = a - self.lat_b[:n]
        ck = min(n, max(k + 1, int(self.lat["cand"] * k)))
        cand = np.argpartition(-a, ck - 1, axis=1)[:, :ck]
        ac = np.take_along_axis(a, cand, axis=1)
        fl = np.float32(self.floor)
        yc = np.maximum(ac - fl, 0.0) * gain
        Vs = self.V[cand[:, :, None], cand[:, None, :]]           # (posiciones, ck, ck)
        a2 = ac - np.einsum("pjk,pk->pj", Vs, yc)
        win = np.argpartition(-a2, k - 1, axis=1)[:, :k]
        wi = np.take_along_axis(cand, win, axis=1)
        wv = np.maximum(np.take_along_axis(a2, win, axis=1) - fl, 0.0) * gain
        out = np.zeros_like(a)
        np.put_along_axis(out, wi, wv.astype(np.float32), axis=1)
        self._lat_y = out
        return out

    def _learn_lateral(self):
        """Regla anti-Hebbiana: dV_jk = lr * mean_p (y_j - <y_j>) y_k, V >= 0, sin
        autoinhibición. Dos rasgos que se activan juntos más de lo esperado se inhiben más;
        los que no, menos (la inhibición se desarma)."""
        Y = self._lat_y
        if Y is None or not len(Y):
            return
        n = Y.shape[1]
        P = np.float32(len(Y))
        Ys = sparse.csr_matrix(Y)
        co = np.asarray((Ys.T @ Ys).todense(), dtype=np.float32)
        ysum = np.asarray(Ys.sum(axis=0), dtype=np.float32).ravel()
        self.lat_n += 1
        m = self.lat_m[:n]
        m += (ysum / P - m) / np.float32(min(self.lat_n, self.lat["tau"]))
        dV = (co - np.outer(m, ysum)) / P
        V = self.V[:n, :n]
        V += np.float32(self.lat["lr"]) * dV
        np.clip(V, 0.0, np.float32(self.lat["vmax"]), out=V)
        np.fill_diagonal(V, 0.0)
        if self.lat["homeo"] > 0.0:                               # cada rasgo tiende a la tasa k/n
            rate = np.asarray((Ys > 0).sum(axis=0), dtype=np.float32).ravel() / P
            alive = self.alive[:n]
            target = np.float32(self.k / max(int(alive.sum()), 1))
            self.lat_b[:n] += np.float32(self.lat["homeo"]) * (rate - target) * alive
        self._lat_y = None

    # ------------------------------------------------------------------ plasticidad
    # ------------------------------------------------------------------ lo que leen las lecturas
    def readable(self, code: np.ndarray) -> np.ndarray:
        """Lo que ven las lecturas lineales (lector local y proyección de Cortex): el código o,
        con `decor`, los canales de cada posición centrados y decorrelacionados por la matriz
        lateral aprendida, y = R (c_p - mu) / s (ver docstring del módulo). Plano (ph*pw*F)."""
        if self.dec is None:
            return code.ravel()
        P = code.reshape(-1, self.Fo)
        return (((P - self.dmu) * self._dsc) @ self.Rd.T).ravel()

    def _read_vec(self, code: np.ndarray):
        """(índices, valores de norma 1) de lo que lee el lector local."""
        c = self.readable(code)
        idx = np.arange(len(c)) if self.dec is not None else np.flatnonzero(c)
        h = c[idx]
        nh = float(np.sqrt(h @ h)) if len(idx) else 0.0
        return idx, (h / np.float32(max(nh, 1e-12))).astype(np.float32)

    def _dscale(self) -> np.ndarray:
        """1 / sd por canal, con piso en el 1 % de la varianza media de los canales activos (un
        canal casi mudo no se amplifica sin límite); 0 para los canales sin actividad."""
        on = self.dvar > 1e-12
        if not on.any():
            return np.zeros(self.Fo, dtype=np.float32)
        v = np.maximum(self.dvar, np.float32(0.01) * self.dvar[on].mean())
        return np.where(on, 1.0 / np.sqrt(v), 0.0).astype(np.float32)

    def _learn_decor(self, code: np.ndarray):
        """Decorrelación lateral en línea entre los canales del área (blanqueo simétrico;
        Dalm et al. 2024 lo usan por parche en capas convolucionales): con
        y = R (c_p - mu) / sd en cada posición, R <- R + eta (I - <y y^T>) R, promediado sobre las
        posiciones y sobre `every` láminas. mu y sd (por canal) son móviles; un canal sin
        actividad (sd = 0) no entra."""
        d = self.dec
        P = code.reshape(-1, self.Fo)
        self._dn += 1
        r = np.float32(max(float(d["rate"]), 1.0 / self._dn))
        self.dmu += r * (P.mean(axis=0) - self.dmu)
        Pc = P - self.dmu
        self.dvar += r * ((Pc * Pc).mean(axis=0) - self.dvar)
        self._dsc = self._dscale()
        if self._dn <= int(d["warm"]):
            return
        Y = (Pc * self._dsc) @ self.Rd.T
        self._dacc += (Y.T @ Y) / np.float32(len(Y)); self._dk += 1
        if self._dk >= int(d["every"]):
            C = self._dacc / np.float32(self._dk)
            step = float(d["eta"]) * self._dk
            gersh = float(np.abs(C).sum(axis=1).max())           # cota de su mayor autovalor
            step = np.float32(min(step, 0.5 / max(gersh, 1e-12)))   # (I - step C) estable
            self.Rd += step * (np.eye(self.Fo, dtype=np.float32) - C) @ self.Rd
            self._dacc[:] = 0.0; self._dk = 0

    def potentials(self, code: np.ndarray | None = None) -> np.ndarray | None:
        """Potenciales del lector local sobre el último código (None si no hay error local)."""
        if self.local is None:
            return None
        if code is None:
            if self._cache is None:
                return None
            code = self._cache[5]
        idx, h = self._read_vec(code)
        if len(idx) == 0:
            return np.zeros(self.clf.C, dtype=np.float32)
        return self.clf.potentials(idx, h)

    def track_reader(self):
        """Lector local centrado: suma el último código a la media de su entrada (para la
        etapa sin etiquetas; al aprender con error local ya lo hace `_learn_local`)."""
        if self.local is None or self.clf.mu is None or self._cache is None:
            return
        self.clf.track(*self._read_vec(self._cache[5]))      # la misma entrada que `potentials`

    def learn_readout(self, target: int, code: np.ndarray):
        """Sólo el lector local aprende (el diccionario no cambia): lo usa el repaso."""
        if self.local is None or self.local["feedback"] != "sym":
            return
        idx, h = self._read_vec(code)
        if len(idx):
            self.clf.learn(idx, h, int(target))

    def _learn_local_reader(self, target: int, code, prior=None, soft=None):
        """Error local cuando el diccionario no lo usa (WTA blando): sólo el lector local
        aprende, con la regla delta de 3 factores sobre lo que lee (`_read_vec`)."""
        idx, h = self._read_vec(code)
        if len(idx) == 0:
            return
        R = self.clf
        V = R.potentials(idx, h)
        if prior is not None:
            V = V + prior
        p = R.probs(V)
        self.local_seen += 1; self.local_hits += int(np.argmax(V) == target)
        if self.con is not None:
            self._lmiss = 1.0 - float(p[target])
        err = -p
        if soft is None:
            err[target] += 1.0
        else:
            err = err + np.asarray(soft, dtype=err.dtype)
        err = err.astype(np.float32)
        if self.local["feedback"] == "sym":
            R.W[:, idx] += (R.lr * err)[:, None] * h[None, :]
            if R.mu is not None:
                R._mu_term(R.lr * err, consolidated=False)
                R.track(idx, h)

    def _learn_local(self, target: int, Pm, norms, act, arg, code, prior=None, soft=None,
                     scale: float = 1.0):
        """Error local de 3 factores: lector propio + rasgos ganadores (ver docstring del módulo).
        `prior`: potenciales de los lectores de las áreas anteriores (error residual)."""
        if self.soft is not None:                                 # el diccionario aprende sólo por Hebb
            self._learn_local_reader(target, code, prior, soft)
            return
        n = self.n
        c = code[:, :, :n].reshape(-1)                            # (ph*pw*n) sobre rasgos usados
        act_i = np.flatnonzero(c)
        if len(act_i) == 0:
            return
        q, f = np.divmod(act_i, n)
        cols = q * self.Fo + f                                    # índice en el código completo
        h = c[act_i]
        if self.passthrough:                                      # el lector también ve la entrada agrupada
            full = code.reshape(-1); every = np.flatnonzero(full); hv = full[every]
            nrm = np.float32(np.sqrt(hv @ hv)); hvn = hv / nrm
            hn = h / nrm
        else:
            nrm = np.float32(np.sqrt(h @ h)); hn = h / nrm
        R = self.clf
        V = R.potentials(every, hvn) if self.passthrough else R.potentials(cols, hn)
        if prior is not None:                                     # residual: lo que abajo aún falla
            V = V + prior
        p = R.probs(V)
        self.local_seen += 1; self.local_hits += int(np.argmax(V) == target)
        wrong = int(np.argmax(V)) != target
        if self.con is not None:                                  # sorpresa del lector local
            self._lmiss = 1.0 - float(p[target])
        err = -p
        if soft is None:
            err[target] += 1.0
        else:                                                     # objetivo blando: soft - p
            err = err + np.asarray(soft, dtype=err.dtype)
        err = err.astype(np.float32)
        g = R.W[:, cols].T @ err                                  # error dendrítico de cada célula compleja
        if self.passthrough:
            g = (g - hn * float(hvn @ (R.W[:, every].T @ err))) / nrm
            if self.local["feedback"] == "sym":
                R.W[:, every] += (R.lr * err)[:, None] * hvn[None, :]
        else:
            g = (g - hn * float(hn @ g)) / nrm                    # derivada de la normalización del código
            if self.local["feedback"] == "sym":
                R.W[:, cols] += (R.lr * err)[:, None] * hn[None, :]
        if R.mu is not None and self.local["feedback"] == "sym":  # lector centrado (regla de covarianza)
            R._mu_term(R.lr * err, consolidated=False)
            R.track(every, hvn) if self.passthrough else R.track(cols, hn)
        if self.local["grow"]:                                    # dónde duele el error (neurogénesis)
            self._lerr = (wrong, np.bincount(q, weights=np.abs(g), minlength=self.ph * self.pw))
        # célula simple que ganó el pooling: posición y potencial
        pos = self._pool_pos[q, arg[q, f]]
        s = act[pos, f]
        gi = (g / np.float32(1.0 - self.floor)).astype(np.float32)
        # dW_f = sum_q g (x_q - s_q W_f) = sum_q g x_q - (sum_q g s_q) W_f,  x_q = parche normalizado
        if self.S:                                                # x_q visto desde el soporte de f
            u, gx = _segment_sum(f, Pm[pos] * self.M[f], gi / np.maximum(self._den[pos, f], 1e-6))
        else:
            u, gx = _segment_sum(f, Pm[pos], gi / np.maximum(norms[pos], 1e-6))
        gs = np.bincount(np.searchsorted(u, f), weights=gi * s, minlength=len(u)).astype(np.float32)
        lr = np.float32(self.local["lr"]) if scale == 1.0 else np.float32(self.local["lr"] * scale)
        Wn = self.W[u] + lr * (gx - gs[:, None] * self.W[u])
        self.W[u] = Wn / np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-8)

    def learn(self, target: int | None = None, prior: np.ndarray | None = None, soft=None,
              surprise: float | None = None):
        """Actualiza el diccionario con la última lámina vista. Sin `target` (o sin error
        local configurado) el aprendizaje es puramente no supervisado. Con `prior` (sólo si
        `local["residual"]`), el error local es el de la suma de los lectores hasta esta área.
        Si el área es predictiva, también aprenden los pesos generativos y, si se configuró,
        la sorpresa (`surprise`, por defecto el `pe` propio) modula la plasticidad."""
        if not self.plastic or self._cache is None:
            return
        if self.critical and self.t >= self.critical:             # período crítico cerrado:
            code = self._cache[5]                                 # sólo aprende el lector local
            self._cache = None
            self.t += 1
            if target is not None:
                self.learn_readout(int(target), code)
            return
        g = gn = 1.0
        if self.pc is not None:
            if self._pred is None:
                self.prediction_error()
            self._learn_generative()
            g, gn = self._surprise_gain(self.pe if surprise is None else surprise)
        if self.con is not None:                                  # consolidación: plasticidad adulta
            g *= self.phi; gn *= self.phi
        Pm, norms, vr, act, arg, code = self._cache
        if self.dec is not None:                                  # decorrelación de lo que se lee
            self._learn_decor(code)
        if self.bn is not None and self._bnx is not None:         # estadísticas de la entrada
            self.bn_n += 1
            r = np.float32(1.0 / min(self.bn_n, float(self.bn["tau"])))
            self.bn_mu += r * (self._bnx[0] - self.bn_mu)
            self.bn_m2 += r * (self._bnx[1] - self.bn_m2)
            self._bnx = None
        if self.recycle and self.n:                               # última lámina con actividad
            self.last_on[:self.n][code[:, :, :self.n].reshape(-1, self.n).any(axis=0)] = self.t
        self._cache = None
        if self.lat is not None:
            self._learn_lateral()
        if target is not None and self.local is not None and act is not None:
            act_full = np.zeros((len(norms), act.shape[1]), dtype=np.float32)
            act_full[vr] = act                                    # potencial por posición (inválidas: 0)
            self._learn_local(int(target), Pm, norms, act_full, arg, code,
                              prior if self.local.get("residual") else None, soft, scale=g)
        if self.tr is not None and act is not None:
            self._learn_trace(Pm, norms, vr, act, code, g)
        if self.cl is not None and act is not None and arg is not None:
            self._learn_clapp(Pm, norms, vr, act, arg, code, g)
        self.t += 1
        n = self.n
        if act is not None:
            best = act.argmax(axis=1)
            bc = act[np.arange(len(best)), best]
        else:
            best = np.zeros(len(vr), dtype=np.int64); bc = np.zeros(len(vr), dtype=np.float32)
        ok = bc >= self.theta
        sel = vr[ok]                                              # posiciones válidas reconocidas
        if self.soft is not None:                                 # Hebb de WTA blando en vez de STDP
            if act is not None and len(vr):
                self._learn_soft(Pm, norms, vr, act, g)
            sel = sel[:0]
        if len(sel):                                              # STDP promediado sobre la lámina
            b = best[ok]
            u, inv = np.unique(b, return_inverse=True)            # sólo los rasgos que ganaron
            M = np.zeros((len(u), self.D), dtype=np.float32)
            if self.S:                                            # el parche visto desde el soporte
                np.add.at(M, inv, Pm[sel] * self.M[b] / np.maximum(self._den[sel, b], 1e-6)[:, None])
            else:
                np.add.at(M, inv, Pm[sel] / norms[sel, None])     # mismo orden de suma que antes
            cnt = np.bincount(inv, minlength=len(u))
            eta = np.maximum(self.lr_min, self.lr / (1.0 + self.wins[u] / self.lr_half)).astype(np.float32)
            if g != 1.0:                                          # plasticidad dirigida por la sorpresa
                eta = np.minimum(eta * np.float32(g), np.float32(1.0))
            beta = float(self.pc["dict_res"]) if self.pc is not None and self._pred is not None else 0.0
            if beta > 0.0:                                        # el diccionario aprende del residuo
                Rp = self._pred[2][self._gather[sel]].reshape(len(sel), self.D) / norms[sel, None]
                Rm = np.zeros((len(u), self.D), dtype=np.float32)
                np.add.at(Rm, inv, Rp)
                step = np.float32(1.0 - beta) * (M / cnt[:, None] - self.W[u]) + \
                    np.float32(beta) * (Rm / cnt[:, None])
                Wn = self.W[u] + eta[:, None] * step
            else:
                Wn = (1.0 - eta)[:, None] * self.W[u] + eta[:, None] * (M / cnt[:, None])
            self.W[u] = Wn / np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-8)
            self.wins[u] += 1
        nov = vr[bc < self.theta]
        if len(nov):                                              # neurogénesis por novedad
            limit = self.recruit_per_step
            if self.pc is not None and self.pc["neuro"] > 0.0 and self._pred is not None:
                rps = float(self.recruit_per_step)                # cupo modulado por la sorpresa
                self._rdebt = min(self._rdebt + rps * gn, rps * float(self.pc["gain_max"]))
                limit = int(self._rdebt); self._rdebt -= limit
                Rn = self._pred[2][self._gather[nov]].reshape(len(nov), self.D)
                energy = np.einsum("pd,pd->p", Rn, Rn)
                nov = nov[np.argsort(-energy)][:16]               # primero lo que la predicción no explica
            else:
                nov = nov[np.argsort(-norms[nov])][:16]           # primero los parches con más energía
                if self.con is not None:                          # cupo de nacimientos consolidado
                    rps = float(self.recruit_per_step)
                    self._cdebt = min(self._cdebt + rps * self.phi, rps)
                    limit = int(self._cdebt); self._cdebt -= limit
            fresh = []
            for c in nov:
                if len(fresh) >= limit:
                    break
                f = self._recruit_from(c, Pm, norms, fresh)
                if f is None:
                    continue                                      # ya cubierto por uno recién creado
                if f < 0:
                    break
                fresh.append(f)
        grow = int(self.local["grow"]) if self.local is not None else 0
        if grow and self.con is not None:
            grow = int(round(grow * self.phi))
        if grow and self._lerr is not None and self._lerr[0] and len(vr):
            # neurogénesis por error: el lector local falló; nacen rasgos en las células
            # complejas donde el error dendrítico es mayor (parche con más energía de su campo)
            gpos = self._lerr[1]
            thr = norms[vr].min()
            made = []
            for qpos in np.argsort(-gpos)[:2 * grow]:
                if len(made) >= grow or gpos[qpos] <= 0.0:
                    break
                cells = self._pool_pos[qpos]
                c = int(cells[np.argmax(norms[cells])])
                if norms[c] < thr:
                    continue
                f = self._recruit_from(c, Pm, norms, made)
                if f is None:
                    continue
                if f < 0:
                    break
                made.append(f)
            self.grown += len(made)
        self._lerr = None
        if self.nonneg:                                           # sinapsis excitatorias: no cambian de signo
            self._project_nonneg()
        if self.con is not None:                                  # señal medida: error de cuantización
            if self.con["signal"] == "pe" and self.pc is not None:
                self._consolidate(self.pe)
            elif len(bc):
                self._consolidate(1.0 - float(bc.mean()))
        if self.maintain_every and self.t % self.maintain_every == 0:
            self.maintain()

    def _project_nonneg(self):
        """Los rasgos con pesos negativos se proyectan a W >= 0 y vuelven a norma 1."""
        W = self.W[:self.n]
        bad = np.flatnonzero((W < 0.0).any(axis=1))
        if len(bad):
            Wb = np.maximum(W[bad], 0.0)
            nr = np.linalg.norm(Wb, axis=1, keepdims=True)
            W[bad] = Wb / np.maximum(nr, 1e-8)
            self.projected += len(bad)

    # ------------------------------------------------------------------ predicción descendente
    def predict(self) -> np.ndarray | None:
        """Predicción de la lámina de entrada (H, W, C) a partir del último código: cada
        célula compleja activa proyecta c * G_f sobre el parche de la célula simple que ganó
        su pooling. None si el área no es predictiva o no hay código."""
        if self.pc is None or self._cache is None:
            return None
        H, W, C = self.in_shape
        Q = np.zeros((H * W, C), dtype=np.float32)
        arg, code = self._cache[4], self._cache[5]
        n = self.n
        self._pinfo = None; self.pred_macs = 0
        if n == 0 or arg is None:
            return Q.reshape(H, W, C)
        c = code[:, :, :n].reshape(-1)
        act = np.flatnonzero(c)
        if len(act) == 0:
            return Q.reshape(H, W, C)
        q, f = np.divmod(act, n)
        pos = self._pool_pos[q, arg[q, f]]                        # célula simple ganadora
        cv = c[act]
        vals = (cv[:, None] * self.G[f]).reshape(-1, C)           # (activas * rf_h * rf_w, C)
        u, s = _segment_sum(self._gather[pos].ravel(), vals)
        Q[u] = s
        self._pinfo = (f, pos, cv)
        self.pred_macs = len(act) * self.D
        return Q.reshape(H, W, C)

    def prediction_error(self, target: np.ndarray | None = None) -> float:
        """Residuo de la entrada contra la predicción del área. `target`: la lámina que se
        quiere predecir (por defecto, la última que codificó el área). Devuelve `pe`, la
        fracción de la energía de la entrada que la predicción no explica."""
        if self.pc is None or self._cache is None:
            return float("nan")
        C = self.in_shape[2]
        Q = self.predict().reshape(-1, C)
        T = self._x if target is None else np.asarray(target, dtype=np.float32).reshape(-1, C)
        R = T - Q
        e = float(np.einsum("ij,ij->", T, T))
        R2 = R * R
        self.pe = float(R2.sum()) / e if e > 1e-12 else 0.0
        miss = float(R2[T > 0].sum()) / e if e > 1e-12 else 0.0
        self.pe_parts = (miss, self.pe - miss)                    # en unidades activas / silenciosas
        self._pred = (T, Q, R)
        return self.pe

    def _learn_generative(self):
        """Regla delta normalizada sobre el residuo: cada rasgo activo mueve su predicción
        hacia lo que faltó (o sobró) en el parche donde se activó,
            dG_f = lr / n_f * sum_q c_q R_q / cov,
        con cov(u) = sum de c^2 de las células que predicen la unidad u (las predicciones se
        solapan) y n_f las veces que el rasgo f está activo (el diccionario se comparte entre
        posiciones). Así un paso corrige la fracción `lr` del residuo sin importar cuántas
        predicciones se sumen en cada unidad (estable para lr < 1)."""
        lr = float(self.pc["lr"])
        if lr <= 0.0 or self._pinfo is None or self._pred is None:
            return
        f, pos, cv = self._pinfo
        R = self._pred[2]
        H, W, C = self.in_shape
        rows = self._gather[pos]                                  # (activas, rf_h * rf_w)
        cov = np.bincount(rows.ravel(), weights=np.repeat(cv * cv, rows.shape[1]),
                          minlength=H * W).astype(np.float32)
        Rn = (R[rows] / np.maximum(cov[rows], np.float32(0.05))[:, :, None]).reshape(len(f), self.D)
        u, s = _segment_sum(f, Rn, cv)
        nf = np.bincount(np.searchsorted(u, f), minlength=len(u)).astype(np.float32)
        self.G[u] += (np.float32(lr) / nf)[:, None] * s

    def _consolidate(self, e: float):
        """Cierre gradual y reapertura de la plasticidad según el error medido (ver módulo)."""
        c = self.con
        self._con_n += 1
        self._e_fast += (e - self._e_fast) / min(self._con_n, float(c["tau_fast"]))
        self._e_slow += (e - self._e_slow) / min(self._con_n, float(c["tau_slow"]))
        self.reopened = False
        if self._con_n < c["warmup"] or self._e_slow <= 0.0:
            return
        rho = self._e_fast / self._e_slow
        gain = self._e_slow - self._e_fast                        # cuánto baja el error todavía
        shock = False
        if self._lmiss is not None and c["err_open"] > 0.0:       # el lector local falla de golpe
            self._m_n += 1
            self._m_fast += (self._lmiss - self._m_fast) / min(self._m_n, float(c["tau_fast"]))
            self._m_slow += (self._lmiss - self._m_slow) / min(self._m_n, float(c["tau_slow"]))
            shock = self._m_n >= c["warmup"] and self._m_fast - self._m_slow > float(c["err_open"])
            self._lmiss = None
        if shock or (rho > 1.0 + float(c["open"]) and -gain > float(c["eps"])):   # sorpresa sostenida
            if self.phi < 0.5:
                self.reopened = True; self.reopens += 1
            self.phi = 1.0
        elif gain > max(float(c["improve"]) * self._e_slow, float(c["eps"])) or self.hold:
            pass                                                  # mejora, o abajo sigue abierto
        else:                                                     # ya no mejora: consolidar
            self.phi = max(float(c["floor"]), self.phi * (1.0 - 1.0 / float(c["tau_close"])))

    def reopen(self):
        """La entrada del área cambió (el área de abajo reabrió): vuelve la plasticidad."""
        if self.con is not None:
            if self.phi < 0.5:
                self.reopens += 1
            self.phi = 1.0

    def _learn_soft(self, Pm, norms, vr, act, g: float = 1.0):
        """SoftHebb: y = softmax(u / tau) entre rasgos vivos en cada posición, anti-Hebb blando
        para los que no ganan, dW_k = eta_k * sum_p y_pk (x_p - u_pk W_k) con el paso dividido
        por su máximo absoluto y eta_k = eta * |r_k - 1|^q (r_k = |W_k|: el rasgo joven, de norma
        grande, aprende rápido; al converger a norma 1 se estabiliza)."""
        n = act.shape[1]
        live = self.alive[:n]
        if not live.any():
            return
        gn = self.gn[:n]
        u = act * norms[vr, None] * gn                            # W x sobre el parche sin normalizar
        z = u / np.float32(self.soft["tau"])
        z[:, ~live] = -np.inf
        z -= z.max(axis=1, keepdims=True)
        y = np.exp(z); y /= y.sum(axis=1, keepdims=True)
        rows = np.arange(len(vr)); top = z.argmax(axis=1)
        if self.soft["anti"]:
            sy = -y; sy[rows, top] = y[rows, top]
        else:
            sy = y
        Wt = self.W[:n] * gn[:, None]
        dW = sy.T @ Pm[vr] - (sy * u).sum(axis=0)[:, None] * Wt
        m = float(np.abs(dW).max())
        if m <= 0.0:
            return
        eta = np.float32(self.soft["eta"] * g / m) * np.abs(gn - 1.0) ** np.float32(self.soft["q"])
        Wt += eta[:, None] * dW
        Wt[~live] = 0.0
        r = np.linalg.norm(Wt, axis=1)
        ok = live & (r > 1e-8)
        self.gn[:n][ok] = r[ok]
        self.W[:n][ok] = Wt[ok] / r[ok, None]
        self.wins[np.unique(top)] += 1

    def _learn_clapp(self, Pm, norms, vr, act, arg, code, g: float = 1.0):
        """Predicción contrastiva local entre células complejas vecinas (ver módulo)."""
        n = self.n; Q = self.ph * self.pw
        Z = code[:, :, :n].reshape(Q, n)
        ctx = np.arange(Q - self.pw); tgt = ctx + self.pw         # q -> la célula de la fila de abajo
        Zc = sparse.csr_matrix(Z[ctx]); Zt = sparse.csr_matrix(Z[tgt])
        P = self.Pp[:n, :n]
        m = np.float32(self.cl["margin"])
        D = np.asarray(Zc @ P.T, dtype=np.float32)                # predicción dendrítica de z_{q'}
        u = np.asarray(Zt.multiply(D).sum(axis=1)).ravel()
        on_p = (u < m) & (np.asarray(Zt.sum(axis=1)).ravel() > 0) & (np.asarray(Zc.sum(axis=1)).ravel() > 0)
        coef = D * on_p[:, None]                                  # tercer factor (y = +1)
        dP = (Zt.multiply(on_p[:, None]).T @ Zc).toarray()
        loss = float(np.maximum(m - u, 0.0)[on_p].sum())
        prev = self._cl_prev
        if prev is not None and prev[0].shape == Zc.shape:        # negativos: la imagen anterior
            Zc0, D0 = prev
            if D0.shape[1] < n:
                D0 = np.pad(D0, ((0, 0), (0, n - D0.shape[1])))
                Zc0 = sparse.csr_matrix((Zc0.data, Zc0.indices, Zc0.indptr), shape=(Zc0.shape[0], n))
            un = np.asarray(Zt.multiply(D0).sum(axis=1)).ravel()
            on_n = (un > -m) & (np.asarray(Zt.sum(axis=1)).ravel() > 0)
            coef = coef - D0 * on_n[:, None]
            dP = dP - (Zt.multiply(on_n[:, None]).T @ Zc0).toarray()
            loss += float(np.maximum(m + un, 0.0)[on_n].sum())
        self.cl_loss += 0.01 * (loss / max(len(ctx), 1) - self.cl_loss)
        pairs = np.float32(max(len(ctx), 1))
        # células predichas (q'): dW_j = lr * coef_j * (x̂ - a W_j), parche de la simple ganadora
        a_full = np.zeros((self.oh * self.ow, n), dtype=np.float32); a_full[vr] = act
        rows, f = Zt.nonzero()
        w = coef[rows, f]
        Rr = np.asarray(Zt.multiply(on_p[:, None]) @ P, dtype=np.float32)   # retrodicción al contexto
        rc, fc = Zc.nonzero()
        wc = Rr[rc, fc]
        q_all = np.concatenate([tgt[rows], ctx[rc]]); f_all = np.concatenate([f, fc])
        w_all = np.concatenate([w, wc]).astype(np.float32)
        keep = w_all != 0.0
        if keep.any():
            q_all, f_all, w_all = q_all[keep], f_all[keep], w_all[keep]
            pos = self._pool_pos[q_all, arg[q_all, f_all]]
            if self.S:
                X = Pm[pos] * self.M[f_all] / np.maximum(self._den[pos, f_all], 1e-6)[:, None]
            else:
                X = Pm[pos] / np.maximum(norms[pos], 1e-6)[:, None]
            uq, sx = _segment_sum(f_all, X, w_all)
            sa = np.bincount(np.searchsorted(uq, f_all), weights=w_all * a_full[pos, f_all],
                             minlength=len(uq)).astype(np.float32)
            Wn = self.W[uq] + np.float32(self.cl["lr"] * g) / pairs * (sx - sa[:, None] * self.W[uq])
            self.W[uq] = Wn / np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-8)
        P += np.float32(self.cl["lr_pred"]) / pairs * dP.astype(np.float32)
        self._cl_prev = (Zc, D)

    def reset_trace(self):
        """Comienza otra secuencia: se borra la traza."""
        if self.tr is not None:
            self._trace[:] = 0.0

    def _learn_trace(self, Pm, norms, vr, act, code, g: float = 1.0):
        """Földiák (1991): los rasgos activos en las vistas anteriores aprenden del parche que
        mejor les responde ahora en el vecindario de donde estaban; después se actualiza la
        traza con el código actual."""
        n = self.n
        prev = self._trace[:, :n]
        qs, fs = np.nonzero(prev > 1e-3)
        if len(qs):
            a_full = np.zeros((self.oh * self.ow, n), dtype=np.float32)
            a_full[vr] = act
            cand = self._tr_nb[qs]                                # (m, vecinos)
            vals = a_full[cand, fs[:, None]]
            pos = cand[np.arange(len(qs)), vals.argmax(axis=1)]
            ok = vals.max(axis=1) > 0.0
            qs, fs, pos = qs[ok], fs[ok], pos[ok]
            if len(qs):
                w = prev[qs, fs]
                if self.S:
                    X = Pm[pos] * self.M[fs] / np.maximum(self._den[pos, fs], 1e-6)[:, None]
                else:
                    X = Pm[pos] / np.maximum(norms[pos], 1e-6)[:, None]
                u, sx = _segment_sum(fs, X, w)
                sw = np.bincount(np.searchsorted(u, fs), weights=w, minlength=len(u)).astype(np.float32)
                Wn = self.W[u] + np.float32(self.tr["lr"] * g) * (sx / sw[:, None] - self.W[u])
                self.W[u] = Wn / np.maximum(np.linalg.norm(Wn, axis=1, keepdims=True), 1e-8)
        d = np.float32(self.tr["decay"])
        self._trace[:, :n] = d * prev + code[:, :, :n].reshape(-1, n)

    def _surprise_gain(self, s) -> tuple[float, float]:
        """Ganancias de plasticidad y de neurogénesis: (s / media)^b, acotadas. Durante el
        calentamiento (sin media confiable) valen 1."""
        pc = self.pc
        if s is None or not np.isfinite(s):
            return 1.0, 1.0
        g = gn = 1.0
        if self.sur_n >= pc["warmup"] and self.sur_avg > 0.0:
            r = max(float(s), 0.0) / self.sur_avg
            lo, hi = float(pc["gain_min"]), float(pc["gain_max"])
            if pc["modulate"] > 0.0:
                g = float(np.clip(r ** float(pc["modulate"]), lo, hi))
            if pc["neuro"] > 0.0:
                gn = float(np.clip(r ** float(pc["neuro"]), lo, hi))
        self.sur_n += 1
        self.sur_avg += (float(s) - self.sur_avg) / min(self.sur_n, float(pc["tau"]))
        self.gain = g
        self.gain_avg += 0.01 * (g - self.gain_avg)
        return g, gn

    def _recruit_from(self, c: int, Pm, norms, fresh: list):
        """Nace un rasgo con el parche de la posición c. Devuelve su índice, None si un rasgo
        recién creado ya lo cubre, o -1 si no queda lugar."""
        if self.S:                                                # conjunción de las S aferentes más fuertes
            sup = np.zeros(self.D, dtype=bool)
            sup[np.argpartition(-Pm[c], self.S - 1)[:self.S]] = True
            sup &= Pm[c] > 0
            p = np.where(sup, Pm[c], 0.0).astype(np.float32)
            p /= max(float(np.sqrt(p @ p)), 1e-6)
            if fresh:
                dd = np.sqrt(self.M[fresh].astype(np.float32) @ (Pm[c] * Pm[c]))
                if float((self.W[fresh] @ Pm[c] / np.maximum(dd, 1e-6)).max()) >= self.theta:
                    return None
        else:
            p = Pm[c] / norms[c]
            if fresh and float((self.W[fresh] @ p).max()) >= self.theta:
                return None                                       # ya cubierto por uno recién creado
        f = self._new_slot()
        if f < 0:
            return -1
        self.W[f] = p; self.alive[f] = True
        if self.dec is not None:                                  # canal nuevo: sin decorrelación aprendida
            self.Rd[f, :] = 0.0; self.Rd[:, f] = 0.0; self.Rd[f, f] = 1.0
            self.dmu[f] = 0.0; self.dvar[f] = 0.0; self._dsc[f] = 0.0
        if self.soft is not None:                                 # nace joven (norma grande: plástico)
            if self.soft["birth"] in ("random", "smooth"):        # con sinapsis al azar
                w = self._soft_rng.standard_normal(self.D).astype(np.float32)
                if self.soft["birth"] == "smooth":                # vecinas parecidas (sin alta frecuencia)
                    r0, r1 = self.rf
                    v = np.pad(w.reshape(r0, r1, -1), ((1, 1), (1, 1), (0, 0)), mode="edge")
                    w = sum(v[i:i + r0, j:j + r1] for i in range(3) for j in range(3)).ravel()
                self.W[f] = w / np.float32(np.linalg.norm(w))
            self.gn[f] = np.float32(self.soft["R"])
        if self.S:
            self.M[f] = sup
            ids = np.flatnonzero(sup)
            self.Si[f] = 0; self.Sv[f] = False
            self.Si[f, :len(ids)] = ids; self.Sv[f, :len(ids)] = True
        if self.pc is not None:                                   # predice el parche que lo creó
            self.G[f] = np.float32(self.pc["init"]) * Pm[c]
        if self.lat is not None:                                  # sin inhibición aprendida
            self.V[f, :] = 0.0; self.V[:, f] = 0.0; self.lat_m[f] = 0.0; self.lat_b[f] = 0.0
        if self.tr is not None:
            self._trace[:, f] = 0.0
        self.wins[f] = 0; self.born[f] = self.t
        if self.recycle:
            self.last_on[f] = self.t
        self.created += 1
        return f

    def _new_slot(self) -> int:
        if not self.neurogenesis:
            return -1
        if self.free:
            f = self.free.pop()
            if self.local is not None and self.local["feedback"] == "sym":
                self.clf.W[:, f::self.Fo] = 0.0                   # el lector local olvida ese rasgo
            if self.on_reuse is not None:
                self.on_reuse(f)
            return f
        if self.n < self.F:
            self.n += 1
            return self.n - 1
        return -1

    def maintain(self) -> int:
        """Poda de período crítico: mueren los rasgos nuevos que casi no se reutilizaron."""
        age = self.t - self.born
        dead = np.flatnonzero(self.alive & (age > self.probation) & (self.wins < self.survival_hits))
        if self.recycle:                                          # también los viejos en silencio
            silent = np.flatnonzero(self.alive & (age > self.recycle) & (self.t - self.last_on > self.recycle))
            silent = np.setdiff1d(silent, dead)
            self.recycled += len(silent)
            dead = np.concatenate([dead, silent]).astype(np.int64)
        for f in dead:
            self.alive[f] = False
            self.W[f] = 0.0
            if self.S:
                self.M[f] = False; self.Sv[f] = False
            if self.pc is not None:
                self.G[f] = 0.0
            if self.lat is not None:
                self.V[f, :] = 0.0; self.V[:, f] = 0.0
            self.free.append(int(f))
        self.pruned += len(dead)
        return len(dead)

    def forget_channel(self, f: int):
        """El canal de entrada f cambió de significado: se cortan sus sinapsis."""
        C = self.in_shape[2]
        self.W[:, f::C] = 0.0
        if self.soft is not None:                                 # W = gn * Ŵ: la norma pasa a gn
            r = np.linalg.norm(self.W, axis=1)
            ok = r > 1e-8
            self.gn[ok] *= r[ok]; self.W[ok] /= r[ok, None]
        if self.S:
            self.M[:, f::C] = False
            self.Sv &= self.M[np.arange(self.F)[:, None], self.Si]
        if self.pc is not None:                                   # y su predicción de ese canal
            self.G[:, f::C] = 0.0

    # ------------------------------------------------------------------ estado
    def stats(self) -> dict:
        feats = int(self.alive.sum())
        return dict(features=feats, created=self.created, pruned=self.pruned,
                    units=feats * (self.oh * self.ow + self.ph * self.pw),   # simples + complejas
                    synapses=int(self.M.sum()) if self.S else feats * self.D)

    def cost(self) -> dict:
        """Operaciones por lámina codificada. El diccionario se comparte entre posiciones:
        se guardan F x D sinapsis pero se evalúan P x F x D (una por posición)."""
        n = self.n
        P = self.oh * self.ow
        syn = int(self.M[:n].sum()) if self.S else int(self.alive.sum()) * self.D
        out = dict(stored_synapses=syn, macs=(2 * P * syn) if self.S else P * n * self.D,
                   memory_bytes=self.W.nbytes + self.alive.nbytes + self.wins.nbytes + self.born.nbytes)
        if self.lat is not None:                                  # inhibición entre candidatas
            ck = min(n, max(self.k + 1, int(self.lat["cand"] * self.k)))
            out["macs"] += P * ck * ck
            out["memory_bytes"] += self.V.nbytes
        if self.pc is not None:                                   # pesos generativos y última predicción
            out["stored_synapses"] *= 2
            out["memory_bytes"] += self.G.nbytes
            out["pred_macs"] = int(self.pred_macs)
        return out

    def state(self) -> dict:
        out = dict(W=self.W, alive=self.alive, wins=self.wins, born=self.born,
                   **({"M": self.M, "Si": self.Si, "Sv": self.Sv} if self.S else {}),
                   free=np.array(self.free, dtype=np.int64),
                   meta=np.array([self.n, self.t, self.created, self.pruned], dtype=np.int64))
        if self.local is not None:
            out["clf"] = self.clf.W
        if self.recycle:
            out["last_on"] = self.last_on
        if self.bn is not None:
            out["bn"] = np.stack([self.bn_mu, self.bn_m2]); out["bn_n"] = np.array([self.bn_n])
        if self.soft is not None:
            out["gn"] = self.gn
        if self.dec is not None:
            out["Rd"] = self.Rd; out["dmu"] = self.dmu; out["dvar"] = self.dvar
            out["dstat"] = np.array([self._dn, self._dk], dtype=np.float64)
            out["dacc"] = self._dacc
        if self.cl is not None:
            out["Pp"] = self.Pp
        if self.con is not None:
            out["con"] = np.array([self.phi, self._e_fast, self._e_slow, self._con_n, self.reopens,
                                   self._cdebt, self._m_fast, self._m_slow, self._m_n], dtype=np.float64)
        if self.lat is not None:
            out["V"] = self.V; out["lat_m"] = self.lat_m; out["lat_n"] = np.array([self.lat_n])
            out["lat_b"] = self.lat_b
        if self.pc is not None:
            out["G"] = self.G
            out["pcstat"] = np.array([self.sur_avg, self.sur_n, self.gain_avg, self._rdebt], dtype=np.float64)
        return out

    def restore(self, z, prefix: str = ""):
        self.W[:] = z[prefix + "W"]; self.alive[:] = z[prefix + "alive"]
        if self.S:
            self.M[:] = z[prefix + "M"]; self.Si[:] = z[prefix + "Si"]; self.Sv[:] = z[prefix + "Sv"]
        self.wins[:] = z[prefix + "wins"]; self.born[:] = z[prefix + "born"]
        self.free = [int(v) for v in z[prefix + "free"]]
        self.n, self.t, self.created, self.pruned = (int(v) for v in z[prefix + "meta"])
        if self.recycle and prefix + "last_on" in z:
            self.last_on[:] = z[prefix + "last_on"]
        if self.bn is not None and prefix + "bn" in z:
            self.bn_mu[:], self.bn_m2[:] = z[prefix + "bn"]
            self.bn_n = int(z[prefix + "bn_n"][0])
        if self.soft is not None and prefix + "gn" in z:
            self.gn[:] = z[prefix + "gn"]
        if self.dec is not None and prefix + "Rd" in z:
            self.Rd[:] = z[prefix + "Rd"]; self.dmu[:] = z[prefix + "dmu"]; self._dacc[:] = z[prefix + "dacc"]
            self.dvar[:] = z[prefix + "dvar"]
            self._dsc = self._dscale()
            self._dn, self._dk = (int(v) for v in z[prefix + "dstat"])
        if self.local is not None and prefix + "clf" in z:
            self.clf.W[:] = z[prefix + "clf"]
        if self.cl is not None and prefix + "Pp" in z:
            self.Pp[:] = z[prefix + "Pp"]
        if self.con is not None and prefix + "con" in z:
            v = [float(x) for x in z[prefix + "con"]]
            self.phi, self._e_fast, self._e_slow = v[0], v[1], v[2]
            self._con_n, self.reopens, self._cdebt = int(v[3]), int(v[4]), v[5]
            self._m_fast, self._m_slow, self._m_n = v[6], v[7], int(v[8])
        if self.lat is not None and prefix + "V" in z:
            self.V[:] = z[prefix + "V"]; self.lat_m[:] = z[prefix + "lat_m"]
            self.lat_n = int(z[prefix + "lat_n"][0]); self.lat_b[:] = z[prefix + "lat_b"]
        if self.pc is not None and prefix + "G" in z:
            self.G[:] = z[prefix + "G"]
            a, n, g, d = (float(v) for v in z[prefix + "pcstat"])
            self.sur_avg, self.sur_n, self.gain_avg, self._rdebt = a, int(n), g, d
