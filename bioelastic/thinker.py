"""Thinker: bucle de pensamiento sobre un espacio de trabajo.

En `Cortex` la información va en un solo sentido: entrada -> áreas -> decisión. Acá la
red relee un espacio de trabajo en cada paso interno y decide qué hacer con él:

    contenido:  foco (lo que se está considerando) | registros
    estado:     consigna | copia eferente (qué hizo recién) | señales de la memoria
                | coincidencias con lo sostenido | registros

Piezas:
  * Memoria rápida (`FastMemory`): liga en un disparo cada símbolo con el que llegó
    después y, ante un símbolo, recupera lo que lo siguió. Dura un episodio. Es la
    operación de una «induction head»: [A][B] ... [A] -> [B]. Con varias claves a la
    vez la recuperación es conjuntiva (gana lo ligado a más claves): ligadura de roles.
  * Habla interna: lo que la red se dice vuelve a entrar por el mismo canal que la
    percepción. Por eso lo aprendido sobre la percepción sirve para encadenar.
  * Compuerta de la memoria de trabajo (`gate`, como PBWM: O'Reilly y Frank, 2006). La
    pregunta llega como una secuencia de ítems; para cada uno el control elige ENFOCAR
    (sumarlo al foco) o SOSTENER (guardarlo aparte). Nadie le dice cuál es el término a
    sostener: la compuerta se aprende con la misma señal que el resto del control. El
    controlador no ve qué se sostiene: sólo si el foco o el recuerdo coinciden con eso
    (detección de coincidencia). Sin `gate`, lo que se sostiene lo da la pregunta
    (`probe`), como en la versión anterior.
  * Control aprendido. En cada paso interno elige:
        DECIR    responder con su conocimiento de largo plazo sobre el contenido
        COPIAR   responder con lo recordado
        SEGUIR   llevar el recuerdo al foco y volver a consultar la memoria
        HABLAR   decirse algo y ponerlo en el foco (sin responder todavía)
        EMITIR   responder con lo que tiene en el foco
        JUZGAR   responder con un juicio sobre el *estado* del proceso (sí/no, ...)
    y escribe bits en sus registros. La red no recibe cuántos pasos pensar ni qué
    guardar: sólo el objetivo o la recompensa al final de cada respuesta.

Aprendizaje, todo local:
  * Qué decir: prototipos elásticos sobre el contenido (`BioElasticNet`), con el
    objetivo como tercer factor. Qué juzgar: prototipos sobre el estado.
  * Control, compuerta y registros: actor-crítico TD(lambda) con trazas de elegibilidad
    y una sola señal global (el error de predicción de recompensa); es la forma de
    e-prop con recompensa (Bellec et al., 2020) y del rastro sináptico de PBWM.
  * Retrospectiva: ante un error, una búsqueda interna acotada y guiada por la propia
    política (de lo más probable a lo menos, con presupuesto fijo) simula, sin efectos,
    qué secuencia de pasos habría llevado al objetivo con el conocimiento que ya tiene.
    Si la encuentra, el error fue de estrategia: se corrige el control y no se toca el
    conocimiento. Si no, falta conocimiento: se corrige el módulo que respondió (y sólo
    él), sobre lo que tenía delante cuando respondió.
  * Modelo interno (`model`). La búsqueda no ejecuta la red: consulta un modelo hacia
    adelante de los propios módulos de conocimiento (`SelfModel`), aprendido de la copia
    eferente (qué respondió de verdad cada módulo ante cada contenido) y de las
    consecuencias (si esa respuesta resultó correcta). Puede estar desactualizado o no
    cubrir un contenido; entonces la búsqueda no puede contar con él. Con
    `model="perfecto"` la búsqueda ejecuta la red misma (versión anterior).
  * Consolidación y revisión (`consolidate="explicacion"`). Una corrección no se escribe
    en el conocimiento de largo plazo hasta que el mismo objetivo se repite para el mismo
    contenido en la misma consigna (marca y captura sináptica: Frey y Morris, 1997); lo
    episódico (objetivos que cambian cada vez) nunca se consolida. Lo establecido se
    reabre cuando la contradicción consistente viene de la consigna donde se confirmó
    (error de predicción: Sevenster et al., 2013). Si viene de *otra* consigna, las dos
    versiones son hipótesis rivales (causas latentes: Gershman et al., 2017): gana la que
    deja explicada por estrategia la evidencia de la otra, probándolo con la búsqueda
    sobre los episodios que las sostienen; si ninguna explica a la otra, no se cambia.
  * Mantenimiento por dependencias (Doyle, 1979; ver `_maintain`). Lo que una consigna afirma sobre un
    contenido guarda sus premisas: las consultas por las que el camino llegó a él (HABLAR sobre otro
    contenido). Un error explicado por estrategia guarda las premisas del camino que lo explica. Si
    una premisa cambia, la afirmación pierde su sostén (no cuenta en las adjudicaciones y el modelo
    interno deja de darla por establecida) y el error se vuelve a examinar: sin otra explicación,
    pasa a ser evidencia contra el conocimiento que respondió.
  * Crédito retrospectivo también en los aciertos (como en «hindsight credit assignment»:
    Harutyunyan et al., 2019, el crédito va a lo que hizo probable el resultado). Si una
    respuesta acertó pero salió de algo que el modelo interno no da por fiable, el acierto
    no prueba la estrategia: si había un camino fiable al mismo objetivo, se enseña ese.
    La búsqueda sólo acepta caminos que un control reactivo puede seguir (en el mismo
    estado, la misma acción).
  * Confianza (`confidence`): el control ve, además, si el modelo interno daría por
    fiable un juicio sobre el estado actual y lo que sabe del foco (metacognición). Así
    «seguir buscando si el juicio no sería fiable» es una regla que generaliza a estados
    que en el entrenamiento casi no aparecieron (cadenas largas en la transitiva).
  * Repetición (`replay`, Dyna: Sutton, 1990). Los errores que no se pudieron explicar
    quedan guardados; cuando el conocimiento o el modelo cambian, se vuelven a buscar y,
    si ahora se explican, se enseña el control sin volver a vivir el episodio (ganancia
    de repetir: Mattar y Daw, 2018). Se repite hasta que el control sigue el camino con
    probabilidad 1 - épsilon en cada paso, y el episodio no se borra: si el modelo vuelve a
    cambiar, se vuelve a evaluar (`replay_gain`).

  * Percepción que se equivoca (opcional; por defecto todo lo percibido vale como cierto).
    Cada símbolo puede llegar con la certeza con que se percibió (`observe`/`answer` con
    `certainty`): la memoria episódica la guarda con cada evento y los registros heredan
    la de la pregunta que los escribió. Si la respuesta se apoyó en algo percibido con
    certeza menor que `doubt`, el Thinker no aprende de ella (ni conocimiento, ni control,
    ni modelo interno). Ante un error, la búsqueda retrospectiva también pregunta qué
    símbolo en cada ranura de la pregunta (entre los alternativos que propone la
    percepción, `feedback(alternatives=...)`), qué símbolo en cada ranura de lo percibido
    antes de la pregunta (`observe(alternatives=...)`: lo que la memoria episódica ligó) o
    qué valor de cada registro habría llevado al objetivo con el conocimiento actual. Si hay una sola explicación (y, con
    `explain="refutadas"`, todas las demás alternativas quedan descartadas por conocimiento
    establecido: con conocimiento incompleto, «única» puede ser sólo «la única que conozco»)
    y es una ranura, el error es de percepción: `input_credit` dice qué símbolo debió
    percibirse (para enseñárselo a la percepción) y el Thinker no aprende de esa
    respuesta. Si es un registro, se corrige sólo el escritor de registros.
  * Registros al empezar un episodio (`reg_reset`). "cero" (versión anterior): valen 0,
    que es un valor con significado; si el control termina usando el 0 para «me llevo
    una», la primera columna (sin acarreo, registro en 0) contradice esa convención y el
    conocimiento queda mezclado (suma decimal con un registro: 1-2 de 5 semillas con la
    convención invertida). "silencio": ninguna de sus dos neuronas está activa hasta que
    se escribe, así que las dos convenciones son igual de buenas. "escrito": el escritor
    también escribe el valor inicial, desde una entrada propia de «inicio», y lo aprende
    con la misma retrospectiva (ver `_write_start`).
  * Crédito de los registros (`reg_credit`). "simple": un valor del registro que el
    modelo interno nunca vio cuenta como que no lleva al objetivo (versión anterior).
    "conocido": sin saber qué habría dado el otro valor no hay evidencia y no se enseña
    nada; así un escritor que siempre escribe lo mismo no se refuerza por ignorancia.
    "establecido": además, el valor que lleva al objetivo tiene que salir de conocimiento
    establecido (el modelo interno lo da por fiable): un conocimiento todavía mezclado no
    le da etiquetas ruidosas al escritor.

  * Respuesta y recompensa previas como entrada (`prev_io`, como en meta-RL: Wang et al.,
    2018). Dentro de un episodio, el control y la compuerta ven, conjugadas, si el foco (o
    el ítem que se está por guardar) contiene lo que respondió la última vez y si esa
    respuesta fue premiada. Así lo rápido puede ocurrir en el estado, con los pesos
    quietos: el control aprende (lento, por TD) una regla como «quedate si ganaste,
    cambiá si perdiste» que vale para objetos que nunca vio. No hay identidad de símbolos:
    sólo la coincidencia. Esa regla es un O exclusivo de las dos señales: un control lineal
    sólo la representa con la conjunción (`prev_io="separado"`, las dos señales por
    separado, queda como ablación). La respuesta previa es una copia eferente: sin veredicto de
    afuera (producción libre), el veredicto es el propio, si la respuesta salió de conocimiento
    establecido.
  * Mapa relacional recorrible en los dos sentidos (`back`). Cada ligadura de la memoria
    episódica es una relación entre símbolos, no sólo «qué vino después»: la acción
    RETROCEDER lleva al foco lo que precedió al foco (la relación al revés) y el control ve,
    como con el recuerdo, si hay nada, uno o varios predecesores. Así relaciones que nunca
    se observaron en ese sentido (el anterior de X, el principio de una cadena) se pueden
    inferir con el mismo control ciego a la identidad, y lo aprendido con unos símbolos
    vale para otros (la estructura queda en el control; la identidad, en la memoria del
    episodio). Sólo existe con memoria episódica, y RETROCEDER sólo se puede sobre un foco que
    está en el mapa del episodio (ver `_allowed`). Todavía apagado por defecto: encendido, la
    transitiva sola cae en 2 de 6 semillas (0.948 y 0.84 contra 1.0) y C2/C4 en bloques en orden
    inverso en una de 6. Con
    `back="sin_senal"` la acción existe pero el control no ve los predecesores (ablación).

  * Modo serial (`serial`, escalón E: producir una secuencia a partir de una instrucción; encendido
    por defecto con memoria episódica, con la imitación de la trayectoria). Se activa por episodio:
    sólo las respuestas sin pregunta (`answer(None)`) sobre una oración leída son seriales; con
    pregunta, el Thinker hace lo mismo que sin la opción (mismas respuestas y pesos; el estado y las
    acciones sólo suman el bloque serial, que ahí queda en silencio). Lo
    leído con `observe` queda en orden serial; `answer(None)` responde sin pregunta: la pregunta
    es un *ancla* sobre la última oración leída, que persiste entre respuestas del episodio.
    SEGUIR y RETROCEDER mueven el ancla una posición y VOLVER la lleva al principio. DECIR dice el
    significado de la palabra del ancla y las *miradas* («decir@-1», ...) el de una palabra a esa
    distancia, sin mover el ancla. Lo de largo plazo ve una sola palabra (un léxico: el
    significado de «jump» vale en cualquier oración); el control ve el orden: cada palabra
    alrededor del ancla con su distancia, si esa palabra ya tiene un significado establecido (una
    clase de palabra que sale del propio conocimiento), cuántas respuestas lleva el ancla en esa
    posición y cuántas veces llegó a ella (las dos cuentas son el contador: repetir y cuándo
    seguir). El juicio dice «terminé» (FIN) y no ve la posición. Aprendizaje, además de lo de
    siempre: (1) crédito transituacional (Smith y Yu, 2008): un símbolo se le enseña a la palabra
    de la oración con más contingencia con él entre episodios (ΔP), no a la que se miró; con
    exclusividad mutua (Markman y Wachtel, 1988) como sesgo declarado, una palabra que ya
    significa otra cosa no es candidata; un símbolo que ninguna palabra explica es del juicio;
    (2) sesgo uno a uno e icónico (Lake y Baroni, 2023) como pesos iniciales del control; (3)
    realineación: corregido un error de estrategia, el ancla sigue desde donde la habría dejado el
    camino que explica el objetivo; (4) con `serial["traj"]`, el control no imita paso a paso lo
    que halla la búsqueda: una alineación en retrospectiva por haz explica todos los objetivos del
    episodio con una sola trayectoria, reactiva en todo el episodio, con dos sesgos declarados en
    su costo (uno a uno, `reuse`; el ancla sobre la palabra que se dice, `far`), y al cerrar el
    episodio el control imita la trayectoria entera (ver `_traj_step`).

  * Orquesta (`orchestra`, por defecto). Los mecanismos (`prev_io`, `back`, `cogmap` y el juicio) están
    encendidos en una sola red, pero cada uno es una *franja por consigna*, cerrada al
    nacer. El control es modulador y no transmisor (Miller y Cohen, 2001): la consigna decide qué
    vías participan. Cerrada, la franja no existe para el control de esa consigna (ni acciones, ni
    señales, ni reglas de crédito); se abre por crédito estructural, como el Go de una franja de
    PBWM (O'Reilly y Frank, 2006): una franja de señales, si sus señales separan acciones que el
    control de la consigna confunde, de forma consistente (`_note_alias`); una de acciones, si con
    ella la búsqueda retrospectiva explica la mayoría de los errores que sin ella no explica
    (`_probe_open`, el Go exploratorio hecho en la imaginación); el juicio, si el objetivo de los
    errores sin explicar es una función del estado (`_probe_judge`). Abrir suma términos con pesos
    en cero, sin tocar lo que la consigna ya sabe y sin tocar otras consignas (el residuo de CompoNet:
    Malagón et al., 2024). (`task_sets` y `modulators` se borraron: con franja por consigna seguían
    chocando en la batería C0-C6 en orden inverso.)

  * Crédito en las tareas de elección (agent/estabilidad3). Con memoria, habla interna y juicio
    disponibles, en una elección («A o B») el control puede responder de varias maneras, y la exploración
    de esas maneras no tiene que reescribir lo que la red sabe ni dejarla trabada. Siete reglas, cada una
    con su causa medida (`experiments/diag_eleccion.py`; `ablate` apaga cada una, sólo para esa prueba):
      - "cerrar": la franja del juicio se abre cuando en ciertos estados el objetivo de los errores fue
        siempre el mismo (`_probe_judge`); se cierra si la contingencia de *todos* los ensayos que pasan por
        esos estados la refuta (dos preguntas distintas, objetivos distintos: el objetivo depende del
        contenido, que el juicio no ve). Sin esto, en la transitiva de 7 la fase 1 (sólo FG, objetivo F
        siempre) abría el juicio para siempre: en la fase 2 el control seguía juzgando y en la fase 3 la
        exploración de JUZGAR costaba ~6 errores (0.948 contra 0.986).
      - "juicio_falla": si respondió el juicio, falló, y el conocimiento del contenido ya daba el objetivo,
        el modelo interno registra que el juicio falló en ese estado. Sin esto, en la reversión el juicio
        seguía «fiable» y la búsqueda no encontraba el camino por DECIR (semilla 0: 7.3 errores contra 1.3).
        Registrarlo también cuando sólo otra pregunta del mismo estado tuvo otro objetivo (`_judge_owns`,
        caso c) rompía la matriz C0-C6 en orden inverso (semillas 0, 2, 3, 4): en C5 el juicio es el dueño
        legítimo del SÍ/NO, y en estados que todavía no separan los casos esa evidencia es ruido.
      - "horizonte": fuera del modo serial, TD con horizonte de una respuesta (como `serial["trial_td"]`;
        la serotonina fija la escala temporal de la predicción: Doya, 2002). En una elección la respuesta
        no causa la recompensa del ensayo siguiente; con la traza de elegibilidad cruzando ensayos, el δ
        de un acierto reforzaba las elecciones equivocadas de los ensayos anteriores (reversión serial:
        con aciertos seguidos, la acción correcta bajaba de 0.89 a 0.72).
      - "sustituir": un error guardado para repetir se borra cuando la misma situación (contenido,
        consigna, sostén, memoria del episodio y respuesta previa) vuelve con otro objetivo: la
        experiencia nueva la sustituye. Sin esto, tras cada reversión la repetición volvía a enseñar el
        camino de la fase anterior y el control oscilaba.
      - "seguir": un error explicado cuya situación ya tuvo un error explicado con otro objetivo (el mundo
        cambió en la misma situación) se enseña hasta que el control siga el camino con probabilidad
        1 - épsilon (ver `_follow`). Antes se enseñaba un paso y cada reversión costaba 4-8 errores
        mientras la política se daba vuelta. Enseñar así *todo* error explicado rompe las cadenas
        (test_chains_generalize_without_clock_or_lookahead: 0.0), porque el control oscila entre
        explicaciones de situaciones distintas que su estado confunde.
      - "eco": un error sin explicar de EMITIR sobre la pregunta tal cual (el eco no es conocimiento) se
        acredita al conocimiento de ese contenido, con marca y captura.
      - "en_curso": el juicio no se lleva un error si el conocimiento del contenido ya da el objetivo o
        tiene una corrección marcada hacia él (ver `_in_progress`).
    Las dos últimas hacen que la red completa cumpla dos propiedades que antes se probaban sólo con el
    mecanismo aislado (marca y captura de objetivos episódicos; crédito de EMITIR tras HABLAR con el
    juicio disponible).

El controlador ve el *estado* del proceso, no el contenido: decide cómo pensar, no qué
pensar. (En modo serial ve las palabras alrededor del ancla: el orden es estado del proceso.) No ve un reloj absoluto: sabe qué hizo recién (copia eferente) y qué le devuelve
la memoria. Con varias consignas, cada señal llega conjugada con la consigna
(selectividad mixta): por defecto *sólo* conjugada, para que una tarea no pise el control
de otra.
"""
from __future__ import annotations

import heapq
import itertools
from collections import deque

import numpy as np

from .metacog import SurpriseTracker
from .network import BioElasticNet

SAY, COPY, FOLLOW, SPEAK, EMIT, JUDGE, FOCUS, HOLD = range(8)
BACK = 8                                   # sólo con `back` (no cambia nada sin la opción)
RETURN = 9                                 # sólo con `serial` (volver al principio de la oración)
_GLANCE = 10                               # con `serial`: DECIR sobre la palabra a otra distancia del ancla
ACTION_NAMES = ("decir", "copiar", "seguir", "hablar", "emitir", "juzgar", "enfocar", "sostener")
_ALL_NAMES = ACTION_NAMES + ("retroceder", "volver")
_N_ACTIONS = len(ACTION_NAMES)
_INTERNAL = (FOLLOW, SPEAK, BACK, RETURN)
_MOVES = (FOLLOW, BACK, RETURN)
_GATE = np.array([FOCUS, HOLD])
_NONE = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
# reglas de crédito de las tareas de elección (ver `ablate`)
_ABLATIONS = ("juicio_falla", "horizonte", "sustituir", "seguir", "cerrar", "eco", "en_curso")


def _recall_events(events, keys):
    """Símbolos que siguieron a `keys` en una lista de eventos (clave, símbolos, cuándo).
    Completa el patrón: ganan los eventos cuya clave comparte más símbolos con `keys`
    (conjunción) y, entre lo recuperado, lo ligado más recientemente llega con fuerza 1."""
    if len(keys) == 0 or not events:
        return _NONE
    keys = set(keys)
    over = [len(k & keys) for k, _, _ in events]
    top = max(over)
    if top == 0:
        return _NONE
    when: dict = {}
    for (k, toks, t), o in zip(events, over):
        if o == top:
            for x in toks:
                when[x] = max(when.get(x, 0), t)
    idx = np.fromiter(when.keys(), dtype=np.int64, count=len(when))
    s = np.fromiter(when.values(), dtype=np.float32, count=len(when))
    return idx, s / s.max()


def _recall_back(events, keys):
    """La relación al revés: las claves de los eventos cuyos símbolos comparten más con
    `keys` (lo que precedió a `keys`); lo ligado más recientemente llega con fuerza 1."""
    if len(keys) == 0 or not events:
        return _NONE
    keys = set(keys)
    over = [len(keys.intersection(toks)) for _, toks, _ in events]
    top = max(over)
    if top == 0:
        return _NONE
    when: dict = {}
    for (k, _, t), o in zip(events, over):
        if o == top:
            for x in k:
                when[x] = max(when.get(x, 0), t)
    idx = np.fromiter(when.keys(), dtype=np.int64, count=len(when))
    s = np.fromiter(when.values(), dtype=np.float32, count=len(when))
    return idx, s / s.max()


class FastMemory:
    """Memoria episódica de un disparo: cada transición (lo anterior -> lo actual) es un
    evento con su propia clave conjuntiva, como un índice hipocampal. Dura un episodio.
    Cada evento guarda además la certeza con que se percibieron sus dos extremos (la
    menor de las dos), para saber cuánto confiar en lo que se recupere de él.

    `context` (contexto temporal, Howard y Kahana 2002): la clave de cada ligadura es todo lo
    percibido desde el último silencio, no sólo lo inmediatamente anterior. Una oración o un
    hecho de varias palabras queda ligado como un todo y se recupera por lo que comparte con
    la pregunta. Con hechos de dos elementos (todo lo que había hasta acá) no cambia nada."""

    def __init__(self, n: int):
        self.n = int(n)
        self.events: list = []                             # (clave: frozenset, símbolos, cuándo)
        self.cert: list = []                               # certeza de cada evento
        self.prev: tuple = ()
        self.prev_cert = 1.0
        self.t = 0
        self.context = False

    def reset(self):
        self.events = []; self.cert = []
        self.prev = (); self.prev_cert = 1.0; self.t = 0

    def bind(self, tokens: tuple, certainty: float = 1.0):
        """Liga lo anterior con lo actual. Un silencio (tokens vacío) corta la adyacencia."""
        self.t += 1
        if tokens and self.prev:
            self.events.append((frozenset(self.prev), tuple(tokens), self.t))
            self.cert.append(min(self.prev_cert, float(certainty)))
        self._advance(tuple(tokens), float(certainty))

    def _advance(self, tokens: tuple, certainty: float):
        """Lo actual pasa a ser lo anterior (o se suma a él, con contexto temporal)."""
        if self.context and tokens and self.prev:
            self.prev = self.prev + tokens
            self.prev_cert = min(self.prev_cert, certainty)
        else:
            self.prev = tokens
            self.prev_cert = certainty

    def recall(self, keys):
        return _recall_events(self.events, keys)

    def certainty(self, keys) -> float:
        """Certeza de lo que devolvería `recall(keys)`: la menor entre los eventos que ganan
        (los que comparten más símbolos con `keys`). 1 si no se recupera nada."""
        if len(keys) == 0 or not self.events:
            return 1.0
        keys = set(keys)
        over = [len(k & keys) for k, _, _ in self.events]
        top = max(over)
        if top == 0:
            return 1.0
        return min(c for c, o in zip(self.cert, over) if o == top)

    def has_successor(self, sym: int) -> bool:
        return any(sym in k for k, _, _ in self.events)


class SelfModel:
    """Modelo interno aprendido de los propios módulos de conocimiento (un modelo hacia
    adelante, como los del control motor: predice la consecuencia de un comando a partir de
    su copia eferente). Por cada (módulo, contenido) guarda qué respondió el módulo la
    última vez que se lo consultó de verdad, y cuántas veces esa respuesta resultó correcta
    o fue culpada de un error. Es tabular, como el modelo de Dyna-Q: no generaliza a
    contenidos que nunca procesó y queda desactualizado cuando el módulo cambia, hasta
    que lo vuelve a ver responder."""

    def __init__(self, sure: float):
        self.T: dict = {}
        self.sure = float(sure)
        self.version = 0                                   # cambia cuando cambia lo que el modelo daría por cierto
        self.changed: set = set()                          # claves cuyo «establecido» cambió (ver `Thinker._maintain`)

    def _is_sure(self, e) -> bool:
        return e[1] >= 1 and e[1] >= self.sure * (e[1] + e[2])

    def observe(self, key, out: int):
        """Copia eferente: el módulo respondió `out` ante este contenido."""
        e = self.T.get(key)
        if e is None or e[0] != out:
            if e is not None and self._is_sure(e):
                self.version += 1
                self.changed.add(key)
            self.T[key] = [int(out), 0, 0]

    def outcome(self, key, out: int, ok: bool):
        """Consecuencia: esa respuesta resultó correcta (o fue la culpable de un error)."""
        e = self.T.get(key)
        if e is None or e[0] != out:
            return
        was = self._is_sure(e)
        e[1 if ok else 2] += 1
        if self._is_sure(e) != was:
            self.version += 1
            self.changed.add(key)

    def predict(self, key):
        e = self.T.get(key)
        return (-1, False) if e is None else (e[0], self._is_sure(e))


class _Items(tuple):
    """Los ítems de una pregunta, con la respuesta y la recompensa previas del episodio
    (`prev_io`), para que la búsqueda y la repetición reconstruyan el mismo estado."""
    prev = None


def _items(items, prev):
    t = _Items(items)
    t.prev = prev
    return t


class _Stay(tuple):
    """El foco tras una consulta que no devolvió nada (RETROCEDER sin predecesor): el mismo
    contenido, con la marca de que la consulta falló. El control ve la marca, no el contenido."""


def _in_map(events, focus) -> bool:
    """¿Algún símbolo del foco está en el mapa del episodio (como clave o como lo ligado)?"""
    fs = set(focus)
    return bool(fs) and any((k & fs) or fs.intersection(toks) for k, toks, _ in events)


def _fkey(f):
    """Identidad de un foco para detectar ciclos en la búsqueda: su contenido y si es el de una
    consulta fallida (`_Stay`). None con el puntero del modo serial (volver a una posición es parte
    de la producción: las cuentas de visitas y respuestas cambian)."""
    if isinstance(f, _Ptr):
        return None
    return (isinstance(f, _Stay), tuple(int(x) for x in f))


class _Held(frozenset):
    """Lo sostenido, con la copia eferente de la compuerta que lo guardó: qué ítem de la
    pregunta era (el primero o uno posterior). El control no ve el ítem, sólo eso."""
    origin = 0


def _held(item, origin):
    h = _Held(item)
    h.origin = int(origin)
    return h


class _Ptr(tuple):
    """Foco del modo serial (`serial`): el ítem que está bajo el ancla en la oración leída
    (vacío si el ancla pasó el final), con la oración (`s`, tupla de ítems), la posición (`p`),
    cuántas respuestas ya dio el Thinker desde que el ancla llegó ahí (`d`), si ya volvió al
    principio en esta producción (`ret`, copia eferente de VOLVER) y cuántas veces llegó el ancla
    a cada posición (`vis`, una cuenta por posición, el final incluido) y cuántas veces se dijo
    el significado de cada palabra en esta producción (`said`)."""
    s = ()
    p = 0
    d = 0
    ret = 0
    vis = ()
    said = ()


def _ptr(s, p, d=0, ret=0, vis=None, said=None):
    f = _Ptr(s[p] if 0 <= p < len(s) else ())
    f.s = s; f.p = int(p); f.d = int(d); f.ret = int(ret)
    if vis is None:                                        # recién llega: primera visita a `p`
        vis = tuple(int(i == p) for i in range(len(s) + 1))
    f.vis = vis
    f.said = said if said is not None else (0,) * len(s)
    return f


def _said(f, q):
    """La cuenta de lo dicho, con una vez más la palabra de la posición `q`."""
    return f.said[:q] + (f.said[q] + 1,) + f.said[q + 1:] if 0 <= q < len(f.said) else f.said


class _S(tuple):
    """Un estado del control, (índices, valores), que además recuerda las señales de todos los
    mecanismos, también las de franjas cerradas (`full`, índices base) y su consigna: con eso
    se mide si una franja cerrada habría distinguido lo que el control confunde."""

    def __new__(cls, s, full=(), cue=0):
        t = super().__new__(cls, s)
        t.full = tuple(full); t.cue = cue
        return t


def _key(c) -> bytes:
    return np.sort(c[0]).tobytes()


class Thinker:
    def __init__(self, n_symbols: int, *, n_cues: int = 1, memory: bool = True,
                 speak: bool = True, judge: bool = True, copy: bool = True,
                 registers: int = 0, max_steps: int = 10, budget: int = 128,
                 gamma: float = 0.95, lam: float = 0.9, lr: float = 0.5,
                 temperature: float = 1.0, epsilon: float = 0.1, reg_lr: float = 0.5,
                 say_sure: float = 0.7, branch: float = 0.0, reliability: float = 3.0,
                 protect: bool = True, patience: int = 3, hindsight: bool = True,
                 consolidate: str = "explicacion", capture: int = 2,
                 replay: int = 2, replay_size: int = 32, replay_gain: bool = True, gate: bool = False,
                 model: str = "aprendido", confidence: bool = True, reactive: bool = True,
                 replacing: bool = True,
                 decay: float = 1e-2, mixed: bool | str = "solo", clock: bool = False,
                 lookahead: bool = False, search: str = "guiada", credit: str = "estricto",
                 cogmap: bool | str = True,
                 context: bool = False,
                 doubt: float = 0.0, explain: str = "refutadas", reg_credit: str = "simple",
                 reg_reset: str = "cero", prev_io: bool | str = True, back: bool | str = True,
                 hypercorrect: float = 0.0, neuromod: dict | None = None,
                 serial: bool | dict = True, emit_credit: bool = True, orchestra: bool = True,
                 ablate: tuple = (), seed: int = 0,
                 say: dict | None = None):
        N = self.N = int(n_symbols)
        self.R = int(registers)
        self.max_steps = int(max_steps)
        self.budget = int(budget)              # nodos que puede expandir la búsqueda interna
        self.gamma, self.lam, self.lr = float(gamma), float(lam), float(lr)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)          # exploración uniforme mínima del control
        self.reg_lr = float(reg_lr)
        self.say_sure = float(say_sure)
        self.branch = float(branch)            # >0: la búsqueda abre hipótesis sobre conocimiento inconsistente
        # >0: la búsqueda paga -reliability*log(fiabilidad) por responder con una acción en un
        # estado donde esa respuesta acertó poco (estado ambiguo): prefiere juntar información
        self.reliability = float(reliability)
        self.rel: dict = {}                    # (estado, respuesta) -> [aciertos, intentos]
        self.protect = bool(protect)
        # "explicacion": marca y captura + revisión por explicación (ver docstring).
        # "paciencia": la versión anterior (lo establecido se revisa tras `patience`
        # contradicciones iguales seguidas; con registros no se protege).
        self.consolidate = str(consolidate)
        if self.consolidate == "paciencia":
            self.protect = self.protect and self.R == 0
        self.patience = int(patience)
        self.capture = int(capture)            # repeticiones consistentes para consolidar una corrección
        self._contra: dict = {}                # contradicciones consistentes pendientes por situación
        self._tags: dict = {}                  # (módulo, contenido, consigna) -> (objetivo, repeticiones)
        self._jseen: dict = {}                 # estado del juicio -> {contenido: objetivo} (ver `_judge_owns`)
        # (módulo, contenido) -> {consigna: [objetivo, episodio, contenido, confirmado, premisas]}; las premisas
        # son las consultas intermedias del camino que llevó a ese contenido (ver `_maintain`)
        self._claims: dict = {}
        self._deps: dict = {}                  # premisa (contenido) -> {(módulo, contenido, consigna)} que se apoyan en ella
        self._touched: set = set()             # contenidos del conocimiento reescritos en esta respuesta
        self._consults: list = []; self._couts: list = []   # consultas de la última respuesta y lo que dieron
        self.retracted = 0                     # afirmaciones que perdieron sus premisas
        self._explained: dict = {}             # consigna -> errores explicados por estrategia, con sus premisas
        self.reexamined = 0                    # errores cuya explicación perdió sus premisas y quedó sin otra
        self.replay = int(replay)              # episodios repetidos por respuesta (0 = sin repetición)
        self.replay_size = int(replay_size)
        # repetición por ganancia (`replay_gain`, ver `_replay`); False: la versión anterior (un episodio se
        # repite hasta que el control lo sigue por argmax y entonces se borra)
        self.replay_gain = bool(replay_gain)
        self.labile_unsure = True
        self._pending: dict = {}               # consigna -> deque de episodios sin explicar
        self.kver = 0                          # versión del conocimiento (cambia al aprender)
        self.hindsight = bool(hindsight)
        self.decay = float(decay)              # contracción L1 del control: gana la explicación más simple
        self.search = str(search)              # "guiada" (mejor primero, acotada) o "amplitud" (exhaustiva)
        # a quién se enseña si falta conocimiento: "estricto" (al primer paso que se apoyó en
        # conocimiento no establecido; si ese paso es intermedio no se enseña nada: el
        # objetivo final no dice qué debía dar un eslabón intermedio), "eslabon" (ronda 1:
        # el eslabón intermedio aprende el objetivo final) o "percepcion" (siempre a lo
        # percibido). Con "eslabon", esas marcas basura rompían el orden adverso en 1-2 de 5
        # semillas; con "estricto", 5 de 5 bien. Costo: si el control empieza por pasos
        # intermedios, esos episodios no escriben conocimiento (se aprende más lento).
        self.credit = str(credit)
        self.emit_credit = bool(emit_credit)   # EMITIR tras HABLAR se acredita como DECIR (ver `_spoke_out`)
        self.doubt = float(doubt)              # certeza perceptiva mínima para aprender de una respuesta
        # explicación perceptiva de un error: "refutadas" (una sola alternativa lleva al
        # objetivo y todas las demás están descartadas por conocimiento establecido) o
        # "unica" (basta con que una sola lleve al objetivo, aunque otras no se conozcan)
        self.explain = str(explain)
        self.reg_credit = str(reg_credit)      # "simple" o "conocido" (ver docstring)
        self.reg_reset = str(reg_reset)        # "cero" o "silencio" (ver docstring)
        # metacognición y neuromodulación (opcionales, ver `signals` y `_modulate`)
        self.hypercorrect = float(hypercorrect)
        self.neuromod = None if not neuromod else dict(
            dict(slow=0.002, fast=0.05, ne_reset=3.0, window=200, eps_boost=0.3, warmup=200, var0=1.0),
            **neuromod)
        self._surprise = SurpriseTracker(self.neuromod["slow"], self.neuromod["fast"], self.neuromod["warmup"],
                                         self.neuromod["var0"]) if self.neuromod else None
        self._reset_left = 0; self._saved_nm = None; self.resets = 0
        self._lr_gain = 1.0
        self.abstained = 0                     # respuestas de las que no aprendió por duda perceptiva
        self.blamed_inputs = 0                 # errores explicados por una sola ranura mal percibida
        self.input_credit: list = []           # [(ranura, símbolo)] de la última respuesta
        self._trust = 1.0                      # certeza de lo que usó la última respuesta
        self._reg_cert = 1.0                   # certeza de lo que escribió los registros
        self._cached = None                    # búsqueda retrospectiva ya hecha para esta respuesta
        self.gate = bool(gate)
        self.model = str(model)                # "aprendido" (SelfModel) o "perfecto" (ejecuta la red)
        self.confidence = bool(confidence)     # el control ve la confianza del modelo interno
        # `ablate`: apaga reglas de crédito, sólo para las pruebas causales (ver `_ABLATIONS` y el docstring)
        self.ablate = frozenset(ablate)
        if self.ablate - set(_ABLATIONS):
            raise ValueError(f"ablaciones desconocidas: {sorted(self.ablate - set(_ABLATIONS))}")
        self.reactive = bool(reactive)         # la búsqueda sólo acepta caminos que un control reactivo puede seguir
        self.replacing = bool(replacing)       # la traza del crítico se reemplaza
        self.M = SelfModel(say_sure)
        self.blame = np.zeros(2, dtype=np.int64)       # errores atribuidos a [estrategia, conocimiento]
        self.expanded = 0                              # nodos expandidos por la búsqueda (costo)
        self.replayed = 0                              # episodios repetidos
        self.revised = np.zeros(3, dtype=np.int64)     # revisiones [misma consigna, ganó la nueva, ganó la vieja]
        self.rng = np.random.default_rng(seed)
        self.fast = FastMemory(N) if memory else None
        acts = [SAY]
        if memory:
            acts += ([COPY] if copy else []) + [FOLLOW, EMIT]
        acts += ([SPEAK] if speak else []) + ([JUDGE] if judge else [])
        # Con `back` lo que precedió al foco se consulta al retroceder: el control lo ve (cuántos
        # predecesores y si el predecesor es lo sostenido) sólo después de RETROCEDER. El recuerdo
        # hacia adelante es automático y el inverso no (asimetría hacia adelante del recuerdo:
        # Kahana, 1996). Con la señal siempre visible, el control aprendía un atajo posicional en
        # la transitiva («si X no tiene predecesor, SÍ; si no, juzgar NO») que acierta ~96 % con
        # órdenes de 3-4 y falla los SÍ con órdenes de 8. "automatico": la versión anterior
        # (señal siempre visible, sin coincidencia con lo sostenido), como ablación.
        # Sin memoria episódica no hay relaciones que recorrer al revés: `back` no existe (ni la
        # acción ni sus señales). Antes las señales sumaban dimensiones al estado igual, y eso
        # cambiaba el azar inicial del escritor de registros (el acarreo decimal con un registro,
        # sin memoria, dependía de si `back` estaba encendido).
        back = back if memory else False
        self._back_match = bool(back) and back not in ("sin_senal", "automatico")
        self._back_auto = back == "automatico"
        # Consultar lo que precedió no borra lo que se tenía en mente: si nada precedió, el foco
        # queda y el control ve que la consulta falló (una señal propia: «retrocedí y llegué al
        # primero» y «no pude retroceder» dejan el mismo foco sin predecesor, pero piden cosas
        # distintas). Antes un RETROCEDER fallido vaciaba el foco y, como los predecesores sólo
        # se ven al retroceder, desde el primero de una cadena no se podía seguir (el inverso a
        # través de la arista no observada de un anillo fallaba siempre).
        self._back_keep = back is True
        self._back_count = True                    # (prueba causal: cuántos predecesores)
        self.back = back if back == "sin_senal" else bool(back)
        if memory and self.back:
            acts.append(BACK)
        # modo serial (`serial`, ver `_serial_focus`): la pregunta de cada respuesta es un ancla
        # sobre la oración leída, que persiste entre respuestas del episodio
        self.serial = bool(serial) and memory
        # valores por defecto: los de mini-SCAN (composición 2), con la imitación de la trayectoria
        sc = dict(glance=(-3, 0), ctl=(-4, 4), dwell=10, ret=True, gist=False, prior=3.0, xsit=0.3, realign=True,
                  imitate=3.0, traj=True, beam=2, reuse=1.0, far=0.5, fit_rounds=5)
        sc.update(serial if isinstance(serial, dict) else {})
        self._sc = sc
        self._glances = [r for r in range(int(sc["glance"][0]), int(sc["glance"][1]) + 1) if r != 0] if self.serial else []
        # recordar@r: decir el significado que las demostraciones del episodio le dan a la palabra a
        # distancia r del ancla (memoria episódica; ver `demo`)
        self._recalls = ([0] + self._glances) if self.serial else []
        self._a_rec = _GLANCE + len(self._glances)
        if self.serial:
            acts += ([RETURN] if sc["ret"] else []) + [_GLANCE + k for k in range(len(self._glances))]
            acts += [self._a_rec + k for k in range(len(self._recalls))]
        self._n_act = (self._a_rec + len(self._recalls)) if self.serial else _N_ACTIONS + (1 if self.back else 0)
        self.actions = np.array(acts)
        # contenido (lo que ve la memoria de largo plazo): foco | registros. El recuerdo no
        # entra: para usarlo hay que copiarlo o llevarlo al foco (acciones del control).
        # En modo serial, el foco es la palabra sobre la que se dice (el ancla o la mirada).
        self.o_reg = N
        self.D_content = N + 2 * self.R
        # estado (lo que ve el controlador)
        self.n_cues = int(n_cues)
        self.clock = bool(clock)               # reloj absoluto (sólo para comparar con la versión anterior)
        self.lookahead = bool(lookahead)       # «¿el recuerdo sigue?» (ídem)
        o = 1                                  # 0: sesgo
        self.o_cue = o; o += self.n_cues
        self.o_last = o; o += self._n_act + 1  # copia eferente: nada / acción anterior
        self.o_mem = o; o += 3                 # recuerdo: nada / uno / varios
        self.o_match = o; o += 4               # ¿foco sostenido? ¿recuerdo sostenido?
        self.o_sreg = o; o += 2 * self.R
        self.o_clock = o; o += (self.max_steps + 1) if self.clock else 0
        self.o_look = o; o += 2 if self.lookahead else 0
        # compuerta: [es compuerta] ¿foco vacío? ¿sostén vacío? | sostén: nada / 1.er ítem / posterior
        self.o_gate = o; o += 8 if self.gate else 0
        self.o_conf = o; o += 4 if self.confidence else 0   # confianza: ¿juicio fiable? ¿conocimiento fiable?
        # respuesta y recompensa previas (`prev_io`): 5 para el foco y 5 para el ítem de la compuerta
        self.prev_io = prev_io if prev_io == "separado" else bool(prev_io)
        self.o_prev = o; o += 10 if self.prev_io else 0
        # predecesores: nada / uno / varios (`back`), ¿es lo sostenido?, ¿la consulta falló?
        self.o_back = o; o += ((5 if self._back_match else 3) + int(self._back_keep)) if self.back is True else 0
        # completitud del mapa (`cogmap`, ver `bioelastic.cogmap`): sin mapa / a medio armar / completo
        # ablaciones: "sin_posicion", "sin_tamano" (sin tamaño esperado), "sin_juicio" (sin
        # crédito al juicio como módulo candidato)
        self.cogmap = bool(cogmap)
        self._cm_pos = self.cogmap and cogmap != "sin_posicion"
        self._cm_size = self.cogmap and cogmap != "sin_tamano"
        self._cm_judge = self.cogmap and cogmap != "sin_juicio"
        self.o_map = o; o += 3 if self.cogmap else 0
        # posición en la estructura (`cogmap`): la completitud del mapa conjugada con la vecindad
        # del foco (cuántos sucesores y predecesores: principio, medio o final de la estructura)
        # y la acción recién hecha (integración del camino) conjugada con esa vecindad
        self.o_pos = o; o += (36 + (self._n_act + 1) * 12) if self._cm_pos else 0
        # modo serial (ver `_ser_state`): la oración alrededor del ancla, cada palabra con su
        # distancia y conjugada con cuántas respuestas lleva el ancla ahí; esa cuenta sola; si ya
        # volvió; principio / medio / final; y (`gist`) qué palabras tiene la oración, sin orden
        self.o_ser = o
        if self.serial:
            self._sdmax = int(sc["dwell"])
            self._cw = (int(sc["ctl"][0]), int(sc["ctl"][1]))
            self._o_cls = o + (self._cw[1] - self._cw[0] + 1) * (N + 1) * (self._sdmax + 1)
            self._o_ser2 = self._o_cls + (self._cw[1] - self._cw[0] + 1) * 2 * (self._sdmax + 1)
            self._o_vis = self._o_ser2 + (self._sdmax + 1) + 2 + 3 + (N if sc["gist"] else 0)
            o = self._o_vis + (N + 2) * 4
            self._o_epi = o                                # ¿la palabra tiene significado en las demostraciones?
            o += (self._cw[1] - self._cw[0] + 1) * 2 * (self._sdmax + 1)
        self._o_ser_end = o
        self._mapc = 0
        if self.cogmap:
            from .cogmap import SizePrior
            self._map_size = SizePrior()               # tamaño típico de un mapa completo
        self.D_base = o
        # orquesta (`orchestra`, ver `_on`): cada mecanismo es una franja por consigna, cerrada al
        # nacer; cerrada no existe para el control de esa consigna. Rangos del estado de cada uno.
        self.orchestra = bool(orchestra)
        self._ranges = {}
        if self.prev_io:
            self._ranges["prev_io"] = [(self.o_prev, self.o_prev + 10)]
        if self.back and BACK in self.actions:
            self._ranges["back"] = [(self.o_back, self.o_map)]     # (sin señales con back="sin_senal")
        if self.cogmap:
            self._ranges["cogmap"] = [(self.o_map, self.o_map + 3)] + ([(self.o_pos, self.o_ser)] if self._cm_pos else [])
        if judge:                                          # JUZGAR y su señal «¿juicio fiable?»
            self._ranges["judge"] = [(self.o_conf, self.o_conf + 2)] if self.confidence else []
        self._mech_of = np.full(self.D_base, -1, dtype=np.int64)   # índice base -> mecanismo (-1: núcleo)
        self._mechs = tuple(self._ranges)
        for j, m in enumerate(self._mechs):
            for lo, hi in self._ranges[m]:
                self._mech_of[lo:hi] = j
        self._open: dict = {m: set() for m in self._mechs}    # consignas con la franja abierta
        self._probe = None                                  # franja abierta a prueba (contrafáctico)
        self._alias: dict = {}                              # (consigna, estado) -> {mecanismo: {código: {acción: n}}}
        self._expl: dict = {}                               # (consigna, mecanismo) -> [explicados, promedio]
        self._jtab: dict = {}                               # (consigna, estado del juicio) -> {objetivo: n}
        self._jctx: dict = {}                               # (consigna, estado del juicio) -> {pregunta: último objetivo}
        self._sit_expl: dict = {}                           # situación -> objetivo del último error explicado (`_follow`)
        self._sit = None
        self._jrefuted: set = set()                         # consignas donde el juicio se cerró por refutación
        self._jhits: dict = {}                              # consigna -> estados del juicio que explicaron errores
        self.opened: list = []                              # (episodio, consigna, mecanismo, motivo)
        self._n_ep = 0
        # (con la orquesta, también con conjuntos de tareas la consigna se conjuga: cada conjunto es el
        # control de una consigna; sin ella, el conjunto que rige reemplaza a la consigna)
        self.mixed = mixed if (mixed and self.n_cues > 1) else False
        self._shared = self.mixed != "solo"            # "solo": sólo señales conjugadas con la consigna
        self.D_state = self.D_base * (1 + self.n_cues) if self.mixed else self.D_base
        self.say = BioElasticNet(self.D_content, N, seed=seed, **(say or {}))
        self.Wc = np.zeros((self._n_act, self.D_state))    # control (y compuerta)
        if self.serial and sc.get("prior", 0.0):
            self._serial_prior(float(sc["prior"]))
        self._sol_focus = None
        self._td_actor = not (self.serial and sc.get("td_actor", True) is False)   # (ablación del actor por TD)
        # peso de la imitación de la búsqueda (el control aprende el camino que halló la búsqueda
        # retrospectiva), relativo al de TD; 1 es la versión anterior
        self._imitate = float(sc.get("imitate", 1.0)) if self.serial else 1.0
        # juicio (estado -> respuesta): prototipos conjuntivos sobre el estado, para que un
        # estado ambiguo quede ambiguo y no herede confianza de los vecinos
        self.judge = BioElasticNet(self.D_state, N, seed=seed + 1) if judge else None
        # escritura de registros: pesos iniciales al azar para romper la simetría
        # (con la orquesta, el azar de las entradas que agregan los mecanismos sale de otro generador:
        # con sus franjas cerradas, el escritor nace igual que en la red sin ellos; si no, encender un
        # mecanismo cambiaba qué convención adoptaba el acarreo decimal con un registro)
        add = np.zeros(self.D_base, dtype=bool)
        for m in ("prev_io", "back", "cogmap"):
            for lo, hi in self._ranges.get(m, ()):
                add[lo:hi] = True
        mask = np.concatenate([np.zeros(self.D_content, dtype=bool), np.tile(add, self.D_state // self.D_base)])
        if not (self.orchestra and mask.any()):
            self.Wr = self.rng.normal(0.0, 1.0, (self.R, 2, self.D_content + self.D_state))
        else:
            self.Wr = np.zeros((self.R, 2, self.D_content + self.D_state))
            self.Wr[:, :, ~mask] = self.rng.normal(0.0, 1.0, (self.R, 2, int((~mask).sum())))
            self.Wr[:, :, mask] = np.random.default_rng(seed + 7).normal(0.0, 1.0, (self.R, 2, int(mask.sum())))
        self.Wr0 = np.zeros((self.R, 2))                   # escritura al inicio (reg_reset="escrito")
        self.wv = np.zeros(self.D_state)                   # crítico
        self.plastic = True
        self.decisions = np.zeros(self._n_act, dtype=np.int64)
        self._V = None
        self._ctl_gain = 1.0                               # ganancia de la plasticidad del control
        self._trial_td = False                             # TD con horizonte de un ensayo (ver `feedback`)
        if self.serial and sc.get("trial_td", False):
            self._trial_td = True                          # TD con horizonte de una respuesta (ver `feedback`)
        self._trial_choice = "horizonte" not in self.ablate   # lo mismo fuera del modo serial (ver `feedback`)
        if self.fast is not None:
            self.fast.context = bool(context)              # contexto temporal (ver `FastMemory`)
        # crédito transituacional (`serial["xsit"]`): en cuántos episodios apareció cada palabra en la
        # oración, cada símbolo en lo que hubo que producir, y los dos juntos
        self._xs = dict(n=0, w=np.zeros(N), s=np.zeros(N), ws=np.zeros((N, N))) if self.serial else None
        self._xs_ep: set = set()
        self._sent: list = []                              # modo serial: la oración que se está leyendo
        self._instr: tuple = ()                            # la última oración completa (la consigna)
        self._ptr = None                                   # puntero persistente (un `_Ptr`) o None
        self._demos: list = []                             # demostraciones del episodio (ver `demo`)
        self._ep_mean: dict = {}                           # palabra -> símbolo, según las demostraciones
        self._Wf = None                                    # pesos rápidos del control (duran el episodio)
        # imitación de la trayectoria entera del episodio (`serial["traj"]`, ver `_traj_step`)
        self._traj = bool(self.serial and sc.get("traj", False))
        self._beam = None                                  # hipótesis de alineación del episodio
        self._traj_done: list = []                         # tramos ya cerrados (el haz se vació)
        self._traj_seen: dict = {}                         # estado -> acción de los tramos cerrados
        self._traj_n = [0, 0]                              # objetivos del episodio, veces que se vació
        self.traj_stats: dict = {}                         # (medida, largo de la salida) -> cuenta
        self.reset()

    # ------------------------------------------------------------------ modo serial
    def _judge_owns(self, target: int, cue):
        """¿De quién es el objetivo de una respuesta juzgada (fuera del modo serial)? El juicio ve
        el estado del proceso, no el contenido: sólo puede ser la causa de objetivos que son función
        del estado. Devuelve None si el juicio es el módulo candidato, o "contenido" si la evidencia
        dice que el objetivo depende del contenido que tenía delante: (a) el conocimiento sobre ese
        contenido ya da el objetivo, (b) tiene una corrección marcada hacia el objetivo (una revisión
        en curso), o (c) en este mismo estado del juicio otro contenido tuvo otro objetivo. (Sin esto,
        con el juicio disponible el control pasaba a JUZGAR cuando DECIR fallaba, y el juicio aprendía
        objetivos de un contenido sobre un estado ciego al contenido: la revisión del conocimiento no
        llegaba a consolidarse y contenidos sin confirmar dejaban de refutar alternativas.)"""
        c = getattr(self, "_jc", None)
        if c is None or not len(c[0]) or self._js is None:
            return None
        ck = _key(c)
        seen = self._jseen.setdefault(_key(self._js), {})
        prev = dict(seen)
        seen[ck] = int(target)
        if self._know(c)[0] == target:
            return "contenido"
        tag = self._tags.get((("say", ck), cue))
        if tag is not None and tag[0] == target:
            return "contenido"
        if any(k != ck and t != target for k, t in prev.items()):
            return "contenido"
        return None

    def _is_ser_state(self, s_idx) -> bool:
        """¿Es un estado de una respuesta serial (sobre el ancla)? Lo serial se activa por episodio:
        con oración leída y `answer(None)`; el resto de las tareas sigue igual que sin la opción."""
        if not self.serial or not len(s_idx):
            return False
        i = np.asarray(s_idx) % self.D_base
        return bool(np.any((i >= self.o_ser) & (i < self._o_ser_end)))

    def _glance_of(self, a: int) -> int:
        """Distancia al ancla de la palabra sobre la que dice (o recuerda) la acción `a` (DECIR: 0)."""
        if self._is_recall(a):
            return self._recalls[a - self._a_rec]
        return 0 if a == SAY else self._glances[a - _GLANCE]

    def _is_say(self, a: int) -> bool:
        return a == SAY or (self.serial and _GLANCE <= a < self._a_rec)

    def _is_recall(self, a: int) -> bool:
        return self.serial and a >= self._a_rec

    def _says_word(self, a: int) -> bool:
        """DECIR, una mirada o recordar: la respuesta sale de una palabra de la oración."""
        return self._is_say(a) or self._is_recall(a)

    # ------------------------------------------------------------------ demostraciones del episodio
    def demo(self, words, outputs):
        """Una demostración: una instrucción y lo que produjo (los ejemplos de estudio de Lake y
        Baroni, 2023). Queda en la memoria episódica del episodio: da el significado de una palabra
        (`_ep_meaning`) y, alineada con la misma búsqueda que `traj`, una trayectoria que el control
        imita en pesos rápidos que duran el episodio (`_demo_fit`). Con los pesos lentos
        congelados, lo nuevo del episodio sale de acá."""
        w = tuple(int(x) for x in words); o = tuple(int(x) for x in outputs)
        self._demos.append((w, o))
        if len(w) == 1 and len(o) == 1:                    # la clave más específica: «w ->» sola
            self._ep_mean[w[0]] = o[0]
        self._Wf = None                                    # se vuelve a ajustar con todo lo visto

    def _ep_meaning(self, w: int) -> int:
        return self._ep_mean.get(int(w), -1)

    def _word_at(self, f, r):
        q = f.p + r
        return int(f.s[q][0]) if 0 <= q < len(f.s) and len(f.s[q]) else -1

    def _demo_fit(self):
        """Pesos rápidos del control (imitación en contexto): cada demostración se alinea como una
        producción serial (la oración de la instrucción, sus salidas y el juicio «terminé» si ya
        está establecido) y su trayectoria se imita en `_Wf`, que se borra al cerrar el episodio."""
        if not self.serial or not self._demos:
            return
        self._Wf = np.zeros_like(self.Wc)
        fin = self._fin_symbol()
        cue, reg, given = 0, self.reg.copy(), frozenset()
        for _ in range(int(self._sc.get("fit_rounds", 1))):   # repaso de las demostraciones en el episodio
            for words, outs in self._demos:
                if len(words) < 2:                         # las de una palabra ya dan el significado
                    continue
                sent = tuple((w,) for w in words)
                beam = [(0.0, _ptr(sent, 0), [], {})]
                for t in list(outs) + ([fin] if fin >= 0 else []):
                    new = self._align_answer(int(t), beam, ((beam[0][1],), cue, reg, given, ()),
                                             int(self._sc.get("beam", 4)))
                    if not new:
                        break
                    beam = new
                best = min(beam, key=lambda h: h[0])
                if best[2]:
                    self._teach_control([best[2]], fast=True)

    def _fin_symbol(self) -> int:
        """Lo que el juicio del modo serial da por establecido («terminé»), o -1."""
        if self.judge is None:
            return -1
        f = _ptr(((0,),), 0)
        js = self._base(self._state(0, -1, 0, f, _NONE, frozenset()))
        o, sure = self._sim("judge", js)
        return int(o) if sure else -1

    def _glance_content(self, f: _Ptr, r: int):
        """Contenido de DECIR en modo serial: la palabra que está a distancia `r` del ancla, sola
        (más los registros). Lo de largo plazo guarda significados por palabra; el orden y la
        estructura los ve el control (ver `_ser_state`)."""
        q = f.p + r
        return self._content(f.s[q] if 0 <= q < len(f.s) else ())

    def _serial_prior(self, w: float):
        """Sesgo inicial declarado del control (`serial["prior"]`): correspondencia uno a uno y
        concatenación icónica (Lake y Baroni, 2023, los sesgos de las personas al aprender
        instrucciones). Cada palabra da una respuesta y la salida sigue el orden de la entrada:
        sin respuestas en la posición, DECIR la palabra del ancla; con alguna, SEGUIR; pasado el
        final, JUZGAR (que la oración terminó). Son pesos iniciales: lo que se aparte de eso se
        aprende igual que el resto del control (y la contracción L1 los gasta si no sirven)."""
        o = self._o_ser2
        if SAY in self.actions:
            self.Wc[SAY, o] += w                           # todavía no respondió con el ancla ahí
        if FOLLOW in self.actions:
            self.Wc[FOLLOW, o + 1:o + self._sdmax + 1] += w
        if JUDGE in self.actions:
            self.Wc[JUDGE, o + self._sdmax + 3 + 2] += 2.0 * w   # pasado el final

    def _ser_state(self, f: _Ptr) -> list:
        """Señales del modo serial para el control: cada palabra de la oración entre `ctl[0]` y
        `ctl[1]` posiciones del ancla (y el borde de la oración), conjugada con su distancia y con
        cuántas respuestas lleva el ancla en esa posición (`dwell`, la última acumula); con `cls`,
        lo mismo para si esa palabra tiene un significado establecido en lo de largo plazo (una
        clase de palabra que sale del propio conocimiento, compartida entre palabras: lo que se
        aprende para «walk» vale para «jump» si las dos ya significan algo); la cuenta sola; si
        ya volvió al principio; principio / medio / final; con `gist`, qué palabras tiene la
        oración. El control ve el orden; lo de largo plazo, cada palabra por separado."""
        N, D1 = self.N, self._sdmax + 1
        d = min(f.d, self._sdmax)
        s, p, n = f.s, f.p, len(f.s)
        c0, c1 = self._cw
        out = []
        for r in range(c0, c1 + 1):
            q = p + r
            if 0 <= q < n:
                out += [self.o_ser + ((r - c0) * (N + 1) + int(t)) * D1 + d for t in s[q]]
                if self._sc.get("cls", True):          # ¿esa palabra tiene un significado establecido?
                    known = int(self._sim("say", self._content(s[q]))[1])
                    out.append(self._o_cls + ((r - c0) * 2 + known) * D1 + d)
            elif (q == -1 or q == n) and abs(r) <= 1:      # el borde de la oración, sólo al lado del ancla
                out.append(self.o_ser + ((r - c0) * (N + 1) + N) * D1 + d)
                # (el borde visto de lejos es una cuenta de posiciones: con oraciones de hasta 4
                # palabras el control aprendía «FIN cuando el principio está a 4» y fallaba con 5)
        o = self._o_ser2
        out += [o + d, o + D1 + int(bool(f.ret)), o + D1 + 2 + (0 if p == 0 else 2 if p >= n else 1)]
        if self._sc["gist"]:
            out += [o + D1 + 5 + int(t) for t in sorted({t for it in s for t in it})]
        # cuántas veces llegó el ancla a esta posición (1, 2, 3, 4 o más), con la palabra y sola:
        # volver a pasar por un lugar es distinto de la primera vez (repetir, o terminar al volver)
        v = min(max(f.vis[p] if p < len(f.vis) else 1, 1), 4) - 1
        w = int(f[0]) if len(f) else N
        out += [self._o_vis + w * 4 + v, self._o_vis + (N + 1) * 4 + v]
        if self._ep_mean:                                  # ¿cada palabra tiene significado en las demostraciones?
            for r in range(c0, c1 + 1):                    # (una clase de palabra del episodio, como `cls`)
                q = p + r
                if 0 <= q < n and len(s[q]):
                    has = int(self._ep_meaning(int(s[q][0])) >= 0)
                    out.append(self._o_epi + ((r - c0) * 2 + has) * D1 + d)
        return out

    def _xs_count(self, sent, targets):
        """Aprendizaje transituacional (Smith y Yu, 2008): cada episodio suma qué palabras tuvo la
        oración y qué símbolos hubo que producir, sin saber qué palabra causó qué símbolo."""
        X = self._xs
        words = sorted({int(t) for it in sent for t in it})
        syms = sorted(int(t) for t in targets)
        X["n"] += 1
        X["w"][words] += 1
        X["s"][syms] += 1
        X["ws"][np.ix_(words, syms)] += 1

    def _xs_cause(self, target: int):
        """La palabra de la oración que más probablemente causó `target`: la de mayor contingencia
        ΔP = P(símbolo | palabra) - P(símbolo | sin la palabra), con suavizado de Laplace, si supera
        `serial["xsit"]`. Exclusividad mutua (Markman y Wachtel, 1988), como sesgo declarado: una
        palabra cuyo significado ya está establecido y es otro no es candidata."""
        X = self._xs
        if X["n"] < 1:
            return None
        best, top = None, float(self._sc["xsit"])
        for w in sorted({int(t) for it in self._instr for t in it}):
            nw, nws = X["w"][w], X["ws"][w, target]
            if nw < 3 or X["n"] - nw < 3:                  # sin episodios con y sin la palabra no hay contraste
                continue
            dp = (nws + 1.0) / (nw + 2.0) - (X["s"][target] - nws + 1.0) / (X["n"] - nw + 2.0)
            if dp <= top:
                continue
            out, sure = self._know(self._content((w,)))
            if sure and out != target:
                continue
            best, top = w, dp
        return best

    def _xs_process(self, target: int) -> bool:
        """¿El símbolo es del proceso y no de ninguna palabra? Con evidencia: apareció en bastantes
        episodios (al menos 5, de al menos 10) y ninguna palabra de la oración lo explica. Antes de
        eso no se le enseña nada al juicio (al principio ningún símbolo tiene causa todavía)."""
        X = self._xs
        return X["n"] >= 10 and X["s"][target] >= 5 and self._xs_cause(target) is None

    def _serial_focus(self) -> _Ptr:
        """El puntero al empezar una respuesta: donde quedó la respuesta anterior (con una
        respuesta más en esa posición) o, con una oración nueva, su principio. La oración es la
        última que se leyó (`_instr`, se arma en `observe`)."""
        if self._ptr is None or self._ptr.s is not self._instr:
            if self._beam:                                 # (traj) otra oración: cierra el tramo de la anterior
                best = min(self._beam, key=lambda h: h[0])
                self._traj_done.append(best[2]); self._traj_seen = best[3]; self._beam = None
            self._ptr = _ptr(self._instr, 0)
            if self._demos and self._Wf is None:           # imitación en contexto de las demostraciones
                self._demo_fit()
        return self._ptr

    def _traj_step(self, target: int):
        """Imitación de la trayectoria del episodio (`serial["traj"]`): alineación en retrospectiva
        por haz. Cada hipótesis es una manera de haber producido todos los objetivos del episodio
        hasta acá (costo, el puntero completo, los pasos y estado -> acción). Con el objetivo nuevo,
        el haz se extiende con una respuesta (movimientos del ancla y después DECIR, una mirada o
        JUZGAR) cuyo desenlace, con conocimiento establecido, es el objetivo (`_align_answer`): se
        quedan las `serial["beam"]` extensiones más baratas, una por estado del puntero. Devuelve la
        mejor, o None si ninguna explica el objetivo: entonces el tramo explicado hasta acá queda
        cerrado (se imita igual) y la alineación recomienza en la respuesta siguiente, desde donde
        quedó el ancla."""
        if self._beam is None:
            self._beam = [(0.0, self._q[0][0], [], dict(self._traj_seen))]
        K = int(self._sc.get("beam", 4))
        new = self._align_answer(target, self._beam, self._episode(), K)
        self._traj_n[0] += 1
        if not new:
            self._traj_n[1] += 1
            best = min(self._beam, key=lambda h: h[0])
            if best[2]:
                self._traj_done.append(best[2])
            self._traj_seen = best[3]
            self._beam = None
            return None
        self._beam = new
        return new[0]

    def _align_answer(self, target, beam, ep, K):
        """Extiende el haz con una respuesta que dé `target` con conocimiento establecido: una sola
        búsqueda guiada por la propia política (como `_search`) desde todas las hipótesis a la vez,
        cada una con su costo, que se detiene al hallar las `K` extensiones más baratas con estados
        del puntero distintos (o al agotar el presupuesto). Exige la reactividad de todo el episodio
        (en un estado que la hipótesis ya visitó, la misma acción) y suma al costo de decir dos sesgos
        declarados: uno a uno (`serial["reuse"]`: decir otra vez una posición ya dicha en esta
        producción) y el ancla sobre la palabra que se produce (`serial["far"]` por unidad de
        distancia de la mirada). Devuelve las hipótesis nuevas, de la más barata a la más cara."""
        items, cue, reg, given, events = ep
        prev = getattr(items, "prev", None)
        if self.fast is not None:
            rec = lambda f: _recall_events(events, f)  # noqa: E731
        else:
            rec = lambda f: _NONE  # noqa: E731
        if self.back and self.fast is not None:
            rbk = lambda f: _recall_back(events, f)  # noqa: E731
        else:
            rbk = lambda f: None  # noqa: E731
        mapc = self._map_of(events)
        reuse, far = float(self._sc.get("reuse", 0.0)), float(self._sc.get("far", 0.0))
        tie = itertools.count()
        # nodo: (costo, desempate, tipo, foco, hipótesis, recuerdo, última, reloj, camino de esta respuesta)
        heap = [(h[0], next(tie), "t", h[1], i, rec(h[1]), -1, 0, []) for i, h in enumerate(beam)]
        heapq.heapify(heap)
        out: dict = {}; n = 0
        while heap and n < self.budget and len(out) < K:
            cost, _, kind, focus, i, recall, last, clock, path = heapq.heappop(heap)
            if kind == "s":
                a = last
                said = _said(focus, focus.p + self._glance_of(a)) if self._says_word(a) else focus.said
                nf = _ptr(focus.s, focus.p, focus.d + 1, focus.ret, focus.vis, said)
                key = (nf.p, nf.d, nf.ret, nf.vis, nf.said)
                if key not in out:                         # (sale en orden de costo: el primero es el mejor)
                    seen = dict(beam[i][3])
                    seen.update((st[0].tobytes(), int(act)) for st, _, act in path)
                    out[key] = (cost, nf, beam[i][2] + path, seen)
                continue
            n += 1; self.expanded += 1
            bk = rbk(focus)
            s = self._state(cue, last, clock, focus, recall, given, reg, None, prev, bk, mapc)
            allowed = self._allowed(clock, focus, events, cue)
            q = (1.0 - self.epsilon) * self._policy(*s, allowed) + self.epsilon / len(allowed)
            c = self._content(focus, reg=reg)
            forced = beam[i][3].get(s[0].tobytes()) if self.reactive else None
            if forced is None:
                forced = self._forced(s, path)
            for k, a in enumerate(allowed):
                a = int(a)
                if forced is not None and a != forced:
                    continue
                step = path + [(s, allowed, a)]
                cst = cost - float(np.log(q[k]))
                if a in _INTERNAL:
                    for f in self._successors(a, focus, recall, c, None, bk):
                        heapq.heappush(heap, (cst, next(tie), "t", f, i, rec(f), a, clock + 1, step))
                    continue
                o, sure = self._outcome(a, focus, recall, c, s, None)
                if not (sure and o == target):
                    continue
                if self.reliability:
                    ok, n_try = self.rel.get((s[0].tobytes(), a), (0, 0))
                    cst -= self.reliability * float(np.log((ok + 1.0) / (n_try + 2.0)))
                if isinstance(focus, _Ptr) and self._says_word(a):
                    r = self._glance_of(a)
                    cst += reuse * min(focus.said[focus.p + r], 1) + far * abs(r)
                heapq.heappush(heap, (cst, next(tie), "s", focus, i, None, a, clock, step))
        return sorted(out.values(), key=lambda h: h[0])

    def _traj_close(self):
        """Cierra la alineación del episodio: el control imita la trayectoria entera de la mejor
        hipótesis (y los tramos cerrados antes, si el haz se vació), con el peso de la imitación."""
        segs = list(self._traj_done)
        if self._beam:
            segs.append(min(self._beam, key=lambda h: h[0])[2])
        n, dead = self._traj_n
        if n and self.plastic:
            L = "1-2" if n <= 3 else "3-4" if n <= 5 else "5-8" if n <= 9 else "9-16" if n <= 17 else "17+"
            st = self.traj_stats
            for k, v in (("episodios", 1), ("episodios con el haz vacío", int(dead > 0)), ("veces que se vació", dead),
                         ("respuestas", n), ("respuestas imitadas", sum(sum(int(a) == JUDGE or self._says_word(int(a))
                                                                            for _, _, a in sg) for sg in segs))):
                st[(k, L)] = st.get((k, L), 0) + v
            for sg in segs:
                if sg:
                    self._teach_control([sg])
        self._beam = None; self._traj_done = []; self._traj_seen = {}; self._traj_n = [0, 0]

    # ------------------------------------------------------------------ episodio
    def reset(self):
        """Empieza un episodio (y cierra el anterior con su última actualización TD)."""
        if self.plastic and self._V is not None:
            self._update(self._r - self._V)
        self.Ec = np.zeros_like(self.Wc); self.Er = np.zeros_like(self.Wr); self.ev = np.zeros_like(self.wv)
        self._V = None; self._r = 0.0
        self._n_ep += 1
        # registros al empezar: "cero" (versión anterior: valen 0, un valor con significado)
        # o "silencio" (ninguna de sus dos neuronas activa: todavía no se escribió nada)
        self.reg = np.full(self.R, -1 if self.reg_reset == "silencio" else 0, dtype=np.int64)
        self._start = True                                 # todavía no respondió en este episodio
        self._reg_cert = 1.0
        self._out = -1; self._path = []
        self._wx = None                                    # entrada con la que se escribieron los registros
        self._cf = None                                    # contenido de la última respuesta dicha
        self._js = None                                    # estado de la última respuesta juzgada
        if self.fast is not None:
            if self.cogmap and self.plastic:               # conocimiento estructural entre episodios
                self._map_size.learn(self.fast.events)
            self.fast.reset()
        self._obs = []                                     # lo percibido sin responder: (símbolos, certeza, alternativas)
        self._prev = None                                  # (respuesta, ¿premiada?) del último ensayo (`prev_io`)
        if self._traj:
            self._traj_close()
        if self.serial and self.plastic and self._instr and self._xs_ep:
            self._xs_count(self._instr, self._xs_ep)
        self._xs_ep = set()
        self._sent = []; self._instr = (); self._ptr = None   # modo serial
        self._demos = []; self._ep_mean = {}; self._Wf = None
        self._ser_ep = False
        self.say.reset_context()
        if self.judge is not None:
            self.judge.reset_context()

    @staticmethod
    def _tok(tokens) -> tuple:
        if tokens is None:
            return ()
        if isinstance(tokens, (int, np.integer)):
            return (int(tokens),)
        return tuple(int(t) for t in tokens)

    # ------------------------------------------------------------------ espacio de trabajo
    def _recall(self, focus):
        return self.fast.recall(focus) if self.fast is not None else _NONE

    @staticmethod
    def _best(recall):
        return int(recall[0][np.argmax(recall[1])]) if len(recall[0]) else -1

    def _content(self, focus, recall=None, reg=None):
        reg = self.reg if reg is None else reg
        idx = list(focus); val = [1.0] * len(focus)
        for b in range(self.R):
            if reg[b] >= 0:                                # en silencio no aporta nada
                idx.append(self.o_reg + 2 * b + int(reg[b])); val.append(1.0)
        return np.array(idx, dtype=np.int64), np.array(val, dtype=np.float32)

    def _on(self, m: str, cue) -> bool:
        """¿La franja del mecanismo `m` está abierta para la consigna? (Sin `orchestra`, todo
        mecanismo encendido entra en todas las consignas: la versión anterior.)"""
        if not self.orchestra:
            return True
        if self._ser_ep and m in ("judge", "back"):
            # en lo serial JUZGAR («terminé», FIN) y RETROCEDER están siempre (ver `_allowed`): con la
            # acción van sus señales («¿juicio fiable?», lo que trae RETROCEDER). Media franja abierta
            # (la acción sin sus señales) cambiaba el estado del control de lo serial respecto de la
            # red sin la orquesta; abiertas, sin prev_io ni cogmap, lo serial es idéntico a
            # orchestra=False (P1 semilla 1, una pasada: 0.174 las dos; 0.036 con las franjas cerradas,
            # pero una pasada de P1 oscila entre 0.13 y 0.42 en la misma corrida: no es una medida
            # del efecto).
            return True
        return m == self._probe or cue in self._open.get(m, ())

    def _finish_state(self, idx, cue):
        """El estado que ve el control de la consigna. Con `orchestra`, las señales de los
        mecanismos con la franja cerrada no están: con todas cerradas, el estado es el de la red sin
        los mecanismos. Abrir una franja suma términos con pesos en cero (un residuo, como un módulo
        nuevo de CompoNet: Malagón et al., 2024); la escala sigue siendo la de siempre, 1/sqrt(señales
        activas). (Con la escala fijada sólo por el núcleo, para no achicar los términos que ya había,
        Harlow congelado con `prev_io` caía de 1.00 a 0.91 en el ensayo 2 en adelante.)"""
        full = idx
        if self.orchestra and self._mechs:
            mo = self._mech_of
            idx = [i for i in idx if mo[i] < 0 or self._on(self._mechs[mo[i]], cue)]
        if self.mixed:                                     # cada señal, también conjugada con la consigna
            idx = (idx if self._shared else []) + [(1 + cue) * self.D_base + i for i in idx]
        idx = np.array(idx, dtype=np.int64)
        return _S((idx, np.full(len(idx), 1.0 / np.sqrt(len(idx)), dtype=np.float32)), full, cue)

    def _prev_code(self, toks, prev) -> list:
        """`prev_io`: [0] sin respuesta previa en el episodio; si no, conjugado: ¿`toks`
        contiene la última respuesta? x ¿fue premiada? ([1..4]). Con "separado", las dos
        señales sueltas ([1 o 2] y [3 o 4])."""
        if prev is None or prev[0] < 0:
            return [0]
        if self.prev_io == "separado":
            return [1 + int(prev[0] not in toks), 3 + int(not prev[1])]
        return [1 + 2 * int(prev[0] not in toks) + int(not prev[1])]

    def _state(self, cue, last, clock, focus, recall, hold, reg=None, over=None, prev=None, back=None,
               mapc=None):
        reg = self.reg if reg is None else reg
        best = self._best(recall)
        idx = [0, self.o_cue + cue, self.o_last + last + 1,
               self.o_mem + min(len(recall[0]), 2)]                       # nada / uno / varios
        if hold:
            idx.append(self.o_match + int(any(t in hold for t in focus)))
            idx.append(self.o_match + 2 + int(best in hold))
        if self.gate:                                      # qué ítem de la pregunta se sostuvo
            idx.append(self.o_gate + 5 + (0 if not hold else 1 + min(getattr(hold, "origin", 0), 1)))
        if self.prev_io:
            idx += [self.o_prev + i for i in self._prev_code(focus, prev)]
        seen = self.back is True and back is not None and (self._back_auto or last == BACK)
        if seen:                                           # (ver `__init__`: se consulta al retroceder)
            if self._back_count:
                idx.append(self.o_back + min(len(back[0]), 2))
            if self._back_match and hold:                  # ¿el predecesor es lo sostenido?
                idx.append(self.o_back + 3 + int(self._best(back) in hold))
            if isinstance(focus, _Stay):                   # la consulta no devolvió nada: el foco quedó
                idx.append(self.o_back + 5)
        if self.cogmap:
            idx.append(self.o_map + (self._mapc if mapc is None else mapc))
        if self._cm_pos:
            ns = min(len(recall[0]), 2)
            npred = min(len(back[0]), 2) if seen else 3   # 3: no se consultó
            mc = self._mapc if mapc is None else mapc
            idx.append(self.o_pos + mc * 12 + ns * 4 + npred)
            idx.append(self.o_pos + 36 + (last + 1) * 12 + ns * 4 + npred)
        for b in range(self.R):
            if reg[b] >= 0:
                idx.append(self.o_sreg + 2 * b + int(reg[b]))
        if isinstance(focus, _Ptr):
            idx += self._ser_state(focus)
        if self.clock:
            idx.append(self.o_clock + clock)
        if self.lookahead and best >= 0:
            idx.append(self.o_look + int(self.fast.has_successor(best)))
        if not self.confidence:
            return self._finish_state(idx, cue)
        # confianza (metacognición): ¿daría por fiable un juicio sobre este estado? ¿y lo que
        # sabe del foco? Sale del modelo interno; el control no ve el juicio ni el contenido.
        # (Sin la segunda señal, la compuerta aprendida en la transitiva generalizó en 2 de
        # 5 semillas en vez de 4 de 5.)
        conf = []
        if self.judge is not None:
            conf.append(self.o_conf + int(self._sim("judge", self._finish_state(idx, cue), over)[1]))
        if focus:
            conf.append(self.o_conf + 2 + int(self._sim("say", self._content(focus, reg=reg), over)[1]))
        return self._finish_state(idx + conf, cue)

    def _base(self, s):
        """El estado sin las señales de confianza: lo que ve el juicio."""
        if self._is_ser_state(s[0]):
            # el juicio del modo serial es «terminé»: ve sólo el sesgo y la consigna; cuándo
            # juzgar lo decide el control (si viera la posición, aprendía a adivinar el primer
            # símbolo de la salida por la posición, como el diseño anterior con la posición ordinal)
            i = s[0] % self.D_base
            idx = s[0][(i == 0) | ((i >= self.o_cue) & (i < self.o_cue + self.n_cues))]
            return idx, np.full(len(idx), 1.0 / np.sqrt(len(idx)), dtype=np.float32)
        hide = []
        if self.confidence:
            hide.append((self.o_conf, self.o_conf + 4))
        if not hide:
            return s
        i = s[0] % self.D_base
        keep = np.ones(len(i), dtype=bool)
        for lo, hi in hide:
            keep &= (i < lo) | (i >= hi)
        idx = s[0][keep]
        return idx, np.full(len(idx), 1.0 / np.sqrt(len(idx)), dtype=np.float32)

    def _gate_state(self, cue, last, focus, hold, item=(), prev=None):
        """Estado de la compuerta ante un ítem de la pregunta: la consigna, qué hizo con el
        ítem anterior (copia eferente) y si el foco y el sostén están ocupados. No ve el ítem
        (con `prev_io`, sólo si coincide con la última respuesta)."""
        idx = [0, self.o_cue + cue, self.o_last + last + 1, self.o_gate,
               self.o_gate + 1 + int(bool(focus)), self.o_gate + 3 + int(bool(hold))]
        if self.prev_io:
            idx += [self.o_prev + 5 + i for i in self._prev_code(item, prev)]
        return self._finish_state(idx, cue)

    @staticmethod
    def _gated(a, item, focus, hold, i=0):
        if a == FOCUS:
            return tuple(focus) + tuple(t for t in item if t not in focus), hold
        return focus, _held(item, i)

    def _allowed(self, clock, focus=None, events=None, cue=None):
        """Acciones posibles. En modo serial, el puntero no sigue pasado el final ni retrocede o
        vuelve desde el principio (no hay adónde ir), y sólo se mira a palabras de la oración.
        Fuera del modo serial, RETROCEDER sólo sobre un foco que está en el mapa del episodio
        (`events`; por defecto, la memoria episódica actual) y que no salió de un RETROCEDER
        fallido: sin mapa no hay relación que recorrer al revés. Sin esta regla, RETROCEDER
        sin nada que consultar era un paso vacío que sólo cambiaba el estado, y el control lo
        usaba como contador (C4: HABLAR, RETROCEDER, DECIR, sin memoria episódica) y la
        búsqueda explicaba con él caminos que un control reactivo no distingue de otra forma
        (en bloques en orden inverso: C1 0.35-0.49, C4 hasta 0.00 en una semilla)."""
        acts = self.actions
        if self.back and focus is not None and not isinstance(focus, _Ptr) and BACK in acts:
            evs = events if events is not None else (self.fast.events if self.fast is not None else ())
            if (isinstance(focus, _Stay) or not _in_map(evs, focus)
                    or (cue is not None and not self._on("back", cue))):   # (franja cerrada: ver `_on`)
                acts = acts[acts != BACK]
        if (cue is not None and JUDGE in acts and not isinstance(focus, _Ptr) and self.orchestra
                and "judge" in self._ranges and not self._on("judge", cue)):
            acts = acts[acts != JUDGE]                     # (franja cerrada; en lo serial, FIN siempre)
        if isinstance(focus, _Ptr):
            n, p = len(focus.s), focus.p
            if p >= n:                                     # pasado el final no hay qué seguir ni qué decir
                acts = acts[(acts != FOLLOW) & (acts != SAY)]
            if p <= 0:
                acts = acts[(acts != BACK) & (acts != RETURN)]
            if self._glances:                              # sólo miradas a palabras de la oración
                acts = acts[[a < _GLANCE or a >= self._a_rec or 0 <= p + self._glances[a - _GLANCE] < n
                             for a in acts]]
            # recordar sólo una palabra que las demostraciones del episodio definen
            acts = acts[[a < self._a_rec or self._ep_meaning(self._word_at(focus, self._recalls[a - self._a_rec])) >= 0
                         for a in acts]]
            # HABLAR reemplaza el foco por lo que dice el conocimiento: en un episodio serial el foco
            # es el ancla sobre la oración, y hablar la perdería (el ancla no tiene adónde volver y la
            # alineación de la trayectoria no la puede seguir). Lo que el conocimiento dice de una
            # palabra de la oración se dice con DECIR o con una mirada. Antes, con HABLAR disponible
            # (memory, speak y judge por defecto), mini-SCAN, P1 y MLC fallaban en `_align_answer`.
            acts = acts[acts != SPEAK]
        else:
            if self.serial:                                # miradas, recordar y VOLVER sólo sobre la oración
                acts = acts[(acts < _GLANCE) & (acts != RETURN)]
            if focus is not None and len(focus) != 1:
                # EMITIR responde con el foco tal cual: sólo tiene sentido si el foco es un ítem. Con
                # dos o más (una elección: «A o B») no hay cuál emitir, y antes salía el primero de la
                # pregunta, que es el orden de presentación: un atajo de posición que acierta la mitad
                # de las veces, que la búsqueda acreditaba y que tapaba al conocimiento (batería del
                # Thinker con memory, speak y judge: transitiva_7 0.22-0.81, con esta regla 0.82-0.93).
                acts = acts[acts != EMIT]
            if self.fast is not None and focus is not None and (COPY in acts or FOLLOW in acts):
                # COPIAR y SEGUIR usan lo que la memoria episódica recupera desde el foco: sin recuerdo
                # son pasos vacíos (COPIAR responde nada, SEGUIR vacía el foco), como RETROCEDER sin
                # mapa (ver arriba). En las tareas de elección sin oración leída la memoria está vacía y
                # esos pasos sólo cambiaban el estado; la búsqueda los usaba de contador y el control
                # quedaba en COPIAR: reversión serial, semilla 0, 100 ensayos con COPIAR y 0 aciertos.
                evs = events if events is not None else self.fast.events
                if not len(_recall_events(evs, tuple(focus))[0]):
                    acts = acts[(acts != COPY) & (acts != FOLLOW)]
        if clock >= self.max_steps:
            return acts[(acts != FOLLOW) & (acts != SPEAK) & (acts != BACK) & (acts != RETURN)]
        return acts

    def _recall_back(self, focus):
        return _recall_back(self.fast.events, focus) if self.fast is not None else _NONE

    # ------------------------------------------------------------------ TD(lambda)
    def _update(self, delta: float):
        step = self.lr * self._ctl_gain * delta
        if self._td_actor and not (self._traj and self._ser_ep):
            # (en un episodio serial con `traj`, el crédito del control lo da la alineación, que
            # sabe qué pasos fueron correctos; la traza de TD reparte el castigo de una acción
            # explorada, como COPIAR o EMITIR sobre el ancla, entre las decisiones correctas de las
            # respuestas anteriores. Con COPIAR disponible, mini-SCAN caía de 1.00 / 0.995 / 1.00 a
            # 0.895 / 0.971 / 1.00; sin el actor por TD en esos episodios, 1.00 en la semilla 0.)
            self.Wc += step * self.Ec
        self.Wr += step * self.Er; self.wv += step * self.ev

    def _softmax(self, logits):
        z = logits / self.temperature
        p = np.exp(z - z.max())
        return p / p.sum()

    def _policy(self, s_idx, s_val, allowed):
        z = self.Wc[allowed][:, s_idx] @ s_val
        if self._Wf is not None:                           # pesos rápidos del episodio (demostraciones)
            z = z + self._Wf[allowed][:, s_idx] @ s_val
        return self._softmax(z)

    def _decide(self, s_idx, s_val, allowed, explore):
        """Cierra la transición anterior (TD) y elige la acción de control."""
        if self.plastic:
            # L1 local en cada decisión: sólo sinapsis con presináptica activa. Conflicto abierto
            # (composición 3 y 4): cobra por paso, y sin ella en los episodios seriales con traj suben
            # P1 (17+ 0.36 contra 0.18) y SCAN length (0.102 / 0.142 / 0.133 contra 0.001 / 0.000 /
            # 0.033), pero baja la tarea de pocos ejemplos (0.544 contra 0.590 en 6 semillas): sin
            # ella |Wc| crece unas 3 veces y pesa más que los pesos rápidos de las demostraciones.
            # Descartados y borrados: L1 por episodio, escalado homeostático de Wc y el arbitraje
            # por fiabilidad de la política lenta en el episodio (Daw et al., 2005; Lee et al., 2014).
            if self.decay:
                W = self.Wc[:, s_idx]
                self.Wc[:, s_idx] = np.sign(W) * np.maximum(np.abs(W) - self.decay, 0.0)
            V = float(self.wv[s_idx] @ s_val)
            if self._V is not None:
                self._update(self._r + self.gamma * V - self._V)
            self._r = 0.0; self._V = V
            decay = self.gamma * self.lam
            self.Ec *= decay; self.Er *= decay; self.ev *= decay
            # la traza del crítico se reemplaza en vez de acumularse (Singh y Sutton, 1996):
            # con un control reactivo el mismo estado se repite (seguir una cadena) y la
            # traza acumulada hacía divergir TD (|w| del crítico llegó a ~3000 en orden
            # adverso). Reemplazar también la del actor hizo caer la transitiva en 1 de 10
            # semillas; la del actor queda acumulativa.
            if self.replacing:
                self.ev[s_idx] = s_val
            else:
                self.ev[s_idx] += s_val
        p = self._policy(s_idx, s_val, allowed)
        if explore:
            q = (1.0 - self.epsilon) * p + self.epsilon / len(allowed)
            k = int(self.rng.choice(len(allowed), p=q))
        else:
            k = int(np.argmax(p))
        if self.plastic:
            g = -p; g[k] += 1.0
            self.Ec[allowed[:, None], s_idx[None, :]] += g[:, None] * s_val[None, :]
        return int(allowed[k])

    def _write_registers(self, c_idx, c_val, s_idx, s_val, explore):
        """Escribe los registros. Qué escribir se aprende en retrospectiva (ver `feedback`)."""
        if not self.R:
            return
        idx = np.concatenate([c_idx, self.D_content + s_idx])
        val = np.concatenate([c_val / np.sqrt(max(len(c_val), 1)), s_val])
        new = np.zeros(self.R, dtype=np.int64)
        for b in range(self.R):
            p = self._softmax(self.Wr[b][:, idx] @ val)
            bit = int(self.rng.choice(2, p=p)) if explore else int(np.argmax(p))
            new[b] = bit
        self._wx = (idx, val)
        self.reg = new

    def _write_start(self, explore):
        """Con `reg_reset="escrito"`: antes de la primera pregunta del episodio el escritor
        también escribe los registros, desde una entrada propia de «inicio» (`Wr0`). El valor
        con que empieza cada registro se aprende con la misma retrospectiva que los demás,
        así que no impone una convención que después haya que contradecir."""
        for b in range(self.R):
            p = self._softmax(self.Wr0[b])
            self.reg[b] = int(self.rng.choice(2, p=p)) if explore else int(np.argmax(p))
        self._wx = "inicio"

    def _hindsight(self, target: int):
        """Aprendizaje retrospectivo de los registros (un paso hacia atrás, sin BPTT).

        Con la respuesta ya corregida, se evalúa (con el modelo interno) qué habría dicho
        la memoria de largo plazo si cada bit leído hubiera sido el otro. Si sólo uno de los
        dos valores lleva al objetivo, ese es el valor que debió escribirse en el paso
        anterior, y el escritor se corrige hacia él con una regla delta sobre la entrada que
        tenía entonces."""
        if self._prev_wx is None or self._cf is None:
            return
        c_idx, c_val = self._cf
        start = isinstance(self._prev_wx, str)            # los escribió el inicio del episodio
        idx, val = (None, None) if start else self._prev_wx
        for b in range(self.R):
            outs = []; sure = []
            for bit in (0, 1):
                ci = c_idx.copy()
                ci[ci == self.o_reg + 2 * b + (1 - bit)] = self.o_reg + 2 * b + bit
                if self.reg_credit == "establecido":
                    o, ok = self._sim("say", (ci, c_val))
                    outs.append(o); sure.append(ok)
                else:
                    outs.append(self._peek_sim((ci, c_val)))
            if self.reg_credit != "simple" and min(outs) < 0:
                continue                                    # no sabe qué habría dado el otro valor
            ok = [o == target for o in outs]
            if self.reg_credit == "establecido" and not any(k and t for k, t in zip(ok, sure)):
                continue                                    # el valor que lleva al objetivo no es conocimiento establecido
            if ok[0] != ok[1]:
                want = 1 if ok[1] else 0
                if start:
                    p = self._softmax(self.Wr0[b])
                    g = -p; g[want] += 1.0
                    self.Wr0[b] += self.reg_lr * g
                    continue
                p = self._softmax(self.Wr[b][:, idx] @ val)
                g = -p; g[want] += 1.0
                self.Wr[b][:, idx] += self.reg_lr * g[:, None] * val[None, :]

    # ------------------------------------------------------------------ conocimiento
    def _net(self, mod):
        return self.say if mod == "say" else self.judge

    def _know(self, c, net=None):
        """Qué diría un módulo de conocimiento (`say` por defecto, o el juicio) ante `c`, sin
        efectos, y si es conocimiento establecido: una neurona que ya acertó antes y cuya
        lectura es consistente (probabilidad >= `say_sure`). Es información local del módulo
        (la neurona ganadora y su lectura), no una simulación."""
        net = self.say if net is None else net
        v = net.layer.forward(*c)
        V = net.readout.potentials(v.winners, net._votes(v))
        out = int(np.argmax(V))
        if v.novel or not len(v.winners) or net.layer.hits[int(v.winners[0])] < 1:
            return out, False
        return out, bool(net.readout.probs(V)[out] >= self.say_sure)

    def _sim(self, mod, c, over=None):
        """Lo que la búsqueda cree que respondería el módulo `mod` ante `c`, y si lo da por
        establecido. Con el modelo aprendido sale de `SelfModel`; con "perfecto", de ejecutar
        el módulo. `over`: hipótesis {(módulo, contenido): respuesta} que se dan por ciertas."""
        if over:
            t = over.get((mod, _key(c)))
            if t is not None:
                return t, True
        if self.model == "perfecto":
            return self._know(c, self._net(mod))
        return self.M.predict((mod, _key(c)))

    def _reliable(self) -> bool:
        """¿La respuesta final salió de algo que el modelo interno da por fiable? (La memoria
        episódica y el foco se dan por fiables: no son conocimiento que pueda estar mal.)"""
        a = self._path[-1] if self._path else -1
        if self._is_say(a):
            return self.M.predict(("say", _key(self._cf)))[1]
        if self._spoke_out():                              # lo emitido lo dijo el conocimiento
            return self.M.predict(("say", _key(self._consults[-1][0])))[1]
        if a == JUDGE:
            return self.M.predict(("judge", _key(self._js)))[1]
        return True

    def _spoke_out(self) -> bool:
        """¿La respuesta fue EMITIR justo después de HABLAR? Entonces respondió el conocimiento:
        lo emitido es lo que dijo la última consulta, y el crédito es el de DECIR sobre ese
        contenido. Antes ese camino no tenía módulo responsable (con `credit="estricto"` sólo se
        corregía si el último paso era DECIR): un control que convergía a HABLAR, EMITIR dejaba el
        conocimiento sin corregir para siempre. En bloques en orden inverso, la semilla 3 de la
        base: C0 aprende f por ese camino, 152 errores sin corrección y f nunca reemplaza el f∘f
        que C4 había consolidado antes (C0 0.61, C4 0.06; con el crédito, 1.00 y 1.00). Fuera del
        modo serial (ahí lo emitido es del ancla) y sólo con `emit_credit` (False: ablación)."""
        p = self._path
        return (self.emit_credit and not self._ser_ep and len(p) >= 2 and p[-1] == EMIT
                and p[-2] == SPEAK and bool(self._consults))

    def _m_outcome(self, mod, c, ok):
        """El modelo interno registra la consecuencia de lo que el módulo respondió."""
        k = (mod, _key(c))
        self.M.outcome(k, self.M.predict(k)[0], ok)

    def _observe_self(self, mod, c, out):
        """Copia eferente hacia el modelo interno (sólo mientras aprende)."""
        if self.plastic:
            self.M.observe((mod, _key(c)), out)

    def _peek_sim(self, c):
        if self.model == "perfecto":
            return self.say.peek(c)
        return self.M.predict(("say", _key(c)))[0]

    def _protected(self, c, net, target):
        """Versión anterior ("paciencia"): ¿es conocimiento consistente establecido para
        *esta misma* situación? No se pisa salvo que el mismo objetivo alternativo se repita
        `patience` veces seguidas. Lo generalizado desde un vecino siempre se corrige."""
        if not self.protect or not self._know(c, net)[1]:
            return False
        v = net.layer.forward(*c)
        if v.cos[0] < net.rho_sup:
            return False
        key = (id(net), c[0].tobytes())
        alt, n = self._contra.get(key, (None, 0))
        n = n + 1 if alt == target else 1
        if n >= self.patience:
            self._contra.pop(key, None)
            return False
        self._contra[key] = (target, n)
        return True

    def _labilize(self, mod, c):
        """Reconsolidación (Nader et al., 2000): el recuerdo reactivado vuelve a ser plástico.
        Las lecturas de las neuronas que responden a `c` pierden la consolidación acumulada
        (el contador que frena sus cambios en `Readout`), para que la revisión pueda
        escribirse; el resto del conocimiento no se toca."""
        net = self._net(mod)
        v = net.layer.forward(*c)
        if len(v.winners):
            net.readout.count[v.winners] = 0.0

    def _teach(self, mod, c, target, refresh=True):
        """Escribe en el módulo de conocimiento (y anota que el conocimiento cambió)."""
        net = self._net(mod)
        if refresh:
            net.forward(c)
        if self._lr_gain != 1.0:                           # hipercorrección (ver `_modulate`)
            lr = net.readout.lr
            net.readout.lr = lr * self._lr_gain
            net.teach(int(target))
            net.readout.lr = lr
        else:
            net.teach(int(target))
        self.kver += 1
        if mod == "say":
            self._touched.add(_key(c))

    def _confirm(self, mod, c, out, cue, episode):
        """La respuesta del módulo resultó correcta en esta consigna: queda registrada como
        lo que esta consigna sostiene para ese contenido, y se borran las marcas de
        contradicción pendientes en esta consigna (lo confirmado se afianza)."""
        if self.consolidate != "explicacion" or not len(c[0]):
            return
        k = (mod, _key(c))
        self._tags.pop((k, cue), None)
        self._claims.setdefault(k, {})[cue] = [int(out), episode, c, True, self._premises(mod, k, cue)]

    def _premises(self, mod, k, cue):
        """Justificación de una afirmación sobre el contenido `k` (Doyle, 1979): las consultas al
        conocimiento que el camino hizo antes de llegar a ese contenido, con lo que respondieron. Si el
        camino fue HABLAR y después DECIR, lo que se afirma sobre el segundo contenido vale sólo
        mientras el primero siga respondiendo lo mismo. Sin consultas previas (DECIR directo), la
        afirmación no depende de otro conocimiento. (Sólo `say` fuera del modo serial: ahí el contenido
        lo elige el crédito transituacional, no el camino.)"""
        if mod != "say" or self._ser_ep or not self._consults:
            return ()
        keys = [_key(c) for c, _ in self._consults]
        n = len(keys) - 1 - keys[::-1].index(k[1]) if k[1] in keys else len(keys)
        prem = tuple((keys[i], self._consults[i][0], int(self._couts[i])) for i in range(n) if keys[i] != k[1])
        return self._depend(mod, k, cue, prem)

    def _depend(self, mod, k, cue, prem):
        for pk, _, _ in prem:
            self._deps.setdefault(pk, set()).add((mod, k[1], cue))
        return prem

    def _maintain(self):
        """Mantenimiento de la verdad por dependencias (Doyle, 1979). Cuando el conocimiento sobre un
        contenido cambia, cada afirmación que lo usó como premisa (lo que una consigna sostiene sobre otro
        contenido, aprendido por un camino que pasaba por éste) pierde su justificación: deja de contar
        como evidencia en las adjudicaciones y, si nada más la sostiene, el modelo interno deja de darla
        por establecida. No se reescribe ni se reabre el recuerdo: un recuerdo asociado no se vuelve lábil
        por una reactivación indirecta (Debiec et al., 2006); se reabre cuando él mismo se contradice. Lo
        que cambia es la confianza, y con ella la búsqueda ya no puede explicar con él un error ajeno
        (como en la reevaluación retrospectiva, el valor de lo asociado se recalcula). La pérdida se
        propaga: lo que se apoyaba en una afirmación retirada también la pierde.

        Causa medida (bloques en orden inverso, C4 semilla 3): en el bloque de C1, antes de f, C1 llegó a
        (4,) por SEGUIR, HABLAR, DECIR, con HABLAR sobre (1,) dando 4 (el f∘f de C4), y afirmó (4,) -> 26.
        La adjudicación de C1 contra C4 reescribió (1,) y estableció (4,) -> 26 a la vez. En C0, los 22
        errores sobre x = 4 se explicaban por estrategia con ese conocimiento y nunca lo revisaban."""
        for _ in range(4):                                 # (lo que se corrige al reexaminar vuelve a propagar)
            changed = self._retract_unsupported()
            changed |= {k for m, k in self.M.changed if m == "say"}
            self.M.changed = set()
            if not changed or not self._reexamine(changed):
                break

    def _retract_unsupported(self) -> set:
        """Retira las afirmaciones cuyas premisas ya no responden lo que respondían (y lo que se
        apoyaba en ellas). Devuelve los contenidos reescritos o que perdieron su sostén."""
        seen = set()
        queue = list(self._touched)
        changed = set(queue)
        self._touched = set()
        while queue:
            pk = queue.pop()
            for mod, k1, cue in list(self._deps.get(pk, ())):
                cl = self._claims.get((mod, k1), {}).get(cue)
                if cl is None or not any(p[0] == pk for p in cl[4]):
                    self._deps[pk].discard((mod, k1, cue))
                    continue
                if all(q not in seen and self._know(c_)[0] == o_ for q, c_, o_ in cl[4]):
                    continue
                del self._claims[(mod, k1)][cue]
                self._deps[pk].discard((mod, k1, cue))
                self.retracted += 1
                out = self._know(cl[2], self._net(mod))[0]
                held = any(o[0] == out for o in self._claims[(mod, k1)].values())
                if out == cl[0] and not held:              # nada más la sostiene: deja de estar establecida
                    e = self.M.T.get((mod, k1))
                    if e is not None and e[0] == out:
                        if self.M._is_sure(e):
                            self.M.version += 1
                        e[1] = e[2] = 0
                    if k1 not in seen:
                        seen.add(k1); changed.add(k1)
                        queue.append(k1)
        return changed

    def _reexamine(self, changed) -> bool:
        """Un error explicado por estrategia es una creencia derrotable: «el conocimiento estaba bien,
        falló el camino», justificada por lo que el modelo interno daba por establecido en el camino que
        lo explicaba. Si una de esas premisas cambió, se vuelve a buscar; con otra explicación, queda con
        las premisas nuevas (sin volver a enseñar el control: repetir explicaciones que pueden ser
        coincidencias rompe el conocimiento, ver `_replay`); sin ninguna, el error pasa a ser evidencia
        contra el conocimiento que respondió, como si recién ocurriera (marca y captura incluidas), y
        queda para repetir. Devuelve si se corrigió algo."""
        did = False
        for cue, q in list(self._explained.items()):
            for e in list(q):
                if not any(pk in changed for pk, _, _ in e[4]):
                    continue
                if all(self.M.predict(("say", pk)) == (o, True) for pk, _, o in e[4]):
                    continue
                p = self._search(e[1], start=e[0])
                pr = self._path_premises(p[0], e[0]) if p is not None else None
                if pr is not None:
                    e[4] = pr
                    continue
                for i, x in enumerate(q):
                    if x is e:
                        del q[i]
                        break
                if p is not None:                          # (explicado, pero sin premisas que seguir)
                    continue
                self.reexamined += 1; did = True
                conflict = self._correct("say", e[2], e[1], cue, e[0], True, prem=e[3])
                if conflict is not None:
                    self._adjudicate(*conflict)
                self._remember(e[0], e[1])
        return did

    def _hold_explained(self, ep, target, path):
        """Guarda un error recién explicado por estrategia con su justificación (ver `_reexamine`): el
        contenido que lo habría pagado si no hubiera explicación (el de la última consulta, con el crédito
        estricto) y las premisas del camino que lo explica."""
        if not self._consults or not (self._is_say(self._path[-1]) or self._spoke_out()):
            return
        weak = [i for i, (_, sure) in enumerate(self._consults) if not sure]
        if weak and weak[0] < len(self._consults) - 1:     # un eslabón intermedio débil: nadie paga
            return
        prem = self._path_premises(path, ep)
        if not prem:
            return
        c = self._consults[-1][0]
        keys = [_key(x) for x, _ in self._consults]
        aprem = tuple((keys[i], self._consults[i][0], int(self._couts[i])) for i in range(len(keys) - 1)
                      if keys[i] != keys[-1])
        self._explained.setdefault(ep[1], deque(maxlen=self.replay_size)).append([ep, target, c, aprem, prem])

    def _path_premises(self, path, ep):
        """Lo que el modelo interno daba por establecido en cada consulta de un camino de la búsqueda
        sobre un episodio guardado: [(contenido, clave, salida)]. None con compuerta o en modo serial."""
        items, cue, reg, given, events = ep
        if self.gate or isinstance(items[0], _Ptr):
            return None
        rec = (lambda f: _recall_events(events, f)) if self.fast is not None else (lambda f: _NONE)  # noqa: E731
        focus = items[0]
        recall = rec(focus)
        prem = []
        for _, _, a in path:
            a = int(a)
            c = self._content(focus, reg=reg)
            if a == SPEAK or self._is_say(a):
                o = self.M.predict(("say", _key(c)))[0]
                prem.append((_key(c), c, o))
                if a == SPEAK:
                    focus = (o,); recall = rec(focus)
            elif a in _INTERNAL:
                bk = _recall_back(events, focus) if (self.back and self.fast is not None) else None
                nxt = self._successors(a, focus, recall, c, None, bk)
                if not nxt:
                    return None
                focus = nxt[0]; recall = rec(focus)
        return tuple(prem)

    def _correct(self, mod, c, target, cue, episode, refresh, prem=None):
        """Corrección de conocimiento ante un error que no se explicó por estrategia. `prem`: las
        premisas de la respuesta, si no es la última (un error que se vuelve a examinar, ver `_maintain`)."""
        net = self._net(mod)
        if self.consolidate != "explicacion":
            if not (self.protect and self._protected(c, net, target)):
                self._teach(mod, c, target, refresh)
            return None
        if not len(c[0]):                                  # sin presináptica no hay plasticidad
            return None
        k = (mod, _key(c))
        alt, n = self._tags.get((k, cue), (None, 0))
        n = n + 1 if alt == target else 1
        if n < self.capture:                               # marca: todavía no se consolida
            self._tags[(k, cue)] = (target, n)
            return None
        self._tags.pop((k, cue), None)
        # una contradicción consistente sí es evidencia contra lo que el módulo responde; un
        # error suelto en el conocimiento compartido puede ser episódico y no cuenta
        self._m_outcome(mod, c, False)
        claims = self._claims.setdefault(k, {})
        out, sure = self._know(c, net)
        mine = claims.get(cue)
        others = [q for q, cl in claims.items() if q != cue and cl[3] and cl[0] == out]
        claims[cue] = [int(target), episode, c, False,
                       self._premises(mod, k, cue) if prem is None else self._depend(mod, k, cue, prem)]
        if not (self.protect and sure) or not others or (mine is not None and mine[3] and mine[0] == out):
            if self.protect and sure:                      # se reabre lo establecido
                self.revised[0] += 1
                self._labilize(mod, c)
            elif self.labile_unsure:
                # una contradicción consistente también reabre lo que no está establecido: la
                # reconsolidación la dispara el error de predicción, no la confianza (Sevenster et al.,
                # 2013). Sin esto, neuronas idénticas para el mismo contenido, con lecturas ya
                # consolidadas por otra consigna, no cambiaban con ninguna corrección: en orden inverso,
                # f(4) se corrigió 12 veces en el bloque de C0 sin efecto (C0 0.89)
                self._labilize(mod, c)
            self._teach(mod, c, target, refresh)
            return None
        return (mod, cue, others[0])                       # dos consignas sostienen cosas distintas

    def _adjudicate(self, mod, new, old):
        """Dos consignas sostienen respuestas distintas para los mismos contenidos. Cada una
        es una hipótesis sobre el conocimiento compartido: gana la que, dada por cierta,
        deja explicada por estrategia (con la búsqueda) más evidencia de la otra. Sólo si
        gana la nueva se reescribe el conocimiento (reconsolidación) y se enseña el control
        con los caminos que explican a la vieja; si no, nada cambia (cambio mínimo).
        (Reescribir sólo los contenidos cuya evidencia quedó explicada, en vez de todo el
        conjunto, empeoró el orden adverso: 2 de 5 semillas rotas en vez de 1.)"""
        S = [(k, cl) for k, cl in self._claims.items()
             if k[0] == mod and new in cl and old in cl and cl[new][0] != cl[old][0]]
        if not S:
            return

        def explain(win, lose):
            over = {k: cl[win][0] for k, cl in S}
            paths = []
            for _, cl in S:
                p = self._search(cl[lose][0], start=cl[lose][1], over=over)
                if p is not None:
                    paths.append(p[0])
            return paths

        p_new, p_old = explain(new, old), explain(old, new)
        if len(p_new) > len(p_old):
            self.revised[1] += 1
            for k, cl in S:
                c, t = cl[new][2], cl[new][0]
                self._labilize(mod, c)
                for _ in range(6):                          # reconsolidar hasta que quede establecido
                    out, sure = self._know(c, self._net(mod))
                    if out == t and sure:
                        break
                    self._teach(mod, c, t)
                cl[new][3] = True
                self._remember(cl[old][1], cl[old][0])     # la evidencia vieja: a repetir
                del cl[old]
            for p in p_new:
                self._teach_control([p])
        elif len(p_old) > len(p_new):
            # gana lo que ya estaba: no se revisa nada. No se enseñan esos caminos ni se
            # borra la evidencia nueva: con poca evidencia suelen ser coincidencias (en
            # orden adverso, enseñarlos rompía el control de f(x)), y la próxima
            # contradicción consistente vuelve a abrir la comparación.
            self.revised[2] += 1

    # ------------------------------------------------------------------ percibir y responder
    def observe(self, tokens=None, certainty: float = 1.0, alternatives=None):
        """Percibe sin responder. `None` es un silencio. `certainty`: con qué certeza se
        percibió (la guarda la memoria episódica con el evento). `alternatives`: por ranura,
        otros símbolos que la percepción consideraba; con ellos, la explicación perceptiva
        de un error también puede culpar a algo que se percibió antes de la pregunta."""
        if self.fast is not None:
            self.fast.bind(self._tok(tokens), certainty)
        self._obs.append((self._tok(tokens), float(certainty), alternatives))
        if self.serial:                                    # orden serial de la oración (ver `_serial_focus`)
            tok = self._tok(tokens)
            if tok:
                self._sent.append(tok)
                self._instr = tuple(self._sent); self._ptr = None
            else:
                self._sent = []

    def answer(self, tokens, cue: int = 0, explore: bool = False, probe=None,
               certainty: float = 1.0, extra=()) -> int:
        """Percibe la pregunta, piensa los pasos que decida y responde. Devuelve el símbolo
        (-1 = nada). `probe`: un segundo término de la pregunta (p. ej. Y en «¿X > Y?»).
        Sin compuerta, es lo que se sostiene; con compuerta, es un ítem más de la pregunta
        y la red decide qué hacer con él. `certainty`: con qué certeza se percibió la
        pregunta (ver `doubt`). `extra`: más ítems de la pregunta (sólo con compuerta)."""
        used = []                                             # certeza de lo recuperado que se usó
        if self._start:
            self._start = False
            if self.reg_reset == "escrito" and self.R:
                self._write_start(explore)
        # modo serial sin pregunta: la pregunta es el puntero sobre la oración leída
        items = [self._serial_focus() if (self.serial and tokens is None) else self._tok(tokens)]
        self._ser_ep = isinstance(items[0], _Ptr)          # esta respuesta es serial (sobre el ancla)
        if probe is not None and self.gate:
            items.append(self._tok(probe))
        if self.gate:
            items += [self._tok(e) for e in extra]
        given = frozenset() if self.gate else frozenset(self._tok(probe))
        self._prev_wx = self._wx
        prev = self._prev if self.prev_io else None
        self._q = (_items(tuple(items), prev) if self.prev_io else tuple(items), cue, self.reg.copy(), given)
        self._path = []; self._consults = []; self._couts = []
        last = -1
        if self.gate:                                         # compuerta de la memoria de trabajo
            focus, hold = (), frozenset()
            for i, it in enumerate(items):
                s_idx, s_val = self._gate_state(cue, last, focus, hold, it, prev)
                a = self._decide(s_idx, s_val, _GATE, explore)
                self.decisions[a] += 1
                self._path.append(a)
                focus, hold = self._gated(a, it, focus, hold, i)
                last = a
        else:
            focus, hold = items[0], given
        recall = self._recall(focus)
        bk = self._recall_back(focus) if self.back else None
        if self.cogmap:                                       # completitud del mapa (no cambia al pensar)
            self._mapc = self._map_of(self.fast.events if self.fast is not None else ())
        clock = 0
        while True:
            s_idx, s_val = self._state(cue, last, clock, focus, recall, hold, prev=prev, back=bk)
            allowed = self._allowed(clock, focus, cue=cue)
            if clock == 0:
                self._fs = (s_idx, s_val)                     # la situación tal como se planteó
                self._fa = allowed
            a = self._decide(s_idx, s_val, allowed, explore)
            self.decisions[a] += 1
            self._path.append(a)
            c_idx, c_val = self._content(focus)
            if isinstance(focus, _Ptr) and a in _MOVES:       # el puntero se mueve sobre la oración
                focus = self._successors(a, focus, recall, None)[0]
            elif a == FOLLOW:                                 # el recuerdo pasa al foco
                used.append(self.fast.certainty(focus))
                b = self._best(recall)
                focus = (b,) if b >= 0 else ()
            elif a == SPEAK:                                  # habla interna
                self._consults.append(((c_idx, c_val), self._know((c_idx, c_val))[1]))
                o = int(self.say.forward((c_idx, c_val)))
                self._couts.append(o)
                self._observe_self("say", (c_idx, c_val), o)
                focus = (o,)
            elif a == BACK:                                   # la relación al revés
                b = self._best(bk)
                if b >= 0 or not self._back_keep or not len(focus):
                    focus = (b,) if b >= 0 else ()
                else:                                         # nada precedió: el foco queda, marcado
                    focus = _Stay(focus)
            else:
                break
            recall = self._recall(focus)
            bk = self._recall_back(focus) if self.back else None
            clock += 1; last = a
        if self._is_say(a):
            if isinstance(focus, _Ptr):                    # modo serial: la palabra a esa distancia del ancla
                c_idx, c_val = self._glance_content(focus, self._glance_of(a))
            self._consults.append(((c_idx, c_val), self._know((c_idx, c_val))[1]))
            out = int(self.say.forward((c_idx, c_val)))
            self._couts.append(out)
            self._observe_self("say", (c_idx, c_val), out)
            self._cf = (c_idx, c_val)
        elif self._is_recall(a):                           # lo que las demostraciones del episodio dan a esa palabra
            out = self._ep_meaning(self._word_at(focus, self._glance_of(a)))
        elif a == COPY:
            used.append(self.fast.certainty(focus))
            out = self._best(recall)
        elif a == EMIT:
            out = focus[0] if focus else -1
        else:                                                 # JUDGE
            js = self._base((s_idx, s_val))
            out = int(self.judge.forward(js))
            self._observe_self("judge", js, out)
            self._js = js
            self._jc = (c_idx, c_val)                         # el contenido que tenía delante (no lo ve el juicio)
        # certeza de lo que usó esta respuesta: la pregunta, lo recuperado y los registros
        # que leyó; los que escribe ahora heredan la de la pregunta y lo recuperado
        seen = min([float(certainty)] + used)
        self._trust = min(seen, self._reg_cert) if self.R else seen
        self._cached = None
        self._write_registers(c_idx, c_val, s_idx, s_val, explore)
        self._reg_cert = seen
        self._key = (s_idx.tobytes(), a)
        self._ls = (s_idx, s_val)                          # estado de la última decisión
        self._out = out
        if isinstance(focus, _Ptr):                        # el ancla queda donde respondió
            said = _said(focus, focus.p + self._glance_of(a)) if self._says_word(a) else focus.said
            self._ptr = _ptr(focus.s, focus.p, focus.d + 1, focus.ret, focus.vis, said)
        if self.prev_io:
            # la respuesta previa es una copia eferente: la red sabe que respondió y qué, haya o no
            # veredicto. Hasta que llegue el de afuera (`feedback` lo reemplaza), el veredicto es el
            # propio: si la respuesta salió de conocimiento establecido (como la detección de errores
            # sin retroalimentación: Yeung, Botvinick y Cohen, 2004). Antes `_prev` sólo lo escribía
            # `feedback`, y en la producción libre (sin maestro) cada paso decía «sin respuesta previa»,
            # una señal que en el entrenamiento sólo tenía la primera respuesta. En P1, con la franja de
            # prev_io abierta en las 3 semillas, la validación era 0.048 / 0.114 / 0.054; las mismas
            # redes con el veredicto propio dan 0.443 / 0.647 / 0.455.
            self._prev = (int(out), bool(self.answer_confidence()[1]))
        return out

    def _episode(self):
        """La pregunta actual como episodio repetible: (ítems, consigna, registros, sostén
        dado, memoria del episodio)."""
        items, cue, reg, given = self._q
        events = tuple(self.fast.events) if self.fast is not None else ()
        return (items, cue, reg, given, events)

    def feedback(self, target: int | None = None, reward: float | None = None,
                 alternatives=None, trust: float | None = None):
        """Consecuencia de la última respuesta: el objetivo correcto y/o una recompensa.
        Con sólo el objetivo, la recompensa es +1 si acertó y -1 si no.

        `alternatives`: por cada ranura de la pregunta (en el orden en que llegó a
        `answer`), los símbolos que la percepción también consideraba (p. ej. su segunda
        opción, o todos). Con eso, un error puede quedar explicado como de percepción
        (ver `input_credit`).

        `trust` (opcional): cuánto creer, ya con el objetivo a la vista, que lo percibido
        era correcto (p. ej. el posterior de `bioelastic.posterior`). Se combina con la
        certeza de la respuesta (el mínimo) y, como ella, sólo cuenta si `doubt` > 0."""
        if self._ser_ep and target is not None:
            self._xs_ep.add(int(target))                   # lo que hubo que producir en este episodio
        if self.prev_io and (target is not None or reward is not None):   # estado, no plasticidad
            ok = (reward > 0) if reward is not None else (self._out == int(target))
            self._prev = (int(self._out), bool(ok))

        if not self.plastic:
            return
        if trust is not None:
            self._trust = min(self._trust, float(trust))
        if target is not None and (self.hypercorrect or self.neuromod):
            self._modulate(self._out == int(target))
        self.input_credit = []
        reg_only = False
        if target is not None and (alternatives is not None or self.doubt > 0.0):
            verdict = self._perceptual(int(target), alternatives)
            if verdict == "abstiene":
                return
            reg_only = verdict == "registro"
        if target is not None:
            target = int(target)
            if reward is None:
                reward = 1.0 if self._out == target else -1.0
            wrong = self._out != target
            cue = self._q[1]
            ep = self._episode() if self.consolidate == "explicacion" or self.replay else None
            if ep is not None and self.replay and "sustituir" not in self.ablate:
                self._supersede(ep, target)
            self._sit = self._situation(ep, prev=False) if ep is not None else None
            if self.reliability:
                r = self.rel.setdefault(self._key, [0, 0])
                r[0] += int(not wrong); r[1] += 1
            strategy_error = False
            judged = None                                  # (estado del juicio que explicaría el error)
            if not self._ser_ep and self.judge is not None:
                self._note_context(target, cue)
                self._close_judge(cue)
            if self._traj and self._ser_ep and self.hindsight:
                # (modo serial con `traj`) cada objetivo extiende la alineación del episodio; el error
                # es de estrategia si alguna hipótesis lo explica, el ancla sigue desde la mejor y el
                # control aprende la trayectoria entera al cerrar el episodio (no paso a paso)
                best = self._traj_step(target)
                if best is not None:
                    self._ptr = best[1]
                    strategy_error = wrong
            elif wrong and self.hindsight:
                self._sol_focus = None
                paths = self._cached[0] if self._cached is not None else self._search(target)
                if paths is None:                          # ¿lo explica una franja cerrada? (ver `_probe_open`)
                    paths = self._probe_open(target)
                if paths is None:
                    judged = self._probe_judge(target)
                if paths is not None:                      # se podía con lo que ya sabe:
                    self._teach_control(paths)             # el error es de estrategia
                    self._follow(paths, target)
                    strategy_error = True
                    if not self._ser_ep and ep is not None and not reg_only:
                        self._hold_explained(ep, target, paths[0])
                    f = self._sol_focus
                    if self._sc.get("realign", False) and isinstance(f, _Ptr) and self.search != "amplitud":
                        # realineación (modo serial): corregido, el Thinker sigue desde donde lo habría
                        # dejado el camino que explica el objetivo, no desde donde se equivocó
                        a_ = paths[0][-1][2]
                        said = _said(f, f.p + self._glance_of(a_)) if self._says_word(a_) else f.said
                        self._ptr = _ptr(f.s, f.p, f.d + 1, f.ret, f.vis, said)
            elif not wrong and self.hindsight and self.model != "perfecto" and not self._reliable():
                # acertó, pero con una respuesta que el modelo interno no da por fiable: el
                # acierto no prueba la estrategia (pudo ser suerte). Si había un camino fiable
                # al mismo objetivo, el crédito va a ese camino.
                paths = self._search(target)
                if paths is not None and [a for _, _, a in paths[0]] != list(self._path):
                    self._teach_control(paths)
            self.blame[0 if strategy_error else 1] += int(wrong)
            if strategy_error and self._path and self._path[-1] == JUDGE and not self._ser_ep:
                # el juicio es sobre este estado: si falló, ese estado no basta para juzgar
                # (aunque otro camino sí habría servido). En modo serial el juicio es «terminé»
                # y no ve el estado: juzgar a destiempo es de la estrategia.
                self._m_outcome("judge", self._js, False)
            conflict = None
            if judged is not None:
                # el objetivo es una función del estado (ver `_probe_judge`): es del juicio, no falta
                # conocimiento sobre el contenido. Con la franja cerrada es evidencia para abrirla; con
                # la franja abierta, el juicio aprende el objetivo en ese estado (marca y captura). Sin
                # esto, en la transitiva aprendida después de otras consignas, los primeros errores
                # enseñaban SÍ/NO al conocimiento del contenido y DECIR competía con el juicio (0.415).
                if not reg_only:
                    if self._on("judge", cue):
                        self._correct("judge", judged, target, cue, ep, True)
                        if JUDGE in self._fa and np.array_equal(self._base(self._fs)[0], judged[0]):
                            # el error es del juicio en la situación planteada: el control va al juicio.
                            # Sin esto el control seguía con el módulo que respondió (DECIR), al que ya
                            # no se corregía (el error no es de conocimiento del contenido), y quedaba
                            # trabado: reversión serial con memory, speak y judge, semilla 0, más de
                            # 300 ensayos seguidos con DECIR y 0 de 20 aciertos por bloque.
                            self._teach_control([[(self._fs, self._fa, JUDGE)]])
                            self._follow([[(self._fs, self._fa, JUDGE)]], target)
                    self._remember(ep, target)
            elif not strategy_error:
                # Se corrige al módulo que respondió, sobre lo que tenía delante al responder.
                # Si respondió la memoria episódica, no hay conocimiento que corregir.
                last = self._path[-1] if self._path else -1
                if self._is_say(last):                      # (modo serial: una mirada es DECIR)
                    last = SAY
                refresh = False
                if self._spoke_out():
                    # EMITIR justo después de HABLAR responde con lo que acaba de decir el
                    # conocimiento: esa consulta es la final, no un eslabón (ver `_spoke_out`)
                    self._cf = self._consults[-1][0]
                    last = SAY; refresh = True
                if (wrong and "eco" not in self.ablate and not self._ser_ep and not self.gate
                        and list(self._path) == [EMIT]):
                    # el eco (EMITIR la pregunta tal cual) no es conocimiento: un error del eco sin explicar
                    # es evidencia sobre lo que el conocimiento debe decir de ese contenido, como un error
                    # del juicio cuyo objetivo depende del contenido (`_judge_owns`). Marca y captura
                    # incluidas: un objetivo que cambia cada vez no se escribe. Sin esto, con EMITIR
                    # disponible el control alternaba DECIR y EMITIR y la segunda repetición del mismo
                    # objetivo nunca llegaba a la marca (test_episodic_targets..., red completa).
                    self._cf = self._content(self._q[0][0], reg=self._q[2])
                    last = SAY; refresh = True
                n_think = sum(1 for a in self._path if a not in (FOCUS, HOLD))
                if self.credit == "percepcion" and wrong and (n_think > 1 or last != SAY):
                    focus0 = self._q[0][0] if not self.gate else ()
                    self._cf = self._content(focus0, reg=self._q[2])
                    last = SAY; refresh = True
                elif self.credit in ("eslabon", "estricto") and wrong and self._consults:
                    weak = [i for i, (_, sure) in enumerate(self._consults) if not sure]
                    i = weak[0] if weak else len(self._consults) - 1
                    if last != SAY:
                        last = -1
                    elif i < len(self._consults) - 1:                # eslabón débil intermedio
                        if self.credit == "estricto":
                            last = -1
                        else:
                            self._cf = self._consults[i][0]
                            last = SAY; refresh = True
                # modo serial con crédito transituacional (`serial["xsit"]`, ver `_xs_cause`): un
                # símbolo que alguna palabra de la oración explica es de lo de largo plazo sobre esa
                # palabra (se corrige o se confirma el significado de esa palabra, no el de la que se
                # miró); uno que ninguna palabra explica (FIN) es del juicio sobre el proceso
                xs = self._ser_ep and self._sc["xsit"] > 0.0
                cause = self._xs_cause(target) if xs else None
                if last == SAY:
                    if wrong and not reg_only:             # (si lo explica un registro, el conocimiento no se toca)
                        if xs:
                            # (si la palabra causa ya significa el objetivo, el error no fue de
                            # conocimiento: el control no llegó a mirarla, y no se la culpa)
                            if cause is not None and self._know(self._content((cause,)))[0] != target:
                                conflict = self._correct("say", self._content((cause,)), target, cue, ep, True)
                        else:
                            conflict = self._correct("say", self._cf, target, cue, ep, refresh)
                    elif not xs or (cause is not None and _key(self._content((cause,))) == _key(self._cf)):
                        if refresh:
                            self.say.forward(self._cf)
                        self.say.teach(target)
                        self.kver += 1
                        self._touched.add(_key(self._cf))
                        self._confirm("say", self._cf, target, cue, ep)
                    if self.R:                              # si el conocimiento está protegido, la sospecha
                        self._hindsight(target)             # recae justamente en lo que leyó de los registros
                elif last == JUDGE and not self._ser_ep and self._judge_owns(target, cue) is not None:
                    # el objetivo depende del contenido, que el juicio no ve: la causa es el
                    # conocimiento sobre el contenido (ver `_judge_owns`)
                    c_ = self._jc
                    if wrong and "juicio_falla" not in self.ablate and self._know(c_)[0] == target:
                        # el juicio respondió y falló en este estado: el modelo interno lo registra,
                        # aunque la corrección vaya al conocimiento del contenido (ver docstring)
                        self._m_outcome("judge", self._js, False)
                    if wrong and not reg_only and self._know(c_)[0] != target:
                        conflict = self._correct("say", c_, target, cue, ep, True)
                elif last == JUDGE:
                    if wrong:
                        if not xs or self._xs_process(target):
                            # (modo serial: juzgar «terminé» cuando faltaba un símbolo de una palabra
                            # es un error de cuándo juzgar, no del juicio)
                            self._m_outcome("judge", self._js, False)
                            conflict = self._correct("judge", self._js, target, cue, ep, False)
                    elif not xs or self._xs_process(target):
                        self.judge.teach(target)
                        self.kver += 1
                        self._confirm("judge", self._js, target, cue, ep)
                elif (wrong and self._cm_judge and self.judge is not None and not reg_only
                      and self._path and self._path[-1] in (COPY, EMIT)):
                    if self._on("cogmap", cue):
                        self._judge_candidate(target, cue, ep)
                    else:                                   # franja cerrada: sólo cuenta si el mapa
                        self._note_alias(self._fs, ("juicio", target))   # habría distinguido el objetivo
                if (wrong and xs and cause is None and last != JUDGE and self.judge is not None
                        and not reg_only and self._xs_process(target)):
                    # modo serial: ningún significado de palabra explica el objetivo (FIN): el
                    # módulo candidato es el juicio sobre el proceso, aunque haya respondido otro
                    self.judge.forward(self._base(self._fs))
                    self._judge_candidate(target, cue, ep)
                if wrong and not reg_only:                  # error sin explicar: queda para repetir
                    self._remember(ep, target)
            if not wrong:                                   # la cadena acertó: sus eslabones también
                xs_ok = None
                if self._ser_ep and self._sc["xsit"] > 0.0:  # (modo serial: si la evidencia dice que la
                    w_ = self._xs_cause(target)             # causa es otra palabra, acertar mirando esta
                    if w_ is not None:                      # es una coincidencia y no la confirma)
                        xs_ok = _key(self._content((w_,)))
                for c, _ in self._consults:
                    if xs_ok is None or _key(c) == xs_ok:
                        self._m_outcome("say", c, True)
                if self._path and self._path[-1] == JUDGE:
                    self._m_outcome("judge", self._js, True)
            if conflict is not None:
                self._adjudicate(*conflict)
            if self._touched or self.M.changed:
                self._maintain()
            if self.replay:
                self._replay()
        self._r += float(reward or 0.0)
        if ((self._trial_td or (self._trial_choice and not self._ser_ep)) and self._V is not None
                and (target is not None or reward is not None)):
            # horizonte de un ensayo (`serial["trial_td"]`): la recompensa de una respuesta se
            # acredita a las decisiones de esa respuesta. Sin esto, el crítico arrastraba valor
            # entre ensayos y el fin arbitrario del episodio daba un δ de -3 al último ensayo en
            # cada problema de Harlow (castigaba la respuesta correcta). Los registros conservan
            # su traza entre ensayos: escribir el acarreo se paga en la columna siguiente.
            self._update(self._r - self._V)
            self.Ec[:] = 0.0; self.ev[:] = 0.0
            self._V = None; self._r = 0.0

    # ------------------------------------------------------------------ percepción que duda
    def _perceptual(self, target: int, alternatives) -> str:
        """Crédito perceptivo de la última respuesta, antes de aprender de ella. Devuelve
        "abstiene" si el Thinker no debe aprender de esta respuesta (la percepción dudó, o
        la única explicación del error es una ranura mal percibida), "registro" si la única
        explicación es un registro mal escrito, o "" si se aprende como siempre."""
        verdict = ""
        if self._out != target and alternatives is not None and self.hindsight:
            paths = self._search(target)
            self._cached = [paths]
            if paths is None:                              # no fue de estrategia: ¿fue lo percibido?
                expl, unknown = self._explain_inputs(target, alternatives)
                if len(expl) == 1 and (self.explain == "unica" or unknown == 0):
                    slot, sym = expl[0]
                    if not isinstance(slot, int) or slot >= 0:  # una ranura percibida (no un registro)
                        self.input_credit = [(slot, sym)]
                        self.blamed_inputs += 1
                        self._abstain()
                        return "abstiene"
                    verdict = "registro"
        if self._trust < self.doubt:
            self.abstained += 1
            self._abstain()
            return "abstiene"
        return verdict

    def _explain_inputs(self, target: int, alternatives) -> list:
        """Explicaciones de un error con el conocimiento actual (búsqueda retrospectiva sin
        efectos, sólo con conocimiento establecido): que una ranura de la pregunta fuera
        otro de sus símbolos alternativos, o que un registro leído tuviera el otro valor.
        Devuelve ([(ranura, símbolo)], cuántas alternativas quedaron sin descartar: ni
        llevan al objetivo ni el conocimiento establecido dice a qué otra cosa llevarían).
        Un registro b va como ranura -1 - b; la ranura i de la observación t (la t-ésima
        llamada a `observe` del episodio, silencios incluidos) va como (t, i)."""
        items, cue, reg, given, events = self._episode()
        first = list(items[0])
        found = []; unknown = 0

        def probar(ep, cand):
            nonlocal unknown
            if self._search(target, start=ep) is not None:
                found.append(cand)
            elif self.explain == "refutadas" and self._search(target, start=ep, refute=True) is None:
                unknown += 1
        for i, alts in enumerate(alternatives):
            if i >= len(first):
                break
            for sym in alts:
                sym = int(sym)
                if sym in first:                           # lo percibido (o una ranura repetida)
                    continue
                alt = list(first); alt[i] = sym
                probar(((tuple(alt),) + tuple(items[1:]), cue, reg, given, events), (i, sym))
        for t, (toks, _, alts_t) in enumerate(self._obs):   # lo percibido antes (memoria episódica)
            if alts_t is None or self.fast is None:
                continue
            for i, alts in enumerate(alts_t):
                for sym in alts:
                    sym = int(sym)
                    if i >= len(toks) or sym in toks:
                        continue
                    probar((items, cue, reg, given, self._events_with(t, i, sym)), ((t, i), sym))
        for b in range(self.R):                            # explicación rival: el registro
            if reg[b] < 0:
                continue
            r2 = reg.copy(); r2[b] = 1 - r2[b]
            probar((items, cue, r2, given, events), (-1 - b, int(r2[b])))
        return found, unknown

    def _events_with(self, t: int, i: int, sym: int) -> tuple:
        """Los eventos de la memoria episódica si la ranura `i` de la observación `t` se
        hubiera percibido como `sym` (se vuelven a ligar las observaciones del episodio)."""
        m = FastMemory(self.N)
        for u, (toks, c, _) in enumerate(self._obs):
            if u == t:
                toks = tuple(sym if j == i else x for j, x in enumerate(toks))
            m.bind(toks, c)
        return tuple(m.events)

    # ------------------------------------------------------------------ metacognición
    def answer_confidence(self) -> tuple:
        """(probabilidad, establecido) de la última respuesta según el módulo que respondió:
        la lectura del conocimiento de largo plazo (DECIR) o del juicio (JUZGAR); la memoria
        episódica y el foco cuentan como seguros."""
        a = self._path[-1] if self._path else -1
        if self._is_say(a) and self.say._last is not None and self._cf is not None:   # (modo serial: una mirada es DECIR)
            V = self.say._last.V
            return float(self.say.readout.probs(V)[int(np.argmax(V))]), bool(self._know(self._cf)[1])
        if a == JUDGE and self.judge is not None and self.judge._last is not None:
            V = self.judge._last.V
            return float(self.judge.readout.probs(V)[int(np.argmax(V))]), bool(self._know(self._js, self.judge)[1])
        return 1.0, True

    def content_outputs(self, candidates, reg=None):
        """Qué respondería el conocimiento de largo plazo (y si lo da por establecido) si
        las ranuras de la última pregunta fueran cada combinación de `candidates`, sin
        efectos. Sirve para el conflicto entre percepción y razonamiento antes del feedback
        (ver `bioelastic.posterior.predictive_conflict`)."""
        first = list(self._q[0][0])
        reg = self._q[2] if reg is None else np.asarray(reg)
        shape = tuple(len(c) for c in candidates)
        outs = np.zeros(shape, dtype=np.int64); sure = np.zeros(shape, dtype=bool)
        for pos in np.ndindex(*shape):
            alt = list(first)
            for i, j in enumerate(pos):
                alt[i] = int(candidates[i][j])
            outs[pos], sure[pos] = self._know(self._content(tuple(alt), reg=reg))
        return outs, sure

    @property
    def expected_uncertainty(self) -> float:
        """ACh: sorpresa media esperada de sus respuestas (0 sin `neuromod`)."""
        return self._surprise.expected if self._surprise is not None else 0.0

    @property
    def unexpected_uncertainty(self) -> float:
        """NE: exceso reciente de sorpresa sobre lo esperado (0 sin `neuromod`)."""
        return self._surprise.unexpected if self._surprise is not None else 0.0

    @property
    def last_surprise(self) -> float:
        return self._surprise.last if self._surprise is not None else 0.0

    def signals(self) -> dict:
        """Señales internas de la última respuesta (antes del feedback) y del estado
        neuromodulador: confianza, si salió de conocimiento establecido, sorpresa del
        último desenlace, incertidumbre esperada (ACh) e inesperada (NE)."""
        c, sure = self.answer_confidence()
        return dict(confidence=c, established=sure, surprise=self.last_surprise,
                    expected_uncertainty=self.expected_uncertainty,
                    unexpected_uncertainty=self.unexpected_uncertainty, reset=self._reset_left > 0)

    def _modulate(self, correct: bool):
        """Antes de aprender del desenlace. Hipercorrección (`hypercorrect` > 0): un error
        dicho con confianza c corrige el conocimiento con la tasa multiplicada por
        1 + hypercorrect * c. Neuromodulación (`neuromod`): la sorpresa del desenlace,
        -log P(desenlace | confianza), se promedia lento (ACh) y rápido; si el exceso
        normalizado (NE) pasa `ne_reset`, durante `window` respuestas se reinician las
        hipótesis: las correcciones se consolidan al primer intento (capture=1), lo
        establecido deja de estar protegido y el control explora más (`eps_boost`)."""
        c, _ = self.answer_confidence()
        self._lr_gain = 1.0 + self.hypercorrect * c if (self.hypercorrect and not correct) else 1.0
        nm = self.neuromod
        if not nm:
            return
        self._surprise.update(SurpriseTracker.surprise(c, correct))
        if self._reset_left > 0:
            self._reset_left -= 1
            if self._reset_left == 0:                      # fin del reinicio: vuelve lo de antes
                self.capture, self.protect, self.epsilon = self._saved_nm
        elif self.unexpected_uncertainty > nm["ne_reset"]:
            self._saved_nm = (self.capture, self.protect, self.epsilon)
            self.capture, self.protect = 1, False
            self.epsilon = max(self.epsilon, float(nm["eps_boost"]))
            self._reset_left = int(nm["window"])
            self.resets += 1

    def consistency(self, target: int, candidates, regs=None) -> np.ndarray:
        """Qué asignaciones de las ranuras de la última pregunta son consistentes con el
        objetivo según el conocimiento actual, sin efectos (la misma búsqueda retrospectiva
        de `_explain_inputs`, pero sobre asignaciones conjuntas y sin elegir una).

        `candidates`: por ranura (en el orden en que llegó a `answer`), los símbolos a
        considerar. `regs`: valores de los registros a considerar (por defecto, sólo los
        que se leyeron). Devuelve un arreglo de forma (len(regs), len(c_1), ..., len(c_k))
        con +1 si el control llega al objetivo con conocimiento establecido, -1 si llega
        con conocimiento establecido a otra respuesta (refutada) y 0 si no lo sabe.
        Llamar después de `answer` y antes de `feedback`."""
        items, cue, reg, given, events = self._episode()
        first = list(items[0])
        regs = [reg] if regs is None else [np.asarray(r, dtype=np.int64) for r in regs]
        shape = (len(regs),) + tuple(len(c) for c in candidates)
        out = np.zeros(shape, dtype=np.int8)
        for ri, r in enumerate(regs):
            for pos in np.ndindex(*shape[1:]):
                alt = list(first)
                for i, j in enumerate(pos):
                    alt[i] = int(candidates[i][j])
                its = (tuple(alt),) + tuple(items[1:])
                if isinstance(items, _Items):              # con `prev_io`: el mismo estado previo
                    its = _items(its, items.prev)
                ep = (its, cue, r, given, events)
                if self._search(target, start=ep) is not None:
                    out[(ri,) + pos] = 1
                elif self._search(target, start=ep, refute=True) is not None:
                    out[(ri,) + pos] = -1
        return out

    def teach_content(self, tokens, target: int, reg=None, confirm: bool = True):
        """Escribe en el conocimiento de largo plazo que el contenido (`tokens` en el foco
        y los registros `reg`) responde `target`, fuera de un episodio (p. ej. al
        consolidar evidencia acumulada entre episodios). El modelo interno ve la respuesta
        nueva del módulo y, con `confirm`, la registra como acertada."""
        if not self.plastic:
            return
        c = self._content(self._tok(tokens), reg=self.reg if reg is None else np.asarray(reg))
        self._teach("say", c, int(target))
        o = int(self.say.peek(c))
        self.M.observe(("say", _key(c)), o)
        if confirm and o == int(target):
            self.M.outcome(("say", _key(c)), o, True)
        self._maintain()                                   # lo que dependía de ese contenido (ver `_maintain`)

    def _abstain(self):
        """No aprende de la última respuesta: se descartan las trazas (TD no la cierra ni
        la premia o castiga), y el escritor de registros no se corregirá con lo que escribió
        a partir de ella. El conocimiento, el modelo interno, la fiabilidad y la repetición
        no la registran."""
        self.Ec[:] = 0.0; self.Er[:] = 0.0; self.ev[:] = 0.0
        self._V = None; self._r = 0.0
        self._wx = None

    # ------------------------------------------------------------------ repetición (Dyna)
    def _version(self):
        return self.kver if self.model == "perfecto" else self.M.version

    def _remember(self, ep, target):
        """Guarda un error sin explicar para repetirlo cuando el conocimiento cambie."""
        if not self.replay:
            return
        q = self._pending.setdefault(ep[1], deque(maxlen=self.replay_size))
        q.append([ep, target, self._version(), self.replayed])   # episodio, objetivo, versión, última vez

    def _situation(self, ep, prev: bool = True):
        """La situación de un episodio guardado: contenido, consigna, sostén, memoria del episodio y (con
        `prev`) la respuesta previa. None con compuerta o en modo serial."""
        items, cue, reg, given, events = ep
        if isinstance(items[0], _Ptr) or self.gate:
            return None
        return (_key(self._content(items[0], reg=reg)), cue, given, events,
                getattr(items, "prev", None) if prev else None)

    def _supersede(self, ep, target):
        sit = self._situation(ep)
        if sit is None:
            return
        q = self._pending.get(ep[1])
        if not q:
            return
        keep = [e for e in q if e[1] == target or self._situation(e[0]) != sit]
        if len(keep) != len(q):
            q.clear(); q.extend(keep)

    def _replay(self):
        """Repetición prioritaria (Dyna; ganancia según Mattar y Daw): vuelve a buscar, con
        el conocimiento de ahora, errores pasados que no se pudieron explicar, sólo si el
        conocimiento o el modelo cambiaron desde la última vez (si no, no hay nada que
        ganar). Si ahora hay camino, se enseña el control (planificación sin experiencia
        nueva) y se lo sigue repitiendo hasta que el control lo siga; entonces se olvida.
        Sólo se guardan errores que en su momento no tenían explicación: repetir también los
        explicados en el momento desestabilizó el control (transitiva en secuencia cayó a
        0.0-0.69 en 3 de 10 semillas). Medido otra vez con la repetición por ganancia
        (orquesta3): con dos consignas incompatibles sobre el mismo contenido, las
        explicaciones por composición son coincidencias, repetirlas hasta 1 - épsilon lleva el
        control a HABLAR, DECIR, y las correcciones caen en contenidos intermedios (semilla 15:
        errores de estrategia 87 -> 340, contenidos con basura 0 -> 5 de 16)."""
        ver = self._version()
        todo = [(e[3], i, q, e) for i, q in enumerate(self._pending.values()) for e in q
                if e[2] is None or e[2] != ver]
        if not todo:
            return
        todo.sort(key=lambda x: (x[0], x[1]))               # el que hace más que no se repite, primero
        for _, _, q, e in todo[:self.replay]:
            ep, target = e[0], e[1]
            self.replayed += 1
            e[3] = self.replayed
            paths = self._search(target, start=ep)
            if paths is None:
                e[2] = ver
                continue
            serial = isinstance(ep[0][0], _Ptr)
            # En lo serial (paso a paso), la versión anterior: argmax, y se borra. La ganancia necesita la
            # probabilidad de éxito del episodio; en lo serial `_success_prob` no la da, y la probabilidad
            # del camino hallado (un producto de 2 a 4 pasos sobre estados que comparten otras
            # producciones) no llegaba a 1 - épsilon: es la falla de un solo camino que la masa resolvió
            # fuera de lo serial. Medido en el contador y en «a b c» -> «A B C FIN» (test_composicion):
            # 108 situaciones repetidas una mediana de 16.5 veces y hasta 216 (4458 enseñanzas contra 91),
            # con la mejor probabilidad media en 0.86; generalización 0.40 contra 1.00, contador 0.795
            # contra 0.987. La masa por el mismo recorrido en lo serial era peor (0.62 y 0.641).
            if self.replay_gain and not serial:
                # ganancia (Mattar y Daw, 2018): con una política estocástica, repetir sigue rindiendo
                # mientras el control no llegue al objetivo con probabilidad 1 - épsilon (por cualquier
                # camino: dos caminos equivalentes no compiten, ver `_success_prob`); sin ganancia, el
                # episodio no se borra: se vuelve a evaluar cuando cambie el modelo (su prioridad se
                # recalcula, como la de toda experiencia en Mattar y Daw)
                pr = self._success_prob(target, ep)
                if pr is None:                               # (compuerta: el camino hallado)
                    pr = float(np.prod([self._policy(*s, allowed)[list(allowed).index(a)]
                                        for s, allowed, a in paths[0]]))
                sure = pr >= 1.0 - self.epsilon
            else:                                            # (versión anterior: argmax, y se borra)
                sure = all(int(a) == int(allowed[np.argmax(self._policy(*s, allowed))])
                           for s, allowed, a in paths[0])
            if sure and self.replay_gain and not serial:
                e[2] = ver
            elif sure:                                       # nada que ganar: ya lo haría así
                for i, x in enumerate(q):
                    if x is e:
                        del q[i]
                        break
            elif self._traj and self._is_ser_state(paths[0][0][0][0]):   # (con `traj`, lo serial sólo se aprende
                e[2] = ver                                   # en trayectorias de episodios enteros)
            else:                                            # lo nuevo todavía no llegó al control:
                self._teach_control(paths)                   # se repite hasta que lo siga
                e[2] = None

    def _success_prob(self, target: int, start, floor: float = 1e-3):
        """Probabilidad de que la política (sin la exploración) llegue al objetivo en un episodio
        guardado, según el modelo interno: la suma, sobre los caminos que la política puede tomar, de
        su probabilidad si terminan en una respuesta establecida igual al objetivo (las ramas por
        debajo de `floor` no se siguen). Es el valor de la política en ese episodio: su ganancia de
        repetir (Mattar y Daw, 2018) es 1 menos esto. Con varios caminos equivalentes (en C1, DECIR
        f(v) o HABLAR y EMITIR), la masa de todos cuenta: exigir uno solo hacía competir las
        imitaciones de los dos y la repetición no terminaba nunca. None con compuerta o en modo serial."""
        items, cue, reg, given, events = start
        if self.gate or isinstance(items[0], _Ptr):
            return None
        prev = getattr(items, "prev", None)
        rec = (lambda f: _recall_events(events, f)) if self.fast is not None else (lambda f: _NONE)  # noqa: E731
        rbk = (lambda f: _recall_back(events, f)) if (self.back and self.fast is not None) else (lambda f: None)  # noqa: E731
        mapc = self._map_of(events)
        f0 = items[0]
        total = 0.0
        stack = [(1.0, f0, given, rec(f0), -1, 0)]
        while stack:
            pr, focus, hold, recall, last, clock = stack.pop()
            bk = rbk(focus)
            s = self._state(cue, last, clock, focus, recall, hold, reg, None, prev, bk, mapc)
            allowed = self._allowed(clock, focus, events, cue)
            p = self._policy(*s, allowed)
            c = self._content(focus, reg=reg)
            for k, a in enumerate(allowed):
                m = pr * float(p[k])
                if m < floor:
                    continue
                a = int(a)
                if a in _INTERNAL:
                    for f in self._successors(a, focus, recall, c, None, bk)[:1]:
                        stack.append((m, f, hold, rec(f), a, clock + 1))
                else:
                    out, sure = self._outcome(a, focus, recall, c, s, None)
                    if sure and out == target:
                        total += m
        return total

    # ------------------------------------------------------------------ simulación interna
    def _outcome(self, a, focus, recall, c, s, over=None):
        """Qué habría respondido la acción `a` y si sale de conocimiento establecido."""
        if self._is_say(a):
            if isinstance(focus, _Ptr):
                c = self._glance_content(focus, self._glance_of(a))
            return self._sim("say", c, over)
        if self._is_recall(a):                             # (memoria episódica: se da por fiable)
            o = self._ep_meaning(self._word_at(focus, self._glance_of(a)))
            return o, o >= 0
        if a == COPY:
            return self._best(recall), True
        if a == EMIT:
            return (focus[0] if focus else -1), True
        return self._sim("judge", self._base(s), over)     # JUDGE

    def _successors(self, a, focus, recall, c, over=None, back=None):
        """Focos posibles tras un paso interno (lista vacía si no lleva a nada establecido).
        HABLAR con conocimiento establecido pero inconsistente abre una rama por cada salida
        plausible (probabilidad >= `branch`, sólo con el modelo perfecto). `back`: lo que
        precedió al foco (para RETROCEDER). En modo serial, SEGUIR, RETROCEDER y VOLVER mueven el
        puntero (una posición, o al principio) y la cuenta de respuestas en la posición vuelve a 0."""
        if isinstance(focus, _Ptr) and a in _MOVES:
            p = focus.p + 1 if a == FOLLOW else (focus.p - 1 if a == BACK else 0)
            if not 0 <= p <= len(focus.s):
                return []
            vis = focus.vis[:p] + (focus.vis[p] + 1,) + focus.vis[p + 1:]
            return [_ptr(focus.s, p, 0, 1 if a == RETURN else focus.ret, vis, focus.said)]
        if a == FOLLOW:
            b = self._best(recall)
            return [(b,)] if b >= 0 else []
        if a == BACK:
            b = self._best(back) if back is not None else -1
            if b < 0 and self._back_keep and len(focus):     # nada precedió: el foco queda, marcado
                return [_Stay(focus)]
            return [(b,)] if b >= 0 else []
        out, sure = self._sim("say", c, over)
        if sure:
            return [(out,)]
        if self.branch <= 0.0 or self.model != "perfecto":
            return []
        net = self.say
        v = net.layer.forward(*c)
        if v.novel or not len(v.winners) or net.layer.hits[int(v.winners[0])] < 1:
            return []
        p = net.readout.probs(net.readout.potentials(v.winners, net._votes(v)))
        return [(int(o),) for o in np.flatnonzero(p >= self.branch)]

    def _search(self, target: int, start=None, over=None, refute: bool = False):
        """Busca, con el conocimiento actual (según el modelo interno) y sin efectos, una
        secuencia de pasos (compuerta incluida) que habría llevado al objetivo. Devuelve
        una lista de caminos [(estado, permitidas, acción)], o None si no encuentra ninguno.

        "guiada": mejor primero según la propia política (costo = -log prob, con el piso
        de exploración), con a lo sumo `budget` nodos expandidos. Devuelve el camino más
        probable para el control actual: el que pide menos cambio. Los caminos largos
        cuestan más, así que también prefiere lo más corto (navaja de Occam).
        "amplitud": la búsqueda exhaustiva por niveles de la versión anterior.

        `start`: un episodio guardado (si no, la última pregunta). `over`: hipótesis sobre
        el conocimiento que se dan por ciertas (ver `_adjudicate`). `refute`: en cambio,
        mira qué habría respondido el control siguiendo su camino más probable, y devuelve
        ese camino sólo si termina en una respuesta establecida distinta del objetivo (la
        alternativa queda descartada); None si no la descarta (lleva al objetivo o el
        conocimiento no dice qué daría).

        Sólo cuenta conocimiento establecido: un acierto por casualidad no prueba que el
        error fue de estrategia."""
        items, cue, reg, given, events = self._episode() if start is None else start
        prev = getattr(items, "prev", None)
        if self.fast is not None:
            rec = lambda f: _recall_events(events, f)  # noqa: E731
        else:
            rec = lambda f: _NONE  # noqa: E731
        if self.back and self.fast is not None:
            rbk = lambda f: _recall_back(events, f)  # noqa: E731
        else:
            rbk = lambda f: None  # noqa: E731
        mapc = self._map_of(events)
        if self.search == "amplitud":
            return self._search_bfs(target, items, cue, reg, given, rec, over, refute, prev, rbk, mapc, events)
        tie = itertools.count()
        # nodo: (costo, desempate, tipo, foco, sostén, recuerdo, última, reloj/ítem, camino,
        # focos ya recorridos en el camino)
        if self.gate:
            heap = [(0.0, next(tie), "g", (), frozenset(), None, -1, 0, [], frozenset())]
        else:
            f0 = items[0]
            heap = [(0.0, next(tie), "t", f0, given, rec(f0), -1, 0, [], frozenset([_fkey(f0)]))]
        n = 0
        closed: dict = {}                                  # (estado, foco, sostén) expandido -> menor reloj
        while heap and n < self.budget:
            cost, _, kind, focus, hold, recall, last, clock, path, seen = heapq.heappop(heap)
            if kind == "s":                                # se sacó una solución: es la más probable
                self._sol_focus = focus                    # (dónde terminó: ver la realineación en `feedback`)
                return [path]
            if kind == "r":                                # refutación: el desenlace más probable
                sure, out = recall
                return [path] if sure and out != target else None
            if kind == "t":
                bk = rbk(focus)
                s = self._state(cue, last, clock, focus, recall, hold, reg, over, prev, bk, mapc)
                kf = _fkey(focus)
                if kf is not None:
                    # el mismo nodo ya se expandió por un camino más barato y con no más pasos
                    # (p. ej. RETROCEDER sin predecesor y después SEGUIR llega al mismo estado que
                    # SEGUIR): lo que sigue de él es igual o menos y más caro; no gasta presupuesto
                    node = (s[0].tobytes(), kf, hold)
                    if closed.get(node, self.max_steps + 1) <= clock:
                        continue
                    closed[node] = min(clock, closed.get(node, clock))
            n += 1; self.expanded += 1
            if kind == "g":                                # compuerta del ítem `clock`
                s = self._gate_state(cue, last, focus, hold, items[clock], prev)
                q = (1.0 - self.epsilon) * self._policy(*s, _GATE) + self.epsilon / 2
                for k, a in enumerate(_GATE):
                    a = int(a)
                    f, h = self._gated(a, items[clock], focus, hold, clock)
                    step = path + [(s, _GATE, a)]
                    cst = cost - float(np.log(q[k]))
                    if clock + 1 < len(items):
                        heapq.heappush(heap, (cst, next(tie), "g", f, h, None, a, clock + 1, step, seen))
                    else:
                        heapq.heappush(heap, (cst, next(tie), "t", f, h, rec(f), a, 0, step, seen | {_fkey(f)}))
                continue
            allowed = self._allowed(clock, focus, events, cue)
            q = (1.0 - self.epsilon) * self._policy(*s, allowed) + self.epsilon / len(allowed)
            c = self._content(focus, reg=reg)
            forced = self._forced(s, path)
            for k, a in enumerate(allowed):
                a = int(a)
                if forced is not None and a != forced:
                    continue
                step = path + [(s, allowed, a)]
                cst = cost - float(np.log(q[k]))
                if a in _INTERNAL:
                    for f in self._successors(a, focus, recall, c, over, bk):
                        kf = _fkey(f)
                        if a in _MOVES and kf is not None and kf in seen:
                            # un recorrido que vuelve a un foco del mismo camino (SEGUIR y RETROCEDER
                            # de ida y vuelta, o RETROCEDER otra vez sin predecesor) es un ciclo: no
                            # explica nada que el camino sin el ciclo no explique y, con RETROCEDER,
                            # gastaba el presupuesto (ver `_fkey`)
                            continue
                        heapq.heappush(heap, (cst, next(tie), "t", f, hold, rec(f), a, clock + 1, step,
                                              seen | {kf}))
                else:
                    out, sure = self._outcome(a, focus, recall, c, s, over)
                    if refute:
                        heapq.heappush(heap, (cst, next(tie), "r", focus, hold, (sure, out), a, clock, step, seen))
                    elif sure and out == target:
                        if self.reliability:
                            ok, n_try = self.rel.get((s[0].tobytes(), a), (0, 0))
                            cst -= self.reliability * float(np.log((ok + 1.0) / (n_try + 2.0)))
                        if isinstance(focus, _Ptr) and self._says_word(a) and self._sc.get("reuse", 0.0):
                            # correspondencia uno a uno como sesgo declarado de la explicación: decir
                            # otra vez una palabra que ya se dijo en esta producción cuesta más
                            q_ = focus.p + self._glance_of(a)
                            cst += self._sc["reuse"] * min(focus.said[q_], 1)
                        heapq.heappush(heap, (cst, next(tie), "s", focus, hold, None, a, clock, step, seen))
        return None

    def _forced(self, s, path):
        """Si el camino ya pasó por este mismo estado, la acción tiene que ser la misma: el
        control es reactivo (una función del estado), así que una explicación que en el
        mismo estado hace dos cosas distintas no la puede aprender. Sin esta restricción,
        la composición en orden adverso encontraba HABLAR, HABLAR, EMITIR, que el control
        no distingue de HABLAR, EMITIR (mismo estado tras cada HABLAR) y no convergía."""
        if not self.reactive:
            return None
        key = s[0].tobytes()
        for (si, _), _, a in path:
            if si.tobytes() == key:
                return int(a)
        return None

    def _search_bfs(self, target, items, cue, reg, given, rec, over, refute=False, prev=None,
                    rbk=lambda f: None, mapc=None, events=()):
        if self.gate:                                       # la compuerta, enumerada
            roots = [((), frozenset(), -1, [])]
            for i, it in enumerate(items):
                nxt = []
                for focus, hold, last, path in roots:
                    s = self._gate_state(cue, last, focus, hold, it, prev)
                    for a in _GATE:
                        f, h = self._gated(int(a), it, focus, hold, i)
                        nxt.append((f, h, int(a), path + [(s, _GATE, int(a))]))
                roots = nxt
        else:
            roots = [(items[0], given, -1, [])]
        frontier = [(f, h, rec(f), last, path) for f, h, last, path in roots]
        for clock in range(self.max_steps + 1):
            nxt = []; found = []
            for focus, hold, recall, last, path in frontier:
                self.expanded += 1
                bk = rbk(focus)
                s = self._state(cue, last, clock, focus, recall, hold, reg, over, prev, bk, mapc)
                allowed = self._allowed(clock, focus, events, cue)
                c = self._content(focus, reg=reg)
                forced = self._forced(s, path)
                for a in allowed:
                    a = int(a)
                    if forced is not None and a != forced:
                        continue
                    step = path + [(s, allowed, a)]
                    if a in _INTERNAL:
                        for f in self._successors(a, focus, recall, c, over, bk):
                            nxt.append((f, hold, rec(f), a, step))
                    else:
                        out, sure = self._outcome(a, focus, recall, c, s, over)
                        if sure and (out != target if refute else out == target):
                            found.append(step)
            if found:
                return found
            frontier = nxt
            if not frontier:
                break
        return None

    def _teach_control(self, paths, fast: bool = False, note: bool = True):
        """Corrige el control hacia las secuencias que habrían funcionado (regla delta local,
        repartida entre los caminos)."""
        w0 = self.lr * self._ctl_gain / len(paths)
        for path in paths:
            w = w0 * (self._imitate if path and self._is_ser_state(path[0][0][0]) else 1.0)
            for s, allowed, a in path:
                s_idx, s_val = s
                p = self._policy(s_idx, s_val, allowed)
                g = -p; g[list(allowed).index(a)] += 1.0
                W = self._Wf if fast else self.Wc
                if fast:                                   # (ver `_abstract`)
                    keep = self._abstract(s_idx)
                    s_idx, s_val = s_idx[keep], s_val[keep]
                W[allowed[:, None], s_idx[None, :]] += w * g[:, None] * s_val[None, :]
                if not fast and note:
                    self._note_alias(s, int(a))

    def _follow(self, paths, target, cap: int = 30):
        """Un error explicado cuya situación ya tuvo un error explicado con *otro* objetivo es un cambio del
        mundo en la misma situación (no la variabilidad entre situaciones distintas que el estado del
        control confunde): se enseña el camino que lo explica hasta que el control lo siga con probabilidad
        1 - épsilon, la ganancia de la repetición (`_replay`, Mattar y Daw, 2018) aplicada a lo recién
        vivido. Cualquier otro error explicado se enseña un paso, como siempre: el control promedia entre
        situaciones que su estado no distingue (cadenas de 1 y 2 saltos), y aprenderlas de una sola vez lo
        haría oscilar entre explicaciones incompatibles. (Sólo el primer paso cuenta para abrir franjas.)"""
        sit = self._sit
        if "seguir" in self.ablate or sit is None or self._ser_ep or self.gate:
            return
        last = self._sit_expl.get(sit)
        self._sit_expl[sit] = int(target)
        if last is None or last == int(target):
            return
        path = paths[0]
        for _ in range(cap):
            pr = float(np.prod([self._policy(*s_, al)[list(al).index(a)] for s_, al, a in path]))
            if pr >= 1.0 - self.epsilon:
                break
            self._teach_control(paths, note=False)

    def _abstract(self, s_idx):
        """Qué entradas del estado aprenden los pesos rápidos: no la identidad de las palabras que
        las demostraciones definen (las primitivas del episodio son variables: lo que se aprende de
        «dax fep» tiene que valer para «zup fep»), sí la de las demás (las palabras de función, que
        llevan la regla), la clase de cada palabra y el resto del estado."""
        i = np.asarray(s_idx) % self.D_base
        keep = np.ones(len(i), dtype=bool)
        if not self._ep_mean:
            return keep
        N, D1 = self.N, self._sdmax + 1
        word = (i >= self.o_ser) & (i < self._o_cls)
        t = ((i - self.o_ser) // D1) % (N + 1)
        vis = (i >= self._o_vis) & (i < self._o_vis + N * 4)
        tv = (i - self._o_vis) // 4
        for k in np.flatnonzero(word | vis):
            w = int(t[k] if word[k] else tv[k])
            if w < N and self._ep_meaning(w) >= 0:
                keep[k] = False
        return keep

    # ------------------------------------------------------------------ orquesta: franjas por consigna
    def _note_alias(self, s, a):
        """Crédito estructural de una franja de señales (como la distinción útil de McCallum: una
        señal entra al estado sólo si separa lo que el estado sin ella confunde). En el estado `s`
        que ve el control de la consigna se le enseñó la acción `a` (o, con ("juicio", objetivo), el
        juicio habría tenido que dar ese objetivo: ver `_judge_candidate`); por cada mecanismo con la
        franja cerrada se cuenta qué acción se enseñó con cada valor de sus señales. Si dos valores
        piden, cada uno de forma consistente (`capture` veces y 2/3 de las veces), acciones
        distintas, ese mecanismo distingue lo que la consigna confunde: se abre su franja."""
        if not (self.orchestra and self.plastic and isinstance(s, _S) and self._mechs):
            return
        cue = s.cue
        closed = [j for j, m in enumerate(self._mechs) if not self._on(m, cue)]
        if not closed:
            return
        d = self._alias.setdefault((cue, s[0].tobytes()), {})
        mo = self._mech_of
        for j in closed:
            m = self._mechs[j]
            code = tuple(i for i in s.full if mo[i] == j)
            cnt = d.setdefault(m, {}).setdefault(code, {})
            cnt[a] = cnt.get(a, 0) + 1
            if len(d[m]) < 2:
                continue
            best = set()
            for c in d[m].values():
                k, n = max(c.items(), key=lambda x: x[1])
                if n >= self.capture and 3 * n >= 2 * sum(c.values()):
                    best.add(k)
            if len(best) >= 2:
                self._open_gate(m, cue, "distingue")

    def _probe_open(self, target):
        """Crédito estructural de una franja de acciones (el Go exploratorio de PBWM, O'Reilly y
        Frank, 2006, hecho en la imaginación): un error de la consigna que la búsqueda no explica se
        vuelve a buscar con la franja abierta a prueba. Se lleva el promedio (tasa 0.1) de cuántos
        de esos errores explica; si explicó al menos `capture` y la mayoría de los recientes, se
        abre y el control aprende el camino (la dopamina positiva de PBWM al abrir). Devuelve los
        caminos si se abrió; si no, None (cerrada, el mecanismo no tuvo ningún efecto)."""
        if not (self.orchestra and self.plastic) or "back" not in self._ranges:
            return None
        cue = self._q[1]
        if self._on("back", cue) or self._ser_ep:
            return None
        self._probe = "back"
        try:
            paths = self._search(target)
        finally:
            self._probe = None
        if paths is not None and paths[0][-1][2] not in (COPY, EMIT):
            # RETROCEDER es una franja de relaciones del mapa del episodio: explica un error si trae
            # al foco un símbolo que hacia adelante no se alcanza y la respuesta sale de ahí (de la
            # memoria). Un camino que termina en JUZGAR o DECIR usa lo de atrás como señal para otro
            # módulo, que también puede aprender sin la franja: en la transitiva, RETROCEDER explicaba
            # los primeros errores (antes de que el juicio fuera fiable), se abría y el control
            # aprendía el atajo posicional (orden de 8: 0.8 en una de 3 semillas).
            paths = None
        e = self._expl.setdefault((cue, "back"), [0, 0.0])
        e[1] += 0.1 * (float(paths is not None) - e[1])
        if paths is None:
            return None
        e[0] += 1
        if e[0] >= self.capture and e[1] >= 0.5:
            self._open_gate("back", cue, "explica")
            return paths
        return None

    def _probe_judge(self, target):
        """Crédito estructural de la franja del juicio. El juicio responde con una función del
        estado del proceso (no ve el contenido): explicaría un error que nada explica si, en el estado
        con que el control respondió (o con el que empezó), el objetivo de los errores sin explicar de
        la consigna fue siempre el mismo (`capture` veces y 2/3 de las veces), como FIN al final de
        una cadena o SÍ cuando el foco alcanzó lo sostenido. Se abre como RETROCEDER (`_probe_open`):
        si explicó al menos `capture` errores y la mayoría de los recientes. Sin esto, con el juicio
        disponible en todas las consignas, en las tareas de elección el control elegía JUZGAR y se
        equivocaba (reversión serial: 76 veces, 64 mal), y el juicio competía con DECIR.

        Devuelve el estado del juicio que lo explicaría (o None). Abierta o cerrada, ese error no es
        de conocimiento del contenido: con la franja abierta se le enseña al juicio en ese estado (ver
        `feedback`); sin esto, DECIR aprendía SÍ/NO sobre el contenido (dos SÍ seguidos se consolidan)
        y competía con el juicio (transitiva con compuerta aprendida: 1 de 4 semillas)."""
        if not (self.orchestra and self.plastic) or "judge" not in self._ranges or self.judge is None:
            return None
        cue = self._q[1]
        if self._ser_ep or (self._path and self._path[-1] == JUDGE):
            return None                                    # (si respondió el juicio, su crédito es el de siempre)
        hit = None
        for st in {id(x): x for x in (getattr(self, "_ls", None), getattr(self, "_fs", None)) if x is not None}.values():
            js = self._base(st)
            t = self._jtab.setdefault((cue, js[0].tobytes()), {})
            t[target] = t.get(target, 0) + 1
            n = t[target]
            if (hit is None and n >= self.capture and 3 * n >= 2 * sum(t.values()) and not self._in_progress(target)
                    and not (cue in self._jrefuted and self._refuted(cue, js[0].tobytes()))):
                # (una consigna donde el juicio ya se cerró por refutación no lo reabre desde un estado refutado:
                # sin esto la franja se abría y se cerraba en cada ensayo, acarreo binario con un registro)
                hit = js
                self._jhits.setdefault(cue, set()).add(js[0].tobytes())
        if self._on("judge", cue):
            return hit
        e = self._expl.setdefault((cue, "judge"), [0, 0.0])
        e[1] += 0.1 * (float(hit is not None) - e[1])
        if hit is not None:
            e[0] += 1
            if e[0] >= self.capture and e[1] >= 0.5:
                self._open_gate("judge", cue, "explica")
        return hit

    def _note_context(self, target: int, cue):
        """Registro de contingencia para el juicio: en cada estado del juicio por el que pasó la respuesta
        (el de la situación planteada y el de la última decisión), qué objetivo tuvo cada pregunta (el
        último). Se anota en todos los ensayos, no sólo en los errores sin explicar."""
        if self.gate:
            return
        q = (_key(self._content(self._q[0][0], reg=self._q[2])), self._q[3])
        for st in {id(x): x for x in (getattr(self, "_ls", None), getattr(self, "_fs", None)) if x is not None}.values():
            self._jctx.setdefault((cue, self._base(st)[0].tobytes()), {})[q] = int(target)

    def _in_progress(self, target) -> bool:
        """¿El conocimiento del contenido ya explica el objetivo o lo está aprendiendo (tiene una corrección
        marcada hacia él en esta consigna)? Entonces el juicio no se lleva el error: una franja se abre por
        lo que el núcleo no explica (como el caso b de `_judge_owns`). Sin esto, con la misma pregunta y el
        mismo objetivo repetidos, el juicio «explicaba» el segundo error (el objetivo parecía función del
        estado), la marca nunca llegaba a la captura y el conocimiento no aprendía (test_emit_after_speak...,
        red completa)."""
        if "en_curso" in self.ablate or self._ser_ep or self.gate:
            return False
        cue = self._q[1]
        cs = [self._content(self._q[0][0], reg=self._q[2])] + [c for c, _ in self._consults[-1:]]
        for c in cs:
            if not len(c[0]):
                continue
            tag = self._tags.get((("say", _key(c)), cue))
            if (tag is not None and tag[0] == target) or self._know(c)[0] == target:
                return True
        return False

    def _refuted(self, cue, h) -> bool:
        return len(set(self._jctx.get((cue, h), {}).values())) > 1

    def _close_judge(self, cue):
        """La franja del juicio se abrió porque en ciertos estados el objetivo era una función del estado
        (`_probe_judge`). Si la contingencia de todos los ensayos refuta eso en todos esos estados (en cada
        uno, dos preguntas distintas tuvieron objetivos distintos), la razón por la que se abrió ya no vale
        y se cierra: el juicio deja de participar en esa consigna hasta que vuelva a explicar errores."""
        if "cerrar" in self.ablate or not self.orchestra or cue not in self._open.get("judge", ()):
            return
        hits = self._jhits.get(cue)
        if not hits:
            return
        if all(self._refuted(cue, h) for h in hits):
            self._open["judge"].discard(cue)
            self._jrefuted.add(cue)
            self._jhits[cue] = set()
            self.opened.append((self._n_ep, cue, "judge", "cierra"))

    def _open_gate(self, m: str, cue, why: str):
        if cue in self._open[m]:
            return
        self._open[m].add(cue)
        self.opened.append((self._n_ep, cue, m, why))
        for e in self._pending.get(cue, ()):                # lo que no se explicaba, a repetir
            e[2] = None

    # ------------------------------------------------------------------ mapa cognitivo
    def _judge_candidate(self, target, cue, ep):
        """`cogmap`: respondió la memoria episódica, no había camino al objetivo y no hay
        conocimiento que culpar. El juicio sobre el estado es el módulo candidato: aprende el
        objetivo para el estado con que empezó a pensar (la situación tal como se planteó,
        donde JUZGAR habría respondido) con la misma marca y captura (un objetivo episódico, que
        cambia cada vez, nunca se consolida; uno ligado a una posición de la estructura, como
        FIN al final de la cadena, sí). Al consolidarse, el modelo interno ve la respuesta
        nueva del juicio y la da por confirmada (las repeticiones consistentes son la
        evidencia), así la búsqueda retrospectiva ya puede usar JUZGAR en ese estado."""
        js = self._base(self._fs)
        self._correct("judge", js, target, cue, ep, True)     # (el juicio pudo no haber respondido)
        out, _ = self._know(js, self.judge)
        k = ("judge", _key(js))
        if out == target and not self.M.predict(k)[1]:
            self.M.observe(k, out)
            self.M.outcome(k, out, True)

    def _map_of(self, events):
        if not self.cogmap:
            return None
        from .cogmap import map_code
        return map_code(events, self._map_size.expected() if self._cm_size else 0)

    def stats(self) -> dict:
        return self._stats()

    def _stats(self) -> dict:
        return dict(neurons=self.say.layer.n, expanded=int(self.expanded), replayed=int(self.replayed),
                    judge_neurons=self.judge.layer.n if self.judge is not None else 0,
                    revised=self.revised.tolist(), abstained=int(self.abstained),
                    blamed_inputs=int(self.blamed_inputs),
                    **{name: int(n) for name, n in zip(self.action_names(), self.decisions)})

    def action_names(self) -> tuple:
        """Nombre de cada acción por su índice (con `serial`, las miradas: «decir@-1», ...)."""
        return (_ALL_NAMES[:min(len(_ALL_NAMES), self._n_act)] + tuple(f"decir@{r:+d}" for r in self._glances)
                + tuple(f"recordar@{r:+d}" for r in self._recalls))
