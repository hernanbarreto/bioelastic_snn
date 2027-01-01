"""Recordar antes de aprender: ramas dendríticas para situaciones distintas (candidata; README 2.5, regla 10).

Un solo juego de pesos no puede guardar dos respuestas opuestas a lo mismo que se ve: la calle abierta y la calle cerrada. Acá
cada neurona, de la corteza, del actor y del crítico, tiene varias ramas, cada una con sus sinapsis, y una sola está abierta, la
misma en todas. Solo la rama abierta decide y solo ella puede cambiar. Qué rama se abre lo dice una señal común, como la de un
neuromodulador; lo demás es de cada neurona.

Todo cuelga de la suficiencia (suficiencia.py), que ya cuenta los fallos. No hay etiqueta ni modelo del mundo:
  1. Cuando lo que sabe alcanza, la rama abierta se guarda, con la media de lo que se veía.
  2. Cuando deja de alcanzar, la red no aprende todavía: recuerda. Abre las ramas guardadas de a una, primero la que se guardó
     viendo lo más parecido a lo de ahora, y sigue contando fallos con la misma cuenta. La que venía usando también compite: tiene
     una segunda oportunidad, y así dos fallos por azar no abren el aprendizaje.
  3. Dos fallos cercanos descartan una rama. Probar no es aprender: mientras prueba está en reposo y nada cambia.
  4. Si una se sostiene, sigue con esa. Si ninguna alcanza, aprende en una rama nueva, copia de la que más aguantó. Lo guardado
     queda intacto. Si la que más aguantó estaba a medio aprender y es la que se guardó viendo lo más parecido, sigue con ella.

Lo que se ve ordena las candidatas; los fallos deciden. En la calle cerrada se ve lo mismo, y solo los fallos la distinguen.

El desafío también puede cambiar mientras la red todavía aprende, sin haber llegado a saber. Ahí no hay reposo que se rompa. La
señal son dos fallos seguidos en que lo que ve está más lejos de lo que venía viendo que en cualquier momento anterior de esa rama. Lo
anterior son muestras cada 100 pasos, 19 como mínimo, y cuentan recién 1 000 pasos después, para que el cambio no se compare
consigo mismo. Con 19 muestras, un récord por azar ocurre 1 vez en 20, y con el tiempo cada vez menos. Entonces guarda a medias lo
que aprendía y recuerda; esa rama ya no se sigue cambiando: si nada alcanza, aprende en una nueva. No se compara con los fallos
anteriores porque quien casi aprendió casi no falla.

Por qué también la corteza tiene ramas. El actor lee las ocultas, y las ocultas siguen cambiando con lo que se aprende después: una
rama de acción guardada leería otra cosa. Las otras dos salidas, y por qué no:
  * protegerla con el sueño de episodios: el sueño repasa qué símbolo viene, y muchas capas ocultas distintas predicen lo mismo.
    Conserva la salida de la corteza y no la actividad que lee el actor. Queda escrita como alternativa: ramas solo en la acción y
    sueño en la corteza, con 13 % de la memoria (600 sinapsis por rama en lugar de 4 508). Es donde="accion", abajo;
  * que las ramas lean solo la entrada, que es fija: el actor que lee solo la entrada aprende más tarde y peor (README 6.19).
El precio es memoria: una copia de las sinapsis plásticas por rama.

Ramas solo en la acción (candidata; donde="accion", en CerebroTasas). El miedo de arriba se midió y no se cumplió: a una red que perdió
CartPole por aprender Pong se le devolvió solo el actor y el crítico viejos, sobre la corteza nueva, y recuperó el 94 % (README 6.36). Así
que cada situación guarda solo cómo actuar, 600 sinapsis, y la corteza es una y la leen todas. Lo que cambia con el sueño encendido:
  * al aprender algo nuevo la corteza sigue aprendiendo, como en el default, y el sueño repasa lo que se está olvidando. En reposo, a
    prueba y practicando, queda quieta;
  * el sueño se sondea al aprender, que es cuando la corteza cambia y puede olvidar. En reposo no hay sondas, y solo se termina el sueño que
    quedó pendiente. Dormir cambia la corteza y nunca una rama, ni la abierta ni las guardadas;
  * lo que pasa dormida no juzga a la rama abierta: un fallo ahí no es de lo que sabe, y el gasto es del sueño. No cuenta como fallo ni como
    oportunidad;
  * nada obliga a la corteza a conservar la actividad que leen las ramas viejas. Se mide: si una deja de servir, los fallos lo dicen.

Reconocer (candidata; reconoce="previo" o "ahora"). En la primera medición lo guardado estaba intacto y el costo era encontrarlo. La red que
aprendía tardaba unos 3 000 pasos en poder notar un cambio, porque al empezar a aprender no tiene con qué comparar, y seguía sobre la
rama equivocada; y al recordar probaba también las de otros juegos, que caen enseguida. Pero las ramas guardadas ya saben qué es normal
ver en su situación: cada una guarda lo más lejos que estuvo de su media, su rango. Con eso:
  * si lo que venía viendo es normal para alguna guardada, eso es lo conocido. Dos fallos seguidos viendo algo fuera del rango de todas
    esas y de lo que venía viendo, y el desafío cambió: recuerda, sin esperar. "previo" toma lo conocido del fallo anterior, así no
    lleva nada del cambio, y pide que otra guardada se parezca más; "ahora" lo toma en el fallo mismo;
  * al recordar, la que sigue se elige con lo que ve en ese momento, entre todas las que esa búsqueda no descartó; y si lo que ve es
    normal para alguna guardada, no prueba las que se le parecen menos que todas esas;
  * si una rama a prueba estaba en lo suyo y ya no, no se la descarta: el desafío cambió, y busca de nuevo entre todas;
  * si ninguna alcanza, aprende desde la que se guardó viendo lo más parecido, y no desde la que más aguantó: con dos fallos cada una, el
    aguante es ruido, y la que venía de antes del cambio traía el suyo. Si esa quedó a medias, sigue en ella en lugar de copiarla.
Lo que ve ahora es la media de los últimos 100 pasos o desde el último fallo, lo más corto: tras un cambio, enseguida es todo de lo
nuevo. Para que un juego que enciende muchas líneas no tape a otro, lo que ve se normaliza en cada paso. No hay parámetros nuevos. Lo
que se ve separa juegos y no condiciones del mismo juego: en la calle cerrada siguen decidiendo solo los fallos.
Se probó en su lugar la anticipación de la corteza, la rama que mejor anticipa el símbolo que viene. Separa los juegos, pero necesita
de 200 a 800 pasos, y lo que se ve, unos 50.

Notar al ver (candidata; reconoce="ver"). Con "previo" y "ahora" hacen falta dos fallos para sospechar que el desafío cambió. Pero en
cuanto la entrada deja de ser la de siempre y pasa a ser la de otra rama guardada, ya se sabe. En cada paso compara lo que ve (la media de
tau_corto pasos) con lo normal de la rama abierta y de las que se guardaron viendo lo mismo:
  * si sale de lo normal, deja de mezclarlo con lo propio y lo sigue aparte. Si vuelve, lo que vio en el medio también era lo suyo, y el
    rango se ensancha;
  * si lo de ahora es normal para otra guardada que se ve distinta, el desafío cambió: guarda lo que aprendía y prueba esa, sin esperar un
    fallo. La vista propone y los fallos deciden: queda a prueba igual que siempre;
  * dos ramas se ven igual si lo que vio una es normal para la otra. Entre ellas la vista no decide nunca, y mandan los fallos: la calle
    abierta y la cerrada, o un juego y su espejo;
  * al fallar prueba las que se guardaron viendo esto. La abierta acaba de mostrar que no alcanza y no se la prueba de nuevo: si no hay
    otra, aprende enseguida en una copia, y la original queda. Si venía aprendiendo, sigue desde ahí y no pierde lo que llevaba.
Con desmiente=True, los fallos corrigen a la vista. Lo que se ve depende también de cómo se juega, y mientras aprende puede parecer otra
situación. Si la vista propuso otra, falló, y se volvió a la que se había dejado, esas dos quedan anotadas como que se ven igual, y la vista
pide el doble de pasos afuera para volver a proponer, hasta que una búsqueda sirva o lo que aprende alcance. A los fallos no se les pide más.
Contraste (contrasta=True). La media de 100 pasos tarda unos 80 en salir de lo normal, casi una pelota. Pero de qué juego se trata se sabe en
pocos pasos comparando con las otras guardadas. Para cada una suma, paso a paso, lo que se parece lo que ve a la otra menos lo que se parece a lo
propio, sin bajar de cero, y guarda hasta dónde llegó esa suma estando en lo suyo: su marca. Si pasa el doble de la marca, y más de lo que puede dar
una sola percepción, propone esa otra. El doble porque un récord apenas mayor ocurre siempre por azar. Si la vista se equivocó, la marca sube
hasta ahí: dos situaciones que se ven parecidas, o una vista que cambia con cómo se juega, terminan sin avisar, y mandan los fallos.
Volver a lo último (vuelve=True). Al buscar mientras aprende y no encontrar, la red seguía desde la que más había aguantado, que podía ser vieja:
perdía lo aprendido desde entonces. Ahora sigue desde lo último que aprendió, salvo que una probada quedó a medias y lo que ve es lo suyo. Una
completa que falló acá no es la de esto. Si lo que ve no es lo suyo, sigue en una copia: la que dejó queda como estaba. Hace falta donde se falla seguido, como en W4: existir cuesta energía, y cada paso sin comer es un fallo.
Nunca visto (nunca_visto=True; candidata, README 6.41). Una rama que todavía aprende se deja si falla habiendo salido de lo suyo, y eso se mide contra lo
que venía viendo, que incluye la copia de su propio acto. Un juego dibujado en otras líneas tardaba unos cinco intentos en notarse, y a veces no se notaba
nunca; después se probaban las guardadas enteras, que no podían servir. Acá, si pasa el doble de lo que suele pasar entre dos consecuencias sin ver
ninguna línea que haya visto en esta rama, es otra situación: abre una copia, y no prueba las que tampoco las vieron. El doble es el de la sequía
(suficiencia.py), y lo que suele pasar es el intervalo que ya aprende el horizonte: sin él no actúa.

Turnos (turnos=True): turnos.py. Separar (separa=True). El marco recuerda qué líneas se encendieron juntas alguna vez, porque esas no son lugares de una
misma cosa. CartPole enciende muchas a la vez, y en las mismas líneas Pong ya no ubicaba nada. Al abrir otra rama ese recuerdo empieza de nuevo.
A mano (orden="mano"). Guardado y a mano son dos cosas distintas. La vista propone las que se guardaron viendo esto; entre ellas no distingue, y
se prueba primero la que está más a mano: cada vez que sirvió pesa la inversa del tiempo que pasó desde entonces. Lo frecuente y lo reciente
sube, lo viejo baja y nunca llega a cero. Solo ordena: no borra ni degrada. La inversa es la potencia más simple, sin escala de tiempo que elegir;
el exponente 1 es una elección y no una medida. Controles: "vista", la más parecida primero, y "azar".
Buscar no cambia nada de lo guardado. No hay umbral de parecido puesto a mano: el rango lo mide cada rama en su situación.

Mantenimiento (candidata; mantiene=True). En 30 vidas quedaban 5.2 ramas y 1.9 completas; de 100 a medias, 69 nunca se sostuvieron, y
probarlas llevó 14 000 pasos por vida. La red ordena despierta, en dos momentos que ya existen y sin un estado aparte:
  * al guardar, junta con la recién guardada las que deciden lo mismo. Cada rama guarda sus casos, 32 percepciones, una cada tau_corto pasos.
    Si sobre los casos de una y sobre los de la otra la distancia media entre lo que elegirían no pasa de `igual`, son la misma: queda la nueva,
    o la vieja si es la única completa, con casos de las dos y el rango más amplio. Una rama que resuelve otra situación decide distinto en
    los casos de esa situación, y no se junta. igual = 0.08: en 6 vidas de diseño, las parejas que sabían lo mismo dieron 0.04 a 0.11, y las
    que no, 0.19 o más; en otras 120, entre 0.09 y 0.15 se perdían ramas buenas del Pong alto, y por debajo casi no. No se junta solo al entrar en reposo porque una situación que nunca se domina, el Pong alto, no llega al reposo;
  * al terminar una búsqueda, borra la rama a medias que sobra en lo suyo: dos búsquedas seguidas en que se la probó, lo que se veía se le
    parecía tanto o más que a la elegida, y no se la eligió. Elegir es sostenerse, o ser la rama desde la que se aprende. Caer en la
    situación de otra no cuenta en contra.
Las completas no se borran nunca por no usarse: solo si otra decide igual, o por el tope de siempre. Lo que se cobra: las propagaciones de los casos,
como spikes, y guardarlos, como sinapsis. `medidas` lleva la distancia de cada par mirado; con papelera, lo borrado queda para examinarlo.

Mejorar sin arruinar (candidata; practica=True): practica.py. En reposo, si todavía falla, practica en una copia de la rama abierta.

Límite. A lo sumo `maximo` ramas, 8. Recordar no puede costar más que saber: descartar una rama lleva unas 5 oportunidades si falla
0.4 veces por oportunidad, así que revisar 8 lleva 40, menos que las 65 que pide darse por satisfecha. Llena, se borra primero la
que quedó a medio aprender y hace más que no se usa; si no hay, la completa que hace más que no se usa. Lo borrado se pierde.

Energía. Se cobra como sinapsis cambiadas: guardar o abrir una rama, todas las suyas; las dos medias de lo que se ve, cada línea activa; y
el sostén, cada sinapsis guardada una vez cada `sosten` pasos, que hace que cada rama de más cueste mientras exista.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .practica import Practica


class Rama:
    __slots__ = ("alcanza", "casos", "cuenta", "iguales", "k", "lenta", "mapa", "mapas", "marcas", "mejoraba", "n", "nivel", "pesos", "rango", "saltos", "serena", "tasa", "usada", "usos", "visto", "vueltas")

    def __init__(self, pesos: list[np.ndarray], visto: np.ndarray, alcanza: bool, usada: int):
        self.pesos, self.visto, self.alcanza, self.usada = pesos, visto, bool(alcanza), int(usada)
        self.tasa: float | None = None          # lo que cobró por paso la mejor vuelta de práctica
        self.serena = False                     # pasó el examen
        self.nivel = 0.0                        # los fallos por oportunidad que tenía cuando se guardó (suficiencia.py)
        self.mejoraba = True                    # la última vuelta todavía mejoraba
        self.usos = [int(usada)]                # el último paso de cada vez que sirvió
        self.n, self.k, self.vueltas = 0.0, 0, 0        # en reposo: oportunidades, fallos y prácticas sin mejorar (practica.py)
        self.casos: list[np.ndarray] = []       # percepciones de su situación, en uint8 (mantiene)
        self.cuenta = [0.0, 0.0, 0.0, 0.0]                # con ella abierta: cuánto le pasa lo malo, y lo peor que le fue (pulso_por="rama")
        self.saltos = 0                         # búsquedas seguidas en que se la probó y no se la eligió
        self.iguales: list[Rama] = []           # las que se ven igual aunque el rango no lo diga: lo mostraron los fallos (reconoce="ver")
        self.marcas: dict[Rama, tuple[float, int]] = {}     # contrasta: por cada otra (no por su id, que se reusa si se borró), lo más que se le pareció esto, y en cuántos tramos
        self.mapas: list = []                   # los mapas con que anduvo, el último al final (mapas)
        self.mapa, self.lenta = None, None      # qué acto hacía para cada intención, y las coordenadas de siempre (actos.py)
        self.rango: float | None = None         # el menor parecido con su media que tuvo en su situación; None si no se sabe


def parecido(a: np.ndarray, b: np.ndarray) -> float:
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / n if n > 0 else 0.0


class Lado:
    """Contraste entre la rama abierta y otra guardada: cuánto más se parece lo que ve a la otra, acumulado desde cero."""
    __slots__ = ("espera", "marca", "n", "otra", "s", "tramo")

    def __init__(self, otra: Rama, marca: float = 0.0, n: int = 0):
        self.otra, self.marca, self.n = otra, marca, n
        self.s = self.tramo = 0.0               # lo acumulado, y el mayor de estos tau_corto pasos
        self.espera: deque = deque()            # los tramos que todavía no cuentan


class Ramas:
    def __init__(self, vivos: list[np.ndarray], n_lineas: int, maximo: int = 8, sosten: float = 1000.0,
                 tau_corto: float = 100.0, tau_largo: float = 1000.0, minimo: int = 19, azar: int | None = None, reconoce: str | None = None,
                 practica: bool = False, mantiene: bool = False, igual: float = 0.08, n_casos: int = 32, papelera: bool = False,
                 desmiente: bool = False, directa: bool = False, orden: str = "vista", semilla: int = 0,
                 contrasta: bool = False, vuelve: bool = False,
                 mejora: bool = False, turnos: bool | str = False, separa: bool = False, nunca_visto: bool = False,
                 actos: bool = False, tantea: bool = False, repetido: bool = False, cuerpo: bool = False, origen: bool = False, mapas: bool = False, termina: bool = False, vieron: bool = False, despierta: bool = False, sin_dudas: bool = False, mide: bool = False, calla: bool = False, mira: bool = False, limpia: bool = False, curiosa: bool = False, insiste: bool = False):
        # insiste: una copia nueva no le sirve a la que no puede aprender, la que se examina. Si ninguna guardada le pareció de esto, las vuelve a probar: primero
        # las que no probó, después la que más aguantó, y al final la que acaba de fallar. Sin esto se quedaba en una copia que no sabe nada
        self.insiste, self.congelada = bool(insiste), False
        # curiosa: lo que empieza a aprender sin que se vea como ninguna guardada es todo desconocido otra vez. La curiosidad era una sola para toda la vida y
        # solo bajaba: al segundo juego llegaba gastada
        self.curiosa, self.estreno = bool(curiosa), False
        if nunca_visto and reconoce != "ver":
            raise ValueError("nunca_visto: solo con reconoce ver")
        self.nunca_visto = bool(nunca_visto)
        self.ojo = n_lineas                     # las que no son la copia del acto; la pone la red
        self.lineas = np.zeros(n_lineas, bool)  # las que vio en esta rama
        self.nuevas = np.zeros(n_lineas, bool)  # y las que ve desde que no ve ninguna de esas
        self.extrana, self.pide = 0, 0          # pasos seguidos sin ver ninguna de esas, y cuántos hacen falta; 0: todavía no lo sabe
        if turnos not in (False, True, "nuevo"):
            raise ValueError("turnos: True, o nuevo")
        self.en_lo_nuevo = turnos == "nuevo"
        self.turnos, self.con_turnos = None, bool(turnos)         # la pone la red, que sabe dónde está el marco en el actor (turnos.py)
        if (tantea or repetido or cuerpo or origen or mapas or termina) and not actos:
            raise ValueError("tantea, repetido y cuerpo: solo con actos")
        # mapas: cada rama recuerda con qué mapas anduvo. Al abrirla sigue el que el cuerpo trae si es uno de esos, y si no el último suyo; los demás quedan
        # de sospecha, y deciden los efectos (actos.py)
        # termina: en el paso en que cobra o pierde termina un intento, y lo que se ve cambia de lugar solo. Eso no es efecto de su acto
        self.termina = bool(termina)
        # vieron: si no conoce nada de lo que ve, prueba las guardadas que alguna vez vieron algo de eso, aunque no lleguen a su parecido de siempre. Recién
        # cambiada la pantalla, lo que venía viendo todavía mezcla lo de antes, y ninguna llegaba: empezaba de nuevo un juego que tenía guardado
        self.vieron = bool(vieron)
        # despierta: si va a aprender algo que no conoce, lo que sabía ya no alcanza. Sin esto entraba dándose por sabida, sin aprender y eligiendo siempre
        # lo mismo, hasta fallar dos veces
        self.despierta = bool(despierta)
        # sin_dudas: lo que empieza a aprender no hereda las sospechas de la rama de la que se copia. Con ellas cambiaba de mapa con poca evidencia en un juego
        # del que todavía no sabe nada, y daba vuelta lo que acababa de aprender. Notar que sus actos cambiaron, con la evidencia de siempre, sigue igual
        self.sin_dudas = bool(sin_dudas)
        # mide: lo que empieza a aprender no hereda sospechas de mapa, y cuánto se confunde por azar se mide de nuevo ahí antes de creer que sus actos
        # cambiaron. Todavía no hay un antes con qué comparar. Reemplaza a sin_dudas
        # calla: lo que empieza a aprender no cree que sus actos cambiaron hasta que lo que sabe alcance: todavía no hay un antes con qué comparar
        self.mide, self.calla = bool(mide), bool(calla)
        # mira: solo si empezó a buscar porque lo que ve es otra cosa, y no es lo normal de ninguna guardada. Si buscó porque falló en lo que conoce, lo que pudo
        # cambiar es su cuerpo, y ahí no conviene esperar para notarlo. Jugando al revés también ve otra cosa: por eso no alcanza con mirar
        self.por_ver = self.vio_otra = False
        # limpia: para creer que sus actos cambiaron mira el final más largo que el cambio explica bien. Lo primero que ve en otro mundo, donde empieza en otro
        # lugar, no lo explica ningún acto: quedaba entre lo último y no la dejaba creer en un cambio verdadero hasta veinte vistas después
        self.limpia = bool(limpia)
        self.mira = bool(mira)
        self.mapas, self.mios, self.puesta = bool(mapas), None, None
        self.origen, self.base = bool(origen), None     # la rama guarda el mapa con que aprendió, no el de después de notar un cambio (actos.py)
        self.cuerpo = bool(cuerpo)              # qué hace cada acto es del cuerpo de ahora, y no de cada rama (actos.py)
        self.repetido = bool(repetido)          # lo mismo visto otra vez dice menos (actos.py)
        self.tantea = bool(tantea)              # y si cambiaron y no hay cómo saberlo, los prueba (actos.py)
        self.con_actos, self.actos, self.marco = bool(actos), None, None       # ¿mis actos hacen lo que espero? (actos.py); los pone la red
        self.separa = bool(separa)              # al abrir otra rama, el marco vuelve a ver qué líneas son lugares de una misma cosa
        if mejora and not directa:
            raise ValueError("mejora: solo con la práctica directa")
        if vuelve and reconoce != "ver":
            raise ValueError("vuelve: solo con reconoce ver")
        self.vuelve = bool(vuelve)
        self.cuenta = [0.0, 0.0, 0.0, 0.0]                # la de la rama abierta; en una copia nueva empieza de cero
        self.estaba: Rama | None = None         # la que estaba abierta cuando se quedó sin energía que contar (sin_energia)
        if orden not in ("vista", "mano", "azar"):
            raise ValueError(f"orden {orden!r}: vista, mano o azar")
        if orden != "vista" and reconoce != "ver":
            raise ValueError("orden: solo con reconoce ver")
        self.orden, self.abierta = orden, 0     # entre las que la vista no separa, cuál se prueba primero; cuándo se abrió la abierta
        self.moneda = np.random.default_rng([int(semilla), 8117]) if orden == "azar" else None
        if maximo < 2:
            raise ValueError("ramas: al menos 2")
        # control: con azar = semilla, no prueba ni compara; sigue aprendiendo desde una rama guardada elegida al azar
        self.azar = None if azar is None else np.random.default_rng([int(azar), 8111])
        if reconoce not in (None, "previo", "ahora", "ver"):
            raise ValueError(f"reconoce {reconoce!r}: previo, ahora o ver")
        if (desmiente or contrasta) and (reconoce != "ver" or (desmiente and contrasta)):
            raise ValueError("desmiente y contrasta: solo con reconoce ver, y de a una")
        self.contrasta = bool(contrasta)
        self.lados: list[Lado] = []
        self.duena: Rama | None = None          # de quién son esos lados; None si es una copia nueva
        self.aviso: tuple | None = None         # la otra que propuso la vista, y con cuánto
        self.reconoce, self.desmiente = reconoce, bool(desmiente)
        if directa and not practica:
            raise ValueError("directa: solo con practica")
        self.practica = Practica(directa=directa, mejora=mejora) if practica else None
        self.mantiene, self.igual, self.n_casos = bool(mantiene), float(igual), int(n_casos)
        self.papelera: list | None = [] if papelera else None           # (paso, motivo, rama): solo para medir lo que se perdió
        self.casos: deque = deque(maxlen=self.n_casos)
        self.medidas: list[tuple[int, float]] = []
        self.decide = None                      # decide(rama, casos): la probabilidad de cada acto en cada caso; la pone la red
        self.abre = 0                           # pasos desde que abrió esta rama
        self.intento = 0                        # pasos desde el último fallo
        self.corta = np.zeros(n_lineas)         # la media de los últimos pasos sin empezar de nuevo: con ella se mide el rango
        self.suya = False                       # vio lo normal de la rama abierta desde que la abrió
        self.conocido: list[Rama] = []          # las que tenían por normal lo que venía viendo, hasta el último fallo
        self.fuera = 0                          # fallos seguidos fuera de lo conocido
        self.aqui = np.zeros(n_lineas)          # notar al ver: lo que ve desde que salió de lo suyo,
        self.salida = 0                         # hace cuántos pasos salió
        self.hondo = np.inf                     # y lo más lejos que llegó
        self.vino: Rama | None = None           # la que se dejó por no alcanzar
        self.dudosa = False                     # al dejarla, lo que veía podía ser todavía lo suyo
        self.partida: Rama | None = None        # la que se dejó por lo que se veía
        self.heredadas: list[Rama] = []         # las que se ven igual que la nueva, todavía sin guardar
        self.vanas = 0                          # búsquedas seguidas que volvieron a donde estaba: cada una dobla lo que pide la vista
        if self.reconoce and azar is not None:
            raise ValueError("ramas: reconocer y elegir al azar no se combinan")
        self.nivel = 0.0                        # el de la abierta
        self.serena = False
        self.foto: tuple | None = None          # cómo era al terminar su mejor bloque: sus pesos y lo que veía
        self.vivos = vivos                      # las sinapsis de la rama abierta: los arreglos que usa la red
        self.n = int(sum(w.size for w in vivos))
        self.maximo, self.sosten, self.minimo = int(maximo), float(sosten), int(minimo)
        self.a_c, self.a_l = 1.0 / float(tau_corto), 1.0 / float(tau_largo)
        self.cerca = np.zeros(n_lineas)         # lo que ve ahora, en los últimos pasos
        self.ahora = np.zeros(n_lineas)         # y en este
        self.propio = np.zeros(n_lineas)        # lo que venía viendo con la rama abierta
        self.R: list[Rama] = []
        self.actual: Rama | None = None         # la rama abierta; None si es nueva y todavía no se guardó
        self.prueba = False                     # la abierta está a prueba
        self.cola: list[Rama] = []
        self.aguante: list[tuple[float, Rama]] = []
        self.van = 0.0                          # oportunidades que lleva aguantando la que está a prueba
        self.muestras: deque = deque()          # parecido con lo propio, cada tau_corto pasos, todavía sin contar
        self.piso, self.contadas = np.inf, 0    # el menor parecido de las muestras que ya cuentan, y cuántas son
        self.lejos = 0                          # fallos seguidos más lejos que ese piso
        self._cada = int(tau_corto)
        self._espera = int(np.ceil(tau_largo / tau_corto))
        self._k = 0
        self.dejada: Rama | None = None         # la que dejó a medias porque cambió lo que ve
        self.t = 0
        self._deuda = 0.0
        self.historia: list[tuple[int, str, int]] = []       # (paso, qué, cuántas ramas o cuál)

    # ------------------------------------------------------------------ lo que ve
    def ver(self, x: np.ndarray) -> int:
        a_c, a_l = self.a_c, self.a_l
        if self.reconoce:
            x = x / max(float(np.linalg.norm(x)), 1e-9)
            self.abre += 1
            self.intento += 1
            if self.reconoce != "ver":
                a_c = max(a_c, 1.0 / self.intento)                      # lo de ahora empieza de nuevo en cada intento
            if self.actual is None or not self.actual.alcanza:
                a_l = max(a_l, 1.0 / (self.abre + self._cada))          # recién abierta, la media se forma con lo que hay
            self.corta += self.a_c * (x - self.corta)
        self.ahora = x.astype(np.float64) if self.nunca_visto else self.ahora
        if self.nunca_visto:
            self._reparar(x)
        self.cerca += a_c * (x - self.cerca)
        if self.contrasta:
            self._contrastar(x)
        if self.reconoce == "ver":
            self._mirar(x)
        if not self.salida:
            self.propio += a_l * (x - self.propio)
        self._k += 1
        if self._k % self._cada == 0 and not self.salida and (self.reconoce != "ahora" or self.intento >= self._cada):
            self.muestras.append(parecido(self.corta if self.reconoce == "previo" else self.cerca, self.propio))
            if len(self.muestras) > self._espera:
                self.piso, self.contadas = min(self.piso, self.muestras.popleft()), self.contadas + 1
        return (2 + len(self.lados)) * int(np.count_nonzero(x))

    def suele(self, intervalo: float) -> None:
        """Cuánto suele pasar entre dos consecuencias: lo sabe la red."""
        if self.extrana == 0:
            self.pide = int(np.ceil(2.0 * intervalo))

    def _reparar(self, x: np.ndarray) -> None:
        """¿Hace cuánto que no ve ninguna línea conocida? Si vuelve a ver una, lo que vio en el medio también es de acá."""
        z = x[:self.ojo] > 0
        if not z.any():
            return
        if self.lineas[:self.ojo].any() and not (z & self.lineas[:self.ojo]).any():
            self.extrana += 1
            self.nuevas[:self.ojo] |= z
            return
        self.extrana = 0
        self.lineas[:self.ojo] |= z | self.nuevas[:self.ojo]
        self.nuevas[:] = False

    def _ajena(self) -> bool:
        return self.nunca_visto and 0 < self.pide <= self.extrana

    def _conoce(self, r: Rama) -> bool:
        """¿Esa guardada vio alguna vez algo de lo que se ve ahora? Si no, a prueba no puede servir. Solo se pregunta si esto es de otra situación."""
        return not self._ajena() or bool(((self.ahora[:self.ojo] > 0) & (r.visto[:self.ojo] > 0)).any())

    def _contrastar(self, x: np.ndarray) -> None:
        """Con cada otra guardada: suma lo que se parece esto a la otra menos lo que se parece a lo propio, y nunca baja de cero."""
        x = x.astype(np.float64)
        mio, a = parecido(x, self.propio), self.actual
        self.lados = [z for z in self.lados if z.otra is not a and any(z.otra is r for r in self.R)]
        for r in self.R:
            if r is not a and not any(z.otra is r for z in self.lados):
                self.lados.append(Lado(r, *(a.marcas.get(r, (0.0, 0)) if a is not None else (0.0, 0))))
        cierra = (self._k + 1) % self._cada == 0
        for z in self.lados:
            z.s = max(z.s + parecido(x, z.otra.visto) - mio, 0.0)
            z.tramo = max(z.tramo, z.s)
            if cierra:
                z.espera.append(z.tramo)
                z.tramo = z.s
                if len(z.espera) > self._espera:
                    z.marca, z.n = max(z.marca, z.espera.popleft()), z.n + 1

    def _avisa(self) -> tuple | None:
        """La otra a la que lo que se ve se parece el doble de lo que nunca se pareció estando en lo suyo. Una sola percepción no alcanza."""
        m = None
        for z in self.lados:
            if z.n >= self._espera and z.s > max(2.0 * z.marca, 1.0) and z.otra.rango is not None and (m is None or z.s > m[1]):
                m = (z.otra, z.s)
        return m

    def _guardar_marcas(self) -> None:
        """Lo que midió la abierta contra las otras, a su memoria."""
        if self.duena is not None:
            for z in self.lados:
                self.duena.marcas[z.otra] = (z.marca, z.n)

    def _mirar(self, x: np.ndarray) -> None:
        """¿Sigue viendo lo normal de la rama abierta, o de las que se guardaron viendo lo mismo?"""
        if not self.conocido or (not self.salida and self._k % self._cada == 0):
            self.conocido = [r for r in self.R if r is self.actual or self._normal(self.propio, r)]
        madura = self.contadas >= self.minimo
        if (madura and parecido(self.cerca, self.propio) >= self.piso) or any(self._normal(self.cerca, r) for r in self.conocido):
            if self.salida:                                             # volvió: lo del medio también era lo suyo
                self.piso, self.salida = min(self.piso, self.hondo), 0
            self.suya = True
        elif self.suya:
            if not self.salida:
                self.hondo = np.inf
            self.salida += 1
            self.hondo = min(self.hondo, parecido(self.cerca, self.propio))
            self.aqui += max(self.a_c, 1.0 / self.salida) * (x - self.aqui)

    def _se_ven_igual(self, a: Rama, b: Rama) -> bool:
        """Lo que vio una es normal para la otra, o ya lo mostraron los fallos: la vista no las distingue."""
        return any(q is b for q in a.iguales) or any(q is a for q in b.iguales) or self._normal(a.visto, b) or self._normal(b.visto, a)

    def _igual(self, r: Rama) -> bool:
        """¿Es de las conocidas, o se ve igual que una?"""
        return any(q is r for q in self.heredadas) or any(q is r or self._se_ven_igual(q, r) for q in self.conocido)

    def _desmentida(self, r: Rama) -> None:
        """Lo que se veía propuso otras, fallaron, y se volvió a la que se había dejado: la vista no las distingue."""
        if self.contrasta:
            if self.partida is r and self.aviso is not None:
                q, s = self.aviso
                if q in r.marcas:
                    r.marcas[q] = (max(r.marcas[q][0], s), r.marcas[q][1])
            self.partida = self.aviso = None
            return
        if self.partida is r:
            r.iguales += [q for _, q in self.aguante if q is not r and not any(q is z for z in r.iguales)]
        self.partida = None

    def _otra_situacion(self) -> bool:
        """Otra guardada para la que esto es lo normal, y que no se ve igual que la abierta."""
        pide = 1 << min(self.vanas, 20)
        if self.salida > self._cada * (pide - 1):
            v = self.aqui
        elif not self.salida and not self.suya and not self.prueba and (not self.desmiente or self.abre >= self._cada * pide):      # antes, lo que ve es en parte de lo que hacía la anterior
            v = self.cerca
        else:
            return False
        return any(self._normal(v, r) and not self._igual(r) for r in self.R)

    def caso(self, x: np.ndarray) -> int:
        """Una percepción entera de la situación de la rama abierta, cada tau_corto pasos. Devuelve las sinapsis que cuesta."""
        if self.prueba or self._k % self._cada:
            return 0
        self.casos.append(np.clip(np.rint(np.asarray(x) * 255.0), 0, 255).astype(np.uint8))
        return int(np.count_nonzero(x))

    def _borrar(self, r: Rama, que: str) -> None:
        self.R = [q for q in self.R if q is not r]
        if self.papelera is not None:
            self.papelera.append((self.t, que, r))
        self.historia.append((self.t, que, len(self.R)))

    def _juntar(self) -> None:
        """La recién guardada, que es la abierta, contra todas las demás."""
        r = self.actual
        for q in [q for q in self.R if q is not r and q.casos and r.casos]:
            d = max(float(0.5 * np.abs(self.decide(r, c) - self.decide(q, c)).sum(1).mean()) for c in (r.casos, q.casos))
            self.medidas.append((self.t, round(d, 4)))
            if d > self.igual:
                continue
            queda, sale = (q, r) if q.alcanza and not r.alcanza else (r, q)
            m = self.n_casos // 2
            queda.casos = [*sale.casos[-m:], *queda.casos[-m:]]
            queda.rango = None if r.rango is None or q.rango is None else min(r.rango, q.rango)
            queda.usada = self.t
            self._borrar(sale, "junta")
            self.actual = queda
            if queda is q:
                return

    def _elegida(self, r: Rama, probadas: list) -> None:
        """Terminó una búsqueda: las probadas que se parecían tanto o más a lo que se ve, y no se eligieron, sobraron en lo suyo."""
        s = parecido(self.cerca, r.visto)
        for q in probadas:
            if q is not r and parecido(self.cerca, q.visto) >= s:
                q.saltos += 1
        r.saltos = 0
        if self.mantiene:
            for q in [q for q in self.R if q is not r and not q.alcanza and q.saltos >= 2]:
                self._borrar(q, "olvida")

    def anota(self, que: str) -> None:
        self.historia.append((self.t, que, next((i for i, q in enumerate(self.R) if q is self.actual), -1)))

    @property
    def suelta(self) -> bool:
        """¿Se puede soltar el hábito? Solo en la copia nueva o en una que quedó a medias: nunca en una que ya alcanzaba."""
        return self.actual is None or not self.actual.alcanza

    @property
    def practicando(self) -> bool:
        return self.practica is not None and self.practica.practicando

    # ------------------------------------------------------------------ guardar y abrir
    def guardar(self, alcanza: bool) -> int:
        """Lo que sabe la rama abierta, a la memoria."""
        if self.turnos is not None:
            self.turnos.olvidar()
        r = self.actual
        if r is None:
            if len(self.R) >= self.maximo:
                viejo = min(self.R, key=lambda q: (q.alcanza, q.usada))
                self.R = [q for q in self.R if q is not viejo]
                self.historia.append((self.t, "borra", len(self.R)))
            r = self.actual = Rama([w.copy() for w in self.vivos], self.propio.copy(), alcanza, self.t)
            r.iguales, self.heredadas = self.heredadas, []
            self.R.append(r)
            self.duena = r
        else:
            for a, w in zip(r.pesos, self.vivos):
                a[...] = w
            r.visto, r.alcanza, r.usada = self.propio.copy(), bool(alcanza), self.t
            r.n, r.k, r.vueltas = 0.0, 0, 0
            r.tasa, r.mejoraba = None, True
            self._usar(r)
        if self.reconoce and self.contadas >= self.minimo:
            r.rango = float(self.piso)
        if self.mantiene:
            r.casos = list(self.casos)
        r.cuenta, r.nivel, r.serena = self.cuenta, self.nivel, self.serena
        if self.actos is not None:
            r.mapa, r.lenta = list(self.actos.mapa), self.marco.lenta.copy()
            if self.mapas:
                r.mapas, self.puesta = self._suyos(), r
            if self.origen:
                r.mapa = list(self.base or range(len(self.actos.mapa)))
            if self.actos.firme() is not None:              # lo que está a prueba no se guarda
                mapa, W = self.actos.firme()
                r.pesos[-5][...] = W
                if not self.origen:
                    r.mapa = list(mapa)
        self.historia.append((self.t, "guarda" if alcanza else "guarda a medias", len(self.R)))
        if self.mantiene:
            self._juntar()
        return self.n

    def _abrir(self, r: Rama) -> int:
        if self.contrasta:
            self._guardar_marcas()
            self.duena = r
        for w, a in zip(self.vivos, r.pesos):
            w[...] = a
        self.abierta = self.t
        self.cuenta = r.cuenta
        if self.turnos is not None:
            self.turnos.abrir()
        if self.actos is not None:
            if self.mapas:
                if self.puesta is not None:                 # la que se deja se lleva con cuáles anduvo
                    self.puesta.mapas = self._suyos()
                self.puesta, self.mios = r, [list(m) for m in r.mapas]
                self.actos.elige(self.mios)
            elif self.cuerpo:
                self.actos.sigue()
            elif self.origen:
                self.base = list(r.mapa)
                self.actos.duda(r.mapa)
            else:
                self.actos.abrir(r.mapa)
            self.marco.lenta[...] = r.lenta
        self._desde(r.visto)
        return self.n

    def _suyos(self) -> list:
        """Los mapas con que anduvo la abierta, con el de ahora al final. Uno a prueba todavía no cuenta."""
        firme = list(self.actos.mapa if self.actos.firme() is None else self.actos.firme()[0])
        return [m for m in self.mios or [] if m != firme] + [firme]

    def anduvo(self, mapa) -> None:
        """Notó un cambio: hasta acá anduvo con este. Si no se anota ahora, al guardarla solo se vería el de después."""
        if self.mapas:
            self.mios = [m for m in self.mios or [] if m != list(mapa)] + [list(mapa)]

    def _es_nueva(self) -> None:
        """Lo que sigue se aprende en una copia: anduvo solo con el mapa con que empieza."""
        if self.mapas and self.actual is None:
            self.puesta, self.mios = None, [list(self.actos.mapa)]
            if self.sin_dudas:
                self.actos.otros = []
            # lo notó por lo que ve, y eso no es lo normal de ninguna guardada
            nuevo = not self.mira or (self.vio_otra and not any(self._normal(self.cerca, r) for r in self.R))
            self.actos.estrena(self.mide and nuevo, self.calla and nuevo)

    def _usar(self, r: Rama) -> None:
        """Sirvió: una vez por cada tramo que estuvo abierta, con el último paso del tramo."""
        if r.usos and r.usos[-1] >= self.abierta:
            r.usos[-1] = self.t
        else:
            r.usos.append(self.t)

    def a_mano(self, r: Rama) -> float:
        """Cuán a mano está: cada uso pesa la inversa del tiempo que pasó."""
        return sum(1.0 / (self.t - u + 1) for u in r.usos)

    def _entre_iguales(self, c: list[Rama]) -> list[Rama]:
        """Las que la vista no separa, en el orden en que se prueban. No borra ni cambia nada."""
        if self.orden == "mano":
            c = sorted(c, key=lambda r: -self.a_mano(r))
        elif self.orden == "azar" and c:
            c = [c.pop(int(self.moneda.integers(len(c)))), *c]
        return c

    def _desde(self, visto: np.ndarray) -> None:
        self.casos.clear()
        self.lados = []
        self.propio = visto.copy()
        self.muestras.clear()
        self.abre = self.fuera = 0
        self.suya = False
        self.conocido = []
        self.piso, self.contadas, self.lejos = np.inf, 0, 0
        self.salida = 0
        self.lineas = visto > 0

    def conocida(self) -> bool:
        """Lo que ve es lo normal de otra guardada: de eso se ocupan las ramas, y los turnos no empiezan (turnos="nuevo")."""
        return self.en_lo_nuevo and any(r is not self.actual and self._normal(self.cerca, r) for r in self.R)

    def _normal(self, v: np.ndarray, r: Rama) -> bool:
        return r.rango is not None and self._conoce(r) and parecido(v, r.visto) >= r.rango

    def _salio(self) -> bool:
        """Falló mientras aprende: ¿lo que ve se fue de lo conocido, y de lo que venía viendo?"""
        if self.reconoce == "ahora":
            con = [r for r in self.R if self._normal(self.propio, r)]
            s = parecido(self.cerca, self.propio)
            return bool(con) and all(max(s, parecido(self.cerca, r.visto)) < r.rango for r in con)
        con = self.conocido
        mio = max([parecido(self.corta, self.propio), *(parecido(self.corta, r.visto) for r in con)])
        salio = bool(con) and all(mio < r.rango for r in con) and any(parecido(self.corta, r.visto) > mio for r in self.R)
        if not salio:
            self.conocido = [r for r in self.R if self._normal(self.propio, r)]
        return salio

    # ------------------------------------------------------------------ recordar
    def _recordar(self, suf) -> int:
        self.vio_otra, self.por_ver = self.por_ver, False
        c = self.R
        if self.reconoce == "ver":              # si salió de lo suyo, las que se guardaron viendo otra cosa
            c = [r for r in self.R if not self._igual(r)] if self.salida else [r for r in self.R if self._conoce(r)] if self.vieron and self._ajena() else []
            a = self.actual
            self.vino = a if a is not None and suf.fallo and not self.prueba and a.alcanza else None
            self.dudosa = self.salida < self._cada
            self.heredadas = []
        self.cola = sorted(c, key=lambda r: -parecido(self.cerca, r.visto))
        self.aguante = []
        self.historia.append((self.t, "recuerda", len(self.cola)))
        if self.azar is not None:
            r, self.cola = self.R[int(self.azar.integers(len(self.R)))], []
            self.aguante = [(0.0, r)]
        return self._siguiente(suf)

    def _siguiente(self, suf) -> int:
        """Abre la candidata que sigue, a prueba y en reposo; sin candidatas, a aprender."""
        self.van = 0.0
        if self.reconoce == "ver":              # las que se guardaron viendo esto; si ninguna, las que dejó _recordar
            ya = [self.vino, *(q for _, q in self.aguante)]
            c = [r for r in self.R if not any(r is q for q in ya)]
            c = sorted((r for r in c if self._normal(self.cerca, r)), key=lambda r: -parecido(self.cerca, r.visto))
            self.cola = self._entre_iguales(c) or [r for r in self.cola if not any(r is q for q in ya) and self._conoce(r)]
            if not self.cola and self.insiste and self.congelada:
                van = {id(r): v for v, r in self.aguante}
                ultima = self.aguante[-1][1] if self.aguante else self.vino or self.actual
                self.cola = sorted(self.R, key=lambda r: -parecido(self.cerca, r.visto))
                self.cola.sort(key=lambda r: (r is ultima, -van.get(id(r), np.inf)))
                self.aguante, self.vino = [], None
            if not self.cola:
                n = self._a_aprender()
                if self.despierta and suf.cerrada:
                    suf.cerrada, suf.A, suf.M = False, 0.0, 0.0
                    suf.cambios.append((suf.t, False))
                return n
        elif self.reconoce:
            suelo = min((parecido(self.cerca, r.visto) for r in self.R if self._normal(self.cerca, r)), default=-1.0)
            ya = [q for _, q in self.aguante]
            self.cola = sorted((r for r in self.R if not any(r is q for q in ya)
                                and (r.rango is None or parecido(self.cerca, r.visto) >= suelo)),
                               key=lambda r: -parecido(self.cerca, r.visto))
        if self.cola:
            r = self.actual = self.cola.pop(0)
            self.prueba = True
            suf.cerrada, suf.A, suf.M = True, 0.0, 0.0
            suf.cortar()
            suf.nivel, suf.lleva, suf.serena = max(suf.piso_nivel, r.nivel), 0, r.serena
            suf.cambios.append((suf.t, True))
            self.historia.append((self.t, "prueba", next(i for i, q in enumerate(self.R) if q is r)))
            return self._abrir(r)
        mejor = max(self.aguante, key=lambda q: parecido(self.cerca, q[1].visto) if self.reconoce else q[0])[1]
        n = self._abrir(mejor)
        sigue = not mejor.alcanza and mejor is not self.dejada and (
            mejor is self.aguante[0][1] or (self.reconoce and self._normal(self.cerca, mejor)))
        self.actual, self.dejada = mejor if sigue else None, None
        self._es_nueva()
        if not sigue:
            self.cuenta = [0.0, 0.0, 0.0, 0.0]
        self.prueba = False
        self._elegida(mejor, [q for _, q in self.aguante])
        self._desde(self.cerca)
        self.historia.append((self.t, "aprende", next(i for i, q in enumerate(self.R) if q is mejor)))
        return n

    def _a_aprender(self) -> int:
        """Notar al ver: ninguna de las que vieron esto alcanza. Si venía aprendiendo sigue desde ahí, salvo
        que lo que ve no sea lo suyo y haya probado otras; si no, desde la que más aguantó."""
        d = self.dejada
        de = [q for _, q in self.aguante if self._normal(self.cerca, q)]              # las probadas para las que esto es lo normal
        # la que venía aprendiendo es de esto si lo que ve es lo suyo, o si se ve igual que una de esas
        # con contraste: la que estaba a prueba dice si lo que se vio desde que se abrió se parece más a la que se dejó
        mas = self.contrasta and any(z.otra is d and z.s > 0.0 for z in self.lados)
        ajena = any(not q.alcanza for q in de)
        es_suya = d is not None and (mas or self._normal(self.cerca, d) or (self.desmiente and any(self._se_ven_igual(d, q) for q in de)))
        if d is not None and (es_suya or (self.vuelve and not ajena) or not self.aguante):
            mejor = d
        else:
            mejor = max(self.aguante, key=lambda q: q[0])[1] if self.aguante else self.actual
        vuelve = mejor is d and (self.contrasta or (self.desmiente and self._normal(self.cerca, d)))       # y lo que se ve es lo suyo: la vista se había equivocado
        self.vanas = self.vanas + 1 if vuelve and not self.contrasta else 0
        n = self._abrir(mejor)
        sigue = not mejor.alcanza and ((es_suya and mejor is d) or self._normal(self.cerca, mejor))
        self.actual, self.dejada = mejor if sigue else None, None
        self.estreno = not sigue and not any(self._normal(self.cerca, r) for r in self.R)
        self._es_nueva()
        if not sigue:
            self.cuenta = [0.0, 0.0, 0.0, 0.0]
        if not sigue:
            self.lados, self.duena = [], None
        self.prueba = False
        self._elegida(mejor, [q for _, q in self.aguante])
        # recién salida de lo suyo puede ser la caída misma: la copia empieza en la situación de la que viene
        misma = self._normal(self.cerca, mejor) or (self.vino is mejor and self.dudosa)
        if vuelve:
            self._desmentida(mejor)
        self.partida = None
        if not sigue and misma and self.desmiente:
            self.heredadas = [*mejor.iguales, mejor]
        elif not sigue and not misma:
            self._desde(self.cerca)
        self.historia.append((self.t, "aprende", next((i for i, q in enumerate(self.R) if q is mejor), -1)))
        return n

    def _cambio(self, suf, antes: bool) -> int:
        """Lo que se ve es de otra: cambió el desafío, y no hizo falta fallar."""
        self.por_ver = True
        n = 0
        aviso = self._avisa() if self.contrasta else None
        if aviso is not None:
            self.cerca, self.corta = aviso[0].visto.copy(), aviso[0].visto.copy()
        elif self._ajena():
            self.cerca, self.corta = self.ahora.copy(), self.ahora.copy()
        elif self.salida:
            self.cerca, self.corta = self.aqui.copy(), self.aqui.copy()
        if self.practica is not None and self.practica.fase is not None:
            self.practica.cancelar(self)
        # una rama que se abrió hace menos de lo que tarda en saber qué ve no se guarda
        if not self.prueba and (self.actual is not None or antes or self.abre >= self._cada):
            entero = not antes and suf.propio and suf.quieto and self.foto is not None
            if entero:
                n += self._mejor_momento(suf)
            elif not antes or self.actual is None:
                n += self.guardar(antes)
            self.actual.usada = self.t
            self._usar(self.actual)
            if not antes and not entero:
                self.dejada = self.actual
        self.anota("ve otra")
        if not self.prueba:
            self.partida, self.aviso = self.actual, aviso
        return n + self._recordar(suf)

    def sin_energia(self, suf) -> tuple[int, bool]:
        """Un paso sin energía que contar (suficiencia.py, evidencia): nada puede decir si lo que sabe alcanza. Si lo que ve es de otra guardada, sigue
        en esa. Si no, y pasó un rato, deja el reposo o la práctica y aprende en una copia. Lo guardado queda intacto."""
        aviso = self._avisa() if self.contrasta else None
        rato = suf.a_oscuras() and suf.hace > self._cada        # antes, lo que tarda en saber qué ve: puede ser de otra guardada
        if aviso is None and not (rato and suf.cerrada):
            return 0, False
        n = self._dejar(suf)
        if aviso is not None:
            r = self.actual = aviso[0]
            self.cerca, self.corta = r.visto.copy(), r.visto.copy()
            n += self._abrir(r)
            suf.hace = 0
            suf.poner(r.alcanza)                # una a medias sigue aprendiendo; una completa, hasta que pase un rato
            self.anota("ve otra a oscuras")
        else:
            self.anota("a oscuras")
            self.actual, self.lados, self.duena, self.cuenta = None, [], None, [0.0, 0.0, 0.0, 0.0]
            self._desde(self.cerca)
            suf.poner(False)
        self.prueba, self.cola, self.aguante, self.dejada, self.partida, self.aviso = False, [], [], None, None, None
        return n, True

    def _dejar(self, suf) -> int:
        """Guarda la abierta antes de cambiarla. Sin energía, la primera que se deja es a la que se vuelve."""
        if self.practica is not None:
            self.practica.cancelar(self)
        n = 0
        if not suf.cerrada or self.actual is None:              # aprendía: lo que lleva queda a medias
            n = self.guardar(suf.cerrada)
        if self.contrasta:
            self._guardar_marcas()
        self.actual.usada = self.t
        self._usar(self.actual)
        if self.estaba is None:
            self.estaba = self.actual
        return n

    def con_energia(self, suf) -> int:
        """Volvió la energía: repone la que estaba. Lo aprendido a oscuras queda guardado, salvo que se viera lo mismo que en aquella."""
        r, self.estaba = self.estaba, None
        if self.actual is r:
            return 0
        n = 0
        if self.actual is None and self._normal(self.cerca, r):
            self.anota("se veía lo mismo")
        else:
            n = self._dejar(suf)
            self.estaba = None
        self.actual = r
        n += self._abrir(r)
        self.prueba, self.cola, self.aguante, self.dejada, self.partida, self.aviso = False, [], [], None, None, None
        self.cerca, self.corta = r.visto.copy(), r.visto.copy()
        suf.poner(r.alcanza)
        suf.hace = 0
        self.anota("volvió la energía")
        return n

    def sostener(self) -> int:
        """Pasa un paso y se paga el sostén de lo guardado; dormida, es lo único que ocurre."""
        self.t += 1
        self._deuda += self.n * len(self.R) / self.sosten
        n = int(self._deuda)
        self._deuda -= n
        return n

    def paso(self, suf, antes: bool, sabe: bool) -> tuple[int, bool]:
        """El paso, con la cuenta del nivel propio de cada rama."""
        self.nivel = suf.nivel if sabe or antes else 0.0          # a medias no tiene nivel propio: a prueba, se le pide lo de siempre
        self.serena = (sabe or antes) and suf.serena
        n, m, otra, self.estreno = 0, 0, False, False
        if not antes and not sabe and suf.es_mejor:
            self.foto, n = ([w.copy() for w in self.vivos], self.propio.copy()), self.n
        if not antes and not sabe and suf.cayo and self.foto is not None:
            n, otra = self.sostener() + self._cayo(suf), True
        else:
            m, otra = self._paso(suf, antes, sabe)
        if otra:
            self.foto = None
            if not suf.cerrada:
                suf.empezar()
        return n + m, otra

    def _mejor_momento(self, suf) -> int:
        """Guarda como completo lo que era al terminar su mejor bloque."""
        for w, a in zip(self.vivos, self.foto[0]):
            w[...] = a
        self.propio, self.nivel = self.foto[1].copy(), suf.mejor
        return self.guardar(True)

    def _cayo(self, suf) -> int:
        """Falla mucho más que en su mejor momento: cambió el desafío. Aquello se guarda como completo, y lo de ahora se aprende en otra rama."""
        self.intento = 0
        n = self._mejor_momento(suf)
        self.anota("cayó")
        self.partida = None
        self._usar(self.actual)
        return n + self._recordar(suf)

    def _paso(self, suf, antes: bool, sabe: bool) -> tuple[int, bool]:
        """Un paso, después de contar fallos. antes y sabe: si lo que sabe alcanzaba en el paso anterior y ahora. Devuelve las
        sinapsis cambiadas y si se abrió otra rama."""
        n = self.sostener()
        if suf.fallo:
            self.intento = 0
        if self._ajena() and suf.premio > 0 and not self.prueba and (self.actual is not None or antes or self.abre >= self._cada):
            self.historia.append((self.t, "nada conocido", -1))
            n += self._cambio(suf, antes)
            self.lineas |= self.nuevas
            self.nuevas[:] = False
            self.extrana = 0
            return n, True
        if self.reconoce == "ver" and suf.premio > 0 and (self._avisa() is not None if self.contrasta else self._otra_situacion()):
            return n + self._cambio(suf, antes), True
        if self.practica is not None:
            q = self.practica.paso(self, suf, antes, sabe)
            if q is not None:
                return n + q[0], q[1]
        if self.prueba:
            self.van += 1.0 / suf.oportunidad
            self.suya = self.suya or (bool(self.reconoce) and self._normal(self.cerca, self.actual))
        if sabe:
            if not antes and not self.prueba:
                self.vanas = 0
                n += self.guardar(True)
            elif self.prueba and self.van >= suf.h / suf.pend:       # se sostuvo lo mismo que pide darse por satisfecha
                self.prueba, self.cola, self.dejada, self.actual.usada = False, [], None, self.t
                self._usar(self.actual)
                if self.reconoce == "ver":
                    if self.actual.rango is not None:                             # se sostuvo: lo que ve es suyo
                        self.actual.rango = min(self.actual.rango, parecido(self.cerca, self.actual.visto))
                    if self.contrasta:
                        self._desmentida(self.actual)
                    if self.desmiente:
                        self.vanas = self.vanas + 1 if self.partida is self.actual else 0
                        self._desmentida(self.actual)
                self._elegida(self.actual, [q for _, q in self.aguante])
                self.historia.append((self.t, "alcanza", next(i for i, q in enumerate(self.R) if q is self.actual)))
            return n, False
        if antes:                                                     # la abierta dejó de alcanzar
            if self.prueba and self.reconoce != "ver" and self.suya and not self._normal(self.cerca, self.actual):
                return n + self._recordar(suf), True                  # no la descarta: cambió el desafío. Busca de nuevo
            if self.prueba:
                self.aguante.append((self.van, self.actual))
                return n + self._siguiente(suf), True
            if self.actual is None:
                n += self.guardar(True)
            self.actual.usada, self.partida = self.t, None
            self._usar(self.actual)
            return n + self._recordar(suf), True
        if suf.fallo and suf.premio > 0:                              # aprende, y falló: ¿sigue en lo mismo?
            lejos = self.salida > 0 or ((self.reconoce != "ver" or self.desmiente) and self.contadas >= self.minimo and parecido(self.cerca, self.propio) < self.piso)
            self.lejos = self.lejos + 1 if lejos else 0
            self.fuera = self.fuera + 1 if self.reconoce in ("previo", "ahora") and self._salio() else 0
            if self.lejos >= 2 or self.fuera >= 2:
                entero = suf.propio and suf.quieto and self.foto is not None
                n += self._mejor_momento(suf) if entero else self.guardar(False)
                self.dejada, self.partida = None if entero else self.actual, None
                return n + self._recordar(suf), True
        return n, False
