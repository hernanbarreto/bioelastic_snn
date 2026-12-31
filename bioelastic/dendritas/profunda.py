"""Que las capas de más paguen: la vuelta que aprende y el nacimiento en columna (candidata, apagada; README 2.5 y «Lo que sigue» 19).

El problema medido. Con la vuelta fija al azar, el error de la salida llega a las ocultas bajas por varias matrices al azar en fila y
pierde la dirección: en los bancos donde la retropropagación gana con tres capas, la regla del cerebro cae al agregar capas
(experiments/exp_capas.py). La regla de la neurona alcanza; lo que no sirve es el camino de vuelta.

1. La vuelta aprende (Kolen y Pollack 1994; Akrout et al. 2019). La sinapsis que baja de la unidad j a la unidad i cambia lo mismo que
   la que sube de i a j: el producto de la actividad de i y la señal de ráfagas de j, que ya están en los dos extremos. No se copia
   ningún peso. Lo que las dos aprenden es igual, así que lo que las distinguía al nacer pesa cada vez menos. Con olvido > 0 las dos
   decaen además en cada evento, como en la regla original.
2. Nace en columna. Entre ocultas del mismo ancho, cada unidad recibe al nacer una sinapsis fuerte de su par de abajo y le devuelve otra,
   más un azar chico. Es la conectividad vertical y recíproca de la columna. Una capa nueva empieza pasando lo que recibe, en lugar de
   mezclarlo al azar, y el error baja con sentido desde el primer día. Es solo el punto de partida: las dos aprenden.

3. Anticipar lo que viene (aparte y apagado: siguiente > 0; experiments/exp_capas2.py, tiempo). Cada oculta anticipa, con lo que sabe
   ahora, el estado que viene de la capa de abajo, y aprende de ese error cuando llega. Anticipar el estado de ahora se resuelve
   copiándolo y no sirvió. El que viene también se puede copiar si el mundo cambia despacio o si parte de la entrada es memoria de lo
   anterior. Por eso la capa de abajo se anticipa primero sola, con sinapsis laterales que nacen en «sigue igual», y sube solo lo que no
   pudo: la persistencia y los corrimientos no enseñan nada. Lo que cada capa anticipa no cambia a la de abajo, así que nadie gana
   volviéndose constante.

Nada de esto mira la etiqueta de una tarea ni guarda la historia. Vale igual despierta, en el sueño y en el repaso: la vuelta cambia
donde cambia la ida. Con ramas (recordar antes de aprender), la vuelta es parte de lo que guarda cada rama: sinapsis_vivas.

Contrato, para llevarla a otro núcleo (estable: 1 y 2 no cambian sin una prueba nueva). Pesos en float32; W[l] es (n_l, n_{l-1}) e
Y[l-1] es (n_{l-1}, n_l), con l de 1 a L y la salida en L.
  Al nacer, después de sortear W e Y como siempre: si l está entre 2 y L-1 y n_l = n_{l-1}, W[l] = azar W[l] + columna I, y lo mismo Y[l-1].
  En cada evento de plasticidad:
    a. todos los d_l se calculan con la Y de antes del evento;
    b. por capa, de abajo hacia arriba: traza x (frenada por modos si corresponde), dW = eta d_l x^T, y las sinapsis con |dW| < resolucion no
       cambian (dW = 0 ahí); W[l] += dW, b[l] += db;
    c. con olvido, W[l] *= (1 - olvido)^n, y si l > 1 también Y[l-1], con n las muestras del evento;
    d. si l > 1, Y[l-1] += dW^T, el mismo dW de b. Se cobran sus sinapsis distintas de 0.
  Despierta, dormida y en el repaso es igual. Prueba de identidad: tests/test_capas.py, test_la_pila_es_la_red_del_cerebro.
"""
from __future__ import annotations

import numpy as np

DEFECTO = {"columna": 1.0, "azar": 0.3, "olvido": 0.0}


class Profundidad:
    """red: cualquier red con L, sizes, W, b, Y (rate.RateNet, cerebro._RedH3c, la de los bancos externos)."""

    def __init__(self, red, columna: float = 1.0, azar: float = 0.3, olvido: float = 0.0, opuesta: bool = False, escala: float = 1.0,
                 desigual: float = 0.0, pierde: float = 0.0, semilla: int = 0):
        if not 0.0 <= olvido < 1.0:
            raise ValueError("olvido en [0, 1)")
        self.red, self.olvido = red, float(olvido)
        # controles de la vuelta (registro 6.48): nace al revés que la ida, o más grande; cada sinapsis cambia 1 + desigual u veces lo que la ida, con u
        # fija entre -1 y 1; y se pierde esa parte de los eventos
        for l in range(2, red.L + 1):
            if opuesta:
                red.Y[l - 1][...] = -red.W[l].T
            if escala != 1.0:
                red.Y[l - 1] *= red.Y[l - 1].dtype.type(escala)
        self.g, self.pierde = None, float(pierde)
        if desigual or pierde:
            rng, self.azar_vuelta = np.random.default_rng([semilla, 8231]), np.random.default_rng([semilla, 8232])
            self.g = [None, *((1.0 + desigual * (2.0 * rng.random(red.Y[l].shape) - 1.0)).astype(red.Y[l].dtype) for l in range(1, red.L))]
        if columna:
            for l in range(2, red.L):
                if red.sizes[l] == red.sizes[l - 1]:
                    for M in (red.W[l], red.Y[l - 1]):
                        M *= M.dtype.type(azar)
                        M[np.diag_indices(len(M))] += M.dtype.type(columna)

    def aprende(self, l: int, dW: np.ndarray, n: int = 1) -> int:
        """La vuelta de la capa l a la de abajo, después de que la ida cambió en dW con n muestras. Devuelve las sinapsis de la vuelta
        que cambian, que se cobran; el olvido es pasivo y no se cobra. La primera capa no tiene vuelta: solo olvida."""
        red, f = self.red, (1.0 - self.olvido) ** n
        if self.olvido:
            red.W[l] *= f
        if l < 2:
            return 0
        if self.olvido:
            red.Y[l - 1] *= f
        if self.g is not None:
            if self.pierde > 0.0 and self.azar_vuelta.random() < self.pierde:
                return 0
            red.Y[l - 1] += dW.T * self.g[l - 1]
            return int(np.count_nonzero(dW))
        red.Y[l - 1] += dW.T
        return int(np.count_nonzero(dW))


class Siguiente:
    """Las sinapsis de anticipar lo que viene: A (la de abajo, sola), P (desde la capa) y Q (el error, de vuelta a la capa; aprende con el
    mismo producto que P). Son de la corteza: no de las ramas de acción."""

    def __init__(self, red, peso: float, semilla: int, eta: float = 0.1):
        rng = np.random.default_rng([semilla, 8221])
        self.red, self.peso, self.eta = red, float(peso), float(eta)
        n, f32 = red.sizes, np.float32
        capas = range(1, red.L)
        self.A = {l: np.eye(n[l - 1], dtype=f32) for l in capas}
        self.P = {l: np.zeros((n[l - 1], n[l]), f32) for l in capas}
        self.c = {l: np.zeros(n[l - 1], f32) for l in capas}
        self.Q = {l: (rng.standard_normal((n[l], n[l - 1])) / np.sqrt(n[l])).astype(f32) for l in capas}

    def llega(self, antes, ahora, resolucion: float = 0.0):
        """antes, ahora: las actividades [e_0, ..., e_L] de dos percepciones seguidas. Aprende a anticipar y devuelve (d por capa, actividad
        del error, sinapsis cambiadas): d es lo que pide cada oculta para la percepción de antes; None en la salida."""
        red = self.red
        d, act, syn = [None] * (red.L + 1), 0.0, 0
        for l in range(1, red.L):
            x, z = antes[l - 1], antes[l]
            sola = ahora[l - 1] - self.A[l] @ x
            err = sola - self.P[l] @ z - self.c[l]
            u = self.peso * (self.Q[l] @ err)
            p = np.clip(red.pb + red.amp * red.gain * (1.0 - z) * u, 0.0, 1.0)
            d[l] = ((p - red.pb) * z / red.amp).astype(red.W[l].dtype)
            ex, ez = self.eta / (1.0 + float(x @ x)), self.eta / (1.0 + float(z @ z))
            for M, g, v in ((self.A[l], ex * sola, x), (self.P[l], ez * err, z)):
                dM = np.outer(g, v)
                m = np.abs(dM) >= resolucion
                M += (dM * m).astype(M.dtype)
                syn += int(m.sum())
            self.Q[l] += (dM * m).T.astype(self.Q[l].dtype)
            syn += int(m.sum())
            self.c[l] += (ez * err).astype(self.c[l].dtype)
            act += float(np.abs(err).sum())
        return d, act, syn

    def sinapsis(self) -> list[np.ndarray]:
        return [M for D in (self.A, self.P, self.Q, self.c) for M in D.values()]


def armar(red, profundidad: dict | None, retro: float | None = None, semilla: int = 0) -> Profundidad | None:
    """La única puerta de la pieza. retro = lambda es la forma corta de la vuelta que aprende sola, sin nacer en columna: la que ya
    usaban las versiones de la red. None en las dos es el default."""
    if profundidad is None and retro is None:
        return None
    if profundidad is not None and retro is not None:
        raise ValueError("retro es una forma corta de profundidad: una de las dos")
    if retro is not None:
        profundidad = {"columna": 0.0, "olvido": float(retro)}
    return Profundidad(red, **{**DEFECTO, **{k: v for k, v in profundidad.items() if k != "siguiente"}}, semilla=semilla)


def sinapsis_vivas(red) -> list[np.ndarray]:
    """Todo lo que cambia al aprender con esta forma, en los arreglos que usa la red: lo que tiene que guardar una rama."""
    return [*red.W[1:], *red.b[1:], *red.Y[1:]]
