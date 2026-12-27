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

Nada de esto mira la etiqueta de una tarea ni guarda la historia. Vale igual despierta, en el sueño y en el repaso: la vuelta cambia
donde cambia la ida. Con ramas (recordar antes de aprender), la vuelta es parte de lo que guarda cada rama: sinapsis_vivas.
"""
from __future__ import annotations

import numpy as np

DEFECTO = {"columna": 1.0, "azar": 0.3, "olvido": 0.0}


class Profundidad:
    def __init__(self, red, columna: float = 1.0, azar: float = 0.3, olvido: float = 0.0):
        if not 0.0 <= olvido < 1.0:
            raise ValueError("olvido en [0, 1)")
        self.red, self.olvido = red, float(olvido)
        if columna:
            for l in range(2, red.L):
                if red.sizes[l] == red.sizes[l - 1]:
                    for M in (red.W[l], red.Y[l - 1]):
                        M *= M.dtype.type(azar)
                        M[np.diag_indices(len(M))] += M.dtype.type(columna)

    def aprende(self, l: int, dW: np.ndarray) -> int:
        """La vuelta de la capa l a la de abajo, después de que la ida cambió en dW. Devuelve las sinapsis que cambian y se cobran;
        el olvido es pasivo y no se cobra."""
        if l < 2:
            return 0                    # la entrada sensorial no recibe enseñanza
        red = self.red
        if self.olvido:
            red.W[l] *= red.W[l].dtype.type(1.0 - self.olvido)
            red.Y[l - 1] *= red.Y[l - 1].dtype.type(1.0 - self.olvido)
        red.Y[l - 1] += dW.T
        return int(np.count_nonzero(dW))


def sinapsis_vivas(red) -> list[np.ndarray]:
    """Todo lo que cambia al aprender con esta forma, en los arreglos que usa la red: lo que tiene que guardar una rama."""
    return [*red.W[1:], *red.b[1:], *red.Y[1:]]
