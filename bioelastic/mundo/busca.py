"""¿Habrá una manera mejor? Cuando ya sabe y le sobra, prueba lo que nunca probó (ramas.busca; registro 2.5, regla 15).

Resolver siempre igual no dice si hay algo mejor. En un camino donde solo conocía la vuelta larga, 19 de 30 vidas nunca tomaron la corta cuando se abrió: nada las llevaba. El azar que
queda al elegir no alcanza, porque hay que apartarse varias veces seguidas, y no elige lo que ignora.

Qué ignora. La red lleva, por situación, cuántas veces hizo cada acto. La situación son las líneas del ojo encendidas a más de la mitad. Cuenta desde que nace: lo que probó aprendiendo ya no
lo ignora. Si el mundo avisa algo, una línea que antes no estaba, la situación es otra y vuelve a haber cosas sin probar.
Cuándo. Si lo que sabe alcanza, no está practicando y no tiene hambre, en una situación que vio `VEINTE` veces, elige el acto que menos hizo ahí, si lo hizo menos de `VEINTE` veces o de
una cada `VEINTE`, y nunca lo probó a propósito. Cada uno, una sola vez: lo que el azar hizo suelto no dice a dónde llevaba. Y se sigue apartando, sin deshacer lo último,
mientras ahí también le quede algo pendiente y no haya estado en ese intento. Cuando no, vuelve a lo que prefiere y en ese intento no busca más. Un solo acto distinto no alcanza: un paso hacia el corto la deja en una casilla donde lo que
prefiere es volver.
Cuánto arriesga. Primero es resolver. Un intento de estos puede fallar, así que solo empieza uno si vivió `por_fallo` intentos por cada fallo que ya le costó buscar, y por el que puede costar. Los
que no fallan no gastan ese crédito. Así, buscar no agrega más de un fallo cada `por_fallo` intentos, sin importar cuánto ignore.
Qué hace con lo que encuentra: nada. Si le salió más barato que como prefiere hacerlo, lo ensaya y lo adopta la sorpresa a favor (practica.py, ahorra).
"""
from __future__ import annotations

import numpy as np

VEINTE = 20


def situacion(ve: np.ndarray) -> tuple:
    """Las líneas del ojo encendidas a más de la mitad."""
    return tuple(np.flatnonzero(ve >= 0.5).tolist())


class Busca:
    def __init__(self, n_actos: int, contrario: list, por_fallo: int, veces: int = VEINTE):
        self.n, self.contrario, self.por_fallo, self.veces = int(n_actos), list(contrario), int(por_fallo), int(veces)
        self.hizo: dict = {}                    # por situación, cuántas veces hizo cada acto
        self.probo: set = set()                 # y qué actos ya probó ahí a propósito: cada uno, una vez
        self.intentos = self.fallos = self.pruebas = 0          # consecuencias en la vida, fallos de intentos en que buscó, y cuántos empezó
        self.anduvo: set = set()                # por dónde pasó en este intento
        self.va = self.sigue = False            # en este intento buscó, y todavía se está apartando de lo que prefiere
        self.ultimo = -1

    def elige(self, ve: np.ndarray, a: int, puede: bool) -> int:
        """El acto que hace: el que iba a hacer, o uno que casi nunca hizo acá."""
        k = situacion(ve)
        h = self.hizo.setdefault(k, [0] * self.n)
        self.sigue = self.sigue and k not in self.anduvo                                    # volver por donde vino no es nuevo
        self.anduvo.add(k)
        if self.sigue or (not self.va and puede and self.intentos >= self.por_fallo * (self.fallos + 1)):
            n, u = sum(h), self.ultimo if self.sigue else -1
            otros = [q for q in range(self.n) if u < 0 or q != self.contrario[u]]          # sin deshacer lo último
            # pendiente: lo que hizo pocas veces, o muy pocas de las que estuvo ahí, y nunca a propósito. Para empezar, en un lugar que conoce
            faltan = [q for q in otros if (h[q] < self.veces or self.veces * h[q] <= n) and (k, q) not in self.probo] if self.sigue or n >= self.veces else []
            self.sigue = bool(faltan)
            if faltan:
                a = self.ultimo = min(faltan, key=lambda q: (h[q], q != u))                 # lo que menos hizo, y a igualdad sigue
                self.probo.add((k, a))
                self.pruebas += not self.va
                self.va = True
        h[a] += 1
        return a

    def termina(self, bien: bool) -> None:
        """Cobró o falló: terminó el intento."""
        self.intentos += 1
        self.fallos += self.va and not bien
        self.va = self.sigue = False
        self.anduvo.clear()
