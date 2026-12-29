"""Qué actos se oponen, según lo que hacen, sin que lo diga el cuerpo (marco.py, marco_aprende).

Dos actos se oponen si uno deshace lo que hace el otro: con uno algo pasa de la línea v a la q, y con el otro, de la q a la v. Para cada par suma,
sobre todas las líneas, el menor de los dos pasos, y le resta lo que cada acto se deshace a sí mismo, que es lo que el mundo se mueve solo.
Un solo opuesto. En W4 mirar un lugar deshace haber mirado otro, y hay tres lugares: cada acto se opone a dos. Eso no es un eje. Por eso el par tiene que
oponerse más del doble que cualquiera de los dos con cualquier otro acto, y no se descarta a uno que casi no se probó.
Tiene que seguir valiendo con el doble de pasajes. Mientras no hay ninguna pareja no hay marco: ni aprende, ni pesa, ni cobra.

Lo que dice el cuerpo puede ser una suposición (marco_ejes y marco_aprende juntos). La red la usa desde el primer paso y cuenta igual. Si halla lo que le
habían dicho, no cambia nada. Si halla otra pareja, tira los ejes que tenían a alguno de esos dos actos, con lo aprendido en ellos, y pone la que vio. Una
pareja que sus actos no desmienten queda.
"""
from __future__ import annotations

import numpy as np

VEINTE, VECES, DOBLE = 20, 200.0, 2.0


def _suma(x: np.ndarray) -> float:
    """En orden, como el núcleo."""
    return float(np.cumsum(x.ravel())[-1])


class Parejas:
    def __init__(self, n_actos: int, n: int):
        self.pasajes, self.frente, self.veces = np.zeros((n_actos, n, n)), np.zeros((n_actos, n)), np.zeros(n_actos)
        self.t, self.dudas, self.libres = 0, {}, [True] * n_actos

    def contar(self, antes, z: np.ndarray, acto: int, juntas: np.ndarray) -> list[tuple[int, int]]:
        """Antes, lo que se veía al hacer el acto (None si no se compara); z, lo que se ve. Devuelve las parejas nuevas."""
        if antes is not None and z.any():
            self.veces[acto] += 1.0
            self.frente[acto, antes] += 1.0
            for q in np.flatnonzero(z & ~antes):
                self.pasajes[acto, antes & ~z & ~juntas[q], q] += 1.0
        self.t += 1
        return self._mirar(juntas) if self.t % VEINTE == 0 else []

    def _mirar(self, juntas: np.ndarray) -> list[tuple[int, int]]:
        k, nuevas = len(self.veces), []
        p = np.where(juntas[None], 0.0, self.pasajes)
        cuantos = [_suma(x) for x in p]
        if any(c < VEINTE and v < VECES for c, v in zip(cuantos, self.veces)):
            return nuevas
        p = p / np.maximum(self.frente, 1.0)[:, :, None]
        vuelve = lambda a, b: _suma(np.minimum(p[a], p[b].T))  # noqa: E731
        solo, d = [vuelve(a, a) for a in range(k)], np.zeros((k, k))
        for a in range(k):
            for b in range(a + 1, k):
                d[a, b] = d[b, a] = vuelve(a, b) + vuelve(b, a) - (solo[a] + solo[b])
        for a in range(k):
            for b in range(a + 1, k):
                if not self.libres[a] or not self.libres[b]:
                    continue
                otro = max([0.0, *(max(d[a, c], d[b, c]) for c in range(k) if c not in (a, b))])
                hay = min(cuantos[a], cuantos[b])
                if not (hay >= VEINTE and d[a, b] > DOBLE * otro):
                    self.dudas.pop((a, b), None)
                elif (a, b) not in self.dudas:
                    self.dudas[a, b] = hay
                elif hay >= 2.0 * self.dudas[a, b]:
                    self.libres[a] = self.libres[b] = False
                    nuevas.append((a, b))
        return nuevas
