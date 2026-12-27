"""El sueño que restituye la actividad (candidata, apagada): sueno = {..., "restituye": "todas" | "ultima" | "leidas"}.

El problema medido (README 6.36). El sueño de episodios repasa qué símbolo viene. Muchas actividades ocultas distintas dan el mismo
símbolo, así que cuida la anticipación y no la actividad que lee la acción: una rama de acción guardada lee después otra cosa.

La forma. El hipocampo guarda, con cada episodio, la actividad que tenía la corteza al vivirlo: es el índice de Teyler y DiScenna (1986),
que al reactivarse vuelve a poner en la corteza el patrón de entonces. Dormida, cada oculta repasada recibe esa actividad h* impuesta, y
su sinapsis basal cambia por lo que le falta para llegar ahí sola: d = h* - e, la misma regla de la salida. No hace falta que baje un
error desde el final: cada capa tiene su propia enseñanza. La salida aprende el símbolo, como siempre.

Qué h* se guarda. La del momento en que se vive el episodio, y se escribe de nuevo cada vez que el episodio vuelve: al aprender, y en
reposo, donde la corteza no cambia y es la que lee la rama guardada. A prueba no se escribe: ahí la corteza puede haber cambiado, y h* es
justamente el recuerdo de cómo era. Escribirla no pide otra propagación: es la de la percepción.

Qué se restituye.
  todas     todas las ocultas.
  ultima    solo la última. Las de abajo siguen como en el default.
  leidas    cada neurona según cuánto la lee la acción, en cualquiera de las ramas: g = lectura / la mayor lectura, y d = g (h* - e) +
            (1 - g) d_default. La lectura es el peso del actor sin la parte igual para todos los actos, que no elige nada. Lo que
            nadie lee queda libre para lo nuevo.

Con la sonda (sonda_actividad), olvidar incluye responder distinto: al error de anticipación se le suma la distancia media |h* - e|, con el
mismo peso g. Sin ella el sueño se dispara como hoy, y restituye solo cuando ya se perdía un símbolo.

Con más capas (la corteza profunda, profunda.py) hay que restituir lo que la acción lee: «leidas» lo dice sola, con todas las ocultas que
llegan al actor. Cada capa aprende de su propio h*, con lo que hoy le llega de abajo, así que la profundidad no debilita la señal. Si la
acción leyera solo la última, alcanzaría con «ultima»: las de abajo quedan libres, y la última se acomoda a ellas.

Memoria. Un byte por neurona restituida y episodio, dentro de la cuenta de bytes y del tope del hipocampo (tope.py).

Parecidos y diferencias. Dark Experience Replay (Buzzega et al. 2020, https://arxiv.org/pdf/2004.07211) guarda la salida de la red en cada
ejemplo y no la renueva; acá es la actividad de las ocultas, y se renueva. Káli y Dayan (2004, https://www.nature.com/articles/nn1202.pdf)
muestran que un episodio guardado se vuelve ilegible si la corteza cambia y no se repasa.
"""
from __future__ import annotations

import numpy as np

MODOS = ("todas", "ultima", "leidas")


class Restitucion:
    def __init__(self, sizes, modo: str, sonda: bool = False):
        if modo not in MODOS:
            raise ValueError(f"restituye {modo!r}: una de {MODOS}")
        L = len(sizes) - 1
        self.modo, self.sonda = modo, bool(sonda)
        self.capas = [L - 1] if modo == "ultima" else list(range(1, L))
        self.n_act = int(sum(sizes[l] for l in self.capas))
        i, self.zona = 0, {}
        for l in self.capas:
            self.zona[l] = slice(i, i + sizes[l])
            i += sizes[l]

    def actividad(self, E) -> np.ndarray:
        """La actividad de las capas que se restituyen, en uint8; una fila por muestra."""
        A = np.concatenate([np.atleast_2d(E[l]) for l in self.capas], 1)
        return np.clip(np.rint(A * 255.0), 0, 255).astype(np.uint8)

    @staticmethod
    def lectura(actores) -> np.ndarray:
        """g de cada neurona: cuánto la lee la acción, entre 0 y 1. actores: por rama, los pesos (actos x neuronas restituidas)."""
        r = np.max([np.abs(w - w.mean(0)).max(0) for w in actores], 0)
        return r / r.max() if r.max() > 0 else r

    def distancia(self, E, eps, g=None) -> np.ndarray:
        """|h* - e| medio por muestra; 0 si el episodio no tiene actividad guardada."""
        A = np.concatenate([np.atleast_2d(E[l]) for l in self.capas], 1).astype(np.float64)
        w = np.ones(A.shape[1]) if g is None else g
        d = np.zeros(len(A))
        for j, ep in enumerate(eps):
            if ep is not None and ep.h is not None:
                d[j] = float(w @ np.abs(ep.h / 255.0 - A[j]) / max(w.sum(), 1e-12))
        return d

    def deltas(self, D, E, eps, g=None):
        """Cambia D en las capas restituidas de las muestras con actividad guardada."""
        for l in self.capas:
            d, e, z = np.atleast_2d(D[l]).copy(), np.atleast_2d(E[l]), self.zona[l]
            w = 1.0 if g is None else g[z]
            for j, ep in enumerate(eps):
                if ep is not None and ep.h is not None:
                    d[j] = w * (ep.h[z] / 255.0 - e[j]) + (1.0 - w) * d[j]
            D[l] = d.reshape(np.shape(D[l])).astype(np.asarray(E[l]).dtype)
        return D
