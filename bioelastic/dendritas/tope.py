"""Hipocampo con tope (candidata): la memoria de episodios no crece con la vida, y suelta primero lo consolidado.

El hipocampo de episodios (repaso.HipocampoEpisodico; README 6.26) guarda hasta 50 entradas por símbolo y contexto, y abre
contextos toda la vida: su memoria no tiene techo. Acá:

  tope          bytes del hipocampo <= tope x bytes de los pesos de la corteza a la que sirve. Con 1, el almacén que
                complementa a la corteza no ocupa más que ella. No se elige mirando un mundo.
  soltar        cuando un episodio nuevo no entra, sale otro. Primero, los refutados. Después, uno de la asamblea que más
                guarda para lo que merece. Merece menos la que la corteza ya demostró sostener sola: 1 / (1 + p), con p las
                sondas seguidas en que, ausente, no se olvidó; olvidarla lo vuelve a 0. En la consolidación de sistemas, el
                recuerdo deja de depender del hipocampo cuando la corteza lo sostiene, y la neurogénesis lo borra
                (Frankland, Köhler y Josselyn 2013). Que la corteza la anticipe hoy sin error no alcanza: recién aprendida
                también la anticipa, y la tarea siguiente la pisa. Con suelta="error" sale lo de menos error (la idea de
                Buzzega et al. 2020), y en una semilla de desarrollo pierde mucho más que al azar. Con "azar", todas
                merecen lo mismo: el control.
  piso          de cada asamblea quedan al menos los episodios de una sonda (`muestras`). La corteza puede olvidar
                mañana lo que hoy sabe: sin nada con que preguntarle, la red no se enteraría. Con memorias muy chicas, el
                reservorio puro borra clases enteras (Chaudhry et al. 2019). Si ni los pisos entran, sale entera la
                asamblea cerrada más firme en la corteza.
  fundir        un contexto que vuelve no es nuevo. Cuando una asamblea madura, se le hace a cada una de las cerradas de su
                símbolo la misma pregunta que abre los contextos: si no la sorprendería (distancia relativa <= theta_ctx),
                es la misma, y la vieja se reabre. De las cerradas, y de las que hace n_ausente muestras no se ven, queda
                la media en uint8.

Y la vigilancia del olvido deja de pagar lo que ya sabe:

  revisar       durante el sueño, el propio repaso dice si la memoria se reparó: su error, medido antes de aprender, ya
                está calculado. Con "repaso" no se sondea dormida; con "sondas", como en 6.26.
  reloj         con "eventos", una sonda cada n_sonda eventos, como en 6.26. Con "cambio", la sonda espera a que se junte el cambio
                sináptico medio de n_sonda eventos de la vida: si la red ya casi no cambia, casi no se sondea, y si vuelve a
                aprender, se sondea más.

Todo es local al hipocampo o usa números que la red ya calculó. Sin `acotado`, el sueño es el del default, bit a bit."""
from __future__ import annotations

import numpy as np

from .repaso import Asamblea, Episodio, HipocampoEpisodico, VigilanciaOlvido

ACOTADO = {"tope": 1.0, "suelta": "firme", "fundir": True, "revisar": "repaso", "reloj": "eventos"}
B_ESCALARES = 48               # por asamblea: seis números en float64, como en HipocampoEpisodico
B_EPISODIO = 6                 # además de la entrada: clase, confirmaciones y marca (4) y el último error en float16 (2)


def bytes_corteza(red) -> int:
    """Bytes de los pesos de ida y los sesgos de la corteza."""
    return int(sum(w.nbytes for w in red.W[1:]) + sum(b.nbytes for b in red.b[1:]))


class EpisodioConError(Episodio):
    __slots__ = ("err",)

    def __init__(self, x, y, clave):
        super().__init__(x, y, clave)
        self.err = 1.0


class HipocampoConTope(HipocampoEpisodico):
    POR_ID = (*HipocampoEpisodico.POR_ID, "del_repaso", "miradas", "pruebas")

    def __init__(self, n_entrada: int, semilla: int, bytes_corteza: int, piso: int, tope: float | None = 1.0,
                 suelta: str = "firme", fundir: bool = True, n_ausente: int = 100, **kw):
        if suelta not in ("firme", "azar", "error"):
            raise ValueError(f"suelta {suelta!r}: firme, azar o error")
        super().__init__(n_entrada, semilla, **kw)
        self.limite = None if tope is None else float(tope) * int(bytes_corteza)
        self.piso, self.suelta, self.fundir, self.n_ausente = int(piso), suelta, bool(fundir), int(n_ausente)
        self.nuevos: list = []                    # episodios del último lote, en su orden (None si no se guardó)
        self.tocados: list = []                   # episodios de la última sonda o del último repaso
        self.del_repaso: dict[int, list] = {}     # errores del repaso por asamblea desde la última revisión
        self.miradas: set[int] = set()            # asambleas que ya se compararon con las cerradas
        self.pruebas: dict[int, int] = {}         # sondas seguidas en que la corteza la sostuvo estando ausente
        self.soltados = self.fundidas = self.asambleas_soltadas = 0

    # ---------------------------------------------------------------- bytes
    def _cerrada(self, a: Asamblea) -> bool:
        return self.actual.get(a.clase) is not a

    def bytes_memoria(self) -> int:
        return int(self.n_episodios() * (self.n_entrada + B_EPISODIO + self.n_act) + len(self.indice) * 2 * self.dg.k +
                   sum(a.mu.nbytes for a in self.asambleas) + len(self.asambleas) * B_ESCALARES)

    @staticmethod
    def _compactar(a: Asamblea) -> None:
        if a.mu.dtype != np.uint8:
            a.mu = np.clip(np.rint(a.mu * 255.0), 0, 255).astype(np.uint8)

    # ---------------------------------------------------------------- vigilia
    def observar(self, X: np.ndarray, y: np.ndarray) -> None:
        self.nuevos = []
        antes = self.contexto
        for c in np.unique(np.asarray(y)):
            a = self.actual.get(int(c))
            if a is not None and a.mu.dtype == np.uint8:
                a.mu = a.mu / 255.0
        super().observar(X, y)
        if self.contexto != antes:
            for a in self.asambleas:              # de las cerradas queda la media en uint8
                if self._cerrada(a):
                    self._compactar(a)
        if self.limite is not None:               # y de las que hace rato no se ven, hasta que vuelvan
            for a in self.actual.values():
                if self.n_vigilia - a.ultima >= self.n_ausente:
                    self._compactar(a)
        if self.fundir:
            for c in np.unique(np.asarray(y)):
                a = self.actual[int(c)]
                if a.n >= self.n_min and id(a) not in self.miradas:
                    self.miradas.add(id(a))
                    self._reconocer(a)

    def _guardar(self, ep: Episodio, a: Asamblea) -> None:
        e = EpisodioConError(ep.x, ep.y, ep.clave)
        e.h = ep.h
        super()._guardar(e, a)
        self.nuevos.append(e)

    def _reconocer(self, a: Asamblea) -> None:
        """Si una asamblea cerrada del mismo símbolo no se sorprende con lo nuevo, es la misma: se reabre."""
        L = self.validos(a)
        if not L:
            return
        X = np.stack([e.x for e in L]).astype(np.float64) / 255.0
        mejor, r_min = None, self.theta_ctx
        for b in self.asambleas:
            if b is a or b.clase != a.clase or not self._cerrada(b) or b.D <= 0 or b.n < self.n_min:
                continue
            r = float(((X - b.mu / 255.0) ** 2).sum(1).mean() / b.D)
            if r <= r_min:
                mejor, r_min = b, r
        if mejor is None:
            return
        b = mejor
        for e in self.episodios.pop(id(a), []):
            if not e.refutado:
                err, nuevo = e.err, any(e is x for x in self.nuevos)
                self.indice.pop(e.clave, None)
                n0 = len(self.nuevos)
                self._guardar(e, b)
                g = self.nuevos.pop() if len(self.nuevos) > n0 else None
                if g is not None:
                    g.err = err
                if nuevo:
                    self.nuevos[next(i for i, x in enumerate(self.nuevos) if x is e)] = g
        b.mu, b.n, b.D, b.contexto, b.ultima = a.mu, a.n, a.D, a.contexto, a.ultima
        b.e_real = a.e_real
        self.asambleas.remove(a)
        self._olvidar_id(a)
        self.actual[b.clase] = b
        self.miradas.add(id(b))
        self.fundidas += 1

    def _olvidar_id(self, a: Asamblea) -> None:
        i = id(a)
        self.miradas.discard(i)
        for d in (self.episodios, self.ofrecidos, self.del_repaso, self.pruebas):
            d.pop(i, None)

    def error_real(self, y, errores, alfa: float = 0.1) -> None:
        super().error_real(y, errores, alfa)
        # los guardados en este lote, en el orden en que llegaron: su error de vigilia. Con un lote, los que se confirmaron
        # no están, así que se empareja por clase y orden solo si coinciden todos
        E = np.atleast_1d(errores)
        if len(self.nuevos) == len(E):
            for e, v in zip(self.nuevos, E):
                if e is not None:
                    e.err = float(v)
        elif self.nuevos:
            y = np.atleast_1d(y)
            for e in self.nuevos:
                if e is not None:
                    e.err = float(np.mean(E[y == e.y]))
        self.nuevos = []
        self.ajustar()

    # ---------------------------------------------------------------- sondas y repaso: el último error de cada episodio
    def muestras_de(self, a: Asamblea, m: int, rng: np.random.Generator) -> np.ndarray | None:
        V = self.validos(a)
        if not V:
            return None
        idx = rng.integers(len(V), size=m)
        self.tocados = [V[i] for i in idx]
        return np.stack([e.x for e in self.tocados]).astype(np.float64) / 255.0

    def generar(self, m: int, A=None):
        self.elegidos = None
        A = [a for a in (self.maduras() if A is None else A) if self.validos(a)]
        if not A:
            return None
        w = np.array([a.debil for a in A]) + 0.05
        idx = self.rng.choice(len(A), size=m, p=w / w.sum()) if self.prioridad else self.rng.integers(len(A), size=m)
        self._ultimo = (A, idx)
        X, y, eps = np.empty((m, self.n_entrada)), np.empty(m, np.int64), [None] * m
        for j in np.unique(idx):
            sel = np.flatnonzero(idx == j)
            X[sel] = self.muestras_de(A[j], len(sel), self.rng)
            y[sel] = A[j].clase
            for s, e in zip(sel, self.tocados):
                eps[s] = e
        self.elegidos = eps
        return X, y

    def repaso_error(self, errores) -> None:
        super().repaso_error(errores)
        if self._ultimo is None:
            return
        A, idx = self._ultimo
        for j, e, ep in zip(idx, errores, self.elegidos):
            ep.err = float(e)
            self.del_repaso.setdefault(id(A[j]), []).append(float(e))

    # ---------------------------------------------------------------- tope
    def _quitar(self, a: Asamblea, j: int) -> None:
        e = self.episodios[id(a)].pop(j)
        if self.indice.get(e.clave) is e:
            del self.indice[e.clave]
        self.soltados += 1

    def _peso(self, a: Asamblea) -> float:
        """Cuánto lugar merece una asamblea: menos, cuantas más veces la corteza la sostuvo sola."""
        if self.suelta == "firme":
            return 1.0 / (1 + self.pruebas.get(id(a), 0))
        return a.debil + 0.05 if self.suelta == "error" else 1.0

    def _soltar_uno(self) -> bool:
        """Suelta un episodio, o una asamblea entera si ya no hay más que pisos. False si no queda nada."""
        L = [(a, self.episodios.get(id(a), [])) for a in self.asambleas]
        for a, eps in L:
            j = next((j for j, e in enumerate(eps) if e.refutado), None)
            if j is not None:
                self._quitar(a, j)
                return True
        con = [(a, eps) for a, eps in L if len(eps) > self.piso]
        if con:
            a, eps = max(con, key=lambda t: (len(t[1]) - self.piso) / self._peso(t[0]))
            self._quitar(a, min(range(len(eps)), key=lambda j: eps[j].err) if self.suelta == "error" else
                         int(self.rng_ep.integers(len(eps))))
            return True
        cerradas = [a for a, _ in L if self._cerrada(a)]
        if cerradas:
            w = [self._peso(a) for a in cerradas]
            menos = [a for a, x in zip(cerradas, w) if x == min(w)]
            a = menos[int(self.rng_ep.integers(len(menos)))]
            for _ in range(len(self.episodios.get(id(a), []))):
                self._quitar(a, 0)
            self.asambleas.remove(a)
            self._olvidar_id(a)
            self.asambleas_soltadas += 1
            return True
        con = [(a, eps) for a, eps in L if eps]
        if not con:
            return False
        a, eps = max(con, key=lambda t: len(t[1]))
        self._quitar(a, int(self.rng_ep.integers(len(eps))))
        return True

    def ajustar(self) -> None:
        if self.limite is None:
            return
        while self.bytes_memoria() > self.limite and self._soltar_uno():
            pass


class VigilanciaAcotada(VigilanciaOlvido):
    def __init__(self, *a, revisar: str = "repaso", reloj: str = "cambio", **kw):
        super().__init__(*a, **kw)
        if revisar not in ("repaso", "sondas") or reloj not in ("cambio", "eventos"):
            raise ValueError(f"revisar {revisar!r}, reloj {reloj!r}")
        self.revisar, self.reloj = revisar, reloj
        self.turnos = 0            # veces que se juntaron n_sonda eventos
        self.S_sonda = 0.0         # cambio sináptico desde la última sonda
        self._despierta = False

    def vigilia(self, n: int, cambio: float = 0.0) -> bool:
        self.S_sonda += float(cambio)
        if not super().vigilia(n, cambio):
            return False
        self.turnos += 1
        if self.reloj == "cambio" and self.S_sonda < 0.999 * self.S_total / self.turnos:
            return False
        self.S_sonda = 0.0
        return True

    def _sonda(self, a, error_fn):
        h = self._hip
        X = h.muestras_de(a, self.m, self.rng)
        if X is None:
            return None
        E = error_fn(X, np.full(len(X), a.clase))
        for ep, e in zip(h.tocados, E):
            ep.err = float(e)
        self.muestras_sonda += self.m
        e = float(np.mean(E))
        a.debil += 0.1 * (e - a.debil)
        if self._despierta and a.ref is not None and h.n_vigilia - a.ultima >= self.n_ausente:
            # la corteza la sostuvo sola, o no: es la única prueba de que está consolidada
            h.pruebas[id(a)] = h.pruebas.get(id(a), 0) + 1 if e - a.ref < self.theta_off else 0
        return e

    def sondear(self, hip, error_fn) -> bool:
        self._despierta = True
        si = super().sondear(hip, error_fn)
        self._despierta = False
        if si:
            hip.del_repaso.clear()                # el sueño que empieza se juzga con su propio repaso
        return si

    def rechequear(self, error_fn) -> bool:
        if self.revisar == "sondas":
            return super().rechequear(error_fn)
        for a in self.alarma:
            E = self._hip.del_repaso.pop(id(a), None)
            if E:
                a.e_sonda += self.alfa * (float(np.mean(E)) - a.e_sonda)
        self.N = self.necesidad(self.alarma)
        return self.N <= self.theta_off
