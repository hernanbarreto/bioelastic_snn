"""Laberinto con perseguidores (al modo de Pac-Man; mapas, reglas y dibujo propios): comer todas las bolitas sin que te atrapen.

J1 («chico»): laberinto de 7 x 7, un perseguidor, 9 bolitas. J2 («grande»): 11 x 11, cuatro perseguidores con conductas distintas y dos pastillas que por un
rato invierten quién persigue a quién: la regla cambia en medio del juego y vuelve sola.

Un paso: se mueve el cuerpo, come lo que pisa, y después se mueve cada perseguidor una celda. Contra una pared no se mueve. El perseguidor no da la vuelta
sobre sus pasos salvo en un callejón; con probabilidad `torpeza` dobla al azar. Conductas:
  sigue   va hacia el cuerpo por el camino más corto
  corta   va hacia donde el cuerpo llegaría si siguiera derecho hasta `ADELANTE` celdas
  cuida   espera en la bolita más cercana al cuerpo; si lo tiene a `CERCA` o menos, lo sigue
  vaga    dobla al azar
Con la pastilla todos dan la vuelta, huyen y van a la mitad de la velocidad; el que se atrapa paga, vuelve a su lugar y espera.
El intento termina al comer todo, al ser atrapado o a los `limite` pasos; la vida de la red sigue y nadie le avisa: solo siente la energía.

Economía, la de los demás mundos: paga cada bolita, cuesta que te atrapen, y cuesta vivir, cada spike y cada sinapsis.

El ojo (`codificar`). Todo está en la pantalla y nada dice qué conviene. Es el de Buscar y Breakout, más dos formas de mirar que estos no necesitaban:
  * el cuerpo: su columna y su fila (Buscar, Breakout);
  * cada cosa que se mueve, distinguida por su color: dónde está respecto del cuerpo, por eje (Buscar, Pong), hacia dónde dio el último paso (Breakout) y, si
    hay pastillas, si cambió de color;
  * lo quieto, por clase (pared, bolita, pastilla), en una ventana centrada en el cuerpo: qué hay en cada celda de alrededor. Es la fóvea: nítida y chica;
  * y de reojo, qué parte de las bolitas que quedan hay hacia cada lado. Es la periferia: todo el campo, sin detalle;
  * el último acto.
El símbolo que la red anticipa es hacia dónde dio el último paso la cosa móvil que tiene más cerca (4), como la dirección de la pelota en Pong y Breakout.

Comparadores, sin aprendizaje: `Huye`, `Come`, `Planifica` (los tres ven el juego entero) y `Mira` (reglas fijas que leen solo lo que lee la red, para saber
si con ese ojo alcanza).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

PASOS = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))          # por acto: quedarse, izquierda, derecha, arriba, abajo (fila, columna)
CONTRARIO = (0, 2, 1, 4, 3)
N_ACTOS = 5
CERCA, ADELANTE, VENTANA = 4, 4, 2
CHICO = (".     .",
         " # # # ",
         ".  #  .",
         " # . # ",
         ".  #  .",
         " # # # ",
         ".  C  .")
GRANDE = ("...........",
          ".##.###.##.",
          "o#..PPP..#o",
          "...#.#.#...",
          ".#.#   #.#.",
          ".#...P...#.",
          ".#.#   #.#.",
          "...#.#.#...",
          ".#...C...#.",
          ".##.###.##.",
          "...........")


@dataclass(frozen=True)
class ConfigPacman:
    mapa: tuple = CHICO         # '#' pared, '.' bolita, 'o' pastilla, 'C' el cuerpo, 'P' dónde nace cada perseguidor (si no hay, al azar y lejos)
    conductas: tuple = ("sigue",)
    torpeza: float = 0.2
    descansa: int = 0           # cada perseguidor se queda quieto un paso de cada tantos (0: nunca)
    salida: int = 0             # cada perseguidor sale esta cantidad de pasos después que el anterior
    susto: int = 24             # cuánto dura la pastilla
    espera: int = 10            # cuánto espera el que fue atrapado
    lejos: int = 6
    limite: int = 60
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8
    pago_bolita: float = 0.05
    pago_presa: float = 0.05
    costo_atrapado: float = 0.1


J1 = ConfigPacman()
J2 = ConfigPacman(mapa=GRANDE, conductas=("sigue", "corta", "cuida", "vaga"), descansa=4, salida=5, limite=600)


class Obs(NamedTuple):
    x: np.ndarray           # la corriente sensorial sin el último acto
    simbolo: int
    E: float
    r_juego: float          # bolitas y presas de este paso
    fin: bool               # comió todo o lo atraparon
    corte: bool             # se acabó el tiempo
    nuevo: bool
    antes: object           # la observación previa al reinicio, si el intento terminó


class Laberinto:
    """Lo que no cambia: celdas libres, vecinas por acto y distancias."""
    _hechos: dict = {}

    def __new__(cls, mapa):
        if mapa not in cls._hechos:
            cls._hechos[mapa] = super().__new__(cls)
        return cls._hechos[mapa]

    def __init__(self, mapa):
        if hasattr(self, "dist"):
            return
        self.F, self.C = len(mapa), len(mapa[0])
        self.celdas = [(f, c) for f in range(self.F) for c in range(self.C) if mapa[f][c] != "#"]
        ide = {q: i for i, q in enumerate(self.celdas)}
        self.n = len(self.celdas)
        self.va = [[ide.get((f + df, c + dc), -1) for df, dc in PASOS] for f, c in self.celdas]
        de = lambda s: [ide[q] for q in self.celdas if mapa[q[0]][q[1]] == s]  # noqa: E731
        self.bolitas, self.pastillas, self.nacen, self.cuerpo = de("."), de("o"), de("P"), de("C")[0]
        self.dist = np.full((self.n, self.n), -1, int)
        for i in range(self.n):
            self.dist[i, i], q = 0, deque([i])
            while q:
                u = q.popleft()
                for v in self.va[u][1:]:
                    if v >= 0 and self.dist[i, v] < 0:
                        self.dist[i, v] = self.dist[i, u] + 1
                        q.append(v)
        if (self.dist < 0).any():
            raise ValueError("el laberinto tiene partes sueltas")


class MundoPacman:
    def __init__(self, cfg: ConfigPacman, semilla: int):
        self.cfg, self.lab = cfg, Laberinto(cfg.mapa)
        self.rng = np.random.default_rng([semilla, 4343])
        self.k_p = len(cfg.conductas)
        if self.lab.nacen and len(self.lab.nacen) < self.k_p:
            raise ValueError("faltan lugares donde nacer")
        self.t, self.E, self.gasto = 0, float(cfg.E0), 0.0
        self.episodios: list[list] = []         # [inicio, fin, bolitas, largo, terminó]; comió todo si bolitas == total
        self.presas = 0
        self._inicio = 0
        self._nacer()
        self._obs = self._leer(0.0, False, False, True, None)

    @property
    def total(self) -> int:
        return len(self.lab.bolitas)

    def _nacer(self) -> None:
        L = self.lab
        self.k, self.cuerpo, self.rumbo, self.miedo, self.comidas = 0, L.cuerpo, 0, 0, 0
        self.bolitas, self.pastillas = set(L.bolitas), set(L.pastillas)
        if L.nacen:
            self.donde = list(L.nacen[:self.k_p])
        else:
            lejos = [i for i in range(L.n) if L.dist[L.cuerpo, i] >= self.cfg.lejos]
            self.donde = [lejos[int(self.rng.integers(len(lejos)))] for _ in range(self.k_p)]
        self.casa = list(self.donde)
        self.hacia = [0] * self.k_p             # el último paso de cada uno (0: quieto)
        self.viene = [0] * self.k_p             # su último rumbo, para no volver sobre sus pasos
        self.asustado = [False] * self.k_p
        self.sale = [i * self.cfg.salida for i in range(self.k_p)]

    # ------------------------------------------------------------------ reglas
    def _meta(self, i: int) -> int:
        L, quien = self.lab, self.cfg.conductas[i]
        if quien == "corta":
            q = self.cuerpo
            for _ in range(ADELANTE):
                s = L.va[q][self.rumbo]
                if s < 0:
                    break
                q = s
            return q
        if quien == "cuida" and self.bolitas and L.dist[self.donde[i], self.cuerpo] > CERCA:
            return min(self.bolitas, key=lambda b: (L.dist[self.cuerpo, b], b))
        return self.cuerpo

    def _mover(self, i: int) -> None:
        L = self.lab
        self.hacia[i] = 0
        if self.k <= self.sale[i] or (self.asustado[i] and self.k % 2) or (self.cfg.descansa and (self.k + i) % self.cfg.descansa == 0):
            return
        u = self.donde[i]
        op = [a for a in range(1, 5) if L.va[u][a] >= 0 and a != CONTRARIO[self.viene[i]]] or [CONTRARIO[self.viene[i]]]
        if self.cfg.conductas[i] == "vaga" or self.rng.random() < self.cfg.torpeza:
            a = op[int(self.rng.integers(len(op)))]
        elif self.asustado[i]:
            a = max(op, key=lambda a: (L.dist[L.va[u][a], self.cuerpo], -a))
        else:
            m = self._meta(i)
            a = min(op, key=lambda a: (L.dist[L.va[u][a], m], a))
        self.donde[i], self.hacia[i], self.viene[i] = L.va[u][a], a, a

    def _choque(self) -> bool:
        """¿Lo atraparon? Al asustado lo atrapa él."""
        for i in range(self.k_p):
            if self.donde[i] == self.cuerpo:
                if not self.asustado[i]:
                    return True
                self._cobra += self.cfg.pago_presa
                self._r += 1.0
                self.presas += 1
                self.donde[i], self.hacia[i], self.viene[i], self.asustado[i] = self.casa[i], 0, 0, False
                self.sale[i] = self.k + self.cfg.espera
        return False

    def paso(self, accion: int, spikes: float = 0.0, sinapsis: float = 0.0) -> Obs:
        c, L = self.cfg, self.lab
        self.t += 1
        self.k += 1
        self._cobra = self._r = 0.0
        v = L.va[self.cuerpo][int(accion)]
        if accion > 0 and v >= 0:
            self.cuerpo, self.rumbo = v, int(accion)
        mal = self._choque()
        if not mal:
            if self.cuerpo in self.bolitas:
                self.bolitas.discard(self.cuerpo)
                self.comidas += 1
                self._cobra += c.pago_bolita
                self._r += 1.0
            elif self.cuerpo in self.pastillas:
                self.pastillas.discard(self.cuerpo)
                self.miedo = c.susto + 1
                self.asustado = [True] * self.k_p
                self.viene = [0] * self.k_p
            if self.bolitas:
                for i in range(self.k_p):
                    self._mover(i)
                    mal = self._choque()
                    if mal:
                        break
        if self.miedo:
            self.miedo -= 1
            if not self.miedo:
                self.asustado = [False] * self.k_p
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E = float(min(self.E - g + self._cobra - (c.costo_atrapado if mal else 0.0), c.E_max))
        fin = mal or not self.bolitas
        corte = not fin and self.k >= c.limite
        self.atrapado = mal
        antes = None
        if fin or corte:
            antes = self._leer(self._r, fin, corte, False, None)
            self.episodios.append([self._inicio, self.t, float(self.comidas), self.k, fin])
            self._inicio = self.t
            self._nacer()
        self._obs = self._leer(self._r, fin, corte, fin or corte, antes)
        return self._obs

    # ------------------------------------------------------------------ lo que se ve
    def observar(self) -> Obs:
        return self._obs

    def _leer(self, r, fin, corte, nuevo, antes) -> Obs:
        L, (f0, c0) = self.lab, self.lab.celdas[self.cuerpo]
        x, k = np.zeros(n_ojo(self.cfg)), 0
        x[c0] = x[L.C + f0] = 1.0
        k = L.C + L.F
        cerca = (10 ** 9, -1)
        for i in range(self.k_p):
            f, c = L.celdas[self.donde[i]]
            x[k + c - c0 + L.C - 1] = 1.0
            x[k + 2 * L.C - 1 + f - f0 + L.F - 1] = 1.0
            k += 2 * (L.C + L.F) - 2
            if self.hacia[i]:
                x[k + self.hacia[i] - 1] = 1.0
            k += 4
            if L.pastillas:
                x[k] = float(self.asustado[i])
                k += 1
            cerca = min(cerca, (abs(f - f0) + abs(c - c0), i))
        for df in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if df or dc:
                    f, c = f0 + df, c0 + dc
                    x[k] = float(not (0 <= f < L.F and 0 <= c < L.C and self.cfg.mapa[f][c] != "#"))
                    k += 1
        for clase in (self.bolitas, self.pastillas)[:1 + bool(L.pastillas)]:
            lugares = {L.celdas[b] for b in clase}
            for df in range(-VENTANA, VENTANA + 1):
                for dc in range(-VENTANA, VENTANA + 1):
                    if df or dc:
                        x[k] = float((f0 + df, c0 + dc) in lugares)
                        k += 1
        if self.bolitas:
            q = [L.celdas[b] for b in self.bolitas]
            x[k:k + 4] = [sum(c < c0 for _, c in q), sum(c > c0 for _, c in q), sum(f < f0 for f, _ in q), sum(f > f0 for f, _ in q)]
            x[k:k + 4] /= len(q)
        i = cerca[1]
        return Obs(x, -1 if nuevo else self.hacia[i] - 1, self.E, r, fin, corte, nuevo, antes)

    def cuadro(self) -> list:
        """Lo que hace falta para dibujar: paso, cuerpo, perseguidores, asustados, bolitas, pastillas, energía e intento."""
        q = self.lab.celdas
        return [self.t, q[self.cuerpo], [q[i] for i in self.donde], list(self.asustado), sorted(q[b] for b in self.bolitas),
                sorted(q[b] for b in self.pastillas), round(self.E, 3), len(self.episodios)]


def n_ojo(cfg: ConfigPacman) -> int:
    L = Laberinto(cfg.mapa)
    p = bool(L.pastillas)
    return L.C + L.F + len(cfg.conductas) * (2 * (L.C + L.F) + 2 + p) + 8 + ((2 * VENTANA + 1) ** 2 - 1) * (1 + p) + 4


class Interfaz:
    """La de `juegos.AgenteCerebro`, para un mapa y unas conductas."""
    N_ACTOS, ACTO_REPOSO = N_ACTOS, 0
    OPUESTOS = ((1, 2), (3, 4))          # qué actos se oponen: lo sabe el cuerpo (cerebro.con_cuerpo)

    def __init__(self, cfg: ConfigPacman = J1):
        self.cfg = cfg
        self.n = n_ojo(cfg)
        self.N_SENTIDOS = self.n + N_ACTOS

    def codificar(self, o: Obs, accion_previa: int) -> np.ndarray:
        x = np.zeros(self.N_SENTIDOS)
        x[:self.n] = o.x
        if accion_previa >= 0:
            x[self.n + accion_previa] = 1.0
        return x

    @staticmethod
    def simbolo(o: Obs) -> int:
        return o.simbolo


# ---------------------------------------------------------------------- comparadores
class _Programa:
    aprende = False
    spikes = sinapsis = 0

    def __init__(self, mundo: MundoPacman, semilla: int = 0):
        self.m, self.L = mundo, mundo.lab
        self.rng = np.random.default_rng([semilla, 31])

    def _mejor(self, valor) -> int:
        """El acto de más valor; los empates, al azar."""
        v = {a: valor(self.L.va[self.m.cuerpo][a]) for a in range(5) if self.L.va[self.m.cuerpo][a] >= 0}
        q = [a for a in v if v[a] == max(v.values())]
        return q[int(self.rng.integers(len(q)))]


class Huye(_Programa):
    """Solo se aleja del perseguidor más cercano."""

    def paso(self, o) -> int:
        return self._mejor(lambda q: min(self.L.dist[q, p] for p in self.m.donde))


class Come(_Programa):
    """Solo va a la bolita más cercana."""

    def paso(self, o) -> int:
        return self._mejor(lambda q: -min(self.L.dist[q, b] for b in self.m.bolitas))


class Planifica(_Programa):
    """Con un perseguidor que sigue: conoce las reglas y el estado entero, y elige por programación dinámica, sobre (cuerpo, perseguidor, su rumbo), lo que más
    probable hace llegar a una bolita y quedar donde después todavía se puede escapar. Va bolita por bolita: juega bien, pero no es el óptimo exacto."""
    GAMMA, ITERA = 0.98, 80

    def __init__(self, mundo: MundoPacman, semilla: int = 0):
        super().__init__(mundo, semilla)
        if mundo.cfg.conductas != ("sigue",) or self.L.pastillas:
            raise ValueError("este planificador es para un perseguidor que sigue")
        L, n, to = self.L, self.L.n, mundo.cfg.torpeza
        # desde (cuerpo ya movido, perseguidor, rumbo): a dónde va y con qué probabilidad
        self.sig, self.p = np.zeros((n, n, 5, 4), int), np.zeros((n, n, 5, 4))
        for c in range(n):
            for d in range(5):
                op = [a for a in range(1, 5) if L.va[c][a] >= 0 and a != CONTRARIO[d]] or [CONTRARIO[d] if d else 0]
                for b in range(n):
                    m = min(op, key=lambda a: (L.dist[L.va[c][a], b], a))
                    for j, a in enumerate(op):
                        self.sig[b, c, d, j] = L.va[c][a] * 5 + a
                        self.p[b, c, d, j] = to / len(op) + (1.0 - to) * (a == m)
        self.a_ = np.array([[v if v >= 0 else u for v in L.va[u]] for u in range(n)])         # cuerpo x acto
        self.vive = self._resolver(None)
        self.tablas: dict = {}

    def _resolver(self, bolitas, termina: bool = False) -> np.ndarray:
        """Por (cuerpo, perseguidor, rumbo): la probabilidad, descontada, de llegar a una bolita; sin bolitas, de seguir vivo."""
        n = self.L.n
        V = np.ones((n, n, 5))
        es = np.zeros(n, bool)
        if bolitas is not None:
            V[:] = 0.0
            es[list(bolitas)] = True
        for c in range(n):
            V[c, c] = 0.0
        g = 1.0 if bolitas is None else self.GAMMA
        for _ in range(self.ITERA):
            V = self._q(V, es, g, termina).max(3)
            V[np.arange(n), np.arange(n)] = 0.0            # atrapado
        return self._q(V, es, g, termina) if bolitas is not None else V

    def _q(self, V, es, g, termina):
        n = self.L.n
        b = np.arange(n)[:, None, None, None]
        W = np.where(es[:, None, None], self.vive if es.any() else V, V)
        # lo que vale haber movido el cuerpo a b, antes de que se mueva el otro
        D = (self.p * W.reshape(n, -1)[b, self.sig]).sum(3)
        if termina:
            D[es] = 1.0
        D[np.arange(n), np.arange(n)] = 0.0
        return g * np.moveaxis(D[self.a_], 1, 3)          # cuerpo, perseguidor, rumbo, acto

    def paso(self, o) -> int:
        m = self.m
        k = frozenset(m.bolitas)
        if k not in self.tablas:
            self.tablas[k] = self._resolver(k, len(k) == 1)
        q = self.tablas[k][m.cuerpo, m.donde[0], m.viene[0]]
        return int(np.argmax(q))


class Anticipa(_Programa):
    """Con varios perseguidores y pastillas: simula el juego de verdad (las mismas reglas, otro azar) `veces` veces por acto, `lejos` pasos, siguiendo una regla
    prudente (ir a la bolita o a la presa a la que llega antes que cualquiera), y elige el acto que mejor termina."""

    def __init__(self, mundo: MundoPacman, semilla: int = 0, veces: int = 8, lejos: int = 16):
        super().__init__(mundo, semilla)
        self.veces, self.lejos = veces, lejos

    def regla(self, m: MundoPacman) -> int:
        D, L = self.L.dist, self.L
        malos = [p for p, a in zip(m.donde, m.asustado) if not a]
        u = m.cuerpo
        llega = D[malos].min(0) if malos else np.full(L.n, 99)
        metas = list(m.bolitas) + [p for p, a in zip(m.donde, m.asustado) if a and D[u, p] * 2 < m.miedo] + list(m.pastillas)
        # camina solo por celdas a las que llega con ventaja
        previo, q, mejor = {u: None}, deque([(u, 0)]), None
        fin = u
        while q:
            v, k = q.popleft()
            if v in metas and v != u:
                fin = v
                break
            if mejor is None or llega[v] - k > mejor[0]:
                mejor, fin = (llega[v] - k, v), v
            for w in L.va[v][1:]:
                if w >= 0 and w not in previo and llega[w] > k + 2:
                    previo[w] = v
                    q.append((w, k + 1))
        if fin == u:
            return self._escapa(m, llega)
        while previo[fin] != u:
            fin = previo[fin]
        return L.va[u].index(fin, 1)

    def _escapa(self, m, llega) -> int:
        v = [(llega[q], int(self.rng.integers(1000)), a) for a, q in enumerate(self.L.va[m.cuerpo]) if q >= 0]
        return max(v)[2]

    def paso(self, o) -> int:
        from copy import copy
        m, puntos = self.m, np.zeros(5)
        for a0 in range(5):
            if a0 and self.L.va[m.cuerpo][a0] < 0:
                puntos[a0] = -1e9
                continue
            for _ in range(self.veces):
                s = copy(m)
                for k in ("donde", "casa", "hacia", "viene", "asustado", "sale"):
                    setattr(s, k, list(getattr(m, k)))
                s.bolitas, s.pastillas, s.episodios, s.rng = set(m.bolitas), set(m.pastillas), [], self.rng
                s._leer = lambda *_: None
                a = a0
                for j in range(self.lejos):
                    s.paso(a)
                    puntos[a0] += s._r * 0.97 ** j - 20.0 * s.atrapado
                    if s.episodios:
                        break
                    a = self.regla(s)
        return int(np.argmax(puntos + 1e-6 * self.rng.random(5)))


class Mira(_Programa):
    """Reglas fijas que leen solo lo que lee la red, sin memoria: por acto, no entrar en una pared, no acercarse a lo que está a `miedo` o menos, y si no hay
    apuro ir a la bolita que se ve más cerca o, si no se ve ninguna, hacia donde de reojo hay más. Vale para un perseguidor y sin pastillas."""

    def __init__(self, mundo: MundoPacman, semilla: int = 0, miedo: int = 3):
        super().__init__(mundo, semilla)
        self.miedo = miedo

    def paso(self, o) -> int:
        L, x = self.L, o.x
        k = L.C + L.F
        dc = int(np.argmax(x[k:k + 2 * L.C - 1])) - L.C + 1
        k += 2 * L.C - 1
        df = int(np.argmax(x[k:k + 2 * L.F - 1])) - L.F + 1
        k += 2 * L.F - 1 + 4
        par = np.insert(x[k:k + 8], 4, 0.0).reshape(3, 3) > 0
        lado = 2 * VENTANA + 1
        bol = np.insert(x[k + 8:k + 8 + lado * lado - 1], lado * lado // 2, 0.0).reshape(lado, lado) > 0
        reojo = x[-4:]
        ve = [(f - VENTANA, c - VENTANA) for f, c in zip(*np.nonzero(bol))]
        v = np.full(5, -1e9)
        for a, (pf, pc) in enumerate(PASOS):
            if par[1 + pf, 1 + pc]:
                continue
            lejos = abs(df - pf) + abs(dc - pc)
            v[a] = -100.0 * max(self.miedo - lejos, 0) + 0.1 * self.rng.random()
            if ve:
                v[a] -= min(abs(f - pf) + abs(c - pc) for f, c in ve)
            elif a:
                v[a] += reojo[a - 1]
        return int(np.argmax(v))


class Regla(_Programa):
    """Una regla de un solo paso con el juego entero a la vista: no quedar a menos de 3 del que persigue y, si no, ir a la bolita más cercana."""

    def paso(self, o) -> int:
        D = self.L.dist
        return self._mejor(lambda q: -100 * max(3 - min(D[q, p] for p in self.m.donde), 0) - min(D[q, b] for b in self.m.bolitas))


PROGRAMAS = {"huye": Huye, "come": Come, "planifica": Planifica, "mira": Mira, "regla": Regla}


def resumen(episodios: list, total: int) -> dict:
    """Cómo jugó: parte de los intentos en que comió todo, bolitas por intento y en qué terminan los demás."""
    if not episodios:
        return {"intentos": 0, "come todo": float("nan"), "bolitas": float("nan"), "atrapado": float("nan"), "tiempo": float("nan"), "largo": float("nan")}
    b, l, f = (np.array([e[i] for e in episodios], float) for i in (2, 3, 4))
    return {"intentos": len(b), "come todo": float((b == total).mean()), "bolitas": float(b.mean()), "atrapado": float(((f > 0) & (b < total)).mean()),
            "tiempo": float((f == 0).mean()), "largo": float(l.mean())}
