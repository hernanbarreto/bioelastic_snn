"""El tomógrafo: ver la red trabajando por dentro mientras juega. Graba tramos de una vida real y los deja en una página que se abre sin conexión.

    nice -n 15 python experiments/tomografo.py espejo [carro breakout ...]        # graba, comprueba y arma results/tomografo/<caso>.html
    python experiments/tomografo.py --pagina espejo                               # solo rearma la página con lo ya grabado
    python experiments/tomografo.py --examen cuerpo "pong' mudo" mapa=2,1,0       # lo mismo en el examen final de un juego
    python experiments/tomografo.py --ysi espejo 24797 rama=A sin_azar             # la misma vida desde ese paso, cambiando una sola cosa por vez; 24797:9000, durante 9000 pasos

Para ver otra versión de la red, TOMOGRAFO_RAIZ=<carpeta con su código>. El caso dice cuál le corresponde.

Los cambios de --ysi: rama=X (abre la rama guardada X), sin_azar (elige siempre su preferido), congelar (no aprende más), abrir (vuelve a aprender),
derecho (el mapa de actos vuelve a ser el de siempre),
o1=3,7 y o2=5 (apaga esas neuronas de la oculta 1 o 2, contadas desde 1), entrada=2 (apaga ese grupo de la entrada, contado desde 1).

De dónde sale cada dato. El núcleo en Rust anota por paso el acto, los spikes, las sinapsis, la energía y el valor (`registrar`), y los pesos solo al
final (`estado`): no deja ver neuronas, pesos ni ramas paso a paso. Por eso se graba la referencia en Python, que es la misma red bit a bit, con
ganchos que solo leen. Después de grabar, la vida se compara con la que midió el núcleo; si algo no coincide no se arma ninguna página.

Qué se guarda en cada paso de un tramo, en enteros de 8 bits salvo los números del panel:
  actividad      la entrada, las ocultas, lo que anticipa y la probabilidad de cada acto
  pesan          las conexiones con mayor |peso x actividad de origen| en ese momento
  cambian        las que más cambiaron por aprender en ese paso. Abrir otra rama también cambia los pesos, pero no es aprender: no se cuenta
De la vida entera: los intentos, la energía, la evidencia de que lo que sabe alcanza, la rama abierta y los hechos.

El examen de una rama es una medida aparte: una copia congelada juega sola. No toca la vida grabada.
"""
from __future__ import annotations

import base64
import copy
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

for k_, v_ in {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}.items():
    os.environ.setdefault(k_, v_)

if os.environ.get("TOMOGRAFO_RAIZ"):                     # otra versión de la red: la carpeta con su código
    sys.path[:0] = [os.environ["TOMOGRAFO_RAIZ"] + "/experiments", os.environ["TOMOGRAFO_RAIZ"]]

import exp_desafios as X
import exp_entera as XE
import numpy as np

from bioelastic.mundo import desafios as D
from bioelastic.mundo import nucleo
from bioelastic.mundo.juegos import AgenteCerebro
from bioelastic.mundo.ramas import parecido

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "results" / "tomografo"
PLANTILLA = Path(__file__).with_name("tomografo.html")
K = {"e1": 24, "12": 24, "2s": 12, "ac": 28}           # cuántas conexiones se guardan por paso en cada tramo de la red
PANEL = ("E", "valor", "delta", "compuerta", "error", "evidencia", "alarma", "temperatura", "spikes", "sinapsis", "cambia_corteza", "cambia_accion", "pide")
CADA = 25                                               # la vida entera, un punto cada tantos pasos


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


class Tomografo:
    """Ganchos sobre un agente ya hecho. Solo leen: la vida es la misma con o sin ellos."""

    def __init__(self, ag):
        self.ag, self.red = ag, ag.red
        r = self.red
        self.L = r.red.L
        if self.L != 3 or r.capa_rala is not None:
            raise NotImplementedError("el tomógrafo dibuja dos capas ocultas y sin capa rala")
        self.graba = False
        self.puestos: list[tuple] = []
        self.ids: dict[int, str] = {}
        self.dichas: set[int] = set()       # las ramas cuyo primer guardado ya se contó
        self.vistas: list = []              # para que Python no reuse el id de una rama borrada
        self.H = 0                          # cuántos hechos de las ramas ya se leyeron
        self.origen = None                  # de qué rama es copia la que está abierta y todavía no se guardó
        self.antes = None                   # la rama que estaba abierta al empezar el paso
        self.antes_de: dict | None = None   # con qué valores se decidió en este paso
        self.busca: list = []               # las cuentas de cada búsqueda entre lo guardado, en este paso
        self.dW = self.dA = None
        self.delta = self.compuerta = self.temperatura = 0.0
        self.simbolo, self.evento = -1, False
        self._ganchos()

    # ------------------------------------------------------------------ ganchos
    def _poner(self, obj, nombre: str, nuevo) -> None:
        self.puestos.append((obj, nombre))
        setattr(obj, nombre, nuevo)

    def soltar(self) -> None:
        for obj, nombre in self.puestos:
            delattr(obj, nombre)
        self.puestos.clear()

    def _pesos(self) -> list[np.ndarray]:
        return [w.copy() for w in self.red.red.W[1:]]

    def _ganchos(self) -> None:
        r = self.red
        resultado, aprender, prob, actuar = r.resultado, r.aprender, r.probabilidad_evento, r.actuar

        def con_base(f):
            def g(*a, **k):
                out = f(*a, **k)
                if self.graba:
                    self.base = self._pesos()           # si se abrió otra rama, desde acá se mide lo que cambia por aprender
                return out
            return g

        def resultado_(simbolo, valido, necesidad, E=None):
            self.compuerta, ev = 0.0, r.cuenta["eventos"]
            self.simbolo = int(simbolo) if valido else -1
            if self.graba:
                self.base = self._pesos()
            resultado(simbolo, valido, necesidad, E)
            self.evento = r.cuenta["eventos"] > ev
            if self.graba:
                self.dW = [w - b for w, b in zip(r.red.W[1:], self.base)]

        def prob_(*a, **k):
            self.compuerta = prob(*a, **k)
            return self.compuerta

        def aprender_(delta, ganancia):
            self.delta = float(delta)
            if self.graba:
                a, c = r.W_a.w.copy(), r.w_c.w.copy()
            aprender(delta, ganancia)
            if self.graba:
                self.dA = np.vstack([r.W_a.w - a, r.w_c.w - c])

        def actuar_(sesgo, temperatura):
            self.temperatura = float(temperatura)
            return actuar(sesgo, temperatura)

        for n, f in (("resultado", resultado_), ("probabilidad_evento", prob_), ("aprender", aprender_), ("actuar", actuar_)):
            self._poner(r, n, f)
        self._poner(r, "_a_oscuras", con_base(r._a_oscuras))
        if r.ram is not None:
            siguiente = r.ram._siguiente

            def siguiente_(suf):
                self._busca(r.ram)
                return siguiente(suf)
            paso = r.ram.paso

            def paso_(suf, antes, sabe):
                self.antes_de = self._condiciones(r.ram, suf)
                return paso(suf, antes, sabe)
            self._poner(r.ram, "paso", con_base(paso_))
            self._poner(r.ram, "_siguiente", siguiente_)

    @staticmethod
    def _condiciones(ram, suf) -> dict:
        """Con qué se decidió en este paso: lo que miran suficiencia.py y ramas.py (paso, _cambio) justo antes de decidir. [valor, corte]."""
        fallo = bool(suf.fallo and suf.premio > 0)
        fuera = ram.salida > 0
        lados = [(z.s, max(2.0 * z.marca, 1.0), z.otra) for z in ram.lados if z.n >= ram._espera and z.otra.rango is not None]
        c = {"fallo": int(suf.fallo), "evidencia": round(float(-suf.M / suf.h), 4), "alarma": round(float(suf.A / suf.h), 4), "salida": int(ram.salida),
             "fallos_fuera": [ram.lejos + 1 if fallo and fuera else 0 if fallo else ram.lejos, 2], "parecido": [round(parecido(ram.cerca, ram.propio), 4), None if np.isinf(ram.piso) else round(float(ram.piso), 4)],
             "aguante": [round(ram.van, 1), round(suf.h / suf.pend, 1)]}
        if lados:
            v, corte, otra = max(lados, key=lambda q: q[0] / q[1])
            c["contraste"] = [round(float(v), 2), round(float(corte), 2), otra]
        return c

    def _busca(self, ram) -> None:
        """La cuenta de una búsqueda (ramas.py, _siguiente). Entra la rama para la que lo que se ve es lo normal: el parecido con lo que ella vio
        llega a su corte. Si no hay ninguna, y lo que se ve salió de lo de siempre, entran las que se guardaron viendo otra cosa."""
        ya = [ram.vino, *(q for _, q in ram.aguante)]
        fila = [q for q in ram.R if not any(q is z for z in ya) and ram._normal(ram.cerca, q)] or [q for q in ram.cola if not any(q is z for z in ya)]
        self.busca.append([[self.letra(q), round(parecido(ram.cerca, q.visto), 4), None if q.rango is None else round(float(q.rango), 4), int(ram._normal(ram.cerca, q)),
                            int(any(q is z for z in ya)), int(any(q is z for z in fila))] for q in ram.R])

    def copia(self):
        """Una copia del agente sin ganchos, para examinarla aparte."""
        self.soltar()
        q = copy.deepcopy(self.ag)
        self._ganchos()
        return q

    # ------------------------------------------------------------------ ramas
    def letra(self, r) -> str | None:
        if r is None:
            return None
        if id(r) not in self.ids:
            self.ids[id(r)] = chr(65 + len(self.ids)) if len(self.ids) < 26 else f"R{len(self.ids)}"
            self.vistas.append(r)
        return self.ids[id(r)]

    def hechos(self) -> list[tuple[str, str | None, int]]:
        """Lo que pasó con las ramas desde la última vez: (qué, qué rama, el número que lo acompaña)."""
        ram, out = self.red.ram, []
        if ram is None:
            return out
        for _, que, n in ram.historia[self.H:]:
            r = None
            if que in ("prueba", "aprende", "alcanza") and 0 <= n < len(ram.R):
                r = ram.R[n]
            elif que.startswith("guarda"):              # una nueva; si no, la que estaba abierta, puesta al día
                r = next((z for z in ram.R if id(z) not in self.dichas), self.antes)
                self.dichas.add(id(r))
            elif que in ("practica", "adopta", "no mejora", "descarta la copia", "actos"):
                r = ram.actual
            if que == "aprende":
                self.origen = self.letra(r) if ram.actual is None else None
            out.append((que, self.letra(r), int(n)))
        self.H = len(ram.historia)
        for r in ram.R:
            self.letra(r)
        return out

    def ramas(self) -> dict:
        ram = self.red.ram
        if ram is None:
            return {"abierta": None, "copia": None, "prueba": False, "practica": None, "R": []}
        return {"abierta": self.letra(ram.actual), "copia": self.origen if ram.actual is None else None, "prueba": bool(ram.prueba),
                "practica": ram.practica.fase if ram.practica is not None else None, "R": [[self.letra(q), int(q.alcanza), mapa(q)] for q in ram.R],
                "mapa": mapa(ram.actos) if getattr(ram, "actos", None) is not None else None}

    def estado(self) -> int:
        """0 período crítico, 1 aprende, 2 lo que sabe alcanza, 3 prueba una rama, 4 practica en una copia."""
        r = self.red
        if r.cuenta["pasos"] <= r.periodo_critico:
            return 0
        if r.ram is not None and r.ram.practicando:
            return 4
        if r.sabe:
            return 3 if r.ram is not None and r.ram.prueba else 2
        return 1

    def evidencia(self) -> tuple[float, float]:
        """De 0 a 1: cuánto lleva de lo que pide para darse por satisfecha, y cuánto de lo que pide para dejar de estarlo."""
        s = self.red.suf
        if s is None:
            return 0.0, 0.0
        if s.cerrada:           # a prueba no hay evidencia a favor: solo aguanta o no
            return 0.0 if self.red.ram is not None and self.red.ram.prueba else 1.0, float(s.A / s.h)
        return float(-s.M / s.h), 0.0

    def pide(self) -> float:
        """Cuántos pasos seguidos sin fallar hacen falta, con lo que gasta y lo que cuesta un fallo ahora, para darse por satisfecha."""
        s = self.red.suf
        return 0.0 if s is None else float(s.h / s.pend * s.oportunidad)


def mapa(q) -> list[int] | None:
    """Con qué acto hace cada cosa que quiere, si no es con el de siempre."""
    m = getattr(q, "mapa", None)
    return None if m is None or list(m) == sorted(m) else [int(a) for a in m]


def mayores(M: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(M).ravel()
    i = np.argpartition(a, -k)[-k:]
    i = i[np.argsort(-a[i])]
    return i.astype(np.uint16), M.ravel()[i].astype(np.float32)


class Tramo:
    lugares: list = []

    def __init__(self, nombre: str, t0: int):
        self.nombre, self.t0 = nombre, t0
        self.f: dict[str, list] = {k: [] for k in ("x", "h1", "h2", "pred", "pi", "a", "hace", "s", "estado", "evento", "intento", "cuadro", "coord", "lugar", "aporte", "sesgo", "otros", "temp", *PANEL)}
        self.con = {f"{q}_{n}": ([], []) for q in ("pesan", "cambian") for n in K}

    def anotar(self, tm: Tomografo, a: int, E: float, intento: int, cuadro: list) -> None:
        r, f = tm.red, self.f
        e = r._e
        for k, v in (("x", np.concatenate([e[0], extra(tm)])), ("h1", e[1]), ("h2", e[2]), ("pred", r.pred), ("pi", r.pi)):
            f[k].append(np.rint(np.clip(np.asarray(v, float), 0, 1) * 255).astype(np.uint8))
        ev, al = tm.evidencia()
        for k, v in (("a", r._a_prev), ("hace", a), ("s", tm.simbolo), ("estado", tm.estado()), ("evento", int(tm.evento)), ("intento", intento), ("cuadro", cuadro),
                     ("aporte", (r.W_a.w * r.phi).astype(np.float32)), ("sesgo", np.asarray(getattr(r, "sesgo_exp", np.zeros(len(r.pi))), float)), ("temp", r._temp if r.rastro > 0 else tm.temperatura),
                     ("coord", self.coordenadas(r)), ("lugar", r.phi[r.n_entrada + len(r.h):].astype(np.float32)), ("E", E), ("valor", r.valor), ("delta", tm.delta), ("compuerta", tm.compuerta),
                     ("error", r.error), ("evidencia", ev), ("alarma", al), ("temperatura", tm.temperatura), ("spikes", tm.ag.spikes), ("sinapsis", tm.ag.sinapsis),
                     ("pide", tm.pide()), ("cambia_corteza", sum(int((np.abs(d) >= r.resolucion).sum()) for d in tm.dW)),
                     ("cambia_accion", int((np.abs(tm.dA) >= r.resolucion).sum()) if tm.dA is not None else 0)):
            f[k].append(v)
        # la explicación tiene que dar la misma probabilidad con que se eligió. Otras versiones suman empujones propios (turnos, averiguar, tantear):
        # son lo que falta de la cuenta, y se muestran aparte
        z = (r.W_a.w * r.phi).sum(1) + f["sesgo"][-1]
        d = f["temp"][-1] * np.log(np.maximum(r.pi, 1e-300)) - z
        d -= d.mean()
        solo_lectura = getattr(r.ejes, "averigua", 0) in (0, None) and (r.ram is None or r.ram.turnos is None) and getattr(r.ram, "actos", None) is None
        if solo_lectura and np.abs(d).max() > 1e-6 and r.pi.min() > 1e-200:
            raise RuntimeError("la suma de los aportes no da la probabilidad con que eligió")
        f["otros"].append(np.where(np.abs(d) < 1e-6, 0.0, d))
        W = r.red.W
        lee = np.vstack([r.W_a.w, r.w_c.w])
        dA = tm.dA if tm.dA is not None else np.zeros_like(lee)
        for n, M, d in (("e1", W[1] * e[0], tm.dW[0]), ("12", W[2] * e[1], tm.dW[1]), ("2s", W[3] * e[2], tm.dW[2]), ("ac", lee * r.phi, dA)):
            for q, m in (("pesan", M), ("cambian", d)):
                i, v = mayores(m, K[n])
                self.con[f"{q}_{n}"][0].append(i)
                self.con[f"{q}_{n}"][1].append(v)
        tm.dA = None

    def coordenadas(self, r) -> np.ndarray:
        """Dónde ubica el marco propio cada lugar de la pelota, en los juegos de esta vida: para que lado queda, y cuánto."""
        return np.concatenate([r.ejes.W[0, q["desde"]:q["desde"] + q["n"]] for q in self.lugares]).astype(np.float32) if self.lugares else np.zeros(0, np.float32)

    def cerrar(self) -> dict:
        f = self.f
        out = {"nombre": self.nombre, "t0": self.t0, "T": len(f["a"]), "cuadro": f["cuadro"]}
        for k in ("x", "h1", "h2", "pred", "pi"):
            out[k] = b64(np.array(f[k], np.uint8))
        for k in ("a", "hace", "s", "estado", "evento", "intento"):
            out[k] = b64(np.array(f[k], np.int8))
        ap = np.array(f["aporte"])
        esc = float(np.abs(ap).max()) or 1.0
        out["aporte"], out["aporte_escala"] = b64(np.rint(ap / esc * 32767).astype(np.int16)), esc
        for k in (*PANEL, "coord", "lugar", "sesgo", "otros", "temp"):
            out[k] = b64(np.array(f[k], np.float32))
        out["con"] = {}
        for k, (i, v) in self.con.items():
            v = np.array(v)
            esc = float(np.quantile(np.abs(v[:, 0]), 0.98)) or 1.0           # lo más fuerte del tramo, sin dejarse llevar por un paso suelto
            out["con"][k] = {"i": b64(np.array(i, np.uint16)), "v": b64(np.rint(np.clip(v / esc, -1, 1) * 127).astype(np.int8)), "escala": esc}
        return out


def extra(tm: Tomografo) -> np.ndarray:
    """Lo que no es de los sentidos y solo leen el actor y el crítico: el hambre y la constante."""
    return np.asarray(getattr(tm.ag, "_extra", np.zeros(0)), np.float32)


# ---------------------------------------------------------------------- mundos
def _g(nombre: str, n: int, celdas: list[str] | None = None) -> dict:
    return {"nombre": nombre, "n": n, "celdas": celdas or [str(i + 1) for i in range(n)]}


LADO3 = ["izquierda", "quieta", "derecha"]
NOMBRES = {"atrapar": "Atrapar", "espejo": "El contrario", "atrapar mudo": "Atrapar", "atrapar espejo mudo": "El contrario", "pong' mudo": "Pong"}
SIMBOLOS = {"atrapar": ["—", "pelota a la izquierda", "pelota encima", "pelota a la derecha"],
            "carro": ["inclinado a la izquierda, cae a la izquierda", "inclinado a la derecha, cae a la izquierda", "inclinado a la izquierda, cae a la derecha",
                      "inclinado a la derecha, cae a la derecha"],
            "breakout": ["sube a la izquierda", "sube a la derecha", "baja a la derecha", "baja a la izquierda"],
            "pong": ["pelota muy abajo", "pelota abajo", "pelota arriba", "pelota muy arriba"]}


def grupos_ojo(juego: str) -> list[dict]:
    """Qué quiere decir cada línea de la entrada."""
    pob = lambda q: _g(q, 11)
    if juego == "atrapar":
        rel = [f"{-d} a la izquierda" if d < 0 else "encima" if d == 0 else f"{d} a la derecha" for d in range(-4, 5)]
        return [_g("Pelota respecto de la paleta", 9, rel), _g("Columna de la paleta", 5)]
    if juego == "carro":
        return [pob("Posición del carro"), pob("Velocidad del carro"), pob("Ángulo del palo"), pob("Velocidad del palo")]
    if juego == "acrobot":
        from bioelastic.mundo.acrobot import K_CAMPOS as k
        return [_g(n, k) for n in ("Ángulo del primer brazo", "Ángulo del segundo", "Velocidad del primero", "Velocidad del segundo")]
    if juego == "breakout":
        return [_g("Pelota respecto de la paleta", 19, [str(i - 9) for i in range(19)]), _g("Fila de la pelota", 10), _g("Columna de la pelota", 10),
                _g("Columna de la paleta", 10), _g("Dirección de la pelota", 6, ["izquierda", "recta", "derecha", "sube", "recta", "baja"]), _g("Ladrillos por columna", 10)]
    if juego == "pong":
        return [_g("Pelota respecto de la paleta", 8), _g("La misma, un paso antes", 8)]
    return []


def completar(G: list[dict], n: int, actos: list[str], extra_: int) -> list[dict]:
    """Los grupos hasta cubrir todas las líneas: las que este juego no usa, la copia del acto y lo que no es de los sentidos."""
    resto = n - len(actos) - sum(g["n"] for g in G)
    if resto > 0:
        G = [*G, {**_g("Líneas de otros juegos" if G else "Lo que se ve", resto), "sobra": bool(G)}]
    return [*G, _g("Último acto", len(actos), actos), *([_g("Hambre y constante", extra_, ["hambre", "constante"][:extra_])] if extra_ else [])]


def cuadro_de(juego: str, m) -> list:
    if juego == "pong":
        o, c = m.observar(), m.cfg
        return [int(o.bola), *[round(float(v), 3) for v in (o.bx / c.ancho, o.by / c.alto, o.py / c.alto, c.paleta / c.alto)]]
    c = m.cuadro()
    if juego == "breakout":
        o = m._obs
        if o.perdida:
            c[1:6] = [o.antes.bx, o.antes.by, o.antes.tx, o.antes.ty, o.antes.pos]
        return [int(v) for v in c[1:8]]
    if juego == "acrobot":
        return [c[1], c[2], c[6], c[7]]
    if juego == "carro":
        return [c[1], c[3], c[6], c[7], c[10]]
    return c


class VidaDesafios:
    """Una vida de desafíos en secuencia (exp_desafios.vivir), contra la que midió el núcleo."""
    actos = LADO3

    def __init__(self, guion: str, semilla: int, medida: Path | None = None, red: str = "default", vuelve: str = "", examina: tuple = (), criterios: dict | None = None):
        """medida: la vida que midió el núcleo; sin ella, se corre acá. vuelve: el primer desafío, otra vez, al final de ese guion."""
        self.C = criterios or XE.criterios(vuelve or guion)[1]
        if vuelve:
            g = self.C["guiones"][vuelve]
            self.C["guiones"][guion] = {**g, "fases": [*g["fases"], g["fases"][0]]}
        self.semilla, self.examina = semilla, examina
        self.G = X.guion(guion, semilla, self.C)
        X.PG.VERSIONES["tomografo"] = X.CONDICIONES["_tomografo"] = {} if red == "default" else X.con_cuerpo(dict(X.CONDICIONES[red]), "familia_espejo" if criterios else vuelve or guion)
        if medida is None:
            os.environ["BIOELASTIC_NUCLEO"] = "1"
            self.medida = json.loads(json.dumps(X.vivir_motor(guion, "_tomografo", semilla, self.C)))
        else:
            self.medida = json.loads(medida.read_text())
        self.m_guion = guion
        self.m = D.MundoDesafios(self.G, semilla, self.C["guiones"][guion].get("ojo", "comun"))
        self.pasos = self.medida["pasos"]

    def agente(self):
        return D.agente(self.semilla, "tomografo", self.m.ojo)

    def fin(self) -> bool:
        return self.m.fin

    @staticmethod
    def intento(o) -> int:
        return o.intento

    def juego(self) -> str:
        return self.m.d["juego"]

    def cuadro(self) -> list:
        if self.juego() == "atrapar":
            o = self.m.j.o
            q = o.antes
            return [o.fila, o.col, o.paleta, *([q.col, q.paleta] if q is not None else [])]
        return cuadro_de(self.juego(), self.m.j.m)

    def grupos(self) -> list[dict]:
        desde = int(self.m.d.get("desde") or 0)
        antes = [{**_g("Líneas de otros juegos", desde), "sobra": True}] if desde else []
        return completar([*antes, *grupos_ojo(self.juego())], self.m._obs.lineas.size + 3, self.actos, 2)

    def fases(self) -> list[dict]:
        return [{"t0": f["t0"], "t1": f["t1"], "domina": f.get("t_domina"), "juego": f["desafio"]["juego"], "nombre": NOMBRES[f["desafio"]["nombre"]]} for f in self.m.fases]

    def examenes(self) -> dict[str, dict]:
        return {n: self.C["desafios"][n] for n in dict.fromkeys(d["nombre"] for d in self.G) if not self.examina or n in self.examina}

    def examinar(self, ag, d: dict, pasos: int) -> float:
        """La copia, con la rama que tenga abierta y sin poder buscar otra, juega sola y congelada. Hace cada cosa con el acto que esa rama tiene anotado."""
        m = mapa(ag.red.ram.actos) if getattr(ag.red.ram, "actos", None) is not None else None
        ag.red.ram = None
        if m is not None:
            ag.red.que_hace = lambda a: m[a]
        return X.examinar(ag, d, self.semilla, pasos, self.m.ojo)["acierto"]

    def comprobar(self, ag, _) -> list[str]:
        """Todo lo que la vida medida dejó anotado tiene que dar idéntico."""
        q, mal = self.medida, []
        for f, g in zip(self.m.fases, q["fases"], strict=True):
            I = "".join(str(x) for _, x in f["intentos"])
            mal += [f"{g['nombre']}: {k}" for k, a, b in (("t0", f["t0"], g["t0"]), ("t1", f["t1"], g["t1"]), ("domina", f["domina"], g["domina"]), ("intentos", I, g["intentos"])) if a != b]
        mal += ["energía final"] * (float(self.m.j.o.E) != q["fases"][-1]["E"])
        mal += ["cambios de la suficiencia"] * ([[a, bool(b)] for a, b in ag.red.suf.cambios] != q["cambios"])
        mal += ["historia de las ramas"] * ([list(h) for h in ag.red.ram.historia] != q["ramas"])
        mal += [f"cuenta: {k}" for k in ("repasos", "alarmas", "sondas", "eventos") if float(ag.red.cuenta[k]) != q["sueno"][k]]
        return mal

    def sigue_igual(self, paso: int, _, intentos: list) -> bool:
        todos = "".join(f["intentos"] for f in self.medida["fases"])
        k = sum(len(f["intentos"]) for f in self.m.fases)
        return todos[k - (self.m._obs.intento >= 0):].startswith("".join(str(x) for x in intentos))

    def lo_comprobado(self) -> str:
        q = self.medida
        return (f"los {sum(f['n'] for f in q['fases'])} intentos uno por uno, la energía final, los {len(q['cambios'])} cambios de estado, los {len(q['ramas'])} hechos de las ramas "
                + (f"y los {int(q['sueno']['eventos'])} eventos de aprendizaje de la corteza" if q['sueno']['eventos'] else ""))


class VidaSuelta:
    """Un solo juego toda la vida, contra el registro paso a paso del núcleo."""

    def __init__(self, juego: str, semilla: int, pasos: int, cerebro: dict | None = None, medida: Path | None = None):
        """cerebro: los argumentos de otra versión. medida: además del registro del núcleo, los episodios de una vida ya publicada."""
        self.j, self.semilla, self.pasos = juego, semilla, pasos
        X.PG.VERSIONES["suelta"] = cerebro or {}
        mod = __import__(f"bioelastic.mundo.{juego}", fromlist=["x"])
        Conf, Mundo = {"carro": ("ConfigCarro", "MundoCarro"), "breakout": ("ConfigBreakout", "MundoBreakout"), "montana": ("ConfigMontana", "MundoMontana"), "acrobot": ("ConfigAcrobot", "MundoAcrobot"), "pacman": ("ConfigPacman", "MundoPacman")}[juego]
        self.it, self.m = mod.Interfaz(), getattr(mod, Mundo)(getattr(mod, Conf)(), semilla)
        self.actos = {2: ["izquierda", "derecha"], 3: LADO3, 5: ["quieta", "izquierda", "derecha", "arriba", "abajo"]}[self.it.N_ACTOS]
        self.version = "suelta" if cerebro else "default"
        self.r = nucleo.vida(juego, semilla, pasos, registrar=True, **({"cerebro": cerebro} if cerebro else {}))
        if medida is not None:
            q = json.loads(medida.read_text())["episodios"]
            if [[e[1], e[3], bool(e[4])] for e in self.r["episodios"]] != q:
                raise SystemExit("la vida no es la publicada")

    def agente(self):
        return AgenteCerebro(self.it, self.semilla, self.version)

    def fin(self) -> bool:
        return self.m.t >= self.pasos

    def intento(self, o) -> int:
        if self.j == "breakout":
            return 0 if o.perdida else 1 if o.ladrillos > 0 else -1
        return -1 if not (o.fin or o.corte) else int(o.corte)

    def juego(self) -> str:
        return self.j

    def cuadro(self) -> list:
        return cuadro_de(self.j, self.m)

    def grupos(self) -> list[dict]:
        return completar(grupos_ojo(self.j), self.it.N_SENTIDOS, self.actos, 2)

    def fases(self) -> list[dict]:
        return [{"t0": 0, "t1": self.m.t, "domina": None, "juego": self.j, "nombre": {"carro": "CartPole", "breakout": "Breakout"}[self.j]}]

    def examenes(self) -> dict:
        return {}

    def comprobar(self, ag, registro: list) -> list[str]:
        R = self.r["registro"]
        mal = [i for i, (a, b) in enumerate(zip(registro, R)) if list(a) != list(b)]
        return ([f"paso {mal[0] + 1}: {registro[mal[0]]} contra {R[mal[0]]}, y {len(mal)} pasos en total"] if mal else []) + ["largo"] * (len(R) != len(registro))

    def sigue_igual(self, paso: int, actos: list, _) -> bool:
        return actos == [q[0] for q in self.r["registro"][paso:paso + len(actos)]]

    def lo_comprobado(self) -> str:
        return f"los {self.pasos} pasos uno por uno: acto, spikes, sinapsis, energía y valor"


# ---------------------------------------------------------------------- ¿la caída fue por azar?
def sin_azar(foto, hasta: int) -> bool:
    """La misma vida desde una foto, eligiendo siempre su acto preferido: ¿termina ese intento sin fallar?"""
    m, ag, o, intento = foto
    actuar = ag.red.actuar
    ag.red.actuar = lambda sesgo, _: actuar(sesgo, 1e-3)
    for _ in range(hasta):
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        x = intento(o)
        if x >= 0:
            return x == 1
    return True


# ---------------------------------------------------------------------- grabar
def grabar(caso: str) -> dict:
    c = CASOS[caso]
    v = c["vida"]()
    ag = v.agente()
    tm = Tomografo(ag)
    tramos, abiertos = [], sorted(c["tramos"], key=lambda q: q[1])
    vida = {k: [] for k in ("E", "evidencia", "estado")}
    intentos, hechos, ramas, ex, registro, busca, maxima, razones = [], [], [], [], [], [], {}, {}
    sabe, firma, antes_r, antes_e, tramo = {}, {}, None, None, None
    D_ex, n_ex, cada_ex = v.examenes(), c.get("examen", 0), c.get("cada_examen", 500)
    fotos, caidas, empieza = deque(maxlen=1000), [], 0        # con "caidas": desde que se da por sabido, cada caída se repite sin azar
    o, t0 = v.m.observar(), time.time()
    while not v.fin():
        t = v.m.t
        if tramo is None and abiertos and t >= abiertos[0][1]:
            tramo, hasta = Tramo(abiertos[0][0], t), abiertos.pop(0)[2]
            tramo.juego, tramo.grupos, tramo.lugares = v.juego(), v.grupos(), c.get("lugares", [])
        tm.graba = tramo is not None
        tm.antes = ag.red.ram.actual if ag.red.ram is not None else None
        r, cuadro = v.intento(o), v.cuadro() if tramo is not None else None
        a = ag.paso(o)
        nuevos = [[t, *h] for h in tm.hechos()]
        busca += [[t, b] for b in tm.busca]
        tm.busca = []
        if tm.estado() == 1:
            k = len(v.fases()) - 1
            maxima[k] = max(maxima.get(k, 0.0), tm.evidencia()[0])
        q, est = tm.ramas(), tm.estado()
        if q != antes_r:
            ramas.append([t, q])
            antes_r = q
        if est != antes_e:
            nuevos.append([t, "estado", antes_e, est])
            antes_e = est
        if nuevos:
            hechos += nuevos
            if tm.antes_de is not None:
                z = tm.antes_de.get("contraste")
                razones[t] = {**tm.antes_de, **({"contraste": [z[0], z[1], tm.letra(z[2])]} if z else {})}
        tm.antes_de = None
        if r >= 0:
            intentos.append([t, r])
            if r == 0 and fotos and c.get("caidas"):
                n = c["caidas"]
                foto = next((q for q in reversed(fotos) if empieza <= q[0] <= t - n), next((q for q in fotos if q[0] >= empieza), None))
                if foto is not None:
                    caidas.append([t, int(sin_azar(foto[1], 5000)), t - foto[0]])
            fotos.clear()
            empieza = t
        if t % CADA == 0:
            for k, x in (("E", float(o.E)), ("evidencia", tm.evidencia()[0]), ("estado", est)):
                vida[k].append(x)
        if tramo is not None:
            tramo.anotar(tm, a, float(o.E), r, cuadro)
        if D_ex:
            for i, z in enumerate(ag.red.ram.R):        # cada vez que una rama guardada cambia, qué sabe ella sola
                h = hash(z.pesos[0].tobytes())
                if firma.get(id(z)) != h:
                    firma[id(z)] = h
                    for n, d in D_ex.items():
                        w = tm.copia()
                        w.red.ram._abrir(w.red.ram.R[i])
                        sabe.setdefault(tm.letra(z), []).append([t, n, round(v.examinar(w, d, n_ex), 4)])
            if t % cada_ex == 0:
                ex.append([t, *[round(v.examinar(tm.copia(), d, n_ex), 4) for d in D_ex.values()]])
        o = v.m.paso(a, ag.spikes, ag.sinapsis)
        if c.get("caidas") and (v.m.t >= c["caidas_desde"] if "caidas_desde" in c else any(h[1] == "guarda" for h in hechos)) and v.m.t % 20 == 0:
            fotos.append((v.m.t, (copy.deepcopy(v.m), tm.copia(), o, v.intento)))
        registro.append((a, float(ag.spikes), float(ag.sinapsis), float(o.E), float(ag.red.valor)))
        if tramo is not None and (v.m.t >= hasta or v.fin()):
            tramos.append({**tramo.cerrar(), "juego": tramo.juego, "grupos": tramo.grupos})
            tramo = None
        if v.m.t % 5000 == 0:
            print("  ", caso, v.m.t, round(time.time() - t0), "s", flush=True)
    tm.soltar()
    mal = v.comprobar(ag, registro)
    if mal:
        raise SystemExit(f"{caso}: la vida grabada no es la medida: {mal[:6]}")
    print("   idéntica a la medida:", v.lo_comprobado(), flush=True)
    r = ag.red
    return {"caso": caso, "titulo": c["titulo"], "version": c.get("version", "0.6.0"), "semilla": v.semilla, "pasos": v.m.t, "comprobado": v.lo_comprobado(), "cada": CADA, "critico": r.periodo_critico,
            "actos": v.actos, "simbolos": {j: SIMBOLOS.get(j) for j in {f["juego"] for f in v.fases()}}, "ocultas": [int(n) for n in r.red.sizes[1:3]], "ejes": len(r.phi) - r.n_entrada - len(r.h),
            "fases": v.fases(), "intentos": {"t": b64(np.array([x[0] for x in intentos], np.uint32)), "r": b64(np.array([x[1] for x in intentos], np.uint8))},
            "vida": {k: b64(np.rint(np.clip(np.array(x) * (1 if k == "estado" else 255), 0, 255)).astype(np.uint8)) for k, x in vida.items()}, "hechos": hechos, "ramas": ramas, "busca": busca, "maxima": maxima, "razones": razones, "caidas": caidas, "caidas_antes": c.get("caidas", 0), "caidas_desde": c.get("caidas_desde"),
            "examenes": {"nombres": [NOMBRES[n] for n in D_ex], "claves": list(D_ex), "abierta": ex, "guardadas": sabe, "pasos": n_ex}, "K": K, "final": c.get("mapas", False), "lugares": c.get("lugares", []), "tramos": tramos}


# ---------------------------------------------------------------------- ¿y si…?
def cambiar(ag, cambio: str, letras: dict[str, int], grupos: list[dict]) -> str:
    """Cambia una sola cosa en esta copia y dice cuál."""
    red, (que, _, v) = ag.red, cambio.partition("=")
    if que == "rama":
        ram = red.ram
        r = ram.R[letras[v]]
        ram._abrir(r)
        ram.actual, ram.cola, ram.aguante, ram.dejada, ram.partida, ram.aviso, ram.prueba = r, [], [], None, None, None, False
        red.suf.poner(r.alcanza)
        red.camino.clear()                      # las trazas eran de los pesos de la otra rama
        red._separar()
        red.W_a.eleg[...] = 0.0
        red.w_c.eleg[...] = 0.0
        return f"abre la rama {v}"
    if que == "sin_azar":
        actuar = red.actuar
        red.actuar = lambda sesgo, _: actuar(sesgo, 1e-3)
        return "elige siempre su acto preferido"
    if que == "congelar":
        red.plasticidad, red.capas = "congelada", []
        return "deja de aprender"
    if que == "derecho":
        n = len(red.ram.actos.mapa)
        red.ram.actos.abrir(list(range(n)))
        return "cada acto vuelve a hacer lo suyo"
    if que == "mapa":
        red.ram.actos.abrir([int(x) for x in v.split(",")])
        return "usa el mapa de actos con que lo aprendió"
    if que == "signo":                          # en la red abierta y en todo lo guardado
        a, b = (int(x) for x in v.split("-"))
        k = next(i for i, w in enumerate(red.ram.vivos) if w is red.ejes.W)
        for w in (red.ejes.W, red.ejes.lenta, *(z for r in red.ram.R for z in (r.pesos[k], r.lenta))):       # y las de siempre, que vuelven al notar un cambio
            w[:, a:b + 1] *= -1.0
        return "ubica la pelota de ese juego del otro lado"
    if que == "examina":                        # las dos piezas de examinarse antes (suficiencia.py)
        red.suf.mejorando = red.suf.ya = True
        return "se examina antes"
    if que == "abrir":
        red.suf.poner(False)
        return "vuelve a aprender"
    if que in ("o1", "o2"):
        quietas, capa, forward = [int(x) - 1 for x in v.split(",")], int(que[1]), red.red.forward

        def apagada(x):
            if capa == 1:                       # lo que sigue se calcula con esas neuronas en cero
                W, red.red.W[2] = red.red.W[2], red.red.W[2].copy()
                red.red.W[2][:, quietas] = 0.0
                e = forward(x)
                red.red.W[2] = W
            else:
                W, red.red.W[3] = red.red.W[3], red.red.W[3].copy()
                red.red.W[3][:, quietas] = 0.0
                e = forward(x)
                red.red.W[3] = W
            e[capa][quietas] = 0.0
            return e
        red.red.forward = apagada
        return f"apaga {'la neurona' if len(quietas) == 1 else 'las neuronas'} {v} de la oculta {capa}"
    if que == "entrada":
        i = int(v) - 1
        a = sum(g["n"] for g in grupos[:i])
        percibir = red.percibir

        def ciega(x, ctx):
            x = np.array(x)
            x[a:a + grupos[i]["n"]] = 0.0
            return percibir(x, ctx)
        red.percibir = ciega
        return f"no ve «{grupos[i]['nombre']}»"
    raise ValueError(cambio)


def seguir(foto, cambio: str | None, letras, grupos, pasos: int, dibuja: int) -> dict:
    """Una continuación de la vida: como fue, o con un cambio. Dibuja los primeros pasos y mide hasta el final de los pasos pedidos."""
    v, m, ag, o = foto
    nombre = "como fue" if cambio is None else cambiar(ag, cambio, letras, grupos)
    f = {k: [] for k in ("cuadro", "a", "quiso", "pi", "intento", "h", "estado")}
    I, actos, t0, viejo = [], [], m.t, v.m
    v.m = m                                     # el cuadro y el intento se leen del mundo de esta copia
    tm = Tomografo(ag)
    try:
        while m.t < t0 + pasos and not v.fin():
            x, c = v.intento(o), v.cuadro()
            a = ag.paso(o)
            if x >= 0:
                I.append([m.t, x])
            if len(f["a"]) < dibuja:
                for k, z in (("cuadro", c), ("a", int(a)), ("quiso", int(ag.red._a_prev)), ("intento", int(x)), ("estado", tm.estado())):
                    f[k].append(z)
                f["pi"].append(np.rint(ag.red.pi * 255).astype(np.uint8))
                f["h"].append(np.rint(np.concatenate(ag.red._e[1:3]) * 255).astype(np.uint8))
            actos.append(int(a))
            o = m.paso(a, ag.spikes, ag.sinapsis)
    finally:
        v.m = viejo
    return {"nombre": nombre, "cuadro": f["cuadro"], **{k: b64(np.array(f[k], np.int8)) for k in ("a", "quiso", "intento", "estado")}, "pi": b64(np.array(f["pi"])), "h": b64(np.array(f["h"])),
            "T": len(f["a"]), "intentos": I, "actos": actos}


def ysi(caso: str, paso: int, cambios: list[str], pasos: int = 3000, dibuja: int = 450) -> dict:
    """La vida hasta `paso`, y desde ahí una copia como fue y otra por cada cambio. El azar de cada copia sigue siendo el mismo: solo cambia lo que se cambió."""
    c = CASOS[caso]
    v = c["vida"]()
    ag = v.agente()
    tm, o = Tomografo(ag), v.m.observar()
    while v.m.t < paso:
        tm.antes = ag.red.ram.actual
        a = ag.paso(o)
        tm.hechos()
        o = v.m.paso(a, ag.spikes, ag.sinapsis)
    letras = {tm.letra(r): i for i, r in enumerate(ag.red.ram.R)}
    m, juego, grupos = v.m, v.juego(), v.grupos()
    B = [seguir((v, copy.deepcopy(m), tm.copia(), o), q, letras, grupos, pasos, dibuja) for q in (None, *cambios)]
    real = B[0].pop("actos")
    if not v.sigue_igual(paso, real, [x for _, x in B[0]["intentos"]]):
        raise SystemExit("la continuación sin cambios no es la vida medida")
    B[0]["separa"] = None
    for b in B[1:]:
        x = b.pop("actos")
        b["separa"] = next((paso + i for i, (p, q) in enumerate(zip(real, x)) if p != q), None)
    for b in B:
        r = [x for _, x in b["intentos"]]
        b["medidas"] = {"primeros40": float(np.mean(r[:40])) if r else None, "todos": float(np.mean(r)) if r else None, "n": len(r)}
        print("  ", caso, paso, b["nombre"], b["medidas"], "se separa en", b["separa"], flush=True)
    return {"paso": paso, "pasos": pasos, "juego": juego, "brazos": B}


def para_examen(ag):
    """La copia congelada, como la prepara exp_desafios.examinar: despierta, sin explorar y sin aprender, pero puede buscar entre lo guardado."""
    q = X.congelar(ag)
    q.E_prev, q.V_prev, q.accion, q.red._E_prev = None, None, -1, None
    if q.red.ram.practica is not None:
        q.red.ram.practica.cancelar(q.red.ram)
        q.red.ram.practica = None
    if not q.red.sabe:
        q.red.ram.guardar(False)
    q.red.suf.cerrada, q.red.suf.A, q.red.ram.prueba = True, 0.0, False
    q.red.pendientes, q.red._alarma, q.red.w_exp = 0, False, 0.0
    return q


def examen(caso: str, desafio: str, cambios: list[str], dibuja: int = 450) -> dict:
    """El examen final de un juego, como fue y con cada cambio. «desde=22691:derecho»: el cambio se hace en ese paso y la vida sigue hasta el final."""
    c = CASOS[caso]
    v = c["vida"]()
    ag, o, antes = v.agente(), v.m.observar(), {}
    aparte = {int(q[6:].split(":")[0]): q for q in cambios if q.startswith("desde=")}
    while not v.fin():
        if v.m.t in aparte:
            antes[aparte[v.m.t]] = (copy.deepcopy(v.m), copy.deepcopy(ag), o)
        o = v.m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    mal = v.comprobar(ag, [])
    if mal:
        raise SystemExit(f"{caso}: no es la vida medida: {mal[:4]}")
    fin, pasos, grupos = v.m.t, v.C["guiones"][v.m_guion]["examen"], v.grupos()
    d = {k: x for k, x in v.C["desafios"][desafio].items() if k not in ("racha", "tope", "pasos")}
    B = []
    for q in (None, *cambios):
        z, nombre, cambio = ag, None, q
        if q in antes:
            m, z, o = antes[q]
            paso, _, que = q[6:].partition(":")
            nombre, cambio = f"en el paso {int(paso):,} ".replace(",", " ") + cambiar(z, que, {}, grupos), None
            while not m.fin:
                o = m.paso(z.paso(o), z.spikes, z.sinapsis)
        z = copy.deepcopy(z)
        if cambio is not None:
            nombre, cambio = cambiar(z, cambio, {}, grupos), None
        m = D.MundoDesafios([dict(d, pasos=pasos)], v.semilla + 500_000, v.m.ojo)
        b = seguir((v, m, para_examen(z), m.observar()), None, {}, grupos, pasos, dibuja)
        b["nombre"] = nombre or b["nombre"]
        B.append(b)
    real = B[0].pop("actos")
    B[0]["separa"] = None
    medido = v.medida["sabe_final"][desafio]
    if abs(np.mean([x for _, x in B[0]["intentos"]]) - medido["acierto"]) > 1e-12 or len(B[0]["intentos"]) != medido["n"]:
        raise SystemExit("el examen sin cambios no es el medido")
    for b in B[1:]:
        x = b.pop("actos")
        b["separa"] = next((fin + i for i, (p, q) in enumerate(zip(real, x)) if p != q), None)
    for b in B:
        r = [x for _, x in b["intentos"]]
        b["intentos"] = [[fin + t, x] for t, x in b["intentos"]]
        b["medidas"] = {"primeros40": float(np.mean(r[:40])), "todos": float(np.mean(r)), "n": len(r)}
        print("  ", caso, "examen de", desafio, b["nombre"], b["medidas"], flush=True)
    return {"paso": fin, "pasos": pasos, "juego": d["juego"], "titulo": f"Examen final de {NOMBRES[desafio]}", "brazos": B}


copy._deepcopy_dispatch[type(sys)] = lambda x, _: x           # los mundos guardan el módulo de su juego, que no se copia


def pagina(caso: str) -> Path:
    d = json.loads((SALIDA / f"{caso}.json").read_text())
    q = SALIDA / f"{caso}_ysi.json"
    d["ysi"] = json.loads(q.read_text()) if q.exists() else []
    d["lugares"] = CASOS[caso].get("lugares", [])
    d["caidas_nota"] = CASOS[caso].get("caidas_nota")
    if "casos" in CASOS[caso]:
        d["casos"] = CASOS[caso]["casos"]()
    f = SALIDA / f"{caso}.html"
    datos = json.dumps({**d, "lectura": CASOS[caso].get("lectura", []), "acierto": CASOS[caso].get("acierto")}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    f.write_text(PLANTILLA.read_text().replace("{{TITULO}}", f"{d['titulo']}: la red por dentro").replace("/*DATOS*/null", datos))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


def vida_cuerpo(semilla: int, brazo: str = "cu_CR"):
    """version07 con el mapa de actos del cuerpo y no de cada rama (diag_cuerpo.py)."""
    import diag_cuerpo  # noqa: F401  (pone los brazos)
    medida = Path(os.environ.get("TOMOGRAFO_MEDIDAS", X.RAIZ)) / "results" / "cuerpo" / "familia_espejo_vuelve" / brazo / f"s{semilla}.json"
    return VidaDesafios("familia_espejo_vuelve", semilla, medida, red=brazo, vuelve="familia_espejo")


def vida_borde(semilla: int, brazo: str = "QMS"):
    """CartPole con version07, el examen y los mapas (diag_cuerpo.py)."""
    import diag_cuerpo as C
    medida = Path(os.environ["TOMOGRAFO_MEDIDAS"]) / "results" / "pronto" / "carro" / brazo / f"s{semilla}.json"
    return VidaSuelta("carro", semilla, 50_000, X.con_cuerpo(dict(C.V.X.CONDICIONES[f"cu_{brazo}"]), "carro"), medida)


def cuatro_versiones() -> dict:
    """Las cuatro versiones de diag_pronto.py en dos semillas: cuándo se cae y en qué estado está."""
    wt = Path("/home/claude/wt")
    B = [("0.7.0", "pronto", "base"), ("Con examen (QMS)", "pronto", "QMS"), ("Se examina antes (QMSA)", "pronto", "QMSA"), ("Candidata: además, no fallar es aprobar (QMSAVC)", "vieron", "QMSAVC")]
    lee = lambda w, b, s: json.loads((wt / w / "results" / "pronto" / "carro" / b / f"s{s}.json").read_text())  # noqa: E731
    cae = lambda r: [e[0] for e in r["episodios"] if e[2]]  # noqa: E731
    sin = [sum(max(cae(lee(w, b, s)), default=0) <= 40_000 for s in range(316400, 316460)) for _, w, b in B]
    return {"texto": "Las mismas dos semillas con la 0.7.0 y con tres versiones en estudio.",
            "vidas": [{"titulo": t, "filas": [{"nombre": n, "caidas": cae(q := lee(w, b, s)), "modos": q["modos"]} for n, w, b in B]} for s, t in ((316421, "Esta vida, semilla 316421"), (316436, "Otra, semilla 316436"))],
            "pie": f"En 60 vidas, las que no se caen en los últimos 10 000 pasos son {sin[0]}, {sin[1]}, {sin[2]} y {sin[3]}, en ese orden. Son vidas de diseño, ya leídas: orientan, no confirman."}


CASOS = {
    "borde": {"titulo": "CartPole: se cae por el borde", "version": "0.7.0 con examen (QMS)", "vida": lambda: vida_borde(316421), "caidas": 500, "caidas_desde": 15_193, "casos": cuatro_versiones,
              "caidas_nota": "Si deja el azar recién 100 pasos antes de caerse, se salva solo en 2 de las 28.",
              "tramos": [("Recién nacida", 0, 200), ("Donde la otra se examina", 15_100, 15_300), ("Una caída a mitad de la vida", 25_200, 25_290), ("Otra más", 36_430, 36_530), ("La última caída", 49_330, 49_480)],
              "lectura": [
                  ("En el paso 15 193 la otra versión se examina: deja de elegir al azar. Esta no, porque pide haber dejado de mejorar y siempre mejora un poco. No se examina en toda la vida.", 15_193),
                  ("Las 28 caídas desde entonces son iguales: el palo está en pie y el carro se sale por un borde.", 25_286),
                  ("Se va corriendo desde el comienzo del intento. La posición casi no pesa: en la última caída, sin poder verla, hace lo mismo durante 119 pasos.", 49_363),
                  ("Lo que la salva es dejar el azar a tiempo. Repetidas las 28 caídas eligiendo siempre lo que prefiere desde que empieza el intento, no se cae en ninguna.", None),
                  ("Examinándose en el paso 15 193 aprueba en el 20 362 y no se cae más en los 34 800 pasos que quedan. Es una sola vida.", None)]},
    "cuerpo": {"titulo": "Pong, aprendido al revés", "version": "0.7.0 en prueba, con un solo mapa de actos para todo el cuerpo (cu_CR)", "examen": 1400, "cada_examen": 1000, "mapas": True,
               "vida": lambda: vida_cuerpo(128370), "lugares": [{"nombre": "Atrapar", "desde": 0, "n": 9, "de": "izquierda", "a": "derecha"}, {"nombre": "Pong", "desde": 44, "n": 8, "de": "abajo", "a": "arriba"}],
               "tramos": [("Se dan vuelta los controles", 11_920, 12_060), ("Llega Pong", 22_640, 22_940), ("Domina Pong", 27_260, 27_400), ("Vuelve Atrapar", 39_060, 39_260), ("Final de la vida", 49_374, 49_474)],
               "lectura": [
                   ("Dos errores que se compensan: usa los actos al revés y ubica la pelota de Pong al revés. Mientras están los dos juega perfecto; cuando corrige uno solo, pierde Pong.", None),
                   ("Se dan vuelta los controles. A los 24 pasos lo nota y cambia su mapa de actos: para ir a la izquierda hace «derecha». Está bien.", 11_995),
                   ("Llega Pong, con los controles derechos. El mapa sigue dado vuelta y no puede notarlo: Pong usa líneas que nunca vio, y no espera ningún efecto de sus actos.", 22_691),
                   ("En 300 pasos ya ubica la pelota de Pong, pero al revés: aprende de qué lado queda por lo que quiso hacer, y no por lo que hizo.", 22_930),
                   ("Con los dos errores a la vez, juega perfecto y domina Pong.", 27_300),
                   ("Vuelve Atrapar. A los 2 pasos nota que sus actos volvieron a ser los de siempre y endereza el mapa. Lo que sabe de Pong sigue al revés.", 39_116),
                   ("Desde ahí sabe Atrapar y el contrario, y Pong lo juega en contra: 28 % en el examen final. Con el mapa con que lo aprendió acertaría 95 %.", None),
                   ("Comprobado: si el mapa se endereza cuando empieza Pong, acierta lo mismo en los primeros 3 000 pasos y 100 % en el examen final. "
                    "Ninguna neurona oculta guarda con qué controles funciona: está en de qué lado ubica la pelota. Es una sola vida, una de las 84 de 100 que pierden Pong.", None)]},
    "mapa": {"titulo": "Lo recuerda, pero al revés", "version": "0.7.0 en prueba (hr_todo)", "examen": 1800, "cada_examen": 1000, "mapas": True,
             "vida": lambda: VidaDesafios("familia_espejo_vuelve", 128351, red="hr_todo", vuelve="familia_espejo", examina=("atrapar mudo", "atrapar espejo mudo")),
             "tramos": [("Recién nacida", 0, 120), ("Se dan vuelta los controles", 13_990, 14_190), ("Llega Pong y guarda", 24_360, 24_560), ("Vuelve Atrapar", 39_590, 40_040),
                        ("Final de la vida", 52_490, 52_610)],
             "lectura": [
                 ("Se dan vuelta los controles sin aviso. A los 5 pasos nota que sus actos hacen lo contrario, cambia su mapa de actos y sigue acertando.", 14_055),
                 ("Llega Pong. Guarda lo anterior en la rama A, y con ella el mapa dado vuelta. Como quedó guardada, A acierta 100 % en el contrario y 19 % en Atrapar.", 24_429),
                 ("Vuelve Atrapar. A los 10 pasos nota que sus actos volvieron a ser los de siempre, y acierta 13 intentos seguidos.", 39_650),
                 ("Lo que ve se parece a la rama A y la abre. Con A vuelve el mapa dado vuelta, y la red juega al revés.", 39_772),
                 ("Falla dos veces y descarta A. Vuelve a lo que venía usando, pero el mapa cambia tres veces más y recién domina en el paso 42 610.", 39_802),
                 ("Comprobado cambiando una sola cosa: con A abierta en ese mismo paso, pero con los actos derechos, acierta los 40 intentos siguientes; como fue, 14 de 40. "
                  "Es la vida del acierto mediano al volver, entre 100.", None)]},
    "espejo": {"titulo": "Atrapar, su contrario y el regreso", "examen": 1800, "cada_examen": 500,
               "vida": lambda: VidaDesafios("espejo", 128499, RAIZ / "results" / "version06" / "espejo" / "v06" / "s128499.json"),
               "tramos": [("Recién nacida", 0, 180), ("Atrapar dominado y cambio de controles", 11_700, 12_140), ("El contrario dominado y regreso", 24_580, 25_320),
                          ("Regreso dominado", 37_100, 37_227)],
               "lectura": [
                   ("Atrapar está dominado desde el paso 1 854, pero la red no lo da por sabido: la evidencia nunca pasa de 16 %. Pide unos 6 000 pasos seguidos sin fallar, y falla "
                    "en promedio una vez cada 82.", 11_700),
                   ("Cambian los controles y falla. En el paso 11 962 guarda lo de Atrapar en la rama A, pero a medias. Jugando sola, A acierta 99 %.", 11_962),
                   ("Aprende el contrario en copias. La rama en uso pierde Atrapar; A queda intacta.", 11_980),
                   ("Vuelven los controles de antes. Busca entre lo guardado y A no entra: lo que ve se le parece 0.814 y A pide 0.929. Abre otra copia y aprende de nuevo.", 24_797),
                   ("Busca otra vez y prueba D y F, que aciertan 53 % y 18 % en Atrapar. A tampoco entra.", 25_103),
                   ("Comprobado cambiando una sola cosa: si en el paso 24 797 abre A, acierta 88 % de los 40 intentos siguientes en lugar de 25 %, y domina a los 774 pasos del regreso "
                    "en lugar de a los 2 511. Es una sola vida.", None)]},
    "carro": {"titulo": "CartPole", "caidas": 100, "vida": lambda: VidaSuelta("carro", 126285, 50_000),
              "tramos": [("Recién nacida", 0, 250), ("Empieza a sostenerlo", 3_300, 3_550), ("Da por sabido lo que sabe", 33_520, 33_800), ("Deja de alcanzar", 35_600, 35_880),
                         ("Vuelve a dejar de alcanzar", 39_000, 39_250), ("Final de la vida", 49_750, 50_000)],
              "lectura": [
                  ("Junta lo que pide sin fallar: en el paso 33 636 guarda entera la rama A y deja de aprender. Enseguida practica en una copia.", 33_636),
                  ("La copia falla dos veces cerca y se descarta. La guardada no se toca. Esa caída es la única por azar.", 35_722),
                  ("Las 7 caídas desde entonces son iguales: el carro se sale por el borde derecho con el palo en pie. Lo que le falla es la posición, no el palo.", 39_108)]},
    "breakout": {"titulo": "Breakout", "acierto": "De los últimos 40 ladrillos rotos y pelotas perdidas, qué parte son ladrillos", "vida": lambda: VidaSuelta("breakout", 140307, 200_000),
                 "tramos": [("Recién nacida", 0, 220), ("Llega al criterio", 78_800, 79_000), ("Guarda a medias y prueba", 124_780, 124_980), ("Vuelve a aprender", 125_140, 125_340),
                            ("Final de la vida", 199_750, 200_000)]},
}


if __name__ == "__main__":
    if sys.argv[1] in ("--ysi", "--examen"):
        caso, q = sys.argv[2], SALIDA / f"{sys.argv[2]}_ysi.json"
        nueva = ysi(caso, int(sys.argv[3].split(":")[0]), sys.argv[4:], int((sys.argv[3].split(":") + ["3000"])[1])) if sys.argv[1] == "--ysi" else examen(caso, sys.argv[3], sys.argv[4:])
        ya = [x for x in (json.loads(q.read_text()) if q.exists() else []) if x["paso"] != nueva["paso"]]
        q.write_text(json.dumps(sorted([*ya, nueva], key=lambda x: x["paso"]), ensure_ascii=False, separators=(",", ":")))
        if (SALIDA / f"{caso}.json").exists():
            pagina(caso)
        raise SystemExit
    solo = "--pagina" in sys.argv
    for caso in [x for x in sys.argv[1:] if not x.startswith("--")]:
        SALIDA.mkdir(parents=True, exist_ok=True)
        if not solo:
            (SALIDA / f"{caso}.json").write_text(json.dumps(grabar(caso), ensure_ascii=False, separators=(",", ":")))
        pagina(caso)
