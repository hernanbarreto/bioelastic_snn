"""El compresor: vivir con los sensores de un tren del metro de Oporto y decidir, cada 10 minutos, si seguir o avisar al taller. Datos reales.

MetroPT-3 (Davari, Veloso, Ribeiro y Gama 2021, UCI 791, CC BY 4.0): un compresor, del 1/2 al 1/9/2020, 15 sensores. En esos siete meses el taller informó
cuatro fallas, las cuatro fugas de aire. Cuatro no alcanzan para afirmar casi nada: por eso lo que se mide va siempre al lado de lo que daría avisar igual
de seguido en momentos cualquiera (`azar`).

Lo que se sabe y cuándo. Cada sensor se ve contra sus propios últimos 14 días, en la última ventana y en las últimas 2 horas: nada usa lo que viene después.
No hay etiquetas. Las fallas se conocen como en la vida: el informe llega cuando la falla terminó.

Qué pasa con lo que hace:
  seguir   el tren presta servicio y eso paga `pago` por ventana;
  avisar   el tren va al taller `revision` ventanas, sin servicio y sin cobrar. Al salir, si había una fuga, el taller lo dice y paga `hallazgo`. Hay fuga si
           avisó desde 48 horas antes del comienzo informado hasta 2 horas antes del final: dos horas son las que pidió el metro para poder sacarlo de la vía
           (Veloso et al. 2022). Que una revisión hecha dos días antes ya la habría encontrado es un supuesto, y favorece por igual a todos;
  la falla que nadie avisó a tiempo cuesta `rotura` cuando llega el informe.
Lo que pasó no cambia con lo que se haga: los sensores siguen como fueron. Las ventanas sin datos se saltean, y se ve que hubo un hueco.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

SEGUIR, AVISAR = 0, 1
N_ACTOS = 2
HORA, DIA = 6, 144
DATOS = Path("/home/claude/datos/compresor.npz")
T0 = datetime(2020, 2, 1)
# comienzo, final y reparación, del informe del taller. La reparación de la segunda dice 30/4, un mes antes de la falla: se lee 30/5. La primera no la dice: el final
FALLAS = (("2020-04-18 00:00", "2020-04-18 23:59", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00", "2020-05-30 12:00"),
          ("2020-06-05 10:00", "2020-06-07 14:30", "2020-06-08 16:00"), ("2020-07-15 14:30", "2020-07-15 19:00", "2020-07-16 00:00"))
ANTES, MARGEN = 2 * DIA, 2 * HORA           # desde cuándo vale avisar, y cuánto antes del final
CORTES = np.array([0.05, 0.5, 0.9, 0.99])
N_SENSORES = 6                              # trabajo, aceite, corriente, purga, menor presión del panel y arranques
DESDE = np.concatenate([[0], np.cumsum([5] * (2 * N_SENSORES) + [2, 2, 8, 2])]).astype(int)        # y presión baja, hueco, hora y si está en el taller
N_OJO = int(DESDE[-1])
N_SENTIDOS = N_OJO + N_ACTOS


@dataclass(frozen=True)
class ConfigCompresor:
    pago: float = 0.002
    revision: int = 6 * HORA
    hallazgo: float = 0.1
    rotura: float = 0.3
    E0: float = 0.5
    E_max: float = 0.7
    basal: float = 0.0004
    por_spike: float = 1.0e-6
    por_sinapsis: float = 4.0e-8


class Serie(NamedTuple):
    """Solo las ventanas con datos. En i: lo que se sabe al terminar la ventana i."""
    cuando: np.ndarray          # ventana de 10 minutos desde el 1/2/2020
    lineas: np.ndarray          # las que se encienden, sin la del taller
    puesto: np.ndarray          # del trabajo del compresor en las últimas 2 horas, en los últimos 14 días
    trabajo: np.ndarray         # parte de las últimas 2 horas en que comprimió
    fallas: tuple               # (comienzo, final, reparación) en ventanas


def ventana(fecha: str) -> int:
    return int((datetime.fromisoformat(fecha) - T0).total_seconds() // 600)


def _puesto(x: np.ndarray, n: int) -> np.ndarray:
    """Qué parte de los n valores anteriores, o de los que haya, es menor que x[i]; los empates valen medio. Con menos de un día, 0.5."""
    out = np.full(len(x), 0.5)
    for i in range(DIA, len(x)):
        v = x[max(0, i - n):i]
        out[i] = ((v < x[i]).sum() + 0.5 * (v == x[i]).sum()) / len(v)
    return out


def serie(filas: np.ndarray, media: np.ndarray, tp3_min: np.ndarray, arranques: np.ndarray, fallas=FALLAS) -> Serie:
    """De las ventanas de bajar_compresor.py. media: los 15 sensores, en su orden."""
    ok = np.flatnonzero(filas > 0)
    M = np.asarray(media, float)[ok]
    X = np.stack([1.0 - M[:, 7], M[:, 5], M[:, 6], M[:, 3], np.asarray(tp3_min, float)[ok], np.asarray(arranques, float)[ok]], 1)
    hueco = np.concatenate([[True], np.diff(ok) > 1])
    dos, baja = np.empty_like(X), np.zeros(len(ok), bool)
    for i in range(len(ok)):                # las últimas 2 horas de reloj: si hubo un hueco, menos ventanas
        j = np.searchsorted(ok, ok[i] - 2 * HORA, "right")
        dos[i] = X[j:i + 1].mean(0)
        baja[i] = M[j:i + 1, 11].max() > 0.0
    L, puesto = [], None
    for k, Y in enumerate((X, dos)):
        for s in range(N_SENSORES):
            q = _puesto(Y[:, s], 14 * DIA)
            puesto = q if (k, s) == (1, 0) else puesto
            L.append(DESDE[len(L)] + np.searchsorted(CORTES, q, "right"))
    b = DESDE[2 * N_SENSORES:]
    L += [b[0] + baja, b[1] + hueco, b[2] + (ok % DIA) // (3 * HORA)]
    return Serie(ok, np.stack(L, 1).astype(int), puesto, dos[:, 0], tuple(tuple(ventana(x) for x in f) for f in fallas))


def leer(archivo: Path = DATOS) -> Serie:
    with np.load(archivo) as z:
        return serie(z["filas"], z["media"], z["tp3_min"], z["arranques"])


class Obs(NamedTuple):
    lineas: np.ndarray
    E: float
    simbolo: int
    trabajo: float              # los leen las reglas
    puesto: float
    en_taller: bool
    r_juego: float              # lo que el mundo dio o quitó, sin el costo de vivir
    nuevo: bool = False
    fin: bool = False
    corte: bool = False
    antes: object = None


class MundoCompresor:
    def __init__(self, s: Serie, cfg: ConfigCompresor | None = None):
        self.s, self.cfg = s, cfg or ConfigCompresor()
        self.t, self.E, self.gasto, self.i = 0, float(self.cfg.E0), 0.0, 0
        self.taller, self.halla = 0, False      # ventanas que le quedan en el taller, y si va a encontrar algo
        self.avisos: list[int] = []             # cuándo, en ventanas de reloj
        self.informes = [f[1] for f in s.fallas]
        self.episodios: list[list] = []
        self._obs = self._mirar(0.0, True)

    @property
    def quedan(self) -> int:
        return len(self.s.cuando) - 1 - self.i

    def _mirar(self, r: float, nuevo: bool = False) -> Obs:
        s, i = self.s, self.i
        x = np.zeros(N_OJO)
        x[s.lineas[i]] = 1.0
        x[DESDE[-2] + int(self.taller > 0)] = 1.0
        return Obs(x, self.E, min(int(s.puesto[i] * 4), 3), float(s.trabajo[i]), float(s.puesto[i]), self.taller > 0, r, nuevo)

    def observar(self) -> Obs:
        return self._obs

    def paso(self, a: int, spikes: float = 0.0, sinapsis: float = 0.0) -> Obs:
        c, ya = self.cfg, int(self.s.cuando[self.i])
        r = 0.0
        if self.taller == 0 and int(a) == AVISAR:
            self.avisos.append(ya)
            self.taller = c.revision
            self.halla = any(i - ANTES <= ya <= f - MARGEN for i, f, _ in self.s.fallas)
        if self.taller > 0:
            self.taller -= 1
            r += c.hallazgo if self.taller == 0 and self.halla else 0.0
        else:
            r += c.pago
        self.i += 1
        va = int(self.s.cuando[self.i])
        for (i, f, _), cuando in zip(self.s.fallas, self.informes):
            if ya < cuando <= va and not any(i - ANTES <= q <= f - MARGEN for q in self.avisos):
                r -= c.rotura
        g = c.basal + c.por_spike * spikes + c.por_sinapsis * sinapsis
        self.gasto += g
        self.E = float(min(self.E - g + r, c.E_max))
        self.t += 1
        self._obs = self._mirar(r)
        return self._obs


class Interfaz:
    N_SENTIDOS, N_ACTOS, ACTO_REPOSO = N_SENTIDOS, N_ACTOS, SEGUIR
    OPUESTOS = ()                   # avisar no es lo contrario de seguir

    @staticmethod
    def codificar(o: Obs, accion_previa: int) -> np.ndarray:
        x = np.zeros(N_SENTIDOS)
        x[:N_OJO] = o.lineas
        if accion_previa >= 0:
            x[N_OJO + accion_previa] = 1.0
        return x

    @staticmethod
    def simbolo(o: Obs) -> int:
        return o.simbolo


# ---------------------------------------------------------------------- comparadores sin red
class _Regla:
    aprende = False
    spikes = sinapsis = 0


class Nunca(_Regla):
    def paso(self, o: Obs) -> int:
        return SEGUIR


class NoPara(_Regla):
    """La del que conoce la máquina: un compresor sano para. Avisa si en las últimas 2 horas comprimió más de la mitad del tiempo."""

    def __init__(self, tope: float = 0.5):
        self.tope = tope

    def paso(self, o: Obs) -> int:
        return AVISAR if o.trabajo > self.tope else SEGUIR


class Raro(_Regla):
    """La que no conoce la máquina: avisa si las últimas 2 horas de trabajo superan todo lo visto en los últimos 14 días."""

    def paso(self, o: Obs) -> int:
        return AVISAR if o.puesto >= 1.0 else SEGUIR


def vivir(agente, m: MundoCompresor, pasos: int | None = None) -> MundoCompresor:
    o = m.observar()
    for _ in range(m.quedan if pasos is None else min(pasos, m.quedan)):
        o = m.paso(agente.paso(o), float(agente.spikes), float(agente.sinapsis))
    return m


def medir(avisos, s: Serie, vueltas: int = 2000) -> dict:
    """Por falla: «antes» (2 horas o más antes de que empiece), «a tiempo» (empezada, y 2 horas o más antes del final) o «no». Los avisos entre ese límite y la
    reparación no cuentan ni a favor ni en contra. Los demás son falsos. azar: lo mismo con los avisos corridos todos juntos un tiempo cualquiera."""
    A, C = np.asarray(sorted(avisos), int), s.cuando

    def mira(A):
        falla, falsos = [], np.ones(len(A), bool)
        for i, f, rep in s.fallas:
            v = A[(A >= i - ANTES) & (A <= f - MARGEN)]
            falla.append("no" if not len(v) else "antes" if v[0] <= i - MARGEN else "a tiempo")
            falsos &= ~((A >= i - ANTES) & (A <= rep))
        return falla, int(falsos.sum())

    falla, falsos = mira(A)
    semanas = len(C) / (7 * DIA)            # con datos
    out = {"avisos": len(A), "fallas": falla, "avisadas": sum(q != "no" for q in falla), "antes": falla.count("antes"), "falsos": falsos, "falsos_por_semana": falsos / semanas,
           "primero": [int(v[0] - i) / HORA if len(v := A[(A >= i - ANTES) & (A <= f - MARGEN)]) else None for i, f, _ in s.fallas]}          # en horas contra el comienzo
    if len(A):
        k, rng = np.searchsorted(C, A), np.random.default_rng(0)
        Z = [mira(np.sort(C[(k + d) % len(C)]))[0] for d in rng.integers(1, len(C), vueltas)]
        n = np.array([sum(q != "no" for q in z) for z in Z])
        out["azar"] = {"avisadas": float(n.mean()), "antes": float(np.mean([z.count("antes") for z in Z])), "p": float((1 + (n >= out["avisadas"]).sum()) / (1 + vueltas))}
    return out
