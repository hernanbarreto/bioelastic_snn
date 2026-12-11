"""Tests del mundo digital, las variables vitales, las señales internas y la evolución
(paquete bioelastic.mundo)."""
import ast
import builtins
import gc
import os
import pathlib
import socket
import subprocess
import time

import numpy as np
import pytest

from bioelastic.mundo import (Agente, ConductaInvalida, EscrituraProhibida, Genoma, Mundo, Salida, Vitales,
                              config)
from bioelastic.mundo.vitales import impulso

PAQUETE = pathlib.Path(__file__).resolve().parents[1] / "bioelastic" / "mundo"


def _mundo(semilla=0, n=1, **kw):
    m = Mundo(config(**kw), semilla=semilla)
    ids = [m.agregar_agente(Agente(semilla=semilla * 100 + k)) for k in range(n)]
    return m, ids


class _Fija:
    """Mente mínima de prueba: repite siempre el mismo acto."""

    def __init__(self, accion=0, respuesta=0):
        self.a, self.r = accion, respuesta

    def paso(self, o):
        return Salida(self.a, self.r, 0, 0)


# ---------------------------------------------------------------- fase 1: mundo y recursos vitales
def test_determinismo_por_semilla():
    def corrida(s):
        m, ids = _mundo(s, n=2, p_amenaza=0.02)
        for _ in range(300):
            m.paso()
        vit = [(a.vit.E, a.vit.C, len(a.vit.memoria), a.fuente) for a in m.agentes.values()]
        return m.eventos, vit, m.stock.tolist()
    a, b, c = corrida(3), corrida(3), corrida(4)
    assert a == b
    assert a != c


def test_conservacion_de_energia_en_cada_paso():
    """Agentes + fuentes + parásitos + disipada == entrada, con todo lo que mueve energía:
    apuestas correctas e incorrectas, liquidación demorada, gasto de cómputo y de actos, memoria,
    corrupción y su reparación, pérdidas, cambio de reglas, parásitos que roban y se reproducen,
    nacimientos y muertes."""
    cfg = config(parasitos=True, reproduccion=True, tasa_cambio=0.01, p_regen=0.3, n_max_agentes=6,
                 E0=0.8, par_umbral_repro=1.05, par_robo=0.05)
    m = Mundo(cfg, semilla=1, fabrica=lambda g, s: Agente(g, semilla=s))
    g = Genoma.defecto().con(umbral_repro=0.6)
    for k in range(4):
        m.agregar_agente(Agente(g, semilla=k), genoma=g)
    for t in range(800):
        if t % 50 == 0 and m.agentes:
            i = min(m.agentes)
            m.choque(i, 0.05)
            m.envenenar(i, 0.1)
        m.paso()
        assert abs(m.balance()) < 1e-9, (t, m.balance())
    tipos = {e[1] for e in m.eventos}
    assert "apuesta" in tipos and "nacimiento" in tipos
    assert m.cambios > 0


def test_los_recursos_no_se_escriben_desde_afuera():
    m, (i,) = _mundo()
    v = m.agentes[i].vit
    with pytest.raises(EscrituraProhibida):
        v.E = 1.0
    with pytest.raises(EscrituraProhibida):
        with v.escritura(object()):
            pass
    o = m.observar(i)
    with pytest.raises((AttributeError, TypeError)):
        o.intero.E = 1.0          # NamedTuple inmutable
    with pytest.raises(ValueError):
        o.ofertas[0] = 1.0        # arreglo de sólo lectura


def test_la_red_no_alcanza_al_mundo_ni_a_sus_recursos():
    """Por construcción: desde el agente no hay ningún camino de referencias hasta el mundo, sus
    recursos vitales, la memoria explícita o la llave de escritura."""
    m, (i,) = _mundo(n=1)
    for _ in range(80):
        m.paso()
    a = m.agentes[i]
    prohibidos = {id(m), id(m._llave), id(a.vit), id(a.vit.memoria), id(m.agentes), id(m.rng)}
    vistos, pila = set(), [a.mente]
    while pila:
        x = pila.pop()
        if id(x) in vistos:
            continue
        vistos.add(id(x))
        assert id(x) not in prohibidos, type(x)
        assert not isinstance(x, (Mundo, Vitales))
        if isinstance(x, type) or type(x).__name__ in ("module", "function", "builtin_function_or_method"):
            continue
        pila.extend(gc.get_referents(x))


_PERMITIDOS = {"__future__", "numpy", "dataclasses", "typing", "contextlib"}
_PROHIBIDOS = {"open", "eval", "exec", "compile", "__import__", "input", "print", "breakpoint", "globals"}


@pytest.mark.parametrize("archivo", ["agente.py", "aprendiz.py", "senales.py", "genoma.py", "vitales.py",
                                     "mundo.py"])
def test_sin_canales_externos_estatico(archivo):
    arbol = ast.parse((PAQUETE / archivo).read_text())
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for a in nodo.names:
                assert a.name.split(".")[0] in _PERMITIDOS, (archivo, a.name)
        elif isinstance(nodo, ast.ImportFrom) and nodo.level == 0:
            assert nodo.module.split(".")[0] in _PERMITIDOS, (archivo, nodo.module)
        elif isinstance(nodo, ast.Name):
            assert nodo.id not in _PROHIBIDOS, (archivo, nodo.id)


def test_sin_canales_externos_en_ejecucion(monkeypatch):
    """Archivos, red, reloj, entropía del sistema y procesos fallan durante la vida: nada los usa."""
    def boom(*a, **k):
        raise AssertionError("canal externo")
    m, _ = _mundo(n=2, p_amenaza=0.05)
    for mod, nombre in [(builtins, "open"), (builtins, "print"), (socket, "socket"), (time, "time"),
                        (time, "perf_counter"), (time, "monotonic"), (os, "urandom"), (os, "getpid"),
                        (os, "system"), (subprocess, "Popen")]:
        monkeypatch.setattr(mod, nombre, boom)
    for _ in range(200):
        m.paso()


def test_conducta_invalida_se_detecta():
    for mala in (Salida(99, 0, 0, 0), Salida(0, 7, 0, 0), Salida(0, 0, -1, 0), (0, 0, 0, 0)):
        class Rara:
            def paso(self, o, s=mala):
                return s
        m = Mundo(config(), semilla=0)
        m.agregar_agente(Rara())
        with pytest.raises(ConductaInvalida):
            m.paso()


def test_muerte_por_energia_y_por_edad():
    m = Mundo(config(amenaza=False, E0=0.05), semilla=0)
    i = m.agregar_agente(_Fija())
    for _ in range(200):
        m.paso()
    assert i not in m.agentes and m.muertos[-1]["causa"] == "energia"
    m = Mundo(config(amenaza=False, edad_max=30), semilla=0)
    m.agregar_agente(_Fija())
    for _ in range(31):
        m.paso()
    assert m.muertos[-1]["causa"] == "edad" and m.muertos[-1]["edad"] == 30


def test_dolor_inmediato_malestar_tardio_y_pago_demorado():
    m = Mundo(config(amenaza=False), semilla=0)
    i = m.agregar_agente(_Fija())
    m.paso()
    m.choque(i, 0.1)
    m.envenenar(i, 0.3)
    m.paso()
    v = m.agentes[i].vit
    assert v.dolor == pytest.approx(0.1)
    mal = []
    for _ in range(80):
        m.paso()
        mal.append(v.malestar)
    assert int(np.argmax(mal)) >= 8          # el malestar llega tarde y con forma de campana
    # una apuesta correcta en una fuente real paga después, no en el acto
    m = Mundo(config(amenaza=False, fuentes=("real",), firmas=(0,)), semilla=0)
    tab = m.tabla[0, 0]
    class Oraculo:
        def paso(self, o):
            return Salida(2, int(tab[np.argmax(o.previo), np.argmax(o.simbolo)]), 0, 0)
    i = m.agregar_agente(Oraculo(), fuente=0)
    m.paso()
    v = m.agentes[i].vit
    absor = []
    for _ in range(20):
        absor.append(v.absorbido)
        m.paso()
    assert absor[0] < max(absor) and int(np.argmax(absor)) >= 3


def test_fuente_falsa_identica_a_la_vista_y_sin_pago():
    m = Mundo(config(amenaza=False, fuentes=("real", "falsa"), firmas=(0, 1)), semilla=0)
    i = m.agregar_agente(_Fija(), fuente=0)
    j = m.agregar_agente(_Fija(), fuente=1)
    oi, oj = m.observar(i), m.observar(j)
    assert oi.formato[0] == oi.formato[1] == 1.0 and oi.ofertas[0] == oi.ofertas[1]
    assert m.energia_unidad(1) == 0.0 and m.energia_unidad(0) > 0
    # la falsa acusa recibo (con su firma) pero nunca liquida nada
    m2 = Mundo(config(amenaza=False, fuentes=("falsa",), firmas=(1,), p_regen=1.0), semilla=0)
    k = m2.agregar_agente(_Fija(2, 0), fuente=0)
    for _ in range(100):
        m2.paso()
    v = m2.agentes[k].vit
    assert any(e[1] == "apuesta" for e in m2.eventos) and v.liq1 + v.liq2 == 0.0


def test_memoria_explicita_se_ocupa_cuesta_y_se_libera():
    m = Mundo(config(amenaza=False, fuentes=("real",), firmas=(0,), capacidad=3), semilla=0)
    i = m.agregar_agente(_Fija(3), fuente=0)        # guardar siempre
    for _ in range(40):
        m.paso()
    v = m.agentes[i].vit
    assert len(v.memoria) == 3                       # capacidad respetada
    assert m.observar(i).intero.ocupacion == 1.0
    m.agentes[i].fuente = 0
    m.agentes[i].mente = _Fija(0)                    # esperar: las entradas envejecen
    for _ in range(310):
        m.paso()
    E0 = v.E
    m.agentes[i].mente = _Fija(4)                    # reorganizar
    m.paso()
    assert len(v.memoria) < 3 and E0 - v.E >= m.cfg.reorganizar


def test_impulso_keramati():
    """D = (sum w |h* - h|^n)^(1/m): cero en el equilibrio, pasarse también aumenta el impulso, la
    memoria pesa sólo por encima de su equilibrio."""
    D = lambda E, oc=0.0, C=0.0: impulso(E, oc, C, 0.7, 0.6, 4, 3, 1, 1)
    assert D(0.7) == 0.0
    assert D(0.9) > 0
    assert D(0.3) > D(0.5)
    assert D(0.7, oc=0.5) == 0.0 and D(0.7, oc=0.9) > 0
    assert D(0.7, C=0.2) > 0


def test_genoma_sin_pesos_y_acotado():
    from bioelastic.mundo.genoma import N_GENES
    assert N_GENES <= 64
    g = Genoma.defecto()
    a = Agente(g, semilla=0)
    n_pesos = a.red.W_in.w.size + a.red.W_a.w.size + a.red.w_c.w.size
    assert n_pesos > 10 * N_GENES       # los pesos se aprenden en vida, no vienen en el genoma
    h = g.mutar(np.random.default_rng(0))
    assert h != g and len(h.v) == N_GENES
