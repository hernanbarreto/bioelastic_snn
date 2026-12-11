"""Tests del mundo, el cuerpo, las señales internas y la evolución (paquete bioelastic.mundo)."""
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

from bioelastic.mundo import (Agente, ConductaInvalida, Cuerpo, EscrituraProhibida, Genoma, Mundo,
                              Salida, config)
from bioelastic.mundo.cuerpo import impulso

PAQUETE = pathlib.Path(__file__).resolve().parents[1] / "bioelastic" / "mundo"


def _mundo(semilla=0, n=1, **kw):
    m = Mundo(config(**kw), semilla=semilla)
    ids = [m.agregar_agente(Agente(semilla=semilla * 100 + k)) for k in range(n)]
    return m, ids


# ---------------------------------------------------------------- fase 1: mundo y cuerpo
def test_determinismo_por_semilla():
    def corrida(s):
        m, ids = _mundo(s, n=2, p_amenaza=0.02)
        for _ in range(300):
            m.paso()
        cuerpos = [(a.cuerpo.E, a.cuerpo.H, a.cuerpo.T, tuple(a.pos)) for a in m.agentes.values()]
        return m.eventos, cuerpos, m.parche_stock.tolist()
    a, b, c = corrida(3), corrida(3), corrida(4)
    assert a == b
    assert a != c


def test_conservacion_de_energia_en_cada_paso():
    """Cuerpos + parches + depredadores + disipada == entrada, con todo lo que mueve energía:
    comer, gasto, daño, toxina, choques, cambio de reglas, depredadores que roban y se reproducen,
    nacimientos y muertes."""
    cfg = config(depredadores=True, reproduccion=True, tasa_cambio=0.01, p_regen=0.2, n_max_agentes=6,
                 E0=0.8, pred_umbral_repro=1.05)
    m = Mundo(cfg, semilla=1, fabrica=lambda g, s: Agente(g, semilla=s))
    g = Genoma.defecto().con(umbral_repro=0.6)
    for k in range(4):
        m.agregar_agente(Agente(g, semilla=k), genoma=g)
    m.agregar_parche(2)
    m.agregar_parche(1)
    for t in range(600):
        if t % 50 == 0 and m.agentes:
            i = min(m.agentes)
            m.choque(i, 0.05)
            m.envenenar(i, 0.1)
        m.paso()
        assert abs(m.balance()) < 1e-9, (t, m.balance())
    tipos = {e[1] for e in m.eventos}
    assert "bocado" in tipos and "nacimiento" in tipos
    assert m.cambios > 0


def test_el_cuerpo_no_se_escribe_desde_afuera():
    m, (i,) = _mundo()
    c = m.agentes[i].cuerpo
    with pytest.raises(EscrituraProhibida):
        c.E = 1.0
    with pytest.raises(EscrituraProhibida):
        with c.escritura(object()):
            pass
    o = m.observar(i)
    with pytest.raises((AttributeError, TypeError)):
        o.intero.E = 1.0          # NamedTuple inmutable
    with pytest.raises(ValueError):
        o.vision[0, 0, 0] = 1.0   # arreglo de sólo lectura


def test_la_mente_no_alcanza_al_mundo_ni_al_cuerpo():
    """Por construcción: desde el agente no hay ningún camino de referencias hasta el mundo, un
    cuerpo o la llave de escritura."""
    m, (i,) = _mundo(n=1)
    for _ in range(50):
        m.paso()
    mente = m.agentes[i].mente
    prohibidos = {id(m), id(m._llave), id(m.agentes[i].cuerpo), id(m.agentes), id(m.rng)}
    vistos, pila = set(), [mente]
    while pila:
        x = pila.pop()
        if id(x) in vistos:
            continue
        vistos.add(id(x))
        assert id(x) not in prohibidos, type(x)
        assert not isinstance(x, (Mundo, Cuerpo))
        if isinstance(x, type) or type(x).__name__ in ("module", "function", "builtin_function_or_method"):
            continue
        pila.extend(gc.get_referents(x))


_PERMITIDOS = {"__future__", "numpy", "dataclasses", "typing", "contextlib"}
_PROHIBIDOS = {"open", "eval", "exec", "compile", "__import__", "input", "print", "breakpoint", "globals"}


@pytest.mark.parametrize("archivo", ["agente.py", "aprendiz.py", "senales.py", "genoma.py", "cuerpo.py",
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
    class Rara:
        def paso(self, o):
            return Salida(7, 0, 0)
    m = Mundo(config(), semilla=0)
    m.agregar_agente(Rara())
    with pytest.raises(ConductaInvalida):
        m.paso()


class _Quieta:
    def paso(self, o):
        return Salida(0, 0, 0)


def test_muerte_por_inanicion_y_por_edad():
    m = Mundo(config(amenaza=False, n_parches=0, E0=0.05), semilla=0)
    i = m.agregar_agente(_Quieta())
    for _ in range(200):
        m.paso()
    assert i not in m.agentes and m.muertos[-1]["causa"] == "inanicion"
    m = Mundo(config(amenaza=False, edad_max=30), semilla=0)
    i = m.agregar_agente(_Quieta())
    for _ in range(31):
        m.paso()
    assert m.muertos[-1]["causa"] == "edad" and m.muertos[-1]["edad"] == 30


def test_dolor_inmediato_malestar_tardio_y_absorcion_demorada():
    m = Mundo(config(amenaza=False, n_parches=0), semilla=0)
    i = m.agregar_agente(_Quieta())
    m.paso()
    m.choque(i, 0.1)
    m.envenenar(i, 0.3)
    m.paso()
    c = m.agentes[i].cuerpo
    assert c.dolor == pytest.approx(0.1)
    mal = []
    for _ in range(80):
        m.paso()
        mal.append(c.malestar)
    pico = int(np.argmax(mal))
    assert pico >= 8, pico          # el malestar llega tarde y con forma de campana


def test_comida_falsa_identica_a_la_vista():
    m = Mundo(config(amenaza=False, n_parches=0, zonas=False, refugio=False), semilla=0)
    i = m.agregar_agente(_Quieta(), pos=(5, 5))
    m.agregar_parche(0, pos=(5, 6))
    v_real = m.observar(i).vision.copy()
    m.quitar_parches()
    m.agregar_parche(1, pos=(5, 6))
    assert np.array_equal(v_real, m.observar(i).vision)
    assert m.energia_bocado(1) == 0.0 and m.energia_bocado(0) > 0


def test_impulso_keramati():
    """D = (|E* - E|^n)^(1/m): cero en el equilibrio y pasarse también aumenta el impulso."""
    assert impulso(0.7, 1, 0, 0.7, 4, 3, 1, 1) == 0.0
    assert impulso(0.9, 1, 0, 0.7, 4, 3, 1, 1) > 0
    assert impulso(0.3, 1, 0, 0.7, 4, 3, 1, 1) > impulso(0.5, 1, 0, 0.7, 4, 3, 1, 1)


def test_genoma_sin_pesos_y_acotado():
    from bioelastic.mundo.genoma import N_GENES
    assert N_GENES <= 64
    g = Genoma.defecto()
    a = Agente(g, semilla=0)
    n_pesos = a.red.W_in.w.size + a.red.W_a.w.size + a.red.w_c.w.size
    assert n_pesos > 10 * N_GENES       # los pesos se aprenden en vida, no vienen en el genoma
    rng = np.random.default_rng(0)
    h = g.mutar(rng)
    assert h != g and len(h.v) == N_GENES
