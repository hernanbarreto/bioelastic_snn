"""Qué actos se oponen, según lo que hacen (registro 6.44): parejas.py y marco.py."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo import buscar as B  # noqa: E402
from bioelastic.mundo.marco import MarcoPropio  # noqa: E402


def vivir(m, lineas, actos, paso, n, semilla=0):
    """n pasos al azar: paso(acto) mueve el mundo y lineas() dice qué se ve. Devuelve lo que gastó antes de tener una pareja."""
    r, gasto = np.random.default_rng(semilla), 0
    for _ in range(n):
        a = int(r.integers(actos))
        paso(a)
        k = m.ver(lineas(), a)
        gasto += k if m.m.any() is np.False_ else 0
    return gasto


def fila(m, orden, n=3000, L=7):
    """Un cuerpo en una fila: orden[a] es lo que mueve cada acto."""
    x = [L // 2]

    def lineas():
        z = np.zeros(L)
        z[x[0]] = 1.0
        return z

    def paso(a):
        x[0] = int(np.clip(x[0] + orden[a], 0, L - 1))
    return vivir(m, lineas, len(orden), paso, n)


@pytest.mark.parametrize("orden", [(-1, 0, 1), (0, 1, -1), (1, -1, 0), (-1, 1)])
def test_encuentra_la_pareja_este_donde_este(orden):
    m = MarcoPropio(7, len(orden), (), aprende=True)
    assert fila(m, orden) == 0                  # y antes de tenerla el marco no existe
    a, b = sorted((orden.index(-1), orden.index(1)))
    assert m.ejes[0] == (a, b) and m.contrario[a] == b and m.parejas is None
    x = m.W[0] * (orden[b])
    assert (np.diff(x) > 0).all()               # y ordena la fila


def test_dos_ejes():
    m, w = MarcoPropio(B.N_OJO, B.N_ACTOS, (), aprende=True), B.MundoBuscar(0)
    vivir(m, lambda: w.observar().lineas, B.N_ACTOS, w.paso, 3000)
    assert sorted(m.ejes) == [(1, 2), (3, 4)]


@pytest.mark.parametrize("dada", [(0, 1), (1, 2), (0, 2), (2, 0)])
def test_corrige_la_que_le_dijeron_mal(dada):
    """Con la buena, dada en cualquier sentido, no cambia nada; con otra, tira lo de ese eje y pone la que vio."""
    m, fija = MarcoPropio(7, 3, (dada,), aprende=True), MarcoPropio(7, 3, (dada,))
    fila(m, (-1, 0, 1))
    if set(dada) == {0, 2}:
        fila(fija, (-1, 0, 1))
        assert m.ejes == [dada] and not m.vaciados and np.array_equal(m.W, fija.W) and np.array_equal(m.lugar, fija.lugar)
    else:
        assert m.ejes == [(0, 2)] and m.vaciados == [0] and m.contrario == [2, 1, 0]
        assert (np.diff(m.W[0]) > 0).all()


def test_corrige_dos_ejes_cruzados():
    m, w = MarcoPropio(B.LINEAS_EJE * 2, 5, ((1, 3), (2, 4)), aprende=True), B.MundoBuscar(0, (0, 1), 0)
    vivir(m, lambda: w.observar().lineas[:B.LINEAS_EJE * 2], 5, lambda a: w.paso(a), 6000)
    assert sorted(m.ejes) == [(1, 2), (3, 4)] and sorted(set(m.vaciados)) == [0, 1]


def test_ir_a_un_lugar_no_es_un_eje():
    m, x = MarcoPropio(4, 4, (), aprende=True), [0]

    def lineas():
        z = np.zeros(4)
        z[x[0]] = 1.0
        return z

    def paso(a):
        x[0] = a
    assert vivir(m, lineas, 4, paso, 5000) == 0 and not m.m.any() and not m.lugar.any()


def test_sin_efecto_no_hay_pareja():
    m, r = MarcoPropio(7, 3, (), aprende=True), np.random.default_rng(3)
    vivir(m, lambda: np.eye(7)[r.integers(7)], 3, lambda a: None, 5000)
    assert not m.m.any()


@pytest.mark.parametrize("cond", ["hr_apr", "hr_nunca_apr", "hr_cor", "hr_cormal0", "hr_todo_cormal1"])
def test_iguales_en_el_nucleo(cond):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import exp_desafios as X

    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C = X.criterios()
    d = dict(juego="atrapar", racha=15, tope=2500, quedarse=300)
    C["desafios"].update(a=dict(d, desde=0, tope=5000), carro=dict(C["desafios"]["carro"], tope=1500), p={**C["desafios"]["bajo"], "pasos": 2500})
    C["guiones"]["corto"] = {"fases": ["a", "carro", "p"], "examen": 100}
    a, b = X.vivir("corto", cond, 3, C), X.vivir_nucleo("corto", cond, 3, C)
    for r in (a, b):
        for k in ("segundos", "motor", "codigo"):
            r.pop(k, None)
    assert json.loads(json.dumps(a)) == json.loads(json.dumps(b))


@pytest.mark.parametrize("cond", ["hr", "hr_todo_cormal0"])
def test_buscar_igual_en_el_nucleo(cond):
    """Los dos ejes, y a mitad de la vida el mismo juego en otras líneas."""
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import exp_desafios as X

    from bioelastic.mundo import nucleo
    from bioelastic.mundo import pong as PG
    from bioelastic.mundo.juegos import AgenteCerebro
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    k = {**X.CONDICIONES[cond], "marco_ejes": ((1, 3), (2, 4)) if "mal" in cond else B.Interfaz.OPUESTOS}
    r = nucleo.vida("buscar", 3, 5000, cerebro=k, registrar=True, cfg=B.ConfigBuscar(semilla=8, luego=(3500, 44, 9)))
    PG.VERSIONES["_prueba"] = k
    try:
        ag = AgenteCerebro(B.Interfaz, 3, "_prueba")
    finally:
        del PG.VERSIONES["_prueba"]
    m, visto = B.MundoBuscar(8, (0, 1), 0), []
    o = m.observar()
    for t in range(5000):
        if t == 3500:
            m = B.MundoBuscar(9, (0, 1), 44, E0=m.E)
            o = m.observar()
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        visto.append([a, ag.spikes, ag.sinapsis, m.E])
    assert visto == [x[:4] for x in r["registro"]]
    if "mal" in cond:
        assert sorted(map(tuple, r["parejas"])) == sorted(x for x in ag.red.ejes.ejes if x != (0, 0)) and (1, 2) in ag.red.ejes.ejes


def test_las_marcas_no_se_guardan_por_direccion():
    """Python reusa la dirección de una rama borrada: guardadas por id, una rama nueva heredaba las marcas de otra."""
    import re
    for m in ("ramas", "turnos"):
        assert not re.search(r"(?<!\w)id\(", (pathlib.Path(B.__file__).parent / f"{m}.py").read_text()), m
