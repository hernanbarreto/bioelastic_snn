"""El camino corto y el largo (camino.py): el mundo, sus controles, y lo mismo en el núcleo."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo import camino as CA  # noqa: E402
from bioelastic.mundo import desafios as D  # noqa: E402


@pytest.mark.parametrize("espejo", [False, True])
def test_el_que_lee_la_senal_va_por_el_mas_corto(espejo):
    d = {"juego": "camino", "pasos": 240, "espejo": espejo}
    m = D.MundoDesafios([d, {**d, "cerrado": True}, d], 1)
    vistas = []
    while not m.fin:
        vistas.append(tuple(m.observar().lineas[CA.CASILLAS:CA.LINEAS]))
        m.paso(m.control())
    assert [f["por"][0] for f in m.fases] == ["c", "l", "c"] and all(set(f["por"]) <= {"c", "l"} for f in m.fases)
    assert [len(f["por"]) for f in m.fases] == [240 // CA.CORTO, 240 // CA.LARGO, 240 // CA.CORTO]
    assert set(vistas[:240]) == {(1.0, 0.0)} and set(vistas[240:480]) == {(0.0, 1.0)}          # la señal está desde el primer paso, y es una entrada más


def test_la_pared_no_deja_pasar_y_se_puede_volver():
    m = CA.MundoCamino(CA.ConfigCamino(), cerrado=True)
    assert [m.paso(0).lugar for _ in range(5)] == [-1, -2, -2, -2, -2]
    for _ in range(CA.LIMITE - 5):
        o = m.paso(0)
    assert m.por == ["x"] and o.r == -1.0 and o.lugar == 0


@pytest.mark.parametrize("cond", ["hr", "hr_todo", "hr_deuda", "hr_todo_deuda", "hr_ahorra", "hr_todo_ahorra", "hr_todo_ahorra_busca1"])
def test_igual_en_el_nucleo(cond):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    import exp_desafios as X
    C = X.criterios()
    d = dict(juego="camino", racha=10, tope=2500, quedarse=500)
    C["desafios"].update(abierto=d, cerrado=dict(d, cerrado=True))
    C["guiones"]["corto"] = {"fases": ["abierto", "cerrado", "abierto"], "examen": 200}
    q = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k not in ("segundos", "motor", "codigo", "cond", "pasos_por_segundo")}, default=float))  # noqa: E731
    a, b = q(X.vivir("corto", cond, 5, C)), q(X.vivir_nucleo("corto", cond, 5, C))
    assert a == b and all(len(f["por"]) == f["n"] == len(f["gastado"]) for f in a["fases"])


@pytest.mark.parametrize("reserva", [False, True])
def test_la_deuda_se_nota_aunque_siga_llegando(reserva):
    """Llegar siempre por un camino que paga menos de lo que cuesta: sin la cuenta entera, ningún fallo. Con la reserva llena, tampoco con ella."""
    from bioelastic.mundo.suficiencia import Suficiencia
    for pago, tope, nota in ((0.010, 10.0, True), (0.05, 0.7, False)):
        s, E = Suficiencia(reserva=reserva), 0.7
        for t in range(1, 60001):
            x = min(E - 0.001 + (pago if t % 12 == 0 else 0.0), tope)
            s.paso(x - E, 0.001)
            E = x
        assert (s.fallos > 0) == (reserva and nota), (pago, s.fallos)


def test_la_sorpresa_es_contra_lo_que_le_cuesta_desde_ahi():
    """De una salida gasta 0.012 haciendo lo que prefiere y de otra 0.004: gastar 0.004 desde la segunda no es sorpresa. Desde la primera sí, si hizo otra cosa. Y lo
    guardado no se toca."""
    from bioelastic.mundo.practica import Practica
    from bioelastic.mundo.ramas import Rama
    p, o, lejos, cerca, nueva = Practica(directa=True, mejora=True, ahorra=True), Rama([np.ones(2)], np.ones(2), True, 0), (0, 5), (1, 5), (0, 6)

    def paga(c, desde, limpio=True):
        p.cobro, p.salida, p.limpio = c, desde, limpio
        return p._barato(o, 65.0, 0.1, 0.1)
    for _ in range(18):
        assert not paga(0.012, lejos) and not paga(0.004, cerca) and not p.sabe_cuanto(o)
    assert not paga(0.004, lejos, False)                    # todavía no sabe cuánto le cuesta
    paga(0.012, lejos), paga(0.004, cerca)
    assert p.sabe_cuanto(o) and not paga(0.004, cerca, False) and p.ensaya is None
    assert not paga(0.004, nueva, False) and p.ensaya is None                                # desde una salida que no conoce no compara
    assert not paga(0.0119, lejos) and p.ensaya is None                                      # limpio: así sale, nada que aprender de eso
    assert paga(0.004, lejos, False) and p.ensaya > 0 and (o.pesos[0] == 1).all()


def _busca(por_fallo=10):
    from bioelastic.mundo.busca import Busca
    return Busca(3, [2, 1, 0], por_fallo)


def _ve(*lineas):
    x = np.zeros(8, np.float32)
    x[list(lineas)] = 1.0
    return x


def test_buscar_sigue_mientras_ignora_y_cada_cosa_una_vez():
    b = _busca()
    for _ in range(10):
        b.termina(True)
    for _ in range(30):
        assert b.elige(_ve(0), 2, False) == 2               # sin que le sobre, hace lo de siempre
    assert b.elige(_ve(0), 2, True) == 0 and b.va
    assert b.elige(_ve(1), 2, True) == 0                    # donde no conoce sigue, y no deshace lo último
    assert b.elige(_ve(0), 2, True) == 2                    # volver por donde vino no es nuevo: terminó de apartarse
    assert b.elige(_ve(3), 2, True) == 2
    b.termina(True)
    assert [b.elige(_ve(0), 2, True), b.fallos] == [1, 0]   # el otro que no hacía
    b.termina(True)
    assert b.elige(_ve(0), 2, True) == 2 and b.pruebas == 2 # y nada más: se agotó
    for _ in range(20):
        b.elige(_ve(0, 7), 2, False)
    assert b.elige(_ve(0, 7), 2, True) != 2                 # el mundo avisa algo: es otra situación


def test_buscar_no_arriesga_mas_de_un_fallo_cada_tantos_intentos():
    b, rng, fallos = _busca(50), np.random.default_rng(0), 0
    for n in range(1, 5001):
        for _ in range(3):
            b.elige(_ve(int(rng.integers(8)), int(rng.integers(8))), 2, True)
        fallos += b.va                                      # el peor caso: falla siempre que busca
        b.termina(not b.va)
        assert fallos == b.fallos <= n / 50
    assert fallos > 5
