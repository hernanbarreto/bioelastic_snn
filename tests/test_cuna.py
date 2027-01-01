"""La cuna (cuna de cerebro.py): mientras nunca supo nada, de dos actos opuestos el que menos usó recibe un empujón. Apagada no hay nada; en Rust, lo mismo que en Python."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _candidato(juego: str, cuna: str = "") -> dict:
    """hr_todo con las piezas del candidato que publica diag_cuerpo.py (QMSAVC y despierta), escritas acá para no prender nada en el entorno."""
    import exp_desafios as X
    k = X.CONDICIONES["hr_todo"]
    k = {**k, "ramas": dict(k["ramas"], mapas=True, termina=True, vieron=True, despierta=True), "reparte_sabe": True,
         "suficiencia": {"evidencia": True, "examina": True, "llena": True, "descansa": True, "mejorando": True, "ya": True, "cierra": True}}
    return X.con_cuerpo({**k, "cuna": cuna} if cuna else k, juego)


def _cerebro(cuna: str):
    from bioelastic.mundo import atrapar, juegos, pong
    pong.VERSIONES["_cuna"] = {**pong.VERSIONES["default"], **_candidato("atrapar", cuna)}
    try:
        return juegos.AgenteCerebro(atrapar.Interfaz(), 3, "_cuna").red
    finally:
        del pong.VERSIONES["_cuna"]


def test_empuja_al_opuesto_menos_usado_y_parejos_nada():
    c, z = _cerebro("opuestos"), np.zeros(3)
    c.usos[:] = (5.0, 90.0, 5.0)                            # quieta casi siempre, pero parejos entre ellos
    c._mecer(z)
    assert z.tolist() == [0.0, 0.0, 0.0]
    c.usos[:] = (99.0, 0.0, 9.0)
    c._mecer(z)
    assert z[1] == 0.0 and z[2] == -z[0] == pytest.approx(0.5 * math.log(10.0))


def test_el_control_empuja_los_tres():
    c, z = _cerebro("todos"), np.zeros(3)
    c.usos[:] = (9.0, 99.0, 9.0)
    c._mecer(z)
    assert z.sum() == pytest.approx(0.0) and z[0] == z[2] > 0.0 > z[1]


def test_lo_que_pide_y_donde_no_hay_opuestos_no_existe():
    import exp_desafios as X
    assert "cuna" not in X.con_cuerpo({**X.CONDICIONES["hr_todo"], "cuna": "opuestos"}, "w4")
    for mal in ({"cuna": "opuestos", "suficiencia": None, "ramas": 0}, {"cuna": "otra"}):
        from bioelastic.mundo.cerebro import CerebroTasas
        from bioelastic.mundo.genoma import Genoma
        with pytest.raises(ValueError):
            CerebroTasas(4, 3, Genoma.defecto(), np.random.default_rng(0), **mal)


@pytest.mark.parametrize("juego, semilla, cuna, viento, pasos", (("acrobot", 21, "opuestos", 0, 3000), ("acrobot", 21, "todos", 0, 2000), ("atrapar", 166013, "opuestos", 2, 6000), ("atrapar", 21, "", 2, 2000)))
def test_igual_en_el_nucleo(juego, semilla, cuna, viento, pasos):
    P = pytest.importorskip("test_nucleo_tasas")
    from bioelastic.mundo import atrapar
    red, _, r = P._comparar(juego, semilla, pasos, _candidato(juego, cuna), atrapar.ConfigAtrapar(viento=viento) if viento else None)
    assert red.usos.sum() == pasos
    if pasos == 6000:
        assert r["suficiencia"]["cambios"], "la vida tiene que pasar por el final de la cuna"


def test_el_viento_corre_la_paleta_un_paso_de_cada_dos():
    from bioelastic.mundo import atrapar as A
    m = A.MundoAtrapar(A.ConfigAtrapar(viento=2), 0)
    assert [m.paso(A.NADA).paleta for _ in range(4)] == [2, 1, 1, 0]
    m, s, usa = A.MundoAtrapar(A.ConfigAtrapar(viento=2), 1), A.AgenteSeguidor(), [0, 0, 0]
    o = m.observar()
    for _ in range(900):
        a = s.paso(o)
        usa[a] += 1
        o = m.paso(a)
    assert all(e[2] > 0 for e in m.episodios) and usa[A.DER] > 4 * usa[A.IZQ]          # seguir a la pelota alcanza, y es casi todo hacia un lado
