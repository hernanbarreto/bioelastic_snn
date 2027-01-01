"""La cuna (cuna de cerebro.py): al nacer y mientras vive a pérdida, empuja hacia los actos que menos usó. Apagada no hay nada; en Rust, lo mismo que en Python."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _candidato(juego: str, cuna: bool = False) -> dict:
    """hr_todo con las piezas del candidato que publica diag_cuerpo.py (QMSAVC y despierta), escritas acá para no prender nada en el entorno."""
    import exp_desafios as X
    k = X.CONDICIONES["hr_todo"]
    k = {**k, "ramas": dict(k["ramas"], mapas=True, termina=True, vieron=True, despierta=True), "reparte_sabe": True,
         "suficiencia": {"evidencia": True, "examina": True, "llena": True, "descansa": True, "mejorando": True, "ya": True, "cierra": True}}
    return X.con_cuerpo({**k, "cuna": cuna} if cuna else k, juego)


def _cerebro():
    from bioelastic.mundo import atrapar, juegos, pong
    pong.VERSIONES["_cuna"] = {**pong.VERSIONES["default"], **_candidato("atrapar", True)}
    try:
        return juegos.AgenteCerebro(atrapar.Interfaz(), 3, "_cuna").red
    finally:
        del pong.VERSIONES["_cuna"]


def test_empuja_a_lo_menos_usado_por_lo_que_le_falta():
    c, z = _cerebro(), np.zeros(3)
    c.usos[:], c.balance = (9.0, 99.0, 9.0), -1.0           # pierde mucho: la falta es entera
    c._mecer(z)
    assert z.sum() == pytest.approx(0.0) and z[0] == z[2] == pytest.approx(math.log(10.0) / 3) and z[1] < 0.0
    c.balance, z = -0.5 * c.g.E_eq / c.tau, np.zeros(3)      # pierde la mitad: empuja la mitad
    c._mecer(z)
    assert z[0] == pytest.approx(math.log(10.0) / 6)
    c.usos[:], z = (7.0, 7.0, 7.0), np.zeros(3)
    c._mecer(z)
    assert np.allclose(z, 0.0)


def test_termina_para_siempre_cuando_vive_de_lo_que_hace():
    c, z = _cerebro(), np.zeros(3)
    c.usos[:], c.balance = (0.0, 50.0, 0.0), 0.01
    c._mecer(z)
    assert not c.cuna and z.tolist() == [0.0, 0.0, 0.0]


def test_pide_la_suficiencia():
    from bioelastic.mundo.cerebro import CerebroTasas
    from bioelastic.mundo.genoma import Genoma
    with pytest.raises(ValueError):
        CerebroTasas(4, 3, Genoma.defecto(), np.random.default_rng(0), cuna=True, suficiencia=None, ramas=0)


@pytest.mark.parametrize("juego, semilla, cuna, viento, pasos", (("acrobot", 21, True, 0, 4000), ("atrapar", 166013, True, 2, 7000), ("atrapar", 21, False, 2, 2000)))
def test_igual_en_el_nucleo(juego, semilla, cuna, viento, pasos):
    P = pytest.importorskip("test_nucleo_tasas")
    from bioelastic.mundo import atrapar
    red, _, r = P._comparar(juego, semilla, pasos, _candidato(juego, cuna), atrapar.ConfigAtrapar(viento=viento) if viento else None)
    assert red.usos.sum() == pasos
    if pasos == 7000:
        assert not red.cuna, "la vida tiene que pasar por el final de la cuna"


def test_igual_en_varios_juegos_seguidos(monkeypatch):
    P, V = pytest.importorskip("test_nucleo_tasas"), pytest.importorskip("test_version07")
    X, C = V._corto()
    monkeypatch.setitem(X.CONDICIONES, "_cuna", _candidato("atrapar", True))
    assert P.nucleo and V._vida(X.vivir("corto", "_cuna", 5, C)) == V._vida(X.vivir_nucleo("corto", "_cuna", 5, C))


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
