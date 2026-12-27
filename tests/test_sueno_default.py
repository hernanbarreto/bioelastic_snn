"""El default duerme desde la versión 0.3.0 (README 6.26), y el anterior se reproduce con sueno=None."""
import json
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import pong as P
from bioelastic.mundo.cerebro import DEFECTO_030, SUENO_DEFECTO, CerebroTasas
from bioelastic.mundo.genoma import Genoma

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
G = Genoma.defecto().valores()


def cerebro(**kw):
    return CerebroTasas(10, 3, G, np.random.default_rng(0), sentidos=np.arange(8), **kw)


def test_el_default_duerme_con_los_parametros_medidos():
    medido = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())
    assert SUENO_DEFECTO == medido["cerebro"]["sueno"]
    c = cerebro()
    assert c.sn is not None and c.seguro and c.bloque == 20 and c.repasos_por_paso == 10
    assert cerebro(sueno=None).sn is None and cerebro(sueno=None).hip is None


def test_los_bancos_usan_el_mismo_sueno():
    import examen as EX
    import exp_externo as XE
    medido = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["externo"]
    cr = EX.criterios()
    ap, hp = EX.externo_aprendiz({"cerebro": dict(DEFECTO_030)}, "smnist_mir", cr)
    assert ap == medido["aprendiz"] == "h3c_lo_vm_se" and hp == {"eta": 0.03, **medido["hp"]}
    assert XE.construir(ap, [12, 6, 4], hp, 0).sn
    assert EX.externo_aprendiz({"cerebro": dict(DEFECTO_030, sueno=None)}, "smnist_mir", cr) == ("h3c_lo_vm", {"eta": 0.03, "eps": 0.3})


def test_la_version_anterior_se_reproduce_bit_a_bit():
    """Las vidas guardadas del default 0.2.0 (medición de 6.21 a 6.34) son las de sueno=None: se compara el cerebro
    entero contra una red sin ninguna pieza del sueño, paso a paso, en una sesión de Pong."""
    R = {}
    for v in ("sin_sueno", "default"):
        ag = P.AgentePong(P.ConfigPong(), 5, v)
        r = P.jugar(ag, P.ConfigPong(), 5, 6000, serie=2500)
        R[v] = (r, ag.red)
    P.base_anterior()
    try:
        ag = P.AgentePong(P.ConfigPong(), 5, "default")
        r = P.jugar(ag, P.ConfigPong(), 5, 6000, serie=2500)
    finally:
        P.BASE.clear()
    a, red = R["sin_sueno"]
    assert red.hip is None and red.cuenta["sondas"] == 0
    assert r["eventos"] == a["eventos"] and r["E_final"] == a["E_final"] and r["serie"] == a["serie"]
    assert all(np.array_equal(x, y) for x, y in zip(red.red.W[1:], ag.red.red.W[1:]))
    # el default de hoy se sondea, lo paga y su vida ya no es la misma
    assert R["default"][1].cuenta["sondas"] > 0 and R["default"][0]["E_final"] != a["E_final"]


def test_la_base_del_proceso_queda_vacia_al_importar_los_experimentos():
    import exp_curiosidad  # noqa: F401
    import exp_pong  # noqa: F401
    assert P.BASE == {}


@pytest.mark.parametrize("version", ["sin_sueno", "logodds_sin_modos", "h3c_sin_modos", "reservorio", "actor_directo"])
def test_las_versiones_pasadas_no_duermen(version):
    assert P.AgentePong(P.ConfigPong(), 0, version).red.sn is None
