"""El sueño de la red sin ramas (README 6.26): los parámetros medidos, en el mundo y en los bancos. Con ramas no duerme: repasa despierta."""
import json
import pathlib
import sys

import numpy as np
from bases import QUIETA, SIN_RAMAS

from bioelastic.mundo import pong as P
from bioelastic.mundo.cerebro import REPASO_DEFECTO, SUENO_DEFECTO, CerebroTasas
from bioelastic.mundo.genoma import Genoma

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
G = Genoma.defecto().valores()


def cerebro(**kw):
    return CerebroTasas(10, 3, G, np.random.default_rng(0), sentidos=np.arange(8), **kw)


def test_duerme_con_los_parametros_medidos():
    medido = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())
    assert SUENO_DEFECTO == medido["cerebro"]["sueno"] and REPASO_DEFECTO == {**SUENO_DEFECTO, "goteo": True}
    for c in (cerebro(), cerebro(**SIN_RAMAS)):
        assert c.sn is not None and c.seguro and c.bloque == 20 and c.repasos_por_paso == 10 and c.goteo == (c.ram is not None)
    assert cerebro(sueno=None).sn is None and cerebro(sueno=None).hip is None


def test_los_bancos_usan_el_mismo_sueno():
    import examen as EX
    import exp_externo as XE
    medido = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["externo"]
    cr = EX.criterios()
    ap, hp = EX.externo_aprendiz({"cerebro": QUIETA}, "smnist_mir", cr)
    assert ap == medido["aprendiz"] == "h3c_lo_vm_se" and hp == {"eta": 0.03, **medido["hp"]}
    assert XE.construir(ap, [12, 6, 4], hp, 0).sn
    assert EX.externo_aprendiz({"cerebro": {**QUIETA, "sueno": None}}, "smnist_mir", cr) == ("h3c_lo_vm", {"eta": 0.03, "eps": 0.3})


def test_dormir_se_sondea_y_se_paga(monkeypatch):
    """Sin sueño no queda ninguna pieza suya; con él se sondea, lo paga, y la vida ya no es la misma."""
    R = {}
    for v, k in (("sin", {**SIN_RAMAS, "sueno": None}), ("con", SIN_RAMAS)):
        monkeypatch.setitem(P.VERSIONES, v, k)
        ag = P.AgentePong(P.ConfigPong(), 5, v)
        R[v] = (P.jugar(ag, P.ConfigPong(), 5, 6000, serie=2500), ag.red)
    assert R["sin"][1].hip is None and R["sin"][1].cuenta["sondas"] == 0
    assert R["con"][1].cuenta["sondas"] > 0 and R["con"][0]["E_final"] != R["sin"][0]["E_final"]
