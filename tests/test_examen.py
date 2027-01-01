"""La configuración de un cerebro, llevada a los bancos de imágenes y a W4 (experiments/examen.py)."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest
from bases import QUIETA, SIN_RAMAS

pytest.importorskip("minatar")
pytest.importorskip("gymnasium")

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))

import examen as EX  # noqa: E402


def test_aprendiz_del_default_en_los_bancos():
    cr = EX.criterios()
    ap, hp = EX.externo_aprendiz({"cerebro": {}}, "smnist_mir", cr)
    assert ap == "h3c_lo_vm_go" and hp["retro"] == 0.0 and hp["eta"] == cr["externo"]["eta_default"]["smnist_mir"]     # con ramas no se duerme
    ap4, hp4 = EX.externo_aprendiz({"cerebro": SIN_RAMAS}, "smnist_mir", cr)
    assert ap4 == "h3c_lo_vm_se" and hp4 == hp
    ap, hp = EX.externo_aprendiz({"cerebro": QUIETA}, "smnist_mir", cr)
    assert ap == "h3c_lo_vm_se" and "retro" not in hp and hp["eta"] == 0.03
    assert EX.externo_aprendiz({"cerebro": {"sueno": None, "modos": 0.0}}, "smnist_mir", cr) is None       # la vuelta va con la velocidad por modo


def test_aprendiz_de_los_bancos_externos():
    """Sin la vuelta que aprende, cada configuración que tiene equivalente en los bancos da el suyo."""
    cr = EX.criterios()
    sin = {**QUIETA, "sueno": None}
    assert EX.externo_aprendiz({"cerebro": QUIETA}, "smnist_mir", cr)[0] == "h3c_lo_vm_se"
    assert EX.externo_aprendiz({"cerebro": sin}, "smnist_mir", cr) == ("h3c_lo_vm", {"eta": 0.03, "eps": 0.3})
    assert EX.externo_aprendiz({"cerebro": {**QUIETA, "modos": 0.0}}, "smnist_mir", cr) is None      # el sueño, solo con la red del default
    assert EX.externo_aprendiz({"cerebro": {"modos": 0.0, "eta": 0.1, **sin}}, "pmnist_hlop", cr) == ("h3c_lo", {"eta": 0.1})
    assert EX.externo_aprendiz({"cerebro": {"salida": "h3c", "modos": 0.0, **sin}}, "pmnist_agem", cr)[0] == "h3c"
    assert EX.externo_aprendiz({"cerebro": {"rala": 128, "rala_activas": 8, **sin}}, "smnist_mir", cr) == \
        ("h3c_lo_vm_ra", {"eta": 0.03, "eps": 0.3, "N": 128, "k": 8})
    assert EX.externo_aprendiz({"cerebro": {**QUIETA, "proyeccion": 0.5}}, "smnist_mir", cr) is None
    c = {"cerebro": {**QUIETA, "proyeccion": 0.5}, "externo": {"aprendiz": "h3c_lo_hlopn", "hp": {"tau": 0.5}}}
    assert EX.externo_aprendiz(c, "smnist_mir", cr) == ("h3c_lo_hlopn", {"tau": 0.5, "eta": 0.03})


@pytest.mark.parametrize("cerebro, cond", [({}, "se"), ({"sueno": None}, "vm")])
def test_w4_arma_la_misma_red_que_la_condicion_escrita(monkeypatch, cerebro, cond):
    """En W4, la red sin ramas ni exploración, pedida por su configuración, es la condición «se» de exp_necesidad, y sin sueño la «vm»:
    la misma vida, bit a bit, en un horizonte corto."""
    from bioelastic.mundo.cerebro import SUENO_DEFECTO
    import exp_necesidad as XN
    d0 = EX.diseno_w4()

    def diseno_corto():
        d = json.loads(json.dumps(d0))
        d["horizonte"] = 500
        d["crianza"]["pasos"] = 150
        d["sueno"] = SUENO_DEFECTO
        return d
    monkeypatch.setattr(EX, "diseno_w4", diseno_corto)
    r = XN.vida("_w4", 7003, EX.condicion_w4({"cerebro": {**QUIETA, "eta": 0.3, **cerebro}}, "_w4"))
    v = XN.vida(cond, 7003, diseno_corto())
    assert all(r[k] == v[k] for k in ("vida", "pred_real_acierto", "balance_por_paso"))


def test_condicion_vm_siempre_de_la_etapa_4():
    """vm_siempre (criterios_necesidad_e4vm.json) es el default vigente sin compuerta: salida en
    log-odds, tasa 0.3 y velocidad por modo 0.3, aprendiendo en cada paso."""
    import numpy as np
    import exp_necesidad as XN
    from bioelastic.mundo.genoma import Genoma
    d = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_e4vm.json").read_text())["diseno"]
    assert json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_e4vm.json").read_text())["semillas_medicion"][0] == 4400
    for cond, comp in (("vm_siempre", "siempre"), ("vm", "alostatica_informacion")):
        red = XN.fabrica(cond, 1, d, 3)(30, 4, Genoma.defecto().valores(), np.random.default_rng(0))
        assert red.compuerta == comp and red.red.salida == "logodds" and red.vm is not None
        assert red.red.eta == pytest.approx(0.3)
