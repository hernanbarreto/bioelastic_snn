"""Examen único de la red (README 5.9): configuración, caché, regla simétrica, juicio y una corrida
corta de punta a punta."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

pytest.importorskip("minatar")
pytest.importorskip("gymnasium")

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))

import examen as EX  # noqa: E402


def test_criterios_y_semillas_registradas():
    cr = EX.criterios()
    assert len(set(cr["semillas"])) == len(cr["semillas"]) >= 10
    assert min(cr["semillas"]) >= 7000            # separadas de todas las ya usadas
    assert set(cr["externo"]["semillas_por_banco"]) == {"smnist_mir", "pmnist_hlop", "pmnist_agem"}


def test_configuracion_y_huella(tmp_path, monkeypatch):
    monkeypatch.setattr(EX, "SALIDA", tmp_path)
    c = EX.leer_config('{"nombre": "x", "cerebro": {"modos": 0.0}}')
    assert EX.huella(c) == EX.huella({"nombre": "otro", "cerebro": {"modos": 0.0}})
    EX._carpeta(c)
    EX._carpeta(c)                                  # la misma configuración, la misma carpeta
    with pytest.raises(ValueError):
        EX._carpeta({"nombre": "x", "cerebro": {"modos": 0.1}})
    with pytest.raises(ValueError):
        EX.leer_config('{"cerebro": {}}')
    assert EX.registrar_version({"nombre": "d", "cerebro": {}}) == "default"
    v = EX.registrar_version({"nombre": "y", "cerebro": {"eta": 0.2}})
    assert EX.VERSIONES[v] == {"eta": 0.2}


@pytest.fixture
def default_030():
    from bioelastic.mundo.pong import BASE, base_anterior
    base_anterior("0.3.0")
    yield
    BASE.clear()


def test_aprendiz_del_default_en_los_bancos():
    cr = EX.criterios()
    ap, hp = EX.externo_aprendiz({"cerebro": {}}, "smnist_mir", cr)
    assert ap == "h3c_lo_vm_go" and hp["retro"] == 0.0 and hp["eta"] == cr["externo"]["eta_default"]["smnist_mir"]     # con ramas no se duerme
    from bioelastic.mundo.cerebro import DEFECTO_030, DEFECTO_040
    ap4, hp4 = EX.externo_aprendiz({"cerebro": dict(DEFECTO_040)}, "smnist_mir", cr)
    assert ap4 == "h3c_lo_vm_se" and hp4 == hp
    ap, hp = EX.externo_aprendiz({"cerebro": dict(DEFECTO_030)}, "smnist_mir", cr)
    assert ap == "h3c_lo_vm_se" and "retro" not in hp and hp["eta"] == 0.03
    assert EX.externo_aprendiz({"cerebro": {"sueno": None, "modos": 0.0}}, "smnist_mir", cr) is None       # la vuelta va con la velocidad por modo


def test_aprendiz_de_los_bancos_externos(default_030):
    cr = EX.criterios()
    sin = {"sueno": None}
    assert EX.externo_aprendiz({"cerebro": {}}, "smnist_mir", cr)[0] == "h3c_lo_vm_se"
    assert EX.externo_aprendiz({"cerebro": sin}, "smnist_mir", cr) == ("h3c_lo_vm", {"eta": 0.03, "eps": 0.3})
    assert EX.externo_aprendiz({"cerebro": {"modos": 0.0}}, "smnist_mir", cr) is None      # el sueño, solo con la red del default
    assert EX.externo_aprendiz({"cerebro": {"modos": 0.0, "eta": 0.1, **sin}}, "pmnist_hlop", cr) == ("h3c_lo", {"eta": 0.1})
    assert EX.externo_aprendiz({"cerebro": {"salida": "h3c", "modos": 0.0, **sin}}, "pmnist_agem", cr)[0] == "h3c"
    assert EX.externo_aprendiz({"cerebro": {"rala": 128, "rala_activas": 8, **sin}}, "smnist_mir", cr) == \
        ("h3c_lo_vm_ra", {"eta": 0.03, "eps": 0.3, "N": 128, "k": 8})
    assert EX.externo_aprendiz({"cerebro": {"proyeccion": 0.5}}, "smnist_mir", cr) is None
    c = {"cerebro": {"proyeccion": 0.5}, "externo": {"aprendiz": "h3c_lo_hlopn", "hp": {"tau": 0.5}}}
    assert EX.externo_aprendiz(c, "smnist_mir", cr) == ("h3c_lo_hlopn", {"tau": 0.5, "eta": 0.03})


def test_regla_simetrica_pareada():
    A = {s: {"valor": 1.0 + 0.1 * (s % 3), "binario": True} for s in range(8)}
    B = {s: {"valor": 0.5 + 0.1 * (s % 3), "binario": False} for s in range(8)}
    r = EX.comparar_pareado(A, B)
    assert r["veredicto"] == "mejora" and r["ic95"] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert r["mcnemar_solo_candidato"] == 8
    assert EX.comparar_pareado(B, A)["veredicto"] == "empeora"
    C = {s: {"valor": 0.5 + (0.3 if s % 2 else -0.3), "binario": None} for s in range(8)}
    assert EX.comparar_pareado(C, B)["veredicto"] == "empata"
    w = EX.comparar_welch([5.0, 5.2, 4.8], [1.0, 1.1, 0.9])
    assert w["veredicto"] == "mejor"


def _escribir(d, mundo, med, vals):
    for s, v in vals.items():
        f = d / mundo / f"s{s}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({med: {"valor": v, "binario": None}}))


@pytest.mark.parametrize("mejoras,juicio", [(("breakout",), "inducida"), (("breakout", "carro"), "general"),
                                             ((), "sin efecto")])
def test_juicio_del_examen(tmp_path, monkeypatch, mejoras, juicio):
    monkeypatch.setattr(EX, "SALIDA", tmp_path)
    monkeypatch.setattr(EX, "referencias_rl", lambda cr: {})
    base = {s: 1.0 + 0.01 * s for s in range(6)}
    EX._carpeta({"nombre": "default", "cerebro": {}})
    EX._carpeta({"nombre": "cand", "cerebro": {"eta": 0.2}})
    for m in ("breakout", "carro", "montana"):
        _escribir(tmp_path / "default", m, m, base)
        _escribir(tmp_path / "cand", m, m, {s: v + (1.0 if m in mejoras else 0.0) for s, v in base.items()})
    out = EX.informe("cand")
    assert out["juicio"] == juicio
    assert (tmp_path / "cand" / "informe.md").read_text().startswith("# Examen: cand")
    # empeorar un mundo manda, aunque otros mejoren
    _escribir(tmp_path / "cand", "montana", "montana", {s: v - 1.0 for s, v in base.items()})
    assert EX.informe("cand")["juicio"] == "empeora"


def test_corrida_corta_de_punta_a_punta(tmp_path, monkeypatch):
    """Pong, un juego y W4 con presupuestos mínimos: corre, guarda en caché y no repite."""
    import exp_bateria as XB
    monkeypatch.setattr(EX, "SALIDA", tmp_path)
    cr = EX.criterios()
    cr["pong"] = {"pasos_vida": 600, "pasos_vida_evolucion": 900, "evolucion_desde": 600}
    cr["semillas_por_mundo"] = 1
    monkeypatch.setattr(EX, "criterios", lambda: cr)
    cb = XB._criterios()
    cb["carro"]["pasos_vida"] = 400
    monkeypatch.setattr(XB, "_criterios", lambda: cb)
    d0 = EX.diseno_w4()

    def diseno_corto():
        d = json.loads(json.dumps(d0))
        d["horizonte"] = 400
        d["crianza"]["pasos"] = 100
        return d
    monkeypatch.setattr(EX, "diseno_w4", diseno_corto)
    c = {"nombre": "corto", "cerebro": {"modos": 0.0, "eta": 0.1}}
    d = EX.correr(c, None, ("pong", "carro", "w4"))
    hechos = sorted(str(p.relative_to(d)) for p in d.rglob("s*.json"))
    assert hechos == ["carro/s7000.json", "pong/s7000.json", "w4/s7000.json"]
    r = json.loads((d / "w4" / "s7000.json").read_text())
    assert 0 < r["w4_vida"]["valor"] <= 400 and 0 <= r["w4_anticipacion"]["valor"] <= 1
    t = (d / "carro" / "s7000.json").stat().st_mtime
    EX.correr(c, None, ("carro",))
    assert (d / "carro" / "s7000.json").stat().st_mtime == t
    out = EX.informe("corto")
    assert set(out["medidas"]) >= {"pong_sesion", "pong_vida", "pong_mundo", "carro", "w4_vida", "w4_balance"}


@pytest.mark.parametrize("cerebro, cond", [({}, "se"), ({"sueno": None}, "vm")])
def test_w4_del_default_es_la_condicion_medida(monkeypatch, default_030, cerebro, cond):
    """En W4, la configuración vacía es la condición «se» de exp_necesidad (el default, que duerme) y con sueno=None es
    «vm», el default anterior: la misma vida, bit a bit, en un horizonte corto."""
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
    r = EX._w4({"nombre": "default", "cerebro": cerebro}, 7003, EX.criterios())
    v = XN.vida(cond, 7003, diseno_corto())
    assert r["w4_vida"]["valor"] == v["vida"] and r["w4_anticipacion"]["valor"] == v["pred_real_acierto"]
    assert r["w4_balance"]["valor"] == v["balance_por_paso"]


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
