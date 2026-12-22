"""Tests de la prueba formal de la capa rala fija (README 6.19): bioelastic/dendritas/rala.py, el
cerebro (bioelastic/mundo/cerebro.py), los bancos externos (experiments/exp_externo.py) y el mundo
(experiments/exp_necesidad.py)."""
import json
import os
import pathlib
import re
import sys

import numpy as np
import pytest

from bioelastic.dendritas.rala import CapaRala
from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "3")
import exp_externo as XE  # noqa: E402
import exp_necesidad as X  # noqa: E402

CRIT = RAIZ / "results" / "mundo" / "criterios_necesidad_ra.json"
CRIT_B = RAIZ / "results" / "externo" / "criterios_rala.json"
G = Genoma.defecto().valores()


def test_capa_rala_deja_k_activas_las_de_mayor_entrada():
    c = CapaRala(17, 128, 16, semilla=3)
    rng = np.random.default_rng(0)
    X_ = (rng.random((50, 17)) < 0.3).astype(np.float32)
    Z = c(X_)
    assert Z.shape == (50, 128) and set(np.unique(Z)) <= {0.0, 1.0}
    assert (Z.sum(1) == 16).all()
    A = X_ @ c.W.T
    for b in range(50):
        on = Z[b] > 0
        assert A[b, on].min() >= A[b, ~on].max()
    assert np.array_equal(c(X_[7]), Z[7])                       # una entrada = la fila del lote
    assert np.array_equal(CapaRala(17, 128, 16, semilla=3).W, c.W)  # fija por semilla
    assert not np.array_equal(CapaRala(17, 128, 16, semilla=4).W, c.W)
    with pytest.raises(ValueError):
        CapaRala(17, 128, 128, semilla=0)


def test_cerebro_con_capa_rala_cobra_sus_spikes():
    kw = dict(ocultas=(8, 8), semilla=3, compuerta="siempre", periodo_critico=0)
    c = CerebroTasas(20, 6, G, np.random.default_rng(0), rala=64, rala_activas=4, **kw)
    assert c.capa_rala is not None and c.red.sizes[0] == 64 and c.vm is not None
    assert c.vm.circ[1].n == 65                                 # el circuito lateral ve el código
    assert len(c.phi) == 20 + 16                                # actor y crítico: entrada y ocultas
    rng = np.random.default_rng(1)
    for t in range(50):
        if t:
            c.resultado(int(rng.integers(4)), True, 1.0)
        c.percibir(rng.random(20), None)
    k = c.k_spk * 4
    assert c.cuenta["spk_rala_percibir"] == pytest.approx(50 * k)
    assert c.cuenta["spk_rala_aprender"] == pytest.approx(c.cuenta["eventos"] * k)
    assert c._x_prev.sum() == 4                                 # aprende con el código ralo
    # los spikes de percibir incluyen los de la capa: la misma red sin la capa no los tiene
    s = CerebroTasas(20, 6, G, np.random.default_rng(0), **kw)
    assert s.capa_rala is None and s.cuenta["spk_rala_percibir"] == 0
    s.percibir(rng.random(20), None)
    sp, _ = s.actividad()
    e = s.red.forward(s._x_prev)
    assert sp == int(round(s.k_spk * float(sum(x.sum() for x in e[1:]))))


def test_red_de_los_bancos_con_capa_rala():
    hp = {"eta": 0.01, "eps": 0.3, "N": 256, "k": 32}
    net = XE.construir("h3c_lo_vm_ra", [784, 64, 64, 10], hp, 0)
    assert net.sizes == [256, 64, 64, 10] and net.capa_rala.n_entrada == 784
    assert net.vm is not None and net.vm.circ[1].n == 257
    rng = np.random.default_rng(0)
    Xb = rng.random((5, 784)).astype(np.float32)
    E = net.forward(Xb)
    assert (E[0].sum(1) == 32).all()
    sin = XE.SPK_POR_UNIDAD * float(sum(e.sum(1).mean() for e in E[1:]))
    assert net.actividad(Xb) == pytest.approx(sin + XE.SPK_POR_UNIDAD * 32)
    net.train_batch(Xb, np.arange(5))
    sin_capa = XE.construir("h3c_lo_vm", [784, 64, 64, 10], {"eta": 0.01, "eps": 0.3}, 0)
    assert sin_capa.capa_rala is None and sin_capa.sizes[0] == 784


def test_fabrica_condiciones_de_la_capa_rala():
    crit = json.loads(CRIT.read_text())
    d = dict(crit["diseno"], rala_k=8, eta_rala=0.1)
    for cond, eta, k in (("ra", 0.1, 8), ("ra_k4_0.3", 0.3, 4), ("ra_k16_0.03", 0.03, 16)):
        c = X.fabrica(cond, 2514, d, 3)(20, 6, G, np.random.default_rng(0))
        assert c.capa_rala.N == 128 and c.capa_rala.k == k and c.red.eta == pytest.approx(eta)
        assert c.vm is not None and c.vm.eps == 0.3 and c.red.salida == "logodds" and c.periodo_critico == 4000
    base = X.fabrica("vm", 2514, d, 3)(20, 6, G, np.random.default_rng(0))
    assert base.capa_rala is None and base.red.eta == pytest.approx(0.3)
    for cond in ("pc", "lo", "g3"):                              # las condiciones viejas no cambian
        assert X.fabrica(cond, 2514, d, 3)(20, 6, G, np.random.default_rng(0)).capa_rala is None


def test_preinscripcion_semillas_y_grillas():
    crit = json.loads(CRIT.read_text())
    s = crit["semillas_medicion"]
    assert s == list(range(2514, 2786)) and not set(s) & set(range(2242, 2514))
    assert crit["calibracion"]["grilla"] == {"k": [4, 8, 16], "eta": [0.1, 0.3]}
    assert crit["margenes"] == {"vida": 0.1, "anticipacion": 0.03, "balance": 1e-05}
    assert crit["diseno"]["rala_n"] == 128 and crit["principal"] == "ra" and crit["control"] == "vm"
    usadas = set()
    for f in (RAIZ / "results" / "mundo").glob("*/*.json"):
        if f.parent.name == "necesidad_ra":
            continue
        m = re.search(r"_s(\d+)\.json$", f.name)
        if m:
            usadas.add(int(m.group(1)))
    assert not usadas & set(s)
    cb = json.loads(CRIT_B.read_text())
    assert cb["N"] == XE.N_RA == 1024 and cb["semillas_medicion"] == list(range(10))
    if cb["k_bancos"] is not None and crit["diseno"]["rala_k"] is not None:
        assert cb["k_bancos"] == 8 * crit["diseno"]["rala_k"]


def test_calibracion_de_la_capa_rala_con_borde(monkeypatch):
    monkeypatch.setattr(X, "correr", lambda conds, semillas, prefijo=X.PREFIJO: None)

    def hecho(nombre):
        k, eta = nombre.split("_")[2][1:], float(nombre.split("_")[3])
        return {"pred_real_acierto": 0.9 - abs(eta - 0.9) / 10, "vida": 100.0 - int(k),
                "balance_por_paso": 0.0, "energia_rala_por_paso": 0.0}
    monkeypatch.setattr(X, "_hecho", hecho)
    r = X.calibrar_ra([4, 8, 16], [0.1, 0.3], semillas=(100,))
    # 0.9 queda en el borde y se prueba; el empate en anticipación lo decide la vida (k 4)
    assert r["elegido"] == {"k": 4, "eta": 0.9} and r["probados"]["4"] == [0.1, 0.3, 0.9, 3.0]


def test_serie_de_actividad_sin_la_capa_rala():
    crit = json.loads(CRIT.read_text())
    d = dict(crit["diseno"], rala_k=4, eta_rala=0.3, horizonte=1000)
    r = X.vida("ra", 100, d)
    w = r["serie_actividad"][0]
    assert w[0] == 1000
    assert w[1] == pytest.approx((r["spk_percibir"] - r["spk_rala_percibir"]) / 1000, abs=0.01)
    assert r["energia_rala_por_paso"] == pytest.approx(
        (r["spk_rala_percibir"] + r["spk_rala_aprender"]) * crit["diseno"]["mundo"]["por_spike"] / 1000)
