"""Tests de la prueba formal de la salida en log-odds (README 3.9 y 6.12): el cerebro en tasas
(bioelastic/mundo/cerebro.py), el experimento en el mundo (experiments/exp_necesidad.py) y los bancos
externos (experiments/exp_externo.py)."""
import json
import os
import pathlib
import re
import sys

import numpy as np
import pytest

from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas, _RedH3c

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "3")
import exp_externo as XE  # noqa: E402
import exp_necesidad as X  # noqa: E402

CRIT = RAIZ / "results" / "mundo" / "criterios_necesidad_lo.json"


def _grad(f, z, eps=1e-6):
    return np.array([(f(z + eps * np.eye(len(z))[k]) - f(z - eps * np.eye(len(z))[k])) / (2 * eps)
                     for k in range(len(z))])


def test_salida_h3c_es_el_error_cuadratico_y_logodds_la_entropia_cruzada():
    """En la salida, H3c da exactamente menos el gradiente de (t - e)^2 / 2 respecto de z = W x + b
    (el recorte no actúa con pb 0.5, amp 0.125 y gain 4), y la salida en log-odds, menos el gradiente
    de la entropía cruzada binaria dividido por gain."""
    rng = np.random.default_rng(0)
    for semilla in range(5):
        h3c = _RedH3c([6, 5, 4], 0.1, semilla)
        lo = _RedH3c([6, 5, 4], 0.1, semilla, salida="logodds")
        x = rng.random(6).astype(np.float32)
        t = np.eye(4)[semilla % 4]
        e = h3c.forward(x)
        z = h3c.W[2].astype(np.float64) @ e[1].astype(np.float64) + h3c.b[2]
        f = lambda zz: 1.0 / (1.0 + np.exp(-(h3c.gain * zz - 2.0)))
        mse = lambda zz: 0.5 * np.sum((t - f(zz)) ** 2)
        ce = lambda zz: -np.sum(t * np.log(f(zz)) + (1 - t) * np.log(1 - f(zz)))
        assert np.allclose(h3c.deltas(e, t.astype(np.float32))[2], -_grad(mse, z), atol=1e-5)
        assert np.allclose(lo.deltas(e, t.astype(np.float32))[2], -_grad(ce, z) / h3c.gain, atol=1e-5)


def test_logodds_solo_cambia_la_salida_y_desaprende_lo_saturado():
    h3c, lo = _RedH3c([6, 5, 4], 0.1, 1), _RedH3c([6, 5, 4], 0.1, 1, salida="logodds")
    e = h3c.forward(np.ones(6, np.float32))
    e[2] = np.array([0.999, 0.001, 0.5, 0.5], np.float32)
    t = np.array([0, 1, 0, 1], np.float32)
    dh, dl = h3c.deltas(e, t), lo.deltas(e, t)
    assert np.allclose(dl[2], t - e[2])
    assert abs(dh[2][0]) < 0.01 and abs(dh[2][1]) < 0.01      # H3c: la saturación anula el cambio
    assert dl[2][0] < -0.99 and dl[2][1] > 0.99
    # las ocultas usan la regla de H3c con el delta de la salida que reciben por Y
    h = lo.gain * (1 - e[1])
    p = np.clip(lo.pb + lo.amp * h * (lo.Y[1] @ dl[2]), 0.0, 1.0)
    assert np.allclose(dl[1], (p - lo.pb) * e[1] / lo.amp, atol=1e-6)


def test_cerebro_por_defecto_y_salida_invalida():
    """Desde la prueba formal de 6.12, la salida en log-odds es el default del cerebro y del agente;
    las condiciones viejas del experimento fijan la salida de H3c."""
    from bioelastic.mundo import Agente
    G = Genoma.defecto().valores()
    c = CerebroTasas(20, 6, G, np.random.default_rng(0), ocultas=(8, 8), semilla=3)
    assert c.red.salida == "logodds"
    # desde la prueba formal de 6.14, también la velocidad por modo; la tasa, 0.3 entonces y 0.1 desde la 0.4.0 (6.37)
    assert c.vm is not None and c.vm.eps == 0.3 and c.red.eta == pytest.approx(0.1)
    ag = Agente(semilla=1, K=3).red
    assert ag.red.salida == "logodds" and ag.vm is not None
    crit = json.loads(CRIT.read_text())
    f = X.fabrica("pc", 1, dict(crit["diseno"], eta_logodds=0.1), 3)
    c_pc = f(20, 6, G, np.random.default_rng(0))
    assert c_pc.red.salida == "h3c" and c_pc.vm is None
    with pytest.raises(ValueError):
        CerebroTasas(20, 6, G, np.random.default_rng(0), ocultas=(8, 8), semilla=3, salida="otra")


def test_fabrica_de_las_condiciones_lo():
    crit = json.loads(CRIT.read_text())
    d = dict(crit["diseno"], eta_logodds=0.3)
    G = Genoma.defecto().valores()
    for cond, eta in (("lo", 0.3), ("lo_0.03", 0.03), ("d_lo", 0.3), ("pc", d["red_tasas"]["eta"])):
        f = X.fabrica(cond, 1426, d, 3)
        c = f(20, 6, G, np.random.default_rng(0))
        assert c.red.eta == pytest.approx(eta)
        assert c.red.salida == ("h3c" if cond == "pc" else "logodds")
        assert c.periodo_critico == d["crianza"]["pasos"]
        assert c.compuerta == "alostatica_informacion"
        assert c.capas == ([3] if cond == "d_lo" else [1, 2, 3])


def test_semillas_preinscritas_son_nuevas():
    crit = json.loads(CRIT.read_text())
    s = crit["semillas_medicion"]
    assert s == list(range(1426, 1698)) and len(s) == 272
    usadas = set()
    for f in (RAIZ / "results" / "mundo").glob("*/*.json"):
        if f.parent.name == "necesidad_lo":
            continue
        m = re.search(r"_s(\d+)\.json$", f.name)
        if m:
            usadas.add(int(m.group(1)))
    assert not usadas & set(s)
    assert crit["criterios"]["velocidad"]["umbral_pasos"] == 1000
    assert crit["margenes"]["vida"] == 0.1


def test_calibracion_con_regla_del_borde(monkeypatch):
    # anticipación que crece con la tasa hasta 0.9: la elegida queda en el borde y se extiende
    antic = lambda eta: 0.5 + 0.3 * min(eta, 0.9)
    corridos = []
    monkeypatch.setattr(X, "correr", lambda conds, semillas, prefijo=X.PREFIJO: corridos.extend(conds))
    monkeypatch.setattr(X, "_hecho", lambda nombre: {"pred_real_acierto": antic(float(nombre.split("_")[2])),
                                                     "vida": 1000.0})
    r = X.calibrar_lo([0.03, 0.1, 0.3], semillas=(100, 101))
    assert r["probados"] == [0.03, 0.1, 0.3, 0.9, 3.0]
    assert r["elegido"] == 0.9                  # 3.0 empata dentro de 0.005 con 0.9 y la vida empata
    assert "lo_0.9" in corridos and "lo_3" in corridos


def test_redtasas_h3c_lo():
    red = XE.construir("h3c_lo", [10, 6, 4], {"eta": 0.1}, 0)
    ref = XE.construir("h3c", [10, 6, 4], {"eta": 0.1}, 0)
    assert red.regla_salida == "logodds" and ref.regla_salida == "h3c"
    rng = np.random.default_rng(0)
    X_, y = rng.random((5, 10)).astype(np.float32), rng.integers(0, 4, 5)
    E = red.forward(X_)
    T = np.eye(4, dtype=np.float32)[y]
    assert np.allclose(red.deltas(E, T)[2], T - E[2])
    crit = json.loads((RAIZ / "results" / "externo" / "criterios_logodds.json").read_text())
    for banco, g in crit["calibracion"]["grillas"].items():
        assert g == XE.GRILLAS[banco]["h3c"]


def test_acierto_por_tipo_sin_tipos_de_cambio():
    """En W2 los cambios de reglas no tienen tipo (estaciones): acierto_por_tipo no aplica."""
    assert X.acierto_por_tipo([(1, 1), (5, 0)], [3], [None]) == {}
    assert X.acierto_por_tipo([(1, 1), (5, 0)], [3], ["nueva"])["nueva"] == 0.0
