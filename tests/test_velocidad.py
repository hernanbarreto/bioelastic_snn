"""Velocidad de aprendizaje (README 6.25): repaso despierto (H1) y tercer factor en las ocultas (H2)."""
from __future__ import annotations

import copy

import numpy as np
import pytest
from bases import SIN_RAMAS

from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.genoma import Genoma
from bioelastic.mundo.pong import VERSIONES, AgentePong, ConfigPong, jugar
from bioelastic.mundo.repaso_despierto import MemoriaReciente, Transicion

CFG = ConfigPong()


def _jugar(kw, pasos=1500, semilla=100):
    nombre = "_test_" + "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
    VERSIONES[nombre] = kw
    try:
        ag = AgentePong(CFG, semilla, nombre)
        r = jugar(ag, CFG, semilla, pasos)
    finally:
        VERSIONES.pop(nombre)
    return ag, r


def _cerebro(genes=None, **kw):
    g = Genoma.defecto().valores()
    if genes:
        g = g.con(**genes)
    return CerebroTasas(10, 3, g, np.random.default_rng(0), sentidos=np.arange(8), semilla=3, **kw)


def test_sin_disparo_el_repaso_no_cambia_la_vida():
    """Con kappa infinito la red nunca repasa: la vida es la de la red sin ramas, paso por paso."""
    _, r0 = _jugar(dict(SIN_RAMAS))          # con esas piezas no hay ramas
    ag, r1 = _jugar({"repaso": {"kappa": float("inf"), "largo": 16}})
    assert ag.memoria is not None and ag.red.cuenta["barridos"] == 0
    assert r0["eventos"] == r1["eventos"] and r0["spikes_por_paso"] == r1["spikes_por_paso"]


def test_tercer_factor_nulo_no_cambia_la_vida():
    _, r0 = _jugar(dict(SIN_RAMAS))          # con esas piezas no hay ramas
    ag, r1 = _jugar({"tercer_factor": 1e-30})
    assert ag.red.cuenta["eventos_tf"] > 0
    assert r0["eventos"] == r1["eventos"]


def test_el_default_no_trae_las_piezas():
    ag = AgentePong(CFG, 0)
    assert ag.memoria is None and ag.red.rd is None and ag.red.capas_tf == []


def test_memoria_guarda_transiciones_y_las_devuelve_de_la_mas_reciente():
    class Red:
        rd = {"largo": 3}
        ultimo_resultado = (2, True)
        pedidas = 0
        recibidas = None

        def quiere_repasar(self):
            return self.pedidas

        def repasar(self, lista):
            self.recibidas = lista

    red = Red()
    m = MemoriaReciente.para(red)
    for t in range(5):
        x = np.full(4, float(t))
        m.tras_aprender(red, x, r=0.1 * t, ganancia=1.0)
        m.tras_actuar(x, np.zeros(3), 0.5, t % 3)
    assert len(m.tr) == 3                                  # capacidad: las últimas 3
    assert [tr.x[0] for tr in m.tr] == [1.0, 2.0, 3.0]
    assert all(tr.x_sig[0] == tr.x[0] + 1 for tr in m.tr)  # la entrada siguiente
    assert m.tr[-1].r == pytest.approx(0.4) and m.tr[-1].simbolo == 2 and m.tr[-1].valido
    red.pedidas = 2
    assert m.tras_aprender(red, np.full(4, 5.0), 0.0, 1.0) == 2
    assert [tr.x[0] for tr in red.recibidas] == [4.0, 3.0]   # la más reciente primero


def test_dormido_la_memoria_se_vacia():
    class Red:
        rd = {"largo": 4}
        durmiendo = True
    m = MemoriaReciente.para(Red())
    m.tras_actuar(np.zeros(2), np.zeros(2), 1.0, 0)
    assert m.tras_aprender(Red(), np.zeros(2), 0.0, 1.0) == 0 and not m.tr and m._abierta is None


def test_disparo_por_sorpresa_con_periodo_refractario():
    c = _cerebro(repaso={"kappa": 3.0, "largo": 5})
    c._esc_delta = 1.0
    c.percibir(np.ones(10) * 0.3, None)
    c.aprender(0.5, 1.0)
    assert c.quiere_repasar() == 0                 # |delta| / escala = 0.5 < 3
    c.aprender(4.0, 1.0)
    assert c.quiere_repasar() == 5                 # sorpresa: repasa las últimas 5
    assert c.quiere_repasar() == 0                 # período refractario
    for _ in range(5):
        c.resultado(0, False, 0.0, E=0.5)
    c._esc_delta = 1.0
    c.aprender(4.0, 1.0)
    assert c.quiere_repasar() == 5
    c.pendientes = 3                                # dormida no repasa
    c._refractario = 0
    assert c.quiere_repasar() == 0


def _transiciones(n, rng, nx=10):
    out = []
    for _ in range(n):
        t = Transicion(rng.random(nx), int(rng.integers(3)), np.zeros(3), 0.5)
        t.r, t.gan, t.simbolo, t.valido, t.x_sig = float(rng.normal()), 1.0, int(rng.integers(4)), True, rng.random(nx)
        out.append(t)
    return out


def test_repasar_no_toca_el_estado_en_linea_y_se_cobra():
    c = _cerebro(repaso={"kappa": 3.0, "largo": 8})
    rng = np.random.default_rng(1)
    for t in range(50):
        c.resultado(int(rng.integers(4)), True, 0.3, E=0.5)
        c.percibir(rng.random(10), None)
        c.aprender(float(rng.normal()), 1.0)
        c.actuar(np.zeros(3), 0.5)
    antes = {"phi": c.phi.copy(), "pred": c.pred.copy(), "eleg_a": c.W_a.eleg.copy(), "eleg_c": c.w_c.eleg.copy(),
             "error": c.error, "lam": {l: v.copy() for l, v in c.vm.lam.items()},
             "hebb": {l: ci.syn_hebb for l, ci in c.vm.circ.items()}, "W1": c.red.W[1].copy(), "Wa": c.W_a.w.copy()}
    spk0, syn0 = c._spk, c._syn
    c.repasar(_transiciones(8, rng))
    assert np.array_equal(c.phi, antes["phi"]) and np.array_equal(c.pred, antes["pred"])
    assert np.array_equal(c.W_a.eleg, antes["eleg_a"]) and np.array_equal(c.w_c.eleg, antes["eleg_c"])
    assert c.error == antes["error"]
    assert all(np.array_equal(c.vm.lam[l], antes["lam"][l]) for l in c.vm.lam)
    assert all(ci.syn_hebb == antes["hebb"][l] for l, ci in c.vm.circ.items())
    assert not np.array_equal(c.W_a.w, antes["Wa"]) and not np.array_equal(c.red.W[1], antes["W1"])
    assert c._spk > spk0 and c._syn > syn0
    assert c.cuenta["repasadas"] == 8 and c.cuenta["barridos"] == 1
    assert c.cuenta["spk_repaso"] == c._spk - spk0 and c.cuenta["syn_repaso"] == c._syn - syn0


def test_repaso_invertido_propaga_el_valor_hacia_atras():
    """Una recompensa al final de una cadena de estados con rasgos ortogonales (el actor y el crítico
    leen solo la entrada): en un barrido invertido el valor llega al primer estado; en orden directo, no."""
    X = [np.eye(10)[i] for i in range(6)]

    def cadena():
        out = []
        for i in range(5):
            t = Transicion(X[i], 0, np.zeros(3), 0.5)
            t.r, t.gan, t.x_sig = (1.0 if i == 4 else 0.0), 1.0, X[i + 1]
            out.append(t)
        return out

    def valor0(orden):
        c = _cerebro({"eta_critico": 0.2}, repaso={"kappa": 3.0, "largo": 8}, plasticidad="reservorio",
                     escala_rasgos=0.0)
        tr = cadena()
        c.repasar(tr[::-1] if orden == "inverso" else tr)
        return float(c.w_c.w[0] @ c._reactivar(X[0])[2])

    assert valor0("inverso") > 0 and valor0("directo") == 0.0


def test_tercer_factor_solo_en_las_ocultas_con_elegibilidad():
    c = _cerebro(tercer_factor=0.1)
    assert c.capas_tf == [1, 2] and set(c.E_tf) == {1, 2}
    rng = np.random.default_rng(3)
    c.resultado(0, True, 0.3, E=0.5)
    c.percibir(rng.random(10), None)
    c.actuar(np.zeros(3), 0.5)
    E1 = {l: v.copy() for l, v in c.E_tf.items()}
    assert all(np.abs(v).sum() > 0 for v in E1.values())
    c.resultado(1, True, 0.3, E=0.5)
    c.percibir(rng.random(10), None)
    W = [w.copy() if w is not None else None for w in c.red.W]
    c.aprender(1.0, 1.0)                     # período crítico: la compuerta abre
    assert not np.array_equal(c.red.W[1], W[1]) and not np.array_equal(c.red.W[2], W[2])
    c.actuar(np.zeros(3), 0.5)
    gl = c.g.gamma * c.g.lam
    psi = c._psi_tf(c._e, np.eye(3)[0], c.pi)       # la traza decae con gamma lambda
    assert c.cuenta["syn_tf"] > 0 and c.cuenta["eventos_tf"] == 1
    W3 = c.red.W[3].copy()
    c.aprender(1.0, 1.0)
    assert np.array_equal(c.red.W[3], W3)    # la salida (anticipación) no recibe el tercer factor
    assert gl < 1 and psi[1].shape == c.E_tf[1].shape
    assert _cerebro(tercer_factor=0.1, plasticidad="reservorio").capas_tf == []


def test_repaso_y_tercer_factor_en_breakout_y_w4():
    from bioelastic.mundo import breakout as BK
    from bioelastic.mundo.juegos import AgenteCerebro, vivir
    VERSIONES["_t_rdtf"] = {"repaso": {"kappa": 2.0, "largo": 8}, "tercer_factor": 0.01}
    try:
        ag = AgenteCerebro(BK.Interfaz, 100, "_t_rdtf")
        vivir(ag, BK.MundoBreakout(BK.ConfigBreakout(), 100), 800)
    finally:
        VERSIONES.pop("_t_rdtf")
    assert ag.red.cuenta["barridos"] > 0 and ag.red.cuenta["eventos_tf"] > 0
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import exp_necesidad as X
    d = copy.deepcopy(X.diseno())
    d.update({"horizonte": 600, "eta_modos": 0.3, "eps_modos": 0.3, "repaso": {"kappa": 2.0, "largo": 8},
              "tercer_factor": 0.01})
    d["crianza"] = dict(d["crianza"], pasos=200)
    r = X.vida("rdtf", 100, d)
    assert r["vida"] > 0 and r["barridos"] > 0 and r["eventos_tf"] > 0
    assert r["energia_repaso_por_paso"] > 0 and r["energia_tf_por_paso"] > 0


def test_banco_sin_disparo_es_el_default_y_con_disparo_repasa():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import exp_externo as X
    rng = np.random.default_rng(0)
    sizes = [20, 16, 16, 10]
    Xs = rng.random((200, 20)).astype(np.float32)
    ys = rng.integers(10, size=200)
    a = X.construir("h3c_lo_vm", sizes, {"eta": 0.1, "eps": 0.3}, 5)
    b = X.construir("h3c_lo_vm_rd", sizes, {"eta": 0.1, "eps": 0.3, "kappa": float("inf"), "largo": 8}, 5)
    for i in range(0, 200, 10):
        assert np.array_equal(a.train_batch(Xs[i:i + 10], ys[i:i + 10]), b.train_batch(Xs[i:i + 10], ys[i:i + 10]))
        assert b.quiere_repasar() == 0
    assert np.array_equal(a.W[1], b.W[1])
    c = X.construir("h3c_lo_vm_rd", sizes, {"eta": 0.1, "eps": 0.3, "kappa": 0.0, "largo": 8}, 5)
    c.train_batch(Xs[:10], ys[:10])
    assert c.quiere_repasar() == 8 and c.quiere_repasar() == 0
    lam = {l: v.copy() for l, v in c.vm.lam.items()}
    c.repasar(Xs[:8], ys[:8], 4)
    assert c.repasadas == 8 and all(np.array_equal(c.vm.lam[l], lam[l]) for l in lam)
