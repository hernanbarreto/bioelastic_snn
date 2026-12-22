"""Batería de juegos: mundos de Breakout (MinAtar) y MountainCar (Gymnasium), sus interfaces delgadas,
el agente con el cerebro y el RL chico (README 6.20)."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("minatar")
pytest.importorskip("gymnasium")

from bioelastic.mundo import breakout as BK  # noqa: E402
from bioelastic.mundo import montana as MC  # noqa: E402
from bioelastic.mundo.cerebro import CerebroTasas  # noqa: E402
from bioelastic.mundo.juegos import AgenteAzar, AgenteCerebro, media_movil_episodios, paso_hasta, vivir  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda, AgenteDQN  # noqa: E402

RAIZ = pathlib.Path(__file__).resolve().parents[1]
CB = BK.ConfigBreakout()
CM = MC.ConfigMontana()


# ---------------------------------------------------------------------- Breakout
def test_breakout_es_minatar_con_acciones_pegajosas_y_conjunto_minimo():
    m = BK.MundoBreakout(CB, 0)
    assert m.env.sticky_action_prob == 0.1
    assert [m.env.env.action_map[i] for i in BK.ACCION_MINATAR] == ["l", "n", "r"]
    o = m.observar()
    assert o.nuevo and o.by == 3 and o.bx in (0, 9) and o.pos == 4
    assert o.columnas.tolist() == [3] * 10


def test_breakout_energia_ladrillo_perdida_y_episodios_en_la_misma_vida():
    c = replace(CB, pegajosa=0.0)
    m = BK.MundoBreakout(c, 1)
    E0 = m.E
    # la paleta se queda quieta lejos: la pelota cae y termina el episodio
    g = m.env.env
    g.pos = 0 if g.ball_x == 9 else 9
    ladrillos = perdidas = 0
    t_perdida = None
    for t in range(40):
        E_prev = m.E
        o = m.paso(BK.QUIETO)
        esperado = E_prev - c.basal + c.pago_ladrillo * o.ladrillos - (c.costo_perdida if o.perdida else 0.0)
        assert o.E == pytest.approx(min(esperado, c.E_max))
        ladrillos += o.ladrillos
        if o.perdida:
            perdidas += 1
            t_perdida = t
            assert o.fin and o.nuevo and o.antes is not None and o.antes.by == 9
            # el episodio siguiente empieza en el mismo paso, con los ladrillos repuestos
            assert o.by == 3 and o.columnas.tolist() == [3] * 10
            break
    assert perdidas == 1 and t_perdida is not None
    assert len(m.episodios) == 1 and m.episodios[0][4] and m.episodios[0][3] == t_perdida + 1
    assert m.E < E0


def test_breakout_codificacion_y_simbolo():
    o = BK.ObsBreakout(bx=6, by=7, tx=5, ty=6, pos=4, columnas=np.array([3, 2, 0, 3, 3, 3, 3, 3, 3, 1]),
                       ladrillos=0, perdida=False, E=0.5, nuevo=False, r_juego=0.0, fin=False, corte=False,
                       antes=None, direccion=2)
    x = BK.codificar(o, BK.DER)
    assert x.shape == (BK.N_SENTIDOS,) and BK.N_SENTIDOS == 68
    rel = 6 - 4 + 9
    assert x[rel] == pytest.approx(0.1 + 0.9 * 7 / 9) and x[:BK.N_REL].sum() == pytest.approx(x[rel])
    k = BK.N_REL
    assert x[k + 7] == 1 and x[k + 10 + 6] == 1 and x[k + 20 + 4] == 1 and x[k:k + 30].sum() == 3
    k += 30
    assert x[k + 2] == 1 and x[k + 3 + 2] == 1 and x[k:k + 6].sum() == 2       # dx = +1, dy = +1
    k += 6
    assert x[k:k + 10].tolist() == pytest.approx([1, 2 / 3, 0, 1, 1, 1, 1, 1, 1, 1 / 3])
    assert x[k + 10 + BK.DER] == 1 and x[-3:].sum() == 1
    assert BK.simbolo(o) == 2                                                     # abajo-derecha
    assert BK.simbolo(o._replace(tx=7, ty=8)) == 0                                # arriba-izquierda
    assert BK.simbolo(o._replace(ty=7)) == -1                                     # no diagonal
    assert BK.simbolo(o._replace(nuevo=True)) == -1
    assert BK.codificar(o._replace(nuevo=True), -1)[BK.N_REL + 30:BK.N_REL + 36].sum() == 0


def test_breakout_el_simbolo_es_la_direccion_interna_cuando_es_diagonal():
    m = BK.MundoBreakout(CB, 3)
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(3000):
        prev = m.observar()
        o = m.paso(int(rng.integers(3)))
        s = BK.simbolo(o)
        if s >= 0 and not prev.nuevo:
            n += 1
            # la dirección mostrada por el rastro es la que llevó la pelota en este paso
            dx, dy = BK.desplazamiento(o)
            assert (dx < 0) == (s in (0, 3)) and (dy < 0) == (s in (0, 1))
    assert n > 1000


def test_breakout_controles_y_azar():
    """El azar rompe menos de un ladrillo por episodio; el seguidor y el interceptor, varios, y su
    energía no cae (la economía paga a quien juega bien y cobra a quien no)."""
    r = vivir(AgenteAzar(3, 100), BK.MundoBreakout(CB, 100), 5000)
    assert BK.retornos(r).mean() < 0.7 and r["E_final"] < 0
    for A in (BK.AgenteSeguidor, BK.AgenteInterceptor):
        r = vivir(A(), BK.MundoBreakout(CB, 100), 5000)
        assert BK.retornos(r).mean() > 4 and r["E_final"] > 0.3


def test_breakout_llegada_desplegando_rebotes():
    c = replace(CB, pegajosa=0.0)
    for s in range(20):
        m = BK.MundoBreakout(c, s)
        g = m.env.env
        g.brick_map[:] = 0
        g.brick_map[0, 0] = 1           # un ladrillo fuera del camino: no se reponen las filas
        o = m.observar()
        pred = BK.llegada(o)
        for _ in range(30):
            o = m.paso(BK.QUIETO)
            if o.by == 8 and o.direccion in (2, 3):
                assert o.bx == pred
                break


# ---------------------------------------------------------------------- MountainCar
def test_montana_dinamica_de_gymnasium_y_corte_a_200():
    import gymnasium as gym
    m = MC.MundoMontana(CM, 7)
    ref = gym.make("MountainCar-v0").unwrapped
    ref.reset(seed=0)
    ref.state = np.array([m.observar().x, m.observar().v])
    rng = np.random.default_rng(1)
    for t in range(199):
        a = int(rng.integers(3))
        st, *_ = ref.step(a)
        o = m.paso(a)
        assert o.x == pytest.approx(float(st[0]), abs=1e-6) and o.v == pytest.approx(float(st[1]), abs=1e-7)
        assert not o.nuevo
    o = m.paso(1)
    assert o.corte and not o.fin and o.nuevo and o.antes is not None and o.v == 0.0
    assert -0.6 <= o.x <= -0.4
    assert m.episodios == [[0, 200, -200.0, 200, False]]


def test_montana_energia_y_cima():
    m = MC.MundoMontana(CM, 2)
    E0 = m.E
    o = m.paso(MC.NADA, spikes=1000, sinapsis=500)
    assert o.E == pytest.approx(E0 - CM.basal - CM.por_spike * 1000 - CM.por_sinapsis * 500)
    m.env.state = np.array([0.49, 0.03])
    m.E = 0.2
    o = m.paso(MC.DER)
    assert o.fin and o.cima and o.nuevo and o.E == pytest.approx(0.2 - CM.basal + CM.pago_cima)
    assert m.episodios[-1][4] and m.episodios[-1][3] == 2


def test_montana_codigo_de_lugar_y_simbolo():
    x = MC.lugar(-0.3, 0.0)
    assert x.shape == (81,) and 0 < x.max() <= 1
    k = int(np.argmax(x))
    u = (-0.3 - MC.POS_MIN) / (MC.POS_MAX - MC.POS_MIN)
    assert k // 9 == int(round(u * 8)) and k % 9 == 4
    assert (x > 0.3).sum() <= 9
    o = MC.ObsMontana(-0.3, 0.01, 0.5, False, -1.0, False, False, None, False)
    assert MC.simbolo(o) == 3 and MC.simbolo(o._replace(x=-0.9)) == 2
    assert MC.simbolo(o._replace(v=-0.01)) == 1 and MC.simbolo(o._replace(x=-0.9, v=-0.01)) == 0
    assert MC.simbolo(o._replace(nuevo=True)) == -1
    c = MC.codificar(o, MC.IZQ)
    assert c.shape == (MC.N_SENTIDOS,) and c[MC.N_LUGAR + MC.IZQ] == 1


def test_montana_bombeo_llega_y_azar_no():
    r = vivir(MC.AgenteBombeo(), MC.MundoMontana(CM, 100), 4000)
    assert MC.exitos(r).all() and MC.largos(r).mean() < 140 and r["E_final"] > 0.5
    r = vivir(AgenteAzar(3, 100), MC.MundoMontana(CM, 100), 4000)
    assert not MC.exitos(r).any() and r["E_final"] < 0


# ---------------------------------------------------------------------- agente y RL
@pytest.mark.parametrize("juego", [BK, MC])
def test_agente_cerebro_sin_piezas_nuevas(juego):
    for v in ("default", "h3c_sin_modos", "logodds_sin_modos"):
        ag = AgenteCerebro(juego.Interfaz, 3, v)
        assert type(ag.red) is CerebroTasas
        ref = CerebroTasas(juego.N_SENTIDOS + 2, 3, ag.g, np.random.default_rng(0), semilla=3,
                           sentidos=np.arange(juego.N_SENTIDOS), **VERSIONES[v])
        assert ag.red.red.sizes == ref.red.sizes and ag.red.red.salida == ref.red.salida
        assert (ag.red.vm is None) == (ref.vm is None)
        for W, Wr in zip(ag.red.red.W[1:], ref.red.W[1:]):
            assert np.array_equal(W, Wr)


@pytest.mark.parametrize("juego,mundo,cfg", [(BK, BK.MundoBreakout, CB), (MC, MC.MundoMontana, CM)])
def test_agente_cerebro_aprende_y_paga(juego, mundo, cfg):
    ag = AgenteCerebro(juego.Interfaz, 5)
    m = mundo(cfg, 5)
    r = vivir(ag, m, 1500)
    c = ag.red.cuenta
    assert c["validos"] > 500 and c["eventos"] > 0 and c["syn_red"] > 0
    assert r["spikes_por_paso"] > 100 and m.gasto > 1500 * cfg.basal
    # la misma semilla da la misma vida
    r2 = vivir(AgenteCerebro(juego.Interfaz, 5), mundo(cfg, 5), 1500)
    assert r["episodios"] == r2["episodios"] and r["E_final"] == r2["E_final"]


def test_grabar_no_cambia_la_vida():
    a = vivir(AgenteCerebro(BK.Interfaz, 2, "h3c_sin_modos"), BK.MundoBreakout(CB, 2), 800)
    b = vivir(AgenteCerebro(BK.Interfaz, 2, "h3c_sin_modos"), BK.MundoBreakout(CB, 2), 800, grabar=[(100, 200)])
    assert a["episodios"] == b["episodios"] and a["E_final"] == b["E_final"]
    assert len(b["grabacion"][0]["cuadros"]) == 100 and b["grabacion"][0]["cuadros"][0][0] == 101


def test_ac_lambda_gradientes():
    ag = AgenteACLambda(BK.Interfaz, 1)
    rng = np.random.default_rng(0)
    s = rng.random(BK.N_SENTIDOS)
    a = 2

    def pot(P):
        old, ag.P = ag.P, P
        _, _, _, pi, V = ag._adelante(s)
        ag.P = old
        return V + 0.5 * np.log(pi[a])

    z, h, sg, pi, V = ag._adelante(s)
    W1, b1, Wp, bp, wv, bv = ag.P
    oh = np.eye(3)[a]
    dlog = 0.5 * (oh - pi)
    dz = (Wp @ dlog + wv) * ag._grad_h(z, sg)
    g = [np.outer(s, dz), dz, np.outer(h, dlog), dlog, h, np.ones(1)]
    for k in range(6):
        P = [p.copy() for p in ag.P]
        idx = tuple(int(rng.integers(0, n)) for n in P[k].shape)
        P[k][idx] += 1e-6
        f1 = pot(P)
        P[k][idx] -= 2e-6
        f0 = pot(P)
        assert (f1 - f0) / 2e-6 == pytest.approx(g[k][idx], rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("A,kw", [(AgenteDQN, dict(inicio=200, eps_pasos=1000)), (AgenteACLambda, {})])
def test_rl_corre_en_los_dos_juegos(A, kw):
    for juego, mundo, cfg in ((BK, BK.MundoBreakout, CB), (MC, MC.MundoMontana, CM)):
        ag = A(juego.Interfaz, 0, **kw)
        r = vivir(ag, mundo(cfg, 0), 1200)
        assert r["pasos"] == 1200 and len(r["episodios"]) >= 1
        assert all(np.isfinite(p).all() for p in (ag.P if hasattr(ag, "P") else ag.q.params()))


def test_dqn_terminal_y_corte():
    ag = AgenteDQN(MC.Interfaz, 0, inicio=10 ** 9)
    m = MC.MundoMontana(CM, 0)
    vivir(ag, m, 401)
    # los dos cortes por tiempo son transiciones no terminales
    assert ag.n == 400 and ag.D[:400].sum() == 0
    ag = AgenteDQN(BK.Interfaz, 0, inicio=10 ** 9)
    m = BK.MundoBreakout(CB, 0)
    r = vivir(ag, m, 300)
    assert ag.D[:ag.n].sum() == len(r["episodios"])


def test_media_movil_y_paso_hasta():
    E = [[i * 10, i * 10 + 10, float(i), 10, True] for i in range(150)]
    mm = media_movil_episodios(E, 100, 2)
    assert mm[0] == 0 and mm[9] == pytest.approx(4.5) and mm[149] == pytest.approx(np.mean(range(50, 150)))
    assert paso_hasta(E, 60, 100) == E[110][1]
    assert paso_hasta(E, 1000, 100) is None


def test_video_de_un_registro(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("sin ffmpeg")
    sys.path.insert(0, str(RAIZ / "experiments"))
    import juegos_video as JV
    for juego, mundo, cfg, ag in (("breakout", BK.MundoBreakout, CB, BK.AgenteSeguidor()),
                                  ("montana", MC.MundoMontana, CM, MC.AgenteBombeo())):
        r = vivir(ag, mundo(cfg, 0), 60, grabar=[(0, 20), (20, 40)])
        reg = {"juego": juego, "version": "seguidor" if juego == "breakout" else "bombeo", "semilla": 101,
               "codigo": "v0.3-dev · prueba", "cfg": {}, "grabacion": r["grabacion"]}
        json.dumps(reg)
        rutas = JV.videos_ventanas(reg, tmp_path, juego, resumen=10)
        assert all(p.exists() and p.stat().st_size > 1000 for p in rutas)
        JV.video_comparar([reg, reg], str(tmp_path / f"{juego}_c.mp4"))
        assert (tmp_path / f"{juego}_c.mp4").stat().st_size > 1000
