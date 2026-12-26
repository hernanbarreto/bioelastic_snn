"""Cota de la norma en la regla de Sanger del circuito lateral (README 6.27, 6.25 y 6.14): sin la cota, un salto de
potencia de la entrada manda los pesos laterales a infinito; con la cota no, y el cálculo es el mismo bit a
bit mientras no actúa."""
import numpy as np
import pytest

from bioelastic.dendritas import proyeccion as P
from bioelastic.dendritas.modos import VelocidadPorModo


def _hebb_sin_cota(self, R):
    if not self.P:
        return
    eta = self.alfa / self.P
    Y = R @ self.H.T
    C = np.tril(Y.T @ Y)
    dH = (Y.T @ R - C @ self.H) * (eta / len(R))
    self.H += dH.astype(self.dtype)
    self.syn_hebb += self.H.size


def _vivir(entradas, semilla=0):
    vm = VelocidadPorModo([32, 32], [1], 0.3, semilla)
    trazas = []
    with np.errstate(all="ignore"):
        for x in entradas:
            trazas.append(vm.traza(1, vm.aumentar(x[None].astype(np.float32))))
            if not np.isfinite(vm.circ[1].H).all():
                break
    return vm.circ[1], trazas


def _salto(f, n0=1000, n1=600, semilla=0):
    """Tasas casi apagadas y después una saturación de golpe, de amplitud f."""
    rng = np.random.default_rng(semilla)
    return np.concatenate([0.02 * rng.random((n0, 32)), f * (rng.random((n1, 32)) < 0.9)])


def test_sin_actuar_es_identica_bit_a_bit(monkeypatch):
    rng = np.random.default_rng(3)
    X = np.clip(rng.random(32) * (1 + 0.3 * rng.standard_normal((1500, 32))), 0, 1)
    c, t = _vivir(X)
    assert c.pasos_acotados == 0 and c.syn_hebb > 0
    monkeypatch.setattr(P.CircuitoLateral, "hebb", _hebb_sin_cota)
    c0, t0 = _vivir(X)
    assert np.array_equal(c.H, c0.H) and c.P == c0.P
    assert all(np.array_equal(a, b) for a, b in zip(t, t0))


@pytest.mark.parametrize("f", [3.0, 10.0])
def test_un_salto_de_potencia_no_diverge_y_el_circuito_se_recupera(f):
    acotados = 0
    for s in range(3):
        c, _ = _vivir(_salto(f, n1=8000, semilla=s), s)
        acotados += c.pasos_acotados
        n = np.linalg.norm(c.H, axis=1)
        assert np.isfinite(c.H).all() and n.max() <= P.NORMA_MAX + 1e-5
        assert n[0] == pytest.approx(1.0, abs=0.1)      # la primera componente vuelve al equilibrio
    assert acotados > 0


def test_sin_la_cota_el_mismo_salto_diverge(monkeypatch):
    monkeypatch.setattr(P.CircuitoLateral, "hebb", _hebb_sin_cota)
    assert any(not np.isfinite(_vivir(_salto(10.0, semilla=s), s)[0].H).all() for s in range(3))


@pytest.mark.parametrize("juego,semilla", [("pong", 7003), ("carro", 7000), ("carro", 7001), ("breakout", 7002)])
def test_una_vida_corta_del_default_es_identica_con_y_sin_la_cota(monkeypatch, juego, semilla):
    """La regla anterior y la nueva en la misma máquina: los mismos pesos, eventos y energía. Son vidas donde las
    primeras actualizaciones tienen la mayor potencia medida en las salidas laterales."""
    from bioelastic.mundo import breakout, carro
    from bioelastic.mundo.juegos import AgenteCerebro, vivir
    from bioelastic.mundo.pong import AgentePong, ConfigPong, jugar

    def vida():
        if juego == "pong":
            a = AgentePong(ConfigPong(), semilla)
            r = jugar(a, ConfigPong(), semilla, 2500)
            return a.red, {"eventos": r["eventos"], "E_final": r["E_final"]}
        mod, mundo = ((carro, carro.MundoCarro(carro.ConfigCarro(), semilla)) if juego == "carro"
                      else (breakout, breakout.MundoBreakout(breakout.ConfigBreakout(), semilla)))
        a = AgenteCerebro(mod.Interfaz, semilla)
        r = vivir(a, mundo, 2500)
        return a.red, {"eventos": r["episodios"], "E_final": r["E_final"]}

    a, ra = vida()
    monkeypatch.setattr(P.CircuitoLateral, "hebb", _hebb_sin_cota)
    b, rb = vida()
    assert ra["eventos"] == rb["eventos"] and ra["E_final"] == rb["E_final"]
    for l in a.capas:
        assert np.array_equal(a.red.W[l], b.red.W[l])
        assert np.array_equal(a.vm.circ[l].H, b.vm.circ[l].H)
        assert a.vm.circ[l].syn_hebb > 0 and a.vm.circ[l].pasos_acotados == 0
