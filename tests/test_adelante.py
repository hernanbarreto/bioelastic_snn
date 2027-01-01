"""Mirar adelante (mundo/adelante.py): apagada no cambia nada, encendida es la misma vida en el núcleo y en la referencia, y aprende qué le va a pasar."""
from __future__ import annotations

import os

import numpy as np
import pytest

from bioelastic.mundo import juegos, pong
from bioelastic.mundo import pacman as P
from bioelastic.mundo.adelante import Adelante

NUCLEO = pytest.mark.skipif(os.environ.get("BIOELASTIC_NUCLEO") != "1" or os.environ.get("OPENBLAS_CORETYPE") != "Haswell", reason="pide el núcleo")


def _vida(monkeypatch, extra, s, T, mundo="pacman"):
    from bioelastic.mundo import atrapar
    monkeypatch.setitem(pong.VERSIONES, "_adelante", {**pong.config_version("default"), **extra})
    m, it = (P.MundoPacman(P.J1, s), P.Interfaz()) if mundo == "pacman" else (atrapar.MundoAtrapar(atrapar.ConfigAtrapar(), s), atrapar.Interfaz)
    a = juegos.AgenteCerebro(it, s, version="_adelante")
    return a, juegos.vivir(a, m, T)


@NUCLEO
@pytest.mark.parametrize("mundo, extra, T", [("pacman", {}, 1500), ("pacman", {"adelante": 8}, 3000), ("atrapar", {"adelante": 8}, 8000), ("pacman", {"adelante": 3, "adelante_fuerza": 10.0}, 1500)])
def test_el_nucleo_vive_la_misma_vida(monkeypatch, mundo, extra, T):
    from bioelastic.mundo import nucleo
    a, r = _vida(monkeypatch, extra, 5, T, mundo)
    q = nucleo.vida(mundo, 5, T, cerebro=extra)
    assert [list(e)[:5] for e in q["episodios"]] == [list(e)[:5] for e in r["episodios"]] and q["E_final"] == r["E_final"] and q["spikes_por_paso"] == r["spikes_por_paso"]
    if extra:
        assert q["cuenta"]["syn_adelante"] == a.red.cuenta["syn_adelante"] > 0


def test_aprende_que_le_va_a_pasar_y_cuanto_creerle():
    """Un pasillo de 5 lugares con un pozo en la punta: a 1 paso lo anuncia desde el lugar de al lado, a 2 desde el anterior, y solo si no puede evitarlo."""
    rng, q = np.random.default_rng(0), Adelante(5, 2, 3, 0.1, 0.001, 1e-6)
    x = lambda i: np.eye(5, dtype=np.float32)[i]  # noqa: E731
    u, a, E, antes = 2, 0, 0.0, None
    assert (q.sabe() == 0).all()                    # recién nacida no le cree nada
    for _ in range(12000):
        q.siente(E, antes, 0.001)
        q.ver(x(u), a, True)
        a, antes = int(rng.integers(2)), E
        v = u + (1 if a else -1)
        E += -0.001 + (-0.1 if v == 4 else 0.05 if v == 0 else 0.0)
        u = 2 if v in (0, 4) else v
    for i, (cobra, pega) in {3: (0.0, 1.0), 1: (0.5, 0.0)}.items():
        q.ver(x(i), 0, False)
        a = 1 if i == 3 else 0
        assert abs(q.p[0, 1, a] - pega) < 0.1 and abs(q.p[0, 0, a] - cobra) < 0.1
    q.ver(x(2), 0, False)
    assert q.p[1, 1, 1] < 0.1                       # desde el medio hacia el pozo: todavía puede volver
    s = q.sabe()
    assert s[0].min() > 0.8 and (np.diff(s, axis=0) <= 0).all()
    logit = np.array([0.0, 1.0])
    q.ver(x(3), 0, False)
    q.fuerza = 30.0
    q.prefiere(logit)
    assert logit[0] > logit[1]


def test_sin_diferencia_entre_los_actos_decide_como_siempre():
    q = Adelante(4, 3, 2, 0.1, 0.001, 1e-6)
    q.siente(1.0, 0.9, 0.0)
    q.ver(np.ones(4, np.float32), 0, True)
    logit = np.array([0.3, -0.2, 0.1])
    antes = logit.copy()
    q.prefiere(logit)
    assert np.allclose(logit - logit.mean(), antes - antes.mean())


def test_una_miga_no_vale_un_golpe():
    """Moverse cuesta una miga y deja un cobro cerca; quedarse no cuesta nada. Contando solo si pasó algo, la miga pesaba como un golpe (W4)."""
    rng, q = np.random.default_rng(1), Adelante(3, 2, 3, 0.1, 0.001, 1e-6)
    x = lambda i: np.eye(3, dtype=np.float32)[i]  # noqa: E731
    u, a, E, antes = 0, 0, 0.0, None
    for _ in range(12000):
        q.siente(E, antes, 0.0)
        q.ver(x(u), a, True)
        a, antes = int(rng.integers(2)), E
        if u == 2:
            E, u = E + 0.08, 0
        elif a:
            E, u = E - 0.0008, u + 1
    q.ver(x(0), 0, False)
    logit = np.array([0.1, 0.0])
    q.prefiere(logit)
    assert logit[1] > logit[0]


def test_lo_nuevo_no_hereda_la_confianza():
    q = Adelante(4, 3, 2, 0.1, 0.001, 1e-6)
    q.medias[:, :, 0], q.juego[:] = 0.0, (0.05, 0.1)
    assert q.sabe().min() == 1.0
    w = q.W.copy()
    q.desconfiar()
    assert q.sabe().max() == 0.0 and q.juego[1] == 0.0 and np.array_equal(w, q.W)
