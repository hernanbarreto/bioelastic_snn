"""El laberinto con perseguidores (mundo/pacman.py): reglas, lo que se ve, comparadores, y el núcleo igual a la referencia."""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

from bioelastic.mundo import juegos
from bioelastic.mundo import pacman as P


def _jugar(quien, cfg, s, T):
    m = P.MundoPacman(cfg, s)
    ag, o = (juegos.AgenteAzar(5, s) if quien is None else quien(m, s)), m.observar()
    for _ in range(T):
        o = m.paso(ag.paso(o))
    return m


def test_mapas_enteros_y_bolitas_alcanzables():
    for c, n in ((P.J1, 9), (P.J2, 74)):
        L = P.Laberinto(c.mapa)
        assert (L.dist >= 0).all() and min(sum(v >= 0 for v in va[1:]) for va in L.va) >= 1
        m = P.MundoPacman(c, 0)
        assert m.total == n and len(m.observar().x) == P.n_ojo(c) == P.Interfaz(c).N_SENTIDOS - P.N_ACTOS


def test_comer_paga_ser_atrapado_cuesta_y_la_pared_no_se_cruza():
    m = P.MundoPacman(replace(P.J1, E_max=99.0), 1)
    L = m.lab
    ide = {q: i for i, q in enumerate(L.celdas)}
    m.cuerpo, m.donde = ide[6, 1], [ide[0, 3]]
    E = m.E
    o = m.paso(1)                                   # a la esquina, donde hay una bolita
    assert o.r_juego == 1.0 and m.E == pytest.approx(E + 0.05 - 0.0004)
    o = m.paso(1)                                   # contra el borde: no se mueve
    assert m.cuerpo == ide[6, 0] and o.r_juego == 0.0
    m.donde, E = [ide[5, 0]], m.E
    o = m.paso(3)                                   # se le tira encima
    assert o.fin and o.nuevo and m.E == pytest.approx(E - 0.1 - 0.0004) and m.episodios[-1][2:] == [1.0, 3, True]
    assert len(m.bolitas) == m.total and m.cuerpo == L.cuerpo


def test_la_pastilla_invierte_la_persecucion_y_se_ve():
    m = P.MundoPacman(P.J2, 2)
    L = m.lab
    m.cuerpo = L.va[L.pastillas[0]][4]
    antes = m.observar().x
    o = m.paso(3)
    assert all(m.asustado) and o.x.sum() != antes.sum()
    m.donde[0] = L.va[m.cuerpo][4]
    o = m.paso(4)
    assert o.r_juego >= 1.0 and not o.fin and not m.asustado[0] and m.donde[0] == m.casa[0] and m.presas == 1
    for _ in range(P.J2.susto):
        m.donde = list(m.casa)
        m.paso(0)
    assert not any(m.asustado)


def test_los_comparadores_se_ordenan():
    r = {n: P.resumen(m.episodios, m.total) for n, q in (("azar", None), *P.PROGRAMAS.items()) for m in [_jugar(q, P.J1, 3, 1500)]}
    assert r["planifica"]["come todo"] > 0.95 and r["mira"]["come todo"] > 0.9
    assert max(r[n]["come todo"] for n in ("azar", "huye", "come")) < 0.3 and r["azar"]["bolitas"] < 1.0
    assert r["huye"]["atrapado"] < 0.1 and r["come"]["atrapado"] > 0.7


@pytest.mark.skipif(os.environ.get("BIOELASTIC_NUCLEO") != "1" or os.environ.get("OPENBLAS_CORETYPE") != "Haswell", reason="pide el núcleo")
@pytest.mark.parametrize("cfg, T", [(P.J1, 2500), (P.J2, 800)])
def test_el_nucleo_vive_la_misma_vida(cfg, T):
    from bioelastic.mundo import nucleo
    m = P.MundoPacman(cfg, 5)
    r = juegos.vivir(juegos.AgenteCerebro(P.Interfaz(cfg), 5), m, T)
    q = nucleo.vida("pacman", 5, T, cfg=cfg)
    assert [list(e) for e in q["episodios"]] == r["episodios"] and q["E_final"] == r["E_final"] and q["spikes_por_paso"] == r["spikes_por_paso"]
    assert np.isclose(q["sinapsis_por_paso"], r["sinapsis_por_paso"])
