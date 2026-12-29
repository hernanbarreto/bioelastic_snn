"""El rival: el premio es del que llega primero (montana.reparto)."""
import os

import pytest

from bioelastic.mundo import acrobot, montana
from bioelastic.mundo.montana import reparto


def test_el_que_llega_segundo_no_cobra():
    c = montana.ConfigMontana(rivales=((0, 0), (100, 50), (500, 20)), resto=0.25)
    assert reparto(c, 0, 199) == 1.0                                    # nadie
    assert reparto(c, 100, 50) == 1.0 and reparto(c, 100, 51) == 0.25   # empatar alcanza
    assert reparto(c, 499, 40) == 1.0 and reparto(c, 500, 40) == 0.25   # rige el que había al empezar


@pytest.mark.parametrize("juego", ["montana", "acrobot"])
def test_igual_en_el_nucleo(juego):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    from bioelastic.mundo.juegos import AgenteCerebro
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    M = {"montana": (montana.ConfigMontana, montana.MundoMontana, montana.Interfaz), "acrobot": (acrobot.ConfigAcrobot, acrobot.MundoAcrobot, acrobot.Interfaz)}[juego]
    cfg = M[0](rivales=((0, 0), (1500, 150)), resto=0.5)
    r = nucleo.vida(juego, 3, 4000, cfg=cfg, registrar=True)
    sin = nucleo.vida(juego, 3, 4000, registrar=True)
    m, ag = M[1](cfg, 3), AgenteCerebro(M[2], 3)
    o, E = m.observar(), []
    for _ in range(4000):
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        E.append([a, m.E])
    assert E == [[x[0], x[3]] for x in r["registro"]] and len(r["gastado"]) == len(r["episodios"])
    pierde = [e for e in r["episodios"] if e[4] and e[0] >= 1500 and e[3] > 150]
    assert (r["registro"] != sin["registro"]) == bool(pierde)
