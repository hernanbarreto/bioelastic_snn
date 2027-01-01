"""El diseño que busca choques entre piezas: las cuentas separan cada pieza y cada par de todo lo demás."""
import itertools
import json
import pathlib
import sys

import numpy as np
import pytest

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))


@pytest.fixture(autouse=True)
def entorno(monkeypatch):
    """Lo que mundos.py pide y prende al importarse; acá no corre ninguna vida, y las pruebas que siguen tienen que encontrar el entorno como estaba."""
    for k, v in (("OPENBLAS_CORETYPE", "Haswell"), ("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1"), ("BIOELASTIC_NUCLEO", "1"), ("BIOELASTIC_CON_MAPA", "1"), ("BIOELASTIC_SOLAS", "1")):
        monkeypatch.setenv(k, v)


def test_cada_ocho_semillas_estan_las_128_y_cada_una_es_pareja():
    import exp_choques as C
    G = [C.grupo(i) for i in range(8)]
    assert sorted(x for g in G for x in g) == sorted(itertools.product((0, 1), repeat=7))
    for g in G:
        Z = np.array(g)
        assert len(g) == 16 and (Z.sum(0) == 8).all() and all((Z[:, a] & Z[:, b]).sum() == 4 for a, b in itertools.combinations(range(7), 2))


def test_recupera_lo_que_se_puso():
    import exp_choques as C
    G, rng = [C.grupo(i) for i in range(24)], np.random.default_rng(0)
    una, par = rng.normal(size=7), {p: v for p, v in zip(itertools.combinations(range(7), 2), rng.normal(size=21))}
    f = lambda x: sum(una[i] * x[i] for i in range(7)) + sum(v * x[a] * x[b] for (a, b), v in par.items())  # noqa: E731
    R = C.contrastes(np.array([[f(x) + 10 * i for x in g] for i, g in enumerate(G)], float), G)
    for p, v in par.items():
        assert np.isclose(R[p].mean(), v)
    for i in range(7):                                  # una pieza: su efecto, promediado sobre tener o no tener las otras
        assert np.isclose(R[i,].mean(), una[i] + sum(v for p, v in par.items() if i in p) / 2)


def test_los_criterios():
    K = json.loads((RAIZ / "experiments" / "choques_criterios.json").read_text())
    from bioelastic.mundo.cerebro import resolver
    for p in K["piezas"].values():
        assert resolver({"marco_ejes": ((0, 2),), **{k: v for k, v in p["argumentos"].items() if k == "examen"}})
    assert len(K["piezas"]) == 7 and set(K["orden"]) == set(K["mundos"]) and all((b - a) % 8 == 0 for m in K["mundos"].values() for a, b in [m["semillas"]])


def test_sin_actos_opuestos_duda_y_grupo_no_estan():
    import exp_choques as C
    import exp_desafios as X
    k = {"marco_duda": True, "marco_grupo": True, "cuna": True}
    assert X.con_cuerpo(k, "w4") == {"cuna": True} and X.con_cuerpo(k, "atrapar") == k and C.nombre((1, 0)) == "10"
