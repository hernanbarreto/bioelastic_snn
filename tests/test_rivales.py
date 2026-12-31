"""Las redes externas (mundo/rivales.py): el gradiente es el de verdad, y el núcleo hace lo mismo que la referencia en numpy (registro 6.46)."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from test_central import _listo  # noqa: E402

CASOS = [("ac", "carro", {"lr": 0.003}), ("ac", "familia_espejo", {"lr": 0.002, "ocultas": [32, 32]}), ("dqn_sin", "familia_espejo", {}),
         ("dqn", "secuencia", {"eps_pasos": 500, "ocultas": [32, 32]}), ("dqn", "acrobot", {"memoria": 300, "reservorio": 1, "eps_pasos": 500, "cada": 2}),
         ("dqn", "montana", {"premio": "juego", "eps_pasos": 800}), ("ewc", "familia_espejo", {"ewc": 30.0, "consolida": 400, "memoria": 500, "eps_pasos": 500})]


@pytest.mark.parametrize("clase,m,h", CASOS)
def test_el_nucleo_hace_lo_mismo(clase, m, h):
    """Los primeros actos: las cuentas son las mismas y solo cambia el orden de las sumas, que tarda en torcer una vida."""
    _listo()
    import exp_rivales as R

    from bioelastic.mundo import nucleo
    n = 1200
    p = R.pedido(clase, m, 11, h, registrar=n)
    for d in p.get("guion", []):
        d.update(pasos=n // len(p["guion"]) + 1)
    p.update(examen=200, **({"pasos": n} if m in R.SUELTOS else {}))
    a = nucleo._correr(4, [p], 1, True)[0]["actos"][:n]
    if m not in R.SUELTOS:                              # la primera fase alcanza
        a = a[:n // len(p["guion"])]
    b = R.actos_en_python(clase, m, 11, h, len(a))
    k = min(len(a), 500)
    assert k > 60 and a[:k] == b[:k]


@pytest.mark.parametrize("clase", ["ac", "dqn"])
def test_el_gradiente(clase):
    from bioelastic.mundo.rivales import Rivales
    q = Rivales(clase, 6, 3, [1, 2], [{}, {}], ocultas=(7, 5)).q
    q.P = [p.astype(np.float64) for p in q.P]
    X = np.random.default_rng(0).random((2, 4, 6))
    D = [np.random.default_rng(k + 1).normal(size=(2, 4, n)) for k, n in enumerate((3, 1)[: 2 if clase == "ac" else 1])]
    J = lambda: sum(float((q.salida(q.ocultas(X), k) * d).sum()) for k, d in enumerate(D))  # noqa: E731
    G = q.gradiente(q.ocultas(X), D)
    for p, g in zip(q.P, G):
        i = np.unravel_index(int(np.abs(g).argmax()), g.shape)
        v, e = p[i], 1e-6
        p[i] = v + e
        a = J()
        p[i] = v - e
        assert np.isclose((a - J()) / (2 * e), g[i], rtol=1e-4)
        p[i] = v


def test_el_sorteo_no_cambia():
    import json
    _listo()
    import exp_rivales as R
    if not R.CRIT.exists():
        pytest.skip("sin preinscribir")
    C = json.loads(R.CRIT.read_text())
    for c, A in C["ajuste"]["clases"].items():
        H = R.sortear(c, C)
        assert H == R.sortear(c, C) and len(H) == A["configuraciones"] and all(set(h) - {"n"} <= set(R.PROPIOS) | set(R.FORMA) | {"premio"} for h in H)
