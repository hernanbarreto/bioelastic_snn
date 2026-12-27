"""Capas de campo receptivo local, y lotes, en Rust: la Pila que aprende en el núcleo queda igual, bit a bit, que la que aprende en Python."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
capas = pytest.importorskip("pila_capas")
from bioelastic.dendritas import nucleo_capas  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

try:
    nucleo.verificar()
except (nucleo.OrdenDistinto, RuntimeError, OSError) as e:
    pytest.skip(f"núcleo exacto no disponible: {e}", allow_module_level=True)

REDES = {"tres": [("local", 6, 3, 5), ("local", 3, 2, 12), ("local", 2, 1, 30)], "una": [("local", 6, 3, 20)],
         "mixta": [("local", 6, 3, 5), ("llena", 24), ("llena", 20)], "llenas": [("llena", 24), ("llena", 24)]}
REGLAS = {"vuelta": dict(kp=0.0), "fija": {}, "decae": dict(kp=1e-3, costo=[0.02, 0.3]), "bp": dict(regla="bp"), "res": dict(regla="res"),
          "lineal": dict(regla="lineal"), "todas": dict(lectura="todas", directo=0.5, kp=1e-3), "todas_bp": dict(lectura="todas", regla="bp")}


def _pila(red, kw, semillas=(3, 4)):
    kw = dict(kw)
    return capas.Pila((18, 18, 1), REDES[red], 6, semillas, kw.pop("regla", "h3c"), [0.03, 0.3], **kw)


def _pesos(p):
    return [*(a for c in (*p.con, p.sal) for a in (c.W, c.b)), *p.Y, *p.F_]


class _Flujo:
    """Imágenes al azar, con el mismo trato que `bancos_capas.FlujoDatos`: deja afuera el lote incompleto."""

    def __init__(self, n, S):
        r = np.random.default_rng(5)
        self.X, self.y, self.n = r.standard_normal((S, n, 324)).astype(np.float32), r.integers(0, 6, (S, n)), n

    def lotes(self, B):
        for i in range(0, self.n - B + 1, B):
            yield list(self.X[:, i:i + B]), list(self.y[:, i:i + B])


@pytest.mark.parametrize("lote", (10, 1))
@pytest.mark.parametrize("regla", REGLAS)
@pytest.mark.parametrize("red", REDES)
def test_igual_a_la_referencia(red, regla, lote):
    f, (a, b) = _Flujo(20 * lote, 2), (_pila(red, REGLAS[regla]) for _ in range(2))
    ok = np.concatenate([a.aprender(np.stack(X), np.stack(y)) for X, y in f.lotes(lote)], 1)
    assert np.array_equal(ok, nucleo_capas.aprender(b, f.X, f.y, lote=lote))
    assert all(np.array_equal(u, v) for u, v in zip(_pesos(a), _pesos(b)))
    assert not np.array_equal(_pesos(a)[0], _pila(red, REGLAS[regla]).con[0].W) or regla == "res"


def test_el_flujo_entero_por_lotes_con_marcas_e_hilos():
    f, (a, b) = _Flujo(207, 2), (_pila("tres", REGLAS["vuelta"]) for _ in range(2))
    ok, fotos, vistas = [], [], []
    for i, (X, y) in enumerate(f.lotes(10)):
        ok.append(a.aprender(np.stack(X), np.stack(y)))
        if i in (3, 11):
            fotos.append(a.sal.W.copy())
    q = nucleo_capas.vivir(b, f, (3, 11), lambda i: vistas.append(b.sal.W.copy()), lote=10, tramo=70, hilos=2)
    assert np.array_equal(np.concatenate(ok, 1).T, q) and q.shape == (200, 2)
    assert len(vistas) == 2 and all(map(np.array_equal, fotos, vistas))
    assert all(map(np.array_equal, _pesos(a), _pesos(b)))


def test_la_consecuencia_que_no_llega():
    f, (a, b) = _Flujo(100, 2), (_pila("tres", REGLAS["vuelta"]) for _ in range(2))
    llega = np.random.default_rng(1).random((2, 100)) < 0.5
    for i in range(0, 100, 10):
        a.aprender(f.X[:, i:i + 10], f.y[:, i:i + 10], llega[:, i:i + 10])
    nucleo_capas.aprender(b, f.X, f.y, llega, lote=10)
    assert all(map(np.array_equal, _pesos(a), _pesos(b)))


def test_lo_que_no_esta_da_un_error_claro():
    f = _Flujo(20, 2)
    for kw in (dict(modos=0.3), dict(vueltas=2), dict(abajo=0.1)):
        with pytest.raises(nucleo.SinNucleo):
            nucleo_capas.aprender(_pila("tres", kw), f.X, f.y, lote=10)
    with pytest.raises(ValueError, match="lotes enteros"):
        nucleo_capas.aprender(_pila("tres", {}), f.X, f.y, lote=7)
