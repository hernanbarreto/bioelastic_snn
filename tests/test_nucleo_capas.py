"""Los bancos de profundidad en Rust: la Pila que aprende en el núcleo queda igual, bit a bit, que la que aprende en Python."""
import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
capas = pytest.importorskip("pila_capas")
bancos = pytest.importorskip("bancos_capas")
from bioelastic.dendritas import nucleo_capas  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

try:
    nucleo.verificar()
except (nucleo.OrdenDistinto, RuntimeError, OSError) as e:
    pytest.skip(f"núcleo exacto no disponible: {e}", allow_module_level=True)

FORMA = dict(kp=0.0, columna=1.0, azar_ida=0.3)
P3 = [("llena", 20)] * 3
CASOS = {
    "hoy": ([("llena", 37)], {}),
    "ancha": ([("llena", 37)], dict(kp=0.0)),
    "forma": (P3, FORMA),
    "forma_vm": (P3, dict(FORMA, modos=0.3)),
    "forma_abajo": (P3, dict(FORMA, abajo=0.1, entrada_lineal=True)),
    "todas_abajo": (P3, dict(FORMA, abajo=0.1, lectura="todas", relevo=0.0)),
    "vueltas": (P3, dict(FORMA, vueltas=3, modos=0.3)),
    "direccion": (P3, dict(FORMA, control="direccion")),
    "tamano": (P3, dict(FORMA, control="tamano")),
    "bp": (P3, dict(regla="bp", lectura="todas", vueltas=2)),
    "res": (P3, dict(regla="res", modos=0.3)),
}
if "costo" in inspect.signature(capas.Pila.__init__).parameters:
    CASOS.update({"costo": (P3, dict(FORMA, modos=0.3, costo=[0.02, 0.3])), "costo_abajo": (P3, dict(FORMA, abajo=0.1, costo=0.05)),
                  "costo_control": (P3, dict(FORMA, control="tamano", costo=0.05)), "costo_bp": (P3, dict(regla="bp", costo=0.05))})


def _estado(p):
    A = [v for c in (*p.con, p.sal) for v in (c.W, c.b)]
    A += [v for k in ("Y", "F_", "P", "c", "Q", "R") for v in getattr(p, k, [])]
    for m in p.modos or []:
        A += [v for v in (m.H, m.lam, m.pot, m.P, m.U, np.array([m.pasos, m.nbuf, *m.acotados]), *m.buf) if v is not None]
    return A


@pytest.mark.parametrize("caso", CASOS)
def test_igual_a_la_referencia(caso):
    ocultas, kw = CASOS[caso]
    kw = dict(kw)
    regla, sem = kw.pop("regla", "h3c"), (3, 4)

    def nueva():
        f = bancos.flujo("arbol", sem, 150)
        return f, capas.Pila(f.entrada, ocultas, f.clases, sem, regla, [0.03, 0.3], **kw)

    f, p = nueva()
    ok = np.array([p.aprender(X, y)[:, 0] for X, y in f.lotes(1)])
    g, q = nueva()
    visto = []
    assert np.array_equal(ok, nucleo_capas.vivir(q, g, (0, 70), visto.append, hilos=2, tramo=61))
    assert visto == [0, 70]
    # el lateral en espera puede estar partido en otra cantidad de pedazos
    juntar = lambda x: [m.__setattr__("buf", [np.concatenate(m.buf, 1)] if m.buf else []) for m in x.modos or []]
    juntar(p), juntar(q)
    a, b = _estado(p), _estado(q)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    # y sigue igual si se continúa en Python
    X, y = f.X[:, :1], f.y[:, :1]
    assert np.array_equal(p.aprender(X, y), q.aprender(X, y))
    assert all(np.array_equal(x, y) for x, y in zip(_estado(p)[:8], _estado(q)[:8]))


@pytest.mark.parametrize("blanco", ("propia", "estado", "barajado"))
@pytest.mark.parametrize("banco", ("relato", "relato_ajeno", "ventanas"))
def test_el_estado_que_viene(banco, blanco):
    """Los flujos con tiempo: cada capa anticipa a la de abajo y la consecuencia llega a veces."""
    sem, n = (3, 4), 240
    if banco == "ventanas":
        try:
            bancos.fsdd()
        except Exception as e:                       # los datos se bajan aparte
            pytest.skip(f"sin fsdd: {e}")

    def nueva():
        if banco == "ventanas":
            f = bancos.FlujoVentanas(sem, n, 0.5)
        else:
            f = bancos.FlujoRelato(sem, n, banco == "relato_ajeno", examen=20)
        return f, capas.Pila(f.entrada, [("llena", 20), ("llena", 13)], f.clases, sem, "h3c", 0.05, **FORMA, siguiente=0.3, blanco=blanco)

    llega = np.random.default_rng(1).random((2, n)) < 0.5
    f, p = nueva()
    ok = []
    for i, l in enumerate(f.lotes(1)):
        ok.append(p.aprender(l[0], l[1], l[3] if len(l) > 3 else llega[:, i:i + 1], l[2])[:, 0])
    g, q = nueva()
    assert np.array_equal(np.array(ok), nucleo_capas.vivir(q, g, llega=llega, tramo=71))
    for k in ("A", "PS", "cs", "QS"):
        assert all(np.array_equal(x, y) for x, y in zip(getattr(p, k), getattr(q, k)))
    assert all(np.array_equal(x, y) for x, y in zip(_estado(p), _estado(q)))
    assert all(np.array_equal(x, y) for x, y in zip(p.antes[0] + p.antes[1], q.antes[0] + q.antes[1]))
    assert len(p.guardados) == len(q.guardados) and all(np.array_equal(x, y) for a, b in zip(p.guardados, q.guardados) for x, y in zip(a, b))


def test_lo_que_no_esta():
    p = capas.Pila((8, 8, 1), [("local", 4, 2, 3)], 4, [1], modos=0.3)
    with pytest.raises(nucleo.SinNucleo):
        nucleo_capas.aprender(p, np.zeros((1, 2, 64)), np.zeros((1, 2)))


def test_otro_orden_de_sumas_da_error():
    """Con otros núcleos de BLAS la vida exacta no sale: tiene que dar OrdenDistinto y no un resultado."""
    r = subprocess.run([sys.executable, "-c", "from bioelastic.mundo import nucleo\ntry: nucleo.verificar()\nexcept nucleo.OrdenDistinto: print('bien')"],
                       cwd=RAIZ, env={**os.environ, "OPENBLAS_CORETYPE": "Nehalem"}, capture_output=True, text=True, timeout=300)
    assert r.stdout.strip() == "bien", r.stderr
