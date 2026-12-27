"""Capas que pagan: la red apilada de los bancos, los bancos y la forma en el cerebro (dendritas/profunda.py)."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.dendritas.profunda import Profundidad, sinapsis_vivas
from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import CerebroTasas, _RedH3c

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
from bancos_capas import Arbol, flujo  # noqa: E402
from pila_capas import Pila  # noqa: E402

G = Genoma.defecto().valores()


def _igualar(p, red):
    L = red.L
    for l, c in enumerate(p.con):
        c.W[0, 0], c.b[0, 0, 0] = red.W[l + 1], red.b[l + 1]
        if l:
            p.Y[l - 1][0, 0] = red.Y[l].T
    p.sal.W[0, 0], p.sal.b[0, 0, 0] = red.W[L], red.b[L]
    p.F_[-1][0, 0] = red.Y[L - 1].T


@pytest.mark.parametrize("kp", [None, 0.0, 1e-3])
def test_la_pila_es_la_red_del_cerebro(kp):
    rng = np.random.default_rng(0)
    red = _RedH3c([9, 7, 7, 4], 0.1, 3, salida="logodds")
    p = Pila(9, [("llena", 7)] * 2, 4, [3], "h3c", 0.1, kp=kp)
    _igualar(p, red)
    prof = Profundidad(red, columna=0.0, olvido=kp) if kp is not None else None
    for _ in range(40):
        x, y = rng.random(9).astype(np.float32), int(rng.integers(4))
        e = red.forward(x)
        d = red.deltas(e, np.eye(4, dtype=np.float32)[y])
        for l in range(1, red.L + 1):
            dW = 0.1 * np.outer(d[l], e[l - 1])
            red.W[l] += dW.astype(np.float32)
            red.b[l] += 0.1 * d[l]
            if prof:
                prof.aprende(l, dW.astype(np.float32))
        p.aprender(x[None, None], np.array([[y]]))
    for l, c in enumerate((*p.con, p.sal)):
        assert np.allclose(c.W[0, 0], red.W[l + 1], atol=1e-5)
    assert np.allclose(p.Y[0][0, 0], red.Y[1].T, atol=1e-5)


@pytest.mark.parametrize("kw", [{}, {"lectura": "todas"}, {"vueltas": 3}])
@pytest.mark.parametrize("capas", [[("llena", 6), ("llena", 5)], [("local", 3, 1, 2), ("llena", 5)]])
def test_bp_es_el_gradiente(kw, capas):
    """El techo es el gradiente exacto de la entropía cruzada de la salida (dividido por la ganancia)."""
    rng = np.random.default_rng(1)
    p = Pila((4, 4, 1), capas, 3, [5], "bp", 1.0, **kw)
    X, y = rng.standard_normal((1, 1, 16)).astype(np.float32), np.array([[1]])

    def costo():
        s = 0.0
        for _, _, o in p.forward(X):
            o = o.astype(np.float64)[0, 0]
            t = np.eye(3)[1]
            s -= (t * np.log(o) + (1 - t) * np.log(1 - o)).sum() / p.gain / p.vueltas
        return s
    grupos = [p.con[0], p.con[1], p.sal]
    antes = [c.W.copy() for c in grupos]
    R0 = [r.copy() for r in p.R] if p.vueltas > 1 else []
    num = []
    for W in [*(c.W for c in grupos), *(p.R if R0 else [])]:
        i = np.unravel_index(int(rng.integers(W.size)), W.shape)
        v = W[i]
        h = 1e-2
        W[i] = v + h
        a = costo()
        W[i] = v - h
        b = costo()
        W[i] = v
        num.append((i, -(a - b) / (2 * h)))
    p.aprender(X, y)
    dW = [c.W - w for c, w in zip(grupos, antes)] + [r - q for r, q in zip(p.R, R0)] if R0 else [c.W - w for c, w in zip(grupos, antes)]
    for (i, g), d in zip(num, dW):
        assert d[i] == pytest.approx(g, abs=2e-3, rel=2e-2)


def test_quieta_solo_recorta_vueltas():
    p = Pila(8, [("llena", 12)], 4, [0, 1], vueltas=5, columna=1.0, azar_ida=0.3)
    X = np.random.default_rng(2).random((50, 8), np.float32)
    _, o, spk, v = p.codigos(X)
    p.quieta = 0.05
    _, o2, spk2, v2 = p.codigos(X)
    assert (v == 5).all() and (v2 < 5).all() and (spk2 < spk).all()
    assert np.abs(o - o2).max() < 0.1


def test_arbol_equilibrado_y_reproducible():
    a, b = Arbol(3), Arbol(3)
    X, y, N = a.lote(6000)
    X2, y2, _ = b.lote(6000)
    assert (X == X2).all() and (y == y2).all() and X.sum(1).max() == 8 and len(N) == 3
    assert np.abs(np.bincount(y) / 6000 - 0.25).max() < 0.03


def test_la_profundidad_paga_con_la_vuelta_que_aprende():
    """El resultado que sostiene la pieza, en chico: con tres capas la regla de hoy casi no aprende y la forma sí."""
    fin = {}
    for nom, kw in (("hoy", {}), ("forma", dict(kp=0.0, columna=1.0, azar_ida=0.3))):
        f = flujo("arbol", [12000, 12001], 16000)
        p = Pila(32, [("llena", 64)] * 3, 4, [12000, 12001], "h3c", 0.05, **kw)
        fin[nom] = np.mean([p.aprender(X, y).mean() for X, y in f.lotes(1)][-2000:])
    assert fin["hoy"] < 0.45 and fin["forma"] > fin["hoy"] + 0.15


# ------------------------------------------------------------------ en el cerebro
def _cerebro(**k):
    return CerebroTasas(12, 3, G, np.random.default_rng(0), semilla=4, ocultas=k.pop("ocultas", (16, 16, 16)), **k)


def _vivir(c, n=600):
    rng = np.random.default_rng(1)
    s = 0
    for _ in range(n):
        x = np.zeros(12)
        x[s] = x[4 + int(rng.integers(8))] = 1.0
        s = (s + 1) % 4 if rng.random() < 0.9 else int(rng.integers(4))
        c.percibir(x, x)
        c.actuar(np.zeros(3), 1.0)
        c.resultado(s, True, 0.5, 1.0)
        c.aprender(0.1, 1.0)
    return c


def test_apagada_es_el_default_bit_a_bit():
    a, b = _vivir(_cerebro(ocultas=(32, 32))), _vivir(_cerebro(ocultas=(32, 32), profundidad=None))
    assert "syn_vuelta" not in a.cuenta and a.prof is None
    ref = CerebroTasas(12, 3, G, np.random.default_rng(0), semilla=4)
    assert all((x == y).all() for x, y in zip(ref.red.Y[1:], a.red.Y[1:]))          # la vuelta sigue fija
    assert all((x == y).all() for x, y in zip(a.red.W[1:], b.red.W[1:]))


def test_nace_en_columna_y_la_vuelta_se_alinea():
    c = _cerebro(profundidad={})
    r = c.red
    assert np.diag(r.W[2]).mean() > 0.8 and np.diag(r.Y[1]).mean() > 0.8
    assert abs(np.diag(r.W[1][:, :12])).mean() < 0.5                                # la entrada sensorial no
    dif = [r.W[l + 1] - r.Y[l].T for l in range(1, r.L)]
    W0 = r.W[r.L].copy()
    _vivir(c)
    # sin olvido, ida y vuelta cambian lo mismo: su diferencia es la de nacimiento
    assert all(np.allclose(r.W[l + 1] - r.Y[l].T, d, atol=2e-4) for l, d in zip(range(1, r.L), dif))
    assert np.abs(r.W[r.L] - W0).max() > 0.05
    assert c.cuenta["syn_vuelta"] > 0


def test_la_vuelta_aprende_dormida_y_se_cobra():
    c = _vivir(_cerebro(profundidad={}))
    v, Y = c.cuenta["syn_vuelta"], c.red.Y[1].copy()
    c.pendientes = 10
    s = c._syn
    c._dormir_paso()
    assert c.cuenta["syn_vuelta"] > v and (c.red.Y[1] != Y).any() and c._syn > s


def test_lo_que_guarda_una_rama():
    """Las sinapsis vivas son los arreglos de la red, sin copias: guardar y volver a poner deja la red igual."""
    c = _vivir(_cerebro(profundidad={"olvido": 1e-4}))
    vivas = sinapsis_vivas(c.red)
    copia = [w.copy() for w in vivas]
    x = np.random.default_rng(3).random(12).astype(np.float32)
    antes = c.red.forward(x)[-1]
    d = c.red.deltas(c.red.forward(x), np.eye(4, dtype=np.float32)[0])[1]
    _vivir(c, 100)
    assert (c.red.forward(x)[-1] != antes).any()
    for w, a in zip(vivas, copia):
        w[...] = a
    assert (c.red.forward(x)[-1] == antes).all()
    assert (c.red.deltas(c.red.forward(x), np.eye(4, dtype=np.float32)[0])[1] == d).all()


def test_pide_toda_la_plasticidad():
    with pytest.raises(ValueError):
        _cerebro(profundidad={}, plasticidad="reservorio")
