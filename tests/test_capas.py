"""Capas que pagan: la red apilada de los bancos, los bancos y la forma en el cerebro (dendritas/profunda.py)."""
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.dendritas.profunda import Profundidad, Siguiente, sinapsis_vivas
from bioelastic.mundo import Genoma
from bioelastic.mundo.cerebro import DEFECTO_030, CerebroTasas, _RedH3c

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


def test_apagada_es_la_red_sin_la_pieza():
    a, b = _vivir(_cerebro(ocultas=(32, 32), retro=None)), _vivir(_cerebro(ocultas=(32, 32), retro=None, profundidad=None))
    assert "syn_vuelta" not in a.cuenta and a.prof is None
    ref = CerebroTasas(12, 3, G, np.random.default_rng(0), semilla=4, **DEFECTO_030)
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


def test_retro_es_la_forma_corta():
    """La vuelta que aprende sola, como la usaban las versiones de la red: una sola implementación."""
    a = _vivir(_cerebro(ocultas=(32, 32), retro=1e-4))
    b = _vivir(_cerebro(ocultas=(32, 32), profundidad={"columna": 0.0, "olvido": 1e-4}))
    assert all((x == y).all() for x, y in zip(sinapsis_vivas(a.red), sinapsis_vivas(b.red)))
    assert np.diag(_cerebro(ocultas=(32, 32), retro=0.0, profundidad={}).red.W[2]).mean() > 0.8        # profundidad manda


def test_el_enganche_de_las_ramas():
    c = _vivir(_cerebro(profundidad={"siguiente": 0.1}))
    ac, toda = c.sinapsis_de_rama("accion"), c.sinapsis_de_rama("toda")
    assert len(ac) == 2 and ac[0] is c.W_a.w and ac[1] is c.w_c.w
    ids = {id(w) for w in toda}
    assert all(id(w) in ids for w in (*c.red.W[1:], *c.red.b[1:], *c.red.Y[1:], c.sig.P[1], c.sig.A[2]))
    # cambiar solo la acción no toca la corteza ni su vuelta
    corteza = [w.copy() for w in toda[2:]]
    for w in ac:
        w[...] = 0.0
    assert all((w == v).all() for w, v in zip(toda[2:], corteza))
    assert len(_cerebro(retro=None).sinapsis_de_rama("toda")) == 2 + 2 * 4           # sin la pieza, la vuelta fija no se guarda
    a = _cerebro(profundidad={}, suficiencia=True, ramas={"donde": "accion"})
    assert [w is v for w, v in zip(a.ram.vivos, (a.W_a.w, a.w_c.w))] == [True, True] and len(a.ram.vivos) == 2
    b = _vivir(_cerebro(profundidad={}, suficiencia=True, ramas=4, sueno=None), 200)
    Y = b.red.Y[1].copy()
    b.ram.guardar(True)
    b.red.Y[1] += 1.0
    b.ram._abrir(b.ram.R[0])
    assert (b.red.Y[1] == Y).all()                                         # la vuelta vuelve con su ida


def test_siguiente_no_aprende_de_lo_que_sigue_igual():
    """Un mundo quieto o que solo se corre lo anticipa la capa de abajo sola: a la de arriba no le llega nada."""
    red = _RedH3c([12, 10, 10, 4], 0.1, 3, salida="logodds")
    s = Siguiente(red, 1.0, 0)
    e = red.forward(np.random.default_rng(0).random(12).astype(np.float32))
    d, act, _ = s.llega(e, e)
    assert act < 1e-4 and max(np.abs(x).max() for x in d[1:3]) < 1e-5 and d[3] is None
    # corrimiento: cada línea recibe lo que tenía la vecina, y la última algo nuevo
    rng = np.random.default_rng(1)
    v = list(rng.integers(3, size=4))
    errs = []
    for _ in range(4000):
        x = np.eye(3, dtype=np.float32)[v].ravel()
        v = [*v[1:], int(rng.integers(3))]
        a, b = red.forward(x), red.forward(np.eye(3, dtype=np.float32)[v].ravel())
        s.llega(a, b)
        errs.append(np.abs(b[0] - s.A[1] @ a[0])[:9].mean())
    assert np.mean(errs[-200:]) < 0.05 < np.mean(errs[:20])


def test_siguiente_en_el_cerebro_se_cobra_y_anticipa():
    c = _vivir(_cerebro(profundidad={"siguiente": 0.3}), 1500)
    k = c.cuenta
    assert k["eventos_siguiente"] > 1000 and k["syn_siguiente"] > 0 and k["spk_siguiente"] > 0
    assert all(np.isfinite(w).all() for w in c.sinapsis_de_rama("toda"))
    sin = _vivir(_cerebro(profundidad={}), 1500)
    assert (sin.red.W[1] != c.red.W[1]).any() and sin.cuenta["eventos_siguiente"] == 0
    with pytest.raises(ValueError):
        _cerebro(profundidad={"siguiente": 0.3}, prospectiva=(0.8,), sueno=None)


def test_la_pila_y_el_cerebro_anticipan_igual():
    rng = np.random.default_rng(0)
    red = _RedH3c([9, 7, 7, 4], 0.1, 3, salida="logodds")
    p = Pila(9, [("llena", 7)] * 2, 4, [3], "h3c", 0.1, siguiente=0.5)
    _igualar(p, red)
    s = Siguiente(red, 0.5, 0)
    for l in (1, 2):
        s.Q[l][...] = p.QS[l - 1][0].T
    ant = None
    for _ in range(30):
        x, y = rng.random(9).astype(np.float32), int(rng.integers(4))
        e = red.forward(x)
        if ant is not None:
            d, _, _ = s.llega(ant, e)
            for l in (1, 2):
                red.W[l] += 0.1 * np.outer(d[l], ant[l - 1]).astype(np.float32)
                red.b[l] += 0.1 * d[l]
        ant = e = red.forward(x)
        d = red.deltas(e, np.eye(4, dtype=np.float32)[y])
        for l in range(1, 4):
            red.W[l] += (0.1 * np.outer(d[l], e[l - 1])).astype(np.float32)
            red.b[l] += 0.1 * d[l]
        p.aprender(x[None, None], np.array([[y]]))
    assert all(np.allclose(c.W[0, 0], red.W[l + 1], atol=1e-5) for l, c in enumerate(p.con))


def test_flujos_con_tiempo():
    f = flujo("relato", [1, 2], 50)
    L = list(f.lotes())
    a, b = L[10][0][0, 0].reshape(8, 4), L[11][0][0, 0].reshape(8, 4)
    assert (a[1:] == b[:-1]).all() and L[0][2].all() and len(L) == 50
    g = flujo("relato_ajeno", [1, 2], 50)
    assert (g.X == f.X).all() and (g.y != f.y).any()           # el mismo flujo, otra consecuencia


def test_segunda_tanda_corre_y_no_fija_a_medias(tmp_path, monkeypatch):
    import exp_capas
    import exp_capas2 as E2
    for m in (exp_capas, E2):
        monkeypatch.setattr(m, "SAL", tmp_path)
    for q, b, nom, aj in (("tiempo", "relato", "propia", dict(eta=0.03, peso=0.1)), ("tamano", "arbol4", "p4x64", dict(eta=0.03)),
                          ("cifar", "una", None, None)):
        assert E2.criterios(q)["bancos"] and set(E2.CONDICIONES[q](b)) >= {x for c in E2.criterios(q)["comparaciones"] for x in (c["a"], c["contra"])}
        if nom:
            r = E2.correr(q, b, nom, aj, [1, 2], 200)
            assert len(r) == 2 and all(x["finito"] and len(x["curva"]) == 20 for x in r)
        with pytest.raises(SystemExit):
            E2.fijar(q)
    for b in ("arbol4", "cifras8"):                       # cada ancha tiene las sinapsis de su profunda
        C = E2.cond_tamano(b)
        for k in ("4x64", "6x128"):
            n = [E2._sin(b, [c[1] for c in C[x][0]]) for x in (f"p{k}", f"ancha_{k}")]
            assert abs(n[0] - n[1]) / n[0] < 0.02


def test_el_piloto_elige_y_fija_un_solo_peso(tmp_path, monkeypatch):
    import exp_capas
    import exp_capas2 as E2
    for m in (exp_capas, E2):
        monkeypatch.setattr(m, "SAL", tmp_path)
    monkeypatch.setattr(E2, "correr", lambda q, b, nom, aj, sem, n: [
        dict(finito=True, final=0.5 - abs(np.log10(aj["eta"] / 0.1)) * 0.1 - abs(aj.get("peso", 0.1) - (0.3 if b == "ventanas" else 0.1)) * 0.1)])
    for b in E2.criterios("tiempo")["bancos"]:
        E2.piloto("tiempo", b)
    E2.fijar("tiempo")
    import json
    A = json.loads((tmp_path / "tiempo" / "ajustes.json").read_text())
    assert len({A[b]["propia"]["peso"] for b in A}) == 1 and "peso" not in A["relato"]["prof"]
    assert all(0.05 < v["eta"] < 0.2 for x in A.values() for v in x.values())      # la grilla se extendió hacia afuera


def test_cada_parte_de_la_forma_tiene_su_red_sin_ella():
    """Regla 11: las condiciones quitan una parte por vez y dejan lo demás igual."""
    import exp_capas as E1
    for b in E1.BANCOS:
        C = E1.condiciones(b)
        assert C["prof"][0] == C["sin_columna"][0] == C["sin_vuelta"][0]
        assert C["prof"][1] == {**C["sin_columna"][1], **C["sin_vuelta"][1]}
        assert {x for q in E1.criterios()["comparaciones"] for x in (q["a"], q["contra"])} <= set(C)


def test_control_de_direccion_y_tamano():
    """Cada mezcla lleva la dirección de una vuelta y la norma de la otra; las dos vueltas nacen iguales y se separan al aprender."""
    rng = np.random.default_rng(0)
    kw = dict(kp=0.0, columna=1.0, azar_ida=0.3)
    P = {c: Pila(8, [("llena", 9)] * 2, 4, [0, 1], "h3c", 0.05, control=c, **kw) for c in ("tamano", "direccion")}
    lib = Pila(8, [("llena", 9)] * 2, 4, [0, 1], "h3c", 0.05, **kw)
    X, y = rng.random((2, 1, 8), np.float32), rng.integers(4, size=(2, 1))
    for p in (*P.values(), lib):
        p.aprender(X, y)
    assert np.allclose(P["tamano"].con[0].W, lib.con[0].W, atol=1e-6)          # el primer paso, antes de separarse, es el mismo
    for _ in range(50):
        for p in P.values():
            p.aprender(X, y)
    for c, p in P.items():
        E, _, o = p.forward(X)[-1]
        T = np.eye(4, dtype=np.float32)[y]
        d = (T - o)
        u = {k: (d @ M[:, 0])[:, 0] for k, M in (("aprende", p.F_[-1]), ("fija", p.F0))}
        pide = p.deltas(E, o, T)[0][-1][:, 0] / (p.gain * E[-1][:, 0] * (1 - E[-1][:, 0]))     # sin recorte, es u
        dir_, nor = ("fija", "aprende") if c == "tamano" else ("aprende", "fija")
        cos = (pide * u[dir_]).sum(1) / np.linalg.norm(pide, axis=1) / np.linalg.norm(u[dir_], axis=1)
        assert cos.min() > 0.999 and np.allclose(np.linalg.norm(pide, axis=1), np.linalg.norm(u[nor], axis=1), rtol=1e-3)
        assert (p.Y0[0] != p.Y[0]).any()


def test_se_informa_la_estabilidad_y_el_techo():
    import exp_capas as E1
    r = E1.correr("arbol", E1.llenas(12, 12), dict(E1.FORMA, modos=0.3), (0.03,), [0, 1], 200)[1]
    assert len(r["saturada"]) == len(r["constante"]) == 2 and len(r["lateral"]) == 3
    assert E1.importa(0.935, 0.96) and not E1.importa(0.95, 0.96) and E1.importa(0.44, 0.5) and not E1.importa(0.47, 0.5)


def test_en_el_techo_decide_la_velocidad():
    import exp_capas as E1
    r = lambda f, v: [dict(final=f, en_linea=v)] * 3
    assert E1.medida_de(r(1.0, 0.8), r(0.99, 0.7), "final", 0.97) == "en_linea"
    assert E1.medida_de(r(1.0, 0.8), r(0.76, 0.7), "final", 0.97) == "final"


def test_los_modos_apilados_son_los_del_cerebro():
    from bioelastic.dendritas.modos import VelocidadPorModo
    from pila_capas import ModosApilados
    rng = np.random.default_rng(0)
    a, b = ModosApilados(11, 5, 0.3, [2, 7]), [VelocidadPorModo([11, 5], [1], 0.3, s) for s in (2, 7)]
    base = rng.standard_normal((3, 11))
    for t in range(700):
        X = np.concatenate([(rng.standard_normal((2, 1, 3)) * [4.0, 1.0, 0.3]) @ base, np.ones((2, 1, 1))], 2).astype(np.float32)
        ver = t % 5 != 4
        x = a.traza(X, observar=ver)
        y = np.stack([v.traza(1, X[s], observar=ver) for s, v in enumerate(b)])
        assert np.allclose(x, y, atol=2e-3 * np.abs(X).max())
    assert a.pasos == 700 * 4 // 5 // 64 and all(np.allclose(a.H[s], v.circ[1].H, atol=1e-3) for s, v in enumerate(b))
    assert list(a.acotados) == [v.circ[1].pasos_acotados for v in b]


def test_el_espejo_no_cambia_lo_que_calcula():
    from pila_capas import reflejar
    p = Pila(8, [("llena", 9)] * 2, 4, [0, 1], "h3c", 0.05, kp=0.0, columna=1.0, azar_ida=0.3)
    for c in p.con:
        c.b += np.random.default_rng(1).normal(0.6, 0.8, c.b.shape).astype(np.float32)
    X = np.random.default_rng(0).random((60, 8), np.float32)
    Z, o, spk, _ = p.codigos(X)
    reflejar(p)([z.mean(1) for z in Z])
    Z2, o2, spk2, _ = p.codigos(X)
    assert np.abs(o - o2).max() < 1e-5 and (spk2 < spk).all() and max(z.mean(1).max() for z in Z2) <= 0.5 + 1e-5


def test_el_costo_baja_la_actividad_y_apagado_no_cambia_nada():
    X, y = np.random.default_rng(0).random((400, 2, 1, 8), np.float32), np.random.default_rng(1).integers(4, size=(400, 2, 1))
    R = []
    for kw in ({}, dict(costo=0.0), dict(costo=0.2)):
        p = Pila(8, [("llena", 9)] * 2, 4, [0, 1], "h3c", 0.05, kp=0.0, **kw)
        for a, b in zip(X, y):
            p.aprender(a, b)
        R.append((p.con[0].W.copy(), p.codigos(X[:, 0, 0])[2]))
    assert (R[0][0] == R[1][0]).all() and (R[2][1] < 0.8 * R[0][1]).all()


def test_niveles_tiene_las_mismas_sinapsis():
    import exp_capas2 as E2
    for b in E2.criterios("niveles")["bancos"]:
        ent, n = 4 * 2 ** int(b[-1]), []
        for c, _ in E2.cond_niveles(b).values():
            a = [ent, *(x[1] for x in c), 4]
            n.append(sum(x * y for x, y in zip(a, a[1:])))
        assert max(n) / min(n) < 1.04
