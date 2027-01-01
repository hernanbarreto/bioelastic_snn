"""Una vida de desafíos con una sola red y la suficiencia como reposo (mundo/desafios.py, mundo/suficiencia.py)."""
import copy
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo import desafios as D
from bioelastic.mundo import juegos as J
from bioelastic.mundo import montana as MC
from bioelastic.mundo.pong import BASE, VERSIONES, base_anterior
from bioelastic.mundo.suficiencia import Suficiencia

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
JUEGOS = [{"juego": "pong"}, {"juego": "pong", "nivel": 6}, {"juego": "pong", "cruce": True}, {"juego": "carro"},
          {"juego": "montana"}, {"juego": "atrapar"}]


@pytest.fixture
def versiones():
    antes = dict(VERSIONES)
    yield VERSIONES
    VERSIONES.clear()
    VERSIONES.update(antes)


@pytest.fixture
def default_030():
    """Las condiciones de exp_desafios se midieron sobre ese default."""
    base_anterior("0.3.0")
    yield
    BASE.clear()


@pytest.fixture
def default_040():
    """El default sin recuerdos, soltar ni marco."""
    base_anterior("0.4.0")
    yield
    BASE.clear()


# ---------------------------------------------------------------- el mundo
@pytest.mark.parametrize("ojo", ["comun", "propio"])
def test_un_ojo_para_todos_y_determinismo(ojo):
    g = [dict(j, pasos=300) for j in JUEGOS]
    a, b, rng = D.MundoDesafios(g, 3, ojo), D.MundoDesafios(g, 3, ojo), np.random.default_rng(0)
    while not a.fin:
        u = int(rng.integers(3))
        o, p = a.paso(u, 900.0, 100.0), b.paso(u, 900.0, 100.0)
        assert np.array_equal(o.lineas, p.lineas) and o[1:] == p[1:]
        assert o.lineas.shape == (D.N_OJO[ojo],) and o.lineas.min() >= 0 and o.lineas.max() <= 1
        assert o.simbolo in (-1, 0, 1, 2, 3)
    assert a.t == 300 * len(g) and [f["t0"] for f in a.fases] == [300 * i for i in range(len(g))]


def test_la_energia_sigue_de_un_desafio_a_otro():
    m = D.MundoDesafios([{"juego": "montana", "pasos": 50}, {"juego": "pong", "pasos": 50}], 0)
    for _ in range(50):
        o = m.paso(1, 1000.0, 0.0)
    assert len(m.fases) == 2 and o.E == pytest.approx(0.5 - 50 * 0.0014)
    assert m.gasto == pytest.approx(50 * 0.0014)
    assert m.paso(1, 1000.0, 0.0).E == pytest.approx(0.5 - 51 * 0.0014)


def test_pasa_al_dominar_o_en_el_tope():
    m = D.MundoDesafios([{"juego": "atrapar", "racha": 5, "tope": 500, "quedarse": 90}, {"juego": "atrapar", "racha": 5, "tope": 90}], 0)
    while len(m.fases) == 1:
        m.paso(m.control())
    assert m.fases[0]["domina"] and m.fases[0]["t_domina"] == 45 and m.t == 135
    while not m.fin:
        m.paso(0)
    assert m.t == 225


@pytest.mark.parametrize("d", [{"juego": "pong"}, {"juego": "pong", "cruce": True}, {"juego": "carro"}, {"juego": "montana"},
                               {"juego": "atrapar"}])
def test_se_puede_dominar_y_vivir_de_eso(d):
    """El control programado no falla y su balance es positivo pagando el gasto de la red."""
    m = D.MundoDesafios([dict(d, pasos=4000)], 1)
    ing = 0.0
    for _ in range(4000):
        m.j.m.E = E = 0.3
        g = m.gasto
        ing += m.paso(m.control(), 900.0, 0.0).E - E + (m.gasto - g)
    assert all(r for _, r in m.fases[0]["intentos"]) and ing > m.gasto


def test_el_cruce_es_local():
    a, b = D._Pong({"juego": "pong"}, 0), D._Pong({"juego": "pong", "cruce": True}, 0)
    for j in (a, b):
        j.s_previo = 5
    assert [a.acto(x) for x in range(3)] == [b.acto(x) for x in range(3)] == [0, 1, 2]
    a.s_previo = b.s_previo = 6
    assert [a.acto(x) for x in range(3)] == [0, 1, 2] and [b.acto(x) for x in range(3)] == [2, 1, 0]


# ---------------------------------------------------------------- la señal
def _vida(s, fallos, pasos, g=0.001, cada=100, E=0.0):
    """Cobra 0.15 cada `cada` pasos, o pierde 0.1 si ese intento está en `fallos`."""
    for t in range(1, pasos + 1):
        k = t // cada if t % cada == 0 else None
        s.paso((0.0 if k is None else -0.1 if k in fallos else 0.15) - g, g)
    return s


def test_cierra_con_aciertos_y_abre_con_dos_fallos():
    s = _vida(Suficiencia(), {1}, 6000)
    assert not s.cerrada
    _vida(s, set(), 6500)
    assert s.cerrada and len(s.cambios) == 1          # 65 + 51 oportunidades de 100 pasos
    _vida(s, {1}, 5000)
    assert s.cerrada                                  # un fallo aislado no la abre
    _vida(s, {1, 3}, 300)
    assert not s.cerrada


def test_la_deuda_no_cuenta():
    """Si alcanza o no lo dice el cambio de energía y nunca el nivel: la misma vida con la reserva llena o en deuda es la misma."""
    def vive(E, **k):
        s, rng = Suficiencia(**k), np.random.default_rng(0)
        return s, [s.paso((0.15 if rng.random() > 0.02 else -0.1) - 0.001 if t % 90 == 0 else -0.001, 0.001, E=E(t)) for t in range(20000)]
    llena, deuda, sube = (lambda t: 0.7), (lambda t: -5.0), (lambda t: 0.7 * t / 20000)
    a, de_a = vive(llena)
    assert a.cambios
    for E in (deuda, sube):
        b, de_b = vive(E)
        assert de_a == de_b and a.cambios == b.cambios
    # con el examen, el nivel dice cuándo conviene probarse, y solo eso: sin la reserva llena no se examina
    c, _ = vive(sube, examina=True, llena=True)
    assert not c.serena and not c.examen


def test_no_depende_de_la_escala_de_la_energia():
    a, b = Suficiencia(), Suficiencia()
    rng = np.random.default_rng(0)
    for t in range(20000):
        d = 0.0 if t % 90 else (0.15 if rng.random() > 0.02 else -0.1)
        assert a.paso(d - 0.001, 0.001) == b.paso(50 * (d - 0.001), 0.05)
    assert a.cambios == b.cambios and a.cambios


def test_quien_nunca_cobro_no_sabe_y_la_sequia_es_un_fallo():
    s = Suficiencia()
    for _ in range(50000):
        assert not s.paso(-0.001, 0.001)
    s = _vida(Suficiencia(), {1}, 14000)
    assert s.cerrada
    for _ in range(700):
        s.paso(-0.001, 0.001)
    assert not s.cerrada and s.fallos == 3


def test_la_alerta_adelanta_y_no_abre_sola():
    s = _vida(Suficiencia(alerta=True), {1}, 14000)
    for _ in range(50):
        s.paso(-0.001, 0.001, sorpresa=True)
    assert s.cerrada
    s.paso(-0.101, 0.001)
    assert not s.cerrada


# ---------------------------------------------------------------- la red
def _pesos(ag):
    r = ag.red
    return [r.W_a.w, r.w_c.w, *r.red.W[1:], *r.red.b[1:]]


def _jugar(ag, m, pasos, hacer=None):
    o = m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if hacer:
            hacer()


def test_apagada_o_abierta_es_el_default(versiones, default_040):
    """Sobre la 0.4.0: sin la pieza no hay nada nuevo, y con la pieza siempre abierta la vida es la misma, bit a bit."""
    versiones["abierta"] = dict(suficiencia=dict(tasa=1e-9))
    A = []
    for v in ("default", "abierta"):
        ag, m = J.AgenteCerebro(MC.Interfaz, 5, v), MC.MundoMontana(MC.ConfigMontana(), 5)
        J.vivir(ag, m, 5500)
        ag2, m2 = D.agente(5, v), D.MundoDesafios([{"juego": "pong", "pasos": 5500}], 5)
        _jugar(ag2, m2, 5500)
        A.append([*_pesos(ag), *_pesos(ag2), np.array([m.E, m2.observar().E])])
    assert all(np.array_equal(x, y) for x, y in zip(*A))
    assert D.agente(0, "default").red.suf is None


def test_en_reposo_nada_cambia_ni_explora_y_sigue_anticipando(versiones):
    versiones["x"] = dict(suficiencia=True, explorar=1000.0, silencio=True, periodo_critico=100)
    ag, m = D.agente(2, "x"), D.MundoDesafios([{"juego": "pong", "pasos": 3000}], 2)
    _jugar(ag, m, 500)
    r = ag.red
    r.suf.premio, r.suf.cerrada, r.suf.h = 0.15, True, 1e9        # sabe, y ningún fallo la abre
    m.j.m.E, r._E_prev = -20.0, None                              # con hambre y sin cobrar
    ag.paso(m.observar())
    w0, e0, pred = [w.copy() for w in _pesos(ag)], r.cuenta["spk_aprender"], []
    _jugar(ag, m, 400, lambda: pred.append(r.pred.copy()))
    assert r.sabe and all(np.array_equal(a, b) for a, b in zip(w0, _pesos(ag)))
    assert r.cuenta["spk_aprender"] == e0 and not r.sesgo_exp.any() and np.ptp(pred, axis=0).max() > 0
    r.suf.cerrada = False
    _jugar(ag, m, 50)
    assert not np.array_equal(w0[2], _pesos(ag)[2])


def test_siente_su_gasto_igual_que_el_mundo_lo_cobra(versiones):
    versiones["x"] = dict(suficiencia=True)
    ag, m = D.agente(1, "x"), D.MundoDesafios([{"juego": "montana", "pasos": 300}], 1)
    _jugar(ag, m, 299)
    ag.paso(m.observar())
    s = ag.red.suf
    assert s.fallos == 0 and s.premio == 0.0          # sin cima no hay premio ni golpe: el gasto calculado es el cobrado
    assert s.sin_cobrar == pytest.approx(m.gasto, rel=1e-9)


def test_el_examen_no_toca_a_la_red():
    import exp_desafios as X
    ag, m = D.agente(3), D.MundoDesafios([{"juego": "carro", "pasos": 600}], 3)
    _jugar(ag, m, 500)
    w = [x.copy() for x in _pesos(ag)]
    a, b = (X.examinar(ag, {"juego": "pong"}, 3, 400) for _ in range(2))
    assert a == b and all(np.array_equal(x, y) for x, y in zip(w, _pesos(ag)))
    C = X.criterios()
    assert set(C["semillas_medicion"]) <= set(C["guiones"])
    for n in C["guiones"]:
        assert X.guion(n, 0, C) == X.guion(n, 0, C)


# ---------------------------------------------------------------- guardar lo que alcanza
def _en_reposo(ag, m):
    r = ag.red
    r.suf.premio, r.suf.cerrada, r.suf.h = 0.15, True, 1e9
    return r


def test_las_protecciones_piden_la_suficiencia(versiones):
    import exp_desafios as X
    for k in ("consolidacion", "sueno"):
        versiones["x"] = {k: X.CONDICIONES["suf_con_sue"][k]}
        with pytest.raises(ValueError, match="suficiencia"):
            D.agente(0, "x")


def test_mientras_aprende_las_protecciones_no_cambian_nada(versiones, default_030):
    """Abierta, la vida es la del default bit a bit: ni la cadena frena ni el sueño se sondea."""
    import exp_desafios as X
    versiones["x"] = dict(X.CONDICIONES["suf_con_sue"], suficiencia=dict(tasa=1e-9))
    A = []
    for v in ("sin_sueno", "x"):
        ag = D.agente(5, v)
        m = D.MundoDesafios([{"juego": "carro", "pasos": 5000}, {"juego": "pong", "pasos": 1500}], 5)
        _jugar(ag, m, 6499)
        A.append([*_pesos(ag), np.array([m.observar().E])])
    assert all(np.array_equal(x, y) for x, y in zip(*A))
    assert ag.red.hip.n_episodios() > 0 and ag.red.cuenta["sondas"] == 0


def test_la_cadena_guarda_en_reposo_y_acerca_lo_viejo_y_lo_nuevo(versiones):
    versiones["x"] = dict(suficiencia=True, periodo_critico=0, consolidacion=dict(variables=2, tau=200.0, reposo=True))
    ag, m = D.agente(1, "x"), D.MundoDesafios([{"juego": "pong", "pasos": 9000}], 1)
    _jugar(ag, m, 1500)
    r = _en_reposo(ag, m)
    w, cad = r.cadenas[0]
    assert w is r.W_a.w and cad.t == 0 and not cad.u[0].any()      # aprendiendo, la lenta no se movió
    viejo = w.copy()
    _jugar(ag, m, 2500)
    guardado = cad.u[0].copy()
    assert np.linalg.norm(guardado - viejo) < 0.35 * np.linalg.norm(viejo)
    r.W_a.w += 1.0                                                 # lo que se aprende después pisa la rápida
    r.suf.cerrada = False
    _jugar(ag, m, 100)
    assert np.array_equal(cad.u[0], guardado)                      # y la lenta conserva lo de antes
    lejos = np.linalg.norm(w - guardado)
    r.suf.cerrada = True
    _jugar(ag, m, 1500)
    assert np.linalg.norm(w - guardado) < 0.6 * lejos and np.linalg.norm(cad.u[0] - guardado) > 0


def test_el_sueno_solo_ocurre_en_reposo_y_no_toca_la_accion(versiones):
    import exp_desafios as X
    versiones["x"] = dict(X.CONDICIONES["suf_sue"], periodo_critico=0)
    ag, m = D.agente(4, "x"), D.MundoDesafios([{"juego": "carro", "pasos": 3000}, {"juego": "pong", "pasos": 9000}], 4)
    _jugar(ag, m, 2900)
    r = _en_reposo(ag, m)
    _jugar(ag, m, 90)                                     # sondas en reposo: cada memoria presente toma su referencia
    for a in r.hip.maduras():
        a.ref = a.e_sonda = 0.0                           # lo dominaba sin error
    r.suf.cerrada = False
    _jugar(ag, m, 3000)
    assert r.cuenta["sondas"] <= 1 and r.cuenta["pasos_dormido"] == 0
    r.suf.cerrada = True
    actor, corteza = r.W_a.w.copy(), r.red.W[1].copy()
    r._rato_seguro = lambda *a: True
    _jugar(ag, m, 1500)
    assert r.cuenta["repasos"] > 0 and r.cuenta["pasos_dormido"] > 0
    assert np.array_equal(actor, r.W_a.w) and not np.array_equal(corteza, r.red.W[1])


# ---------------------------------------------------------------- la lectura
def test_la_lectura_y_la_eleccion(tmp_path, monkeypatch, capsys):
    """El banco entero en chico: corre, retoma, elige y lee."""
    import exp_desafios as X
    monkeypatch.setattr(X, "SALIDA", tmp_path)
    C = X.criterios()
    for d in C["desafios"].values():
        d.update(racha=1, tope=600, quedarse=100)
    for g in C["guiones"].values():
        g["fases"] = [x if isinstance(x, str) else {**x, **({"pasos": 400} if "pasos" in x else {})} for x in g["fases"]]
        g.update({k: v for k, v in (("examen", 150), ("serie", 100)) if k in g})
        if "visitas" in g:
            g["visitas"] = dict(g["visitas"], rondas=1, pasos=200)
    monkeypatch.setattr(X, "criterios", lambda: C)
    for g in ("secuencia", "calle", "quietud", "quietud_carro", "turnos"):
        a = C["semillas_medicion"][g]["primera"][0]
        X.correr(g, ["default"] + (["suf"] if g != "turnos" else []), range(a, a + 2), C)
        X.correr(g, ["default"], range(a, a + 1), C)
    p = C["piloto"]["semillas"][0]
    for g in ("piloto_alto4", "piloto_alto6", "piloto_alto8"):
        X.correr(g, ["default"], range(p, p + 2), C)
    for g in ("calle", "quietud"):
        X.correr(g, ["suf", "suf_alerta"], range(p, p + 2), C)
    a = C["semillas_medicion"]["secuencia"]["primera"][0]
    v = X.vivir("secuencia", "suf_ram", a, C)
    assert "ramas" in v and set(v["sabe_final"]) == {"carro", "bajo", "alto"}
    assert set(v["ramas_guardadas"]) == {"total", "completas", "maximo", "veces_que_aprende", "borradas"}
    q = X.refutar(300)
    assert q["filas"] and "juicio" in q and all(0 <= z["pasos"] <= 300 for z in q["filas"])
    r = X.informe()
    assert {"olvido", "injerto", "turnos_contra_secuencia"} <= set(r["mundo"]) and set(r) == {"mundo", "suf"}
    e = X.piloto()
    assert set(e["alto"]) == {"alto4", "alto6", "alto8", "eleccion"} and e["alerta"]["eleccion"] in ("suf", "suf_alerta")


def test_gana_dana_y_duda():
    import exp_desafios as X
    b = np.linspace(9, 11, 20)
    r = np.random.default_rng(0).normal(0, 0.1, 20)
    assert [X.comparar(b + d + r, b)["estado"] for d in (1, -0.5, -2)] == ["gana", "no daña", "daña"]
    assert X.comparar(b - 1 + 50 * r, b)["estado"] == "duda" and X.comparar(b - 2 + r, b, -1)["estado"] == "gana"


def test_las_elecciones_salen_de_la_regla_y_exigen_las_vidas(tmp_path, monkeypatch, capsys):
    import json

    import exp_desafios as X
    C = X.criterios()
    C.pop("eleccion", None)
    monkeypatch.setattr(X, "SALIDA", tmp_path)
    monkeypatch.setattr(X, "CRIT", tmp_path / "c.json")
    X.CRIT.write_text(json.dumps(C))
    with pytest.raises(SystemExit, match="faltan"):
        X.fijar("alto")

    def vida(g, c, s, fases, **k):
        f = tmp_path / g / c / f"s{s}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"guion": g, "cond": c, "semilla": s, "fases": fases, **k}))

    ex = lambda **k: {a: {"acierto": b, "n": 9} for a, b in k.items()}  # noqa: E731
    F = lambda n, sabe, **k: {"nombre": n, "domina": True, "pasos": 20000, "sabe": sabe, "primeros": [1], **k}  # noqa: E731
    for n, r in ((4, ["10", "20", "30"]), (6, ["10", "20"]), (8, ["10"])):
        for s in range(*C["piloto"]["semillas"]):
            vida(f"piloto_alto{n}", "default", s, [F("bajo", ex(**{f"alto{n}": 0.5})), F(f"alto{n}", ex(**{f"alto{n}": 0.9}), t_racha=dict.fromkeys(r, 1))])
    X.fijar("alto")
    C = X.criterios()
    assert C["eleccion"]["alto"] == {"nivel": 6, "racha": 20} and C["desafios"]["alto"]["nivel"] == 6
    for c, t in (("suf", 900), ("suf_alerta", 300)):
        for s in range(*C["piloto"]["semillas"]):
            vida("calle", c, s, [F("bajo", {}), F("cruce", {}, t0=100), F("bajo", {})], cambios=[[50, True], [100 + t, False]],
                 politica=[{"zona": 0.1, "resto": 0.1}] * 2)
            vida("quietud", c, s, [], serie=[{"fase": 1, "reposo": 0.99}])
    X.fijar("pieza")
    assert X.resolver("default,PIEZA") == ["default", "suf_alerta"]
    for s in range(*C["semillas_medicion"]["secuencia"]["primera"]):
        vida("secuencia", "default", s, [F("carro", ex(carro=0.9)), F("bajo", {}),
                                         F("alto", ex(carro=0.0), injerto=ex(accion=0.8, corteza=0.1))])
    X.fijar("proteccion")
    assert X.resolver("PROTECCION,TAU3") == ["suf_alerta_con", "suf_alerta_con3"]
    for c, a in (("suf_alerta_con", 0.3), ("suf_alerta_con3", 0.6)):
        for s in range(*C["enmienda_1"]["semillas_tau"]):
            vida("secuencia", c, s, [F(x, {}) for x in ("carro", "bajo", "alto")], sabe_final=ex(carro=a))
    X.fijar("tau")
    assert X.resolver("PIEZA,PROTECCION") == ["suf_alerta", "suf_alerta_con3"]
    assert X.resolver("RAMAS,RAMAS_AZAR") == ["suf_alerta_ram", "suf_alerta_ram_azar"]


# ---------------------------------------------------------------- recordar antes de aprender
G0 = 0.001


class _Vida:
    """Ramas y suficiencia sin red: un peso, y un mundo que paga si el peso es el que pide."""

    def __init__(self, **k):
        from bioelastic.mundo.ramas import Ramas
        self.w = np.zeros(3)
        self.r, self.s = Ramas([self.w], 4, **k), Suficiencia()
        self.pide, self.ve, self.aprende, self.k = 0.0, 0, True, 0
        self.s.costo = 0.1

    def vivir(self, pasos):
        for _ in range(pasos):
            self.k += 1
            antes, e = self.s.cerrada, 0.0
            if self.k % 100 == 0:
                bien = abs(self.w[0] - self.pide) < 0.5
                e = 0.15 if bien else -0.1
            self.s.paso(e - G0, G0)
            self.r.paso(self.s, antes, self.s.cerrada)
            self.r.ver(np.eye(4)[self.ve])
            if not self.s.cerrada and self.aprende and e < 0:
                self.w += 0.1 * np.sign(self.pide - self.w[0])
        return self

    def que(self, x):
        return sum(h[1] == x for h in self.r.historia)


@pytest.mark.parametrize("reconoce", [None, "previo", "ahora", "ver"])
def test_dos_respuestas_a_lo_mismo_conviven_sin_reaprender(reconoce):
    """La calle cerrada: se ve igual y pide lo contrario."""
    v = _Vida(reconoce=reconoce)
    v.pide = 2.0
    v.vivir(20000)
    assert len(v.r.R) == 1 and v.s.cerrada
    v.pide = -2.0
    v.vivir(20000)
    assert v.que("aprende") == 1 and len(v.r.R) == 2 and v.s.cerrada and abs(v.w[0] + 2) < 0.5
    guardado = [r.pesos[0].copy() for r in v.r.R]
    v.aprende = False                          # desde acá solo puede recordar
    for pide in (2.0, -2.0, 2.0):
        v.pide = pide
        f = v.s.fallos
        v.vivir(9000)
        assert v.s.cerrada and abs(v.w[0] - pide) < 0.5 and v.s.fallos - f <= 4
    assert v.que("aprende") == 1 and len(v.r.R) == 2
    assert all(np.array_equal(a, r.pesos[0]) for a, r in zip(guardado, v.r.R))      # probar no es aprender


@pytest.mark.parametrize("reconoce", [None, "previo", "ahora"])
def test_lo_que_se_ve_ordena_las_candidatas(reconoce):
    v = _Vida(reconoce=reconoce)
    for ve, pide in ((0, 2.0), (1, -2.0), (2, 5.0)):
        v.ve, v.pide = ve, pide
        v.vivir(25000)
    assert len(v.r.R) == 3
    v.ve, v.pide, f, h = 0, 2.0, v.s.fallos, len(v.r.historia)
    v.vivir(9000)
    assert v.s.fallos - f == 2 and [x[1] for x in v.r.historia[h:]] == ["recuerda", "prueba", "alcanza"]


@pytest.mark.parametrize("reconoce", [None, "previo", "ahora"])
def test_dos_fallos_por_azar_no_crean_ramas(reconoce):
    v = _Vida(reconoce=reconoce)
    v.pide = 2.0
    v.vivir(20000)
    w = v.w.copy()
    for _ in range(5):
        v.pide = -2.0
        v.vivir(200)                           # dos fallos y todo vuelve a ser como antes
        v.pide = 2.0
        v.vivir(9000)
    assert len(v.r.R) == 1 and v.que("aprende") == 0 and np.array_equal(w, v.w) and v.s.cerrada


@pytest.mark.parametrize("desmiente", [False, True])
def test_notar_al_ver_vuelve_a_lo_sabido_sin_fallar(desmiente):
    v = _Vida(reconoce="ver", desmiente=desmiente)
    for ve, pide in ((0, 2.0), (1, -2.0), (2, 5.0)):
        v.ve, v.pide = ve, pide
        v.vivir(25000)
    assert len(v.r.R) == 3
    guardado = [r.pesos[0].copy() for r in v.r.R]
    for ve, pide in ((0, 2.0), (1, -2.0), (0, 2.0)):
        v.ve, v.pide, h = ve, pide, len(v.r.historia)
        f = v.s.fallos
        v.vivir(9000)
        assert v.s.fallos - f <= 2 and v.s.cerrada and abs(v.w[0] - pide) < 0.5
        assert [x[1] for x in v.r.historia[h:]] == ["ve otra", "recuerda", "prueba", "alcanza"]
    assert all(np.array_equal(a, r.pesos[0]) for a, r in zip(guardado, v.r.R))      # buscar no cambia lo guardado


def test_notar_al_ver_se_lee_y_se_refuta_como_esta_escrito():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    import exp_desafios as X
    import exp_ver as V
    C, K = V.criterios()
    assert set(C["condiciones"]) <= set(X.CONDICIONES) and all(x in K["desafios"] for x in K["guiones"]["espejo"]["fases"])
    r = {"fases": [{"t0": 0}, {"t0": 9000}], "ramas": [[4999, "ve otra", 0], [5000, "ve otra", 0], [6000, "recuerda", 1]]}
    assert V.por_la_vista(r, 0) == 2 and V.por_la_vista(r, 1) == 1
    e = lambda x: {"estado": x}  # noqa: E731
    o = {"cambios_por_la_vista": {m: {"suf_ram_ver": {"cambian": 0.1}} for m in ("calle", "espejo", "quietud", "quietud_carro")},
         "nivel": {"secuencia": {"suf_ram_ver": {"visitas_bajo": 0.96}}},
         "suf_ram_ver contra suf_ram": {"calle": {"dominar_el_cruce": e("duda")}, "espejo": {"dominar_el_espejo": e("no daña")}},
         "suf_ram_ver contra duerme": {"secuencia": {"dominar_alto": e("no daña")}},
         "suf_ram_ver contra suf_ram_rec2": {"secuencia": {"visitas_carro": e("gana"), "visitas_bajo": e("duda"), "visitas_alto": e("duda")},
                                             "quietud_carro": {"acierto": e("gana")}}}
    assert not any(V.refutaciones(o, "suf_ram_ver").values())
    o["cambios_por_la_vista"]["espejo"]["suf_ram_ver"]["cambian"] = 0.3
    o["nivel"]["secuencia"]["suf_ram_ver"]["visitas_bajo"] = 0.93
    assert [k for k, v in V.refutaciones(o, "suf_ram_ver").items() if v] == ["se_deja_enganar", "no_nota_antes"]


@pytest.mark.parametrize("desmiente", [False, True])
def test_si_se_ven_igual_la_vista_no_decide(desmiente):
    """La calle y el espejo: dos respuestas opuestas a lo mismo que se ve. Mandan los fallos."""
    v = _Vida(reconoce="ver", desmiente=desmiente)
    for pide in (2.0, -2.0, 2.0, -2.0, 2.0):
        v.pide, f = pide, v.s.fallos
        v.vivir(20000)
        assert v.s.cerrada and v.s.fallos - f >= (2 if pide < 0 else 0)
    assert v.que("ve otra") == 0 and len(v.r.R) == 2


@pytest.mark.parametrize("desmiente", [False, True])
def test_notar_al_ver_dos_fallos_por_azar_no_tocan_lo_guardado(desmiente):
    v = _Vida(reconoce="ver", desmiente=desmiente)
    v.pide = 2.0
    v.vivir(20000)
    buena, w = v.r.R[0], v.w.copy()
    for _ in range(3):
        v.pide = -2.0
        v.vivir(200)
        v.pide = 2.0
        v.vivir(16000)
    assert any(q is buena for q in v.r.R) and np.array_equal(buena.pesos[0], w) and v.s.cerrada and v.que("ve otra") == 0


def test_si_cambia_mientras_aprende_guarda_a_medias_y_recuerda():
    v = _Vida()
    v.pide = 2.0
    v.vivir(20000)
    v.ve, v.pide = 1, 50.0
    v.vivir(6000)                              # no le alcanza nada: aprende sin llegar
    assert not v.s.cerrada and v.que("aprende") == 1
    v.ve, v.pide, v.aprende, llego = 0, 2.0, False, v.w[0]
    v.vivir(9000)
    assert v.s.cerrada and v.que("guarda a medias") == 1 and [r.alcanza for r in v.r.R] == [True, False]
    v.ve, v.pide = 1, 50.0
    v.vivir(3000)
    assert v.r.actual is not None and not v.r.actual.alcanza and len(v.r.R) == 2
    assert v.w[0] == llego > 7                 # sigue donde había quedado


def test_la_memoria_tiene_tope_y_cada_rama_cuesta():
    from bioelastic.mundo.ramas import Ramas
    r = Ramas([np.zeros(500), np.zeros((50, 10))], 4, maximo=3)
    s = Suficiencia()
    assert r.paso(s, False, False)[0] == 0
    for k in range(5):
        r.t, r.actual = 10 * k, None
        assert r.guardar(k != 1) == 1000
    assert len(r.R) == 3 and [q.usada for q in r.R] == [20, 30, 40]                 # la incompleta se fue primero, después la más vieja
    assert sum(r.paso(s, False, False)[0] for _ in range(100)) == pytest.approx(300, abs=1)
    with pytest.raises(ValueError):
        Ramas([np.zeros(3)], 4, maximo=1)


def test_las_ramas_en_la_red(versiones, default_030):
    """Mientras aprende es el default; en reposo guarda; al abrir otra rama cambia toda la red y lo guardado queda igual."""
    versiones["abierta"] = dict(suficiencia=dict(tasa=1e-9), ramas=4, sueno=None)
    A = []
    for v in ("sin_sueno", "abierta"):
        ag, m = D.agente(5, v), D.MundoDesafios([{"juego": "pong", "pasos": 5000}], 5)
        o, antes = m.observar(), 0.0
        for _ in range(4999):
            a = ag.paso(o)
            c = ag.red.cuenta.get("syn_ramas", 0.0)
            o = m.paso(a, ag.spikes, ag.sinapsis - (c - antes))
            antes = c
        A.append(_pesos(ag))
    # sin cobrarle las dos medias de lo que se ve, la vida es la del default bit a bit
    assert all(np.array_equal(x, y) for x, y in zip(*A)) and ag.red.ram.R == [] and ag.red.cuenta["syn_ramas"] > 0
    versiones["x"] = dict(suficiencia=True, ramas=4, periodo_critico=0, sueno=None)
    ag, m = D.agente(2, "x"), D.MundoDesafios([{"juego": "pong", "pasos": 9000}], 2)
    r = ag.red
    r.ram.minimo = 10 ** 9
    _jugar(ag, m, 1500)
    r.suf.premio, r.suf.costo = 0.15, 0.1
    r.suf.M = -r.suf.h                                        # se dio por satisfecha
    r.suf.costo, r.suf.golpe = 0.1, 0.0
    _jugar(ag, m, 2)
    assert r.sabe and len(r.ram.R) == 1
    r.suf.golpe = np.log(10)
    g = [a.copy() for a in r.ram.R[0].pesos]
    assert all(np.array_equal(a, b) for a, b in zip(g, r.ram.vivos)) and r.ram.vivos[0] is r.W_a.w and r.ram.vivos[2] is r.red.W[1]
    r.ram.R[0].pesos[0][:] = 7.0                              # otra respuesta guardada
    r.suf.A = r.suf.h + 1
    _jugar(ag, m, 1)
    assert r.ram.prueba and r.sabe and (r.W_a.w == 7.0).all() and np.array_equal(r.red.W[1], g[2])
    for k in (dict(ramas=4, sueno=None), dict(ramas=4, suficiencia=True, sueno=None, consolidacion=dict(variables=2, tau=200.0)),
              dict(ramas=4, suficiencia=True), dict(ramas=dict(donde="corteza"), suficiencia=True)):
        versiones["mal"] = k
        with pytest.raises(ValueError, match="ramas"):
            D.agente(0, "mal")


def test_venir_de_cobrar_migajas_no_inventa_fallos():
    """De CartPole, que paga un poco en cada paso, a un mundo que paga de a ratos."""
    s = Suficiencia()
    for t in range(1, 4001):
        s.paso((-0.1 if t % 50 == 0 and t < 1000 else 0.002) - G0, G0)
    f, u = s.fallos, s.oportunidad
    _vida(s, set(), 1000)
    assert s.fallos == f and s.oportunidad == pytest.approx(u, rel=0.01)


@pytest.mark.parametrize("reconoce", [None, "previo"])
def test_si_cambia_lo_que_ve_lo_que_aprendia_no_se_pisa(reconoce):
    # "ahora" no pasa: mide el rango solo en intentos de más de 100 pasos, y con intentos más cortos no nota el cambio
    """Todavía no sabía nada, no hay nada guardado y cambia el desafío: lo aprendido a medias queda en su rama."""
    v = _Vida(reconoce=reconoce)
    v.pide, v.s.premio = 50.0, 0.15            # algo había cobrado
    v.vivir(8000)
    assert not v.r.R
    v.ve, v.pide, llego = 1, -2.0, v.w[0]
    v.vivir(30000)
    assert v.s.cerrada and [r.alcanza for r in v.r.R] == [False, True] and v.r.R[0].pesos[0][0] == pytest.approx(llego, abs=0.35)


def test_controles_de_las_ramas(versiones, default_030):
    """El azar no prueba ni compara, y no toca lo guardado; el grande tiene tantas sinapsis como 8 ramas."""
    import exp_desafios as X
    v = _Vida(azar=3)
    v.pide = 2.0
    v.vivir(20000)
    g = v.r.R[0].pesos[0].copy()
    v.pide = -2.0
    v.vivir(20000)
    assert v.que("recuerda") >= 1 and v.que("prueba") == v.que("alcanza") == 0 and np.array_equal(g, v.r.R[0].pesos[0])
    for c in ("grande", "suf_ram", "suf_ram_azar"):
        versiones[c] = X.CONDICIONES[c]
    r = D.agente(0, "suf_ram").red.ram
    assert sum(w.size for w in X.arreglos(D.agente(0, "grande").red)) == pytest.approx(r.maximo * r.n, rel=0.01)
    assert D.agente(0, "suf_ram_azar").red.ram.azar is not None and r.azar is None


def test_la_refutacion_admite_mas_ramas_que_desafios():
    """Una red congelada que se rinde puede guardar su copia a medias: esa rama no es de ningún desafío."""
    import types

    import exp_desafios as X
    a, b, c = object(), object(), object()
    ram = types.SimpleNamespace(R=[a, b, c], actual=c)
    assert X.nombre_de(ram, ["carro", "bajo"]) is None
    ram.actual = b
    assert X.nombre_de(ram, ["carro", "bajo"]) == "bajo"
    ram.actual = None
    assert X.nombre_de(ram, ["carro", "bajo"]) is None


# ---------------------------------------------------------------- reconocer por lo que ve
def _dos_situaciones(reconoce):
    v = _Vida(reconoce=reconoce)
    for ve, pide in ((0, 2.0), (1, -2.0)):
        v.ve, v.pide = ve, pide
        v.vivir(25000)
    assert [r.alcanza for r in v.r.R] == [True, True]
    v.pide = 50.0                              # lo segundo ya no alcanza y nada alcanza: se pone a aprender
    v.vivir(1500)
    assert v.que("aprende") >= 1 and not v.s.cerrada
    return v


def test_reconoce_el_cambio_apenas_empezo_a_aprender():
    """Sin reconocer, la red que recién aprende no tiene con qué comparar y sigue sobre la rama equivocada."""
    pasos = {}
    for rec in (None, "previo"):
        v = _dos_situaciones(rec)
        v.ve, v.pide, h = 0, 2.0, len(v.r.historia)
        v.vivir(1000)
        pasos[rec] = [x[1] for x in v.r.historia[h:]]
        assert (v.s.cerrada and abs(v.w[0] - 2) < 0.5) == bool(rec)
    assert pasos[None] == [] and pasos["previo"] == ["guarda a medias", "recuerda", "prueba"]


def test_al_recordar_no_prueba_lo_de_otra_situacion():
    n = {}
    for rec in (None, "previo"):
        v = _Vida(reconoce=rec)
        for ve, pide in ((0, 2.0), (1, -2.0), (2, 5.0)):
            v.ve, v.pide = ve, pide
            v.vivir(25000)
        v.pide, h = 50.0, len(v.r.historia)    # lo mismo a la vista, y lo que sabe deja de alcanzar
        v.vivir(1500)
        n[rec] = sum(x[1] == "prueba" for x in v.r.historia[h:])
    assert n == {None: 3, "previo": 1}


def test_reconocer_viene_apagado_y_no_va_con_el_azar(versiones):
    import exp_desafios as X
    from bioelastic.mundo.ramas import Ramas
    for c in ("suf_ram", "suf_ram_rec"):
        versiones[c] = X.CONDICIONES[c]
        assert D.agente(0, c).red.ram.reconoce == ("previo" if c == "suf_ram_rec" else None)
    with pytest.raises(ValueError, match="azar"):
        Ramas([np.zeros(3)], 4, azar=1, reconoce="previo")


def test_la_forma_de_reconocer_la_fija_el_piloto(tmp_path, monkeypatch, capsys):
    import json

    import exp_desafios as X
    C = X.criterios()
    C["eleccion"] = {"pieza": "suf", "ramas": "suf_ram"}
    monkeypatch.setattr(X, "SALIDA", tmp_path)
    monkeypatch.setattr(X, "CRIT", tmp_path / "c.json")
    X.CRIT.write_text(json.dumps(C))
    with pytest.raises(SystemExit, match="faltan"):
        X.fijar("reconoce")
    for c, a in (("suf_ram", 0.9), ("suf_ram_rec", 0.6), ("suf_ram_rec2", 0.7)):
        for s in range(*C["enmienda_4"]["piloto"]["semillas"]):
            f = tmp_path / "secuencia" / c / f"s{s}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"semilla": s, "fases": [{"nombre": x, "acierto": a} for x in ["carro"] * 5 + ["carro", "bajo", "alto"]]}))
    X.fijar("reconoce")
    assert X.resolver("RAMAS,RECONOCE") == ["suf_ram", "suf_ram_rec2"]


# ---------------------------------------------------------------- mejorar sin arruinar: practicar en una copia
class _Practica(_Vida):
    """Un mundo quieto donde se falla con una probabilidad que depende del peso. Practicar lo mueve `mueve` por intento."""

    def __init__(self, falla, mueve, semilla=0):
        super().__init__(practica=True)
        self.falla, self.mueve, self.azar = falla, mueve, np.random.default_rng(semilla)
        self.practico, self.guardado = [], []

    def vivir(self, pasos):
        r, s = self.r, self.s
        for _ in range(pasos):
            self.k += 1
            antes, e = s.cerrada, 0.0
            if self.k % 100 == 0:
                e = -0.1 if self.azar.random() < self.falla(self.w[0]) else 0.15
            s.paso(e - G0, G0)
            r.paso(s, antes, s.cerrada)
            r.ver(np.eye(4)[0])
            if r.practicando and self.k % 100 == 0:
                self.w += self.mueve
            self.practico.append(r.practicando)
            self.guardado.append(r.R[0].pesos[0][0] if r.R else 0.0)
        return self


def test_adopta_la_copia_que_mejora():
    v = _Practica(lambda w: max(0.012 - 0.0002 * w, 0.0), 1.0, 3).vivir(600000)
    assert v.que("adopta") >= 1 and v.w[0] > 40
    cambios = np.count_nonzero(np.diff(v.guardado))
    assert cambios == v.que("adopta")                          # lo guardado solo cambia al adoptar


def test_no_adopta_la_copia_que_empeora_y_practica_cada_vez_menos():
    v = _Practica(lambda w: 0.008 + 0.0005 * abs(w), 1.0, 1).vivir(800000)
    p = np.array(v.practico, float)
    assert v.que("adopta") == 0 and v.que("practica") >= 3 and set(v.guardado) == {0.0}
    assert p[400000:].mean() < 0.5 * p[:200000].mean() and p.mean() < 0.25


def test_la_practica_directa_pone_al_dia_lo_guardado_y_descarta_lo_que_se_arruina():
    v = _Practica(lambda w: max(0.012 - 0.0002 * w, 0.0), 1.0, 3)
    v.r.practica.directa = True
    v.vivir(200000)
    assert v.que("adopta") >= 1 and v.que("compara") == 0 and v.guardado[-1] > 0 and len(v.r.R) == 1
    v = _Practica(lambda w: 0.008 + 0.002 * abs(w), 1.0, 1)      # practicar arruina
    v.r.practica.directa = True
    v.vivir(200000)
    assert v.que("descarta la copia") >= 1 and len(v.r.R) >= 1 and v.r.R[0].alcanza
    with pytest.raises(ValueError):
        _Vida(directa=True)


def _situaciones(r, s, x, pasos, azar):
    """Ramas viendo una mezcla de líneas, sin fallos, con la suficiencia cerrada: hasta que propone otra. Devuelve en cuántos pasos, o None."""
    for t in range(pasos):
        n = len(r.historia)
        r.t += 1
        if r._avisa() is not None:
            r._cambio(s, True)
            assert r.historia[n][1] == "ve otra"
            return t
        r.ver((azar.random(4) < x).astype(np.float32) + np.float32(1e-3))
    return None


def test_el_contraste_nota_en_pocos_pasos_y_no_se_deja_enganar():
    from bioelastic.mundo.ramas import Ramas
    azar, A, B, C = np.random.default_rng(0), np.array([.8, .5, .1, .1]), np.array([.1, .1, .5, .8]), np.array([.8, .5, .1, .15])
    w = np.zeros(3)
    r, s = Ramas([w], 4, reconoce="ver", contrasta=True), Suficiencia()
    s.premio = 0.15
    for k, x in enumerate((A, B, C)):
        r.actual, r.duena, r.lados = None, None, []
        r._desde(np.zeros(4))
        w[:] = k
        for _ in range(4000):
            r.ver((azar.random(4) < x).astype(np.float32) + np.float32(1e-3))
        r.guardar(True)
    a, b, c = r.R
    guardado = [q.pesos[0].copy() for q in r.R]
    r._abrir(a)
    r.actual, r.prueba = a, False
    primero = _situaciones(r, s, A, 6000, azar)                      # en lo suyo: aprende cuánto se le parece cada otra
    assert primero is None and a.marcas == {}
    t = _situaciones(r, s, B, 200, azar)
    assert t is not None and t < 25 and r.actual is b and r.prueba    # cambió de verdad: pocos pasos, y queda a prueba
    assert b in a.marcas and a.marcas[b][1] >= 10
    antes = a.marcas[b][0]
    r._desmentida(a)                                                  # se volvió a la que se había dejado: la marca sube
    assert a.marcas[b][0] > antes
    assert all(np.array_equal(p, q.pesos[0]) for p, q in zip(guardado, r.R))
    r._abrir(a)
    r.actual, r.prueba = a, False
    assert sum(_situaciones(r, s, A if k % 2 else C, 1500, azar) is not None for k in range(8)) <= 1      # casi iguales: mandan los fallos
    for mal in (dict(contrasta=True), dict(reconoce="ver", contrasta=True, desmiente=True)):
        with pytest.raises(ValueError):
            Ramas([w], 4, **mal)


def test_si_no_encuentra_nada_sigue_desde_lo_ultimo_que_aprendio():
    from bioelastic.mundo.ramas import Rama, Ramas
    for vuelve in (False, True):
        w = np.zeros(1)
        r, s = Ramas([w], 4, reconoce="ver", vuelve=vuelve), Suficiencia()
        s.premio = 0.15
        vieja, ultima = (Rama([np.array([p])], np.eye(4)[v], a, 0) for p, v, a in ((1.0, 0, True), (2.0, 1, False)))
        vieja.rango = ultima.rango = 0.9
        r.R, r.cerca, r.dejada, r.aguante = [vieja, ultima], np.eye(4)[0], ultima, [(1.0, vieja)]
        r._a_aprender()
        assert w[0] == (2.0 if vuelve else 1.0) and [q.pesos[0][0] for q in r.R] == [1.0, 2.0]
    r.dejada, r.aguante, r.cerca = vieja, [(1.0, ultima)], np.eye(4)[1]
    r._a_aprender()
    assert w[0] == 2.0                                                # una a medias que es de esto manda
    with pytest.raises(ValueError):
        Ramas([w], 4, vuelve=True)


def test_soltar_solo_en_la_copia_que_aprende():
    v = _Vida(reconoce="ver")
    assert v.r.suelta
    v.pide = 2.0
    v.vivir(20000)
    assert v.s.cerrada and not v.r.suelta                             # la que alcanza no se toca, tampoco si despierta
    v.pide = -2.0
    v.vivir(300)
    assert v.r.actual is None and v.r.suelta


def test_a_mano_ordena_por_frecuencia_y_por_lo_reciente_y_no_toca_nada():
    from bioelastic.mundo.ramas import Rama, Ramas
    r = Ramas([np.zeros(3)], 4, reconoce="ver", orden="mano")
    A, B, C = (Rama([np.zeros(3)], np.ones(4), True, 0) for _ in range(3))
    A.usos, B.usos, C.usos = [100, 200, 300], [320], [990]
    r.R, r.t = [A, B, C], 1000
    assert r._entre_iguales([A, B, C]) == [C, A, B]                    # la reciente, la frecuente, la rara
    r.t = 100000
    assert r._entre_iguales([B, C, A]) == [A, C, B] and r.a_mano(B) > 0   # con el tiempo pesa más la frecuencia
    r.abierta = r.t
    r._usar(B)
    r.t += 50
    r._usar(B)
    assert B.usos == [320, 100050] and r._entre_iguales([A, B, C])[0] is B and len(r.R) == 3      # una vez por tramo
    with pytest.raises(ValueError):
        Ramas([np.zeros(3)], 4, orden="mano")


def test_seguir_mejorando_se_refuta_como_esta_escrito():
    import json
    import subprocess
    raiz = pathlib.Path(__file__).resolve().parents[1]
    # en otro proceso: exp_mejora cambia los criterios y la salida de exp_ver
    guion = """
import sys, json; sys.path.insert(0, "experiments")
import exp_mejora as M
C, K = M.V.criterios()
assert C["condiciones"][2] == M.FORMA and set(C["condiciones"]) <= set(M.X.CONDICIONES) and M.V.SALIDA.name == "mejora"
g, n, d = {"estado": "gana"}, {"estado": "no daña"}, {"estado": "daña"}
o = {M.FORMA + " contra duerme": {"secuencia": {"carro_tras_los_nuevos": g, "energia_de_aprender_en_visitas": g, "visitas_bajo": n, "dominar_alto": n},
      "calle": dict.fromkeys(("dominar_el_cruce", "primeros_40_al_volver", "volver_a_dominar"), g), "quietud_carro": {"acierto": n},
      "pong": {"nivel": n, "tasa_final": n}}, M.FORMA + " contra suf_ram_ver": {"resumen": {"gana": ["x"], "daña": []}}}
a = M.refutaciones(o)
o[M.FORMA + " contra duerme"]["pong"]["nivel"] = d
o[M.FORMA + " contra suf_ram_ver"]["resumen"]["gana"] = []
print(json.dumps([a, M.refutaciones(o)]))
"""
    a, b = json.loads(subprocess.run([sys.executable, "-c", guion], cwd=raiz, capture_output=True, text=True, check=True).stdout)
    assert not any(a.values()) and b == {"pierde_lo_ganado": False, "no_arregla": True, "la_practica_sobra": True}


def test_practica_mientras_mejora_aunque_no_falle():
    """Un mundo donde nunca se falla y se puede cobrar más: alcanzar no es el máximo (Acrobot)."""
    for mejora in (False, True):
        v = _Practica(lambda w: 0.0, 1.0)
        v.r.practica.directa, v.r.practica.mejora = True, mejora
        pasos = 250000
        for _ in range(pasos):                       # cada acierto paga más cuanto más practicó, hasta un tope
            r, s = v.r, v.s
            v.k += 1
            antes = s.cerrada
            s.paso((0.1 + 0.001 * min(v.w[0], 200.0) if v.k % 100 == 0 else 0.0) - G0, G0)
            r.paso(s, antes, s.cerrada)
            r.ver(np.eye(4)[0])
            if r.practicando and v.k % 100 == 0:
                v.w += 1.0
        if mejora:
            assert v.que("adopta") >= 2 and v.que("no mejora") == 1 and v.s.cerrada and not v.r.practicando
            assert v.r.R[0].pesos[0][0] >= 200 and len(v.r.R) == 1       # llegó al tope, guardó eso y descansa
        else:
            assert v.que("practica") == 0 and v.r.R[0].pesos[0][0] == 0
    with pytest.raises(ValueError):
        _Vida(practica=True, mejora=True)


def test_sin_fallos_no_practica():
    v = _Practica(lambda w: 0.0, 1.0).vivir(100000)
    assert v.s.cerrada and v.que("practica") == 0


def test_la_evidencia_no_se_deja_enganar_por_mirar_muchas_veces():
    from bioelastic.mundo.practica import evidencia
    rng, falsas = np.random.default_rng(5), 0
    for _ in range(300):
        k, n = [int(rng.poisson(0.009 * 200)), 0], [200.0, 0.0]
        for _ in range(300):
            i = int(n[1] < n[0])
            n[i] += 10
            k[i] += int(rng.poisson(0.09))
            if evidencia(k[0], n[0], k[1], n[1]) >= np.log(20):
                falsas += 1
                break
    assert falsas <= 0.08 * 300
    assert evidencia(20, 1000, 4, 1000) > np.log(20) > evidencia(6, 1000, 4, 1000) and evidencia(4, 1000, 20, 1000) < 0
    assert evidencia(0, 0, 3, 10) == 0.0


def test_practicar_en_la_red(versiones):
    """La copia aprende y lo guardado no cambia; dos fallos la descartan; el examen es con la original."""
    import exp_desafios as X
    versiones["x"] = dict(suficiencia=True, ramas=dict(maximo=4, practica=True), periodo_critico=0, sueno=None)
    ag, m = D.agente(2, "x"), D.MundoDesafios([{"juego": "pong", "pasos": 9000}], 2)
    r = ag.red
    r.ram.minimo = 10 ** 9
    _jugar(ag, m, 1500)
    r.suf.premio, r.suf.costo, r.suf.M, r.suf.golpe = 0.15, 0.1, -r.suf.h, 0.0
    _jugar(ag, m, 3)
    g = [a.copy() for a in r.ram.R[0].pesos]
    assert r.sabe and r.ram.actual is r.ram.R[0]
    r.ram.actual.k = 1                                         # falló alguna vez: tiene algo que mejorar
    _jugar(ag, m, 300)
    assert r.ram.practicando and not r.sabe and r.suf.cerrada
    assert all(np.array_equal(a, b) for a, b in zip(g, r.ram.R[0].pesos)) and not np.array_equal(g[2], r.red.W[1])
    w = [x.copy() for x in _pesos(ag)]
    X.examinar(ag, {"juego": "pong"}, 3, 200)
    assert all(np.array_equal(a, b) for a, b in zip(w, _pesos(ag))) and r.ram.practicando
    r.suf.A = r.suf.h + 1
    _jugar(ag, m, 1)
    assert r.sabe and all(np.array_equal(a, b) for a, b in zip(g, r.ram.vivos)) and r.ram.R[0].vueltas == 1
    versiones["y"] = X.CONDICIONES["suf_ram"]
    assert D.agente(0, "y").red.ram.practica is None


def test_la_lectura_de_la_practica(tmp_path, monkeypatch, capsys):
    import exp_desafios as X
    C = X.criterios()
    C["eleccion"] = dict(C.get("eleccion", {}), reconoce="suf_ram_rec")
    for g in ("quieta_larga", "quieta_larga_carro"):
        C["desafios"][{"quieta_larga": "bajo", "quieta_larga_carro": "carro"}[g]].update(racha=1, tope=4000, quedarse=0)
        C["guiones"][g]["fases"] = [{**f, **({"pasos": 1600} if "pasos" in f else {})} for f in C["guiones"][g]["fases"]]
        C["guiones"][g]["serie"] = 200
    monkeypatch.setattr(X, "SALIDA", tmp_path)
    monkeypatch.setattr(X, "criterios", lambda: C)
    conds = X.resolver("default,RECONOCE,PRACTICA")
    assert conds == ["default", "suf_ram_rec", "suf_ram_rec_pra"]
    for g, s in C["enmienda_5"]["semillas"].items():
        X.correr(g, conds, range(s["primera"][0], s["primera"][0] + 2), C)
    r = X.leer_practica()
    assert set(r) == {"quieta_larga", "quieta_larga_carro"}
    assert all(q["n"] == 2 and set(q["contra default"]) == {"mejora", "ic", "no_inferior", "gana"} and "cumple" in q for q in r.values())


# ---------------------------------------------------------------- ramas solo en la acción, sobre el default que duerme
ACC = dict(maximo=4, donde="accion")


def _dormir(r, repasos):
    """La alarma ya sonó y hay un rato seguro: duerme esos repasos."""
    r.pendientes = repasos


def _con_dos_ramas(versiones, **kw):
    """Aprende Pong 3 000 pasos, lo guarda y abre una rama nueva. Devuelve la red en reposo con la segunda abierta."""
    versiones["acc"] = dict(suficiencia=True, ramas=dict(ACC, **kw), periodo_critico=0)
    ag, m = D.agente(2, "acc"), D.MundoDesafios([{"juego": "pong", "pasos": 20000}], 2)
    r = ag.red
    r.ram.minimo = 10 ** 9
    _jugar(ag, m, 3000)
    r.ram.R.clear()
    r.ram.actual = None
    r.ram.guardar(True)
    r.ram.actual = None
    r.W_a.w[:] += 0.01
    r.ram.guardar(True)
    r.suf.premio, r.suf.costo, r.suf.cerrada, r.suf.A, r.suf.h = 0.15, 0.1, True, 0.0, 1e9
    return ag, m


def test_ramas_en_la_accion_mientras_aprende_es_el_default_que_duerme(versiones, default_040):
    """Sobre la 0.4.0. Sin cobrar las medias de lo que se ve, la vida es la del default bit a bit, sueño incluido."""
    versiones["abierta"] = dict(suficiencia=dict(tasa=1e-9), ramas=ACC)
    A = []
    for v in ("default", "abierta"):
        ag = D.agente(5, v)
        m = D.MundoDesafios([{"juego": "carro", "pasos": 5000}, {"juego": "pong", "pasos": 3000}], 5)
        o, antes = m.observar(), 0.0
        if ag.red.ram is not None:
            ag.red.ram.minimo = 10 ** 9                       # que el cambio de juego no la haga recordar
        for _ in range(7999):
            if m.t == 6000:
                _dormir(ag.red, 200)
            a = ag.paso(o)
            c = ag.red.cuenta.get("syn_ramas", 0.0)
            o = m.paso(a, ag.spikes, ag.sinapsis - (c - antes))
            antes = c
        assert ag.red.cuenta["repasos"] >= 200
        A.append(_pesos(ag))
    assert all(np.array_equal(x, y) for x, y in zip(*A))
    assert ag.red.ram.n == ag.red.W_a.w.size + ag.red.w_c.w.size and ag.red.ram_accion


def test_dormir_en_reposo_no_toca_ninguna_rama_ni_juzga_a_la_abierta(versiones):
    ag, m = _con_dos_ramas(versiones)
    r = ag.red
    g = [[a.copy() for a in q.pesos] for q in r.ram.R]
    vivos, corteza = [w.copy() for w in r.ram.vivos], r.red.W[1].copy()
    abierta, hist, t = r.ram.actual, len(r.ram.historia), r.suf.t
    _dormir(r, 500)
    vistos = []
    _jugar(ag, m, 50, lambda: vistos.append((r.suf.t, r.suf.A, r.sabe)))
    assert r.cuenta["pasos_dormido"] == 50 and not np.array_equal(corteza, r.red.W[1])       # durmió y la corteza cambió
    assert all(np.array_equal(a, b) for a, b in zip(vivos, r.ram.vivos))
    assert all(np.array_equal(a, b) for p, q in zip(g, r.ram.R) for a, b in zip(p, q.pesos))
    assert r.ram.actual is abierta and len(r.ram.historia) == hist
    assert len({v[0] for v in vistos[1:]}) == 1 and vistos[-1][0] <= t + 1 and all(v[2] for v in vistos)   # nada contó
    _jugar(ag, m, 20)
    assert r.suf.t > t + 1 and r.sabe                                                         # despierta, vuelve a contar


def test_en_reposo_la_corteza_queda_quieta_y_termina_el_sueno_pendiente(versiones):
    ag, m = _con_dos_ramas(versiones, practica=True)
    r = ag.red
    corteza, sondas = r.red.W[1].copy(), r.cuenta["sondas"]
    r._alarma = False
    _jugar(ag, m, 300)
    assert np.array_equal(corteza, r.red.W[1]) and r.cuenta["sondas"] == sondas
    r.ram.practica.fase = "practica"                         # practica la acción, y la corteza que leen todas no se mueve
    r.ram.practica.de, r.ram.practica.quedan = r.ram.actual, 1e9
    actor = r.W_a.w.copy()
    _jugar(ag, m, 300)
    assert not np.array_equal(actor, r.W_a.w) and np.array_equal(corteza, r.red.W[1])
    r.ram.practica.cancelar(r.ram)
    r._alarma, r._repasos_alarma, r._rato_seguro = True, 0, lambda *a: True
    _jugar(ag, m, 5)
    assert r.cuenta["pasos_dormido"] > 0 and not np.array_equal(corteza, r.red.W[1])


def test_una_rama_vieja_se_lee_igual_despues_de_dormir(versiones):
    """El sueño cambia la corteza; lo que elige la rama guardada, sobre lo que se veía, casi no cambia."""
    import exp_desafios as X
    ag, m = _con_dos_ramas(versiones)
    r = ag.red
    V, percibir = [], r.percibir
    r.percibir = lambda x, ctx: (V.append(x.copy()), percibir(x, ctx))[1]
    _jugar(ag, m, 400)
    del r.percibir
    r.ram._abrir(r.ram.R[0])
    antes, corteza = X.politica(ag, V), r.red.W[1].copy()
    _dormir(r, 2000)
    _jugar(ag, m, 200)
    assert r.cuenta["repasos"] >= 2000 and not np.array_equal(corteza, r.red.W[1])
    r.ram._abrir(r.ram.R[0])
    tv = 0.5 * np.abs(X.politica(ag, V) - antes).sum(1).mean()
    ajena = copy.deepcopy(ag)                                # la escala: la misma rama sobre una corteza que no es la suya
    otra = D.agente(77, "acc").red.red
    ajena.red.red.W, ajena.red.red.b = otra.W, otra.b
    assert tv < 0.1 and tv < 0.5 * 0.5 * np.abs(X.politica(ajena, V) - antes).sum(1).mean()


def test_las_condiciones_medidas_no_duermen_y_las_nuevas_si():
    import exp_desafios as X
    d = {k: v.get("sueno", X.SUENO_DEFECTO) for k, v in X.CONDICIONES.items()}
    nuevas = {k for k in d if k.startswith(("duerme", "gotea", "suf_acc")) or k.endswith("_got")}
    assert X.CONDICIONES["duerme"] == {} and all((d[k] is None) == ("_sin" in k) for k in nuevas)
    assert all(d[k] is None or d[k].get("reposo") for k in set(d) - nuevas if not k.startswith(("v030", "v04", "v05", "v06", "hr", "entera")))      # las escritas enteras dicen cada una lo suyo


def test_la_lectura_de_la_convivencia(tmp_path, monkeypatch, capsys):
    """El banco en chico, con las condiciones de la enmienda 6, y la rama leída sola sin tocar a la red."""
    import exp_desafios as X
    C = X.criterios()
    C["eleccion"] = {"pieza": "suf", "ramas": "suf_ram", "reconoce": "suf_ram_rec"}
    for d in C["desafios"].values():
        d.update(racha=1, tope=600, quedarse=100)
    for g in ("secuencia", "quietud", "quietud_carro"):
        G = C["guiones"][g]
        G["fases"] = [x if isinstance(x, str) else {**x, **({"pasos": 400} if "pasos" in x else {})} for x in G["fases"]]
        G.update({k: v for k, v in (("examen", 150), ("serie", 100)) if k in G})
        if "visitas" in G:
            G["visitas"] = dict(G["visitas"], rondas=1, pasos=200)
    monkeypatch.setattr(X, "SALIDA", tmp_path)
    monkeypatch.setattr(X, "criterios", lambda: C)
    conds = X.resolver("duerme,ACC,ACC_REC,RAMAS,RECONOCE,ACC_SIN")
    assert conds == ["duerme", "suf_acc", "suf_acc_rec", "suf_ram", "suf_ram_rec", "suf_acc_sin"]
    for g, s in C["enmienda_6"]["semillas"].items():
        X.correr(g, conds, range(s["primera"][0], s["primera"][0] + 2), C)
    assert VERSIONES["default"] == {}                         # el banco no cambia el default del paquete
    r = X.leer_convivencia()
    assert {"suf_acc contra duerme", "suf_acc contra suf_ram", "suf_acc_rec contra suf_acc", "olvido", "lectura suf_acc"} <= set(r)
    assert "lectura" in X.cargar("secuencia", "suf_acc")[C["enmienda_6"]["semillas"]["secuencia"]["primera"][0]]


def test_una_rama_sola_se_examina_sin_tocar_a_la_red(versiones):
    import exp_desafios as X
    ag, _ = _con_dos_ramas(versiones)
    w = [x.copy() for x in _pesos(ag)]
    a = [X.sola(ag, r, {"juego": "pong"}, 3, 400) for r in ag.red.ram.R for _ in range(2)]
    assert a[0] == a[1] and a[2] == a[3] and all(np.array_equal(x, y) for x, y in zip(w, _pesos(ag))) and len(ag.red.ram.R) == 2


def test_los_pasos_hasta_dominar_no_dependen_de_lo_que_se_queda():
    """En la quietud el guion pisa con 0 los pasos que se queda: restar los del desafío daba de menos."""
    import exp_desafios as X
    C = {"desafios": {"x": {"racha": 10, "tope": 500, "quedarse": 100}}}
    f = {"nombre": "x", "domina": True, "pasos": 70}
    assert X.hasta_dominar({**f, "quedarse": 0}, C) == 70 and X.hasta_dominar({**f, "t_racha": {"10": 70}}, C) == 70
    assert X.hasta_dominar({**f, "pasos": 170}, C) == 70 and X.hasta_dominar({**f, "pasos": 170, "quedarse": 100}, C) == 70
    assert X.hasta_dominar({**f, "domina": False}, C) == 500


def test_el_espejo_se_ve_igual_y_pide_lo_contrario():
    a, b = (D.MundoDesafios([{"juego": "atrapar", "pasos": 900, "espejo": e}], 3) for e in (False, True))
    x, y = a.observar(), b.observar()
    while not a.fin:
        c = a.control()
        assert np.array_equal(x.lineas, y.lineas) and b.control() == 2 - c
        x, y = a.paso(c), b.paso(2 - c)
    assert all(r for _, r in b.fases[0]["intentos"])


def test_cerca_del_techo_manda_el_error():
    """0.978 contra 0.991 es 2.4 veces el error: daña con la regla nueva y no con la vieja. Lejos del techo las dos dicen lo mismo."""
    import exp_desafios as X
    r = np.random.default_rng(0).normal(0, 0.002, 20)
    assert [X.comparar(0.978 + r, np.full(20, 0.991), techo=t)["estado"] for t in (False, True)] == ["no daña", "daña"]
    assert [X.comparar(0.989 + r, np.full(20, 0.991), techo=t)["estado"] for t in (False, True)] == ["no daña", "no daña"]
    assert [X.comparar(0.5 + r, np.full(20, 0.6), techo=t)["estado"] for t in (False, True)] == ["daña", "daña"]


# ---------------------------------------------------------------- mantenimiento al entrar en reposo
def _ramas(pesos, alcanza, casos, saltos=0):
    from bioelastic.mundo.ramas import Rama
    r = Rama([np.array([p], float) for p in pesos], np.zeros(3), alcanza, 0)
    r.casos, r.saltos = [np.array([c], np.uint8) for c in casos], saltos
    return r


def test_junta_lo_que_decide_igual_y_no_lo_que_sirve_en_otra_situacion():
    from bioelastic.mundo.ramas import Ramas
    # cada rama es un umbral: decide 1 en los casos por encima. En los casos 10 y 3 las de umbral 5 y 2 coinciden a medias; las de 5 y 7, del todo
    decide = lambda r, C: np.array([[1.0, 0.0] if c[0] > r.pesos[0][0] else [0.0, 1.0] for c in C])  # noqa: E731

    def armar(nueva, *otras):
        R = Ramas([np.zeros(1)], 3, maximo=8, mantiene=True, papelera=True)
        R.R, R.actual, R.decide = [*otras, nueva], nueva, decide
        R._juntar()
        return R
    nueva, igual, otra, media = _ramas([5], True, [10, 20]), _ramas([7], True, [10, 3]), _ramas([50], True, [40, 60]), _ramas([6], False, [30, 1])
    nueva.rango, igual.rango, media.rango = 0.9, 0.7, 0.8
    R = armar(nueva, igual, otra, media)
    assert [r.pesos[0][0] for r in R.R] == [50, 5] and R.actual is nueva and len(R.medidas) == 3
    assert [(q, r.pesos[0][0]) for _, q, r in R.papelera] == [("junta", 7), ("junta", 6)] and nueva.rango == 0.7 and len(nueva.casos) == 6
    a, b = _ramas([5], False, [10, 20]), _ramas([7], True, [10, 3])          # a medias contra una completa que decide igual: queda la completa
    R = armar(a, b)
    assert R.R == [b] and R.actual is b and R.papelera[0][2] is a


def test_borra_la_rama_a_medias_que_sobra_en_lo_suyo():
    from bioelastic.mundo.ramas import Ramas
    R = Ramas([np.zeros(1)], 3, mantiene=True, papelera=True)
    a, b, c, d = (_ramas([i], i == 3, []) for i in range(4))
    a.visto = b.visto = d.visto = np.array([1.0, 0.0, 0.0])
    c.visto = np.array([0.0, 1.0, 0.0])
    R.R, R.cerca = [a, b, c, d], np.array([1.0, 0.1, 0.0])
    R._elegida(a, [a, b, c, d])
    assert (a.saltos, b.saltos, c.saltos, d.saltos) == (0, 1, 0, 1) and len(R.R) == 4      # caer en la situación de otra no cuenta
    R._elegida(b, [a, b])
    assert (a.saltos, b.saltos) == (1, 0)
    R._elegida(b, [a, d])
    assert R.R == [b, c, d] and R.papelera[0][1] == "olvida"                               # la completa no se borra por no usarse


@pytest.mark.parametrize("donde", ["accion", "toda"])
def test_el_mantenimiento_en_la_red(versiones, donde):
    """Al volver a guardar lo mismo queda una sola, se cobra, y lo borrado se puede examinar."""
    import exp_desafios as X
    base = dict(suficiencia=True, periodo_critico=0, **({} if donde == "accion" else {"sueno": None}))
    versiones["m"] = dict(base, ramas=dict(maximo=4, donde=donde, mantiene=True, papelera=True))
    ag, m = D.agente(2, "m"), D.MundoDesafios([{"juego": "pong", "pasos": 20000}], 2)
    r = ag.red
    r.ram.minimo = 10 ** 9
    _jugar(ag, m, 3300)
    r.ram.R.clear()
    r.ram.actual = None
    casos = list(r.ram.casos)
    assert len(casos) == 32 and casos[0].shape == (r.n_entrada,)
    r.ram.guardar(True)
    r.ram.actual, spk = None, r.cuenta["spk_percibir"]
    r.ram.guardar(True)                                       # otra copia de lo mismo
    assert len(r.ram.R) == 1 and [q for _, q, _ in r.ram.papelera] == ["junta"] and r.cuenta["spk_percibir"] > spk
    r.ram.actual = None
    r.W_a.w[2] += 30.0                                        # y una que hace siempre lo mismo
    r.ram.guardar(True)
    assert len(r.ram.R) == 2 and r.ram.medidas[0][1] == 0.0 and r.ram.medidas[1][1] > 0.2
    assert copy.deepcopy(ag).red.ram.decide.__self__ is not r                    # la copia mira con su propia red
    a = X.sola(ag, r.ram.papelera[0][2], {"juego": "pong"}, 3, 600)
    assert a == X.sola(ag, r.ram.R[0], {"juego": "pong"}, 3, 600)
    p = r._decide_rama(r.ram.R[1], casos[:3])                 # la política que se compara es la que actúa
    x = casos[0] / 255.0
    r.ram._abrir(r.ram.R[1])
    r.percibir(x, None)
    z = r.W_a.w @ r.phi / r.g.temperatura
    assert np.allclose(p[0], np.exp(z - z.max()) / np.exp(z - z.max()).sum(), atol=1e-6)


def test_una_vida_con_mantenimiento_mide_lo_que_se_perdio(tmp_path, monkeypatch):
    import exp_desafios as X
    C = X.criterios()
    for d in C["desafios"].values():
        d.update(racha=1, tope=600, quedarse=100)
    G = C["guiones"]["secuencia"]
    G.update(examen=150, examen_borradas=100, visitas=dict(G["visitas"], rondas=1, pasos=200))
    v = X.vivir("secuencia", "suf_acc_man_tope", 5, C)
    assert set(v["mantenimiento"]) == {"borradas", "medidas"} and v["bytes_hipocampo"] > 0 and v["sueno"]["spk_giro"] > 0
    assert {"suf_acc_man", "suf_ram_man", "suf_ram_rec_man", "suf_acc_rec2_man_tope", "gotea", "gotea_c", "duerme_c", "suf_acc_got"} <= set(X.CONDICIONES)
    assert "suf_ram_man_tope" not in X.CONDICIONES


def test_lo_que_se_pierde_al_borrar_lleva_signo_y_mira_lo_que_sabia():
    import exp_desafios as X
    z = lambda *p: {"acierto": {str(i): q for i, q in enumerate(p)}}  # noqa: E731
    r = X.lo_que_se_pierde([[z([0.9, 0.7], [0.1, 0.0])], [z([0.8, 1.0]), z([1.0, 1.0])], []])
    assert r["vidas"] == 2 and r["casos"] == 3 and r["media"] == pytest.approx(0.05) and r["pierde_mas_de_0.1"] == pytest.approx(1 / 3)


def test_se_examina_aunque_todavia_mejore():
    """Con mejorando=True alcanza un bloque de fallos; sin él, una red que falla cada vez menos nunca se examina."""
    from bioelastic.mundo.suficiencia import Suficiencia

    def examenes(**k):
        s, n, largo = Suficiencia(evidencia=True, examina=True, llena=True, **k), 0, 20
        for bloque in range(6):
            for _ in range(10):
                for i in range(largo):
                    antes = s.examen
                    s.paso(-0.02 - 0.001 if i == largo - 1 else 0.0, 0.001, E=0.7)
                    n += int(s.examen and not antes)
            largo += 5
        return n
    assert examenes() == 0
    assert examenes(mejorando=True) > 0


def test_sin_actos_opuestos_no_quedan_piezas_del_mapa():
    import exp_desafios as X
    r = X.con_cuerpo({"marco": 6.0, "marco_ejes": (), "ramas": {"maximo": 8, "actos": True, "mapas": True, "termina": True}}, "w4")
    assert r == {"ramas": {"maximo": 8}}


@pytest.mark.parametrize("corta", [False, True])
def test_el_examen_no_sigue_en_la_rama_que_abre(corta):
    """Ve otro juego en pleno examen y abre la rama que lo sabe, que nunca aprobó uno. Con corta=True juega como siempre; sin él, sin azar hasta volver a aprender."""
    from bioelastic.mundo.ramas import Ramas
    from bioelastic.mundo.suficiencia import Suficiencia
    w, a, b = [np.ones((2, 2))], np.array([1.0, 0, 0, 0]), np.array([0, 0, 0, 1.0])
    ram, suf = Ramas(w, 4, practica=True, directa=True, reconoce="ver", contrasta=True), Suficiencia(examina=True, corta=corta)
    ram.propio = ram.cerca = a.copy()
    ram.guardar(True)
    ram.R[0].rango = 0.9
    ram.actual, suf.premio = None, 1.0                  # aprende otra cosa, y se examina
    ram.propio, suf.examen, suf.cerrada = b.copy(), True, False
    ram.cerca = ram.corta = a.copy()                    # y vuelve a ver lo de la guardada
    ram.abre = 1000
    ram._cambio(suf, False)
    assert ram.prueba and ram.actual is ram.R[0] and suf.cerrada and not suf.serena
    assert suf.examen is not corta


@pytest.mark.parametrize("curiosa", [False, True])
def test_lo_que_no_se_ve_como_nada_guardado_es_todo_desconocido(curiosa):
    """Empieza a aprender una copia porque no reconoce lo que ve: estrena. Si se ve como una guardada, no."""
    from bioelastic.mundo.ramas import Ramas
    from bioelastic.mundo.suficiencia import Suficiencia
    for ve, estrena in ((np.array([0, 0, 0, 1.0]), True), (np.array([1.0, 0, 0, 0]), False)):
        ram, suf = Ramas([np.ones((2, 2))], 4, practica=True, directa=True, reconoce="ver", contrasta=True, curiosa=curiosa), Suficiencia()
        ram.propio = ram.cerca = np.array([1.0, 0, 0, 0])
        ram.guardar(True)
        ram.R[0].rango, ram.cerca, suf.fallo = 0.9, ve, True
        ram._recordar(suf)
        assert ram.actual is None and ram.estreno is estrena


def test_la_curiosidad_vuelve_al_estrenar(versiones):
    """Lo que queda por conocer solo baja mientras vive en lo mismo. Con curiosa=True vuelve entero cuando empieza otra cosa."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    import exp_desafios as X
    from bioelastic.mundo.ramas import Ramas
    for curiosa in (False, True):
        versiones["r"] = dict(X.CONDICIONES["hr_todo"], ramas=dict(X.CONDICIONES["hr_todo"]["ramas"], curiosa=curiosa))
        ag, m = D.agente(5, "r"), D.MundoDesafios([{"juego": "pong", "pasos": 90000}], 5)

        def jugar(n):
            for _ in range(n):
                a = ag.paso(m.observar())
                m.paso(a, ag.spikes, ag.sinapsis)
        jugar(4300)
        r, real = ag.red, Ramas.paso
        antes = r.u_des.copy()
        assert antes.min() < 0.9

        def estrena(self, suf, a, s):
            n, _ = real(self, suf, a, s)
            self.estreno = True
            return n, True
        try:
            Ramas.paso = estrena
            jugar(1)
        finally:
            Ramas.paso = real
        assert bool(r.u_des.min() > 0.97) is curiosa


@pytest.mark.parametrize("insiste", [False, True])
def test_la_que_no_aprende_no_se_queda_en_una_copia_vacia(insiste):
    """Dos guardadas; falla con una y no reconoce a la otra. La que se examina la prueba igual con insiste=True; sin él, abre una copia. La que puede aprender, siempre copia."""
    from bioelastic.mundo.ramas import Ramas
    from bioelastic.mundo.suficiencia import Suficiencia
    for congelada in (False, True):
        ram, suf = Ramas([np.ones((2, 2))], 4, practica=True, directa=True, reconoce="ver", contrasta=True, insiste=insiste), Suficiencia()
        for v in (np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0, 0])):
            ram.actual, ram.propio, ram.cerca = None, v.copy(), v.copy()
            ram.guardar(True)
            ram.actual.rango = 0.99
        una, otra = ram.R
        ram.actual, ram.cerca, suf.fallo, ram.congelada = una, np.array([0, 0, 0.7, 0.7]), True, congelada
        ram._recordar(suf)
        if insiste and congelada:
            assert ram.prueba and ram.actual is otra and suf.cerrada
            ram.van = 3.0
            ram.aguante.append((ram.van, otra))
            ram._siguiente(suf)
            assert ram.actual is una                     # y si tampoco, la primera otra vez
        else:
            assert ram.actual is None and not ram.prueba
