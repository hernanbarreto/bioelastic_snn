"""La prueba de transferencia (experiments/exp_transferencia.py) en chico: comparte el pasado, no toca a la red que copia y se lee."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


@pytest.fixture
def chico(tmp_path, monkeypatch):
    import exp_transferencia as T
    C = T.criterios()
    for d in C["desafios"].values():
        d.update(racha=2, tope=700, quedarse=min(d["quedarse"], 100))
    C["examen"] = 90
    monkeypatch.setattr(T, "criterios", lambda: C)
    monkeypatch.setattr(T, "SALIDA", tmp_path)
    return T, C


def test_corre_repite_y_se_lee(chico, capsys):
    T, C = chico
    a, b = T.una("suf_acc", "comun", 3, C), T.una("suf_acc", "comun", 3, C)
    a.pop("segundos"), b.pop("segundos")
    assert a == b and list(a["llegadas"]) == [f"{p}->{x}" for p, x in C["llegadas"]["comun"]]
    assert all({"sabe_al_llegar", "primeros", "pasos", "sinapsis", "dice_que_no", "llega_en_reposo"} <= set(r) for r in a["llegadas"].values())
    s = C["semillas"]["medicion"]["primera"][0]
    for ojo in C["llegadas"]:
        T.correr(ojo, "duerme,suf_ram,suf_acc", s, s + 2)
    r = T.leer()
    assert {f"{o} {c}" for o in C["llegadas"] for c in C["condiciones"]} <= set(r) and "comun: ventaja de suf_acc menos la de suf_ram" in r
    assert set(r["propio duerme"]) == {"n", "pong->atrapar contra nueva->atrapar", "pong->atrapar contra carro->atrapar", "carro->atrapar contra nueva->atrapar"}


PIEZAS = [dict(lee_anticipo=6.0), dict(lee_anticipo=dict(k=6.0, azar=True)), dict(soltar=0.01),
          dict(lee_anticipo=dict(k=6.0, verdad=True)), dict(marco=6.0, soltar=0.01), dict(marco=6.0, marco_azar=True),
          dict(soltar=0.01, soltar_por="critico", marco=6.0),
          dict(marco=6.0, marco_por="ajeno", soltar=0.01, soltar_por="siempre"),
          dict(marco=6.0, marco_ejes=((0, 2),), soltar=0.01, soltar_por="siempre"),
          dict(marco=6.0, marco_ejes=((0, 2),), marco_azar=True),
          dict(lee_anticipo=6.0, soltar=0.05, tau_soltar=200.0, sin=("rasgos_actor", "rasgos_critico"))]


@pytest.mark.parametrize("kw", PIEZAS)
def test_las_piezas_son_iguales_en_el_nucleo(kw):
    """Leer lo que anticipa y soltar el hábito, en Python y en Rust, con los mundos de otra apariencia."""
    import os
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import exp_transferencia as T
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C = T.criterios()
    C["examen"] = 60
    for d in C["desafios"].values():
        d.update(racha=2, tope=900, quedarse=50)
    C["desafios"]["atrapar"].update(lado=True, desde=20, simbolos=[2, 0, 3, 1])
    C["desafios"]["carro"].update(mudo=True)
    C["desafios"]["espejo"].update(sin_cuerpo=True)
    C["desafios"]["bajo"].update(con_cuerpo=True)
    T.X.CONDICIONES["_prueba"] = kw
    a, b = T.una("_prueba", "comun", 5, C), T.una_nucleo("_prueba", "comun", 5, C)
    for r in (a, b):
        r.pop("segundos"), r.pop("motor", None)
    assert a == b


def test_apagadas_son_la_0_4_0():
    import numpy as np
    from bioelastic.mundo import desafios as D
    from bioelastic.mundo import pong as PG
    from bioelastic.mundo.cerebro import DEFECTO_040

    def vida(**kw):
        PG.VERSIONES["_prueba"] = {**DEFECTO_040, **kw}
        ag = D.agente(4, "_prueba")
        m = D.MundoDesafios([dict(juego="atrapar", pasos=600)], 4)
        o = m.observar()
        while not m.fin:
            o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
        return ag, o.E

    (a, x), (b, y), (c, z) = vida(), vida(lee_anticipo=0.0, soltar=0.0), vida(lee_anticipo=6.0, soltar=0.01)
    assert x == y and np.array_equal(a.red.W_a.w, b.red.W_a.w) and all(np.array_equal(p, q) for p, q in zip(a.red.red.W[1:], b.red.red.W[1:]))
    assert z != x and c.red.phi.size == a.red.phi.size + 4 and abs(c.red.phi[-4:].sum()) < 1e-9
    with pytest.raises(ValueError):
        vida(lee_anticipo=1.0, ramas=4, suficiencia=True, sueno=None)


def test_suelta_solo_si_falla_y_anticipa_bien():
    """Con pi = 1 castigar no cambia nada; soltar achica la preferencia, y solo si pierde más de lo que gana y anticipa bien."""
    import numpy as np
    from bioelastic.mundo.cerebro import CerebroTasas
    from bioelastic.mundo.genoma import Genoma

    def logit(rho, error=0.1, gana=0.0, pierde=0.01):
        r = CerebroTasas(6, 3, Genoma.defecto().valores(), np.random.default_rng(0), semilla=0, soltar=rho, sueno=None)
        x = np.eye(6)[0]
        r.W_a.w[1, 0] = 20.0
        r.percibir(x, None)
        assert r.actuar(np.zeros(3), 0.5) == 1
        r.error, r.gana, r.pierde = error, gana, pierde
        r.aprender(-1.0, 1.0)
        return float(r.W_a.w[1, 0])

    assert logit(0.0) == 20.0 and logit(0.1) < 19.5
    assert logit(0.1, error=0.75) == 20.0 and logit(0.1, gana=0.02) == 20.0


def test_otra_apariencia_y_el_lado():
    import numpy as np
    from bioelastic.mundo import desafios as D
    a = D.MundoDesafios([dict(juego="atrapar", pasos=300)], 8)
    b = D.MundoDesafios([dict(juego="atrapar", pasos=300, desde=30, lado=True)], 8)
    x, y = a.observar(), b.observar()
    rng = np.random.default_rng(0)
    vistos = set()
    for _ in range(299):
        assert np.array_equal(x.lineas[:14], y.lineas[30:44]) and not y.lineas[:30].any()
        r = int(np.argmax(x.lineas[:9])) - 4
        if x.simbolo >= 0:
            assert y.simbolo == (-1 if r == 0 else 0 if r < -1 else 1 if r < 0 else 2 if r == 1 else 3)
            vistos.add(y.simbolo)
        c = int(rng.integers(3))
        x, y = a.paso(c), b.paso(c)
    assert vistos == {-1, 0, 1, 2, 3}
    with pytest.raises(ValueError):
        D.MundoDesafios([dict(juego="pong", pasos=3, desde=D.N_OJO["comun"] - 5)], 1)


def test_el_marco_ordena_las_lineas_con_los_actos():
    """Actos al azar en Pong, sin símbolo: la coordenada de los sitios queda ordenada, en las líneas que sean."""
    import numpy as np
    from bioelastic.mundo.cerebro import CerebroTasas
    from bioelastic.mundo import desafios as D
    from bioelastic.mundo.genoma import Genoma
    for desde in (0, 44):
        r = CerebroTasas(D.N_OJO["comun"] + 3 + 2, 3, Genoma.defecto().valores(), np.random.default_rng(0), semilla=0, marco=6.0, sueno=None,
                         sentidos=np.arange(D.N_OJO["comun"] + 3))
        m, rng = D.MundoDesafios([dict(juego="pong", nivel=0, pasos=6000, mudo=True, desde=desde)], 5), np.random.default_rng(1)
        o = m.observar()
        assert o.simbolo == -1
        a = 1
        while not m.fin:
            r.percibir(np.concatenate([o.lineas, np.eye(3)[a], [0.0, 1.0]]), None)
            if m.t % 4 == 0:
                a = int(rng.integers(3))
            r._a_prev = a
            o = m.paso(a)
        w = r.w_marco[desde:desde + 8]
        assert abs(np.corrcoef(w, np.arange(8))[0, 1]) > 0.8 and not np.delete(r.w_marco, np.arange(desde, desde + 16)).any()


def test_buscar_es_un_mundo_que_se_puede_ganar_y_que_pide_los_dos_ejes():
    import numpy as np

    from bioelastic.mundo import buscar as B

    def acierto(ejes, elige, espejo=False):
        m, r = B.MundoBuscar(3, ejes, espejo=espejo), np.random.default_rng(0)
        while len(m.intentos) < 200:
            m.paso(elige(m, r))
        return np.mean([v for _, v in m.intentos])

    control = lambda m, r: m.control()  # noqa: E731
    assert acierto((0, 1), control) > 0.85 and acierto((0, 1), control, espejo=True) > 0.85
    assert acierto((0, 1), lambda m, r: m.control() if m.control() < 3 else 0) < 0.45        # mover un solo eje no alcanza
    assert acierto((0, 1), lambda m, r: int(r.integers(5))) < 0.12
    o = B.MundoBuscar(3, (0, 1), desde=44).observar()
    assert o.lineas.sum() == 4 and np.flatnonzero(o.lineas).min() >= 44


def test_el_marco_con_dos_ejes_separa_el_blanco_del_cuerpo():
    """Con actos al azar y sin premio: en cada eje manda el blanco, y su coordenada queda ordenada por lo que cada acto lo corre."""
    import numpy as np

    from bioelastic.mundo import buscar as B
    from bioelastic.mundo.marco import MarcoPropio
    m, r = B.MundoBuscar(5, (0, 1)), np.random.default_rng(5)
    ejes, bien = MarcoPropio(B.N_OJO, B.N_ACTOS, ((1, 2), (3, 4))), []
    o = m.observar()
    for t in range(6000):
        a = int(r.integers(5))
        o = m.paso(a)
        ejes.ver(o.lineas, a)
        if t >= 5000:
            bien.append([e * B.LINEAS_EJE <= (-1 if q is None else q) < e * B.LINEAS_EJE + 2 * B.L - 1 for e, q in enumerate(ejes.manda)])
    assert np.mean(bien) > 0.8, np.mean(bien, 0)
    for e in range(2):
        w = ejes.W[e, e * B.LINEAS_EJE:e * B.LINEAS_EJE + 2 * B.L - 1]
        # avanzar acerca el blanco: su lugar respecto del cuerpo baja, y la coordenada con él
        assert np.corrcoef(w, -np.arange(len(w)))[0, 1] > 0.9, w.round(2)


def test_las_coordenadas_sorteadas_no_se_mueven():
    import numpy as np

    from bioelastic.mundo.marco import MarcoPropio
    W = np.arange(6.0)
    m = MarcoPropio(6, 3, ((0, 2),), sorteadas=W)
    for t in range(50):
        x = np.zeros(6)
        x[t % 6] = 1.0
        m.ver(x, 2)
    assert (m.W[0] == W).all() and m.S.max() > 0


@pytest.mark.parametrize("cond", ["entera", "entera_comun"])
def test_la_red_entera_es_igual_en_el_nucleo_con_ramas_en_uso(cond):
    """Recuerdos, soltar y marco juntos (README 6.41): la vida pasa por guardar, probar y aprender en una copia."""
    import json
    import os
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import diag_transferencia as G
    import exp_desafios as X
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C = X.criterios()
    C["desafios"].update({k: dict(v, quedarse=1000) for k, v in G.MUNDOS.items()})
    C["desafios"]["carro"]["tope"] = 2500
    C["guiones"]["corto"] = {"fases": ["atrapar", "atrapar espejo", "carro"], "examen": 100}
    a, b = X.vivir("corto", cond, 3, C), X.vivir_nucleo("corto", cond, 3, C)
    for r in (a, b):
        for k in ("segundos", "motor", "codigo"):
            r.pop(k, None)
    assert a["ramas_guardadas"]["veces_que_aprende"] >= 1
    assert json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def test_las_coordenadas_de_una_rama_no_cambian_en_reposo():
    import numpy as np

    from bioelastic.mundo.marco import MarcoPropio
    m, r = MarcoPropio(8, 3, ((0, 2),)), np.random.default_rng(0)

    def vivir(n, quieta):
        i = 4
        for _ in range(n):
            a = int(r.integers(3))
            i = min(7, max(0, i + a - 1))
            m.ver(np.eye(8)[i], a, True, quieta)
    vivir(300, False)
    antes, S = [w.copy() for w in m.de_cada_situacion()], m.S.copy()
    vivir(300, True)
    assert all((a == b).all() for a, b in zip(antes, m.de_cada_situacion())) and (S != m.S).any()


def test_el_marco_pide_lo_que_necesita_para_convivir_con_las_ramas():
    from bioelastic.mundo import desafios as D
    from bioelastic.mundo import pong as PG
    r = dict(maximo=8, reconoce="ver")
    for kw in (dict(marco=6.0, ramas=r), dict(marco=6.0, marco_ejes=((0, 2),), ramas=dict(r, mantiene=True)), dict(marco=6.0, marco_ejes=((0, 2),), marco_rama=True)):
        PG.VERSIONES["_prueba"] = dict(kw, suficiencia=True, sueno=None)
        with pytest.raises(ValueError, match="marco"):
            D.agente(4, "_prueba")


def test_esquivar_se_ve_igual_pide_lo_contrario_y_es_igual_en_el_nucleo():
    import os

    import numpy as np

    from bioelastic.mundo import desafios as D

    def vida(quien, esquiva):
        m, X = D.MundoDesafios([dict(juego="atrapar", esquiva=esquiva, mudo=True, pasos=1800)], 3), []
        o, r = m.observar(), np.random.default_rng(0)
        while not m.fin:
            X.append(o.lineas.copy())
            o = m.paso(m.j.control() if quien == "control" else int(r.integers(3)) if quien == "azar" else D.AT.AgenteSeguidor().paso(m.j.o), 900, 1000)
        return np.mean([v for _, v in m.fases[0]["intentos"]]), np.array(X)
    assert vida("control", True)[0] == 1.0 and vida("seguidor", True)[0] == 0.0 and vida("azar", True)[0] < 0.6
    assert (vida("azar", True)[1] == vida("azar", False)[1]).all()
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import json

    import exp_desafios as X
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C = X.criterios()
    C["desafios"].update({n: dict(juego="atrapar", mudo=True, racha=10, tope=1500, quedarse=200, desde=i, esquiva=e) for n, i, e in (("e", 0, True), ("a", 20, False))})
    C["guiones"]["corto"] = {"fases": ["e", "a"], "examen": 100}
    a, b = X.vivir("corto", "entera", 3, C), X.vivir_nucleo("corto", "entera", 3, C)
    for r in (a, b):
        for k in ("segundos", "motor", "codigo"):
            r.pop(k, None)
    assert json.loads(json.dumps(a)) == json.loads(json.dumps(b))
