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


def test_apagadas_son_el_default():
    import numpy as np
    from bioelastic.mundo import desafios as D
    from bioelastic.mundo import pong as PG

    def vida(**kw):
        PG.VERSIONES["_prueba"] = kw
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
