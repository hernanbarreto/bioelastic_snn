"""Batería de estabilidad (experiments/exp_estabilidad.py): agregados, criterios, comparación y caché."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import exp_estabilidad as E  # noqa: E402


def _crudo(s, val, ventanas=(), segundos=60.0, **otras):
    return dict(version=E.VERSION, semilla=s, metricas=dict(val=val, **otras), ventanas=list(ventanas),
                segundos=segundos)


def _p(**kw):
    base = dict(id="x", area="a", que_mide="m", referencia="r", principal="val", fn=lambda s, t: None,
                tam=dict(rapido={}), serie="acierto")
    base.update(kw)
    return E.Prueba(**base)


def test_ventanas_y_deterioro():
    assert E.ventanas([1, 1, 0, 0, 1], 2) == [1.0, 0.0, 1.0]       # la última, de 1, es la mitad de 2: cuenta
    assert E.ventanas([1, 1, 0, 0, 1, 1, 1], 3) == [2 / 3, 2 / 3]   # la última, de 1, es menos de la mitad de 3
    assert E.deterioro([0.5, 0.9, 0.7]) == pytest.approx(0.2)
    assert E.deterioro([0.5, 0.9]) == 0.0
    assert E.deterioro([0.3]) is None
    assert E.deterioro([3.0, 2.0, 2.5], menor_es_mejor=True) == pytest.approx(0.5)


def test_agregar_media_desvio_minimo_y_deterioro():
    p = _p()
    crudos = [_crudo(0, 0.8, [0.5, 0.9, 0.8]), _crudo(1, 0.9, [0.6, 0.9]), _crudo(2, 0.7, [0.4, 0.6, 0.7])]
    f = E.agregar(p, crudos)
    d = f["metricas"]["val"]
    assert d["media"] == pytest.approx(0.8) and d["desvio"] == pytest.approx(0.1)
    assert d["min"] == 0.7 and d["max"] == 0.9 and d["por_semilla"]["2"] == 0.7
    assert f["ventanas"]["deterioro"] == {"0": pytest.approx(0.1), "1": 0.0, "2": 0.0}
    assert f["ventanas"]["deterioro_max"] == pytest.approx(0.1)
    assert f["costo"]["min_por_semilla"] == pytest.approx(1.0)


def test_veredicto_piso_desvio_y_deterioro():
    p = _p(menor_es_mejor=("err",))
    crudos = [_crudo(0, 0.8, [0.9, 0.7], err=2.0), _crudo(1, 0.6, [0.6, 0.6], err=5.0)]
    f = E.agregar(p, crudos)
    assert E.veredicto(f, None)["estable"] is None
    v = E.veredicto(f, dict(piso=dict(val=0.7, err=4.0), desvio_max=dict(val=0.05), deterioro_max=0.1))
    assert not v["estable"]
    texto = " ".join(v["fallas"])
    assert "val s1" in texto and "err s1" in texto and "desvío de val" in texto and "deterioro s0" in texto
    assert E.veredicto(f, dict(piso=dict(val=0.5), deterioro_max=0.25))["estable"]


def test_comparar_pareado_por_semilla_y_ruido():
    p = _p()
    a = dict(pruebas=[E.agregar(p, [_crudo(s, v) for s, v in enumerate((0.80, 0.82, 0.78))])])
    # cae 0.05 en cada semilla: más que el desvío entre semillas (0.02)
    b = dict(pruebas=[E.agregar(p, [_crudo(s, v - 0.05) for s, v in enumerate((0.80, 0.82, 0.78))])])
    fila = [f for f in E.comparar(a, b) if f["metrica"] == "val"][0]
    assert fila["empeoro"] and fila["caida"] == pytest.approx(0.05) and fila["ruido"] == pytest.approx(0.02)
    # cae 0.01: dentro del ruido
    c = dict(pruebas=[E.agregar(p, [_crudo(s, v - 0.01) for s, v in enumerate((0.80, 0.82, 0.78))])])
    assert not [f for f in E.comparar(a, c) if f["metrica"] == "val"][0]["empeoro"]
    # determinista (ruido 0): cualquier caída cuenta
    d0 = dict(pruebas=[E.agregar(p, [_crudo(s, 0.5) for s in range(3)])])
    d1 = dict(pruebas=[E.agregar(p, [_crudo(s, 0.499) for s in range(3)])])
    assert [f for f in E.comparar(d0, d1) if f["metrica"] == "val"][0]["empeoro"]


def test_comparar_una_semilla_que_colapsa_no_infla_su_ruido():
    """El caso de emit_credit en la matriz en bloques: main da 1.000 en las 5 semillas y sin el
    mecanismo la semilla 0 cae a 0.735. Con el ruido = el mayor de los dos desvíos (0.119, el de B,
    inflado por esa misma semilla) la caída media (0.053) no contaba; con el desvío de main (0) y con
    el piso por semilla, empeora."""
    p = _p(principal="peor")
    a = dict(pruebas=[E.agregar(p, [dict(_crudo(s, 0.0), metricas=dict(peor=1.0)) for s in range(5)])])
    b = dict(pruebas=[E.agregar(p, [dict(_crudo(s, 0.0), metricas=dict(peor=0.735 if s == 0 else 1.0))
                                    for s in range(5)])])
    f = [f for f in E.comparar(a, b) if f["metrica"] == "peor"][0]
    assert f["ruido"] == 0.0 and f["caida"] == pytest.approx(0.053) and f["empeoro"]
    # un ruido real en main: la caída (0.053) no lo pasa, pero la semilla cruza el piso
    a2 = dict(pruebas=[E.agregar(p, [dict(_crudo(s, 0.0), metricas=dict(peor=v))
                                     for s, v in enumerate((0.96, 1.0, 0.85, 1.0, 1.0))])])
    b2 = dict(pruebas=[E.agregar(p, [dict(_crudo(s, 0.0), metricas=dict(peor=v))
                                     for s, v in enumerate((0.70, 1.0, 0.85, 1.0, 1.0))])])
    sin_piso = [f for f in E.comparar(a2, b2) if f["metrica"] == "peor"][0]
    assert not sin_piso["empeoro"] and sin_piso["ruido"] == pytest.approx(0.0654, abs=1e-3)
    con_piso = [f for f in E.comparar(a2, b2, crit={"x": dict(piso=dict(peor=0.95))}) if f["metrica"] == "peor"][0]
    assert con_piso["empeoro"] and con_piso["cruza_piso"] == ["0"]      # s2 ya fallaba en main: no cuenta


def test_comparar_menor_es_mejor_y_costo():
    p = _p(principal="bits", menor_es_mejor=("bits",))
    a = dict(pruebas=[E.agregar(p, [dict(_crudo(s, 0.0), metricas=dict(bits=3.0 + 0.01 * s)) for s in range(3)])])
    b = dict(pruebas=[E.agregar(p, [dict(_crudo(s, 0.0, segundos=200.0), metricas=dict(bits=2.9 + 0.01 * s))
                                    for s in range(3)])])
    filas = {f["metrica"]: f for f in E.comparar(a, b)}
    assert filas["bits"]["mejoro"] and not filas["bits"]["empeoro"]
    assert filas["costo (min por semilla)"]["empeoro"]                 # más del doble


def test_uno_guarda_y_se_salta(tmp_path, monkeypatch):
    llamadas = []

    def fn(semilla, tam):
        llamadas.append(semilla)
        return dict(metricas=dict(val=0.5 + semilla / 10, nan=float("nan")), ventanas=[0.1, 0.2])
    p = _p(id="falsa", fn=fn, tam=dict(rapido=dict(n=3)))
    monkeypatch.setattr(E, "PRUEBAS", [p])
    monkeypatch.setattr(E, "RESULTS", tmp_path)
    raiz = Path(E.__file__).resolve().parents[1]
    args = type("A", (), dict(raiz=str(raiz), prueba="falsa", modo="rapido", semilla="1", etiqueta="abc"))
    assert E.uno(args) == 0
    d = E.cargar("abc", "rapido", "falsa", 1)
    assert d["metricas"] == dict(val=0.6, nan=None) and d["tam"] == dict(n=3) and d["particion"] == "validación"
    inf = E.informe("abc", "rapido")
    assert inf["pruebas"][0]["metricas"]["val"]["media"] == pytest.approx(0.6)
    assert inf["incompletas"] == ["falsa"]
    md = E.tabla_md(inf)
    assert "falsa (n=1)" in md and "0.600" in md
    # versión vieja del adaptador: no cuenta como hecha
    pth = E.ruta("abc", "rapido", "falsa", 1)
    pth.write_text(json.dumps(dict(json.loads(pth.read_text()), version=E.VERSION - 1)))
    assert E.cargar("abc", "rapido", "falsa", 1) is None


def test_registro_rapido_completo():
    rap = {p.id for p in E.elegidas("rapido")}
    com = {p.id for p in E.elegidas("completo")}
    assert rap <= com | {"suma_mnist_3000"}
    areas = {p.area for p in E.elegidas("rapido")}
    assert areas == {"percepción", "memoria y olvido", "anclas y símbolos", "sumas con imágenes",
                     "razonamiento (Thinker)", "composición", "lenguaje"}
    for p in E.PRUEBAS:
        assert p.referencia and p.que_mide and p.principal
    with pytest.raises(SystemExit):
        E.elegidas("rapido", "no_existe")
    inv = json.loads((Path(E.__file__).parent / "estabilidad_inventario.json").read_text())
    assert all({"script", "que_mide", "referencia", "costo_min", "particion", "en_estabilidad"} <= set(x)
               for x in inv["pruebas"])
