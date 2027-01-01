"""El default 0.8.0 (registro 6.48): saber que sabe, los mapas de cada rama y qué hace ante lo que no conoce. El 0.7.0 se reproduce con DEFECTO_070."""
import json
import os
import pathlib
import sys

import pytest

from bioelastic.mundo import desafios as D
from bioelastic.mundo import nucleo
from bioelastic.mundo.agente import Agente
from bioelastic.mundo.cerebro import (DE_LO_NUEVO, DEFECTO_060, DEFECTO_070, DEL_MAPA, EXAMEN, HORIZONTE_Y_REPASO, MAPA_Y_ACTOS, MARCO, RECUERDOS,
                                      con_cuerpo, resolver)

RAIZ = pathlib.Path(__file__).resolve().parents[1]
ORO = RAIZ / "tests" / "golden" / "version08.json"
sys.path.insert(0, str(RAIZ / "experiments"))
CUERPOS = (("juegos", ((0, 2),)), ("carro", ((0, 1),)), ("w4", ()))
VERSIONES = {"0.8.0": {}, "0.7.0": dict(DEFECTO_070)}


@pytest.mark.parametrize("mundo, opuestos", CUERPOS)
def test_es_la_red_medida_y_la_0_7_0_sigue_estando(mundo, opuestos):
    """La misma configuración que se midió, en cada cuerpo; y con DEFECTO_070, la de la 0.7.0."""
    import exp_desafios as X
    c = lambda k: nucleo.config_cerebro(con_cuerpo(k, opuestos))  # noqa: E731
    for k, escrita in (({}, "v08"), (dict(DEFECTO_070), "hr_todo"), (dict(DEFECTO_060), "hr")):
        assert c(k) == nucleo.config_cerebro(X.con_cuerpo(X.CONDICIONES[escrita], mundo)), (escrita, mundo)


def test_cada_pieza_se_apaga_sola():
    e = {"marco_ejes": ((0, 2),)}
    on, antes = resolver(e), resolver({**e, **DEFECTO_070})
    base = {**RECUERDOS, "separa": True, "turnos": "nuevo", "nunca_visto": True, "actos": True}
    assert on["ramas"] == {**base, **DEL_MAPA, **DE_LO_NUEVO} and antes["ramas"] == base
    assert on["suficiencia"] == {"evidencia": True, **EXAMEN} and antes["suficiencia"] == {"evidencia": True} and on["reparte_sabe"] and not antes["reparte_sabe"]
    assert (on["marco_onda"], on["averigua"], on["marco"], on["horizonte"]) == (8, 12.0, MARCO, HORIZONTE_Y_REPASO["horizonte"])
    de = lambda r, *q: {k for k in q if r["ramas"].get(k)}  # noqa: E731
    assert not de(resolver({**e, "actos": False}), "actos", *DEL_MAPA) and de(resolver({**e, "actos": False}), *DE_LO_NUEVO) == set(DE_LO_NUEVO)
    assert not de(resolver({**e, "nunca_visto": False}), "nunca_visto", *DE_LO_NUEVO) and de(resolver({**e, "nunca_visto": False}), *DEL_MAPA) == set(DEL_MAPA)
    for pide in (dict(ramas=0), dict(suficiencia=True), dict(ramas=dict(RECUERDOS), suficiencia=True, sueno=None), dict(plasticidad="reservorio")):
        r = resolver({**e, **pide})
        assert (r["marco_onda"], r["averigua"], r["reparte_sabe"]) == (0, 0.0, False) and not {*MAPA_Y_ACTOS, *DEL_MAPA, *DE_LO_NUEVO} & set(r["ramas"] or {})


def test_con_dos_ejes_el_peso_se_reparte_y_sin_ejes_no_hay_mapa():
    dos = ((0, 1), (2, 3))
    assert resolver({"marco_ejes": dos})["marco"] == MARCO / 2 and resolver({"marco_ejes": dos, "marco": MARCO})["marco"] == MARCO
    r = resolver({})
    assert (r["marco"], r["marco_onda"], r["averigua"]) == (0.0, 0, 0.0) and not {"actos", *DEL_MAPA} & set(r["ramas"]) and r["ramas"]["nunca_visto"]
    w4, juego = Agente(semilla=0).red, D.agente(0).red
    assert w4.ejes is None and w4.ram.actos is None and w4.ram.turnos is None and w4.que_hace(3) == 3
    assert juego.ejes is not None and juego.ram.actos is not None and juego.ram.turnos is not None


@pytest.mark.parametrize("banco", ["smnist_mir", "pmnist_hlop", "pmnist_agem"])
def test_en_los_bancos_de_imagenes_es_la_misma_red(banco):
    """Sin actos ni energía nada de esto interviene: el aprendiz y sus parámetros son los de la 0.6.0, y sus valores publicados siguen valiendo."""
    from examen import criterios, externo_aprendiz
    pide = lambda k: externo_aprendiz({"cerebro": k}, banco, criterios())  # noqa: E731
    assert pide({}) is not None and pide({}) == pide(dict(DEFECTO_070)) == pide(dict(DEFECTO_060))


def _sin_nucleo():
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")


def _vida(r: dict) -> dict:
    return json.loads(json.dumps({k: v for k, v in r.items() if k not in ("segundos", "motor", "codigo", "cond", "pasos_por_segundo")}, default=float))


def _corto():
    import exp_desafios as X
    C = X.criterios()
    d = dict(juego="atrapar", mudo=True, racha=15, tope=2500, quedarse=300)
    C["desafios"].update(a=dict(d, desde=0, tope=9000, quedarse=3000), e=dict(d, desde=0, espejo=True, tope=6000), t=dict(d, desde=44), carro=dict(C["desafios"]["carro"], tope=2000))
    C["guiones"]["corto"] = {"fases": ["a", "e", "carro", "t", "a"], "examen": 100, "examen_anota": True}
    C["desafios"]["sabe"] = dict(C["desafios"]["carro"], tope=25_000, quedarse=8000)
    C["guiones"]["largo"] = {"fases": ["sabe"], "examen": 100, "examen_anota": True}          # alcanza a examinarse, a aprobar y a descansar
    X.CONDICIONES.update(VERSIONES)
    return X, C


@pytest.mark.parametrize("version", VERSIONES)
def test_iguales_en_el_nucleo(version):
    _sin_nucleo()
    X, C = _corto()
    a, b = X.vivir("corto", version, 5, C), X.vivir_nucleo("corto", version, 5, C)
    assert _vida(a) == _vida(b)


def _resumen(version: str) -> dict:
    """Lo entero de una vida corta: los aciertos de cada etapa, qué pasó con las ramas y cuándo. Un cambio en la red lo mueve; el redondeo de otra máquina, no."""
    X, C = _corto()
    R = {g: _vida(X.vivir_nucleo(g, version, s, C)) for g, s in (("corto", 5), ("largo", 1))}
    return {g: {"intentos": ["".join(str(int(x)) for x in f["intentos"]) for f in r["fases"]], "ramas": r["ramas"], "guardadas": r["ramas_guardadas"]} for g, r in R.items()}


@pytest.mark.parametrize("version", VERSIONES)
def test_la_vida_guardada(version):
    """PYTHONPATH=. python tests/test_version08.py la escribe de nuevo, cuando una versión cambia las vidas a propósito."""
    _sin_nucleo()
    assert _resumen(version) == json.loads(ORO.read_text())[version]


def test_las_piezas_actuan():
    V = json.loads(ORO.read_text())
    assert all(V["0.8.0"][g] != V["0.7.0"][g] for g in ("corto", "largo")) and V["0.8.0"]["largo"]["guardadas"]["completas"] >= 1


def test_la_preinscripcion_no_se_pisa():
    """Cada mundo con semillas propias, y ninguna de diseño."""
    C = json.loads((RAIZ / "experiments" / "candidato_criterios.json").read_text())
    I = sorted(tuple(t[:2]) for t in C["mundos"].values())
    assert all(a < b for a, b in I) and all(x[1] <= y[0] for x, y in zip(I, I[1:])) and I[0][0] >= 500_000 and next(iter(C["mundos"])) == "w4"


if __name__ == "__main__":
    ORO.write_text(json.dumps({v: _resumen(v) for v in VERSIONES}, ensure_ascii=False, indent=1) + "\n")
