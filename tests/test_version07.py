"""La candidata a la 0.7.0: ubicarse, elegir y notar que los actos hacen otra cosa, juntas y apagables por separado (registro 6.41 y 6.43)."""
import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
APARTE = {"hr_ubica": ("marco_onda", "averigua"), "hr_nunca": ("marco_onda", "averigua", "turnos", "nunca_visto"), "hr_actos": ("actos",),
          "hr_todo": ("marco_onda", "averigua", "turnos", "nunca_visto", "actos"), "hr_tantea": ("actos", "tantea"),
          "hr_todo_tantea": ("marco_onda", "averigua", "turnos", "nunca_visto", "actos", "tantea")}


def _vida(r: dict) -> dict:
    return json.loads(json.dumps({k: v for k, v in r.items() if k not in ("segundos", "motor", "codigo", "cond", "pasos_por_segundo")}, default=float))


def _corto():
    import exp_desafios as X
    C = X.criterios()
    d = dict(juego="atrapar", mudo=True, racha=15, tope=2500, quedarse=300)
    C["desafios"].update(a=dict(d, desde=0, tope=5000), e=dict(d, desde=0, espejo=True, tope=4000), t=dict(d, desde=44), carro=dict(C["desafios"]["carro"], tope=2000))
    C["guiones"]["corto"] = {"fases": ["a", "e", "carro", "t"], "examen": 100}
    return X, C


def test_cada_pieza_se_apaga_sola():
    import exp_desafios as X
    hr = X.CONDICIONES["hr"]
    plano = lambda k: {**{q: v for q, v in k.items() if q != "ramas"}, **k["ramas"]}  # noqa: E731
    for c, suyas in APARTE.items():
        k = plano(X.CONDICIONES[c])
        assert {q for q in k if q not in plano(hr) or k[q] != plano(hr)[q]} == set(suyas), c
        assert X.con_cuerpo(X.CONDICIONES[c], "w4")["ramas"].get("actos") is None          # sin marco no hay con qué verlo


@pytest.mark.parametrize("cond", ["hr_nunca", "hr_actos", "hr_todo", "hr_todo_tantea", "hr_todo_rep"])
def test_iguales_en_el_nucleo(cond):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    X, C = _corto()
    a, b = X.vivir("corto", cond, 5, C), X.vivir_nucleo("corto", cond, 5, C)
    assert _vida(a) == _vida(b)
    assert a["ramas_guardadas"]["veces_que_aprende"] >= 1


def test_juntas_actuan_las_dos():
    """En una vida corta con el espejo y con líneas nuevas, la forma entera no es la de ninguna de sus partes."""
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    X, C = _corto()
    v = {c: _vida(X.vivir_nucleo("corto", c, 5, C)) for c in ("hr", "hr_nunca", "hr_actos", "hr_todo")}
    assert v["hr_todo"] != v["hr_nunca"] and v["hr_todo"] != v["hr_actos"] and v["hr_nunca"] != v["hr"]


def test_la_preinscripcion_no_se_pisa():
    """Cada mundo con semillas propias, brazos que existen, y ninguna semilla de diseño (hasta 80000)."""
    import exp_desafios as X
    C = json.loads((pathlib.Path(__file__).resolve().parents[1] / "experiments" / "version07_criterios.json").read_text())
    I = sorted([tuple(t) for q in C["mundos"].values() for t in q.values()] + [tuple(C["w4"]["seis_mil"])])
    assert all(a < b for a, b in I) and all(x[1] <= y[0] for x, y in zip(I, I[1:])) and I[0][0] >= 80_000
    assert {b for q in (C["brazos"], C["aparte"]["brazos"], *C["solo"].values()) for b in q} <= set(X.CONDICIONES)
    assert set(C["solo"]) <= set(C["mundos"]) and next(iter(C["mundos"])) == "w4"


@pytest.mark.parametrize("cond", ["hr", "hr_todo"])
def test_en_w4_solo_puede_actuar_nunca_visto(cond):
    """Sin actos opuestos no hay marco: la onda, averiguar, los turnos y los actos no existen, no es que no actúen. nunca_visto sí existe, y por eso W4 se
    mide con miles de pares (version07_criterios.json, w4_largo)."""
    import exp_desafios as X

    from bioelastic.mundo.agente import Agente, indices_sentidos
    from bioelastic.mundo.cerebro import CerebroTasas
    k = X.con_cuerpo(X.CONDICIONES[cond], "w4")
    red = Agente(aprendiz=lambda n, a, g, rng: CerebroTasas(n, a, g, rng, semilla=1, sentidos=indices_sentidos(7), **k)).red
    assert red.ejes is None and red.ram.turnos is None and red.ram.actos is None and red.que_hace(3) == 3
    assert red.ram.nunca_visto == (cond == "hr_todo")
