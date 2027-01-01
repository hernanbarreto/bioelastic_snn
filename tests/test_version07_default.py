"""El default 0.7.0 (registro 6.43): el mapa y notar que los actos hacen otra cosa. El 0.6.0 se reproduce con DEFECTO_060."""
import pathlib
import sys

import pytest

from bioelastic.mundo import desafios as D
from bioelastic.mundo import nucleo
from bioelastic.mundo.agente import Agente
from bioelastic.mundo.cerebro import CON_EXAMEN, DEFECTO_050, DEFECTO_060, HORIZONTE_Y_REPASO, MAPA_Y_ACTOS, MARCO, RECUERDOS, con_cuerpo, resolver

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
CUERPOS = (("juegos", ((0, 2),)), ("carro", ((0, 1),)), ("w4", ()))


@pytest.mark.parametrize("mundo, opuestos", CUERPOS)
def test_es_la_red_medida_y_las_anteriores_siguen_estando(mundo, opuestos):
    """La misma configuración que se midió, en cada cuerpo; y con DEFECTO_060 y DEFECTO_050, las suyas."""
    import exp_desafios as X
    c = lambda k: nucleo.config_cerebro(con_cuerpo(k, opuestos))  # noqa: E731
    for k, escrita in ((dict(examen=False), "hr_todo"), (dict(DEFECTO_060), "hr"), (dict(DEFECTO_050), "v05")):
        assert c(k) == nucleo.config_cerebro(X.con_cuerpo(X.CONDICIONES[escrita], mundo)), (escrita, mundo)


def test_cada_pieza_se_apaga_sola():
    e = {"marco_ejes": ((0, 2),)}
    on = resolver(e)
    assert on["ramas"] == {**RECUERDOS, "separa": True, "turnos": "nuevo", "nunca_visto": True, "actos": True}
    assert (on["marco_onda"], on["averigua"], on["marco"], on["horizonte"]) == (8, 12.0, MARCO, HORIZONTE_Y_REPASO["horizonte"])
    for k, no in DEFECTO_060.items():
        if k == "examen":
            continue
        r = resolver({**e, k: no})
        plano = lambda c: {**{q: c[q] for q in ("marco_onda", "averigua")}, **{q: c["ramas"].get(q, False) for q in ("turnos", "nunca_visto", "actos")}}  # noqa: E731
        assert plano(r) == {**plano(on), k: no}
    for pide in (dict(ramas=0), dict(suficiencia=True), dict(ramas=dict(RECUERDOS), suficiencia=True, sueno=None), dict(plasticidad="reservorio")):
        r = resolver({**e, **pide})
        assert (r["marco_onda"], r["averigua"]) == (0, 0.0) and not set(MAPA_Y_ACTOS) & set(r["ramas"] or {})


def test_con_dos_ejes_el_peso_se_reparte_y_sin_ejes_no_hay_mapa():
    dos = ((0, 1), (2, 3))
    assert resolver({"marco_ejes": dos})["marco"] == MARCO / 2 and resolver({"marco_ejes": dos, "marco": MARCO})["marco"] == MARCO
    r = resolver({})
    assert (r["marco"], r["marco_onda"], r["averigua"]) == (0.0, 0, 0.0) and "actos" not in r["ramas"] and r["ramas"]["nunca_visto"]
    w4, juego = Agente(semilla=0).red, D.agente(0).red
    assert w4.ejes is None and w4.ram.actos is None and w4.ram.turnos is None
    assert juego.ejes is not None and juego.ram.actos is not None and juego.ram.turnos is not None


@pytest.mark.parametrize("banco", ["smnist_mir", "pmnist_hlop", "pmnist_agem"])
def test_en_los_bancos_de_imagenes_es_la_misma_red(banco):
    """Sin actos no hay mapa: el aprendiz y sus parámetros son los de la 0.6.0, y sus valores publicados siguen valiendo (bancos07_criterios.json)."""
    from examen import criterios, externo_aprendiz
    pide = lambda k: externo_aprendiz({"cerebro": k}, banco, criterios())  # noqa: E731
    assert pide({"examen": True}) == pide({"examen": "solo"}) == pide({"examen": False}) == pide(dict(DEFECTO_060)) and pide({}) is not None


@pytest.mark.parametrize("mundo, opuestos", CUERPOS)
def test_el_examen_se_enciende_con_un_interruptor(mundo, opuestos, monkeypatch):
    """examen=True es el brazo QELD de la confirmación (examen_sabe_criterios.json) y "solo", el EL; el default lo dice CON_EXAMEN, y DEFECTO_060 lo apaga siempre."""
    import exp_desafios as X

    from bioelastic.mundo import cerebro
    c = lambda k: nucleo.config_cerebro(con_cuerpo(k, opuestos))  # noqa: E731
    qeld = {**X.CONDICIONES["hr_todo"], "suficiencia": {"evidencia": True, "examina": True, "llena": True, "descansa": True}, "reparte_sabe": True}          # diag_memoria.brazo
    el = {**X.CONDICIONES["hr_todo"], "suficiencia": {"evidencia": True, "examina": True, "llena": True}}
    mapa = {**qeld, "ramas": {**qeld["ramas"], "mapas": True, "termina": True}}                       # QMS y QMSA, examen_mapa_criterios.json
    antes = {**mapa, "suficiencia": {**qeld["suficiencia"], "mejorando": True, "ya": True}}
    nuevo = {"vieron": True, "despierta": True, "mide": True, "mira": True, "limpia": True}                                                  # cu_ZL, candidato_criterios.json
    todo = {**antes, "ramas": {**mapa["ramas"], **nuevo}, "suficiencia": {**antes["suficiencia"], "cierra": True, "vara": True}}
    da = {va: nucleo.config_cerebro(X.con_cuerpo(k, mundo)) for va, k in ((True, qeld), ("solo", el), ("mapa", mapa), ("antes", antes), ("todo", todo), (False, X.CONDICIONES["hr_todo"]))}
    assert da[True] != da["solo"] != da[False] != da[True] and c({}) == da[CON_EXAMEN]
    for va in da:
        assert c({"examen": va}) == da[va]
        monkeypatch.setattr(cerebro, "CON_EXAMEN", va)
        assert c({}) == da[va] and c(dict(DEFECTO_060)) == nucleo.config_cerebro(X.con_cuerpo(X.CONDICIONES["hr"], mundo))
