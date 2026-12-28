"""Reposo atento (suficiencia.py): lo nuevo despierta a la que ya sabía, y nada más que lo nuevo."""
from __future__ import annotations

import numpy as np
import pytest

from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.genoma import Genoma
from bioelastic.mundo.suficiencia import Sorpresa, Suficiencia

RECUERDOS = {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True, "vuelve": True, "mejora": True}


def _pasos(q: Sorpresa, errores, quieta: bool = True) -> int:
    """Cuántas veces avisa."""
    n = 0
    for e in errores:
        q.paso(float(e), np.ones(3, np.float32), quieta)
        if q.avisa:
            q.avisada()
            n += 1
    return n


def test_su_propia_variacion_no_la_sorprende():
    avisos = [_pasos(Sorpresa(3), np.random.default_rng(s).beta(1, 6, 20000)) for s in range(20)]
    assert np.mean(avisos) <= 0.5


def test_fallar_sostenido_la_sorprende_enseguida_y_un_error_suelto_no():
    r = np.random.default_rng(0)
    q = Sorpresa(3)
    assert _pasos(q, r.beta(1, 9, 5000)) == 0 and _pasos(q, [1.0]) == 0 and _pasos(q, r.beta(1, 9, 200)) == 0
    assert _pasos(q, np.full(60, 0.8)) >= 1


def test_lo_que_se_equivoco_mientras_aprendia_no_la_ensordece():
    """Una vida de la primera medición no despertó: la marca había subido mientras practicaba."""
    r, q = np.random.default_rng(0), Sorpresa(3)
    assert _pasos(q, np.r_[r.beta(1, 9, 3000), r.beta(4, 4, 1500), r.beta(1, 9, 3000)], quieta=False) == 0
    assert _pasos(q, r.beta(1, 9, 2000)) == 0 and q.marca < 10
    assert _pasos(q, np.full(60, 0.8)) >= 1


def test_despierta_admite_dos_formas():
    with pytest.raises(ValueError):
        Suficiencia(despierta="a_veces")


def _red(despierta: str | None) -> CerebroTasas:
    return CerebroTasas(10, 3, Genoma.defecto().valores(), np.random.default_rng(4), semilla=4, sentidos=np.arange(8), sueno=None, periodo_critico=200,
                        suficiencia={"despierta": despierta}, ramas=RECUERDOS)


def _ver(red, lineas, simbolos, n: int, E: float | None) -> None:
    """Una secuencia que se repite: cada línea anuncia el símbolo que viene."""
    for t in range(n):
        x = np.zeros(10)
        x[lineas[t % len(lineas)]] = 1.0
        red.percibir(x, None)
        red.aprender(0.0, 1.0)
        red.resultado(simbolos[t % len(lineas)], True, 1.0, E=E)


def _que_sabe(despierta: str | None) -> CerebroTasas:
    red = _red(despierta)
    _ver(red, (0, 1, 2), (0, 1, 2), 3000, 1.0)
    red.suf.cerrada, red.suf.premio = True, 1.0          # lo que sabe le alcanza
    red.ram.guardar(True)
    return red


def test_en_reposo_y_sin_energia_lo_nuevo_se_aprende_y_lo_guardado_queda():
    nuevo = ((3, 4, 5), (2, 0, 1), 1500, None)
    sin, con = _que_sabe(None), _que_sabe("sin_pago")
    guardado = [w.copy() for w in con.ram.R[0].pesos]
    e0 = sin.cuenta["eventos"], con.cuenta["eventos"]
    _ver(sin, *nuevo)
    _ver(con, *nuevo)
    assert sin.cuenta["eventos"] == e0[0]                # sin la pieza no aprende nada
    assert con.cuenta["eventos"] > e0[1] + 1000 and con.cuenta["sorpresas"] == 1
    assert con.error < 0.4 < sin.error
    assert all(np.array_equal(a, b) for a, b in zip(guardado, con.ram.R[0].pesos))


def test_si_estaba_practicando_vuelve_a_lo_guardado_y_despierta():
    red = _que_sabe("sin_pago")
    _ver(red, (0, 1, 2), (0, 1, 2), 5, 1.0)
    assert red.ram.practicando and not red.sabe          # mejora: apenas guarda, practica
    guardado = [w.copy() for w in red.ram.R[0].pesos]
    _ver(red, (3, 4, 5), (2, 0, 1), 1500, None)
    assert [h[1] for h in red.ram.historia][-4:] == ["deja de practicar", "sorpresa", "recuerda", "aprende"]
    assert red.error < 0.4 and all(np.array_equal(a, b) for a, b in zip(guardado, red.ram.R[0].pesos))


def test_en_reposo_y_sin_energia_lo_de_siempre_no_la_despierta():
    red = _que_sabe("sin_pago")
    e0 = red.cuenta["eventos"]
    _ver(red, (0, 1, 2), (0, 1, 2), 3000, None)
    assert red.sabe and red.cuenta.get("sorpresas", 0) == 0 and red.cuenta["eventos"] == e0


def test_donde_hay_energia_sin_pago_es_la_misma_red():
    a, b = _red(None), _red("sin_pago")
    for red in (a, b):
        for t in range(1500):
            x = np.zeros(10)
            x[t % 8] = 1.0
            red.percibir(x, None)
            red.aprender(0.1 * (t % 3 - 1), 1.0)
            red.resultado(t * 7 % 4, True, 0.5, E=1.0 + 0.1 * (t % 5 == 0))
    assert a._syn == b._syn and all(np.array_equal(x, y) for x, y in zip(a.sinapsis_de_rama(), b.sinapsis_de_rama()))
