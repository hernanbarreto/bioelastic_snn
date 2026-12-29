"""El camino corto y el largo (camino.py): el mundo, sus controles, y lo mismo en el núcleo."""
import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo import camino as CA  # noqa: E402
from bioelastic.mundo import desafios as D  # noqa: E402


@pytest.mark.parametrize("espejo", [False, True])
def test_el_que_lee_la_senal_va_por_el_mas_corto(espejo):
    d = {"juego": "camino", "pasos": 240, "espejo": espejo}
    m = D.MundoDesafios([d, {**d, "cerrado": True}, d], 1)
    vistas = []
    while not m.fin:
        vistas.append(tuple(m.observar().lineas[CA.CASILLAS:CA.LINEAS]))
        m.paso(m.control())
    assert [f["por"][0] for f in m.fases] == ["c", "l", "c"] and all(set(f["por"]) <= {"c", "l"} for f in m.fases)
    assert [len(f["por"]) for f in m.fases] == [240 // CA.CORTO, 240 // CA.LARGO, 240 // CA.CORTO]
    assert set(vistas[:240]) == {(1.0, 0.0)} and set(vistas[240:480]) == {(0.0, 1.0)}          # la señal está desde el primer paso, y es una entrada más


def test_la_pared_no_deja_pasar_y_se_puede_volver():
    m = CA.MundoCamino(CA.ConfigCamino(), cerrado=True)
    assert [m.paso(0).lugar for _ in range(5)] == [-1, -2, -2, -2, -2]
    for _ in range(CA.LIMITE - 5):
        o = m.paso(0)
    assert m.por == ["x"] and o.r == -1.0 and o.lugar == 0


@pytest.mark.parametrize("cond", ["hr", "hr_todo", "hr_deuda", "hr_todo_deuda", "hr_ahorra", "hr_todo_ahorra"])
def test_igual_en_el_nucleo(cond):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    import exp_desafios as X
    C = X.criterios()
    d = dict(juego="camino", racha=10, tope=2500, quedarse=500)
    C["desafios"].update(abierto=d, cerrado=dict(d, cerrado=True))
    C["guiones"]["corto"] = {"fases": ["abierto", "cerrado", "abierto"], "examen": 200}
    q = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k not in ("segundos", "motor", "codigo", "cond", "pasos_por_segundo")}, default=float))  # noqa: E731
    a, b = q(X.vivir("corto", cond, 5, C)), q(X.vivir_nucleo("corto", cond, 5, C))
    assert a == b and all(len(f["por"]) == f["n"] == len(f["gastado"]) for f in a["fases"])


@pytest.mark.parametrize("reserva", [False, True])
def test_la_deuda_se_nota_aunque_siga_llegando(reserva):
    """Llegar siempre por un camino que paga menos de lo que cuesta: sin la cuenta entera, ningún fallo. Con la reserva llena, tampoco con ella."""
    from bioelastic.mundo.suficiencia import Suficiencia
    for pago, tope, nota in ((0.010, 10.0, True), (0.05, 0.7, False)):
        s, E = Suficiencia(reserva=reserva), 0.7
        for t in range(1, 60001):
            x = min(E - 0.001 + (pago if t % 12 == 0 else 0.0), tope)
            s.paso(x - E, 0.001)
            E = x
        assert (s.fallos > 0) == (reserva and nota), (pago, s.fallos)


def test_un_cobro_mas_barato_se_ensaya_en_la_copia_y_lo_guardado_no_se_toca():
    """Llega por el largo muchas veces y una por el corto: la copia lo ensaya, y la guardada sigue igual hasta que la copia demuestre que cuesta menos."""
    from bioelastic.mundo.practica import Practica

    class Rama:
        pesos, alcanza, k, n, mejoraba, vueltas, tasa = ["guardada"], True, 0, 0.0, False, 0, 0.1
        cuesta, ultimos, descanso, fiascos = 0.0, [], 0.0, 0
    p, o = Practica(directa=True, mejora=True, ahorra=True), Rama()
    for c in [0.012] * 19:
        p.cobro = c
        assert not p._barato(o, 65.0, 0.1, 0.1)
    p.cobro = 0.004
    assert p._barato(o, 65.0, 0.1, 0.1) and abs(p.ensaya - 65 * 0.1 * 2 / 3) < 1e-9 and o.pesos == ["guardada"] and abs(o.cuesta - 0.012) < 1e-9
