"""pobre: examinarse también sin la reserva llena (suficiencia.py). Apagada no cambia nada; encendida, las dos versiones del núcleo dan la misma vida."""
import pytest
import test_version08 as V

from bioelastic.mundo import nucleo
from bioelastic.mundo.cerebro import EXAMEN, resolver
from bioelastic.mundo.suficiencia import Suficiencia

POBRE = {"examen": {"pobre": True}}
EJES = {"marco_ejes": ((0, 2),)}


def test_solo_cambia_la_pieza_que_se_pide():
    base = resolver(EJES)
    con = resolver({**EJES, **POBRE})
    assert "pobre" not in base["suficiencia"] and con["suficiencia"] == {**base["suficiencia"], "pobre": True}
    assert {k: v for k, v in con.items() if k != "suficiencia"} == {k: v for k, v in base.items() if k != "suficiencia"}
    assert resolver({**EJES, "examen": {}}) == base
    sin = resolver({**EJES, "examen": {"despierta": False}})
    assert sin["ramas"] == {**base["ramas"], "despierta": False} and sin["suficiencia"] == base["suficiencia"]
    with pytest.raises(ValueError, match="examen no conoce"):
        resolver({**EJES, "examen": {"probre": True}})


def _en_deuda(pobre: bool) -> bool:
    """Vive a pérdida, cobra de a poco y falla cada vez menos, siempre lejos de la reserva llena. ¿Llega a examinarse?"""
    s = Suficiencia(evidencia=True, **EXAMEN, pobre=pobre)
    E, g = 1.0, 0.001
    s.paso(0.0, g, E=E)
    for cada in (10, 12, 14, 20, 30, 60):
        for _ in range(12):
            for k in range(cada):
                d = -0.05 if k == cada - 1 else 0.002
                E += d - g
                s.paso(d - g, g, E=E - 1.0)
                if s.examen or s.cerrada:
                    return True
    return False


def test_sin_la_reserva_llena_solo_se_examina_con_pobre():
    assert not _en_deuda(False) and _en_deuda(True)


def test_iguales_en_el_nucleo_y_actua():
    V._sin_nucleo()
    X, C = V._corto()
    X.CONDICIONES["pobre"] = dict(POBRE)
    a, b = X.vivir("largo", "pobre", 1, C), X.vivir_nucleo("largo", "pobre", 1, C)
    assert V._vida(a) == V._vida(b)
    vida = lambda k: nucleo.vida("pong", 3, 30_000, cerebro=k)["suficiencia"]  # noqa: E731
    assert vida(dict(POBRE)) != vida({})


def test_las_semillas_no_se_pisan():
    import json
    C = json.loads((V.RAIZ / "experiments" / "pobre_criterios.json").read_text())
    tandas = sorted(tuple(m[k]) for m in C["mundos"].values() for k in ("semillas", "ampliacion") if k in m)
    assert all(a[1] <= b[0] for a, b in zip(tandas, tandas[1:])) and tandas[0][0] >= 570_000 and tandas[-1][1] <= 580_000
    assert all(b in C["brazos"] for m in C["mundos"].values() for b in m.get("brazos", ())) and all(b in C["brazos"] for p in C["compara"] for b in p)
