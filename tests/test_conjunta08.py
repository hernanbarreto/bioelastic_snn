"""La confirmación conjunta del escalón siguiente: semillas que no se pisan, brazos que existen y medidas que los mundos dan."""
import json
import pathlib
import sys

import pytest
from test_choques import entorno  # noqa: F401

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
C = json.loads((RAIZ / "experiments" / "conjunta08_criterios.json").read_text())
CH = json.loads((RAIZ / "experiments" / "choques_criterios.json").read_text())


def test_las_semillas_no_se_pisan():
    t = sorted([tuple(m[k]) for m in C["mundos"].values() for k in ("semillas", "ampliacion")] + [tuple(C["reserva"]["semillas"])])
    assert all(a[1] <= b[0] for a, b in zip(t, t[1:])) and t[0][0] >= 600_000 and t[-1][1] <= 630_000
    assert C["orden"] == list(C["mundos"]) and C["orden"][0] == "w4"


def test_los_brazos():
    B = C["brazos"]
    assert B["0.8.0"] == {"examen": {"insiste": True}} and all(k["examen"]["insiste"] for k in B.values()) and all(b in B for m in C["mundos"].values() for b in m["brazos"]) and all(b in B for p in C["compara"] for b in p)
    for n, p in CH["piezas"].items():
        a = p["argumentos"]
        suyo = {k: v for k, v in a.items() if k != "examen"}, a.get("examen", {})
        assert suyo[0].items() <= B["conjunta"].items() and suyo[1].items() <= B["conjunta"]["examen"].items()
        if n != "menos":
            s = B[f"sin_{n}"]
            assert not set(suyo[0]) & set(s) and not set(suyo[1]) & set(s["examen"]) and len(s) + len(s["examen"]) + len(suyo[0]) + len(suyo[1]) == len(B["conjunta"]) + len(B["conjunta"]["examen"])


@pytest.mark.usefixtures("entorno")
def test_los_pares_de_tras():
    import mundos_e2 as W
    assert len({p for s in range(7, 10) for p in W.pares(s)}) == 12
    assert all(sorted(a for a, _ in W.pares(s)) == sorted(b for _, b in W.pares(s)) == sorted(W.JUEGOS) for s in range(3))
