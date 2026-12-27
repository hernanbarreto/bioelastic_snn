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
