"""Los controles de la idea central y de la vuelta: la misma vida en Python y en el núcleo, y apagados no cambian nada (registro 6.45 a 6.48)."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


def _listo():
    if any(os.environ.get(k) != v for k, v in (("OPENBLAS_CORETYPE", "Haswell"), ("OPENBLAS_NUM_THREADS", "1"), ("OMP_NUM_THREADS", "1"))):
        pytest.skip("pide el entorno del núcleo (con_nucleo.ENTORNO)")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    import exp_central as E
    from test_version07 import _corto, _vida
    return E, *_corto(), _vida


@pytest.mark.parametrize("b", ["abierta", "corteza", "critico", "unica", "opuesta", "grande", "desigual", "contraria", "pierde", "fija"])
def test_iguales_en_el_nucleo(b):
    E, X, C, vida = _listo()
    X.CONDICIONES["_c"] = {**X.CONDICIONES["c_" + b], "mide_vuelta": 0 if b == "fija" else 500}
    a, r = vida(X.vivir("corto", "_c", 5, C)), vida(X.vivir_nucleo("corto", "_c", 5, C))
    va, vr = a.pop("vuelta", []), r.pop("vuelta", [])
    assert a == r
    assert [x[0] for x in va] == [x[0] for x in vr] and all(np.allclose(x[1], y[1], atol=2e-4) for x, y in zip(va, vr))


def test_apagado_es_la_vigente():
    E, X, C, vida = _listo()
    v = vida(X.vivir_nucleo("corto", "hr_todo", 5, C))
    r = vida(X.vivir_nucleo("corto", "c_vigente", 5, C))                                 # anotar la vuelta no cambia la vida
    assert r.pop("vuelta") and r == v


def test_abierta_no_descansa_y_critica_no_aprende_mas():
    E, X, C, _ = _listo()
    v = {b: X.vivir_nucleo("corto", "c_" + b, 5, C) for b in ("vigente", "abierta", "critico")}
    assert not {x[1] for x in v["critico"]["ramas"]} & {"guarda", "guarda a medias", "recuerda", "aprende"}
    assert v["critico"]["fases"][-1]["energia_aprender"] < 0.2 * v["abierta"]["fases"][-1]["energia_aprender"]


def test_el_precio_lo_saben_el_mundo_y_la_red():
    E, *_ = _listo()
    a = E.vida_w4(E.BASE, 7)
    N = E.A.J.N
    b = N.medidas("w4", N.vida_w4(E.X.con_cuerpo(E.BASE, "w4"), 7))
    assert a["vida"] == b["vida"] and a["anticipacion"] == b["anticipacion"]
    assert E.vida_w4(E.BASE, 7, (2.0, 2.0))["gasto"] > 1.3 * a["gasto"]


def test_la_vuelta_opuesta_nace_a_180_grados():
    from bioelastic.dendritas.profunda import Profundidad
    from bioelastic.dendritas.rate import RateNet
    r = RateNet([10, 8, 8, 4], eta=0.1, seed=0)
    Profundidad(r, columna=0.0, opuesta=True)
    assert all(np.array_equal(r.Y[l - 1], -r.W[l].T) for l in (2, 3))


@pytest.mark.parametrize("parte", ["idea", "precio", "vuelta"])
def test_criterios_con_semillas_propias(parte):
    import exp_central as E
    f = E.RAIZ / "experiments" / f"{E.PARTES[parte]}_criterios.json"
    if not f.exists():
        pytest.skip("sin preinscribir")
    I = sorted(tuple(w["semillas"]) for w in json.loads(f.read_text())["mundos"].values())
    assert I[0][0] >= 2_000_000 and I[-1][1] <= 2_100_000 and all(a[1] <= b[0] for a, b in zip(I, I[1:]))
