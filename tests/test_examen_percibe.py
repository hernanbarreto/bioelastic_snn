"""La copia examinada sigue anotando qué líneas se encienden juntas (registro 6.43, examen_anota)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from bioelastic.mundo.marco import MarcoPropio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))


def test_anotar_no_mueve_lo_aprendido():
    m = MarcoPropio(6, 3, ((0, 2),), 0.1, 0.01, 1e-3)
    x = np.zeros(6)
    x[[1, 4]] = 1.0
    antes = {k: v.copy() for k, v in vars(m).items() if isinstance(v, np.ndarray) and k not in ("lugar", "antes", "juntas")}
    m.ver(x, 0, aprende=False)
    assert not m.juntas.any()
    m.anota = True
    m.ver(x, 0, aprende=False)
    assert m.juntas[1, 4] and m.juntas[4, 1]
    assert all((getattr(m, k) == v).all() for k, v in antes.items())


@pytest.mark.parametrize("semilla", (32, 33))
def test_la_vida_no_cambia_y_los_dos_motores_dan_el_mismo_examen(semilla):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import diag_transferencia as G
    import exp_desafios as X
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C = X.criterios()
    C["desafios"].update({k: dict(v, tope=4000, quedarse=500) for k, v in G.MUNDOS.items()})
    g = {"fases": ["atrapar", "atrapar espejo", "atrapar"], "examen": 400}

    def vive(f, anota):
        r = json.loads(json.dumps(f("corto", "hr_todo", semilla, {**C, "guiones": {"corto": {**g, "examen_anota": anota}}})))
        return {k: v for k, v in r.items() if k not in ("segundos", "motor", "codigo")}

    def sin_examen(r):
        return {**{k: v for k, v in r.items() if k != "sabe_final"}, "fases": [{k: v for k, v in f.items() if k != "sabe"} for f in r["fases"]]}
    de, a = vive(X.vivir_nucleo, False), vive(X.vivir_nucleo, True)
    assert vive(X.vivir, True) == a                             # los dos motores, con sus exámenes
    assert sin_examen(de) == sin_examen(a)                      # y la vida no se entera
    assert de["fases"] != a["fases"] or de["sabe_final"] != a["sabe_final"]          # y en estas vidas el examen sí cambia: la opción actúa
