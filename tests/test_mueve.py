"""Contar solo lo que se movió para notar que los actos cambiaron (actos.py, mueve)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from bioelastic.mundo.actos import Actos
from bioelastic.mundo.ramas import Ramas

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))


def _vive(mueve: bool, quieto: float, pasos: int = 6000, cambia: int = 4000, semilla: int = 0):
    """Un eje; atrás y adelante mueven cuando algo se mueve, que es pocas veces. En `cambia` se invierten. Devuelve en qué pasos cambió de actos."""
    rng, a, out = np.random.default_rng(semilla), Actos(3, 1, 4, 1e-3, mueve=mueve), []
    for t in range(pasos):
        acto = int(rng.integers(3))
        hace = [2, 1, 0][acto] if t >= cambia else acto
        lado = rng.random() < (0.998 if hace == 2 else 0.002 if hace == 0 else 0.5)
        if a.vive(int(rng.integers(4)), acto, 0 if rng.random() < quieto else 1 + int(lado), 1.0):
            out.append(t)
    return a, out


def test_donde_casi_nada_se_mueve_solo_asi_lo_nota():
    fin = {m: [_vive(m, 0.95, 24000, 20000, s)[0].mapa for s in range(8)] for m in (False, True)}
    assert fin[True] == [[2, 1, 0]] * 8 and sum(x == [2, 1, 0] for x in fin[False]) < 8


def test_sin_que_cambie_nada_termina_como_estaba(monkeypatch):
    """La cuenta nueva puede proponer en falso una vez: la de siempre lo deshace, y con esa evidencia no lo propone más. Lo que dude la de siempre es suyo."""
    de_siempre, propuso = Actos.vive, []

    def vive(self, *a):
        r = de_siempre(self, *a)
        if r and self.otra is not None and self.propuso:
            propuso.append(1)
        return r
    monkeypatch.setattr(Actos, "vive", vive)
    for q in (0.0, 0.7, 0.95):
        for s in range(4):
            propuso.clear()
            assert _vive(True, q, 12000, 10**9, s)[0].mapa == [0, 1, 2] and len(propuso) <= 1


def test_pide_actos_y_no_tantea():
    for k in ({}, {"actos": True, "tantea": True}):
        with pytest.raises(ValueError):
            Ramas([np.zeros(2)], 4, mueve=True, **k)


@pytest.mark.parametrize("semilla", (0, 1))
def test_los_dos_motores_dan_la_misma_vida(semilla):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import exp_desafios as X
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C, T = X.criterios(), X.CONDICIONES["hr_todo"]
    X.CONDICIONES["_mueve"] = {**T, "ramas": {**T["ramas"], "mueve": True}}
    at = {"juego": "atrapar", "racha": 20, "tope": 6000, "quedarse": 1500}
    C["desafios"].update(propio=at, cambiado={**at, "tope": 3000, "actos": [2, 1, 0]})
    C["guiones"]["corto"] = {"fases": ["propio", "cambiado"], "examen": 100}
    a, b = (json.loads(json.dumps({k: v for k, v in f("corto", "_mueve", semilla, C).items() if k not in ("segundos", "motor", "codigo")})) for f in (X.vivir, X.vivir_nucleo))
    assert a == b and any(x[1] == "actos" for x in a["ramas"])
