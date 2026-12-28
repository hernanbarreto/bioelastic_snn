"""¿Mis actos hacen lo que espero? (README 6.41): actos.py, marco.py y ramas.py."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo.actos import Actos  # noqa: E402

LUGARES = 5


class Fila:
    """Un cuerpo en una fila de cinco lugares; acto a hace lo de cambio[a]: 0 atrás, 1 quieto, 2 adelante. Contra el borde no se mueve."""

    def __init__(self, semilla=0):
        self.x, self.cambio, self.rng, self.red = 2, [0, 1, 2], np.random.default_rng(semilla), Actos(3, 1, LUGARES, 0.001)

    def vivir(self, n, elige=None):
        """n pasos; devuelve en cuáles cambió qué acto hace cada cosa."""
        cuando = []
        for t in range(n):
            i = int(self.rng.integers(3)) if elige is None else elige(self.x, t)
            v, d = self.x, self.cambio[self.red.mapa[i]] - 1
            self.x = int(np.clip(v + d, 0, LUGARES - 1))
            if self.red.vive(v, self.red.mapa[i], 0 if self.x == v else 1 + (self.x > v), 1.0):
                cuando.append(t)
        return cuando


@pytest.mark.parametrize("cambio", [[2, 1, 0], [1, 0, 2], [1, 2, 0], [2, 0, 1]])
def test_nota_cualquier_asignacion_y_vuelve(cambio):
    f = Fila()
    assert f.vivir(3000) == []
    f.cambio = cambio
    assert 0 < len(f.vivir(60)) <= 6
    assert [cambio[f.red.mapa[i]] for i in range(3)] == [0, 1, 2]
    f.vivir(1000)
    f.cambio = [0, 1, 2]
    f.vivir(60)
    assert f.red.mapa == [0, 1, 2]


def test_no_moverse_contra_el_borde_no_es_un_cambio():
    f = Fila()
    f.vivir(3000)
    assert f.vivir(300, lambda x, t: 0) == []


def test_un_acto_muerto_se_prueba_y_queda_como_estaba():
    f = Fila()
    f.vivir(3000)
    f.cambio = [1, 1, 2]
    f.vivir(400)
    assert f.red.mapa[2] == 2 and sorted(f.red.mapa) == [0, 1, 2]
    f.cambio = [0, 1, 2]
    f.vivir(400)
    assert f.red.mapa == [0, 1, 2]


def test_sin_saber_que_hacen_no_compara():
    f, r = Fila(), np.random.default_rng(1)
    for _ in range(3000):                       # los actos no hacen nada: lo que ve no depende de ellos
        assert not f.red.vive(int(r.integers(LUGARES)), int(r.integers(3)), int(r.integers(3)), 1.0)
    assert f.red.contados == 0


def test_a_prueba_lo_firme_es_lo_de_antes():
    f = Fila()
    f.vivir(3000)
    f.cambio = [2, 1, 0]
    while not f.vivir(1):
        assert f.red.firme() is None
    f.red.W_antes = np.ones(1)
    assert f.red.firme()[0] == [0, 1, 2] and f.red.mapa != [0, 1, 2]
    f.vivir(100)
    assert f.red.firme() is None


@pytest.fixture
def criterios(monkeypatch):
    import exp_desafios as X
    monkeypatch.setattr(X, "CONDICIONES", dict(X.CONDICIONES))
    C = X.criterios()
    d = dict(juego="atrapar", racha=15, tope=2500, quedarse=1500)
    C["desafios"].update(a=dict(d, tope=5000), e=dict(d, actos=[2, 1, 0]), c=dict(d, actos=[1, 2, 0]), carro=dict(C["desafios"]["carro"], tope=2000))
    C["guiones"]["corto"] = {"fases": ["a", "e", "carro", "c", "a"], "examen": 100}
    k = X.CONDICIONES["v05_sep"]
    X.CONDICIONES["_actos"] = {**k, "ramas": {**k["ramas"], "actos": True}}
    return X, C


def _nucleo():
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")


@pytest.mark.parametrize("base", ["separa", "hr"])
def test_iguales_en_el_nucleo(criterios, base):
    _nucleo()
    X, C = criterios
    import exp_conjunta as J
    k = J.brazo(base)
    X.CONDICIONES["_actos"] = {**k, "ramas": {**k["ramas"], "actos": True}}
    a, b = X.vivir("corto", "_actos", 3, C), X.vivir_nucleo("corto", "_actos", 3, C)
    for r in (a, b):
        for k in ("segundos", "motor", "codigo"):
            r.pop(k, None)
    assert any(h[1] == "actos" for h in a["ramas"])
    assert json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def test_pide_el_marco_por_rama(criterios):
    X, C = criterios
    X.CONDICIONES["_sin"] = {**X.CONDICIONES["_actos"], "marco_rama": False}
    with pytest.raises(ValueError, match="actos"):
        X.vivir("corto", "_sin", 3, C)
