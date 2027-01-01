"""Qué líneas son de la misma cosa (marco.py: marco_grupo y marco_duda; registro 6.49). Apagadas no cambian nada; en Python y en Rust, la misma vida."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

from bioelastic.mundo.marco import MarcoPropio

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


def _marco(**k):
    """Una cosa en las líneas 0 a 2 y otra en 3 a 5. Nunca se vieron encendidas juntas la 2 y la 3, y por azar quedaron algo atadas."""
    m = MarcoPropio(6, 3, [(0, 2)], onda=4, **k)
    for a, d in ((0, -1), (2, 1)):
        for c in (0, 3):
            for i in range(3):
                if 0 <= i + d < 3:
                    m.S[a, c + i, c + i + d] = 0.9
    m.S[2, 2, 3] = m.S[0, 3, 2] = 0.4
    m.juntas[:3, 3:] = m.juntas[3:, :3] = True
    m.juntas[2, 3] = m.juntas[3, 2] = False
    m.W[0] = [-1, 0, 1, 5, 6, 7]
    m.visto[:] = 50
    return m


def test_la_onda_no_pasa_a_otra_cosa():
    a, b = _marco(), _marco(grupo=True)
    for m in (a, b):
        m._ondear(1)
    assert not np.array_equal(a.W[0, 3:], [5, 6, 7])                # de a pares, la onda tira de la otra cosa
    assert np.array_equal(b.W[0], [-1, 0, 1, 5, 6, 7])              # por grupo, cada mapa queda como estaba
    assert b.otra_cosa(2, 3) and b.otra_cosa(3, 2) and not b.otra_cosa(1, 2) and not b.otra_cosa(3, 4)


@pytest.mark.parametrize("duda, lee", [(False, 2), (True, 1)])
def test_recien_abierta_la_rama_lee_lo_que_se_movio(duda, lee):
    """La línea 4 pasa a la 3: el acto fue para atrás. A la vez se apaga la 2, que es de otra cosa y por las coordenadas está más cerca."""
    m = _marco(duda=duda)
    m.juntas[2, 3] = m.juntas[3, 2] = True
    m.otra_situacion()
    assert not m.juntas.any()                                      # para aprender el mapa empieza de nuevo
    m.lenta[0], m.obedece[0, 3], m.antes, z = [0, 2, 4.5, 5, 6, 7], 1.0, np.isin(np.arange(6), (2, 4)), np.arange(6) == 3
    m._comparar(z, np.flatnonzero(z))
    assert [e[1] for e in m.efectos] == [lee]


def test_lo_viejo_se_suelta_cuando_no_explica():
    m = _marco(duda=True)
    m.otra_situacion()
    ve = lambda *q: m.ver(np.isin(np.arange(6), q).astype(float), 0)  # noqa: E731
    ve(1, 4)
    ve(0, 3)                                                       # las dos cosas se movieron: 1 a 0 y 4 a 3
    assert m.viejas[0, 4] and m.viejas[3, 1]
    ve(5)                                                          # pudo venir de la 3
    assert m.viejas[5, 0]
    ve(0)                                                          # en otro juego, la 5 y la 0 son lugares de la misma cosa
    assert not m.viejas[5, 0] and m.viejas[5, 1]


def test_sin_actos_opuestos_no_hay_que_decidir():
    from bioelastic.mundo.cerebro import con_cuerpo, resolver
    for cuerpo, hay in ((((0, 2),), True), ((), False)):
        r = resolver(con_cuerpo({"marco_grupo": True, "marco_duda": True}, cuerpo))
        assert (r["marco_grupo"], r["marco_duda"]) == (hay, hay)
    assert "marco_grupo" not in resolver(con_cuerpo({}, ((0, 2),)))            # sin pedirlas, la configuración es la de antes


@pytest.mark.parametrize("piezas", [{"marco_grupo": True}, {"marco_duda": True}, {"marco_grupo": True, "marco_duda": True}])
def test_iguales_en_el_nucleo(piezas):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    import exp_desafios as X
    C = X.criterios()
    d = dict(juego="atrapar", mudo=True, racha=15, tope=2500, quedarse=300)
    C["desafios"].update(a=dict(d, desde=0, tope=5000), e=dict(d, desde=0, espejo=True, tope=4000), t=dict(d, desde=44), carro=dict(C["desafios"]["carro"], tope=2000))
    C["guiones"]["corto"] = {"fases": ["a", "e", "carro", "t"], "examen": 100}
    X.CONDICIONES["_cosas"] = {**X.CONDICIONES["v08"], **piezas}
    limpia = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k not in ("segundos", "motor", "codigo", "cond", "pasos_por_segundo")}, default=float))  # noqa: E731
    assert limpia(X.vivir("corto", "_cosas", 5, C)) == limpia(X.vivir_nucleo("corto", "_cosas", 5, C))


def test_en_w4_no_hay_marco():
    """Las dos viven en el marco, y sin actos opuestos no se crea: no hay con qué actuar."""
    from bioelastic.mundo.agente import Agente
    from bioelastic.mundo.cerebro import CerebroTasas
    from bioelastic.mundo.genoma import Genoma
    r = Agente(semilla=0).red
    con = CerebroTasas(r.n_entrada, r.n_acciones, Genoma.defecto(), np.random.default_rng(0), sentidos=r.sentidos, marco_grupo=True, marco_duda=True)
    assert r.ejes is None and con.ejes is None and con.k_marco == 0
