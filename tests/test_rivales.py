"""La vara externa (nucleo/rivales, experiments/rivales.py): los rivales viven los mismos mundos que la red y se miden igual."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import rivales as R

pytestmark = pytest.mark.skipif(not (shutil.which("cargo") or (Path.home() / ".cargo/bin/cargo").exists()), reason="falta cargo")


@pytest.mark.parametrize("algo", list(R.GRILLA))
def test_una_vida_se_repite_y_pasa_por_todos_los_desafios(algo):
    k = R.candidatas(algo)[0]
    corto = [{**d, "nombre": n, "tope": 600, "quedarse": 100} for n, d in R.C["desafios"].items()]
    p = R.desafios(corto, R.C["desafios"], k["agente"], 5, 300, k["trato"])
    a, b = R.correr([p, p])
    assert a == b
    assert [f["nombre"] for f in a["fases"]] == list(R.C["desafios"]) and a["pasos"] == sum(f["pasos"] for f in a["fases"])
    assert set(a["sabe_final"]) == set(R.C["desafios"]) and a["cuentas_por_paso"] > 0


def test_el_azar_da_en_cada_mundo_lo_mismo_que_con_la_referencia():
    """Un agente al azar en Rust y otro en Python, en el mundo de Python: aciertan lo mismo, así que el mundo y el intento son los mismos."""
    from bioelastic.mundo.desafios import MundoDesafios
    for n, juego in (("atrapar", {}), ("esquivar en a", {}), ("bajo", {})):
        d = {**{k: v for k, v in R.C["desafios"][n].items() if k not in ("racha", "tope", "quedarse")}, "pasos": 20_000, "nombre": n}
        r = R.correr([R.desafios([d], R.C["desafios"], {"algo": "azar"}, 3, 0)])[0]["fases"][0]
        m, rng = MundoDesafios([d], 4), np.random.default_rng(0)
        while not m.fin:
            m.paso(int(rng.integers(3)))
        i = [x for _, x in m.fases[0]["intentos"]]
        assert abs(r["n"] - len(i)) < 0.1 * len(i) and abs(r["acierto"] - np.mean(i)) < 0.05, n


def test_breakout_es_el_de_minatar():
    pytest.importorskip("minatar")
    from bioelastic.mundo import breakout as B
    for s in (1, 2, 3):
        m, rng, prev, X = B.MundoBreakout(B.ConfigBreakout(), s), np.random.default_rng(s), -1, []
        A, seg = [], B.AgenteSeguidor()
        for _ in range(4000):               # casi siempre sigue a la pelota: así rompe ladrillos y levanta muros nuevos
            o = m.observar()
            X.append(np.r_[B.codificar(o, prev), np.eye(4)[B.simbolo(o)] if B.simbolo(o) >= 0 else np.zeros(4)])
            prev = int(rng.integers(3)) if rng.random() < 0.05 else seg.paso(o)
            A.append(prev)
            m.paso(prev)
        r = R.correr([R.suelta("breakout", {"algo": "azar"}, s, 1, trato={"premio": "juego", "simbolo": True}, actos=A)])[0]
        assert np.allclose(r["ve"], X, atol=1e-6)
        assert [e[1:4] for e in r["episodios"]] == [e[1:4] for e in m.episodios] and max(e[2] for e in m.episodios) > 3


def test_las_medidas_de_un_juego():
    q = R.C["sueltos"]["carro"]
    ep = [[0, 100, 100.0, 100, True]] + [[100 + 500 * i, 600 + 500 * i, 500.0, 500, False] for i in range(99)]
    x = R.medir_suelto("carro", {"episodios": ep, "examen": {"mejor": {"episodios": ep[1:]}, "azar": {"episodios": ep}}}, 500)
    assert x["domina"] == 100 + 500 * q["racha"] and x["siempre"] == 1.0 and x["sabe"] == 1.0 and x["sabe_azar"] == 0.99
    assert 0.9 < R.puntaje(x) < 1.0


def test_las_candidatas_son_distintas_y_fijas():
    for algo in R.GRILLA:
        K = R.candidatas(algo)
        assert len(K) == R.C["piloto"]["candidatas"] and all(K.index(k) == i for i, k in enumerate(K))
