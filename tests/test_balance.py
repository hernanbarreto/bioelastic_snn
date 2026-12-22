"""Libro de energía por agente (bioelastic/mundo/mundo.py, Mundo.flujos) y balance de energía de
una vida (experiments/exp_necesidad.py, README: auditoría del balance).

Invariante: el contenido de energía de cada agente (E más pagos en liquidación) es, en cada paso,
inicial + pagos + ingreso - gasto - penalidad - dolor - recorte - reproduccion - muerte. Por lo tanto
E_final - E_inicial de una vida es la suma de sus flujos, y el balance neto por paso incluye la
penalidad de las apuestas erradas de W4 y el daño, que el balance anterior a la auditoría omitía."""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

from bioelastic.mundo import Agente, Genoma, Mundo, config
from bioelastic.mundo.mundo import FLUJOS, Salida, contenido_segun_flujos

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
os.environ.setdefault("NECESIDAD", "3")
import exp_necesidad as X  # noqa: E402

W4 = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_lo.json").read_text())["diseno"]


def _corta(d: dict, pasos: int = 2500, crianza: int = 800) -> dict:
    d = json.loads(json.dumps(d))
    d["horizonte"] = pasos
    d["crianza"]["pasos"] = crianza
    return d


def test_libro_por_agente_en_cada_paso():
    """Con todo lo que mueve energía (apuestas correctas y erradas con penalidad, liquidación,
    gasto, corrupción y reparación, choques, amenazas, parásitos que roban, nacimientos y muertes),
    el contenido de cada agente vivo coincide con su libro, y el de cada muerto queda en 0."""
    cfg = config(parasitos=True, reproduccion=True, tasa_cambio=0.01, p_regen=0.3, n_max_agentes=6,
                 E0=0.8, par_umbral_repro=1.05, par_robo=0.05, costo_error_apuesta=0.04)
    m = Mundo(cfg, semilla=1, fabrica=lambda g, s: Agente(g, semilla=s))
    g = Genoma.defecto().con(umbral_repro=0.6)
    for k in range(4):
        m.agregar_agente(Agente(g, semilla=k), genoma=g)

    class Apostador:                     # apuesta siempre (correcta o no) en la fuente 0
        def paso(self, o):
            return Salida(m.cfg.K + 1, int(np.argmax(o.simbolo)), 0, 0)
    m.agregar_agente(Apostador(), fuente=0)
    for t in range(800):
        if t % 50 == 0 and m.agentes:
            i = min(m.agentes)
            m.choque(i, 0.05)
            m.envenenar(i, 0.1)
            m.pagar(i, 0.01)
        m.paso()
        for i, a in m.agentes.items():
            assert abs(a.vit.contenido_energia() - contenido_segun_flujos(m.flujos[i])) < 1e-9, (t, i)
    assert abs(m.balance()) < 1e-9
    total = {k: sum(f[k] for f in m.flujos.values()) for k in FLUJOS}
    for k in ("pagos", "ingreso", "gasto", "penalidad", "dolor", "reproduccion"):
        assert total[k] > 0, k
    for reg in m.muertos:
        assert abs(contenido_segun_flujos(m.flujos[reg["id"]])) < 1e-9


def test_vida_en_w4_e_final_menos_e_inicial_es_la_suma_de_los_flujos():
    """Una vida corta en W4 con el cerebro por defecto: E_final - E_inicial es igual a la suma de
    los flujos, el balance neto incluye la penalidad y el daño, y el de antes de la auditoría era
    (ingreso - gasto) / vida."""
    d = _corta(W4)
    r = X.vida("lo", 100, d)
    F = r["flujos"]
    T = r["vida"]
    entra = F["pagos"] + F["ingreso"]
    sale = F["gasto"] + F["penalidad"] + F["dolor"] + F["recorte"] + F["reproduccion"]
    assert abs((r["contenido_final"] - F["inicial"]) - (entra - sale)) < 1e-9
    assert F["penalidad"] > 0
    assert abs(F["pagos"] - r["racion"]) < 1e-9
    assert abs(F["ingreso"] - r["ingreso_apuestas"]) < 1e-9
    assert r["balance_def"] == "neto"
    assert abs(r["balance_por_paso"] * T - (F["ingreso"] - F["gasto"] - F["penalidad"] - F["dolor"])) < 1e-9
    assert abs(r["balance_sin_penalidad_por_paso"] * T - (r["ingreso_apuestas"] - r["energia_total"])) < 1e-9
    assert r["balance_por_paso"] < r["balance_sin_penalidad_por_paso"]
    # el tramo después del destete
    F0 = r["flujos_destete"]
    assert F0 is not None and r["pasos_destete"] == T - d["crianza"]["pasos"]
    post = {k: F[k] - F0[k] for k in F}
    assert abs(post["pagos"]) < 1e-12                     # sin subsidio después de la crianza
    assert abs(r["balance_destete_por_paso"] * r["pasos_destete"]
               - (post["ingreso"] - post["gasto"] - post["penalidad"] - post["dolor"] - post["recorte"])) < 1e-9


def test_sin_penalidad_ni_amenazas_el_balance_nuevo_es_el_viejo():
    """En un mundo sin penalidad ni amenazas, el neto y el anterior difieren solo en el gasto que no
    se pudo pagar en el paso de la muerte."""
    d = _corta(W4, pasos=1500, crianza=500)
    d["mundo"] = dict(d["mundo"], costo_error_apuesta=0.0, amenaza=False)
    r = X.vida("c", 3, d)
    F = r["flujos"]
    assert F["penalidad"] == 0.0 and F["dolor"] == 0.0
    falta = r["energia_total"] - F["gasto"]                  # gasto sin pagar (solo al morir)
    assert falta >= -1e-12
    assert abs((r["balance_sin_penalidad_por_paso"] - r["balance_por_paso"]) * r["vida"] + falta) < 1e-9


def test_libro_de_un_mundo_guardado_sin_libro():
    """Un mundo guardado antes del libro (cachés de la fase 4b) arranca su libro al reanudar."""
    import pickle
    m = Mundo(config(), semilla=0)
    m.agregar_agente(Agente(semilla=0))
    for _ in range(30):
        m.paso()
    estado = m.__dict__.copy()
    del estado["flujos"]
    m2 = Mundo.__new__(Mundo)
    m2.__setstate__(estado)
    m3 = pickle.loads(pickle.dumps(m2))
    for _ in range(30):
        m3.paso()
    for i, a in m3.agentes.items():
        assert abs(a.vit.contenido_energia() - contenido_segun_flujos(m3.flujos[i])) < 1e-9
