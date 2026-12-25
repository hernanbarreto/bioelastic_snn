"""Diagnóstico descriptivo del sueño de episodios en los juegos (README, décima prueba de la etapa 5).

Con las 5 semillas del examen que ya se habían visto (7000 a 7004), mira cuánto duerme la red en Pong y
en Breakout, en qué momento, y qué guarda y repasa el hipocampo. En los juegos la «clase» de un episodio
es el símbolo siguiente que la corteza anticipa. Repite además la vida con variantes:

  default     sin sueño
  candidato   la configuración del examen (experiments/examen_sueno_episodios.json)
  solo_sonda  sondas sin sueño (theta_on infinito): el costo de sondearse y la divergencia de la vida
  sin_ensenar duerme igual, pero los repasos no cambian la corteza: aísla el tiempo y la energía
  otra_sonda  sondas sin sueño con otro reloj (n_sonda 90): otra perturbación mínima de la misma vida

Uso: python experiments/diag_sueno_juegos.py <pong|breakout> <variantes> <semillas> <pasos>
Resultados en results/examen/diag_sueno_juegos/. No cambia criterios ni decide nada.
"""
from __future__ import annotations

import collections
import copy
import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import bioelastic.mundo.cerebro as C  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

SALIDA = RAIZ / "results" / "examen" / "diag_sueno_juegos"
CFG = json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["cerebro"]


class Testigo(C.CerebroTasas):
    """El mismo cerebro, con registro. No consume azar ni cambia la dinámica, salvo `ensenar` False."""
    ultimo = None
    ensenar = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        Testigo.ultimo = self
        self.reg = dict(t=0, dormido=[], E=[], valido=[], repasos=collections.Counter())
        self.exp = collections.defaultdict(collections.Counter)

    def resultado(self, simbolo, valido, necesidad, E=None):
        self.reg["t"] += 1
        antes = self.cuenta["pasos_dormido"]
        if self.hip is not None and valido and self._x_prev is not None and self.pendientes == 0:
            self.exp[np.rint(self._x_prev * 255).astype(np.uint8).tobytes()][int(simbolo)] += 1
        super().resultado(simbolo, valido, necesidad, E)
        if self.cuenta["pasos_dormido"] > antes:
            self.reg["dormido"].append(self.reg["t"])
            self.reg["E"].append(float(E))
            self.reg["valido"].append(bool(valido))

    def _dormir_paso(self):
        W = None if self.ensenar else (copy.deepcopy(self.red.W), copy.deepcopy(self.red.b))
        super()._dormir_paso()
        if W is not None:
            self.red.W, self.red.b = W


def memoria(cer) -> dict:
    """Qué guarda el hipocampo al final: por episodio válido, su clase contra lo que esa misma entrada
    trajo en toda la vida."""
    h = cer.hip
    V = [e for L in h.episodios.values() for e in L if not e.refutado]
    may, frec, amb = [], [], []
    for e in V:
        k = cer.exp.get(e.x.tobytes())
        if not k:
            continue
        n = sum(k.values())
        may.append(k.most_common(1)[0][0] == e.y)
        frec.append(k[e.y] / n)
        amb.append(1 - k.most_common(1)[0][1] / n)
    tot = sum(sum(k.values()) for k in cer.exp.values())
    techo = sum(k.most_common(1)[0][1] for k in cer.exp.values()) / max(tot, 1)
    return {"episodios": h.n_episodios(), "validos": len(V), "confirmados": h.confirmados, "refutados": h.refutados,
            "entradas_distintas": len(cer.exp), "contextos": h.contexto + 1,
            "clase_guardada_es_la_mayoritaria": float(np.mean(may)) if may else None,
            "frecuencia_real_de_la_clase_guardada": float(np.mean(frec)) if frec else None,
            "ambiguedad_de_las_entradas_guardadas": float(np.mean(amb)) if amb else None,
            "techo_de_anticipacion_con_esta_entrada": float(techo)}


def correr(juego: str, var: str, s: int, pasos: int) -> dict:
    import exp_bateria as XB
    import exp_pong as XP
    import bioelastic.mundo.juegos as J
    import bioelastic.mundo.pong as P
    J.CerebroTasas = P.CerebroTasas = Testigo
    cer = copy.deepcopy(CFG)
    if var == "solo_sonda":
        cer["sueno"]["theta_on"] = 1e9
    if var == "otra_sonda":
        cer["sueno"].update(theta_on=1e9, n_sonda=90)
    Testigo.ensenar = var != "sin_ensenar"
    ver = "default" if var == "default" else f"diag_{var}"
    if var != "default":
        VERSIONES[ver] = cer
    if juego == "pong":
        crit = json.loads((RAIZ / "experiments" / "pong_criterios.json").read_text())
        r = XP.una_vida(ver, s, pasos, crit["pasos_sesion"], False, desde=50000, fija=50000)
        out = {"sesion": r["sesion"]["resto"]["largo_medio"], "vida": r["vida"]["resto"]["tasa_golpe"],
               "nivel": r["evolucion"].get("nivel_final"), "tasas": [round(x, 2) for x in r["tasas_todas"]]}
    else:
        r = XB.una_vida("breakout", ver, s, pasos)
        out = {"final": XB.metricas_vida("breakout", r, XB._criterios())["final"], "E_final": r["E_final"]}
    c = Testigo.ultimo
    out.update(juego=juego, variante=var, semilla=s, pasos=pasos)
    if c.hip is not None:
        d = np.array(c.reg["dormido"])
        out["sueno"] = {"pasos_dormido": len(d), "fraccion": len(d) / pasos, "alarmas": c.cuenta["alarmas"],
                        "repasos": c.cuenta["repasos"],
                        "por_quinto_de_vida": np.histogram(d, bins=5, range=(0, pasos))[0].tolist(),
                        "primeros": d[:5].tolist(), "E_media": float(np.mean(c.reg["E"])) if len(d) else None,
                        "con_entrada_valida": float(np.mean(c.reg["valido"])) if len(d) else None,
                        "anticipa_error": c.error, "energia_sonda_spk": c.cuenta["spk_sonda"],
                        "spk_sueno": c.cuenta["spk_sueno"], "spk_aprender": c.cuenta["spk_aprender"]}
        out["memoria"] = memoria(c)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f"{juego}_{var}_s{s}_{pasos}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    juego, vs, ss, pasos = sys.argv[1], sys.argv[2].split(","), sys.argv[3], int(sys.argv[4])
    a, b = (ss.split("-") + [ss])[:2] if "-" in ss else (ss, ss)
    for s in range(int(a), int(b) + 1):
        for v in vs:
            r = correr(juego, v, s, pasos)
            print(json.dumps({k: x for k, x in r.items() if k != "tasas"}, default=lambda x: round(float(x), 4)), flush=True)
            if "tasas" in r:
                print("  tasas", r["tasas"][:20])
