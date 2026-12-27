"""Diagnóstico descriptivo del sueño de episodios en los juegos (README, décima prueba de la etapa 5).

Con las 5 semillas del examen que ya se habían visto (7000 a 7004), mira cuánto duerme la red en Pong y
en Breakout, en qué momento, y qué guarda y repasa el hipocampo. En los juegos la «clase» de un episodio
es el símbolo siguiente que la corteza anticipa. Repite además la vida con variantes:

  default     sin sueño
  candidato   la configuración del examen (experiments/examen_sueno_episodios.json)
  solo_sonda  sondas sin sueño (theta_on infinito): el costo de sondearse y la divergencia de la vida
  sin_ensenar duerme igual, pero los repasos no cambian la corteza: aísla el tiempo y la energía
  otra_sonda  sondas sin sueño con otro reloj (n_sonda 90): otra perturbación mínima de la misma vida
  sonda_gratis sondas sin sueño y sin cobrarlas: si la vida es la del default, la sonda solo pesa por su energía

Después del veredicto de la enmienda 2 (el nivel final de Pong que evoluciona baja), las mismas
variantes en las semillas piloto 100 a 119 separan la causa: solo_sonda - default es la sonda;
sin_ensenar - solo_sonda, el tiempo dormida; candidato - sin_ensenar, el repaso. `resumen` las compara.

Confirmación, en semillas piloto nuevas (120 a 139), con la lectura escrita antes de correr. En las
primeras 20, solo_sonda queda debajo del default (-0.80, IC [-1.57, -0.03]), una de cuatro comparaciones, y
ni dormir ni repasar restan. La hipótesis es que el daño viene de la energía que se cobra:
  candidato_gratis  el candidato completo, con las sondas y el sueño sin cobrar
  sonda_x3          sondas sin sueño, cobradas tres veces
Se lee: el costo es la causa si sonda_x3 - default queda debajo de 0 (IC 95 %) y candidato_gratis no queda
debajo del default. Si sonda_x3 no se separa de 0, el costo no queda demostrado como causa.

Uso: python experiments/diag_sueno_juegos.py <pong|breakout> <variantes> <semillas> <pasos>
     python experiments/diag_sueno_juegos.py resumen <semillas> <pasos>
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
    cobrar_sonda = 1                 # cuántas veces se cobra la sonda
    cobrar_sueno = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        Testigo.ultimo = self
        self.reg = dict(t=0, dormido=[], E=[], valido=[], repasos=collections.Counter())
        self.exp = collections.defaultdict(collections.Counter)
        self.fase = {}

    def _error_sonda(self, X, y):
        spk = self._spk
        err = super()._error_sonda(X, y)
        self._spk = spk + self.cobrar_sonda * (self._spk - spk)
        return err

    def resultado(self, simbolo, valido, necesidad, E=None):
        self.reg["t"] += 1
        if E is not None:
            f = "evolucion" if self.reg["t"] > 50000 else "fija"
            e = self.fase.setdefault(f, [0, 0.0, 0])
            e[0] += 1
            e[1] += float(E)
            e[2] += int(self._hambre(E) > 0.0)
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
        spk, syn = self._spk, self._syn
        super()._dormir_paso()
        if not self.cobrar_sueno:
            self._spk, self._syn = spk, syn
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
    if var in ("solo_sonda", "sonda_gratis", "sonda_x3"):
        cer["sueno"]["theta_on"] = 1e9
    if var == "otra_sonda":
        cer["sueno"].update(theta_on=1e9, n_sonda=90)
    Testigo.ensenar = var != "sin_ensenar"
    Testigo.cobrar_sonda = {"sonda_gratis": 0, "candidato_gratis": 0, "sonda_x3": 3}.get(var, 1)
    Testigo.cobrar_sueno = var != "candidato_gratis"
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
    out["fases"] = {f: {"E_media": e[1] / e[0], "con_hambre": e[2] / e[0]} for f, e in c.fase.items()}
    if c.hip is not None:
        d = np.array(c.reg["dormido"])
        out["sueno"] = {"pasos_dormido": len(d), "fraccion": len(d) / pasos, "alarmas": c.cuenta["alarmas"],
                        "repasos": c.cuenta["repasos"],
                        "en_evolucion": int((d > 50000).sum()),
                        "por_quinto_de_vida": np.histogram(d, bins=5, range=(0, pasos))[0].tolist(),
                        "primeros": d[:5].tolist(), "E_media": float(np.mean(c.reg["E"])) if len(d) else None,
                        "con_entrada_valida": float(np.mean(c.reg["valido"])) if len(d) else None,
                        "anticipa_error": c.error, "energia_sonda_spk": c.cuenta["spk_sonda"],
                        "spk_sueno": c.cuenta["spk_sueno"], "spk_aprender": c.cuenta["spk_aprender"]}
        out["memoria"] = memoria(c)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f"{juego}_{var}_s{s}_{pasos}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


PARES = {"piloto": (("solo_sonda", "default"), ("sin_ensenar", "solo_sonda"), ("candidato", "sin_ensenar"),
                    ("candidato", "default")),
         "confirmacion": (("sonda_x3", "default"), ("candidato_gratis", "default"), ("candidato", "default"),
                          ("candidato", "candidato_gratis"))}


def resumen(a: int, b: int, pasos: int):
    from scipy import stats
    D = {}
    nombre = "confirmacion" if a >= 120 else "piloto"
    for v in dict.fromkeys(x for par in PARES[nombre] for x in par):
        for s in range(a, b + 1):
            f = SALIDA / f"pong_{v}_s{s}_{pasos}.json"
            if f.exists():
                D.setdefault(v, {})[s] = json.loads(f.read_text())
    ss = sorted(set.intersection(*(set(x) for x in D.values())))
    out = {"semillas": ss, "medias": {}, "diferencias": {}}
    for v, x in D.items():
        out["medias"][v] = {m: float(np.mean([x[s][m] for s in ss])) for m in ("sesion", "vida", "nivel")}
        out["medias"][v]["E_evolucion"] = float(np.mean([x[s]["fases"]["evolucion"]["E_media"] for s in ss]))
        out["medias"][v]["hambre_evolucion"] = float(np.mean([x[s]["fases"]["evolucion"]["con_hambre"] for s in ss]))
        if v != "default":
            out["medias"][v]["pasos_dormido"] = float(np.mean([x[s]["sueno"]["pasos_dormido"] for s in ss]))
            out["medias"][v]["vidas_que_duermen"] = int(sum(x[s]["sueno"]["pasos_dormido"] > 0 for s in ss))
    for p, q in PARES[nombre]:
        d = np.array([D[p][s]["nivel"] - D[q][s]["nivel"] for s in ss], float)
        h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        out["diferencias"][f"{p} - {q}"] = {"nivel": float(d.mean()), "ic95": [d.mean() - h, d.mean() + h],
                                            "por_semilla": d.tolist()}
    (SALIDA / f"resumen_{nombre}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "resumen":
        a, b = sys.argv[2].split("-")
        resumen(int(a), int(b), int(sys.argv[3]))
        sys.exit()
    juego, vs, ss, pasos = sys.argv[1], sys.argv[2].split(","), sys.argv[3], int(sys.argv[4])
    a, b = (ss.split("-") + [ss])[:2] if "-" in ss else (ss, ss)
    for s in range(int(a), int(b) + 1):
        for v in vs:
            r = correr(juego, v, s, pasos)
            print(json.dumps({k: x for k, x in r.items() if k != "tasas"}, default=lambda x: round(float(x), 4)), flush=True)
            if "tasas" in r:
                print("  tasas", r["tasas"][:20])
