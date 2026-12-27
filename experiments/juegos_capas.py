"""Con PRUEBA=sus, los mismos brazos sobre la red que explora (capas_juegos_sus_criterios.json).

La forma de las capas en los juegos, en el núcleo en Rust (README 6.37): ¿daña lo que el default ya hace? Criterios:
experiments/capas_juegos_criterios.json. Las tasas de la corteza son las que eligió la piloto de W4, una sola por brazo para todos los juegos.

  python experiments/juegos_capas.py medir [juego] | veredicto
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_capas import RAIZ, ic, importa  # noqa: E402

PRUEBA = os.environ.get("PRUEBA", "")
SAL = RAIZ / "results" / "capas" / ("juegos_sus" if PRUEBA == "sus" else "juegos")
CRIT = json.loads((Path(__file__).resolve().parent / f"capas_juegos_{'sus_' if PRUEBA == 'sus' else ''}criterios.json").read_text())
# la exploración corregida (README 6.35), que entra a la versión conjunta
EXPLORA = dict(explorar=1000.0, silencio=True, sustento=True)
BRAZOS = {"default": {}, "capv": {"retro": 0.0}, "cap": {"profundidad": {}}, "cap3": {"profundidad": {}, "ocultas": (24, 24, 24)}}
if PRUEBA == "sus":              # dos por dos: la vuelta y la exploración; y la forma entera sobre la que explora
    BRAZOS = {"default": {}, "vuelta": {"retro": 0.0}, "explora": EXPLORA, "ambas": {**EXPLORA, "retro": 0.0}, "explora_forma": {**EXPLORA, "profundidad": {}},
              # el crítico lee solo la entrada: la pieza que repone Acrobot sin explorar (diag_rasgos_capas.py)
              "critico": {"sin": ("rasgos_critico",)}, "vuelta_critico": {"retro": 0.0, "sin": ("rasgos_critico",)},
              "ambas_critico": {**EXPLORA, "retro": 0.0, "sin": ("rasgos_critico",)}}
TASA_DE = {"vuelta": "capv", "ambas": "capv", "explora_forma": "cap", "vuelta_critico": "capv", "ambas_critico": "capv"}           # el brazo de W4 que eligió la tasa


def cerebro(brazo, T):
    if brazo in ("default", "explora", "critico"):
        return dict(BRAZOS[brazo])
    return {**BRAZOS[brazo], "eta": T[TASA_DE.get(brazo, brazo)]}


def una(juego, k, s):
    """Una vida de juego en Rust, con los argumentos del cerebro k: sus medidas y el gasto por paso."""
    from bioelastic.mundo import nucleo
    pasos = CRIT["juegos"][juego]["pasos"]
    if juego == "pong":
        import exp_pong as XP
        from bioelastic.mundo.pong import ConfigPong
        fija = CRIT["juegos"]["pong"]["pasos_fija"]
        r = nucleo.vida("pong", s, pasos, cfg=replace(ConfigPong(), evolucion_desde=fija), serie=XP.VENTANA_SERIE, cerebro=k)
        rf = XP.recortar(r, fija)
        rf["eventos"] = [e[:2] for e in rf["eventos"]]
        m = {"nivel": float(XP.metricas_evolucion(r, fija).get("nivel_final", 0)), "tasa_final": XP.metricas(rf, corte=0.8)["resto"]["tasa_golpe"],
             "sesion": XP.metricas(XP.recortar(r, 10_000))["resto"]["largo_medio"]}
    else:
        r = nucleo.vida(juego, s, pasos, cerebro=k)
        E = r["episodios"]
        fin = [e[2] for e in E if e[1] > 0.8 * pasos] or [E[-1][2]]
        m = {"final": float(np.mean(fin)), "media": float(np.average([e[2] for e in E], weights=[e[1] - e[0] for e in E]))}
    return {"semilla": s, **m, "gasto": 1e-6 * r["spikes_por_paso"] + 4e-8 * r["sinapsis_por_paso"]}


def lote(juego, brazo, T, sem):
    f = SAL / f"{juego}_{brazo}_{sem[0]}_{sem[-1]}.json"
    if f.exists():
        return json.loads(f.read_text())
    out = [una(juego, cerebro(brazo, T), s) for s in sem]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(out))
    f.with_suffix(".tmp").replace(f)
    print("  ", juego, brazo, sem[0], {k: round(float(np.mean([x[k] for x in out])), 4) for k in out[0] if k != "semilla"}, flush=True)
    return out


def main(q, *cuales):
    T = json.loads((RAIZ / "results" / "mundo" / "necesidad_cap" / "tasas.json").read_text())
    V = {}
    for j, c in CRIT["juegos"].items():
        if cuales and j not in cuales:
            continue
        a, z = c["semillas"]
        D = {}
        for s in range(a, z + 1, 20):
            for b in BRAZOS:
                sem = list(range(s, min(s + 20, z + 1)))
                if q == "medir" or (SAL / f"{j}_{b}_{sem[0]}_{sem[-1]}.json").exists():
                    D.setdefault(b, {}).update({r["semilla"]: r for r in lote(j, b, T, sem)})
        if q != "veredicto" or len(D) < len(BRAZOS):
            continue
        for b in BRAZOS:
            print(f"{j:8s} {b:8s} n {len(D[b])}", {k: round(float(np.mean([r[k] for r in D[b].values()])), 4) for k in (*c["medidas"], *c["informadas"], "gasto")})
        def juzgar(nombre, k, f):
            s = sorted(set.intersection(*(set(v) for v in D.values())))
            x, y = f(lambda b: np.array([D[b][i][k] for i in s]) - c.get("piso", 0.0))   # desde el peor retorno posible: así el 10 % dice algo
            d, lo, hi = ic(x - y, CRIT["confianza"])
            grave = importa(x.mean(), y.mean()) if k in CRIT["proporciones"] else -d >= 0.1 * y.mean()
            r = "gana" if lo > 0 else "sin diferencia demostrada" if hi >= 0 else "daña" if grave else "pierde menos del margen"
            V[f"{j}: {nombre}, {k}"] = dict(n=len(s), dif=d, ic=[lo, hi], resultado=r)
            print(f"  {nombre}, {k}: {d:+.4g} [{lo:+.4g}, {hi:+.4g}]: {r}")
        for k in c["medidas"]:
            for a, b in CRIT.get("pares", [[x, "default"] for x in BRAZOS if x != "default"]):
                juzgar(f"{a} - {b}", k, lambda g, a=a, b=b: (g(a), g(b)))
            if PRUEBA == "sus":
                juzgar("interacción (ambas - explora) - (vuelta - default)", k, lambda g: (g("ambas") - g("explora"), g("vuelta") - g("default")))
    if q == "veredicto":
        SAL.mkdir(parents=True, exist_ok=True)
        (SAL / "veredicto.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    main(*sys.argv[1:])
