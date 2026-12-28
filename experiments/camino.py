"""Saber si va por buen camino: hasta dónde mira la red y qué hace con el primer éxito (README 6.40).
Criterios: experiments/camino_criterios.json. En el núcleo en Rust.

La medida es el éxito que se sostiene: de cada intento se mira si se logró, no el promedio del retorno.

  python experiments/camino.py probar MUNDO[,MUNDO] BRAZO[,BRAZO] 61000-61019      # piloto
  python experiments/camino.py medir | veredicto
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.update(BIOELASTIC_NUCLEO="1", OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PRUEBA="sus")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desafios_capas as D  # noqa: E402
import exp_necesaria as N  # noqa: E402
import exp_pong as XP  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402
from bioelastic.mundo.montana import ConfigMontana  # noqa: E402
from bioelastic.mundo.pong import ConfigPong  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
PRUEBA = os.environ.get("CAMINO", "camino")          # o «azar»: experiments/azar_criterios.json
SAL = RAIZ / "results" / PRUEBA
g = lambda **k: {"genes": k}  # noqa: E731
BRAZOS = {"default": {}, "g98": g(gamma=0.98), "g99": g(gamma=0.99), "g995": g(gamma=0.995), "g99l95": g(gamma=0.99, lam=0.95),
          "h1": {"horizonte": 1.0}, "h05": {"horizonte": 0.5}, "h2": {"horizonte": 2.0},
          "hc": {"horizonte": 1.0, "consecuencia": True}, "s": {"suerte": True}, "r10": {"rastro": 10.0}, "sr10": {"suerte": True, "rastro": 10.0},
          "g99s": {**g(gamma=0.99), "suerte": True}, "g99r10": {**g(gamma=0.99), "rastro": 10.0}, "g99sr10": {**g(gamma=0.99), "suerte": True, "rastro": 10.0},
          "g99r3": {**g(gamma=0.99), "rastro": 3.0}, "g99r30": {**g(gamma=0.99), "rastro": 30.0}, "g99c20": {**g(gamma=0.99), "recorte": 20.0},
          "g99sr30": {**g(gamma=0.99), "suerte": True, "rastro": 30.0},
          "hcsr": {"horizonte": 1.0, "consecuencia": True, "suerte": True, "rastro": 10.0},
          "hcsrm": {"horizonte": 1.0, "consecuencia": True, "suerte": True, "rastro": 10.0, "media": True},
          "hcsrb": {"horizonte": 1.0, "consecuencia": True, "suerte": True, "rastro": 10.0, "rastro_malo": True},
          "hcsrb3": {"horizonte": 1.0, "consecuencia": True, "suerte": True, "rastro": 3.0, "rastro_malo": True},
          "hcsr3": {"horizonte": 1.0, "consecuencia": True, "suerte": True, "rastro": 3.0},
          "hcr": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0},
          "hcrb": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "rastro_malo": True},
          **{f"hcrb_l{int(l * 100)}": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "rastro_malo": True, "rastro_lam": l} for l in (0.8, 0.9, 0.95)},
          "hcrb3": {"horizonte": 1.0, "consecuencia": True, "rastro": 3.0, "rastro_malo": True},
          "hcrb20": {"horizonte": 1.0, "consecuencia": True, "rastro": 20.0, "rastro_malo": True},
          "hcrbm": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "rastro_malo": True, "media": True},
          **{f"hcrbp{int(100 * x)}": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "rastro_malo": True, "pulso": x} for x in (0.1, 0.2, 0.4)},
          **{f"hcrbp20{q[0]}": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "rastro_malo": True, "pulso": 0.2, "pulso_por": q} for q in ("fallo", "ambos", "margen")},
          "p20": {"pulso": 0.2}, "p20f": {"pulso": 0.2, "pulso_por": "fallo"},
          "hcrp20": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "pulso": 0.2},
          "hcrp20f": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "pulso": 0.2, "pulso_por": "fallo"},
          "hcrb30": {"horizonte": 1.0, "consecuencia": True, "rastro": 30.0, "rastro_malo": True},
          "g995rb": {**g(gamma=0.995), "rastro": 10.0, "rastro_malo": True},
          "hcs": {"horizonte": 1.0, "consecuencia": True, "suerte": True},
          "hcm": {"horizonte": 1.0, "consecuencia": True, "media": True}, "m": {"media": True}, "g99m": {**g(gamma=0.99), "media": True},
          "g99srm": {**g(gamma=0.99), "suerte": True, "rastro": 10.0, "media": True}, "g995sr10": {**g(gamma=0.995), "suerte": True, "rastro": 10.0}}
PASOS = {"montana": 100_000, "montana4": 400_000, "acrobot": 200_000, "carro": 50_000, "carro_largo": 200_000, "atrapar": 50_000, "pong": 150_000}


def logrados(mundo, s, k):
    """(t, logrado) de cada intento, y lo que la vida informa aparte. En Pong, cada pelota que llega; en CartPole, llegar en pie al final."""
    if mundo in ("pong", "pong_fija"):
        r = nucleo.vida("pong", s, PASOS["pong"] if mundo == "pong" else 50_000, cfg=replace(ConfigPong(), evolucion_desde=50_000), serie=XP.VENTANA_SERIE, cerebro=k, examen_final=10_000)
        ev = [e for e in r["eventos"] if e[0] <= 50_000]
        sabe = [e[1] == 1 for e in r["examen"]["eventos"]]
        return np.array([e[0] for e in ev]), np.array([e[1] == 1 for e in ev]), r, {"sabe": float(np.mean(sabe)) if sabe else 0.0} | ({"nivel": float(XP.metricas_evolucion(r, 50_000).get("nivel_final", 0))} if mundo == "pong" else {})
    cfg = {"montana4": ConfigMontana(lentitud=4)}.get(mundo) if mundo == "montana4" else None
    r = nucleo.vida(mundo.rstrip("4").removesuffix("_largo"), s, PASOS[mundo], cfg=cfg, cerebro=k, examen_final=PASOS[mundo] // 5)
    E = r["episodios"]
    ok = {"montana": lambda e: e[4], "montana4": lambda e: e[4], "acrobot": lambda e: e[4], "carro": lambda e: not e[4], "carro_largo": lambda e: not e[4], "atrapar": lambda e: e[2] > 0}[mundo]
    fin = [e[2] for e in E if e[1] > 0.8 * PASOS[mundo]] or [E[-1][2]]
    return np.array([e[1] for e in E]), np.array([bool(ok(e)) for e in E]), r, {"sabe": float(np.mean([bool(ok(e)) for e in r["examen"]["episodios"]])), "retorno": float(np.mean(fin))}


def sostenido(t, ok, T, n):
    """primer: pasos al primer éxito. siguientes: los 10 intentos tras el primero. domina: pasos hasta n intentos seguidos con 95 % logrados.
    tras_dominar: lo logrado desde ahí. final: lo logrado en el último quinto. siempre: si final llega al 95 %."""
    p = int(ok.argmax()) if ok.any() else None
    c = np.convolve(ok, np.ones(n), "valid") / n if len(ok) >= n else np.zeros(0)
    d = int((c >= 0.95).argmax()) + n if (c >= 0.95).any() else None
    media = lambda x: float(x.mean()) if len(x) else float("nan")  # noqa: E731
    fin = media(ok[t > 0.8 * T])
    return {"primer": float(t[p]) if p is not None else float(T), "siguientes": media(ok[p + 1:p + 11]) if p is not None else 0.0,
            "domina": float(t[d - 1]) if d is not None else float(T), "dominan": float(d is not None), "tras_dominar": media(ok[d:]) if d is not None else float("nan"),
            "final": fin, "siempre": float(fin >= 0.95)}


def una(mundo, k, s):
    if mundo == "w4":
        return {a: b for a, b in N.medidas("w4", N.vida_w4(k, s)).items()}
    if mundo in ("secuencia", "calle"):
        D.X.CONDICIONES["_camino"] = k
        return D.una(mundo, D.X.vivir_nucleo(mundo, "_camino", s), D.X.criterios())
    mundo = mundo.removesuffix("_partes")
    t, ok, r, otras = logrados(mundo, s, k)
    T = 50_000 if mundo.startswith("pong") else PASOS[mundo]
    return {**sostenido(t, ok, T, {"pong": 100, "pong_fija": 100, "atrapar": 100}.get(mundo, 20)), **otras,
            "gasto": 1e-6 * r["spikes_por_paso"] + 4e-8 * r["sinapsis_por_paso"]}


def lote(mundo, brazo, sem, carpeta="piloto"):
    f = SAL / carpeta / mundo / f"{brazo}_{sem[0]}_{sem[-1]}.json"
    if not f.exists():
        R = [{"semilla": s, **una(mundo, BRAZOS[brazo], s)} for s in sem]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.with_suffix(".tmp").write_text(json.dumps(R))
        f.with_suffix(".tmp").replace(f)
    R = json.loads(f.read_text())
    print(f"{mundo:9s} {brazo:8s} n {len(R)}", {k: float(f"{np.nanmean([r[k] for r in R]):.4g}") for k in R[0] if k != "semilla"}, flush=True)
    return R


def criterios() -> dict:
    return json.loads((Path(__file__).resolve().parent / f"{PRUEBA}_criterios.json").read_text())


def medir(*mundos):
    C = criterios()
    BRAZOS.update(C["brazos"])
    for m in mundos or C["mundos"]:
        q = C["mundos"][m]
        for s in range(q["semillas"][0], q["semillas"][1] + 1, q["lote"]):
            for b in q["brazos"]:
                lote(m, b, list(range(s, s + q["lote"])), "med")


def veredicto():
    C, V = criterios(), {}
    for m, q in C["mundos"].items():
        R = {b: {r["semilla"]: r for f in (SAL / "med" / m).glob(f"{b}_7*.json") for r in json.loads(f.read_text())} for b in q["brazos"]}
        s = sorted(set.intersection(*(set(v) for v in R.values())))
        if len(s) < q["semillas"][1] - q["semillas"][0] + 1:
            print(m, "incompleto:", len(s))
            continue
        ks = [k for k in R["default"][s[0]] if k != "semilla"]
        for b in R:
            print(f"{m:9s} {b:16s} n {len(s)}", {k: float(f"{np.nanmean([R[b][i][k] for i in s]):.4g}") for k in ks})
        for a, b in [("candidata", x) for x in R if x != "candidata" and "candidata" in R] + [(x, "default") for x in R if x not in ("default", "candidata")]:
            for k in C["medidas"].get(m, C["medidas"]["juegos"]):
                x, y = (np.array([R[z][i][k] for i in s], float) for z in (a, b))
                signo = -1 if k in C["medidas"]["menos_es_mejor"] else 1
                j = N.juzgar(signo * x, signo * y, 0.1 * abs(float(np.nanmean(y))) or 0.1, C["confianza"])
                V[f"{m}: {a} - {b}, {k}"] = j
                print(f"   {a} - {b}, {k}: mejora {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}]{' GANA' if j['ic'][0] > 0 else ' PIERDE' if j['ic'][1] < 0 else ''}")
    (SAL / "med" / "veredicto.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "probar":
        a, z = map(int, sys.argv[4].split("-"))
        for m in sys.argv[2].split(","):
            for b in sys.argv[3].split(","):
                lote(m, b, list(range(a, z + 1)), sys.argv[5] if len(sys.argv) > 5 else "piloto")
    elif sys.argv[1] == "medir":
        medir(*sys.argv[2:])
    else:
        veredicto()
