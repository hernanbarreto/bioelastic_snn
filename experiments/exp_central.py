"""Cuatro mediciones sobre la 0.7.0 pedidas por revisores externos: la idea central, el precio de la energía y la vuelta. Las redes externas van en exp_rivales.py.

    exp_central.py correr <parte> <mundo>[,<mundo>...] [desde hasta] | leer <parte> [mundo,...] | veredicto [brazo] | piloto <parte> <mundo> a b [brazo,...]

Partes: idea (experiments/idea_central_criterios.json), precio (precio_energia_criterios.json), vuelta (vuelta_criterios.json). Con BIOELASTIC_NUCLEO=1.
Una vida por archivo, en results/<carpeta>/<mundo>/<brazo>/s<semilla>.json; retoma. Solo se lee la tanda completa. La red es la 0.7.0 escrita entera (hr_todo).
"""
from __future__ import annotations

import json
import sys
import time

import exp_version07 as V  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np

A, EN, X = V.A, V.EN, V.X
RAIZ = X.RAIZ
BASE = X.CONDICIONES["hr_todo"]
SIN_RAMAS = {**{k: v for k, v in BASE.items() if k != "ramas"}, "suficiencia": None, "ramas": 0, "marco_rama": False}
VUELTA = {"columna": 0.0, "olvido": 0.0}
BRAZOS = {
    # la idea central
    "vigente": {},
    "abierta": {"compuerta": "siempre", "cierre": "nunca"},              # aprende en cada paso de la vida; las ramas siguen
    "corteza": {"compuerta": "siempre"},                                 # sin compuerta de necesidad; en reposo, quieta
    "critico": {"cierre": "critico"},                                    # aprende 4 000 pasos y nunca más
    # la vuelta
    "opuesta": {"retro": None, "profundidad": {**VUELTA, "opuesta": True}},
    "grande": {"retro": None, "profundidad": {**VUELTA, "escala": 3.0}},
    "desigual": {"retro": None, "profundidad": {**VUELTA, "desigual": 1.0}},
    "contraria": {"retro": None, "profundidad": {**VUELTA, "desigual": 2.0}},
    "pierde": {"retro": None, "profundidad": {**VUELTA, "pierde": 0.5}},
    "fija": {"retro": None},
}
for _b, _k in BRAZOS.items():                                            # el parecido entre lo que sube y lo que baja se anota cada 1 000 pasos; no cambia la vida
    X.CONDICIONES["c_" + _b] = {**BASE, **_k, "mide_vuelta": 1000}
X.CONDICIONES["c_unica"] = {**SIN_RAMAS, "compuerta": "siempre"}         # siempre abierta y un solo juego de pesos: ninguna rama guarda nada
PRECIOS = {"precio_medio": (0.5, 0.5), "precio_1_25": (1.25, 1.25), "precio_1_5": (1.5, 1.5), "precio_doble": (2.0, 2.0), "precio_x4": (4.0, 4.0), "spike_doble": (2.0, 1.0), "sinapsis_doble": (1.0, 2.0)}
PARTES = {"idea": "idea_central", "precio": "precio_energia", "vuelta": "vuelta"}
GUIONES = (*V.GUIONES, V.VUELVE)


def criterios(parte: str) -> dict:
    return json.loads((RAIZ / "experiments" / f"{PARTES[parte]}_criterios.json").read_text())


def guiones(m: str) -> dict:
    """Los de cada mundo, con el examen corregido: la copia congelada sigue anotando qué líneas se encienden juntas (examen_percibe_criterios.json)."""
    K = V.criterios(m)
    K["guiones"][m] = {**K["guiones"][m], "examen_anota": True}
    return K


def vida_w4(k: dict, s: int, precio=(1.0, 1.0)) -> dict:
    """W4 con el spike y la sinapsis a otro precio. Lo sabe el mundo, que cobra, y la red, que descuenta de lo que cobra lo que gastó."""
    import exp_necesidad as XN
    N = V.A.J.N
    k = X.con_cuerpo(k, "w4")
    ps, py = N.P_SPK * precio[0], N.P_SYN * precio[1]
    if precio != (1.0, 1.0):
        k["precios"] = (0.0004, ps, py)
    d = N.EX.condicion_w4({"cerebro": k}, "central_w4")
    if d["mundo"].get("por_spike", N.P_SPK) != N.P_SPK or d["mundo"].get("por_sinapsis", N.P_SYN) != N.P_SYN:
        raise RuntimeError("W4 no cobra el precio que se supone")
    d["mundo"].update(por_spike=ps, por_sinapsis=py)
    from bioelastic.mundo import nucleo
    visto, de_antes = [], nucleo.vidas_w4
    nucleo.vidas_w4 = lambda *a, **q: visto.extend(de_antes(*a, **q)) or visto[-1:]
    try:
        r = XN.vida("central_w4", s, d)
    finally:
        nucleo.vidas_w4 = de_antes
    t = r["acierto_por_tipo"]
    v = float(r["vida"])
    return {"vida": v, "anticipacion": r["pred_real_acierto"], "reglas_nuevas": t.get("nueva") if t and t.get("n_nueva", 0) >= 200 else float("nan"),
            "vuelve_regla": t.get("vuelve", float("nan")) if t else float("nan"),
            "gasto": (ps * r["spikes"] + py * r["sinapsis"]) / v, "spikes": r["spikes"] / v, "sinapsis": r["sinapsis"] / v, "aprender": r["energia_aprender_por_paso"],
            "muere": float(v < 30_000), "muere_temprano": float(v < 10_000), "causa": r["causa"],
            **({"vuelta": visto[0]["vuelta"]} if visto and visto[0].get("vuelta") else {})}


def vida_juego(m: str, k: dict, s: int) -> dict:
    """La de exp_conjunta, y además lo que gastó en aprender por paso y la parte de la vida en reposo."""
    from bioelastic.mundo import nucleo
    visto, de_antes = [], nucleo.vida
    nucleo.vida = lambda *a, **q: visto.append(de_antes(*a, **q)) or visto[-1]
    try:
        d = A.J.vida_juego(m, X.con_cuerpo(k, m), s)
    finally:
        nucleo.vida = de_antes
    r = visto[0]
    c = r["cuenta"]
    syn = c["syn_red"] + c["syn_lectura"] + c["syn_lateral"] + c.get("syn_ramas", 0.0)
    return {**d, "aprender": (X.P_SPK * c["spk_aprender"] + X.P_SYN * syn) / r["pasos"], "reposo": c.get("pasos_sabe", 0.0) / r["pasos"],
            **({"vuelta": r["vuelta"]} if r.get("vuelta") else {})}


def vida(m: str, b: str, s: int) -> dict:
    if m == "w4":
        return vida_w4(BASE if b in PRECIOS else X.CONDICIONES["c_" + b], s, PRECIOS.get(b, (1.0, 1.0)))
    if m in GUIONES:
        r = X.vivir_motor(m, "c_" + b, s, guiones(m))
        for f in r["fases"]:
            f.pop("t_fallos", None)
        return r
    return vida_juego(m, X.CONDICIONES["c_" + b], s)


def cuantas(w: dict, b: str, S) -> list:
    """Las semillas de ese brazo: las primeras, si el mundo dice que lleva menos."""
    return list(S)[:w.get("menos", {}).get(b, len(S))]


def correr(parte: str, m: str, S, B, sal, w: dict | None = None) -> None:
    for s in S:
        for b in B:
            if w and s not in cuantas(w, b, range(*w["semillas"])):
                continue
            f = sal / m / b / f"s{s}.json"
            if not f.exists():
                t = time.time()
                EN._guardar(f, vida(m, b, s))
                print(parte, m, b, s, f"{time.time() - t:.1f}s", flush=True)


def medidas(m: str, V_: dict) -> dict:
    """medida: ({semilla: valor}, signo, si es una proporción)."""
    if m in GUIONES:
        out = V.medidas(m, V_)
        if m == V.VUELVE:
            K = guiones(m)
            out["domina"] = ({s: float(sum(X.hasta_dominar(f, K) for f in r["fases"])) for s, r in V_.items()}, -1, False)
        out["aprender"] = ({s: sum(f["energia_aprender"] for f in r["fases"]) / r["pasos"] for s, r in V_.items()}, -1, False)
        out["reposo"] = ({s: sum(f["reposo"] for f in r["fases"]) / r["pasos"] for s, r in V_.items()}, 1, False)
        return out
    baja = V.MENOS | {"aprender", "spikes", "sinapsis"}
    ks = [k for k, v in next(iter(V_.values())).items() if isinstance(v, (int, float))]
    return {k: ({s: float(r[k]) for s, r in V_.items()}, -1 if k in baja else 1, k in V.PROPORCION or k.startswith("sabe") or k in ("anticipacion", "reglas_nuevas")) for k in ks}


def ic_mcnemar(x, y, conf: float = 0.975) -> dict:
    """La diferencia de dos proporciones apareadas, en puntos, y cuántas vidas cambian de cada lado."""
    from scipy.stats import binomtest
    x, y = np.asarray(x) > 0, np.asarray(y) > 0
    i, j = int((x & ~y).sum()), int((y & ~x).sum())
    return {"solo_a": i, "solo_b": j, "p": float(binomtest(i, i + j).pvalue) if i + j else 1.0, "ic": X.ic(x.astype(float) - y, conf)}


def donde(sal, m: str, b: str):
    """La vigente se corre una sola vez, con la idea central; las otras partes la leen de ahí."""
    return (RAIZ / "results" / PARTES["idea"] if b == "vigente" and sal.name != "piloto" else sal) / m / b


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def angulos(V_: dict) -> dict:
    """En grados, entre lo que sube y lo que baja, por capa: al nacer, a los 4 000 pasos, a la mitad y al final de la vida, y la diferencia final menos nacer."""
    g = lambda c: float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))  # noqa: E731
    L = [r["vuelta"] for r in V_.values() if r.get("vuelta")]
    out = {}
    for c in range(len(L[0][0][1])) if L else ():
        A = np.array([[g(v[0][1][c]), g(v[min(4, len(v) - 1)][1][c]), g(v[len(v) // 2][1][c]), g(v[-1][1][c])] for v in L])
        out[f"capa {c + 1} con {c + 2}"] = {**{q: {"media": float(x.mean()), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90))} for q, x in zip(("nacer", "4000", "mitad", "final"), A.T)},
                                            "final_menos_nacer": X.ic(A[:, 3] - A[:, 0]), "n": len(A)}
    return out


def leer(parte: str, m: str, S, pares, sal, escribir: bool = True, w: dict | None = None) -> dict:
    B, w = list(dict.fromkeys(b for p in pares for b in p)), w or {}
    D = {b: {s: json.loads(f.read_text()) for s in cuantas(w, b, S) if (f := donde(sal, m, b) / f"s{s}.json").exists()} for b in B}
    if any(len(v) < len(cuantas(w, b, S)) for b, v in D.items()):
        raise SystemExit(f"{m}: falta completar la tanda {[(b, len(v), len(cuantas(w, b, S))) for b, v in D.items()]}")
    M, out = {b: medidas(m, v) for b, v in D.items()}, {"n": len(S), "media": {}, "pares": {}}
    for b in B:
        out["media"][b] = {k: float(np.nanmean(list(v[0].values()))) for k, v in M[b].items()}
    out["angulos"] = {b: z for b in B if (z := angulos(D[b]))}
    for b, z in out["angulos"].items():
        for c, q in z.items():
            print(f"   ángulo {b:10s} {c}: " + ", ".join(f"{k} {q[k]['media']:.1f} [{q[k]['p10']:.0f}, {q[k]['p90']:.0f}]" for k in ("nacer", "4000", "mitad", "final"))
                  + f"; final menos nacer [{q['final_menos_nacer'][0]:+.1f}, {q['final_menos_nacer'][1]:+.1f}]")
    if m == "w4":
        out["sobreviven"] = {}
        for b in B:
            k, n = sum(r["muere"] == 0 for r in D[b].values()), len(D[b])
            causas = [r["causa"] for r in D[b].values() if r["muere"]]
            out["sobreviven"][b] = {"de": n, "sobreviven": k / n, "wilson95": wilson(k, n), "causas": {str(c): causas.count(c) for c in set(causas)}}
            print(f"   {b}: sobreviven {k} de {n}, {100 * k / n:.1f} % {[round(100 * x, 1) for x in wilson(k, n)]}", out["sobreviven"][b]["causas"])
    for a, b in pares:
        q = out["pares"][f"{a} contra {b}"] = {}
        for k, (x, signo, prop) in M[a].items():
            if k not in M[b]:
                continue
            y = M[b][k][0]
            Z = [s for s in S if s in x and s in y and np.isfinite(x[s]) and np.isfinite(y[s])]
            if len(Z) > 2:
                q[k] = X.comparar([x[s] for s in Z], [y[s] for s in Z], signo, techo=prop)
                if k.startswith("muere"):
                    q[k]["apareadas"] = ic_mcnemar([x[s] for s in Z], [y[s] for s in Z])
        print(f"## {m}, {min(len(D[a]), len(D[b]))} vidas: {a} contra {b} (mejora: positivo, {a} es mejor)")
        for k, v in q.items():
            print(f"   {k:34s} {v['pieza']:12.5g} {v['default']:12.5g}  {v['mejora']:+.4g} [{v['ic'][0]:+.4g}, {v['ic'][1]:+.4g}] {v['estado']}")
    if escribir:
        EN._guardar(sal / f"informe_{m}.json", out)
    return out


PREGUNTAS = {
    "aprende mejor": {"secuencia": ("domina", "visitas"), V.VUELVE: ("domina",), "carro": ("domina", "acierto_final", "retorno"), "atrapar": ("domina", "acierto_final", "retorno"),
                      "w4": ("anticipacion", "reglas_nuevas")},
    "olvida menos": {"secuencia": ("sabe_al_final_carro", "sabe_al_final_bajo", "sabe_al_final_alto", "visitas_carro"),
                     V.VUELVE: ("volver_40", "sabe_al_final_atrapar mudo", "sabe_al_final_atrapar espejo mudo", "sabe_al_final_pong' mudo")},
    "gasta menos": {**{m: ("aprender",) for m in ("secuencia", V.VUELVE)}, **{m: ("aprender", "gasto") for m in ("carro", "atrapar", "montana", "acrobot", "w4")}},
    "vive más": {"w4": ("muere",)},
    "sostiene": {m: ("sostiene", "falla_despues", "retorno") for m in ("carro", "atrapar", "montana", "acrobot")},
}


def veredicto(contra: str = "abierta") -> dict:
    """La vigente contra ese brazo, pregunta por pregunta, con lo que dice idea_central_criterios.json. Dice qué mundos faltan."""
    out, faltan = {}, set()
    for q, M in PREGUNTAS.items():
        g, p = [], []
        for m, ks in M.items():
            f = RAIZ / "results" / PARTES["idea"] / f"informe_{m}.json"
            if not f.exists():
                faltan.add(m)
                continue
            for k in ks:
                v = json.loads(f.read_text())["pares"][f"vigente contra {contra}"][k]
                (g if v["ic"][0] > 0 else p if v["ic"][1] < 0 else []).append(f"{m} {k} {v['pieza']:.4g} contra {v['default']:.4g}")
        out[q] = {"dice": "mezclado" if g and p else "sí" if g else "no" if p else "sin diferencia demostrada", "gana": g, "pierde": p}
        print(f"{q}: {out[q]['dice'].upper()}\n   gana: {'; '.join(g) or '-'}\n   pierde: {'; '.join(p) or '-'}")
    otras = [out[q] for q in out if q != "gasta menos"]
    gana, pierde = any(o["gana"] for o in otras), any(o["pierde"] for o in out.values())
    ahorra = out["gasta menos"]["dice"] == "sí"
    out["hipotesis"] = ("se sostiene entera" if ahorra and gana and not pierde else "a medias: solo ahorra" if ahorra and not gana and not pierde
                        else "no se sostiene" if not ahorra or not gana else "repartida: gana y pierde")
    print("HIPÓTESIS:", f"faltan {sorted(faltan)}" if faltan else out["hipotesis"])
    out["faltan"] = sorted(faltan)
    EN._guardar(RAIZ / "results" / PARTES["idea"] / f"veredicto_{contra}.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "veredicto":
        for _c in sys.argv[2:] or ("abierta", "corteza"):
            print(f"\n== vigente contra {_c}")
            veredicto(_c)
        raise SystemExit
    que, parte = sys.argv[1:3]
    if que == "piloto":                                                    # a mano, solo para mirar y medir tiempos: nunca confirma
        m, a, b = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        B = sys.argv[6].split(",")
        sal = RAIZ / "results" / PARTES[parte] / "piloto"
        correr(parte, m, range(a, b), B, sal)
        leer(parte, m, range(a, b), [(B[0], x) for x in B[1:]], sal, False)
    else:
        C = criterios(parte)
        sal = RAIZ / "results" / PARTES[parte]
        for m in sys.argv[3].split(",") if len(sys.argv) > 3 else C["mundos"]:
            w = C["mundos"][m]
            S = range(*w["semillas"])
            if que == "correr":
                tramo = range(int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else S
                correr(parte, m, [s for s in tramo if s in S], w["brazos"], sal, w)
            else:
                leer(parte, m, S, [tuple(p) for p in w["pares"]], sal, w=w)
