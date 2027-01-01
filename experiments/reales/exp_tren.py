"""Conducir un metro simulado (bioelastic/mundo/tren.py). Simulación con física pública: no apta para uso real.

    python experiments/reales/exp_tren.py ajustar [viaje|freno]              # los números del control clásico, con las semillas 533000 a 533005
    python experiments/reales/exp_tren.py correr TAREA QUIEN[,..] A-B PASOS  # red (sin argumentos), invierte (en agent/tren-invierte), ac, azar, clasico, fisico; una vida por archivo; retoma
    python experiments/reales/exp_tren.py tabla TAREA
    python experiments/reales/exp_tren.py medicion | leer                    # tren_criterios.json; retoma

Resultados: results/reales/tren/<tarea>/<quien>/s<semilla>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import juegos, nucleo  # noqa: E402
from bioelastic.mundo import tren as T  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda  # noqa: E402

SAL = Path(os.environ.get("REALES_SALIDA", RAIZ / "results" / "reales")) / "tren"
AJUSTE = Path(__file__).with_name("tren_ajuste.json")


def ajuste(tarea: str) -> T.Ajuste:
    q = json.loads(AJUSTE.read_text())["freno" if tarea == "freno" else "viaje"]["ajuste"]
    return T.Ajuste(**{**q, "crucero": tuple(q["crucero"])})


QUIENES = {"ac": lambda m, s, t: AgenteACLambda(T.Interfaz, s), "azar": lambda m, s, t: juegos.AgenteAzar(3, s),
           "clasico": lambda m, s, t: T.Clasico(ajuste(t)), "fisico": lambda m, s, t: T.Fisico(m)}


def ajustar(tarea: str) -> None:
    """Baja por coordenadas sobre lo mismo que se le paga a la red, en 6 mundos: que nadie diga que el clásico estaba mal ajustado."""
    def paga(q):
        E = [e[2] for s in range(533_000, 533_006) for e in T.vivir(T.Clasico(q), T.MundoTren(T.ConfigTren(tarea=tarea), s), 5_000).episodios]
        return float(np.mean(E))
    prueba = {"b": np.arange(0.3, 0.95, 0.05), "kp": (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), "margen": (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5), "afloja": (0.0, 0.25, 0.4, 0.5, 0.75, 1.0), "quieta": (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)}
    q, mejor = T.Ajuste(), -9.0
    for vuelta in range(3):
        antes = mejor
        for k, V in prueba.items():
            for v in V:
                n = replace(q, **{k: float(v)})
                p = paga(n)
                if p > mejor:
                    q, mejor = n, p
        for i in range(len(T.TRAMOS)) if tarea == "viaje" else ():
            for v in np.arange(11.0, 22.5, 1.0):
                n = replace(q, crucero=tuple(float(v) if j == i else c for j, c in enumerate(q.crucero)))
                p = paga(n)
                if p > mejor:
                    q, mejor = n, p
        print(tarea, vuelta, round(mejor, 4), q, flush=True)
        if mejor - antes < 1e-4:
            break
    d = json.loads(AJUSTE.read_text()) if AJUSTE.exists() else {}
    d[tarea] = {"paga": mejor, "ajuste": asdict(q)}
    AJUSTE.write_text(json.dumps(d, indent=1))


def vida(tarea: str, quien: str, s: int, pasos: int) -> dict:
    t0, m = time.process_time(), T.MundoTren(T.ConfigTren(tarea=tarea), s)
    if quien in ("red", "invierte"):         # en el núcleo: la misma vida bit a bit (tests/test_tren.py)
        r = nucleo.vidas([nucleo.pedido_tren(s, pasos, m.cfg, cerebro={"invierte": True} if quien == "invierte" else None, registrar=True)])[0]
        m.viajes, m.episodios, m.E = T.del_nucleo(r), r["episodios"], r["E_final"]
    else:
        T.vivir(QUIENES[quien](m, s, tarea), m, pasos)
    E = [e[2] for e in m.episodios]
    n = max(len(E) // 10, 1)
    out = {"tarea": tarea, "quien": quien, "semilla": s, "pasos": pasos, "final": T.medir([v for v in m.viajes if v["entero"] or tarea == "freno"], int(0.8 * pasos)), "paga_final": float(np.mean([e[2] for e in m.episodios if e[1] > 0.8 * pasos] or [0.0])),
           "curva": [float(np.mean(E[i:i + n])) for i in range(0, len(E), n)], "E_final": m.E, "viajes": [[v["t"], v["tramo"], int(v["llueve"]), int(v["paro"]), round(v["error"], 3), v["atraso"]] for v in m.viajes][-400:],
           "cpu_s": round(time.process_time() - t0, 1)}
    if quien in ("red", "invierte"):
        que = {}
        for h in r.get("ramas", []):
            que[h[1]] = que.get(h[1], 0) + 1
        R = np.array([x[:5] for x in r["registro"]], float)[int(0.8 * pasos):]
        out["adentro"] = {"ramas": que, "reposo": r["cuenta"]["pasos_sabe"] / pasos, "fallos": r["suficiencia"]["fallos"], "gasta_por_paso": r["gasto"] / pasos, "actos": np.bincount(R[:, 0].astype(int), minlength=3).tolist(),
                          "valor": [float(x) for x in np.percentile(R[:, 4], (10, 50, 90))], "gastos": (r.get("invierte") or {}).get("gastos")}
    return out


def una(tarea: str, q: str, s: int, pasos: int) -> dict:
    f = SAL / tarea / q / f"s{s}.json"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.with_suffix(".tmp").write_text(json.dumps(vida(tarea, q, s, pasos)))
        f.with_suffix(".tmp").rename(f)
    return json.loads(f.read_text())


def medicion() -> None:
    C = json.loads(Path(__file__).with_name("tren_criterios.json").read_text())["tareas"]
    for t, d in C.items():
        for q, (a, b, pasos) in d["brazos"].items():
            for s in range(a, b):
                una(t, q, s, pasos)
                print(t, q, s, flush=True)


def leer() -> None:
    """Cada medida en el último quinto de la vida: media de las vidas con su intervalo del 95 % (t), y la red menos el clásico en las mismas semillas."""
    from scipy import stats
    C = json.loads(Path(__file__).with_name("tren_criterios.json").read_text())["tareas"]
    for t, d in C.items():
        V = {q: {s: json.loads((SAL / t / q / f"s{s}.json").read_text())["final"] for s in range(a, b)} for q, (a, b, _) in d["brazos"].items()}
        print(f"== {t}, último quinto de la vida" + ("" if t == "freno" else ", solo los viajes enteros"))
        for k in ("llega", "en_la_marca", "en_la_marca_seco", "en_la_marca_lluvia", "error_cm_mediana", "error_cm_p90", "a_horario", "atraso_s_medio", "kwh", "aceleracion_max", "sacude", "tiron_al_parar"):
            def ic(x):
                x = np.array([v for v in x if v is not None], float)
                return f"{x.mean():.3g} ± {stats.sem(x) * stats.t.ppf(0.975, len(x) - 1):.2g} ({len(x)})" if len(x) > 2 else "sin dato"
            dif = [V["red"][s].get(k) - V["clasico"][s].get(k) for s in V["red"] if s in V["clasico"] and None not in (V["red"][s].get(k), V["clasico"][s].get(k))]
            print(f"   {k:20s} " + "  ".join(f"{q} {ic([v.get(k) for v in r.values()])}" for q, r in V.items()) + f"   red - clásico {ic(dif)}")


def muestra(v: dict) -> None:
    f = {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v["final"].items()}
    print(f"{v['tarea']} {v['quien']:8s} {v['semilla']} paga {v['paga_final']:+.3f} E {v['E_final']:.1f} curva {[round(x, 2) for x in v['curva']]}\n     {f}\n     {v.get('adentro')} {v['cpu_s']} s", flush=True)


if __name__ == "__main__":
    que, tarea = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "viaje"
    if que == "ajustar":
        ajustar(tarea)
    elif que in ("medicion", "leer"):
        {"medicion": medicion, "leer": leer}[que]()
    elif que == "tabla":
        for f in sorted((SAL / tarea).glob("*/*.json")):
            muestra(json.loads(f.read_text()))
    else:
        a, b = map(int, sys.argv[4].split("-"))
        for q in sys.argv[3].split(","):
            for s in range(a, b):
                f = SAL / tarea / q / f"s{s}.json"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(vida(tarea, q, s, int(sys.argv[5]))))
                muestra(json.loads(f.read_text()))
