"""La batería con precios reales (bioelastic/mundo/bateria.py): la red y sus comparadores, y qué pasa adentro.

    python experiments/reales/exp_luz.py correr REGION[,..] AÑO[,..] SEMILLAS(A-B) QUIEN[,..] [caja|margen]    # una vida por archivo; retoma
    python experiments/reales/exp_luz.py medicion [caja|margen]                                                 # toda la de luz_criterios.json; retoma
    python experiments/reales/exp_luz.py invierte                                                                # la misma red con y sin invierte (invierte_criterios.json)
    python experiments/reales/exp_luz.py leer [caja|margen]                                                     # y su lectura
    python experiments/reales/exp_luz.py tabla CARPETA                                                          # lo que haya, sin veredicto

QUIEN: red (la vigente, sin argumentos; con LUZ_BRAZO=invierte, esa con la pieza, que queda en la carpeta red_invierte), esperar, hora, media, perfil, azar, tablaq, ac y optimo. Los que no sortean nada se corren una sola vez por ventana.
Resultados: results/reales/luz[_margen]/<quien>/<region>_<año>_s<semilla>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import juegos, nucleo  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda  # noqa: E402

C = json.loads((Path(__file__).with_name("luz_criterios.json")).read_text())
SAL = Path(os.environ.get("LUZ_SALIDA", RAIZ / "results" / "reales"))
LARGO = 2 * 365 * B.DIA                         # dos años
QUIENES = {"esperar": lambda m, s: B.Esperar(), "hora": lambda m, s: B.HoraFija(),
           "media": lambda m, s: B.MediaMovil(m), "perfil": lambda m, s: B.Perfil(m), "azar": lambda m, s: juegos.AgenteAzar(3, s),
           "tablaq": lambda m, s: B.TablaQ(s), "ac": lambda m, s: AgenteACLambda(B.Interfaz, s), "optimo": lambda m, s: B.Optimo(m)}
SORTEAN = ("red", "azar", "tablaq", "ac")


def mundo(region: str, anio: int, cuenta: str = "caja") -> B.MundoBateria:
    largo = LARGO if region != "ELEC2" else None
    if region != "ELEC2" and anio == 1999:       # la cinta empieza en 1999: la vida, 28 días después
        largo = LARGO - B.MES
    c, i = B.leer(region, None if region == "ELEC2" or anio == 1999 else anio, largo)
    return B.MundoBateria(c, i, B.ConfigBateria(cuenta=cuenta))


BRAZO = os.environ.get("LUZ_BRAZO")


def cerebro() -> dict | None:
    if not BRAZO:
        return None
    return {"invierte": {"invierte": True}}[BRAZO]


def red(m: B.MundoBateria, region: str, anio: int, s: int, cuenta: str) -> tuple[B.MundoBateria, dict]:
    """La red sin argumentos, o el brazo pedido, en el núcleo: la misma vida que la de Python bit a bit (tests/test_luz.py)."""
    r = nucleo.vidas([nucleo.pedido_bateria(m, s, cerebro=cerebro(), registrar=True)])[0]
    return B.repetir(mundo(region, anio, cuenta), r["actos"]), r


def adentro(m: B.MundoBateria, r: dict) -> dict:
    """Qué elige en el último cuarto de la vida según el precio y la carga, cuánto cree que vale cada carga, a cuánto compra y vende, y cómo vivió."""
    a, c = np.array(m.actos), np.array(m.cargas)
    antes = np.concatenate([[0], c[:-1]])
    q = B.cuarto(m.c.puesto[m.i0:m.i0 + m.t])
    R = np.array([x[:5] for x in r["registro"]], float)
    f = np.arange(m.t) >= 0.75 * m.t
    donde = np.where(antes == 0, 0, np.where(antes == B.NIVELES, 2, 1))
    P = [[(np.bincount(a[k], minlength=3) / k.sum()).round(3).tolist() if (k := f & (q == i) & (donde == j)).any() else None for j in range(3)] for i in range(4)]
    V = [float(R[k, 4].mean()) if (k := f & (antes == j)).any() else None for j in range(B.NIVELES + 1)]
    x = m.c.precio[m.i0:m.i0 + m.t] / m.c.habitual[m.i0:m.i0 + m.t]
    compra, vende = c > antes, c < antes
    que = {}
    for h in r.get("ramas", []):
        que[h[1]] = que.get(h[1], 0) + 1
    H = (m.c.media_hora[m.i0:m.i0 + m.t] // 2)
    return {"elige": P, "vale_la_carga": V, "compra_a": float(np.median(x[compra])) if compra.any() else None, "vende_a": float(np.median(x[vende])) if vende.any() else None,
            "compras_por_hora": np.bincount(H[compra & f], minlength=24).tolist(), "ventas_por_hora": np.bincount(H[vende & f], minlength=24).tolist(),
            "ramas": que, "suficiencia": {"cambios": len(r["suficiencia"]["cambios"]), "fallos": r["suficiencia"]["fallos"]}, "E_trimestres": R[:, 3].reshape(-1)[:: max(m.t // 8, 1)].round(2).tolist(),
            "reposo": r["cuenta"].get("pasos_sabe", 0) / m.t, "aprende": r["cuenta"]["eventos"] / m.t}


def medir(m: B.MundoBateria) -> dict:
    d, a, c = np.array(m.dinero), np.array(m.actos), np.array(m.cargas)
    antes = np.concatenate([[0], c[:-1]])
    dias = m.t / B.DIA
    u = d / m.c.habitual[m.i0:m.i0 + m.t]
    return {"pasos": m.t, "por_dia": float(d.sum() / dias), "por_dia_mitades": [float(x.sum() / (len(x) / B.DIA)) for x in np.array_split(d, 2)],
            "habitual_por_dia": float(u.sum() / dias), "habitual_mitades": [float(x.sum() / (len(x) / B.DIA)) for x in np.array_split(u, 2)],
            "ciclos_por_dia": float((c < antes).sum() / B.NIVELES / dias), "carga_media": float(c.mean()), "actos": np.bincount(a, minlength=3).tolist(),
            "llena": float((c == B.NIVELES).mean()), "vacia": float((c == 0).mean()), "E_final": m.E,
            "trimestres": [float(x.sum() / (len(x) / B.DIA)) for x in np.array_split(d, 8)]}


def vida(region: str, anio: int, s: int, quien: str, cuenta: str = "caja") -> dict:
    t0 = time.process_time()
    m = mundo(region, anio, cuenta)
    extra = {}
    if quien == "red":
        m, r = red(m, region, anio, s, cuenta)
        extra = {"adentro": adentro(m, r), "E_final": r["E_final"]}
    else:
        B.vivir(QUIENES[quien](m, s), m)
    return {"region": region, "anio": anio, "semilla": s, "quien": quien, "cuenta": cuenta, **medir(m), **extra,
            "cpu_s": round(time.process_time() - t0, 1)}


def archivo(region, anio, s, quien, cuenta) -> Path:
    return SAL / ("luz" if cuenta == "caja" else "luz_" + cuenta) / (f"red_{BRAZO}" if quien == "red" and BRAZO else quien) / f"{region}_{anio}_s{s if quien in SORTEAN else 0}.json"


def correr(regiones, anios, semillas, quienes, cuenta="caja") -> None:
    for a in anios:
        for r in regiones:
            for s in semillas:
                for q in quienes:
                    f = archivo(r, a, s, q, cuenta)
                    if f.exists():
                        continue
                    v = vida(r, a, s, q, cuenta)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.with_suffix(".tmp").write_text(json.dumps(v))
                    f.with_suffix(".tmp").rename(f)
                    print(f"{r} {a} {s} {q:8s} {v['por_dia']:9.2f} por día, mitades {v['por_dia_mitades'][0]:8.2f} {v['por_dia_mitades'][1]:8.2f}; en lo habitual {v['habitual_por_dia']:6.3f}"
                          f"  ciclos {v['ciclos_por_dia']:.2f}  llena {v['llena']:.2f} vacía {v['vacia']:.2f}  E {v['E_final']:.2f}  {v['cpu_s']} s", flush=True)


def ventanas() -> list[tuple[str, int, int]]:
    """(región, año, primera semilla), en el orden de luz_criterios.json."""
    v = C["ventanas"]
    W = [(r, a) for r in v["regiones"] for a in v["anios"] if a >= v["desde"].get(r, 0)]
    return [(r, a, 530_100 + 5 * i) for i, (r, a) in enumerate(W)]


def medicion(cuenta: str = "caja") -> None:
    """Toda la medición de luz_criterios.json; retoma."""
    for r, a, s in ventanas():
        correr([r], [a], range(s, s + 5), ["red"] if BRAZO else ["red", "tablaq", "ac"] + (["azar", "esperar", "hora", "media", "perfil", "optimo"] if cuenta == "caja" else []), cuenta)
    if cuenta == "caja":
        correr(["ELEC2"], [1996], range(530_500, 530_520), ["red"] if BRAZO else list(QUIENES) + ["red"], cuenta)


def leer(cuenta: str = "caja") -> dict:
    """Un solo número por par de años; intervalo t. No lee si falta una vida."""
    from scipy import stats
    W, anios = ventanas(), C["ventanas"]["anios"]
    lee = lambda r, a, s, q, c=cuenta: json.loads(archivo(r, a, s, q, c).read_text())  # noqa: E731
    quienes = ["red", "tablaq", "ac", "azar", "hora", "media", "perfil"] if cuenta == "caja" else ["red", "tablaq", "ac"]
    parte, plata = {}, {}
    for q in [*quienes, "optimo"]:
        c = cuenta if q != "optimo" else "caja"
        for mitad in (0, 1, 2):                  # 2: la vida entera
            X = {a: [] for a in anios}
            Y = {a: [] for a in anios}
            for r, a, s in W:
                v = [lee(r, a, s + k, q, c) for k in range(5 if q in SORTEAN else 1)]
                o = lee(r, a, s, "optimo", "caja")
                de = lambda z: z["por_dia"] if mitad == 2 else z["por_dia_mitades"][mitad]  # noqa: E731
                X[a].append(np.mean([de(z) for z in v]) / de(o))
                Y[a].append(np.mean([de(z) for z in v]))
            parte[q, mitad] = np.array([np.mean(X[a]) for a in anios])
            plata[q, mitad] = np.array([np.mean(Y[a]) for a in anios])

    def ic(d, nivel=0.99):
        e = stats.sem(d) * stats.t.ppf(0.5 + nivel / 2, len(d) - 1)
        return [float(d.mean()), float(d.mean() - e), float(d.mean() + e)]

    out = {"parte_del_optimo": {q: {n: ic(parte[q, k], 0.95) for k, n in enumerate(("primera mitad", "segunda mitad", "vida"))} for q in quienes},
           "dolares_por_dia": {q: {n: ic(plata[q, k], 0.95) for k, n in enumerate(("primera mitad", "segunda mitad", "vida"))} for q in [*quienes, "optimo"]}}
    red_ = parte["red", 1]
    P = {"gana plata": red_, "contra la tabla Q": red_ - parte["tablaq", 1], "contra AC": red_ - parte["ac", 1], "mejora viviendo": red_ - parte["red", 0]}
    if cuenta == "caja":
        mejor = max(("hora", "media"), key=lambda q: parte[q, 1].mean())
        P[f"contra la mejor regla simple ({mejor})"] = red_ - parte[mejor, 1]
        o = lee("ELEC2", 1996, 0, "optimo")["por_dia_mitades"][1]             # una sola serie: entre semillas no hay intervalo que valga para otros datos
        out["elec2, segunda mitad, parte del óptimo: media, menor y mayor de las semillas"] = {
            q: [float(f([lee("ELEC2", 1996, s, q)["por_dia_mitades"][1] / o for s in (range(530_500, 530_520) if q in SORTEAN else [0])])) for f in (np.mean, min, max)] for q in quienes}
    else:
        caja = np.array([np.mean([np.mean([lee(r, a, s + k, "red", "caja")["por_dia_mitades"][1] for k in range(5)]) / lee(r, a, s, "optimo", "caja")["por_dia_mitades"][1]
                                  for r, a, s in W if a == b]) for b in anios])
        P = {"diagnóstico: margen menos caja": red_ - caja}
    out["preguntas"] = {k: {"dif": ic(d), "pares_de_anios_a_favor": int((d > 0).sum()), "demostrado": "sí" if ic(d)[1] > 0 else "al revés" if ic(d)[2] < 0 else "no"} for k, d in P.items()}
    (SAL / f"lectura_luz_{cuenta}{'_' + BRAZO if BRAZO else ''}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, v in out.items():
        print(k)
        for q, x in v.items():
            print("  ", q, x)
    return out


def invierte() -> None:
    """La confirmación de la pieza, de a pares: las mismas ventanas y semillas, un número por par de años (experiments/invierte_criterios.json)."""
    from scipy import stats
    W, anios = ventanas(), C["ventanas"]["anios"]
    lee = lambda r, a, s, q: json.loads((SAL / "luz" / q / f"{r}_{a}_s{s}.json").read_text())["por_dia_mitades"]  # noqa: E731

    def parte(q, mitad=1):
        v = {a: [] for a in anios}
        for r, a, s in W:
            n = range(s, s + 5) if q in ("red", "red_invierte", "tablaq", "ac") else [0]
            v[a].append(np.mean([lee(r, a, x, q)[mitad] for x in n]) / lee(r, a, 0, "optimo")[mitad])
        return np.array([np.mean(v[a]) for a in anios])

    P = {q: parte(q) for q in ("red", "red_invierte", "tablaq", "ac", "hora", "media", "perfil")}
    mejor = max(("hora", "media"), key=lambda q: P[q].mean())
    D = {"1 mejora a la 0.8.0": P["red_invierte"] - P["red"], "2 gana plata": P["red_invierte"], "3 contra la tabla Q": P["red_invierte"] - P["tablaq"],
         "3 contra AC": P["red_invierte"] - P["ac"], f"4 contra la mejor regla simple ({mejor})": P["red_invierte"] - P[mejor], "5 mejora viviendo": P["red_invierte"] - parte("red_invierte", 0)}
    out = {"parte del óptimo, segunda mitad": {q: float(v.mean()) for q, v in P.items()}}
    for k, d in D.items():
        e = stats.sem(d) * stats.t.ppf(1 - 0.05 / 2 / len(D), len(d) - 1)
        out[k] = {"dif": [float(d.mean()), float(d.mean() - e), float(d.mean() + e)], "pares de años a favor": int((d > 0).sum()),
                  "demostrado": "sí" if d.mean() > e else "al revés" if d.mean() < -e else "no"}
    o = lee("ELEC2", 1996, 0, "optimo")[1]
    out["Elec2, media, menor y mayor de 20 semillas"] = {q: [float(f([lee("ELEC2", 1996, s, q)[1] / o for s in range(530_500, 530_520)])) for f in (np.mean, min, max)] for q in ("red", "red_invierte")}
    (SAL / "lectura_invierte.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k, v in out.items():
        print(k, v)


def tabla(carpeta: str) -> None:
    import collections
    V = collections.defaultdict(list)
    for f in Path(carpeta).glob("*/*.json"):
        v = json.loads(f.read_text())
        V[v["quien"]].append(v)
    for q, L in sorted(V.items(), key=lambda x: np.mean([v["por_dia"] for v in x[1]])):
        print(f"{q:8s} n {len(L):3d}  por día {np.mean([v['por_dia'] for v in L]):9.2f}  segunda mitad {np.mean([v['por_dia_mitades'][1] for v in L]):9.2f}"
              f"  en lo habitual {np.mean([v['habitual_por_dia'] for v in L]):7.3f}  ciclos {np.mean([v['ciclos_por_dia'] for v in L]):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "correr":
        a, b = map(int, sys.argv[4].split("-"))
        correr(sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")], range(a, b), sys.argv[5].split(","), *(sys.argv[6:7]))
    elif sys.argv[1] == "invierte":
        invierte()
    elif sys.argv[1] in ("medicion", "leer"):
        {"medicion": medicion, "leer": leer}[sys.argv[1]](*sys.argv[2:3])
    elif sys.argv[1] == "tabla":
        tabla(sys.argv[2])
