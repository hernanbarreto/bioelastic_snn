"""La forma de las capas en W4, en el núcleo en Rust (README 6.37): no pide profundidad, así que mide si la pieza daña y qué parte ayuda.
Criterios: results/mundo/criterios_necesidad_cap.json (enmienda 2).

  BIOELASTIC_NUCLEO=1 python experiments/w4_capas.py piloto | fijar | medir | veredicto
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["NECESIDAD"] = "cap"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_necesidad as X  # noqa: E402
from exp_capas import ic, importa  # noqa: E402

SAL = X.RAIZ / "results" / "mundo" / "necesidad_cap"
CAMPOS = ("semilla", "vida", "murio", "pred_real_acierto", "pred_real_acierto_ultimo_tercio", "balance_neto_destete_por_paso",
          "energia_aprender_por_paso", "acierto_por_tipo", "pasos_acotados", "suenos", "fraccion_dormido")


def C():
    c = json.loads(X.CRITERIOS.read_text())
    if os.environ.get("PRUEBA") == "critico":       # segunda prueba en W4: el crítico que lee solo la entrada
        c.update(c["prueba_critico"])
    return c


def lote(brazo, tasa, semillas, carpeta):
    f = SAL / carpeta / f"{brazo}@{tasa:g}_{semillas[0]}_{semillas[-1]}.json"
    if f.exists():
        return json.loads(f.read_text())
    out = []
    for s in semillas:
        r = X.vida(f"{brazo}@{tasa:g}", s)
        e = X.estabilidad(r) or {}
        out.append({**{k: r.get(k) for k in CAMPOS}, "saturadas_max": e.get("saturadas_max"), "estable": e.get("estable")})
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(out))
    f.with_suffix(".tmp").replace(f)
    print("  ", brazo, tasa, semillas[0], semillas[-1], f"vida {np.mean([x['vida'] for x in out]):.0f}",
          f"anticipa {np.nanmean([x['pred_real_acierto'] for x in out]):.3f}", flush=True)
    return out


def m(R, k):
    return float(np.nanmean([np.nan if r[k] is None else r[k] for r in R]))


def elegir(brazo):
    """Mayor anticipación; empate dentro de 0.005, mayor vida. Un paso hacia afuera si la mejor queda en el borde, hasta dos veces."""
    P = C()["piloto"]
    sem, t, tasas = list(range(P["semillas"][0], P["semillas"][1] + 1)), {}, list(P["tasas"])
    for _ in range(3):
        for e in tasas:
            if e not in t:
                R = lote(brazo, e, sem, "piloto")
                t[e] = (m(R, "pred_real_acierto"), m(R, "vida"))
        cerca = [e for e in t if t[e][0] >= max(a for a, _ in t.values()) - 0.005]
        mejor = max(cerca, key=lambda e: t[e][1])
        if mejor not in (min(t), max(t)):
            break
        tasas = [float(f"{mejor * (3.1623 if mejor == max(t) else 1 / 3.1623):.1g}")]
    return mejor, t


def main(q):
    c = C()
    if q in ("piloto", "fijar"):
        E = {b: elegir(b) for b in c["condiciones"]}
        for b, (e, t) in E.items():
            print(b, e, {k: (round(a, 3), round(v)) for k, (a, v) in sorted(t.items())})
        if q == "fijar":
            (SAL / "tasas.json").write_text(json.dumps({b: e for b, (e, _) in E.items()}, indent=1))
        return
    T = json.loads((SAL / "tasas.json").read_text())
    T.update(sec=T["se"], capvc=T["capv"])
    a, z = c["semillas_medicion"]
    D = {}
    for s in range(a, z + 1, 100):
        for b in c["condiciones"]:
            f = SAL / "med" / f"{b}@{T[b]:g}_{s}_{s + 99}.json"
            if q == "medir" or f.exists():
                D.setdefault(b, []).extend(lote(b, T[b], list(range(s, s + 100)), "med"))
    if q != "veredicto":
        return
    for b, R in D.items():
        print(f"{b:5s} tasa {T[b]:g} n {len(R)} vida {m(R, 'vida'):.0f} llegan {np.mean([not r['murio'] for r in R]):.2f} anticipa {m(R, 'pred_real_acierto'):.3f} "
              f"balance {m(R, 'balance_neto_destete_por_paso'):+.2e} aprender {m(R, 'energia_aprender_por_paso'):.2e} saturadas {m(R, 'saturadas_max'):.3f} "
              f"estables {np.mean([bool(r['estable']) for r in R]):.2f} cota {np.mean([r['pasos_acotados'] or 0 for r in R]):.1f}")
    out = {}
    for q_ in c["comparaciones"]:
        A, B = ({r["semilla"]: r for r in D[q_[k]]} for k in ("a", "contra"))
        s = sorted(set(A) & set(B))
        for k in ("pred_real_acierto", "vida"):
            x, y = (np.array([np.nan if M[i][k] is None else M[i][k] for i in s], float) for M in (A, B))
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            d, lo, hi = ic(x - y, c["confianza"])
            grave = importa(x.mean(), y.mean()) or -d >= 0.03 if k != "vida" else -d >= 0.1 * y.mean()
            r = "gana" if lo > 0 else "sin diferencia demostrada" if hi >= 0 else "daña" if grave else "pierde menos del margen"
            out[f"{q_['a']} - {q_['contra']}: {k}"] = dict(n=len(x), dif=d, ic=[lo, hi], resultado=r)
            print(f"{q_['a']} - {q_['contra']} {k}: {d:+.4g} [{lo:+.4g}, {hi:+.4g}] n {len(x)}: {r}")
    (SAL / ("veredicto_critico.json" if os.environ.get("PRUEBA") == "critico" else "veredicto.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
