"""Tabla pareada por semilla de las variantes de exp_sueno (lee la caché): métricas en el
ciclo (media de 5749, 5750, 5875 y 6000), diferencias contra A y contra la pieza anterior.
  python3 -I experiments/sueno_informe.py
Escribe results/sueno/informe.json."""
import json
from pathlib import Path

import numpy as np

C = Path(__file__).resolve().parent.parent / "results" / "sueno" / "cache"
OUT = C.parent / "informe.json"


def rows(phase):
    p = C / f"{phase}.jsonl"
    return [json.loads(l)["row"] for l in p.read_text().splitlines()] if p.exists() else []


def cyc(r, m):
    pts = [r.get(f"e{s}_{m}") for s in (5749, 5750, 5875)] + [r.get(m)]
    return float(np.mean(pts)) if all(v is not None for v in pts) else float("nan")


def table(groups, metrics=("slow_old", "old", "all", "new")):
    out = {}
    for name, rs in groups.items():
        by = {r["seed"]: r for r in rs}
        out[name] = {"seeds": sorted(by)}
        for m in metrics:
            out[name][m + "_ciclo"] = {s: cyc(by[s], m) for s in sorted(by)}
        out[name]["lat_p99"] = {s: by[s].get("lat_p99") for s in sorted(by)}
        for k in ("scale_lambda", "evocations", "evoked_ok", "released", "dreams", "spurious", "pruned_synapses"):
            if any(k in r for r in rs):
                out[name][k] = float(np.mean([r.get(k, 0) for r in rs]))
    return out


def show(t, ref=None):
    for name, d in t.items():
        line = f"{name:40s}"
        for m in ("slow_old_ciclo", "old_ciclo", "all_ciclo"):
            v = d[m]; line += f" {m}={np.mean(list(v.values())):.3f}"
            if ref and ref in t:
                dv = [v[s] - t[ref][m][s] for s in v if s in t[ref][m]]
                line += f"(Δ{np.mean(dv):+.3f} [{', '.join(f'{x:+.3f}' for x in dv)}])"
        line += f" p99={np.mean([x for x in d['lat_p99'].values() if x]):.1f}"
        print(line)


def main():
    f1 = rows("f1"); f2 = rows("f2")
    g = {"A": [r for r in f1 if r["variant"].startswith("A ")],
         "B": [r for r in f1 if r["variant"].startswith("B ")],
         "B0": [r for r in f1 if r["variant"].startswith("B0")]}
    for k in ("C(1)", "D(1)", "E(1)"):
        g[k] = [r for r in f2 if r["variant"] == k and r["spec"].startswith("c2+top.replay=1+")]
    cd = table({k: v for k, v in g.items() if v})
    print("CD, presupuesto completo (Δ contra A):"); show(cd, "A")
    print("CD (Δ contra B):"); show(cd, "B")
    res = dict(CD=cd)
    r2 = rows("f2"); cal = rows("f2calchain")
    g = {k: [r for r in r2 if r["variant"] == f"{k}(1/16)" and r.get("old") is not None and "chain" not in r["variant"]]
         for k in "ABCDE"}
    g = {k: [r for r in v if r["spec"].startswith("c2+top.replay=0.0625") or (k == "A" and r["spec"] == "c2+top.replay=0.125")]
         for k, v in g.items()}
    g["J"] = [r for r in cal if r["variant"] == "J(1/16) chainF"]
    extra = {k: v for k, v in g.items() if k in "ABC"}
    g = {k: [r for r in v if r["seed"] in (0, 1, 2)] for k, v in g.items()}     # el criterio: 3 semillas
    if all(g.values()):
        t = table(g)
        print("R2 chainF, presupuesto 1/16 (Δ contra A):"); show(t, "A")
        print("R2 (Δ contra la pieza anterior):")
        for a, b in (("B", "A"), ("C", "B"), ("D", "C"), ("E", "D")):
            show({b + "->" + a: t[a], b: t[b]}, b) if False else None
            d = [t[a]["slow_old_ciclo"][s] - t[b]["slow_old_ciclo"][s] for s in t[a]["seeds"]]
            print(f"  {a} - {b}: " + ", ".join(f"{x:+.3f}" for x in d))
        crit = {}
        for k in "BCDE":
            ok = []
            for s in t["A"]["seeds"]:
                A, J, S = (t[x]["slow_old_ciclo"][s] for x in ("A", "J", k))
                ok.append(dict(seed=s, cierre=(S - A) / (J - A) if J != A else float("nan"), cumple=bool(S - A >= 0.3 * (J - A))))
            allc = np.mean(list(t[k]["all_ciclo"].values())) >= np.mean(list(t["A"]["all_ciclo"].values())) - 0.01
            crit[k] = dict(por_semilla=ok, all_ok=bool(allc), exito=bool(all(o["cumple"] for o in ok) and allc))
            print(f"  criterio R2 {k}: " + ", ".join(f"s{o['seed']} cierre={o['cierre']:+.2f}" for o in ok) +
                  f" all_ok={allc} -> {'CUMPLE' if crit[k]['exito'] else 'no cumple'}")
        res["R2"] = dict(tabla=t, criterio=crit)
        te = table(extra)
        if len(te["A"]["seeds"]) > 3:
            print(f"R2, descriptivo con {len(te['A']['seeds'])} semillas (no cambia el criterio):"); show(te, "A")
            res["R2_descriptivo"] = te
    L = [r for r in rows("f2") if r["variant"].startswith(("drift/", "rename/"))]
    if L:
        res["L"] = {}
        for sc in ("drift", "rename"):
            by = {}
            for r in L:
                if r["variant"].startswith(sc + "/"):
                    by.setdefault(r["variant"].split("/")[1][0], {})[r["seed"]] = r
            if "A" not in by:
                continue
            print(f"L {sc}:")
            for k, d in sorted(by.items()):
                mid = {s: d[s]["full_swapped_mid"] for s in d}; drop = {s: d[s]["full_kept_drop"] for s in d}
                line = f"  {k}: swapped_mid={np.mean(list(mid.values())):.3f} kept_drop={np.mean(list(drop.values())):+.3f}"
                if k != "A" and len(d) == len(by["A"]):
                    dm = [mid[s] - by["A"][s]["full_swapped_mid"] for s in d]
                    a_drop = [by["A"][s]["full_kept_drop"] for s in d]
                    ok_mid = all(x >= 0.05 for x in dm)
                    ok_drop = all(a >= 0.03 and drop[s] <= 0.7 * a for s, a in zip(d, a_drop))
                    line += f" Δmid=[{', '.join(f'{x:+.3f}' for x in dm)}] -> {'CUMPLE' if ok_mid or ok_drop else 'no cumple'}"
                    res["L"].setdefault(sc, {})[k] = dict(d_mid=dm, cumple=bool(ok_mid or ok_drop))
                print(line)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
