"""Agrega results/lenguaje/crudo/*.jsonl, aplica la regla de results/lenguaje/regla_decision.json
(fijada antes de medir) y escribe results/lenguaje/resumen.json y results/lenguaje/tabla.tsv.

Por proceso: mediana de las 3 repeticiones (CPU de usuario por paso). Por variante y configuración:
mediana sobre las rondas, con mínimo y máximo de las rondas como dispersión.
"""
from __future__ import annotations

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "lenguaje"
LANGS = ("C", "C++", "Rust")


def lang_of(b):
    return "Python/numpy" if b == "numpy" else ("C++" if b.startswith("cpp") else ("C" if b.startswith("c_") else "Rust"))


def gmean(x):
    return math.exp(sum(math.log(v) for v in x) / len(x))


def load():
    g = defaultdict(list)
    skipped = []
    for f in sorted((RES / "crudo").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            key = (r["bin"], r["kernel"], r["N"], r["K"], r["threads"])
            if "omitido" in r or "error" in r:
                skipped.append({"clave": list(key), "motivo": r.get("omitido") or r.get("error")})
                continue
            steps = r["steps"]
            g[key].append({
                "user": st.median(x["user"] for x in r["reps"]) / steps,
                "wall": st.median(x["wall"] for x in r["reps"]) / steps,
                "syn": r["reps"][0]["syn"] / steps,
                "rss": r["maxrss_kb"] / 1024, "setup": r["setup_user"], "checksum": r["checksum"]})
    return g, skipped


def main():
    g, skipped = load()
    instr = {}
    ip = RES / "instrucciones.json"
    if ip.exists():
        for m in json.loads(ip.read_text())["medidas"].values():
            instr[(m["bin"], m["kernel"], m["N"], m["K"])] = m
    rows = {}
    for key, v in g.items():
        u = [x["user"] for x in v]
        w = [x["wall"] for x in v]
        b, kern, N, K, th = key
        im = instr.get((b, kern, N, K)) if th == 1 else None
        rows[key] = {"bin": b, "lenguaje": lang_of(b), "kernel": kern, "N": N, "K": K, "hilos": th, "rondas": len(v),
                     "cpu_us_paso": st.median(u) * 1e6, "cpu_us_min": min(u) * 1e6, "cpu_us_max": max(u) * 1e6,
                     "pared_us_paso": st.median(w) * 1e6, "syn_por_paso": v[0]["syn"],
                     "ns_por_evento": st.median(u) / v[0]["syn"] * 1e9 if v[0]["syn"] else None,
                     "rss_mb": max(x["rss"] for x in v), "setup_s": st.median(x["setup"] for x in v),
                     "checksums_iguales": len({x["checksum"] for x in v}) == 1,
                     "instr_por_paso": im["instr_por_paso"] if im else None,
                     "instr_por_evento": im["instr_por_evento"] if im else None}
    # checksums iguales entre lenguajes en cada configuración del banco
    by_cfg = defaultdict(set)
    for (b, kern, N, K, th), v in g.items():
        by_cfg[(kern, N, K)].update(x["checksum"] for x in v)
    bit_exact = {f"{k}-{N}-{K}": len(s) == 1 for (k, N, K), s in by_cfg.items()}

    regla = json.loads((RES / "regla_decision.json").read_text())
    out = {"regla": "results/lenguaje/regla_decision.json", "bit_a_bit_en_el_banco": bit_exact, "omitidos": skipped,
           "desvios_de_lo_fijado": [
               "La regla decía 5 repeticiones en el mismo proceso. Se hicieron 5 procesos independientes por variante "
               "(rondas intercaladas entre lenguajes en orden al azar), cada uno con 3 repeticiones; el valor por "
               "proceso es la mediana de sus 3 y el valor final la mediana de los 5 procesos. Es más exigente, no menos.",
               "Los núcleos b y c se midieron sólo con 1 hilo: el escalado a 2 hilos no entra en la regla, con la "
               "máquina cargada (load ~6 en 2 CPU) su tiempo de pared no se puede interpretar y la medición no debía "
               "quitar CPU a otros procesos en curso.",
               "Instrucciones contadas en binarios AVX2 (x86-64-v3), no en los -march=native medidos: valgrind 3.22 "
               "no decodifica AVX-512."]}
    best = {}
    for kern in ("a", "b", "c"):
        cfgs = sorted({(N, K) for (b, k, N, K, th) in rows if k == kern})
        per = {}
        for N, K in cfgs:
            for L in LANGS + ("Python/numpy",):
                c = [r for r in rows.values() if r["kernel"] == kern and r["N"] == N and r["K"] == K and r["hilos"] == 1 and r["lenguaje"] == L]
                if c:
                    m = min(c, key=lambda r: r["cpu_us_paso"])
                    mi = [r["instr_por_paso"] for r in c if r["instr_por_paso"]]
                    per.setdefault(L, {})[f"{N}-{K}"] = {"mejor": m["bin"], "cpu_us_paso": m["cpu_us_paso"],
                                                         "cpu_us_min": m["cpu_us_min"], "cpu_us_max": m["cpu_us_max"],
                                                         "ns_por_evento": m["ns_por_evento"],
                                                         "min_instr_por_paso": min(mi) if mi else None}
        comunes = [c for c in (f"{N}-{K}" for N, K in cfgs) if all(c in per.get(L, {}) for L in LANGS)]
        T = {L: gmean([per[L][c]["cpu_us_paso"] for c in comunes]) for L in LANGS} if comunes else {}
        ci = [c for c in comunes if all(per[L][c]["min_instr_por_paso"] for L in LANGS)]
        TI = {L: gmean([per[L][c]["min_instr_por_paso"] for c in ci]) for L in LANGS} if ci else {}
        vent = {L: min(T[M] / T[L] for M in LANGS if M != L) for L in LANGS} if T else {}
        brecha = {}
        for c in comunes:
            if c in per.get("Python/numpy", {}):
                bc = min(per[L][c]["cpu_us_paso"] for L in LANGS)
                brecha[c] = per["Python/numpy"][c]["cpu_us_paso"] / bc
        best[kern] = {"configuraciones": comunes, "por_lenguaje": per, "media_geom_cpu_us_paso": T, "ventaja": vent,
                      "media_geom_instr_por_paso": TI, "configs_instr": ci,
                      "numpy_sobre_mejor_compilado": brecha}
        # escalado con 2 hilos (variantes optimizadas)
        esc = {}
        for (b, k, N, K, th), r in rows.items():
            if k == kern and th == 2 and (b, k, N, K, 1) in rows:
                r1 = rows[(b, k, N, K, 1)]
                esc[f"{b}|{N}-{K}"] = {"aceleracion_pared": r1["pared_us_paso"] / r["pared_us_paso"],
                                       "cpu_2h_sobre_1h": r["cpu_us_paso"] / r1["cpu_us_paso"]}
        best[kern]["escalado_2_hilos"] = esc
    out["nucleos"] = best
    ga, gb = best["a"]["ventaja"], best["b"]["ventaja"]
    ganador = [L for L in LANGS if ga.get(L, 0) > 1.15 and gb.get(L, 0) > 1.15]
    if ganador:
        out["decision"] = {"via": "rendimiento (>15 % en a y en b)", "gana": ganador[0]}
    else:
        tot = regla["puntaje_cualitativo"]["totales_ponderados"]
        top = max(tot.values())
        cands = [L for L in LANGS if tot[L] == top]
        if len(cands) > 1:
            gm = {L: math.sqrt(best["a"]["media_geom_cpu_us_paso"][L] * best["b"]["media_geom_cpu_us_paso"][L]) for L in cands}
            cands = [min(gm, key=gm.get)]
        out["decision"] = {"via": "puntaje cualitativo (ninguno >15 % en a y en b)", "gana": cands[0], "puntajes": tot}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "resumen.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    cols = ["kernel", "N", "K", "lenguaje", "bin", "hilos", "rondas", "cpu_us_paso", "cpu_us_min", "cpu_us_max", "pared_us_paso",
            "ns_por_evento", "instr_por_paso", "instr_por_evento", "rss_mb", "setup_s", "syn_por_paso"]
    lines = ["\t".join(cols)]
    for r in sorted(rows.values(), key=lambda r: (r["kernel"], r["N"], r["K"], r["hilos"], r["cpu_us_paso"])):
        lines.append("\t".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    (RES / "tabla.tsv").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: {"ventaja": v["ventaja"], "gm": v["media_geom_cpu_us_paso"], "gmi": v["media_geom_instr_por_paso"],
                          "numpy": v["numpy_sobre_mejor_compilado"]} for k, v in best.items()}, indent=1, ensure_ascii=False))
    print(out["decision"])


if __name__ == "__main__":
    main()
