"""Notar al ver: ¿sirve reconocer que cambió el desafío sin esperar los fallos? (experiments/ver_criterios.json; bioelastic/mundo/ramas.py).

    python experiments/exp_ver.py correr [mundo]      # lo que falta, por semilla; retoma. Con BIOELASTIC_NUCLEO=1
    python experiments/exp_ver.py leer
"""
from __future__ import annotations

import json
import sys

import exp_desafios as X
import exp_forma as F
import exp_repaso as R
import numpy as np

CRIT = X.RAIZ / "experiments" / "ver_criterios.json"
SALIDA = X.RAIZ / "results" / "ver"
FORMAS = ("suf_ram_ver", "suf_ram_ver_des")
NACE = 4000        # el período crítico: las ramas cuentan los pasos desde que termina


def criterios() -> tuple[dict, dict]:
    """Los de esta medición, y los de la vida de desafíos con el guion del espejo."""
    C, K = json.loads(CRIT.read_text()), X.criterios()
    K["desafios"] = {**K["desafios"], **C["desafios"]}
    K["guiones"] = {**K["guiones"], **C["guiones"]}
    return C, K


def condiciones(C: dict, mundo: str) -> list[str]:
    return [c for c in C["condiciones"] if mundo in C["mundos_de"].get(c, C["semillas"])]


def correr(solo: str | None = None) -> None:
    C, K = criterios()
    X.SALIDA = SALIDA
    for mundo in C["semillas"]:
        if solo not in (None, mundo):
            continue
        for a, b in F.rango(C, mundo):
            if mundo not in ("w4", "pong"):
                X.correr(mundo, condiciones(C, mundo), range(a, b), K)
                continue
            for s in range(a, b):
                for c in condiciones(C, mundo):
                    f = SALIDA / mundo / c / f"s{s}.json"
                    if not f.exists():
                        R._guardar(f, F.vida(mundo, c, s))


def por_la_vista(r: dict, desde: int) -> int:
    """Cuántas veces cambió de rama por lo que veía, desde esa fase."""
    t = r["fases"][desde]["t0"] - NACE
    return sum(h[1] == "ve otra" and h[0] >= t for h in r.get("ramas", []))


def medidas(mundo: str, L: dict, K: dict) -> dict[str, tuple]:
    if mundo != "espejo":
        return F.medidas(mundo, L, K)
    d = lambda i: {s: X.hasta_dominar(r["fases"][i], K) for s, r in L.items()}  # noqa: E731
    return {"dominar_el_espejo": (d(1), -1, False), "volver_a_dominar": (d(2), -1, False),
            "primeros_40_al_volver": ({s: float(np.mean(r["fases"][2]["primeros"])) for s, r in L.items()}, 1, True)}


def leer() -> dict:
    C, K = criterios()
    out, vista, nivel = {}, {}, {}
    for mundo in C["semillas"]:
        M, faltan = {}, []
        for c in condiciones(C, mundo):
            S = [s for a, b in F.rango(C, mundo) for s in range(a, b)]
            L = {s: json.loads(f.read_text()) for s in S if (f := SALIDA / mundo / c / f"s{s}.json").exists()}
            if len(L) < len(S):
                faltan.append(f"{c}: {len(L)} de {len(S)}")
                continue
            M[c] = medidas(mundo, L, K)
            nivel.setdefault(mundo, {})[c] = {k: float(np.nanmean(list(x[0].values()))) for k, x in M[c].items()}
            if "_ver" in c and mundo in ("calle", "espejo", "quietud", "quietud_carro"):
                n = [por_la_vista(r, 1) for r in L.values()]
                vista.setdefault(mundo, {})[c] = {"vidas": len(n), "cambian": float(np.mean(np.array(n) > 0)), "por_vida": float(np.mean(n)),
                                                  "por_vida_primera_fase": float(np.mean([por_la_vista(r, 0) for r in L.values()]) - np.mean(n))}
        if faltan:
            sys.exit(f"{mundo}: la tanda no está completa, no se mira ({'; '.join(faltan)})")
        for a, b in C["comparaciones"]:
            if a in M and b in M:
                o = out.setdefault(f"{a} contra {b}", {}).setdefault(mundo, {})
                for k, (x, signo, prop) in M[a].items():
                    y = M[b][k][0]
                    S = sorted(s for s in set(x) & set(y) if np.isfinite(x[s]) and np.isfinite(y[s]))
                    if len(S) > 1:
                        o[k] = X.comparar([x[s] for s in S], [y[s] for s in S], signo, techo=prop)
    for q in out.values():
        q["resumen"] = {e: [f"{m}: {k}" for m, z in q.items() if m != "resumen" for k, v in z.items() if v["estado"] == e] for e in ("gana", "daña", "duda")}
    out["cambios_por_la_vista"], out["nivel"] = vista, nivel
    out["refutaciones"] = {c: refutaciones(out, c) for c in FORMAS}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


def refutaciones(o: dict, c: str) -> dict[str, bool]:
    """que_la_refuta, tal como está escrito en los criterios."""
    v = o["cambios_por_la_vista"]
    contra = lambda b, m, k: o[f"{c} contra {b}"][m][k]["estado"]  # noqa: E731
    visitas = [f"visitas_{x}" for x in ("carro", "bajo", "alto")]
    return {
        "se_deja_enganar": any(v[m][c]["cambian"] > 0.2 for m in ("calle", "espejo"))
        or contra("suf_ram", "calle", "dominar_el_cruce") == "daña" or contra("suf_ram", "espejo", "dominar_el_espejo") == "daña",
        "cambia_sin_motivo": any(v[m][c]["cambian"] > 0.2 for m in ("quietud", "quietud_carro")),
        "no_nota_antes": o["nivel"]["secuencia"][c]["visitas_bajo"] <= 0.94
        or not any(contra("suf_ram_rec2", "secuencia", k) == "gana" for k in visitas),
        "no_recupera_el_alto": contra("duerme", "secuencia", "dominar_alto") == "daña",
        "no_recupera_la_quietud": contra("suf_ram_rec2", "quietud_carro", "acierto") != "gana"}


if __name__ == "__main__":
    {"correr": correr, "leer": leer}[sys.argv[1]](*sys.argv[2:])
