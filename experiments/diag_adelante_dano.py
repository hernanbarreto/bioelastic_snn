"""¿Dónde puede romper mirar adelante? Pares contra el candidato (cu_ZL), con las medidas de cada mundo. Diseño: vidas ya leídas.

    python experiments/diag_adelante_dano.py correr|leer mundo,... desde hasta brazo,...
Brazos: los de diag_adelante.py (h8f30, h8f30+sortea+crece). Donde el candidato ya vivió esas semillas (agent/cand, results/candidato), se leen de ahí.
Mundos: los de diag_cuerpo.py y exp_version07.py; w4, acrobot, atrapar_viento (el viento corre la paleta a la izquierda un paso de cada dos).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import diag_memoria as D
import numpy as np

K, L = C.V.X.CONDICIONES, D.J.L
D.brazo = D.J.brazo = C.V.A.brazo = C.V.A.J.brazo = lambda b: dict(K[b])
SAL, HECHAS = C.SAL.parent / "diag" / "adelante_dano", Path("/home/claude/wt/cand/results/candidato")
SUELTOS = ("w4", "acrobot", "atrapar_viento")


def nombre(b: str) -> str:
    """El brazo como condición de exp_desafios.py: viejo, «8:30»; nuevo, «h8f30+sortea»."""
    if ":" in b:
        b = "h{}f{}".format(*b.split(":"))
    h, f, como = re.fullmatch(r"h(\d+)f([\d.]+)([+a-z]*)", b).groups()
    K[f"cu_{b}"] = {**K["cu_ZL"], "adelante": int(h), "adelante_fuerza": float(f), "adelante_como": ",".join(como.split("+")[1:])}
    return f"cu_{b}"


def suelta(m: str, c: str, s: int) -> dict:
    """Como exp_cuna.una: lo que costó cada llegada en la vida entera, y el viento."""
    if m == "w4":
        return D.vida(m, c, s)
    from bioelastic.mundo import atrapar, nucleo
    j = m.removesuffix("_viento")
    T, cfg = L.JUEGOS[j][0], atrapar.ConfigAtrapar(viento=2) if m == "atrapar_viento" else None
    r = nucleo.vida(j, s, T, cerebro=C.V.X.con_cuerpo(K[c], j), cfg=cfg, examen=L.EXAMEN[j])
    E = r["episodios"]
    out = {**L.dominio(L.aciertos(j, r, r["cfg"]), [e[1] for e in E], T, L.JUEGOS[j][1]), "gasto": r["gasto"] / T, "sabe": float(np.mean(L.aciertos(j, r["examen"]["mejor"], r["cfg"]) or [0.0]))}
    if j == "acrobot":
        u, n, t = np.array([e[4] for e in E], bool), np.array([e[3] for e in E], float), np.array([e[0] for e in E])
        ult = n[u & (t >= 2 * T // 3)]
        out |= {"trabada": float(not len(ult) or np.median(ult) > 130), "pasos_por_llegada": n.sum() / max(u.sum(), 1), "fallos": float((~u).sum()), "retorno": float(np.mean([e[2] for e in E[-100:]]))}
    return {k: float(v) for k, v in out.items()}


def correr(m: str, S, B: list[str]) -> None:
    for s in S:
        for c in B:
            f = SAL / m / c / f"s{s}.json"
            if f.exists():
                continue
            v = HECHAS / m / c / f.name
            if m in SUELTOS:
                if m == "w4" and v.exists():
                    continue
                D.J.N.XF._guardar(f, suelta(m, c, s))
            elif not v.exists():
                C.correr(m, [s], [c], SAL)


def datos(m: str, c: str, S) -> dict:
    R = {}
    for s in S:
        for d in (SAL, HECHAS) if m not in ("acrobot", "atrapar_viento") else (SAL,):
            f = d / m / c / f"s{s}.json"
            if f.exists():
                R[s] = json.loads(f.read_text())
                break
    return R


if __name__ == "__main__":
    que, M, S = sys.argv[1], sys.argv[2].split(","), range(int(sys.argv[3]), int(sys.argv[4]))
    B = ["cu_ZL", *(nombre(b) for b in sys.argv[5].split(","))]
    for m in M:
        if que == "correr":
            correr(m, S, B)
        R = {c: datos(m, c, S) for c in B}
        N = [s for s in S if all(s in r for r in R.values())]
        if len(N) < 2:
            continue
        if m in SUELTOS:
            Q = {c: {k: [{s: R[c][s][k] for s in N}] for k in R[c][N[0]]} for c in B}
        else:
            Q = {c: C.medidas(m, {s: R[c][s] for s in N}) for c in B}
        print(f"\n== {m}, {len(N)} pares; más o menos, 97.5 %", flush=True)
        for k in Q[B[0]]:
            V = {c: np.array([Q[c][k][0][s] for s in N], float) for c in B}
            x = V[B[0]]
            f = [f"base {np.nanmean(x):.4g}"]
            for c in B[1:]:
                d = V[c] - x
                e = 2.3 * np.nanstd(d, ddof=1) / np.isfinite(d).sum() ** 0.5
                f.append(f"{c[3:]} {np.nanmean(V[c]):.4g} ({np.nanmean(d):+.3g} ± {e:.2g}{'*' if abs(np.nanmean(d)) > e else ''})")
            print(f"   {k:48s}", "  ".join(f), flush=True)
