"""Diseño: qué líneas son de la misma cosa se decide por grupo (marco.py), sobre el candidato. Semillas ya leídas.

    BIOELASTIC_NUCLEO=1 python experiments/diag_grupo.py correr|leer mundo desde hasta brazo,... [segundos]
Brazos: base (0.7.0), Z (el candidato sin limpia), ZL (el candidato); O: la onda por grupo; E: lo que hizo un acto se lee por grupo;
D: abrir una rama pone en duda qué líneas van juntas, sin borrarlo; N: lo mismo, solo para leer lo que hizo un acto.
"""
import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("BIOELASTIC_NUCLEO", "1")
import diag_cuerpo as D  # noqa: E402,I001  prepara el entorno antes de NumPy
import numpy as np  # noqa: E402

V, X = D.V, D.V.X
SAL = Path(X.RAIZ) / "results" / "grupo"
for b in ("base", "Z", "ZL"):
    for q, k in (("D", {"marco_duda": "todo"}), ("OD", {"marco_grupo": True, "marco_duda": "todo"}), ("N", {"marco_duda": "lee"}), ("ON", {"marco_grupo": True, "marco_duda": "lee"}), ("O", {"marco_grupo": True}), ("E", {"efecto_grupo": True}), ("OE", {"marco_grupo": True, "efecto_grupo": True})):
        X.CONDICIONES[f"cu_{b}{q}"] = {**X.CONDICIONES[f"cu_{b}"], **k}

# B: lo que vio hacer a sus actos sobrevive a abrir una rama con el mismo mapa (ramas.junta, de agent/evid)
for b in ("ZL", "ZLO"):
    X.CONDICIONES[f"cu_{b}B"] = {**X.CONDICIONES[f"cu_{b}"], "ramas": dict(X.CONDICIONES[f"cu_{b}"]["ramas"], junta=True)}


SUELTOS = {"atrapar": None, "viento": "atrapar", "montana": None, "pong": None, "carro": None, "acrobot": None, "breakout": None}


def cambio() -> dict:
    """Atrapar, se invierten los controles y vuelven los de siempre (exp_actos.cambio), con los intentos enteros."""
    K, at = X.criterios(), {"juego": "atrapar", "racha": 40, "tope": 40000, "quedarse": 10000}
    K["desafios"].update(propio=at, cambiado={**at, "tope": 20000, **V.A.CAMBIO["espejo"]})
    K["guiones"]["cambio"] = {"fases": ["propio", "cambiado", "propio"], "examen": 4000}
    return K


def suelto(m: str, b: str, s: int) -> dict:
    """Un juego solo: los intentos en orden, como una fase, y lo que sabe congelada."""
    from bioelastic.mundo import atrapar, nucleo
    L, j = D.V.L, SUELTOS[m] or m
    T = 200_000 if j == "breakout" else L.JUEGOS[j][0]
    cfg = atrapar.ConfigAtrapar(viento=2) if m == "viento" else None
    r = nucleo.vida(j, s, T, cerebro=X.con_cuerpo(X.CONDICIONES[f"cu_{b}"], j), cfg=cfg, examen=L.EXAMEN.get(j, 8_000))
    if j == "breakout":
        E = [e[2] for e in r["episodios"]]
        return {"premio, primer tercio": np.mean(E[:len(E) // 3]), "premio, último tercio": np.mean(E[-len(E) // 3:]), **{f"examen, {q}": np.mean([e[2] for e in z["episodios"]]) for q, z in r["examen"].items()}}
    I = "".join(str(int(x)) for x in L.aciertos(j, r, r["cfg"]))
    return {"fases": [{"nombre": m, "intentos": I}], "sabe_final": {q: {"acierto": float(np.mean(L.aciertos(j, z, r["cfg"]) or [0.0]))} for q, z in r["examen"].items()}}


def vivir(m: str, b: str, s: int) -> dict:
    if m in SUELTOS:
        r = suelto(m, b, s)
    elif m == "cambio":
        r = X.vivir_motor(m, f"cu_{b}", s, cambio())
    elif m in D.PROPIOS or m in (*V.GUIONES, V.VUELVE):
        r = X.vivir_motor(m, f"cu_{b}", s, D.PROPIOS[m]() if m in D.PROPIOS else V.criterios(m))
    else:
        r = V.A.vida(V.CR.get("como", {}).get(m, m), f"cu_{b}", s)
    return json.loads(json.dumps(r, default=float))


def ruta(m: str, b: str) -> Path:
    return SAL / m / f"{b}.jsonl.gz"                       # un renglón comprimido por vida: se agrega sin tocar lo anterior


def datos(m: str, b: str) -> dict:
    f = ruta(m, b)
    return {r["semilla_"]: r for r in map(json.loads, gzip.open(f, "rt"))} if f.exists() else {}


def correr(m: str, S, B, segundos: float) -> bool:
    fin, ya = time.time() + segundos, {b: set(datos(m, b)) for b in B}
    for s in S:
        for b in B:
            if s in ya[b]:
                continue
            if time.time() > fin:
                return False
            r = vivir(m, b, s)
            ruta(m, b).parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(ruta(m, b), "at") as f:
                f.write(json.dumps({"semilla_": s, **r}) + "\n")
    return True


def caidas(r: dict, n: int = 40) -> dict:
    """De cada fase ya dominada (n seguidos): acierto después, y cuántos bloques de n con menos de 85 %."""
    out = {}
    for k, f in enumerate(r["fases"]):
        I = f["intentos"]
        d = I.find("1" * n)
        fin = I[d + n:] if d >= 0 else ""
        out[f"{k} {f['nombre']}: acierto ya dominado"] = fin.count("1") / len(fin) if fin else np.nan
        out[f"{k} {f['nombre']}: caídas"] = sum(fin[i:i + n].count("1") < 0.85 * n for i in range(0, len(fin) - n + 1, n)) if d >= 0 else np.nan
        out[f"{k} {f['nombre']}: intentos en dominar"] = d + n if d >= 0 else len(I)
        if "t1" in f:
            out[f"{k} {f['nombre']}: pasos en dominar"] = (f["t1"] - f["t0"]) * (d + n if d >= 0 else len(I)) / max(1, len(I))
        out[f"{k} {f['nombre']}: primeros 40"] = I[:40].count("1") / max(1, len(I[:40]))
    for n, v in r.get("sabe_final", {}).items():
        out[f"final {n}"] = v["acierto"]
    return out


def leer(m: str, S, B) -> None:
    R = {b: datos(m, b) for b in B}
    S = [s for s in S if all(s in r for r in R.values())]
    q = (lambda r: caidas(r, 20 if m in ("montana", "pong", "carro", "acrobot") else 40)) if "fases" in next(iter(R[B[0]].values())) else (lambda r: {k: v for k, v in r.items() if isinstance(v, (int, float)) and k not in ("semilla_", "semilla", "segundos")})
    M = {b: [q(R[b][s]) for s in S] for b in B}
    print(f"\n== {m}, {len(S)} vidas por brazo; iguales a {B[0]}:", {b: sum(x == y for x, y in zip(M[B[0]], M[b])) for b in B[1:]})
    for k in M[B[0]][0]:
        y, t = np.array([r.get(k, np.nan) for r in M[B[0]]], float), []
        for b in B:
            x = np.array([r.get(k, np.nan) for r in M[b]], float)
            d = x - y
            e = 2.28 * np.nanstd(d, ddof=1) / max(1, np.isfinite(d).sum()) ** 0.5 if b != B[0] else 0.0
            t.append(f"{b} {np.nanmean(x):.4g}" + ("" if b == B[0] else f" ({np.nanmean(d):+.3g} ± {e:.2g}{'*' if abs(np.nanmean(d)) > e else ''})"))
        print(f"   {k:48s}", "  ".join(t))


if __name__ == "__main__":
    q, m, S, B = sys.argv[1], sys.argv[2], range(int(sys.argv[3]), int(sys.argv[4])), sys.argv[5].split(",")
    if q == "correr":
        print(m, B, "completa" if correr(m, S, B, float(sys.argv[6]) if sys.argv[6:] else 540.0) else "sigue")
    leer(m, S, B)
