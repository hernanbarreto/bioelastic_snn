"""La versión 0.5.0 en los bancos externos: repartir el repaso en lugar de dormir (version05_criterios.json; README 6.41).

    BIOELASTIC_NUCLEO=1 python experiments/version05.py bancos <carpeta version04> | leer
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exp_externo as XE
import numpy as np
from examen import hp_sueno
from exp_desafios import ic
from exp_repaso import ConRepaso

C = json.loads((Path(__file__).resolve().parent / "version05_criterios.json").read_text())["bancos"]
SAL = XE.RAIZ / "results" / "version05" / "bancos"
ETA = {"smnist_mir": 0.03, "smnist_mir_comun": 0.1}
SEMILLAS = range(C["semillas"][0], C["semillas"][1] + 1)


class Reparte(ConRepaso):
    def __init__(self, *a, **kw):
        super().__init__(*a, goteo=True, **kw)


def una(banco: str, red: str, s: int) -> dict:
    ap = "h3c_lo_vm" if red == "sin_repaso" else "h3c_lo_vm_se"
    hp = {**XE._hp_vm(ap, ETA[banco]), "retro": 0.0} if red == "sin_repaso" else {"eta": ETA[banco], "eps": 0.3, "retro": 0.0, **hp_sueno()}
    de_siempre = XE.RedTasas
    XE.RedTasas = Reparte if red == "v05" else de_siempre
    try:
        r = XE.correr(banco.removesuffix("_comun"), ap, hp, s)
    finally:
        XE.RedTasas = de_siempre
    return {"semilla": s, "final": r["A"], "en_linea": r["en_linea"], "cpu": r["cpu_s"]}


def bancos(carpeta: str) -> None:
    SAL.mkdir(parents=True, exist_ok=True)
    for b in C["bancos"]:
        V = {r["semilla"]: r for f in (Path(carpeta) / b).glob("v04_4*.json") for r in json.loads(f.read_text())}
        for i, s in enumerate(SEMILLAS):
            for red in C["redes"]:
                f = SAL / b / red / f"s{s}.json"
                if f.exists():
                    continue
                if red == "v04" and s in V:
                    r = V[s]
                    if i == 0:
                        x = una(b, red, s)
                        assert (x["final"], x["en_linea"]) == (r["final"], r["en_linea"]), (b, x, r)
                else:
                    r = una(b, red, s)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
                print(b, red, s, round(r["final"], 3), round(r["en_linea"], 3), flush=True)


def leer() -> None:
    out = {}
    for b in C["bancos"]:
        D = {q: {s: json.loads(f.read_text()) for s in SEMILLAS if (f := SAL / b / q / f"s{s}.json").exists()} for q in C["redes"]}
        S = sorted(set.intersection(*map(set, D.values())))
        for k in ("final", "en_linea"):
            v = {q: np.array([D[q][s][k] for s in S]) for q in D}
            out[f"{b}:{k}"] = o = {"n": len(S), **{q: float(x.mean()) for q, x in v.items()},
                                  **{f"v05 menos {q}": {"dif": float((v["v05"] - v[q]).mean()), "ic975": list(map(float, ic(v["v05"] - v[q])))} for q in ("v04", "sin_repaso")}}
            print(b, k, json.dumps(o, ensure_ascii=False))
    (SAL / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"bancos": bancos, "leer": leer}[sys.argv[1]](*sys.argv[2:])
