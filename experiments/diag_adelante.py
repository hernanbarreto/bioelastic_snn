"""Mirar adelante (mundo/adelante.py) sobre el candidato (cu_ZL). Diseño: semillas 541000 a 544999; un piloto no confirma nada.

    python experiments/diag_adelante.py correr mundo "brazo;..." desde hasta pasos | leer mundo pasos [cuartos]
Brazos: base; h<distancias>f<fuerza>, por ejemplo h8f30, y h8f30+sortea+crece con lo que está en estudio (adelante.rs); con q al final, media vida sin la pieza y después todo lo demás congelado. Mundos: pacman (J1), pacman2 (J2), atrapar, pong, carro, breakout...
"""
from __future__ import annotations

import json
import re
import sys
import time

import diag_cuerpo as C  # noqa: I001  primero: prepara el entorno del núcleo antes de NumPy
import numpy as np
from bioelastic.mundo import nucleo
from bioelastic.mundo import pacman as P

SAL = C.SAL.parent / "diag" / "adelante"


def brazo(b: str, mundo: str) -> dict:
    k = C.V.X.con_cuerpo(dict(C.V.X.CONDICIONES["cu_ZL"]), mundo)
    k["marco"] = k["marco"] / len(k["marco_ejes"]) if k.get("marco") else 0.0          # con más ejes no pesa más: se reparte
    if b == "base":
        return k
    h, f, _, como = re.fullmatch(r"h(\d+)f([\d.]+)(q?)([+a-z]*)", b).groups()
    return {**k, "adelante": int(h), "adelante_fuerza": float(f), "adelante_como": ",".join(como.split("+")[1:])}


def vida(m: str, b: str, s: int, T: int) -> dict:
    p = nucleo.pedido(m.rstrip("2"), s, T, cerebro=brazo(b, m.rstrip("2")), examen=10_000, serie=T // 10, **({"cfg": P.J2} if m == "pacman2" else {}))
    if re.match(r"h\d+f[\d.]+q", b):                     # la primera mitad de la vida sin mirar adelante; después todo lo demás congelado, y solo eso aprende
        p["adelante_desde"] = T // 2
    r = nucleo.vidas([p])[0]
    return {k: r[k] for k in ("episodios", "E_final", "spikes_por_paso", "sinapsis_por_paso", "ramas", "suficiencia", "serie") if k in r} | {
        "examen": {q: r["examen"][q]["episodios"] for q in ("azar", "mejor")}, "cuenta": {k: r["cuenta"][k] for k in ("syn_adelante", "pasos_sabe", "caso_adelante")}}


def bien(m: str, E: list) -> dict:
    if m in ("pacman", "pacman2"):
        return P.resumen(E, 9 if m == "pacman" else 74)
    return {"intentos": len(E), "retorno": float(np.mean([e[2] for e in E])) if E else float("nan"), "largo": float(np.mean([e[3] for e in E])) if E else float("nan")}


def correr(m: str, brazos: list[str], a: int, z: int, T: int) -> None:
    for s in range(a, z):
        for b in brazos:
            f = SAL / m / f"{T // 1000}k" / b / f"s{s}.json"
            if f.exists():
                continue
            c0 = time.process_time()
            r = vida(m, b, s, T)
            f.parent.mkdir(parents=True, exist_ok=True)
            d = {"curva": [bien(m, [e for e in r["episodios"] if i * T / 10 < e[1] <= (i + 1) * T / 10]) for i in range(10)], "final": bien(m, [e for e in r["episodios"] if e[1] > 0.8 * T]),
                 **{q: bien(m, r["examen"][q]) for q in ("azar", "mejor")}, **{k: r.get(k) for k in ("E_final", "spikes_por_paso", "sinapsis_por_paso", "ramas", "suficiencia", "cuenta")}}
            f.write_text(json.dumps(d))
            q = {"pacman": "come todo", "pacman2": "bolitas"}.get(m, "retorno")
            print(m, b, s, {k: {x: round(v, 3) for x, v in d[k].items()} for k in ("final", "azar", "mejor")}, "curva", [round(x[q], 2) for x in d["curva"]],
                  f"sabe {r['cuenta']['pasos_sabe'] / T:.2f}, sinapsis {r['sinapsis_por_paso']:.0f}, {time.process_time() - c0:.0f} s", flush=True)


def leer(m: str, T: int) -> None:
    for d in sorted((SAL / m / f"{T // 1000}k").glob("*")):
        R = [json.loads(f.read_text()) for f in sorted(d.glob("s*.json"))]
        for q in ("final", "azar", "mejor"):
            print(f"{m} {d.name:10s} n{len(R):3d} {q:6s}", "  ".join(f"{k} {np.nanmean([r[q][k] for r in R]):.3f}" for k in R[0][q]))


if __name__ == "__main__":
    q, m, *r = sys.argv[1:]
    leer(m, int(r[0])) if q == "leer" else correr(m, r[0].split(";"), *map(int, r[1:4]))
