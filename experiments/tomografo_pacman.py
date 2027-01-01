"""El tomógrafo: el Pac-Man chico por dentro, con la misma semilla sin mirar adelante y mirando (mundo/adelante.py).

    TOMOGRAFO_RAIZ=<carpeta con el código de mirar adelante> nice -n 15 python experiments/tomografo_pacman.py 541001      # graba las dos vidas y arma la página
    python experiments/tomografo_pacman.py --pagina

Las dos vidas enteras se graban con la referencia en Python, con ganchos que solo leen, y cada paso se compara con el núcleo. Los intentos que se muestran los
elige una regla escrita acá (`elegir`), no el resultado.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import tomografo as T
import numpy as np

SALIDA, b64, AQUI = T.SALIDA, T.b64, Path(__file__).resolve().parent
PASOS, TARDE = 50_000, 40_000
F_LEC = AQUI / "tomografo_pacman.json"


def blando(z: np.ndarray, t: float) -> np.ndarray:
    q = np.exp((z - z.max()) / max(t, 1e-3))
    return q / q.sum()


def grabar(brazo: str, s: int) -> dict:
    import diag_adelante as DA
    v = T.VidaSuelta("pacman", s, PASOS, DA.brazo(brazo, "pacman"))
    ag, o, R = v.agente(), v.m.observar(), v.r["registro"]
    r, L = ag.red, v.m.lab
    ade, toma, tm = r.ade, {}, T.Tomografo(ag)
    if ade is not None:
        original = ade.prefiere

        def prefiere(logit):
            toma["antes"] = logit.copy()
            original(logit)
            toma["despues"] = logit.copy()
        ade.prefiere = prefiere
    filas, sabe = [], []
    while v.m.t < PASOS:
        t, m = v.m.t, v.m
        d = {"t": t, "ep": len(m.episodios), "k": m.k, "yo": m.cuerpo, "el": m.donde[0], "bol": sorted(m.bolitas), "va": L.va[m.cuerpo], "dist": [int(L.dist[q, m.donde[0]]) if q >= 0 else -1 for q in L.va[m.cuerpo]]}
        a = ag.paso(o)
        pi = r.pi.copy()
        d.update(a=int(a), pi=pi)
        if ade is not None:
            z = toma["despues"]
            temp = r._temp if r.rastro > 0 else tm.temperatura
            d.update(sin=blando(toma["antes"], float(temp)), con=blando(z, float(temp)), p=ade.p.copy(), s=ade.sabe())
            if t % 500 == 0:
                sabe.append([t, *np.round(d["s"][:, 1], 3).tolist()])
        filas.append(d)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if tuple(R[t]) != (a, float(ag.spikes), float(ag.sinapsis), float(o.E), float(r.valor)):
            raise SystemExit(f"{brazo}: en el paso {t + 1} la vida no es la del núcleo")
        if m.t % 10_000 == 0:
            print("  ", brazo, m.t, flush=True)
    E = v.m.episodios
    if ade is not None:
        print("   mayor diferencia entre la probabilidad rehecha y la usada:", max(float(np.abs(d["con"] - d["pi"]).max()) for d in filas), flush=True)
        print("   pasos en que difiere más de 1e-9:", sum(float(np.abs(d["con"] - d["pi"]).max()) > 1e-9 for d in filas), flush=True)
    return {"filas": filas, "E": E, "sabe": sabe, "total": v.m.total}


def final(e: list, total: int) -> str:
    return "come" if e[2] == total else "atrapa" if e[4] else "tiempo"


def elegir(con: dict, sin: dict) -> dict:
    """Los intentos que se muestran. Con: el primero de la vida, y el primero después del paso TARDE que come todo y en el que, con el perseguidor a 2 o menos, lo que
    anuncia le cambió el acto preferido por otro que lo aleja, y lo hizo. Sin: el primero de la vida y el primero que empieza después del mismo paso."""
    cambio = None
    for d in con["filas"]:
        if d["t"] >= TARDE and d["ep"] < len(con["E"]) and final(con["E"][d["ep"]], con["total"]) == "come" and 0 < d["dist"][0] <= 2:
            x, y = int(d["sin"].argmax()), int(d["con"].argmax())
            if x != y and d["a"] == y and d["dist"][y] > max(d["dist"][x], 0) and d["dist"][x] >= 0:
                cambio = d
                break
    tarde = next(i for i, e in enumerate(sin["E"]) if e[0] >= TARDE)
    return {"con": [0, cambio["ep"]], "sin": [0, tarde], "paso": cambio["k"]}


def ventana(v: dict, ep: int, celdas: list) -> dict:
    F = [d for d in v["filas"] if d["ep"] == ep]
    e = v["E"][ep]
    out = {"t0": e[0], "n": ep + 1, "fin": final(e, v["total"]), "comio": int(e[2]), "pasos": [{"yo": celdas[d["yo"]], "el": celdas[d["el"]], "bol": [celdas[b] for b in d["bol"]], "a": d["a"], "pi": np.round(d["pi"], 3).tolist(),
           "pared": [q < 0 for q in d["va"]], "dist": d["dist"], **({"sin": np.round(d["sin"], 3).tolist()} if "sin" in d else {})} for d in F]}
    if "p" in F[0]:
        out["p"], out["s"] = b64(np.rint(np.array([d["p"] for d in F]) * 255).astype(np.uint8)), np.round([d["s"] for d in F], 3).tolist()
    return out


def cuenta(v: dict) -> dict:
    """En el último quinto de la vida, con el perseguidor a 2 o menos por el camino más corto."""
    F = [d for d in v["filas"] if d["t"] >= TARDE and 0 < d["dist"][0] <= 2]
    cerca = lambda d, a: d["dist"][a] < 0 or d["dist"][a] <= d["dist"][0]  # noqa: E731   contra la pared, quieta o hacia él: no se aleja
    out = {"veces": len(F), "no se aleja": float(np.mean([cerca(d, d["a"]) for d in F]))}
    if "sin" in F[0]:
        out.update({"cambia": float(np.mean([d["sin"].argmax() != d["con"].argmax() for d in F])), "no se alejaba": float(np.mean([cerca(d, int(d["sin"].argmax())) for d in F])), "no se aleja, prefiere": float(np.mean([cerca(d, int(d["con"].argmax())) for d in F]))})
    E = [e for e in v["E"] if e[1] > TARDE]
    return {**out, **{q: float(np.mean([final(e, v["total"]) == q for e in E])) for q in ("come", "atrapa", "tiempo")}, "intentos": len(E)}


def resumen(v: dict, celdas: list, eps: list) -> dict:
    E = v["E"]
    curva = [float(np.mean([final(e, v["total"]) == "come" for e in E if i * PASOS / 20 < e[1] <= (i + 1) * PASOS / 20] or [np.nan])) for i in range(20)]
    bol = [float(np.mean([e[2] for e in E if i * PASOS / 20 < e[1] <= (i + 1) * PASOS / 20])) for i in range(20)]
    return {"curva": np.round(curva, 3).tolist(), "bolitas": np.round(bol, 2).tolist(), "sabe": v["sabe"], "intentos": len(E), "cuenta": cuenta(v), "ventanas": [ventana(v, e, celdas) for e in eps]}


def pagina() -> Path:
    d = json.loads((SALIDA / "pacman.json").read_text())
    d["lectura"] = json.loads(F_LEC.read_text()) if F_LEC.exists() else []
    madre, base = (AQUI / "tomografo.html").read_text(), (AQUI / "tomografo_pacman.html").read_text()
    for z in ("estilo", "comun"):
        base = base.replace(f"/*{z.upper()}*/", "".join(x.split(f"/*</{z}>*/")[0] for x in madre.split(f"/*<{z}>*/")[1:]))
    f = SALIDA / "pacman.html"
    f.write_text(base.replace("/*DATOS*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


if __name__ == "__main__":
    if sys.argv[1] != "--pagina":
        from bioelastic.mundo import pacman as P
        s, L = int(sys.argv[1]), P.Laberinto(P.J1.mapa)
        sin, con = grabar("base", s), grabar("h8f30", s)
        q = elegir(con, sin)
        d = {"semilla": s, "pasos": PASOS, "mapa": list(P.J1.mapa), "actos": ["quieta", "izquierda", "derecha", "arriba", "abajo"], "distancias": 8, "paso": q["paso"],
             "sin": resumen(sin, L.celdas, q["sin"]), "con": resumen(con, L.celdas, q["con"])}
        (SALIDA / "pacman.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), default=float))
        print(json.dumps({k: d[k]["cuenta"] for k in ("sin", "con")}, ensure_ascii=False), q)
    if (AQUI / "tomografo_pacman.html").exists():
        pagina()
