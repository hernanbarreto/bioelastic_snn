"""El tomógrafo: la batería con precios reales, por dentro. La misma red sin y con «invierte» (bioelastic/mundo/bateria.py, cerebro.py).

    TOMOGRAFO_RAIZ=<carpeta con el código de invierte> nice -n 15 python experiments/tomografo_bateria.py NSW 1999 530000     # graba las dos vidas y arma la página
    python experiments/tomografo_bateria.py --pagina

Las dos vidas enteras se graban con la referencia en Python, con ganchos que solo leen, y cada paso se compara con el núcleo. Los días que se muestran los elige
una regla escrita acá (`elegir`), no el resultado. Las reglas sin red se corren en el mismo mundo.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import tomografo as T
import numpy as np

SALIDA, AQUI = T.SALIDA, Path(__file__).resolve().parent
F_LEC = AQUI / "tomografo_bateria.json"
sys.path[:0] = [str(T.RAIZ / "experiments"), str(T.RAIZ / "experiments" / "reales")]


def grabar(brazo: str, region: str, anio: int, s: int) -> dict:
    import diag_invertir as I
    import exp_luz as X
    from bioelastic.mundo import bateria as B
    from bioelastic.mundo import juegos, nucleo
    k = dict(I.K[f"inv_{brazo}"])
    R = nucleo.vidas([nucleo.pedido_bateria(X.mundo(region, anio), s, cerebro=dict(k), registrar=True)])[0]["registro"]
    T.X.PG.VERSIONES["_bateria"] = k
    ag, m = juegos.AgenteCerebro(B.Interfaz, s, "_bateria"), X.mundo(region, anio)
    o, r, F, vistas = m.observar(), ag.red, [], []
    while m.quedan:
        t, antes, E0 = m.t, m.carga, m.E
        a = ag.paso(o)
        vuelve, espera, V = float(r._vuelve), float(r.suspenso), float(ag.V_prev)           # de lo que pasó en la media hora anterior
        if t:
            F[-1]["vuelve"] = vuelve
        pi = r.pi.copy()
        if m.quedan <= 7 * B.DIA:
            vistas.append((o, int(ag.accion)))
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
        g = m.cfg.basal + m.cfg.por_spike * ag.spikes + m.cfg.por_sinapsis * ag.sinapsis
        F.append({"a": int(a), "pi": pi, "carga": antes, "queda": m.carga, "plata": m.dinero[-1], "precio": float(m.c.precio[m.i - 1]), "habitual": float(m.c.habitual[m.i - 1]),
                  "da": float(o.r_juego), "V": V, "espera": espera, "vuelve": 0.0, "mh": int(m.c.media_hora[m.i - 1]), "gasto": float(g), "E0": E0})
        if tuple(R[t]) != (a, float(ag.spikes), float(ag.sinapsis), float(o.E), float(ag.V_prev)):
            raise SystemExit(f"{brazo}: en el paso {t + 1} la vida no es la del núcleo")
        if m.t % 10_000 == 0:
            print("  ", brazo, m.t, flush=True)
    # qué espera de tener carga: la última semana otra vez, con una copia que no aprende, cambiando solo la carga que ve
    q = np.zeros(B.NIVELES + 1)
    for o, previo in vistas[::3]:
        for c in range(B.NIVELES + 1):
            x = o.lineas.copy()
            x[B.DESDE[4]:B.DESDE[5]] = 0.0
            x[B.DESDE[4] + c] = 1.0
            z = copy.deepcopy(r)
            z.plasticidad = "congelada"
            q[c] += float(z.percibir(np.concatenate([B.Interfaz.codificar(o._replace(lineas=x), previo), [float(np.clip(2.0 * (ag.g.E_eq - o.E) / ag.g.E_eq, 0.0, 1.0)), 1.0]]), None))
    return {"filas": F, "espera_carga": (q / len(vistas[::3])).tolist(), "fin": m}


def elegir(con: list[dict]) -> dict:
    """Dos días seguidos desde la medianoche. El comienzo: los dos primeros. Un día común: en el último cuarto de la vida con la pieza, los dos días que
    ganaron más cerca de la mediana de ese cuarto. El mejor: los dos que más ganaron en ese cuarto."""
    i0 = next(i for i, f in enumerate(con) if f["mh"] == 0)
    d = [(i, sum(f["plata"] for f in con[i:i + 96])) for i in range(i0, len(con) - 95, 48)]
    tarde = [x for x in d if x[0] >= 0.75 * len(con)]
    med = float(np.median([x[1] for x in tarde]))
    return {"Un día común": min(tarde, key=lambda x: abs(x[1] - med))[0], "El que más ganó": max(tarde, key=lambda x: x[1])[0], "Recién nacida": d[0][0]}


def tramo(F: list[dict], i: int, n: int = 96) -> list[list]:
    """Por media hora: acto, carga con que llega, carga que le queda, plata, precio, lo que siente en dólares, lo que espera en suspenso en dólares, y las tres probabilidades."""
    out = []
    for f in F[i:i + n]:
        u = 0.05 / f["habitual"]
        out.append([f["a"], f["carga"], f["queda"], round(f["plata"], 2), round(f["precio"], 2), round((f["da"] + f["vuelve"]) / u, 2), round(f["espera"] / u, 1), *np.round(f["pi"], 2).tolist()])
    return out


def resumen(v: dict) -> dict:
    F = v["filas"]
    p = np.array([f["plata"] for f in F])
    dias = np.add.reduceat(p, np.arange(0, len(p), 48))
    tarde = F[3 * len(F) // 4:]
    cuenta = lambda q: np.bincount([f["mh"] // 2 for f in tarde if q(f)], minlength=24).tolist()  # noqa: E731
    med = lambda q: float(np.median([f["precio"] for f in tarde if q(f)] or [np.nan]))  # noqa: E731
    orden = np.sort(dias)[::-1]
    return {"acumula": np.round(np.cumsum(dias), 1).tolist(), "por_dia": float(p.sum() / (len(p) / 48)), "mitades": [float(x.sum() / (len(x) / 48)) for x in np.array_split(p, 2)], "total": float(p.sum()),
            "compra": cuenta(lambda f: f["queda"] > f["carga"]), "vende": cuenta(lambda f: f["queda"] < f["carga"]), "compra_a": med(lambda f: f["queda"] > f["carga"]), "vende_a": med(lambda f: f["queda"] < f["carga"]),
            "espera_carga": v["espera_carga"], "diez_mejores": float(orden[:10].sum())}


def regla(nombre: str, region: str, anio: int) -> dict:
    import exp_luz as X
    from bioelastic.mundo import bateria as B
    m = X.mundo(region, anio)
    B.vivir(X.QUIENES[nombre](m, 0), m)
    p = np.array(m.dinero)
    return {"acumula": np.round(np.cumsum(np.add.reduceat(p, np.arange(0, len(p), 48))), 1).tolist(), "por_dia": float(p.sum() / (len(p) / 48)), "mitades": [float(x.sum() / (len(x) / 48)) for x in np.array_split(p, 2)], "total": float(p.sum())}


def pagina() -> Path:
    d = json.loads((SALIDA / "bateria.json").read_text())
    d["lectura"] = json.loads(F_LEC.read_text()) if F_LEC.exists() else []
    madre, base = (AQUI / "tomografo.html").read_text(), (AQUI / "tomografo_bateria.html").read_text()
    for z in ("estilo", "comun"):
        base = base.replace(f"/*{z.upper()}*/", "".join(x.split(f"/*</{z}>*/")[0] for x in madre.split(f"/*<{z}>*/")[1:]))
    f = SALIDA / "bateria.html"
    f.write_text(base.replace("/*DATOS*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


if __name__ == "__main__":
    if sys.argv[1] != "--pagina":
        region, anio, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        sin, con = (grabar(b, region, anio, s) for b in ("base", "invierte"))
        m, E = con["fin"], elegir(con["filas"])
        t0 = np.datetime64("1999-01-01T00:00") if anio == 1999 else np.datetime64(f"{anio}-01-01T00:00")
        # la primera media hora de la vida: la cinta empieza con el archivo, y la vida, 28 días después
        import exp_luz as X
        with np.load(X.B.DATOS / f"{region}.npz") as z:
            t0 = np.datetime64("1970-01-01T00:00") + np.timedelta64(int(z["t0"]) - 30 + (30 * X.B.MES if anio == 1999 else 0), "m")
        d = {"region": region, "anio": anio, "semilla": s, "pasos": m.t, "desde": str(t0), "sin": resumen(sin), "con": resumen(con), "reglas": {q: regla(q, region, anio) for q in ("hora", "perfil", "optimo")},
             "tramos": [{"nombre": n, "i": i, "cuando": str(t0 + np.timedelta64(30 * i, "m")), "con": tramo(con["filas"], i), "sin": tramo(sin["filas"], i)} for n, i in E.items()]}
        (SALIDA / "bateria.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), default=float))
        for n in ("sin", "con"):
            print(n, {k: v for k, v in d[n].items() if k not in ("acumula",)})
        print({n: (round(v["por_dia"], 1), np.round(v["mitades"], 1).tolist()) for n, v in d["reglas"].items()}, E, d["desde"], [x["cuando"] for x in d["tramos"]])
    if (AQUI / "tomografo_bateria.html").exists():
        pagina()
