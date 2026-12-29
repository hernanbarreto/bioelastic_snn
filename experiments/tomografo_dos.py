"""El tomógrafo, comparar: dos versiones de la red con la misma semilla y el mismo mundo. Dónde se separan, qué pieza lo hizo y en qué termina.

    TOMOGRAFO_RAIZ=<carpeta con el código de las dos> nice -n 15 python experiments/tomografo_dos.py espejo          # mide, comprueba y arma la página
    TOMOGRAFO_RAIZ=<...> python experiments/tomografo_dos.py --pagina espejo                                         # solo rearma la página

Las dos vidas se graban con los mismos ganchos de tomografo.py, que solo leen, y cada una se compara con la que mide el núcleo.
Las piezas: la versión A con una sola pieza de B, y B con una sola pieza de A. La primera que se separa de A en el mismo paso que B es la que lo hizo.
Es una sola vida: dice qué pasó en ella, no cuánto pasa.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import tomografo as T                       # primero: pone la carpeta del código
import exp_desafios as X
import numpy as np

SALIDA, b64 = T.SALIDA, T.b64
AQUI = Path(__file__).resolve().parent

# las piezas que separan la 0.6.0 (en exp_desafios se llama hr; la que ahí se llama v06 es una prueba anterior) de version07 (hr_todo): (nombre, sus argumentos en B)
PIEZAS_07 = [
    ("Nota cuando sus actos hacen otra cosa", {"ramas.actos": True}),
    ("Averigua dónde está lo que no ubica, y acomoda su mapa", {"averigua": 12.0, "marco_onda": 8}),
    ("Prueba por turnos lo que ya sabe", {"ramas.turnos": "nuevo"}),
    ("Toma lo nunca visto como otra situación", {"ramas.nunca_visto": True}),
]


def leer(k: dict, q: str):
    a, _, b = q.partition(".")
    return (k.get(a) or {}).get(b) if b else k.get(a)


def con(k: dict, cambios: dict, de: dict | None = None) -> dict:
    """k con esos argumentos cambiados; con `de`, los valores que tienen en esa otra versión."""
    k = {**k, "ramas": dict(k["ramas"])}
    for q, v in cambios.items():
        if de is not None:
            v = leer(de, q)
        a, _, b = q.partition(".")
        d = k[a] if b else k
        if v is None:
            d.pop(b or a, None)
        else:
            d[b or a] = v
    return k


def versiones(a: str, b: str, piezas) -> dict[str, dict]:
    A, B = X.CONDICIONES[a], X.CONDICIONES[b]
    todo = {q: v for _, c in piezas for q, v in c.items()}
    norm = lambda k: json.dumps({q: v for q, v in {**k, **{f"ramas.{r}": w for r, w in k["ramas"].items()}}.items() if q != "ramas" and v is not None}, sort_keys=True, default=str)
    if norm(con(A, todo)) != norm(con(B, {})):
        raise SystemExit(f"las piezas no llevan de {a} a {b}:\n{norm(con(A, todo))}\n{norm(B)}")
    out = {"A": A, "B": B}
    for i, (_, c) in enumerate(piezas):
        out[f"A+{i}"] = con(A, c)
        out[f"B-{i}"] = con(B, c, A)
    return out


def vida(clave: str, k: dict, guion: str, semilla: int, medida=None):
    X.CONDICIONES[f"_dos_{clave}"] = k
    v = T.VidaDesafios(guion, semilla, medida, red=f"_dos_{clave}")
    return v, v.agente()


def domina(f: dict) -> int | None:
    return (f.get("t_racha") or {}).get("40")


class Ventana:
    """Un tramo de una de las dos vidas, contado desde que empieza su juego: lo que se ve, lo que decide y de dónde le sale."""
    SERIES = ("E", "evidencia")

    def __init__(self, v, t0: int):
        self.t0, self.juego = t0, v.juego()
        self.G = v.grupos()
        self.f = {k: [] for k in ("cuadro", "a", "hace", "pi", "intento", "estado", "h", "aporta", *self.SERIES)}

    def anotar(self, tm, a: int, o, x: int, cuadro) -> None:
        r, f = tm.red, self.f
        te = r._temp if r.rastro > 0 else tm.temperatura
        A = r.W_a.w * r.phi / te
        cortes = np.cumsum([0, *[g["n"] for g in self.G], len(r._e[1]), len(r._e[2])])
        partes = [A[:, i:j].sum(1) for i, j in zip(cortes, [*cortes[1:], A.shape[1]])]        # la entrada por grupos, las dos ocultas y el marco propio
        z = np.sum(partes, 0)
        d = np.log(np.maximum(r.pi, 1e-300)) - z
        partes.append(d - d.mean())                                # lo que falta para la probabilidad con que eligió: turnos, averiguar, explorar
        for k, q in (("cuadro", cuadro), ("a", int(r._a_prev)), ("hace", int(a)), ("intento", int(x)), ("estado", tm.estado()), ("E", float(o.E)), ("evidencia", tm.evidencia()[0]),
                     ("pi", np.rint(r.pi * 255).astype(np.uint8)), ("h", np.rint(np.clip(np.concatenate(r._e[1:3]), 0, 1) * 255).astype(np.uint8)),
                     ("aporta", np.array(partes, np.float32))):
            f[k].append(q)

    def cerrar(self) -> dict:
        f = self.f
        return {"t0": self.t0, "T": len(f["a"]), "juego": self.juego, "cuadro": f["cuadro"], "partes": [*["Líneas sin uso" if g.get("sobra") else g["nombre"] for g in self.G], "Oculta 1", "Oculta 2", "Marco propio", "Averiguar y turnos"],
                **{k: b64(np.array(f[k], np.int8)) for k in ("a", "hace", "intento", "estado")}, **{k: b64(np.array(f[k])) for k in ("pi", "h")},
                **{k: b64(np.array(f[k], np.float32)) for k in ("aporta", *self.SERIES)}}


def grabar_una(clave: str, k: dict, c: dict, ventanas, medida=None) -> dict:
    """La vida entera, con sus hechos y sus ventanas. ventanas: (nombre, juego que empieza, desde, hasta), contadas desde ese comienzo."""
    v, ag = vida(clave, k, c["guion"], c["semilla"], medida)
    tm, o = T.Tomografo(ag), v.m.observar()
    F0 = [f["t0"] for f in v.medida["fases"]]
    ab = [(n, F0[f] + a, F0[f] + b) for n, f, a, b in ventanas]
    hechos, ramas, busca, intentos, W, pis, actos = [], [], [], [], {}, [], []
    antes_r = antes_e = None
    while not v.fin():
        t = v.m.t
        tm.antes = ag.red.ram.actual
        x = v.intento(o)
        dentro = [q for q in ab if max(q[1], 0) <= t < q[2]]
        cuadro = v.cuadro() if dentro else None
        a = ag.paso(o)
        nuevos = [[t, *h] for h in tm.hechos()]
        busca += [[t, b] for b in tm.busca]
        tm.busca = []
        q, est = tm.ramas(), tm.estado()
        if q != antes_r:
            ramas.append([t, q])
            antes_r = q
        if est != antes_e:
            nuevos.append([t, "estado", antes_e, est])
            antes_e = est
        hechos += nuevos
        if x >= 0:
            intentos.append([t, x])
        for n, *_ in dentro:
            if n not in W:
                W[n] = Ventana(v, t)
            W[n].anotar(tm, a, o, x, cuadro)
        pis.append(ag.red.pi.copy())
        actos.append(int(a))
        o = v.m.paso(a, ag.spikes, ag.sinapsis)
    tm.soltar()
    mal = v.comprobar(ag, [])
    if mal:
        raise SystemExit(f"{clave}: la vida grabada no es la medida: {mal[:6]}")
    print("  ", clave, v.m.t, "pasos, idéntica a la medida:", v.lo_comprobado(), flush=True)
    return {"pasos": v.m.t, "comprobado": v.lo_comprobado(), "fases": [{**f, "dominio": domina(m), "acierto": m["acierto"]} for f, m in zip(v.fases(), v.medida["fases"])],
            "intentos": {"t": b64(np.array([x[0] for x in intentos], np.uint32)), "r": b64(np.array([x[1] for x in intentos], np.uint8))},
            "hechos": hechos, "ramas": ramas, "busca": busca, "ventanas": {n: w.cerrar() for n, w in W.items()}, "_pi": np.array(pis), "_a": np.array(actos), "actos": v.actos}


def separan(p: dict, q: dict) -> dict:
    """El primer paso en que una probabilidad deja de ser idéntica, y el primero en que el acto es otro."""
    n = min(len(p["_a"]), len(q["_a"]))
    f = lambda m: int(np.argmax(m)) if m.any() else None
    return {"decide": f((p["_pi"][:n] != q["_pi"][:n]).any(1)), "elige": f(p["_a"][:n] != q["_a"][:n])}


def comparar(caso: str) -> dict:
    c = CASOS[caso]
    V = versiones(c["A"], c["B"], c["piezas"])
    R = {n: grabar_una(n, V[n], c, c["ventanas"] if n in "AB" else [], c.get("medida") if n == "A" else None) for n in ("A", "B", *[f"A+{i}" for i in range(len(c["piezas"]))])}
    sola = [[R["A"], R["B"]], *[[R["A"], R[f"A+{i}"]] for i in range(len(c["piezas"]))]]
    sep = [separan(*q) for q in sola]
    filas = [{"nombre": n, "sola": {**sep[i + 1], "dominio": [f["dominio"] for f in R[f"A+{i}"]["fases"]], "pasos": R[f"A+{i}"]["pasos"]},
              "falta": {"dominio": [domina(f) for f in vida(f"B-{i}", V[f"B-{i}"], c["guion"], c["semilla"])[0].medida["fases"]]}} for i, (n, _) in enumerate(c["piezas"])]
    for x in filas:
        print("  ", x, flush=True)
    vidas = [{k: v for k, v in R[n].items() if k[0] != "_"} for n in "AB"]
    return {"caso": caso, "titulo": c["titulo"], "nombres": c["nombres"], "semilla": c["semilla"], "actos": vidas[0].pop("actos"), "ocultas": [36, 36], "separan": sep[0], "piezas": filas,
            "ventanas": [n for n, *_ in c["ventanas"]], "vidas": vidas}


def pagina(caso: str) -> Path:
    d = json.loads((SALIDA / f"dos_{caso}.json").read_text())
    d["lectura"] = CASOS[caso]["lectura"]
    madre, base = (AQUI / "tomografo.html").read_text(), (AQUI / "tomografo_dos.html").read_text()
    for q in ("estilo", "comun"):                       # los estilos y el dibujo del juego son los de tomografo.html
        base = base.replace(f"/*{q.upper()}*/", "".join(x.split(f"/*</{q}>*/")[0] for x in madre.split(f"/*<{q}>*/")[1:]))
    f = SALIDA / f"dos_{caso}.html"
    f.write_text(base.replace("{{TITULO}}", d["titulo"]).replace("/*DATOS*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


CASOS = {
    "espejo": {"titulo": "Dos versiones, la misma vida", "guion": "espejo", "semilla": 128499, "A": "hr", "B": "hr_todo", "nombres": ["0.6.0", "0.7.0 en prueba"], "piezas": PIEZAS_07,
               "medida": T.RAIZ / "results" / "version06" / "espejo" / "v06" / "s128499.json",
               "ventanas": [("Nacen", 0, 0, 200), ("Se dan vuelta los controles", 1, -20, 420), ("Vuelven los controles de antes", 2, -20, 420)],
               "lectura": [
                   ("Nacen iguales y ven lo mismo. La 0.7.0 averigua dónde está lo que todavía no ubica: por eso en el paso 3 hace otra cosa, y domina Atrapar en 1 368 pasos en lugar de 1 854.", 0, 3),
                   ("Se dan vuelta los controles sin aviso. A los 22 pasos la 0.7.0 nota que sus actos hacen lo contrario y los cambia. Acierta 39 de los primeros 40.", 1, 22),
                   ("La 0.6.0 no tiene cómo notarlo. Acierta 11 de los primeros 40, a los 108 pasos guarda a medias lo que sabía y aprende el juego otra vez: tarda 2 862 pasos.", 1, 108),
                   ("Vuelven los controles de antes. La 0.7.0 lo nota a los 4 pasos y acierta los primeros 40.", 2, 4),
                   ("La 0.6.0 acierta 9 de los primeros 40. Abre otra copia y vuelve a aprender lo que ya había sabido: 2 511 pasos.", 2, 81),
                   ("Comprobado cambiando una sola pieza, la que nota cuando sus actos hacen otra cosa: agregada sola a la 0.6.0, domina el contrario en 378 pasos y el regreso en 702. "
                    "Sin ella, la 0.7.0 tarda 2 124 y 2 610. Es una sola vida.", None, None)]},
}


if __name__ == "__main__":
    for caso in [x for x in sys.argv[1:] if not x.startswith("--")]:
        if "--pagina" not in sys.argv:
            (SALIDA / f"dos_{caso}.json").write_text(json.dumps(comparar(caso), ensure_ascii=False, separators=(",", ":")))
        pagina(caso)
