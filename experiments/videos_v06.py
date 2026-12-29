"""Videos de la 0.6.0 (figura 1 del README): MountainCar al lado de la 0.5.0, no olvidar al lado de la 0.4.0 y Pong que evoluciona.

Qué vida se muestra lo dice experiments/videos_criterios.json, escrito antes de mirar ninguna. Las vidas se corren de nuevo y tienen que dar los números medidos.

    python experiments/videos_v06.py [montana no_olvidar pong]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import videos_v05 as V5          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np
import videos_telefono as T
from bioelastic.mundo import nucleo
from bioelastic.mundo.cerebro import DEFECTO_050
from videos_telefono import AMBAR, AZUL, BLANCO, FPS, H, LINEA, PV, ROJO, SUAVE, VERDE, W

RAIZ, X = V5.RAIZ, V5.X
ESC, V06 = RAIZ / "results" / "conjunta" / "escalon1", RAIZ / "results" / "version06" / "secuencia"
SAL, GAL, VERSION = RAIZ / "results" / "version06" / "videos", RAIZ / "results" / "galeria", "0.6.0"
X.CONDICIONES["v060"] = {}
GIFS = {"montana": 10.0, "no_olvidar": 24.5, "pong": 47.0}


def medidas(d: Path) -> dict[int, dict]:
    return {int(f.stem[1:]): json.loads(f.read_text()) for f in d.glob("s*.json")}


def dominio(I: list, T_: int, racha: int) -> dict:
    """Lo que mide exp_logro.dominio, de los intentos dibujados: [[empieza, termina, salió]]."""
    c, k = 0, None
    for i, (_, _, x) in enumerate(I):
        c = c + 1 if x else 0
        if c == racha:
            k = i
            break
    fin = [x for _, b, x in I if b > 0.8 * T_]
    return {"domina": float(T_ if k is None else I[k][1]), "acierto_final": float(np.mean(fin)) if fin else 0.0, "sostiene": float(k is not None and bool(fin) and all(fin))}


def grabar(j: str, cerebro: dict, s: int, medida: dict) -> tuple[list, list, object]:
    """Los cuadros y los intentos de la vida, comprobada contra lo medido."""
    J = T.JUEGOS[j]
    r = nucleo.vida(j.removesuffix("_lenta"), s, J.pasos, cerebro=cerebro, cfg=J.cfg, registrar=True)
    m, C = J.mundo(J.cfg, s), []
    for a, *_ in r["registro"]:
        m.paso(int(a))
        o = m.observar()
        C.append([m.t, int(o.bola), o.bx, o.by, o.py, int(o.golpe), int(o.error), o.E, m.nivel, m.pal] if j == "pong" else J.cuadro(m) if j == "atrapar" else m.cuadro())
    I, ini = [], 0
    for i, c in enumerate(C):
        if (x := J.fin(c)) is not None:
            I.append([ini, i + 1, x])
            ini = i + 1
    T_, racha = (50_000, 60) if j == "pong" else (J.pasos, 40 if j == "atrapar" else 10)
    d = dominio([x for x in I if x[1] <= T_], T_, racha)
    if j == "pong":
        d["nivel"] = float(m.nivel)
    mal = {k: (v, medida[k]) for k, v in d.items() if abs(v - medida[k]) > 1e-9}
    if mal:
        raise SystemExit(f"{j}, semilla {s}: la vida grabada no es la medida: {mal}")
    return C, I, m


def escribir(f: Path):
    f.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(f)], stdin=subprocess.PIPE)


def dos_redes(f: Path, reg: dict, titulo: str, redes: tuple[str, str], entrada: list, tramos: list[dict], cierre) -> None:
    """Las dos redes, una arriba de la otra y con los mismos pasos. Cada tramo: titulo, sub, juego, velocidad, color y lo que hizo cada una,
    [(1 logrado, 0 fallado, -1 nada; el cuadro)]. cierre: las líneas finales, según la cuenta del último tramo."""
    p, ff = T.Pantalla(), escribir(f)
    mandar = lambda n=1: ff.stdin.write(p.bytes() * n)  # noqa: E731
    T.cartel(p, reg, entrada)
    mandar(int(2.6 * FPS))
    for u in tramos:
        J, V, n, cuentas, golpes, q0 = u["juego"], u["vidas"], len(u["vidas"][0]), [[0, 0], [0, 0]], [[None, 0], [None, 0]], 0
        cuadros = int(n / (u["vel"] * J.real) * FPS)
        for t in range(cuadros):
            q = (t + 1) * n // cuadros - 1
            for v, k, g in zip(V, cuentas, golpes):
                g[1] -= 1
                for x in (v[i][0] for i in range(q0, q + 1)):
                    if x >= 0:
                        k[1 - x] += 1
                        g[:] = [x, 7]
            q0 = q + 1
            p.rect(0, 0, W, H, T.FONDO)
            p.centrado(76, titulo, 58)
            p.caja(40, 104, W - 80, 118, u["color"], 26, 0.20)
            p.centrado(160, u["titulo"], 43, u["color"], ancho=W - 130)
            p.centrado(204, f"{u['sub']}  ·  velocidad ×{u['vel']}", 28, BLANCO, False, ancho=W - 130)
            for y, ver, v, k, g in zip((240, 696), redes, V, cuentas, golpes):
                V5.panel(p, y, ver, J, v[q][1], [e[1] for e in v[max(0, q - 8):q]] if J is T.Pong else [], g[0], *k, g[1])
            p.caja(40, 1160, W - 80, 14, LINEA, 7, 0.5)
            p.caja(40, 1160, max(14, (W - 80) * (q + 1) / n), 14, u["color"], 7)
            T.pie(p, reg)
            mandar()
        mandar(FPS // 2)
    T.cartel(p, reg, cierre(cuentas))
    mandar(5 * FPS)
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg")


def montana() -> Path:
    A, B = medidas(ESC / "montana" / "hr"), medidas(ESC / "montana" / "v05")
    s = V5.tipica({k: r["acierto_final"] for k, r in A.items()}, {k: r["domina"] for k, r in A.items()})
    J, tramos = T.Montana, ((0, 600), (20_000, 22_000))          # enmienda 1

    def hacer():
        out = []
        for k, R in (({}, A), (dict(DEFECTO_050), B)):
            C, _, _ = grabar("montana", k, s, R[s])
            W_ = [(-1 if (x := J.fin(c)) is None else x, c) for c in C]
            out.append([W_[a:b] for a, b in tramos])
        return {"semilla": s, "codigo": V5.codigo(), "vidas": out}
    reg = {**V5.guardado(SAL / "registros" / f"montana_s{s}.json", hacer), "version": VERSION}
    siempre = [int(sum(r["sostiene"] for r in R.values())) for R in (A, B)]
    f = SAL / f"montana_v060_v050_s{s}.mp4"
    cuenta = []

    def cierre(c):
        cuenta[:] = c
        (a, b), (d, e) = c
        return [("A un quinto de la vida", 46, SUAVE), (f"0.6.0: llegó {a} de {a + b}", 62, VERDE if a > b else ROJO), (f"0.5.0: llegó {d} de {d + e}", 62, VERDE if d > e else ROJO), ("", 30, SUAVE),
                ("La 0.5.0 también lo aprendió en esta vida,", 40, SUAVE), (f"a los {PV._miles(B[s]['domina'])} pasos. La 0.6.0, a los {PV._miles(A[s]['domina'])}", 40, BLANCO), ("", 30, SUAVE),
                (f"Es la vida típica de la 0.6.0, de {len(A)}.", 38, SUAVE), ("Terminan llegando siempre", 38, SUAVE), (f"{siempre[0]} vidas con la 0.6.0 y {siempre[1]} con la 0.5.0", 42, BLANCO)]
    dos_redes(f, reg, "Subir la montaña", ("0.6.0", "0.5.0"), [("El motor solo no alcanza:", 54, BLANCO), ("hay que tomar envión", 54, BLANCO), ("", 40, SUAVE), ("La versión 0.6.0 y la 0.5.0", 44, SUAVE), ("en la misma vida", 44, SUAVE)],
              [dict(titulo="RECIÉN NACIDAS", sub="Los primeros 600 pasos  ·  logrado: llegar en menos de 200", juego=J, vel=3, color=AMBAR, vidas=[v[0] for v in reg["vidas"]]),
               dict(titulo="A UN QUINTO DE LA VIDA", sub="Del paso 20 000 al 22 000  ·  logrado: llegar en menos de 200", juego=J, vel=3, color=AZUL, vidas=[v[1] for v in reg["vidas"]])], cierre)
    print("montana, semilla", s, "0.6.0", {k: A[s][k] for k in ("domina", "acierto_final", "retorno")}, "0.5.0", {k: B[s][k] for k in ("domina", "acierto_final", "retorno")}, "se ve", cuenta,
          "terminan llegando siempre", siempre, f, flush=True)
    return f


def no_olvidar() -> Path:
    A, B = medidas(V06 / "v06"), medidas(V06 / "v04")
    s = V5.tipica({k: r["fases"][2]["sabe"]["carro"]["acierto"] for k, r in A.items()}, {k: V5.pasos_en_dominar(r) for k, r in A.items()})
    reg = {**V5.guardado(SAL / "registros" / f"no_olvidar_s{s}.json", lambda: {"semilla": s, "codigo": V5.codigo(), "vidas": [V5.vivir_grabando(c, s, R[s]) for c, R in (("v060", A), ("v04", B))]}), "version": VERSION}
    diez = [sum(r["fases"][3]["intentos"][:10] == "1" * 10 for r in R.values()) for R in (A, B)]
    f, cuenta, tramos = SAL / f"no_olvidar_v060_v040_s{s}.mp4", [], []
    for i, (titulo, fase, donde, _) in enumerate(V5.TRAMOS):
        J, vuelve = V5.JUEGO_DE[A[s]["fases"][fase]["nombre"]], donde == "inicio"
        tramos.append(dict(titulo=titulo, sub=("Primeros intentos al volver, sin aviso" if vuelve else "Lo último que hace en este juego") + ("" if J is T.Pong else "  ·  logrado: 200 pasos en pie"),
                           juego=J, vel=2, color=AMBAR if vuelve else AZUL, vidas=[v[i] for v in reg["vidas"]]))

    def cierre(c):
        cuenta[:] = c
        (a, b), (d, e) = c
        return [("Al volver al palo,", 46, SUAVE), ("en la misma cantidad de pasos", 46, SUAVE), ("", 24, SUAVE), (f"0.6.0: logró {a} de {a + b}", 62, VERDE if a > b else ROJO),
                (f"0.4.0: logró {d} de {d + e}", 62, VERDE if d > e else ROJO), ("", 46, SUAVE), (f"Es la vida típica de {len(A)}. Los primeros", 38, SUAVE), ("10 intentos al volver salen todos en", 38, SUAVE),
                (f"{diez[0]} vidas con la 0.6.0 y en {diez[1]} con la 0.4.0", 38, BLANCO)]
    dos_redes(f, reg, "No olvidar", ("0.6.0", "0.4.0"), [("¿Se olvida de lo que", 62, BLANCO), ("ya sabía hacer?", 62, BLANCO), ("", 40, SUAVE), ("La versión 0.6.0 y la 0.4.0", 44, SUAVE), ("en la misma vida", 44, SUAVE)], tramos, cierre)
    print("no olvidar, semilla", s, "sabe", *[R[s]["fases"][2]["sabe"]["carro"]["acierto"] for R in (A, B)], "pasos", V5.pasos_en_dominar(A[s]), "al volver", cuenta, "diez de diez", diez, f, flush=True)
    return f


def pong() -> Path:
    A, J = medidas(ESC / "pong" / "hr"), T.Pong
    s = V5.tipica({k: r["nivel"] for k, r in A.items()}, {k: r["domina"] for k, r in A.items()})

    def hacer():
        C, I, m = grabar("pong", {}, s, A[s])
        D, sub = [x for x in I if x[1] > 50_000], []
        for paso, nivel in m.cambios:
            Q = [x for x in D if x[1] <= paso]
            a, b, salio = Q[-1]
            assert b == paso
            sub.append({"nivel": nivel, "cuadros": C[a:b], "salio": salio, "logrados": sum(x[2] for x in Q), "fallados": sum(1 - x[2] for x in Q)})
        fijo = [x for x in I if x[1] <= 50_000]
        return {"juego": "pong", "semilla": s, "codigo": V5.codigo(), "intentos": fijo, "domina": A[s]["domina"], "subidas": sub, "evolucion": [sum(x[2] for x in D), len(D)],
                "cuadros": [[C[a:b] for a, b, _ in M] for M in (fijo[:J.nacida[0]], fijo[-J.sabe[0]:])]}
    reg = {**V5.guardado(SAL / "registros" / f"pong_s{s}.json", hacer), "version": VERSION}
    I, e = reg["intentos"], reg["evolucion"]
    desde = [x[2] for x in I if x[1] > reg["domina"]]
    medio, sin = f"{np.mean([r['nivel'] for r in A.values()]):.1f}".replace(".", ","), int(sum(r["sostiene"] for r in A.values()))
    reg["cierre"] = [("Con la dificultad fija, desde que aprendió", 42, SUAVE), (f"{PV._miles(sum(desde))} golpes de {PV._miles(len(desde))}", 66, VERDE), ("", 40, SUAVE),
                     ("Después subió hasta el", 42, SUAVE), (f"NIVEL {reg['subidas'][-1]['nivel']}", 100, AZUL), (f"con {PV._miles(e[0])} golpes de {PV._miles(e[1])}", 44, BLANCO), ("", 40, SUAVE),
                     (f"Es la vida típica de {len(A)}: nivel {medio} de media.", 38, SUAVE), (f"Con la dificultad fija, {sin} terminan sin fallar", 38, SUAVE)]
    f = SAL / f"pong_v060_s{s}.mp4"
    T.video("pong", reg, f)
    print("pong, semilla", s, {k: A[s][k] for k in ("nivel", "domina", "sostiene")}, "desde que aprendió", sum(desde), len(desde), "evolución", e, "nivel medio", medio, "sin fallar", sin, f, flush=True)
    return f


if __name__ == "__main__":
    for q in sys.argv[1:] or GIFS:
        V5.gif({"montana": montana, "no_olvidar": no_olvidar, "pong": pong}[q](), GAL / f"v060_{q}.gif", GIFS[q], 8 if q == "montana" else 6)
