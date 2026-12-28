"""Videos de la versión vigente, 0.5.0: Pong que se vuelve más difícil, Acrobot y no olvidar CartPole, al lado de la 0.4.0 en la misma vida (README, Videos).

La semilla no se elige mirando: es la vida de la 0.5.0 más cercana a la mediana de lo que el video muestra, entre las de la prueba (results/maximo, condición
entera_got_mej). En Pong, el nivel final; en Acrobot, el retorno final; en no olvidar, lo que sabe de CartPole después de los otros juegos. A igual distancia,
la más cercana a la mediana de pasos hasta dominar los cinco desafíos, si se midió, y después la de número menor.
Cada vida se corre de nuevo con el default (y la 0.4.0 con la suya), y tiene que dar los mismos números que la medida; si no, no hay video.

    python experiments/videos_v05.py [no_olvidar pong acrobot]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
import exp_desafios as X  # noqa: E402
import videos_telefono as T  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402
from videos_telefono import AMBAR, AZUL, BLANCO, FPS, H, LINEA, PANEL, PH, PV, PW, PX, PY, ROJO, SUAVE, VERDE, W  # noqa: E402

MED, SAL, GAL = RAIZ / "results" / "maximo", RAIZ / "results" / "version05" / "videos", RAIZ / "results" / "galeria"
VERSION, CONDICION = "0.5.0", "entera_got_mej"
X.CONDICIONES["v050"] = {}          # el default del paquete, sin nada encima («default», en exp_desafios.py, es sin repaso)
RACHA = {"pong": 60, "acrobot": 10}


def medidas(mundo: str, cond: str = CONDICION) -> dict[int, dict]:
    return {int(f.stem[1:]): json.loads(f.read_text()) for f in (MED / mundo / cond).glob("s*.json")}


def tipica(*claves: dict[int, float]) -> int:
    """La semilla más cercana a la mediana de la primera medida; los empates, por las siguientes."""
    m = [float(np.median(list(c.values()))) for c in claves]
    return min(claves[0], key=lambda s: (*(abs(c[s] - x) for c, x in zip(claves, m)), s))


def codigo() -> str:
    return subprocess.run(["git", "-C", str(RAIZ), "log", "-1", "--format=%h", "--abbrev=7", "--", "bioelastic", "nucleo"], capture_output=True, text=True).stdout.strip()


def guardado(f: Path, hacer):
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(hacer(), default=float))
    return json.loads(f.read_text())


# ---------------------------------------------------------------------- un juego solo
def suelto(j: str) -> Path:
    R = medidas(j)
    v = {s: float(r["evolucion"]["nivel_final"] if j == "pong" else r["final"]) for s, r in R.items()}
    s = tipica(v)
    reg = guardado(SAL / "registros" / f"{j}_s{s}.json", lambda: grabar(j, s, R[s]))
    I, desde = reg["intentos"], [x[2] for x in reg["intentos"] if x[1] > reg["domina"]]
    if j == "pong":
        e, medio = reg["evolucion"], f"{np.mean(list(v.values())):.2f}".replace(".", ",")
        reg["cierre"] = [("Con la dificultad fija, desde que aprendió", 42, SUAVE), (f"{PV._miles(sum(desde))} golpes de {PV._miles(len(desde))}", 66, VERDE), ("", 40, SUAVE),
                         ("Después subió hasta el", 42, SUAVE), (f"NIVEL {reg['subidas'][-1]['nivel']}", 100, AZUL), (f"con {PV._miles(e[0])} golpes de {PV._miles(e[1])}", 44, BLANCO),
                         ("", 40, SUAVE), (f"Es la vida típica de {len(v)}: nivel {medio} de media", 38, SUAVE)]
    else:
        reg["cierre"] = [("Desde que lo aprendió", 48, SUAVE), (f"logró {PV._miles(sum(desde))} de {PV._miles(len(desde))}", 84, VERDE), ("", 50, SUAVE),
                         (f"Al final tarda {round(-v[s])} pasos de media,", 44, BLANCO), ("y tiene 500 para llegar", 44, BLANCO), ("", 40, SUAVE), (f"Es la vida típica de {len(v)}", 40, SUAVE)]
    f = SAL / f"{j}_v050_s{s}.mp4"
    T.video(j, {**reg, "version": VERSION}, f)
    print(j, "semilla", s, "medida", v[s], "mediana", float(np.median(list(v.values()))), "desde que aprendió", sum(desde), len(desde), "muestra",
          [x[2] for x in I[:T.JUEGOS[j].nacida[0]]], [x[2] for x in I[-T.JUEGOS[j].sabe[0]:]], f, flush=True)
    return f


def grabar(j: str, s: int, medida: dict) -> dict:
    """La vida con el default en Rust, y sus actos repetidos en el mundo de Python para dibujarlos."""
    J = T.JUEGOS[j]
    r = nucleo.vida(j, s, J.pasos, cfg=J.cfg, registrar=True)
    m, C = J.mundo(J.cfg, s), []
    for a, *_ in r["registro"]:
        m.paso(int(a))
        o = m.observar()
        C.append([m.t, int(o.bola), o.bx, o.by, o.py, int(o.golpe), int(o.error), o.E, m.nivel, m.pal] if j == "pong" else m.cuadro())
    I, ini = [], 0
    for i, c in enumerate(C):
        if (x := J.fin(c)) is not None:
            I.append([ini, i + 1, x])
            ini = i + 1
    extra = {}
    if j == "pong":
        assert m.nivel == medida["evolucion"]["nivel_final"] and [c[0] for c in m.cambios] == medida["evolucion"]["cambios"], "la vida grabada no es la medida"
        D, extra["subidas"] = [x for x in I if x[1] > 50_000], []
        for paso, nivel in m.cambios:
            Q = [x for x in D if x[1] <= paso]
            a, b, salio = Q[-1]
            assert b == paso
            extra["subidas"].append({"nivel": nivel, "cuadros": C[a:b], "salio": salio, "logrados": sum(x[2] for x in Q), "fallados": sum(1 - x[2] for x in Q)})
        extra["evolucion"] = [sum(x[2] for x in D), len(D)]
        I = [x for x in I if x[1] <= 50_000]
    else:
        E = r["episodios"]
        assert [x[1] for x in I] == [e[1] for e in E], "el mundo dibujado no es el que vivió la red"
        fin = float(np.mean([e[2] for e in E if e[1] > 0.8 * J.pasos]))
        assert abs(fin - medida["final"]) < 1e-9, (fin, medida["final"])
    racha, domina = 0, None
    for _, b, x in I:
        racha = racha + 1 if x else 0
        if racha == RACHA[j]:
            domina = b
            break
    return {"juego": j, "semilla": s, "codigo": codigo(), "intentos": I, "domina": domina,
            "cuadros": [[C[a:b] for a, b, _ in M] for M in (I[:J.nacida[0]], I[-J.sabe[0]:])], **extra}


# ---------------------------------------------------------------------- no olvidar
# (título, fase de la secuencia, si son los primeros pasos o los últimos, cuántos)
TRAMOS = [("1. APRENDE A EQUILIBRAR EL PALO", 0, "fin", 800), ("2. APRENDE PONG", 1, "fin", 300), ("3. APRENDE UN PONG MÁS DIFÍCIL", 2, "fin", 300),
          ("4. VUELVE AL PALO: ¿SE ACUERDA?", 3, "inicio", 2000)]
JUEGO_DE = {"carro": T.Carro, "bajo": T.Pong, "alto": T.Pong}


def pasos_en_dominar(r: dict) -> float:
    C = X.criterios()
    return sum(X.hasta_dominar(f, C) for f in r["fases"][:5])


def vivir_grabando(cond: str, s: int, medida: dict) -> list:
    """La vida entera en la referencia (Python), mirando cada paso; tiene que ser la medida, intento por intento."""
    D, vidas = X.D, []

    class Mirado(D.MundoDesafios):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.visto = []
            vidas.append(self)

        def paso(self, a, *q):
            j, n = self.j, len(self.fases) - 1
            o = super().paso(a, *q)
            if self is vidas[0]:
                if isinstance(j, D._Pong):
                    c = [j.m.t, int(j.o.bola), j.o.bx, j.o.by, j.o.py, int(j.o.golpe), int(j.o.error), j.o.E, 0, j.m.pal]
                else:
                    c = j.m.cuadro()
                self.visto.append((n, int(o.intento), c))
            return o

    de_siempre, D.MundoDesafios = D.MundoDesafios, Mirado
    try:
        r = json.loads(json.dumps(X.vivir("secuencia", cond, s), default=float))
    finally:
        D.MundoDesafios = de_siempre
    for a, b in zip(r["fases"], medida["fases"], strict=True):
        mal = [k for k in ("nombre", "t0", "t1", "domina", "intentos", "E", "sabe") if a.get(k) != b.get(k)]
        assert not mal, (cond, a["nombre"], mal)
    assert r["sabe_final"] == medida["sabe_final"], cond
    V, out = vidas[0].visto, []
    for _, fase, donde, n in TRAMOS:
        P = [x[1:] for x in V if x[0] == fase]
        out.append(P[-n:] if donde == "fin" else P[:n])
    return out


def panel(p: T.Pantalla, y: int, version: str, J, c, previos, salio, si: int, no: int, resta: int):
    """El juego a la izquierda; a la derecha, qué versión es y lo que lleva."""
    alto, k = 440, 640 / PW
    p.caja(40, y, W - 80, alto, PANEL)
    p.cr.save()
    T.redondo(p.cr, 40, y, 640, alto, 24)
    p.cr.clip()
    p.cr.translate(40 - PX * k, y + (alto - PH * k) / 2 - PY * k)
    p.cr.scale(k, k)
    J.previos = previos
    J.dibujar(p.cr, c, salio if resta > (5 if J is T.Pong else 0) else None)          # el anillo del golpe, solo donde fue
    p.cr.restore()
    if resta > 0 and salio is not None:
        p.cr.set_source_rgb(*(VERDE if salio else ROJO))
        p.cr.set_line_width(10)
        T.redondo(p.cr, 45, y + 5, W - 90, alto - 10, 20)
        p.cr.stroke()
    x = 860
    p.centrado(y + 74, f"VERSIÓN {version}", 38, BLANCO, x=x, ancho=320)
    for dy, n, t, q in ((100, si, "LOGRADOS", VERDE), (268, no, "FALLADOS", ROJO)):
        p.caja(706, y + dy, 308, 152, q, 22, 0.18)
        p.centrado(y + dy + 92, PV._miles(n), 88, q, x=x)
        p.centrado(y + dy + 134, t, 31, BLANCO, x=x)


def no_olvidar() -> Path:
    A, B = medidas("secuencia"), medidas("secuencia", "v04")
    sabe = {s: r["fases"][2]["sabe"]["carro"]["acierto"] for s, r in A.items()}
    s = tipica(sabe, {k: pasos_en_dominar(r) for k, r in A.items()})
    reg = guardado(SAL / "registros" / f"no_olvidar_s{s}.json", lambda: {"semilla": s, "codigo": codigo(), "vidas": [vivir_grabando(c, s, R[s]) for c, R in (("v050", A), ("v04", B))]})
    reg["version"] = VERSION
    f, p = SAL / f"no_olvidar_v050_v040_s{s}.mp4", T.Pantalla()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(f)], stdin=subprocess.PIPE)
    mandar = lambda n=1: ff.stdin.write(p.bytes() * n)  # noqa: E731
    T.cartel(p, reg, [("¿Se olvida de lo que", 62, BLANCO), ("ya sabía hacer?", 62, BLANCO), ("", 40, SUAVE), ("La versión 0.5.0 y la 0.4.0", 44, SUAVE), ("en la misma vida", 44, SUAVE)])
    mandar(int(2.6 * FPS))
    cuenta_final = []
    for i, (titulo, fase, donde, n) in enumerate(TRAMOS):
        J, V, vuelve = JUEGO_DE[A[s]["fases"][fase]["nombre"]], [v[i] for v in reg["vidas"]], donde == "inicio"
        col, cuentas, golpes = (AMBAR if vuelve else AZUL), [[0, 0], [0, 0]], [[None, 0], [None, 0]]
        q0 = 0
        cuadros = int(n / (2 * J.real) * FPS)
        for t in range(cuadros):
            q = (t + 1) * n // cuadros - 1              # el último cuadro es el último paso
            for v, k, g in zip(V, cuentas, golpes):
                g[1] -= 1
                for _, x in ((u, v[u][0]) for u in range(q0, q + 1)):
                    if x >= 0:
                        k[1 - x] += 1
                        g[:] = [x, 7]
            q0 = q + 1
            p.rect(0, 0, W, H, T.FONDO)
            p.centrado(76, "No olvidar", 58)
            p.caja(40, 104, W - 80, 118, col, 26, 0.20)
            p.centrado(160, titulo, 43, col)
            p.centrado(204, ("Primeros intentos al volver, sin aviso" if vuelve else "Lo último que hace en este juego") + ("" if J is T.Pong else "  ·  logrado: 200 pasos en pie") + "  ·  velocidad ×2", 28, BLANCO, False, ancho=W - 130)
            for y, ver, v, k, g in zip((240, 696), ("0.5.0", "0.4.0"), V, cuentas, golpes):
                panel(p, y, ver, J, v[q][1], [u[1] for u in v[max(0, q - 8):q]] if J is T.Pong else [], g[0], *k, g[1])
            p.caja(40, 1160, W - 80, 14, LINEA, 7, 0.5)
            p.caja(40, 1160, max(14, (W - 80) * (q + 1) / n), 14, col, 7)
            T.pie(p, reg)
            mandar()
        mandar(FPS // 2)
        cuenta_final = cuentas
    diez = [sum(r["fases"][3]["intentos"][:10] == "1" * 10 for r in R.values()) for R in (A, B)]
    (a, b), (c, d) = cuenta_final
    T.cartel(p, reg, [("Al volver al palo,", 46, SUAVE), ("en la misma cantidad de pasos", 46, SUAVE), ("", 24, SUAVE), (f"0.5.0: logró {a} de {a + b}", 62, VERDE), (f"0.4.0: logró {c} de {c + d}", 62, ROJO),
                      ("", 46, SUAVE), (f"Es la vida típica de {len(A)}. Los primeros", 38, SUAVE), ("10 intentos al volver salen todos en", 38, SUAVE), (f"{diez[0]} vidas con la 0.5.0 y en {diez[1]} con la 0.4.0", 38, BLANCO)])
    mandar(5 * FPS)
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg")
    print("no olvidar, semilla", s, "sabe de CartPole después de los otros juegos", sabe[s], "la 0.4.0", B[s]["fases"][2]["sabe"]["carro"]["acierto"], "al volver", cuenta_final, "diez de diez", diez, f, flush=True)
    return f


def gif(mp4: Path, salida: Path, desde: float, dura: float = 6, ancho: int = 300) -> None:
    filtro = f"fps=10,scale={ancho}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(desde), "-t", str(dura), "-i", str(mp4), "-filter_complex", filtro, str(salida)], check=True)


GIFS = {"no_olvidar": 24.5, "pong": 47.0, "acrobot": 8.0}          # desde qué segundo: la vuelta al palo, la subida de niveles y los intentos ya aprendidos

if __name__ == "__main__":
    for q in sys.argv[1:] or GIFS:
        gif(no_olvidar() if q == "no_olvidar" else suelto(q), GAL / f"v050_{q}.gif", GIFS[q])
