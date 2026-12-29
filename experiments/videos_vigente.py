"""Los videos de la figura 1 del README: la versión vigente, en acción continua, sin láminas ni pausas. Un programa para todos.

Qué vida y qué tramos se ven lo dice experiments/videos_criterios.json . Las vidas se corren de nuevo y tienen que dar los números medidos.
En pantalla: el entorno, la etapa, el paso de la vida, aciertos y fallos de la etapa, la velocidad, la semilla, la versión y la firma.

    python experiments/videos_vigente.py [mountaincar pong cartpole ...]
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
import exp_conjunta as XC  # noqa: E402
import exp_desafios as X  # noqa: E402
import videos_dibujo as T  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402
from videos_dibujo import AZUL, BLANCO, FPS, PANEL, PH, PV, PW, PX, PY, ROJO, SUAVE, VERDE  # noqa: E402

VERSION = "0.6.0"
ESC, V06 = RAIZ / "results" / "conjunta" / "escalon1", RAIZ / "results" / "version06" / "secuencia"
SAL, GAL = RAIZ / "results" / "version06" / "videos", RAIZ / "results" / "galeria"
X.CONDICIONES["v060"] = {}          # el default del paquete, sin nada encima («default», en exp_desafios.py, es sin repaso)
JUEGO_DE = {"carro": T.Carro, "bajo": T.Pong, "alto": T.Pong}
LADO, ALTO = 1080, 720                          # el video, cuadrado, y el alto del panel
ESCALA = {T.Montana: 1.0, T.Lenta: 1.0, T.Carro: 1.0, T.Pong: 1.125, T.Acrobot: 1.125, T.Atrapar: 1.09, T.Esquivar: 1.09, T.Buscar: 1.09, T.Breakout: 1.09}
N = PV._miles



def medidas(d: Path) -> dict[int, dict]:
    return {int(f.stem[1:]): json.loads(f.read_text()) for f in d.glob("s*.json")}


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


def gif(mp4: Path, salida: Path, desde: float, dura: float = 6, ancho: int = 300) -> None:
    filtro = f"fps=10,scale={ancho}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(desde), "-t", str(dura), "-i", str(mp4), "-filter_complex", filtro, str(salida)], check=True)


class Video:
    cuentas = ("Aciertos", "Fallos")

    def __init__(self, f: Path, entorno: str, semilla: int, total: int):
        f.parent.mkdir(parents=True, exist_ok=True)
        self.f, self.entorno, self.total, self.cuadros, self.marcas = f, entorno, total, 0, []
        self.pie = f"{PV.RED} {VERSION}  ·  semilla {semilla}  ·  {PV.AUTOR}"
        self.p = T.Pantalla()
        PV.Lienzo.__init__(self.p, LADO, LADO)
        self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{LADO}x{LADO}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                    "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(f)], stdin=subprocess.PIPE)

    def cuadro(self, J, etapa: str, c, previos, si: int, no: int, paso: int, vel: str, salio, brillo):
        """salio: el resultado, en el cuadro en que termina el intento; brillo: el último resultado, mientras el borde lo marca."""
        p, k = self.p, ESCALA[J]
        p.rect(0, 0, LADO, LADO, T.FONDO)
        p.texto(40, 58, self.entorno, 38, BLANCO, True)
        tam = next(n for n in range(32, 15, -1) if p.ancho_texto(etapa, n, True) < LADO - 110 - p.ancho_texto(self.entorno, 38, True))
        p.texto(LADO - 40 - p.ancho_texto(etapa, tam, True), 57, etapa, tam, AZUL, True)
        p.caja(40, 82, PW, ALTO, PANEL)
        p.cr.save()
        T.redondo(p.cr, 40, 82, PW, ALTO, 24)
        p.cr.clip()
        p.cr.translate(LADO / 2 - k * (PX + PW / 2), 82 + ALTO / 2 - k * (PY + PH / 2))
        p.cr.scale(k, k)
        J.previos = previos
        J.dibujar(p.cr, c, salio)
        p.cr.restore()
        if brillo is not None:
            p.cr.set_source_rgb(*(VERDE if brillo else ROJO))
            p.cr.set_line_width(8)
            T.redondo(p.cr, 44, 86, PW - 8, ALTO - 8, 20)
            p.cr.stroke()
        for x, n, t, q, b in ((40, si, self.cuentas[0], VERDE, brillo == 1), (LADO / 2 + 8, no, self.cuentas[1], ROJO, brillo == 0)):
            w = LADO / 2 - 48
            p.caja(x, 822, w, 104, q, 18, 0.34 if b else 0.15)
            p.texto(x + 28, 886, t, 34, BLANCO)
            p.texto(x + w - 28 - p.ancho_texto(N(n), 66, True), 898, N(n), 66, q, True)
        p.centrado(976, f"Paso {N(paso)} de {N(self.total)}  ·  {vel}", 31, BLANCO, False, x=LADO / 2, ancho=LADO - 80)
        p.centrado(1034, self.pie, 27, SUAVE, False, x=LADO / 2, ancho=LADO - 80)
        self.ff.stdin.write(p.bytes())
        self.cuadros += 1

    def tramo(self, J, etapa: str, V: list, desde: int, vel: int) -> tuple[int, int]:
        """Pasos seguidos, a velocidad constante. V: [(1 acierto, 0 fallo, -1 nada; cuadro)]; desde: los pasos de la vida antes del primero."""
        if getattr(J, "suave", False):
            return self.suave(J, etapa, V, desde)
        self.marcas.append((etapa, round(self.cuadros / FPS, 1)))
        si = no = q = quedan = 0
        t, ultimo, por = 0.0, None, vel * J.real / FPS
        while q < len(V):
            t += por
            hasta = min(len(V), max(q + 1, int(t)))
            i = next((k for k in range(q, hasta) if V[k][0] >= 0), hasta - 1)      # el cuadro en que termina un intento siempre se ve
            x, c = V[i]
            if x >= 0:
                si, no, ultimo, quedan = si + x, no + 1 - x, x, 9
            anillo = ultimo if J is T.Pong and quedan > 6 else x if x >= 0 else None
            self.cuadro(J, etapa, c, [u[1] for u in V[max(0, i - 8):i]] if J is T.Pong else [], si, no, desde + i + 1, f"reproducción ×{vel}", anillo, ultimo if quedan > 0 else None)
            quedan -= 1
            q = i + 1
        return si, no

    def suave(self, J, etapa: str, V: list, desde: int) -> tuple[int, int]:
        """Los juegos de pocos pasos por segundo: todos los pasos, con el movimiento entre uno y otro."""
        self.marcas.append((etapa, round(self.cuadros / FPS, 1)))
        si = no = quedan = 0
        previo, ultimo, por = None, None, round(FPS / J.real)
        for i, (x, c) in enumerate(V):
            for k in range(1, por + 1):
                if k == por and x >= 0:
                    si, no, ultimo, quedan = si + x, no + 1 - x, x, 9
                self.cuadro(J, etapa, J.entre(previo, c, k / por), [], si, no, desde + i + 1, f"{J.real} pasos por segundo", x if k == por and x >= 0 else None, ultimo if quedan > 0 else None)
                quedan -= 1
            previo = c
        return si, no

    def cerrar(self, que: str, cuenta: list) -> Path:
        self.ff.stdin.close()
        if self.ff.wait():
            raise RuntimeError("ffmpeg")
        print(que, f"{self.cuadros / FPS:.0f} s", list(zip(self.marcas, cuenta)), self.f, flush=True)
        return self.f


def suelto(j: str, entorno: str, nombre: str, carpeta: str, clave: str, vel: int, tramos) -> tuple[Path, float]:
    """tramos(domina, cambios de nivel) -> [(etapa, desde, hasta)]."""
    A, J = medidas(ESC / carpeta / "hr"), T.JUEGOS[j]
    s = tipica({k: r[clave] for k, r in A.items()}, {k: r["domina"] for k, r in A.items()})

    def hacer():
        C, _, m = grabar(j, {}, s, A[s])
        V, Q = [(-1 if (x := J.fin(c)) is None else x, c) for c in C], tramos(int(A[s]["domina"]), [list(x) for x in getattr(m, "cambios", [])])
        return {"semilla": s, "codigo": codigo(), "tramos": [[e if A[s]["llega"] or e != "Dominado" else "Final de la vida", a, V[a:b]] for e, a, b in Q]}
    reg = guardado(SAL / "registros" / f"{nombre}_accion_s{s}.json", hacer)
    v = Video(SAL / f"{nombre}_v060_s{s}.mp4", entorno, s, J.pasos)
    cuenta = [v.tramo(J, e, V, a, vel) for e, a, V in reg["tramos"]]
    print({k: A[s][k] for k in A[s]}, flush=True)
    f = v.cerrar(f"{nombre}, semilla {s}, criterio en el paso {N(A[s]['domina'])}, n {len(A)}, sin fallos al final {int(sum(r['sostiene'] for r in A.values()))}", cuenta)
    return f, next(t for e, t in v.marcas if e in ("Dominado", "Final de la vida"))


def mountaincar():
    return suelto("montana", "MountainCar", "mountaincar", "montana", "acierto_final", 3, lambda d, _: [("Inicio", 0, 400), ("Aprendizaje", d // 2, d // 2 + 400), ("Dominado", 96_000, 100_000)])


def acrobot():
    return suelto("acrobot", "Acrobot", "acrobot", "acrobot", "retorno", 3, lambda d, _: [("Inicio", 0, 250), ("Aprendizaje", d // 2, d // 2 + 250), ("Dominado", 198_000, 200_000)])


def pong():
    def tramos(d, cambios):
        empieza = {0: 50_000, **{n: t for t, n in cambios}}
        fin = max(empieza)
        return [("Inicio", 0, 300), ("Aprendizaje", d // 2, d // 2 + 300), ("Dominado", 48_500, 50_000),
                *((f"Dificultad creciente, nivel {n}", max(empieza[n], empieza[n + 1] - 400), empieza[n + 1]) for n in (4, 8, 12) if n + 1 in empieza),
                (f"Dificultad creciente, nivel {fin}", 149_600, 150_000)]
    return suelto("pong", "Pong", "pong_dificultad", "pong", "nivel", 2, tramos)


def cartpole():
    return suelto("carro", "CartPole", "cartpole", "carro", "acierto_final", 2, lambda d, _: [("Inicio", 0, 300), ("Aprendizaje", d // 2, d // 2 + 300), ("Dominado", 46_000, 50_000)])


def atrapar():
    return suelto("atrapar", "Atrapar", "atrapar", "atrapar", "acierto_final", 1, lambda d, _: [("Inicio", 0, 45), ("Aprendizaje", d // 2, d // 2 + 45), ("Dominado", 49_550, 50_000)])


def mountaincar_lento():
    return suelto("montana_lenta", "MountainCar lento", "mountaincar_lento", "montana_lenta", "acierto_final", 3,
                  lambda d, _: [("Inicio", 0, 1600), ("Aprendizaje", d // 2, d // 2 + 1600), ("Dominado", 384_000, 400_000)])


TRAMOS = [("CartPole, inicio", 0, "inicio", 300), ("CartPole, dominado", 0, "fin", 1000), ("Pong", 1, "fin", 360), ("Pong, nivel 8", 2, "fin", 360), ("Regreso a CartPole", 3, "inicio", 3000)]


def retencion():
    A = medidas(V06 / "v06")
    s = tipica({k: r["fases"][2]["sabe"]["carro"]["acierto"] for k, r in A.items()}, {k: pasos_en_dominar(r) for k, r in A.items()})
    r = A[s]
    reg = guardado(SAL / "registros" / f"retencion_accion_s{s}.json", lambda: {"semilla": s, "codigo": codigo(), "vida": vivir_grabando("v060", s, r)})
    v, cuenta = Video(SAL / f"retencion_v060_s{s}.mp4", "Tareas sucesivas", s, r["pasos"]), []
    for (e, fase, donde, _), V in zip(TRAMOS, reg["vida"]):
        f = r["fases"][fase]
        cuenta.append(v.tramo(JUEGO_DE[f["nombre"]], e, V, f["t0"] if donde == "inicio" else f["t1"] - len(V), 2))
    diez = [sum(map(int, q["fases"][3]["intentos"][:10])) for q in A.values()]
    f = v.cerrar(f"retencion, semilla {s}, n {len(A)}, diez de diez {sum(d == 10 for d in diez)}, media de los primeros diez {sum(diez) / len(diez):.2f}", cuenta)
    return f, v.marcas[-1][1]


def _vida(que: str, guion: str, K: dict, s: int, comprobar) -> dict:
    """La vida de una secuencia en la referencia (Python), mirando cada paso, con las tareas tal como quedaron. comprobar(r): que sea la medida."""
    D, vidas = X.D, []

    class Mirado(D.MundoDesafios):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.visto = []
            vidas.append(self)

        def paso(self, a, *q):
            j, n = self.j, len(self.fases) - 1
            al_reves = int(isinstance(j, D._Pong) and j.cruce and j.s_previo >= D.SITIO_CRUCE)
            o = super().paso(a, *q)
            if self is vidas[0]:
                q = self.fases[n]
                r = q["intentos"][-1][1] if q["intentos"] and q["intentos"][-1][0] == self.t else -1
                self.visto.append((n, r, T.Atrapar.cuadro(j.m) if j.__class__ is D._Episodios and j.mod is D.AT else j.m.cuadro() if not isinstance(j, D._Pong) else
                                   [j.m.t, int(j.o.bola), j.o.bx, j.o.by, j.o.py, int(j.o.golpe), int(j.o.error), j.o.E, 0, j.m.pal, al_reves]))
            return o

    de_siempre, D.MundoDesafios = D.MundoDesafios, Mirado
    try:
        r = json.loads(json.dumps(X.vivir(guion, "v060", s, K), default=float))
    finally:
        D.MundoDesafios = de_siempre
    comprobar(r)
    return {"semilla": s, "codigo": codigo(), "pasos": r["pasos"], "fases": [{k: f[k] for k in ("nombre", "t0", "t1")} for f in r["fases"]],
            "visto": [[x[1:] for x in vidas[0].visto if x[0] == i] for i in range(len(r["fases"]))]}


def tareas(que: str, entorno: str, guion: str, K: dict, s: int, comprobar, tramos, leyenda: str) -> tuple[Path, float]:
    """tramos: [(etapa, tarea, "inicio" o "fin", pasos)], como los fija videos_criterios.json (enmienda 4)."""
    def hacer():
        r = _vida(que, guion, K, s, comprobar)
        V = r.pop("visto")
        return {**r, "tramos": [[e, (r["fases"][i]["t0"] if d == "inicio" else r["fases"][i]["t1"] - n), V[i][:n] if d == "inicio" else V[i][-n:]] for e, i, d, n in tramos]}
    reg = guardado(SAL / "registros" / f"{que}_accion_s{s}.json", hacer)
    v, juego = Video(SAL / f"{que}_v060_s{s}.mp4", entorno, s, reg["pasos"]), lambda i: {"atrapar": T.Atrapar, "carro": T.Carro, "pong": T.Pong}[K["desafios"][reg["fases"][i]["nombre"]]["juego"]]
    cuenta = [v.tramo(juego(i), e, V, a, 2) for (e, a, V), (_, i, _, _) in zip(reg["tramos"], tramos)]
    return v.cerrar(f"{que}, semilla {s}, {leyenda}", cuenta), next(t for (e, t), (_, _, d, _) in zip(v.marcas, tramos) if d == "fin")


def _igual(m: str, s: int, medida: dict, K: dict):
    """Las cuentas de exp_conjunta con esta vida tienen que ser las guardadas."""
    def comprobar(r):
        d = [float(X.hasta_dominar(f, K)) for f in r["fases"]]
        h = {"domina": sum(d), "tercero": d[2]} if m.startswith("familia") else {"domina": d[1], "volver": d[2]}
        assert all(h[k] == medida[k] for k in h), (m, s, h, medida)
    return comprobar


def familias():
    K, A = XC.guiones("familia_muda"), medidas(ESC / "familia_muda" / "hr")
    s = tipica({k: r["domina"] for k, r in A.items()}, {k: r["tercero"] for k, r in A.items()})
    print("familias", s, A[s], flush=True)
    return tareas("familias", "Tres juegos en una vida", "familia_muda", K, s, _igual("familia_muda", s, A[s], K),
                  [("Atrapar, inicio", 0, "inicio", 30), ("Atrapar, dominado", 0, "fin", 130), ("CartPole, inicio", 1, "inicio", 300), ("CartPole, dominado", 1, "fin", 1600), ("Pong, inicio", 2, "inicio", 180),
                   ("Pong, dominado", 2, "fin", 960)], f"n {len(A)}, dominan los tres {int(sum(r['llega'] for r in A.values()))}")


def espejo():
    K = XC.XE.criterios("espejo")[1]
    A = medidas(RAIZ / "results" / "version06" / "espejo" / "v06")
    paso = {k: [float(X.hasta_dominar(f, K)) for f in r["fases"]] for k, r in A.items()}
    s = tipica({k: d[1] for k, d in paso.items()}, {k: sum(d) for k, d in paso.items()})

    def comprobar(r):
        for a, b in zip(r["fases"], A[s]["fases"], strict=True):
            mal = [k for k in ("nombre", "t0", "t1", "domina", "intentos", "E") if a.get(k) != b.get(k)]
            assert not mal, (a["nombre"], mal)
    print("espejo", s, paso[s], "medianas", [sorted(d[i] for d in paso.values())[50] for i in range(3)], flush=True)
    return tareas("espejo", "Atrapar y su contrario", "espejo", K, s, comprobar,
                  [("Atrapar, dominado", 0, "fin", 120), ("Controles invertidos, inicio", 1, "inicio", 90), ("Controles invertidos, dominado", 1, "fin", 150), ("Regreso, inicio", 2, "inicio", 90),
                   ("Regreso, dominado", 2, "fin", 120)], f"n {len(A)}, dominan los tres {sum(all(f['domina'] for f in r['fases']) for r in A.values())}")


def reglas():
    K, A = XC.guiones("calle"), medidas(ESC / "calle" / "hr")
    s = tipica({k: r["domina"] for k, r in A.items()}, {k: r["volver"] for k, r in A.items()})
    print("calle", s, A[s], flush=True)
    return tareas("reglas", "Pong con reglas cambiadas", "calle", K, s, _igual("calle", s, A[s], K),
                  [("Pong, dominado", 0, "fin", 600), ("Reglas nuevas, inicio", 1, "inicio", 300), ("Reglas nuevas, dominado", 1, "fin", 900), ("Regreso, inicio", 2, "inicio", 600),
                   ("Regreso, dominado", 2, "fin", 600)], f"n {len(A)}, llegan {int(sum(r['llega'] for r in A.values()))}, primeros al volver {sum(r['primeros'] for r in A.values()) / len(A):.3f}")


def _corta(j: str, entorno: str, clave: str, T_: int, actos, inicio: int, fin: int, cuentas=("Aciertos", "Fallos"), cierre: str = "") -> tuple[Path, float]:
    """Los juegos medidos en bancos060.py. actos(s, medida) -> los cuadros de la vida entera, comprobada contra lo medido."""
    A, J = medidas(RAIZ / "results" / "version06" / "bancos" / j), {"esquivar": T.Esquivar, "buscar": T.Buscar, "breakout": T.Breakout}[j]
    s = tipica({k: r[clave] for k, r in A.items()}, {k: r["pasos"] for k, r in A.items()})
    m = A[s]
    print(j, s, m, flush=True)

    def hacer():
        C, d = actos(s, m), int(m["pasos"]) // 2
        V = [(-1 if (x := J.fin(c)) is None else x, c) for c in C]
        return {"semilla": s, "codigo": codigo(), "tramos": [["Inicio", 0, V[:inicio]], ["Aprendizaje", d, V[d:d + inicio]], ["Dominado" if m["criterio"] else "Final de la vida", T_ - fin, V[-fin:]]]}
    reg = guardado(SAL / "registros" / f"{j}_accion_s{s}.json", hacer)
    v = Video(SAL / f"{j}_v060_s{s}.mp4", entorno, s, T_)
    v.cuentas = cuentas
    cuenta = [v.tramo(J, cierre or e if a == T_ - fin else e, V, a, 1) for e, a, V in reg["tramos"]]
    return v.cerrar(f"{j}, semilla {s}, n {len(A)}, llegan al criterio {sum(r['criterio'] for r in A.values())}", cuenta), v.marcas[-1][1]


def esquivar():
    import bancos060 as B

    def actos(s, medida):
        D = X.D
        m, ag, C = D.MundoDesafios([B.ESQUIVAR], s), D.agente(s), []
        o = m.observar()
        while not m.fin:
            o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
            C.append(T.Atrapar.cuadro(m.j.m))
        I = m.fases[0]["intentos"]
        assert B.final([x for _, x in I], [t for t, _ in I], 50_000)["acierto_final"] == medida["acierto_final"], "la vida grabada no es la medida"
        return C
    return _corta("esquivar", "Esquivar", "acierto_final", 50_000, actos, 45, 450)


def buscar():
    import bancos060 as B
    from bioelastic.mundo import buscar as BU

    class Mirado(BU.MundoBuscar):
        def _nuevo(self):
            self.quedo = [int(x) for x in (*self.cuerpo, *self.blanco)] if self.t else None
            super()._nuevo()

    def actos(s, medida):
        r, m, C = nucleo.vida("buscar", s, 50_000, registrar=True), Mirado(s), []
        for a, *_ in r["registro"]:
            x = m.paso(int(a)).intento
            C.append([m.t, *(m.quedo if x >= 0 else [int(v) for v in (*m.cuerpo, *m.blanco)]), x])
        assert B.final([x for _, x in m.intentos], [t for t, _ in m.intentos], 50_000)["acierto_final"] == medida["acierto_final"], "la vida grabada no es la medida"
        return C
    return _corta("buscar", "Buscar un blanco", "acierto_final", 50_000, actos, 45, 450)


def breakout():
    from bioelastic.mundo import breakout as BK

    def actos(s, medida):
        r, m, C = nucleo.vida("breakout", s, 200_000, registrar=True), BK.MundoBreakout(BK.ConfigBreakout(), s), []
        for a, *_ in r["registro"]:
            o = m.paso(int(a))
            c = m.cuadro()
            if o.perdida:                     # el muro y la pelota como quedaron, no los del episodio nuevo
                c[1:6], c[6] = [o.antes.bx, o.antes.by, o.antes.tx, o.antes.ty, o.antes.pos], C[-1][6]
            C.append(c)
        assert abs(sum(e[2] for e in m.episodios[-100:]) / 100 - medida["ladrillos"]) < 1e-9, "la vida grabada no es la medida"
        return C
    return _corta("breakout", "Breakout de MinAtar", "ladrillos", 200_000, actos, 60, 450, ("Ladrillos", "Pelotas perdidas"), "Final de la vida")          # enmienda 6


class Figuras:
    """W4 no es un tablero: se dibuja lo que atiende la red, su energía y sus aciertos."""
    p, previos = None, []
    TINTES = ((0.50, 0.74, 1.0), (1.0, 0.78, 0.30), (0.78, 0.58, 1.0), (0.90, 0.92, 0.96))

    @classmethod
    def figura(cls, x: float, y: float, s: int, r: float, a: float):
        """Un símbolo, de cuatro: círculo, cuadrado, triángulo o rombo."""
        cr = cls.p.cr
        cr.set_source_rgba(*cls.TINTES[s], a)
        if s == 0:
            cr.arc(x, y, r, 0, 7)
        elif s == 1:
            cr.rectangle(x - 0.88 * r, y - 0.88 * r, 1.76 * r, 1.76 * r)
        else:
            q = [(0, -1.1), (1.05, 0.8), (-1.05, 0.8)] if s == 2 else [(0, -1.2), (1.1, 0), (0, 1.2), (-1.1, 0)]
            for i, (dx, dy) in enumerate(q):
                (cr.line_to if i else cr.move_to)(x + dx * r, y + dy * r)
            cr.close_path()
        cr.fill()


class Cinta(Figuras):
    """c: [los últimos pasos: (símbolo de cada fuente, fuente atendida, 1 bien, 0 mal, -1 sin regla), energía, corrimiento, estación]."""
    VE = 11

    @classmethod
    def dibujar(cls, cr, c, _):
        pasos, E, corre, estacion = c
        p, x0, paso = cls.p, PX + 170, 64
        for k, nombre in enumerate(("Fuente 1", "Fuente 2", "Ruido")):
            y = PY + 130 + 170 * k
            p.caja(PX + 170, y - 62, 712, 124, T.LINEA, 16, 0.14)
            p.texto(PX + 24, y + 10, nombre, 27, SUAVE)
        p.texto(PX + 24, PY + 32, f"Estación {'A' if estacion == 0 else 'B'}", 30, AZUL, True)
        p.texto(PX + 230, PY + 32, "Lo que emite cada fuente; con borde, la que atiende la red", 24, SUAVE)
        cr.save()
        cr.rectangle(PX + 170, PY + 40, 712, 560)
        cr.clip()
        for i, (S, f, ok) in enumerate(pasos):
            x = x0 + 28 + (i + 1 - corre + cls.VE - len(pasos)) * paso
            for k, s in enumerate(S):
                y = PY + 130 + 170 * k
                cls.figura(x, y, s, 18, 1.0 if k == f else 0.35)
                if k == f:
                    cr.set_source_rgb(*(VERDE if ok == 1 else ROJO if ok == 0 else SUAVE))
                    cr.set_line_width(6)
                    cr.arc(x, y, 29, 0, 7)
                    cr.stroke()
        cr.restore()
        p.texto(PX + 902, PY + 66, "Energía", 23, SUAVE)
        p.caja(PX + 920, PY + 78, 50, 476, T.LINEA, 14, 0.25)
        h = max(8.0, 476 * min(1.0, E))
        p.caja(PX + 920, PY + 554 - h, 50, h, AZUL, 14)
        p.texto(PX + 914, PY + 594, f"{E:.2f}", 28, BLANCO, True)


class Curso(Figuras):
    """c: [hasta qué paso, energía cada 100, acierto cada 100, cambios (paso, si es nueva)]; la vida entera, que se va escribiendo."""

    @classmethod
    def dibujar(cls, cr, c, _):
        t, E, A, cambios, total = c
        p, x0, w = cls.p, PX + 70, PW - 100
        X = lambda q: x0 + w * q / total  # noqa: E731
        for y, nombre, V, col in ((PY + 50, "Energía", E, AZUL), (PY + 350, "Acierto al anticipar, últimas 200", A, VERDE)):
            h = 220
            a, b = 0, 0
            for q, _n in [*cambios, (total, False)]:                    # las dos estaciones, en dos fondos
                q = min(q, t)
                p.cr.set_source_rgba(*(AZUL if b % 2 else SUAVE), 0.11 if b % 2 else 0.05)
                p.cr.rectangle(X(a), y, X(q) - X(a), h)
                p.cr.fill()
                a, b = q, b + 1
                if q >= t:
                    break
            for q, nueva in cambios:
                if q <= t:
                    p.cr.set_source_rgba(*(T.AMBAR if nueva else SUAVE), 0.95 if nueva else 0.35)
                    p.cr.set_line_width(4 if nueva else 2)
                    p.cr.move_to(X(q), y)
                    p.cr.line_to(X(q), y + h)
                    p.cr.stroke()
            p.cr.set_source_rgb(*T.LINEA)
            p.cr.set_line_width(3)
            p.cr.rectangle(x0, y, w, h)
            p.cr.stroke()
            p.texto(x0, y - 14, nombre, 27, col, True)
            p.texto(PX + 40, y + 18, "1", 24, SUAVE)
            p.texto(PX + 40, y + h, "0", 24, SUAVE)
            V = [(q, v) for q, v in V if q <= t]
            p.cr.set_source_rgb(*col)
            p.cr.set_line_width(4)
            for i, (q, v) in enumerate(V):
                (p.cr.line_to if i else p.cr.move_to)(X(q), y + h * (1 - min(1.0, v)))
            p.cr.stroke()
            if V:
                p.cr.arc(X(V[-1][0]), y + h * (1 - min(1.0, V[-1][1])), 9, 0, 7)
                p.cr.fill()
        p.cr.set_source_rgb(*T.AMBAR)
        p.cr.rectangle(x0, PY + 598, 8, 26)
        p.cr.fill()
        p.texto(x0 + 20, PY + 620, "llegan reglas nuevas", 25, T.AMBAR)
        p.cr.set_source_rgb(*SUAVE)
        p.cr.rectangle(x0 + 330, PY + 598, 4, 26)
        p.cr.fill()
        p.texto(x0 + 346, PY + 620, "vuelven reglas conocidas", 25, SUAVE)


ESCALA.update({Cinta: 1.0, Curso: 1.0})


def vida_w4(s: int, medida: dict) -> dict:
    """La vida en Rust y sus actos repetidos en el mundo de Python, con la misma crianza: lo que emitió cada fuente, qué atendió y si acertó."""
    XN, EX = XC.N.XF.XN if hasattr(XC.N.XF, "XN") else __import__("exp_necesidad"), __import__("examen")
    from bioelastic.mundo import Agente, Mundo, config
    from bioelastic.mundo.mundo import Salida
    d = EX.condicion_w4({"cerebro": {}}, "video_w4")
    m = Mundo(config(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["mundo"].items()}), semilla=s)
    fab = XN.fabrica("video_w4", s, d, m.cfg.K)
    ag = Agente(None, semilla=10_000 + s, K=m.cfg.K, aprendiz=fab, tendencia=fab.tendencia)
    r = nucleo.vidas_w4([nucleo.pedido_w4(m.cfg, s, 10_000 + s, {**fab.args, "tendencia": fab.tendencia}, d["crianza"], d["horizonte"], XN.VENTANA_ACTIVIDAD, genoma=ag.genoma, registrar=True)])[0]
    ok = dict(map(tuple, r["pred"]))
    assert r["t"] == medida["vida"] and abs(sum(ok.values()) / len(ok) - medida["anticipacion"]) < 1e-12, "la vida grabada no es la medida"

    class Repite:
        def __init__(self):
            self.i = -1

        def paso(self, _):
            self.i += 1
            a, q, x, y, *_r = r["registro"][self.i]
            return Salida(int(a), int(q), int(x), int(y))
    i, C = m.agregar_agente(Repite()), []
    for t in range(1, r["t"] + 1):
        if t <= d["crianza"]["pasos"]:
            x = min(d["crianza"]["racion_max"], max(0.0, d["crianza"]["E_cria"] - m.agentes[i].vit.contenido_energia()))
            if x > 0:
                m.pagar(i, x)
        f = m.agentes[i].fuente
        m.paso()
        assert abs(m.agentes[i].vit.E - r["registro"][t - 1][4]) < 1e-9, (t, "otro mundo")
        C.append([[int(x) for x in m.simbolo], f, ok.get(t, -1), round(float(m.agentes[i].vit.E), 4), int(m.contexto)])
    return {"semilla": s, "codigo": codigo(), "pasos": C, "cambios": [[t, q == "nueva"] for t, q in r["cambios"]]}


def w4():
    A = medidas(ESC / "w4" / "hr")
    s = tipica({k: r["anticipacion"] for k, r in A.items()}, {k: r["reglas_nuevas"] if r["reglas_nuevas"] == r["reglas_nuevas"] else float("inf") for k, r in A.items()})
    print("w4", s, A[s], flush=True)
    reg = guardado(SAL / "registros" / f"w4_s{s}.json", lambda: vida_w4(s, A[s]))
    C, total, cuenta = reg["pasos"], len(reg["pasos"]), []
    v = Video(SAL / f"w4_v060_s{s}.mp4", "Supervivencia", s, total)
    Figuras.p = v.p

    def paso_a_paso(etapa, a, b):
        v.marcas.append((etapa, round(v.cuadros / FPS, 1)))
        si = no = 0
        for i in range(a, b):
            si, no = si + (C[i][2] == 1), no + (C[i][2] == 0)
            for k in range(1, 4):
                v.cuadro(Cinta, etapa, [[c[:3] for c in C[max(0, i - Cinta.VE):i + 1]], C[i][3], k / 3, C[i][4]], [], si, no, i + 1, "10 pasos por segundo", None, None)
        cuenta.append((si, no))
    paso_a_paso("Primeros pasos", 0, 60)
    E, acierto, ult = [], [], []
    for t, c in enumerate(C, 1):
        if c[2] >= 0:
            ult = (ult + [c[2]])[-200:]
        if t % 50 == 0:
            E.append((t, c[3]))
            if len(ult) >= 50:
                acierto.append((t, sum(ult) / len(ult)))
    v.marcas.append(("Vida completa", round(v.cuadros / FPS, 1)))
    si = no = 0
    for t in range(25, total + 1, 25):
        si, no = si + sum(c[2] == 1 for c in C[t - 25:t]), no + sum(c[2] == 0 for c in C[t - 25:t])
        v.cuadro(Curso, "Vida completa", [t, E, acierto, reg["cambios"], total], [], si, no, t, "750 pasos por segundo", None, None)
    cuenta.append((si, no))
    paso_a_paso("Final de la vida", total - 100, total)
    x = [r["vida"] for r in A.values()]
    return v.cerrar(f"w4, semilla {s}, n {len(A)}, llegan al final {sum(q >= 30_000 for q in x)}, cambios {len(reg['cambios'])}, nuevas {sum(q for _, q in reg['cambios'])}", cuenta), v.marcas[1][1] + 32


VIDEOS = {q.__name__: q for q in (mountaincar, pong, cartpole, acrobot, retencion, atrapar, mountaincar_lento, familias, espejo, reglas, w4, breakout, buscar, esquivar)}

if __name__ == "__main__":
    for q in sys.argv[1:] or VIDEOS:
        f, t = VIDEOS[q]()
        gif(f, GAL / f"vigente_{q}.gif", t + 1, 8, 320)
