"""Los videos de la figura 1 del README: la versión vigente, en acción continua, sin láminas ni pausas. MountainCar, Acrobot, Pong y retención en CartPole.

Qué vida y qué tramos se ven lo dice experiments/videos_criterios.json (enmienda 3). Las vidas se corren de nuevo y tienen que dar los números medidos.
En pantalla: el entorno, la etapa, el paso de la vida, aciertos y fallos de la etapa, la velocidad, la semilla, la versión y la firma.

    python experiments/videos_vigente.py [mountaincar pong cartpole ...]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import videos_v06 as V6          # fija el entorno antes de importar NumPy  # noqa: I001
import exp_conjunta as XC
import videos_telefono as T
from videos_telefono import AZUL, BLANCO, FPS, PANEL, PH, PV, PW, PX, PY, ROJO, SUAVE, VERDE

RAIZ, V5, SAL, GAL, VERSION = V6.RAIZ, V6.V5, V6.SAL, V6.GAL, V6.VERSION
LADO, ALTO = 1080, 720                          # el video, cuadrado, y el alto del panel
ESCALA = {T.Montana: 1.0, T.Lenta: 1.0, T.Carro: 1.0, T.Pong: 1.125, T.Acrobot: 1.125, T.Atrapar: 1.09}
N = PV._miles


class Video:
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
        p.texto(LADO - 40 - p.ancho_texto(etapa, 32, True), 57, etapa, 32, AZUL, True)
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
        for x, n, t, q, b in ((40, si, "Aciertos", VERDE, brillo == 1), (LADO / 2 + 8, no, "Fallos", ROJO, brillo == 0)):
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
    A, J = V6.medidas(V6.ESC / carpeta / "hr"), T.JUEGOS[j]
    s = V5.tipica({k: r[clave] for k, r in A.items()}, {k: r["domina"] for k, r in A.items()})

    def hacer():
        C, _, m = V6.grabar(j, {}, s, A[s])
        V, Q = [(-1 if (x := J.fin(c)) is None else x, c) for c in C], tramos(int(A[s]["domina"]), [list(x) for x in getattr(m, "cambios", [])])
        return {"semilla": s, "codigo": V5.codigo(), "tramos": [[e if A[s]["llega"] or e != "Dominado" else "Final de la vida", a, V[a:b]] for e, a, b in Q]}
    reg = V5.guardado(SAL / "registros" / f"{nombre}_accion_s{s}.json", hacer)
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


V5.TRAMOS = [("CartPole, inicio", 0, "inicio", 300), ("CartPole, dominado", 0, "fin", 1000), ("Pong", 1, "fin", 360), ("Pong, nivel 8", 2, "fin", 360), ("Regreso a CartPole", 3, "inicio", 3000)]


def retencion():
    A = V6.medidas(V6.V06 / "v06")
    s = V5.tipica({k: r["fases"][2]["sabe"]["carro"]["acierto"] for k, r in A.items()}, {k: V5.pasos_en_dominar(r) for k, r in A.items()})
    r = A[s]
    reg = V5.guardado(SAL / "registros" / f"retencion_accion_s{s}.json", lambda: {"semilla": s, "codigo": V5.codigo(), "vida": V5.vivir_grabando("v060", s, r)})
    v, cuenta = Video(SAL / f"retencion_v060_s{s}.mp4", "Tareas sucesivas", s, r["pasos"]), []
    for (e, fase, donde, _), V in zip(V5.TRAMOS, reg["vida"]):
        f = r["fases"][fase]
        cuenta.append(v.tramo(V5.JUEGO_DE[f["nombre"]], e, V, f["t0"] if donde == "inicio" else f["t1"] - len(V), 2))
    diez = [sum(map(int, q["fases"][3]["intentos"][:10])) for q in A.values()]
    f = v.cerrar(f"retencion, semilla {s}, n {len(A)}, diez de diez {sum(d == 10 for d in diez)}, media de los primeros diez {sum(diez) / len(diez):.2f}", cuenta)
    return f, v.marcas[-1][1]


def _vida(que: str, guion: str, K: dict, s: int, comprobar) -> dict:
    """La vida de una secuencia en la referencia (Python), mirando cada paso, con las tareas tal como quedaron. comprobar(r): que sea la medida."""
    X, D, vidas = V5.X, V5.X.D, []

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
    return {"semilla": s, "codigo": V5.codigo(), "pasos": r["pasos"], "fases": [{k: f[k] for k in ("nombre", "t0", "t1")} for f in r["fases"]],
            "visto": [[x[1:] for x in vidas[0].visto if x[0] == i] for i in range(len(r["fases"]))]}


def tareas(que: str, entorno: str, guion: str, K: dict, s: int, comprobar, tramos, leyenda: str) -> tuple[Path, float]:
    """tramos: [(etapa, tarea, "inicio" o "fin", pasos)], como los fija videos_criterios.json (enmienda 4)."""
    def hacer():
        r = _vida(que, guion, K, s, comprobar)
        V = r.pop("visto")
        return {**r, "tramos": [[e, (r["fases"][i]["t0"] if d == "inicio" else r["fases"][i]["t1"] - n), V[i][:n] if d == "inicio" else V[i][-n:]] for e, i, d, n in tramos]}
    reg = V5.guardado(SAL / "registros" / f"{que}_accion_s{s}.json", hacer)
    v, juego = Video(SAL / f"{que}_v060_s{s}.mp4", entorno, s, reg["pasos"]), lambda i: {"atrapar": T.Atrapar, "carro": T.Carro, "pong": T.Pong}[K["desafios"][reg["fases"][i]["nombre"]]["juego"]]
    cuenta = [v.tramo(juego(i), e, V, a, 2) for (e, a, V), (_, i, _, _) in zip(reg["tramos"], tramos)]
    return v.cerrar(f"{que}, semilla {s}, {leyenda}", cuenta), next(t for (e, t), (_, _, d, _) in zip(v.marcas, tramos) if d == "fin")


def _igual(m: str, s: int, medida: dict, K: dict):
    """Las cuentas de exp_conjunta con esta vida tienen que ser las guardadas."""
    def comprobar(r):
        X = V5.X
        d = [float(X.hasta_dominar(f, K)) for f in r["fases"]]
        h = {"domina": sum(d), "tercero": d[2]} if m.startswith("familia") else {"domina": d[1], "volver": d[2]}
        assert all(h[k] == medida[k] for k in h), (m, s, h, medida)
    return comprobar


def familias():
    K, A = XC.guiones("familia_muda"), V6.medidas(V6.ESC / "familia_muda" / "hr")
    s = V5.tipica({k: r["domina"] for k, r in A.items()}, {k: r["tercero"] for k, r in A.items()})
    print("familias", s, A[s], flush=True)
    return tareas("familias", "Tres juegos en una vida", "familia_muda", K, s, _igual("familia_muda", s, A[s], K),
                  [("Atrapar, inicio", 0, "inicio", 30), ("Atrapar, dominado", 0, "fin", 130), ("CartPole, inicio", 1, "inicio", 300), ("CartPole, dominado", 1, "fin", 1600), ("Pong, inicio", 2, "inicio", 180),
                   ("Pong, dominado", 2, "fin", 960)], f"n {len(A)}, dominan los tres {int(sum(r['llega'] for r in A.values()))}")


def espejo():
    K = XC.XE.criterios("espejo")[1]
    A = V6.medidas(RAIZ / "results" / "version06" / "espejo" / "v06")
    paso = {k: [float(V5.X.hasta_dominar(f, K)) for f in r["fases"]] for k, r in A.items()}
    s = V5.tipica({k: d[1] for k, d in paso.items()}, {k: sum(d) for k, d in paso.items()})

    def comprobar(r):
        for a, b in zip(r["fases"], A[s]["fases"], strict=True):
            mal = [k for k in ("nombre", "t0", "t1", "domina", "intentos", "E") if a.get(k) != b.get(k)]
            assert not mal, (a["nombre"], mal)
    print("espejo", s, paso[s], "medianas", [sorted(d[i] for d in paso.values())[50] for i in range(3)], flush=True)
    return tareas("espejo", "Atrapar y su contrario", "espejo", K, s, comprobar,
                  [("Atrapar, dominado", 0, "fin", 120), ("Controles invertidos, inicio", 1, "inicio", 90), ("Controles invertidos, dominado", 1, "fin", 150), ("Regreso, inicio", 2, "inicio", 90),
                   ("Regreso, dominado", 2, "fin", 120)], f"n {len(A)}, dominan los tres {sum(all(f['domina'] for f in r['fases']) for r in A.values())}")


def reglas():
    K, A = XC.guiones("calle"), V6.medidas(V6.ESC / "calle" / "hr")
    s = V5.tipica({k: r["domina"] for k, r in A.items()}, {k: r["volver"] for k, r in A.items()})
    print("calle", s, A[s], flush=True)
    return tareas("reglas", "Pong con reglas cambiadas", "calle", K, s, _igual("calle", s, A[s], K),
                  [("Pong, dominado", 0, "fin", 600), ("Reglas nuevas, inicio", 1, "inicio", 300), ("Reglas nuevas, dominado", 1, "fin", 900), ("Regreso, inicio", 2, "inicio", 600),
                   ("Regreso, dominado", 2, "fin", 600)], f"n {len(A)}, llegan {int(sum(r['llega'] for r in A.values()))}, primeros al volver {sum(r['primeros'] for r in A.values()) / len(A):.3f}")


VIDEOS = {q.__name__: q for q in (mountaincar, pong, cartpole, acrobot, retencion, atrapar, mountaincar_lento, familias, espejo, reglas)}

if __name__ == "__main__":
    for q in sys.argv[1:] or VIDEOS:
        f, t = VIDEOS[q]()
        V5.gif(f, GAL / f"vigente_{q}.gif", t + 1, 8, 320)
