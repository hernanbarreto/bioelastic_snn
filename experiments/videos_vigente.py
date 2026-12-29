"""Los videos de la figura 1 del README: la versión vigente, en acción continua, sin láminas ni pausas. MountainCar, Acrobot, Pong y retención en CartPole.

Qué vida y qué tramos se ven lo dice experiments/videos_criterios.json (enmienda 3). Las vidas se corren de nuevo y tienen que dar los números medidos.
En pantalla: el entorno, la etapa, el paso de la vida, aciertos y fallos de la etapa, la velocidad, la semilla, la versión y la firma.

    python experiments/videos_vigente.py [mountaincar acrobot pong retencion]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import videos_v06 as V6          # fija el entorno antes de importar NumPy  # noqa: I001
import videos_telefono as T
from videos_telefono import AZUL, BLANCO, FPS, PANEL, PH, PV, PW, PX, PY, ROJO, SUAVE, VERDE

V5, SAL, GAL, VERSION = V6.V5, V6.SAL, V6.GAL, V6.VERSION
LADO, ALTO = 1080, 720                          # el video, cuadrado, y el alto del panel
ESCALA = {T.Montana: 1.0, T.Carro: 1.0, T.Pong: 1.125, T.Acrobot: 1.125}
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

    def cuadro(self, J, etapa: str, c, previos, si: int, no: int, paso: int, vel: int, salio, brillo):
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
        p.centrado(976, f"Paso {N(paso)} de {N(self.total)}  ·  reproducción ×{vel}", 31, BLANCO, False, x=LADO / 2, ancho=LADO - 80)
        p.centrado(1034, self.pie, 27, SUAVE, False, x=LADO / 2, ancho=LADO - 80)
        self.ff.stdin.write(p.bytes())
        self.cuadros += 1

    def tramo(self, J, etapa: str, V: list, desde: int, vel: int) -> tuple[int, int]:
        """Pasos seguidos, a velocidad constante. V: [(1 acierto, 0 fallo, -1 nada; cuadro)]; desde: los pasos de la vida antes del primero."""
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
            self.cuadro(J, etapa, c, [u[1] for u in V[max(0, i - 8):i]] if J is T.Pong else [], si, no, desde + i + 1, vel, anillo, ultimo if quedan > 0 else None)
            quedan -= 1
            q = i + 1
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
        return {"semilla": s, "codigo": V5.codigo(), "tramos": [[e, a, V[a:b]] for e, a, b in Q]}
    reg = V5.guardado(SAL / "registros" / f"{nombre}_accion_s{s}.json", hacer)
    v = Video(SAL / f"{nombre}_v060_s{s}.mp4", entorno, s, J.pasos)
    cuenta = [v.tramo(J, e, V, a, vel) for e, a, V in reg["tramos"]]
    f = v.cerrar(f"{nombre}, semilla {s}, criterio en el paso {N(A[s]['domina'])}, n {len(A)}, sin fallos al final {int(sum(r['sostiene'] for r in A.values()))}", cuenta)
    return f, next(t for e, t in v.marcas if e.startswith("Dominado"))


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


if __name__ == "__main__":
    for q in sys.argv[1:] or ("mountaincar", "acrobot", "pong", "retencion"):
        f, t = {"mountaincar": mountaincar, "acrobot": acrobot, "pong": pong, "retencion": retencion}[q]()
        V5.gif(f, GAL / f"vigente_{q}.gif", t + 1, 8, 320)
