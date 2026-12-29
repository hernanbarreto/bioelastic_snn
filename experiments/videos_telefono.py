"""El dibujo de los videos para el teléfono: un solo panel grande, el intento de ahora, un contador de logrados y fallados y una marca por intento.

Recibe una vida ya grabada (videos_v05.py la elige, la repite y comprueba que sea la medida) y no decide nada: muestra los primeros intentos y los últimos,
todos seguidos, salgan como salgan.
"""
from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path


import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
import pong_video as PV  # noqa: E402
from bioelastic.mundo import acrobot, atrapar, carro, montana, pong  # noqa: E402
from bioelastic.mundo.montana import altura  # noqa: E402

W, H, FPS = 1080, 1350, 30
FONDO, PANEL, LINEA, BLANCO, SUAVE = (0.05, 0.06, 0.08), (0.09, 0.11, 0.15), (0.42, 0.46, 0.54), (0.97, 0.97, 0.97), (0.70, 0.74, 0.82)
VERDE, ROJO, AMBAR, AZUL = (0.30, 0.88, 0.45), (1.0, 0.38, 0.34), (1.0, 0.78, 0.30), (0.50, 0.74, 1.0)
PX, PY, PW, PH = 40, 300, W - 80, 640          # el panel del juego


class Juego:
    limite: int | None = None
    previos: list = []                         # los cuadros de recién, para la estela

    @staticmethod
    def fin(c) -> int | None:
        """1 si el intento salió en este paso, 0 si falló, None si sigue."""


class Montana(Juego):
    mundo, cfg, pasos, limite = montana.MundoMontana, montana.ConfigMontana(), 100_000, 200
    titulo, meta = "Subir la montaña", "Llegar a la bandera antes de que se acabe el tiempo"
    si, no = "¡LLEGÓ!", "NO LLEGÓ"
    nacida, sabe, real = (2, 2), (10, 2), 30             # cuántos intentos y a qué velocidad
    fin = staticmethod(lambda c: 1 if c[4] else 0 if c[5] else None)

    @staticmethod
    def dibujar(cr, c, salio):
        m = 50
        px = lambda x: PX + m + (x + 1.2) / 1.8 * (PW - 2 * m)  # noqa: E731
        py = lambda x: PY + PH - 70 - float(altura(x)) * (PH - 230)  # noqa: E731
        xs = np.linspace(-1.2, 0.6, 200)
        cr.move_to(px(-1.2), PY + PH)
        for x in xs:
            cr.line_to(px(x), py(x))
        cr.line_to(px(0.6), PY + PH)
        cr.close_path()
        cr.set_source_rgb(0.17, 0.21, 0.28)
        cr.fill()
        for i, x in enumerate(xs):
            (cr.line_to if i else cr.move_to)(px(x), py(x))
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(7)
        cr.stroke()
        gx, gy = px(0.5), py(0.5)
        cr.set_source_rgb(*BLANCO)
        cr.set_line_width(7)
        cr.move_to(gx, gy)
        cr.line_to(gx, gy - 120)
        cr.stroke()
        cr.set_source_rgb(*(VERDE if salio == 1 else AMBAR))
        cr.move_to(gx, gy - 122)
        cr.line_to(gx - 74, gy - 95)
        cr.line_to(gx, gy - 68)
        cr.close_path()
        cr.fill()
        x = float(c[1])
        cr.save()
        cr.translate(px(x), py(x))
        cr.rotate(math.atan2(py(x + 0.01) - py(x - 0.01), px(x + 0.01) - px(x - 0.01)))
        cr.set_source_rgb(*(VERDE if salio == 1 else AZUL))
        redondo(cr, -48, -66, 96, 44, 14)
        cr.fill()
        cr.set_source_rgb(*BLANCO)
        for dx in (-28, 28):
            cr.arc(dx, -17, 15, 0, 2 * math.pi)
            cr.fill()
        cr.restore()


class Carro(Juego):
    mundo, cfg, pasos, limite = carro.MundoCarro, carro.ConfigCarro(), 50_000, 500
    titulo, meta = "Equilibrar el palo", "Si se inclina de más, pierde. Gana si llena la barra"
    si, no = "¡LO SOSTUVO!", "SE CAYÓ"
    nacida, sabe, real = (8, 1), (8, 3), 50
    fin = staticmethod(lambda c: 1 if c[7] else 0 if c[6] else None)

    @staticmethod
    def dibujar(cr, c, salio):
        esc, piso = (PW - 160) / 4.8, PY + PH - 130
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(7)
        cr.move_to(PX + 80, piso)
        cr.line_to(PX + PW - 80, piso)
        cr.stroke()
        for s in (-1, 1):                    # los bordes: salirse también es caerse
            cr.set_source_rgb(*ROJO)
            cr.rectangle(PX + PW / 2 + s * 2.4 * esc - 5, piso - 30, 10, 60)
            cr.fill()
        x, th = PX + PW / 2 + float(c[1]) * esc, float(c[3])
        cr.set_source_rgb(*(ROJO if salio == 0 else VERDE if salio == 1 else AZUL))
        redondo(cr, x - 75, piso - 74, 150, 62, 14)
        cr.fill()
        cr.set_source_rgb(*AMBAR)
        cr.set_line_width(24)
        cr.set_line_cap(1)
        cr.move_to(x, piso - 74)
        cr.line_to(x + 280 * math.sin(th), piso - 74 - 280 * math.cos(th))
        cr.stroke()
        cr.set_line_cap(0)


class Acrobot(Juego):
    mundo, cfg, pasos, limite = acrobot.MundoAcrobot, acrobot.ConfigAcrobot(), 200_000, 500
    titulo, meta = "Los dos palos", "Levantar la punta hasta pasar la línea"
    si, no = "¡PASÓ LA LÍNEA!", "NO LLEGÓ"
    nacida, sabe, real = (1, 8), (12, 4), 15
    fin = staticmethod(lambda c: 1 if c[6] else 0 if c[7] else None)

    @staticmethod
    def dibujar(cr, c, salio):
        L, cx, cy = 140, PX + PW / 2, PY + PH / 2 - 36
        cr.set_source_rgb(*(VERDE if salio == 1 else AMBAR))
        cr.set_line_width(7)
        cr.set_dash([26, 16])
        cr.move_to(PX + 60, cy - L)
        cr.line_to(PX + PW - 60, cy - L)
        cr.stroke()
        cr.set_dash([])
        a, b = float(c[1]), float(c[1]) + float(c[2])
        p = [(cx, cy), (cx + L * math.sin(a), cy + L * math.cos(a))]
        p.append((p[1][0] + L * math.sin(b), p[1][1] + L * math.cos(b)))
        cr.set_line_cap(1)
        cr.set_line_width(26)
        for (q, r), col in zip(zip(p, p[1:]), (AZUL, AZUL)):
            cr.set_source_rgb(*col)
            cr.move_to(*q)
            cr.line_to(*r)
            cr.stroke()
        cr.set_line_cap(0)
        for q, r, col in ((p[0], 17, BLANCO), (p[1], 13, BLANCO), (p[2], 25, VERDE if salio == 1 else AMBAR)):
            cr.set_source_rgb(*col)
            cr.arc(*q, r, 0, 2 * math.pi)
            cr.fill()


class Pong(Juego):
    mundo, cfg, pasos = pong.MundoPong, replace(pong.ConfigPong(), evolucion_desde=50_000), 150_000
    titulo, meta = "Pong", "Que la paleta de la derecha no deje pasar la pelota"
    si, no = "¡GOLPE!", "SE LE PASÓ"
    nacida, sabe, real = (8, 2), (10, 2), 30             # con la dificultad fija; después, la subida
    fin = staticmethod(lambda c: 1 if c[5] else 0 if c[6] else None)

    @staticmethod
    def dibujar(cr, c, salio):
        k = Pong.cfg
        s = min((PW - 40) / k.ancho, (PH - 40) / k.alto)
        x0, y0 = PX + (PW - s * k.ancho) / 2, PY + (PH - s * k.alto) / 2
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(6)
        cr.rectangle(x0, y0, s * k.ancho, s * k.alto)
        cr.stroke()
        h = (c[9] if len(c) > 9 else k.paleta) / 2
        cr.set_source_rgb(*(VERDE if salio == 1 else ROJO if salio == 0 else AMBAR if len(c) > 10 and c[10] else AZUL))   # c[10]: en ese paso los actos están cambiados
        redondo(cr, x0 + s * k.ancho - 26, y0 + (k.alto - c[4] - h) * s, 22, 2 * h * s, 8)
        cr.fill()
        bola = lambda q: (x0 + q[2] * s, y0 + (k.alto - q[3]) * s)  # noqa: E731
        for i, q in enumerate(Pong.previos):
            if q[1]:
                cr.set_source_rgba(*AMBAR, 0.08 + 0.05 * i)
                cr.arc(*bola(q), 10 + 1.5 * i, 0, 2 * math.pi)
                cr.fill()
        if c[1]:
            if salio == 1:                   # el golpe
                cr.set_source_rgba(*VERDE, 0.9)
                cr.set_line_width(9)
                cr.arc(*bola(c), 58, 0, 2 * math.pi)
                cr.stroke()
            cr.set_source_rgb(1.0, 0.88, 0.35)
            cr.arc(*bola(c), 26, 0, 2 * math.pi)
            cr.fill()


class Lenta(Montana):
    """El mismo valle con el tiempo partido en cuatro."""
    cfg, pasos, limite, real = montana.ConfigMontana(lentitud=4), 400_000, 800, 120


class Atrapar(Juego):
    mundo, cfg, pasos = atrapar.MundoAtrapar, atrapar.ConfigAtrapar(), 50_000
    titulo, real = "Atrapar", 10
    bola = (1.0, 0.88, 0.35)
    suave = True                              # va a pocos pasos por segundo: entre un paso y otro se interpola
    fin = staticmethod(lambda c: None if not c[4] else int(c[5] > 0))

    @staticmethod
    def cuadro(m) -> list:
        o = m.observar()
        q = o.antes or o                      # al terminar, dónde quedó todo y no la caída nueva
        return [m.t, q.fila, q.col, q.paleta, int(o.fin), o.r_juego]

    @staticmethod
    def entre(a, b, k: float) -> list:
        """El cuadro a una fracción k del camino entre dos pasos; tras una caída terminada, se parte de la nueva."""
        f, p = (0, 2) if a is None or a[4] else (a[1], a[3])
        return [b[0], f + k * (b[1] - f), b[2], p + k * (b[3] - p), *b[4:]]

    @classmethod
    def dibujar(cls, cr, c, salio):
        filas, cols = 10, 5                   # c: [t, fila, columna, paleta, terminó, premio]
        lado = (PH - 30) / filas
        x0, y0 = PX + (PW - 1.6 * lado * cols) / 2, PY + 15
        ancho = 1.6 * lado
        cr.set_source_rgb(0.13, 0.16, 0.21)
        for k in range(cols):
            if k % 2 == 0:
                cr.rectangle(x0 + k * ancho, y0, ancho, lado * filas)
                cr.fill()
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(5)
        cr.rectangle(x0, y0, ancho * cols, lado * filas)
        cr.stroke()
        cr.set_source_rgb(*(VERDE if salio == 1 else ROJO if salio == 0 else AZUL))
        redondo(cr, x0 + c[3] * ancho + 8, y0 + (filas - 1) * lado + 30, ancho - 16, 26, 10)
        cr.fill()
        cr.set_source_rgb(*cls.bola)
        cr.arc(x0 + (c[2] + 0.5) * ancho, y0 + (c[1] + 0.5) * lado, 24, 0, 2 * math.pi)
        cr.fill()


class Esquivar(Atrapar):
    """La misma escena; se acierta terminando a dos columnas o más."""
    titulo, bola = "Esquivar", (1.0, 0.55, 0.30)


class Buscar(Juego):
    titulo, real, suave = "Buscar", 10, True
    fin = staticmethod(lambda c: None if c[5] < 0 else c[5])

    @staticmethod
    def entre(a, b, k: float) -> list:
        x, y = (2, 2) if a is None or a[5] >= 0 else a[1:3]          # c: [t, cuerpo x, y, blanco x, y, terminó]
        return [b[0], x + k * (b[1] - x), y + k * (b[2] - y), *b[3:]]

    @staticmethod
    def dibujar(cr, c, salio):
        lado = (PH - 30) / 5
        x0, y0 = PX + (PW - 5 * lado) / 2, PY + 15
        for i in range(5):
            for j in range(5):
                cr.set_source_rgb(*((0.13, 0.16, 0.21) if (i + j) % 2 else (0.10, 0.125, 0.165)))
                cr.rectangle(x0 + i * lado, y0 + j * lado, lado, lado)
                cr.fill()
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(5)
        cr.rectangle(x0, y0, 5 * lado, 5 * lado)
        cr.stroke()
        cr.set_source_rgb(*AMBAR)
        cr.set_line_width(10)
        cr.arc(x0 + (c[3] + 0.5) * lado, y0 + (c[4] + 0.5) * lado, 48, 0, 2 * math.pi)
        cr.stroke()
        cr.set_source_rgb(*(VERDE if salio == 1 else ROJO if salio == 0 else AZUL))
        redondo(cr, x0 + (c[1] + 0.5) * lado - 30, y0 + (c[2] + 0.5) * lado - 30, 60, 60, 14)
        cr.fill()


class Breakout(Juego):
    titulo, real, suave = "Breakout", 10, True
    fin = staticmethod(lambda c: 1 if c[7] else 0 if c[8] else None)          # c: MundoBreakout.cuadro()

    @staticmethod
    def entre(a, b, k: float) -> list:
        if a is None or a[8]:
            return b
        m = lambda i: a[i] + k * (b[i] - a[i])  # noqa: E731
        return [b[0], m(1), m(2), *b[3:5], m(5), a[6] if k < 1 else b[6], *b[7:]]

    @staticmethod
    def dibujar(cr, c, salio):
        lado = (PH - 30) / 10
        x0, y0 = PX + (PW - 10 * lado) / 2, PY + 15
        for f, col in ((1, (0.62, 0.50, 0.95)), (2, (0.42, 0.62, 0.98)), (3, (0.35, 0.80, 0.85))):
            cr.set_source_rgb(*col)
            for k in range(10):
                if int(c[6]) >> (10 * (f - 1) + k) & 1:
                    redondo(cr, x0 + k * lado + 3, y0 + f * lado + 3, lado - 6, lado - 6, 8)
                    cr.fill()
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(5)
        cr.rectangle(x0, y0, 10 * lado, 10 * lado)
        cr.stroke()
        cr.set_source_rgb(*(ROJO if salio == 0 else AZUL))
        redondo(cr, x0 + c[5] * lado + 3, y0 + 9 * lado + 16, lado - 6, 28, 10)
        cr.fill()
        cr.set_source_rgb(1.0, 0.88, 0.35)
        cr.arc(x0 + (c[1] + 0.5) * lado, y0 + (c[2] + 0.5) * lado, 21, 0, 2 * math.pi)
        cr.fill()


JUEGOS = {"montana": Montana, "carro": Carro, "acrobot": Acrobot, "pong": Pong, "montana_lenta": Lenta, "atrapar": Atrapar}


def redondo(cr, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    cr.new_sub_path()
    for cx, cy, a in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        cr.arc(cx, cy, r, math.radians(a), math.radians(a + 90))
    cr.close_path()


# ---------------------------------------------------------------------- el dibujo
class Pantalla(PV.Lienzo):
    def __init__(self):
        super().__init__(W, H)

    def centrado(self, y, s, tam, col=BLANCO, negrita=True, x=W / 2, ancho=W - 60):
        while self.ancho_texto(s, tam, negrita) > ancho:
            tam -= 1
        self.texto(x - self.ancho_texto(s, tam, negrita) / 2, y, s, tam, col, negrita)

    def caja(self, x, y, w, h, col, r=24, a=1.0):
        self.cr.set_source_rgba(*col, a)
        redondo(self.cr, x, y, w, h, r)
        self.cr.fill()


def pie(p: Pantalla, reg: dict):
    p.centrado(1256, f"Red {PV.RED} {reg['version']}", 42, BLANCO)
    p.centrado(1312, f"{PV.AUTOR}  ·  semilla {reg['semilla']}  ·  código {reg['codigo']}", 30, SUAVE, False)


def cuadro(p: Pantalla, J, reg, sabe: bool, n: int, c, hechos: list[int], salio, vel: int, avance: float, nivel=None, dice: str = ""):
    """nivel: (el de ahora, el último, logrados, fallados), en la parte de Pong que se hace cada vez más difícil."""
    p.rect(0, 0, W, H, FONDO)
    p.centrado(74, J.titulo, 58)
    p.centrado(124, J.meta, 31, SUAVE, False)
    col = AZUL if nivel else VERDE if sabe else AMBAR
    p.caja(40, 152, W - 80, 124, col, 26, 0.20)
    p.centrado(207, f"NIVEL {nivel[0]}" if nivel else "YA APRENDIÓ" if sabe else "RECIÉN NACIDA", 50, col)
    p.centrado(256, "Más rápida la pelota, más chica la paleta  ·  velocidad ×2" if nivel else
               f"Intento número {PV._miles(n)} de su vida" + (f"  ·  velocidad ×{vel}" if vel > 1 else ""), 29, BLANCO, False)
    p.caja(PX, PY, PW, PH, PANEL)
    p.cr.save()
    redondo(p.cr, PX, PY, PW, PH, 24)
    p.cr.clip()
    J.dibujar(p.cr, c, salio)
    p.cr.restore()
    if J.limite:                                     # cuánto lleva del intento
        x0 = PX + 30 + p.ancho_texto("tiempo", 28) + 18
        p.texto(PX + 30, PY + PH - 18, "tiempo", 28, SUAVE)
        p.caja(x0, PY + PH - 36, PX + PW - 30 - x0, 18, LINEA, 9, 0.5)
        p.caja(x0, PY + PH - 36, max(18, (PX + PW - 30 - x0) * avance), 18, col, 9)
    if salio is not None:
        q = VERDE if salio else ROJO
        p.cr.set_source_rgb(*q)
        p.cr.set_line_width(14)
        redondo(p.cr, PX + 7, PY + 7, PW - 14, PH - 14, 20)
        p.cr.stroke()
        t = dice or (J.si if salio else J.no)
        w = min(PW - 100, p.ancho_texto(t, 78, True) + 90)
        cx, y = (W / 2 - 75, PY + PH / 2 - 60) if J is Pong else (W / 2, PY + PH - 190 if J is Acrobot and salio else PY + 34)      # que no tape lo que importa
        if J is Pong:
            w = min(w, 430)
        p.caja(cx - w / 2, y, w, 118, AZUL if nivel else q, 28)          # se puede subir con una pelota que se pasó
        p.centrado(y + 87, t, 78, (0.03, 0.05, 0.04), x=cx, ancho=w - 40)
    a, b = nivel[2:] if nivel else (sum(hechos), len(hechos) - sum(hechos))
    for x, n_, t, q in ((40, a, "LOGRADOS", VERDE), (W / 2 + 10, b, "FALLADOS", ROJO)):
        w = W / 2 - 50
        p.caja(x, 962, w, 162, q, 26, 0.18)
        if n_ < 100:
            p.centrado(1070, str(n_), 104, q, x=x + w / 4)
            p.centrado(1057, t, 38, BLANCO, x=x + w * 0.67, ancho=w * 0.6)
        else:
            p.centrado(1048, PV._miles(n_), 84, q, x=x + w / 2)
            p.centrado(1104, t, 34, BLANCO, x=x + w / 2)
    if nivel:                                        # la escalera de niveles
        w = (W - 80) / nivel[1]
        for i in range(nivel[1]):
            p.caja(40 + i * w + 3, 1152, w - 6, 36, AZUL if i < nivel[0] else LINEA, 8, 1.0 if i < nivel[0] else 0.4)
    k = len(hechos)
    paso = min(64, (W - 100) / max(1, k))
    for i, x in enumerate(hechos):                   # una marca por intento
        cx = W / 2 + (i - (k - 1) / 2) * paso
        p.cr.set_source_rgb(*(VERDE if x else ROJO))
        p.cr.arc(cx, 1170, min(21, paso * 0.4), 0, 2 * math.pi)
        p.cr.fill()
    pie(p, reg)


def cartel(p: Pantalla, reg, lineas):
    p.rect(0, 0, W, H, FONDO)
    y = 675 - sum(1.5 * t for _, t, _ in lineas) / 2
    for s, t, col in lineas:
        y += 1.3 * t
        p.centrado(y, s, t, col)
        y += 0.2 * t
    pie(p, reg)


def video(j: str, reg: dict, salida: Path) -> None:
    J, p = JUEGOS[j], Pantalla()
    I = reg["intentos"]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(salida)], stdin=subprocess.PIPE)
    mandar = lambda n=1: ff.stdin.write(p.bytes() * n)  # noqa: E731
    for sabe, C, (k, vel) in zip((False, True), reg["cuadros"], (J.nacida, J.sabe)):
        if sabe:
            n = sum(x[1] <= reg["domina"] for x in I)
            cartel(p, reg, [("Siguió intentando", 58, SUAVE), (f"y a los {PV._miles(n)} intentos", 66, BLANCO), ("ya lo hacía seguido", 66, VERDE),
                            ("", 40, SUAVE), ("Ahora, sus últimos", 46, SUAVE), (f"{k} intentos seguidos", 46, SUAVE)])
            mandar(int(2.8 * FPS))
        base, hechos = (len(I) - len(C) if sabe else 0), []
        for i, E in enumerate(C):
            salio, f = I[base + i][2], 0
            while (q := int(f * vel * J.real / FPS)) < len(E) - 1:
                J.previos = E[max(0, q - 8):q]
                cuadro(p, J, reg, sabe, base + i + 1, E[q], hechos, None, vel, (q + 1) / (J.limite or 1))
                mandar()
                f += 1
            hechos.append(salio)
            cuadro(p, J, reg, sabe, base + i + 1, E[-1], hechos, salio, vel, len(E) / (J.limite or 1))
            mandar(int((0.35 if j == "pong" and salio else 0.8) * FPS))
    if reg.get("subidas"):
        S = reg["subidas"]
        cartel(p, reg, [("Y ahora el mundo", 58, SUAVE), ("se pone más difícil", 66, AZUL), ("", 40, SUAVE), ("Cada vez que domina un nivel,", 42, SUAVE), ("sube al siguiente.", 42, SUAVE),
                        ("Sube cuando devuelve 9 de cada 10.", 42, SUAVE), ("Se ve el intento con que sube cada uno", 42, SUAVE)])
        mandar(int(3.2 * FPS))
        for u in S:
            E, f, niv = u["cuadros"], 0, (u["nivel"] - 1, S[-1]["nivel"])
            antes = (u["logrados"] - u["salio"], u["fallados"] - 1 + u["salio"])
            while (q := int(f * 2 * J.real / FPS)) < len(E) - 1:
                J.previos = E[max(0, q - 8):q]
                cuadro(p, J, reg, True, 0, E[q], [], None, 2, 0, (*niv, *antes))
                mandar()
                f += 1
            cuadro(p, J, reg, True, 0, E[-1], [], u["salio"], 2, 0, (*niv, u["logrados"], u["fallados"]), f"¡AL NIVEL {u['nivel']}!")
            mandar(int(0.6 * FPS))
    cartel(p, reg, reg["cierre"])
    mandar(4 * FPS)
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg")
