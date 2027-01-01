"""Videos de Pong desde el registro de una vida (README 6.19): no repite la simulación.

Cada ventana grabada por `pong.jugar(..., grabar=..., grabar_niveles=...)` guarda, por paso, la pelota,
la paleta, los golpes, los errores, la energía, el nivel del mundo y el largo de la paleta. Este script
dibuja un cuadro por paso con cairo (antialiasado) y lo codifica con ffmpeg en H.264, 480 px de ancho
y 30 cuadros por segundo. La franja de arriba lleva la red, la versión del código, la configuración,
la vida (semilla, paso y nivel), el rendimiento de la ventana y la autoría.

    python experiments/pong_video.py ventanas REGISTRO.json CARPETA --prefijo P
    python experiments/pong_video.py escalones REGISTRO.json CARPETA --prefijo P
    python experiments/pong_video.py comparar SALIDA.mp4 R1.json R2.json R3.json
"""
from __future__ import annotations


import cairo
import numpy as np

TEXTO = (0.93, 0.93, 0.93)
AUTOR = "Hernán Barreto"
RED = "BioElastic"


def _miles(n) -> str:
    return f"{int(n):,}".replace(",", " ")


class Lienzo:
    def __init__(self, ancho: int, alto: int):
        self.sup = cairo.ImageSurface(cairo.FORMAT_RGB24, ancho, alto)
        self.cr = cairo.Context(self.sup)
        self.ancho, self.alto = ancho, alto

    def rect(self, x, y, w, h, col):
        self.cr.set_source_rgb(*col)
        self.cr.rectangle(x, y, w, h)
        self.cr.fill()

    def _fuente(self, tam, negrita):
        self.cr.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                                 cairo.FONT_WEIGHT_BOLD if negrita else cairo.FONT_WEIGHT_NORMAL)
        self.cr.set_font_size(tam)

    def ancho_texto(self, s, tam, negrita=False) -> float:
        self._fuente(tam, negrita)
        return self.cr.text_extents(s).x_advance

    def texto(self, x, y, s, tam=13, color=TEXTO, negrita=False):
        self._fuente(tam, negrita)
        self.cr.set_source_rgb(*color)
        self.cr.move_to(x, y)
        self.cr.show_text(s)

    def partir(self, s, tam, ancho, negrita=False) -> list[str]:
        """Parte el texto en líneas que entran en `ancho` px."""
        lineas, act = [], ""
        for p in s.split(" "):
            prueba = (act + " " + p).strip()
            if self.ancho_texto(prueba, tam, negrita) <= ancho or not act:
                act = prueba
            else:
                lineas.append(act)
                act = p
        if act:
            lineas.append(act)
        return lineas

    def bytes(self) -> bytes:
        self.sup.flush()
        a = np.ndarray((self.alto, self.sup.get_stride() // 4, 4), np.uint8, self.sup.get_data())
        return a[:, :self.ancho, [2, 1, 0]].tobytes()      # BGRx -> RGB
