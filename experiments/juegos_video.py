"""Videos de la batería de juegos desde el registro de una vida (README 6.20): no repite la simulación.

Generaliza `pong_video.py` (usa su lienzo, su codificación con ffmpeg y su franja): cada juego aporta el
dibujo de su arena y las métricas de la ventana. El registro de `exp_bateria.py correr ... --grabar`
guarda, por paso, lo que el mundo entrega en `cuadro()`. Cada cuadro se dibuja con cairo (antialiasado)
y se codifica con ffmpeg en H.264 (-preset veryfast), 480 px de ancho y 30 cuadros por segundo. La
franja de arriba, sin tapar el juego: la red, la versión del código y su hash corto, la configuración
en palabras, la semilla con su tipo, el paso de vida, la energía, las métricas del juego en la ventana y
la autoría.

    python experiments/juegos_video.py ventanas REGISTRO.json CARPETA --prefijo P
    python experiments/juegos_video.py comparar SALIDA.mp4 R1.json R2.json R3.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pong_video import (ANCHO_PX, AUTOR, AVISO, DATO, FONDO, FRANJA, LINEA, PALETA, PELOTA, RED, ROJO,  # noqa: E402
                        SUAVE, TEXTO, VERDE, Lienzo, _coma, _ffmpeg, _miles, semilla_txt, version_codigo)

CONFIG = {
    "default": "Red actual: salida log-odds, velocidad por modo 0,3, tasa 0,3, período crítico y compuerta por necesidad (g3)",
    "logodds_sin_modos": "Versión anterior: salida log-odds sin velocidad por modo, tasa 0,1, período crítico y compuerta g3",
    "h3c_sin_modos": "Versión anterior: salida H3c sin velocidad por modo, tasa 0,1, período crítico y compuerta g3",
    "rga": "Red actual con la compuerta de la acción: el actor-crítico aprende por sorpresa o por necesidad",
    "rgb": "Red actual con la temperatura por la tendencia de la utilidad: explora cuando la utilidad cae",
    "rgab": "Red actual con la compuerta de la acción y la temperatura por la tendencia",
    "cu": "Red actual con curiosidad: la novedad de lo percibido entra como premio cuando la energía baja (w 9)",
    "des_30": "Red actual con el valor de lo desconocido: un segundo crítico, sin premio, que nace en 1 (w 30)",
    "pr": "Red actual con grupos prospectivos: la salida anticipa además el futuro descontado (0,8 y 0,95)",
    "v040": "Red actual, 0.4.0: la vuelta del error aprende, explora solo cuando nada de lo que pasa enseña, tasa 0,1",
    "v030": "Versión anterior, 0.3.0: vuelta fija al azar, sin exploración, tasa 0,3",
    "azar": "Control: acciones al azar, sin red",
    "seguidor": "Control: paleta que sigue la columna de la pelota, sin red",
    "interceptor": "Control: paleta que va a la columna de llegada predicha, sin red",
    "bombeo": "Control: empuja en el sentido de la velocidad (control por energía), sin red",
    "pd": "Control: proporcional y derivativo sobre el ángulo del péndulo, sin red",
    "planificador": "Control programado: simula el juego con los ladrillos exactos y va a donde caerá la pelota, sin red",
    "planificador_vector": "Control programado con la misma información de un paso que la red, sin red",
    "dqn": "Control: DQN chico (refuerzo profundo con repetición de experiencia, retropropagación)",
    "acl": "Control: AC(λ) chico (actor-crítico en línea con trazas, retropropagación)",
}
CORTO = {"default": "Red actual", "v040": "Red 0.4.0", "v030": "Red 0.3.0", "cu": "Con curiosidad", "des_30": "Valor de lo desconocido", "pr": "Con predicción larga", "rga": "Compuerta de la acción", "rgb": "Temperatura por tendencia", "rgab": "Las dos piezas",
         "logodds_sin_modos": "Log-odds sin modos", "h3c_sin_modos": "Salida H3c",
         "azar": "Azar", "seguidor": "Seguidor", "interceptor": "Interceptor", "bombeo": "Bombeo", "pd": "Control PD", "planificador": "Planificador",
         "planificador_vector": "Planificador con la información de la red",
         "dqn": "DQN", "acl": "AC(λ)"}
JUEGO = {"breakout": "Breakout de MinAtar", "montana": "MountainCar de Gymnasium",
         "montana_moldeada": "MountainCar, diagnóstico: acercarse también paga",
         "carro": "CartPole de Gymnasium", "acrobot": "Acrobot de Gymnasium"}
ETAPAS = ["Inicio de la vida", "A un cuarto de la vida", "A la mitad de la vida", "Final de la vida"]
LADRILLO = [(0.95, 0.45, 0.35), (0.95, 0.7, 0.3), (0.9, 0.85, 0.35)]


def _base(cond: str) -> str:
    return cond.split(":")[0]


# ---------------------------------------------------------------------- Breakout
class Breakout:
    pasos_por_segundo = 10          # cada paso se muestra en 3 cuadros

    @staticmethod
    def rendimiento(cu: list) -> str:
        lad = sum(c[7] for c in cu)
        perd = sum(c[8] for c in cu)
        if cu and len(cu[0]) > 11:
            gol = sum(c[11] for c in cu)
            pel = "1 pelota perdida" if perd == 1 else f"{perd} pelotas perdidas"
            lg = f"{_coma(lad / gol)} por golpe" if gol else "sin golpes"
            return f"Ventana: {lad} ladrillos, {gol} golpes de paleta ({lg}), {pel}"
        if perd:
            pel = "1 pelota perdida" if perd == 1 else f"{perd} pelotas perdidas"
            return f"Ventana: {lad} ladrillos, {pel}, {_coma(lad / perd)} ladrillos por pelota"
        return f"Ventana: {lad} ladrillos sin perder la pelota"

    @staticmethod
    def corto(cu: list) -> tuple[str, str]:
        lad = sum(c[7] for c in cu)
        perd = sum(c[8] for c in cu)
        return f"{lad} ladrillos", (f"{_coma(lad / perd, 1)} por pelota" if perd else "sin pérdidas")

    @staticmethod
    def estado(c: list) -> str:
        return (f"Episodio {_miles(c[10])} terminado: la pelota llegó al piso" if c[8]
                else f"Episodio {_miles(c[10] + 1)}")

    @staticmethod
    def dibujar(lz: Lienzo, x0, y0, lado, c, cfg, dest):
        cr = lz.cr
        cel = lado / 10.0
        lz.rect(x0, y0, lado, lado, FONDO)
        cr.set_line_width(1.5)
        cr.set_source_rgb(*LINEA)
        cr.rectangle(x0 + 1, y0 + 1, lado - 2, lado - 2)
        cr.stroke()
        bits = int(c[6])
        for f in range(3):
            for k in range(10):
                if bits >> (10 * f + k) & 1:
                    lz.rect(x0 + k * cel + 1.5, y0 + (f + 1) * cel + 1.5, cel - 3, cel - 3, LADRILLO[f])
        col = VERDE if dest["golpe"] > 0 else PALETA
        lz.rect(x0 + c[5] * cel + 1, y0 + 9 * cel + cel * 0.35, cel - 2, cel * 0.5, col)
        if dest["error"] > 0:
            a = dest["error"] / 12
            cr.set_source_rgba(*ROJO, 0.22 * a)
            cr.rectangle(x0, y0, lado, lado)
            cr.fill()
            lz.rect(x0, y0 + lado - 3, lado, 3, ROJO)
        # rastro y pelota
        cr.set_source_rgba(*PELOTA, 0.25)
        cr.arc(x0 + (c[3] + 0.5) * cel, y0 + (c[4] + 0.5) * cel, cel * 0.28, 0, 2 * np.pi)
        cr.fill()
        cr.set_source_rgb(*PELOTA)
        cr.arc(x0 + (c[1] + 0.5) * cel, y0 + (c[2] + 0.5) * cel, cel * 0.32, 0, 2 * np.pi)
        cr.fill()

    @staticmethod
    def destellos(c, dest):
        if c[7]:
            dest["golpe"] = 6
        if c[8]:
            dest["error"] = 12


# ---------------------------------------------------------------------- MountainCar
POS_MIN, POS_MAX = -1.2, 0.6


def _altura(x):
    return np.sin(3 * np.asarray(x)) * 0.45 + 0.55


class Montana:
    pasos_por_segundo = 30

    @staticmethod
    def rendimiento(cu: list) -> str:
        fin = [c for c in cu if c[4] or c[5]]
        cima = sum(c[4] for c in cu)
        if not fin:
            return "Ventana: ningún episodio terminado"
        ep = "1 episodio terminado" if len(fin) == 1 else f"{len(fin)} episodios terminados"
        return f"Ventana: {ep}, {cima} con llegada a la cima"

    @staticmethod
    def corto(cu: list) -> tuple[str, str]:
        fin = [c for c in cu if c[4] or c[5]]
        cima = sum(c[4] for c in cu)
        return f"{cima} de {len(fin)} a la cima", ""

    @staticmethod
    def estado(c: list) -> str:
        if c[4]:
            return f"Episodio {_miles(c[7])}: llegó a la cima"
        if c[5]:
            return f"Episodio {_miles(c[7])}: se cortó a los 200 pasos sin llegar"
        return f"Episodio {_miles(c[7] + 1)}, paso {c[8]} de 200"

    @staticmethod
    def dibujar(lz: Lienzo, x0, y0, lado, c, cfg, dest):
        cr = lz.cr
        lz.rect(x0, y0, lado, lado, FONDO)
        cr.set_line_width(1.5)
        cr.set_source_rgb(*LINEA)
        cr.rectangle(x0 + 1, y0 + 1, lado - 2, lado - 2)
        cr.stroke()
        m = 0.06 * lado
        W = lado - 2 * m
        H = 0.62 * lado

        def px(x):
            return x0 + m + (x - POS_MIN) / (POS_MAX - POS_MIN) * W

        def py(h):
            return y0 + m + 0.08 * lado + (1.0 - h) * H

        xs = np.linspace(POS_MIN, POS_MAX, 160)
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(2.5)
        cr.move_to(px(xs[0]), py(_altura(xs[0])))
        for x in xs[1:]:
            cr.line_to(px(x), py(_altura(x)))
        cr.stroke()
        # bandera en la meta
        gx, gy = px(0.5), py(_altura(0.5))
        cr.set_source_rgb(*SUAVE)
        cr.set_line_width(2)
        cr.move_to(gx, gy)
        cr.line_to(gx, gy - 0.07 * lado)
        cr.stroke()
        cr.set_source_rgb(*(VERDE if dest["golpe"] > 0 else (0.95, 0.8, 0.3)))
        cr.move_to(gx, gy - 0.07 * lado)
        cr.line_to(gx + 0.035 * lado, gy - 0.055 * lado)
        cr.line_to(gx, gy - 0.04 * lado)
        cr.close_path()
        cr.fill()
        # auto, inclinado con la pendiente
        x = float(c[1])
        ang = math.atan(-1.35 * math.cos(3 * x) * H / W * (POS_MAX - POS_MIN))
        cx, cy = px(x), py(_altura(x))
        cr.save()
        cr.translate(cx, cy)
        cr.rotate(ang)
        w, h = 0.055 * lado, 0.028 * lado
        cr.set_source_rgb(*PALETA)
        cr.rectangle(-w / 2, -h - 0.012 * lado, w, h)
        cr.fill()
        cr.set_source_rgb(*PELOTA)
        for dx in (-w / 3, w / 3):
            cr.arc(dx, -0.008 * lado, 0.008 * lado, 0, 2 * np.pi)
            cr.fill()
        # flecha del empuje
        a = int(c[3])
        if a != 1:
            s = -1 if a == 0 else 1
            cr.set_source_rgb(*AVISO)
            cr.set_line_width(2.5)
            cr.move_to(s * w * 0.6, -h / 2 - 0.012 * lado)
            cr.line_to(s * w * 1.15, -h / 2 - 0.012 * lado)
            cr.stroke()
            cr.move_to(s * w * 1.3, -h / 2 - 0.012 * lado)
            cr.line_to(s * w * 1.1, -h / 2 - 0.022 * lado)
            cr.line_to(s * w * 1.1, -h / 2 - 0.002 * lado)
            cr.close_path()
            cr.fill()
        cr.restore()
        if dest["error"] > 0:
            a_ = dest["error"] / 12
            cr.set_source_rgba(*ROJO, 0.18 * a_)
            cr.rectangle(x0, y0, lado, lado)
            cr.fill()
        # plano de fase: la trayectoria del episodio
        tr = dest.get("trayectoria", [])
        fx0, fy0, fw, fh = x0 + m, y0 + 0.74 * lado, W, 0.22 * lado
        cr.set_source_rgb(*LINEA)
        cr.set_line_width(1)
        cr.rectangle(fx0, fy0, fw, fh)
        cr.stroke()
        cr.move_to(fx0, fy0 + fh / 2)
        cr.line_to(fx0 + fw, fy0 + fh / 2)
        cr.stroke()
        if lado > 300:
            lz.texto(fx0 + 4, fy0 + 12, "plano de fase: posición y velocidad", 10, SUAVE)
        if len(tr) > 1:
            cr.set_source_rgb(*DATO)
            cr.set_line_width(1.5)
            for i, (xx, vv) in enumerate(tr):
                X = fx0 + (xx - POS_MIN) / (POS_MAX - POS_MIN) * fw
                Y = fy0 + fh / 2 - vv / 0.07 * fh / 2
                (cr.move_to if i == 0 else cr.line_to)(X, Y)
            cr.stroke()

    @staticmethod
    def destellos(c, dest):
        tr = dest.setdefault("trayectoria", [])
        tr.append((float(c[1]), float(c[2])))
        if c[4]:
            dest["golpe"] = 15
        if c[5]:
            dest["error"] = 12
        if c[4] or c[5]:
            dest["reinicio"] = True


# ---------------------------------------------------------------------- CartPole
class Carro:
    pasos_por_segundo = 30

    @staticmethod
    def rendimiento(cu: list) -> str:
        fin = [c for c in cu if c[6] or c[7]]
        if not fin:
            return "Ventana: ningún episodio terminado (el péndulo sigue en pie)"
        caidas = sum(c[6] for c in cu)
        ep = "1 episodio terminado" if len(fin) == 1 else f"{len(fin)} episodios terminados"
        return f"Ventana: {ep}, {caidas} con caída"

    @staticmethod
    def corto(cu: list) -> tuple[str, str]:
        caidas = sum(c[6] for c in cu)
        return ("1 caída" if caidas == 1 else f"{caidas} caídas"), ""

    @staticmethod
    def estado(c: list) -> str:
        if c[6]:
            return f"Episodio {_miles(c[9])}: el péndulo cayó"
        if c[7]:
            return f"Episodio {_miles(c[9])}: llegó a los 500 pasos en pie"
        return f"Episodio {_miles(c[9] + 1)}, paso {c[10]} de 500"

    @staticmethod
    def dibujar(lz: Lienzo, x0, y0, lado, c, cfg, dest):
        cr = lz.cr
        lz.rect(x0, y0, lado, lado, FONDO)
        cr.set_line_width(1.5)
        cr.set_source_rgb(*LINEA)
        cr.rectangle(x0 + 1, y0 + 1, lado - 2, lado - 2)
        cr.stroke()
        esc = (lado - 0.1 * lado) / 4.8
        piso = y0 + 0.7 * lado
        cr.set_line_width(2)
        cr.move_to(x0 + 0.05 * lado, piso)
        cr.line_to(x0 + 0.95 * lado, piso)
        cr.stroke()
        cx = x0 + lado / 2 + float(c[1]) * esc
        w, h = 0.5 * esc, 0.3 * esc
        lz.rect(cx - w / 2, piso - h, w, h, ROJO if dest["error"] > 0 else PALETA)
        th = float(c[3])
        L = 1.0 * esc * 1.2
        cr.set_source_rgb(*(0.95, 0.8, 0.3))
        cr.set_line_width(max(3, 0.03 * lado))
        cr.move_to(cx, piso - h)
        cr.line_to(cx + L * math.sin(th), piso - h - L * math.cos(th))
        cr.stroke()
        a = int(c[5])
        s = -1 if a == 0 else 1
        cr.set_source_rgb(*AVISO)
        cr.set_line_width(2.5)
        yy = piso + 0.06 * lado
        cr.move_to(cx, yy)
        cr.line_to(cx + s * 0.08 * lado, yy)
        cr.stroke()
        if dest["error"] > 0:
            a_ = dest["error"] / 12
            cr.set_source_rgba(*ROJO, 0.18 * a_)
            cr.rectangle(x0, y0, lado, lado)
            cr.fill()

    @staticmethod
    def destellos(c, dest):
        if c[6]:
            dest["error"] = 12


# ---------------------------------------------------------------------- Acrobot
class Acrobot:
    pasos_por_segundo = 30

    @staticmethod
    def rendimiento(cu: list) -> str:
        fin = [c for c in cu if c[6] or c[7]]
        if not fin:
            return "Ventana: ningún episodio terminado"
        ep = "1 episodio terminado" if len(fin) == 1 else f"{len(fin)} episodios terminados"
        return f"Ventana: {ep}, {sum(c[6] for c in cu)} con la punta sobre la línea"

    @staticmethod
    def corto(cu: list) -> tuple[str, str]:
        n = sum(c[6] for c in cu)
        return ("llega 1 vez" if n == 1 else f"llega {n} veces"), ""

    @staticmethod
    def estado(c: list) -> str:
        if c[6]:
            return f"Episodio {_miles(c[9])}: la punta pasó la línea"
        if c[7]:
            return f"Episodio {_miles(c[9])}: se cortó a los 500 pasos sin llegar"
        return f"Episodio {_miles(c[9] + 1)}, paso {c[10]} de 500"

    @staticmethod
    def dibujar(lz: Lienzo, x0, y0, lado, c, cfg, dest):
        cr = lz.cr
        lz.rect(x0, y0, lado, lado, FONDO)
        cr.set_line_width(1.5)
        cr.set_source_rgb(*LINEA)
        cr.rectangle(x0 + 1, y0 + 1, lado - 2, lado - 2)
        cr.stroke()
        L, cx, cy = 0.21 * lado, x0 + lado / 2, y0 + 0.5 * lado
        # la línea que la punta tiene que pasar: un brazo por encima del eje
        cr.set_source_rgb(*(VERDE if dest["golpe"] > 0 else SUAVE))
        cr.set_line_width(2)
        cr.move_to(x0 + 0.05 * lado, cy - L)
        cr.line_to(x0 + 0.95 * lado, cy - L)
        cr.stroke()
        a, b = float(c[1]), float(c[1]) + float(c[2])
        x1, y1 = cx + L * math.sin(a), cy + L * math.cos(a)
        x2, y2 = x1 + L * math.sin(b), y1 + L * math.cos(b)
        for (xa, ya, xb, yb), col in (((cx, cy, x1, y1), PALETA), ((x1, y1, x2, y2), (0.95, 0.8, 0.3))):
            cr.set_source_rgb(*col)
            cr.set_line_width(max(3, 0.03 * lado))
            cr.move_to(xa, ya)
            cr.line_to(xb, yb)
            cr.stroke()
        for x, y in ((cx, cy), (x1, y1), (x2, y2)):
            cr.set_source_rgb(*PELOTA)
            cr.arc(x, y, 0.016 * lado, 0, 2 * np.pi)
            cr.fill()
        s = int(c[5]) - 1                 # el torque de la articulación del medio
        if s:
            cr.set_source_rgb(*AVISO)
            cr.set_line_width(2.5)
            cr.arc(x1, y1, 0.045 * lado, 0.25 * np.pi, 1.25 * np.pi) if s < 0 else cr.arc(x1, y1, 0.045 * lado, 1.25 * np.pi, 2.25 * np.pi)
            cr.stroke()
        if dest["error"] > 0:
            cr.set_source_rgba(*ROJO, 0.18 * dest["error"] / 12)
            cr.rectangle(x0, y0, lado, lado)
            cr.fill()

    @staticmethod
    def destellos(c, dest):
        if c[6]:
            dest["golpe"] = 15
        if c[7]:
            dest["error"] = 12


ARENAS = {"breakout": Breakout, "montana": Montana, "montana_moldeada": Montana, "carro": Carro, "acrobot": Acrobot}


def _energia(juego: str, c: list) -> float:
    return c[{"breakout": 9, "montana": 6, "montana_moldeada": 6, "carro": 8, "acrobot": 8}[juego]]


def _cuadros_por_paso(juego: str) -> int:
    return max(1, round(30 / ARENAS[juego].pasos_por_segundo))


def _fijas(lz: Lienzo, reg: dict, sub: str, tam: int) -> list[tuple]:
    ver = reg.get("codigo") or version_codigo()
    cond = _base(reg["version"])
    L = [(x, tam + 2, TEXTO, True) for x in lz.partir(f"{RED} · {ver}", tam + 2, ANCHO_PX - 20, True)]
    L.append((JUEGO[reg["juego"]], tam, TEXTO, False))
    for x in lz.partir(CONFIG.get(cond, cond), tam, ANCHO_PX - 20):
        L.append((x, tam, SUAVE, False))
    if sub:
        L.append((sub, tam, AVISO, False))
    return L


def video_clips(reg: dict, clips: list[tuple[list, str]], salida: str, tam: int = 13):
    """Cada clip es (cuadros, subtítulo)."""
    juego = reg["juego"]
    A = ARENAS[juego]
    rep = _cuadros_por_paso(juego)
    lz = Lienzo(ANCHO_PX, 10)
    paso_lin = tam + 5
    n_fijas = max(len(_fijas(lz, reg, sub, tam)) + len(lz.partir(A.rendimiento(cu), tam, ANCHO_PX - 20))
                  for cu, sub in clips)
    banda = 8 + (n_fijas + 3) * paso_lin + 6
    alto = ANCHO_PX + banda
    alto += alto % 2
    lz = Lienzo(ANCHO_PX, alto)
    p = _ffmpeg(salida, ANCHO_PX, alto)
    for cu, sub in clips:
        fijas = _fijas(lz, reg, sub, tam)
        rend = lz.partir(A.rendimiento(cu), tam, ANCHO_PX - 20)
        dest = {"golpe": 0, "error": 0}
        for c in cu:
            if dest.pop("reinicio", False):
                dest["trayectoria"] = []
            A.destellos(c, dest)
            for _ in range(rep):
                lz.rect(0, 0, ANCHO_PX, alto, FRANJA)
                y = 8 + paso_lin - 2
                for txt, t, col, neg in fijas:
                    lz.texto(10, y, txt, t, col, neg)
                    y += paso_lin
                lz.texto(10, y, f"{semilla_txt(reg)} · paso de vida {_miles(c[0])} · "
                                f"energía {_coma(_energia(juego, c))}", tam)
                y += paso_lin
                lz.texto(10, y, A.estado(c), tam)
                y += paso_lin
                for x in rend:
                    lz.texto(10, y, x, tam, DATO)
                    y += paso_lin
                lz.texto(10, y, AUTOR, tam, SUAVE)
                A.dibujar(lz, 0, banda, ANCHO_PX, c, reg["cfg"], dest)
                p.stdin.write(lz.bytes())
                dest = {k: (max(0, v - 1) if isinstance(v, int) else v) for k, v in dest.items()}
    p.stdin.close()
    p.wait()


def videos_ventanas(reg: dict, carpeta: pathlib.Path, prefijo: str, resumen: int | None = None) -> list:
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = []
    for i, g in enumerate(reg["grabacion"]):
        f = carpeta / f"{prefijo}_v{i}.mp4"
        video_clips(reg, [(g["cuadros"], ETAPAS[i] if i < len(ETAPAS) else "")], str(f))
        rutas.append(f)
    n = resumen or {"breakout": 100}.get(reg["juego"], 250)
    f = carpeta / f"{prefijo}_evolucion.mp4"
    video_clips(reg, [(g["cuadros"][:n], ETAPAS[i] if i < len(ETAPAS) else "")
                      for i, g in enumerate(reg["grabacion"])], str(f))
    rutas.append(f)
    return rutas


def video_comparar(regs: list[dict], salida: str, pasos_por_ventana: int | None = None, tam: int = 12,
                   ventanas: list[int] | None = None):
    """Paneles lado a lado de la misma semilla y los mismos pasos de vida."""
    juego = regs[0]["juego"]
    A = ARENAS[juego]
    rep = _cuadros_por_paso(juego)
    n = len(regs)
    lado = ANCHO_PX // n
    paso_lin = tam + 5
    lz = Lienzo(ANCHO_PX, 10)
    ver = regs[0].get("codigo") or version_codigo()
    titulo = lz.partir(f"{RED} · {ver} · comparación", tam + 1, ANCHO_PX - 16, True)
    leyenda = []
    for i, r in enumerate(regs):
        pos = ["Izquierda", "Centro", "Derecha"][i] if n == 3 else f"Panel {i + 1}"
        leyenda += lz.partir(f"{pos}: {CONFIG.get(_base(r['version']), r['version'])}", tam - 1, ANCHO_PX - 16)
    banda_sup = 8 + (4 + len(titulo) + len(leyenda)) * paso_lin
    banda_inf = 3 * paso_lin + 8
    alto = banda_sup + lado + banda_inf
    alto += alto % 2
    lz = Lienzo(ANCHO_PX, alto)
    p = _ffmpeg(salida, ANCHO_PX, alto)
    idx = ventanas if ventanas is not None else range(len(regs[0]["grabacion"]))
    for i in idx:
        grs = [r["grabacion"][i]["cuadros"] for r in regs]
        m = min(pasos_por_ventana or 10 ** 9, *[len(g) for g in grs])
        rends = [A.corto(g[:m]) for g in grs]
        dests = [{"golpe": 0, "error": 0} for _ in regs]
        for k in range(m):
            for j, g in enumerate(grs):
                if dests[j].pop("reinicio", False):
                    dests[j]["trayectoria"] = []
                A.destellos(g[k], dests[j])
            for _ in range(rep):
                lz.rect(0, 0, ANCHO_PX, alto, FRANJA)
                c0 = grs[0][k]
                y = 8 + paso_lin - 2
                for x in titulo:
                    lz.texto(8, y, x, tam + 1, TEXTO, True)
                    y += paso_lin
                lz.texto(8, y, JUEGO[juego], tam, TEXTO)
                y += paso_lin
                for x in leyenda:
                    lz.texto(8, y, x, tam - 1, SUAVE)
                    y += paso_lin
                et = regs[0].get("etapas") or ETAPAS      # el registro puede nombrar sus ventanas
                etapa = et[i] if i < len(et) else ""
                lz.texto(8, y, f"{semilla_txt(regs[0])} · {etapa} · paso de vida {_miles(c0[0])}", tam)
                y += paso_lin
                lz.texto(8, y, "Métricas de la ventana debajo de cada panel", tam - 1, SUAVE)
                y += paso_lin
                lz.texto(8, y, AUTOR, tam - 1, SUAVE)
                for j, (r, g) in enumerate(zip(regs, grs)):
                    c = g[k]
                    x0 = j * lado
                    A.dibujar(lz, x0 + 2, banda_sup, lado - 4, c, r["cfg"], dests[j])
                    yb = banda_sup + lado + paso_lin
                    lz.texto(x0 + 5, yb, CORTO.get(_base(r["version"]), r["version"]), tam, TEXTO, True)
                    lz.texto(x0 + 5, yb + paso_lin, " · ".join(t for t in rends[j] if t), tam - 2, DATO)
                    E = _energia(juego, c)
                    lz.texto(x0 + 5, yb + 2 * paso_lin, f"energía {_coma(E, 1)}", tam - 2, SUAVE)
                p.stdin.write(lz.bytes())
                for j in range(n):
                    dests[j] = {kk: (max(0, v - 1) if isinstance(v, int) else v) for kk, v in dests[j].items()}
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ventanas")
    a.add_argument("registro")
    a.add_argument("carpeta")
    a.add_argument("--prefijo", required=True)
    a.add_argument("--codigo", default=None, help="versión del código que grabó la vida")
    c = sub.add_parser("comparar")
    c.add_argument("salida")
    c.add_argument("registros", nargs="+")
    c.add_argument("--pasos", type=int, default=None)
    c.add_argument("--codigo", default=None)
    args = ap.parse_args()
    if args.cmd == "ventanas":
        reg = json.loads(pathlib.Path(args.registro).read_text())
        if args.codigo:
            reg["codigo"] = args.codigo
        for r in videos_ventanas(reg, pathlib.Path(args.carpeta), args.prefijo):
            print(r)
    else:
        regs = [json.loads(pathlib.Path(x).read_text()) for x in args.registros]
        if args.codigo:
            for r in regs:
                r["codigo"] = args.codigo
        video_comparar(regs, args.salida, args.pasos)


if __name__ == "__main__":
    main()
