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

import argparse
import json
import pathlib
import subprocess

import cairo
import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
ANCHO_PX = 480
FPS = 30
FONDO = (0.07, 0.08, 0.10)
FRANJA = (0.11, 0.12, 0.15)
LINEA = (0.35, 0.37, 0.42)
PELOTA = (0.95, 0.95, 0.92)
PALETA = (0.55, 0.75, 1.0)
VERDE = (0.35, 0.9, 0.45)
ROJO = (1.0, 0.35, 0.3)
TEXTO = (0.93, 0.93, 0.93)
SUAVE = (0.72, 0.76, 0.84)
DATO = (0.75, 0.85, 1.0)
AVISO = (1.0, 0.85, 0.5)
AUTOR = "Hernán Barreto"
RED = "BioElastic"

CONFIG = {
    "default": "Red actual: salida log-odds, velocidad por modo 0,3, tasa 0,3, período crítico y compuerta por necesidad (g3)",
    "logodds_sin_modos": "Versión anterior: salida log-odds sin velocidad por modo, tasa 0,1, período crítico y compuerta g3",
    "h3c_sin_modos": "Versión anterior: salida H3c sin velocidad por modo, tasa 0,1, período crítico y compuerta g3",
    "reservorio": "Control: la red actual con las capas ocultas fijas al azar (reservorio)",
    "actor_directo": "Control: la red actual con el actor-crítico leyendo solo la entrada, sin las ocultas",
    "rga": "Red actual con la compuerta de la acción: el actor-crítico aprende por sorpresa o por necesidad",
    "rgb": "Red actual con la temperatura por la tendencia de la utilidad: explora cuando la utilidad cae",
    "rgab": "Red actual con la compuerta de la acción y la temperatura por la tendencia",
    "cu": "Red actual con curiosidad: la novedad de lo percibido entra como premio cuando la energía baja (w 9)",
    "pr": "Red actual con grupos prospectivos: la salida anticipa además el futuro descontado (0,8 y 0,95)",
    "v040": "Red actual, 0.4.0: la vuelta del error aprende, explora solo cuando nada de lo que pasa enseña, tasa 0,1",
    "v030": "Versión anterior, 0.3.0: vuelta fija al azar, sin exploración, tasa 0,3",
    "azar": "Control: paleta al azar, sin red",
    "seguidor": "Control: paleta que sigue la altura de la pelota, sin red",
    "interceptor": "Control: paleta que va al punto de llegada predicho, sin red",
    "dqn": "Control: DQN chico (refuerzo profundo, retropropagación)",
    "a2c": "Control: A2C chico (refuerzo profundo, retropropagación)",
    "ppo": "Control: PPO chico (refuerzo profundo, retropropagación)",
}
CORTO = {"default": "Red actual", "v040": "Red 0.4.0", "v030": "Red 0.3.0", "cu": "Con curiosidad", "pr": "Con predicción larga", "rga": "Compuerta de la acción", "rgb": "Temperatura por tendencia", "rgab": "Las dos piezas",
         "logodds_sin_modos": "Log-odds sin modos", "h3c_sin_modos": "Salida H3c",
         "reservorio": "Reservorio", "actor_directo": "Actor directo", "azar": "Paleta al azar", "seguidor": "Seguidor", "interceptor": "Interceptor",
         "dqn": "DQN", "a2c": "A2C", "ppo": "PPO"}


def version_codigo() -> str:
    h = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                       text=True).stdout.strip()
    return f"v0.3-dev · {h}"


def _miles(n) -> str:
    return f"{int(n):,}".replace(",", " ")


def _coma(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def rendimiento(cuadros: list) -> str:
    g = sum(c[5] for c in cuadros)
    e = sum(c[6] for c in cuadros)
    if g + e == 0:
        return "Ventana: sin llegadas a la paleta"
    largo = f"{_coma(g / e)} golpes por peloteo" if e else f"sin errores ({g} golpe{'s' if g != 1 else ''})"
    return f"Ventana: largo medio {largo} · tasa de golpe {_coma(g / (g + e))}"


def nivel_txt(c: list, cfg: dict) -> str:
    n = c[8] if len(c) > 8 else 0
    pal = c[9] if len(c) > 9 else cfg["paleta"]
    v = cfg["v_pelota"] * (1 + cfg.get("dv_nivel", 0.0) * n)
    return f"Nivel {n} del mundo: pelota {_coma(v)} por paso, paleta {_coma(pal, 1)} de {_coma(cfg['alto'], 0)}"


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


def dibujar_arena(lz: Lienzo, x0, y0, lado, c, cfg, destello):
    """Arena de cfg['ancho'] x cfg['alto'] en un cuadrado de `lado` px con esquina (x0, y0). La y del
    juego crece hacia arriba."""
    cr = lz.cr
    s = lado / cfg["ancho"]
    sy = lado / cfg["alto"]
    lz.rect(x0, y0, lado, lado, FONDO)
    cr.set_line_width(2)
    cr.set_source_rgb(*LINEA)
    cr.rectangle(x0 + 1, y0 + 1, lado - 2, lado - 2)
    cr.stroke()
    bola, bx, by, py = c[1], c[2], c[3], c[4]
    h = (c[9] if len(c) > 9 else cfg["paleta"]) / 2
    col = VERDE if destello["golpe"] > 0 else PALETA
    ancho_pal = max(3.0, 0.025 * lado)
    lz.rect(x0 + lado - ancho_pal - 2, y0 + (cfg["alto"] - py - h) * sy, ancho_pal, 2 * h * sy, col)
    if destello["error"] > 0:
        a = destello["error"] / 12
        cr.set_source_rgba(*ROJO, 0.22 * a)
        cr.rectangle(x0, y0, lado, lado)
        cr.fill()
        lz.rect(x0 + lado - 3, y0, 3, lado, ROJO)
    if bola:
        cr.set_source_rgb(*PELOTA)
        cr.arc(x0 + bx * s, y0 + (cfg["alto"] - by) * sy, max(2.5, cfg["radio"] * s), 0, 2 * np.pi)
        cr.fill()


def _ffmpeg(salida: str, ancho: int, alto: int):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ancho}x{alto}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", salida], stdin=subprocess.PIPE)


def semilla_txt(reg: dict) -> str:
    s = reg["semilla"]
    tipo = reg.get("tipo_semilla") or ("calibración" if s >= 100 else "medición")
    return f"Semilla {s} ({tipo})"


def _franja_fijas(lz: Lienzo, reg: dict, sub: str, tam: int) -> list[tuple]:
    """Líneas fijas del clip: (texto, tamaño, color, negrita)."""
    ver = reg.get("codigo") or version_codigo()
    cond = reg["version"]
    L = [(f"{RED} · {ver}", tam + 2, TEXTO, True)]
    for x in lz.partir(CONFIG.get(cond, cond), tam, ANCHO_PX - 20):
        L.append((x, tam, SUAVE, False))
    if sub:
        for x in lz.partir(sub, tam, ANCHO_PX - 20):
            L.append((x, tam, AVISO, False))
    return L


def video_clips(reg: dict, clips: list[tuple[list, str]], salida: str, tam: int = 13, racha: bool = False):
    """Cada clip es (cuadros, subtítulo). Franja de arriba: red y versión, configuración, subtítulo,
    vida (semilla, paso y energía), nivel del mundo, rendimiento de la ventana y autoría."""
    cfg = reg["cfg"]
    lz = Lienzo(ANCHO_PX, 10)
    paso_lin = tam + 5
    n_fijas = max(len(_franja_fijas(lz, reg, sub, tam)) for _, sub in clips)
    banda = 8 + (n_fijas + 4) * paso_lin + 6
    alto = ANCHO_PX + banda
    alto += alto % 2
    lz = Lienzo(ANCHO_PX, alto)
    p = _ffmpeg(salida, ANCHO_PX, alto)
    for cu, sub in clips:
        fijas = _franja_fijas(lz, reg, sub, tam)
        rend = rendimiento(cu)
        dest = {"golpe": 0, "error": 0}
        for c in cu:
            if c[5]:
                dest["golpe"] = 6
            if c[6]:
                dest["error"] = 12
            lz.rect(0, 0, ANCHO_PX, alto, FRANJA)
            y = 8 + paso_lin - 2
            for txt, t, col, neg in fijas:
                lz.texto(10, y, txt, t, col, neg)
                y += paso_lin
            lz.texto(10, y, f"{semilla_txt(reg)} · paso de vida {_miles(c[0])} · energía {_coma(c[7])}", tam)
            y += paso_lin
            lz.texto(10, y, nivel_txt(c, cfg), tam)
            y += paso_lin
            if racha and len(c) > 10:
                lz.texto(10, y, f"Golpes seguidos sin errar: {_miles(c[10])}", tam, DATO)
            else:
                lz.texto(10, y, rend, tam, DATO)
            y += paso_lin
            lz.texto(10, y, AUTOR, tam, SUAVE)
            dibujar_arena(lz, 0, banda, ANCHO_PX, c, cfg, dest)
            p.stdin.write(lz.bytes())
            dest = {k: max(0, v - 1) for k, v in dest.items()}
    p.stdin.close()
    p.wait()


ETAPAS = ["Inicio de la vida", "A un cuarto de la vida", "A la mitad de la vida", "Final de la vida"]


def videos_ventanas(reg: dict, carpeta: pathlib.Path, prefijo: str, resumen_cuadros: int = 300) -> list:
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = []
    for i, g in enumerate(reg["grabacion"]):
        f = carpeta / f"{prefijo}_v{i}.mp4"
        video_clips(reg, [(g["cuadros"], ETAPAS[i] if i < len(ETAPAS) else "")], str(f))
        rutas.append(f)
    f = carpeta / f"{prefijo}_evolucion.mp4"
    video_clips(reg, [(g["cuadros"][:resumen_cuadros], ETAPAS[i] if i < len(ETAPAS) else "")
                      for i, g in enumerate(reg["grabacion"])], str(f))
    rutas.append(f)
    return rutas


def videos_escalones(reg: dict, carpeta: pathlib.Path, prefijo: str, resumen_cuadros: int = 120) -> list:
    """Por cada escalón: un video adaptado al nivel que deja y otro justo después del escalón; y un
    resumen con `resumen_cuadros` cuadros adaptados de cada nivel."""
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas, resumen = [], []
    for e in reg["escalones"]:
        n = e["nivel_a"]
        b = e.get("bloque")
        sube = f" (subió con {b[0]} de {b[1]} golpes)" if b else ""
        if e["antes"]:
            f = carpeta / f"{prefijo}_nivel{n - 1:02d}_adaptado.mp4"
            video_clips(reg, [(e["antes"], f"Adaptada al nivel {n - 1}{sube}")], str(f))
            rutas.append(f)
            resumen.append((e["antes"][-resumen_cuadros:], f"Adaptada al nivel {n - 1}{sube}"))
        if e["despues"]:
            f = carpeta / f"{prefijo}_nivel{n:02d}_despues_del_escalon.mp4"
            video_clips(reg, [(e["despues"], f"Justo después de subir al nivel {n}")], str(f))
            rutas.append(f)
    if resumen:
        f = carpeta / f"{prefijo}_evolucion_resumen.mp4"
        video_clips(reg, resumen, str(f))
        rutas.append(f)
    return rutas


def videos_maestria(reg: dict, carpeta: pathlib.Path, prefijo: str) -> list:
    """Prueba de maestría: la racha que cumple el ideal, con el contador de golpes seguidos, y la llegada
    al nivel máximo alcanzado y el final de la vida."""
    carpeta.mkdir(parents=True, exist_ok=True)
    v = reg["video"]
    c = reg["cfg"]
    ent = ("entrada de DishBrain, 8 sitios" if c.get("sitios", 8) == 8 and not c.get("sitios_paleta")
           else f"entrada diagnóstica: {c['sitios']} sitios y paleta en {c['sitios_paleta']}")
    rutas = []
    if v.get("racha"):
        f = carpeta / f"{prefijo}_racha_ideal.mp4"
        video_clips(reg, [(v["racha"], f"Maestría, {ent}: racha ideal en el nivel 0")], str(f), racha=True)
        rutas.append(f)
    n = v.get("nivel_max_llegada")
    if n and n["cuadros"]:
        niv = n["cuadros"][0][8]
        f = carpeta / f"{prefijo}_nivel{niv:02d}_maximo.mp4"
        video_clips(reg, [(n["cuadros"], f"Maestría, {ent}: recién llegada al nivel {niv}, el máximo")], str(f),
                    racha=True)
        rutas.append(f)
    if v.get("final"):
        f = carpeta / f"{prefijo}_final_de_la_vida.mp4"
        video_clips(reg, [(v["final"], f"Maestría, {ent}: final de la vida")], str(f), racha=True)
        rutas.append(f)
    return rutas


def video_comparar(regs: list[dict], salida: str, cuadros_por_ventana: int = 150, tam: int = 12):
    """Paneles lado a lado de la misma semilla y los mismos pasos de vida."""
    n = len(regs)
    lado = ANCHO_PX // n
    paso_lin = tam + 5
    lz = Lienzo(ANCHO_PX, 10)
    leyenda = []
    for i, r in enumerate(regs):
        pos = ["Izquierda", "Centro", "Derecha"][i] if n == 3 else f"Panel {i + 1}"
        leyenda += lz.partir(f"{pos}: {CONFIG.get(r['version'], r['version'])}", tam - 1, ANCHO_PX - 16)
    banda_sup = 8 + (4 + len(leyenda)) * paso_lin
    banda_inf = 3 * paso_lin + 8
    alto = banda_sup + lado + banda_inf
    alto += alto % 2
    lz = Lienzo(ANCHO_PX, alto)
    p = _ffmpeg(salida, ANCHO_PX, alto)
    ver = regs[0].get("codigo") or version_codigo()
    for i in range(len(regs[0]["grabacion"])):
        grs = [r["grabacion"][i]["cuadros"] for r in regs]
        m = min(cuadros_por_ventana, *[len(g) for g in grs])
        rends = []
        for g in grs:
            a = sum(c[5] for c in g)
            e = sum(c[6] for c in g)
            rends.append((f"largo {_coma(a / e)}" if e else f"sin errores ({a})",
                          f"tasa {_coma(a / (a + e))}" if a + e else "sin llegadas"))
        dests = [{"golpe": 0, "error": 0} for _ in regs]
        for k in range(m):
            lz.rect(0, 0, ANCHO_PX, alto, FRANJA)
            c0 = grs[0][k]
            y = 8 + paso_lin - 2
            lz.texto(8, y, f"{RED} · {ver} · comparación de versiones", tam + 1, TEXTO, True)
            y += paso_lin
            for x in leyenda:
                lz.texto(8, y, x, tam - 1, SUAVE)
                y += paso_lin
            etapa = ETAPAS[i] if i < len(ETAPAS) else ""
            lz.texto(8, y, f"{semilla_txt(regs[0])} · {etapa} · paso de vida {_miles(c0[0])}", tam)
            y += paso_lin
            lz.texto(8, y, nivel_txt(c0, regs[0]["cfg"]), tam)
            y += paso_lin
            lz.texto(8, y, AUTOR, tam - 1, SUAVE)
            for j, (r, g) in enumerate(zip(regs, grs)):
                c = g[k]
                if c[5]:
                    dests[j]["golpe"] = 6
                if c[6]:
                    dests[j]["error"] = 12
                x0 = j * lado
                dibujar_arena(lz, x0 + 2, banda_sup, lado - 4, c, r["cfg"], dests[j])
                yb = banda_sup + lado + paso_lin
                lz.texto(x0 + 5, yb, CORTO.get(r["version"], r["version"]), tam, TEXTO, True)
                lz.texto(x0 + 5, yb + paso_lin, f"{rends[j][0]} · {rends[j][1]}", tam - 2, DATO)
                lz.texto(x0 + 5, yb + 2 * paso_lin, f"energía {_coma(c[7], 1)}", tam - 2, SUAVE)
                dests[j] = {kk: max(0, v - 1) for kk, v in dests[j].items()}
            p.stdin.write(lz.bytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("ventanas", "escalones"):
        a = sub.add_parser(nombre)
        a.add_argument("registro")
        a.add_argument("carpeta")
        a.add_argument("--prefijo", required=True)
        a.add_argument("--codigo", default=None, help="versión del código que grabó la vida")
    mm = sub.add_parser("maestria")
    mm.add_argument("registro")
    mm.add_argument("carpeta")
    mm.add_argument("--prefijo", required=True)
    mm.add_argument("--codigo", default=None)
    rr = sub.add_parser("racha")
    rr.add_argument("registro")
    rr.add_argument("salida")
    rr.add_argument("--codigo", default=None)
    c = sub.add_parser("comparar")
    c.add_argument("salida")
    c.add_argument("registros", nargs="+")
    c.add_argument("--cuadros", type=int, default=150)
    c.add_argument("--codigo", default=None)
    args = ap.parse_args()
    if args.cmd in ("ventanas", "escalones"):
        reg = json.loads(pathlib.Path(args.registro).read_text())
        if args.codigo:
            reg["codigo"] = args.codigo
        f = videos_ventanas if args.cmd == "ventanas" else videos_escalones
        for r in f(reg, pathlib.Path(args.carpeta), args.prefijo):
            print(r)
    elif args.cmd == "racha":
        reg = json.loads(pathlib.Path(args.registro).read_text())
        if args.codigo:
            reg["codigo"] = args.codigo
        pre = f"Racha ideal entera (paso {_miles(reg['t_racha_ideal'])}): "
        video_clips(reg, [(cu, (pre + sub_).replace("1 000", "1\u00a0000")) for cu, sub_ in reg["tramos"]],
                    args.salida, racha=True)
        print(args.salida)
    elif args.cmd == "maestria":
        reg = json.loads(pathlib.Path(args.registro).read_text())
        if args.codigo:
            reg["codigo"] = args.codigo
        for r in videos_maestria(reg, pathlib.Path(args.carpeta), args.prefijo):
            print(r)
    else:
        regs = [json.loads(pathlib.Path(x).read_text()) for x in args.registros]
        if args.codigo:
            for r in regs:
                r["codigo"] = args.codigo
        video_comparar(regs, args.salida, args.cuadros)


if __name__ == "__main__":
    main()
