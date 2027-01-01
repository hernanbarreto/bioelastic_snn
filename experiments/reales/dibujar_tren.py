"""El dibujo del tren simulado: un metro de líneas simples que llega a una estación inventada. Simulación con física pública, no apta para uso real.

    python experiments/reales/dibujar_tren.py clasico|fisico|red SALIDA.gif [tarea] [semilla] [paso desde el que se dibuja] [segundos]
"""
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import cairo  # noqa: E402
import exp_tren as X  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402
from bioelastic.mundo import tren as T  # noqa: E402

W, H, SUBE = 900, 520, 5                 # cuadros por cada medio segundo del mundo: 10 por segundo
FONDO, CIELO, TIERRA, LINEA, BLANCO, SUAVE = (0.05, 0.06, 0.08), (0.09, 0.11, 0.15), (0.17, 0.21, 0.28), (0.42, 0.46, 0.54), (0.97, 0.97, 0.97), (0.70, 0.74, 0.82)
VERDE, ROJO, AMBAR, AZUL = (0.30, 0.88, 0.45), (1.0, 0.38, 0.34), (1.0, 0.78, 0.30), (0.50, 0.74, 1.0)
LARGO_TREN = 78.0                       # metros que se dibujan; el punto de parada es la trompa


def texto(c, x, y, t, tam=20, color=BLANCO, negrita=False, centro=False):
    c.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if negrita else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(tam)
    c.set_source_rgb(*color)
    c.move_to(x - (c.text_extents(t).x_advance / 2 if centro else 0), y)
    c.show_text(t)


def caja(c, x, y, w, h, color, r=6):
    c.new_path()
    for a, b, k in ((x + w - r, y + r, -0.5), (x + w - r, y + h - r, 0.0), (x + r, y + h - r, 0.5), (x + r, y + r, 1.0)):
        c.arc(a, b, r, k * math.pi, (k + 0.5) * math.pi)
    c.close_path()
    c.set_source_rgb(*color)
    c.fill()


def cuadro(q: dict, n: int, quien: str) -> cairo.ImageSurface:
    """q: x, v, a, punto, falta, largo, tramo, llueve, patina, ultimo (error del último viaje y si paró)."""
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    c = cairo.Context(s)
    c.set_source_rgb(*FONDO)
    c.paint()
    texto(c, 30, 40, quien, 22, negrita=True)
    texto(c, 30, 64, "Simulación con física pública. No apta para uso real.", 14, SUAVE)
    # la escena: se acerca cuando falta poco
    X0, Y0, PW, PH = 30, 84, W - 60, 236
    c.save()
    c.rectangle(X0, Y0, PW, PH)
    c.clip()
    c.set_source_rgb(*CIELO)
    c.paint()
    metros = min(max(150.0, 1.25 * abs(q["falta"]) + 120.0), 620.0)
    m = PW / metros
    marca, riel = X0 + PW - 70, Y0 + PH - 52
    px = lambda d: marca - d * m  # noqa: E731      d: metros hasta la marca
    c.set_source_rgb(*TIERRA)
    c.rectangle(X0, riel + 6, PW, PH)
    c.fill()
    c.set_source_rgb(*LINEA)
    c.set_line_width(3)
    c.move_to(X0, riel + 5)
    c.line_to(X0 + PW, riel + 5)
    c.stroke()
    paso = 10.0
    for i in range(int(metros / paso) + 2):                 # durmientes: se ve la velocidad
        xx = px(i * paso)
        c.rectangle(xx, riel + 7, max(2.0, 2.2 * m), 5)
    c.fill()
    # andén y marca
    caja(c, px(LARGO_TREN + 8), riel - 6, (LARGO_TREN + 14) * m, 12, LINEA, 3)
    c.set_source_rgb(*SUAVE)
    c.set_line_width(4)
    for d in (LARGO_TREN, LARGO_TREN / 2, 4):
        c.move_to(px(d), riel - 6)
        c.line_to(px(d), riel - 96)
    c.stroke()
    caja(c, px(LARGO_TREN + 6), riel - 104, (LARGO_TREN + 10) * m, 10, SUAVE, 3)
    c.set_source_rgb(*AMBAR)
    c.set_line_width(3)
    c.move_to(px(0), riel + 12)
    c.line_to(px(0), riel - 116)
    c.stroke()
    c.move_to(px(0), riel - 116)
    c.line_to(px(0) + 20, riel - 109)
    c.line_to(px(0), riel - 102)
    c.fill()
    # el tren: tres coches
    largo, alto = LARGO_TREN / 3 * m, 46
    for k in range(3):
        x = px(q["falta"]) - (k + 1) * largo
        caja(c, x + 1, riel - alto - 6, largo - 3, alto, AZUL, min(12, largo / 4))
        caja(c, x + 1, riel - 20, largo - 3, 7, BLANCO, 2)
        n_v = 4
        for j in range(n_v):
            w = (largo - 3) / (n_v + 0.6)
            caja(c, x + w * (j + 0.35), riel - alto + 2, 0.7 * w, 15, (0.12, 0.16, 0.22), 2)
        c.set_source_rgb(0.25, 0.28, 0.34)
        for j in (0.2, 0.8):
            c.arc(x + j * largo, riel - 2, max(2.5, min(6, largo / 14)), 0, 7)
            c.fill()
    for d, color in ((0.0, AMBAR), *(((LARGO_TREN, ROJO),) if q["punto"] < 0 else ())):         # el farol adelante, y atrás la luz de freno
        c.set_source_rgb(*color)
        c.arc(px(q["falta"] + d) + (-6 if d == 0 else 7), riel - 27, 3.5, 0, 7)
        c.fill()
    if q["llueve"]:
        c.set_source_rgba(0.6, 0.75, 1.0, 0.55)
        c.set_line_width(1.4)
        for i in range(90):
            x, y = (i * 97 + n * 9) % PW, (i * 53 + n * 31) % (PH - 40)
            c.move_to(X0 + x, Y0 + y)
            c.line_to(X0 + x - 4, Y0 + y + 12)
        c.stroke()
    c.restore()
    if q["llueve"]:
        texto(c, W - 250, 40, "llueve" + (", patina" if q["patina"] else ""), 18, AZUL)
    # los números
    y = 352
    f = q["falta"]
    for i, (t, v) in enumerate((("falta", f"{f:.0f} m" if abs(f) >= 10 else f"{f:.2f} m"), ("velocidad", f"{3.6 * q['v']:.0f} km/h"), ("aceleración", f"{q['a']:+.2f} m/s²".replace("-", "−")))):
        texto(c, 30 + 190 * i, y, t, 15, SUAVE)
        texto(c, 30 + 190 * i, y + 30, v, 26, negrita=True)
    # la palanca, de freno pleno a tracción plena
    x0, w = 620, 250
    texto(c, x0, y, "freno", 15, SUAVE)
    texto(c, x0 + w - 62, y, "tracción", 15, SUAVE)
    for k in range(-T.TOPE, T.TOPE + 1):
        on = k == q["punto"]
        caja(c, x0 + (k + T.TOPE) * w / 9, y + 10, w / 9 - 5, 22, (ROJO if k < 0 else VERDE if k > 0 else BLANCO) if on else TIERRA, 4)
    # la velocidad del viaje, contra el lugar
    gx, gy, gw, gh = 30, 412, W - 60, 76
    caja(c, gx, gy, gw, gh, CIELO, 6)
    c.set_source_rgb(*AZUL)
    c.set_line_width(2.5)
    for i, (xx, v) in enumerate(q["traza"]):
        (c.line_to if i else c.move_to)(gx + min(xx / (q["largo"] + 5), 1) * gw, gy + gh - 4 - v / 23 * (gh - 10))
    c.stroke()
    c.set_source_rgb(*AMBAR)
    c.set_line_width(2)
    c.move_to(gx + q["largo"] / (q["largo"] + 5) * gw, gy)
    c.line_to(gx + q["largo"] / (q["largo"] + 5) * gw, gy + gh)
    c.stroke()
    texto(c, gx + 8, gy + 18, "velocidad en cada lugar del viaje", 13, SUAVE)
    if q["ultimo"]:
        e, paro = q["ultimo"]
        t = f"paró a {100 * abs(e):.0f} cm de la marca" if paro else "no paró en la estación"
        texto(c, W / 2, 510, t, 18, VERDE if paro and abs(e) <= T.MARCA else ROJO, True, True)
    return s


def recorrer(quien: str, tarea: str, s: int, desde: int, n: int):
    """Los cuadros: la vida entera se corre, y se dibuja desde el paso `desde`."""
    m = T.MundoTren(T.ConfigTren(tarea=tarea), s)
    if quien == "red":
        A = [x[0] for x in nucleo.vidas([nucleo.pedido_tren(s, desde + n, m.cfg, registrar=True)])[0]["registro"]]
        elige = lambda o, t: A[t]  # noqa: E731
    else:
        ag = X.QUIENES[quien](m, s, tarea)
        elige = lambda o, t: ag.paso(o)  # noqa: E731
    o, traza, ultimo, cuando = m.observar(), [], None, -99
    for t in range(desde + n):
        s0, k = m.s, len(m.viajes)
        foto = dict(largo=m.largo, tramo=m.tramo, llueve=m.llueve)
        if o.nuevo:
            traza = []
        o = m.paso(elige(o, t))
        fin = len(m.viajes) > k
        s1 = s0._replace(x=foto["largo"] - m.viajes[-1]["error"], v=0.0 if m.viajes[-1]["paro"] else s0.v, a=0.0) if fin else m.s
        if t >= desde:
            for j in range(SUBE):
                u = (j + 1) / SUBE
                x, v = s0.x + u * (s1.x - s0.x), s0.v + u * (s1.v - s0.v)
                traza.append((x, v))
                yield dict(foto, x=x, v=v, a=s0.a + u * (s1.a - s0.a), punto=s1.punto, patina=s1.patina, falta=foto["largo"] - x, traza=list(traza), ultimo=ultimo if t - cuando < 6 else None)
            if fin:                                         # se queda dos segundos mirando dónde paró
                ultimo = (m.viajes[-1]["error"], m.viajes[-1]["paro"])
                for _ in range(20):
                    yield dict(foto, x=s1.x, v=s1.v, a=0.0, punto=s1.punto, patina=False, falta=foto["largo"] - s1.x, traza=list(traza), ultimo=ultimo)
                ultimo = None


if __name__ == "__main__":
    quien, sal = sys.argv[1], Path(sys.argv[2])
    tarea, s, desde, seg = sys.argv[3] if len(sys.argv) > 3 else "freno", *(int(x) for x in (sys.argv[4:7] + ["533100", "0", "60"][len(sys.argv[4:7]):]))
    nombre = {"clasico": "El control clásico", "fisico": "El que conoce toda la física", "red": "BioElastic, sin que nadie le explique la física"}[quien]
    sal.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as D:
        for n, q in enumerate(recorrer(quien, tarea, s, desde, 2 * seg)):
            cuadro(q, n, nombre).write_to_png(f"{D}/{n:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{D}/%05d.png", "-vf", "split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse=dither=none", str(sal)], check=True)
    print(sal, n + 1, "cuadros", sal.stat().st_size // 1024, "KB")
