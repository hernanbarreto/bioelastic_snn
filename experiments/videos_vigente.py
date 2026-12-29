"""Los videos de la figura 1 del README: la versión vigente, sola. MountainCar, retención tras tareas sucesivas y Pong con dificultad creciente.

Qué vida y qué tramos se ven lo dice experiments/videos_criterios.json. Las vidas se corren de nuevo y tienen que dar los números medidos (videos_v06.py).
En pantalla: el entorno, el criterio de acierto, el tramo, el paso de la vida, el intento, aciertos y fallos, la velocidad, la semilla, n y la versión.

    python experiments/videos_vigente.py [mountaincar retencion pong]
"""
from __future__ import annotations

import sys
from pathlib import Path

import videos_v06 as V6          # fija el entorno antes de importar NumPy  # noqa: I001
import numpy as np
import videos_telefono as T
from videos_telefono import AZUL, BLANCO, FPS, LINEA, PANEL, PH, PV, PW, PX, PY, ROJO, SUAVE, VERDE, H, W

V5, X, SAL, GAL, VERSION = V6.V5, V6.X, V6.SAL, V6.GAL, V6.VERSION
N = PV._miles
QUIETO = int(0.35 * FPS)                       # cuánto se detiene en cada acierto o fallo
GIFS = {"mountaincar": (12.0, 8), "retencion": (25.0, 7), "pong": (36.0, 7)}


def coma(x: float, d: int) -> str:
    return f"{x:.{d}f}".replace(".", ",")


class Video:
    def __init__(self, f: Path, entorno: str, semilla: int, n: int, codigo: str):
        self.f, self.entorno, self.p, self.ff = f, entorno, T.Pantalla(), V6.escribir(f)
        self.pie = f"Semilla {semilla}  ·  n = {n} vidas  ·  código {codigo}"
        self.cuadros = 0

    def mandar(self, n: int = 1):
        self.ff.stdin.write(self.p.bytes() * n)
        self.cuadros += n

    def firma(self):
        self.p.centrado(1246, f"{PV.RED} {VERSION}", 38, BLANCO)
        self.p.centrado(1289, self.pie, 27, SUAVE, False)
        self.p.centrado(1328, PV.AUTOR, 27, SUAVE, False)

    def lamina(self, titulo: str, filas: list[tuple[str, str]], segundos: float, notas=()):
        """Una lámina con una tabla: qué es y cuánto dio."""
        p = self.p
        p.rect(0, 0, W, H, T.FONDO)
        p.centrado(74, self.entorno, 52)
        alto = 58 + 96 * len(filas) + 46 * len(notas)
        y = max(150, 640 - alto / 2)
        p.centrado(y + 30, titulo, 42, AZUL)
        y += 76
        for a, b in filas:
            p.caja(50, y, W - 100, 82, PANEL, 14)
            tam = 31
            while p.ancho_texto(a, tam) + p.ancho_texto(b, 36, True) > W - 170:
                tam -= 1
            p.texto(76, y + 52, a, tam, SUAVE)
            p.texto(W - 76 - p.ancho_texto(b, 36, True), y + 54, b, 36, BLANCO, True)
            y += 96
        for s in notas:
            p.centrado(y + 30, s, 28, SUAVE, False, ancho=W - 100)
            y += 46
        self.firma()
        self.mandar(int(segundos * FPS))

    def cuadro(self, J, criterio: str, titulo: str, sub: str, c, previos, si: int, no: int, linea: str, avance: float, salio=None, marca: str = ""):
        p = self.p
        p.rect(0, 0, W, H, T.FONDO)
        p.centrado(68, self.entorno, 52)
        p.centrado(114, f"Criterio de acierto: {criterio}", 29, SUAVE, False)
        p.caja(40, 140, W - 80, 122, AZUL, 18, 0.16)
        p.centrado(194, titulo, 42, AZUL, ancho=W - 130)
        p.centrado(242, sub, 29, BLANCO, False, ancho=W - 130)
        p.caja(PX, PY - 18, PW, PH, PANEL)
        p.cr.save()
        p.cr.translate(0, -18)
        T.redondo(p.cr, PX, PY, PW, PH, 24)
        p.cr.clip()
        J.previos = previos
        J.dibujar(p.cr, c, salio)
        p.cr.restore()
        if salio is not None:
            q, t = (VERDE, "acierto") if salio else (ROJO, "fallo")
            t = marca or t
            p.cr.set_source_rgb(*q)
            p.cr.set_line_width(8)
            T.redondo(p.cr, PX + 4, PY - 14, PW - 8, PH - 8, 20)
            p.cr.stroke()
            w, x = p.ancho_texto(t, 40, True) + 48, PX + 26
            p.caja(x, PY + 6, w, 64, q, 12)
            p.texto(x + 24, PY + 52, t, 40, (0.03, 0.05, 0.04), True)
        for x, n, t, q in ((40, si, "Aciertos", VERDE), (W / 2 + 8, no, "Fallos", ROJO)):
            w = W / 2 - 48
            p.caja(x, 942, w, 116, q, 18, 0.15)
            p.texto(x + 30, 1012, t, 36, BLANCO)
            p.texto(x + w - 30 - p.ancho_texto(N(n), 70, True), 1026, N(n), 70, q, True)
        p.centrado(1110, linea, 32, BLANCO, False)
        p.caja(40, 1140, W - 80, 12, LINEA, 6, 0.45)
        p.caja(40, 1140, max(12, (W - 80) * avance), 12, AZUL, 6)
        self.firma()

    def tramo(self, J, criterio: str, titulo: str, V: list, vel: int, desde: int, total: int, intento: int) -> tuple[int, int]:
        """Pasos seguidos. V: [(1 acierto, 0 fallo, -1 nada; cuadro)]; desde: el paso de la vida anterior al primero; intento: el que está en curso."""
        si = no = 0
        por, n, q, resto = vel * J.real / FPS, len(V), 0, 0.0
        sub = f"Pasos {N(desde + 1)} a {N(desde + n)}  ·  reproducción ×{vel}"
        while q < n:
            hasta = min(n, q + max(1, int(por + resto)))
            resto = (por + resto) - int(por + resto)
            i = next((k for k in range(q, hasta) if V[k][0] >= 0), hasta - 1)
            x, c = V[i]
            if x >= 0:
                si, no = si + x, no + 1 - x
            previos = [u[1] for u in V[max(0, i - 8):i]] if J is T.Pong else []
            self.cuadro(J, criterio, titulo, sub, c, previos, si, no, f"Paso {N(desde + i + 1)} de {N(total)}  ·  intento {N(intento)}", (i + 1) / n, x if x >= 0 else None)
            self.mandar(1 + (QUIETO if x >= 0 else 0))
            intento += x >= 0
            q = i + 1
        self.mandar(FPS // 3)
        return si, no

    def cerrar(self) -> Path:
        self.ff.stdin.close()
        if self.ff.wait():
            raise RuntimeError("ffmpeg")
        return self.f


def mountaincar() -> Path:
    A, J = V6.medidas(V6.ESC / "montana" / "hr"), T.Montana
    s = V5.tipica({k: r["acierto_final"] for k, r in A.items()}, {k: r["domina"] for k, r in A.items()})
    cortes = [(0, 600), (20_000, 22_000), (J.pasos - 2000, J.pasos)]

    def hacer():
        C, I, _ = V6.grabar("montana", {}, s, A[s])
        V = [(-1 if (x := J.fin(c)) is None else x, c) for c in C]
        return {"codigo": V5.codigo(), "tramos": [V[a:b] for a, b in cortes], "intento": [1 + sum(i[1] <= a for i in I) for a, _ in cortes], "criterio": 1 + sum(i[1] < A[s]["domina"] for i in I)}
    reg = V5.guardado(SAL / "registros" / f"mountaincar_s{s}.json", hacer)
    v = Video(SAL / f"mountaincar_v060_s{s}.mp4", "MountainCar", s, len(A), reg["codigo"])
    crit, cuenta = "alcanzar la cima en menos de 200 pasos", []
    for t, V, (a, _), k, vel in zip(("Inicio de la vida", "Después de alcanzar el criterio de dominio", "Final de la vida"), reg["tramos"], cortes, reg["intento"], (3, 4, 4)):
        cuenta.append(v.tramo(J, crit, t, V, vel, a, J.pasos, k))
    sin = int(sum(r["sostiene"] for r in A.values()))
    v.lamina("Resultados", [("Criterio de dominio alcanzado", f"paso {N(A[s]['domina'])}"), *((f"Aciertos, pasos {N(a + 1)} a {N(b)}", f"{x} de {x + y}") for (a, b), (x, y) in zip(cortes, cuenta)),
                            ("Vidas sin fallos en el último quinto", f"{sin} de {len(A)}")], 6,
             ("Dominio: 10 aciertos consecutivos. Vida de 100 000 pasos.", "Vida mostrada: la más cercana a la mediana del acierto final."))
    print("mountaincar", s, "criterio: paso", A[s]["domina"], "intento", reg["criterio"], cuenta, "sin fallos", sin, f"{v.cuadros / FPS:.0f} s", v.f, flush=True)
    return v.cerrar()


def retencion() -> Path:
    A = V6.medidas(V6.V06 / "v06")
    s = V5.tipica({k: r["fases"][2]["sabe"]["carro"]["acierto"] for k, r in A.items()}, {k: V5.pasos_en_dominar(r) for k, r in A.items()})
    r = A[s]
    reg = V5.guardado(SAL / "registros" / f"no_olvidar_s{s}.json", lambda: {"semilla": s, "codigo": V5.codigo(), "vidas": [V5.vivir_grabando("v060", s, r)]})
    v = Video(SAL / f"retencion_v060_s{s}.mp4", "Retención tras tareas sucesivas", s, len(A), reg["codigo"])
    v.lamina("Secuencia, sin aviso de cambio de tarea", [(f"{i}. {n}", f"pasos {N(f['t0'] + 1)} a {N(f['t1'])}") for i, (n, f) in enumerate(zip(("CartPole", "Pong", "Pong, nivel 8", "CartPole"), r["fases"]), 1)], 4)
    criterio, cuenta = {"carro": "200 pasos con la barra en equilibrio", "bajo": "devolver la pelota", "alto": "devolver la pelota"}, []
    titulos = ("Tarea 1: CartPole, tras el aprendizaje", "Tarea 2: Pong, tras el aprendizaje", "Tarea 3: Pong de nivel 8, tras el aprendizaje", "Tarea 4: regreso a CartPole, primeros intentos")
    for t, V, (_, fase, donde, _), vel in zip(titulos, reg["vidas"][0], V5.TRAMOS, (3, 2, 2, 4)):
        f = r["fases"][fase]
        desde = f["t0"] if donde == "inicio" else f["t1"] - len(V)
        antes = sum(q["n"] for q in r["fases"][:fase]) + (0 if donde == "inicio" else f["n"] - sum(x[0] >= 0 for x in V))
        cuenta.append(v.tramo(V5.JUEGO_DE[f["nombre"]], criterio[f["nombre"]], t, V, vel, desde, r["pasos"], antes + 1))
    diez = [sum(map(int, q["fases"][3]["intentos"][:10])) for q in A.values()]
    sabe = np.mean([q["fases"][2]["sabe"]["carro"]["acierto"] for q in A.values()])
    v.lamina("Resultados al regresar a CartPole", [("Esta vida: aciertos en 2 000 pasos", f"{cuenta[3][0]} de {sum(cuenta[3])}"), (f"{len(A)} vidas: aciertos en los primeros 10 intentos, media", f"{coma(np.mean(diez), 1)} de 10"),
                                                    ("Vidas con 10 aciertos de 10", f"{sum(d == 10 for d in diez)} de {len(A)}"), ("Acierto tras las otras tareas, copia congelada", coma(sabe, 3))], 6,
             ("Vida mostrada: la más cercana a la mediana del acierto", "de la copia congelada en CartPole tras las otras tareas."))
    print("retencion", s, cuenta, "diez de diez", sum(d == 10 for d in diez), "media", np.mean(diez), "copia", sabe, f"{v.cuadros / FPS:.0f} s", v.f, flush=True)
    return v.cerrar()


def pong() -> Path:
    A, J = V6.medidas(V6.ESC / "pong" / "hr"), T.Pong
    s = V5.tipica({k: r["nivel"] for k, r in A.items()}, {k: r["domina"] for k, r in A.items()})
    reg = V6.json.loads((SAL / "registros" / f"pong_s{s}.json").read_text())
    I, e, S = reg["intentos"], reg["evolucion"], reg["subidas"]
    v = Video(SAL / f"pong_v060_s{s}_dificultad.mp4", "Pong, dificultad creciente", s, len(A), reg["codigo"])
    crit, k = "devolver la pelota", 1 + sum(x[1] < reg["domina"] for x in I)
    marca = lambda V: [(-1 if (x := J.fin(c)) is None else x, c) for c in V]  # noqa: E731
    ini, fin = ([c for E in M for c in E] for M in reg["cuadros"])
    v.tramo(J, crit, "Inicio de la vida, dificultad fija", marca(ini), 2, I[0][0], J.pasos, 1)
    v.lamina("Criterio de dominio: 60 aciertos consecutivos", [("Alcanzado en el intento", N(k)), ("Paso", N(reg["domina"]))], 2.5)
    v.tramo(J, crit, "Tras alcanzar el criterio, dificultad fija", marca(fin), 2, I[-len(reg["cuadros"][1])][0], J.pasos, len(I) - len(reg["cuadros"][1]) + 1)
    v.lamina("Desde el paso 50 000, la dificultad aumenta", [("Sube un nivel cada vez que devuelve", "≥ 90 % de 40"), ("Con cada nivel, la pelota", "más rápida"), ("y la paleta", "más corta")], 4, ("Se muestra el intento que completa cada nivel.",))
    ultimo = S[-1]["nivel"]
    for u in S:
        E, si, no, f = u["cuadros"], u["logrados"], u["fallados"], 0
        datos = lambda c, a, b: (f"Intento {N(a + b)} con dificultad creciente  ·  paso {N(c[0])} de {N(J.pasos)}", u["nivel"] / ultimo)  # noqa: E731
        while (q := int(f * 2 * J.real / FPS)) < len(E) - 1:
            a, b = si - u["salio"], no - 1 + u["salio"]
            v.cuadro(J, crit, f"Nivel {u['nivel'] - 1}", "Aciertos y fallos acumulados desde el paso 50 000  ·  reproducción ×2", E[q], E[max(0, q - 8):q], a, b, *datos(E[q], a, b))
            v.mandar()
            f += 1
        v.cuadro(J, crit, f"Nivel {u['nivel'] - 1}", "Aciertos y fallos acumulados desde el paso 50 000  ·  reproducción ×2", E[-1], E[-9:-1], si, no, *datos(E[-1], si, no), u["salio"],
                 f"{'acierto' if u['salio'] else 'fallo'}  ·  pasa al nivel {u['nivel']}")
        v.mandar(int(0.5 * FPS))
    desde = [x[2] for x in I if x[1] > reg["domina"]]
    sin = int(sum(r["sostiene"] for r in A.values()))
    v.lamina("Resultados", [("Nivel alcanzado en esta vida, de 30", N(ultimo)), (f"Nivel alcanzado, media de {len(A)} vidas", coma(np.mean([r["nivel"] for r in A.values()]), 1)),
                            ("Aciertos tras el criterio, dificultad fija", f"{N(sum(desde))} de {N(len(desde))}"), ("Aciertos con dificultad creciente", f"{N(e[0])} de {N(e[1])}"),
                            ("Vidas sin fallos al final de la dificultad fija", f"{sin} de {len(A)}")], 6, ("Vida mostrada: la más cercana a la mediana del nivel alcanzado.",))
    print("pong", s, "criterio: intento", k, "paso", reg["domina"], sum(desde), len(desde), e, "sin fallos", sin, f"{v.cuadros / FPS:.0f} s", v.f, flush=True)
    return v.cerrar()


if __name__ == "__main__":
    for q in sys.argv[1:] or GIFS:
        V5.gif({"mountaincar": mountaincar, "retencion": retencion, "pong": pong}[q](), GAL / f"vigente_{q}.gif", *GIFS[q])
