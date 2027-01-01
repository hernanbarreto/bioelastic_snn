"""Las leyendas de la figura 1, armadas con lo que contó cada video (results/version08/videos/cuentas.json) y las medidas de todas las vidas de su mundo. Nada se escribe a mano.

    MEDIDAS=carpeta python experiments/videos_leyendas.py        # escribe results/galeria/galeria.json con los videos que ya están
"""
import json

import numpy as np
import videos_vigente as V

C = json.loads((V.SAL / "cuentas.json").read_text())


def n(x) -> str:
    return V.N(int(x))


def d(x: float, k: int = 3) -> str:
    return f"{x:.{k}f}"


def s(k: int, uno: str, varios: str) -> str:
    return f"{n(k)} {uno if k == 1 else varios}"


def de(v: str) -> dict:
    """etapa: (aciertos, fallos), y las vidas medidas."""
    return {e: (a, b) for e, a, b in C[v]["etapas"]}


def media(A, k) -> float:
    return float(np.mean([r[k] for r in A.values()]))


def fin(v):
    return de(v).get("Dominado") or de(v)["Final de la vida"]


def mountaincar(A):
    a, b = fin("mountaincar")
    return f"Últimos 4 000 pasos: {s(a, 'llegada', 'llegadas')}, {s(b, 'fallo', 'fallos')}. Terminan sin fallos {n(sum(r['sostiene'] for r in A.values()))} de {len(A)} vidas."


def pong(A):
    E = de("pong")
    sube = [q for e, q in E.items() if e.startswith("Dificultad")]
    ult = [e for e in E if e.startswith("Dificultad")][-1]
    med = [e.split("nivel ")[1] for e in E if e.startswith("Dificultad")][:-1]
    x = (sum(q[0] for q in sube[:-1]), sum(q[1] for q in sube[:-1]))
    return (f"Dificultad fija: {s(fin('pong')[0], 'devolución', 'devoluciones')}, {s(fin('pong')[1], 'fallo', 'fallos')}. Niveles {', '.join(med[:-1])} y {med[-1]}: {n(x[0])} y {n(x[1])}. "
            f"Nivel {ult.split('nivel ')[1]}, el último: {n(E[ult][0])} y {n(E[ult][1])}.")


def cartpole(A):
    a, b = fin("cartpole")
    return f"Últimos 4 000 pasos: {s(a, 'episodio completo', 'episodios completos')}, {s(b, 'caída', 'caídas')}. Terminan sin caerse {n(sum(r['sostiene'] for r in A.values()))} de {len(A)} vidas."


def acrobot(A):
    a, b = fin("acrobot")
    return f"Últimos 2 000 pasos: {s(a, 'acierto', 'aciertos')}, {s(b, 'fallo', 'fallos')}."


def retencion(A):
    a, b = de("retencion")["Regreso a CartPole"]
    return f"CartPole, dos niveles de Pong y regreso sin aviso: {s(a, 'acierto', 'aciertos')}, {s(b, 'fallo', 'fallos')}. Los 10 primeros del regreso, en {len(A)} vidas, {d(np.mean(list(V._primeros(A, 3, 10).values())))}."


def corto(v, A, que="Media final"):
    a, b = fin(v)
    return f"Últimos 450 pasos: {s(a, 'acierto', 'aciertos')}, {s(b, 'fallo', 'fallos')}. {que}, {d(media(A, 'acierto_final'))}."


def espejo(A):
    a, b = de("espejo")["Controles invertidos"], de("espejo")["Controles de vuelta"]
    return f"Atrapar, sin aviso. Al invertirse, {s(a[0], 'acierto', 'aciertos')} y {s(a[1], 'fallo', 'fallos')}; al volver, {n(b[0])} y {n(b[1])}."


def elegir(A):
    E = de("elegir")
    a = E["Atrapar, líneas nuevas"]
    I = A[C["elegir"]["semilla"]]["AS -> atrapar'"]["intentos"]
    c, k = 0, None
    for i, x in enumerate(I):
        c = c + 1 if x == "1" else 0
        if c == 40:
            k = i + 1
            break
    return (f"Vivió Atrapar y después Esquivar, que pide lo contrario. Llega a Atrapar en líneas nuevas: {s(a[0], 'acierto', 'aciertos')} y {s(a[1], 'fallo', 'fallos')}; "
            + (f"lo domina en {n(k)} intentos." if k else "no llega a dominarlo."))


def vuelta(A):
    E = de("vuelta")
    q = [E[x] for x in ("Vuelven los controles al revés", "Vuelve Atrapar", "Vuelve Pong")]
    m = [float(np.mean(list(V._primeros(A, i).values()))) for i in (3, 4, 5)]
    return (f"Aprendió Atrapar, el mismo juego con los controles al revés y Pong; vuelven los tres, sin aviso: {n(q[0][0])} aciertos y {s(q[0][1], 'fallo', 'fallos')}, {n(q[1][0])} y {n(q[1][1])}, {n(q[2][0])} y {n(q[2][1])}. "
            f"En {len(A)} vidas, los primeros 40 de cada uno: {d(m[0])}, {d(m[1])} y {d(m[2])}.")


def familias(A):
    E = de("familias")
    q = [E[x] for x in ("Atrapar, dominado", "CartPole, dominado", "Pong, dominado")]
    return f"Al cerrar cada tarea: Atrapar, {s(q[0][0], 'acierto', 'aciertos')} y {s(q[0][1], 'fallo', 'fallos')}; CartPole, {n(q[1][0])} y {n(q[1][1])}; Pong, {n(q[2][0])} y {n(q[2][1])}."


def reglas(A):
    E = de("reglas")
    a, b, c = E["Reglas nuevas, dominado"], E["Regreso, inicio"], E["Regreso, dominado"]
    return f"Ya dominada la regla nueva, {s(a[0], 'devolución', 'devoluciones')} y {s(a[1], 'fallo', 'fallos')}; al volver a la original, {n(b[0] + c[0])} y {n(b[1] + c[1])}."


def w4(A):
    return f"30 000 pasos con reglas que cambian: energía y acierto al anticipar. Llegan al final {100 * np.mean([r['vida'] >= 30_000 for r in A.values()]):.1f} % de {n(len(A))} vidas."


def breakout(A):
    a, b = fin("breakout")
    return f"No lo resuelve. Últimos 450 pasos: {s(a, 'ladrillo', 'ladrillos')}, {s(b, 'pelota perdida', 'pelotas perdidas')}. Media por episodio, {d(media(A, 'ladrillos'), 1)}; el muro tiene 30."


TODOS = {"mountaincar": ("MountainCar", "montana", mountaincar), "pong": ("Pong", "pong", pong), "cartpole": ("CartPole", "carro", cartpole), "acrobot": ("Acrobot", "acrobot", acrobot),
         "retencion": ("Retención", "secuencia", retencion), "atrapar": ("Atrapar", "atrapar", lambda A: corto("atrapar", A)), "espejo": ("Controles que se invierten", "cambio_espejo", espejo),
         "elegir": ("Elegir qué sirve", "elegir", elegir), "vuelta": ("Vuelven los tres juegos", "familia_espejo_vuelven", vuelta), "familias": ("Tres juegos en una vida", "familia_muda", familias),
         "reglas": ("Pong con reglas cambiadas", "calle", reglas), "w4": ("Supervivencia", "w4", w4), "buscar": ("Buscar un blanco", "buscar", lambda A: corto("buscar", A)),
         "esquivar": ("Esquivar", "esquivar", lambda A: corto("esquivar", A)), "breakout": ("Breakout de MinAtar", "breakout", breakout)}

if __name__ == "__main__":
    out = [{"juego": v, "titulo": t, "semilla": C[v]["semilla"], "leyenda": f(V.medidas(m))} for v, (t, m, f) in TODOS.items() if v in C]
    (V.GAL / "galeria.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for q in out:
        print(q["juego"], q["semilla"], "|", q["leyenda"])
    print("faltan:", [v for v in TODOS if v not in C] or "ninguno")
