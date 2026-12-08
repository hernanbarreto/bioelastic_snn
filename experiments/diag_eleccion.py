"""Diagnóstico de las tareas de elección del Thinker (transitiva de 7, reversión serial, transitiva de 6):
prueba causal de las reglas de crédito de `Thinker(ablate=...)`. Cada fila apaga una regla sobre la red
completa (o todas: la red de main 40b995b); las semillas son las de la batería (0-4) y, en la reversión,
también 5-9. Corre en segundos.

  python3 -I experiments/diag_eleccion.py RAIZ [--filas todo,cadena,...] [--traza 7|r SEMILLA]

`--traza` imprime, ensayo por ensayo, la pregunta, la respuesta, el camino del control, la probabilidad
de cada acción al empezar y lo que se enseñó (para ver las trampas que corrigen las reglas)."""
import argparse
import statistics as st
import sys

ap = argparse.ArgumentParser()
ap.add_argument("raiz")
ap.add_argument("--filas", default="")
ap.add_argument("--traza", nargs=2, default=None)
ap.add_argument("--ablate", default="")
a = ap.parse_args()
sys.path[:0] = [a.raiz + "/experiments", a.raiz]

from battery import inferencia as I, reversion as R          # noqa: E402
from bioelastic import thinker as T                           # noqa: E402

TODAS = T._ABLATIONS


def medir(ablate):
    cfg = dict(ablate=tuple(ablate))
    t7 = [I.correr_7(s, config=cfg)["puntaje"] for s in range(5)]
    rv = [R.correr_serial(s, config=cfg)["puntaje"] for s in range(10)]
    t6 = [I.correr_6(s, config=cfg)["puntaje"] for s in range(5)]
    return t7, rv, t6


def fila(nombre, ablate):
    t7, rv, t6 = medir(ablate)
    print(f"| {nombre} | {' / '.join(f'{x:.3f}' for x in t7)} | {min(t7):.3f} | {st.stdev(t7):.3f} | "
          f"{' / '.join(f'{x:.1f}' for x in rv[:5])} | {max(rv[:5]):.2f} | {max(rv):.2f} | "
          f"{' / '.join(f'{x:.2f}' for x in t6)} | {st.stdev(t6):.2f} |", flush=True)


def traza(cual, semilla, ablate):
    import numpy as np
    names = T._ALL_NAMES
    cur, filas = {}, []
    od, oa, of, otc = T.Thinker._decide, T.Thinker.answer, T.Thinker.feedback, T.Thinker._teach_control

    def dec(self, s_idx, s_val, allowed, explore):
        if "p" not in cur:
            p = self._policy(s_idx, s_val, allowed)
            cur["p"] = {names[x][:3]: round(float(q), 2) for x, q in zip(allowed, p)}
        return od(self, s_idx, s_val, allowed, explore)

    def tc(self, paths, fast=False, note=True):
        cur.setdefault("tc", []).append("/".join(names[x][:3] for _, _, x in paths[0]))
        return otc(self, paths, fast, note)

    def ans(self, tok, *x, **k):
        cur.clear(); o = oa(self, tok, *x, **k)
        cur.update(q=tok, o=o, camino="/".join(names[i][:3] for i in self._path)); return o

    def fb(self, target=None, **k):
        b = self.blame.copy(); of(self, target=target, **k)
        d = self.blame - b
        cur.update(t=target, culpa="estrategia" if d[0] else ("conocimiento" if d[1] else ""))
        filas.append(dict(cur))
    T.Thinker._decide, T.Thinker.answer, T.Thinker.feedback, T.Thinker._teach_control = dec, ans, fb, tc
    cfg = dict(ablate=tuple(ablate))
    r = (I.correr_7 if cual == "7" else R.correr_serial)(int(semilla), config=cfg)
    print("puntaje", r["puntaje"])
    for i, c in enumerate(filas):
        tcs = c.get("tc", [])
        tcs = tcs[:2] + [f"(x{len(tcs)})"] if len(tcs) > 2 else tcs
        print(i, c["q"], "->", c["o"], "objetivo", c["t"], "ok" if c["o"] == c["t"] else "XX", c["camino"],
              c.get("p"), c["culpa"], tcs)
    del np


if a.traza:
    traza(a.traza[0], a.traza[1], [x for x in a.ablate.split(",") if x])
    sys.exit(0)
print("| Red | transitiva_7 s0-s4 | mín. | desvío | reversión s0-s4 | máx. s0-s4 | máx. s0-s9 | transitiva_6 s0-s4 | desvío |")
print("|---|---|---|---|---|---|---|---|---|")
pedidas = [x for x in a.filas.split(",") if x] or (["todo"] + list(TODAS) + ["ninguna"])
for n in pedidas:
    if n == "todo":
        fila("completa", ())
    elif n == "ninguna":
        fila("sin ninguna (main 40b995b)", TODAS)
    elif n.startswith("solo_"):
        fila(f"sólo {n[5:]}", [x for x in TODAS if x != n[5:]])
    else:
        fila(f"sin {n}", (n,))
