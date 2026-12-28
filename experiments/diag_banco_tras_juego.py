"""¿Qué pasa si a una red con ramas guardadas le llega un banco sin acción? (README 6.36). Diagnóstico en Python, sin criterio preinscrito.

Una vida: Pong bajo hasta tener ramas (o nada, con sin_juego) y después imágenes de MNIST dividido por clases, sin acto, sin premio y sin costo: los
dígitos 0 y 1, y después 2 y 3. La red es la misma y las líneas de las imágenes son otras. Se mide el acierto en los cuatro, y en los dos primeros
recién vistos y al final. La salida de la corteza tiene cuatro símbolos, así que no entran los diez dígitos.

    python experiments/diag_banco_tras_juego.py cond,cond a b [sin_juego|en_reposo]     # escribe results/recuerdos/diag_banco/
"""
from __future__ import annotations

import json
import sys

import exp_desafios as X
import exp_externo as XE
import numpy as np

from bioelastic.mundo import desafios as D
from bioelastic.mundo import pong as PG
from bioelastic.mundo.juegos import AgenteCerebro

SALIDA = X.RAIZ / "results" / "recuerdos" / "diag_banco"
LADO = 14


class Interfaz(D.Interfaz):
    """El ojo de los desafíos con las líneas de las imágenes adelante: las últimas siguen siendo la copia del acto."""

    def __init__(self):
        super().__init__("comun")
        self.N_SENTIDOS += LADO * LADO

    def codificar(self, o, accion_previa):
        x = np.zeros(self.N_SENTIDOS)
        x[LADO * LADO:LADO * LADO + self.n] = o.lineas
        if accion_previa >= 0:
            x[LADO * LADO + self.n + accion_previa] = 1.0
        return x


def imagenes(x):
    x = np.asarray(x, float).reshape(len(x), 28, 28)
    x = x / max(x.max(), 1.0)
    return x.reshape(len(x), LADO, 2, LADO, 2).mean((2, 4)).reshape(len(x), -1)


def vida(cond: str, s: int, juego: bool = True, reposo: bool = False, pasos: int = 25000, por_tarea: int = 2000, prueba: int = 250, vuelta: int = 6000) -> dict:
    PG.VERSIONES["banco"] = X.CONDICIONES[cond]
    ag = AgenteCerebro(Interfaz(), s, "banco")
    red = ag.red
    out = {"cond": cond, "semilla": s, "juego": juego}
    if juego:
        m = D.MundoDesafios([{"juego": "pong", "nivel": 0, "pasos": pasos}], s)
        while not m.fin:
            a = ag.paso(m.observar())
            m.paso(a, float(ag.spikes), float(ag.sinapsis))
            if reposo and red.sabe and red.cuenta["pasos"] > 10000:     # el banco llega justo cuando lo que sabe le alcanza
                break
        I = [x for _, x in m.fases[0]["intentos"]]
        out.update(juego_acierto=float(np.mean(I[-60:])), jugados=int(red.cuenta["pasos"]), ramas=len(red.ram.R) if red.ram else 0, en_reposo=bool(red.sabe))
    Xtr, ytr, Xte, yte = XE.mnist()
    rng, resto = np.random.default_rng([s, 6361]), red.n_entrada - LADO * LADO
    entra = lambda x: np.concatenate([x, np.zeros(resto)])  # noqa: E731
    T = [np.flatnonzero(yte == d)[:prueba] for d in range(4)]
    F = [imagenes(Xte[t]) for t in T]

    def acierto(d):
        return float(np.mean([int(np.argmax(red.red.forward(entra(x)[red.sentidos].astype(np.float32))[-1])) == d for x in F[d]]))
    c0 = dict(red.cuenta)
    for t in range(2):
        ii = rng.choice(np.flatnonzero(np.isin(ytr, (2 * t, 2 * t + 1))), por_tarea, replace=False)
        for x, y in zip(imagenes(Xtr[ii]), ytr[ii]):
            red.percibir(entra(x), None)
            red.resultado(int(y), True, 1.0, E=None)
            while red.pendientes > 0:                        # dormida, el mundo espera
                red.resultado(0, False, 1.0, E=None)
        out[f"tras_{t}"] = [acierto(d) for d in range(4)]
    if juego and vuelta:                                         # ¿sigue sabiendo el juego? El mundo es otro: su energía no se compara con la de antes
        red._E_prev = None
        m = D.MundoDesafios([{"juego": "pong", "nivel": 0, "pasos": vuelta}], s + 50000)
        n0 = len(red.ram.historia) if red.ram else 0
        while not m.fin:
            a = ag.paso(m.observar())
            m.paso(a, float(ag.spikes), float(ag.sinapsis))
        I = [float(x) for _, x in m.fases[0]["intentos"]]
        out.update(vuelve_20=float(np.mean(I[:20])), vuelve_resto=float(np.mean(I[20:])), camino=[h[1] for h in red.ram.historia[n0:n0 + 8]] if red.ram else [])
        # y otra vez el banco, los cuatro dígitos mezclados: ¿vuelve lo que sabía, o lo aprende de nuevo? Lo que anticipa antes de ver la etiqueta
        ii, bien, n1 = rng.choice(np.flatnonzero(ytr < 4), 1000, replace=False), [], len(red.ram.historia) if red.ram else 0
        for x, y in zip(imagenes(Xtr[ii]), ytr[ii]):
            red.percibir(entra(x), None)
            bien.append(int(np.argmax(red.pred)) == int(y))
            red.resultado(int(y), True, 1.0, E=None)
            while red.pendientes > 0:
                red.resultado(0, False, 1.0, E=None)
        out.update(banco_50=float(np.mean(bien[:50])), banco_50_200=float(np.mean(bien[50:200])), banco_final=float(np.mean([acierto(d) for d in range(4)])),
                   camino_banco=[h[1] for h in red.ram.historia[n1:n1 + 8]] if red.ram else [])
    out.update(sorpresas=red.cuenta.get("sorpresas", 0), final=float(np.mean(out["tras_1"])), primeras_recien=float(np.mean(out["tras_0"][:2])), primeras_al_final=float(np.mean(out["tras_1"][:2])),
               **{k: float(red.cuenta[k] - c0[k]) for k in ("eventos", "repasos", "alarmas")})
    return out


if __name__ == "__main__":
    modo = sys.argv[4] if len(sys.argv) > 4 else "tras_juego"
    for s in range(int(sys.argv[2]), int(sys.argv[3])):
        for c in sys.argv[1].split(","):
            f = SALIDA / modo / c / f"s{s}.json"
            if not f.exists():
                r = vida(c, s, modo != "sin_juego", modo == "en_reposo")
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
