"""Reposo atento: ¿lo nuevo despierta a una red que ya sabía, sin energía de por medio, y nada más que lo nuevo? (README 2.5 y 6.36)

Una vida: Pong bajo hasta que lo que sabe le alcanza. Desde ese mismo estado, dos caminos:
  banco    imágenes de MNIST dividido por clases sin acto, sin premio y sin energía (0 y 1, después 2 y 3); otra vez Pong; y otra vez las imágenes,
           los cuatro dígitos mezclados. Antes de ver cada etiqueta, lo que anticipa;
  quieta   sigue el mismo Pong con la energía tapada: nada cambió. ¿Cuántas veces despierta?
Hasta el reposo hay energía, y ahí la candidata y la 0.5.0 sin la pieza son la misma red bit a bit: se vive una vez y se copia. La salida de la
corteza tiene cuatro símbolos, así que no entran los diez dígitos. En Python: el núcleo no tiene mundos sin energía.

    python experiments/exp_atento.py correr primera      # retoma desde la caché, results/atento/
    python experiments/exp_atento.py leer
"""
from __future__ import annotations

import copy
import json
import sys

import diag_banco_tras_juego as B
import exp_desafios as X
import exp_externo as XE
import numpy as np
from scipy import stats

from bioelastic.mundo import desafios as D
from bioelastic.mundo import pong as PG
from bioelastic.mundo.juegos import AgenteCerebro

CRITERIOS = json.loads((X.RAIZ / "experiments" / "atento_criterios.json").read_text())
SALIDA = X.RAIZ / "results" / "atento"


def jugar(ag, pasos: int, s: int, tapada: bool = False, hasta_reposo: bool = False) -> list[float]:
    """Pong bajo. Con la energía tapada la red no la recibe; el mundo la lleva igual."""
    red, m, normal = ag.red, D.MundoDesafios([{"juego": "pong", "nivel": 0, "pasos": pasos}], s), ag.red.resultado
    red._E_prev = ag.E_prev = None              # el mundo es otro: su energía no se compara con la de antes
    if tapada:
        red.resultado = lambda simbolo, valido, necesidad, E=None: normal(simbolo, valido, necesidad, None)
    while not m.fin:
        a = ag.paso(m.observar())
        m.paso(a, float(ag.spikes), float(ag.sinapsis))
        if hasta_reposo and red.sabe and red.cuenta["pasos"] > CRITERIOS["minimo"]:
            break
    if tapada:
        del red.resultado
    return [float(x) for _, x in m.fases[0]["intentos"]]


def banco(ag, s: int) -> dict:
    red, out, K = ag.red, {}, CRITERIOS["banco"]
    Xtr, ytr, Xte, yte = XE.mnist()
    rng, resto = np.random.default_rng([s, 6361]), red.n_entrada - B.LADO ** 2
    entra = lambda x: np.concatenate([x, np.zeros(resto)])  # noqa: E731
    F = [B.imagenes(Xte[np.flatnonzero(yte == d)[:K["prueba"]]]) for d in range(4)]

    def acierto():
        return [float(np.mean([int(np.argmax(red.red.forward(entra(x)[red.sentidos].astype(np.float32))[-1])) == d for x in F[d]])) for d in range(4)]

    def ver(ii):
        bien = []
        for x, y in zip(B.imagenes(Xtr[ii]), ytr[ii]):
            red.percibir(entra(x), None)
            bien.append(int(np.argmax(red.pred)) == int(y))
            red.resultado(int(y), True, 1.0, E=None)
            while red.pendientes > 0:                        # dormida, el mundo espera
                red.resultado(0, False, 1.0, E=None)
        return bien
    c0 = dict(red.cuenta)
    for t in range(2):
        ver(rng.choice(np.flatnonzero(np.isin(ytr, (2 * t, 2 * t + 1))), K["por_tarea"], replace=False))
        out[f"tras_{t}"] = acierto()
    out.update({k: float(red.cuenta[k] - c0[k]) for k in ("eventos", "repasos")}, final=float(np.mean(out["tras_1"])))
    I = jugar(ag, CRITERIOS["vuelta"], s + 500000)
    out.update(juego_20=float(np.mean(I[:20])), juego_resto=float(np.mean(I[20:])))
    bien = ver(rng.choice(np.flatnonzero(ytr < 4), K["otra_vez"], replace=False))
    out.update(otra_50=float(np.mean(bien[:50])), otra_200=float(np.mean(bien[50:200])), otra_final=float(np.mean(acierto())),
               despierta=red.cuenta.get("sorpresas", 0), camino=[h[1] for h in red.ram.historia] if red.ram else [])
    return out


def quieta(ag, s: int) -> dict:
    red = ag.red
    c0 = dict(red.cuenta)
    I = jugar(ag, CRITERIOS["quieta"], s + 600000, tapada=True)
    return {"quieta_acierto": float(np.mean(I)), "quieta_despierta": red.cuenta.get("sorpresas", 0) - c0.get("sorpresas", 0),
            "quieta_eventos": float(red.cuenta["eventos"] - c0["eventos"]), "quieta_en_reposo": bool(red.sabe)}


def vida(s: int) -> dict:
    """Las tres condiciones de una semilla."""
    R = {}
    for base, conds in CRITERIOS["parten_de"].items():
        PG.VERSIONES["atento"] = X.CONDICIONES[base]
        ag = AgenteCerebro(B.Interfaz(), s, "atento")
        # la 0.4.0 no tiene reposo: juega lo mismo que jugó la otra hasta llegar a él
        I = jugar(ag, R["entera_got_mej"]["jugados"] if R else CRITERIOS["tope"], s, hasta_reposo=True)
        r = {"jugados": int(ag.red.cuenta["pasos"]), "antes": float(np.mean(I[-40:])), "en_reposo": bool(ag.red.sabe), "ramas": len(ag.red.ram.R) if ag.red.ram else 0}
        for c in conds:
            q = dict(r)
            for f in (banco, quieta):
                b = copy.deepcopy(ag)
                d = X.CONDICIONES[c].get("suficiencia")
                if b.red.suf is not None:
                    b.red.suf.despierta = d.get("despierta") if isinstance(d, dict) else None
                q.update(f(b, s))
            R[c] = q
    return R


def ic(d) -> tuple[float, float, float]:
    d = np.asarray(d, float)
    h = float(stats.t.ppf(0.9875, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def leer() -> None:
    V = [json.loads(f.read_text()) for f in sorted(SALIDA.glob("s*.json"))]
    conds = [c for q in CRITERIOS["parten_de"].values() for c in q]
    claves = [k for k, v in V[0][conds[-1]].items() if isinstance(v, (int, float))]
    print(f"{len(V)} vidas. Llegaron al reposo:", {c: sum(v[c]["en_reposo"] for v in V) for c in conds})
    for k in claves:
        print(f"{k:18s}", "  ".join(f"{c} {np.mean([v[c][k] for v in V]):.3f}" for c in conds))
    for a, b in CRITERIOS["comparaciones"]:
        U = [v for v in V if v["entera_got_mej"]["en_reposo"]]
        print(f"\n{a} contra {b}, {len(U)} pares que llegaron al reposo, IC del 97.5 %")
        for k in ("final", "juego_20", "juego_resto", "otra_50", "otra_200", "otra_final", "quieta_acierto"):
            print("  {:16s} {:+.3f} [{:+.3f}, {:+.3f}]".format(k, *ic([v[a][k] - v[b][k] for v in U])))


if __name__ == "__main__":
    if sys.argv[1] == "leer":
        leer()
    else:
        SALIDA.mkdir(parents=True, exist_ok=True)
        for s in range(*CRITERIOS["semillas"][sys.argv[2]]):
            f = SALIDA / f"s{s}.json"
            if not f.exists():
                f.write_text(json.dumps(vida(s)))
                print(s, "lista", flush=True)
