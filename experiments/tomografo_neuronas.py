"""El tomógrafo, etapa 5: qué representa cada neurona, cuáles hacen lo mismo y qué pasa si se apagan.

    TOMOGRAFO_RAIZ=<carpeta con el código> nice -n 15 python experiments/tomografo_neuronas.py montana carro      # mide y arma la página
    TOMOGRAFO_RAIZ=<...> python experiments/tomografo_neuronas.py --pagina

La vida corre en el núcleo y se traen sus pesos finales; el comienzo del examen se repite en Python y tiene que ser el mismo. Con la red congelada:
  el campo       la respuesta exacta de cada neurona en una grilla de situaciones del juego, no un promedio de lo que vivió
  los grupos     las que responden parecido (correlación entre campos de 0.75 o más, enlace medio)
  apagarla       el mismo examen con esa neurona en cero, para ella y para todo lo que la lee. Es la comprobación: que una responda a algo no dice que sirva
La decisión en la grilla se separa en lo que empuja la entrada directa y lo que empujan las ocultas: es una suma, así que la separación es exacta.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import tomografo as T
import exp_desafios as X
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

SALIDA, b64, AQUI = T.SALIDA, T.b64, Path(__file__).resolve().parent
N = 28


def obs(juego: str, a: float, b: float, c: float = 0.0, d: float = 0.0):
    mod = __import__(f"bioelastic.mundo.{juego}", fromlist=["x"])
    return mod.ObsMontana(a, b, 0.6, False, 0.0, False, False, None, False) if juego == "montana" else mod.ObsCarro((c, d, a, b), 0.6, False, 0.0, False, False, None)


JUEGOS = {
    "montana": {"nombre": "MountainCar", "semilla": 316500, "pasos": 100_000, "actos": ["izquierda", "nada", "derecha"], "contra": (2, 0),
                "planos": [{"x": "posición", "y": "velocidad", "ex": (-1.2, 0.6), "ey": (-0.07, 0.07), "de": lambda x, y: (x, y), "ax": ["izquierda", "la cima"], "ay": ["baja a la izquierda", "va a la derecha"]}],
                "camino": lambda o: (o.x, o.v), "unidad": "pasos en llegar", "mejor": -1},
    "carro": {"nombre": "CartPole", "semilla": 316400, "pasos": 50_000, "actos": ["izquierda", "derecha"], "contra": (1, 0),
              "planos": [{"x": "ángulo del palo", "y": "velocidad del palo", "ex": (-0.21, 0.21), "ey": (-2.0, 2.0), "de": lambda x, y: (x, y), "ax": ["a la izquierda", "a la derecha"], "ay": ["cae a la izquierda", "cae a la derecha"]},
                         {"x": "posición del carro", "y": "velocidad del carro", "ex": (-2.4, 2.4), "ey": (-2.0, 2.0), "de": lambda x, y: (0.0, 0.0, x, y), "ax": ["borde izquierdo", "borde derecho"], "ay": ["va a la izquierda", "va a la derecha"]}],
              "camino": lambda o: (o.s[2], o.s[3]), "unidad": "pasos en pie", "mejor": 1},
}


def nucleo_(J, juego: str, cerebro: dict, neuro: list | None = None) -> dict:
    """La vida en el núcleo, con sus pesos finales y el examen; neuro: qué neuronas se apagan en cada examen (0 a 31 la oculta 1; 32 a 63 la 2)."""
    from bioelastic.mundo import nucleo
    os.environ["NEURO"] = json.dumps(neuro or [])
    return nucleo.vida(juego, J["semilla"], J["pasos"], cerebro=cerebro, examen=4000, estado=True)


def largo(E: list, pasos: int = 4000) -> float:
    return float(np.mean([e[3] for e in E])) if E else float(pasos)


def camina(ag, v, de, pasos: int) -> tuple[list, list]:
    """El comienzo del examen en Python, con los pesos del núcleo: los intentos tienen que ser los mismos."""
    q = T.para_examen(ag)
    actuar = q.red.actuar
    q.red.actuar = lambda s, _: actuar(s, 1e-3)
    m, camino = type(v.m)(v.m.cfg, v.semilla + 500_000), []
    o = m.observar()
    while len(m.episodios) < 3 and m.t < pasos:
        camino.append([len(m.episodios), *[round(float(x), 4) for x in de(o)]])
        o = m.paso(q.paso(o), q.spikes, q.sinapsis)
    return camino, [e[3] for e in m.episodios]


def estudiar(juego: str) -> dict:
    J, t0 = JUEGOS[juego], time.time()
    import diag_cuerpo as C
    k = X.con_cuerpo(dict(C.V.X.CONDICIONES["cu_base"]), juego)
    r = nucleo_(J, juego, k)
    from bioelastic.mundo.juegos import AgenteCerebro
    mod = __import__(f"bioelastic.mundo.{juego}", fromlist=["x"])
    Conf, Mundo = {"carro": ("ConfigCarro", "MundoCarro"), "montana": ("ConfigMontana", "MundoMontana")}[juego]
    X.PG.VERSIONES["suelta"] = k
    v = type("V", (), {"m": getattr(mod, Mundo)(getattr(mod, Conf)(), J["semilla"]), "semilla": J["semilla"], "it": mod.Interfaz()})()
    ag, e = AgenteCerebro(v.it, J["semilla"], "suelta"), r["estado"]
    for l, (w, b) in enumerate(zip(e["W"], e["b"]), 1):             # los pesos finales de la vida del núcleo
        ag.red.red.W[l][...] = np.reshape(w, ag.red.red.W[l].shape)
        ag.red.red.b[l][...] = b
    ag.red.W_a.w[...] = np.reshape(e["W_a"], ag.red.W_a.w.shape)
    ag.red.w_c.w[...] = np.reshape(e["w_c"], ag.red.w_c.w.shape)
    red, nA = ag.red, len(J["actos"])
    ns = [int(n) for n in red.red.sizes[1:3]]
    extra = np.array([0.0, 1.0])
    planos = []
    for P in J["planos"]:
        xs, ys = np.linspace(*P["ex"], N), np.linspace(*P["ey"], N)
        H, D = np.zeros((sum(ns), N, N)), np.zeros((3, N, N))
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                for a in range(nA):                         # el promedio sobre cuál fue el último acto
                    e = v.it.codificar(obs(juego, *P["de"](x, y)), a)
                    h = np.concatenate([np.asarray(z, float) for z in red.red.forward(np.clip(e.astype(np.float32), 0, 1))[1:3]])
                    phi = np.concatenate([e, extra, h, np.zeros(len(red.phi) - len(e) - 2 - len(h))])
                    W = red.W_a.w[J["contra"][0]] - red.W_a.w[J["contra"][1]]
                    ne = len(e) + 2
                    H[:, i, j] += h / nA
                    D[:, i, j] += np.array([W[:ne] @ phi[:ne], W[ne:ne + len(h)] @ h, W @ phi]) / nA
        planos.append({"H": H, "D": D})
    F = np.concatenate([p["H"].reshape(sum(ns), -1) for p in planos], 1)
    viva = F.std(1) > 0.02
    grupo = np.zeros(sum(ns), int)
    if viva.sum() > 2:
        Z = linkage(F[viva], "average", metric="correlation")
        grupo[viva] = fcluster(Z, 0.25, "distance")
    E = r["examen"]["mejor"]["episodios"]
    camino, L = camina(copy.deepcopy(ag), v, J["camino"], 4000)
    if L != [q[3] for q in E[:len(L)]]:
        raise SystemExit(f"{juego}: el examen en Python no es el del núcleo: {L} contra {[q[3] for q in E[:3]]}")
    base = largo(E)
    print("  ", juego, "examen", base, "igual en Python", L, "vivas", int(viva.sum()), flush=True)
    orden = sorted(set(grupo[viva]), key=lambda g: -int((grupo == g).sum()))
    conj = [[int(k)] for k in range(sum(ns))] + [[int(k) for k in np.flatnonzero(grupo == g)] for g in orden]
    R = [largo(q) for q in nucleo_(J, juego, k, conj)["neuro"]]
    sin, G = R[:sum(ns)], [{"neuronas": n, "sin": z} for n, z in zip(conj[sum(ns):], R[sum(ns):])]
    print("  ", juego, "de a una", [round(x) for x in sin], "\n   por grupo", [(len(g["neuronas"]), round(g["sin"])) for g in G], round(time.time() - t0), "s", flush=True)
    u8 = lambda a: b64(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8))  # noqa: E731
    W = red.W_a.w[J["contra"][0]] - red.W_a.w[J["contra"][1]]
    ne = red.n_entrada
    return {"juego": juego, **{k: J[k] for k in ("nombre", "semilla", "pasos", "actos", "contra", "unidad", "mejor")}, "capas": ns, "n": N, "base": base, "sin": sin, "viva": [bool(x) for x in viva],
            "grupos": G, "empuja": [round(float(x), 4) for x in W[ne:ne + sum(ns)]], "camino": camino,
            "planos": [{**{k: P[k] for k in ("x", "y", "ex", "ey", "ax", "ay")}, "H": u8(p["H"]), "D": b64(p["D"].astype(np.float32))} for P, p in zip(J["planos"], planos)]}


def pagina() -> Path:
    """cortes.json: qué pierde cada juego al tapar una parte de lo que lee la acción (medido en el núcleo, una copia con esa sola prueba)."""
    d = json.loads((SALIDA / "neuronas.json").read_text())
    madre, base = (AQUI / "tomografo.html").read_text(), (AQUI / "tomografo_neuronas.html").read_text()
    for q in ("estilo", "comun"):
        base = base.replace(f"/*{q.upper()}*/", "".join(x.split(f"/*</{q}>*/")[0] for x in madre.split(f"/*<{q}>*/")[1:]))
    f = SALIDA / "neuronas.html"
    datos = json.dumps({"cortes": json.loads((SALIDA / "cortes.json").read_text()), "juegos": [d[j] for j in JUEGOS if j in d], "vidas": json.loads(q.read_text()) if (q := SALIDA / "vidas_sin.json").exists() else None}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    f.write_text(base.replace("/*DATOS*/null", datos))
    print(f, f"{f.stat().st_size / 1e6:.2f} MB", flush=True)
    return f


if __name__ == "__main__":
    f = SALIDA / "neuronas.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    for j in [x for x in sys.argv[1:] if not x.startswith("--")]:
        d[j] = estudiar(j)
        f.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    pagina()
