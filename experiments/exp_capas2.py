"""Capas, segunda tanda: tamaño (4 a 6 capas más anchas y flujo más largo), tiempo (anticipar lo que viene de la capa de abajo) y CIFAR a
igual capacidad. Mismas piezas que exp_capas.py. Criterios: capas_tamano_criterios.json, capas_tiempo_criterios.json, capas_cifar_criterios.json.

  python experiments/exp_capas2.py costo tamano            microsegundos por muestra de cada condición y total estimado
  python experiments/exp_capas2.py piloto tamano [banco]   elige los ajustes; retoma de la caché
  python experiments/exp_capas2.py fijar tamano            escribe los ajustes elegidos; se niega si la piloto está incompleta
  python experiments/exp_capas2.py medir tamano [banco]
  python experiments/exp_capas2.py veredicto tamano        (lo mismo con tiempo y con cifar)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bancos_capas import FlujoArbol, FlujoPercibido, FlujoVentanas, flujo  # noqa: E402
from exp_capas import FORMA, SAL, _cache, _rango, ic, importa, llenas, medida_de  # noqa: E402
from pila_capas import Pila  # noqa: E402

AQUI = Path(__file__).resolve().parent


def criterios(q):
    return json.loads((AQUI / f"capas_{q}_criterios.json").read_text())


# ---------------------------------------------------------------------- tamaño
ENT = {"arbol4": 64, "cifras8": 392, "habla8": 384}


def _sin(banco, anchos):
    t = [ENT[banco], *anchos, 4]
    return sum(a * b for a, b in zip(t, t[1:]))


def _ancha(banco, anchos):
    return llenas(int(round(_sin(banco, anchos) / (ENT[banco] + 4))))


def cond_tamano(banco):
    out = {}
    for L, n in ((4, 64), (6, 64), (4, 128), (6, 128)):
        a = (n,) * L
        out[f"p{L}x{n}"] = (llenas(*a), FORMA)
        out[f"ancha_{L}x{n}"] = (_ancha(banco, a), dict(kp=0.0))
    for L, n in ((4, 128), (6, 128)):
        k = next(k for k in range(600, 8, -1) if _sin(banco, (k,) * 3) <= _sin(banco, (n,) * L))
        out[f"p3_{L}x{n}"] = (llenas(*(k,) * 3), FORMA)              # tres capas con las mismas sinapsis: ¿pagan la cuarta y la sexta?
    for L in (4, 6):                                                     # regla 11: ¿hace falta nacer en columna con más capas?
        out[f"sin_columna_{L}x128"] = (llenas(*(128,) * L), dict(kp=0.0))
    for x in ("p4x128", "p3_4x128", "ancha_4x128"):                       # con la velocidad por modo del cerebro vigente
        out[f"{x}_vm"] = (out[x][0], dict(out[x][1], modos=0.3))
    out["bp_4x128"] = (llenas(*(128,) * 4), dict(regla="bp", columna=1.0, azar_ida=0.3))
    out["bp_ancha_4x128"] = (_ancha(banco, (128,) * 4), dict(regla="bp"))
    return out


# ---------------------------------------------------------------------- tiempo
def cond_tiempo(banco):
    """La condición lleva cómo anticipa; el peso y la tasa salen de la piloto."""
    return {"prof": {}, "propia": dict(blanco="propia"), "estado": dict(blanco="estado"), "barajado": dict(blanco="barajado"),
            "prof_todas": dict(fraccion=1.0), "propia_todas": dict(fraccion=1.0, blanco="propia")}


# ---------------------------------------------------------------------- cifar
LOCALES = {"tres": [("local", 8, 4, 16), ("local", 3, 2, 64), ("local", 3, 1, 256)], "ancha": [("local", 8, 4, 78)],
           "chica": [("local", 8, 4, 16)]}


def cond_cifar(banco):
    r = {"bp": dict(regla="bp"), "vuelta": dict(kp=0.0), "fija": {}}
    return {f"{a}_{q}": (LOCALES[a], kw) for q, kw in r.items() for a in LOCALES}


# ---------------------------------------------------------------------- niveles: ¿cuándo conviene agregar una capa?
def cond_niveles(banco):
    """De 1 a 5 ocultas iguales con las mismas sinapsis de ida que tres de 96, con la velocidad por modo del cerebro."""
    ent = 4 * 2 ** int(banco[-1])
    cuenta = lambda a: sum(x * y for x, y in zip([ent, *a, 4], [*a, 4]))
    tope, out = cuenta((96,) * 3), {}
    for L in range(1, 6):
        k = max((k for k in range(8, 3000) if cuenta((k,) * L) <= tope))
        out[f"L{L}"] = (llenas(*(k,) * L), dict(FORMA if L > 1 else dict(kp=0.0), modos=0.3))
    return out


CONDICIONES = {"niveles": cond_niveles, "tamano": cond_tamano, "tiempo": cond_tiempo, "cifar": cond_cifar}


def abrir(q, banco, sem, n, fraccion):
    """(flujo, lote)"""
    if banco.startswith("arbol"):
        return FlujoArbol(sem, n, int(banco[-1])), 1
    if banco in ("cifras8", "habla8"):
        return FlujoPercibido(banco[:-1], sem, n, 3), 1
    if banco == "ventanas":
        return FlujoVentanas(sem, None, fraccion), 1
    if q == "cifar":
        return (flujo("cifar", sem, 45000), 10) if banco == "una" else (flujo("cifar", sem, 10000, pasadas=20, vistas=True), 10)
    return flujo(banco, sem, n), 1


def correr(q, banco, nombre, aj, semillas, n, tope=None):
    """Una condición con un ajuste (tasa y, si anticipa, peso), con las semillas apiladas."""
    sem = list(semillas)
    fr, regla = 1.0, "h3c"
    if q == "tiempo":
        kw = dict(cond_tiempo(banco)[nombre])
        fr = kw.pop("fraccion", criterios(q)["fraccion"])
        capas, kw = llenas(64, 64, 64), {**FORMA, **kw, **({"siguiente": aj["peso"]} if "blanco" in kw else {})}
    else:
        capas, kw = CONDICIONES[q](banco)[nombre]
        kw = dict(kw)
        regla = kw.pop("regla", "h3c")
    f, B = abrir(q, banco, sem, n, fr)
    p = Pila(f.entrada, capas, f.clases, sem, regla, aj["eta"], **kw)
    z = [np.random.default_rng([int(s), 89]) for s in sem]
    ok, t = [], time.process_time()
    en_rust = os.environ.get("BIOELASTIC_NUCLEO") == "1" and not tope      # el mismo flujo, bit a bit
    if en_rust:
        from bioelastic.dendritas import nucleo_capas
        llega = np.stack([a.random(f.n) < fr for a in z]) if q == "tiempo" and banco != "ventanas" else None
        ok = nucleo_capas.vivir(p, f, llega=llega, **({"lote": B} if B > 1 else {})).astype(float)
        ok = ok.reshape(-1, B, len(sem)).mean(1)
    for i, l in enumerate(() if en_rust else f.lotes(B)):
        if q == "tiempo":
            X, y, sigue = l[:3]
            llega = l[3] if len(l) > 3 else np.array([[a.random() < fr] for a in z])
            ok.append(p.aprender(X, y, llega, sigue).mean(1))
        else:
            ok.append(p.aprender(*l).mean(1))
        if tope and i >= tope:
            return (time.process_time() - t) / ((i + 1) * B * len(sem)) * 1e6
    ok = np.array(ok, float)
    m = len(ok)
    Xe, ye = (f.X[f.examen:], np.broadcast_to(f.y[f.examen:], (len(sem), len(f.y) - f.examen))) if f.X.ndim == 2 else \
        (f.X[:, f.examen:], f.y[:, f.examen:])
    Z, o, spk, _ = p.codigos(Xe)
    return [dict(banco=banco, semilla=int(s), **aj, capas=[c[1:] for c in capas], n=m * B, sinapsis=p.sinapsis(),
                 curva=[float(x.mean()) for x in np.array_split(ok[:, j], 20)], final=float(ok[-(m // 5):, j].mean()),
                 saturada=[float(((x[j] > 0.95) | (x[j] < 0.05)).mean()) for x in Z],
                 constante=[float((x[j].std(0) < 0.02).mean()) for x in Z], en_linea=float(ok[:, j].mean()), examen=float((o[j].argmax(1) == ye[j]).mean()), spikes=float(spk[j]),
                 finito=bool(np.isfinite(o[j]).all())) for j, s in enumerate(sem)]


def _nom(aj):
    return "_".join(f"{k}{v:g}" for k, v in sorted(aj.items()))


def _media(R, medida):
    return float(np.mean([r[medida] if r["finito"] else 0.0 for r in R]))


def piloto(q, banco, solo_leer=False):
    """Devuelve {condición: (mejor ajuste, {ajuste: medida})}. La tasa se extiende hasta dos pasos si la mejor queda en el borde. Con
    solo_leer, None donde falte algo."""
    C = criterios(q)
    G, sem = C["piloto"], _rango(C["piloto"]["semillas"])
    out = {}
    for nom in CONDICIONES[q](banco):
        pesos = G["pesos"] if q == "tiempo" and "blanco" in cond_tiempo(banco)[nom] else [None]
        t, falta = {}, False
        for w in pesos:
            tasas, v = list(G["tasas"][banco]), {}
            for _ in range(3):
                for e in tasas:
                    if e in v:
                        continue
                    aj = dict(eta=e) if w is None else dict(eta=e, peso=w)
                    ruta = f"{q}/piloto/{banco}_{nom}_{_nom(aj)}.json"
                    if solo_leer and not (SAL / ruta).exists():
                        falta = True
                        v[e] = -1.0
                        continue
                    R = _cache(ruta, lambda aj=aj: correr(q, banco, nom, aj, sem, C.get("muestras")))
                    v[e] = _media(R, C["medida"])
                    t[json.dumps(aj)] = v[e]
                m = max(v, key=v.get)
                if m not in (max(v), min(v)) or falta:
                    break
                tasas = [float(f"{m * (3.1623 if m == max(v) else 1 / 3.1623):.1g}")]
        out[nom] = None if falta else (json.loads(max(t, key=t.get)), t)
    return out


def fijar(q):
    C = criterios(q)
    P = {b: piloto(q, b, solo_leer=True) for b in C["bancos"]}
    falta = [f"{b}/{c}" for b in P for c, v in P[b].items() if v is None]
    if falta:
        raise SystemExit(f"piloto incompleta, no se fija nada: {falta}")
    A = {b: {c: v[0] for c, v in P[b].items()} for b in P}
    if q == "tiempo":
        # un solo peso para todos los bancos: el de mayor media sobre los bancos con la consecuencia escasa, cada uno con su mejor tasa
        for c in ("propia", "estado", "barajado", "propia_todas"):
            v = {w: np.mean([max(x for a, x in P[b][c][1].items() if json.loads(a)["peso"] == w) for b in C["bancos_del_peso"]])
                 for w in C["piloto"]["pesos"]}
            w = max(v, key=v.get)
            for b in P:
                A[b][c] = max((json.loads(a) for a in P[b][c][1] if json.loads(a)["peso"] == w), key=lambda a, b=b: P[b][c][1][json.dumps(a)])
    (SAL / q / "ajustes.json").write_text(json.dumps(A, indent=1))
    print(json.dumps(A, indent=1))


def medir(q, banco):
    C = criterios(q)
    A = json.loads((SAL / q / "ajustes.json").read_text())[banco]
    S = _rango(C["medicion"]["semillas"])
    for i in range(0, len(S), 5):
        g = S[i:i + 5]
        for nom in CONDICIONES[q](banco):
            _cache(f"{q}/med/{banco}_{nom}_{g[0]}_{g[-1]}.json", lambda: correr(q, banco, nom, A[nom], g, C.get("muestras")))


def veredicto(q):
    C, out = criterios(q), {}
    for b in C["bancos"]:
        D = {}
        for p in sorted((SAL / q / "med").glob(f"{b}_*.json")):
            nom = p.stem[len(b) + 1:].rsplit("_", 2)[0]
            if nom in CONDICIONES[q](b):
                for r in json.loads(p.read_text()):
                    D.setdefault(nom, {})[r["semilla"]] = r
        if not D:
            continue
        print(f"\n== {b}")
        for nom, r in D.items():
            m = lambda k: np.mean([x[k] for x in r.values()])
            print(f"  {nom:15s} n {len(r):3d} final {m('final'):.3f} examen {m('examen'):.3f} spikes {m('spikes'):6.0f}")
        for c in C["comparaciones"]:
            if c["a"] in D and c["contra"] in D and b in c.get("bancos", C["bancos"]):
                s = sorted(set(D[c["a"]]) & set(D[c["contra"]]))
                q_ = medida_de([D[c["a"]][i] for i in s], [D[c["contra"]][i] for i in s], C["medida"], C["techo"])
                x, y = (np.array([D[k][i][q_] for i in s]) for k in (c["a"], c["contra"]))
                d, lo, hi = ic(x - y, C["confianza_por_mirada"])
                r = "gana" if lo > 0 else "faltan vidas" if hi >= 0 else "daña" if importa(x.mean(), y.mean(), C["dano_relativo"]) else "pierde menos del margen"
                out[f"{b}: {c['a']} - {c['contra']}"] = dict(n=len(s), dif=d, ic=[lo, hi], medida=q_, resultado=r)
                print(f"  {c['a']} - {c['contra']}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}], mejor en {int((x > y).sum())} de {len(s)}: {r}")
    (SAL / q / "veredicto.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


def mejor_por_nivel():
    """Por cantidad de niveles del problema: el acierto de cada profundidad, la mejor, y si la siguiente a la mejor paga."""
    for b in criterios("niveles")["bancos"]:
        D = {}
        for p in (SAL / "niveles" / "med").glob(f"{b}_*.json"):
            for x in json.loads(p.read_text()):
                D.setdefault(p.stem.split("_")[1], {})[x["semilla"]] = x
        if D:
            print(b, {L: (round(float(np.mean([x["final"] for x in v.values()])), 3), round(float(np.mean([x["en_linea"] for x in v.values()])), 3))
                      for L, v in sorted(D.items())})


def costo(q):
    C = criterios(q)
    tot = 0.0
    for b in C["bancos"]:
        n = {"ventanas": 27000, "una": 45000, "muchas": 200000}.get(b, C.get("muestras"))
        for nom in CONDICIONES[q](b):
            us = correr(q, b, nom, dict(eta=0.01, peso=0.1) if q == "tiempo" else dict(eta=0.01), range(12000, 12003), 3000, tope=60)
            k = len(C["piloto"]["pesos"]) if q == "tiempo" and "blanco" in cond_tiempo(b)[nom] else 1
            vidas = 2.5 * k * len(_rango(C["piloto"]["semillas"])) + len(_rango(C["medicion"]["semillas"]))
            tot += us * 1e-6 * n * vidas / 3600
            print(f"{b:13s} {nom:15s} {us:7.0f} us por muestra y semilla, {us * 1e-6 * n / 60:5.1f} min por vida", flush=True)
    print(f"total, piloto y medición: {tot:.1f} h de un procesador")


if __name__ == "__main__":
    que, q, *b = sys.argv[1:]
    if que in ("piloto", "medir"):
        for x in (b or criterios(q)["bancos"]):
            {"piloto": piloto, "medir": medir}[que](q, x)
    else:
        {"fijar": fijar, "veredicto": veredicto, "costo": costo}[que](q)
        if q == "niveles" and que == "veredicto":
            mejor_por_nivel()
