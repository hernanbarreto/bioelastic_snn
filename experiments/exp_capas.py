"""¿Las capas pagan? Diagnóstico, pilotos y medición de la profundidad con aprendizaje local y en línea (README, «Lo que sigue» 19).

Bancos (bancos_capas.py), todos de una sola pasada y muestra por muestra: arbol (símbolos), cifras (imágenes) y habla (sonido). La red es
la de pila_capas.py, la del cerebro con las semillas apiladas. Criterios: experiments/capas_criterios.json.

  python experiments/exp_capas.py diag arbol                 crédito, saturación, dimensión y lo que se decodifica, por capa
  python experiments/exp_capas.py diag arbol abajo           lo mismo con cada capa anticipando a la de abajo
  python experiments/exp_capas.py piloto arbol               elige la tasa de cada condición, semillas 12000 a 12003
  python experiments/exp_capas.py direccion                  control: ¿es la dirección del error que baja, o su tamaño?
  python experiments/exp_capas.py fijar                      escribe las tasas elegidas en results/capas/tasas.json
  python experiments/exp_capas.py medir arbol 13000-13019    las condiciones con su tasa, en tandas de 5 semillas, con caché
  python experiments/exp_capas.py veredicto                  aplica los criterios
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bancos_capas import flujo  # noqa: E402
from pila_capas import Pila, dimension, estado_lateral, sonda  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
SAL = Path(os.environ.get("CAPAS_SALIDA", RAIZ / "results" / "capas"))
CRIT = Path(__file__).resolve().parent / "capas_criterios.json"
BANCOS = ("arbol", "cifras", "habla")
FORMA = dict(kp=0.0, columna=1.0, azar_ida=0.3)
ENTRADA = {"arbol": 32, "cifras": 196, "habla": 192}


def llenas(*n):
    return [("llena", k) for k in n]


def ancho_igual(banco, n_sin, clases=4):
    """Unidades de una sola oculta con las mismas sinapsis de ida."""
    return int(round(n_sin / (ENTRADA[banco] + clases)))


def ancho_vueltas(banco, n_sin, clases=4):
    """Lo mismo para una oculta con sinapsis laterales: n^2 + n (entrada + clases) = n_sin."""
    b = ENTRADA[banco] + clases
    return int(round((-b + np.sqrt(b * b + 4 * n_sin)) / 2))


def sinapsis(banco, anchos, clases=4):
    t = [ENTRADA[banco], *anchos, clases]
    return sum(a * b for a, b in zip(t, t[1:]))


def condiciones(banco):
    """Nombre -> (capas, argumentos). Todas con las sinapsis de ida de prof, salvo ancha_x4, el control de energía, y default."""
    P = (64, 64, 64)
    n = sinapsis(banco, P)
    c4 = next(k for k in range(80, 8, -1) if sinapsis(banco, (k,) * 4) <= n)
    v3 = next(k for k in range(80, 8, -1) if sinapsis(banco, (k,) * 3) + 3 * k * k <= n)
    lin = dict(entrada_lineal=banco != "arbol")
    return {
        "hoy_1": (llenas(ancho_igual(banco, n)), {}),                                 # la regla de hoy, ancha
        "hoy_3": (llenas(*P), {}),                                                   # la regla de hoy, con tres capas
        "ancha": (llenas(ancho_igual(banco, n)), dict(kp=0.0)),                       # el control: la vuelta que aprende, ancha
        "ancha_x4": (llenas(4 * ancho_igual(banco, n)), dict(kp=0.0)),                 # control de energía: 4 veces las sinapsis
        "prof": (llenas(*P), FORMA),                                                 # la forma
        "prof_4": (llenas(*(c4,) * 4), FORMA),
        # regla 11 de README 2.5: ¿hace falta cada parte de la forma?
        "sin_columna": (llenas(*P), dict(kp=0.0)),
        "sin_vuelta": (llenas(*P), dict(columna=1.0, azar_ida=0.3)),
        "vueltas": (llenas(ancho_vueltas(banco, n)), dict(FORMA, vueltas=4, quieta=0.1)),          # punto 2, solo
        "abajo": (llenas(*P), dict(FORMA, lectura="todas", relevo=0.0, abajo=0.1, **lin)),         # punto 3, solo
        "prof_abajo": (llenas(*P), dict(FORMA, abajo=0.1, **lin)),                      # 1 y 3
        "prof_vueltas": (llenas(*(v3,) * 3), dict(FORMA, vueltas=3, quieta=0.1)),        # 1 y 2
        "todo": (llenas(*(v3,) * 3), dict(FORMA, vueltas=3, quieta=0.1, abajo=0.1, **lin)),
        "hoy_1_vm": (llenas(ancho_igual(banco, n)), dict(modos=0.3)),                   # con la velocidad por modo del cerebro
        "ancha_vm": (llenas(ancho_igual(banco, n)), dict(kp=0.0, modos=0.3)),
        "prof_vm": (llenas(*P), dict(FORMA, modos=0.3)),
        "sin_columna_vm": (llenas(*P), dict(kp=0.0, modos=0.3)),
        "bp_1": (llenas(ancho_igual(banco, n)), dict(regla="bp")),
        "bp_3": (llenas(*P), dict(regla="bp", columna=1.0, azar_ida=0.3)),
    }


def correr(banco, capas, kw, etas, semillas, n, diag=False):
    """Un barrido apilado: una lista de resultados, uno por (tasa, semilla)."""
    kw = dict(kw)
    regla = kw.pop("regla", "h3c")
    comb = [(e, s) for e in etas for s in semillas]
    f = flujo(banco, [s for _, s in comb], n)
    p = Pila(f.entrada, capas, f.clases, [s for _, s in comb], regla, [e for e, _ in comb], **kw)
    t = time.time()
    ok, cred, marcas = [], [], set(np.linspace(0, n - 1, 41).astype(int)[1:].tolist())
    if os.environ.get("BIOELASTIC_NUCLEO") == "1":              # el mismo flujo en Rust, bit a bit
        from bioelastic.dendritas import nucleo_capas
        ok = nucleo_capas.vivir(p, f, marcas if diag else (), lambda i: cred.append(p.credito(f.X[:, :200], f.y[:, :200])))
    else:
        for i, (X, y) in enumerate(f.lotes(1)):
            ok.append(p.aprender(X, y)[:, 0])
            if diag and i in marcas:
                cred.append(p.credito(f.X[:, :200], f.y[:, :200]))
    ok = np.array(ok, float)
    Z, o, spk, vu = p.codigos(f.X[:, f.examen:])
    y = f.y[:, f.examen:]
    out, lat = [], estado_lateral(p)
    for j, (e, s) in enumerate(comb):
        r = dict(banco=banco, semilla=int(s), eta=e, regla=regla, capas=[c[1] for c in capas], n=n,
                 curva=[float(x) for x in ok[:, j].reshape(-1, n // 20).mean(1)] if n % 20 == 0 else [],
                 en_linea=float(ok[:, j].mean()), final=float(ok[-n // 5:, j].mean()),
                 examen=float((o[j].argmax(1) == y[j]).mean()), spikes=float(spk[j]), vueltas=float(vu[j]),
                 sinapsis=p.sinapsis(), sinapsis_de_aprender=p.sinapsis_de_aprender(), finito=bool(np.isfinite(o[j]).all()))
        r["saturada"] = [float(((z[j] > 0.95) | (z[j] < 0.05)).mean()) for z in Z]          # respuestas en un extremo, por oculta
        r["constante"] = [float((z[j].std(0) < 0.02).mean()) for z in Z]                    # unidades que no cambian: saturadas de verdad
        r["lateral"] = None if lat is None else lat[j]
        out.append(r)
    if diag:
        Ztr = p.codigos(f.X[:, :f.examen])[0]
        for j, r in enumerate(out):
            r["capa"] = []
            for l in range(p.L):
                a, b = Ztr[l][j], Z[l][j]
                r["capa"].append(dict(
                    credito=float(np.mean([c[j, l] for c in cred])), saturada=float(((b > 0.95) | (b < 0.05)).mean()),
                    constante=float((b.std(0) < 0.02).mean()), tasa=float(b.mean()), dimension=dimension(b),
                    # lo que se lee de la capa: cada nivel del árbol, de las hojas a la raíz (media de sus nodos)
                    lee=[float(np.mean([sonda(a, N[j, :f.examen, q], b, N[j, f.examen:, q]) for q in range(N.shape[2])]))
                         for N in f.nodos]))
    print(f"  {banco} {r['capas']} {regla} {time.time() - t:.0f} s", flush=True)
    return out


def _cache(ruta, hacer):
    ruta = SAL / ruta
    if ruta.exists():
        return json.loads(ruta.read_text())
    r = hacer()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    tmp.write_text(json.dumps(r))
    tmp.replace(ruta)
    return r


# ---------------------------------------------------------------------- diagnóstico
def diagnostico(banco, n=40000, semillas=(12000, 12001, 12002), abajo=False):
    """abajo: en lugar de la grilla de reglas y capas, tres capas con el punto 3 solo y sumado a la forma."""
    S = sinapsis(banco, (64, 64, 64))
    anchos = {1: (ancho_igual(banco, S),), 2: None, 3: (64, 64, 64), 4: None}
    for L in (2, 4):
        k = next(k for k in range(200, 8, -1) if sinapsis(banco, (k,) * L) <= S)
        anchos[L] = (k,) * L
    e = 0.03 if banco == "arbol" else 0.01
    casos = [(f"{nombre}_{L}", anchos[L], kw) for nombre, kw in (("azar", dict(regla="res")), ("hoy", {}), ("forma", FORMA),
                                                                 ("bp", dict(regla="bp"))) for L in (1, 2, 3, 4)]
    if abajo:
        ab = dict(FORMA, entrada_lineal=banco != "arbol")
        casos = [(f"abajo_solo_{w}", anchos[3], dict(ab, lectura="todas", relevo=0.0, abajo=w)) for w in (0.1, 1.0)]
        casos += [(f"forma_abajo_{w}", anchos[3], dict(ab, abajo=w)) for w in (0.1, 1.0)]
    filas = {}
    for nom, a, kw in casos:
        # hoy y bp con la mejor de dos tasas por acierto en línea al final: la baja favorece a las profundas y la alta a las anchas
        r = _cache(f"diag/{banco}_{nom}.json",
                   lambda a=a, kw=kw: correr(banco, llenas(*a), kw, (e, 3.3 * e), semillas, n, diag=True))
        q = len(semillas)
        filas[nom] = max((r[:q], r[q:]), key=lambda x: np.mean([v["final"] for v in x]))
    print(f"\n{banco}: {n} muestras, una pasada, lote 1, {len(semillas)} semillas")
    print("caso       capas              final examen spikes | por capa: crédito / saturada / constante / dimensión / lee por nivel")
    for nom, r in filas.items():
        m = lambda k: np.mean([v[k] for v in r])
        det = []
        for l in range(len(r[0]["capa"])):
            g = lambda k: np.mean([v["capa"][l][k] for v in r])
            lee = np.mean([v["capa"][l]["lee"] for v in r], 0)
            det.append(f"{g('credito'):.2f}/{g('saturada'):.2f}/{g('constante'):.2f}/{g('dimension'):.0f}/" + "-".join(f"{x:.2f}" for x in lee))
        print(f"{nom:10s} {str(r[0]['capas']):18s} {m('final'):.3f} {m('examen'):.3f} {m('spikes'):5.0f} | " + "  ".join(det))


# ---------------------------------------------------------------------- piloto y medición
def criterios():
    return json.loads(CRIT.read_text())


def _rango(t):
    a, b = (t.split("-") * 2)[:2]
    return list(range(int(a), int(b) + 1))


def piloto(banco):
    """La grilla de tasas, y hasta dos pasos hacia afuera si la mejor queda en el borde (regla fijada en los criterios)."""
    C = criterios()
    for nom, (capas, kw) in condiciones(banco).items():
        t, tasas = {}, list(C["piloto"]["tasas"][banco])
        for _ in range(3):
            for e in tasas:
                if e not in t:
                    r = _cache(f"piloto/{banco}_{nom}_{e}.json",
                               lambda e=e: correr(banco, capas, kw, (e,), _rango(C["piloto"]["semillas"]), C["muestras"]))
                    t[e] = np.mean([x["final"] if x["finito"] else 0.0 for x in r])
            m = max(t, key=t.get)
            if m == max(t):
                tasas = [float(f"{3.1623 * m:.1g}")]
            elif m == min(t):
                tasas = [float(f"{m / 3.1623:.1g}")]
            else:
                break


def direccion():
    """¿Dirección o tamaño? En arbol, semillas piloto: la forma, la vuelta fija al azar, y las dos mezclas (Pila, control)."""
    C = criterios()
    P = llenas(64, 64, 64)
    casos = {"aprende": FORMA, "direccion_sola": dict(FORMA, control="direccion"), "tamano_solo": dict(FORMA, control="tamano"),
             "fija": dict(columna=1.0, azar_ida=0.3)}
    T = {}
    for nom, kw in casos.items():
        t, tasas = T.setdefault(nom, {}), [0.01, 0.03, 0.1]
        for _ in range(3):                                         # la misma regla del borde que las piloto
            for e in tasas:
                if e not in t:
                    t[e] = [x["final"] for x in _cache(f"direccion/{nom}_{e}.json", lambda e=e: correr(
                        "arbol", P, kw, (e,), _rango(C["piloto"]["semillas"]), C["muestras"]))]
            m = max(t, key=lambda k: np.mean(t[k]))
            if m not in (min(t), max(t)):
                break
            tasas = [float(f"{m * (3.1623 if m == max(t) else 1 / 3.1623):.1g}")]
    for nom, t in T.items():
        e = max(t, key=lambda k: np.mean(t[k]))
        print(f"{nom:15s} tasa {e}: {np.mean(t[e]):.3f}  por semilla {np.round(t[e], 3)}  todas {({k: round(float(np.mean(v)), 3) for k, v in t.items()})}")


def elegidas():
    C = criterios()
    out = {}
    for b in BANCOS:
        for nom in condiciones(b):
            t = {}
            for p in (SAL / "piloto").glob(f"{b}_{nom}_[0-9.]*.json"):
                e = p.stem[len(f"{b}_{nom}_"):]
                if "_" not in e:
                    e = float(e)
                    t[e] = float(np.mean([r["final"] for r in json.loads(p.read_text())]))
            if t:
                out[f"{b}/{nom}"] = dict(eta=max(t, key=t.get), final=t, borde=max(t, key=t.get) in (min(t), max(t)))
    return out


def medir(banco, semillas):
    T = json.loads((SAL / "tasas.json").read_text())
    C = criterios()
    falta = [c for c in condiciones(banco) if f"{banco}/{c}" not in T]
    if falta:
        raise SystemExit(f"sin tasa elegida: {falta}")
    S = _rango(semillas)
    for i in range(0, len(S), 5):
        for nom, (capas, kw) in condiciones(banco).items():
            if nom in C["no_se_miden"]:
                continue
            g = S[i:i + 5]
            _cache(f"med/{banco}_{nom}_{g[0]}_{g[-1]}.json",
                   lambda: correr(banco, capas, kw, (T[f"{banco}/{nom}"]["eta"],), g, C["muestras"]))


def leer(banco):
    D = {}
    for p in sorted((SAL / "med").glob(f"{banco}_*.json")):
        nom = p.stem[len(banco) + 1:].rsplit("_", 2)[0]
        for r in json.loads(p.read_text()):
            D.setdefault(nom, {})[r["semilla"]] = r
    return D


def importa(a, c, rel=0.10):
    """Regla 9 de README 2.5: la pérdida de a contra c importa si es el 10 % del acierto o si la parte que falla crece la mitad."""
    return bool(c - a >= rel * c or (1.0 - a) >= 1.5 * (1.0 - c))


def medida_de(a, c, medida, techo):
    """La medida con la que se comparan dos condiciones: la de los criterios, o el acierto en línea de toda la vida si las dos llegan al
    techo, donde la primera ya no las separa. a y c: listas de resultados."""
    return "en_linea" if min(np.mean([r[medida] for r in x]) for x in (a, c)) >= techo else medida


def ic(d, conf):
    from scipy.stats import t
    d = np.asarray(d, float)
    h = t.ppf(0.5 + conf / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def veredicto():
    C = criterios()
    out = {}
    for b in BANCOS:
        D = leer(b)
        if not D:
            continue
        print(f"\n== {b}")
        for nom, r in D.items():
            v = list(r.values())
            print(f"  {nom:13s} n {len(v):3d} final {np.mean([x['final'] for x in v]):.3f} en línea {np.mean([x['en_linea'] for x in v]):.3f} "
                  f"examen {np.mean([x['examen'] for x in v]):.3f} spikes {np.mean([x['spikes'] for x in v]):5.0f} "
                  f"vueltas {np.mean([x['vueltas'] for x in v]):.1f} sinapsis {v[0]['sinapsis']}")
        for q in C["comparaciones"]:
            a, c = q["a"], q["contra"]
            if a not in D or c not in D:
                continue
            s = sorted(set(D[a]) & set(D[c]))
            q_ = medida_de([D[a][i] for i in s], [D[c][i] for i in s], C["medida"], C["techo"])
            x = np.array([[D[k][i][q_] for i in s] for k in (a, c)])
            m, lo, hi = ic(x[0] - x[1], C["confianza_por_mirada"])
            r = "gana" if lo > 0 else ("daña" if hi < 0 and importa(x[0].mean(), x[1].mean(), C["dano_relativo"]) else ("pierde menos del margen" if hi < 0 else "faltan vidas"))
            out[f"{b}: {a} - {c}"] = dict(n=len(s), dif=m, ic=[lo, hi], mejor=int((x[0] > x[1]).sum()), medida=q_, resultado=r)
            print(f"  {a} - {c}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}], mejor en {int((x[0] > x[1]).sum())} de {len(s)}: {r}{' (en línea)' if q_ == 'en_linea' else ''}")
    (SAL / "veredicto.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    q, *a = sys.argv[1:]
    if q == "diag":
        diagnostico(a[0], abajo="abajo" in a[1:])
    elif q == "piloto":
        for b in (a or BANCOS):
            piloto(b)
    elif q == "direccion":
        direccion()
    elif q == "fijar":
        E_ = elegidas()
        falta = [f"{b}/{c}" for b in BANCOS for c in condiciones(b) if len(E_.get(f"{b}/{c}", {}).get("final", {})) < 2]
        if falta:
            raise SystemExit(f"piloto incompleta, no se fija nada: {falta}")
        (SAL / "tasas.json").write_text(json.dumps(E_, indent=1))
        for k, v in E_.items():
            print(k, v["eta"], {e: round(x, 3) for e, x in v["final"].items()}, "BORDE" if v["borde"] else "")
    elif q == "medir":
        medir(*a)
    elif q == "veredicto":
        veredicto()
    else:
        raise SystemExit(__doc__)
