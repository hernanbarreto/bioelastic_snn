"""Banco de conjunciones de orden 2 (etapa 4, diagnóstico de necesidad 2), fuera del mundo.

Datos fijos: los ciclos de orden 2 del mundo W2 de necesidad 2 (ConfigMundo.ciclo_orden2 = 12,
ciclo_max_orden1 = 0.34; dos fuentes reales y una de ruido), generados por mundo.tabla_ciclo con la
semilla del banco. Cada paso, las dos fuentes reales avanzan un símbolo, como en el mundo; la
atención se queda en una fuente y cambia con probabilidad 0.05 por paso. La entrada es la misma
corriente sensorial que recibió el cerebro de necesidad 2 (17 líneas: fuente, símbolo actual,
símbolo anterior, recuerdo vacío y contexto), es decir, con el símbolo anterior y el actual
presentes a la vez: es el «oráculo» de memoria. El objetivo es el próximo símbolo de la fuente
atendida. Hay 24 contextos (2 fuentes x 12 pares del ciclo).

Aprendices (mismo tamaño: ocultas 32 y 32, salida de 4 clases):
  S      red de dos compartimentos en spikes, núcleo Rust por defecto (T 20), aprende siempre
  Sr     la misma, reservorio (sólo aprende la salida)
  burst  la misma regla en tasas (rate.RateNet, valor esperado)
  fa     alineamiento de feedback en tasas (límite lineal de la regla)
  bp     retropropagación en tasas (control positivo)
  fixed  reservorio en tasas

Medida: acierto en línea (predicción antes de aprender) por ventanas de 2 400 presentaciones (100
por contexto), hasta 48 000 (2 000 por contexto); presentaciones hasta la primera ventana >= 0.9.

Ronda 2 (criterios en results/mundo/banco_conjunciones/criterios_ronda2.json):
  sym    H3c en tasas: punto de trabajo simétrico (pb 0.5) y meseta lineal sin recorte en su
         régimen, p = clip(pb + amp h u), d = (p - pb) e / amp (amp 0.125, como la etapa 3)
  sig05  la regla de ráfagas en tasas con pb 0.5 y alpha 4 (ganancia unitaria en el régimen lineal)
  S_T<T>_c<n> / Sr_T<T>_c<n>   la red en spikes (o su reservorio) con presentaciones de T ms y n
         neuronas por clase en la salida (lado de la entrada: ruido de conteo)
  Sp_T<T>_c<n>_a<alpha>        la red en spikes con pb 0.5 y la pendiente alpha (lado de la regla:
         la variante simétrica llevada a spikes con el núcleo sin cambios)
Se registran los spikes por inferencia (la presentación sin plasticidad): el costo energético.

Uso: python experiments/exp_conjunciones.py calibrar | medir | veredicto | ronda2 <fase>
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.dendritas.net import DendriticNet, Params  # noqa: E402
from bioelastic.dendritas.rate import RateNet  # noqa: E402
from bioelastic.mundo import Mundo, config  # noqa: E402

SALIDA = RAIZ / "results" / "mundo" / "banco_conjunciones"
CRITERIOS = SALIDA / "criterios.json"
MUNDO_W2 = dict(capacidad=0, fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), ciclo_orden2=12,
                ciclo_max_orden1=0.34)
N_PRES = 48_000
SPK_POR_UNIDAD = 10.0        # tasas: eventos esperados por unidad con e = 1 (0.5 eventos/ms en 20 ms)
VENTANA = 2_400
APRENDICES = ("S", "Sr", "burst", "fa", "bp", "fixed")
GRILLA = {"S": [2e-3, 6e-3, 2e-2], "Sr": [2e-3, 6e-3, 2e-2], "burst": [0.01, 0.03, 0.1, 0.3],
          "fa": [0.01, 0.03, 0.1, 0.3], "bp": [0.01, 0.03, 0.1, 0.3], "fixed": [0.01, 0.03, 0.1, 0.3]}


def flujo(semilla: int, n: int = N_PRES):
    """(x, objetivo) de la fuente atendida; x con la disposición sensorial del cerebro (17 líneas)."""
    m = Mundo(config(**MUNDO_W2), semilla=semilla)
    rng = np.random.default_rng(semilla + 31)
    T = [m.tabla[0, 0], m.tabla[1, 0]]
    prev = [int(rng.integers(4)), int(rng.integers(4))]
    cur = [int(rng.integers(4)), int(rng.integers(4))]
    for _ in range(30):                       # entrar al ciclo
        for k in (0, 1):
            prev[k], cur[k] = cur[k], int(T[k][prev[k], cur[k]])
    k = 0
    X = np.zeros((n, 17), np.float32)
    Y = np.zeros(n, np.int64)
    for t in range(n):
        if rng.random() < 0.05:
            k = 1 - k
        X[t, k] = 1.0
        X[t, 3 + cur[k]] = 1.0
        X[t, 7 + prev[k]] = 1.0
        X[t, 15] = 1.0                        # contexto 0
        Y[t] = int(T[k][prev[k], cur[k]])
        for j in (0, 1):
            prev[j], cur[j] = cur[j], int(T[j][prev[j], cur[j]])
    return X, Y


class RateSym(RateNet):
    """H3c en tasas: pb 0.5 y meseta lineal p = clip(pb + amp h u), d = (p - pb) e / amp."""

    def __init__(self, sizes, eta, seed, amp=0.125):
        super().__init__(sizes, mode="burst", eta=eta, seed=seed, pb=0.5, alpha=4.0)
        self.amp = amp

    def deltas(self, e, target, mode=None):
        L, amp, pb = self.L, self.amp, self.pb
        d = [None] * (L + 1)
        h = self.gain * (1 - e[L])
        p = np.clip(pb + amp * h * self.g * (target - e[L]), 0.0, 1.0)
        d[L] = (p - pb) * e[L] / amp
        for l in range(L - 1, 0, -1):
            h = self.gain * (1 - e[l])
            p = np.clip(pb + amp * h * (self.Y[l] @ d[l + 1]), 0.0, 1.0)
            d[l] = (p - pb) * e[l] / amp
        return d


def spec_spikes(aprendiz: str):
    """(T, neuronas por clase, reservorio, pb, alpha) de un aprendiz en spikes."""
    if aprendiz in ("S", "Sr"):
        return 20, 4, aprendiz == "Sr", 0.3, 1.0
    partes = aprendiz.split("_")
    T, c = int(partes[1][1:]), int(partes[2][1:])
    if partes[0] in ("Sp", "Srp"):
        return T, c, partes[0] == "Srp", 0.5, float(partes[3][1:])
    return T, c, partes[0] == "Sr", 0.3, 1.0


def correr(aprendiz: str, semilla: int, eta: float, n: int = N_PRES) -> dict:
    X, Y = flujo(semilla, n)
    ok = np.zeros(n, np.int8)
    t0 = time.process_time()
    spikes = 0.0
    spk_inf = 0.0
    if aprendiz.startswith("S"):
        T, c, res, pb, alpha = spec_spikes(aprendiz)
        net = DendriticNet([17, 32, 32, 4 * c], 4, Params(T=T, eta=eta, eta_out=eta, pb=pb, alpha=alpha),
                           seed=20_000 + semilla, reservoir=res)
        for t in range(n):
            cnt = net.step(X[t], -1, learn=False)
            si = net.spikes()
            spikes += si
            spk_inf += si
            ok[t] = int(np.argmax(cnt + 1e-6 * np.arange(4)[::-1]) == Y[t]) if cnt.sum() > 0 else 0
            net.step(X[t], int(Y[t]), learn=True)
            spikes += net.spikes()
    else:
        if aprendiz == "sym":
            net = RateSym([17, 32, 32, 4], eta=eta, seed=20_000 + semilla)
        elif aprendiz == "sig05":
            net = RateNet([17, 32, 32, 4], mode="burst", eta=eta, seed=20_000 + semilla, pb=0.5, alpha=4.0)
        else:
            net = RateNet([17, 32, 32, 4], mode=aprendiz, eta=eta, seed=20_000 + semilla)
        tgt = np.eye(4, dtype=np.float32)
        k_spk = SPK_POR_UNIDAD * (1 + 3 * net.pb)        # spikes esperados (mismo conteo que net.spikes)
        for t in range(n):
            e = net.step(X[t], tgt[Y[t]])
            ok[t] = int(np.argmax(e[-1]) == Y[t])
            spk_inf += k_spk * float(sum(x.sum() for x in e[1:]))
    ventanas = ok[: n - n % VENTANA].reshape(-1, VENTANA).mean(1)
    llega = np.flatnonzero(ventanas >= 0.9)
    return {"aprendiz": aprendiz, "semilla": semilla, "eta": eta, "ventanas": ventanas.round(4).tolist(),
            "acierto_final": float(ventanas[-2:].mean()),
            "presentaciones_hasta_0.9": int((llega[0] + 1) * VENTANA) if len(llega) else None,
            "spikes_por_presentacion": spikes / (2 * n) if spikes else None,
            "spikes_por_inferencia": spk_inf / n if spk_inf else None,
            "cpu_s": time.process_time() - t0}


def _archivo(nombre):
    return SALIDA / f"{nombre}.json"


def _hecho(nombre):
    f = _archivo(nombre)
    return json.loads(f.read_text()) if f.exists() else None


def _guardar(nombre, d):
    SALIDA.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA / f"{nombre}.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, _archivo(nombre))


def calibrar(semillas=(100, 101)):
    """Por aprendiz, la tasa de la grilla con mayor acierto final medio en las semillas piloto."""
    elegidas = {}
    for a in APRENDICES:
        mejores = []
        for eta in GRILLA[a]:
            R = []
            for s in semillas:
                nom = f"cal_{a}_{eta:g}_s{s}"
                r = _hecho(nom)
                if r is None:
                    r = correr(a, s, eta)
                    _guardar(nom, r)
                    print(nom, "final %.3f" % r["acierto_final"], "llega", r["presentaciones_hasta_0.9"],
                          "cpu %.0f" % r["cpu_s"], flush=True)
                R.append(r["acierto_final"])
            mejores.append((float(np.mean(R)), eta))
        elegidas[a] = max(mejores)[1]
    _guardar("calibracion", {"semillas": list(semillas), "elegidas": elegidas})
    return elegidas


def medir():
    crit = json.loads(CRITERIOS.read_text())
    etas = crit["etas"]
    for s in crit["semillas_medicion"]:
        for a in APRENDICES:
            nom = f"med_{a}_s{s}"
            if _hecho(nom) is None:
                r = correr(a, s, etas[a])
                _guardar(nom, r)
                print(nom, "final %.3f" % r["acierto_final"], "llega", r["presentaciones_hasta_0.9"], flush=True)


def veredicto():
    from scipy import stats
    crit = json.loads(CRITERIOS.read_text())
    S = crit["semillas_medicion"]
    R = {a: [_hecho(f"med_{a}_s{s}") for s in S] for a in APRENDICES}
    out = {"por_aprendiz": {}, "contra_reservorio": {}}
    for a, L in R.items():
        f = np.array([r["acierto_final"] for r in L])
        llega = [r["presentaciones_hasta_0.9"] for r in L]
        out["por_aprendiz"][a] = {"acierto_final_media": float(f.mean()), "min": float(f.min()), "max": float(f.max()),
                                  "llegan_a_0.9_antes_de_48000": int(sum(x is not None for x in llega)),
                                  "presentaciones_hasta_0.9": llega}
    for a, base in (("S", "Sr"), ("burst", "fixed"), ("fa", "fixed"), ("bp", "fixed")):
        d = np.array([x["acierto_final"] - y["acierto_final"] for x, y in zip(R[a], R[base])])
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        out["contra_reservorio"][f"{a}-{base}"] = {"media": float(d.mean()), "ic95": [float(d.mean() - h), float(d.mean() + h)]}
    pasa = lambda a: out["por_aprendiz"][a]["llegan_a_0.9_antes_de_48000"] >= crit["minimo_semillas"]
    out["oraculo_S_cumple"] = pasa("S")
    out["cumplen"] = {a: pasa(a) for a in APRENDICES}
    _guardar("veredicto", out)
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ ronda 2
CRITERIOS2 = SALIDA / "criterios_ronda2.json"
CAL2 = "calibracion_ronda2"


def grilla2(a: str):
    if not a.startswith("S"):
        return [0.01, 0.03, 0.1, 0.3]
    T = spec_spikes(a)[0]
    if a.startswith(("Sp", "Srp")):
        return [round(e * 20 / T, 8) for e in (0.006, 0.02)]
    return [round(0.02 * 20 / T * m, 8) for m in (0.5, 1.0, 2.0)]


def calibrar2(aprendices, semillas=(100, 101)):
    cal = _hecho(CAL2) or {"semillas": list(semillas), "elegidas": {}, "medias": {}}
    for a in aprendices:
        medias = []
        for eta in grilla2(a):
            R = []
            for s_ in semillas:
                nom = f"cal2_{a}_{eta:g}_s{s_}"
                r = _hecho(nom)
                if r is None:
                    r = correr(a, s_, eta)
                    _guardar(nom, r)
                    print(nom, "final %.3f" % r["acierto_final"], "spk_inf", r["spikes_por_inferencia"],
                          "cpu %.0f" % r["cpu_s"], flush=True)
                R.append(r["acierto_final"])
            medias.append((float(np.mean(R)), eta))
        cal = _hecho(CAL2) or cal
        cal["elegidas"][a] = max(medias)[1]
        cal["medias"][a] = {f"{e:g}": m for m, e in medias}
        _guardar(CAL2, cal)
    return cal


def medir2(aprendices):
    crit = json.loads(CRITERIOS2.read_text())
    for s_ in crit["semillas_medicion"]:
        for a in aprendices:
            nom = f"med2_{a}_s{s_}"
            if _hecho(nom) is None:
                r = correr(a, s_, crit["etas"][a])
                _guardar(nom, r)
                print(nom, "final %.3f" % r["acierto_final"], "llega", r["presentaciones_hasta_0.9"],
                      "spk_inf", r["spikes_por_inferencia"], flush=True)


def resumen2(aprendices, semillas=range(10)):
    out = {}
    for a in aprendices:
        R = [_hecho(f"med2_{a}_s{s_}") for s_ in semillas]
        if any(r is None for r in R):
            continue
        f = np.array([r["acierto_final"] for r in R])
        si = [r.get("spikes_por_inferencia") for r in R]
        out[a] = {"acierto_final_media": float(f.mean()), "min": float(f.min()), "max": float(f.max()),
                  "llegan_a_0.9": int(sum(r["presentaciones_hasta_0.9"] is not None for r in R)),
                  "spikes_por_inferencia": float(np.mean(si)) if si[0] is not None else None,
                  "_finales": f.tolist()}
    return out


def reservorio_de(a: str):
    if a.startswith("Sp_"):
        return "Srp_" + a[3:]
    if a.startswith("S_"):
        return "Sr_" + a[2:]
    return "fixed"


def veredicto2():
    from scipy import stats
    crit = json.loads(CRITERIOS2.read_text())
    todos = crit["aprendices_medidos"]
    res = resumen2(todos)
    base = res[crit["costo_base"]]["spikes_por_inferencia"]
    out = {"resumen": {a: {k: v for k, v in r.items() if k != "_finales"} for a, r in res.items()},
           "costo_base_spikes_por_inferencia": base, "contra_reservorio": {}, "cumplen": {}}
    for a in todos:
        rb = reservorio_de(a)
        if a not in res or rb not in res or a == rb:
            continue
        d = np.array(res[a]["_finales"]) - np.array(res[rb]["_finales"])
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        ic = [float(d.mean() - h), float(d.mean() + h)]
        out["contra_reservorio"][f"{a}-{rb}"] = {"media": float(d.mean()), "ic95": ic}
        si = res[a]["spikes_por_inferencia"]
        costo = (si / base) if si else None
        out["cumplen"][a] = {"llega": res[a]["llegan_a_0.9"] >= crit["minimo_semillas"], "sobre_reservorio": ic[0] > 0,
                             "costo_relativo": costo,
                             "costo_ok": (costo is None) or costo <= crit["costo_max_relativo"]}
        out["cumplen"][a]["todo"] = all(v for k, v in out["cumplen"][a].items() if k != "costo_relativo")
    spikes_ok = [a for a, v in out["cumplen"].items() if a.startswith("S") and v["todo"]]
    out["alguna_version_en_spikes_cumple"] = bool(spikes_ok)
    out["versiones_en_spikes_que_cumplen"] = spikes_ok
    _guardar("veredicto_ronda2", out)
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ ronda 3
CRITERIOS3 = SALIDA / "criterios_ronda3.json"
CENSURA = N_PRES + VENTANA


def _pres(r):
    return r["presentaciones_hasta_0.9"] if r["presentaciones_hasta_0.9"] is not None else CENSURA


def elegir3(aprendiz: str, semillas=(100, 101)):
    """Regla de calibración de la ronda 3 (enmendada): mayor acierto final medio en los pilotos;
    empate dentro de 0.005, menos presentaciones hasta 0.9; después, menos spikes por inferencia."""
    filas = []
    for eta in grilla2(aprendiz):
        R = [_hecho(f"cal2_{aprendiz}_{eta:g}_s{s_}") for s_ in semillas]
        if any(r is None for r in R):
            return None
        filas.append((float(np.mean([r["acierto_final"] for r in R])), float(np.mean([_pres(r) for r in R])),
                      float(np.mean([r.get("spikes_por_inferencia") or 0.0 for r in R])), eta))
    mejor = max(f[0] for f in filas)
    cand = sorted([f for f in filas if f[0] >= mejor - 0.005], key=lambda f: (f[1], f[2]))
    f = cand[0]
    return {"eta": f[3], "acierto_piloto": f[0], "presentaciones_piloto": f[1]}


def veredicto3():
    from scipy import stats
    crit = json.loads(CRITERIOS3.read_text())
    S = crit["semillas_medicion"]
    R = {a: [_hecho(f"med3_{a}_s{s_}") for s_ in S] for a in crit["medidos"]}
    def ic(d):
        d = np.asarray(d, float)
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return [float(d.mean() - h), float(d.mean() + h)]
    out = {"por_candidato": {}, "contra_tasas": {}}
    for a, L in R.items():
        out["por_candidato"][a] = {
            "acierto_final": float(np.mean([r["acierto_final"] for r in L])),
            "llegan": int(sum(r["presentaciones_hasta_0.9"] is not None for r in L)),
            "presentaciones_hasta_0.9_media": float(np.mean([_pres(r) for r in L])),
            "presentaciones_por_semilla": [r["presentaciones_hasta_0.9"] for r in L],
            "spikes_por_inferencia": (float(np.mean([r["spikes_por_inferencia"] for r in L]))
                                      if L[0].get("spikes_por_inferencia") else None)}
    def compara(A, B):
        """+1 si A supera a B, -1 si B supera a A, 0 si empatan en los tres niveles."""
        niveles = []
        d = ic([x["acierto_final"] - y["acierto_final"] for x, y in zip(A, B)])
        niveles.append(("acierto_final", d, 1 if d[0] > 0 else (-1 if d[1] < 0 else 0)))
        la = np.array([x["presentaciones_hasta_0.9"] is not None for x in A])
        lb = np.array([x["presentaciones_hasta_0.9"] is not None for x in B])
        b_, c_ = int((la & ~lb).sum()), int((~la & lb).sum())
        p = float(stats.binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else 1.0
        niveles.append(("llegan", [b_, c_, p], (1 if b_ > c_ else -1) if p < 0.05 else 0))
        d = ic([_pres(x) - _pres(y) for x, y in zip(A, B)])
        niveles.append(("presentaciones", d, 1 if d[1] < 0 else (-1 if d[0] > 0 else 0)))
        sa = [x.get("spikes_por_inferencia") for x in A]
        sb = [y.get("spikes_por_inferencia") for y in B]
        if None not in sa and None not in sb:
            d = ic([x - y for x, y in zip(sa, sb)])
            niveles.append(("spikes_por_inferencia", d, 1 if d[1] < 0 else (-1 if d[0] > 0 else 0)))
        for nombre, val, v in niveles:
            if v != 0:
                return v, nombre, niveles
        return 0, "empate", niveles
    nombres = list(R)
    superado = {a: False for a in nombres}
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            v, nivel, niv = compara(R[a], R[b])
            out["contra_tasas"][f"{a} vs {b}"] = {"resultado": v, "decide": nivel,
                                                  "niveles": [[n, val] for n, val, _ in niv]}
            if v > 0:
                superado[b] = True
            elif v < 0:
                superado[a] = True
    invictos = [a for a in nombres if not superado[a]]
    pc = out["por_candidato"]
    invictos.sort(key=lambda a: (-pc[a]["acierto_final"], -pc[a]["llegan"], pc[a]["presentaciones_hasta_0.9_media"],
                                 pc[a]["spikes_por_inferencia"] or 0.0))
    out["invictos"] = invictos
    ganador = invictos[0] if invictos else None
    out["sustrato_ganador"] = ("tasas" if ganador == "sym" else "spikes") + f" ({ganador})"
    _guardar("veredicto_ronda3", out)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "ronda3":
        crit = json.loads(CRITERIOS3.read_text())
        if sys.argv[2] == "elegir":
            print(json.dumps({a: elegir3(a) for a in sys.argv[3].split(",")}, indent=1))
        elif sys.argv[2] == "medir":
            for s_ in crit["semillas_medicion"]:
                for a in sys.argv[3].split(","):
                    nom = f"med3_{a}_s{s_}"
                    if _hecho(nom) is None:
                        prev = _hecho(f"med2_{a}_s{s_}")
                        if prev is not None and prev["eta"] == crit["etas"][a] and prev.get("spikes_por_inferencia"):
                            r = prev                 # misma condición y tasa: se reutiliza la ronda 2
                        else:
                            r = correr(a, s_, crit["etas"][a])
                        _guardar(nom, r)
                        print(nom, "final %.3f" % r["acierto_final"], "llega", r["presentaciones_hasta_0.9"], flush=True)
        elif sys.argv[2] == "veredicto":
            veredicto3()
        sys.exit(0)
    if sys.argv[1] == "ronda2":
        fase, lista = sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else []
        if fase == "calibrar":
            print(json.dumps(calibrar2(lista)["elegidas"], indent=1))
        elif fase == "medir":
            medir2(lista)
        elif fase == "resumen":
            print(json.dumps(resumen2(lista), indent=1))
        elif fase == "veredicto":
            veredicto2()
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "calibrar":
        print(calibrar())
    elif cmd == "medir":
        medir()
    elif cmd == "veredicto":
        veredicto()
    else:
        raise SystemExit(__doc__)
