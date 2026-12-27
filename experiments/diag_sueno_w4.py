"""Diagnóstico de la caída de anticipación con el sueño en W4 (README 6.18 y 6.23).

En 6.18, con el sueño de presión por error (umbral 30, r 0.5), la anticipación bajó 0.039 en W4,
también tras las estaciones que vuelven. Hipótesis que este script separa, en semillas piloto:

  (t) costo de tiempo: dormida, la red no percibe y su predicción queda congelada; el mundo cuenta
      esas predicciones viejas en la anticipación. Se mide la fracción de predicciones hechas
      dormida y su acierto, y la anticipación solo con las despiertas.
  (c) contenido del repaso: cada sueño cambia la red; se mide el acierto de la red en las entradas
      reales del mundo vigente (los 12 pares del ciclo de cada fuente que paga, en la estación
      vigente) antes y después de cada sueño, y lo mismo en la otra estación si ya existe. El mismo
      sueño se repite, sobre copias de la red al dormirse, con otros contenidos:
        tal_cual     el repaso del sueño (control: reproduce el sueño real);
        validos      las muestras generadas, proyectadas a un código válido por grupo sensorial
                     (el máximo de cada grupo en 1, el resto en 0; recuerdo en 0);
        solo_contexto  solo las asambleas del contexto vigente del hipocampo;
        sin_vm       la traza sin la velocidad por modo (solo si hay modos);
        oraculo      entradas reales del mundo vigente con su símbolo siguiente (cota: repasar lo
                     que es verdad hoy).
  (m) la velocidad por modo durante el repaso: la variante sin_vm.

Uso: python experiments/diag_sueno_w4.py <cond> <semillas>   (cond: su, el sueño de 6.18 con el
     default lo; vsu, el mismo sueño con el default vigente, con la velocidad por modo)
     python experiments/diag_sueno_w4.py resumen <cond> <semillas>
Resultados en results/mundo/necesidad_sn/diag/.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import experiments.exp_necesidad as en  # noqa: E402

SALIDA = RAIZ / "results" / "mundo" / "necesidad_sn" / "diag"
VARIANTES = ("tal_cual", "validos", "solo_contexto", "sin_vm", "oraculo")
# grupos de la corriente sensorial (indices_sentidos con K = 3): fuente, símbolo, anterior, recuerdo,
# contexto
GRUPOS = ((0, 3), (3, 7), (7, 11), (11, 15), (15, 17))


def diseno_diag() -> dict:
    """W4 y el default vigente (criterios_necesidad_vm.json) con el sueño de 6.18
    (criterios_necesidad_su.json)."""
    vm = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_vm.json").read_text())["diseno"]
    su = json.loads((RAIZ / "results" / "mundo" / "criterios_necesidad_su.json").read_text())["diseno"]
    d = json.loads(json.dumps(vm))
    d["sueno"] = su["sueno"]
    return d


en.CONDICIONES.setdefault("vsu", ("completa", "alostatica_informacion",
                                  {"periodo_critico": "crianza", "salida": "logodds", "eta": "eta_modos",
                                   "modos": "eps_modos", "sueno": "sueno_mundo"}))


def ciclo(T: np.ndarray) -> list[tuple[int, int]]:
    """Los pares (anterior, actual) del atractor de la regla T."""
    p, c = 0, 0
    for _ in range(40):
        p, c = c, int(T[p, c])
    pares = []
    for _ in range(12):
        pares.append((p, c))
        p, c = c, int(T[p, c])
    return pares


def entradas_mundo(m, ctx: int):
    """Entradas sensoriales reales (17 líneas) de las fuentes que pagan en la estación ctx, con su
    símbolo siguiente."""
    X, y = [], []
    for k in range(m.cfg.K):
        if m.rol[k] != "real":
            continue
        for (p, c) in ciclo(m.tabla[k, ctx]):
            x = np.zeros(17, np.float32)
            x[k] = 1.0
            x[3 + c] = 1.0
            x[7 + p] = 1.0
            x[15 + ctx] = 1.0
            X.append(x)
            y.append(int(m.tabla[k, ctx, p, c]))
    return np.array(X), np.array(y)


def acierto(red, X, y) -> float:
    return float(np.mean([int(np.argmax(red.red.forward(x)[-1])) == t for x, t in zip(X, y)]))


def _dormir(cer, variante: str, m):
    """Completa el sueño pendiente de una copia del cerebro con el contenido de la variante."""
    hip = cer.hip
    gen0 = hip.generar
    if variante == "validos":
        def gen(n):
            g = gen0(n)
            if g is None:
                return None
            X, y = g
            Z = np.zeros_like(X)
            for (a, b) in GRUPOS:
                if (a, b) == (11, 15):
                    continue
                j = np.argmax(X[:, a:b], 1)
                Z[np.arange(len(X)), a + j] = 1.0
            return Z, y
        hip.generar = gen
    elif variante == "solo_contexto":
        mad0 = hip.maduras
        hip.maduras = lambda: [a for a in mad0() if a.contexto == hip.contexto] or mad0()
    elif variante == "sin_vm":
        if cer.vm is None:
            return False
        cer.vm = None
    elif variante == "oraculo":
        Xo, yo = entradas_mundo(m, m.contexto)
        rng = np.random.default_rng(0)

        def gen(n):
            j = rng.integers(len(yo), size=n)
            hip._ultimo = None
            return Xo[j].astype(np.float64), yo[j]
        hip.generar = gen
    while cer.pendientes > 0:
        cer._dormir_paso()
    return True


class Observador:
    def __init__(self, i: int):
        self.i = i
        self.k = None
        self.dormia = False
        self.pred = []            # (dormida, acierto) en las fuentes reales
        self.suenos = []
        self._ini = None

    def __call__(self, t, ag, m):
        cer = ag.red
        if self.k is not None and m.rol[self.k] == "real" and self.i in m.agentes:
            ok = int(np.argmax(ag._pred) == m.simbolo[self.k])
            self.pred.append((int(cer.pendientes > 0), ok))
        dormida = cer.pendientes > 0
        if dormida and not self.dormia:
            # al dormirse: el sueño pendiente aún no empezó. Acierto en el mundo vigente y en la otra
            # estación; las variantes, sobre copias
            X, y = entradas_mundo(m, m.contexto)
            otra = 1 - m.contexto
            Xo, yo = entradas_mundo(m, otra) if otra in m.estaciones_vistas else (None, None)
            fila = {"t": t, "contexto": int(m.contexto), "repasos": int(cer.pendientes),
                    "asambleas": len(cer.hip.maduras()),
                    "asambleas_contexto": sum(a.contexto == cer.hip.contexto for a in cer.hip.maduras()),
                    "antes": acierto(cer, X, y), "antes_otra": acierto(cer, Xo, yo) if Xo is not None else None}
            for v in VARIANTES:
                c2 = copy.deepcopy(cer)
                if _dormir(c2, v, m):
                    fila[v] = acierto(c2, X, y) - fila["antes"]
                    fila[v + "_otra"] = acierto(c2, Xo, yo) - fila["antes_otra"] if Xo is not None else None
            # contexto de las líneas de estación de lo que genera el hipocampo (mezcla de estaciones)
            g = copy.deepcopy(cer.hip).generar(200)
            if g is not None:
                C = g[0][:, 15:17]
                fila["gen_ctx_mezcla"] = float(np.mean(np.min(C, 1) > 0.2))
                fila["gen_valido"] = float(np.mean([all(abs(row[a:b].sum() - 1) < 0.2 for (a, b) in
                                                        ((0, 3), (3, 7), (7, 11), (15, 17))) for row in g[0]]))
            self._ini = (fila, X, y, Xo, yo)
        if self.dormia and not dormida and self._ini is not None:
            fila, X, y, Xo, yo = self._ini
            fila["real"] = acierto(cer, X, y) - fila["antes"]
            fila["real_otra"] = acierto(cer, Xo, yo) - fila["antes_otra"] if Xo is not None else None
            self.suenos.append(fila)
            self._ini = None
        self.dormia = dormida
        if self.i in m.agentes:
            self.k = m.agentes[self.i].fuente


def correr(cond: str, semillas):
    SALIDA.mkdir(parents=True, exist_ok=True)
    d = diseno_diag()
    for s in semillas:
        f = SALIDA / f"diag_{cond}_s{s}.json"
        if f.exists():
            continue
        ob = Observador(1)
        # el agente del cerebro es el primero que agrega el mundo; su id se fija al primer paso
        r = None

        def obs(t, ag, m, ob=ob):
            if t == 1:
                ob.i = next(iter(m.agentes))
            ob(t, ag, m)
        r = en.vida(cond, s, d, observador=obs)
        P = np.array(ob.pred) if ob.pred else np.zeros((0, 2))
        out = {"cond": cond, "semilla": s, "vida": r["vida"], "anticipacion": r["pred_real_acierto"],
               "pred_n": int(len(P)), "pred_dormida": int(P[:, 0].sum()) if len(P) else 0,
               "acierto_dormida": float(P[P[:, 0] == 1, 1].mean()) if len(P) and P[:, 0].any() else None,
               "acierto_despierta": float(P[P[:, 0] == 0, 1].mean()) if len(P) else None,
               "acierto_todas": float(P[:, 1].mean()) if len(P) else None,
               "acierto_por_tipo": r["acierto_por_tipo"], "suenos": ob.suenos,
               "fraccion_dormido": r.get("fraccion_dormido"), "cpu_s": r["cpu_s"]}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, default=float))
        os.replace(tmp, f)
        print(cond, s, "vida", r["vida"], "antic %.3f" % r["pred_real_acierto"], "suenos", len(ob.suenos),
              flush=True)


def resumen(cond: str, semillas):
    R = [json.loads((SALIDA / f"diag_{cond}_s{s}.json").read_text()) for s in semillas
         if (SALIDA / f"diag_{cond}_s{s}.json").exists()]
    out = {"cond": cond, "n": len(R)}
    for k in ("anticipacion", "acierto_despierta", "acierto_dormida", "acierto_todas"):
        v = [r[k] for r in R if r[k] is not None]
        out[k] = float(np.mean(v)) if v else None
    out["fraccion_pred_dormida"] = float(np.mean([r["pred_dormida"] / max(r["pred_n"], 1) for r in R]))
    S = [x for r in R for x in r["suenos"]]
    out["suenos"] = len(S)
    for v in ("real",) + VARIANTES:
        for suf in ("", "_otra"):
            x = [s[v + suf] for s in S if s.get(v + suf) is not None]
            if x:
                x = np.array(x, float)
                out[f"delta_{v}{suf}"] = [float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None,
                                          len(x)]
    for k in ("gen_ctx_mezcla", "gen_valido", "antes", "asambleas", "asambleas_contexto"):
        x = [s[k] for s in S if s.get(k) is not None]
        out[k] = float(np.mean(x)) if x else None
    print(json.dumps(out, indent=1))
    (SALIDA / f"resumen_{cond}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    if sys.argv[1] == "resumen":
        resumen(sys.argv[2], en._semillas(sys.argv[3]))
    else:
        correr(sys.argv[1], en._semillas(sys.argv[2]))
