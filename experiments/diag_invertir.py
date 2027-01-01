"""Un gasto no es una pérdida (cerebro.py, invierte), sobre el candidato cu_ZL. Diseño: no confirma nada.

    python experiments/diag_invertir.py luz MUNDO[,..] BRAZO[,..] A-B      # reloj, NSW, QLD, VIC, SA; paga en el momento (caja)
    python experiments/diag_invertir.py dano MUNDO[,..] A-B                # de a pares contra cu_ZL: atrapar, pong, carro, montana, w4

Brazos: base (cu_ZL), invierte, y margen (cu_ZL cobrando la ganancia al vender: el techo de lo que puede dar distinguir). Las formas que no quedaron
(perdonar la pérdida si lo que espera sube, no cortar el camino, solo el premio, solo los fallos) están en el commit 06a93f26, y sus vidas en
results/invertir/luz.
"""
import json
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent / "reales")]
import diag_cuerpo as C  # noqa: E402,I001
import diag_luz as L  # noqa: E402
import exp_luz as X  # noqa: E402
import numpy as np  # noqa: E402
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402

K = C.V.X.CONDICIONES
PIEZAS = {"base": {}, "invierte": {"invierte": True}, "margen": {}}
K.update({f"inv_{k}": {**K["cu_ZL"], **v} for k, v in PIEZAS.items()})
SAL = Path(C.V.X.RAIZ) / "results" / "invertir"


def una(mundo: str, brazo: str, s: int) -> dict:
    q = "reloj" if mundo == "reloj" else "real"
    cuenta = "margen" if brazo == "margen" else "caja"
    r = nucleo.vidas([nucleo.pedido_bateria(L.mundo(q, mundo, cuenta), s, cerebro=dict(K[f"inv_{brazo}"]), registrar=True)])[0]
    m = B.repetir(L.mundo(q, mundo, cuenta), r["actos"])
    o = B.plan(m.c.precio[m.i0:], m.cfg.rinde)[0] / (m.t / B.DIA)
    a = X.adentro(m, r)
    return {"mundo": mundo, "brazo": brazo, "semilla": s, **X.medir(m), "optimo": o, "E_final": r["E_final"], "adentro": a, "invierte": r.get("invierte"),
            "horizonte": r.get("invierte", {}).get("gamma") if r.get("invierte") else None, "soltar": r["cuenta"]["soltar"]}


def luz(mundos: list[str], brazos: list[str], S) -> None:
    for m in mundos:
        for b in brazos:
            V = []
            for s in S:
                f = SAL / "luz" / m / b / f"s{s}.json"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps(una(m, b, s)))
                V.append(json.loads(f.read_text()))
            i = [v["invierte"] or {} for v in V]
            print(f"{m:5s} {b:9s} segunda mitad {np.round([v['por_dia_mitades'][1] for v in V], 1)} vida {np.mean([v['por_dia'] for v in V]):6.1f} óptimo {V[0]['optimo']:.0f} ciclos {np.mean([v['ciclos_por_dia'] for v in V]):.2f}"
                  f" vacía {np.mean([v['vacia'] for v in V]):.2f} E {np.mean([v['E_final'] for v in V]):.0f} gastos {[q.get('gastos') for q in i]} gamma {[q.get('gamma') and round(q['gamma'], 3) for q in i]}", flush=True)


def dano(mundos: list[str], S) -> None:
    """La misma medida de exp_conjunta.vida, con y sin la pieza, de a pares; al lado, en cuántas vidas creyó que algo era un gasto."""
    import exp_conjunta as J
    J.brazo = lambda b: dict(K[f"inv_{b}"])
    vida_, ult = nucleo.vida, {}

    def anota(*a, **k):
        r = vida_(*a, **k)
        ult.update(r.get("invierte") or {"gastos": 0, "volvio": 1.0})
        return r
    nucleo.vida = anota
    for m in mundos:
        V = {"base": [], "invierte": []}
        for s in S:
            for b in V:
                f = SAL / "dano" / m / b / f"s{s}.json"
                if not f.exists():
                    J.N.XF._guardar(f, {**J.vida(m, b, s), **({"gastos": ult["gastos"], "volvio": ult["volvio"]} if m != "w4" else {})})
                V[b].append(json.loads(f.read_text()))
        n = len(S)
        print(f"== {m}, {n} pares; idénticas: {sum(a == b for a, b in zip(*V.values()))}", flush=True)
        for q in V["base"][0]:
            a, b = (np.array([float(v[q]) for v in V[x]]) for x in V)
            d = b - a
            e = 1.96 * d.std(ddof=1) / n ** 0.5
            print(f"   {q:22s} {a.mean():9.4g} a {b.mean():9.4g}   {d.mean():+.3g} ± {e:.2g}{'   DEMOSTRADO' if abs(d.mean()) > e > 0 else ''}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "dano":
        a, b = map(int, sys.argv[3].split("-"))
        dano(sys.argv[2].split(","), range(a, b))
        sys.exit()
    a, b = map(int, sys.argv[4].split("-"))
    luz(sys.argv[2].split(","), sys.argv[3].split(","), range(a, b))
