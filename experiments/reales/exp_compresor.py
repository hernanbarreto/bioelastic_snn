"""El compresor de un tren del metro de Oporto (bioelastic/mundo/compresor.py): la red, los comparadores y qué pasa adentro.

    python experiments/reales/exp_compresor.py reglas                       # lo que no aprende
    python experiments/reales/exp_compresor.py correr QUIEN[,..] A-B        # red (sin argumentos), azar, ac; una vida por archivo; retoma
    python experiments/reales/exp_compresor.py tabla

no_para_90 se agregó después de ver que no_para, con la mitad, avisaba de más: es una vara ajustada mirando, y juega en contra de la red.
Resultados: results/reales/compresor/<quien>/s<semilla>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import compresor as P  # noqa: E402
from bioelastic.mundo import juegos  # noqa: E402
from bioelastic.mundo.rl_juegos import AgenteACLambda  # noqa: E402

SAL = Path(os.environ.get("REALES_SALIDA", RAIZ / "results" / "reales")) / "compresor"
REGLAS = {"nunca": P.Nunca, "no_para": P.NoPara, "no_para_90": lambda: P.NoPara(0.9), "raro": P.Raro}
APRENDEN = {"red": lambda s: juegos.AgenteCerebro(P.Interfaz, s), "ac": lambda s: AgenteACLambda(P.Interfaz, s), "azar": lambda s: juegos.AgenteAzar(2, s)}


def adentro(ag, m, V, pi) -> dict:
    """Lo que la red cree de avisar según cuánto trabaja el compresor, y qué pasó alrededor de cada falla."""
    s, r = m.s, ag.red
    t = s.trabajo[:len(V)]
    tramo = np.digitize(t, [0.1, 0.25, 0.5, 0.9])
    V, pi = np.array(V), np.array(pi)
    f = np.arange(len(V)) >= len(V) // 2
    return {"avisar_por_trabajo": [float(pi[f & (tramo == k)].mean()) if (f & (tramo == k)).any() else None for k in range(5)],
            "valor_por_trabajo": [float(V[f & (tramo == k)].mean()) if (f & (tramo == k)).any() else None for k in range(5)],
            "en_cada_falla": [{"avisar_antes": float(pi[a:b].mean()) if (b := np.searchsorted(s.cuando, i)) > (a := np.searchsorted(s.cuando, i - P.DIA)) else None,
                               "avisar_durante": float(pi[b:c].mean()) if (c := np.searchsorted(s.cuando, e)) > b else None, "valor_durante": float(V[b:c].mean())}
                              for i, e, _ in s.fallas],
            "anticipa": 1.0 - r.error, "reposo": r.cuenta.get("pasos_sabe", 0) / m.t, "fallos": r.suf.fallos if r.suf else None,
            "ramas": [h[1] for h in r.ram.historia][:60] if r.ram else None, "gamma": float(r.gamma)}


def vida(quien: str, s: int) -> dict:
    t0, m, ag = time.process_time(), P.MundoCompresor(SERIE), (APRENDEN[quien](s) if quien in APRENDEN else REGLAS[quien]())
    o, V, pi = m.observar(), [], []
    while m.quedan:
        a = ag.paso(o)
        if quien == "red":
            V.append(float(ag.V_prev))
            pi.append(float(ag.red.pi[P.AVISAR]))
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
    return {"quien": quien, "semilla": s, **P.medir(m.avisos, m.s), "cuando": m.avisos, "E_final": m.E, **({"adentro": adentro(ag, m, V, pi)} if quien == "red" else {}),
            "cpu_s": round(time.process_time() - t0, 1)}


def muestra(v: dict) -> None:
    print(f"{v['quien']:8s} {v['semilla']} fallas {v['fallas']} primero (h) {[None if x is None else round(x, 1) for x in v['primero']]} avisos {v['avisos']} falsos por semana {v['falsos_por_semana']:.2f}"
          f"  al azar: {v.get('azar')}  E {v['E_final']:.1f}  {v['cpu_s']} s", flush=True)


if __name__ == "__main__":
    SERIE = P.leer()
    if sys.argv[1] == "tabla":
        for f in sorted(SAL.glob("*/*.json")):
            muestra(json.loads(f.read_text()))
        sys.exit()
    a, b = map(int, sys.argv[3].split("-")) if sys.argv[1] == "correr" else (0, 1)
    for q in sys.argv[2].split(",") if sys.argv[1] == "correr" else REGLAS:
        for s in range(a, b):
            f = SAL / q / f"s{s}.json"
            if not f.exists():
                v = vida(q, s)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(v))
            muestra(json.loads(f.read_text()))
