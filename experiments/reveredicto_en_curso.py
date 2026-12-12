"""Re-veredicto de la regla de crédito «en_curso» del Thinker con la regla de poda vigente y todas las
semillas (criterio fijado antes de medir: results/poda/criterios_en_curso.json).

  python3 -I experiments/reveredicto_en_curso.py correr     # reanudable, nice 19, de a un proceso
  python3 -I experiments/reveredicto_en_curso.py informe

A = commit con en_curso restaurado (rama agent/en-curso-medicion); B = el mismo commit con la regla
apagada por el parche de poda.py. Juicio: poda._juzgar sobre todas las semillas, sin el atajo «sin uso».
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A_REF = "2c47ac1"
ABL = "en_curso"
MODO = "rapido"
PRUEBAS = {"thinker_bateria": range(20), "mini_scan": range(20), "thinker_matriz_inverso": range(5),
           "thinker_matriz_mezclada": range(5), "mlc": range(5), "scan_p1": range(5)}
CONTROL = ROOT / "results" / "referencia" / "crudo" / "estabilidad" / "265ff0fd3ca7" / "rapido"
SALIDA = ROOT / "results" / "poda" / "reveredicto_en_curso.json"


def _mod(nombre):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    return importlib.import_module(nombre)


def correr() -> int:
    X = _mod("exp_estabilidad")
    info = X.preparar(A_REF)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    fallas = []
    for prueba, sem in sorted(PRUEBAS.items(), key=lambda kv: X.costo_estimado(X._por_id()[kv[0]], MODO, info["etiqueta"])):
        for s in sem:
            for abl in ("", ABL):
                et = info["etiqueta"] + (f"~{abl}" if abl else "")
                if X.cargar(et, MODO, prueba, s) is not None:
                    continue
                cmd = ["nice", "-n", "19", sys.executable, "-I", str(HERE / "exp_estabilidad.py"), "_uno", "--prueba",
                       prueba, "--modo", MODO, "--semilla", str(s), "--raiz", info["raiz"], "--etiqueta", et]
                if abl:
                    cmd += ["--ablacion", abl]
                if subprocess.run(cmd, cwd="/tmp", env=env).returncode != 0:
                    fallas.append(f"{et} {prueba} s{s}")
    informe()
    if fallas:
        print("FALLARON:", ", ".join(fallas))
    return 1 if fallas else 0


def informe() -> int:
    X = _mod("exp_estabilidad")
    P = _mod("poda")
    base = X.preparar(A_REF)["etiqueta"]
    et = f"{base}~{ABL}"
    res, pend = {}, []
    for prueba, sem in PRUEBAS.items():
        sem = list(sem)
        if any(X.cargar(e, MODO, prueba, s) is None for e in (base, et) for s in sem):
            pend.append(prueba)
            continue
        r = P._juzgar(X, base, et, MODO, prueba, sem)
        p = X._por_id()[prueba]
        fa = X.agregar(p, [X.cargar(base, MODO, prueba, s) for s in sem])
        fb = X.agregar(p, [X.cargar(et, MODO, prueba, s) for s in sem])
        r["todas_las_metricas"] = {k: dict(a=fa["metricas"][k]["por_semilla"], b=fb["metricas"][k]["por_semilla"])
                                   for k in fa["metricas"] if not k.startswith("ms_")}
        r["semillas_distintas"] = [s for s in sem if {k: v for k, v in X.cargar(base, MODO, prueba, s)["metricas"].items()
                                                       if not k.startswith("ms_")} !=
                                   {k: v for k, v in X.cargar(et, MODO, prueba, s)["metricas"].items()
                                    if not k.startswith("ms_")}]
        res[prueba] = r
    # control: B igual, bit a bit, a la referencia sin la regla (265ff0f), donde se midió
    control = {}
    for prueba in PRUEBAS:
        for s in range(5):
            f = CONTROL / prueba / f"s{s}.json"
            b = X.cargar(et, MODO, prueba, s)
            if f.exists() and b is not None:
                ref = {k: v for k, v in json.loads(f.read_text())["metricas"].items() if not k.startswith("ms_")}
                control[f"{prueba}/s{s}"] = ref == {k: v for k, v in b["metricas"].items() if not k.startswith("ms_")}
    empeora = [p for p, r in res.items() if r["estado"] == "empeora"]
    # como poda.py (paso 4): si una prueba empeora, la decisión ya está y el resto no se mide
    dec = "se restaura" if empeora else ("pendiente" if pend else "queda borrado")
    out = dict(criterio="results/poda/criterios_en_curso.json", A=base, B=et, decision=dec, empeoran=empeora,
               pendientes=pend, nota=("pruebas sin medir completas: la decisión ya estaba (poda.py, paso 4)"
                                      if empeora and pend else ""), control_B_igual_a_265ff0f=control, pruebas=res)
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print(f"decisión: {dec}; empeoran: {empeora}; pendientes: {pend}")
    print(f"control B = 265ff0f: {sum(control.values())}/{len(control)} iguales")
    for p, r in res.items():
        for d in r["decide"]:
            print(f"  {p:24s} {d['metrica']:18s} A {d['a']:.4f}  B {d['b']:.4f}  caída {d['caida']:+.4f}  "
                  f"ruido {d['ruido']:.4f}  {'EMPEORA' if d['empeoro'] else ''} {d['cruza_piso'] or ''}")
        print(f"  {p:24s} semillas distintas: {r['semillas_distintas']}")
    return 0


if __name__ == "__main__":
    sys.exit(dict(correr=correr, informe=informe)[sys.argv[1]]())
