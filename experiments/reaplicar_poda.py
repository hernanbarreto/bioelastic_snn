"""Re-aplicación de la regla de comparación simétrica (README 5.2) a las decisiones de la poda.

  python3 -I experiments/reaplicar_poda.py medir      # reanudable, nice 19, de a un proceso
  python3 -I experiments/reaplicar_poda.py informe    # results/poda/reaplicacion_simetrica.json

Procedimiento fijado en el README (5.2) antes de aplicarla:
  1. Cada decisión de results/poda/resumen.json (base 1f1680d) se vuelve a juzgar con los datos
     guardados (poda.evaluar sin correr nada).
  2. Excepciones al atajo «sin uso»: eco, y todo mecanismo cuya decisión pase a «se borra», se miden
     con todas las semillas (20 en las pruebas de menos de 0.5 min por semilla, 5 en el resto) y se
     juzgan con poda._juzgar sobre todas ellas.
  3. El re-veredicto de en_curso (A = 2c47ac1 con la regla, B = A~en_curso) con todas sus pruebas.
  4. El default de dendritas de la etapa 2: meseta K 3 + gnorm contra sin meseta, XOR con 20
     presentaciones por patrón, 10 semillas (datos de la rama agent/dendritas).
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
SALIDA = ROOT / "results" / "poda" / "reaplicacion_simetrica.json"
BASE = "1f1680d"
TODAS = {"thinker_bateria": range(20), "mini_scan": range(20), "thinker_matriz_inverso": range(5),
         "thinker_matriz_mezclada": range(5), "mlc": range(5), "scan_p1": range(5)}
COMPLETAS = {"eco": dict(TODAS), "back": dict(TODAS)}        # back: su decisión pasa a «se borra» (paso 1)
ORDEN_PRUEBAS = ["thinker_bateria", "mini_scan", "thinker_matriz_inverso", "thinker_matriz_mezclada", "mlc", "scan_p1"]
DENDRITAS = "origin/agent/dendritas:results/dendritas/e2xor_spk_T100_eta0.002_eta_out0.002{}_s{}.json"


def _mods():
    return importlib.import_module("exp_estabilidad"), importlib.import_module("poda")


def _uno(X, info, etiqueta, prueba, s, abl=""):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = ["nice", "-n", "19", sys.executable, "-I", str(HERE / "exp_estabilidad.py"), "_uno", "--prueba", prueba,
           "--modo", "rapido", "--semilla", str(s), "--raiz", info["raiz"], "--etiqueta", etiqueta]
    if abl:
        cmd += ["--ablacion", abl]
    return subprocess.run(cmd, cwd="/tmp", env=env).returncode


def medir() -> int:
    X, _ = _mods()
    info = X.preparar(BASE)
    base = info["etiqueta"]
    fallas = []
    for prueba in ORDEN_PRUEBAS:                            # de la más barata a la más cara
        for nombre, pr in COMPLETAS.items():
            for s in pr.get(prueba, ()):
                for et, abl in ((base, ""), (f"{base}~{nombre}", nombre)):
                    if X.cargar(et, "rapido", prueba, s) is None and _uno(X, info, et, prueba, s, abl) != 0:
                        fallas.append(f"{et} {prueba} s{s}")
    R = importlib.import_module("reveredicto_en_curso")      # en_curso: A y B sobre 2c47ac1
    R.correr()
    informe()
    print("FALLARON:", fallas) if fallas else print("medición completa")
    return 1 if fallas else 0


INVERSA = ROOT / "results" / "poda" / "back_inversa"


def _bloque(net, rng, learn, L=5):
    """El de tests/test_metalearning.py: se observan sólo «X -> sucesor»; se pregunta el anterior de X."""
    import numpy as np
    syms = [int(x) for x in rng.permutation(40)[:L]]
    net.reset()
    for i in rng.permutation(L - 1):
        net.observe(syms[i]); net.observe(syms[i + 1]); net.observe(None)
    j = int(rng.integers(1, L))
    out = net.answer(syms[j], explore=learn)
    net.feedback(target=syms[j - 1])
    return out == syms[j - 1]


def inversa_una(s: int, back: bool) -> dict:
    """Prueba de la razón de ser de `back` (README 5.2), semilla s, con el código de este árbol."""
    f = INVERSA / f"s{s}_{'con' if back else 'sin'}.json"
    if f.exists():
        return json.loads(f.read_text())
    import numpy as np
    from bioelastic.thinker import Thinker
    rng = np.random.default_rng(s)
    net = Thinker(40, memory=True, speak=True, judge=True, max_steps=10, seed=s, back=back)
    for _ in range(300):
        _bloque(net, rng, True)
    net.reset(); net.plastic = False
    r = dict(semilla=s, back=back, acc5=float(np.mean([_bloque(net, rng, False) for _ in range(100)])),
             acc9=float(np.mean([_bloque(net, rng, False, L=9) for _ in range(100)])))
    INVERSA.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r) + "\n")
    return r


def inversa() -> dict:
    X, _ = _mods()
    sys.path.insert(0, str(ROOT))
    filas = {b: [inversa_una(s, b) for s in range(20)] for b in (True, False)}
    p = X.Prueba(id="inversa", area="Thinker", que_mide="relación inversa no observada", referencia="",
                 principal="acc5", fn=None, tam={})

    def inf(rs):
        return dict(pruebas=[X.agregar(p, [dict(version=X.VERSION, semilla=r["semilla"], ventanas=[], segundos=0.0,
                                                metricas=dict(acc5=r["acc5"], acc9=r["acc9"])) for r in rs])])
    fs = X.comparar(inf(filas[True]), inf(filas[False]), crit={"inversa": dict(resuelto=dict(acc5=0.95, acc9=0.95))})
    out = [dict(metrica=f["metrica"], a=f["a"], b=f["b"], caida=f["caida"], ruido=f["ruido"], por_media=f["por_media"],
                cruces=f["cruces"], empeoro=f["empeoro"]) for f in fs if f["metrica"] in ("acc5", "acc9")]
    return dict(A="con back", B="sin back", semillas=20, filas=out, empeora=any(f["empeoro"] for f in out))


def xor_vigente() -> dict:
    """XOR de la etapa 2 con el código vigente (homeostasis por defecto de main): meseta K 3 + gnorm (B)
    contra sin meseta (A), 10 semillas, con la regla simétrica."""
    X, _ = _mods()
    sys.path.insert(0, str(ROOT))
    E2 = importlib.import_module("exp_etapa2")
    D = importlib.import_module("exp_dendritas")
    base = dict(eta=2e-3, eta_out=2e-3, T=100)
    filas = {}
    for nombre, kw in (("sin_meseta", dict(base, graded=0, gnorm=0)), ("meseta", dict(base, graded=3, gnorm=1))):
        filas[nombre] = [D.cached(f"e2xor_vigente_{nombre}_s{s}", lambda kw=kw, s=s: E2.xor_run("spk", s, dict(kw)))
                         for s in range(10)]
    p = X.Prueba(id="xor", area="dendritas", que_mide="XOR, 4 unidades", referencia="", principal="acc_20presentaciones",
                 fn=None, tam={})

    def inf(rs):
        return dict(pruebas=[X.agregar(p, [dict(version=X.VERSION, semilla=r["seed"], ventanas=[], segundos=0.0,
                                                metricas=dict(acc_20presentaciones=r["acc_20presentaciones"],
                                                              acc_1presentacion=r["acc_1presentacion"])) for r in rs])])
    fs = X.comparar(inf(filas["sin_meseta"]), inf(filas["meseta"]),
                    crit={"xor": dict(resuelto=dict(acc_20presentaciones=1.0))})
    out = [dict(metrica=f["metrica"], a=f["a"], b=f["b"], caida=f["caida"], ruido=f["ruido"], por_media=f["por_media"],
                cruces=f["cruces"], empeoro=f["empeoro"]) for f in fs if not f["metrica"].startswith("costo")]
    return dict(A="sin meseta", B="meseta K 3 + gnorm", homeostasis="por defecto de main (eta_ip 1e-3, eta_pv 0.1)",
                semillas=10, filas=out, empeora=any(f["empeoro"] for f in out))


def _decision(estados: list) -> str:
    if "empeora" in estados:
        return "se queda"
    if not estados or "pendiente" in estados:
        return "pendiente" if estados else "sin pruebas"
    return "se borra" + (" (ninguna prueba lo usa)" if all(e == "sin_uso" for e in estados) else "")


def _resumen_juicio(r: dict) -> dict:
    return dict(estado=r["estado"], semillas=r.get("semillas"),
                decide=[dict(metrica=d["metrica"], a=d["a"], b=d["b"], caida=d["caida"], ruido=d["ruido"],
                             por_media=d.get("por_media"), cruces=d.get("cruces"), empeoro=d["empeoro"])
                        for d in r.get("decide", [])])


def informe() -> int:
    X, P = _mods()
    base = X.preparar(BASE)["etiqueta"]
    viejo = json.loads(subprocess.run(["git", "show", "HEAD:results/poda/resumen.json"], cwd=ROOT, check=True,
                                      capture_output=True, text=True).stdout)["ablaciones"]
    # 1. todas las decisiones con los datos guardados
    decisiones, cambian = {}, []
    for nombre in P.ORDEN + sorted(P.EXTRA):
        _, _, _, rap, comp = P.ABLACIONES[nombre]
        pr = {}
        for modo, lista in (("rapido", rap), ("completo", comp)):
            for p in lista:
                r = P.evaluar(X, nombre, base, modo, p, correr_ok=False)
                pr[f"{modo}/{p}"] = dict(_resumen_juicio(r) if "decide" in r else dict(estado=r["estado"]),
                                         antes=viejo[nombre]["pruebas"][f"{modo}/{p}"]["estado"])
        nueva = _decision([v["estado"] for v in pr.values()])
        decisiones[nombre] = dict(antes=viejo[nombre]["decision"], ahora=nueva, pruebas=pr)
        if nueva != viejo[nombre]["decision"]:
            cambian.append(nombre)
    # 2. eco y los que pasan a «se borra», con todas las semillas
    completas = {}
    for nombre, pr in COMPLETAS.items():
        est = {}
        for prueba, sem in pr.items():
            sem = list(sem)
            if any(X.cargar(e, "rapido", prueba, s) is None for e in (base, f"{base}~{nombre}") for s in sem):
                est[prueba] = dict(estado="pendiente")
            else:
                est[prueba] = _resumen_juicio(P._juzgar(X, base, f"{base}~{nombre}", "rapido", prueba, sem))
        completas[nombre] = dict(decision=_decision([v["estado"] for v in est.values()]), pruebas=est)
    # 3. en_curso
    R = importlib.import_module("reveredicto_en_curso")
    R.informe()
    rv = json.loads(R.SALIDA.read_text())
    en_curso = dict(A=rv["A"], B=rv["B"], decision=("se borra" if rv["decision"] == "queda borrado" else
                                                    "se queda" if rv["decision"] == "se restaura" else rv["decision"]),
                    pruebas={k: _resumen_juicio(v) for k, v in rv["pruebas"].items()}, pendientes=rv["pendientes"])
    # 4. dendritas: meseta K 3 + gnorm (B) contra sin meseta (A), XOR con 20 presentaciones
    den = {}
    try:
        A = [json.loads(subprocess.run(["git", "show", DENDRITAS.format("", s)], cwd=ROOT, check=True,
                                       capture_output=True, text=True).stdout) for s in range(10)]
        B = [json.loads(subprocess.run(["git", "show", DENDRITAS.format("_gnorm1_graded3", s)], cwd=ROOT, check=True,
                                       capture_output=True, text=True).stdout) for s in range(10)]
        p = X.Prueba(id="xor20", area="dendritas", que_mide="XOR, 4 unidades, 20 presentaciones por patrón",
                     referencia="", principal="acc_20presentaciones", fn=None, tam={})

        def inf(R_):
            return dict(pruebas=[X.agregar(p, [dict(version=X.VERSION, semilla=r["seed"], ventanas=[], segundos=0.0,
                                                    metricas=dict(acc_20presentaciones=r["acc_20presentaciones"],
                                                                  acc_1presentacion=r["acc_1presentacion"]))
                                               for r in R_])])
        filas = X.comparar(inf(A), inf(B), crit={"xor20": dict(resuelto=dict(acc_20presentaciones=1.0))})
        den = dict(A="sin meseta (eta 2e-3, T 100)", B="meseta K 3 + gnorm", semillas=list(range(10)),
                   filas=[dict(metrica=f["metrica"], a=f["a"], b=f["b"], caida=f["caida"], ruido=f["ruido"],
                               por_media=f.get("por_media"), cruces=f.get("cruces"), empeoro=f["empeoro"])
                          for f in filas if not f["metrica"].startswith("costo")])
        den["empeora"] = any(f["empeoro"] for f in den["filas"])
    except subprocess.CalledProcessError:
        den = dict(estado="sin datos: falta la rama agent/dendritas")
    if any(f.name.startswith("s") for f in INVERSA.glob("s*.json")) and len(list(INVERSA.glob("s*.json"))) == 40:
        completas["back"]["razon_de_ser"] = inversa()
        if completas["back"]["razon_de_ser"]["empeora"]:
            completas["back"]["decision"] = "se queda (razón de ser fuera de la batería)"
    vig = ROOT / "results" / "dendritas"
    if len(list(vig.glob("e2xor_vigente_*_s*.json"))) == 20:
        den["xor_vigente"] = xor_vigente()
        den["empeora_vigente"] = den["xor_vigente"]["empeora"]
    out = dict(regla="README 5.2 (simétrica)", base=base, cambian_con_los_datos_guardados=cambian,
               decisiones=decisiones, con_todas_las_semillas=completas, en_curso=en_curso, dendritas_xor20=den)
    SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print("cambian con los datos guardados:", {n: (decisiones[n]["antes"], decisiones[n]["ahora"]) for n in cambian})
    for n, c in completas.items():
        print(f"{n} con todas las semillas: {c['decision']}", {k: v["estado"] for k, v in c["pruebas"].items()})
    print("en_curso:", en_curso["decision"], {k: v["estado"] for k, v in en_curso["pruebas"].items()},
          "pendientes", en_curso["pendientes"])
    print("dendritas, XOR 20 presentaciones: empeora con la meseta =", den.get("empeora"))
    return 0


def medir_xor() -> int:
    r = xor_vigente()
    informe()
    print(json.dumps(r, indent=1, default=float))
    return 0


def medir_inversa() -> int:
    inversa()
    informe()
    return 0


if __name__ == "__main__":
    sys.exit(dict(medir=medir, informe=informe, inversa=medir_inversa, xor=medir_xor)[sys.argv[1]]())
