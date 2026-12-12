"""Etapa 0: reproducción desde cero de los resultados principales contra una referencia inmutable.

La referencia es el commit 265ff0f (rama `referencia-2026-12-11`). El código que se mide es
siempre el de ese commit, extraído con `git archive` a un árbol aparte
(ext_data/referencia/arbol_<sha12>/), sin `results/`: ningún resultado guardado se reutiliza.
Los valores registrados se leen del mismo commit con `git show`, así que no dependen del
estado de este árbol.

  python3 -I experiments/reproducir.py correr  --modo rapido|completo [--grupos a,b] [--minutos M]
  python3 -I experiments/reproducir.py informe --modo rapido|completo
  python3 -I experiments/reproducir.py entorno
  python3 -I experiments/reproducir.py listar  --modo rapido|completo

`correr` ejecuta cada condición (grupo, prueba, semilla) en su propio proceso, de a una, con
`nice -n 19` y un hilo (OMP/OPENBLAS/MKL_NUM_THREADS=1); lo terminado queda en
results/referencia/crudo/ y se salta al volver a correr (reanudable tras un reinicio). Al
final escribe results/referencia/entorno.json y results/referencia/resultados.json.
`--minutos`: no empieza una condición si su costo estimado excede el tiempo restante.

Modos:
  rapido    un subconjunto con costo de CPU menor que 30 min: las condiciones baratas con todas
            sus semillas (XOR, mundo, banco de lenguajes, batería del Thinker) y la semilla 0 de
            las caras; cada número se compara semilla por semilla.
  completo  todas las semillas registradas de cada resultado (horas de CPU).

Tolerancias:
  bit a bit    el código del camino medido no cambió desde que se registró el número, el
               cálculo es determinista (semilla fija, un hilo) y se compara el valor guardado
               exacto: tolerancia 0.
  desvío       el motor cambió desde el registro (dendritas en spikes: C con -ffast-math y
               xorshift antes del corte a Rust con IEEE estricto y Philox, README 4.3), así que
               los números por semilla no son comparables. Se compara la media sobre semillas
               con tolerancia 2 · s · sqrt(1/n_rep + 1/n_reg), donde s es el desvío entre
               semillas registrado (n - 1): cota de ~95 % para la diferencia de dos medias con la
               misma varianza entre semillas.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REF_SHA = "265ff0fd3ca70f47c2ba9c37997a73c022350e0a"
REF_RAMA = "referencia-2026-12-11"
SALIDA = ROOT / "results" / "referencia"
CRUDO = SALIDA / "crudo"
ARBOL = ROOT / "ext_data" / "referencia" / f"arbol_{REF_SHA[:12]}"
ETIQUETA_BAT = REF_SHA[:12]                 # etiqueta de la batería medida sobre el árbol extraído
BAT_REG = "1f1680d36a92"                    # última batería rápida registrada en la referencia
SEMILLAS = (0, 1, 2, 3, 4)
ENV1 = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
NO_EXT = {"cache", "commits", "logs", "referencia"}   # en ext_data: cachés, no datos


# ====================================================================== git y árbol de referencia
def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def asegurar_ref() -> str:
    """El commit de referencia tiene que existir en el repositorio (se busca en la rama)."""
    ok = subprocess.run(["git", "cat-file", "-e", f"{REF_SHA}^{{commit}}"], cwd=ROOT,
                        capture_output=True).returncode == 0
    if not ok:
        subprocess.run(["git", "fetch", "origin", REF_RAMA], cwd=ROOT, check=True)
    return REF_SHA


def registrado(ruta: str):
    """Archivo JSON tal como quedó en el commit de referencia."""
    try:
        return json.loads(_git("show", f"{REF_SHA}:{ruta}"))
    except subprocess.CalledProcessError:
        return None


def readme_ref() -> str:
    return _git("show", f"{REF_SHA}:README.md")


def preparar() -> Path:
    """Extrae el commit de referencia sin results/ y enlaza los datos crudos (no las cachés)."""
    asegurar_ref()
    if (ARBOL / ".listo").exists():
        return ARBOL
    tmp = ARBOL.with_name(ARBOL.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    arch = subprocess.run(["git", "archive", REF_SHA, "bioelastic", "experiments", "nucleo", "bench",
                           "pyproject.toml"], cwd=ROOT, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=arch, check=True)
    (tmp / "data").symlink_to((ROOT / "data").resolve())
    ext = tmp / "ext_data"
    ext.mkdir()
    (ext / "cache").mkdir()
    if (ROOT / "ext_data").is_dir():
        for d in sorted((ROOT / "ext_data").iterdir()):
            if d.name not in NO_EXT:
                (ext / d.name).symlink_to(d.resolve())
    CRUDO.mkdir(parents=True, exist_ok=True)
    (tmp / "results").symlink_to(CRUDO.resolve())
    (tmp / ".listo").write_text(REF_SHA + "\n")
    tmp.rename(ARBOL)
    return ARBOL


# ====================================================================== condiciones
# Cada condición: id, grupo, modos en que corre, minutos de CPU estimados, salida (relativa a
# crudo/) y cómo se corre (en el proceso hijo `_cond`, o un comando externo).
BATERIA = ["thinker_bateria", "sin_etiquetas", "mini_scan", "thinker_matriz_inverso", "thinker_matriz_mezclada",
           "suma_mnist_3000", "olvido_CD", "vision_fashion", "olvido_chainF", "mlc", "texto", "anclas_L3_k3",
           "scan_p1"]
BATERIA_RAPIDO = {"thinker_bateria": SEMILLAS, "sin_etiquetas": (0,), "mini_scan": (0,), "suma_mnist_3000": (0,),
                  "thinker_matriz_inverso": (0,)}
KW_BASE = dict(eta=2e-3, eta_out=2e-3)                             # XOR, regla de base (fase 3)
KW_T100 = dict(eta=2e-3, eta_out=2e-3, T=100, graded=16, gnorm=1)  # XOR, meseta K 16 + gnorm, T 100
KW_T400 = dict(eta=2e-3, eta_out=2e-3, T=400, graded=16, gnorm=1)  # control del corte a Rust
KW_FASHION = dict(eta=0.0005, eta_out=0.0005)
MUNDO = ["saciedad", "falsa", "gk", "miedo", "curiosidad", "curiosidad_error"]


def _extra(kw: dict) -> str:
    return "_".join(f"{k}{v}" for k, v in sorted(kw.items()))


def condiciones() -> list:
    C = []

    def add(id_, grupo, modos, costo, salida, **run):
        C.append(dict(id=id_, grupo=grupo, modos=set(modos), costo=costo, salida=salida, **run))
    R, F = ("rapido", "completo"), ("completo",)
    for t in BATERIA:
        for s in SEMILLAS:
            add(f"estabilidad/{t}/s{s}", "estabilidad", R if s in BATERIA_RAPIDO.get(t, ()) else F,
                COSTO_BAT.get(t, 3.0), f"estabilidad/{ETIQUETA_BAT}/rapido/{t}/s{s}.json", bateria=t, semilla=s)
    for s in SEMILLAS:
        add(f"fase1/s{s}", "dendritas_fase1", R if s == 0 else F, 7.0, f"dendritas/fase1_s{s}.json",
            fn="fase1", semilla=s)
    for m, d in (("spk", 1), ("spk", 3), ("spk_res", 1)):
        for s in SEMILLAS:
            n = f"f3par_{m}_nb2_d{d}_H4_it50000_{_extra(KW_BASE)}_s{s}"
            add(f"xor/{m}_d{d}/s{s}", "xor", R, 0.1, f"dendritas/{n}.json", fn="paridad", modelo=m, prof=d,
                semilla=s, nombre=n)
    for d in (1, 3):
        for s in SEMILLAS:
            n = f"hip_xor_grad16_gnorm_d{d}_s{s}"
            add(f"xor_t100/d{d}/s{s}", "xor", R, 0.15, f"dendritas/{n}.json", fn="tarea", prof=d, semilla=s,
                nombre=n, kw=KW_T100)
    for s in SEMILLAS:
        add(f"xor_t400/s{s}", "xor", R, 0.3, f"corte_rust/xor_t400_d3_s{s}.json", fn="t400", semilla=s)
    for m, d in (("spk", 1), ("spk_wide", 3)):
        for s in SEMILLAS:
            n = f"f3_{m}_d{d}_H300_{_extra(KW_FASHION)}_s{s}"
            add(f"fashion/{m}_d{d}/s{s}", "fashion_spikes", R if s == 0 else F, 3.0, f"dendritas/{n}.json",
                fn="fashion", modelo=m, prof=d, semilla=s, nombre=n)
    for d in (1, 3):
        for s in SEMILLAS:
            n = f"f4loc_cifar_gris_bp_d{d}_n10000_p10_eta0.01_s{s}"
            add(f"bp_local/d{d}/s{s}", "bp_cifar_local", R if s == 0 else F, 1.0 if d == 1 else 5.8,
                f"dendritas/{n}.json", fn="local", prof=d, semilla=s, nombre=n)
    for e in MUNDO:
        for s in SEMILLAS:
            add(f"mundo/{e}/s{s}", "mundo_fase3", R, COSTO_MUNDO.get(e, 0.2), f"mundo/f3d_{e}_s{s}.json",
                fn="mundo", exp=e, semilla=s)
    add("lenguaje/equivalencia", "lenguaje", R, 3.0, "lenguaje/equivalencia.json", fn="lenguaje")
    return C


COSTO_BAT = dict(anclas_L3_k3=2.9, mini_scan=0.5, mlc=2.2, olvido_CD=1.3, olvido_chainF=1.4, scan_p1=4.3,
                 sin_etiquetas=0.3, suma_mnist_3000=1.1, texto=2.3, thinker_bateria=0.02,
                 thinker_matriz_inverso=0.9, thinker_matriz_mezclada=0.9, vision_fashion=1.4)
COSTO_MUNDO = dict(gk=0.2, saciedad=0.1, falsa=0.1, miedo=0.1, curiosidad=0.1, curiosidad_error=0.1)
PRINCIPAL = dict(vision_fashion="val", sin_etiquetas="val", olvido_CD="all", olvido_chainF="all",
                 anclas_L3_k3="exacta_n3", suma_mnist_3000="suma", thinker_bateria="transitiva_7",
                 thinker_matriz_inverso="peor", thinker_matriz_mezclada="peor", mini_scan="val", scan_p1="val",
                 mlc="val", texto="bits")        # métrica principal de cada prueba (exp_estabilidad.py)


def elegidas(modo: str, grupos: str = "") -> list:
    gs = {g for g in grupos.split(",") if g}
    return [c for c in condiciones() if modo in c["modos"] and (not gs or c["grupo"] in gs)]


def hecha(c) -> dict | None:
    p = CRUDO / c["salida"]
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


# ====================================================================== proceso hijo
def _importar(arbol: Path, modulo: str):
    sys.path[:0] = [str(arbol / "experiments"), str(arbol)]
    import importlib
    m = importlib.import_module(modulo)
    import bioelastic
    if not Path(bioelastic.__file__).resolve().is_relative_to(arbol.resolve()):
        raise RuntimeError(f"bioelastic se importó desde {bioelastic.__file__}, no desde {arbol}")
    return m


def _guardar(p: Path, d: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, default=float) + "\n")
    os.replace(tmp, p)


def cond(a) -> int:
    c = {x["id"]: x for x in condiciones()}[a.id]
    arbol = ARBOL
    fn = c["fn"]
    s = c.get("semilla")
    if fn == "fase1":
        E = _importar(arbol, "exp_dendritas")
        E.cached(f"fase1_s{s}", lambda: E.fase1_seed(s))
    elif fn == "paridad":
        E = _importar(arbol, "exp_dendritas")
        E.cached(c["nombre"], lambda: E.parity_run(c["modelo"], 2, c["prof"], 4, s, 50_000, dict(KW_BASE)))
    elif fn == "tarea":
        E = _importar(arbol, "exp_dendritas")
        E.cached(c["nombre"], lambda: E.task_run("par2", "spk", c["prof"], 4, s, 50_000, dict(c["kw"])))
    elif fn == "t400":                       # como experiments/corte_rust_xor.py
        E = _importar(arbol, "exp_dendritas")
        _guardar(CRUDO / c["salida"], E.task_run("par2", "spk", 3, 4, s, 50_000, dict(KW_T400)))
    elif fn == "fashion":
        E = _importar(arbol, "exp_dendritas")
        E.cached(c["nombre"], lambda: E.fashion_run(c["modelo"], c["prof"], s, dict(KW_FASHION)))
    elif fn == "local":
        D = _importar(arbol, "exp_dendritas4")
        D.cached(c["nombre"], lambda: D.local_run("cifar_gris", c["prof"], s, 10_000, 10, {"eta": 0.01}, "bp"))
    elif fn == "mundo":
        os.environ["MUNDO_SALIDA"] = str(CRUDO / "mundo")
        M = _importar(arbol, "exp_mundo")
        M.fase3([c["exp"]], [s], prefijo="f3d")
    elif fn == "lenguaje":
        xml = CRUDO / "lenguaje" / "equivalencia.xml"
        xml.parent.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "bench/lenguaje/test_equivalencia.py", f"--junitxml={xml}"], cwd=arbol).returncode
        import xml.etree.ElementTree as ET
        r = ET.parse(xml).getroot()
        ts = r if r.tag == "testsuite" else r.find("testsuite")
        n = {k: int(ts.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
        n["pasaron"] = n["tests"] - n["failures"] - n["errors"] - n["skipped"]
        _guardar(CRUDO / c["salida"], dict(n, rc=rc))
    else:
        raise SystemExit(f"condición desconocida: {fn}")
    return 0


# ====================================================================== corrida
def costo_de(c) -> float:
    p = CRUDO / "_costo" / (c["id"].replace("/", "__") + ".json")
    if p.exists():
        return json.loads(p.read_text())["cpu_s"] / 60
    return c["costo"]


def correr(a) -> int:
    arbol = preparar()
    t0 = time.time()
    env = dict(os.environ, **ENV1)
    fallas, pendientes = [], 0
    cs = elegidas(a.modo, a.grupos)
    print(f"reproducir {a.modo} sobre {REF_SHA[:12]} ({arbol}): {len(cs)} condiciones", flush=True)
    for c in cs:
        if hecha(c) is not None:
            continue
        if a.minutos is not None and (time.time() - t0) / 60 + 1.15 * c["costo"] > a.minutos:
            pendientes += 1
            continue
        if "bateria" in c:
            cmd = [sys.executable, "-I", str(arbol / "experiments" / "exp_estabilidad.py"), "_uno", "--prueba",
                   c["bateria"], "--modo", "rapido", "--semilla", str(c["semilla"]), "--raiz", str(arbol),
                   "--etiqueta", ETIQUETA_BAT]
        else:
            cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "_cond", "--id", c["id"]]
        print(f"  {time.strftime('%H:%M:%S')} {c['id']} (estimado {c['costo']:.1f} min de CPU)", flush=True)
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN); w0 = time.time()
        rc = subprocess.run(["nice", "-n", "19", *cmd], cwd="/tmp", env=env).returncode
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        if rc != 0 or hecha(c) is None:
            fallas.append(f"{c['id']} (rc={rc})")
            continue
        _guardar(CRUDO / "_costo" / (c["id"].replace("/", "__") + ".json"),
                 dict(id=c["id"], cpu_s=round(cpu, 1), pared_s=round(time.time() - w0, 1),
                      fecha=time.strftime("%Y-%m-%d %H:%M:%S")))
    entorno_cmd(a)
    informe_cmd(a)
    if fallas:
        print("FALLARON:", ", ".join(fallas), flush=True)
    print(f"pendientes por tiempo: {pendientes}" if pendientes else "corrida completa", flush=True)
    return 1 if fallas else 0


def listar(a) -> int:
    tot = 0.0
    for c in elegidas(a.modo, a.grupos):
        k = costo_de(c); tot += k
        print(f"{'hecha' if hecha(c) is not None else '     '}  {k:6.2f} min  {c['id']}")
    print(f"total estimado: {tot:.1f} min de CPU")
    return 0


# ====================================================================== comparación
def _sd(v):
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return 0.0
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def _media(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def entrada_bits(id_, grupo, que, reg: dict, rep: dict, fuente: str, nota: str = "", faltan=None) -> dict:
    """Comparación semilla por semilla con tolerancia 0. reg y rep: {semilla: valor}. `faltan`: semillas
    sin medir (por defecto, las que valen None; una métrica que vale None en las dos se compara igual)."""
    sem = sorted(set(rep) & set(reg), key=str)
    pend = faltan if faltan is not None else [s for s in rep if rep[s] is None]
    iguales = [s for s in sem if s not in pend and rep[s] == reg[s]]
    regv = [reg[s] for s in sem]
    d = dict(id=id_, grupo=grupo, que=que, semillas=[str(s) for s in sem],
             registrado={str(s): reg[s] for s in sem}, reproducido={str(s): rep[s] for s in sem},
             tolerancia=0, tipo_tolerancia="bit a bit", fuente_registrado=fuente)
    if pend or not sem:
        d.update(pasa=None, estado="pendiente")
    else:
        d["pasa"] = len(iguales) == len(sem)
        d["estado"] = "pasa" if d["pasa"] else "no pasa"
        num = [s for s in sem if isinstance(reg[s], (int, float)) and isinstance(rep[s], (int, float))
               and not isinstance(reg[s], bool)]
        if num:
            dif = [rep[s] - reg[s] for s in num]
            d["diferencia_max"] = max(dif, key=abs)
            if len(regv) > 1 and all(isinstance(x, (int, float)) for x in regv):
                d["dentro_del_desvio_registrado"] = abs(_media([rep[s] for s in num]) - _media(
                    [reg[s] for s in num])) <= _sd(regv)
    if nota:
        d["nota"] = nota
    return d


def entrada_desvio(id_, grupo, que, reg: list, rep: list, fuente: str, nota: str = "") -> dict:
    """Media sobre semillas contra la media registrada; tolerancia 2 s sqrt(1/n_rep + 1/n_reg)."""
    rep = [x for x in rep if x is not None]
    s = _sd(reg)
    d = dict(id=id_, grupo=grupo, que=que, registrado=dict(media=_media(reg), desvio=s, n=len(reg), valores=reg),
             tipo_tolerancia="desvío entre semillas registrado: 2 s sqrt(1/n_rep + 1/n_reg)",
             fuente_registrado=fuente)
    if not rep:
        d.update(reproducido=None, tolerancia=None, pasa=None, estado="pendiente")
    else:
        tol = 2 * s * math.sqrt(1 / len(rep) + 1 / len(reg))
        dif = _media(rep) - _media(reg)
        d.update(reproducido=dict(media=_media(rep), desvio=_sd(rep), n=len(rep), valores=rep),
                 tolerancia=tol, diferencia=dif, pasa=abs(dif) <= tol + 1e-12)
        d["estado"] = "pasa" if d["pasa"] else "no pasa"
    if nota:
        d["nota"] = nota
    return d


def _rep(c):
    return hecha(c)


def comparar(modo: str) -> list:
    out = []
    cs = elegidas(modo)
    por = {c["id"]: c for c in cs}

    def sems(prefijo):
        return sorted({int(i.rsplit("/s", 1)[1]) for i in por if i.startswith(prefijo + "/s")})

    # ---- batería de estabilidad: semilla por semilla, todas las métricas que no son tiempo
    for t in BATERIA:
        ss = sems(f"estabilidad/{t}")
        if not ss:
            continue
        regs = {s: registrado(f"results/estabilidad/{BAT_REG}/rapido/{t}/s{s}.json") for s in ss}
        reps = {s: _rep(por[f"estabilidad/{t}/s{s}"]) for s in ss}
        mets = [k for k in regs[ss[0]]["metricas"] if not k.startswith("ms_")]
        principal = PRINCIPAL[t]
        for k in mets:
            e = entrada_bits(f"estabilidad.{t}.{k}", "estabilidad", f"batería rápida, {t}: {k} (validación)",
                             {s: regs[s]["metricas"].get(k) for s in ss},
                             {s: (reps[s]["metricas"].get(k) if reps[s] else None) for s in ss},
                             f"results/estabilidad/{BAT_REG}/rapido/{t}/s<k>.json",
                             nota="métrica principal" if k == principal else "",
                             faltan=[s for s in ss if reps[s] is None])
            if len(ss) == 1 and k == principal:      # en el rápido: la semilla contra las 5 registradas
                todas = [registrado(f"results/estabilidad/{BAT_REG}/rapido/{t}/s{x}.json") for x in SEMILLAS]
                e["registrado_5_semillas"] = dict(media=_media([x["metricas"][k] for x in todas]),
                                                  desvio=_sd([x["metricas"][k] for x in todas]))
            out.append(e)
    # ---- dendritas, fase 1: sonda ridge por nivel de la línea de base
    ss = sems("fase1")
    if ss:
        regs = {s: registrado(f"results/dendritas/fase1_s{s}.json") for s in ss}
        reps = {s: _rep(por[f"fase1/s{s}"]) for s in ss}
        for lv in ("V1", "V2", "V3"):
            for k in ("ridge", "online"):
                out.append(entrada_bits(f"dendritas_fase1.{lv}.{k}", "dendritas_fase1",
                                        f"sonda por profundidad de la línea de base, {lv}, {k} (Fashion, validación)",
                                        {s: regs[s]["levels"][lv][k] for s in ss},
                                        {s: (reps[s]["levels"][lv][k] if reps[s] else None) for s in ss},
                                        "results/dendritas/fase1_s<k>.json"))
    # ---- XOR: regla de base y meseta con T 100 (motor C antes del corte): media con desvío
    for clave, pref, nombre in (("spk_d1", "xor/spk_d1", "f3par_spk_nb2_d1_H4_it50000_{e}_s{s}"),
                                ("spk_d3", "xor/spk_d3", "f3par_spk_nb2_d3_H4_it50000_{e}_s{s}"),
                                ("spk_res_d1", "xor/spk_res_d1", "f3par_spk_res_nb2_d1_H4_it50000_{e}_s{s}"),
                                ("meseta_T100_d1", "xor_t100/d1", "hip_xor_grad16_gnorm_d1_s{s}"),
                                ("meseta_T100_d3", "xor_t100/d3", "hip_xor_grad16_gnorm_d3_s{s}")):
        ss = sems(pref)
        reg = [registrado(f"results/dendritas/{nombre.format(e=_extra(KW_BASE), s=s)}.json")["acc"] for s in SEMILLAS]
        rep = [(_rep(por[f"{pref}/s{s}"]) or {}).get("acc") for s in ss]
        e = entrada_desvio(f"xor.{clave}.acc", "xor", f"XOR en spikes, {clave}: exactitud final", reg,
                           rep, "results/dendritas/" + nombre.format(e=_extra(KW_BASE), s="<k>") + ".json",
                           nota="registrado con el motor C (-ffast-math, xorshift), antes del corte a Rust")
        e["resueltas"] = dict(registrado=f"{sum(x > 0.9 for x in reg)}/{len(reg)}",
                              reproducido=(f"{sum(x > 0.9 for x in rep if x is not None)}/{len(rep)}"
                                           if rep and None not in rep else None))
        out.append(e)
    ss = sems("xor_t400")
    if ss:
        regs = {s: registrado(f"results/corte_rust/xor_t400_d3_s{s}.json") for s in ss}
        reps = {s: _rep(por[f"xor_t400/s{s}"]) for s in ss}
        for k in ("acc", "curve", "credit_corr"):
            out.append(entrada_bits(f"xor.t400_rust_d3.{k}", "xor",
                                    f"control del corte a Rust: XOR con 3 capas, meseta K 16 + gnorm, T 400: {k}",
                                    {s: regs[s][k] for s in ss}, {s: (reps[s] or {}).get(k) for s in ss},
                                    "results/corte_rust/xor_t400_d3_s<k>.json"))
        if len(ss) == len(SEMILLAS) and all(reps.values()):
            n = sum(reps[s]["acc"] > 0.9 for s in ss)
            out.append(dict(id="xor.t400_rust_d3.criterio", grupo="xor",
                            que="criterio fijado del corte: semillas resueltas (> 0.9) entre 2 y 4 de 5",
                            registrado=registrado("results/corte_rust/xor_t400_resumen.json")["despues_rust_philox"]["resueltas"],
                            reproducido=n, tolerancia=0, tipo_tolerancia="bit a bit", pasa=2 <= n <= 4,
                            estado="pasa" if 2 <= n <= 4 else "no pasa",
                            fuente_registrado="results/corte_rust/xor_t400_resumen.json"))
    # ---- Fashion en spikes, 1 capa contra el reservorio ancho (motor C antes del corte)
    medias = {}
    for clave, pref, m, d in (("spk_d1", "fashion/spk_d1", "spk", 1), ("reservorio_ancho_900", "fashion/spk_wide_d3",
                                                                       "spk_wide", 3)):
        ss = sems(pref)
        regs = [registrado(f"results/dendritas/f3_{m}_d{d}_H300_{_extra(KW_FASHION)}_s{s}.json") for s in SEMILLAS]
        reps = [_rep(por[f"{pref}/s{s}"]) for s in ss]
        for k, que in (("probe", "sonda ridge de la capa de arriba"), ("val_acc", "precisión de la salida")):
            reg = [r[k][-1] if k == "probe" else r[k] for r in regs]
            rep = [None if r is None else (r[k][-1] if k == "probe" else r[k]) for r in reps]
            e = entrada_desvio(f"fashion_spikes.{clave}.{k}", "fashion_spikes",
                               f"Fashion, una pasada, {clave}: {que} (validación)", reg, rep,
                               f"results/dendritas/f3_{m}_d{d}_H300_{_extra(KW_FASHION)}_s<k>.json",
                               nota="registrado con el motor C (-ffast-math, xorshift), antes del corte a Rust")
            out.append(e)
            if k == "probe":
                medias[clave] = (e["registrado"]["media"], (e.get("reproducido") or {}).get("media"))
    if len(medias) == 2:
        rg = medias["spk_d1"][0] < medias["reservorio_ancho_900"][0]
        rp = (None if None in (medias["spk_d1"][1], medias["reservorio_ancho_900"][1])
              else medias["spk_d1"][1] < medias["reservorio_ancho_900"][1])
        out.append(dict(id="fashion_spikes.pierde_contra_reservorio", grupo="fashion_spikes",
                        que="la capa en spikes pierde contra el reservorio ancho de 900 (sonda)", registrado=rg,
                        reproducido=rp, tolerancia=0, tipo_tolerancia="mismo signo de la diferencia de medias",
                        pasa=None if rp is None else rp == rg,
                        estado="pendiente" if rp is None else ("pasa" if rp == rg else "no pasa"),
                        fuente_registrado="results/dendritas/f3_spk_*_H300_eta0.0005_eta_out0.0005_s<k>.json"))
    # ---- bp en CIFAR gris con campos receptivos locales: +4.0 de 1 a 3 capas
    ss = sems("bp_local/d1")
    if ss:
        reg = {d: {s: registrado(f"results/dendritas/f4loc_cifar_gris_bp_d{d}_n10000_p10_eta0.01_s{s}.json")["probe"][-1]
                   for s in SEMILLAS} for d in (1, 3)}
        rep = {d: {s: (_rep(por[f"bp_local/d{d}/s{s}"]) or {}).get("probe", [None])[-1] for s in ss} for d in (1, 3)}
        for d in (1, 3):
            out.append(entrada_bits(f"bp_cifar_local.d{d}.sonda", "bp_cifar_local",
                                    f"bp, CIFAR-10 en grises, campos receptivos locales, {d} capa(s): sonda de arriba",
                                    {s: reg[d][s] for s in ss}, rep[d],
                                    f"results/dendritas/f4loc_cifar_gris_bp_d{d}_n10000_p10_eta0.01_s<k>.json"))
        dreg = {s: round(100 * (reg[3][s] - reg[1][s]), 10) for s in ss}
        drep = {s: (None if None in (rep[3][s], rep[1][s]) else round(100 * (rep[3][s] - rep[1][s]), 10)) for s in ss}
        out.append(entrada_bits("bp_cifar_local.diferencia_por_semilla", "bp_cifar_local",
                                "diferencia de sonda 3 capas − 1 capa, en puntos, por semilla", dreg, drep,
                                "results/dendritas/f4loc_cifar_gris_bp_d{1,3}_n10000_p10_eta0.01_s<k>.json"))
        if len(ss) == len(SEMILLAS):
            mr = round(_media(list(dreg.values())), 2)
            mp = None if None in drep.values() else round(_media(list(drep.values())), 2)
            out.append(dict(id="bp_cifar_local.diferencia_media", grupo="bp_cifar_local",
                            que="diferencia media de sonda 3 capas − 1 capa (README: +4.0)", registrado=mr,
                            reproducido=mp, tolerancia=0, tipo_tolerancia="bit a bit (redondeo a 0.01 punto)",
                            pasa=None if mp is None else mp == mr,
                            estado="pendiente" if mp is None else ("pasa" if mp == mr else "no pasa"),
                            fuente_registrado="results/dendritas/f4loc_cifar_gris_bp_d{1,3}_n10000_p10_eta0.01_s<k>.json"))
    # ---- mundo, fase 3 con el aprendiz final (f3d)
    for e_ in MUNDO:
        ss = sems(f"mundo/{e_}")
        if not ss:
            continue
        regs = {s: registrado(f"results/mundo/f3d_{e_}_s{s}.json") for s in ss}
        reps = {s: _rep(por[f"mundo/{e_}/s{s}"]) for s in ss}
        if len(ss) == len(SEMILLAS):                 # resumen como exp_mundo.resumen: reglas y muertes
            rr = registrado("results/mundo/f3d_resumen.json")[e_]
            rp = None if None in reps.values() else _resumen_mundo(e_, [reps[s] for s in ss])
            out.append(dict(id=f"mundo_fase3.{e_}.resumen", grupo="mundo_fase3",
                            que=f"mundo, fase 3d, {e_}: fracasos por regla sobre los agentes evaluables y muertes, "
                                "semillas 0 a 4", registrado=rr, reproducido=rp, tolerancia=0,
                            tipo_tolerancia="igualdad exacta", pasa=None if rp is None else rp == rr,
                            estado="pendiente" if rp is None else ("pasa" if rp == rr else "no pasa"),
                            fuente_registrado="results/mundo/f3d_resumen.json"))
        if all(regs[s].get("fracasos") is None for s in ss):
            continue                                 # diagnóstico sin reglas de fracaso (curiosidad por error)
        out.append(entrada_bits(f"mundo_fase3.{e_}.fracasos", "mundo_fase3",
                                f"mundo, fase 3d, {e_}: reglas de fracaso fijadas (True = fracasa)",
                                {s: regs[s].get("fracasos") for s in ss},
                                {s: (reps[s] or {}).get("fracasos") if reps[s] else None for s in ss},
                                f"results/mundo/f3d_{e_}_s<k>.json"))
        out.append(entrada_bits(f"mundo_fase3.{e_}.registro", "mundo_fase3",
                                f"mundo, fase 3d, {e_}: todas las medidas del protocolo (sha256 del JSON completo)",
                                {s: _huella(regs[s]) for s in ss},
                                {s: (_huella(reps[s]) if reps[s] else None) for s in ss},
                                f"results/mundo/f3d_{e_}_s<k>.json"))
        dif = {str(s): sorted(k for k in set(regs[s]) | set(reps[s]) if regs[s].get(k) != reps[s].get(k))
               for s in ss if reps[s] and _huella(regs[s]) != _huella(reps[s])}
        if dif:
            out[-1]["claves_distintas"] = dif
    # ---- banco de lenguajes: equivalencia bit a bit entre C, C++, Rust y numpy
    c = por.get("lenguaje/equivalencia")
    if c:
        r = hecha(c)
        m = re.search(r"bit a bit iguales entre lenguajes, con (\d+) tests", readme_ref())
        reg = int(m.group(1)) if m else None
        rep = None if r is None else r["pasaron"]
        ok = None if r is None else (rep == reg and r["failures"] == 0 and r["errors"] == 0)
        out.append(dict(id="lenguaje.equivalencia", grupo="lenguaje",
                        que="banco de C, C++ y Rust: tests de equivalencia bit a bit con la referencia numpy que pasan",
                        registrado=reg, reproducido=rep, detalle=r, tolerancia=0, tipo_tolerancia="igualdad exacta",
                        pasa=ok, estado="pendiente" if ok is None else ("pasa" if ok else "no pasa"),
                        fuente_registrado="README.md de la referencia, sección 6.6"))
    return out


def _murio_mundo(e: str, r: dict) -> bool:
    """Como exp_mundo.murio."""
    b = e.split("_")[0]
    if b == "gk":
        return not all(r[g]["vivio"] for g in ("control", "malestar", "dolor"))
    if b == "saciedad":
        return r["vivio"] < 9000
    return not r["vivio"]


def _resumen_mundo(e: str, filas: list) -> dict:
    """Como exp_mundo.resumen, para un experimento."""
    fr = {}
    for f in filas:
        for k, v in (f.get("fracasos") or {}).items():
            if v is not None and k != "murio":
                fr.setdefault(k, []).append(bool(v))
    return {"semillas": [f["semilla"] for f in filas],
            "fracasos_por_regla (sobre los evaluables)": {k: f"{sum(v)}/{len(v)}" for k, v in fr.items()},
            "murieron": f"{sum(_murio_mundo(e, f) for f in filas)}/{len(filas)}"}


def _huella(d: dict) -> str:
    """sha256 del JSON canónico, sin campos de tiempo."""
    import hashlib
    d = {k: v for k, v in d.items() if "segundo" not in k and k not in ("seconds", "fecha")}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def informe_cmd(a) -> int:
    asegurar_ref()
    out = comparar(a.modo)
    p = SALIDA / "resultados.json"
    todo = json.loads(p.read_text()) if p.exists() else {}
    cpu = sum(json.loads(f.read_text())["cpu_s"] for c in elegidas(a.modo)
              if (f := CRUDO / "_costo" / (c["id"].replace("/", "__") + ".json")).exists()) / 60
    res = dict(pasan=sum(e["pasa"] is True for e in out), no_pasan=sum(e["pasa"] is False for e in out),
               pendientes=sum(e["pasa"] is None for e in out))
    todo["referencia"] = dict(commit=REF_SHA, rama=REF_RAMA, bateria_registrada=BAT_REG)
    todo[a.modo] = dict(generado=time.strftime("%Y-%m-%d %H:%M:%S"), resumen=res,
                        cpu_min_medido=round(cpu, 1), entradas=out)
    _guardar(p, todo)
    print(f"{a.modo}: {res['pasan']} pasan, {res['no_pasan']} no pasan, {res['pendientes']} pendientes; "
          f"CPU medida {cpu:.1f} min")
    for e in out:
        if e["pasa"] is False:
            print(f"  NO PASA  {e['id']}")
    return 0


# ====================================================================== entorno
def _ver(cmd) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def entorno_cmd(a=None) -> int:
    import numpy as np
    import scipy
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    rustc = shutil.which("rustc") or str(Path.home() / ".cargo" / "bin" / "rustc")
    cpu = {}
    for ln in (_git_free(["lscpu"]) or "").splitlines():
        k, _, v = ln.partition(":")
        if k.strip() in ("Model name", "CPU(s)", "Thread(s) per core", "Architecture", "L2 cache", "L3 cache"):
            cpu[k.strip()] = v.strip()
    flags = (_git_free(["sh", "-c", "grep -m1 '^flags' /proc/cpuinfo"]) or "").split(":")[-1].split()
    cpu["avx2"] = "avx2" in flags
    cpu["avx512f"] = "avx512f" in flags
    cpu["fma"] = "fma" in flags
    ent = dict(
        referencia=dict(commit=REF_SHA, rama=REF_RAMA, arbol_extraido=str(ARBOL.relative_to(ROOT))),
        python=platform.python_version(), implementacion=platform.python_implementation(),
        numpy=np.__version__, scipy=scipy.__version__, blas=_blas(),
        rustc=_ver([rustc, "--version"]), cargo=_ver([cargo, "--version"]), gcc=_ver(["gcc", "--version"]),
        gpp=_ver(["g++", "--version"]), clang=_ver(["clang", "--version"]),
        sistema=platform.platform(), cpu=cpu, hilos=ENV1, prioridad="nice -n 19, un proceso a la vez",
        compilacion=dict(
            nucleo_rust="nucleo/Cargo.toml [profile.release]: opt-level 3, codegen-units 1, lto fat, panic abort; "
                        "nucleo/.cargo/config.toml: -C target-cpu=native; IEEE estricto (Rust no contrae a FMA); "
                        "la compila bioelastic/dendritas/net.py con `cargo build --release`",
            nucleo_referencia_c="nucleo/ref: referencia C congelada solo para tests (python nucleo/sync.py)",
            banco_c_cpp="-O3 -march=native -ffp-contract=off (y -march=x86-64-v3 -mtune=native para callgrind); "
                        "C++ con -std=c++20; gcc, clang, g++ y clang++ (bench/lenguaje/build.py)",
            banco_rust="release, -C target-cpu=native (y x86-64-v3), lto fat, codegen-units 1 "
                       "(bench/lenguaje/rust/Cargo.toml, .cargo/config.toml)"),
        semillas=dict(
            bateria="0 a 4 (experiments/exp_estabilidad.py SEMILLAS); el orden de los datos de cada prueba sale de la semilla",
            dendritas="0 a 4; np.random.default_rng(semilla) para el orden; Philox por contador en el núcleo Rust",
            xor_evaluacion="default_rng(10 000 + semilla) para la evaluación, 20 000 + semilla para el crédito",
            mundo="mundo con semilla s, agente con 10 000 + s; medición final con 0 a 4, pilotos desde 100 "
                  "(results/mundo/criterios_fase3.json)",
            lenguaje="casos (núcleo, N, K, pasos, semilla) fijos en bench/lenguaje/test_equivalencia.py"),
        datos=DATOS, huellas_sha256=_huellas())
    _guardar(SALIDA / "entorno.json", ent)
    return 0


def _huellas() -> dict:
    """sha256 de los archivos de datos que leen las condiciones medidas."""
    import hashlib
    pats = ["data/mnist/*.gz", "data/fashion/*.gz", "data/cifar10/*.bin", "ext_data/corpus/babyberta/aochildes.txt"]
    out = {}
    for pat in pats:
        for f in sorted(ROOT.glob(pat)):
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 20), b""):
                    h.update(b)
            out[str(f.relative_to(ROOT))] = h.hexdigest()
    return out


def _git_free(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _blas() -> str | None:
    try:
        import numpy as np
        cfg = np.show_config(mode="dicts")
        b = cfg.get("Build Dependencies", {}).get("blas", {})
        return f"{b.get('name')} {b.get('version')}".strip()
    except Exception:
        return None


DATOS = {
    "MNIST": dict(
        origen="https://raw.githubusercontent.com/fgnt/mnist/master/ (bioelastic/datasets.py, load_mnist)",
        ruta="data/mnist/*-ubyte.gz", forma="uint8 28x28; 60 000 de entrenamiento y 10 000 de test",
        usos="batería: suma_mnist_3000 (pares de train[:55000] en el orden de la semilla; validación: pares de "
             "train[55000:]); sin_etiquetas y anclas_L3_k3 (exp_integration.Digitos: validación train[:10000]); "
             "olvido (clases 0-9 de exp_continual.load_data)"),
    "Fashion-MNIST": dict(
        origen="https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/ (load_fashion)",
        ruta="data/fashion/*-ubyte.gz", forma="uint8 28x28; 60 000 de entrenamiento y 10 000 de test",
        preprocesamiento=dict(
            bateria_y_fase1="ImageEncoder((28, 28), blur=0.4): x / max, filtro gaussiano sigma 0.4 y otra vez / max "
                            "(exp_vision.encoder, diag_depth.encoder)",
            dendritas_fase3="x / 255 como vector de 784 en float32 (exp_dendritas.fashion_run)"),
        particion="flujo: train[:55000] en el orden de default_rng(semilla).permutation; validación: train[55000:] "
                  "(últimas 5 000); sonda ridge entrenada sobre las últimas 5 000 imágenes del flujo con la red "
                  "congelada; el test no se usa",
        olvido="exp_consolidation.split_data: 500 imágenes por clase de train como validación, permutación fija "
               "default_rng([1234, clase]), clases 10-19 = Fashion"),
    "CIFAR-10": dict(
        origen="https://raw.githubusercontent.com/NTU-ALComLab/IWLS2021/main/data/raw_bin/ (load_cifar10)",
        ruta="data/cifar10/data_batch_{1..5}.bin y test_batch.bin", forma="uint8 32x32x3",
        preprocesamiento="cifar_gris (exp_dendritas4.load): media de los 3 canales / 255, float32; vistas con "
                         "desplazamiento entero de hasta 2 px (relleno 0) y espejo horizontal al azar",
        particion="flujo: train[:45000][:10000] en el orden de la semilla, 10 pasadas; validación: últimas 5 000 de "
                  "train; sonda ridge sobre 5 000 imágenes del flujo sin aumento; el test no se usa"),
    "AO-CHILDES": dict(
        origen="corpus de BabyBERTa (ver experiments/battery/catalogo.json), sha1 "
               "277c8fd2da6417da66a490321369718cc5476a22 (battery/lenguaje.py CORPUS_SHA1)",
        ruta="ext_data/corpus/babyberta/aochildes.txt",
        particion="validación: bytes [-120 000, -60 000) del corpus; prueba: últimos 60 000 (no se usa); flujo: "
                  "emisiones del resto en el orden de default_rng(1000 + semilla), primeros n bytes "
                  "(battery/lenguaje_escala.py)"),
    "SCAN": dict(origen="github.com/brendenlake/SCAN, commit c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f",
                 ruta="ext_data/scan", usos="scan_p1 (experiments/exp_external.py, exp_composicion.py)"),
    "MLC": dict(origen="github.com/brendenlake/MLC, commit 34837ccb06c855bb29558ad99bb1cef70debd559 "
                       "(data_human/few_shot)", ruta="ext_data/mlc", usos="prueba mlc"),
    "mini-SCAN y Thinker": dict(origen="generados por el código con la semilla (sin archivos)"),
    "mundo digital": dict(origen="simulado por bioelastic/mundo con la semilla (sin archivos)"),
    "banco de lenguajes": dict(origen="estados sintéticos generados por bench/lenguaje/ref_numpy.py con la semilla del caso"),
    "cachés": "el árbol extraído tiene ext_data/cache vacío: no se reutiliza ninguna caché de resultados",
}


# ====================================================================== principal
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="accion", required=True)
    for n in ("correr", "informe", "listar"):
        p = sub.add_parser(n)
        p.add_argument("--modo", choices=("rapido", "completo"), default="rapido")
        p.add_argument("--grupos", default="")
        p.add_argument("--minutos", type=float, default=None)
    sub.add_parser("entorno")
    sub.add_parser("preparar")
    u = sub.add_parser("_cond")
    u.add_argument("--id", required=True)
    a = ap.parse_args(argv)
    return dict(correr=correr, informe=informe_cmd, listar=listar, entorno=entorno_cmd, _cond=cond,
                preparar=lambda a: (preparar(), 0)[1])[a.accion](a)


if __name__ == "__main__":
    sys.exit(main())
