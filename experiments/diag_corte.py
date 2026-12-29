"""Diagnóstico: ¿cuántas veces una rama que sabe Atrapar queda afuera de la búsqueda por el corte de parecido? Semillas ya leídas: orienta, no confirma.

    BIOELASTIC_NUCLEO=1 python experiments/diag_corte.py correr v06|hr_todo espejo|familia_espejo 0|1|2|3 [desde hasta]

afuera, el prototipo (solo en Rust, apagado en todo lo demás): 0, la red como es, con cada rama examinada sola; 1, después de las que entran prueba las que el
corte dejó afuera, por parecido; 2, también las que no tienen corte; 3, solo la más parecida de las que tienen corte.
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
red, guion, afuera = sys.argv[2], sys.argv[3], int(sys.argv[4])
if afuera == 0:
    os.environ["BIOELASTIC_SOLAS"] = "1"
os.environ["BIOELASTIC_AFUERA"] = str(afuera)
import exp_mapa as M  # noqa: E402,F401
import exp_version07 as V  # noqa: E402

J, X = V.A.J, V.X
SEM = {"espejo": (128400, 128500), "familia_espejo": (128300, 128400)}[guion]
PUB = {("v06", "espejo"): J.N.RAIZ / "results/version06/espejo/v06", ("v06", "familia_espejo"): J.N.RAIZ / "results/version06/familia_espejo/v06",
       ("hr_todo", "familia_espejo"): pathlib.Path("/home/claude/v7esp/familia_espejo/hr_todo")}.get((red, guion))
SAL = J.N.RAIZ / "results" / "corte" / guion / (f"{red}_{afuera}" + ("_mapas" if "otra" in sys.argv else ""))
X.CONDICIONES["_d"] = X.con_cuerpo({} if red == "v06" else dict(X.CONDICIONES[red]), guion)
C = J.XE.criterios(guion)[1]
a, b = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else SEM
for s in range(a, b):
    f = SAL / f"s{s}.json"
    if f.exists() and "otra" not in sys.argv:
        continue
    r = X.vivir_motor(guion, "_d", s, C)
    o = {"sabe_final": r["sabe_final"], "ramas": r["ramas"], "fases": [{k: x[k] for k in ("nombre", "t0", "t1", "domina", "intentos", "t_racha", "acierto", "sabe") if k in x} for x in r["fases"]]}
    if afuera == 0:
        o.update({k: r[k] for k in ("traza", "saben", "buscas", "examen_final")})
        if PUB is not None:
            v = json.loads((PUB / f"s{s}.json").read_text())
            o["igual"] = r["sabe_final"] == v["sabe_final"] and [x["intentos"] for x in r["fases"]] == [x["intentos"] for x in v["fases"]]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(o))
    print(red, guion, afuera, s, o.get("igual"), flush=True)
