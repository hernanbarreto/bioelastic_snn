"""Lo que se publica es lo que se midió: repite con este código vidas ya guardadas de la versión vigente (registro 6.43) y exige las mismas medidas.

    python experiments/verificar.py [vidas por mundo] [carpeta de resultados]

La red se pide sin argumentos, que es como se usa. Las guardadas se corrieron con las piezas escritas enteras (`hr_todo`).
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exp_version07 as V  # noqa: E402, I001  primero: prepara el entorno del núcleo antes de NumPy
import bancos060 as B  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
R = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else V.SALIDA
V.X.CONDICIONES["vigente"] = {}
iguales = distintas = 0


def mira(m: str, s: int, f: pathlib.Path, corre) -> None:
    global iguales, distintas
    if not f.exists():
        print(m, s, "sin medir", flush=True)
        return
    x, y = V.EN._limpia(json.loads(f.read_text())), V.EN._limpia(json.loads(json.dumps(corre(), default=float)))
    x.pop("sin_red", None)                                                       # el control sin red de los bancos se corre aparte
    d = {k for k in {*x, *y} if repr(x.get(k)) != repr(y.get(k))}               # se comparan como texto: nan es igual a nan
    iguales, distintas = iguales + (not d), distintas + bool(d)
    if d:
        print(m, s, "DISTINTA", sorted(d), flush=True)


for m in V.CR["mundos"]:
    if m in ("elegir", "un_eje") or not (R / m / "hr_todo").exists():            # elegir guarda cadenas, y un_eje, el peso de dos ejes
        continue
    for s in V.semillas(m)[:n]:
        guion = m in (*V.GUIONES, V.VUELVE)
        mira(m, s, R / m / "hr_todo" / f"s{s}.json", lambda m=m, s=s, g=guion: V.X.vivir_motor(m, "vigente", s, V.criterios(m)) if g else
             V.A.vida(V.CR.get("como", {}).get(m, m), "vigente", s))
    print(m, "iguales hasta acá", iguales, "distintas", distintas, flush=True)
C = json.loads((V.X.RAIZ / "experiments" / "bancos07_criterios.json").read_text())["semillas"]
for m, (a, _) in C.items():
    for s in range(a, a + n):
        mira(m, s, R / "bancos" / m / f"s{s}.json", lambda m=m, s=s: B.MIDE[m](s))
    print(m, "iguales hasta acá", iguales, "distintas", distintas, flush=True)
sys.exit(distintas > 0)
