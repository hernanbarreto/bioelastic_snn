"""Videos de la versión 0.4.0 en Pong, CartPole, Acrobot y MountainCar, con el formato de los anteriores (README 6.37).

La semilla no se elige mirando: es la vida típica de la 0.4.0 en la prueba de versión, la más cercana a la mediana de cada juego
(a igual distancia, la de número menor). Las tres redes viven la misma semilla. La vida grabada tiene que dar el mismo número que la medida.

  python experiments/videos_v04.py [pong carro acrobot montana]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_bateria as XB  # noqa: E402
import exp_pong as XP  # noqa: E402
import juegos_video as JV  # noqa: E402
import pong_video as PV  # noqa: E402
from bioelastic.mundo import acrobot  # noqa: E402
from bioelastic.mundo.pong import VERSIONES  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
MED = RAIZ / "results" / "capas" / "version04"
SAL = RAIZ / "results" / "version04" / "videos"
PASOS = {"pong": 150_000, "carro": 50_000, "acrobot": 200_000, "montana": 100_000}
LARGO = {"carro": 400, "acrobot": 500, "montana": 400}
XB.JUEGOS["acrobot"] = dict(mod=acrobot, cfg=acrobot.ConfigAcrobot, mundo=acrobot.MundoAcrobot, controles={})
VERSIONES["v040"] = {}


def tipica(juego):
    k = "nivel" if juego == "pong" else "final"
    R = {r["semilla"]: r[k] for f in (MED / juego).glob("v04_*.json") for r in json.loads(f.read_text())}
    m = float(np.median(list(R.values())))
    s = min(R, key=lambda i: (abs(R[i] - m), i))
    return s, R[s], m


def grabar(juego, cond, s):
    f = SAL / "registros" / f"{juego}_{cond}_s{s}.json"
    if f.exists():
        return json.loads(f.read_text())
    codigo = "v0.4.0 · " + subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True).stdout.strip()
    comun = {"juego": juego, "version": cond, "semilla": s, "tipo_semilla": "medición", "pasos": PASOS[juego], "codigo": codigo}
    if juego == "pong":
        r = XP.una_vida(cond, s, PASOS["pong"], 10_000, True, desde=50_000, fija=50_000)
        reg = {**comun, "cfg": r["cfg"], "grabacion": r["grabacion"], "escalones": r["escalones"], "medida": r["evolucion"].get("nivel_final", 0)}
    else:
        r = XB.una_vida(juego, cond, s, PASOS[juego], LARGO[juego])
        E = XB.episodios_de(r)
        fin = [e[2] for e in E if e[1] > 0.8 * PASOS[juego]] or [E[-1][2]]
        reg = {**comun, "cfg": dict(XB.JUEGOS[juego]["cfg"]().__dict__), "grabacion": r["grabacion"], "medida": float(np.mean(fin))}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(reg, default=float))
    return reg


def gif(mp4, salida, desde, dura=6):
    """El fragmento de la galería: 360 px, 10 cuadros por segundo."""
    filtro = "fps=10,scale=360:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(desde), "-t", str(dura), "-i", str(mp4), "-filter_complex", filtro, str(salida)], check=True)


def main(*juegos):
    for j in juegos or PASOS:
        s, medida, mediana = tipica(j)
        R = [grabar(j, c, s) for c in ("v040", "v030", "azar")]
        if abs(R[0]["medida"] - medida) > 1e-6:
            raise SystemExit(f"{j}: la vida grabada da {R[0]['medida']} y la medida {medida}")
        c = SAL / f"{j}_comparacion_s{s}.mp4"
        V = PV if j == "pong" else JV
        V.video_comparar(R, str(c))
        V.videos_ventanas(R[0], SAL, f"{j}_v040_s{s}")
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(c)], capture_output=True, text=True).stdout)
        gif(c, RAIZ / "results" / "galeria" / f"v040_{j}_comparacion.gif", max(0.0, dur - 6.5))
        print(j, "semilla", s, "mediana", mediana, {r["version"]: r["medida"] for r in R}, c, f"{dur:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
