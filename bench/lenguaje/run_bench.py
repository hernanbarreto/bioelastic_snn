"""Banco de tiempos: todas las variantes, intercaladas por rondas para que la contención de la
máquina (2 CPU compartidas) caiga parejo sobre todos los lenguajes.

Cada proceso: construye, calienta, mide 3 repeticiones de `pasos` en el propio proceso (getrusage:
CPU de usuario de todos los hilos; también pared). Se agregan líneas JSON a
results/lenguaje/crudo/<núcleo>.jsonl (una por proceso, con su ronda), así nada se pierde si se corta.

python run_bench.py [--rondas 5] [--nucleos a,b,c] [--solo nombre1,nombre2] [--un-hilo]
  --un-hilo: sin las corridas de 2 hilos (no entran en la regla; con la máquina cargada su
  escalado en pared no es interpretable y le quitan CPU a los otros agentes).
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as _build  # noqa: E402

RES = HERE.parents[1] / "results" / "lenguaje"
RAW = RES / "crudo"
SEED = 1
CONFIGS = {
    "a": [(1000, 100), (1000, 1000), (10000, 100), (10000, 1000), (100000, 100), (100000, 1000)],
    "b": [(1000, 100), (1000, 1000), (10000, 100), (10000, 1000), (100000, 100), (100000, 1000)],
    "c": [(100, 0), (1000, 0), (10000, 0)],
}
TARGET_C = 0.25     # s de CPU por repetición para la versión C optimizada
TARGET_PY = 1.0     # s de CPU por repetición para numpy (referencia; más lenta)
# bytes por sinapsis, aproximados, para no lanzar lo que no entra en memoria (pico de construcción)
BPS = {"a": {"opt": 20, "opt-unchecked": 20, "idiom": 40, "numpy": 48},
       "b": {"opt": 16, "opt-unchecked": 16, "idiom": 28, "numpy": 52}}


def mem_avail_mb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024
    return 0


def need_mb(kern, N, K, variant):
    if kern == "c":
        return N * 3 // 1000 + 50
    return int(N * 0.75 * K * BPS[kern][variant] / 2**20) + 100


def cmd_for(name, kern, N, K, steps, th, warm):
    args = [kern, str(N), str(K), str(steps), "3", str(th), str(SEED), str(warm)]
    if name == "numpy":
        return [sys.executable, str(HERE / "ref_numpy.py"), *args]
    return [str(HERE / "build" / name), *args]


def run(cmd, timeout=1800):
    p = subprocess.run(["nice", "-n", "19", *cmd], capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-500:])
    return json.loads(p.stdout)


def calibrate(kerns):
    """Pasos por repetición para cada configuración, a partir de un piloto con C (gcc) y numpy."""
    path = RES / "pasos.json"
    steps = json.loads(path.read_text()) if path.exists() else {}
    for kern in kerns:
        for N, K in CONFIGS[kern]:
            key = f"{kern}-{N}-{K}"
            if key in steps:
                continue
            d = run(cmd_for("c_gcc_opt", kern, N, K, 5, 1, 2))
            tc = sorted(r["user"] for r in d["reps"])[1] / 5
            sc = int(min(20000, max(3, round(TARGET_C / max(tc, 1e-7)))))
            if mem_avail_mb() > need_mb(kern, N, K, "numpy") + 1500:
                dp = run(cmd_for("numpy", kern, N, K, 2, 1, 1))
                tp = sorted(r["user"] for r in dp["reps"])[1] / 2
                sp = int(min(sc, max(2, round(TARGET_PY / max(tp, 1e-7)))))
            else:
                sp = 2
            steps[key] = {"compilado": sc, "numpy": sp, "piloto_c_s_por_paso": tc}
            print("calibrado", key, steps[key], flush=True)
            RES.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(steps, indent=1))
    return steps


def variant_of(name):
    if name == "numpy":
        return "numpy"
    return "opt-unchecked" if name.endswith("unchecked") else ("idiom" if name.endswith("idiom") else "opt")


def main(argv):
    rondas = int(argv[argv.index("--rondas") + 1]) if "--rondas" in argv else 5
    kerns = argv[argv.index("--nucleos") + 1].split(",") if "--nucleos" in argv else ["a", "b", "c"]
    solo = argv[argv.index("--solo") + 1].split(",") if "--solo" in argv else None
    un_hilo = "--un-hilo" in argv
    RAW.mkdir(parents=True, exist_ok=True)
    steps = calibrate(kerns)
    names = [n for n in _build.targets()] + ["numpy"]
    if solo:
        names = [n for n in names if n in solo]
    rng = random.Random(12345)
    for kern in kerns:
        for N, K in CONFIGS[kern]:
            st = steps[f"{kern}-{N}-{K}"]
            items = []
            for n in names:
                items.append((n, 1))
                if not un_hilo and kern != "c" and variant_of(n) in ("opt", "opt-unchecked"):
                    items.append((n, 2))
            for r in range(rondas):
                rng.shuffle(items)
                for name, th in items:
                    v = variant_of(name)
                    s = st["numpy"] if name == "numpy" else st["compilado"]
                    rec = {"ronda": r, "bin": name, "kernel": kern, "N": N, "K": K, "threads": th, "fecha": time.time()}
                    need = need_mb(kern, N, K, v)
                    if mem_avail_mb() < need + 800:
                        rec["omitido"] = f"memoria: necesita ~{need} MB, disponibles {mem_avail_mb()} MB"
                    else:
                        try:
                            rec.update(run(cmd_for(name, kern, N, K, s, th, max(1, s // 4))))
                            rec["ronda"], rec["bin"] = r, name
                        except Exception as e:  # noqa: BLE001
                            rec["error"] = str(e)[-300:]
                    with open(RAW / f"{kern}.jsonl", "a") as f:
                        f.write(json.dumps(rec) + "\n")
                print(time.strftime("%H:%M:%S"), kern, N, K, "ronda", r, "lista", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
