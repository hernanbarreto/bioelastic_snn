"""Sincroniza la copia de referencia del núcleo de dendritas y verifica la igualdad bit a bit.

El agente dendritas sigue cambiando su núcleo en origin/agent/dendritas. Este script:
  1. trae esa rama (sólo lectura: no la toca),
  2. copia _core.c, net.py, rate.py, __init__.py y tests/test_dendritas.py a nucleo/ref/
     (los tests con la importación cambiada a la copia),
  3. anota el commit de origen en nucleo/ref/origen.json,
  4. compila el puerto en Rust y corre nucleo/ con pytest: en cada llamada a run() se ejecutan
     el C (IEEE estricto) y el Rust sobre copias idénticas del estado y se comparan todos los
     arrays bit a bit; además pasan los asserts propios de los tests de dendritas.

Si el C cambió, los tests fallan y dicen en qué array y capa: el puerto hay que actualizarlo
a mano (y volver a correr esto). Salida: 0 si todo es igual.

python nucleo/sync.py [--sin-fetch]
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REF = HERE / "ref"
FILES = {"bioelastic/dendritas/__init__.py": "dendritas/__init__.py",
         "bioelastic/dendritas/_core.c": "dendritas/_core.c",
         "bioelastic/dendritas/net.py": "dendritas/net.py",
         "bioelastic/dendritas/rate.py": "dendritas/rate.py",
         "tests/test_dendritas.py": "test_dendritas.py"}
BRANCH = "agent/dendritas"


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], check=True, capture_output=True, text=True).stdout


def sync(fetch=True):
    if fetch:
        git("fetch", "-q", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    rev = git("rev-parse", f"origin/{BRANCH}").strip()
    (REF / "dendritas").mkdir(parents=True, exist_ok=True)
    (REF / "__init__.py").write_text('"""Copia de referencia del núcleo de agent/dendritas (ver origen.json)."""\n')
    for src, dst in FILES.items():
        txt = git("show", f"{rev}:{src}")
        if dst == "test_dendritas.py":
            txt = txt.replace("bioelastic.dendritas", "ref.dendritas")
        (REF / dst).write_text(txt)
    core = (REF / "dendritas" / "_core.c").read_bytes()
    old = json.loads((REF / "origen.json").read_text()) if (REF / "origen.json").exists() else {}
    info = {"rama": BRANCH, "commit": rev, "sha1_core": hashlib.sha1(core).hexdigest(),
            "sincronizado": time.strftime("%Y-%m-%d %H:%M:%S")}
    (REF / "origen.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    changed = old.get("sha1_core") != info["sha1_core"]
    estado = "primera sincronización" if not old else ("CAMBIÓ desde la última sincronización" if changed else "sin cambios")
    print(f"origen {rev[:10]}; _core.c: {estado}")
    return info


def build_rust():
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    subprocess.run(["nice", "-n", "19", "cargo", "build", "--release", "--quiet"], cwd=HERE, env=env, check=True)


def main(argv):
    sync(fetch="--sin-fetch" not in argv)
    build_rust()
    r = subprocess.run(["nice", "-n", "19", sys.executable, "-m", "pytest", "-q", str(HERE)], cwd=REPO)
    print("IGUALES bit a bit" if r.returncode == 0 else "DIFERENCIAS o fallas: ver arriba")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
