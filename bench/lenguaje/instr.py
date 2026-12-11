"""Instrucciones por paso y por evento sináptico, contadas por valgrind/callgrind sólo dentro de
lenguaje_timed (--toggle-collect). Es determinista e insensible a la contención de la máquina.

Sin PMU en esta VM no hay ciclos ni instrucciones de hardware. Valgrind 3.22 no decodifica AVX-512,
así que se cuentan los binarios AVX2 (build/v3, -march=x86-64-v3 / target-cpu=x86-64-v3), que dan
el mismo resultado bit a bit (test_equivalencia.py). Un hilo. Ventana: 5 pasos de calentamiento y
luego `pasos` medidos, la misma para todos los lenguajes (misma simulación).

python instr.py  ->  results/lenguaje/instrucciones.json
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as _build  # noqa: E402

RES = HERE.parents[1] / "results" / "lenguaje"
CONFIGS = {"a": [(1000, 100, 50), (1000, 1000, 20), (10000, 100, 20), (10000, 1000, 5), (100000, 100, 5)],
           "b": [(1000, 100, 20), (1000, 1000, 5), (10000, 100, 5), (10000, 1000, 2), (100000, 100, 2)],
           "c": [(1000, 0, 20), (10000, 0, 3)]}


def count(name, kern, N, K, steps):
    p = subprocess.run(["nice", "-n", "19", "valgrind", "--tool=callgrind", "--toggle-collect=lenguaje_timed",
                        "--callgrind-out-file=/dev/null", str(HERE / "build" / "v3" / name),
                        kern, str(N), str(K), str(steps), "1", "1", "1", "5"],
                       capture_output=True, text=True, timeout=7200)
    m = re.search(r"Collected\s*:\s*(\d+)", p.stderr)
    d = json.loads(p.stdout)
    return int(m.group(1)), d["syn_total"], d["checksum"]


def main(argv):
    path = RES / "instrucciones.json"
    out = json.loads(path.read_text()) if path.exists() else {"nota": __doc__.strip(), "medidas": {}}
    names = list(_build.targets("v3"))
    for kern, cfgs in CONFIGS.items():
        for N, K, steps in cfgs:
            for name in names:
                key = f"{name}|{kern}|{N}|{K}"
                if key in out["medidas"]:
                    continue
                ins, syn, cs = count(name, kern, N, K, steps)
                out["medidas"][key] = {"bin": name, "kernel": kern, "N": N, "K": K, "pasos": steps, "instrucciones": ins,
                                       "syn": syn, "instr_por_paso": ins / steps,
                                       "instr_por_evento": ins / syn if syn else None, "checksum": cs}
                print(key, f"{ins / steps:.4g} instr/paso", flush=True)
                RES.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
