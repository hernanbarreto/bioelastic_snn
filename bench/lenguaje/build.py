"""Compila todas las variantes en bench/lenguaje/build/ y mide el tiempo de compilación desde cero.

python build.py            compila una vez (lo que usan los tests y el banco)
python build.py --v3       compila además en build/v3/ con -march=x86-64-v3 (AVX2, sin AVX-512):
                           son los binarios que se pasan por valgrind/callgrind para contar
                           instrucciones, porque valgrind 3.22 no decodifica AVX-512 (EVEX).
python build.py --medir 3  además mide 3 compilaciones desde cero de cada binario y escribe
                           results/lenguaje/compilacion.json (CPU de los procesos hijos y pared),
                           junto con líneas de código y cantidad de bloques unsafe por variante.
"""
from __future__ import annotations

import json
import os
import re
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
RES = HERE.parents[1] / "results" / "lenguaje"
CARGO = shutil.which("cargo") or "/root/.cargo/bin/cargo"
CFLAGS = ["-O3", "-march=native", "-ffp-contract=off"]
ARCH = {"native": (["-march=native"], None, ""), "v3": (["-march=x86-64-v3", "-mtune=native"], "-C target-cpu=x86-64-v3", "v3")}

C_SRC = {"opt": "c/kernels_opt.c", "idiom": "c/kernels_idiom.c"}
CPP_SRC = {"opt": "cpp/kernels_opt.cpp", "idiom": "cpp/kernels_idiom.cpp"}


def targets(arch="native"):
    flags, rustflags, sub = ARCH[arch]
    out = BUILD / sub if sub else BUILD
    cf = ["-O3", *flags, "-ffp-contract=off"]
    rs = f"-{sub}" if sub else ""
    t = {}
    for cc in ("gcc", "clang"):
        for v, src in C_SRC.items():
            t[f"c_{cc}_{v}"] = ([cc, *cf, f'-DLANG_NAME="c-{cc}"', f'-DVARIANT="{v}"', "c/harness.c", src,
                                 "-o", str(out / f"c_{cc}_{v}"), "-lm", "-lpthread"], None)
    for cxx, tag in (("g++", "gpp"), ("clang++", "clangpp")):
        for v, src in CPP_SRC.items():
            t[f"cpp_{tag}_{v}"] = ([cxx, "-std=c++20", *cf, f'-DLANG_NAME="cpp-{cxx}"', f'-DVARIANT="{v}"',
                                    "cpp/harness.cpp", src, "-o", str(out / f"cpp_{tag}_{v}"), "-lpthread"], None)
    t["rust_opt"] = ([CARGO, "build", "--release", "--quiet", "--bin", "opt"], (f"target{rs}", "opt", rustflags, out))
    t["rust_idiom"] = ([CARGO, "build", "--release", "--quiet", "--bin", "idiom"], (f"target{rs}", "idiom", rustflags, out))
    t["rust_opt_unchecked"] = ([CARGO, "build", "--release", "--quiet", "--bin", "opt", "--features", "unchecked"],
                               (f"target{rs}-unchecked", "opt", rustflags, out))
    return t


def build_one(name, cmd, rust, clean=False):
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    cwd = HERE
    if rust:
        cwd = HERE / "rust"
        env["CARGO_TARGET_DIR"] = str(cwd / rust[0])
        if rust[2]:
            env["RUSTFLAGS"] = rust[2]
        if clean:
            shutil.rmtree(cwd / rust[0], ignore_errors=True)
    c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    w0 = time.perf_counter()
    subprocess.run(["nice", "-n", "19", *cmd], cwd=cwd, env=env, check=True, stderr=subprocess.DEVNULL)
    w = time.perf_counter() - w0
    c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if rust:
        shutil.copy2(cwd / rust[0] / "release" / rust[1], rust[3] / name)
    return {"cpu": (c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime), "wall": w}


def code_stats():
    """Líneas de código no vacías ni de comentario puro, y bloques unsafe."""
    files = {"c_opt": ["c/kernels_opt.c", "c/setup.h"], "c_idiom": ["c/kernels_idiom.c", "c/setup.h"],
             "cpp_opt": ["cpp/kernels_opt.cpp", "cpp/common.hpp"], "cpp_idiom": ["cpp/kernels_idiom.cpp", "cpp/common.hpp"],
             "rust_opt": ["rust/src/opt.rs", "rust/src/common.rs"], "rust_idiom": ["rust/src/idiom.rs", "rust/src/common.rs"]}
    out = {}
    for k, fs in files.items():
        loc = unsafe = 0
        for f in fs:
            for line in (HERE / f).read_text().splitlines():
                s = line.strip()
                if s and not s.startswith(("//", "/*", "*")):
                    loc += 1
                unsafe += len(re.findall(r"\bunsafe\b\s*(\{|fn|impl)", line))
        out[k] = {"lineas": loc, "unsafe": unsafe}
    return out


def main(argv):
    BUILD.mkdir(exist_ok=True)
    if "--v3" in argv:
        (BUILD / "v3").mkdir(exist_ok=True)
        for name, (cmd, rust) in targets("v3").items():
            build_one(name, cmd, rust)
    n = int(argv[argv.index("--medir") + 1]) if "--medir" in argv else 0
    res = {}
    for name, (cmd, rust) in targets().items():
        if n == 0:
            build_one(name, cmd, rust)
            continue
        runs = [build_one(name, cmd, rust, clean=True) for _ in range(n)]
        cpu = [r["cpu"] for r in runs]; wall = [r["wall"] for r in runs]
        res[name] = {"cpu_mediana": statistics.median(cpu), "cpu_min": min(cpu), "cpu_max": max(cpu),
                     "pared_mediana": statistics.median(wall), "repeticiones": n}
        print(name, f"{statistics.median(cpu):.2f} s CPU", flush=True)
    if n:
        RES.mkdir(parents=True, exist_ok=True)
        ver = {c: subprocess.run([c, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
               for c in ("gcc", "g++", "clang", "clang++", "/root/.cargo/bin/rustc")}
        (RES / "compilacion.json").write_text(json.dumps(
            {"nota": "compilación desde cero de cada binario (núcleos a, b y c más el banco), nice 19, con la máquina "
                     "compartida; Rust incluye la biblioteca común y LTO fat con codegen-units=1. "
                     "Banderas C/C++: -O3 -march=native -ffp-contract=off; Rust: release, target-cpu=native.",
             "versiones": ver, "binarios": res, "codigo": code_stats()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
