"""Bibliotecas del núcleo y comparación bit a bit en cada llamada.

Bibliotecas (todas con la misma API C: run, seed):
  c-fast       el C de dendritas como lo compila su net.py (-O3 -march=native -ffast-math)
  c            el C de dendritas en IEEE estricto (-O3 -march=native -ffp-contract=off)
  c-contador   el mismo C estricto con el azar por contador (_core_contador.c, derivado por sync.py)
  rust         el puerto, azar por contador (símbolos run/seed: lo que cargará net.py)
  rust-xorshift  el puerto con el azar original (run_xorshift/seed_xorshift)
  dual-xorshift  c contra rust-xorshift; dual-contador: c-contador contra rust. Cada llamada
               corre las dos sobre copias idénticas del estado y compara todo bit a bit.

Uso con el envoltorio de dendritas: reemplazar `net._load` por `lambda: cargar(modo)`.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE / "ref" / "dendritas" / "_core.c"
CORE_CTR = HERE / "ref" / "dendritas" / "_core_contador.c"
RUST_SO = HERE / "target" / "release" / "libnucleo_dendritas.so"
FLAGS = {"c-fast": ["-O3", "-march=native", "-ffast-math"],
         "c": ["-O3", "-march=native", "-ffp-contract=off"],
         # AVX2, para contar instrucciones con valgrind (que no decodifica AVX-512)
         "c-fast-v3": ["-O3", "-march=x86-64-v3", "-mtune=native", "-ffast-math"],
         "c-v3": ["-O3", "-march=x86-64-v3", "-mtune=native", "-ffp-contract=off"]}
RUST_V3_SO = HERE / "target-v3" / "release" / "libnucleo_dendritas.so"

COMPARACIONES = {"run": 0, "seed": 0}


class Diferencia(Exception):
    """C y Rust no dieron lo mismo. No es AssertionError a propósito: así ningún xfail de una
    aserción estadística de los tests de dendritas puede taparla."""


def _compile_c(modo, core=None):
    core = core or CORE
    src = core.read_bytes()
    tag = hashlib.sha1(src + " ".join(FLAGS[modo]).encode()).hexdigest()[:12]
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    so = out / f"{core.stem}_{modo}_{tag}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.check_call(["nice", "-n", "19", "gcc", *FLAGS[modo], "-shared", "-fPIC", str(core), "-o", str(tmp), "-lm"])
        tmp.replace(so)
    return str(so)


def _rust():
    if not RUST_SO.exists():
        env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
        subprocess.run(["nice", "-n", "19", "cargo", "build", "--release", "--quiet"], cwd=HERE, env=env, check=True)
    return str(RUST_SO)


def _rust_v3():
    if not RUST_V3_SO.exists():
        env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}",
                   RUSTFLAGS="-C target-cpu=x86-64-v3", CARGO_TARGET_DIR=str(HERE / "target-v3"))
        subprocess.run(["nice", "-n", "19", "cargo", "build", "--release", "--quiet"], cwd=HERE, env=env, check=True)
    return str(RUST_V3_SO)


class _Lib:
    """run/seed de una biblioteca (con sufijo opcional: run_xorshift, seed_xorshift)."""

    def __init__(self, path, sufijo=""):
        self.cdll = C.CDLL(path)
        self.run = getattr(self.cdll, "run" + sufijo)
        self.run.restype = C.c_int
        self.run.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_int, C.c_int]
        self.seed = getattr(self.cdll, "seed" + sufijo)
        self.seed.argtypes = [C.c_void_p, C.c_uint64]


def _rust_perfil(perfil):
    """'debug' (control de límites en todo, columna_segura) o 'seguro' (release con la
    característica columna_segura)."""
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    if perfil == "debug":
        so = HERE / "target" / "debug" / "libnucleo_dendritas.so"
        cmd = ["cargo", "build", "--quiet"]
    else:
        so = HERE / "target-seguro" / "release" / "libnucleo_dendritas.so"
        cmd = ["cargo", "build", "--release", "--quiet", "--features", "columna_segura"]
        env["CARGO_TARGET_DIR"] = str(HERE / "target-seguro")
    subprocess.run(["nice", "-n", "19", *cmd], cwd=HERE, env=env, check=True)
    return str(so)


def _cdll(path, sufijo=""):
    return _Lib(path, sufijo)


def _arrays(s):
    """Vistas numpy de todos los arrays que el núcleo puede leer o escribir, a partir del struct."""
    L, T = s.L, s.T
    n = [s.n[i] for i in range(L + 1)]
    m = [s.m[i] for i in range(L + 1)]
    U = [n[i] // m[i] for i in range(L + 1)]
    out = {}

    def add(name, pp, l, size, ctype=C.c_float):
        if not pp:
            return
        p = pp[l]
        if p and size > 0:
            out[f"{name}[{l}]"] = np.ctypeslib.as_array(C.cast(p, C.POINTER(ctype)), (size,))

    for l in range(L + 1):
        for f in ("bias", "wpv", "abias", "v", "u", "thr", "xpre", "erate", "cnt_e", "cnt_b", "avar"):
            add(f, getattr(s, f), l, n[l])
        add("refr", s.refr, l, n[l], C.c_int)
        for f in ("rec_e", "rec_b", "rec_u", "rec_x"):
            add(f, getattr(s, f), l, T * n[l])
        if l >= 1:
            add("WT", s.WT, l, U[l - 1] * U[l])
        if 1 <= l <= L - 1:
            src = L if s.direct else l + 1          # direct: el apical de l recibe de la salida
            add("YT", s.YT, l, U[src] * U[l])
            add("ST", s.ST, l, U[src] * U[l])
            if s.lg and s.lg[l] > 0:                # inhibición lateral (H-b)
                add("LM", s.LM, l, n[l] * s.lg[l])
    return out


class Dual:
    """Corre C estricto y Rust sobre el mismo estado; deja en el estado el resultado (igual)."""

    def __init__(self, azar="contador"):
        if azar == "contador":
            self.c = _cdll(_compile_c("c", CORE_CTR))
            self.r = _cdll(_rust())
        else:
            self.c = _cdll(_compile_c("c"))
            self.r = _cdll(_rust(), "_xorshift")

    def seed(self, ref, s):
        st = ref._obj
        self.c.seed(ref, s)
        rc = tuple(st.rng)
        self.r.seed(ref, s)
        if tuple(st.rng) != rc:
            raise Diferencia(f"seed: rng C {rc} != Rust {tuple(st.rng)}")
        COMPARACIONES["seed"] += 1

    def run(self, ref, x, label, classes, learn):
        st = ref._obj
        arr = _arrays(st)
        snap = {k: a.copy() for k, a in arr.items()}
        rng0 = tuple(st.rng)
        code_c = self.c.run(ref, x, label, classes, learn)
        res_c = {k: a.copy() for k, a in arr.items()}
        rng_c = tuple(st.rng)
        for k, a in arr.items():
            a[...] = snap[k]
        st.rng[0], st.rng[1] = rng0
        code_r = self.r.run(ref, x, label, classes, learn)
        if code_r != code_c:
            raise Diferencia(f"código de retorno: C {code_c}, Rust {code_r}")
        diff = []
        for k, a in arr.items():
            b = res_c[k]
            if a.view(np.uint32).tobytes() != b.view(np.uint32).tobytes():
                bad = np.flatnonzero(a.view(np.uint32) != b.view(np.uint32))
                diff.append(f"{k}: {bad.size} elementos (primero {bad[0]}: C {b[bad[0]]!r}, Rust {a[bad[0]]!r})")
        if diff:
            raise Diferencia("C y Rust difieren:\n  " + "\n  ".join(diff))
        if tuple(st.rng) != rng_c:
            raise Diferencia(f"rng distinto: C {rng_c}, Rust {tuple(st.rng)}")
        COMPARACIONES["run"] += 1
        return code_c


def cargar(modo):
    if modo.startswith("dual"):
        return Dual(modo.split("-", 1)[1] if "-" in modo else "contador")
    if modo == "rust":
        return _cdll(_rust())
    if modo in ("rust-debug", "rust-seguro"):
        return _cdll(_rust_perfil(modo.split("-")[1]))
    if modo == "rust-xorshift":
        return _cdll(_rust(), "_xorshift")
    if modo == "rust-v3":
        return _cdll(_rust_v3())
    if modo == "c-contador":
        return _cdll(_compile_c("c", CORE_CTR))
    if modo == "c-contador-v3":
        return _cdll(_compile_c("c-v3", CORE_CTR))
    return _cdll(_compile_c(modo))
