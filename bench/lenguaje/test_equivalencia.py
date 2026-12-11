"""Equivalencia bit a bit entre lenguajes: cada binario compilado, con 1 y 2 hilos, debe dar el
mismo checksum de todo el estado (y el mismo número de eventos sinápticos) que la referencia numpy.

Configuraciones chicas pero que ejercitan todo: fan-in variable, K no múltiplo de 8, ráfagas,
refractario, PV/SST; en el mundo, muertes, cambios de contexto, reorganización con caducidad
(más de 300 pasos) y corrupción. Correr con: python -m pytest bench/lenguaje/test_equivalencia.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
sys.path.insert(0, str(HERE))
import build as _build  # noqa: E402
import ref_numpy  # noqa: E402

BINS = list(_build.targets())
# binarios AVX2 (x86-64-v3) que se usan para contar instrucciones con callgrind: deben ser iguales
BINS += [f"v3/{b}" for b in _build.targets("v3")]
# (núcleo, N, K, pasos, semilla)
CASES = [("a", 1000, 100, 40, 7), ("a", 777, 37, 60, 11), ("a", 2000, 1000, 15, 3),
         ("b", 1000, 100, 20, 7), ("b", 777, 37, 30, 11), ("b", 1500, 1000, 5, 3),
         ("c", 200, 0, 420, 7), ("c", 1000, 0, 120, 11), ("c", 37, 0, 700, 5)]


@lru_cache(maxsize=None)
def _built():
    if not all((BUILD / b).exists() for b in BINS):
        _build.main(["--v3"])
    return True


def _run_bin(name, kern, N, K, steps, seed, th):
    _built()
    out = subprocess.run([str(BUILD / name), kern, str(N), str(K), str(steps), "1", str(th), str(seed), "0"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


@lru_cache(maxsize=None)
def _ref(kern, N, K, steps, seed):
    k = ref_numpy.KERNELS[kern](N, K, seed)
    for _ in range(steps):
        k.step()
    tot, parts = ref_numpy.checksum(k.state())
    return f"{tot:016x}", [f"{p:016x}" for p in parts], k.syn


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0]}-N{c[1]}-K{c[2]}")
@pytest.mark.parametrize("name", BINS)
@pytest.mark.parametrize("th", [1, 2])
def test_bit_a_bit(name, case, th):
    if th == 2 and ("idiom" in name or case[0] == "c"):
        pytest.skip("las versiones idiomáticas y el núcleo c son de un hilo")
    kern, N, K, steps, seed = case
    total, parts, syn = _ref(kern, N, K, steps, seed)
    d = _run_bin(name, kern, N, K, steps, seed, th)
    assert d["parts"] == parts, f"{name}: difiere en los arrays {[i for i, (a, b) in enumerate(zip(d['parts'], parts)) if a != b]}"
    assert d["checksum"] == total
    assert d["syn_total"] == syn


def test_el_estado_cambia():
    """Control: el checksum depende de la semilla y de los pasos (no es una constante)."""
    a = _ref("a", 1000, 100, 40, 7)[0]
    assert a != _ref("a", 1000, 100, 40, 8)[0] and a != _ref("a", 1000, 100, 39, 7)[0]
    c = _ref("c", 200, 0, 420, 7)[0]
    assert c != _ref("c", 200, 0, 419, 7)[0]
