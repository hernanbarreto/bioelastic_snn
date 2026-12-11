"""Hace importable la copia de referencia (nucleo/ref) y reemplaza la biblioteca que carga el
envoltorio de dendritas. Por defecto cada test corre dos veces, una por cada azar:
  xorshift  C de dendritas (estricto) contra Rust run_xorshift: el puerto sigue al C actual;
  contador  C derivado con Philox (estricto) contra Rust run: lo que entra en el cambio.
En cada llamada a run se comparan todos los arrays bit a bit. NUCLEO_MODO=c, c-fast o rust
corre los tests con una sola biblioteca (sin comparar)."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dual  # noqa: E402
from ref.dendritas import net as _net  # noqa: E402

MODO = os.environ.get("NUCLEO_MODO", "dual")
AZARES = ["xorshift", "contador"] if MODO == "dual" else [None]
_LIB = {}


@pytest.fixture(autouse=True, params=AZARES, ids=lambda a: a or MODO)
def azar(request, monkeypatch):
    key = f"dual-{request.param}" if request.param else MODO
    if key not in _LIB:
        _LIB[key] = dual.cargar(key)
    monkeypatch.setattr(_net, "_lib", _LIB[key])
    monkeypatch.setattr(_net, "_load", lambda: _LIB[key])
    yield request.param
