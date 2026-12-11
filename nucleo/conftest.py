"""Hace importable la copia de referencia (nucleo/ref) y reemplaza la biblioteca que carga el
envoltorio de dendritas. NUCLEO_MODO: dual (por defecto: C estricto y Rust comparados bit a bit
en cada llamada), c, c-fast o rust."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dual  # noqa: E402
from ref.dendritas import net as _net  # noqa: E402

MODO = os.environ.get("NUCLEO_MODO", "dual")
_LIB = {}


@pytest.fixture(autouse=True)
def _biblioteca(monkeypatch):
    if MODO not in _LIB:
        _LIB[MODO] = dual.cargar(MODO)
    monkeypatch.setattr(_net, "_lib", _LIB[MODO])
    monkeypatch.setattr(_net, "_load", lambda: _LIB[MODO])
    yield
