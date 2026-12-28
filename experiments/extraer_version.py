"""Extrae del README las secciones de la versión vigente a docs/version-vigente.md. GitHub corta el README
a los 500 KiB en la portada del repositorio, y esas secciones quedan después del corte.

Uso: python experiments/extraer_version.py"""
from __future__ import annotations

import pathlib
import re
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tests"))
from test_readme import _ancla, _anclas, _sin_codigo  # noqa: E402

DESTINO = RAIZ / "docs" / "version-vigente.md"
SECCIONES = ["### 6.41 ", "### 6.43 ", "### 6.42 ", "### 6.36 ", "### 6.37 ", "### 6.38 ", "### 6.39 ", "### 6.40 ", "### 8.2 ", "### 9.1 ", "### 10.1 "]


def seccion(texto: str, titulo: str) -> str:
    """De un encabezado de nivel 3 al siguiente de nivel 2 o 3, sin contar los comentarios del código."""
    sale, dentro, codigo = [], False, False
    for linea in texto.splitlines():
        if linea.startswith("```"):
            codigo = not codigo
        if not codigo and re.match(r"^#{2,3} ", linea):
            if dentro:
                break
            dentro = linea.startswith(titulo)
        if dentro:
            sale.append(linea)
    return "\n".join(sale).strip() + "\n"


def armar(texto: str) -> str:
    partes = [seccion(texto, s) for s in SECCIONES]
    cuerpo = "\n".join(partes)
    propias = _anclas(_sin_codigo(cuerpo))
    indice = "\n".join(f"- [{p.splitlines()[0][4:]}](#{_ancla(p.splitlines()[0][4:])})" for p in partes)
    cuerpo = re.sub(r"\]\(#([^)\s]+)\)", lambda m: m.group(0) if m.group(1) in propias else f"](../README.md#{m.group(1)})", cuerpo)
    cuerpo = re.sub(r"\]\((?!https?:|#|\.\./)([^)\s]+)\)", r"](../\1)", cuerpo)
    cabeza = ("# Versión vigente: secciones del README\n\nCopia, sin cambios, de las secciones del [README](../README.md) que describen la versión vigente y la que se está midiendo. "
              "Existe porque GitHub corta el README en la portada. Se genera con `experiments/extraer_version.py`; no se edita a mano.\n\n")
    return cabeza + indice + "\n\n" + cuerpo


if __name__ == "__main__":
    DESTINO.parent.mkdir(exist_ok=True)
    DESTINO.write_text(armar((RAIZ / "README.md").read_text(encoding="utf-8")), encoding="utf-8")
