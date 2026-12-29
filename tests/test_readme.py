"""El README es un documento corto sobre la versión vigente, y el registro experimental (docs/registro) guarda la historia. En los dos, cada
ancla (#...) resuelve a un encabezado, con las reglas de GitHub, y cada enlace relativo apunta a un archivo del repositorio."""
from __future__ import annotations

import pathlib
import re
import unicodedata

RAIZ = pathlib.Path(__file__).resolve().parents[1]
README = RAIZ / "README.md"
DOCUMENTOS = [README, *sorted((RAIZ / "docs").rglob("*.md"))]


def _ancla(titulo: str) -> str:
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", titulo.strip().lower()).replace("`", "")
    return "".join("-" if c == " " else c for c in t
                   if c in " -_" or unicodedata.category(c)[0] in "LN")


def _sin_codigo(texto: str) -> list[str]:
    lineas, en_codigo = [], False
    for linea in texto.splitlines():
        if linea.startswith("```"):
            en_codigo = not en_codigo
            continue
        if not en_codigo:
            lineas.append(linea)
    return lineas


def _anclas(lineas: list[str]) -> set[str]:
    vistas: dict[str, int] = {}
    res = set()
    for linea in lineas:
        m = re.match(r"^(#{1,6})\s+(.*)$", linea)
        if m:
            a = _ancla(m.group(2))
            n = vistas.get(a, 0)
            res.add(a if n == 0 else f"{a}-{n}")
            vistas[a] = n + 1
    return res


def test_ancla_como_github():
    assert _ancla("6.2.4 Banco de conjunciones: la causa y el sustrato") == \
        "624-banco-de-conjunciones-la-causa-y-el-sustrato"
    assert _ancla("4.5 Línea de base: Cortex y Thinker") == "45-línea-de-base-cortex-y-thinker"
    assert _ancla("6.4 Lenguaje de implementación: banco de C, C++ y Rust") == \
        "64-lenguaje-de-implementación-banco-de-c-c-y-rust"


def test_enlaces_resuelven():
    anclas = {d.resolve(): _anclas(_sin_codigo(d.read_text(encoding="utf-8"))) for d in DOCUMENTOS}
    rotos = []
    for d in DOCUMENTOS:
        for enlace in re.findall(r"\]\((?!https?:|mailto:)([^)\s]+)\)", "\n".join(_sin_codigo(d.read_text(encoding="utf-8")))):
            archivo, _, ancla = enlace.partition("#")
            destino = (d.parent / archivo).resolve() if archivo else d.resolve()
            if not destino.exists() or (ancla and ancla not in anclas.get(destino, {ancla})):
                rotos.append(f"{d.relative_to(RAIZ)}: {enlace}")
    assert not rotos, rotos


def test_el_readme_es_corto_y_github_muestra_todo():
    """GitHub corta a los 500 KiB. La historia va al registro: el README no pasa de 25 KB."""
    assert README.stat().st_size < 25_000
    assert all(d.stat().st_size < 500_000 for d in DOCUMENTOS)


def test_la_portada_dice_la_version_del_codigo():
    """La versión del README, la del paquete y la de pyproject son la misma."""
    portada = re.search(r"\*\*Versión vigente: (\d+\.\d+\.\d+)\*\*", README.read_text(encoding="utf-8")[:2000]).group(1)
    paquete = re.search(r'__version__ = "([^"]+)"', (RAIZ / "bioelastic" / "__init__.py").read_text(encoding="utf-8")).group(1)
    proyecto = re.search(r'^version = "([^"]+)"', (RAIZ / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert portada == paquete == proyecto


def test_el_readme_solo_habla_de_la_version_vigente():
    """Las comparaciones con versiones anteriores van al registro."""
    versiones = set(re.findall(r"(?<![\d.])0\.\d\.\d(?![\d.])", README.read_text(encoding="utf-8")))
    assert versiones == {re.search(r'__version__ = "([^"]+)"', (RAIZ / "bioelastic" / "__init__.py").read_text(encoding="utf-8")).group(1)}
