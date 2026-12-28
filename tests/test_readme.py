"""El README no tiene enlaces internos rotos: cada ancla (#...) resuelve a un encabezado, con las
reglas de GitHub para formar el ancla, y cada enlace relativo apunta a un archivo del repositorio."""
from __future__ import annotations

import pathlib
import re
import unicodedata

RAIZ = pathlib.Path(__file__).resolve().parents[1]
README = RAIZ / "README.md"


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


def test_enlaces_internos_resuelven():
    lineas = _sin_codigo(README.read_text(encoding="utf-8"))
    anclas = _anclas(lineas)
    enlaces = re.findall(r"\]\(#([^)\s]+)\)", "\n".join(lineas))
    assert enlaces
    rotos = sorted({e for e in enlaces if e not in anclas})
    assert not rotos, f"anclas rotas en el README: {rotos}"


def test_enlaces_relativos_existen():
    texto = "\n".join(_sin_codigo(README.read_text(encoding="utf-8")))
    rutas = re.findall(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", texto)
    faltan = sorted({r for r in rutas if not (RAIZ / r.split("#")[0]).exists()})
    assert not faltan, f"enlaces relativos a archivos que no existen: {faltan}"


def test_version_vigente_es_copia_del_readme():
    import sys
    sys.path.insert(0, str(RAIZ / "experiments"))
    import extraer_version as X
    texto = X.DESTINO.read_text(encoding="utf-8")
    assert texto == X.armar(README.read_text(encoding="utf-8")), "correr python experiments/extraer_version.py"
    lineas = _sin_codigo(texto)
    assert not {e for e in re.findall(r"\]\(#([^)\s]+)\)", "\n".join(lineas)) if e not in _anclas(lineas)}


def test_enlaces_de_la_portada_a_la_version_vigente():
    destino = _anclas(_sin_codigo((RAIZ / "docs" / "version-vigente.md").read_text(encoding="utf-8")))
    enlaces = re.findall(r"\]\(docs/version-vigente\.md#([^)\s]+)\)", README.read_text(encoding="utf-8"))
    assert enlaces and not {e for e in enlaces if e not in destino}


def test_la_portada_dice_la_version_del_codigo():
    """Quien entra al repositorio ve la versión vigente: la de la portada, la del paquete y la de pyproject son la misma."""
    portada = re.search(r"\*\*Versión vigente: (\d+\.\d+\.\d+)\*\*", README.read_text(encoding="utf-8")[:2000]).group(1)
    paquete = re.search(r'__version__ = "([^"]+)"', (RAIZ / "bioelastic" / "__init__.py").read_text(encoding="utf-8")).group(1)
    proyecto = re.search(r'^version = "([^"]+)"', (RAIZ / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert portada == paquete == proyecto
