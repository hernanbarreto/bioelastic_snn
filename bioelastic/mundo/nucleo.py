"""La vida entera en Rust (README 4.4; nucleo/tasas): el mismo cerebro, las mismas señales y los mismos mundos que en Python, que es la
referencia. Con `exacto=True` (por defecto) la vida es la de la referencia bit a bit: usa el azar de NumPy, el orden de sumas de su BLAS y
sus propios lazos de exp, tanh y arcotangente. Con `exacto=False` usa las funciones propias del núcleo, sin NumPy.

    from bioelastic.mundo import nucleo
    r = nucleo.vida("pong", semilla=7000, pasos=50_000)                     # lo que devuelve pong.jugar, más la cuenta del cerebro
    R = nucleo.vidas([nucleo.pedido("carro", s, 50_000) for s in range(20)], hilos=2)

Los valores por defecto del cerebro se leen de CerebroTasas, y los de cada mundo, de su configuración: no hay una segunda lista. Lo que
el núcleo no tiene da `SinNucleo`; esas condiciones se corren con la referencia.
"""
from __future__ import annotations

import ctypes
import dataclasses
import inspect
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import acrobot, atrapar, carro, montana, pong
from .cerebro import SACABLES, CerebroTasas
from .genoma import NOMBRES, Genoma

_RAIZ = Path(__file__).resolve().parents[2] / "nucleo" / "tasas"
_SO = _RAIZ / "target" / "release" / "libnucleo_tasas.so"
_LIB = None


class SinNucleo(NotImplementedError):
    """La configuración pide algo que el núcleo en Rust no tiene."""


# ---------------------------------------------------------------------- biblioteca
class _Lazos(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in ("exp32", "exp64", "tanh64", "atan2", "desempate")]


@ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64))
def _desempate(a, n, k, idx):
    """Las k mayores cuando la última empata con la siguiente (una vez cada muchos miles de eventos): las que elige rala.CapaRala."""
    A = np.ctypeslib.as_array(a, (1, n)).copy()
    np.ctypeslib.as_array(idx, (k,))[:] = np.argpartition(A, -k, axis=1)[0, -k:]


def _lazo(ufunc: np.ufunc, tipos: str) -> int:
    """La dirección del lazo compilado de una ufunc para esos tipos. PyUFuncObject: cabecera de 16 bytes, nin, nout, nargs, identity
    (4 enteros de 4 bytes) y el puntero a la tabla de lazos, en el orden de `ufunc.types`."""
    tabla = ctypes.c_void_p.from_address(id(ufunc) + 32).value
    return ctypes.c_void_p.from_address(tabla + 8 * ufunc.types.index(tipos)).value


def _lazos(exacto: bool) -> _Lazos:
    if not exacto:
        return _Lazos()
    return _Lazos(_lazo(np.exp, "f->f"), _lazo(np.exp, "d->d"), _lazo(np.tanh, "d->d"), _lazo(np.arctan2, "dd->d"),
                  ctypes.cast(_desempate, ctypes.c_void_p).value)


def compilar() -> Path:
    """Compila o actualiza la biblioteca si hay cargo; no hace nada si está al día."""
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if Path(cargo).exists():
        subprocess.run(["nice", cargo, "build", "--release", "--quiet", "-j1"], cwd=_RAIZ, check=True)
    elif not _SO.exists():
        raise RuntimeError(f"El núcleo no está compilado ({_SO}). Falta cargo: instalá Rust (https://rustup.rs) y corré "
                           "`cargo build --release` en nucleo/tasas/")
    return _SO


def biblioteca() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(str(compilar()))
        L.tasas_vidas.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, _Lazos]
        L.tasas_vidas.restype = ctypes.c_void_p
        L.tasas_liberar.argtypes = [ctypes.c_void_p]
        L.tasas_liberar.restype = None
        _LIB = L
    return _LIB


def _leer(p: int):
    L = biblioteca()
    try:
        r = json.loads(ctypes.string_at(p))
    finally:
        L.tasas_liberar(p)
    return r


# ---------------------------------------------------------------------- configuración
_DEFECTO = {k: p.default for k, p in inspect.signature(CerebroTasas.__init__).parameters.items()
            if p.default is not inspect.Parameter.empty}
# lo que el núcleo conoce; lo demás tiene que valer lo de siempre
_CONOCE = {"plasticidad", "compuerta", "ocultas", "eta", "amp", "resolucion", "semilla", "escala_rasgos", "p_azar", "tau", "kappa",
           "tau_balance", "tau_error", "eps_pred", "theta", "delta", "tau_lento", "periodo_critico", "salida", "modos", "sueno",
           "accion_reposo", "explorar", "tau_explorar", "silencio", "sustento", "suficiencia", "precios", "sin", "ramas"}
_IGNORA = {"sentidos", "rala_activas"}
_SUENO = {"memoria", "por_asamblea", "n_dg", "k_dg", "n_sonda", "muestras", "max_ausentes", "n_ausente", "max_repasos", "chequeo",
          "margen_fiel", "k", "seguro", "bloque", "repasos_por_paso", "theta_on", "theta_off", "n_max", "n_min", "theta_ctx",
          "prioridad", "separacion", "indice", "reposo"}


def config_cerebro(kw: dict) -> dict:
    """Los argumentos de CerebroTasas, completos, como los pide el núcleo. `SinNucleo` si alguno no está en Rust."""
    if set(kw) - set(_DEFECTO):
        raise TypeError(f"CerebroTasas no tiene {sorted(set(kw) - set(_DEFECTO))}")
    c = {**_DEFECTO, **kw}
    for k, v in c.items():
        if k not in _CONOCE | _IGNORA and v != _DEFECTO[k] and v:
            raise SinNucleo(f"{k}={v!r} no está en el núcleo")
    out = {k: c[k] for k in _CONOCE}
    s = dict(c["sueno"]) if c["sueno"] else None
    if s is not None and (s.get("memoria") != "episodica" or "theta_on" not in s or set(s) - _SUENO):
        raise SinNucleo("el núcleo solo tiene el sueño de episodios por necesidad")
    out["sueno"] = s
    suf = c["suficiencia"]
    out["suficiencia"] = dict(suf) if isinstance(suf, dict) else {} if suf else None
    r = c["ramas"]
    r = dict(r) if isinstance(r, dict) else {"maximo": int(r)} if r else None
    if r is not None:
        r["azar"] = bool(r.get("azar"))
    out["ramas"] = r
    sin = (c["sin"],) if isinstance(c["sin"], str) else tuple(c["sin"])
    if set(sin) - set(SACABLES):
        raise ValueError(f"sin {sorted(set(sin) - set(SACABLES))}: solo {sorted(SACABLES)}")
    out["sin"] = sorted(sin)
    out["ocultas"] = [int(n) for n in c["ocultas"]]
    out["precios"] = [float(v) for v in c["precios"]]
    return out


def _genes(g) -> dict:
    return {k: float(getattr(g, k)) for k in NOMBRES}


def _numeros(x):
    """Lo que json no sabe escribir: los escalares de NumPy."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


MUNDOS = {"pong": (pong.ConfigPong, 1), "carro": (carro.ConfigCarro, None), "montana": (montana.ConfigMontana, montana.NADA),
          "acrobot": (acrobot.ConfigAcrobot, acrobot.NADA), "atrapar": (atrapar.ConfigAtrapar, atrapar.NADA)}


def pedido(mundo: str, semilla: int, pasos: int, version: str = "default", cerebro: dict | None = None, cfg=None, serie: int = 0,
           genoma: Genoma | None = None, registrar: bool = False, estado: bool = False) -> dict:
    """La vida que correría la referencia con el mismo agente (`pong.AgentePong` o `juegos.AgenteCerebro`), mundo y semilla. `cerebro`:
    los argumentos de CerebroTasas (y `genes`, `tendencia`) que van sobre los de la versión."""
    Conf, reposo = MUNDOS[mundo]
    kw = {**pong.config_version(version), **(cerebro or {})}
    kw.setdefault("accion_reposo", reposo)
    return {"mundo": {"tipo": mundo, "cfg": dataclasses.asdict(cfg or Conf())}, **_agente(kw, semilla, genoma), "pasos": int(pasos), "serie": int(serie),
            "registrar": bool(registrar), "estado": bool(estado)}


def _correr(tipo: int, pedidos: list[dict], hilos: int, exacto: bool) -> list[dict]:
    d = json.dumps(pedidos, default=_numeros).encode()
    R = _leer(biblioteca().tasas_vidas(tipo, d, len(d), int(hilos), _lazos(exacto)))
    if isinstance(R, dict):
        raise RuntimeError(f"núcleo: {R['error']}")
    for p, r in zip(pedidos, R):
        if "error" in r:
            raise RuntimeError(f"núcleo, semilla {p['semilla']}: {r['error']}")
    return R


def vidas(pedidos: list[dict], hilos: int = 1, exacto: bool = True) -> list[dict]:
    """Corre las vidas de juego, a lo sumo `hilos` a la vez, y devuelve los resultados en el orden de los pedidos."""
    R = _correr(0, pedidos, hilos, exacto)
    for p, r in zip(pedidos, R):
        r["cfg"] = p["mundo"]["cfg"]
        if p["mundo"]["tipo"] == "pong":
            r["eventos"] = [tuple(e) for e in r["eventos"]]
            r["cambios"] = [tuple(e) for e in r["cambios"]]
    return R


def vida(mundo: str, semilla: int, pasos: int, exacto: bool = True, **kw) -> dict:
    return vidas([pedido(mundo, semilla, pasos, **kw)], exacto=exacto)[0]


def _agente(kw: dict, semilla: int, genoma: Genoma | None = None) -> dict:
    """La parte del pedido que es el agente: genes, cerebro y temperatura por la tendencia."""
    kw = dict(kw)
    tendencia = kw.pop("tendencia", 0.0)
    g = (genoma or Genoma.defecto()).valores().con(**kw.pop("genes", {}))
    kw["semilla"] = semilla
    return {"semilla": int(semilla), "genes": _genes(g), "cerebro": config_cerebro(kw), "tendencia": float(tendencia or 0.0)}


def pedido_desafios(guion: list[dict], n_fases: int, desafios: dict[str, dict], semilla: int, cerebro: dict | None = None,
                    ojo: str = "comun", examen: int = 0, serie: int = 0, adelanto: bool = False, injerto: bool = False,
                    politica: bool = False, fotos: bool = False, cobro: float = 1.0) -> dict:
    """La vida de `experiments/exp_desafios.py` (vivir), con sus exámenes. guion: los desafíos de la vida, con `nombre`; los primeros
    n_fases son fases y los demás, visitas. desafios: los de los exámenes, por nombre."""
    kw = {**pong.BASE, **(cerebro or {})}
    kw.setdefault("accion_reposo", 1)
    d = dataclasses.asdict
    bases = {"pong": d(pong.ConfigPong()), "carro": d(carro.ConfigCarro(limite=200)), "montana": d(montana.ConfigMontana()),
             "atrapar": d(atrapar.ConfigAtrapar())}
    return {**_agente(kw, semilla), "guion": guion, "n_fases": int(n_fases), "desafios": [{**v, "nombre": k} for k, v in desafios.items()],
            "bases": bases, "ojo_propio": ojo == "propio", "examen": int(examen or 0), "serie": int(serie or 0), "adelanto": bool(adelanto),
            "injerto": bool(injerto), "politica": bool(politica), "fotos": bool(fotos), "cobro": float(cobro)}


def vidas_desafios(pedidos: list[dict], hilos: int = 1, exacto: bool = True) -> list[dict]:
    return _correr(1, pedidos, hilos, exacto)


__all__ = ["MUNDOS", "SinNucleo", "biblioteca", "compilar", "config_cerebro", "pedido", "pedido_desafios", "vida", "vidas",
           "vidas_desafios"]
