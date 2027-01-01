"""La vida entera en Rust (README 4.6; nucleo/tasas): el mismo cerebro, las mismas señales y los mismos mundos que en Python, que es la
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
import functools
import hashlib
import inspect
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import acrobot, atrapar, buscar, carro, montana, pacman, pong
from . import cerebro as _cerebro
from .cerebro import CerebroTasas
from .desafios import Interfaz as _DESAFIOS
from .genoma import NOMBRES, Genoma

_RAIZ = Path(__file__).resolve().parents[2] / "nucleo" / "tasas"
_LOTE = _RAIZ.parent / "lote"
_SO = _RAIZ / "target" / "release" / "libnucleo_tasas.so"
_LIB = None


class SinNucleo(NotImplementedError):
    """La configuración pide algo que el núcleo en Rust no tiene."""


class OrdenDistinto(RuntimeError):
    """El BLAS de este proceso no suma en el orden que el núcleo reproduce: la vida exacta no sería la de la referencia."""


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


_VERIFICADO = False


def verificar() -> None:
    """Compara los productos del núcleo con los de NumPy y SciPy en este proceso, bit a bit, y da `OrdenDistinto` si alguno difiere: otro
    OPENBLAS_CORETYPE, otra versión de OpenBLAS u otro procesador cambian los últimos bits, y con ellos la vida. Se hace una sola vez."""
    global _VERIFICADO
    if _VERIFICADO:
        return
    from scipy.linalg import solve_triangular
    L, P, S = biblioteca(), ctypes.c_void_p, ctypes.c_size_t
    L.prueba_f32.argtypes, L.prueba_f32.restype = [ctypes.c_int, S, S, S, P, P, P], None
    L.prueba_f64.argtypes, L.prueba_f64.restype = [ctypes.c_int, S, S, P, P, P], None
    rng, malos = np.random.default_rng(0), set()

    def f(op, m, n, k, a, b, forma):
        c, t = np.zeros(forma, a.dtype), (m, n, k) if a.dtype == np.float32 else (m, n)
        (L.prueba_f32 if a.dtype == np.float32 else L.prueba_f64)(op, *t, a.ctypes.data, b.ctypes.data, c.ctypes.data)
        return c

    for n in (17, 18, 19, 20, 32, 33, 46, 47, 84, 85, 147):
        for m in (3, 4, 5, 9, 12, 22, 32, 64):
            A, x, z = rng.standard_normal((m, n)), rng.standard_normal(n), rng.standard_normal(m)
            Af, xf, B = A.astype(np.float32), x.astype(np.float32), rng.standard_normal((n, m)).astype(np.float32)
            Bt = np.ascontiguousarray(Af.T)
            zf = z.astype(np.float32)
            for nombre, a, b in (("sgemv", f(0, m, n, 0, Af, xf, m), Af @ xf), ("sgemv_n", f(6, m, n, n, Af, zf, n), (zf[None] @ Af)[0]),
                                 ("sgemv_n", f(6, m, n - 5, n, Af, zf, n - 5), (zf[None] @ Af[:, :n - 5])[0]), ("dgemv", f(0, m, n, 0, A, x, m), A @ x),
                                 ("dgemv_n", f(1, m, n, 0, A, z, n), (z[None] @ A)[0]),
                                 ("sgemm", f(2, m, m, n, Af, B, (m, m)), Af @ B),
                                 ("sgemm", f(2, n, n, m, Bt, Af, (n, n)), Bt @ (Af + 0)),
                                 ("dsyrk", f(4, m, n, 0, A, A, (m, m)), np.tril(A @ A.T, -1))):
                if not np.array_equal(a, b):
                    malos.add(nombre)
        x, y = rng.standard_normal((2, n))
        T, b = np.tril(rng.standard_normal((n, n)) * 0.2, -1) + np.eye(n), rng.standard_normal((n, 1))
        if f(2, 0, n, 0, x, y, 1)[0] != x @ y:
            malos.add("ddot")
        if not np.array_equal(f(3, 0, n, 0, T, b, n), solve_triangular(T, b, lower=True, unit_diagonal=True, check_finite=False)[:, 0]):
            malos.add("trtrs")
    if malos:
        raise OrdenDistinto(f"este proceso suma en otro orden que el núcleo en {', '.join(sorted(malos))} (OPENBLAS_CORETYPE="
                            f"{os.environ.get('OPENBLAS_CORETYPE', 'sin fijar')}). La vida no sería la de la referencia: poné "
                            "OPENBLAS_CORETYPE=Haswell y OPENBLAS_NUM_THREADS=1 antes de arrancar Python, o pedí exacto=False, que no "
                            "usa NumPy y es otra vida")
    _VERIFICADO = True


def _lazos(exacto: bool) -> _Lazos:
    if not exacto:
        return _Lazos()
    verificar()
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
        L.tasas_lote.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]
        L.tasas_lote.restype = ctypes.c_void_p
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
SACABLES = getattr(_cerebro, "SACABLES", {})        # un cerebro.py anterior a `sin` no tiene ninguna
# lo que el núcleo conoce; lo demás tiene que valer lo de siempre
_CONOCE = {"plasticidad", "compuerta", "ocultas", "eta", "amp", "resolucion", "semilla", "escala_rasgos", "p_azar", "tau", "kappa",
           "tau_balance", "tau_error", "eps_pred", "theta", "delta", "tau_lento", "periodo_critico", "salida", "modos", "sueno",
           "accion_reposo", "horizonte", "recorte", "consecuencia", "reparte_sabe", "adelante", "adelante_fuerza", "suerte", "rastro", "rastro_malo", "rastro_siempre", "rastro_lam", "pulso", "pulso_por", "media", "explorar", "tau_explorar", "silencio", "sustento", "suficiencia", "precios", "sin", "ramas", "lee_anticipo", "soltar", "tau_soltar", "marco", "eta_marco", "marco_azar", "soltar_por", "marco_por", "marco_ejes", "marco_rama", "marco_onda", "averigua", "logro"} | ({"profundidad", "retro"} & set(_DEFECTO))
_IGNORA = {"sentidos", "rala_activas"}
_SUENO = {"memoria", "por_asamblea", "n_dg", "k_dg", "n_sonda", "muestras", "max_ausentes", "n_ausente", "max_repasos", "chequeo",
          "margen_fiel", "k", "seguro", "bloque", "repasos_por_paso", "theta_on", "theta_off", "n_max", "n_min", "theta_ctx",
          "prioridad", "separacion", "indice", "reposo", "goteo", "reserva", "hasta_ramas", "cobra_hipocampo", "semilla_giro"}


def config_cerebro(kw: dict) -> dict:
    """Los argumentos de CerebroTasas, completos, como los pide el núcleo. `SinNucleo` si alguno no está en Rust."""
    if set(kw) - set(_DEFECTO):
        raise TypeError(f"CerebroTasas no tiene {sorted(set(kw) - set(_DEFECTO))}")
    c = {**_DEFECTO, **kw}
    c = _cerebro.resolver(c)
    for k, v in c.items():
        if k not in _CONOCE | _IGNORA and v != _DEFECTO[k] and v:
            raise SinNucleo(f"{k}={v!r} no está en el núcleo")
    out = {k: c[k] for k in _CONOCE if k in c}
    # la vuelta que aprende y el nacimiento en columna (dendritas/profunda.py): retro es la forma corta de la vuelta sola
    retro, prof = out.pop("retro", None), out.get("profundidad")
    if prof is not None or c["plasticidad"] != "completa":        # como en CerebroTasas
        retro = None
    out["profundidad"] = {"columna": 0.0, "olvido": float(retro)} if retro is not None else dict(prof) if prof is not None else None
    s = dict(c["sueno"]) if c["sueno"] else None
    if s is not None and (s.get("memoria") != "episodica" or "theta_on" not in s or set(s) - _SUENO):
        raise SinNucleo("el núcleo solo tiene el sueño de episodios por necesidad")
    out["sueno"] = s
    suf = c.get("suficiencia")
    # evidencia solo cambia la vida donde falta la energía, y en los mundos del núcleo no falta nunca
    out["suficiencia"] = {k: v for k, v in suf.items() if k != "evidencia"} if isinstance(suf, dict) else {} if suf else None
    r = c.get("ramas")
    r = dict(r) if isinstance(r, dict) else {"maximo": int(r)} if r else None
    if r is not None:
        r["azar"] = bool(r.get("azar"))
        if r.get("turnos") == "nuevo":
            r.update(turnos=True, turnos_en_lo_nuevo=True)
    out["ramas"] = r
    sin = (c.get("sin"),) if isinstance(c.get("sin"), str) else tuple(c.get("sin", ()))
    if set(sin) - set(SACABLES):
        raise ValueError(f"sin {sorted(set(sin) - set(SACABLES))}: solo {sorted(SACABLES)}")
    out["sin"] = sorted(sin)
    if "marco_ejes" in out:
        out["marco_ejes"] = [[int(a), int(b)] for a, b in out["marco_ejes"] or ()]
    if "lee_anticipo" in out:
        la = out["lee_anticipo"]
        la = la if isinstance(la, dict) else {"k": la}
        out["lee_anticipo"] = {"k": float(la.get("k", 0.0)), "azar": bool(la.get("azar", False)), "verdad": bool(la.get("verdad", False))}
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
          "acrobot": (acrobot.ConfigAcrobot, acrobot.NADA), "atrapar": (atrapar.ConfigAtrapar, atrapar.NADA),
          "buscar": (buscar.ConfigBuscar, buscar.Interfaz.ACTO_REPOSO), "pacman": (pacman.ConfigPacman, pacman.Interfaz.ACTO_REPOSO)}
OPUESTOS = {"pong": pong.OPUESTOS, **{m.__name__.rpartition(".")[2]: m.Interfaz.OPUESTOS for m in (carro, montana, acrobot, atrapar, buscar, pacman)}}


def _mundo(nombre: str):
    """(configuración, acto de reposo). Breakout se suma al pedirlo: su referencia necesita el paquete minatar."""
    if nombre == "breakout" and nombre not in MUNDOS:
        from . import breakout
        MUNDOS[nombre], OPUESTOS[nombre] = (breakout.ConfigBreakout, breakout.Interfaz.ACTO_REPOSO), breakout.Interfaz.OPUESTOS
    if nombre not in MUNDOS:
        raise SinNucleo(f"mundo {nombre}")
    return MUNDOS[nombre]


def pedido(mundo: str, semilla: int, pasos: int, version: str = "default", cerebro: dict | None = None, cfg=None, serie: int = 0,
           genoma: Genoma | None = None, registrar: bool = False, estado: bool = False, explorar_azar: int | None = None,
           examen: int = 0) -> dict:
    """La vida que correría la referencia con el mismo agente (`pong.AgentePong` o `juegos.AgenteCerebro`), mundo y semilla. `cerebro`:
    los argumentos de CerebroTasas (y `genes`, `tendencia`) que van sobre los de la versión. explorar_azar: el control de README 6.35
    (`sus_azar` de exp_progreso), con esa semilla para el sorteo: el sesgo de explorar aprende de un momento cualquiera de los últimos 1 000.
    examen: pasos que juega al final una copia congelada en un mundo nuevo (semilla + 500 000), con su azar y eligiendo lo mejor (`r["examen"]`)."""
    Conf, reposo = _mundo(mundo)
    kw = _cerebro.con_cuerpo({**pong.VERSIONES[version], **(cerebro or {})}, OPUESTOS[mundo])
    kw.setdefault("accion_reposo", reposo)
    ag = _agente(kw, semilla, genoma)
    if explorar_azar is not None:
        ag["cerebro"]["explorar_azar"] = int(explorar_azar)
    return {"mundo": {"tipo": mundo, "cfg": dataclasses.asdict(cfg or Conf())}, **ag, "pasos": int(pasos), "serie": int(serie), "examen": int(examen),
            "registrar": bool(registrar), "estado": bool(estado)}


def pedido_bateria(m, semilla: int, pasos: int | None = None, version: str = "default", cerebro: dict | None = None, **k) -> dict:
    """La vida de `juegos.AgenteCerebro` en una `bateria.MundoBateria` recién hecha. Los actos vuelven en `r["actos"]`; la plata se cuenta
    repitiéndolos en el mundo de Python (`bateria.repetir`)."""
    from . import bateria as B
    MUNDOS.setdefault("bateria", (B.ConfigBateria, B.ESPERA))
    OPUESTOS.setdefault("bateria", B.Interfaz.OPUESTOS)
    n = m.quedan if pasos is None else min(int(pasos), m.quedan)
    p = pedido("bateria", semilla, n, version, cerebro, cfg=m.cfg, **k)
    c, i = m.c, slice(m.i, m.i + n)
    p["mundo"]["cfg"].update(vista=B.vista(c, m.i, min(n + 1, m.quedan)).tolist(), simbolo=B.cuarto(c.puesto[m.i:m.i + min(n + 1, m.quedan)]).tolist(),
                             precio=c.precio[i].tolist(), habitual=c.habitual[i].tolist(), desde_carga=int(B.DESDE[4]), n_ojo=B.N_OJO, niveles=B.NIVELES,
                             mwh=B.MWH, dia=B.DIA)
    return p


def pedido_tren(semilla: int, pasos: int, cfg=None, version: str = "default", cerebro: dict | None = None, **k) -> dict:
    """La vida de `juegos.AgenteCerebro` en `tren.MundoTren(cfg, semilla)`; los viajes vuelven en `r["viajes"]` (`tren.del_nucleo`)."""
    from . import tren as T
    MUNDOS.setdefault("tren", (T.ConfigTren, T.DEJA))
    OPUESTOS.setdefault("tren", T.Interfaz.OPUESTOS)
    p = pedido("tren", semilla, pasos, version, cerebro, cfg=cfg or T.ConfigTren(), **k)
    p["mundo"]["cfg"].update(tara=T.TARA, gente=T.GENTE, coches=float(T.COCHES), ejes=float(T.EJES), gira=T.GIRA, nominal=T.NOMINAL, freno=T.FRENO, traccion=T.TRACCION, v_base=T.V_BASE,
                             v_max=T.V_MAX, tiron_max=T.TIRON, seco=T.SECO, mojado=T.MOJADO, motrices=T.MOTRICES, dt=T.DT, sub=T.SUB, tope=T.TOPE, marca=T.MARCA, lejos=T.LEJOS,
                             tramos=T.TRAMOS, horario=[[a.tolist(), b.tolist()] for a, b in T.HORARIO], falta=T.C_FALTA.tolist(), v=T.C_V.tolist(), frena=T.C_FRENA.tolist(),
                             a=T.C_A.tolist(), atraso=T.C_ATRASO.tolist())
    return p


def _correr(tipo: int, pedidos: list[dict], hilos: int, exacto: bool) -> list[dict]:
    d = json.dumps(pedidos, default=_numeros).encode()
    R = _leer(biblioteca().tasas_vidas(tipo, d, len(d), int(hilos), _lazos(exacto)))
    if isinstance(R, dict):
        raise RuntimeError(f"núcleo: {R['error']}")
    for p, r in zip(pedidos, R):
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(f"núcleo, semilla {p['semilla']}: {r['error']}")
    return R


def vidas(pedidos: list[dict], hilos: int = 1, exacto: bool = True) -> list[dict]:
    """Corre las vidas de juego, a lo sumo `hilos` a la vez, y devuelve los resultados en el orden de los pedidos."""
    return _con_cfg(pedidos, _correr(0, pedidos, hilos, exacto))


def _con_cfg(pedidos: list[dict], R: list[dict]) -> list[dict]:
    for p, r in zip(pedidos, R):
        r["cfg"] = p["mundo"]["cfg"]
        if p["mundo"]["tipo"] == "pong":
            r["eventos"] = [tuple(e) for e in r["eventos"]]
            r["cambios"] = [tuple(e) for e in r["cambios"]]
    return R


def vida(mundo: str, semilla: int, pasos: int, exacto: bool = True, **kw) -> dict:
    return vidas([pedido(mundo, semilla, pasos, **kw)], exacto=exacto)[0]


class Motor(ctypes.Structure):
    """Las entradas de una biblioteca de nucleo/lote: la de CPU hoy, la de la placa después."""
    _fields_ = [(k, ctypes.c_void_p) for k in ("plano", "campo", "avanzar", "ancho", "bajar")]

    @classmethod
    def de(cls, ruta) -> "Motor":
        L = ctypes.CDLL(str(ruta))
        m = cls(*(ctypes.cast(getattr(L, "lote_" + k), ctypes.c_void_p).value for k, _ in cls._fields_))
        m.biblioteca, m.ancho_ = L, L.lote_ancho()
        return m


_OPCIONES_LOTE = ("-std=c++17", "-O2", "-march=native", "-ffp-contract=off", "-fno-math-errno", "-fPIC", "-shared", "-pthread", "-Wno-psabi")


@functools.lru_cache(None)
def motor(*opciones: str) -> Motor:
    """El motor del lote para CPU, compilado con g++ si las fuentes o las opciones cambiaron (unos minutos la primera vez). opciones:
    "-DLOTE_F32", todo en 32 bits; "-DLOTE_HILOS_EN_CPU", el camino de la placa corrido en CPU."""
    fuentes = sorted(_LOTE.glob("*.h")) + [_LOTE / "cpu.cpp"]
    h = hashlib.sha256(" ".join(_OPCIONES_LOTE + opciones).encode() + b"".join(f.read_bytes() for f in fuentes)).hexdigest()[:16]
    so = _RAIZ.parent / "build" / f"liblote_{h}.so"
    if not so.exists():
        if shutil.which("g++") is None:
            raise RuntimeError("Falta g++ para compilar el motor del lote (nucleo/lote)")
        so.parent.mkdir(exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["nice", "g++", *_OPCIONES_LOTE, *opciones, "-o", str(tmp), str(_LOTE / "cpu.cpp")], check=True)
        tmp.replace(so)
    return Motor.de(so)


def lote(pedidos: list[dict], hilos: int = 1, motor_: Motor | None = None) -> list[dict]:
    """Las mismas vidas que `vidas(pedidos, exacto=False)`, bit a bit, avanzando juntas en el motor del lote. Solo pueden diferir en la
    semilla. Con el motor en 32 bits son otras vidas."""
    return _con_cfg(pedidos, _lote(pedidos, hilos, motor_ or motor(), False))


def bytes_por_vida(pedido_: dict, motor_: Motor | None = None) -> int:
    """La memoria que ocupa cada vida en el motor del lote."""
    return _lote([pedido_], 1, motor_ or motor(), True)[0]


def _lote(pedidos: list[dict], hilos: int, m: Motor, solo_bytes: bool) -> list:
    d = json.dumps(pedidos, default=_numeros).encode()
    R = _leer(biblioteca().tasas_lote(d, len(d), int(hilos), ctypes.addressof(m), int(solo_bytes)))
    if isinstance(R, dict):
        raise RuntimeError(f"lote: {R['error']}")
    return R


def _agente(kw: dict, semilla: int, genoma: Genoma | None = None) -> dict:
    """La parte del pedido que es el agente: genes, cerebro, temperatura por la tendencia y el resultado como premio."""
    kw = dict(kw)
    tendencia = kw.pop("tendencia", 0.0)
    g = (genoma or Genoma.defecto()).valores().con(**kw.pop("genes", {}))
    kw["semilla"] = semilla
    c = config_cerebro(kw)
    logro = c.pop("logro")                      # lo calcula el agente
    return {"semilla": int(semilla), "genes": _genes(g), "cerebro": c, "tendencia": float(tendencia or 0.0), "logro": logro}


def pedido_desafios(guion: list[dict], n_fases: int, desafios: dict[str, dict], semilla: int, cerebro: dict | None = None,
                    ojo: str = "comun", examen: int = 0, serie: int = 0, adelanto: bool = False, injerto: bool = False,
                    politica: bool = False, fotos: bool = False, cobro: float = 1.0, examen_borradas: int = 4000,
                    examen_anota: bool = False) -> dict:
    """La vida de `experiments/exp_desafios.py` (vivir), con sus exámenes. guion: los desafíos de la vida, con `nombre`; los primeros
    n_fases son fases y los demás, visitas. desafios: los de los exámenes, por nombre."""
    return {**_agente_comun(cerebro, semilla), "guion": guion, "n_fases": int(n_fases),
            "desafios": [{**v, "nombre": k} for k, v in desafios.items()], "bases": _bases(), "ojo_propio": ojo == "propio",
            "examen": int(examen or 0), "examen_borradas": int(examen_borradas), "serie": int(serie or 0), "adelanto": bool(adelanto),
            "injerto": bool(injerto), "politica": bool(politica), "fotos": bool(fotos), "cobro": float(cobro),
            "examen_anota": bool(examen_anota)}


def _agente_comun(cerebro: dict | None, semilla: int) -> dict:
    """El agente de `desafios.agente`: el ojo y el cuerpo comunes, con el sueño del default si no se dice otro."""
    kw = _cerebro.con_cuerpo(dict(cerebro or {}), _DESAFIOS.OPUESTOS)
    kw.setdefault("accion_reposo", 1)
    return _agente(kw, semilla)


def _bases() -> dict:
    d = dataclasses.asdict
    return {"pong": d(pong.ConfigPong()), "carro": d(carro.ConfigCarro(limite=200)), "montana": d(montana.ConfigMontana()),
            "atrapar": d(atrapar.ConfigAtrapar())}


def pedido_cadena(llegadas: list[dict], semilla: int, cerebro: dict | None = None, ojo: str = "comun", examen: int = 4000) -> dict:
    """Una cadena de llegadas (`exp_transferencia.una`): cada una es {"de": red de partida, "guarda": nombre o None, "desafio": el
    desafío con su `nombre`, "semilla": la del mundo}. «nueva» es la red recién nacida. Para diagnóstico, sin par en la referencia:
    "injertos": [(parte, red)], lo que se trae de otra red antes de entrar; "energia", con cuánta entra; "detalle", todos los intentos."""
    return {**_agente_comun(_cerebro.con_cuerpo(dict(cerebro or {}), _DESAFIOS.OPUESTOS), semilla), "llegadas": [{"guarda": None, **x} for x in llegadas], "bases": _bases(),
            "ojo_propio": ojo == "propio", "examen": int(examen)}


def cadenas(pedidos: list[dict], hilos: int = 1, exacto: bool = True) -> list[list[dict]]:
    """El resultado de cada llegada, en orden."""
    return _correr(3, pedidos, hilos, exacto)


def vidas_desafios(pedidos: list[dict], hilos: int = 1, exacto: bool = True) -> list[dict]:
    return _correr(1, pedidos, hilos, exacto)


# ConfigMundo: lo que el núcleo no tiene y con qué valor no hace falta
_W4_SIN = {"capacidad": 0, "tasa_cambio": 0.0, "estaciones_lugares": 0, "parasitos": False, "reproduccion": False}


def pedido_w4(cfg, semilla_mundo: int, semilla: int, cerebro: dict, crianza: dict, horizonte: int, ventana_actividad: int = 1000,
              genoma: Genoma | None = None, registrar: bool = False, estado: bool = False) -> dict:
    """Una vida de W4 (o W3) con `agente.Agente`: cfg es la ConfigMundo, semilla la del agente, y crianza el dict de los diseños
    (pasos, E_cria, racion_max). La semilla del cerebro va en `cerebro`."""
    malos = {k: getattr(cfg, k) for k, v in _W4_SIN.items() if getattr(cfg, k) != v}
    if malos:
        raise SinNucleo(f"el mundo digital del núcleo no tiene {malos}")
    p = {**_agente(cerebro, semilla, genoma), "mundo": dataclasses.asdict(cfg)}
    p["cerebro"]["semilla"] = int(cerebro["semilla"])
    g = (genoma or Genoma.defecto()).valores()
    # las ventanas de Pavlov: gamma_c = exp(-1 / tau_c) elevado a cada edad, como en senales.Pavlov
    gam = np.exp(-1.0 / np.array([g.tau_malestar, g.tau_dolor]))
    pot = [(gam[c] ** np.arange(int(3 * t) + 2)).tolist() for c, t in enumerate((g.tau_malestar, g.tau_dolor))]
    return {**p, "genes_w4": _genes(g), "preparacion": {"prep": g.prep().tolist(), "potencias": pot}, "semilla_mundo": int(semilla_mundo),
            "horizonte": int(horizonte), "crianza": int(crianza["pasos"]), "E_cria": float(crianza["E_cria"]),
            "racion_max": float(crianza["racion_max"]), "ventana_actividad": int(ventana_actividad), "registrar": bool(registrar),
            "estado": bool(estado)}


def vidas_w4(pedidos: list[dict], hilos: int = 1, exacto: bool = True) -> list[dict]:
    """Lo que se anotó en cada vida, sin las medidas: `experiments/exp_necesidad.py` las saca con el mismo código que las de Python."""
    return _correr(2, pedidos, hilos, exacto)


__all__ = ["MUNDOS", "Motor", "OrdenDistinto", "SinNucleo", "biblioteca", "bytes_por_vida", "cadenas", "compilar", "config_cerebro", "lote", "motor", "pedido", "pedido_cadena", "pedido_desafios", "pedido_w4", "verificar", "vida", "vidas",
           "vidas_desafios", "vidas_w4"]
