"""Red de piramidales de dos compartimentos con plasticidad por ráfagas (envoltorio del núcleo
Rust, nucleo/src/lib.rs; azar Philox por contador).

Capas: entrada (spikes de Poisson), L-1 capas ocultas y una capa de salida con neuronas
agrupadas por clase. Todo es online: `step(x, y)` presenta un ejemplo durante T ms y aprende
mientras lo presenta (una sola fase: la enseñanza está encendida todo el tiempo).

Qué es local, por construcción (ver nucleo/src/lib.rs):
  - W (basal, de abajo): dW_ij = eta (B_i - pb - lambda) x_j en cada evento de i; x_j es la
    traza presináptica. No hay gradiente ni acceso a pesos o errores de otras capas.
  - S (SST sobre el apical): dS_ik = eta_s (B_i - pb) x_k en cada evento de i (regula la
    fracción de ráfagas a pb; x_k: traza del flujo de arriba que excita a la SST).
  - Y (feedback de ráfagas): fijo al azar.
  - PV y umbral: homeostasis de la tasa propia.
  - Salida: el apical (y, con g_soma, el soma) recibe objetivo_i - tasa propia_i; es la única
    señal de enseñanza.
"""
from __future__ import annotations

import ctypes as C
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# El núcleo es Rust (nucleo/, desde el corte del 11 de diciembre): IEEE estricto y azar por
# contador (Philox4x32-10). El C con -ffast-math y xorshift que había aquí se borró como motor;
# queda congelado sólo como referencia de test en nucleo/ref/ (bit a bit igual al Rust).
_NUCLEO = Path(__file__).resolve().parents[2] / "nucleo"
_SO = _NUCLEO / "target" / "release" / "libnucleo_dendritas.so"
_lib = None


def _cargo():
    c = shutil.which("cargo")
    if c is None and (Path.home() / ".cargo" / "bin" / "cargo").exists():
        c = str(Path.home() / ".cargo" / "bin" / "cargo")
    return c


def _load():
    """Carga el núcleo Rust. DENDRITAS_LIB apunta a otra biblioteca con la misma API (por ejemplo
    la referencia C de nucleo/ref para un test). Si hay cargo, compila o actualiza la biblioteca
    (no hace nada si está al día); si no hay cargo y no está compilada, falla con un mensaje claro."""
    global _lib
    if _lib is not None:
        return _lib
    so = Path(os.environ.get("DENDRITAS_LIB", _SO))
    if "DENDRITAS_LIB" not in os.environ:
        cargo = _cargo()
        if cargo is not None:
            subprocess.run([cargo, "build", "--release", "--quiet"], cwd=_NUCLEO, check=True)
        elif not so.exists():
            raise RuntimeError(
                f"El núcleo de dendritas es Rust y no está compilado ({so}). Falta cargo: instalá Rust "
                "(https://rustup.rs) y corré `cargo build --release` en nucleo/, o apuntá DENDRITAS_LIB "
                "a una biblioteca compatible.")
    if not so.exists():
        raise RuntimeError(f"No existe la biblioteca del núcleo: {so}")
    _lib = C.CDLL(str(so))
    _lib.run.restype = C.c_int
    _lib.run.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_int, C.c_int]
    _lib.seed.argtypes = [C.c_void_p, C.c_uint64]
    return _lib


FP = C.POINTER(C.c_float)
FPP = C.POINTER(FP)


class _Net(C.Structure):
    _fields_ = [("L", C.c_int), ("T", C.c_int), ("n", C.POINTER(C.c_int)), ("m", C.POINTER(C.c_int)),
                ("WT", FPP), ("YT", FPP), ("ST", FPP), ("bias", FPP), ("wpv", FPP), ("abias", FPP),
                ("v", FPP), ("u", FPP), ("thr", FPP), ("xpre", FPP), ("erate", FPP),
                ("refr", C.POINTER(C.POINTER(C.c_int))),
                ("cnt_e", FPP), ("cnt_b", FPP),
                ("rec_e", FPP), ("rec_b", FPP), ("rec_u", FPP), ("rec_x", FPP),
                ("tau_m", C.c_float), ("tau_pre", C.c_float), ("tau_a", C.c_float),
                ("tau_e", C.c_float), ("tau_thr", C.c_float), ("thr_inc", C.c_float),
                ("refr_ms", C.c_float), ("alpha", C.c_float), ("c", C.c_float),
                ("pb", C.c_float), ("lam", C.c_float), ("g", C.c_float), ("r_hi", C.c_float),
                ("r_lo", C.c_float), ("rate_in", C.c_float), ("eta", FP),
                ("eta_s", C.c_float), ("eta_pv", C.c_float), ("eta_ip", C.c_float),
                ("rho", FP),
                ("pv_gain", C.c_float), ("e_max", C.c_float), ("g_soma", C.c_float), ("eta_a", C.c_float), ("noise", C.c_float), ("graded", C.c_int), ("gnorm", C.c_int), ("eta_v", C.c_float), ("avar", FPP), ("stp", C.c_int), ("learn_from", C.c_int),
                ("rng", C.c_uint64 * 2),
                ("mask", C.POINTER(C.POINTER(C.c_uint8))),
                ("cout_ptr", C.POINTER(C.POINTER(C.c_int))), ("cout_idx", C.POINTER(C.POINTER(C.c_int))),
                ("cin_ptr", C.POINTER(C.POINTER(C.c_int))), ("cin_idx", C.POINTER(C.POINTER(C.c_int))),
                ("direct", C.c_int),
                ("LM", FPP), ("lg", C.POINTER(C.c_int)), ("eta_lat", C.c_float), ("rho_lat", C.c_float)]


@dataclass
class Params:
    T: int = 100                # ms por presentación (con 50, el ruido de ráfagas no alcanza: paridad-4)
    tau_m: float = 20.0
    tau_pre: float = 10.0       # traza de elegibilidad presináptica
    tau_a: float = 10.0         # apical
    tau_e: float = 20.0         # tasa propia (homeostasis, enseñanza)
    tau_thr: float = 50.0       # adaptación del umbral
    thr_inc: float = 0.1        # costo por spike: subida del umbral
    refr_ms: float = 2.0
    alpha: float = 1.0          # pendiente de la probabilidad de ráfaga
    c: float = 2.0              # punto fijo del apical (despolarización tónica)
    pb: float = 0.3             # probabilidad de ráfaga de referencia
    lam: float = 0.0            # costo por spike en la plasticidad
    g: float = 4.0              # ganancia de la enseñanza en el apical de salida
    r_hi: float = 0.10          # tasa objetivo de la clase correcta (eventos/ms)
    r_lo: float = 0.01
    rate_in: float = 0.2        # spikes/ms de un píxel blanco
    eta: float = 2e-3           # tasa de aprendizaje basal (por capa: eta * eta_layer[l])
    eta_out: float = 2e-3
    eta_s: float = 1e-3
    eta_pv: float = 0.1          # compensación 10 veces más rápida que la original (estabilidad, etapa 2)
    eta_ip: float = 1e-3
    rho: float = 0.04           # tasa objetivo de las ocultas (eventos/ms)
    pv_gain: float = 1.0
    g_soma: float = 0.05        # empuje somático de la enseñanza (Urbanczik y Senn 2014)
    eta_a: float = 1e-3         # SST tónica: fracción media de ráfagas de cada neurona -> pb
    e_max: float = 0.12         # tasa (eventos/ms) a la que el SST local anula la ganancia apical
    w0: float = 1.0             # escala inicial de W (por 1/sqrt(fan-in))
    y0: float = 0.5             # escala inicial de Y
    bias0: float = 0.06
    stp: int = 1                # 1: STD adelante / STF atrás (demultiplexado); 0: sin STP
    graded: int = 3             # 0: ráfaga sí/no; K: meseta graduada con hasta K spikes extra (por defecto
                                # K 3 desde la etapa 2: MNIST +0.8 y Fashion +1.9 sobre sin meseta en 10 de 10;
                                # en XOR no empeora con la regla simétrica de README 5.2)
    gnorm: int = 1              # 1: apical normalizado por su desvío propio (junto con la meseta)
    eta_v: float = 1e-3
    direct: int = 1             # 1: el apical de cada oculta recibe las ráfagas de la salida (Y[l]: U[L] x U[l]);
                                # por defecto desde la etapa 3 (H-a: capa 3 +1.36 y capa 1 +2.23 sobre el relevo
                                # capa por capa, CIFAR gris local, 5 de 5). Con una sola oculta no cambia nada
    eta_lat: float = 0.0        # inhibición lateral anti-hebbiana (H-b): tasa; 0 = lateral fija
    rho_lat: float = 0.0        # traza de referencia de la regla lateral
    pop: int = 1                # neuronas por unidad (ensamble)
    noise: float = 0.0          # ruido de membrana por ms (desvío), independiente por neurona


class DendriticNet:
    """sizes = unidades [entrada, oculta_1, ..., oculta_{L-1}, salida]; classes: clases.
    Cada unidad oculta o de salida es un ensamble de p.pop neuronas (Payeur et al. 2021):
    mismas conexiones, ruido de membrana independiente (p.noise). Las listas de estado y los
    contadores son por neurona; W, Y y S, por unidad.
    reservoir: sólo aprende la salida. plastic_from: primera capa plástica (ablación).
    conn: lista por capa (l = 1..L) de None (densa) o una máscara booleana U[l-1] x U[l] de
    conectividad local; los pesos ausentes se ponen en 0 y la plasticidad no los toca.
    conn_mode: "lista" (recorre sólo las sinapsis existentes) o "mascara" (densa con máscara,
    referencia: bit a bit iguales)."""

    def __init__(self, sizes, classes, params: Params | None = None, seed: int = 0,
                 reservoir: bool = False, plastic_from: int = 1, conn=None, conn_mode: str = "lista",
                 lateral=None, lat_init: float = 0.0):
        self.p = p = params or Params()
        self.units = list(sizes); self.classes = classes
        L = len(sizes) - 1; self.L = L
        self.m = np.array([1] + [int(p.pop)] * L, np.int32)
        neurons = [sizes[0]] + [sizes[l] * int(p.pop) for l in range(1, L + 1)]
        self.sizes = neurons
        rng = np.random.default_rng(seed)
        f32 = np.float32
        self.W = [None] + [(rng.standard_normal((sizes[l - 1], sizes[l])) * p.w0 /
                            np.sqrt(sizes[l - 1] * 0.25)).astype(f32) for l in range(1, L + 1)]
        src = lambda l: L if p.direct else l + 1      # capa que manda las ráfagas al apical de l
        self.Y = [None] + [(rng.standard_normal((sizes[src(l)], sizes[l])) * p.y0).astype(f32)
                           for l in range(1, L)] + [None]
        self.S = [None] + [np.zeros((sizes[src(l)], sizes[l]), f32) for l in range(1, L)] + [None]
        sizes = neurons
        self.bias = [np.zeros(sizes[0], f32)] + [np.full(sizes[l], p.bias0, f32) for l in range(1, L + 1)]
        self.wpv = [np.zeros(sizes[0], f32)] + [np.full(sizes[l], 1.0, f32) for l in range(1, L + 1)]
        mk = lambda: [np.zeros(s, f32) for s in sizes]
        self.abias = mk()
        self.avar = [np.ones(n, f32) for n in sizes]
        self.v, self.u, self.thr, self.xpre, self.erate = mk(), mk(), mk(), mk(), mk()
        self.cnt_e, self.cnt_b = mk(), mk()
        self.refr = [np.zeros(s, np.int32) for s in sizes]
        self.eta = np.array([0] + [p.eta] * (L - 1) + [p.eta_out], f32)
        self.rho = np.array([0] + [p.rho] * (L - 1) + [(p.r_hi + (classes - 1) * p.r_lo) / classes], f32)
        self._n = np.array(sizes, np.int32)
        self.conn = conn; self.conn_mode = conn_mode
        if conn is not None:
            for l, mk in enumerate(conn, start=1):
                if mk is not None:
                    self.W[l][~np.asarray(mk, bool)] = 0.0
        # inhibición lateral local (H-b): lateral[l-1] = tamaño de grupo de la capa oculta l (0: sin)
        self._lg = np.zeros(L + 1, np.int32)
        self.LM = [None] * (L + 1)
        lr = np.random.default_rng(seed + 777)
        for l, g in enumerate(lateral or [], start=1):
            if g and l < L:
                n_l = neurons[l]
                assert n_l % g == 0, (n_l, g)
                li = lat_init[l - 1] if isinstance(lat_init, (list, tuple)) else lat_init   # media (<= 0) de la lateral fija
                M = (lr.random((n_l, g)) * 2 * li).astype(f32) if li else np.zeros((n_l, g), f32)
                M[np.arange(n_l), np.arange(n_l) % g] = 0.0      # sin autoinhibición
                self._lg[l] = g; self.LM[l] = M
        self._s = _Net()
        self._lib = _load()
        self._build(reservoir, plastic_from)
        self._lib.seed(C.byref(self._s), C.c_uint64(seed + 12345))
        self.rec = None

    @staticmethod
    def _pp(arrs):
        a = (FP * len(arrs))()
        for i, x in enumerate(arrs):
            a[i] = x.ctypes.data_as(FP) if x is not None else FP()
        return a

    def _build(self, reservoir=False, plastic_from=1):
        s, p = self._s, self.p
        self._keep = {}
        def P(name, arrs):
            a = self._pp(arrs); self._keep[name] = a; return a
        s.L, s.T = self.L, p.T
        s.n = self._n.ctypes.data_as(C.POINTER(C.c_int))
        s.m = self.m.ctypes.data_as(C.POINTER(C.c_int))
        s.WT, s.YT, s.ST = P("W", self.W), P("Y", self.Y), P("S", self.S)
        s.bias, s.wpv, s.abias = P("b", self.bias), P("pv", self.wpv), P("ab", self.abias)
        s.v, s.u, s.thr, s.xpre, s.erate = (P(k, getattr(self, k)) for k in ("v", "u", "thr", "xpre", "erate"))
        r = (C.POINTER(C.c_int) * len(self.refr))()
        for i, x in enumerate(self.refr):
            r[i] = x.ctypes.data_as(C.POINTER(C.c_int))
        self._keep["refr"] = r; s.refr = r
        s.cnt_e, s.cnt_b = P("ce", self.cnt_e), P("cb", self.cnt_b)
        for k in ("tau_m", "tau_pre", "tau_a", "tau_e", "tau_thr", "thr_inc", "refr_ms", "alpha", "c",
                  "pb", "lam", "g", "r_hi", "r_lo", "rate_in", "eta_s", "eta_pv", "eta_ip",
                  "pv_gain", "e_max", "g_soma", "eta_a", "noise"):
            setattr(s, k, getattr(p, k))
        s.eta = self.eta.ctypes.data_as(FP); s.rho = self.rho.ctypes.data_as(FP)
        s.stp = int(p.stp)
        s.direct = int(p.direct)
        s.eta_lat, s.rho_lat = p.eta_lat, p.rho_lat
        s.LM = P("LM", self.LM)
        s.lg = self._lg.ctypes.data_as(C.POINTER(C.c_int))
        s.graded = int(p.graded); s.gnorm = int(p.gnorm); s.eta_v = p.eta_v
        s.avar = P("av", self.avar)
        s.learn_from = self.L if reservoir else plastic_from
        if self.conn is not None:
            L = self.L
            U8 = C.POINTER(C.c_uint8); IP = C.POINTER(C.c_int)
            masks = [None] * (L + 1); lists = {k: [None] * (L + 1) for k in ("op", "oi", "ip", "ii")}
            for l, mk in enumerate(self.conn, start=1):
                if mk is None:
                    continue
                mk = np.ascontiguousarray(mk, np.uint8)
                masks[l] = mk
                up, uu = mk.shape
                lists["op"][l] = np.concatenate([[0], np.cumsum(mk.sum(1))]).astype(np.int32)
                lists["oi"][l] = np.concatenate([np.flatnonzero(mk[j]) for j in range(up)]).astype(np.int32)
                lists["ip"][l] = np.concatenate([[0], np.cumsum(mk.sum(0))]).astype(np.int32)
                lists["ii"][l] = np.concatenate([np.flatnonzero(mk[:, v]) for v in range(uu)]).astype(np.int32)
            self._conn_arrays = (masks, lists)
            def PP(arrs, T):
                a = (C.POINTER(T) * len(arrs))()
                for i, x in enumerate(arrs):
                    a[i] = x.ctypes.data_as(C.POINTER(T)) if x is not None else C.POINTER(T)()
                return a
            if self.conn_mode == "mascara":
                s.mask = PP(masks, C.c_uint8); self._keep["mask"] = s.mask
            else:
                for f, k in (("cout_ptr", "op"), ("cout_idx", "oi"), ("cin_ptr", "ip"), ("cin_idx", "ii")):
                    arr = PP(lists[k], C.c_int); self._keep[f] = arr; setattr(s, f, arr)

    def record(self, on: bool = True):
        """Registra spikes, ráfagas, apicales y trazas de cada paso (sólo para tests)."""
        s = self._s
        if not on:
            s.rec_e = s.rec_b = s.rec_u = s.rec_x = FPP(); self.rec = None; return
        T = self.p.T
        self.rec = {k: [np.zeros((T, n), np.float32) for n in self.sizes] for k in ("e", "b", "u", "x")}
        self._keep["re"] = self._pp(self.rec["e"]); s.rec_e = self._keep["re"]
        self._keep["rb"] = self._pp(self.rec["b"]); s.rec_b = self._keep["rb"]
        self._keep["ru"] = self._pp(self.rec["u"]); s.rec_u = self._keep["ru"]
        self._keep["rx"] = self._pp(self.rec["x"]); s.rec_x = self._keep["rx"]

    def step(self, x, label: int = -1, learn: bool = True):
        """Presenta x (en [0,1]) durante T ms. Devuelve los eventos por clase de la salida."""
        x = np.ascontiguousarray(x, np.float32).ravel()
        r = self._lib.run(C.byref(self._s), x.ctypes.data_as(FP), int(label), self.classes, int(learn))
        if r != 0:
            raise RuntimeError(f"núcleo: código {r}")
        return self.cnt_e[self.L].reshape(self.classes, -1).sum(1)

    def unit_counts(self, l):
        """Eventos y ráfagas por unidad (suma sobre el ensamble) de la capa l."""
        m = int(self.m[l])
        return self.cnt_e[l].reshape(-1, m).sum(1), self.cnt_b[l].reshape(-1, m).sum(1)

    def predict(self, x):
        return int(np.argmax(self.step(x, -1, learn=False) + 1e-3 * np.random.rand(self.classes)))

    def counts(self, x):
        """Eventos por capa (sin aprendizaje ni enseñanza): códigos para la sonda lineal."""
        self.step(x, -1, learn=False)
        return [self.unit_counts(l)[0] for l in range(1, self.L + 1)]

    def spikes(self):
        """Spikes emitidos en la última presentación (evento + spikes extra de la ráfaga:
        1 en la binaria, K b en la graduada)."""
        K = max(int(self.p.graded), 1)
        return float(sum(e.sum() + K * b.sum() for e, b in zip(self.cnt_e[1:], self.cnt_b[1:])))
