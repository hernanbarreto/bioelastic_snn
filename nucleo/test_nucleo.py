"""Tests propios del puerto a Rust (además de los de dendritas, que corren en nucleo/ref con la
comparación bit a bit en cada llamada a run)."""
import ctypes as C
import os

import numpy as np
import pytest

import dual
from ref.dendritas import DendriticNet, Params
from ref.dendritas import net as _net


def test_mismo_struct():
    """Tamaño y desplazamiento de cada campo de Net iguales a los de ctypes en net.py."""
    lib = C.CDLL(dual._rust())
    out = (C.c_uint64 * 128)()
    k = lib.nucleo_layout(out, 128)
    fields = [f[0] for f in _net._Net._fields_]
    assert k == len(fields) + 1, f"Rust tiene {k - 1} campos, net.py {len(fields)}"
    assert out[0] == C.sizeof(_net._Net)
    for i, f in enumerate(fields):
        assert out[i + 1] == getattr(_net._Net, f).offset, f"campo {f}"


GRID = [dict(), dict(stp=0), dict(graded=4), dict(graded=3, gnorm=1), dict(gnorm=1, stp=0),
        dict(pop=3, noise=0.05), dict(pop=2, noise=0.1, graded=2, gnorm=1, stp=0),
        dict(lam=0.05), dict(pop=2, noise=0.02, lam=0.05), dict(direct=0, graded=3, gnorm=1),
        dict(e_max=0.0, g_soma=0.0), dict(T=7, eta_s=1e-2, eta_a=1e-2),
        # regla de las capas ocultas (etapa 3, búsqueda evolutiva)
        dict(th_b=1.11, th_u=0.44, th_h=-1.58, th_thr=0.32, ltd=0.125, pb=0.2, alpha=1.57),
        dict(th_b=0.5, th_u=0.8, th_h=0.7, th_thr=0.1, ltd=-0.05, lam=0.05, pop=2, noise=0.05),
        dict(th_u=0.6, th_h=-1.0, th_thr=0.4, ltd=0.1, gnorm=0, direct=0, e_max=0.0),
        dict(th_b=1.11, th_u=0.44, th_h=-1.58, th_thr=0.32, ltd=0.125, sst_g=1, eta_s=1e-2, eta_a=1e-2),
        dict(th_u=0.6, th_h=-1.0, th_thr=0.4, ltd=0.1, sst_g=1, direct=0, pop=2, noise=0.05)]


@pytest.mark.skipif(os.environ.get("NUCLEO_MODO", "dual") != "dual", reason="sólo en modo dual")
@pytest.mark.parametrize("kw", GRID, ids=lambda d: ",".join(f"{k}={v}" for k, v in d.items()) or "defecto")
@pytest.mark.parametrize("arq", [[12, 16, 4], [10, 9, 7, 6, 3]], ids=["2capas", "4capas"])
def test_combinaciones_bit_a_bit(kw, arq):
    p = Params(**({"T": 25} | kw))
    classes = arq[-1] if arq[-1] < 4 else 2
    net = DendriticNet(arq, classes, p, seed=11)
    rng = np.random.default_rng(2)
    n0 = dual.COMPARACIONES["run"]
    for it in range(8):
        x = (rng.random(arq[0]) * (rng.random(arq[0]) > 0.3)).astype(np.float32)
        label = int(rng.integers(-1, classes))
        net.step(x, label, learn=bool(it % 4 != 3))
        if it == 4:
            net.record(True)
    assert dual.COMPARACIONES["run"] - n0 == 8


@pytest.mark.skipif(os.environ.get("NUCLEO_MODO", "dual") != "dual", reason="sólo en modo dual")
@pytest.mark.parametrize("extra", [dict(reservoir=True), dict(plastic_from=2)])
def test_reservorio_y_ablacion(extra):
    net = DendriticNet([12, 10, 8, 4], 2, Params(T=20), seed=4, **extra)
    for k in range(6):
        net.step(np.linspace(0, 1, 12, dtype=np.float32), k % 2)


@pytest.mark.skipif(os.environ.get("NUCLEO_MODO", "dual") != "dual", reason="sólo en modo dual")
def test_tamano_real_y_largo():
    """Tamaño de los experimentos (784-300-10, T=100) durante 20 presentaciones."""
    net = DendriticNet([784, 300, 300, 10], 10, Params(), seed=0)
    rng = np.random.default_rng(0)
    for k in range(20):
        net.step(rng.random(784).astype(np.float32) * (rng.random(784) > 0.8), int(k % 10))


@pytest.mark.skipif(os.environ.get("NUCLEO_MODO", "dual") != "dual", reason="sólo en modo dual")
def test_errores_iguales():
    """Capa de más de MAXN neuronas: el mismo código de error (-2) en C y Rust."""
    net = DendriticNet([8, 8200, 2], 2, Params(T=2), seed=0)
    with pytest.raises(RuntimeError, match="-2"):
        net.step(np.ones(8, np.float32), 0)


def test_control_negativo_el_comparador_detecta_diferencias():
    """El mismo comparador, con C -ffast-math en lugar de Rust, tiene que encontrar diferencias:
    si no, la igualdad de los demás tests no probaría nada."""
    d = dual.Dual.__new__(dual.Dual)
    d.c = dual._cdll(dual._compile_c("c"))
    d.r = dual._cdll(dual._compile_c("c-fast"))
    net = DendriticNet([784, 300, 10], 10, Params(), seed=0)
    net._lib = d
    rng = np.random.default_rng(0)
    with pytest.raises(dual.Diferencia, match="difieren"):
        for k in range(10):
            net.step(rng.random(784).astype(np.float32), k % 10)


def test_hubo_comparaciones():
    assert os.environ.get("NUCLEO_MODO", "dual") != "dual" or dual.COMPARACIONES["run"] > 100


def test_contador_reproducible_y_distinto_del_xorshift(azar):
    """Con el azar por contador, misma semilla da el mismo estado; y el estado no es el del
    xorshift (si lo fuera, el contador no estaría en uso)."""
    if azar != "contador":
        pytest.skip("sólo para el azar por contador")
    rng = np.random.default_rng(3)
    xs = [rng.random(12).astype(np.float32) for _ in range(4)]

    def corre(lib):
        _net._lib, _net._load = lib, (lambda: lib)
        net = DendriticNet([12, 10, 3], 3, Params(T=30, pop=2, noise=0.05, graded=3), seed=9)
        for k, x in enumerate(xs):
            net.step(x, k % 3)
        return np.concatenate([w.ravel() for w in net.W[1:]] + [c.ravel() for c in net.cnt_e[1:]])

    a, b = corre(dual.cargar("rust")), corre(dual.cargar("rust"))
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != corre(dual.cargar("rust-xorshift")).tobytes()


@pytest.mark.parametrize("perfil", ["debug", "seguro"])
def test_columna_segura_y_debug_iguales_al_c(perfil, azar):
    """La biblioteca de depuración y la release con columna_segura (control de límites en la
    plasticidad) dan lo mismo que el C de referencia, igual que la release con columna_rapida."""
    if azar != "contador":
        pytest.skip("una vez alcanza")
    d = dual.Dual.__new__(dual.Dual)
    d.c = dual._cdll(dual._compile_c("c", dual.CORE_CTR))
    d.r = dual._cdll(dual._rust_perfil(perfil))
    _net._lib, _net._load = d, (lambda: d)
    for kw in (dict(), dict(pop=2, noise=0.05, graded=3, gnorm=1), dict(lam=0.05, pop=2, noise=0.05),
               dict(th_b=1.11, th_u=0.44, th_h=-1.58, th_thr=0.32, ltd=0.125, pop=2, noise=0.05, sst_g=1)):
        net = DendriticNet([20, 12, 9, 4], 2, Params(T=20, eta_s=1e-2, **kw), seed=5)
        rng = np.random.default_rng(1)
        for k in range(4):
            net.step(rng.random(20).astype(np.float32), k % 2)


def test_entradas_del_mismo_bloque_son_independientes(azar):
    """Las cuatro entradas que comparten un bloque Philox no están correlacionadas más que dos
    entradas de bloques distintos (y la tasa es la pedida)."""
    if azar != "contador":
        pytest.skip("sólo para el azar por contador")
    lib = dual.cargar("rust")
    _net._lib, _net._load = lib, (lambda: lib)
    net = DendriticNet([16, 4], 1, Params(T=200), seed=21)
    spikes = []
    for _ in range(25):
        net.record(True)
        net.step(np.full(16, 0.5, np.float32), -1, learn=False)
        spikes.append(net.rec["e"][0].copy())
    s = np.concatenate(spikes)                                    # (5000, 16)
    assert abs(s.mean() - 0.2 * 0.5) < 0.01                       # rate_in * x
    cc = np.corrcoef(s.T)
    mismo = [cc[a, b] for a in range(16) for b in range(16) if a < b and a // 4 == b // 4]
    otro = [cc[a, b] for a in range(16) for b in range(16) if a < b and a // 4 != b // 4]
    assert max(abs(c) for c in mismo) < 0.05 and max(abs(c) for c in otro) < 0.05


# arrays de net.py que el núcleo lee o escribe -> nombre en _arrays de dual.py
_ESPEJO = {"W": "WT", "Y": "YT", "S": "ST", "bias": "bias", "wpv": "wpv", "abias": "abias", "v": "v",
           "u": "u", "thr": "thr", "xpre": "xpre", "erate": "erate", "cnt_e": "cnt_e", "cnt_b": "cnt_b",
           "avar": "avar", "refr": "refr"}
# punteros del struct que la verificación dual no compara, con su motivo
_SIN_COMPARAR = {"n", "m", "eta", "rho", "lg",                   # entradas constantes
                 "rec_e", "rec_b", "rec_u", "rec_x",              # registros: se comparan con record(True)
                 "mask", "cout_ptr", "cout_idx", "cin_ptr", "cin_idx",   # conectividad: sólo Rust
                 "rng"}                                           # estado del azar: dual lo compara aparte


@pytest.mark.parametrize("kw", [dict(), dict(direct=0), dict(pop=2, noise=0.02),
                                dict(th_b=1.11, th_u=0.44, th_h=-1.58, th_thr=0.32, ltd=0.125, sst_g=1)])
def test_dual_compara_todos_los_arrays(kw):
    """Cada array que el núcleo puede escribir se compara entero entre C y Rust: falla si dual.py
    omite un array o lo toma con otro tamaño que el que tiene en net.py."""
    net = DendriticNet([10, 9, 7, 6, 3], 3, Params(T=5, **kw), seed=1)
    arr = dual._arrays(net._s)
    vistos = set()
    for attr, key in _ESPEJO.items():
        for l, a in enumerate(getattr(net, attr)):
            if a is None or a.size == 0 or (attr in ("v", "u", "thr", "erate", "bias", "wpv", "abias", "avar",
                                                     "cnt_e", "cnt_b", "refr") and l == 0 and f"{key}[0]" not in arr):
                continue
            k = f"{key}[{l}]"
            assert k in arr, f"{k} no se compara"
            assert arr[k].size == a.size, f"{k}: dual.py toma {arr[k].size}, net.py tiene {a.size}"
            vistos.add(k)
    assert set(arr) <= vistos, f"sin espejo en net.py: {set(arr) - vistos}"
    punteros = {f for f, t in net._s._fields_ if hasattr(t, "_type_") and hasattr(t._type_, "_type_")}
    sobran = punteros - set(_ESPEJO.values()) - _SIN_COMPARAR
    assert not sobran, f"punteros del struct sin comparar ni motivo: {sobran}"
