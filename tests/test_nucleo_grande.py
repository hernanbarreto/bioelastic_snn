"""El motor de la red grande (nucleo/grande): la misma vida que el núcleo, salvo el redondeo, con la corteza detrás de cuatro operaciones."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bioelastic.mundo import nucleo
from bioelastic.mundo.cerebro import DEFECTO_040, SUENO_DEFECTO

GRANDE = Path(__file__).resolve().parents[1] / "nucleo" / "grande"
if shutil.which("g++") is None:
    pytest.skip("falta g++ para el motor grande", allow_module_level=True)
try:
    nucleo.biblioteca()
except (RuntimeError, OSError) as e:
    pytest.skip(f"núcleo no disponible: {e}", allow_module_level=True)

V040 = dict(DEFECTO_040, eta=0.1, explorar=1000.0, silencio=True, sustento=True, retro=0.0)
SUENO = {**SUENO_DEFECTO, "theta_on": 0.004, "n_sonda": 30, "n_ausente": 30, "max_repasos": 200}


def _vida(p):
    return nucleo.vidas([p], exacto=False)[0]               # el orden de las sumas está escrito: no depende del NumPy que haya


def _dos(mundo, s, pasos, **k):
    p = nucleo.pedido(mundo, s, pasos, cerebro=k.pop("cerebro", {}), registrar=True, estado=True, **k)
    return _vida(p), _vida(nucleo.con_motor(p))


# semillas que no agrandan el redondeo: hay vidas donde el motor de 32 bits y el mismo en 64 (-DGR_64) se separan cien veces más
@pytest.mark.parametrize("ocultas, tope, s", (((32, 32), 0, 1), ((40, 24, 30), 0, 2), ((150, 90), 6, 1)))
def test_la_misma_vida_salvo_el_redondeo(ocultas, tope, s):
    a, b = _dos("carro", s, 500, cerebro={"ocultas": ocultas, "modos_tope": tope})
    A, B = (np.array(r["registro"], float) for r in (a, b))
    assert np.array_equal(A[:, 0], B[:, 0])
    assert np.abs(A[:, 4] - B[:, 4]).max() < 1e-4 and np.abs(A[:, 1:3] - B[:, 1:3]).max() <= 1e-3 * A[:, 2].max()
    for q, n in (("W", "w"), ("b", "b"), ("Y", "y"), ("H", "h")):
        w = np.concatenate([np.array(x).ravel() for x in a["estado"][q]])
        assert np.abs(w - np.array(b["estado"][n])).max() < 1e-4
    assert a["cuenta"]["syn_vuelta"] > 0 and a["cuenta"]["syn_lateral"] == b["cuenta"]["syn_lateral"] > 0


def test_duerme_igual():
    a, b = _dos("carro", 3, 20_000, cerebro={**V040, "sueno": SUENO}, examen=500)
    assert min(a["cuenta"]["repasos"], b["cuenta"]["repasos"]) > 0
    # más adelante el redondeo de cada máquina puede cambiar un acto, y con él la vida
    assert [e[:2] for e in a["episodios"] if e[1] < 2000] == [e[:2] for e in b["episodios"] if e[1] < 2000]


class _Conf(ctypes.Structure):
    _fields_ = [("capas", ctypes.c_int64), ("tam", ctypes.c_int64 * 9), ("k", ctypes.c_int64 * 9), *((q, ctypes.c_double) for q in ("eta", "amp", "resolucion", "eps_modos"))]


def test_guarda_abre_y_clona():
    """Abrir un lugar devuelve la red que se guardó, bit a bit; una copia aprende sin tocar a la otra; borrar un lugar no toca a la red viva."""
    L, V, rng, n = ctypes.CDLL(nucleo.motor_grande()), ctypes.c_void_p, np.random.default_rng(0), (20, 32, 24, 4)
    L.grande_nace.restype = L.grande_clona.restype = V
    for f, a in (("nace", [V] * 5), ("clona", [V]), ("muere", [V]), ("propaga", [V, V]), ("aprende", [V, V, ctypes.c_int, ctypes.c_int, V]), ("copia", [V, ctypes.c_int64, ctypes.c_int64]), ("borra", [V, ctypes.c_int64])):
        getattr(L, "grande_" + f).argtypes = a
    k = [0, 6, 9, 7]
    c = _Conf(3, (ctypes.c_int64 * 9)(*n), (ctypes.c_int64 * 9)(*k), 0.1, 0.125, 1e-6, 0.3)
    al = lambda m: (rng.standard_normal(m) / 5).astype(np.float32)  # noqa: E731
    w, b, y, h = al(sum(n[i] * n[i + 1] for i in range(3))), al(sum(n[1:])), al(n[1] * n[2] + n[2] * n[3]), al(sum(k[i + 1] * (n[i] + 1) for i in range(3)))
    g = L.grande_nace(ctypes.byref(c), *(x.ctypes.data for x in (w, b, y, h)))
    x = rng.random(sum(n)).astype(np.float32)

    def ve(de):
        e = x.copy()
        L.grande_propaga(de, e.ctypes.data)
        return e

    def aprende(de, veces):
        r = np.zeros(36)
        for i in range(veces):
            L.grande_aprende(de, ve(de).ctypes.data, i % 4, 1, r.ctypes.data)
    antes = ve(g)
    L.grande_copia(g, 0, 5)
    aprende(g, 70)                                       # más de 64: el circuito de los modos también aprende
    despues = ve(g)
    assert np.abs(antes - despues).max() > 1e-3
    otra = L.grande_clona(g)
    assert np.array_equal(ve(otra), despues)
    L.grande_copia(otra, 5, 0)
    assert np.array_equal(ve(otra), antes) and np.array_equal(ve(g), despues)
    aprende(otra, 3)
    assert np.array_equal(ve(g), despues)
    L.grande_copia(g, 5, 0)
    L.grande_borra(g, 5)
    assert np.array_equal(ve(g), antes)
    L.grande_muere(g)
    L.grande_muere(otra)


def test_una_vida_de_dos_juegos_con_ramas():
    """Domina CartPole, pasa a Atrapar y vuelve: guarda la red, abre otra y la recuerda. Los exámenes viven en copias y no tocan la red viva."""
    carro, atrapar = {"juego": "carro", "racha": 10, "pasos": 40_000, "nombre": "carro"}, {"juego": "atrapar", "racha": 20, "pasos": 20_000, "nombre": "atrapar"}
    D = {"carro": carro, "atrapar": atrapar}
    p = nucleo.con_motor(nucleo.pedido_desafios([carro, atrapar, {**carro, "pasos": 3000}], 2, D, 1))
    sin, con = (nucleo.vidas_desafios([{**p, "examen": x}], exacto=False)[0] for x in (0, 300))
    assert {"guarda", "recuerda"} <= {h[1].split(" ")[0] for h in sin["ramas"]}
    assert sin["ramas"] == con["ramas"] and [f["intentos"] for f in sin["fases"]] == [f["intentos"] for f in con["fases"]]


def test_lo_que_no_lleva_da_un_error_claro():
    for k in ({"retro": None}, {"sin": ("sesgos",)}, {"profundidad": {"columna": 1.0, "siguiente": 0.3}, "ramas": 0, "suficiencia": None}):
        with pytest.raises(RuntimeError, match="el motor grande lleva la red vigente"):
            _vida(nucleo.con_motor(nucleo.pedido("carro", 1, 10, cerebro=k)))
    with pytest.raises(RuntimeError, match="motor grande"):
        _vida(nucleo.con_motor(nucleo.pedido("carro", 1, 10), "/no/existe.so"))


def test_compila_para_la_placa(tmp_path):
    if shutil.which("clang++") is None:
        pytest.skip("falta clang")
    r = subprocess.run(["bash", str(GRANDE / "comprobar_placa.sh"), str(tmp_path / "g.ptx")], capture_output=True, text=True)
    if "unable to create target" in r.stderr or "nvptx" in r.stderr.lower():
        pytest.skip("clang sin el destino de NVIDIA")
    assert r.returncode == 0, r.stderr[-2000:]
