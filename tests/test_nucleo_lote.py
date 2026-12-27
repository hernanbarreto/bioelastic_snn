"""El lote (nucleo/lote): las vidas que avanzan juntas son, bit a bit, las mismas que sueltas con `exacto=False`."""
import shutil
import subprocess
from pathlib import Path

import pytest

from bioelastic.mundo import nucleo, pong
from bioelastic.mundo.cerebro import DEFECTO_030, SUENO_DEFECTO

LOTE = Path(__file__).resolve().parents[1] / "nucleo" / "lote"
if shutil.which("g++") is None:
    pytest.skip("falta g++ para el motor del lote", allow_module_level=True)
try:
    nucleo.biblioteca()
except (RuntimeError, OSError) as e:
    pytest.skip(f"núcleo no disponible: {e}", allow_module_level=True)

# un sueño que llega pronto
SUENO = {**SUENO_DEFECTO, "theta_on": 0.004, "n_sonda": 30, "n_ausente": 30, "max_repasos": 200}
PLACA = ("-DLOTE_HILOS_EN_CPU", "-DLOTE_GRUPO=8")        # un hilo por vida, como en la placa, corrido en CPU


def _pedidos(mundo, pasos, n, prof=None, serie=0, cfg=None, desde=100, **cer):
    # el lote todavía no tiene la exploración del default 0.4.0
    P = [nucleo.pedido(mundo, s, pasos, cerebro={**DEFECTO_030, **cer}, estado=True, serie=serie, cfg=cfg) for s in range(desde, desde + n)]
    for p in P:
        if prof is not None:
            p["cerebro"]["profundidad"] = prof
    return P


CASOS = {
    "carro": lambda n: _pedidos("carro", 20_000, n, sueno=SUENO),
    "montana": lambda n: _pedidos("montana", 1000, n),
    "acrobot": lambda n: _pedidos("acrobot", 1000, n),
    "atrapar": lambda n: _pedidos("atrapar", 2000, n, serie=500),
    "pong": lambda n: _pedidos("pong", 5000, n, sueno=SUENO, desde=0),
    "pong_que_evoluciona": lambda n: _pedidos("pong", 3000, n, cfg=pong.ConfigPong(evolucion_desde=1, dominio_llegadas=5, dominio_tasa=0.2)),
    "sin_sueno_ni_modos": lambda n: _pedidos("carro", 1500, n, sueno=None, modos=0.0),
    "profunda": lambda n: _pedidos("carro", 1000, n, prof={"columna": 1.0, "azar": 0.3, "olvido": 1e-4, "siguiente": 0.3}, ocultas=(20, 20, 33)),
    "giro_comun": lambda n: _pedidos("carro", 20_000, n, sueno={**SUENO, "semilla_giro": 7}),
}


@pytest.mark.parametrize("caso", CASOS)
@pytest.mark.parametrize("camino", ("registros", "placa"))
def test_el_lote_da_las_mismas_vidas(caso, camino):
    motor = nucleo.motor(*(PLACA if camino == "placa" else ()))
    P = CASOS[caso](motor.ancho_ + 2 if camino == "registros" else motor.ancho_)       # un grupo a medio llenar
    sueltas, juntas = nucleo.vidas(P, exacto=False), nucleo.lote(P, motor_=motor)
    assert [i for i, (a, b) in enumerate(zip(sueltas, juntas)) if a != b] == []
    if caso in ("carro", "pong", "giro_comun"):
        assert sum(r["cuenta"]["repasos"] for r in juntas) > 0


def test_en_32_bits_vive():
    """Con todo en 32 bits es otra vida: acá solo se mira que ande; la equivalencia en distribución está en README 4.6."""
    motor = nucleo.motor(*PLACA, "-DLOTE_F32")
    P = _pedidos("carro", 20_000, 8, sueno=SUENO)
    juntas = nucleo.lote(P, motor_=motor)
    for a, b in zip(nucleo.vidas(P, exacto=False), juntas):
        assert b["cuenta"]["pasos"] == 20_000
        assert b["spikes_por_paso"] == pytest.approx(a["spikes_por_paso"], rel=0.2)
    assert sum(r["cuenta"]["repasos"] for r in juntas) > 0


def test_lo_que_no_esta_da_un_error_claro():
    motor = nucleo.motor(*PLACA)
    with pytest.raises(RuntimeError, match="no está en el lote"):
        nucleo.lote([nucleo.pedido("carro", 1, 10, cerebro={**DEFECTO_030, "suficiencia": True})], motor_=motor)
    with pytest.raises(RuntimeError, match="no está en el lote"):
        nucleo.lote([nucleo.pedido("carro", 1, 10)], motor_=motor)          # explorar, del default 0.4.0
    with pytest.raises(RuntimeError, match="solo difieren en la semilla"):
        nucleo.lote([nucleo.pedido("carro", 1, p, version="v030") for p in (10, 20)], motor_=motor)


def test_compila_para_la_placa(tmp_path):
    """El código intermedio de NVIDIA, sin placa: todo queda adentro, nada se llama de una biblioteca y cada FMA está escrita."""
    if shutil.which("clang++") is None:
        pytest.skip("falta clang++")
    r = subprocess.run(["bash", str(LOTE / "comprobar_placa.sh"), str(tmp_path / "lote.ptx")], capture_output=True, text=True, timeout=900)
    if "Unable to find target" in r.stderr or "No available targets" in r.stderr:
        pytest.skip("este clang no tiene el destino de NVIDIA")
    assert r.returncode == 0, r.stderr[-2000:]
    ptx = (tmp_path / "lote.ptx").read_text()
    assert ".extern" not in ptx and "fma.rn.f64" in ptx and ".approx" not in ptx and ".ftz" not in ptx
