"""Los bancos externos con lo pesado en Rust: la misma red, bit a bit, por filas y por columnas, con sueño y sin él."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
import exp_externo as XE  # noqa: E402

nucleo_externo = pytest.importorskip("bioelastic.dendritas.nucleo_externo")
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402

try:
    nucleo_externo._lib(), nucleo_externo._blas()
except (RuntimeError, OSError) as e:
    pytest.skip(f"núcleo no disponible: {e}", allow_module_level=True)

SUENO = {**{k: v for k, v in SUENO_DEFECTO.items() if k not in ("seguro", "bloque", "repasos_por_paso")}, "theta_on": 0.001, "n_sonda": 40, "n_ausente": 40}
CASOS = {"default": dict(modos_eps=0.3), "con_sueno": dict(modos_eps=0.3, sueno=SUENO), "sin_modos": {}, "reservorio": dict(regla="res", modos_eps=0.3),
         "vuelta": dict(modos_eps=0.3, retro=0.0), "vuelta_con_sueno": dict(modos_eps=0.3, sueno=SUENO, retro=0.0)}


def _vivir(rapida, por_columnas, lote, kw):
    kw = dict(kw)
    net = XE.RedTasas([90, 37, 21, 5], kw.pop("regla", "h3c"), 0.1, 3, salida="logodds", **kw)
    if rapida:
        nucleo_externo.acelerar(net, contar=True)
        assert isinstance(net, XE.RedTasas) and type(net) is not XE.RedTasas
    r = np.random.default_rng(0)
    medias, dichos = r.random((5, 90)), []
    for i in range(60):
        n = 1 if i == 7 else lote                       # un lote de una muestra lo hace la referencia
        y = r.integers(3 if i < 30 else 5, size=n) + (0 if i < 30 else 0)
        y = np.where(i < 30, y % 2, 2 + y % 3)          # cambian las clases: lo de antes queda ausente
        X = np.clip(medias[y] + 0.1 * r.standard_normal((n, 90)), 0, 1).astype(np.float32)
        dichos.append(net.train_batch(np.asfortranarray(X) if por_columnas else X, y))
    return net, np.concatenate(dichos), net.salida(X), net.actividad(X)


@pytest.mark.parametrize("por_columnas", (False, True))
@pytest.mark.parametrize("caso", CASOS)
def test_igual_a_la_referencia(caso, por_columnas):
    (a, da, sa, ta), (b, db, sb, tb) = (_vivir(q, por_columnas, 10, CASOS[caso]) for q in (False, True))
    assert np.array_equal(da, db) and np.array_equal(sa, sb) and ta == tb
    assert all(np.array_equal(x, y) for x, y in zip(a.W[1:] + a.b[1:] + a.Y[1:], b.W[1:] + b.b[1:] + b.Y[1:]))
    if a.sueno is not None:
        assert a.sueno.resumen() == b.sueno.resumen() and a.sueno.repasos > 0
    if a.vm is not None:
        for l, c in a.vm.circ.items():
            d = b.vm.circ[l]
            assert np.array_equal(c.H, d.H) and c.P == d.P and c.spk_laterales == d.spk_laterales
            assert np.array_equal(a.vm.lam[l], b.vm.lam[l]) and a.vm.pot[l] == b.vm.pot[l]
        assert a.vm.spk_sin_observar == b.vm.spk_sin_observar


def test_sin_contar_los_laterales_quedan_en_nan():
    net = nucleo_externo.acelerar(XE.RedTasas([30, 12, 4], "h3c", 0.1, 3, salida="logodds", modos_eps=0.3))
    net.train_batch(np.random.default_rng(0).random((8, 30)), np.arange(8) % 4)
    assert np.isnan(net.vm.spikes_laterales_por_muestra())
