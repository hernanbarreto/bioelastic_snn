"""Por qué la red pierde plata con la batería: la misma vida cambiando una sola cosa del mundo. Solo la ventana piloto; no mide ni confirma nada.

    python experiments/reales/diag_luz.py [regiones]

real         los precios de verdad, pagando en el momento (caja) o al vender (margen)
reloj        sin ruido ni sorpresas: barato de 0 a 6 (20), caro de 17 a 21 (60) y 40 el resto, todos los días iguales, dos años
sin_hambre   los precios de verdad, y vivir no cuesta nada: la deuda no crece
"""
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", BIOELASTIC_NUCLEO="1")
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402

import exp_luz as X  # noqa: E402
from bioelastic.mundo import bateria as B  # noqa: E402
from bioelastic.mundo import nucleo  # noqa: E402


def mundo(que: str, region: str, cuenta: str) -> B.MundoBateria:
    if que == "reloj":
        n = B.MES + X.LARGO
        h = np.arange(n) % B.DIA
        p = np.where(h < 12, 20.0, np.where((h >= 34) & (h < 42), 60.0, 40.0))
        return B.MundoBateria(B.cinta(p, p * 200, 30), B.MES, B.ConfigBateria(cuenta=cuenta))
    m = X.mundo(region, 1999, cuenta)
    if que == "sin_hambre":
        m.cfg = B.ConfigBateria(cuenta=cuenta, basal=0.0, por_spike=0.0, por_sinapsis=0.0)
    return m


def una(que: str, region: str, cuenta: str, s: int = 530_000) -> None:
    cer = {"precios": (0.0, 0.0, 0.0)} if que == "sin_hambre" else None          # lo que cree que gasta es lo que gasta
    r = nucleo.vidas([nucleo.pedido_bateria(mundo(que, region, cuenta), s, cerebro=cer, registrar=True)])[0]
    m = B.repetir(mundo(que, region, cuenta), r["actos"])
    v, a = X.medir(m), X.adentro(m, r)
    o = B.plan(m.c.precio[m.i0:], m.cfg.rinde)[0] / (m.t / B.DIA)
    print(f"{que:10s} {region:4s} {cuenta:6s} por día {v['por_dia']:8.2f}, mitades {v['por_dia_mitades'][0]:8.2f} {v['por_dia_mitades'][1]:8.2f}, óptimo {o:7.2f}; ciclos {v['ciclos_por_dia']:.2f} "
          f"vacía {v['vacia']:.2f} E {r['E_final']:.1f} reposo {a['reposo']:.2f}\n   elige [descarga, espera, carga], precio barato a caro, con carga a medias: "
          f"{[x[1] for x in a['elige']]}\n   vacía: {[x[0] for x in a['elige']]}\n   vale la carga {[None if x is None else round(x, 2) for x in a['vale_la_carga']]}  compra a {a['compra_a']} vende a {a['vende_a']}"
          f"\n   compras por hora {a['compras_por_hora']}\n   ventas por hora  {a['ventas_por_hora']}\n   ramas {a['ramas']} suficiencia {a['suficiencia']}", flush=True)


if __name__ == "__main__":
    for c in ("caja", "margen"):
        una("reloj", "", c)
    for r in (sys.argv[1] if len(sys.argv) > 1 else "NSW,SA").split(","):
        for q in ("real", "sin_hambre"):
            for c in ("caja", "margen"):
                una(q, r, c)
