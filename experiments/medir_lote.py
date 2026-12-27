"""El lote en una placa de NVIDIA (README 4.6): compila, comprueba que las vidas sean las mismas que en CPU y mide cuántos pasos por segundo rinde.

    python experiments/medir_lote.py --motor placa                 # con nvcc: compila nucleo/lote/placa.cu, en 64 y en 32 bits
    python experiments/medir_lote.py --motor cpu --vidas 16 64     # lo mismo con el motor de CPU, como ensayo

Compara contra `nucleo.vidas(exacto=False)`, bit a bit, y sigue solo si todas son iguales; en 32 bits son otras vidas y no se comparan. El
costo de nacer y resumir no cuenta: cada medida es la diferencia entre una corrida larga y una corta. Escribe una línea JSON por medida."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from bioelastic.mundo import nucleo  # noqa: E402

LOTE = RAIZ / "nucleo" / "lote"
NVCC = ("nvcc", "-std=c++17", "-O3", "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false", "-shared", "-fPIC")


def motor(cual: str, f32: bool) -> nucleo.Motor:
    opciones = ("-DLOTE_F32",) if f32 else ()
    if cual == "cpu":
        return nucleo.motor(*opciones)
    if cual != "placa":
        return nucleo.Motor.de(cual)
    so = Path(tempfile.mkdtemp()) / "liblote_placa.so"
    subprocess.run([*NVCC, *opciones, "-o", str(so), str(LOTE / "placa.cu")], check=True)
    return nucleo.Motor.de(so)


def pedidos(mundo: str, n: int, pasos: int, giro: bool, base: dict) -> list[dict]:
    from bioelastic.mundo.cerebro import SUENO_DEFECTO
    cer = {**base, **({"sueno": {**SUENO_DEFECTO, "semilla_giro": 1}} if giro else {})}
    return [nucleo.pedido(mundo, 9000 + s, pasos, cerebro=cer) for s in range(n)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--motor", default="placa", help="placa, cpu o la ruta de una biblioteca ya compilada")
    a.add_argument("--mundos", nargs="+", default=list(nucleo.MUNDOS))
    a.add_argument("--vidas", nargs="+", type=int, default=[1024, 4096, 16384])
    a.add_argument("--pasos", type=int, default=2000)
    a.add_argument("--hilos", type=int, default=1, help="solo para el motor de CPU")
    a.add_argument("--precision", nargs="+", type=int, default=[64, 32], choices=(64, 32))
    a.add_argument("--cerebro", type=json.loads, default={}, help="argumentos de CerebroTasas sobre el default, en JSON")
    a = a.parse_args()
    for bits in a.precision:
        m = motor(a.motor, bits == 32)
        if bits == 64:
            for mundo in a.mundos:
                P = pedidos(mundo, m.ancho_, 3 * a.pasos, False, a.cerebro)
                iguales = sum(x == y for x, y in zip(nucleo.vidas(P, exacto=False), nucleo.lote(P, a.hilos, m)))
                print(json.dumps({"mundo": mundo, "iguales": iguales, "de": len(P)}), flush=True)
                if iguales < len(P):
                    sys.exit("la placa no da las mismas vidas: antes de medir hay que encontrar dónde se separan")
        for mundo in a.mundos:
            for giro in (False, True):
                for n in a.vidas:
                    t = []
                    for pasos in (a.pasos, 3 * a.pasos):
                        P = pedidos(mundo, n, pasos, giro, a.cerebro)
                        t0 = time.perf_counter()
                        nucleo.lote(P, a.hilos, m)
                        t.append(time.perf_counter() - t0)
                    print(json.dumps({"mundo": mundo, "bits": bits, "giro_comun": giro, "vidas": n, "MB_por_vida": round(nucleo.bytes_por_vida(P[0], m) / 1e6, 3),
                                      "pasos_por_segundo": round(2 * a.pasos * n / (t[1] - t[0]))}), flush=True)


if __name__ == "__main__":
    main()
