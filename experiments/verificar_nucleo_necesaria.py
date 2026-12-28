"""El núcleo contra la referencia, bit a bit, con cada pieza sacada (README 6.38): tres vidas por mundo y condición.

    python experiments/verificar_nucleo_necesaria.py [--mundos carro,w4,pong] [--tandas 1,2,3]

CartPole, 10 000 pasos; W4, 10 000, con el destete en el 4 000; Pong, una de 55 000, que pasa por el mundo que evoluciona, y dos de 15 000. Semillas 90100 a 90102, que ninguna medición usa.
"""
import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_necesaria as N  # noqa: E402

PASOS = {"carro": (10_000,) * 3, "w4": (10_000,) * 3, "pong": (55_000, 15_000, 15_000)}
SEMILLAS = range(90100, 90103)
FUERA = {"segundos", "cpu_s", "codigo", "motor"}
SOLO_NUCLEO = {"spk_giro", "syn_guardar"}      # contadores que la referencia no lleva: el núcleo cuenta el giro y el guardado, sin cobrarlos


def diferencias(a, b, ruta="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted((set(a) | set(b)) - (SOLO_NUCLEO if ruta == "/cuenta" else set() if ruta else FUERA)):
            if ruta == "/cuenta":            # el núcleo no nombra los contadores de lo que no tiene: tienen que ser 0
                x, y = a.get(k, 0.0), b.get(k, 0.0)
            elif (k in a) != (k in b):
                out.append(f"{ruta}/{k}: solo en uno")
                continue
            else:
                x, y = a[k], b[k]
            out += diferencias(x, y, f"{ruta}/{k}")
        return out
    return [] if a == b or (a != a and b != b) else [f"{ruta}: {str(a)[:80]} != {str(b)[:80]}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mundos", default="carro,w4,pong")
    ap.add_argument("--tandas", default="1,2,3")
    a = ap.parse_args()
    C, ts = N.criterios(), {int(x) for x in a.tandas.split(",")}
    f = N.SALIDA / "verificacion_nucleo.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for m in a.mundos.split(","):
        for c in ["default"] + [c for c, k in C["condiciones"].items() if k["tanda"] in ts and m in k["mundos"]]:
            if out.get(m, {}).get(c, {}).get("iguales") == len(SEMILLAS):
                continue
            res = {"pasos": PASOS[m], "iguales": 0, "distintas": {}}
            cpu = {"0": 0.0, "1": 0.0}
            for s, pasos in zip(SEMILLAS, PASOS[m]):
                r = {}
                for motor in ("0", "1"):
                    os.environ["BIOELASTIC_NUCLEO"] = motor
                    t0 = time.process_time()
                    r[motor] = json.loads(json.dumps(N.vida(m, c, s, pasos), default=float))
                    cpu[motor] += time.process_time() - t0
                if m != "w4" and (r["1"].get("motor") != "nucleo" or "motor" in r["0"]):
                    raise SystemExit(f"{m} {c}: no corrió cada una en su motor")
                d = diferencias(r["0"], r["1"])
                res["iguales"] += not d
                if d:
                    res["distintas"][s] = d[:12]
            res["veces_menos_cpu"] = round(cpu["0"] / cpu["1"], 1)      # cerca de 1: esa condición no va al núcleo
            out.setdefault(m, {})[c] = res
            N.XF._guardar(f, out)
            print(m, c, "iguales", res["iguales"], "de", len(SEMILLAS), res["veces_menos_cpu"], dict(list(res["distintas"].items())[:1]), flush=True)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    main()
