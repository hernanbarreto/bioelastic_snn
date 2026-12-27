"""El núcleo contra la referencia, bit a bit, en vidas del largo real, antes de usarlo en la exploración corregida (README 6.35).

    PIEZA=sil FORMA=sus python experiments/verificar_nucleo.py [MUNDO ...]

Por mundo y condición, tres vidas o más de la referencia: las de la caché y, si faltan, las primeras de la medición, que quedan en la caché.
Compara todo lo que se guarda salvo tiempos y código, y las ocultas saturadas y la sonda, que solo describen y el núcleo no cuenta.
"""
import json
import os
import sys

import con_nucleo

con_nucleo.preparar_entorno()

import medir_silencio as M  # noqa: E402

P, C = M.P, M.C
FUERA = {"segundos", "cpu_s", "codigo", "motor", "saturadas", "sonda"}
SOLO_NUCLEO = {"spk_giro", "syn_guardar"}      # contadores que la referencia no lleva: el núcleo cuenta el giro y el guardado, sin cobrarlos
N = 3
ida = lambda r: json.loads(json.dumps(r, default=float))  # noqa: E731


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
    f_out = P.SALIDA / "verificacion_nucleo.json"
    out = json.loads(f_out.read_text()) if f_out.exists() else {}
    for mundo in sys.argv[1:] or ["montana", "carro", "atrapar", "acrobot", "pong8", "breakout"]:
        for cond in ("default", M.FORMA):
            sem = list(range(*M.SEM[mundo]["primera"]))
            d = P.SALIDA / mundo / "medicion" / cond
            py = [s for s in sem if (d / f"s{s}.json").exists() and "motor" not in json.loads((d / f"s{s}.json").read_text())]
            faltan = [s for s in sem if not (d / f"s{s}.json").exists()][:max(0, N - len(py))]
            os.environ["BIOELASTIC_NUCLEO"] = "0"
            P.correr(mundo, [cond], faltan, "medicion")
            os.environ["BIOELASTIC_NUCLEO"] = "1"
            ss = sorted(py + faltan)
            res = {"iguales": [], "distintas": {}, "cpu_python": 0.0, "cpu_nucleo": 0.0}
            P.preparar(cond)
            cm = C.criterios()["mundos"][mundo]
            for s in ss:
                a = json.loads((d / f"s{s}.json").read_text())
                if mundo == "pong8":
                    b = C.vida_pong(mundo, cond, s, cm["pasos_vida"], cm["pasos_fija"], cm["pasos_sesion"], cm["sonda_pasos"])
                else:
                    b = C.vida_juego(mundo, cond, s, cm["pasos_vida"])
                if b.get("motor") != "nucleo":
                    raise SystemExit(f"{mundo} {cond}: no corrió en el núcleo")
                dif = diferencias(a, ida(b))
                if dif:
                    res["distintas"][s] = dif[:12]
                else:
                    res["iguales"].append(s)
                res["cpu_python"] += a["cpu_s"]
                res["cpu_nucleo"] += b["cpu_s"]
            out.setdefault(mundo, {})[cond] = res
            C._guardar(f_out, out)
            print(mundo, cond, "iguales", len(res["iguales"]), "de", len(ss), "veces menos CPU",
                  round(res["cpu_python"] / max(res["cpu_nucleo"], 1e-9)), dict(list(res["distintas"].items())[:1]), flush=True)


if __name__ == "__main__":
    main()
