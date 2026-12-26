"""Lectura del diagnóstico previo de la curiosidad por progreso: el progreso verdadero es la señal de la red que
aprende menos la de la misma red final, congelada, en la misma vida (diag_progreso.py). IC del 95 % entre vidas."""
import json
import pathlib
import sys

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]
from exp_bateria import ic_media  # noqa: E402


def f(v, d=4):
    i = ic_media(v)
    return f"{i['media']:+.{d}f} [{i['ic95'][0]:+.{d}f}, {i['ic95'][1]:+.{d}f}]"


def main():
    for m in sys.argv[1:] or ("montana", "montana_explora", "carro", "pong"):
        R = [json.loads(x.read_text()) for x in sorted((RAIZ / "results/progreso/diagnostico" / m).glob("s*.json"))]
        if len(R) < 2:
            continue
        print(f"\n## {m}, {len(R)} vidas")
        for n in ("simbolo", "congelada", "entrada_0.3"):
            print("  error", n, {k: round(sum(r["error"][n][k] for r in R) / len(R), 4) for k in R[0]["error"][n]})
        for k in ("0-4k", "4k-20k", "20k-fin", "ultimo"):
            print(" ", k, "|delta|", f([r["delta"][k] for r in R]))
            for t in ("10-100", "30-300", "100-1000"):
                for nac in ("visto", "antes"):
                    a, b = f"simbolo|{t}|{nac}", f"congelada|{t}|{nac}"
                    o = f"    {t:9s}{nac:6s} media real {f([r['senales'][a][k]['media'] - r['senales'][b][k]['media'] for r in R])}"
                    if m.startswith("montana"):
                        dif = [[r["senales"][z][k]["alta"] - r["senales"][z][k]["baja"] for r in R] for z in (a, b)]
                        o += f" | alta-baja viva {f(dif[0])} congelada {f(dif[1])} real {f([x - y for x, y in zip(*dif)])}"
                    print(o)


if __name__ == "__main__":
    main()
