"""Décima prueba de la etapa 5, enmienda 2: aplica la regla «daña / no daña / no concluyente» de
results/mundo/criterios_necesidad_se.json a Pong y Breakout del examen con las 20 semillas
registradas. Decide con las 20; informa aparte las 5 ya vistas y las 15 nuevas.

    python3 experiments/decision_se_enmienda2.py
"""
import json
import pathlib
import sys

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "experiments"))
from examen import comparar_pareado  # noqa: E402

EX = RAIZ / "results" / "examen"
MEDIDAS = {"pong_sesion": "pong", "pong_vida": "pong", "pong_mundo": "pong", "breakout": "breakout"}


def cargar(nombre: str, medida: str, semillas) -> dict:
    out = {}
    for s in semillas:
        f = EX / nombre / MEDIDAS[medida] / f"s{s}.json"
        out[s] = json.loads(f.read_text())[medida]
    return out


def main():
    en = json.loads((RAIZ / "results/mundo/criterios_necesidad_se.json").read_text())["enmienda_2"]
    grupos = {"las_20": range(7000, 7020), "las_5_vistas": range(7000, 7005), "las_15_nuevas": range(7005, 7020)}
    res = {g: {m: comparar_pareado(cargar("sueno_episodios", m, ss), cargar("default_sin_sueno", m, ss)) for m in MEDIDAS}
           for g, ss in grupos.items()}
    d = res["las_20"]
    for m in MEDIDAS:
        d[m]["margen"] = en["margen"][m]
        d[m]["excluye_dano_mayor_al_margen"] = bool(d[m]["ic95"][0] > -en["margen"][m])
    if any(d[m]["veredicto"] == "empeora" for m in MEDIDAS):
        v = "daña"
    elif all(d[m]["excluye_dano_mayor_al_margen"] for m in MEDIDAS):
        v = "no daña"
    else:
        v = "no concluyente"
    res["veredicto"] = v
    (EX / "sueno_episodios" / "enmienda2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for g in grupos:
        for m, x in res[g].items():
            print(g, m, f"{x['candidato']:.3f} vs {x['default']:.3f} dif {x['diferencia']:+.3f}",
                  [round(i, 3) for i in x["ic95"]], x["mcnemar_solo_candidato"], x["mcnemar_solo_default"],
                  x["veredicto"], x.get("margen", ""), x.get("excluye_dano_mayor_al_margen", ""))
    print("veredicto:", v)


if __name__ == "__main__":
    main()
