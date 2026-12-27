"""Re-simula una vida de la prueba de maestría hasta la racha ideal y guarda la racha entera para el
video (README 6.19). Verifica que la racha llegue al mismo paso que en la medición.

    python experiments/pong_racha.py 8 500
"""
from __future__ import annotations

import json
import pathlib
import sys
from dataclasses import replace

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.mundo.pong import AgentePong, ConfigPong, MundoPong  # noqa: E402


def main(variante: str, semilla: int, cuadros_tramo: int = 600, rapido: int = 3, cuadros_rapido: int = 300):
    crit = json.loads((RAIZ / "experiments" / "pong_maestria_criterios.json").read_text())
    medido = json.loads((RAIZ / "results" / "pong" / "maestria" / variante / f"s{semilla}.json").read_text())
    var = crit["variantes"][variante]
    cfg = replace(ConfigPong(), sitios=var["sitios"], sitios_paleta=var["sitios_paleta"])
    ag = AgentePong(cfg, semilla, "default")
    m = MundoPong(cfg, semilla)
    o = m.observar()
    racha = 0
    cuadros: list = []          # los pasos desde el último error
    for t in range(crit["tope_fijo"]):
        a = ag.paso(o)
        ag.emo.temperatura()
        o = m.paso(a, ag.spikes, ag.sinapsis)
        if o.golpe:
            racha += 1
        if o.error:
            racha = 0
            cuadros = []
        cuadros.append([t + 1, int(o.bola), round(o.bx, 2), round(o.by, 2), round(o.py, 2), int(o.golpe),
                        int(o.error), round(o.E, 3), m.nivel, round(m.pal, 2), racha])
        if racha >= crit["racha_ideal"]:
            break
    t_ideal = t + 1
    assert t_ideal == medido["t_racha_ideal"], (t_ideal, medido["t_racha_ideal"])
    n = len(cuadros)
    i500 = next(i for i, c in enumerate(cuadros) if c[10] >= 500)
    ini = cuadros[:cuadros_tramo]
    mit = cuadros[max(0, i500 - cuadros_tramo // 2):i500 + cuadros_tramo // 2]
    fin = cuadros[-cuadros_tramo:]
    r1 = cuadros[cuadros_tramo:cuadros_tramo + rapido * cuadros_rapido:rapido]
    j = i500 + cuadros_tramo // 2
    r2 = cuadros[j:j + rapido * cuadros_rapido:rapido]
    tramos = [(ini, "Comienzo de la racha"), (r1, f"Acelerado x{rapido}"), (mit, "Mitad de la racha, unos 500 golpes"),
              (r2, f"Acelerado x{rapido}"), (fin, "Final de la racha, hasta el golpe 1 000")]
    reg = {"version": "default", "variante": variante, "semilla": semilla, "tipo_semilla": "medición", "cfg": cfg.__dict__,
           "t_racha_ideal": t_ideal, "pasos_de_la_racha": n, "tramos": tramos}
    f = RAIZ / "results" / "pong" / "videos" / "registros" / f"racha_{variante}_s{semilla}.json"
    f.write_text(json.dumps(reg))
    print("racha verificada en el paso", t_ideal, "pasos de la racha", n, "->", f)


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior()         # medición cerrada: su «default» es el de entonces, sin sueño (README 6.26)
    main(sys.argv[1], int(sys.argv[2]))
