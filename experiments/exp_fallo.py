"""La compuerta que se abre por el fallo en el propio desafío (README 6.38). Criterios: experiments/fallo_criterios.json.

    python experiments/exp_fallo.py verificar | etapa1 | etapa2 | recuerdos | informe

Vidas en results/necesaria/fallo/<mundo>/<brazo>/; retoma. Las medidas y los márgenes son los de exp_necesaria.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

if __name__ == "__main__":
    con_nucleo.preparar_entorno()

import exp_necesaria as N  # noqa: E402
import numpy as np  # noqa: E402

K = json.loads((N.RAIZ / "experiments" / "fallo_criterios.json").read_text())
SAL = N.SALIDA / "fallo"
E1, E2 = K["etapa_1"], K["etapa_2"]
MUNDOS = {**E1["mundos"], **E2["mundos"]}
# en el orden de la regla 13
ORDEN = {"desafios": ["cinco_fases", "rapidez_carro", "rapidez_bajo", "rapidez_alto", "acierto", "final", "gasto"], "calle": ["rapidez_cruce", "primeros", "volver", "gasto"],
         "carro": ["rapidez", "final", "gasto"], "pong": ["rapidez", "nivel", "tasa_final", "sesion", "gasto"], "w4": ["vida", "anticipacion", "anticipacion_inicial", "reglas_nuevas", "gasto"],
         "atrapar": ["rapidez", "final", "gasto"], "acrobot": ["rapidez", "final", "gasto"], "montana": ["rapidez", "final", "gasto"]}


def cerebro(b: str) -> dict:
    k = dict(K["brazos"][b])
    if "condicion" in k:            # una de exp_desafios, con todos sus valores (la 0.4.0 con recuerdos)
        import exp_desafios as XD
        return dict(XD.CONDICIONES[k["condicion"]])
    base = k.pop("base", None)
    return {**(cerebro(base) if base else {}), **k}


def vida(mundo: str, b: str, s: int, pasos: int | None = None) -> dict:
    k, nombre = cerebro(b), f"fallo_{b}"
    if mundo in N.DESAFIOS:
        return N.vida_desafios(N.DESAFIOS[mundo], k, nombre, s)
    if mundo == "w4":
        return N.vida_w4(k, s, pasos)
    if mundo == "pong":
        N.XV.PIEZAS[nombre] = k
        return N.CN.de_la_bateria(mundo, N.XV.version, nombre, s, pasos) or N.XV.vida_pong(nombre, s, pasos)
    XB = N.XF.XB
    if mundo == "acrobot":
        from bioelastic.mundo import acrobot as M
        XB.JUEGOS[mundo] = {"mod": M, "cfg": M.ConfigAcrobot, "mundo": M.MundoAcrobot, "controles": {}}
        pasos = pasos or N.PASOS_ACROBOT
    if mundo == "atrapar":
        from bioelastic.mundo import atrapar as M
        XB.JUEGOS[mundo] = {"mod": M, "cfg": M.ConfigAtrapar, "mundo": M.MundoAtrapar, "controles": {}}
        pasos = pasos or 50_000
    N.XF.CELDAS[nombre] = k
    return N.CN.de_la_bateria(mundo, N.XF.version, nombre, s, pasos) or N.XF.vida_juego(mundo, nombre, s, pasos, observar=False)


def medidas(mundo: str, r: dict) -> dict:
    if mundo == "atrapar":          # el umbral de README 6.35
        from bioelastic.mundo.juegos import media_movil_episodios, paso_hasta
        E = N.XF.XB.episodios_de(r)
        t = paso_hasta(E, 0.8, 100, 2, True)
        return {"final": float((media_movil_episodios(E, 100, 2)[-1] + 1) / 2), "rapidez": -float(r["pasos"] if t is None else t),
                "gasto": -(N.P_SPK * r["spikes_por_paso"] + N.P_SYN * r["sinapsis_por_paso"])}
    m = N.medidas(mundo, r)
    if mundo == "desafios":
        import exp_desafios as XD
        m["cinco_fases"] = -float(sum(XD.hasta_dominar(f, XD.criterios()) for f in r["fases"][:5]))
    return m


def correr(mundos, brazos) -> None:
    for m in mundos:
        for s in range(*MUNDOS[m]):
            for b in brazos:
                f = SAL / m / b / f"s{s}.json"
                if not f.exists():
                    N.XF._guardar(f, vida(m, b, s))
                    print(m, b, s, flush=True)


def leer(m: str, b: str) -> dict:
    return {int(f.stem[1:]): medidas(m, json.loads(f.read_text())) for f in (SAL / m / b).glob("s*.json")}


def informe() -> dict:
    C, out = N.criterios(), {}
    for m, r in MUNDOS.items():
        V = {b: v for b in K["brazos"] if len(v := leer(m, b)) >= r[1] - r[0]}
        if len(V) < 2:
            continue
        ss = sorted(set.intersection(*map(set, V.values())))
        out[m] = {"n": len(ss), "medias": {b: {x: float(np.nanmean([V[b][s][x] for s in ss])) for x in ORDEN[m]} for b in V}, "contra": {}}
        print(f"\n== {m}, {len(ss)} vidas por brazo")
        for x in ORDEN[m]:
            print("  ", x, {b: float(f"{v[x]:.5g}") for b, v in out[m]["medias"].items()})
        for a in V:
            for b in ("v04", "v030", "v04_red", "v04_red_suf"):
                if a == b or b not in V or (b.startswith("v04_red") and a != "v04_red_fallo") or a == "v030":
                    continue
                J = {}
                for x in ORDEN[m]:
                    y = [V[b][s][x] for s in ss]
                    J[x] = N.juzgar([V[a][s][x] for s in ss], y, N.margen(C, f"{m}:{x}", float(np.nanmean(y))), K["confianza"])
                out[m]["contra"][f"{a} contra {b}"] = J
                print(f"   {a} contra {b}: " + " · ".join(f"{x} {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}]"
                                                          f"{' MEJOR' if j['ic'][0] > 0 else ' PEOR' if j['ic'][1] < 0 else ''}" for x, j in J.items()))
    N.XF._guardar(SAL / "informe.json", out)
    return out


REC = ("v04_rec", "v04_rec_red", "v04_rec_red_fallo", "v04_rec_fallo")


def verificar(brazos=("v04_red", "v04_red_suf", "v04_red_fallo", "v04_fallo")) -> None:
    """El núcleo contra Python, bit a bit, con las combinaciones nuevas: juegos y W4 de 10 000 pasos, y la calle con topes cortos."""
    import exp_desafios as XD
    from verificar_nucleo_necesaria import diferencias
    D, out = XD.criterios(), {}
    for x in D["desafios"].values():
        x.update(tope=8000, quedarse=1000)
    D["guiones"]["calle"]["examen"] = 1000
    for b in brazos:
        for m in ("carro", "w4", "calle"):
            r = []
            for motor in "01":
                os.environ["BIOELASTIC_NUCLEO"] = motor
                if m == "calle":
                    XD.CONDICIONES[f"fallo_{b}"] = cerebro(b)
                    v = XD.vivir_motor("calle", f"fallo_{b}", 90100, D)
                else:
                    v = vida(m, b, 90100, 10_000)
                r.append(json.loads(json.dumps(v, default=float)))
            out[f"{m}:{b}"] = d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x]
            print(m, b, "igual" if not d else d[:4], flush=True)
    N.XF._guardar(SAL / "verificacion.json", out)


if __name__ == "__main__":
    q = sys.argv[1]
    if q == "verificar":
        verificar(REC[1:] if sys.argv[2:] == ["recuerdos"] else ("v04_red", "v04_red_suf", "v04_red_fallo", "v04_fallo"))
    elif q == "recuerdos":
        correr(E1["mundos"], REC)
    elif q == "etapa1":
        correr(E1["mundos"], E1["brazos"])
    elif q == "etapa2":
        correr(E1["mundos"], ["v04_fallo"])
        correr(E2["mundos"], E2["brazos"])
    informe() if q != "verificar" else None
