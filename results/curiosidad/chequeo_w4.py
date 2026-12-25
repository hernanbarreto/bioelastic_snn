"""Chequeo de W4 del w elegido (calibracion_C.chequeo_w4): el siguiente de la calibración si la vida media
baja del 90 % de la de vm o la anticipación cae más de 0.03, hasta 3 valores. Semillas piloto 100 a 119."""
import json, pathlib, sys
R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R), str(R / "experiments")]
import exp_curiosidad as C
N = C._necesidad()
cr = R / "results/mundo/criterios_necesidad_cur.json"
el = json.loads((C.SALIDA / "montana/calibracion/eleccion.json").read_text())
orden = [r["w"] for r in sorted(el["resultados"], key=lambda r: (-r["final"], r["spikes"]))][:3]
dirw = pathlib.Path(N.SALIDA)
out, fijo = [], None
for w in orden:
    d = json.loads(cr.read_text()); d["diseno"]["curiosidad"] = w
    cr.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    g = dirw / f"piloto_w{w:g}"
    if g.exists():
        for f in g.glob("*.json"):
            f.rename(dirw / f.name)
    C.w4(["vm", "cu"], list(range(100, 120)))
    v = C.veredicto_w4("cu", semillas=range(100, 120))
    m = v["medias"]
    pasa = m["cu"]["vida"] >= 0.9 * m["vm"]["vida"] and m["cu"]["anticipacion"] >= m["vm"]["anticipacion"] - 0.03
    out.append({"w": w, "medias": m, "gasto": v["flujos_por_paso"]["gasto"], "pasa": bool(pasa)})
    print(json.dumps(out[-1]), flush=True)
    g.mkdir(exist_ok=True)
    for f in dirw.glob(f"{N.PREFIJO}_cu_s1[01][0-9].json"):
        f.rename(g / f.name)
    if pasa:
        fijo = w
        break
(C.SALIDA / "montana/calibracion/chequeo_w4.json").write_text(json.dumps({"orden": orden, "resultados": out, "fijado": fijo}, indent=1))
print("fijado", fijo)
