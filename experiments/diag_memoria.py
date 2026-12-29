"""Diseño del escalón de memoria sobre la 0.6.0: cuándo se da por sabido lo aprendido. Vidas de diseño; no decide.

    python experiments/diag_memoria.py verificar [mundo] | <mundo> brazo,brazo desde hasta | leer <mundo> brazo,brazo
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["BIOELASTIC_SOLAS"] = "1"
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_conjunta as J  # noqa: E402
import numpy as np  # noqa: E402

SAL = J.N.RAIZ / "results" / "memoria07"
HR = dict(J.X.CONDICIONES["hr_todo"])                     # la candidata a la 0.7.0
PIEZAS = {"A": "perdona", "B": "propio", "C": "cae", "E": "examina", "G": "cobra", "Z": "azarosa", "L": "llena", "D": "descansa"}


def brazo(b: str) -> dict:
    if b == "hr":                           # la vigente escrita entera: tiene que dar lo mismo que sin argumentos
        return dict(HR)
    if b.startswith("P"):                   # P: el sorteo parejo, sin deuda
        return {**(HR if b == "P" else brazo(b[1:])), "parejo": True}
    if b.startswith("Q"):                   # Q: el azar repartido solo cuando no aprende
        return {**(HR if b == "Q" else brazo(b[1:])), "reparte_sabe": True}
    if b.startswith("R"):                   # R: el azar repartido; R y más letras: con esas piezas
        return {**(HR if b == "R" else brazo(b[1:])), "reparte": True}
    if b.startswith("V"):                   # V: prueba menos en el peligro conocido; V y una letra más: con esa pieza
        return {**(HR if b == "V" else brazo(b[1:])), "cuida": True}
    return dict(HR) if b == "base" else {**HR, "suficiencia": {"evidencia": True, **{PIEZAS[p]: True for p in b}}}


def vida_suelta(m: str, b: str, s: int) -> dict:
    import bancos060 as BC
    from bioelastic.mundo import nucleo
    if m == "esquivar":
        k = J.X.con_cuerpo(brazo(b), "atrapar")
    else:                                   # dos ejes: los actos que se oponen los dice el cuerpo de buscar, no el de los otros juegos
        from bioelastic.mundo.buscar import Interfaz
        k = brazo(b) and {**brazo(b), "marco_ejes": tuple(Interfaz.OPUESTOS), "marco": 3.0}          # el peso se reparte entre los ejes (enmienda 2)
    if m == "esquivar":
        r = nucleo.vidas_desafios([nucleo.pedido_desafios([BC.ESQUIVAR], 1, {"esquivar": BC.ESQUIVAR}, s, k)])[0]["fases"][0]
        ok = [int(x) for x in r["intentos"]]
        q = {**BC.final(ok, [9 * (i + 1) for i in range(len(ok))], 50_000), "pasos": float(r["t_racha"].get("40", 50_000))}
    else:
        E = nucleo.vida("buscar", s, 50_000, cerebro=k)["episodios"]
        ok = [int(e[2] > 0) for e in E]
        i = next((i for i in range(99, len(ok)) if sum(ok[i - 99:i + 1]) >= 80), None)
        q = {**BC.final(ok, [e[1] for e in E], 50_000), "pasos": float(50_000 if i is None else E[i][1])}
    return {x: float(v) for x, v in q.items()}


def vida(m: str, b: str, s: int) -> dict:
    if m in ("buscar", "esquivar"):
        return vida_suelta(m, b, s)
    if m not in ("familia_espejo", "familia_muda", "familia", "secuencia"):
        return J.vida(m, b, s)
    J.X.CONDICIONES["_m"] = J.X.con_cuerpo(brazo(b), m)
    K = J.guiones(m)
    r = J.X.vivir_motor(m, "_m", s, K)
    h = [e[1] for e in r["ramas"]]
    out = {"domina": sum(float(J.X.hasta_dominar(f, K)) for f in r["fases"][:5]), "llega": float(all(f["domina"] for f in r["fases"][:5]))}
    for g, v in r["sabe_final"].items():
        out[f"final {g}"] = v["acierto"]
        solas = [q["acierto"][g] for q in r["fases"][-1].get("solas", {"ramas": []})["ramas"] if g in q["acierto"]]
        out[f"en alguna rama {g}"] = float(max(solas or [0]) >= 0.8)
    if m.startswith("familia"):
        out["completa al cambiar"] = float(any(q["completa"] and max(q["acierto"].values()) >= 0.8 for q in r["fases"][0]["solas"]["ramas"]))
    else:
        out["visitas"] = float(np.mean([f["acierto"] for f in r["fases"][5:]]))
    out["volver"] = float(np.mean([np.mean(f["primeros"]) for i, f in enumerate(r["fases"]) if any(q["nombre"] == f["nombre"] for q in r["fases"][:i])] or [np.nan]))
    return {**out, "gasto": sum(f["energia_aprender"] for f in r["fases"]) / r["pasos"], "ramas": float(r["ramas_guardadas"]["total"]), "completas": float(r["ramas_guardadas"]["completas"]),
            "borradas": float(h.count("borra")), "busquedas": float(h.count("recuerda")), "cayo": float(h.count("cayó"))}


def verificar(m: str) -> None:
    from verificar_nucleo_necesaria import diferencias
    for b in ("base", "EL", "QELD"):
        r = []
        for motor in "01":
            os.environ["BIOELASTIC_NUCLEO"] = motor
            if m == "w4":
                v = J.N.vida_w4(J.X.con_cuerpo(brazo(b), "w4"), 90100, 12_000)
            else:
                D = json.loads(json.dumps(J.guiones(m)))
                for x in D["desafios"].values():
                    if "tope" in x:
                        x.update(tope=9000, quedarse=3000)
                D["guiones"][m]["examen"] = 500
                J.X.CONDICIONES["_v"] = J.X.con_cuerpo(brazo(b), m)
                v = J.X.vivir_motor(m, "_v", 90101, D)
            v = json.loads(json.dumps(v, default=float))
            v.pop("traza", None)
            for f in v.get("fases", []):
                f.pop("solas", None)
            r.append(v)
        d = [x for x in diferencias(*r) if "pasos_por_segundo" not in x and "solas" not in x and "traza" not in x]
        print(m, b, "igual" if not d else d[:5], [e[1] for e in r[0].get("ramas", [])][:12] if isinstance(r[0], dict) else "", flush=True)


def leer(m: str, B: list[str]) -> None:
    V = {b: {int(f.stem[1:]): json.loads(f.read_text()) for f in (SAL / m / b).glob("s*.json")} for b in B}
    S = sorted(set.intersection(*(set(v) for v in V.values())))
    print(f"\n== {m}, {len(S)} vidas por brazo")
    for q in V[B[0]][S[0]]:
        print(f"   {q:28s}", "  ".join(f"{b} {np.nanmean([V[b][s][q] for s in S]):.4g}" for b in B))
    for b in B[1:]:
        o = {q: np.array([V[b][s][q] - V[B[0]][s][q] for s in S]) for q in V[b][S[0]]}
        c = {q: (np.nanmean(v), 2.28 * np.nanstd(v, ddof=1) / len(S) ** 0.5) for q, v in o.items() if not np.isnan(v).all()}
        print(f"   {b} - {B[0]}, lo demostrado: " + " · ".join(f"{q} {x:+.3g} ± {y:.2g}" for q, (x, y) in c.items() if abs(x) > y))


if __name__ == "__main__":
    if sys.argv[1] == "verificar":
        for m_ in sys.argv[2:] or ("familia_espejo", "secuencia", "w4"):
            verificar(m_)
    elif sys.argv[1] == "leer":
        leer(sys.argv[2], sys.argv[3].split(","))
    else:
        J.brazo = brazo
        for s_ in range(int(sys.argv[3]), int(sys.argv[4])):
            for b_ in sys.argv[2].split(","):
                f_ = SAL / sys.argv[1] / b_ / f"s{s_}.json"
                if not f_.exists():
                    J.N.XF._guardar(f_, vida(sys.argv[1], b_, s_))
        leer(sys.argv[1], sys.argv[2].split(","))
