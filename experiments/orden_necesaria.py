"""Las tandas 1 a 3 de la auditoría en el orden y con las reglas de necesaria_criterios.json (README 6.38). Retoma desde la caché.

    python experiments/orden_necesaria.py            # repite la piloto con el núcleo de hoy, mide y decide
    python experiments/orden_necesaria.py enmienda   # la vara de la enmienda 2 sobre lo medido, y las partes de lo que perdió poco
    python experiments/orden_necesaria.py tabla

Miradas: la corta (20 pares) solo para lo que la piloto mostró con un daño grande; después la entera y, si faltan vidas, la ampliada.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import con_nucleo  # noqa: E402

con_nucleo.preparar_entorno()

import exp_necesaria as N  # noqa: E402

C = N.criterios()
F = N.SALIDA / "veredictos.json"
HECHO = json.loads(F.read_text()) if F.exists() else {}


def repetir_piloto() -> None:
    """La piloto corrió con el núcleo antes de terminar la verificación por condición: se repite entera y tiene que dar lo mismo."""
    f = N.SALIDA / "piloto_repetida.json"
    if f.exists():
        return
    n, malas = 0, []
    for c in ["default"] + [c for c, k in C["condiciones"].items() if k["tanda"] <= 3]:
        for m in C["semillas"]["piloto"]:
            for s in range(*C["semillas"]["piloto"][m]):
                g = N.SALIDA / m / c / f"s{s}.json"
                if g.exists():
                    a, b = N.medidas(m, json.loads(g.read_text())), N.medidas(m, json.loads(json.dumps(N.vida(m, c, s), default=float)))
                    n += 1
                    if repr(a) != repr(b):
                        malas.append([m, c, s])
    N.XF._guardar(f, {"vidas": n, "distintas": malas})
    print("piloto repetida:", n, "distintas", malas, flush=True)
    if malas:
        raise SystemExit("la piloto no se repite: no se mide")


def dano_en_piloto(c: str) -> bool:
    I = N.informe("piloto", C).get(c, {"mundos": {}})
    return any(j["juicio"] == "pierde" for y in I["mundos"].values() for x, j in y.items() if x != "cpu")


def medir(c: str) -> str:
    if c in HECHO:
        return HECHO[c]["veredicto"]
    camino = {}
    for mirada in (["corta"] if dano_en_piloto(c) else []) + ["entera", "ampliada"]:
        N.correr([c], {m: N.rango(C, mirada, m) for m in C["condiciones"][c]["mundos"]}, C=C)
        r = N.informe(mirada, C)[c]
        camino[mirada] = v = r["veredicto"]
        print("##", c, mirada, v, flush=True)
        if v == "sin decidir":
            raise SystemExit(f"{c}: mirada {mirada} incompleta")
        if v == "hace falta" or (v == "sobra" and mirada != "corta"):
            break
    HECHO[c] = {"tanda": C["condiciones"][c]["tanda"], "mirada": mirada, "camino": camino, "veredicto": v, "mundos": r["mundos"]}
    N.XF._guardar(F, HECHO)
    return v


def elegir_traza() -> str:
    """El ajuste con mayor suma de vida y retorno relativos al default en la piloto."""
    I = N.informe("piloto", C)
    suma = lambda c: sum(1 + I[c]["mundos"][m][x]["diferencia"] / abs(I[c]["mundos"][m][x]["default"])  # noqa: E731
                         for m, x in (("w4", "vida"), ("carro", "final")))
    return max(("traza", "traza_x6"), key=suma)


def main() -> None:
    repetir_piloto()
    # tanda 1
    medir("reactivacion")
    medir("reactivacion_rafaga")
    if medir("emocion") != "sobra":
        medir("temperatura")
        medir("ganancia")
    medir("progreso")
    if "hace falta" not in (medir(elegir_traza()), medir("critico")):
        medir("traza_critico")
    # tanda 2
    if medir("periodo_modo") != "sobra":
        medir("periodo")
        medir("modo")
    e, i = medir("energia"), medir("informacion")
    if e == "hace falta":
        medir("prevista")
    if "hace falta" not in (e, i):
        medir("energia_informacion")
    medir("siempre")
    # tanda 3
    for c in ("sesgos", "no_sensorial", "norma_paso"):
        medir(c)
    print("== tandas 1 a 3 completas", flush=True)


def revisar() -> None:
    """Vuelve a leer lo medido con el veredicto de la enmienda 2."""
    for c, h in HECHO.items():
        v = N.veredicto(h["mundos"], C, h["mirada"])
        if v != h["veredicto"]:
            print("##", c, h["veredicto"], "->", v, flush=True)
            h.update(antes=h["veredicto"], veredicto=v)
    N.XF._guardar(F, HECHO)


def partes() -> None:
    P = C["enmienda_2"]["partes"]
    r = C["semillas"]["partes"]
    N.correr(P["condiciones"], r, C=C)
    J = {}
    for c in P["condiciones"]:
        J[c] = {}
        for m in r:
            A, B = N.leer(m, c, r[m]), N.leer(m, "default", r[m])
            ss = range(*r[m])
            J[c][m] = {x: N.juzgar([A[s][x] for s in ss], [B[s][x] for s in ss],
                                   N.margen(C, f"{m}:{x}", float(N.np.nanmean([B[s][x] for s in ss]))), C["confianza"]) for x in A[r[m][0]]}
        print("## partes", c, {x: (round(j["diferencia"], 5), [round(i, 5) for i in j["ic"]], j["juicio"]) for x, j in J[c]["carro"].items()},
              flush=True)
    N.XF._guardar(N.SALIDA / "partes.json", J)
    for c in ("temperatura", "ganancia"):       # W4 y Pong con las miradas de siempre; CartPole, de los 200 pares nuevos
        if c in HECHO:
            continue
        camino = {}
        for mirada in ("entera", "ampliada"):
            rs = {m: N.rango(C, mirada, m) for m in ("w4", "pong")}
            N.correr([c], rs, C=C)
            m2 = {m: y for m, y in N.informe(mirada, C)[c]["mundos"].items() if m in rs}
            mundos = {**m2, "carro": J[c]["carro"]}
            camino[mirada] = v = N.veredicto(mundos, C)
            print("##", c, mirada, v, flush=True)
            if v != "faltan vidas":
                break
        HECHO[c] = {"tanda": 1, "mirada": mirada, "camino": camino, "veredicto": v, "mundos": mundos}
        N.XF._guardar(F, HECHO)
    print("== enmienda 2 completa", flush=True)


def tabla() -> None:
    for c, h in HECHO.items():
        print(f"\n{c} · tanda {h['tanda']} · {h['camino']} -> {h['veredicto']}")
        for m, y in h["mundos"].items():
            for x, j in y.items():
                if "diferencia" in j:
                    print(f"   {m}:{x} n={j['n']} default {j['default']:.5g} dif {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] "
                          f"margen {j['margen']:.3g} {j['juicio']}{' MEJORA' if j['mejora'] else ''}")


if __name__ == "__main__":
    if sys.argv[1:] == ["tabla"]:
        tabla()
    elif sys.argv[1:] == ["enmienda"]:
        revisar()
        partes()
    else:
        main()
