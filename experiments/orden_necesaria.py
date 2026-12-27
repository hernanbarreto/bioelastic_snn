"""Las tandas 1 a 3 de la auditoría en el orden y con las reglas de necesaria_criterios.json (README 6.38). Retoma desde la caché.

    python experiments/orden_necesaria.py            # repite la piloto con el núcleo de hoy, mide y decide
    python experiments/orden_necesaria.py enmienda   # la vara de la enmienda 2 sobre lo medido, y las partes de lo que perdió poco
    python experiments/orden_necesaria.py enmienda3  # el mundo de su función, la confirmación de las pérdidas chicas y qué sale
    python experiments/orden_necesaria.py devolver    # qué hay que devolverle a la red reducida (enmienda 5)
    python experiments/orden_necesaria.py prediccion  # los dos atrasos con sus dos causas corregidas (enmienda 6)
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


def enmienda3() -> None:
    S, E = C["semillas"], C["enmienda_3"]
    part = json.loads((N.SALIDA / "partes.json").read_text())
    medir("prevista")                       # energia queda: su parte prospectiva puede no hacer falta
    J: dict = {}
    # la vida de desafíos, con una ampliación por condición y mundo
    for c in E["desafios"]["condiciones"]:
        for m in E["desafios"]["mundos"]:
            for rango in (S["desafios_piezas"][m], S["desafios_piezas_ampliada"][m]):
                N.pares(m, [c], rango)
                J.setdefault(c, {})[m] = y = N.comparar(m, c, rango, C)
                if not any(y[x]["juicio"] == "en duda" for x in C["medidas"]["capacidad"][m]):
                    break
    for m, rango in E["no_sensorial"]["mundos"].items():
        N.pares(m, ["no_sensorial"], rango)
        y = N.comparar(m, "no_sensorial", rango, C)
        if m == "pong" and any(y[x]["juicio"] == "en duda" for n in ("nivel_1", "gasto") for x in C["medidas"][n][m]):
            N.pares(m, ["no_sensorial"], S["ampliada"][m])
            y = N.comparar(m, "no_sensorial", S["ampliada"][m], C)
        J.setdefault("no_sensorial", {})[m] = y
    # cada pieza, con todos sus mundos; en CartPole, los 200 pares nuevos donde los hay
    out = {}
    for c, h in HECHO.items():
        if h["veredicto"] == "hace falta":
            continue
        M = {**h["mundos"], **({"carro": part[c]["carro"]} if c in part else {}), **J.get(c, {})}
        # la confirmación: una pérdida chica vista fuera de esos 200 se repite una vez, en esa sola medida
        conf = {}
        for m in M:
            chicas = [x for x, j in M[m].items() if x != "cpu" and j["ic"][1] < 0 and j["juicio"] != "pierde" and not (m == "carro" and c in part)]
            if chicas:
                N.pares(m, [c], S["confirmacion"][m])
                y = N.comparar(m, c, S["confirmacion"][m], C)
                for x in chicas:
                    conf[f"{m}:{x}"] = {"antes": M[m][x], "nuevo": y[x]}
                    M[m] = {**M[m], x: y[x]}
        v = N.veredicto(M, C)
        out[c] = {"veredicto": {"faltan vidas": "queda, en duda"}.get(v, v), "confirmacion": conf, "mundos": M}
        print("## final", c, out[c]["veredicto"], sorted(conf), flush=True)
    if out["emocion"]["veredicto"] != "sobra":           # sus partes no se midieron en la vida de desafíos, y las dos juntas ahí no sobran
        for c in ("temperatura", "ganancia"):
            if out[c]["veredicto"] == "sobra":
                out[c]["veredicto"] = "queda, en duda"
                print("## final", c, "queda: sin medir en la vida de desafíos, donde las dos juntas no sobran", flush=True)
    if out["energia"]["veredicto"] == out["informacion"]["veredicto"] == "sobra":
        # hace falta una de las dos: queda la que menos gasto agrega, o sea la que menos ahorra al salir
        ahorro = {c: sum(out[c]["mundos"][m]["gasto"]["diferencia"] / abs(out[c]["mundos"][m]["gasto"]["default"]) for m in ("w4", "carro"))
                  for c in ("energia", "informacion")}
        q = min(ahorro, key=ahorro.get)
        out[q]["veredicto"] = "queda: cubre a la otra"
        print("## final", q, "queda, cubre a la otra", ahorro, flush=True)
    N.XF._guardar(N.SALIDA / "veredictos_finales.json", out)
    print("== enmienda 3 completa", flush=True)


def fijar_cobro() -> None:
    """El multiplicador que iguala el gasto medio de la reducida al del default, en las semillas piloto. Mira solo el gasto."""
    if C["paga_igual"]["cobro"]:
        return
    out, sem = {}, range(15000, 15010)
    gasto = lambda m, c, k=None: float(N.np.mean([-N.medidas(m, N.vida(m, c, s, cobro=k))["gasto"] for s in sem]))  # noqa: E731
    for m in ("carro", "pong"):
        g = gasto(m, "default")
        k = g / gasto(m, "reducida")
        k2 = g / gasto(m, "paga_igual", k)
        out[m] = round(k2, 3)
        print("## cobro", m, "default", g, "primero", round(k, 3), "corregido", out[m], flush=True)
    C["paga_igual"]["cobro"] = {"carro": out["carro"], "desafios": out["pong"]}
    N.CRITERIOS.write_text(json.dumps(C, ensure_ascii=False, indent=1) + "\n")


def devolver() -> None:
    fijar_cobro()
    E, S, J = C["enmienda_5"], C["semillas"]["devolver"], {}
    D = [(m, x) for m, xs in E["deciden"].items() for x in xs]

    def leer(b: str) -> None:
        J[b] = {m: N.comparar(m, b, r, C) for m, r in S.items()}
        for m, xs in J[b].items():
            for x, j in xs.items():
                print(f"## devolver {b} {m}:{x} {j['default']:.5g} {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] margen {j['margen']:.3g} {j['juicio']}", flush=True)

    pierde = lambda b, m, x: J[b][m][x]["ic"][1] < 0  # noqa: E731
    for m, r in S.items():
        N.pares(m, ["reducida", "paga_igual"], r)
    leer("reducida")
    leer("paga_igual")
    contra = {}
    for m, x in D:
        A, B = N.leer(m, "paga_igual", S[m]), N.leer(m, "reducida", S[m])
        d = N.np.array([A[s][x] - B[s][x] for s in range(*S[m])])
        contra[f"{m}:{x}"] = {"dif": float(d.mean()), "ic": N.XV.ic(d, C["confianza"])}
        print("## devolver paga_igual menos reducida", m, x, contra[f"{m}:{x}"], flush=True)
    if not any(pierde("reducida", m, x) for m, x in D):
        v = "no se repite"
    elif all(pierde("reducida", m, x) and not pierde("paga_igual", m, x) and contra[f"{m}:{x}"]["ic"][0] > 0 for m, x in D):
        v = "positivo"
    else:
        v = "negativo" if any(pierde("paga_igual", m, x) for m, x in D) else "en duda"
    print("## devolver, paga_igual:", v, flush=True)
    queda = None
    if v in ("negativo", "en duda"):
        sirven = []
        for m, r in S.items():
            N.pares(m, ["con_sesgos", "con_rafaga", "con_las_dos"], r)
        for b in ("con_sesgos", "con_rafaga", "con_las_dos"):
            leer(b)
            if not any(pierde(b, m, x) for m, x in D) and J[b]["carro"]["rapidez"]["juicio"] == "no pierde":
                sirven.append((-len(N.cerebro(b, C)["sin"]), -sum(J[b][m]["gasto"]["diferencia"] for m in J[b]), b))
        queda = min(sirven)[2] if sirven else "ninguna"
    N.XF._guardar(N.SALIDA / "devolver.json", {"brazos": J, "paga_igual_menos_reducida": contra, "paga_igual": v, "queda": queda})
    print("== enmienda 5 completa:", v, queda, flush=True)


def prediccion() -> None:
    J = {}
    for m, r in C["semillas"]["prediccion"].items():
        N.pares(m, ["con_sesgos_paga"], r)
        J[m] = N.comparar(m, "con_sesgos_paga", r, C)
        for x, j in J[m].items():
            print(f"## prediccion {m}:{x} {j['default']:.5g} {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] margen {j['margen']:.3g} {j['juicio']}", flush=True)
    N.XF._guardar(N.SALIDA / "prediccion.json", J)
    print("== enmienda 6 completa", flush=True)


def tabla() -> None:
    for c, h in HECHO.items():
        print(f"\n{c} · tanda {h['tanda']} · {h['camino']} -> {h['veredicto']}")
        for m, y in h["mundos"].items():
            for x, j in y.items():
                if "diferencia" in j:
                    print(f"   {m}:{x} n={j['n']} default {j['default']:.5g} dif {j['diferencia']:+.4g} [{j['ic'][0]:+.4g}, {j['ic'][1]:+.4g}] "
                          f"margen {j['margen']:.3g} {j['juicio']}{' MEJORA' if j['mejora'] else ''}")


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1:] == ["tabla"]:
        tabla()
    elif sys.argv[1:] == ["enmienda"]:
        revisar()
        partes()
    elif sys.argv[1:] == ["prediccion"]:
        prediccion()
    elif sys.argv[1:] == ["devolver"]:
        devolver()
    elif sys.argv[1:] == ["enmienda3"]:
        enmienda3()
    else:
        main()
