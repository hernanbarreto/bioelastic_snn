"""Una vida de desafíos con una sola red (bioelastic/mundo/desafios.py): qué recuerda, qué le cuesta y si descansa.

    python experiments/exp_desafios.py correr GUION COND[,COND] A-B     # semillas A..B-1, una vida por archivo, retoma
    python experiments/exp_desafios.py validez                          # controles programados: quien domina, ¿puede vivir?
    python experiments/exp_desafios.py fijar alto|pieza|proteccion|tau|reconoce  # aplica la regla preinscripta y la escribe
    python experiments/exp_desafios.py refutar                          # recordar antes de aprender, con redes ya entrenadas
    python experiments/exp_desafios.py piloto                           # la elección preinscripta, de las semillas piloto
    python experiments/exp_desafios.py informe                          # la lectura de la medición, con la regla 9

Los guiones, las rachas, los topes y las semillas salen de experiments/desafios_criterios.json.
Resultados: results/desafios/<guion>/<cond>/s<semilla>.json
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from scipy import stats

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from bioelastic.dendritas.tope import ACOTADO  # noqa: E402
from bioelastic.mundo import desafios as D  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402

CRIT = RAIZ / "experiments" / "desafios_criterios.json"
SALIDA = RAIZ / "results" / "desafios"
CONDICIONES = {
    "default": {},
    "suf": dict(suficiencia=True),                                   # aprende según la suficiencia
    "suf_alerta": dict(suficiencia=dict(alerta=True)),               # la sorpresa adelanta la vigilancia
    "sil": dict(explorar=1000.0, silencio=True),
    "suf_sil": dict(suficiencia=True, explorar=1000.0, silencio=True),
}
# guardar lo que alcanza: las piezas de 6.27 y 6.26, encendidas solo en reposo
_SUENO = {**json.loads((RAIZ / "experiments" / "examen_sueno_episodios.json").read_text())["cerebro"]["sueno"], "reposo": True}
_CON = dict(variables=2, tau=1000.0, donde="accion", reposo=True)
for _b, _s in (("suf", True), ("suf_alerta", dict(alerta=True))):
    CONDICIONES.update({
        f"{_b}_ram": dict(suficiencia=_s, ramas=8),              # recordar antes de aprender
        f"{_b}_ram_rec": dict(suficiencia=_s, ramas=dict(maximo=8, reconoce="previo")),   # y reconoce por lo que ve
        f"{_b}_ram_rec2": dict(suficiencia=_s, ramas=dict(maximo=8, reconoce="ahora")),
        f"{_b}_ram_pra": dict(suficiencia=_s, ramas=dict(maximo=8, practica=True)),       # y practica en una copia
        f"{_b}_ram_rec_pra": dict(suficiencia=_s, ramas=dict(maximo=8, reconoce="previo", practica=True)),
        f"{_b}_ram_rec2_pra": dict(suficiencia=_s, ramas=dict(maximo=8, reconoce="ahora", practica=True)),
        f"{_b}_ram_azar": dict(suficiencia=_s, ramas=dict(maximo=8, azar=True)),   # control: recuerda una al azar
        f"{_b}_con": dict(suficiencia=_s, consolidacion=_CON),
        f"{_b}_con3": dict(suficiencia=_s, consolidacion={**_CON, "tau": 3000.0}),
        f"{_b}_sue": dict(suficiencia=_s, sueno=_SUENO),
        f"{_b}_con_sue": dict(suficiencia=_s, consolidacion=_CON, sueno=_SUENO),
        f"{_b}_con3_sue": dict(suficiencia=_s, consolidacion={**_CON, "tau": 3000.0}, sueno=_SUENO),
    })
# nota el cambio al ver, sin esperar los fallos (ramas.py)
CONDICIONES.update(suf_ram_ver=dict(suficiencia=True, ramas=dict(maximo=8, reconoce="ver")),
                   suf_ram_ver_des=dict(suficiencia=True, ramas=dict(maximo=8, reconoce="ver", desmiente=True)),
                   # y sigue mejorando lo que sabe: practica cuando falla y pone al día lo guardado (practica.py, directa)
                   suf_ram_ver_dir=dict(suficiencia=True, ramas=dict(maximo=8, reconoce="ver", practica=True, directa=True)),
                   **{f"suf_ram_ver_dir_{o}": dict(suficiencia=True, ramas=dict(maximo=8, reconoce="ver", practica=True, directa=True, orden=o))
                      for o in ("mano", "azar")},      # entre las que se ven igual, primero la que está más a mano, o una al azar
                   suf_ram_ver_dir_man=dict(suficiencia=True, ramas=dict(maximo=8, reconoce="ver", practica=True, directa=True, mantiene=True)),
                   suf_ram_ver_pra=dict(suficiencia=True, ramas=dict(maximo=8, reconoce="ver", practica=True)))
# sobre la base 0.4.0: la vuelta que aprende, la exploración corregida y la tasa 0.1 (version04_criterios.json)
_V04 = dict(suficiencia=None, ramas=0, explorar=1000.0, silencio=True, sustento=True, retro=0.0, eta=0.1)
_VER = dict(maximo=8, reconoce="ver")
_DIR = dict(_VER, practica=True, directa=True)
_CTR = dict(_DIR, contrasta=True)
_V04_SUENO = dict(_V04)                          # con el sueño del default: es la 0.4.0 entera
CONDICIONES.update(v04_sin=dict(_V04, sueno=None), v04_suf=dict(_V04, sueno=None, suficiencia=True),
                   **{f"v04_{n}": dict(_V04, sueno=None, suficiencia=True, ramas=r) for n, r in dict(ram=8, ver=_VER, dir=_DIR, ctr=_CTR).items()},
                   **{f"v04_{n}_sol": dict(_V04, sueno=None, suficiencia=True, ramas=r, soltar=0.01) for n, r in dict(ram=8, ver=_VER, dir=_DIR, ctr=_CTR).items()},
                   v04_sin_sol=dict(_V04, sueno=None, soltar=0.01),
                   **{f"suf_ram{n}_sol": dict(suficiencia=True, ramas=r, soltar=0.01) for n, r in {"": 8, "_ver": _VER, "_ver_dir": _DIR, "_ver_ctr": _CTR}.items()})
_MAN = dict(mantiene=True, papelera=True)
CONDICIONES.update({f"v04_{n}_man{s}": dict(_V04, sueno=None, suficiencia=True, ramas={**r, **_MAN}, **q) for n, r in dict(dir=_DIR, ctr=_CTR).items()
                    for s, q in (("", {}), ("_sol", dict(soltar=0.01)))})
# y con el repaso del default, repartido en la vigilia en lugar de dormir: con ramas en toda la red no puede haber sueño
CONDICIONES.update(v04_ctr_got=dict(_V04, sueno={**SUENO_DEFECTO, "goteo": True}, suficiencia=True, ramas=_CTR))
# y al no encontrar nada sigue desde lo último que aprendió, no desde una vieja (ramas.py, vuelve). _has: duerme hasta guardar la primera rama
_VUE = dict(_CTR, vuelve=True)
CONDICIONES.update(v04_ctr_vue=dict(_V04, sueno=None, suficiencia=True, ramas=_VUE), v04_ctr_vue_got={**CONDICIONES["v04_ctr_got"], "ramas": _VUE},
                   v04_ctr_vue_has=dict(_V04, sueno={**SUENO_DEFECTO, "hasta_ramas": True}, suficiencia=True, ramas=_VUE))
# practica mientras mejore, no hasta que alcance (practica.py, mejora)
_MEJ = dict(_VUE, mejora=True)
CONDICIONES.update(v04_ctr_vue_mej=dict(_V04, sueno=None, suficiencia=True, ramas=_MEJ))
CONDICIONES.update(suf_ram_ver_ctr=dict(suficiencia=True, sueno=None, ramas=_CTR))
# la red entera: la 0.4.0, los recuerdos por contraste, soltar sin símbolo y el marco propio, con las coordenadas de cada rama, o comunes a todas (README 6.41)
_SOL, _MAR = dict(soltar=0.01, soltar_por="siempre"), dict(marco=6.0, marco_ejes=((0, 2),))
CONDICIONES.update(v04_sol=dict(_V04, **_SOL), v04_sol_mar=dict(_V04, **_SOL, **_MAR), v04_ctr_soltar=dict(CONDICIONES["v04_ctr"], **_SOL),
                   v04_ctr_mar=dict(CONDICIONES["v04_ctr"], **_MAR), entera_comun=dict(CONDICIONES["v04_ctr"], **_SOL, **_MAR),
                   entera=dict(CONDICIONES["v04_ctr"], **_SOL, **_MAR, marco_rama=True),
                   entera_got=dict(CONDICIONES["v04_ctr_got"], **_SOL, **_MAR, marco_rama=True))
# la red entera con las dos correcciones: vuelve a lo último que aprendió, y practica mientras mejore
CONDICIONES.update(entera_got_mej=dict(CONDICIONES["entera_got"], ramas=_MEJ))          # la que sigue en medición
CONDICIONES.update(entera_vue=dict(CONDICIONES["entera"], ramas=_VUE), entera_mej=dict(CONDICIONES["entera"], ramas=_MEJ),
                   entera_got_mej_evi=dict(CONDICIONES["entera_got"], ramas=_MEJ, suficiencia={"evidencia": True}),
                   entera_mej_has=dict(CONDICIONES["entera"], ramas=_MEJ, sueno={**SUENO_DEFECTO, "hasta_ramas": True}))
CONDICIONES["entera_sorteada"] = dict(CONDICIONES["entera"], marco_azar=True)
# sobre el default 0.5.0: probar por turnos lo que ya sabe (turnos.py), y que el marco vuelva a separar las cosas al abrir otra rama
CONDICIONES["v05"] = CONDICIONES["entera_got_mej_evi"]
CONDICIONES.update({f"v05_{n}": dict(CONDICIONES["v05"], ramas=dict(_MEJ, **q)) for n, q in dict(tur=dict(turnos=True), sep=dict(separa=True), tur_sep=dict(turnos=True, separa=True)).items()})
# la 0.6.0 como está en su confirmación (conjunta_criterios.json, el brazo todo), escrita entera; y encima, la onda que acomoda el mapa (marco.py) y
# los turnos que solo empiezan cuando no reconoce ninguna otra guardada (turnos.py); mapa: las dos, que no saber dónde está algo empuje a averiguarlo;
# ubica: solo la onda y averiguar; nunca: además del mapa, no ver nada de lo que vio en su rama es otra situación (ramas.py, nunca_visto)
CONDICIONES["v06"] = dict(CONDICIONES["v05_sep"], logro={"contra": 2.0}, horizonte=1.0, consecuencia=True, rastro=10.0, pulso=0.2, pulso_por="rama")
for _b in ("v05", "v06"):
    _nue = dict(CONDICIONES[_b], ramas=dict(_MEJ, separa=True, turnos="nuevo"))
    CONDICIONES.update({f"{_b}_nue": _nue, f"{_b}_ond_nue": dict(_nue, marco_onda=8), f"{_b}_mapa": dict(_nue, marco_onda=8, averigua=12.0),
                        f"{_b}_nunca": dict(_nue, ramas=dict(_nue["ramas"], nunca_visto=True), marco_onda=8, averigua=12.0), f"{_b}_ond": dict(CONDICIONES[_b], ramas=dict(_MEJ, separa=True), marco_onda=8),
                        f"{_b}_ubica": dict(CONDICIONES[_b], ramas=dict(_MEJ, separa=True), marco_onda=8, averigua=12.0)})
# el escalón 1, la 0.5.0 con separa, horizonte y repaso, y encima ubicarse, elegir y los actos, solos y juntos (version07_criterios.json)
CONDICIONES["hr"] = dict(CONDICIONES["v05_sep"], horizonte=1.0, consecuencia=True, rastro=10.0)
CONDICIONES["hr_ubica"] = dict(CONDICIONES["hr"], marco_onda=8, averigua=12.0)
CONDICIONES["hr_nunca"] = dict(CONDICIONES["hr_ubica"], ramas=dict(_MEJ, separa=True, turnos="nuevo", nunca_visto=True))
# la candidata a la 0.7.0 y sus partes: notar que los actos hacen otra cosa (actos.py) sola, y junto con ubicarse y elegir
CONDICIONES["hr_actos"] = dict(CONDICIONES["hr"], ramas=dict(CONDICIONES["hr"]["ramas"], actos=True))
CONDICIONES["hr_todo"] = dict(CONDICIONES["hr_nunca"], ramas=dict(CONDICIONES["hr_nunca"]["ramas"], actos=True))
for _c in ("hr_actos", "hr_todo"):                    # lo repetido vale menos (actos.py)
    CONDICIONES[_c + "_rep"] = dict(CONDICIONES[_c], ramas=dict(CONDICIONES[_c]["ramas"], repetido=True))
for _c in ("hr_actos", "hr_todo"):                    # y con el tanteo, que está apagado en todas las demás
    CONDICIONES[_c.replace("hr_actos", "hr") + "_tantea"] = dict(CONDICIONES[_c], ramas=dict(CONDICIONES[_c]["ramas"], tantea=True))
# la deuda: cuenta un fallo si se vacía aunque siga llegando (suficiencia.py, reserva)
for _c in ("hr", "hr_todo"):
    CONDICIONES[_c + "_deuda"] = dict(CONDICIONES[_c], suficiencia={"evidencia": True, "reserva": True})
# la sorpresa a favor: practica y ensaya cuando algo le salió más barato (practica.py, ahorra)
for _c in ("hr", "hr_todo", "hr_deuda", "hr_todo_deuda"):
    CONDICIONES.update({f"{_c}_ahorra{n or ''}": dict(CONDICIONES[_c], ramas=dict(CONDICIONES[_c]["ramas"], ahorra=n or True)) for n in (0, 10, 40)})
# qué actos se oponen lo dice el cuerpo: en la vida de desafíos los tres actos son atrás, quieto y adelante; CartPole suelto tiene dos; en W4 no hay
_OPUESTOS = {"carro": ((0, 1),), "w4": ()}
# y buscar lo que nunca probó, arriesgando un fallo por cada tantos intentos (busca.py); sola, y con la sorpresa a favor que lo aprovecha
for _n in (1000, 1):
    CONDICIONES.update({f"hr_todo_busca{_n}": dict(CONDICIONES["hr_todo"], ramas=dict(CONDICIONES["hr_todo"]["ramas"], busca=_n)),
                        f"hr_todo_ahorra_busca{_n}": dict(CONDICIONES["hr_todo"], ramas=dict(CONDICIONES["hr_todo"]["ramas"], ahorra=True, busca=_n))})


def con_cuerpo(k: dict, mundo: str) -> dict:
    """Los argumentos del cerebro con los actos opuestos del cuerpo de ese mundo. Sin actos opuestos no hay marco."""
    if not k.get("marco"):
        return dict(k)
    e = _OPUESTOS.get(mundo, k["marco_ejes"])
    if e:
        return {**k, "marco_ejes": e}
    k = {q: v for q, v in k.items() if not q.startswith("marco") and q != "averigua"}        # y sin marco no hay con qué ver qué hace cada acto
    return {**k, "ramas": {q: v for q, v in k["ramas"].items() if q not in ("actos", "tantea", "repetido", "cuerpo", "origen", "mapas", "termina", "mueve", "busca")}} if isinstance(k.get("ramas"), dict) else k


CONDICIONES["suf_alerta_sil"] = dict(suficiencia=dict(alerta=True), explorar=1000.0, silencio=True)
# control de capacidad: el default con tantas sinapsis plásticas como 8 ramas (35 972 contra 36 064). Tiene 4.6 veces las
# unidades y con el precio de siempre no podría vivir: se le cobra cada spike 32 / 146, lo que gastaría una red de 32
CONDICIONES["grande"] = dict(ocultas=(146, 146))
# todo lo de arriba se mide contra el default 0.2, que no duerme (README 6.36)
for _c in CONDICIONES.values():
    _c.setdefault("sueno", None)
# sobre el default vigente, que duerme: la corteza es una sola y cada desafío guarda solo cómo actuar
CONDICIONES["duerme"] = {}
CONDICIONES["v04"] = _V04_SUENO                  # las dos escritas enteras: no cambian si cambia el default
CONDICIONES["v030"] = dict(suficiencia=None, ramas=0, explorar=0.0, silencio=False, sustento=False, retro=None, eta=0.3)
for _n, _r in {"acc": {}, "acc_rec": dict(reconoce="previo"), "acc_rec2": dict(reconoce="ahora"), "acc_pra": dict(practica=True),
               "acc_rec_pra": dict(reconoce="previo", practica=True), "acc_rec2_pra": dict(reconoce="ahora", practica=True)}.items():
    CONDICIONES[f"suf_{_n}"] = dict(suficiencia=True, ramas=dict(maximo=8, donde="accion", **_r))
# repasar sin dormir (CerebroTasas._gotear), y las dos formas cobrando lo que el hipocampo no cobraba (README 6.38); «default» es nada, sin sueño
_GOTA = {**SUENO_DEFECTO, "goteo": True}
CONDICIONES.update(gotea=dict(sueno=_GOTA), gotea_c=dict(sueno={**_GOTA, "cobra_hipocampo": True}),
                   duerme_c=dict(sueno={**SUENO_DEFECTO, "cobra_hipocampo": True}), suf_acc_got={**CONDICIONES["suf_acc"], "sueno": _GOTA})
CONDICIONES["suf_acc_sin"] = {**CONDICIONES["suf_acc"], "sueno": None}      # control: la misma, sin sueño
# el mantenimiento de las ramas al entrar en reposo (ramas.py), sobre cualquier forma que quede; _tope suma el hipocampo con tope (tope.py)
for _c in [c for c in CONDICIONES if c.startswith(("suf_ram", "suf_acc")) and "azar" not in c and "pra" not in c]:
    CONDICIONES[_c + "_man"] = {**(_k := CONDICIONES[_c]), "ramas": {**(_k["ramas"] if isinstance(_k["ramas"], dict) else {"maximo": _k["ramas"]}),
                                                                     "mantiene": True, "papelera": True}}
    if _k.get("sueno", SUENO_DEFECTO) is not None:
        CONDICIONES[_c + "_man_tope"] = {**CONDICIONES[_c + "_man"], "sueno": {**(_k.get("sueno") or SUENO_DEFECTO), "acotado": dict(ACOTADO)}}
for _c in ("suf_ram_rec", "suf_ram_rec2"):           # con ramas en toda la red el repaso solo puede mover la rama abierta
    CONDICIONES[_c + "_man_got"] = {**CONDICIONES[_c + "_man"], "sueno": _GOTA}
COBRO = {"grande": 32 / 146}
P_SPK, P_SYN = 1.0e-6, 4.0e-8


def criterios() -> dict:
    return json.loads(CRIT.read_text())


def guion(nombre: str, semilla: int, C: dict | None = None) -> list[dict]:
    """La lista de desafíos de una vida. Los nombres de los desafíos y los guiones están en el JSON."""
    C = C or criterios()
    g = [dict(C["desafios"][x] if isinstance(x, str) else {**C["desafios"][x["de"]], **{k: v for k, v in x.items() if k != "de"}},
              nombre=x if isinstance(x, str) else x["de"]) for x in C["guiones"][nombre]["fases"]]
    for d in g:
        if "pasos" in d:
            d.pop("racha", None)
    v = C["guiones"][nombre].get("visitas")
    if v:       # cada desafío de la lista, en orden sorteado por la semilla, de a rondas y sin repetir el que acaba de pasar
        rng, ant = np.random.default_rng([semilla, 77]), g[-1]["nombre"] if g else None
        for _ in range(v["rondas"]):
            p = list(rng.permutation(v["de"] if isinstance(v["de"], list) else [x for x, n in v["de"].items() for _ in range(n)]))
            while any(x == y for x, y in zip([ant, *p], p)) and not isinstance(v["de"], list):     # con veces distintas: sin repetir seguido
                p = list(rng.permutation(p))
            if isinstance(v["de"], list) and p[0] == ant and len(p) > 1:
                p = p[1:] + p[:1]
            ant = p[-1]
            for x in p:
                d = {k: w for k, w in C["desafios"][x].items() if k not in ("racha", "tope", "quedarse")}
                g.append(dict(d, pasos=v["pasos"], nombre=str(x), visita=True))
    return g


# ---------------------------------------------------------------------- medidas sobre la red
def pesos(red) -> tuple[np.ndarray, np.ndarray]:
    """Lo que decide (el actor y el crítico) y la corteza."""
    return (np.concatenate([red.W_a.w.ravel(), red.w_c.w.ravel()]),
            np.concatenate([red.red.W[l].ravel() for l in range(1, red.red.L + 1)]).astype(float))


def rachas(I: list, t0: int, cortes=(10, 20, 30, 40, 60)) -> dict:
    """Pasos hasta la primera racha de cada largo."""
    out, c = {}, 0
    for t, x in I:
        c = c + 1 if x else 0
        if c in cortes:
            out.setdefault(str(c), t - t0)
    return out


def cuentas(ag) -> dict:
    c = ag.red.cuenta
    syn = c["syn_red"] + c["syn_lectura"] + c["syn_lateral"]
    syn += c.get("syn_consolidar", 0.0) + c.get("syn_ramas", 0.0)
    return {"energia_aprender": P_SPK * c["spk_aprender"] + P_SYN * syn, "repasos": float(c["repasos"]), "reposo": float(c.get("pasos_sabe", 0)),
            "sesgo": float(c.get("sesgo_explorar", 0.0))}


def congelar(ag):
    """Una copia que no aprende nada: lo que la red sabe en este momento."""
    q = copy.deepcopy(ag)
    q.red.plasticidad, q.red.capas = "congelada", []
    return q


def examinar(ag, d: dict, semilla: int, pasos: int, ojo: str = "comun", cobro: float = 1.0, anota: bool = False) -> dict:
    """La copia congelada juega un desafío. Mide lo que sabe, no lo rápido que lo reaprende. anota: sigue anotando qué líneas del
    ojo se encienden juntas, que es percibir y no aprender: al abrir una rama las separa, y sin volver a anotarlas confunde el lugar de cada cosa."""
    q = congelar(ag)
    if anota and q.red.ejes is not None:
        q.red.ejes.anota = True
    q.E_prev, q.V_prev, q.accion, q.red._E_prev = None, None, -1, None
    if q.red.ram is None:
        q.red.suf = None
    else:           # con ramas, lo que sabe incluye recordar: prueba lo guardado y no aprende. Los fallos de buscar cuentan
        if q.red.ram.practica is not None:      # con la original puesta, y sin practicar
            q.red.ram.practica.cancelar(q.red.ram)
            q.red.ram.practica = None
        if not q.red.sabe:
            q.red.ram.guardar(False)
        q.red.suf.cerrada, q.red.suf.A, q.red.ram.prueba = True, 0.0, False
    q.red.pendientes, q.red._alarma, q.red.w_exp = 0, False, 0.0          # despierta y sin explorar: solo lo que sabe
    m = D.MundoDesafios([dict({k: v for k, v in d.items() if k not in ("racha", "tope", "pasos")}, pasos=pasos)],
                        semilla + 500_000, ojo)
    o = m.observar()
    while not m.fin:
        a = q.paso(o)
        o = m.paso(a, q.spikes * cobro, q.sinapsis * cobro)
    I = [r for _, r in m.fases[0]["intentos"]]
    return {"acierto": float(np.mean(I)) if I else 0.0, "n": len(I)}


def sola(ag, r, d: dict, semilla: int, pasos: int, ojo: str = "comun", cobro: float = 1.0, anota: bool = False) -> float:
    """El acierto de una rama guardada, sola y con la corteza de este momento: si la corteza que comparte la sigue sirviendo."""
    q = copy.deepcopy(ag)
    q.red.ram._abrir(r)
    q.red.ram = q.red.busca = None
    return examinar(q, d, semilla, pasos, ojo, cobro, anota)["acierto"]


def arreglos(red) -> list[np.ndarray]:
    return [red.W_a.w, red.w_c.w, *red.red.W[1:], *red.red.b[1:]]


def foto(red) -> dict:
    return copy.deepcopy({"accion": (red.W_a.w, red.w_c.w), "corteza": (red.red.W, red.red.b)})


def injertar(ag, vieja: dict, parte: str):
    """La red de ahora con una parte de cuando dominaba el desafío: dice en qué parte está lo que se pisó."""
    q = copy.deepcopy(ag)
    if parte == "accion":
        q.red.W_a.w, q.red.w_c.w = copy.deepcopy(vieja["accion"])
    else:
        q.red.red.W, q.red.red.b = copy.deepcopy(vieja["corteza"])
    return q


def politica(ag, X: list[np.ndarray]) -> np.ndarray:
    q = congelar(ag).red
    out = []
    for x in X:
        q.percibir(x, None)
        z = q.W_a.w @ q.phi
        z = np.exp(z - z.max())
        out.append(z / z.sum())
    return np.array(out)


# ---------------------------------------------------------------------- una vida
def vivir(nombre: str, cond: str, semilla: int, C: dict | None = None) -> dict:
    C = C or criterios()
    G = guion(nombre, semilla, C)
    opc = C["guiones"][nombre]
    PG.VERSIONES["desafios: " + cond] = CONDICIONES[cond]          # sin tocar el default del paquete, que ahora duerme
    t0 = time.time()
    m, ag = D.MundoDesafios(G, semilla, opc.get("ojo", "comun")), D.agente(semilla, "desafios: " + cond, opc.get("ojo", "comun"))
    o, k = m.observar(), 0
    fases, serie, X = [], [], []
    c0, w0 = cuentas(ag), pesos(ag.red)
    cs, ws, fs, ts = c0, w0, 0, 0
    pi, fotos, archivo, visto = [], {}, {}, np.zeros(ag.red.red.sizes[0])
    borradas = []               # con mantenimiento: lo que sabía cada rama borrada y lo mejor que quedó, por desafío
    lectura, H = [], 0          # ramas solo en la acción: cada rama que alcanza, sola, al guardarla y al cerrar la secuencia
    cada, cobro = opc.get("serie", 0), COBRO.get(cond, 1.0)
    sabia = ""                  # en el camino: al terminar cada intento, lo que sabe alcanza y no aprende
    while not m.fin:
        a = ag.paso(o)
        if ag.red.ram_accion and opc.get("examen") and len(ag.red.ram.historia) > H:
            H, r = len(ag.red.ram.historia), ag.red.ram.actual
            if r is not None and r.alcanza and not any(r is q["rama"] for q in lectura):
                lectura.append({"rama": r, "desafio": G[k]["nombre"], "t": m.t,
                                "recien": sola(ag, r, C["desafios"][G[k]["nombre"]], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))})
        while ag.red.ram is not None and ag.red.ram.papelera:
            t_, que, r_ = ag.red.ram.papelera.pop(0)
            n_ = opc.get("examen_borradas", 4000)
            v_ = {x: [sola(ag, r_, C["desafios"][x], semilla, n_, m.ojo, cobro, opc.get("examen_anota", False)),
                      max([sola(ag, q, C["desafios"][x], semilla, n_, m.ojo, cobro, opc.get("examen_anota", False)) for q in ag.red.ram.R], default=0.0)]
                  for x in dict.fromkeys(d["nombre"] for d in G[:k + 1])}
            borradas.append({"t": m.t, "que": que, "completa": bool(r_.alcanza), "acierto": v_,
                             "se_pierde": max(max(0.0, a_ - b_) for a_, b_ in v_.values())})
        if opc.get("politica") and k == 0 and m.t % 7 == 0:       # percepciones del primer desafío, las últimas 600
            X = (X + [np.concatenate([D.Interfaz(m.ojo).codificar(o, ag.accion), ag._extra])])[-600:]
        if opc.get("fotos"):
            visto += (D.Interfaz(m.ojo).codificar(o, ag.accion) - visto) / 1000.0
        o = m.paso(a, ag.spikes * cobro, ag.sinapsis * cobro)
        fs += o.intento == 0
        if o.intento >= 0 and G[k]["juego"] == "camino":
            sabia += "01"[bool(ag.red.sabe)]
        if cada and m.t % cada == 0:
            c, w = cuentas(ag), pesos(ag.red)
            serie.append({"t": m.t, "fase": k, "fallos": int(fs), "E": o.E,
                          "energia_aprender": (c["energia_aprender"] - cs["energia_aprender"]) / (m.t - ts),
                          "reposo": (c["reposo"] - cs["reposo"]) / (m.t - ts), "sesgo": (c["sesgo"] - cs["sesgo"]) / (m.t - ts),
                          **{f"cambio_{q}": float(np.linalg.norm(w[i] - ws[i]) / (np.linalg.norm(ws[i]) + 1e-12))
                             for i, q in enumerate(("decide", "corteza"))}})
            cs, ws, fs, ts = c, w, 0, m.t
        if m.fin or len(m.fases) - 1 > k:
            f, c, w = m.fases[k], cuentas(ag), pesos(ag.red)
            I = f["intentos"]
            r = {"nombre": G[k]["nombre"], "t0": f["t0"], "t1": f["t1"], "domina": f["domina"],
                 "pasos": f["t1"] - f["t0"], "quedarse": G[k].get("quedarse", 0), "acierto": float(np.mean([x for _, x in I])) if I else 0.0, "n": len(I),
                 "intentos": "".join(str(x) for _, x in I), "primeros": [x for _, x in I[:40]],
                 "t_fallos": [t - f["t0"] for t, x in I if x == 0][:60], "t_racha": rachas(I, f["t0"]),
                 "E": o.E, **{q: c[q] - c0[q] for q in c},
                 "cambio_decide": float(np.linalg.norm(w[0] - w0[0]) / (np.linalg.norm(w0[0]) + 1e-12))}
            if "por" in f:
                r.update(por="".join(f["por"]), t_intentos=[t - f["t0"] for t, _ in I], gastado=list(f["gastado"]), sabia=sabia)
                sabia = ""
            if not G[k].get("visita") and opc.get("examen"):
                # lo que acaba de aprender, y todo lo visto tras los desafíos nuevos y al cerrar la secuencia
                todo = k == len(opc["fases"]) - 1 or G[k]["nombre"] not in [d["nombre"] for d in G[:k]]
                vistos = list(dict.fromkeys(d["nombre"] for d in G[:k + 1])) if todo else [G[k]["nombre"]]
                if opc.get("adelanto"):          # también lo que todavía no vio
                    vistos = list(dict.fromkeys(d["nombre"] for d in G))
                n1 = G[0]["nombre"]
                if opc.get("injerto") and ag.red.ram is None and todo and k > 0 and G[k]["nombre"] != n1 and n1 in fotos:
                    r["injerto"] = {x: examinar(injertar(ag, fotos[n1], x), C["desafios"][n1], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))
                                    for x in ("accion", "corteza")}
                    if X:       # lo que elige la acción vieja, y lo que responden las ocultas, con la corteza de entonces y con la de ahora
                        v = injertar(injertar(ag, fotos[n1], "accion"), fotos[n1], "corteza")
                        a_, b_ = politica(v, X), politica(injertar(ag, fotos[n1], "accion"), X)
                        n_ = [congelar(q_).red for q_ in (v, ag)]
                        h_ = [np.array([(q_.percibir(x, None), q_.h.copy())[1] for x in X]) for q_ in n_]
                        r["lectura_vieja"] = {"politica": float(0.5 * np.abs(a_ - b_).sum(1).mean()), "actividad": float(np.abs(h_[0] - h_[1]).mean())}
                fotos.setdefault(G[k]["nombre"], foto(ag.red))
                r["sabe"] = {x: examinar(ag, C["desafios"][x], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False)) for x in vistos}
            if opc.get("fotos") and cond == "default" and f["domina"] and G[k]["nombre"] not in archivo:
                archivo[G[k]["nombre"]] = np.concatenate([visto, *(w.ravel() for w in arreglos(ag.red))]).astype(np.float32)
            if opc.get("politica"):
                pi.append(politica(ag, X))
            fases.append(r)
            if k == len(opc["fases"]) - 1:
                for q in lectura:
                    if any(q["rama"] is z for z in ag.red.ram.R):
                        q["al_cerrar"] = sola(ag, q["rama"], C["desafios"][q["desafio"]], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))
            if opc.get("charla"):
                print("  ", cond, semilla, r["nombre"], r["pasos"], r["domina"], round(r["acierto"], 3), "reposo", r["reposo"],
                      "primeros 20:", sum(r["primeros"][:20]), {x: round(v["acierto"], 2) for x, v in r.get("sabe", {}).items()},
                      "E", round(r["E"], 1), round(time.time() - t0), "s", flush=True)
            c0, w0, k = c, w, k + 1
    out = {"guion": nombre, "cond": cond, "semilla": semilla, "pasos": m.t, "fases": fases, "serie": serie,
           "segundos": round(time.time() - t0, 1),
           "codigo": subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if opc.get("examen"):
        out["sabe_final"] = {x: examinar(ag, C["desafios"][x], semilla, opc["examen"], m.ojo, cobro, opc.get("examen_anota", False))
                             for x in dict.fromkeys(d["nombre"] for d in G)}
    if archivo:
        (SALIDA / "fotos" / nombre).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SALIDA / "fotos" / nombre / f"s{semilla}.npz", **archivo)
    if ag.red.suf is not None:
        out["cambios"] = ag.red.suf.cambios
    if ag.red.ram is not None:
        q = ag.red.ram
        out["ramas"] = q.historia
        if q.mantiene:
            out["mantenimiento"] = {"borradas": borradas, "medidas": q.medidas}
            out["bytes_hipocampo"] = ag.red.hip.bytes_memoria() if ag.red.hip is not None else 0
        if q.practica is not None:
            out["practica"] = {"oportunidades": q.practica.practicado, "fallos_practicando": q.practica.pagados[0],
                               "fallos_en_sus_turnos": q.practica.pagados[1], "adopta": sum(h[1] == "adopta" for h in q.historia)}
        out["ramas_guardadas"] = {"total": len(q.R), "completas": sum(r.alcanza for r in q.R),
                                  "maximo": max([h[2] for h in q.historia if h[1].startswith("guarda")], default=0),
                                  "veces_que_aprende": sum(h[1] == "aprende" for h in q.historia),
                                  "borradas": sum(h[1] == "borra" for h in q.historia)}
    if ag.red.ram_accion:
        out["lectura"] = [{x: y for x, y in q.items() if x != "rama"} for q in lectura]
    out["sueno"] = {**{x: ag.red.cuenta[x] for x in ("repasos", "pasos_dormido", "alarmas", "sondas", "eventos")}, **ag.red.hip_sin_cobrar}
    if pi:      # cuánto cambió lo que elige, en la zona cambiada y en el resto (distancia de variación total)
        z = np.array([x[D.SITIO_CRUCE:PG.N_SITIOS].any() for x in X])
        tv = lambda a, b, s: float(0.5 * np.abs(a[s] - b[s]).sum(1).mean()) if s.any() else None  # noqa: E731
        out["politica"] = [{"entre": [i, i + 1], "zona": tv(pi[i], pi[i + 1], z), "resto": tv(pi[i], pi[i + 1], ~z)}
                           for i in range(len(pi) - 1)]
    return out


def vivir_nucleo(nombre: str, cond: str, semilla: int, C: dict | None = None) -> dict:
    """La misma vida en Rust (README 4.6), bit a bit. nucleo.SinNucleo si la condición tiene una pieza que no está."""
    from bioelastic.mundo import nucleo
    C = C or criterios()
    opc, t0 = C["guiones"][nombre], time.time()
    archivar = bool(opc.get("fotos")) and cond == "default"
    p = nucleo.pedido_desafios(guion(nombre, semilla, C), len(opc["fases"]), C["desafios"], semilla, cerebro=CONDICIONES[cond],
                               ojo=opc.get("ojo", "comun"), cobro=COBRO.get(cond, 1.0), fotos=archivar,
                               **{k: opc[k] for k in ("examen", "serie", "adelanto", "injerto", "politica", "examen_borradas", "examen_anota") if k in opc})
    r = nucleo.vidas_desafios([p])[0]
    archivo = r.pop("fotos", None)
    if archivo:
        (SALIDA / "fotos" / nombre).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SALIDA / "fotos" / nombre / f"s{semilla}.npz", **{k: np.array(v, np.float32) for k, v in archivo.items()})
    return {"guion": nombre, "cond": cond, "semilla": semilla, **r, "motor": "rust", "segundos": round(time.time() - t0, 1),
            "codigo": subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()}


def vivir_motor(nombre: str, cond: str, semilla: int, C: dict | None = None) -> dict:
    """Con BIOELASTIC_NUCLEO=1, la vida en Rust; si la condición tiene una pieza que el núcleo no tiene, la referencia."""
    if os.environ.get("BIOELASTIC_NUCLEO") == "1":
        from bioelastic.mundo import nucleo
        try:
            return vivir_nucleo(nombre, cond, semilla, C)
        except nucleo.SinNucleo as e:
            print("   en Python:", e, flush=True)
    return vivir(nombre, cond, semilla, C)


def correr(nombre: str, conds: list[str], semillas, C: dict | None = None) -> None:
    for s in semillas:
        for c in conds:
            f = SALIDA / nombre / c / f"s{s}.json"
            if f.exists():
                continue
            r = vivir_motor(nombre, c, s, C)
            r["pasos_por_segundo"] = round(r["pasos"] / max(r["segundos"], 0.1))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.with_suffix(".tmp").write_text(json.dumps(r, ensure_ascii=False))
            f.with_suffix(".tmp").rename(f)
            print(nombre, c, s, [(x["nombre"], x["pasos"], x["domina"], round(x["acierto"], 3)) for x in r["fases"]][:6],
                  r["segundos"], "s", flush=True)


def validez(pasos: int = 20000, spikes: float = 900.0) -> dict:
    """Quien domina cada desafío, ¿puede vivir de eso? El control programado juega y paga el gasto de la red."""
    out = {}
    for n, d in criterios()["desafios"].items():
        m = D.MundoDesafios([dict({k: v for k, v in d.items() if k not in ("racha", "tope")}, pasos=pasos)], 10000)
        ing, E = 0.0, m.observar().E
        for _ in range(pasos):
            m.j.m.E = min(m.j.m.E, 0.5)      # sin tocar el techo de la reserva: lo que cobra se ve entero
            E, g = m.j.m.E, m.gasto
            o = m.paso(m.control(), spikes, 0.0)
            ing += o.E - E + (m.gasto - g)
        I = [r for _, r in m.fases[0]["intentos"]]
        mejor = c = 0
        for r in I:
            c = c + 1 if r else 0
            mejor = max(mejor, c)
        out[n] = {"acierto": float(np.mean(I)), "racha_maxima": mejor, "intentos": len(I), "ingreso_por_paso": ing / pasos,
                  "gasto_por_paso": m.gasto / pasos, "balance_por_paso": (ing - m.gasto) / pasos}
        print(n, {k: round(v, 5) for k, v in out[n].items()}, flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "validez.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# ---------------------------------------------------------------------- lectura, con la regla 9
CONF = 0.975        # dos miradas


def cargar(nombre: str, cond: str, sem=None) -> dict[int, dict]:
    out = {}
    for f in sorted((SALIDA / nombre / cond).glob("s*.json")):
        r = json.loads(f.read_text())
        if sem is None or any(a <= r["semilla"] < b for a, b in sem):
            out[r["semilla"]] = r
    return out


def ic(d, conf: float = CONF) -> list[float]:
    d = np.asarray(d, float)
    if len(d) < 2:
        return [float("-inf"), float("inf")]
    h = float(stats.t.ppf(0.5 + conf / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return [float(d.mean() - h), float(d.mean() + h)]


def comparar(a, b, signo: int = 1, techo: bool = False) -> dict:
    """a contra b, pareados. signo 1: más es mejor. gana, daña (10 % o más del valor de b), no daña o duda. techo, para proporciones medidas
    desde el 2026-12-27: también daña si lo que falla, 1 - acierto, crece la mitad o más (README 2.5, regla 9)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = signo * (a - b)
    i, ref = ic(d), abs(float(b.mean()))
    corte = min(0.1 * ref, 0.5 * (1.0 - float(b.mean()))) if techo else 0.1 * ref
    e = ("gana" if i[0] > 0 else "daña" if i[1] < 0 and d.mean() <= -corte else "no daña" if i[0] > -corte else "duda")
    return {"n": len(d), "pieza": float(a.mean()), "default": float(b.mean()), "mejora": float(d.mean()), "ic": i, "estado": e}


def fase(r: dict, nombre: str, cual: int = 0) -> dict | None:
    F = [f for f in r["fases"] if f["nombre"] == nombre]
    return F[cual] if len(F) > cual else None


def hasta_dominar(f: dict, C: dict) -> float:
    """Pasos hasta la racha; el tope si no llegó. El guion puede pisar los pasos que se queda después de dominar (en la quietud, 0): la fase
    lo dice, o en las vidas anteriores a ese campo, la racha misma."""
    d = C["desafios"][f["nombre"]]
    if not f["domina"]:
        return float(d["tope"])
    if "quedarse" not in f and str(d.get("racha")) in f.get("t_racha", {}):
        return float(f["t_racha"][str(d["racha"])])
    return float(f["pasos"] - f.get("quedarse", d.get("quedarse", 0)))


def leer_olvido(R: dict[int, dict], C: dict) -> dict:
    """Acierto de la copia congelada recién dominado el desafío, y después de los desafíos nuevos."""
    out = {}
    if not R:
        return out
    G = C["guiones"][next(iter(R.values()))["guion"]]["fases"]
    nuevos = [x for i, x in enumerate(G) if x not in G[:i]]
    for x in nuevos[:-1]:
        S = [r for r in R.values() if fase(r, x)["domina"]]
        if len(S) < 2:
            continue
        a, b = (np.array([(fase(r, y))["sabe"][x]["acierto"] for r in S]) for y in (x, nuevos[-1]))
        i = ic(a - b)
        out[x] = {"n": len(S), "de": len(R), "recien": float(a.mean()), "despues": float(b.mean()), "perdida": float((a - b).mean()),
                  "ic": i, "olvida": bool(i[0] > 0 and (a - b).mean() >= 0.1 * a.mean())}
        if G.count(x) > 1:
            v = [r for r in S if fase(r, x, 1)]
            p1, p2 = (np.array([hasta_dominar(fase(r, x, k), C) for r in v]) for k in (0, 1))
            out[x]["pasos_primera_y_vuelta"] = [float(p1.mean()), float(p2.mean())]
            out[x]["ahorro_ic"] = ic(p1 - p2)
            out[x]["primeros_20_al_volver"] = float(np.mean([np.mean(fase(r, x, 1)["primeros"][:20]) for r in v]))
    return out


def leer_injerto(R: dict[int, dict], C: dict) -> dict:
    """Qué parte devuelve lo olvidado del primer desafío: la fracción de la pérdida que recupera cada injerto, en la última
    fase nueva, sobre las vidas que lo dominaron y lo perdieron."""
    G = C["guiones"][next(iter(R.values()))["guion"]]["fases"] if R else []
    if not G:
        return {}
    x, u = G[0], [y for i, y in enumerate(G) if y not in G[:i]][-1]
    S = [r for r in R.values() if fase(r, x)["domina"] and "injerto" in fase(r, u)]
    a = np.array([fase(r, x)["sabe"][x]["acierto"] for r in S])
    b = np.array([fase(r, u)["sabe"][x]["acierto"] for r in S])
    if not len(S) or (a - b).mean() <= 0:
        return {"n": len(S)}
    out = {"n": len(S)}
    for k in ("accion", "corteza"):
        g = np.array([fase(r, u)["injerto"][k]["acierto"] for r in S])
        out[k] = {"acierto": float(g.mean()), "recupera": float((g - b).mean() / (a - b).mean()), "ic": ic(g - b)}
    s = [k for k in ("accion", "corteza") if out[k]["recupera"] >= 0.5]
    out["primero"] = {"accion": "consolidación en reposo", "corteza": "sueño de episodios en reposo"}[s[0]] if len(s) == 1 else "las dos juntas"
    return out


def leer_quietud(A: dict, B: dict, techo: bool = False) -> dict:
    """Segunda mitad de la fase quieta."""
    S = [s for s in sorted(set(A) & set(B)) if A[s]["fases"][0]["domina"] and B[s]["fases"][0]["domina"]]
    if len(S) < 2:
        return {}

    def m(r, k):
        q = [x for x in r["serie"] if x["fase"] == 1]
        return float(np.mean([x[k] for x in q[len(q) // 2:]]))
    out = {"n": len(S)}
    for k in ("energia_aprender", "cambio_decide", "cambio_corteza", "fallos"):
        a, b = np.array([m(A[s], k) for s in S]), np.array([m(B[s], k) for s in S])
        out[k] = {**comparar(a, b, -1), "fraccion": float(a.mean() / max(b.mean(), 1e-15))}
        if k != "fallos":
            out[k]["descansa"] = bool(out[k]["fraccion"] <= 0.1 and out[k]["ic"][0] > 0)
    out["acierto"] = comparar([A[s]["fases"][1]["acierto"] for s in S], [B[s]["fases"][1]["acierto"] for s in S], techo=techo)
    for c, M in (("pieza", A), ("default", B)):
        q = [[x["E"] for x in M[s]["serie"] if x["fase"] == 1] for s in S]
        out[f"energia_{c}"] = {"mitad": float(np.mean([x[len(x) // 2] for x in q])), "final": float(np.mean([x[-1] for x in q])),
                               "vidas_que_la_pierden": int(sum(x[-1] < x[len(x) // 2] - 0.1 for x in q))}
        out[f"reposo_{c}"] = float(np.mean([m(M[s], "reposo") for s in S]))
    return out


def leer_visitas(A: dict, B: dict, techo: bool = False) -> dict:
    S = sorted(set(A) & set(B))
    out = {}
    if len(S) < 2:
        return out
    V = lambda r, x: [f for f in r["fases"][5:] if f["nombre"] == x]  # noqa: E731
    for x in dict.fromkeys(f["nombre"] for f in A[S[0]]["fases"][5:]):
        out[x] = comparar([np.mean([f["acierto"] for f in V(A[s], x)]) for s in S], [np.mean([f["acierto"] for f in V(B[s], x)]) for s in S],
                          techo=techo)
        out[x + "_examen_final"] = comparar([A[s]["sabe_final"][x]["acierto"] for s in S], [B[s]["sabe_final"][x]["acierto"] for s in S],
                                              techo=techo)
    out["energia_aprender"] = comparar(*([sum(f["energia_aprender"] for f in M[s]["fases"][5:]) for s in S] for M in (A, B)), -1)
    return out


def leer_calle(A: dict, B: dict, C: dict) -> dict:
    S = sorted(set(A) & set(B))
    if len(S) < 2:
        return {}
    out = {"n": len(S), "dominar_cruce": comparar(*([hasta_dominar(M[s]["fases"][1], C) for s in S] for M in (A, B)), -1),
           "volver_primeros_40": comparar(*([np.mean(M[s]["fases"][2]["primeros"]) for s in S] for M in (A, B))),
           "volver_pasos": comparar(*([hasta_dominar(M[s]["fases"][2], C) for s in S] for M in (A, B)), -1)}
    nota, en_reposo = [], 0
    for s in S:
        t = A[s]["fases"][1]["t0"]
        h = [c for c in A[s].get("cambios", []) if c[0] <= t]
        if h and h[-1][1]:
            en_reposo += 1
            d = [c[0] - t for c in A[s]["cambios"] if c[0] > t and not c[1]]
            nota.append(d[0] if d else None)
    n = [x for x in nota if x is not None]
    out["nota"] = {"en_reposo": en_reposo, "reabren": len(n), "pasos_mediana": float(np.median(n)) if n else None, "pasos": sorted(n)}
    for c, M in (("pieza", A), ("default", B)):
        out[f"politica_{c}"] = [{k: float(np.mean([M[s]["politica"][i][k] for s in S if M[s]["politica"][i][k] is not None]))
                                 for k in ("zona", "resto")} for i in range(2)]
    return out


def leer_aprender(nombre: str, A: dict, B: dict, C: dict) -> dict:
    """Pasos hasta dominar cada desafío la primera vez."""
    S, out = sorted(set(A) & set(B)), {}
    if len(S) < 2:
        return out
    for x in dict.fromkeys(f["nombre"] for f in A[S[0]]["fases"] if "tope" in C["desafios"][f["nombre"]]):
        if fase(A[S[0]], x) is A[S[0]]["fases"][1] and nombre.startswith("quietud"):
            continue
        a, b = ([fase(M[s], x) for s in S] for M in (A, B))
        out[x] = {**comparar([hasta_dominar(f, C) for f in a], [hasta_dominar(f, C) for f in b], -1),
                  "dominan": [sum(f["domina"] for f in a), sum(f["domina"] for f in b)]}
    return out


def _visitas(R: dict[int, dict]) -> dict:
    """Acierto medio en las visitas, por desafío."""
    return {x: float(np.mean([np.mean([f["acierto"] for f in r["fases"][5:] if f["nombre"] == x]) for r in R.values()]))
            for x in ("carro", "bajo", "alto")}


def leer_reconocer() -> dict:
    """Enmienda 4: las ramas que reconocen contra las que no, y contra el default, en semillas nuevas."""
    C = criterios()
    E, M = C["eleccion"], {g: list(v.values()) for g, v in C["enmienda_4"]["semillas"].items()}
    L = lambda g, c: cargar(g, c, M[g])  # noqa: E731
    p, out = E["reconoce"], {}
    for b in (E["ramas"], "default"):
        o = out[f"{p} contra {b}"] = {"visitas": leer_visitas(L("secuencia", p), L("secuencia", b), techo=True),
                                      "calle": leer_calle(L("calle", p), L("calle", b), C),
                                      "aprender": {g: leer_aprender(g, L(g, p), L(g, b), C) for g in ("secuencia", "calle")}}
        if b == "default":
            o["quietud"] = {g: leer_quietud(L(g, p), L(g, b), techo=True) for g in ("quietud", "quietud_carro")}
    out["olvido"] = {c: leer_olvido(L("secuencia", c), C) for c in (p, E["ramas"], "default")}
    out["ramas_por_vida"] = {c: {s: r["ramas_guardadas"] for s, r in L("secuencia", c).items()} for c in (p, E["ramas"])}
    (SALIDA / "informe_reconocer.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo(out), indent=1, ensure_ascii=False))
    return out


def leer_practica() -> dict:
    """Enmienda 5: practicar en una copia, contra descansar y contra seguir aprendiendo, en una vida larga y quieta."""
    C = criterios()
    e, p = C["enmienda_5"], C["eleccion"]["reconoce"] + "_pra"
    out = {}
    for g, sem in e["semillas"].items():
        V = {c: cargar(g, c, list(sem.values())) for c in ("default", C["eleccion"]["reconoce"], p)}
        S = [s for s in sorted(set.intersection(*(set(v) for v in V.values()))) if all(v[s]["fases"][0]["domina"] for v in V.values())]
        if len(S) < 2:
            continue

        def tramo(r, a, b, k):          # media de k en la parte [a, b) de la fase quieta
            q = [x for x in r["serie"] if x["fase"] == 1]
            return float(np.mean([x[k] for x in q[int(a * len(q)):int(b * len(q))]]))
        f = {c: np.array([1 - np.mean([z == "1" for z in v[s]["fases"][1]["intentos"][-len(v[s]["fases"][1]["intentos"]) // 4:]]) for s in S])
             for c, v in V.items()}
        o = out[g] = {"n": len(S), "acierto_final": {c: float(1 - x.mean()) for c, x in f.items()}, "margen": e["margen"][g]}
        for c in V:
            if c != p:
                i = ic(f[c] - f[p])
                o[f"contra {c}"] = {"mejora": float((f[c] - f[p]).mean()), "ic": i, "no_inferior": bool(i[0] > -e["margen"][g]), "gana": bool(i[0] > 0)}
        a, b = (np.array([tramo(V[p][s], x, y, "energia_aprender") for s in S]) for x, y in ((0, 0.25), (0.75, 1)))
        d = np.array([tramo(V["default"][s], 0, 1, "energia_aprender") for s in S])
        o["energia_de_aprender"] = {"primer_cuarto": float(a.mean()), "ultimo_cuarto": float(b.mean()), "baja_ic": ic(a - b),
                                    "default_media": float(d.mean()), "baja": bool(ic(a - b)[0] > 0 and b.mean() <= 0.5 * a.mean())}
        o["practica_por_vida"] = {s: V[p][s]["practica"] for s in S}
        o["cumple"] = bool(all(o[f"contra {c}"]["no_inferior"] for c in V if c != p) and o["energia_de_aprender"]["baja"])
    (SALIDA / "informe_practica.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo(out), indent=1, ensure_ascii=False))
    return out


def leer_convivencia() -> dict:
    """Enmienda 6: ramas solo en la acción sobre el default que duerme, contra ese default y contra las ramas en toda la red."""
    C = criterios()
    M = {g: list(v.values()) for g, v in C["enmienda_6"]["semillas"].items()}
    L = lambda g, c: cargar(g, c, M[g])  # noqa: E731
    a, ar, t, tr, sn = resolver("ACC,ACC_REC,RAMAS,RECONOCE,ACC_SIN")
    out = {}
    for p, b in ((a, "duerme"), (ar, "duerme"), (a, t), (ar, tr), (ar, a), (a, sn), (sn, t), (t, "duerme"), (tr, "duerme")):
        A, B = L("secuencia", p), L("secuencia", b)
        S = [s for s in sorted(set(A) & set(B)) if fase(A[s], "carro")["domina"] and fase(B[s], "carro")["domina"]]
        o = out[f"{p} contra {b}"] = {"visitas": leer_visitas(A, B, techo=True), "aprender": leer_aprender("secuencia", A, B, C),
                                      "quietud": {g: leer_quietud(L(g, p), L(g, b), techo=True) for g in ("quietud", "quietud_carro")}}
        if len(S) > 1:
            o["carro_tras_los_nuevos"] = comparar(*([fase(R[s], "alto")["sabe"]["carro"]["acierto"] for s in S] for R in (A, B)), techo=True)
            o["carro_pasos_al_volver"] = comparar(*([hasta_dominar(fase(R[s], "carro", 1), C) for s in S] for R in (A, B)), -1)
    out["olvido"] = {c: leer_olvido(L("secuencia", c), C) for c in (a, ar, t, tr, sn, "duerme")}
    for c in (a, ar, sn):
        q = [z for r in L("secuencia", c).values() for z in r["lectura"] if "al_cerrar" in z]
        out[f"lectura {c}"] = {d: {"n": len(v), "recien": float(np.mean([z["recien"] for z in v])), "al_cerrar": float(np.mean([z["al_cerrar"] for z in v]))}
                               for d in ("carro", "bajo", "alto") if (v := [z for z in q if z["desafio"] == d])}
    out["ramas_por_vida"] = {c: {s: r["ramas_guardadas"] for s, r in L("secuencia", c).items()} for c in (a, ar, t, tr, sn)}
    (SALIDA / "informe_convivencia.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo(out), indent=1, ensure_ascii=False))
    return out


def forma_que_queda() -> tuple[str, dict]:
    """La regla de la enmienda 6: ramas solo en la acción si ganan el olvido contra el default y no dañan contra las ramas en toda la red;
    si no, en toda la red. Y con reconocer si gana en las visitas sin dañar."""
    o = leer_convivencia()
    a, ar, t, tr = resolver("ACC,ACC_REC,RAMAS,RECONOCE")

    def estados(q):
        v = q["visitas"]
        return [q["carro_tras_los_nuevos"]["estado"], *(v[x]["estado"] for x in v if x != "energia_aprender")]
    acc = o[f"{a} contra duerme"]["carro_tras_los_nuevos"]["estado"] == "gana" and "daña" not in estados(o[f"{a} contra {t}"])
    if acc:
        e = estados(o[f"{ar} contra {a}"])
    else:       # la misma comparación, en toda la red
        M = list(criterios()["enmienda_6"]["semillas"]["secuencia"].values())
        v = leer_visitas(cargar("secuencia", tr, M), cargar("secuencia", t, M), techo=True)
        e = [v[x]["estado"] for x in v if x != "energia_aprender"]
    rec = "gana" in e and "daña" not in e
    return (ar if rec else a) if acc else (tr if rec else t), {"acc": acc, "reconoce": rec}


def lo_que_se_pierde(vidas: list[list[dict]], sabia: float = 0.7) -> dict:
    """De lo que sabía cada rama borrada, cuánto menos sabe la mejor que queda: media por vida, con su signo, porque el examen tiene ruido
    para los dos lados. ic: cota de la media."""
    v = [[a - b for z in V for a, b in z["acierto"].values() if a >= sabia] for V in vidas]
    m = [float(np.mean(z)) for z in v if z]
    d = [x for z in v for x in z]
    return {"vidas": len(m), "casos": len(d), "media": float(np.mean(m)) if m else 0.0, "ic": ic(m),
            "pierde_mas_de_0.1": float(np.mean(np.array(d) > 0.1)) if d else 0.0, "gana_mas_de_0.1": float(np.mean(np.array(d) < -0.1)) if d else 0.0}


def leer_mantenimiento() -> dict:
    """Las ramas que quedan, con mantenimiento y sin él (repaso_criterios.json, mantenimiento)."""
    C, R = criterios(), json.loads((RAIZ / "experiments" / "repaso_criterios.json").read_text())["mantenimiento"]
    M, f = {g: list(v.values()) for g, v in R["semillas"].items()}, C["eleccion"]["forma"]
    L = lambda g, c: cargar(g, c, M[g])  # noqa: E731

    def a_prueba(r):            # pasos a prueba en ramas que terminan cayendo; los de la que se sostiene no se pierden
        H = r["ramas"]
        return float(sum(H[i + 1][0] - h[0] for i, h in enumerate(H[:-1]) if h[1] == "prueba" and H[i + 1][1] != "alcanza"))
    out = {}
    for p in [x for x in (f + "_man", f + "_man_tope") if x in CONDICIONES]:
        A, B = L("secuencia", p), L("secuencia", f)
        S = sorted(set(A) & set(B))
        if len(S) < 2:
            continue
        v = lambda R_, g: [g(R_[s]) for s in S]  # noqa: E731, B023
        Q = [b for s in S for b in A[s]["mantenimiento"]["borradas"]]
        out[p] = {"n": len(S), "visitas": leer_visitas(A, B, techo=True), "aprender": leer_aprender("secuencia", A, B, C),
                  "pasos_a_prueba": comparar(v(A, a_prueba), v(B, a_prueba), -1),
                  "ramas_al_final": comparar(*(v(R_, lambda r: r["ramas_guardadas"]["total"]) for R_ in (A, B)), -1),
                  "borradas": {q: sum(b["que"] == q for b in Q) for q in ("olvida", "junta")},
                  "se_pierde": lo_que_se_pierde([A[s]["mantenimiento"]["borradas"] for s in S]),
                  "quietud": {g: leer_quietud(L(g, p), L(g, f), techo=True) for g in ("quietud", "quietud_carro")},
                  "calle": leer_calle(L("calle", p), L("calle", f), C),
                  "bytes_hipocampo": float(np.mean([A[s]["bytes_hipocampo"] for s in S]))}
    (SALIDA / "informe_mantenimiento.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo(out), indent=1, ensure_ascii=False))
    return out


def informe(piezas=None) -> dict:
    C = criterios()
    M = {g: list(v.values()) for g, v in C["semillas_medicion"].items()}
    L = lambda g, c: cargar(g, c, M.get(g))  # noqa: E731
    D0 = L("secuencia", "default")
    out = {"mundo": {"olvido": leer_olvido(D0, C), "injerto": leer_injerto(D0, C),
                     "ojo_propio": leer_olvido(L("secuencia_ojo_propio", "default"), C)}}
    T = L("turnos", "default")
    S = [s for s in sorted(set(T) & set(D0)) if fase(D0[s], "alto")]
    if len(S) > 1:
        out["mundo"]["turnos_contra_secuencia"] = {x: comparar([T[s]["sabe_final"][x]["acierto"] for s in S],
                                                               [fase(D0[s], "alto")["sabe"][x]["acierto"] for s in S]) for x in ("carro", "bajo", "alto")}
    piezas = piezas or sorted({f.name for g in M for f in (SALIDA / g).glob("*") if f.is_dir() and f.name != "default"})
    for p in piezas:
        o = out[p] = {"quietud": {g: leer_quietud(L(g, p), L(g, "default")) for g in ("quietud", "quietud_carro")},
                      "olvido": leer_olvido(L("secuencia", p), C), "convivencia": leer_visitas(L("secuencia", p), D0),
                      "calle": leer_calle(L("calle", p), L("calle", "default"), C),
                      "aprender": {g: leer_aprender(g, L(g, p), L(g, "default"), C) for g in ("secuencia", "calle")}}
        if "_ram" in p:
            o["contra_controles"] = {c: leer_visitas(L("secuencia", p), L("secuencia", c)) for c in ("grande", p + "_azar")}
            o["ramas_por_vida"] = {g: {s: r["ramas_guardadas"] for s, r in L(g, p).items()} for g in ("secuencia", "calle", "quietud")}
        out[p] = {k: v for k, v in o.items() if v and any(v.values())}
        if not out[p]:                  # una pieza con vidas piloto y ninguna de medición
            del out[p]
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "informe.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo(out), indent=1, ensure_ascii=False))
    return out


def _redondo(x):
    if isinstance(x, dict):
        return {k: _redondo(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(str(_redondo(v)) for v in x) + "]" if not any(isinstance(v, dict) for v in x) else [_redondo(v) for v in x]
    return float(f"{x:.4g}") if isinstance(x, float) else x


def piloto() -> dict:
    """La elección preinscripta: nivel y racha del Pong alto, y si la sorpresa adelanta la vigilancia."""
    C, out = criterios(), {"alto": {}}
    sem = [C["piloto"]["semillas"]]
    eleccion = None
    for n in (4, 6, 8):
        x = f"alto{n}"
        R = list(cargar(f"piloto_{x}", "default", sem).values())
        F = [fase(r, x) for r in R]
        llegan = {str(k): sum(str(k) in f["t_racha"] for f in F) for k in (10, 20, 30, 40, 60)}
        antes = [fase(r, "bajo")["sabe"][x]["acierto"] for r in R]
        despues = [f["sabe"][x]["acierto"] for f in F]
        o = out["alto"][x] = {"vidas": len(R), "llegan_a_la_racha": llegan, "acierto_sabiendo_solo_el_bajo": float(np.mean(antes)) if R else None,
                              "acierto_al_terminar": float(np.mean(despues)) if R else None}
        if not R:
            continue
        ok = [k for k in (10, 20, 30, 40, 60) if llegan[str(k)] >= 0.8 * len(R)]
        o["racha"] = max(ok) if ok else None
        o["no_le_alcanza"] = bool(np.mean(antes) <= 0.9 * np.mean(despues))
        if o["racha"] and (o["racha"] >= 20 or n == 4):
            eleccion = {"nivel": n, "racha": o["racha"]}
    out["alto"]["eleccion"] = eleccion
    a = {c: (list(cargar("calle", c, sem).values()), list(cargar("quietud", c, sem).values())) for c in ("suf", "suf_alerta")}
    if all(x and y for x, y in a.values()):
        q = {c: (leer_calle(dict(enumerate(x)), dict(enumerate(x)), C)["nota"],
                 float(np.mean([np.mean([z["reposo"] for z in r["serie"] if z["fase"] == 1]) for r in y]))) for c, (x, y) in a.items()}
        n0, n1 = q["suf"][0]["pasos_mediana"], q["suf_alerta"][0]["pasos_mediana"]
        gana = n1 is not None and (n0 is None or n1 < n0) and q["suf_alerta"][1] >= q["suf"][1] - 0.05
        out["alerta"] = {c: {"nota": v[0], "reposo_en_quietud": v[1]} for c, v in q.items()}
        out["alerta"]["eleccion"] = "suf_alerta" if gana else "suf"
    (SALIDA / "piloto.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo(out), indent=1, ensure_ascii=False))
    return out


def nombre_de(ram, N: list[str]) -> str | None:
    """De qué desafío es la rama abierta. None si es una copia nueva: si ninguna alcanzó, sale a aprender en una copia, que puede
    además haberse guardado a medias, y entonces hay más ramas que desafíos."""
    i = next((i for i, q in enumerate(ram.R) if q is ram.actual), None)
    return None if i is None or i >= len(N) else N[i]


def refutar(pasos: int = 10000) -> dict:
    """La prueba barata de «recordar antes de aprender» (enmienda 2): redes ya entrenadas y congeladas, sus copias al dominar cada
    desafío puestas como ramas. Empieza con una rama abierta, la que corresponde o la equivocada, y se cuentan los pasos hasta que
    queda la que se sostiene. No se entrena nada."""
    from bioelastic.mundo.ramas import Rama
    C = criterios()
    PG.VERSIONES["suf_ram"] = CONDICIONES["suf_ram"]
    filas = []
    for g in ("secuencia", "calle"):
        for f in sorted((SALIDA / "fotos" / g).glob("s*.npz")):
            s = int(f.stem[1:])
            Z = np.load(f)
            vida = json.loads((SALIDA / g / "default" / f"s{s}.json").read_text())
            N = list(Z.files)
            for x in N:
                F = [q for q in vida["fases"][:len(C["guiones"][g]["fases"])] if q["nombre"] == x]
                rel = hasta_dominar(F[-1], C)           # lo que le llevó al volver, o la única vez que lo aprendió
                for y in N:
                    ag = D.agente(s, "suf_ram")
                    r = ag.red
                    r.plasticidad, r.capas, r.cuenta["pasos"] = "congelada", [], r.periodo_critico
                    r.suf.premio, r.suf.costo, r.suf.gasto, r.suf.t, r.suf.cerrada = 0.15, 0.1, 0.0011, 1000, True
                    n = len(r.ram.cerca)
                    for q in N:
                        v, P = Z[q].astype(float), []
                        i = n
                        for w in arreglos(r):
                            P.append(v[i:i + w.size].reshape(w.shape).astype(w.dtype))
                            i += w.size
                        r.ram.R.append(Rama(P, v[:n].copy(), True, 0))
                    r.ram.actual = r.ram.R[N.index(y)]
                    r.ram._abrir(r.ram.actual)
                    r.ram.cerca = r.ram.propio.copy()
                    m = D.MundoDesafios([dict({k: v for k, v in C["desafios"][x].items() if k not in ("racha", "tope", "quedarse")},
                                              pasos=pasos)], s + 700_000)
                    o = m.observar()
                    while not m.fin:
                        a = ag.paso(o)
                        o = m.paso(a, ag.spikes, ag.sinapsis)
                    H = r.ram.historia
                    t = next((h[0] for h in reversed(H) if h[1] in ("prueba", "aprende")), 0)
                    I = [z for k, z in m.fases[0]["intentos"] if k > t]
                    filas.append({"guion": g, "semilla": s, "mundo": x, "empieza": y, "se_rinde": any(h[1] == "aprende" for h in H),
                                  "termina": nombre_de(r.ram, N),
                                  "pasos": t, "acierto_despues": float(np.mean(I)) if I else 0.0, "reaprender": rel})
    out = {"filas": filas, "casos": {}}
    for x, y in dict.fromkeys((q["mundo"], q["empieza"]) for q in filas):
        q = [z for z in filas if (z["mundo"], z["empieza"]) == (x, y)]
        out["casos"][f"{x}, empieza con {y}"] = {
            "n": len(q), "pasos_mediana": float(np.median([z["pasos"] for z in q])), "reaprender_mediana": float(np.median([z["reaprender"] for z in q])),
            "se_rinde": float(np.mean([z["se_rinde"] for z in q])), "termina_en_la_suya": float(np.mean([z["termina"] == x for z in q])),
            "acierto_despues": float(np.mean([z["acierto_despues"] for z in q]))}
    J = [z for z in filas if z["mundo"] != "alto"]
    mal, bien = [z for z in J if z["mundo"] != z["empieza"]], [z for z in J if z["mundo"] == z["empieza"]]
    if mal and bien:
        a = float(np.median([(pasos if z["se_rinde"] else z["pasos"]) / z["reaprender"] for z in mal]))
        b = float(np.mean([z["se_rinde"] for z in bien]))
        out["juicio"] = {"tiempo_sobre_reaprender": a, "descarta_la_correcta": b, "refutada": bool(a > 0.1 or b > 0.05)}
    (SALIDA / "refutacion.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(_redondo({k: v for k, v in out.items() if k != "filas"}), indent=1, ensure_ascii=False), flush=True)
    return out


def fijar(que: str) -> None:
    """Aplica una regla preinscripta y la escribe en los criterios, antes de correr lo que depende de ella."""
    C = criterios()
    E = C.setdefault("eleccion", {})
    a, b = C["piloto"]["semillas"]
    faltan = lambda g, conds, n: [(g, c) for c in conds if len(cargar(g, c, [[*n]])) < n[1] - n[0]]  # noqa: E731
    if que == "heredar":            # las elecciones hechas en la rama agent/desafios con sus reglas, sin cambiarlas
        r = subprocess.run(["git", "-C", str(RAIZ), "show", "agent/desafios:experiments/desafios_criterios.json"], capture_output=True, text=True)
        E.update({k: v for k, v in json.loads(r.stdout)["eleccion"].items() if k not in E})
        if "reconoce" not in E:
            sys.exit("falta elegir la forma de reconocer (cola_reconocer.sh)")
    elif que in E:
        return
    if que == "forma":
        E["forma"], E["forma_por"] = forma_que_queda()
    elif que == "alto":
        F = [x for n in (4, 6, 8) for x in faltan(f"piloto_alto{n}", ["default"], (a, b))]
        if F:
            sys.exit(f"faltan vidas piloto: {F}")
        E["alto"] = piloto()["alto"]["eleccion"]
        if E["alto"] is None:
            sys.exit("ningún nivel cumple la regla: hay que rever el desafío")
        C["desafios"]["alto"].update(E["alto"])
    elif que == "pieza":
        F = faltan("calle", ["suf", "suf_alerta"], (a, b)) + faltan("quietud", ["suf", "suf_alerta"], (a, b))
        if F:
            sys.exit(f"faltan vidas piloto: {F}")
        E["pieza"] = piloto()["alerta"]["eleccion"]
        E["ramas"] = E["pieza"] + "_ram"
    elif que == "proteccion":
        n = C["semillas_medicion"]["secuencia"]["primera"]
        if faltan("secuencia", ["default"], n):
            sys.exit("falta la secuencia del default")
        I = leer_injerto(cargar("secuencia", "default", [n]), C)
        E["injerto"] = _redondo(I)
        if "primero" not in I:
            sys.exit("el default no perdió nada: no hay qué proteger")
        E["proteccion"] = E["pieza"] + {"cons": "_con", "sueñ": "_sue", "las ": "_con_sue"}[I["primero"][:4]]
    elif que == "tau":
        x = E["proteccion"]
        if "_con" in x:
            y, n = x.replace("_con", "_con3"), C["enmienda_1"]["semillas_tau"]
            if faltan("secuencia", [x, y], n):
                sys.exit("faltan vidas piloto de tau")
            R = {c: list(cargar("secuencia", c, [n]).values()) for c in (x, y)}
            q = {c: (np.mean([r["sabe_final"]["carro"]["acierto"] for r in v]),
                     np.mean([sum(hasta_dominar(fase(r, d), C) for d in ("carro", "bajo", "alto")) for r in v])) for c, v in R.items()}
            E["tau_piloto"] = {c: [round(float(z), 4) for z in v] for c, v in q.items()}
            if q[y][0] > q[x][0] and q[y][1] <= 1.1 * q[x][1]:
                E["proteccion"] = y
        E["tau"] = "elegido"
    elif que == "reconoce":
        n, x = C["enmienda_4"]["piloto"]["semillas"], E["ramas"]
        conds = [x, x + "_rec", x + "_rec2"]
        F = faltan("secuencia", conds, n)
        if F:
            sys.exit(f"faltan vidas piloto: {F}")
        q = {c: _visitas(cargar("secuencia", c, [n])) for c in conds}
        E["reconoce_piloto"] = _redondo(q)
        E["reconoce"] = max(conds[1:], key=lambda c: np.mean(list(q[c].values())))
    CRIT.write_text(json.dumps(C, indent=1, ensure_ascii=False) + "\n")
    print("fijado", que, _redondo({k: v for k, v in E.items()}), flush=True)


def resolver(conds: str) -> list[str]:
    """PIEZA, PROTECCION y TAU3 son las elegidas por regla; ACC es RAMAS solo en la acción, sobre el default que duerme."""
    E = criterios().get("eleccion", {})
    acc = lambda k: str(E.get(k)).replace("_ram", "_acc")  # noqa: E731
    v = {"PIEZA": E.get("pieza"), "PROTECCION": E.get("proteccion"), "TAU3": str(E.get("proteccion")).replace("_con", "_con3"),
         "RECONOCE": E.get("reconoce"), "PRACTICA": f"{E.get('reconoce')}_pra", "RAMAS": E.get("ramas"), "RAMAS_AZAR": f"{E.get('ramas')}_azar",
         "ACC": acc("ramas"), "ACC_SIN": acc("ramas") + "_sin", "ACC_REC": acc("reconoce"),
         "FORMA": E.get("forma"), "FORMA_MAN": f"{E.get('forma')}_man", "FORMA_MAN_TOPE": f"{E.get('forma')}_man_tope"}
    out = list(dict.fromkeys(v.get(c, c) for c in conds.split(",")))
    out = [c for c in out if c in CONDICIONES or not c.endswith("_man_tope")]         # sin hipocampo no hay qué soltar
    if any(c not in CONDICIONES for c in out):
        sys.exit(f"condición sin definir: {out}")
    return out


if __name__ == "__main__":
    from bioelastic.mundo.pong import base_anterior
    base_anterior("0.3.0")      # medido contra ese default (README 6.37)
    if sys.argv[1] == "correr":
        a, b = map(int, sys.argv[4].split("-"))
        correr(sys.argv[2], resolver(sys.argv[3]), range(a, b))
    elif sys.argv[1] == "fijar":
        fijar(sys.argv[2])
    else:
        {"validez": validez, "informe": informe, "piloto": piloto, "refutar": refutar, "reconocer": leer_reconocer, "practicar": leer_practica, "convivencia": leer_convivencia, "mantenimiento": leer_mantenimiento}[sys.argv[1]]()
