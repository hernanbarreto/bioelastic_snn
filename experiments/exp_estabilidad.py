"""Batería de estabilidad: la red por defecto de un commit, en todas las áreas, con números.

Se corre completa antes de cada fusión a main. Mide la red tal cual está (no cambia nada) en
un conjunto chico y representativo de cada área, siempre con la partición de VALIDACIÓN
(nunca el test), con 5 semillas, de a un proceso y reanudable con caché por condición
(prueba, modo, semilla).

  python3 -I experiments/exp_estabilidad.py correr  [--modo rapido|completo] [--commit REF]
                                                    [--pruebas a,b] [--semillas 0,1,2,3,4] [--minutos 110]
  python3 -I experiments/exp_estabilidad.py informe [--modo rapido|completo] [--commit REF]
  python3 -I experiments/exp_estabilidad.py comparar SHA_A SHA_B [--modo rapido]
  python3 -I experiments/exp_estabilidad.py listar  [--modo rapido]

Ablación (poda): `correr --ablacion NOMBRE` mide el commit con un mecanismo apagado por un parche
de `experiments/poda.py` (el código del commit no cambia); lo medido queda bajo la etiqueta
<sha12>~NOMBRE, y `comparar SHA SHA~NOMBRE` lo compara con el commit sin parche.

Modos: «rapido» (menos de 2 h con 2 CPU, para cada fusión) y «completo» (para cerrar una
etapa; muchas horas, reanudable). `--commit` es cualquier referencia de git: si es el HEAD de
este árbol sin cambios se mide este árbol; si no, se extraen `bioelastic/` y `experiments/` de
ese commit con `git archive` a ext_data/commits/full_<sha>/ y se miden ésos (el adaptador, este
archivo, es siempre el de este árbol). Cada condición corre en su propio proceso, con
OMP_NUM_THREADS=1 y nice -n 10; lo terminado queda en
results/estabilidad/<sha12>/<modo>/<prueba>/s<semilla>.json y se salta al volver a correr.
`--minutos`: no empieza una condición si su costo estimado pasa ese tiempo (las corridas en
segundo plano se cortan a las 2 h: se encadenan).

Salidas: results/estabilidad_<sha12>.json (los dos modos) y results/estabilidad_<sha12>.md.
`comparar` marca las pruebas que empeoraron más que su ruido entre semillas (pareado por
semilla) y escribe results/estabilidad_cmp_<a>_<b>_<modo>.md.

Criterios de estabilidad por prueba (piso por semilla, desvío máximo entre semillas y deterioro
máximo en las corridas largas): experiments/estabilidad_criterios.json. Sin criterios fijados,
el informe sólo mide.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
COMMITS = ROOT / "ext_data" / "commits"
CRITERIOS = HERE / "estabilidad_criterios.json"
SEMILLAS = (0, 1, 2, 3, 4)
VERSION = 1                         # versión del adaptador: si cambia, lo guardado se rehace
MODOS = ("rapido", "completo")


# ====================================================================== registro de pruebas
@dataclass
class Prueba:
    id: str
    area: str
    que_mide: str
    referencia: str                 # cifra publicada, humana o línea base local, con la fuente
    principal: str                  # métrica principal (las demás se informan igual)
    fn: Callable                    # (semilla, tam) -> dict(metricas, ventanas?, serie?)
    tam: dict                       # modo -> tamaños (sin la clave, la prueba no corre en ese modo)
    menor_es_mejor: tuple = ()      # métricas en las que menos es mejor
    costo_min: dict = field(default_factory=dict)   # modo -> minutos estimados por semilla (para --minutos)
    serie: str = ""                 # qué son las ventanas (para deterioro)


PRUEBAS: list = []


def prueba(**kw):
    def deco(fn):
        PRUEBAS.append(Prueba(fn=fn, **kw))
        return fn
    return deco


def ventanas(hits, w: int) -> list:
    """Acierto medio en ventanas consecutivas de w pasos (la última puede ser más corta si
    tiene al menos la mitad)."""
    out = []
    for i in range(0, len(hits), w):
        b = hits[i:i + w]
        if 2 * len(b) >= w:
            out.append(float(sum(b)) / len(b))
    return out


# ---------------------------------------------------------------------- percepción
def _vision(nombre: str, modelo: str, semilla: int, n_train: int, n_val: int, w: int) -> dict:
    import numpy as np
    import exp_vision as V
    from bioelastic import Cortex
    (Xtr, ytr), (Xva, yva), _ = V.split(nombre, semilla)          # validación: últimas 5 000 de train
    E = V.encoder(nombre)
    net = Cortex(V.sheet_shape(nombre), 10, seed=semilla, **V.CONFIGS[modelo])
    hits = []
    for i in range(n_train):
        hits.append(int(net.step(E(Xtr[i]), int(ytr[i])) == ytr[i]))
    for a in net.areas:
        a._cache = None
    partes = V.parts_accuracy(net, E, Xva[:n_val], yva[:n_val])
    st = net.stats()
    m = dict(val=float(partes["net"]), prequential=float(np.mean(hits)), rasgos=float(st["features"]),
             neuronas=float(st["neurons"]))
    m.update({f"val_{k}": float(v) for k, v in partes.items() if k != "net"})
    return dict(metricas=m, ventanas=ventanas(hits, w))


REF_FASHION = "personas 83.5 % (Zalando, README de Fashion-MNIST); CNN 2 capas con backprop, misma pasada: 88.3 %"
REF_MNIST = "personas 99.8 % (Keysers 2007)"
REF_CIFAR = "personas 95.2 % (CIFAR-10H, Peterson et al. 2019); SoftHebb 80.3 % (Journé et al. 2023, otro protocolo)"


@prueba(id="vision_fashion", area="percepción", que_mide="Fashion-MNIST, red depth2 (V1 + memoria + proyección), "
        "una pasada en línea; exactitud en validación (últimas 5 000 de train)", referencia=REF_FASHION,
        principal="val", serie="acierto prequential por ventana",
        tam=dict(rapido=dict(n=10_000, val=2_000, w=1_000), completo=dict(n=55_000, val=5_000, w=5_000)),
        costo_min=dict(rapido=1.5, completo=7))
def t_vision_fashion(semilla, tam):
    return _vision("fashion", "depth2", semilla, tam["n"], tam["val"], tam["w"])


@prueba(id="vision_mnist", area="percepción", que_mide="MNIST, red depth2, una pasada; validación",
        referencia=REF_MNIST, principal="val", serie="acierto prequential por ventana",
        tam=dict(completo=dict(n=55_000, val=5_000, w=5_000)), costo_min=dict(completo=7))
def t_vision_mnist(semilla, tam):
    return _vision("mnist", "depth2", semilla, tam["n"], tam["val"], tam["w"])


@prueba(id="vision_cifar10_d3", area="percepción", que_mide="CIFAR-10, red depth3 (V1 + V2 no negativo), una pasada; "
        "validación; vigila que V2 no muera (val_local2)", referencia=REF_CIFAR, principal="val",
        serie="acierto prequential por ventana",
        tam=dict(completo=dict(n=45_000, val=5_000, w=5_000)), costo_min=dict(completo=20))
def t_vision_cifar(semilla, tam):
    return _vision("cifar10", "depth3", semilla, tam["n"], tam["val"], tam["w"])


@prueba(id="sin_etiquetas", area="percepción", que_mide="aprendizaje sin etiquetas: la red depth2 de L3 nombra 3 "
        "imágenes por dígito y después observa 2000 sin etiqueta (Cortex.observe: STDP, rasgos nuevos, media de "
        "las lecturas centradas y repaso); exactitud de la decisión en 1000 imágenes de validación (train[:10000], "
        "que no se usa para nada más); `ganancia` = lo que sumó observar respecto de sólo las anclas, y `val_antes` "
        "el orden inverso (observar y después nombrar)",
        referencia="propia: exp_posterior.py orden (proyección 0.577 nombrando antes de observar sin el repaso, "
                   "0.697 con el repaso al observar; README)", principal="val",
        tam=dict(rapido=dict(k=3, obs=2000, val=1000), completo=dict(k=3, obs=2000, val=1000)),
        costo_min=dict(rapido=1.5, completo=1.5))
def t_sin_etiquetas(semilla, tam):
    import copy
    import numpy as np
    import exp_integration as ei
    import exp_posterior as P
    from exp_vision import encoder
    datos = ei.Digitos(10_000)                       # pre = train[:10000]: validación; train[10000:]: anclas y flujo
    E = encoder()
    net0 = ei.Vista(semilla).net
    anclas = P._anclas(datos, semilla, tam["k"])
    ev = np.random.default_rng(12_000 + semilla).choice(len(datos.y["pre"]), size=tam["val"], replace=False)

    def nombrar(net):
        for d, i in anclas:
            net.forward(E(datos.X["train"][i])); net.teach(d)

    def exactitud(net):
        return float(np.mean([net.forward(E(datos.X["pre"][int(i)])) == int(datos.y["pre"][int(i)]) for i in ev]))
    a = copy.deepcopy(net0); nombrar(a)
    c = copy.deepcopy(net0); nombrar(c); P._observar(c, E, datos, semilla, tam["obs"])
    b = net0; P._observar(b, E, datos, semilla, tam["obs"]); nombrar(b)
    va, vc, vb = exactitud(a), exactitud(c), exactitud(b)
    return dict(metricas=dict(val=vc, val_anclas=va, ganancia=vc - va, val_antes=vb,
                              neuronas=float(c.stats()["neurons"])))


# ---------------------------------------------------------------------- memoria y olvido
def _datos_val():
    import exp_consolidation as K
    return K.split_data(K.load_data())["val"]       # 500 imágenes por clase de train como prueba


def _agente_con_hits(spec: str, hits: list):
    """Fábrica de exp_continual.build(spec) que además anota el acierto en línea de cada paso."""
    from exp_continual import build
    fab = build(spec)

    def f(seed):
        ag = fab(seed)
        sup = ag.sup

        def sup2(s, y, sup=sup):
            p = sup(s, y)
            hits.append(int(int(p) == int(y)))
            return p
        ag.sup = sup2
        return ag
    return f


def _escenario(sc: str, semilla: int, w: int, phases=None, drift: dict | None = None) -> dict:
    import exp_consolidation as K
    D = _datos_val()
    hits: list = []
    r = K.run_scenario(sc, K.C2, semilla, D, phases=phases, factory=_agente_con_hits(K.C2, hits))
    fases = phases or K.SCENARIOS[sc]
    ini = sum(p[1] for p in fases[:-1])
    if drift is not None:
        row = K.drift_row(K.C2, semilla, r, **drift)
        keys = ("full_swapped_mid", "full_swapped_end", "full_kept_end", "full_kept_drop")
    else:
        row = K.scenario_row(sc, K.C2, semilla, r, phases)
        keys = ("all", "old", "new", "min", "drop", "slow_all", "fast_all")
    m = {k: float(row[k]) for k in keys if k in row and isinstance(row[k], (int, float))}
    m["neuronas"] = float(r["stats"]["neurons"])
    vieja = [float(sum(h[2]["full"][c] for c in fases[0][0]) / len(fases[0][0])) for h in r["hist"]]
    return dict(metricas=m, ventanas=ventanas(hits[ini:], w), extra=dict(viejas_por_evaluacion=vieja))


REF_CD = ("línea base local con los mismos bytes: ER-ACE (README, ronda continuo 2: 0.784 en clases parecidas); "
          "validación de main en f11val: CD todas 0.835-0.855")


@prueba(id="olvido_CD", area="memoria y olvido", que_mide="clases parecidas: prendas C (3000 pasos) y después D "
        "(3000); exactitud final en las 8 (all) y en las viejas (old); red c2 por defecto, validación",
        referencia=REF_CD, principal="all", serie="acierto en línea en la fase D, ventanas de 500",
        tam=dict(rapido=dict(w=500), completo=dict(w=500)), costo_min=dict(rapido=1.2, completo=1.2),
        menor_es_mejor=("drop",))
def t_cd(semilla, tam):
    return _escenario("CD", semilla, tam["w"])


@prueba(id="olvido_chainF", area="memoria y olvido", que_mide="cadena de 5 prendas de a una (1200 pasos cada una); "
        "exactitud final y de la primera (old)", referencia="ER-ACE local 0.790 en chainF viejo (README, test); "
        "main f11val: old 0.69-0.76", principal="all", serie="acierto en línea en la última fase, ventanas de 200",
        tam=dict(rapido=dict(w=200), completo=dict(w=200)), costo_min=dict(rapido=1.3, completo=1.3),
        menor_es_mejor=("drop",))
def t_chain(semilla, tam):
    return _escenario("chainF", semilla, tam["w"])


@prueba(id="olvido_cambio_etiqueta", area="memoria y olvido", que_mide="cambio de etiqueta 10<->12 después de "
        "3000 pasos; exactitud con la etiqueta nueva a los 200 pasos y al final, y vecinos intactos",
        referencia="main f11val (validación): 0.88-0.915 al final; con escritura sólo ante error, 0.68-0.78",
        principal="full_swapped_end", serie="acierto en línea después del cambio, ventanas de 250",
        tam=dict(completo=dict(w=250)), costo_min=dict(completo=1.2), menor_es_mejor=("full_kept_drop",))
def t_swap(semilla, tam):
    import exp_consolidation as K
    return _escenario("drift", semilla, tam["w"], phases=K.DRIFT, drift={})


@prueba(id="olvido_renombre", area="memoria y olvido", que_mide="renombre 10->18 (una clase conocida toma un "
        "nombre nuevo); exactitud con el nombre nuevo al final", referencia="main f11val: 0.90-0.94",
        principal="full_swapped_end", serie="acierto en línea después del renombre, ventanas de 250",
        tam=dict(completo=dict(w=250)), costo_min=dict(completo=1.2), menor_es_mejor=("full_kept_drop",))
def t_rename(semilla, tam):
    import exp_consolidation as K
    return _escenario("rename", semilla, tam["w"], phases=K.RENAME,
                      drift=dict(changed=(10,), kept=(11, 12, 13), scenario="rename10_18"))


@prueba(id="split_fashion", area="memoria y olvido", que_mide="Split-Fashion por clases, 5 tareas, una pasada; "
        "exactitud final sobre las 10 clases (validación) y olvido medio",
        referencia="ER-ACE local con los mismos bytes 84.3 %, ER 85.2 % (README, test); van de Ven et al. 2022 para "
        "Split-MNIST", principal="acc", tam=dict(completo=dict()), costo_min=dict(completo=10),
        menor_es_mejor=("forgetting",))
def t_split_fashion(semilla, tam):
    import exp_consolidation as K
    row = K.split_run("fashion", K.C2, semilla, _datos_val())
    keys = ("acc", "forgetting", "slow_acc", "fast_acc", "task1", "task2", "task3", "task4", "task5")
    return dict(metricas={k: float(row[k]) for k in keys if k in row})


@prueba(id="split_cifar10_M200", area="memoria y olvido", que_mide="Split-CIFAR-10 por clases (5 tareas de 2), una "
        "pasada, almacén de 200 imágenes; exactitud final (validación: el 10 % final de train por clase) y olvido",
        referencia="ER-ACE 42.6 ± 0.7 %, ER 26.7 ± 1.0 % con M=200 (Caccia et al. 2022, tabla 1, ResNet-18 con "
                   "backprop); README/continuo5: la red 0.30-0.31 en test", principal="acc",
        tam=dict(completo=dict()), costo_min=dict(completo=10), menor_es_mejor=("forgetting",))
def t_split_cifar(semilla, tam):
    import exp_split_cifar as S
    row = S.split_run("cifar10", S.with_mem("c2", 200), semilla, "val")
    keys = ("acc", "forgetting", "learn_acc", "slow_acc", "fast_acc")
    return dict(metricas={k: float(row[k]) for k in keys if k in row and isinstance(row[k], (int, float))})


@prueba(id="flujo_continuo", area="memoria y olvido", que_mide="flujo no estacionario de exp_continual a escala "
        "0.1 (20 000 pasos: dígitos, prendas, rotaciones, sin etiqueta, recompensa); evaluación sobre la "
        "validación", referencia="README: 89.9 ± 0.8 % final a escala 1 (MLP + replay 85.7, SLDA 78.8)",
        principal="final_clean_known", serie="acierto en línea, ventanas de 1000 pasos",
        tam=dict(completo=dict(escala=0.1, n_eval=30, w=1000)), costo_min=dict(completo=5),
        menor_es_mejor=("forget_clean",))
def t_flujo(semilla, tam):
    import exp_consolidation as K
    from exp_continual import metrics, run
    r = run(K.C2, semilla, tam["escala"], tam["n_eval"], _datos_val())
    mm = metrics(r)
    keys = ("final_clean_known", "forget_clean", "final_rot90", "final_occlude", "savings")
    return dict(metricas={k: float(mm[k]) for k in keys if k in mm and isinstance(mm[k], (int, float))},
                ventanas=ventanas(r["hits"], tam["w"]))


# ---------------------------------------------------------------------- anclas y símbolos (L3)
@prueba(id="anclas_L3_k3", area="anclas y símbolos", que_mide="L3: suma de 3 cifras con la regla DESCONOCIDA, "
        "3 imágenes nombradas por dígito, percepción y regla aprendidas juntas; exacta n=3 en validación "
        "(train[:10000], que L3 no usa)", referencia="README: 0.841 en validación (3 semillas, 8000 episodios), "
        "0.887 en test; DeepProbLog/A-NeSI no tienen la regla desconocida (sin cifra publicada equivalente)",
        principal="exacta_n3", serie="pureza de la percepción en validación cada 500 episodios",
        tam=dict(rapido=dict(ep=3000), completo=dict(ep=8000)), costo_min=dict(rapido=3, completo=8))
def t_l3(semilla, tam):
    import exp_posterior as P
    P.SPLIT[0] = "pre"                                # validación: train[:n_pre], que L3 no usa
    P.TAM["completa"]["ep"] = int(tam["ep"])          # fase_l3 reconoce TAM["completa"] por identidad
    filas: list = []
    P.fase_l3(semilla, P.TAM["completa"], lambda *r: filas.append(r), "red2_k3")
    v = {r[2]: r[3] for r in filas}
    m = dict(exacta_n3=v["exacta n=3 (test)"], columna_n3=v["columna n=3 (test)"], exacta_n1=v["exacta n=1 (test)"],
             pureza=v["pureza percepción (test)"], regla_con_oraculo=v["Thinker con código-oráculo: exacta n=3"])
    serie = [float(r[3]) for r in filas if str(r[2]).startswith("curva pureza ep=")]
    return dict(metricas={k: float(x) for k, x in m.items()}, ventanas=serie,
                extra=dict(nota="las métricas «(test)» de exp_posterior son de validación con SPLIT='pre'"))


# ---------------------------------------------------------------------- sumas con imágenes
def _suma(semilla: int, pares: int, cada: int) -> dict:
    import exp_mnist_addition as A
    filas: list = []
    A.correr(getattr(A, "DEFECTO", "fiab"), semilla, pares, False, lambda *r: filas.append(r), {}, cada=cada)
    v = {r[2]: r[3] for r in filas}
    m = dict(suma=v["exactitud suma (validación)"], digito=v["exactitud dígito (validación)"],
             auroc_digito=v["AUROC error dígito (validación): 1-confianza"], ece_digito=v["ECE dígito (validación)"])
    serie = [float(r[3]) for r in filas if str(r[2]).startswith("curva suma prequential par=")]
    return dict(metricas={k: float(x) for k, x in m.items()}, ventanas=serie)


@prueba(id="suma_mnist_3000", area="sumas con imágenes", que_mide="MNIST-addition con la regla conocida y 3000 "
        "pares (el régimen donde sin la compuerta de fiabilidad caen 4 de 8 semillas); suma y dígito en "
        "validación (train[55000:])", referencia="DeepProbLog con 3000 pares: 92.2 ± 1.6 % (Manhaeve et al. 2018, "
        "otro protocolo); README: 93.8 ± 0.6 % en test con la compuerta", principal="suma",
        serie="suma prequential cada 500 pares", menor_es_mejor=("ece_digito",),
        tam=dict(rapido=dict(pares=3000, cada=500)), costo_min=dict(rapido=1.3))
def t_suma3000(semilla, tam):
    return _suma(semilla, tam["pares"], tam["cada"])


@prueba(id="suma_mnist_27500", area="sumas con imágenes", que_mide="MNIST-addition, 27 500 pares, una pasada; "
        "validación", referencia="DeepProbLog 97.2 ± 0.5, A-NeSI 97.66, DeepStochLog 97.9 (tabla 1 de A-NeSI, "
        "30 000 pares con backprop)", principal="suma", serie="suma prequential cada 2500 pares",
        menor_es_mejor=("ece_digito",), tam=dict(completo=dict(pares=27_500, cada=2_500)), costo_min=dict(completo=10))
def t_suma27500(semilla, tam):
    return _suma(semilla, tam["pares"], tam["cada"])


@prueba(id="suma_mnist_N2", area="sumas con imágenes", que_mide="MNIST-addition con números de 2 cifras, una "
        "pasada (13 750 ejemplos); validación", referencia="A-NeSI 95.96 ± 0.38 (100 épocas con backprop), "
        "DeepStochLog 96.4; README: validación 95.0 %", principal="suma", serie="suma prequential cada 500 ejemplos",
        tam=dict(completo=dict()), costo_min=dict(completo=10))
def t_suma_n2(semilla, tam):
    import exp_mnist_addition as A
    filas: list = []
    A.correr_n(getattr(A, "DEFECTO", "fiab"), semilla, 2, False, lambda *r: filas.append(r), {})
    v = {r[2]: r[3] for r in filas}
    serie = [float(r[3]) for r in filas if str(r[2]).startswith("N=2 curva suma prequential")]
    return dict(metricas=dict(suma=float(v["N=2 exactitud suma (validación)"]),
                              digito=float(v["N=2 exactitud dígito (validación)"])), ventanas=serie)


# ---------------------------------------------------------------------- razonamiento del Thinker
def _matriz(plan: str, semilla: int, n: int) -> dict:
    import numpy as np
    import exp_unica as U
    out, ms = U.correr({}, plan, [semilla], n)          # {}: el Thinker por defecto, Thinker()
    m = {k: float(v[0]) for k, v in out.items()}
    vals = list(m.values())
    m = dict({"peor": float(min(vals)), "media": float(np.mean(vals)), "casos_bajo_0.95": float(sum(x < 0.95 for x in vals)),
              "ms_por_episodio": float(ms)}, **{f"caso {k}": x for k, x in m.items()})
    return dict(metricas=m)


REF_MATRIZ = ("propia (sin referencia externa): orquesta3, «todo» encendido, daba 1.00 en los 12 casos con las semillas "
              "0-5 en inverso y 0-2 en mezclada y bloques (results/orq3_b.parts.json)")
for _plan, _rap in (("inverso", True), ("mezclada", True), ("bloques", False)):
    def _f(semilla, tam, _plan=_plan):
        return _matriz(_plan, semilla, tam["n"])
    PRUEBAS.append(Prueba(
        id=f"thinker_matriz_{_plan}", area="razonamiento (Thinker)",
        que_mide=f"C0-C6 multitarea ({_plan}), casos nunca vistos, todo congelado; peor caso de los 12", referencia=REF_MATRIZ,
        principal="peor", fn=_f, menor_es_mejor=("casos_bajo_0.95", "ms_por_episodio"),
        tam=(dict(rapido=dict(n=3000), completo=dict(n=3000)) if _rap else dict(completo=dict(n=3000))),
        costo_min=dict(rapido=1.0, completo=1.0)))


@prueba(id="thinker_bateria", area="razonamiento (Thinker)", que_mide="batería del Thinker con la configuración "
        "por defecto: inferencia transitiva de 6 (BD, BE, CE) y de 7 (fase 3), reversión serial (errores hasta el "
        "criterio)", referencia="transitiva 6: personas 0.743 (Siemann y Delius 1996); transitiva 7 y reversión: "
        "guardas propias (README: 0.961 y 4.0 errores)", principal="transitiva_7",
        menor_es_mejor=("reversion_errores",), tam=dict(rapido=dict(), completo=dict()),
        costo_min=dict(rapido=0.1, completo=0.1))
def t_thinker_bateria(semilla, tam):
    from battery import inferencia as I, reversion as R
    r6 = I.correr_6(semilla, config={}); r7 = I.correr_7(semilla, config={}); rv = R.correr_serial(semilla, config={})
    return dict(metricas=dict(transitiva_6=float(r6["puntaje"]), transitiva_7=float(r7["puntaje"]),
                              reversion_errores=float(rv["puntaje"])))


@prueba(id="harlow", area="razonamiento (Thinker)", que_mide="guarda de regresión: aprender a aprender (problemas "
        "de Harlow con símbolos nunca vistos, 32 preliminares de 50 ensayos y 400 de 6); acierto en el ensayo 2 de "
        "los problemas 101-200 (azar 0.5; sin aprender a aprender, 0)",
        referencia="guarda propia, no comparación animal: 0.72-0.82 hasta 2580101^, 0.0 desde 2580101 (Thinker() sin "
                   "compuerta; results/poda/harlow_biseccion.json); monos rhesus 0.82 en 33-132 (Harlow 1950)",
        principal="ensayo2_101a200", tam=dict(completo=dict()), costo_min=dict(completo=1.0))
def t_harlow(semilla, tam):
    from battery import harlow as H
    r = H.correr(semilla)
    return dict(metricas={k: float(v) for k, v in r["medidas"].items() if isinstance(v, (int, float))},
                ventanas=[float(x) for x in r["medidas"].get("curva_ensayo2_por25", [])])


# ---------------------------------------------------------------------- composición
@prueba(id="mini_scan", area="composición", que_mide="mini-SCAN (gramática de juguete propia, 30 % de 300 comandos, "
        "15 pasadas); exacta congelada en la primera mitad de los no vistos (la segunda no se mira)",
        referencia="propia: README 0.998 ± 0.002 en no vistos con la red única", principal="val",
        tam=dict(rapido=dict(), completo=dict()), costo_min=dict(rapido=0.5, completo=0.5))
def t_mini(semilla, tam):
    import exp_composicion as C
    r = C.mini_run(semilla, conf=C.ucfg())
    return dict(metricas=dict(val=float(r["val"]), train=float(r["train"]), ms_simbolo=float(r["cpu_ms_per_symbol"])))


@prueba(id="scan_p1", area="composición", que_mide="P1: SCAN al 8 % con el léxico dado y sólo imitación de la "
        "trayectoria (techo del control); exacta en la validación (10 % del train)",
        referencia="seq2seq de Lake y Baroni 2018 con 8 %: ~0.99 en test (otro protocolo); README: 0.443 / 0.647 / "
                   "0.455 con 3 pasadas", principal="val", serie="exacta en validación por pasada",
        tam=dict(rapido=dict(pasadas=2), completo=dict(pasadas=3)), costo_min=dict(rapido=4.7, completo=7.5))
def t_p1(semilla, tam):
    import exp_composicion as C
    r = C.scan_serial_run(8, semilla, C.ucfg(imitate=3.0, td_actor=False), passes=tam["pasadas"], n_seen=100,
                          val=True, curve_every=1, lexicon=C.SCAN_LEXICON)
    m = dict(val=float(r["val"]["exact"]), vistos=float(r["seen"]["exact"]), token=float(r["val"]["token"]),
             sin_fin=float(r["val"]["no_fin"]), lexico_ok=float(r["lexicon_ok"]))
    m.update({f"val {k}": float(v[0]) for k, v in r["val"]["by"].items() if k.startswith("largo")})
    serie = [float(v) for _, v, _ in r["curve"]] + [m["val"]]
    return dict(metricas=m, ventanas=serie)


@prueba(id="mlc", area="composición", que_mide="MLC (Lake y Baroni 2023): instrucciones con pocos ejemplos, "
        "meta-entrenamiento en línea; exacta en 30 episodios nuevos de validación (el episodio de las personas no "
        "se toca)", referencia="personas 0.807, MLC muestreando 0.824 (README de brendenlake/MLC @ 34837cc; "
        "otro conjunto); README: validación 0.587 ± 0.036 con 300 episodios", principal="val",
        serie="exacta en línea, ventanas de 20 episodios", tam=dict(rapido=dict(n=100), completo=dict(n=300)),
        costo_min=dict(rapido=2.3, completo=7))
def t_mlc(semilla, tam):
    import numpy as np
    import exp_composicion as C
    online: list = []
    orig = C.mlc_serial_episode

    def ep(net, sup, qry, V, learn, *a, **kw):
        res = orig(net, sup, qry, V, learn, *a, **kw)
        if learn:
            online.append(float(np.mean([o == g for _, o, g in res])))
        return res
    C.mlc_serial_episode = ep
    try:
        r = C.mlc_serial_run(semilla, tam["n"], conf=C.ucfg(), test=False)
    finally:
        C.mlc_serial_episode = orig
    w = 20
    serie = [float(np.mean(online[i:i + w])) for i in range(0, len(online) - w + 1, w)]
    return dict(metricas=dict(val=float(r["val"]), en_linea_final=float(r["online_last"])), ventanas=serie)


# ---------------------------------------------------------------------- lenguaje
@prueba(id="texto", area="lenguaje", que_mide="predicción del próximo byte en habla dirigida a niños (AO-CHILDES), "
        "una pasada en línea por las emisiones en el orden de la semilla; bits por byte en el tramo fijo de "
        "validación (nunca el de prueba) y brecha con Kneser-Ney de bytes con los mismos datos",
        referencia="línea base local Kneser-Ney (orden elegido en el mismo tramo de validación), mismos bytes; "
                   "README: brecha 1.57-1.86 bits/byte (criterio F)", principal="bits",
        serie="acierto del próximo byte en línea, ventanas de 10 000 bytes (20 000 en el completo)",
        menor_es_mejor=("bits", "brecha_kn", "bits_kn"),
        tam=dict(rapido=dict(n=200_000, val=20_000, w=10_000), completo=dict(n=600_000, val=60_000, w=20_000)),
        costo_min=dict(rapido=2.2, completo=7))
def t_texto(semilla, tam):
    import numpy as np
    from battery import lenguaje as L, lenguaje_escala as LE
    from bioelastic import BioElasticNet, TextEncoder
    datos = TextEncoder()(LE.datos_barajados(semilla, tam["n"]))
    val = LE.tramos_fijos()["validacion"][:tam["val"]]
    net = BioElasticNet(256, 256, seed=semilla, **json.loads(json.dumps(L.CFG)))
    hits = []
    for t in range(len(datos) - 1):
        hits.append(int(net.forward(int(datos[t])) == datos[t + 1])); net.teach(int(datos[t + 1]))
    bits, acierto, _ = L.bits_red(net, val)
    kb = L.KneserNey(8, 256).entrenar([bytes(datos)])
    hk = {}
    for K in range(1, 9):
        kb.orden(K)
        hk[K] = -kb.secuencia(val) / max(1, len(val) - 1) / np.log(2)
    kmin = min(hk, key=hk.get)
    return dict(metricas=dict(bits=float(bits), acierto_byte=float(acierto), bits_kn=float(hk[kmin]),
                              brecha_kn=float(bits - hk[kmin]), orden_kn=float(kmin),
                              neuronas=float(net.stats()["neurons"])),
                ventanas=ventanas(hits, tam["w"]))


# ====================================================================== versión medida
def _git(*args, cwd=ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def preparar(ref: str) -> dict:
    """La raíz desde la que se importan `bioelastic` y `experiments` del commit `ref`
    (`ref~ablacion`: el mismo commit con un mecanismo apagado por `experiments/poda.py`)."""
    if "~" in ref and ref.rsplit("~", 1)[1] and not ref.rsplit("~", 1)[1].isdigit():
        ref, abl = ref.rsplit("~", 1)
        info = preparar(ref)
        return dict(info, etiqueta=f"{info['etiqueta']}~{abl}", ablacion=abl)
    sha = _git("rev-parse", "--verify", f"{ref}^{{commit}}")
    head = _git("rev-parse", "HEAD")
    if sha == head:
        sucio = bool(_git("status", "--porcelain", "--", "bioelastic", "experiments"))
        return dict(sha=sha, etiqueta=sha[:12] + ("+sucio" if sucio else ""), raiz=str(ROOT), sucio=sucio)
    raiz = COMMITS / f"full_{sha}"
    if not (raiz / "bioelastic" / "__init__.py").exists():
        tmp = COMMITS / f"full_{sha}.tmp"
        subprocess.run(["rm", "-rf", str(tmp)], check=True)
        tmp.mkdir(parents=True)
        arch = subprocess.run(["git", "archive", sha, "bioelastic", "experiments"], cwd=ROOT, check=True,
                              capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=arch, check=True)
        for d in ("data", "ext_data"):                  # los datos son los de este árbol
            (tmp / d).symlink_to((ROOT / d).resolve())
        (tmp / "results").mkdir()
        tmp.rename(raiz)
    return dict(sha=sha, etiqueta=sha[:12], raiz=str(raiz), sucio=False)


def ruta(etiqueta: str, modo: str, pid: str, semilla: int) -> Path:
    return RESULTS / "estabilidad" / etiqueta / modo / pid / f"s{int(semilla)}.json"


def cargar(etiqueta, modo, pid, semilla) -> dict | None:
    p = ruta(etiqueta, modo, pid, semilla)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return d if d.get("version") == VERSION else None


def _por_id() -> dict:
    return {p.id: p for p in PRUEBAS}


def elegidas(modo: str, spec: str = "") -> list:
    ps = [p for p in PRUEBAS if modo in p.tam]
    if spec:
        ids = [x.strip() for x in spec.split(",") if x.strip()]
        faltan = [i for i in ids if i not in _por_id()]
        if faltan:
            raise SystemExit(f"pruebas desconocidas: {faltan}")
        ps = [p for p in ps if p.id in ids]
    return ps


# ====================================================================== una condición (proceso hijo)
def uno(a) -> int:
    raiz = Path(a.raiz)
    sys.path[:0] = [str(raiz / "experiments"), str(raiz)]
    import numpy as np
    p = _por_id()[a.prueba]
    tam = p.tam[a.modo]
    if getattr(a, "ablacion", ""):                       # el parche es el de este árbol (el adaptador)
        import importlib.util
        spec = importlib.util.spec_from_file_location("poda", HERE / "poda.py")
        poda = importlib.util.module_from_spec(spec); spec.loader.exec_module(poda)
        poda.aplicar(a.ablacion)
    t0 = time.time(); c0 = time.process_time()
    r = p.fn(int(a.semilla), dict(tam))
    seg = time.time() - t0
    import bioelastic
    if not Path(bioelastic.__file__).resolve().is_relative_to(raiz.resolve()):
        raise RuntimeError(f"bioelastic se importó desde {bioelastic.__file__}, no desde {raiz}")
    d = dict(version=VERSION, prueba=p.id, modo=a.modo, semilla=int(a.semilla), commit=a.etiqueta, tam=tam,
             ablacion=getattr(a, "ablacion", "") or None,
             metricas={k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v))
                       for k, v in r["metricas"].items()},
             ventanas=[float(x) for x in r.get("ventanas", [])], extra=r.get("extra", {}),
             segundos=seg, cpu_segundos=time.process_time() - c0, fecha=time.strftime("%Y-%m-%d %H:%M:%S"),
             python=platform.python_version(), numpy=np.__version__, particion="validación")
    out = ruta(a.etiqueta, a.modo, p.id, a.semilla)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"[{p.id} s{a.semilla}] {p.principal}={d['metricas'].get(p.principal)} ({seg / 60:.1f} min)", flush=True)
    return 0


# ====================================================================== corrida
def costo_estimado(p, modo, etiqueta) -> float:
    """Minutos por semilla: lo medido en esta corrida (media), o lo estimado en la prueba."""
    hechos = [c["segundos"] / 60 for s in SEMILLAS if (c := cargar(etiqueta, modo, p.id, s))]
    return float(sum(hechos) / len(hechos)) if hechos else float(p.costo_min.get(modo, 5.0))


def correr(a) -> int:
    info = preparar(a.commit + (f"~{a.ablacion}" if a.ablacion else ""))
    if info["sucio"] and not a.sucio:
        raise SystemExit("el árbol tiene cambios sin commitear en bioelastic/ o experiments/ (usar --sucio para medirlo)")
    semillas = [int(s) for s in a.semillas.split(",")] if a.semillas else list(SEMILLAS)
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    pendientes = 0; fallas = []
    print(f"estabilidad {a.modo} sobre {info['etiqueta']} ({info['raiz']})", flush=True)
    for p in elegidas(a.modo, a.pruebas):
        for s in semillas:
            if cargar(info["etiqueta"], a.modo, p.id, s) is not None:
                continue
            est = costo_estimado(p, a.modo, info["etiqueta"])
            if a.minutos is not None and (time.time() - t0) / 60 + est * 1.15 > a.minutos:
                pendientes += 1
                continue
            cmd = ["nice", "-n", "10", sys.executable, "-I", str(Path(__file__).resolve()), "_uno", "--prueba", p.id,
                   "--modo", a.modo, "--semilla", str(s), "--raiz", info["raiz"], "--etiqueta", info["etiqueta"]]
            if a.ablacion:
                cmd += ["--ablacion", a.ablacion]
            print(f"  {time.strftime('%H:%M:%S')} {p.id} s{s} (estimado {est:.1f} min)", flush=True)
            rc = subprocess.run(cmd, cwd="/tmp", env=env).returncode
            if rc != 0:
                fallas.append(f"{p.id} s{s} (rc={rc})")
    informe_cmd(argparse.Namespace(commit=a.commit + (f"~{a.ablacion}" if a.ablacion else ""), modo=a.modo,
                                   quiet=bool(a.ablacion)))
    if fallas:
        print("FALLARON:", ", ".join(fallas), flush=True)
    print(f"pendientes por tiempo: {pendientes}" if pendientes else "completo", flush=True)
    return 1 if fallas else 0


# ====================================================================== agregados
def media_desvio(v: list) -> tuple:
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd


def deterioro(serie: list, menor_es_mejor: bool = False) -> float | None:
    """Cuánto cayó la última ventana respecto de la mejor (≥ 0; 0 = la última es la mejor)."""
    if len(serie) < 2:
        return None
    if menor_es_mejor:
        return float(serie[-1] - min(serie))
    return float(max(serie) - serie[-1])


def agregar(p, crudos: list) -> dict:
    """Por métrica: media, desvío (n-1), mínimo y máximo por semilla, el valor de cada semilla; ventanas
    finales y deterioro por semilla; costo."""
    mets = {}
    nombres = list(dict.fromkeys(k for c in crudos for k in c["metricas"]))
    for k in nombres:
        vals = [c["metricas"].get(k) for c in crudos]
        ok = [x for x in vals if x is not None]
        m, sd = media_desvio(ok)
        mets[k] = dict(media=m, desvio=sd, min=min(ok) if ok else None, max=max(ok) if ok else None,
                       por_semilla={str(c["semilla"]): c["metricas"].get(k) for c in crudos},
                       menor_es_mejor=k in p.menor_es_mejor)
    ven = {}
    if any(c.get("ventanas") for c in crudos):                # todas las series son «más es mejor»
        dets = {str(c["semilla"]): deterioro(c["ventanas"]) for c in crudos}
        finales = {str(c["semilla"]): (c["ventanas"][-1] if c["ventanas"] else None) for c in crudos}
        dd = [x for x in dets.values() if x is not None]
        ven = dict(que=p.serie, finales=finales, deterioro=dets,
                   deterioro_max=max(dd) if dd else None, deterioro_media=(sum(dd) / len(dd)) if dd else None,
                   ultimas3={str(c["semilla"]): c["ventanas"][-3:] for c in crudos})
    seg = [c["segundos"] for c in crudos]
    return dict(id=p.id, area=p.area, que_mide=p.que_mide, referencia=p.referencia, principal=p.principal,
                semillas=[c["semilla"] for c in crudos], metricas=mets, ventanas=ven,
                costo=dict(min_por_semilla=sum(seg) / len(seg) / 60, min_total=sum(seg) / 60), particion="validación")


def criterios() -> dict:
    return json.loads(CRITERIOS.read_text()) if CRITERIOS.exists() else {}


def veredicto(fila: dict, crit: dict | None) -> dict:
    """Aplica los criterios fijados de una prueba: piso por semilla (métrica principal u otras),
    desvío máximo entre semillas y deterioro máximo en la corrida larga. Sin criterios: None."""
    if not crit:
        return dict(estable=None, fallas=[])
    fallas = []
    for met, piso in crit.get("piso", {}).items():
        d = fila["metricas"].get(met)
        if d is None:
            continue
        menor = d["menor_es_mejor"]
        for s, v in d["por_semilla"].items():
            if v is None or (v > piso if menor else v < piso):
                fallas.append(f"{met} s{s} = {v if v is None else round(v, 4)} {'>' if menor else '<'} {piso}")
    for met, tope in crit.get("desvio_max", {}).items():
        d = fila["metricas"].get(met)
        if d and d["desvio"] is not None and d["desvio"] > tope:
            fallas.append(f"desvío de {met} = {d['desvio']:.4f} > {tope}")
    tope = crit.get("deterioro_max")
    if tope is not None and fila["ventanas"].get("deterioro_max") is not None and fila["ventanas"]["deterioro_max"] > tope:
        peor = max(fila["ventanas"]["deterioro"].items(), key=lambda kv: kv[1] or 0)
        fallas.append(f"deterioro s{peor[0]} = {peor[1]:.4f} > {tope}")
    return dict(estable=not fallas, fallas=fallas)


def informe(etiqueta: str, modo: str) -> dict:
    filas = []
    crit = criterios().get(modo, {})
    for p in elegidas(modo):
        crudos = [c for s in SEMILLAS if (c := cargar(etiqueta, modo, p.id, s))]
        if not crudos:
            continue
        f = agregar(p, crudos)
        f["veredicto"] = veredicto(f, crit.get(p.id))
        filas.append(f)
    faltan = [p.id for p in elegidas(modo) if p.id not in {f["id"] for f in filas}]
    incompletas = [f["id"] for f in filas if len(f["semillas"]) < len(SEMILLAS)]
    return dict(commit=etiqueta, modo=modo, fecha=time.strftime("%Y-%m-%d %H:%M:%S"), particion="validación",
                semillas=list(SEMILLAS), pruebas=filas,
                criterios=(f"{CRITERIOS.name} ({criterios().get('estado', 'sin estado')})" if crit else None),
                faltan=faltan, incompletas=incompletas,
                costo_total_min=sum(f["costo"]["min_total"] for f in filas))


def _fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def tabla_md(inf: dict) -> str:
    L = [f"### Modo {inf['modo']} — {inf['commit']} ({inf['fecha']}, validación, semillas "
         f"{','.join(map(str, inf['semillas']))})", "",
         "| Área | Prueba | Métrica | Media ± desvío | Peor semilla | Ventana final | Deterioro máx. | "
         "Min/semilla | Estable |", "|---|---|---|---|---|---|---|---|---|"]
    for f in inf["pruebas"]:
        d = f["metricas"][f["principal"]]
        v = f["ventanas"]
        fin = [x for x in v.get("finales", {}).values() if x is not None]
        est = f["veredicto"]["estable"]
        est = "—" if est is None else ("sí" if est else "**NO**")
        peor = d["max"] if d["menor_es_mejor"] else d["min"]
        L.append(f"| {f['area']} | {f['id']} (n={len(f['semillas'])}) | {f['principal']}"
                 f"{' (menos es mejor)' if d['menor_es_mejor'] else ''} | {_fmt(d['media'])} ± {_fmt(d['desvio'])} | "
                 f"{_fmt(peor)} | {_fmt(sum(fin) / len(fin)) if fin else '—'} | {_fmt(v.get('deterioro_max'))} | "
                 f"{f['costo']['min_por_semilla']:.1f} | {est} |")
    L.append("")
    L.append(f"Costo total medido: {inf['costo_total_min']:.0f} min (un proceso, 2 CPU). "
             f"Criterios: {inf.get('criterios') or 'sin fijar (sólo se mide)'}.")
    if inf["faltan"] or inf["incompletas"]:
        L.append(f"Sin correr: {', '.join(inf['faltan']) or '—'}. Incompletas: {', '.join(inf['incompletas']) or '—'}.")
    fallas = [(f["id"], x) for f in inf["pruebas"] for x in f["veredicto"]["fallas"]]
    if fallas:
        L += ["", "No estable:"] + [f"- {i}: {x}" for i, x in fallas]
    L.append("")
    L.append("Otras métricas (media ± desvío; mín.–máx.):")
    for f in inf["pruebas"]:
        otras = [f"{k} {_fmt(d['media'])} ± {_fmt(d['desvio'])} ({_fmt(d['min'])}–{_fmt(d['max'])})"
                 for k, d in f["metricas"].items() if k != f["principal"]]
        if otras:
            L.append(f"- {f['id']}: " + "; ".join(otras))
    return "\n".join(L) + "\n"


def informe_cmd(a) -> int:
    info = preparar(a.commit)
    et = info["etiqueta"]
    if info.get("ablacion"):                         # (las ablaciones las resume experiments/poda.py)
        if not getattr(a, "quiet", False):
            for m in ([a.modo] if a.modo else list(MODOS)):
                inf = informe(et, m)
                if inf["pruebas"]:
                    print(tabla_md(inf))
        return 0
    salida = RESULTS / f"estabilidad_{et}.json"
    todo = json.loads(salida.read_text()) if salida.exists() else dict(commit=et, sha=info["sha"], modos={})
    modos = [a.modo] if a.modo else list(MODOS)
    for m in modos:
        inf = informe(et, m)
        if inf["pruebas"]:
            todo["modos"][m] = inf
    salida.write_text(json.dumps(todo, ensure_ascii=False, indent=1) + "\n")
    md = [f"# Batería de estabilidad — {et}", "",
          "Generado por `experiments/exp_estabilidad.py`; partición de validación, nunca test.", ""]
    for m in MODOS:
        if m in todo["modos"]:
            md.append(tabla_md(todo["modos"][m]))
    (RESULTS / f"estabilidad_{et}.md").write_text("\n".join(md))
    if not getattr(a, "quiet", False):
        for m in modos:
            if m in todo["modos"]:
                print(tabla_md(todo["modos"][m]))
    return 0


# ====================================================================== comparar dos commits
ALFA = 0.05                         # nivel de la McNemar exacta unilateral de los cruces (README 5.2)


def mcnemar_unilateral(b: int, c: int) -> float:
    """p de la McNemar exacta unilateral: P(X >= b) con X ~ Binomial(b + c, 1/2). b = pares que pasan
    en A y cruzan en B; c = los que cruzan en A y pasan en B. Sin pares discordantes, 1."""
    n = b + c
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n)


def cruces_pareados(va: list, vb: list, falla) -> dict:
    """Cruces de un piso (o «no resuelve») pareados por semilla: cuántas semillas fallan en A y en B,
    los pares discordantes y si B empeora (más cruces que A y McNemar unilateral p < ALFA)."""
    fa = [bool(falla(x)) for x in va]
    fb = [bool(falla(x)) for x in vb]
    b = sum(1 for x, y in zip(fa, fb) if not x and y)
    c = sum(1 for x, y in zip(fa, fb) if x and not y)
    p = mcnemar_unilateral(b, c)
    return dict(en_a=sum(fa), en_b=sum(fb), b=b, c=c, p=p, empeora=b > c and p < ALFA)


def comparar(inf_a: dict, inf_b: dict, k: float = 1.0, piso: float = 1e-6, crit: dict | None = None) -> list:
    """Para cada prueba y métrica común: diferencia pareada por semilla (b - a, en el sentido de
    «peor») y ruido entre semillas = el desvío de A, la referencia (no el mayor de los dos: una
    semilla que colapsa en B inflaba su propio ruido y escondía el colapso; poda, emit_credit).
    Regla simétrica (README 5.2). Empeoró si (a) la caída media pasa k veces el ruido (y un piso
    numérico, para las pruebas deterministas, cuyo ruido es 0), o (b) las semillas bajo su piso
    de estabilidad (`crit`: {prueba: {"piso": {métrica: valor}}}) son más en B que en A y la
    McNemar exacta unilateral sobre los pares discordantes da p < ALFA (`cruces_pareados`), o (c)
    lo mismo con el criterio binario de resolución (`crit`: {prueba: {"resuelto": {métrica: umbral}}},
    resuelve si la métrica es >= umbral, o <= si menos es mejor). `cruza_piso`: las semillas que
    pasan en A y cruzan en B (informativo). También marca el deterioro de las ventanas y el costo
    (más del doble)."""
    crit = crit or {}
    A = {f["id"]: f for f in inf_a["pruebas"]}
    out = []
    for fb in inf_b["pruebas"]:
        fa = A.get(fb["id"])
        if fa is None:
            continue
        for met, db in fb["metricas"].items():
            da = fa["metricas"].get(met)
            if da is None or da["media"] is None or db["media"] is None:
                continue
            signo = -1.0 if db["menor_es_mejor"] else 1.0
            comunes = [s for s in db["por_semilla"] if da["por_semilla"].get(s) is not None
                       and db["por_semilla"][s] is not None]
            if comunes:
                caidas = [signo * (da["por_semilla"][s] - db["por_semilla"][s]) for s in comunes]
                caida = sum(caidas) / len(caidas)
            else:
                caida = signo * (da["media"] - db["media"])
            ruido = da["desvio"] or 0.0
            umbral = max(k * ruido, piso * max(1.0, abs(da["media"])))
            cr = crit.get(fb["id"], {})
            pisos, cruza = {}, []
            for clave in ("piso", "resuelto"):
                u = cr.get(clave, {}).get(met)
                if u is None:
                    continue
                falla = (lambda v, u=u: v is None or v > u) if db["menor_es_mejor"] else (lambda v, u=u: v is None or v < u)
                pc = cruces_pareados([da["por_semilla"][s] for s in comunes], [db["por_semilla"][s] for s in comunes], falla)
                pisos[clave] = pc
                if clave == "piso":
                    cruza = [s for s in comunes if not falla(da["por_semilla"][s]) and falla(db["por_semilla"][s])]
            por_media = caida > umbral
            por_cruces = any(pc["empeora"] for pc in pisos.values())
            out.append(dict(prueba=fb["id"], metrica=met, principal=met == fb["principal"], a=da["media"],
                            b=db["media"], caida=caida, ruido=ruido, semillas=len(comunes), cruza_piso=cruza,
                            cruces=pisos, por_media=por_media, por_cruces=por_cruces,
                            empeoro=por_media or por_cruces,
                            mejoro=-caida > umbral and not any(pc["en_b"] > pc["en_a"] for pc in pisos.values())))
        va, vb = fa.get("ventanas") or {}, fb.get("ventanas") or {}
        if va.get("deterioro_max") is not None and vb.get("deterioro_max") is not None:
            ruido = max(abs(x) for x in list(va["deterioro"].values()) + [1e-9] if x is not None)
            caida = vb["deterioro_max"] - va["deterioro_max"]
            out.append(dict(prueba=fb["id"], metrica="deterioro_max (ventanas)", principal=False,
                            a=va["deterioro_max"], b=vb["deterioro_max"], caida=caida, ruido=ruido, semillas=None,
                            empeoro=caida > max(k * ruido, piso), mejoro=False))
        ca, cb = fa["costo"]["min_por_semilla"], fb["costo"]["min_por_semilla"]
        out.append(dict(prueba=fb["id"], metrica="costo (min por semilla)", principal=False, a=ca, b=cb,
                        caida=cb - ca, ruido=ca, semillas=None, empeoro=cb > 2 * ca, mejoro=False))
    return out


def comparar_cmd(a) -> int:
    ia, ib = preparar(a.a), preparar(a.b)
    infs = []
    for i in (ia, ib):
        inf = informe(i["etiqueta"], a.modo)
        if not inf["pruebas"]:
            raise SystemExit(f"no hay resultados de {i['etiqueta']} en modo {a.modo}: correr primero")
        infs.append(inf)
    filas = comparar(*infs, k=a.k, crit=criterios().get(a.modo, {}))
    L = [f"# Estabilidad: {ia['etiqueta']} → {ib['etiqueta']} (modo {a.modo})", "",
         f"Empeoró = la caída media pareada por semilla pasa {a.k:g} × el desvío entre semillas de A, o una semilla que "
         "en A pasa su piso de estabilidad en B no lo pasa.",
         "", "| Prueba | Métrica | A | B | Caída | Ruido | Marca |", "|---|---|---|---|---|---|---|"]
    peor = []
    for f in filas:
        if not (f["principal"] or f["empeoro"] or f["mejoro"]):
            continue
        marca = "**EMPEORÓ**" if f["empeoro"] else ("mejoró" if f["mejoro"] else "")
        if f["empeoro"]:
            peor.append(f)
        L.append(f"| {f['prueba']} | {f['metrica']} | {_fmt(f['a'])} | {_fmt(f['b'])} | {_fmt(f['caida'])} | "
                 f"{_fmt(f['ruido'])} | {marca} |")
    texto = "\n".join(L) + "\n"
    dest = RESULTS / "poda" if (ia.get("ablacion") or ib.get("ablacion")) else RESULTS
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"estabilidad_cmp_{ia['etiqueta']}_{ib['etiqueta']}_{a.modo}.md").write_text(texto)
    print(texto)
    print(f"{len(peor)} métricas empeoraron más que su ruido" if peor else "ninguna métrica empeoró más que su ruido")
    return 1 if peor else 0


def listar(a) -> int:
    if a.inventario:
        inv = json.loads((HERE / "estabilidad_inventario.json").read_text())
        for x in inv["pruebas"]:
            print(f"- {x['script']}\n    mide: {x['que_mide']}\n    referencia: {x['referencia']}\n"
                  f"    costo (min/semilla): {x['costo_min']}; partición: {x['particion']}\n"
                  f"    en la batería: {x['en_estabilidad']}")
        return 0
    tot = 0.0
    for p in elegidas(a.modo):
        c = p.costo_min.get(a.modo, 0) * len(SEMILLAS); tot += c
        print(f"{p.area:24s} {p.id:26s} {p.principal:18s} ~{c:5.0f} min  {p.que_mide[:90]}")
    print(f"total estimado: {tot:.0f} min")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="accion", required=True)
    c = sub.add_parser("correr")
    c.add_argument("--modo", choices=MODOS, default="rapido")
    c.add_argument("--commit", default="HEAD")
    c.add_argument("--pruebas", default="")
    c.add_argument("--semillas", default="")
    c.add_argument("--minutos", type=float, default=None)
    c.add_argument("--sucio", action="store_true")
    c.add_argument("--ablacion", default="", help="mecanismo apagado con un parche de experiments/poda.py")
    i = sub.add_parser("informe")
    i.add_argument("--modo", choices=MODOS, default=None)
    i.add_argument("--commit", default="HEAD")
    k = sub.add_parser("comparar")
    k.add_argument("a"); k.add_argument("b")
    k.add_argument("--modo", choices=MODOS, default="rapido")
    k.add_argument("--k", type=float, default=1.0)
    li = sub.add_parser("listar")
    li.add_argument("--modo", choices=MODOS, default="rapido")
    li.add_argument("--inventario", action="store_true", help="benchmarks y pruebas existentes (estabilidad_inventario.json)")
    u = sub.add_parser("_uno")
    for x in ("--prueba", "--modo", "--semilla", "--raiz", "--etiqueta"):
        u.add_argument(x, required=True)
    u.add_argument("--ablacion", default="")
    a = ap.parse_args(argv)
    return dict(correr=correr, informe=informe_cmd, comparar=comparar_cmd, listar=listar, _uno=uno)[a.accion](a)


if __name__ == "__main__":
    sys.exit(main())
