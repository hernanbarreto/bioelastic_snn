"""Pruebas de abejas con imágenes, con el protocolo de cada estudio (comparaciones equivalentes).

Las cifras de referencia están en catalogo.json con su fuente y su nivel de verificación.

  * Giurfa, Zhang, Jenett, Menzel & Srinivasan (2001), Nature 410:930: igualación demorada a
    la muestra (DMTS) en un laberinto en Y. Una muestra sin premio en la entrada; adentro, dos
    estímulos, uno igual a la muestra (premiado). La muestra cambia de visita en visita. 60
    ensayos de entrenamiento con dos estímulos (experimento 1: discos azul y amarillo;
    experimento 2: rejillas blanco y negro vertical y horizontal); después, pruebas de
    transferencia sin premio con los dos estímulos de la otra clase, nunca vistos.
    Azar 0,5. Transferencia: 76,3 % (muestra vertical) y 75,0 % (horizontal) en el
    experimento 1; 67,3 % (azul) y 65,3 % (amarilla) en el experimento 2.
  * Howard, Avarguès-Weber, Garcia, Greentree & Dyer (2018), Science 360:1124: «menos que» o
    «más que» con cuadrados blancos con 1 a 4 elementos negros, condicionamiento diferencial
    con sacarosa y quinina; pruebas sin premio con estímulos nuevos de 1 a 4, transferencia
    a 5 contra 2 o 3, y el conjunto vacío contra 1 (para el grupo «menos que», el 1 fue
    siempre el correcto en el entrenamiento: es una prueba de conflicto). Azar 0,5.
  * Avarguès-Weber, Dyer, Combe & Giurfa (2012), PNAS 109:7481: pares de figuras distintas
    arriba/abajo contra izquierda/derecha (una de las dos relaciones premiada, la otra con
    quinina), 30 ensayos con 4 figuras de 6 (6 pares, 5 veces cada uno); transferencia con
    las 2 figuras restantes; pruebas de diferencia y de conflicto entre la relación espacial
    y la diferencia. Las cifras están sólo en figuras: la comparación es cualitativa.
  * Dacke & Srinivasan (2008), Anim. Cogn. 11:683: contar marcas en un túnel hasta el premio
    (hasta cuatro). No aplicable hoy (ver `correr_marcas`).

Lo que hace la batería con imágenes: la misma red que la prueba de igual/distinto con
imágenes (depth2 de exp_vision, con V1 de Omniglot y error local), con dos salidas, una por
lado: elige un lado y aprende con el resultado (con dos opciones, el premio o la quinina de
la elegida dicen cuál era la correcta). La red empieza sin experiencia visual. Lo que se
prueba sin premio se prueba sobre una copia congelada.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .base import NoAplicable, Prueba

LADO = 28                                              # cada estímulo: 28 x 28
CFG = dict(areas=[dict(rf=5, pool=2, max_features=256, theta=0.95, floor=0.3, k=8, local=dict(lr=0.5))],
           heads=[dict(source="input")], projection=dict(source="all", balance=True), replay=0.5, joint=False,
           arbiter=0.01)                               # = percepcion.DEPTH2 (depth2 de exp_vision)


def _red(semilla: int, forma):
    from bioelastic import Cortex, ImageEncoder
    net = Cortex(tuple(forma), 2, seed=semilla, **CFG)
    enc = ImageEncoder(tuple(forma), blur=0.4)
    return net, (lambda img: enc(img).reshape(forma))


def _congelada(net):
    fz = copy.deepcopy(net)
    for ar in fz.areas:
        ar._cache = None
    return fz


# ---------------------------------------------------------------- Giurfa et al. 2001 (DMTS)
def disco(color) -> np.ndarray:
    """Disco de color de radio 10 sobre fondo negro (28 x 28 x 3)."""
    yy, xx = np.mgrid[:LADO, :LADO] - (LADO - 1) / 2
    img = np.zeros((LADO, LADO, 3), dtype=np.uint8)
    img[(yy ** 2 + xx ** 2) <= 10 ** 2] = np.asarray(color, dtype=np.uint8)
    return img


def rejilla(vertical: bool, periodo: int = 6) -> np.ndarray:
    """Rejilla blanco y negro de barras de medio período (28 x 28 x 3)."""
    i = np.arange(LADO)
    barras = ((i // (periodo // 2)) % 2 == 0)
    m = np.broadcast_to(barras[None, :] if vertical else barras[:, None], (LADO, LADO))
    img = np.zeros((LADO, LADO, 3), dtype=np.uint8)
    img[m] = 255
    return img


ESTIMULOS_DMTS = dict(colores=(disco((0, 0, 255)), disco((255, 255, 0))),        # azul, amarillo
                      rejillas=(rejilla(True), rejilla(False)))                  # vertical, horizontal
ENTRENO_DMTS = 60
PRUEBA_DMTS = 20                                       # ensayos por muestra en cada prueba


def composicion_dmts(muestra, izq, der) -> np.ndarray:
    """La muestra arriba, al centro, y las dos opciones abajo (56 x 56 x 3). En el laberinto la
    muestra se ve en la entrada y las opciones después; acá se ven juntas (sin demora)."""
    img = np.zeros((2 * LADO, 2 * LADO, 3), dtype=np.uint8)
    img[:LADO, LADO // 2:LADO // 2 + LADO] = muestra
    img[LADO:, :LADO] = izq
    img[LADO:, LADO:] = der
    return img


def _ensayos_dmts(rng, par, n_por_muestra: int):
    """(muestra, izquierda, derecha, lado correcto): mitad con cada muestra, el lado al azar."""
    out = []
    for m in rng.permutation(np.repeat([0, 1], n_por_muestra)):
        lado = int(rng.integers(2))
        a, b = par[m], par[1 - m]
        out.append((par[m], a if lado == 0 else b, b if lado == 0 else a, lado, int(m)))
    return out


def correr_dmts(semilla: int, escala: float = 1.0, entreno: str = "colores", prueba: str = "rejillas") -> dict:
    t0 = time.time()
    rng = np.random.default_rng(semilla)
    net, E = _red(semilla, (2 * LADO, 2 * LADO, 3))
    n_ent = ENTRENO_DMTS
    aciertos = []
    for muestra, iz, de, lado, _ in _ensayos_dmts(rng, ESTIMULOS_DMTS[entreno], n_ent // 2):
        aciertos.append(int(net.step(E(composicion_dmts(muestra, iz, de)), lado) == lado))
    fz = _congelada(net)

    def probar(par):
        res = {0: [], 1: []}
        for muestra, iz, de, lado, m in _ensayos_dmts(rng, par, PRUEBA_DMTS):
            res[m].append(int(fz.forward(E(composicion_dmts(muestra, iz, de))) == lado))
        return res
    tr = probar(ESTIMULOS_DMTS[prueba])
    ap = probar(ESTIMULOS_DMTS[entreno])
    nombres = dict(colores=("azul", "amarilla"), rejillas=("vertical", "horizontal"))
    med = dict(transferencia=float(np.mean(tr[0] + tr[1])), aprendizaje=float(np.mean(ap[0] + ap[1])),
               entrenamiento_ultimos_20=float(np.mean(aciertos[-20:])),
               entrenamiento_primeros_20=float(np.mean(aciertos[:20])))
    for m in (0, 1):
        med[f"transferencia_muestra_{nombres[prueba][m]}"] = float(np.mean(tr[m]))
        med[f"aprendizaje_muestra_{nombres[entreno][m]}"] = float(np.mean(ap[m]))
    # ¿elige siempre el mismo lado? (una red que no aprendió nada queda en 0,5 así)
    med["sesgo_de_lado_transferencia"] = float(abs(np.mean(tr[0] + tr[1]) - 0.5))
    return dict(puntaje=med["transferencia"], medidas=med, segundos=time.time() - t0)


def correr_dmts_colores(semilla: int, escala: float = 1.0) -> dict:
    return correr_dmts(semilla, escala, "colores", "rejillas")


def correr_dmts_rejillas(semilla: int, escala: float = 1.0) -> dict:
    return correr_dmts(semilla, escala, "rejillas", "colores")


# ---------------------------------------------------------------- Howard et al. 2018 (cero)
def numerosidad(rng, n: int) -> np.ndarray:
    """Cuadrado blanco con n elementos negros (discos, cuadrados o rombos de radio 2 o 3 px),
    28 x 28 x 1: cada elemento en una celda distinta de una grilla de 3 x 3 (de 9 px), con
    su posición dentro de la celda al azar. Con n = 0, el cuadrado vacío."""
    if not 0 <= n <= 9:
        raise ValueError(n)
    img = np.full((LADO, LADO), 255, dtype=np.uint8)
    yy, xx = np.mgrid[:LADO, :LADO]
    for celda in rng.choice(9, size=n, replace=False):
        r = int(rng.integers(2, 4))
        y0, x0 = 1 + 9 * (int(celda) // 3), 1 + 9 * (int(celda) % 3)
        cy, cx = y0 + int(rng.integers(r, 8 - r)), x0 + int(rng.integers(r, 8 - r))   # 1 px libre al borde
        forma = int(rng.integers(3))
        if forma == 0:
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        elif forma == 1:
            m = (np.abs(yy - cy) <= r) & (np.abs(xx - cx) <= r)
        else:
            m = np.abs(yy - cy) + np.abs(xx - cx) <= r
        img[m] = 0
    return img[..., None]


ENTRENO_NUM = 50
PRUEBA_NUM = 20


def _par_num(rng, a: int, b: int, regla: str):
    """(imagen de dos paneles, lado correcto): a y b en lados al azar."""
    izq_a = bool(rng.integers(2))
    ia, ib = numerosidad(rng, a), numerosidad(rng, b)
    img = np.concatenate([ia, ib] if izq_a else [ib, ia], axis=1)
    menor_izq = (a < b) == izq_a
    correcto = (0 if menor_izq else 1) if regla == "menor" else (1 if menor_izq else 0)
    return img, correcto


def correr_numerosidad(semilla: int, escala: float = 1.0, regla: str = "menor") -> dict:
    t0 = time.time()
    rng = np.random.default_rng(semilla)
    net, E = _red(semilla, (LADO, 2 * LADO, 1))
    aciertos = []
    for _ in range(ENTRENO_NUM):
        a, b = (int(v) for v in rng.choice([1, 2, 3, 4], size=2, replace=False))
        img, y = _par_num(rng, a, b, regla)
        aciertos.append(int(net.step(E(img), y) == y))
    fz = _congelada(net)

    def probar(pares):
        hits = []
        for a, b in pares:
            img, y = _par_num(rng, a, b, regla)
            hits.append(int(fz.forward(E(img)) == y))
        return float(np.mean(hits))
    aprend = [tuple(int(v) for v in rng.choice([1, 2, 3, 4], size=2, replace=False)) for _ in range(PRUEBA_NUM)]
    transf = [(5, int(rng.choice([2, 3]))) for _ in range(PRUEBA_NUM)]
    cero = [(0, 1)] * PRUEBA_NUM
    med = dict(aprendizaje=probar(aprend), transferencia_5=probar(transf), cero_contra_uno=probar(cero),
               entrenamiento_ultimos_20=float(np.mean(aciertos[-20:])),
               entrenamiento_primeros_20=float(np.mean(aciertos[:20])))
    return dict(puntaje=med["cero_contra_uno"], medidas=med, segundos=time.time() - t0)


def correr_menor(semilla: int, escala: float = 1.0) -> dict:
    return correr_numerosidad(semilla, escala, "menor")


def correr_mayor(semilla: int, escala: float = 1.0) -> dict:
    return correr_numerosidad(semilla, escala, "mayor")


# ---------------------------------------------------------------- Avarguès-Weber et al. 2012
def figuras_aw(rng) -> list:
    """Seis figuras acromáticas (14 x 14 x 3) y seis discos de color: los dos conjuntos del
    artículo (6 patrones y 6 discos). Las figuras son de la batería: rejilla vertical,
    horizontal y oblicua, anillo, cruz y damero; los colores, seis tonos saturados."""
    L = 14
    yy, xx = np.mgrid[:L, :L] - (L - 1) / 2
    r = np.sqrt(yy ** 2 + xx ** 2)
    acrom = [(np.arange(L)[None, :] // 2 % 2 == 0) & np.ones((L, L), bool),
             (np.arange(L)[:, None] // 2 % 2 == 0) & np.ones((L, L), bool),
             ((np.add.outer(np.arange(L), np.arange(L)) // 2) % 2 == 0),
             (r >= 3.5) & (r <= 6),
             (np.abs(yy) <= 1.5) | (np.abs(xx) <= 1.5),
             ((np.arange(L)[:, None] // 4 + np.arange(L)[None, :] // 4) % 2 == 0)]
    colores = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    out_a = []
    for m in acrom:
        img = np.zeros((L, L, 3), dtype=np.uint8); img[m] = 255; out_a.append(img)
    out_c = []
    for c in colores:
        img = np.zeros((L, L, 3), dtype=np.uint8); img[r <= 6] = c; out_c.append(img)
    return out_a, out_c


def panel_aw(f1, f2, vertical: bool) -> np.ndarray:
    """Un brazo del laberinto (28 x 28 x 3): f1 arriba de f2 (vertical) o a su izquierda."""
    img = np.zeros((LADO, LADO, 3), dtype=np.uint8)
    if vertical:
        img[:14, 7:21] = f1; img[14:, 7:21] = f2
    else:
        img[7:21, :14] = f1; img[7:21, 14:] = f2
    return img


ENTRENO_AW = 30
PRUEBA_AW = 20


def correr_aw(semilla: int, escala: float = 1.0, conjunto: str = "acromaticas", premiada: str = "arriba_abajo") -> dict:
    t0 = time.time()
    rng = np.random.default_rng(semilla)
    acrom, color = figuras_aw(rng)
    figs = acrom if conjunto == "acromaticas" else color
    orden = rng.permutation(6)
    ent, nuevas = [figs[i] for i in orden[:4]], [figs[i] for i in orden[4:]]
    net, E = _red(semilla, (LADO, 2 * LADO, 3))
    vert_ok = premiada == "arriba_abajo"

    def ensayo(p_ok, p_mal):
        """(imagen, lado correcto): los dos brazos en lados al azar."""
        izq = bool(rng.integers(2))
        img = np.concatenate([p_ok, p_mal] if izq else [p_mal, p_ok], axis=1)
        return img, 0 if izq else 1

    pares = [(i, j) for i in range(4) for j in range(i + 1, 4)]           # 6 pares, 5 veces cada uno
    aciertos = []
    for k in rng.permutation(np.repeat(np.arange(6), ENTRENO_AW // 6)):
        i, j = pares[k]
        a, b = (ent[i], ent[j]) if rng.integers(2) else (ent[j], ent[i])
        c, d = (ent[i], ent[j]) if rng.integers(2) else (ent[j], ent[i])
        img, y = ensayo(panel_aw(a, b, vert_ok), panel_aw(c, d, not vert_ok))
        aciertos.append(int(net.step(E(img), y) == y))
    fz = _congelada(net)

    def probar(hacer):
        hits = []
        for _ in range(PRUEBA_AW):
            img, y = hacer()
            hits.append(int(fz.forward(E(img)) == y))
        return float(np.mean(hits))

    def nuevas_ab():
        return (nuevas[0], nuevas[1]) if rng.integers(2) else (nuevas[1], nuevas[0])

    def transfer():                                    # figuras nuevas: relación premiada contra la otra
        a, b = nuevas_ab(); c, d = nuevas_ab()
        return ensayo(panel_aw(a, b, vert_ok), panel_aw(c, d, not vert_ok))

    def iguales(rel_ok: bool):                         # distintas contra iguales, en la misma relación
        def f():
            a, b = nuevas_ab(); x = nuevas[int(rng.integers(2))]
            v = vert_ok if rel_ok else not vert_ok
            return ensayo(panel_aw(a, b, v), panel_aw(x, x, v))
        return f

    def conflicto():                                   # iguales en la relación premiada contra distintas en la otra
        x = nuevas[int(rng.integers(2))]; a, b = nuevas_ab()
        img, y = ensayo(panel_aw(x, x, vert_ok), panel_aw(a, b, not vert_ok))
        return img, y                                   # «correcto» = la relación premiada
    def barra(rel_ok: bool):                           # experimento 2: dos figuras contra una barra grande
        def f():                                       # orientada como la relación premiada
            bar = np.zeros((LADO, LADO, 3), dtype=np.uint8)
            if vert_ok:
                bar[2:26, 11:17] = 255
            else:
                bar[11:17, 2:26] = 255
            a, b = nuevas_ab()
            return ensayo(panel_aw(a, b, vert_ok if rel_ok else not vert_ok), bar)
        return f
    med = dict(transferencia=probar(transfer),
               barra_relacion_premiada=probar(barra(True)), barra_relacion_castigada=probar(barra(False)),
               distintas_relacion_premiada=probar(iguales(True)),
               distintas_relacion_castigada=probar(iguales(False)),
               conflicto_elige_relacion=probar(conflicto),
               entrenamiento_ultimos_10=float(np.mean(aciertos[-10:])),
               entrenamiento_primeros_10=float(np.mean(aciertos[:10])))
    med["transfiere"] = bool(med["transferencia"] > 0.5)
    return dict(puntaje=med["transferencia"], medidas=med, segundos=time.time() - t0)


def correr_aw_acromaticas(semilla: int, escala: float = 1.0) -> dict:
    return correr_aw(semilla, escala, "acromaticas", "arriba_abajo" if semilla % 2 == 0 else "izquierda_derecha")


def correr_aw_colores(semilla: int, escala: float = 1.0) -> dict:
    return correr_aw(semilla, escala, "colores", "arriba_abajo" if semilla % 2 == 0 else "izquierda_derecha")


# ---------------------------------------------------------------- Dacke & Srinivasan 2008
def correr_marcas(semilla: int, escala: float = 1.0) -> dict:
    raise NoAplicable(
        "contar marcas en vuelo: la abeja recorre un túnel, ve pasar las marcas una tras otra y busca el premio "
        "después de la n-ésima; con marcas nuevas sigue contando. Hace falta un flujo de imágenes en el tiempo y "
        "una acción de detenerse en un lugar; la red percibe una imagen por paso y el Thinker no recibe hoy un "
        "flujo visual con una acción de parar, así que no hay versión equivalente sin cambiar la arquitectura")


# ---------------------------------------------------------------- pruebas
_DESV_COMUN = [
    "la red empieza sin experiencia visual; las abejas son pecoreadoras con experiencia",
    "las dos opciones se ven en una sola imagen, una a cada lado; la red elige un lado y aprende con el resultado "
    "(con dos opciones, el premio o la quinina de la elegida dicen cuál era la correcta)",
    "las pruebas sin premio se hacen sobre una copia congelada; la cifra de las abejas suma elecciones de varias "
    "abejas (n = elecciones) y la de la red promedia semillas",
]
_DESV_DMTS = _DESV_COMUN + [
    "sin demora: la muestra y las opciones se ven juntas en una imagen de 56 x 56 (la muestra arriba)",
    "estímulos de la batería: discos azul (0, 0, 255) y amarillo (255, 255, 0) de radio 10 y rejillas blanco y negro "
    "de período 6 px a 28 x 28; los colores de las abejas se miden en su espacio de color, no en RGB",
    f"{PRUEBA_DMTS} ensayos de transferencia por muestra; los 60 ensayos de entrenamiento se leyeron en la revisión "
    "de Giurfa (2021), no en el original",
]
_DESV_NUM = _DESV_COMUN + [
    f"{ENTRENO_NUM} elecciones de entrenamiento y {PRUEBA_NUM} por prueba: elegidas por la batería (los números "
    "del artículo no se leyeron)",
    "elementos negros (discos, cuadrados o rombos de radio 2 o 3 px) en un cuadrado blanco de 28 x 28, sin control "
    "del área total ni del perímetro (el artículo controla esas claves; la batería no)",
    "el experimento 2 (entrenado sin el 1) no se corre: el rango de entrenamiento no se leyó",
]
_DESV_AW = _DESV_COMUN + [
    "figuras de la batería (rejillas, anillo, cruz, damero y seis colores saturados) a 14 x 14, dos por brazo en "
    "un panel de 28 x 28; la imagen tiene los dos brazos, uno a cada lado",
    f"{PRUEBA_AW} ensayos por prueba; la relación premiada alterna con la semilla (par: arriba/abajo; impar: "
    "izquierda/derecha)",
    "las cifras de las abejas están sólo en figuras: la comparación es cualitativa (por encima del azar o no)",
    "control de la orientación global (experimento 2): la barra grande es blanca, de 24 x 6 px, vertical si la "
    "relación premiada es arriba/abajo; su color y tamaño en el artículo no se leyeron",
]


def _p(id, variante, metrica, protocolo, desv, correr, comparar, firmas=None, semillas=(0, 1, 2, 3, 4)):
    return Prueba(id=id, variante=variante, condicion="imagenes", metrica=metrica, protocolo=protocolo,
                  desviaciones=desv, correr=correr, version=1, semillas=semillas,
                  equivalente=True, motivo_equivalencia="imágenes, mismo procedimiento y mismas pruebas que el estudio",
                  referencia=None, comparar=comparar, firmas=firmas or {},
                  variabilidad="la semilla cambia la red, el orden de los ensayos, los lados y las imágenes")


PRUEBAS = [
    _p("dmts_abejas", "imagenes_colores_a_rejillas",
       "elecciones correctas en la transferencia a las rejillas, entrenada con los colores (experimento 1)",
       "DMTS: 60 ensayos con los discos azul y amarillo como muestra; transferencia sin premio a las rejillas "
       "vertical y horizontal, 20 ensayos por muestra",
       _DESV_DMTS, correr_dmts_colores, {"giurfa2001_exp1": "transferencia"}),
    _p("dmts_abejas", "imagenes_rejillas_a_colores",
       "elecciones correctas en la transferencia a los colores, entrenada con las rejillas (experimento 2)",
       "DMTS: 60 ensayos con las rejillas vertical y horizontal como muestra; transferencia sin premio a los discos "
       "azul y amarillo, 20 ensayos por muestra",
       _DESV_DMTS, correr_dmts_rejillas, {"giurfa2001_exp2": "transferencia"}),
    _p("numerosidad_cero", "imagenes_menor",
       "elecciones del conjunto vacío contra 1 elemento, entrenada a «menos que» con 1 a 4 elementos",
       "50 elecciones con premio entre dos cuadrados con 1 a 4 elementos (elige el menor); pruebas sin premio: 1 a 4 "
       "con estímulos nuevos, 5 contra 2 o 3, y 0 contra 1",
       _DESV_NUM, correr_menor,
       {"howard2018_exp1_menor_cero": "cero_contra_uno", "howard2018_exp1_menor_transf": "transferencia_5"}),
    _p("numerosidad_cero", "imagenes_mayor",
       "elecciones del estímulo con elementos contra el vacío, entrenada a «más que» con 1 a 4 elementos",
       "50 elecciones con premio entre dos cuadrados con 1 a 4 elementos (elige el mayor); pruebas sin premio: 1 a 4 "
       "con estímulos nuevos, 5 contra 2 o 3, y 0 contra 1",
       _DESV_NUM, correr_mayor,
       {"howard2018_exp1_mayor_cero": "cero_contra_uno", "howard2018_exp1_mayor_transf": "transferencia_5",
        "howard2018_exp1_mayor_aprendizaje": "aprendizaje"}),
    _p("arriba_abajo_distinto", "imagenes_acromaticas",
       "elecciones de la relación espacial premiada con figuras nuevas (transferencia del experimento 1)",
       "30 ensayos: pares de figuras distintas arriba/abajo contra izquierda/derecha con 4 de 6 figuras acromáticas "
       "(6 pares, 5 veces); pruebas sin premio con las 2 figuras restantes: transferencia, dos figuras contra una "
       "barra grande en cada relación, distintas contra iguales en cada relación y conflicto (iguales en la "
       "relación premiada contra distintas en la otra)",
       _DESV_AW, correr_aw_acromaticas, {"avargues2012_transfer": "transferencia",
                                         "avargues2012_conflicto": "conflicto_elige_relacion"},
       firmas={"transfiere": "elige la relación premiada con figuras nuevas por encima de 0,5"}),
    _p("arriba_abajo_distinto", "imagenes_colores",
       "elecciones de la relación espacial premiada con discos de color nuevos (transferencia del experimento 1)",
       "lo mismo con 4 de 6 discos de color", _DESV_AW, correr_aw_colores,
       {"avargues2012_transfer": "transferencia", "avargues2012_conflicto": "conflicto_elige_relacion"},
       firmas={"transfiere": "elige la relación premiada con figuras nuevas por encima de 0,5"}),
    _p("contar_marcas", "imagenes_tunel", "marca después de la cual busca el premio", "no aplicable hoy",
       _DESV_COMUN, correr_marcas, {}, semillas=(0,)),
]
