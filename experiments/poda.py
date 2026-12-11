"""Poda por ablación: apaga de a un mecanismo de la red por defecto y mide si algo empeora.

Cada ablación es un parche que se aplica en el proceso hijo de `exp_estabilidad.py` antes de
construir la red (`aplicar`): fuerza el parámetro que apaga el mecanismo o reemplaza su método
por la versión sin él. El código del commit medido no cambia.

  python3 -I experiments/poda.py listar
  python3 -I experiments/poda.py correr [--ablaciones a,b] [--base 1f1680d] [--minutos 110]
  python3 -I experiments/poda.py informe [--base 1f1680d]

Procedimiento (fijado antes de medir):
  1. Pruebas candidatas: las de la batería por las que pasa el código del mecanismo (análisis del
     código; ver `ABLACIONES`), de la más barata a la más cara. Si la razón de ser del mecanismo
     sólo la mide una prueba del modo completo, esa prueba también entra (en modo completo).
  2. Semillas 0 y 1 con el parche. Si en las dos todas las métricas dan exactamente lo mismo que
     sin el parche, la prueba no usa el mecanismo (el código es determinista por semilla).
  3. Si no, semillas 2-4 y la comparación de `exp_estabilidad.comparar` (caída media pareada por
     semilla contra el desvío entre semillas). Cuentan la métrica principal y las que tienen
     piso en `estabilidad_criterios.json` para esa prueba.
     También empeora una prueba si alguna semilla que con main pasa su piso de estabilidad
     (`estabilidad_criterios.json`) deja de pasarlo (agregado tras juicio_falla: la reversión de
     la semilla 0 pasa de 1.3 a 7.3 errores, sobre el piso de 6, y la caída media no superaba el
     desvío porque esa misma semilla infla el desvío de la ablación).
  5. Antes de borrar: si la prueba cambia con el parche y cuesta menos de medio minuto por semilla,
     la misma regla con 20 semillas (0-19).
  4. Si alguna prueba empeora más que su ruido, el mecanismo se queda (y se deja de medir: la
     decisión ya está); si ninguna empeora, se borra.
Lo medido queda en results/estabilidad/<sha12>~<ablación>/ (caché por condición, reanudable) y
el resumen en results/poda/resumen.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results" / "poda"
BASE = "1f1680d"
IGNORAR = {"ms_por_episodio", "ms_simbolo"}          # tiempos: no son resultado


# ====================================================================== parches
def _forzar(cls, **fijo):
    """Envuelve cls.__init__ para que ciertos argumentos tomen el valor fijo (callable: f(valor_dado))."""
    import functools
    import inspect
    orig = cls.__init__
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def init(self, *a, **kw):
        b = sig.bind_partial(self, *a, **kw)
        for k, v in fijo.items():
            prev = b.arguments.get(k, sig.parameters[k].default)
            b.arguments[k] = v(prev) if callable(v) else v
        return orig(*b.args, **b.kwargs)
    cls.__init__ = init


def _thinker_ablate(regla):
    from bioelastic.thinker import Thinker
    _forzar(Thinker, ablate=lambda v: tuple(sorted(set(v or ()) | {regla})))


def _sin_traj():
    from bioelastic.thinker import Thinker
    _forzar(Thinker, serial=lambda v: (dict(v if isinstance(v, dict) else {}, traj=False) if v else v))


def _sin_recordar():
    from bioelastic.thinker import Thinker
    orig = Thinker._allowed

    def allowed(self, *a, **kw):
        acts = orig(self, *a, **kw)
        return acts[acts < self._a_rec] if self.serial else acts
    Thinker._allowed = allowed


def _noop(cls, metodo):
    setattr(cls, metodo, lambda self, *a, **kw: None)


def _sin_repaso_obs():
    from bioelastic.cortex import Cortex
    orig = Cortex.observe

    def observe(self, x):
        r = self.replay; self.replay = 0.0
        try:
            return orig(self, x)
        finally:
            self.replay = r
    Cortex.observe = observe


def _sin_credit_target():
    import bioelastic.cortex as cx
    cx.credit_target = lambda p, q, gamma=1.0: q


def _sin_equiparticion():
    from bioelastic.posterior import Equipartition
    Equipartition.__call__ = lambda self, p: p


def _sin_fiab_simbolo():
    import exp_mnist_addition as A
    v = dict(A.VARIANTES[A.DEFECTO]); v.pop("simbolo", None); v.pop("ach", None)
    A.VARIANTES[A.DEFECTO] = v                         # gamma = 1: el posterior sin descontar la percepción



def _arbitro_repaso():
    """Variante A del árbitro único: arbiter=0.01 en toda red y beta aprende también en el repaso
    (la corrección de _calibrate): sobre el recuerdo reactivado, los votantes que se pueden evaluar
    (proyección, el almacén sin ese recuerdo y los lectores locales) con la clase repasada."""
    import numpy as np
    from bioelastic.cortex import Cortex
    _cortex(arbiter=0.01)
    orig = Cortex._replay_pattern

    def replay_pattern(self, x, c, space, mem=None, j=-1):
        if self.arbiter > 0.0 and self.beta is not None and mem is not None and j >= 0 and mem.ep is not None:
            r = self._reactivate(x, space)
            if r is not None:
                idx, h, codes = r
                H = len(self.heads)
                ev = [(self.heads.index(mem), self._recall_others(mem, j, x), mem.readout.temperature),
                      (H, self.proj.potentials(idx, h), self.proj.temperature)]
                k = H + 1
                for a, X in zip(self.areas, codes):
                    z = a.potentials(X)
                    if z is not None:
                        ev.append((k, z, a.clf.temperature)); k += 1
                ev = [e for e in ev if e[0] < len(self.beta)]
                L = np.stack([np.asarray(z, dtype=np.float64) / float(T) for _, z, T in ev])
                L = L - L.max(axis=1, keepdims=True)
                L = L - np.log(np.exp(L).sum(axis=1, keepdims=True))
                b = np.array([self.beta[i] for i, _, _ in ev], dtype=np.float64)
                V = b @ L; e = np.exp(V - V.max()); pj = e / e.sum()
                g = L[:, int(c)] - L @ pj
                for (i, _, _), gi in zip(ev, g):
                    self.beta[i] = max(float(self.beta[i]) + self.arbiter * float(gi), 0.0)
        return orig(self, x, c, space, mem, j)
    Cortex._replay_pattern = replay_pattern


def _arbitro_logp():
    """Variante B: sin árbitro en toda red (arbiter=0) y la decisión combina log-probabilidades
    de cada votante pesadas por la fiabilidad de _calibrate (V = sum w_i log softmax(z_i / T_i));
    la creencia sale de V con temperatura 1, como con el árbitro."""
    import numpy as np
    from bioelastic.cortex import Cortex
    _cortex(arbiter=0.0)
    orig_f, orig_p = Cortex.forward, Cortex._p

    def forward(self, x, explore=False):
        pred = orig_f(self, x, explore=False)
        if self.arbiter <= 0.0 and len(self._votes_last) > 1 and self.recall == "off" and self.homeostasis <= 0.0:
            w = self._w if self._w is not None else np.ones(len(self._votes_last), dtype=np.float32)
            V = np.zeros(self.C, dtype=np.float64)
            for wi, (z, T) in zip(w, self._votes_last):
                a = np.asarray(z, dtype=np.float64) / float(T); a = a - a.max()
                V += float(wi) * (a - np.log(np.exp(a).sum()))
            self._V = V.astype(np.float32); self._logp = True
            pred = int(np.argmax(self._V))
        else:
            self._logp = False
        if explore:
            pred = int(self.rng.choice(self.C, p=self._p()))
        self.pred = pred
        return pred

    def _p(self):
        if getattr(self, "_logp", False):
            e = np.exp(self._V - self._V.max()); return e / e.sum()
        return orig_p(self)
    Cortex.forward = forward; Cortex.predict = forward; Cortex._p = _p

def _cortex(**kw):
    from bioelastic.cortex import Cortex
    _forzar(Cortex, **kw)


def _net(**kw):
    from bioelastic.network import BioElasticNet
    _forzar(BioElasticNet, **kw)


def _readout(**kw):
    from bioelastic.readout import Readout
    _forzar(Readout, **kw)


def _thinker(**kw):
    from bioelastic.thinker import Thinker
    _forzar(Thinker, **kw)


def _chain(**kw):
    from bioelastic.posterior import ChainRule
    _forzar(ChainRule, **kw)


def _cls(mod, nombre):
    import importlib
    return getattr(importlib.import_module(mod), nombre)


THK = ["thinker_bateria", "mini_scan", "thinker_matriz_inverso", "thinker_matriz_mezclada", "mlc", "scan_p1"]
SER = ["mini_scan", "mlc", "scan_p1"]
CTX = ["sin_etiquetas", "suma_mnist_3000", "olvido_CD", "olvido_chainF", "vision_fashion", "anclas_L3_k3"]

# nombre -> (qué apaga, dónde está, parche, pruebas rápidas candidatas, pruebas completas candidatas)
ABLACIONES = {
    "eco": ("regla de crédito de elección «eco» (EMITIR sin explicar se acredita al conocimiento)",
            "bioelastic/thinker.py:211, 2132", lambda: _thinker_ablate("eco"), THK, []),
    "en_curso": ("regla de crédito de elección «en_curso» (el juicio no se lleva un error en curso)",
                 "bioelastic/thinker.py:213, 2995", lambda: _thinker_ablate("en_curso"), THK, []),
    "juicio_falla": ("regla «juicio_falla»", "bioelastic/thinker.py:190, 2186",
                     lambda: _thinker_ablate("juicio_falla"), THK, []),
    "horizonte": ("regla «horizonte» (TD de una respuesta fuera de lo serial)", "bioelastic/thinker.py:196, 772",
                  lambda: _thinker_ablate("horizonte"), THK, []),
    "sustituir": ("regla «sustituir»", "bioelastic/thinker.py:201, 2049", lambda: _thinker_ablate("sustituir"), THK, []),
    "seguir": ("regla «seguir» (`_follow`)", "bioelastic/thinker.py:205, 2837", lambda: _thinker_ablate("seguir"), THK, []),
    "cerrar": ("regla «cerrar» (la franja del juicio se cierra por refutación)", "bioelastic/thinker.py:184, 3015",
               lambda: _thinker_ablate("cerrar"), THK, []),
    "repaso_obs": ("repaso al observar (Cortex.observe a la tasa `replay`)", "bioelastic/cortex.py:1669-1680",
                   _sin_repaso_obs, ["sin_etiquetas"], ["flujo_continuo"]),
    "store_inferred": ("almacén sin pseudoetiquetas duras (store_inferred=False); ablación: True",
                       "bioelastic/cortex.py:141, 169-184, 1094-1096", lambda: _cortex(store_inferred=True),
                       ["anclas_L3_k3"], []),
    "evidence_min": ("sin evidencia no se aprende (evidence_min = 1/(2C)); ablación: 0",
                     "bioelastic/cortex.py:142, 185-204, 1033-1039", lambda: _cortex(evidence_min=0.0),
                     ["suma_mnist_3000"], ["suma_mnist_N2"]),
    "credit_target": ("crédito [p + q - p^g/Z]_+ (posterior.credit_target); ablación: q",
                      "bioelastic/cortex.py:1040-1042; bioelastic/posterior.py:530", _sin_credit_target,
                      ["suma_mnist_3000"], ["suma_mnist_N2"]),
    "recordar": ("acciones recordar@r del modo serial", "bioelastic/thinker.py:637-644, 1347-1349, 1965, 2598",
                 _sin_recordar, SER, []),
    "pesos_rapidos": ("pesos rápidos del control por demostraciones (`_demo_fit`, `_Wf`)",
                      "bioelastic/thinker.py:784, 865-1013, 1401", lambda: _noop(_cls("bioelastic.thinker", "Thinker"), "_demo_fit"),
                      ["mlc"], []),
    "calibrate": ("votos pesados por fiabilidad (Cortex._calibrate); ablación: suma cruda",
                  "bioelastic/cortex.py:518-525, 720-767, 1068, 1487, 1640-1643",
                  lambda: _noop(_cls("bioelastic.cortex", "Cortex"), "_calibrate"),
                  ["olvido_CD", "olvido_chainF"], ["split_cifar10_M200"]),
    "reassign": ("reconsolidación del almacén por causa común (reassign=True)",
                 "bioelastic/network.py:66, 168-172, 433-513, 591-592", lambda: _net(reassign=False),
                 ["olvido_CD", "olvido_chainF"], ["olvido_cambio_etiqueta", "olvido_renombre"]),
    "mantenimiento": ("mantenimiento de la verdad por dependencias (Thinker._maintain)",
                      "bioelastic/thinker.py:1649-1700, 2231, 2447",
                      lambda: _noop(_cls("bioelastic.thinker", "Thinker"), "_maintain"), THK,
                      ["thinker_matriz_bloques"]),
    "arbitro": ("árbitro de votantes en depth2 (arbiter=0.01, que apaga _calibrate); ablación: arbiter=0, "
                "la decisión pasa a la fiabilidad de _calibrate como en c2", "bioelastic/cortex.py:25-28, 206-207, "
                "526-540, 714-718, 1069-1071; experiments/exp_vision.py:43", lambda: _cortex(arbiter=0.0),
                ["sin_etiquetas", "suma_mnist_3000", "vision_fashion", "anclas_L3_k3"], []),
    "arbitro_c2": ("(medición, no ablación) c2 con el árbitro de depth2 (arbiter=0.01): ¿sirve un único default "
                   "con árbitro?", "experiments/exp_continual.py:369-372", lambda: _cortex(arbiter=0.01),
                   ["olvido_CD", "olvido_chainF"], ["split_cifar10_M200"]),
    "arbitro_unico_repaso": ("(medición) un único default: arbiter=0.01 en toda red y beta aprende también en el repaso",
                             "bioelastic/cortex.py:516-523, 1066-1071, 1472-1490", _arbitro_repaso,
                             ["sin_etiquetas", "suma_mnist_3000", "olvido_CD", "olvido_chainF", "vision_fashion",
                              "anclas_L3_k3"], ["split_cifar10_M200"]),
    "arbitro_unico_logp": ("(medición) un único default: arbiter=0 en toda red y la decisión en log-probabilidades "
                           "pesadas por _calibrate", "bioelastic/cortex.py:509-527, 709-712", _arbitro_logp,
                           ["sin_etiquetas", "suma_mnist_3000", "olvido_CD", "olvido_chainF", "vision_fashion",
                            "anclas_L3_k3"], ["split_cifar10_M200"]),
    "gate": ("(medición) compuerta de la memoria de trabajo encendida en toda red (Thinker gate=True), camino (A) "
             "para Harlow", "bioelastic/thinker.py:595 (gate), 1898-1915", lambda: _thinker(gate=True), THK, ["harlow"]),
    "equiparticion": ("prior de equipartición en L3 (posterior.Equipartition)", "bioelastic/posterior.py:713-740",
                      _sin_equiparticion, ["anclas_L3_k3"], []),
    "prev_io": ("respuesta y recompensa previas como entrada (prev_io)", "bioelastic/thinker.py:666-668, 706, 1222-1242",
                lambda: _thinker(prev_io=False), THK, []),
    "orquesta": ("franjas por consigna (orchestra)", "bioelastic/thinker.py:166, 699-720, 1189",
                 lambda: _thinker(orchestra=False), THK, ["thinker_matriz_bloques"]),
    "cogmap": ("mapa cognitivo (cogmap)", "bioelastic/thinker.py:680-690", lambda: _thinker(cogmap=False), THK, ["thinker_matriz_bloques"]),
    "back": ("RETROCEDER y sus señales (back)", "bioelastic/thinker.py:605-625", lambda: _thinker(back=False), THK, []),
    "emit_credit": ("EMITIR tras HABLAR se acredita como DECIR (emit_credit)", "bioelastic/thinker.py:548, 1548",
                    lambda: _thinker(emit_credit=False), THK, ["thinker_matriz_bloques"]),
    "ace": ("ER-ACE local en la proyección (Readout ace=True con active_window)", "bioelastic/cortex.py:357-363; readout.py:91, 252",
            lambda: _readout(ace=False), ["olvido_CD", "olvido_chainF"], []),
    "center": ("lecturas centradas (Cortex center=0.001)", "bioelastic/cortex.py:89-96, 140, 364-370, 1659-1663; readout.py:113-140",
               lambda: _cortex(center=0.0), CTX, []),
    "balanced": ("codificación balanceada del almacén (encoding='balanced'); ablación: 'error'",
                 "bioelastic/network.py:66, 148-167, 402-431, 590-596", lambda: _net(encoding="error"),
                 ["olvido_CD", "olvido_chainF"], []),
    "compuerta_regla": ("compuerta de la regla (ChainRule gate=3)", "bioelastic/posterior.py:385-415, 480-516",
                        lambda: _chain(gate=0.0), ["anclas_L3_k3"], []),
    "olvido_regla": ("olvido de la regla (ChainRule half_life=3000)", "bioelastic/posterior.py:398-402, 497",
                     lambda: _chain(half_life=0.0), ["anclas_L3_k3"], []),
    "fiab_simbolo": ("fiabilidad por símbolo (SymbolReliability, DEFECTO simbolo_cal); ablación: gamma = 1",
                     "bioelastic/posterior.py:615-710; experiments/exp_mnist_addition.py:104-112", _sin_fiab_simbolo,
                     ["suma_mnist_3000"], []),
    "traj": ("imitación de la trayectoria entera en lo serial (serial traj=True)", "bioelastic/thinker.py:629-631, 786-790, 1016",
             _sin_traj, SER, []),
}
EXTRA = {"gate", "arbitro_c2", "arbitro_unico_repaso", "arbitro_unico_logp"}                            # se corren a pedido (--ablaciones), no en la tanda
ORDEN = [n for n in ABLACIONES if n not in EXTRA]


def aplicar(nombre: str):
    if nombre not in ABLACIONES:
        raise SystemExit(f"ablación desconocida: {nombre}")
    ABLACIONES[nombre][2]()


# ====================================================================== corrida
def _est():
    sys.path[:0] = [str(HERE)]
    import exp_estabilidad as X
    return X


def _correr(modo, base, prueba, semillas, abl=""):
    cmd = [sys.executable, "-I", str(HERE / "exp_estabilidad.py"), "correr", "--modo", modo, "--commit", base,
           "--pruebas", prueba, "--semillas", ",".join(map(str, semillas))]
    if abl:
        cmd += ["--ablacion", abl]
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def _iguales(a: dict, b: dict) -> bool:
    ma = {k: v for k, v in a["metricas"].items() if k not in IGNORAR}
    mb = {k: v for k, v in b["metricas"].items() if k not in IGNORAR}
    return ma == mb and a.get("ventanas") == b.get("ventanas")


def _cuentan(X, prueba, modo) -> list:
    p = X._por_id()[prueba]
    crit = X.criterios().get(modo, {}).get(prueba, {})
    return list(dict.fromkeys([p.principal] + list(crit.get("piso", {}))))


# pruebas completas sin criterios propios que toman el piso de su par del modo rápido (agregado tras
# emit_credit: la matriz en bloques, s0, pasa de 1.000 a 0.735 y sin piso nada lo marcaba)
PISO_DE = {"thinker_matriz_bloques": "thinker_matriz_inverso"}
SEMILLAS_EXT = tuple(range(5, 20))                  # confirmación en las pruebas baratas
BARATA_MIN = 0.5                                    # minutos por semilla


def _juzgar(X, base_et, et, modo, prueba, sem) -> dict:
    p = X._por_id()[prueba]
    fa = X.agregar(p, [X.cargar(base_et, modo, prueba, s) for s in sem])
    fb = X.agregar(p, [X.cargar(et, modo, prueba, s) for s in sem])
    filas = X.comparar(dict(pruebas=[fa]), dict(pruebas=[fb]))
    cuentan = _cuentan(X, prueba, modo)
    dec = [dict(metrica=f["metrica"], a=f["a"], b=f["b"], caida=f["caida"], ruido=f["ruido"], empeoro=f["empeoro"],
                mejoro=f["mejoro"]) for f in filas if f["metrica"] in cuentan]
    otras = [dict(metrica=f["metrica"], a=f["a"], b=f["b"], caida=f["caida"], ruido=f["ruido"])
             for f in filas if f["metrica"] not in cuentan and (f["empeoro"] or f["mejoro"])]
    # (b) una semilla que con main pasa su piso de estabilidad y sin el mecanismo no lo pasa también es
    # empeorar, aunque la caída media no supere el desvío (el desvío de la ablación lo infla esa semilla)
    crit = X.criterios().get(modo, {}).get(prueba, {}) or X.criterios().get("rapido", {}).get(PISO_DE.get(prueba, ""), {})
    cruza = []
    for met, piso in crit.get("piso", {}).items():
        menor = met in p.menor_es_mejor
        falla = lambda v: v is None or (v > piso if menor else v < piso)
        for s in sem:
            va = X.cargar(base_et, modo, prueba, s)["metricas"].get(met)
            vb = X.cargar(et, modo, prueba, s)["metricas"].get(met)
            if not falla(va) and falla(vb):
                cruza.append(dict(metrica=met, semilla=s, a=va, b=vb, piso=piso))
    peor = any(d["empeoro"] for d in dec) or bool(cruza)
    return dict(estado="empeora" if peor else "no_empeora", semillas=len(sem), decide=dec, cruza_piso=cruza,
                otras_marcadas=otras)


def evaluar(X, nombre, base_et, modo, prueba, correr_ok=True, base_ref=BASE) -> dict:
    """Estado de una (ablación, prueba): 'sin_uso', 'empeora', 'no_empeora' o 'pendiente'."""
    et = f"{base_et}~{nombre}"
    sem = list(X.SEMILLAS)

    def asegurar(fase):
        if correr_ok:
            for s in fase:
                if X.cargar(base_et, modo, prueba, s) is None:
                    _correr(modo, base_ref, prueba, [s])
                if X.cargar(et, modo, prueba, s) is None:
                    _correr(modo, base_ref, prueba, [s], nombre)
        pares = [(X.cargar(base_et, modo, prueba, s), X.cargar(et, modo, prueba, s)) for s in fase]
        return None if any(a is None or b is None for a, b in pares) else pares
    for fase in ((0, 1), tuple(s for s in sem if s not in (0, 1))):
        pares = asegurar(fase)
        if pares is None:
            return dict(estado="pendiente")
        if fase == (0, 1) and all(_iguales(a, b) for a, b in pares):
            return dict(estado="sin_uso", nota="idéntico en las semillas 0 y 1")
    r = _juzgar(X, base_et, et, modo, prueba, sem)
    # (c) antes de borrar: en una prueba barata que el mecanismo cambia, la misma regla con 20 semillas
    # (agregado tras sustituir y cerrar: con 5 semillas no empeoraban; con 20, la reversión de una
    # semilla pasa de 9.7 a 61 errores sin sustituir y tres semillas caen debajo de 0.90 en la
    # transitiva de 7 sin cerrar)
    if r["estado"] == "no_empeora" and X.costo_estimado(X._por_id()[prueba], modo, base_et) < BARATA_MIN:
        if asegurar(SEMILLAS_EXT) is None:
            return dict(r, estado="pendiente")
        r20 = _juzgar(X, base_et, et, modo, prueba, sem + list(SEMILLAS_EXT))
        r = dict(r20, cinco_semillas=r)
    return r


def correr(a) -> int:
    X = _est()
    base_et = X.preparar(a.base)["etiqueta"]
    noms = [x for x in (a.ablaciones.split(",") if a.ablaciones else ORDEN) if x]
    t0 = time.time()
    for nombre in noms:
        _, _, _, rap, comp = ABLACIONES[nombre]
        costo = lambda pr, modo: X.costo_estimado(X._por_id()[pr], modo, base_et)
        tareas = sorted([("rapido", pr) for pr in rap], key=lambda t: costo(t[1], t[0])) + \
            sorted([("completo", pr) for pr in comp], key=lambda t: costo(t[1], t[0]))
        for modo, pr in tareas:
            if a.minutos and (time.time() - t0) / 60 > a.minutos:
                print("tiempo agotado: se retoma desde la caché", flush=True)
                informe(a)
                return 0
            r = evaluar(X, nombre, base_et, modo, pr, base_ref=a.base)
            print(f"[{nombre}] {modo}/{pr}: {r['estado']}", flush=True)
            if r["estado"] == "empeora":
                break                                     # la decisión ya está: se queda
        informe(a, quiet=True)
    informe(a)
    return 0


def informe(a, quiet=False) -> int:
    X = _est()
    base_et = X.preparar(a.base)["etiqueta"]
    res = {}
    for nombre in ORDEN + sorted(EXTRA):
        que, donde, _, rap, comp = ABLACIONES[nombre]
        pr = {}
        for modo, lista in (("rapido", rap), ("completo", comp)):
            for p in lista:
                pr[f"{modo}/{p}"] = evaluar(X, nombre, base_et, modo, p, correr_ok=False)
        est = [r["estado"] for r in pr.values()]
        if "empeora" in est:
            dec = "se queda"
        elif not est or "pendiente" in est:
            dec = "pendiente" if est else "sin pruebas"
        else:
            dec = "se borra" + (" (ninguna prueba lo usa)" if all(e == "sin_uso" for e in est) else "")
        res[nombre] = dict(que=que, donde=donde, decision=dec, pruebas=pr)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resumen.json").write_text(json.dumps(dict(base=base_et, fecha=time.strftime("%Y-%m-%d %H:%M:%S"),
                                                      ablaciones=res), ensure_ascii=False, indent=1) + "\n")
    if not quiet:
        for nombre, r in res.items():
            det = "; ".join(f"{k}: {v['estado']}" + "".join(
                f" [{d['metrica']} {d['a']:.3f}->{d['b']:.3f}, ruido {d['ruido']:.3f}{' EMPEORA' if d['empeoro'] else ''}]"
                for d in v.get("decide", [])) for k, v in r["pruebas"].items() if v["estado"] != "pendiente")
            print(f"{nombre:16s} {r['decision']:12s} {det}")
    return 0


def listar(a) -> int:
    for i, (n, (que, donde, _, rap, comp)) in enumerate(ABLACIONES.items(), 1):
        print(f"{i:2d}. {n}: {que}\n    {donde}\n    rápido: {', '.join(rap) or '—'}; completo: {', '.join(comp) or '—'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="accion", required=True)
    c = sub.add_parser("correr")
    c.add_argument("--ablaciones", default="")
    c.add_argument("--base", default=BASE)
    c.add_argument("--minutos", type=float, default=None)
    i = sub.add_parser("informe")
    i.add_argument("--base", default=BASE)
    sub.add_parser("listar")
    a = ap.parse_args(argv)
    return dict(correr=correr, informe=informe, listar=listar)[a.accion](a)


if __name__ == "__main__":
    sys.exit(main())
