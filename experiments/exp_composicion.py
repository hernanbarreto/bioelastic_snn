"""Escalón E, razonamiento composicional: diagnóstico y diseño nuevo de entrada, salida y memoria.

Datos: los de `exp_external` (SCAN, MLC y bAbI en `ext_data/`, con la fuente exacta en ese
archivo). Mismo protocolo: el entorno muestra lo que hay para leer palabra por palabra
(`observe`), pide la salida un símbolo por vez y da el objetivo de cada símbolo (`feedback`).

Grupos
  diag          diagnóstico del diseño anterior en SCAN simple con el 1 % de los comandos (semilla
                0, exploratorio): por qué no ajusta ni lo visto (a), por qué no dice FIN (b),
                cuántos prototipos quedan para cuántos contenidos (c) y el multiconjunto (d).
                (results/composicion_diag.* se midió en agent/composicion, con los valores por
                defecto de la punta de agent/razonamiento3; ver el docstring de exp_external.)
  scan_imitate  modo serial en SCAN al 1 %, en validación: peso de la imitación de la búsqueda.
  mini_traj     composición 2: trayectoria entera en mini-SCAN; fija los sesgos reuse y far (validación).
  scan_imitate8 P0 de composición 2: la imitación paso a paso en SCAN al 8 %, validación de 167
                comandos, 3 semillas, con el desglose de las explicaciones de los errores de estrategia.
  mini          modo serial en mini-SCAN (juguete propio), 3 semillas, imitate 1 y 3.
  scan_exp1     curva del experimento 1 (1-8 %, 3 semillas, mismas pasadas), test tocado una vez.

  python -I experiments/exp_composicion.py <grupo> [...]     (OMP_NUM_THREADS=1, nice -n 10)
  (resultados en results/composicion_<grupo>.csv y .json; cada condición terminada queda en
  results/composicion_<grupo>.parts.json y se salta al volver a correr)
"""
from __future__ import annotations

import copy
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import exp_external as X  # noqa: E402
import exp_metalearning as M  # noqa: E402
import exp_reasoning3 as R3  # noqa: E402
from bioelastic.thinker import ACTION_NAMES, BACK, FOLLOW, JUDGE, RETURN, SAY, Thinker  # noqa: E402
from common import RESULTS, CsvLog  # noqa: E402

NAMES = ACTION_NAMES + ("retroceder",)


class Store(R3.Store):
    """`exp_reasoning3.Store` con el prefijo de esta ronda (results/composicion_<grupo>.*)."""

    def __init__(self, group: str):
        self.group = group
        self.path = RESULTS / f"composicion_{group}.parts.json"
        self.parts = json.load(open(self.path)) if self.path.exists() else {}

    def finish(self, summary=None):
        log = CsvLog(f"composicion_{self.group}", R3.HEADER)
        for part in self.parts.values():
            for r in part["rows"]:
                log._w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in r])
        log.close()
        obj = summary if summary is not None else {k: v["summary"] for k, v in self.parts.items()}
        with open(RESULTS / f"composicion_{self.group}.json", "w") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False, default=M._jsonable)


# ====================================================================== diagnóstico (diseño anterior)
class _Probe(Thinker):
    """El Thinker de siempre, con contadores para el diagnóstico (no cambia lo que hace)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.n_correct = Counter()       # correcciones de conocimiento: marcadas / escritas
        self.say_keys = defaultdict(set)  # contenido de DECIR -> objetivos que recibió

    def _correct(self, mod, c, target, cue, episode, refresh):
        if mod == "say" and self.consolidate == "explicacion" and len(c[0]):
            from bioelastic.thinker import _key
            alt, n = self._tags.get((("say", _key(c)), cue), (None, 0))
            n = n + 1 if alt == target else 1
            self.n_correct["marcada (sin escribir)" if n < self.capture else "escrita"] += 1
        return super()._correct(mod, c, target, cue, episode, refresh)


def diag_scan(pct=1, seed=0, n_eval=200):
    """Corre el diseño anterior (BASE de exp_external) en SCAN simple al `pct` % y mide las
    cuatro causas en el código."""
    from bioelastic.thinker import _key
    d = X.SCAN / "simple_split" / "size_variations"
    train = X.scan_read(d / f"tasks_train_simple_p{pct}.txt")
    test = X.scan_read(d / f"tasks_test_simple_p{pct}.txt")
    rng = np.random.default_rng(seed)
    V = X.scan_vocab()
    EOS = V["<fin>"]
    net = _Probe(len(V), seed=seed, **X.BASE)
    fin_steps = Counter()                  # en los pasos cuyo objetivo es FIN: acción final y si dijo FIN
    final = Counter()                      # acción con que respondió cada símbolo (entrenamiento)
    outcome = Counter()                    # aciertos / errores, y de los errores: estrategia o conocimiento
    t0 = time.time()
    for i in rng.permutation(len(train)):
        cmd, acts = train[int(i)]
        net.reset()
        for w in cmd:
            net.observe(V[w])
        net.observe(None)
        q = tuple(V[w] for w in cmd)
        gold = [V[a] for a in acts] + [EOS]
        for t, y in enumerate(gold):
            b0 = net.blame.copy()
            out = net.answer(q + (V[f"<pos{t}>"],), explore=True)
            a = net._path[-1]
            if a == SAY:
                net.say_keys[_key(net._cf)].add(y)
            net.feedback(target=y)
            final[NAMES[a]] += 1
            db = net.blame - b0
            outcome["acierto" if out == y else ("error de estrategia" if db[0] else "error de conocimiento")] += 1
            if y == EOS:
                fin_steps[(NAMES[a], out == EOS)] += 1
    secs = time.time() - t0
    net.reset(); net.plastic = False
    # (c) cuántos contenidos distintos llegó a ver DECIR, cuántos con más de un objetivo, y
    # cuántos prototipos quedaron; fusión: contenidos con objetivos distintos que gana la
    # misma neurona
    keys = list(net.say_keys.items())
    multi = sum(len(v) > 1 for _, v in keys)
    win_targets = defaultdict(set)
    for k, ys in keys:
        idx = np.frombuffer(k, dtype=np.int64)
        v = net.say.layer.forward(idx, np.ones(len(idx), dtype=np.float32))
        if len(v.winners) and not v.novel:
            win_targets[int(v.winners[0])].update(ys)
    fused = sum(len(v) > 1 for v in win_targets.values())

    def evaluate(items):
        r = dict(exact=[], token=[], length_ok=[], no_fin=[])
        for cmd, acts in items:
            ok, outs = X.scan_item(net, cmd, acts, V, False, free=True)
            g = [V[a] for a in acts]
            r["exact"].append(ok)
            r["token"].append(np.mean([j < len(outs) and outs[j] == x for j, x in enumerate(g)]))
            r["length_ok"].append(len(outs) == len(g))
            r["no_fin"].append(len(outs) >= X.SCAN_MAX)
        return {k: float(np.mean(v)) for k, v in r.items()}
    seen = [train[int(i)] for i in rng.permutation(len(train))[:n_eval]]
    te = [test[int(i)] for i in rng.permutation(len(test))[:n_eval]]
    return dict(train=evaluate(seen), test=evaluate(te), secs=secs, final={k: int(v) for k, v in final.items()},
                outcome={k: int(v) for k, v in outcome.items()},
                corrections={k: int(v) for k, v in net.n_correct.items()},
                fin_steps={f"{a} | dijo FIN={ok}": int(n) for (a, ok), n in fin_steps.items()},
                say_contents=len(keys), say_contents_multi=multi, say_neurons=int(net.say.layer.n),
                winners_with_several_targets=fused, winners_used=len(win_targets),
                bag_ambiguity_train=X.scan_bag_ambiguity(train), bag_ambiguity_test=X.scan_bag_ambiguity(te))


def group_diag(pcts=(1,), seed=0):
    st = Store("diag")
    HEAD = "E0 diagnóstico del diseño anterior, SCAN simple"
    SYS = f"Thinker (valores por defecto de la punta + contexto temporal), semilla {seed} (exploratorio, 1 semilla)"
    for pct in pcts:
        def fn(log, pct=pct):
            r = diag_scan(pct, seed)
            T = f"{pct} %, una pasada"
            for part in ("train", "test"):
                for k, v in r[part].items():
                    log.row(HEAD, SYS, T + (", comandos vistos (200)" if part == "train" else ", test (200)"), k, v, 0.0, 1)
            n = sum(r["outcome"].values())
            for k, v in sorted(r["outcome"].items()):
                log.row(HEAD, SYS, T + ", símbolos del entrenamiento", f"fracción: {k}", v / n, 0.0, 1)
            for k, v in sorted(r["final"].items()):
                log.row(HEAD, SYS, T + ", acción con que respondió (entrenamiento)", k, v / n, 0.0, 1)
            nc = sum(r["corrections"].values())
            for k, v in sorted(r["corrections"].items()):
                log.row(HEAD, SYS, T + ", correcciones de DECIR", f"fracción {k} (de {nc})", v / max(nc, 1), 0.0, 1)
            nf = sum(r["fin_steps"].values())
            for k, v in sorted(r["fin_steps"].items()):
                log.row(HEAD, SYS, T + ", pasos cuyo objetivo es FIN", k, v / max(nf, 1), 0.0, 1)
            for k in ("say_contents", "say_contents_multi", "say_neurons", "winners_used", "winners_with_several_targets"):
                log.row(HEAD, SYS, T + ", memoria de largo plazo", k, float(r[k]), 0.0, 1)
            log.row(HEAD, SYS, T, "multiconjunto ambiguo (train)", r["bag_ambiguity_train"], 0.0, 1)
            return r
        st.run(f"diag scan {pct}% semilla {seed}", fn)
    st.finish()


# ====================================================================== modo serial
# El Thinker lee la oración palabra por palabra (`observe`) y después responde sin pregunta
# (`answer(None)`): la pregunta de cada respuesta es un ancla sobre la oración leída, que persiste
# entre respuestas del episodio (ver el docstring de `bioelastic.thinker`). El entorno ya no le
# muestra la posición ordinal del símbolo que toca. Se entrena sin exploración: los errores los
# explica la búsqueda retrospectiva.
SERIAL = dict(memory=True, judge=True, copy=False, speak=False, back=True, prev_io=False, cogmap=False,
              modulators=False, max_steps=10, budget=128,
              serial=dict(glance=(-3, 0), ctl=(-4, 4), dwell=10, prior=3.0, xsit=0.3, gist=False, realign=True,
                          imitate=3.0, traj=False))     # paso a paso (la trayectoria, por defecto: TRAJ)
SERIAL_KEYS = ("glance", "ctl", "dwell", "prior", "xsit", "gist", "realign", "ret", "cls", "trial_td", "reuse", "td_actor", "imitate",
               "traj", "beam", "far")


def cfg(**over):
    """Configuración serial con cambios: las claves de `serial` van dentro del dict."""
    c = dict(SERIAL)
    sc = dict(c["serial"])
    for k in list(over):
        if k in SERIAL_KEYS:
            sc[k] = over.pop(k)
    c.update(over)
    c["serial"] = sc
    return c


class _Tally(Thinker):
    """Thinker con un desglose de las explicaciones de sus errores de estrategia: con qué acción
    termina el camino que halló la búsqueda, si movió el ancla, a qué distancia miró y si la
    palabra ya se había dicho en esta producción (no cambia lo que hace)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.expl = Counter()
        self._last_sol = None

    def _search(self, target, start=None, over=None, refute=False, *a, **kw):
        r = super()._search(target, start, over, refute, *a, **kw)
        if start is None and not refute:
            self._last_sol = (r, self._sol_focus, self._q[0][0] if self._q else None)
        return r

    def feedback(self, target=None, reward=None, **kw):
        b0 = int(self.blame[0])
        self._last_sol = None
        super().feedback(target=target, reward=reward, **kw)
        if self.serial and int(self.blame[0]) > b0 and self._last_sol and self._last_sol[0]:
            paths, f, f0 = self._last_sol
            path = paths[0]
            a = int(path[-1][2])
            moves = sum(int(x[2]) in (FOLLOW, BACK, RETURN) for x in path)
            m = "mueve el ancla" if moves else "sin mover el ancla"
            if a == JUDGE:
                kind = f"juzgar ({m})"
            else:
                r = self._glance_of(a)
                q = f.p + r
                reuse = q < len(f.said) and f.said[q] >= 1
                where = "en el ancla" if r == 0 else (f"mirada a {abs(r)}" if abs(r) == 1 else "mirada a 2 o más")
                kind = f"decir {where} ({m})"
                self.expl["(decir) palabra ya dicha en esta producción"] += int(reuse)
                self.expl["(decir) total"] += 1
            self.expl[kind] += 1
            self.expl["total"] += 1


def scan_vocab_serial():
    words = ["jump", "walk", "run", "look", "turn", "left", "right", "opposite", "around", "twice", "thrice", "and", "after"]
    acts = ["I_JUMP", "I_WALK", "I_RUN", "I_LOOK", "I_TURN_LEFT", "I_TURN_RIGHT"]
    return {w: i for i, w in enumerate(words + acts + ["<fin>"])}


def serial_item(net, cmd, acts, V, learn, free=False, max_len=X.SCAN_MAX, log=None):
    """Un comando = un episodio: se lee palabra por palabra, con un silencio al final, y después
    se produce la salida un símbolo por vez hasta FIN. Aprendiendo, con el objetivo de cada
    símbolo; `free`: congelado y sin objetivo, corta en FIN o en `max_len` símbolos."""
    EOS = V["<fin>"]
    net.reset()
    for w in cmd:
        net.observe(V[w])
    net.observe(None)
    gold = [V[a] for a in acts] + [EOS]
    outs = []
    for t in range(max_len + 1 if free else len(gold)):
        out = net.answer(None, explore=learn and not free)
        if log is not None:
            log.append(("-".join(net.action_names()[a] for a in net._path), int(out), net._ptr.p, net._ptr.d - 1))
        if free:
            if out == EOS:
                return outs == gold[:-1], outs
            outs.append(out)
        else:
            net.feedback(target=gold[t])
            outs.append(out)
    return (outs == gold if not free else False), (outs if free else [o for o in outs if o != EOS])


def scan_eval(net, items, V, by_template=True):
    r = dict(exact=[], token=[], length_ok=[], no_fin=[], by={})
    for cmd, acts in items:
        ok, outs = serial_item(net, cmd, acts, V, False, free=True)
        g = [V[a] for a in acts]
        r["exact"].append(ok)
        r["token"].append(np.mean([j < len(outs) and outs[j] == x for j, x in enumerate(g)]))
        r["length_ok"].append(len(outs) == len(g))
        r["no_fin"].append(len(outs) > X.SCAN_MAX)
        L = len(acts)
        r["by"].setdefault("largo " + ("1-2" if L <= 2 else "3-4" if L <= 4 else "5-8" if L <= 8 else "9-16" if L <= 16 else "17+"), []).append(ok)
        if by_template:
            r["by"].setdefault(X.scan_template(cmd), []).append(ok)
            conj = "after" if "after" in cmd else ("and" if "and" in cmd else "sin conjunción")
            r["by"].setdefault(f"conjunción: {conj}", []).append(ok)
    return {k: (float(np.mean(v)) if k != "by" else {t: (float(np.mean(x)), len(x)) for t, x in v.items()}) for k, v in r.items()}


# Diagnóstico P1 (sólo ahí): el léxico de SCAN dado de entrada. Es información de la tarea que el
# mecanismo no usa: sirve para separar «no representable» de «no se aprende».
SCAN_LEXICON = {"jump": "I_JUMP", "walk": "I_WALK", "run": "I_RUN", "look": "I_LOOK",
                "left": "I_TURN_LEFT", "right": "I_TURN_RIGHT"}


def give_lexicon(net, V, lexicon, fin="<fin>"):
    """Escribe el léxico (palabra -> símbolo) y el juicio «terminé» como conocimiento establecido
    (diagnóstico: no es aprendizaje)."""
    from bioelastic.thinker import _key, _ptr
    for w, a in lexicon.items():
        for _ in range(3):
            net.teach_content((V[w],), V[a])
    f = _ptr(((0,),), 0)
    js = net._base(net._state(0, -1, 0, f, net._recall(f), frozenset()))
    for _ in range(3):
        net.judge.forward(js)
        net.judge.teach(V[fin])
    o = int(net.judge.peek(js))
    net.M.observe(("judge", _key(js)), o)
    net.M.outcome(("judge", _key(js)), o, True)


def lexicon_ok(net, V, lexicon):
    """Cuántas palabras del léxico tienen establecido su significado correcto."""
    return sum(net._know(net._content((V[w],))) == (V[a], True) for w, a in lexicon.items())


def scan_serial_run(pct, seed, conf=None, passes=1, n_test=1000, n_seen=300, val=False, explore=False, curve_every=0,
                    cls=None, lexicon=None):
    """Experimento 1 de Lake y Baroni (2018) con el modo serial. `val`: se separa el 10 % del
    train (al azar, con la semilla) como validación; se entrena con el resto y se mide en esa
    validación (el test no se toca). Si no, se entrena con todo el train y se mide en una muestra
    al azar de `n_test` comandos del test (desviación declarada: el artículo usa el test entero)."""
    d = X.SCAN / "simple_split" / "size_variations"
    train = X.scan_read(d / f"tasks_train_simple_p{pct}.txt")
    rng = np.random.default_rng(seed)
    V = scan_vocab_serial()
    order = rng.permutation(len(train))
    if val:
        n_val = max(1, len(train) // 10)
        held = [train[int(i)] for i in order[:n_val]]
        train = [train[int(i)] for i in order[n_val:]]
    else:
        train = [train[int(i)] for i in order]
    net = (cls or Thinker)(len(V), seed=seed, **(conf or SERIAL))
    if lexicon:
        give_lexicon(net, V, lexicon)
    t0 = time.time(); c0 = time.process_time(); steps = 0; online = []; curve = []; per_pass = []
    for ps in range(passes):
        e0 = int(net.expanded)
        for j in (rng.permutation(len(train)) if ps else range(len(train))):
            cmd, acts = train[int(j)]
            online.append(serial_item(net, cmd, acts, V, explore)[0]); steps += len(acts) + 1
        ts = getattr(net, "traj_stats", {})
        per_pass.append(dict(expanded=int(net.expanded) - e0, online=float(np.mean(online[-len(train):])),
                             **{k: sum(v for (m, _), v in ts.items() if m == k)
                                for k in ("episodios", "episodios con el haz vacío", "veces que se vació")}))
        if val and curve_every and (ps + 1) % curve_every == 0 and ps + 1 < passes:
            fz = copy.deepcopy(net); fz.reset(); fz.plastic = False
            curve.append((ps + 1, scan_eval(fz, held, V, False)["exact"], scan_eval(fz, train[:100], V, False)["exact"]))
            print(f"  pasada {ps + 1}: validación {curve[-1][1]:.3f}, train (100) {curve[-1][2]:.3f}", flush=True)
    secs = time.time() - t0; cpu = time.process_time() - c0
    net.reset(); net.plastic = False
    seen = [train[int(i)] for i in rng.permutation(len(train))[:n_seen]]
    out = dict(seen=scan_eval(net, seen, V, False), n_train=len(train), passes=passes, train_seconds=secs,
               ms_per_step=secs / max(steps, 1) * 1e3, online_last=float(np.mean(online[-max(len(online) // 5, 1):])),
               stats=net.stats(), blame=net.blame.tolist(), curve=curve, explore=explore,
               expl=dict(getattr(net, "expl", {})), n_presentations=len(online), per_pass=per_pass,
               cpu_ms_per_step=cpu / max(steps, 1) * 1e3, expanded_per_step=int(net.expanded) / max(steps, 1),
               traj_stats={" | ".join(k): v for k, v in getattr(net, "traj_stats", {}).items()},
               lexicon_ok=lexicon_ok(net, V, SCAN_LEXICON))
    if val:
        out["val"] = scan_eval(net, held, V)
    else:
        test = X.scan_read(d / f"tasks_test_simple_p{pct}.txt")
        te = [test[int(i)] for i in np.random.default_rng(10_000 + seed).permutation(len(test))[:n_test]]
        t1 = time.time()
        out["test"] = scan_eval(net, te, V)
        out["test_seconds"] = time.time() - t1
        out["n_test"] = len(te)
    return out


SCAN_PASSES = 20    # elegido en validación al 1 % (10/20/30 pasadas: 0.00/0.05/0.00, exploratorio)


def group_scan_exp1(pcts=(1, 2, 4, 8), seeds=(0, 1, 2), passes=SCAN_PASSES):
    """Experimento 1 de Lake y Baroni (2018) con el modo serial: el train de cada proporción,
    `passes` pasadas en línea (las mismas en todos los puntos de la curva; presentaciones =
    comandos x pasadas, el artículo usó 100 000), test congelado sobre una muestra fija de 1000
    comandos del test de esa proporción (desviación declarada: el artículo usa el test entero),
    tocado una vez. Una condición por (proporción, semilla)."""
    st = Store("scan_exp1")
    HEAD = "E2 SCAN, experimento 1 (proporción de comandos), modo serial"
    for pct in pcts:
        for sd in seeds:
            def fn(log, pct=pct, sd=sd):
                r = scan_serial_run(pct, sd, SERIAL, passes=passes, n_test=1000, n_seen=300)
                SYS = f"Thinker serial, semilla {sd}"
                T = f"{pct} % ({r['n_train']} comandos x {passes} pasadas = {r['n_train'] * passes} presentaciones)"
                for part, label in (("seen", "comandos vistos (300)"), ("test", "test (muestra de 1000)")):
                    for k in ("exact", "token", "length_ok", "no_fin"):
                        log.row(HEAD, SYS, T + ", " + label, k, float(r[part][k]), 0.0, 1)
                for t_, (v, n) in sorted(r["test"]["by"].items()):
                    log.row(HEAD, SYS, T + ", test por tipo", f"{t_} (n={n})", v, 0.0, 1)
                log.row(HEAD, SYS, T, "ms por símbolo (entrenamiento)", r["ms_per_step"], 0.0, 1)
                if pct in X.SCAN_EXP1_PUBLISHED:
                    log.row(HEAD, "seq2seq, mejor en conjunto (publicado, 100 000 presentaciones; no equivalente)",
                            f"{pct} %", "secuencia exacta, test completo", X.SCAN_EXP1_PUBLISHED[pct], 0.0, 0)
                return r
            st.run(f"scan exp1 {pct}% semilla {sd}", fn)
    st.finish()


def group_scan_imitate(gains=(1.0, 3.0, 5.0), pct=1, seed=0, passes=30, every=10):
    """Hipótesis del jefe de equipo: el control imita el camino que halló la búsqueda
    retrospectiva con más peso que el TD. SCAN al `pct` %, en validación (10 % del train, el
    test no se toca), una semilla (exploratorio), las mismas pasadas para cada peso."""
    st = Store("scan_imitate")
    HEAD = "E1 SCAN, imitación de la búsqueda (validación)"
    for g in gains:
        def fn(log, g=g):
            r = scan_serial_run(pct, seed, cfg(imitate=g), passes=passes, n_seen=100, val=True, curve_every=every)
            SYS = f"Thinker serial, imitate={g}, semilla {seed} (exploratorio, 1 semilla)"
            pres = r["n_train"] * passes
            for ps, v, tr in r["curve"]:
                T = f"{pct} %, {ps} pasadas ({r['n_train'] * ps} presentaciones)"
                log.row(HEAD, SYS, T, "secuencia exacta, validación", v, 0.0, 1)
                log.row(HEAD, SYS, T, "secuencia exacta, vistos (100)", tr, 0.0, 1)
            T = f"{pct} %, {passes} pasadas ({pres} presentaciones)"
            for part, label in (("seen", "vistos (100)"), ("val", "validación (" + str(len(r["val"]["by"]) and sum(n for _, n in [r["val"]["by"].get("conjunción: and", (0, 0)), r["val"]["by"].get("conjunción: after", (0, 0)), r["val"]["by"].get("conjunción: sin conjunción", (0, 0))])) + ")")):
                for k in ("exact", "token", "length_ok", "no_fin"):
                    log.row(HEAD, SYS, T + ", " + label, k, float(r[part][k]), 0.0, 1)
            n = sum(r["blame"])
            log.row(HEAD, SYS, T, "errores explicados por estrategia (fracción de los errores)", r["blame"][0] / max(n, 1), 0.0, 1)
            log.row(HEAD, SYS, T, "ms por símbolo (entrenamiento)", r["ms_per_step"], 0.0, 1)
            return r
        st.run(f"imitate {g} {pct}% semilla {seed}", fn)
    st.finish()


# Sesgos declarados de la alineación (`reuse`: uno a uno; `far`: el ancla sobre la palabra que se
# dice), fijados en mini-SCAN con la mitad de validación de los comandos no vistos (grupo mini_traj,
# 3 semillas, haz 2): (reuse, far) = (0, 0) 0.902, (1, 0) 0.971, (0, 0.5) 0.914, (1, 0.5) 0.997.
# Haz 2: con 4, 3.6 veces los ms de CPU por símbolo de la imitación paso a paso (tope del plan: 3).
TRAJ = dict(traj=True, beam=2, reuse=1.0, far=0.5)


def group_scan_imitate8(gains=(1.0, 3.0, 5.0), seeds=(0, 1, 2), pct=8, passes=10, every=5, traj=None):
    """Composición 2, P0 (y P2 con `traj`): la imitación paso a paso (o de la trayectoria entera, con
    `traj` = las opciones de la alineación) en SCAN al `pct` %, en validación (10 % del train,
    separado con la semilla; el test no se toca), 3 semillas, las mismas pasadas para cada peso, con
    el desglose de las explicaciones de los errores de estrategia (paso a paso) o de cuántas veces
    se vació el haz (trayectoria)."""
    kind = "trayectoria entera" if traj else "imitación paso a paso"
    st = Store(f"scan_traj{pct}" if traj else f"scan_imitate{pct}")
    HEAD = f"E2 {'P2' if traj else 'P0'} SCAN {pct} %, {kind} (validación)"
    for g in gains:
        for sd in seeds:
            def fn(log, g=g, sd=sd):
                r = scan_serial_run(pct, sd, cfg(imitate=g, **(traj or {})), passes=passes, n_seen=100, val=True,
                                    curve_every=every, cls=None if traj else _Tally)
                SYS = f"Thinker serial, {kind}, imitate={g}" + (f", {traj}" if traj else "") + f", semilla {sd}"
                n_val = sum(n for k, (_, n) in r["val"]["by"].items() if k.startswith("largo"))
                for ps, v, tr in r["curve"]:
                    T = f"{ps} pasadas ({r['n_train'] * ps} presentaciones)"
                    log.row(HEAD, SYS, T, f"secuencia exacta, validación ({n_val})", v, 0.0, 1)
                    log.row(HEAD, SYS, T, "secuencia exacta, vistos (100)", tr, 0.0, 1)
                T = f"{passes} pasadas ({r['n_train'] * passes} presentaciones)"
                for part, label in (("seen", "vistos (100)"), ("val", f"validación ({n_val})")):
                    for k in ("exact", "token", "length_ok", "no_fin"):
                        log.row(HEAD, SYS, T + ", " + label, k, float(r[part][k]), 0.0, 1)
                for t_, (v, n) in sorted(r["val"]["by"].items()):
                    log.row(HEAD, SYS, T + ", validación por tipo", f"{t_} (n={n})", v, 0.0, 1)
                n = sum(r["blame"])
                log.row(HEAD, SYS, T, "errores explicados por estrategia (fracción de los errores)", r["blame"][0] / max(n, 1), 0.0, 1)
                tot = max(r["expl"].get("total", 0), 1)
                for k, v in sorted(r["expl"].items()):
                    if k != "total":
                        den = max(r["expl"].get("(decir) total", 0), 1) if k.startswith("(decir) palabra") else tot
                        log.row(HEAD, SYS, T + ", explicaciones de los errores de estrategia", k, v / den, 0.0, 1)
                log.row(HEAD, SYS, T, "ms por símbolo (entrenamiento)", r["ms_per_step"], 0.0, 1)
                log.row(HEAD, SYS, T, "ms de CPU por símbolo (entrenamiento)", r["cpu_ms_per_step"], 0.0, 1)
                log.row(HEAD, SYS, T, "nodos expandidos por símbolo", r["expanded_per_step"], 0.0, 1)
                for k, v in sorted(r["traj_stats"].items()):
                    log.row(HEAD, SYS, T + ", alineación (todas las pasadas)", k, float(v), 0.0, 1)
                return r
            st.run(f"imitate {g} {pct}% semilla {sd}", fn)
    if all(st.done(f"imitate {g} {pct}% semilla {sd}") for g in gains for sd in seeds):
        for g in gains:
            res = [st.get(f"imitate {g} {pct}% semilla {sd}") for sd in seeds]
            log = R3.RowLog()
            v = [r["val"]["exact"] for r in res]
            c = [r["curve"][0][1] for r in res if r["curve"]]
            SYS = f"Thinker serial, {kind}, imitate={g}"
            log.row(HEAD, SYS, f"{passes} pasadas", "secuencia exacta, validación (media de semillas)",
                    float(np.mean(v)), float(np.std(v)), len(v))
            if c:
                log.row(HEAD, SYS, f"{every} pasadas", "secuencia exacta, validación (media de semillas)",
                        float(np.mean(c)), float(np.std(c)), len(c))
            fr = [r["blame"][0] / max(sum(r["blame"]), 1) for r in res]
            log.row(HEAD, SYS, f"{passes} pasadas", "errores explicados por estrategia", float(np.mean(fr)), float(np.std(fr)), len(fr))
            st.parts[f"resumen imitate {g}"] = dict(rows=log.rows, summary=dict(val=v, val_curve=c, strategy=fr))
    st.finish()


# ====================================================================== mini-SCAN (juguete propio)
# Gramática chica para iterar rápido sobre el mecanismo, no una prueba externa: U en {a, b, c, d}
# -> {A, B, C, D}; V = U | U left (L U) | U twice (U U); C = V | V and V | V after V (V2 V1).
MINI_U = ("a", "b", "c", "d")


def mini_commands():
    import itertools
    P = []
    for u in MINI_U:
        P += [((u,), (u.upper(),)), ((u, "left"), ("L", u.upper())), ((u, "twice"), (u.upper(),) * 2)]
    cmds = list(P)
    for (c1, o1), (c2, o2) in itertools.product(P, P):
        cmds += [(c1 + ("and",) + c2, o1 + o2), (c1 + ("after",) + c2, o2 + o1)]
    return cmds


def mini_run(seed=0, frac=0.3, passes=15, conf=None):
    """Entrena con una fracción al azar de los 300 comandos (sin exploración) y mide exacta,
    congelado, en lo visto y en el resto."""
    words = list(MINI_U) + ["left", "twice", "and", "after"]
    V = {w: i for i, w in enumerate(words + ["A", "B", "C", "D", "L", "<fin>"])}
    rng = np.random.default_rng(seed)
    cmds = mini_commands()
    idx = rng.permutation(len(cmds))
    k = int(frac * len(cmds))
    tr, te = [cmds[i] for i in idx[:k]], [cmds[i] for i in idx[k:]]
    net = Thinker(len(V), seed=seed, **(conf or SERIAL))
    t0 = time.process_time(); steps = 0
    for _ in range(passes):
        for i in rng.permutation(len(tr)):
            serial_item(net, *tr[i], V, True, max_len=12); steps += len(tr[i][1]) + 1
    cpu = time.process_time() - t0
    exp_ = int(net.expanded)
    net.reset(); net.plastic = False
    oks = lambda items: [serial_item(net, c, o, V, False, free=True, max_len=12)[0] for c, o in items]  # noqa: E731
    ok_te = oks(te)
    h = len(te) // 2                     # el resto, partido en dos mitades al azar (con la semilla): la
    return dict(train=float(np.mean(oks(tr))), test=float(np.mean(ok_te)), n_train=len(tr), passes=passes,
                val=float(np.mean(ok_te[:h])), test_b=float(np.mean(ok_te[h:])),   # primera elige, la segunda no se mira
                cpu_ms_per_symbol=cpu / max(steps, 1) * 1e3, expanded_per_symbol=exp_ / max(steps, 1),
                traj_stats={" | ".join(k): v for k, v in getattr(net, "traj_stats", {}).items()})


def group_p1(pct=8, seeds=(0,), passes=10, every=2, imitate=3.0, traj=None):
    """Composición 2, P1 (diagnóstico): techo del control. El léxico de SCAN y el juicio «terminé»
    se dan establecidos de entrada (información de la tarea usada sólo acá, declarada) y el control
    aprende sólo imitando las trayectorias alineadas (sin el actor por TD). Cobertura: fracción de
    los episodios de cada pasada en los que la alineación explicó todos los objetivos (el haz nunca
    se vació). Ajuste: exacta congelada en lo visto y en la validación. Separa «no representable»
    de «no se aprende»."""
    traj = traj or TRAJ
    st = Store(f"p1_techo{pct}")
    HEAD = f"E2 P1 techo del control, SCAN {pct} % (léxico dado, sólo imitación de la trayectoria)"
    for sd in seeds:
        def fn(log, sd=sd):
            r = scan_serial_run(pct, sd, cfg(imitate=imitate, td_actor=False, **traj), passes=passes, n_seen=100,
                                val=True, curve_every=every, lexicon=SCAN_LEXICON)
            SYS = f"Thinker serial, léxico dado, sólo imitación, imitate={imitate}, {traj}, semilla {sd}" + \
                (" (exploratorio, 1 semilla)" if len(seeds) == 1 else "")
            prev = dict(episodios=0, **{"episodios con el haz vacío": 0})
            for i, pp in enumerate(r["per_pass"]):
                ne = pp["episodios"] - prev["episodios"]
                nd = pp["episodios con el haz vacío"] - prev["episodios con el haz vacío"]
                prev = pp
                log.row(HEAD, SYS, f"pasada {i + 1}", "cobertura: episodios sin que se vacíe el haz", 1.0 - nd / max(ne, 1), 0.0, 1)
                log.row(HEAD, SYS, f"pasada {i + 1}", "secuencia exacta en línea (train)", pp["online"], 0.0, 1)
            for ps, v, tr in r["curve"]:
                log.row(HEAD, SYS, f"{ps} pasadas", "secuencia exacta, validación", v, 0.0, 1)
                log.row(HEAD, SYS, f"{ps} pasadas", "secuencia exacta, vistos (100)", tr, 0.0, 1)
            T = f"{passes} pasadas ({r['n_train'] * passes} presentaciones)"
            for part, label in (("seen", "vistos (100)"), ("val", "validación")):
                for k in ("exact", "token", "length_ok", "no_fin"):
                    log.row(HEAD, SYS, T + ", " + label, k, float(r[part][k]), 0.0, 1)
            for t_, (v, n) in sorted(r["val"]["by"].items()):
                log.row(HEAD, SYS, T + ", validación por tipo", f"{t_} (n={n})", v, 0.0, 1)
            for k, v in sorted(r["traj_stats"].items()):
                log.row(HEAD, SYS, T + ", alineación (todas las pasadas)", k, float(v), 0.0, 1)
            log.row(HEAD, SYS, T, "palabras del léxico establecidas al final (de 6)", float(r["lexicon_ok"]), 0.0, 1)
            log.row(HEAD, SYS, T, "ms de CPU por símbolo", r["cpu_ms_per_step"], 0.0, 1)
            log.row(HEAD, SYS, T, "nodos expandidos por símbolo", r["expanded_per_step"], 0.0, 1)
            return r
        st.run(f"p1 {pct}% semilla {sd}", fn)
    st.finish()


def group_mini_traj(seeds=(0, 1, 2), priors=((0.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, 0.5)), imitate=3.0, beam=2,
                    tag="mini_traj"):
    """Composición 2, tarea 2: imitación de la trayectoria entera (`serial["traj"]`) en mini-SCAN,
    para fijar los sesgos declarados `reuse` (uno a uno) y `far` (el ancla sobre la palabra que se
    dice). Se eligen con la primera mitad de los comandos no vistos («val»); la segunda («test_b»)
    no se mira para elegir. Referencia con las mismas semillas: la imitación paso a paso."""
    st = Store(tag)
    HEAD = "E2 mini-SCAN (juguete propio, 90 comandos x 15 pasadas), imitación de la trayectoria"
    conds = [("paso a paso", cfg(imitate=imitate))]
    conds += [(f"trayectoria, reuse={ru}, far={fa}", cfg(imitate=imitate, traj=True, beam=beam, reuse=ru, far=fa))
              for ru, fa in priors]
    for label, conf in conds:
        def fn(log, label=label, conf=conf):
            res = [mini_run(sd, conf=conf) for sd in seeds]
            SYS = f"Thinker serial, {label}, imitate={imitate}" + (f", haz {beam}" if "trayectoria" in label else "")
            for k in ("train", "val", "test_b", "test", "cpu_ms_per_symbol", "expanded_per_symbol"):
                v = [r[k] for r in res]
                log.row(HEAD, SYS, "90 comandos x 15 pasadas (1 350 presentaciones)", k, float(np.mean(v)), float(np.std(v)), len(v))
            return dict({k: [r[k] for r in res] for k in ("train", "val", "test_b", "test", "cpu_ms_per_symbol",
                                                           "expanded_per_symbol", "traj_stats")})
        st.run(f"mini {label} imitate {imitate}" + (f" haz {beam}" if "trayectoria" in label else ""), fn)
    st.finish()


def group_mini(seeds=(0, 1, 2), gains=(1.0, 3.0)):
    st = Store("mini")
    HEAD = "E1 mini-SCAN (gramática de juguete propia, 30 % del train, 15 pasadas)"
    for g in gains:
        def fn(log, g=g):
            res = [mini_run(sd, conf=cfg(imitate=g)) for sd in seeds]
            for k in ("train", "test"):
                v = [r[k] for r in res]
                log.row(HEAD, f"Thinker serial, imitate={g}", f"{res[0]['n_train']} comandos x 15 pasadas",
                        f"secuencia exacta, {k}", float(np.mean(v)), float(np.std(v)), len(v))
            return dict(train=[r["train"] for r in res], test=[r["test"] for r in res])
        st.run(f"mini imitate {g}", fn)
    st.finish()


GROUPS = {"diag": group_diag, "scan_exp1": group_scan_exp1, "scan_imitate": group_scan_imitate,
          "mini": group_mini, "scan_imitate8": group_scan_imitate8, "mini_traj": group_mini_traj,
          "p1": group_p1, "scan_traj8": lambda: group_scan_imitate8(traj=TRAJ)}


def main():
    for g in sys.argv[1:] or ["diag"]:
        t0 = time.time()
        GROUPS[g]()
        print(f"[{g}] {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
