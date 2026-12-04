"""Composición 3, diagnóstico del estado del control en modo serial (no es un experimento de la red).

Pregunta: ¿el estado que ve el control puede representar una estrategia de producción de SCAN
consistente y generalizarla a salidas más largas? Se separa la representación del aprendizaje
y de la búsqueda: un oráculo escribe, para cada comando, una trayectoria de acciones del control
(moverse sobre la oración, DECIR, miradas, JUZGAR) que produce la salida correcta con el léxico
dado. Se registra el estado que la red ve en cada decisión (el `_state` de siempre) y se mide:
  * alias: estados idénticos que piden acciones distintas (ningún control reactivo los separa);
  * ajuste lineal: el control (`Wc`, la misma regla de imitación) entrenado sobre esas
    trayectorias, ¿las reproduce en train?, ¿y en comandos no vistos (largos)?
"""
from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import exp_composicion as C  # noqa: E402
import exp_external as X  # noqa: E402
from bioelastic.thinker import BACK, FOLLOW, JUDGE, RETURN, SAY, Thinker, _GLANCE  # noqa: E402

REP = {"twice": 2, "thrice": 3}


def oracle(cmd, glances):
    """Trayectoria de un comando: lista de respuestas, cada una una lista de acciones (movimientos
    del ancla y al final una acción que responde). Estrategia: decir cada V en su última palabra
    (DECIR la dirección, mirada a la primitiva); repetir volviendo con RETROCEDER desde la palabra
    de repetición; «A after B»: pasar A sin decir, B, VOLVER, A, y juzgar en «after»."""
    G = lambda r: _GLANCE + glances.index(r)  # noqa: E731
    n = len(cmd)
    k = next((i for i, w in enumerate(cmd) if w in ("and", "after")), None)
    clauses = [(0, n)] if k is None else [(0, k), (k + 1, n)]
    order = clauses if (k is None or cmd[k] == "and") else clauses[::-1]
    resp, mv = [], []
    cur = [0]

    def goto(t, ret=False):
        if ret:
            mv.append(RETURN); cur[0] = 0
        while cur[0] < t:
            mv.append(FOLLOW); cur[0] += 1
        while cur[0] > t:
            mv.append(BACK); cur[0] -= 1

    def say(a):
        resp.append(mv + [a]); mv.clear()

    def v_acts(V):
        prim = V[0] != "turn"
        if len(V) == 1:
            return [SAY]
        if len(V) == 2:
            return [SAY] + ([G(-1)] if prim else [])
        if V[1] == "opposite":
            return [SAY, SAY] + ([G(-2)] if prim else [])
        return ([SAY] + ([G(-2)] if prim else [])) * 4

    for ci, (a, b) in enumerate(order):
        words = cmd[a:b]
        rep = REP.get(words[-1], 1)
        V = words[:-1] if rep > 1 else words
        sp = a + len(V) - 1
        goto(sp, ret=(ci == 1 and cmd[k] == "after"))
        for r in range(rep):
            if r:
                goto(sp + 1); goto(sp)
            for x in v_acts(V):
                say(x)
        if rep > 1:
            goto(sp + 1)
    if k is not None and cmd[k] == "after":
        goto(k)
    else:
        goto(n)
    say(JUDGE)
    return resp


class Scripted(Thinker):
    """El Thinker de siempre, congelado, que en cada decisión toma la acción del guion y guarda el
    estado que vio (no cambia el estado ni lo que hacen las acciones)."""

    def start(self, script):
        self._script = [a for r in script for a in r]
        self._i = 0
        self.rec = []

    def _decide(self, s_idx, s_val, allowed, explore):
        a = self._script[self._i]; self._i += 1
        assert a in allowed, (a, allowed)
        self.rec.append(((s_idx.copy(), s_val.copy()), allowed.copy(), int(a)))
        return int(a)


def record(net, V, cmd, acts):
    script = oracle(cmd, net._glances)
    net.reset()
    for w in cmd:
        net.observe(V[w])
    net.observe(None)
    net.start(script)
    outs = [net.answer(None) for _ in script]
    gold = [V[x] for x in acts] + [V["<fin>"]]
    assert outs == gold, (cmd, outs, gold)
    return net.rec


def fit(net, paths, epochs):
    for _ in range(epochs):
        for p in paths:
            net._teach_control([p])


def acc(net, paths):
    ok = []
    for p in paths:
        ok.append(all(int(al[int(np.argmax(net._policy(*s, al)))]) == a for s, al, a in p))
    return float(np.mean(ok)) if ok else float("nan")


def run(split="length", n_train=4000, n_test=1000, epochs=5, seed=0, conf=None):
    ftr, fte = X.SCAN_SPLITS[split]
    train = X.scan_read(X.SCAN / ftr); test = X.scan_read(X.SCAN / fte)
    rng = np.random.default_rng(seed)
    train = [train[int(i)] for i in rng.permutation(len(train))[:n_train]]
    test = [test[int(i)] for i in rng.permutation(len(test))[:n_test]]
    V = C.scan_vocab_serial()
    net = Scripted(len(V), seed=seed, **(conf or C.ucfg()))
    C.give_lexicon(net, V, C.SCAN_LEXICON)
    net.plastic = False
    t0 = time.time()
    P = [record(net, V, c, a) for c, a in train]
    Q = [record(net, V, c, a) for c, a in test]
    print(f"grabado en {time.time() - t0:.0f} s", flush=True)
    seen = defaultdict(Counter)
    for p in P + Q:
        for s, al, a in p:
            seen[s[0].tobytes()][a] += 1
    alias = {k: v for k, v in seen.items() if len(v) > 1}
    print(f"estados distintos {len(seen)}, con alias {len(alias)}", flush=True)
    W0 = net.Wc.copy()
    net.Wc[:] = W0
    net.plastic = True
    for ep in range(epochs):
        fit(net, P, 1)
        by = defaultdict(list)
        for (c, a), p in zip(test, Q):
            by["17+" if len(a) >= 17 else "9-16" if len(a) >= 9 else "-8"].append(acc(net, [p]))
        print(f"época {ep + 1}: train {acc(net, P):.3f}  test {acc(net, Q):.3f}  " +
              "  ".join(f"{k} {np.mean(v):.3f} ({len(v)})" for k, v in sorted(by.items())), flush=True)
    return net, P, Q, train, test


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "length")
