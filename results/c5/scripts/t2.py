# Mide los dos tests de test_composicion que rompe la fusión, con intervenciones causales.
# Uso: t2.py <árbol> <intervención>
import sys
root = sys.argv[1]; mode = sys.argv[2]
sys.path.insert(0, root); sys.path.insert(0, root + '/tests')
import numpy as np
import bioelastic.thinker as T
import test_composicion as TC
Orig = T.Thinker


class P(Orig):
    def __init__(self, *a, **k):
        if mode == 'sin_gain':
            k['replay_gain'] = False
        if mode == 'decay0_medir':
            k['decay'] = 0.0
        if mode == 'sin_replay':
            k['replay'] = 0
        super().__init__(*a, **k)
        if mode == 'sin_labile':
            self.labile_unsure = False

    def _on(self, m, cue):
        if mode in ('serial_cerrado', 'cerrado_medir') and self._ser_ep and m in ('judge', 'back'):
            return m == self._probe or cue in self._open.get(m, ())
        return super()._on(m, cue)


    def _success_prob(self, target, start, floor=1e-3):
        items = start[0]
        if mode in ('masa', 'medir') and isinstance(items[0], T._Ptr) and not self.gate:
            g = self.gate
            orig_isptr = T._Ptr
            # misma suma de masa que fuera de lo serial (el bucle es genérico)
            T._Ptr = type('NoPtr', (), {})
            try:
                m = Orig._success_prob(self, target, start, floor)
            finally:
                T._Ptr = orig_isptr
            if mode == 'medir':
                STATS.append(m)
                return None
            return m
        return super()._success_prob(target, start, floor)

    def _teach_control(self, paths, fast=False):
        if mode in ('medir', 'cerrado_medir', 'decay0_medir') and getattr(self, '_in_replay', False) and paths and self._is_ser_state(paths[0][0][0][0]):
            pr = float(np.prod([self._policy(*s, al)[list(al).index(a)] for s, al, a in paths[0]]))
            ONE.append(pr)
            PER.setdefault(paths[0][0][0][0].tobytes() + bytes(str([int(a) for _, _, a in paths[0]]), 'ascii'), []).append(pr)
            from collections import Counter
            TGT.setdefault('fin', Counter())[(len(paths[0]), self.action_names()[int(paths[0][-1][2])])] += 1
        super()._teach_control(paths, fast)

    def _replay(self):
        self._in_replay = True
        try:
            super()._replay()
        finally:
            self._in_replay = False


STATS = []; ONE = []; TGT = {}; PER = {}
T.Thinker = P; TC.Thinker = P
W = 6
iconic = lambda seq: [w + W for w in seq]
net, rng = TC._trained(iconic, W)
a1 = TC._accuracy(net, rng, iconic, W)
# contador
U, TW, TH, AND = range(4), 4, 5, 6
N = 13; FIN = 12
meaning = {u: 7 + u for u in U}
def out(seq):
    res, i = [], 0
    while i < len(seq):
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        k = 2 if nxt == TW else 3 if nxt == TH else 1
        res += [meaning[seq[i]]] * k
        i += (2 if k > 1 else 1) + 1
    return res
phrases = [(u,) for u in U] + [(u, TW) for u in U] + [(u, TH) for u in U]
cmds = phrases + [p + (AND,) + q for p in phrases for q in phrases]
rng = np.random.default_rng(0)
order = rng.permutation(len(cmds))
train = [cmds[i] for i in order[:len(cmds) // 2]]; test = [cmds[i] for i in order[len(cmds) // 2:]]
net2 = P(N, seed=0, **dict(TC._LEX, max_steps=8))
for _ in range(4):
    for i in rng.permutation(len(train)):
        net2.reset(); TC._translate(net2, list(train[i]), out, FIN, True)
net2.plastic = False
ok = []
for c in test:
    net2.reset(); ok.append(TC._translate(net2, list(c), out, FIN, False))
print(TGT, flush=True)
if PER:
    n = np.array([len(v) for v in PER.values()])
    print('episodios distintos', len(PER), 'enseñanzas por episodio: mediana', np.median(n), 'p90', np.percentile(n, 90), 'max', n.max(),
          'pr primera/última (medias, los de >=10)', np.mean([v[0] for v in PER.values() if len(v) >= 10]), np.mean([v[-1] for v in PER.values() if len(v) >= 10]),
          'máximo pr alcanzado (media, >=10)', np.mean([max(v) for v in PER.values() if len(v) >= 10]), flush=True)
print(f"{mode:16s} icónico {a1:.3f} (>=0.9)  contador {np.mean(ok):.3f} (>=0.8)  "
      f"repeticiones seriales enseñadas {len(ONE)}, masa media {np.mean(STATS) if STATS else 0:.3f}, prob de un camino media {np.mean(ONE) if ONE else 0:.3f} "
      f"retracted {getattr(net, "retracted", None)}", flush=True)
