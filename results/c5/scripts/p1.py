# P1: SCAN 8 % (léxico dado, imitación), 3 pasadas, validación del 10 %; reanudable por semilla.
# Uso: p1.py <árbol> <tag> <semillas> [pasadas] [json de kwargs del Thinker]
# Registra qué franjas se abren, cuándo y si el estado que las abrió era serial.
import sys, json, os, re, pickle
root = sys.argv[1]
sys.path.insert(0, f'{root}/experiments'); sys.path.insert(0, root)
import exp_composicion as C
from bioelastic.thinker import Thinker
tag = sys.argv[2]; seeds = [int(x) for x in sys.argv[3].split(",")]
passes = int(sys.argv[4]) if len(sys.argv) > 4 else 3
kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
L = '/home/claude/wt/logs_comp5'
log = f'{L}/p1_{tag}.log'
done = {int(m.group(1)) for m in re.finditer(r'^FINAL \S+ (\d+) val', open(log).read(), re.M)} if os.path.exists(log) else set()
OPEN = []


KEEP = {}


class Rec(Thinker):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); KEEP['net'] = self

    def _note_alias(self, s, a):
        self._alias_ser = bool(len(s) and self._is_ser_state(s[0]))
        super()._note_alias(s, a)
        self._alias_ser = None

    def _open_gate(self, m, cue, why):
        if cue not in self._open[m]:
            OPEN.append((self._n_ep, cue, m, why, getattr(self, '_alias_ser', None)))
        super()._open_gate(m, cue, why)


for seed in seeds:
    if seed in done:
        continue
    OPEN.clear()
    conf = C.ucfg(imitate=3.0, td_actor=False); conf.update(kw)
    r = C.scan_serial_run(8, seed, conf, passes=passes, n_seen=100, val=True,
                          curve_every=1, lexicon=C.SCAN_LEXICON, cls=Rec)
    by = r['val']['by']
    line = (f"FINAL {tag} {seed} val {round(r['val']['exact'], 3)} seen {round(r['seen']['exact'], 3)} "
            f"curva {[(p, round(v, 3)) for p, v, _ in r['curve']]} abiertas {OPEN} "
            f"{ {k: round(v[0], 2) for k, v in by.items() if k.startswith('largo')} }")
    print(line, flush=True); open(log, 'a').write(line + '\n')
    json.dump(dict(kw=kw, seed=seed, passes=passes, val=r['val'], seen=r['seen'], curve=r['curve'], opened=OPEN,
                   per_pass=r['per_pass']), open(f'{L}/p1_{tag}_{seed}.json', 'w'), default=str)
    pickle.dump(KEEP['net'], open(f'{L}/p1_{tag}_{seed}.net.pkl', 'wb'))
