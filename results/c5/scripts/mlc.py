# MLC (Lake y Baroni 2023), 300 episodios, validación 30 + personas; reanudable por semilla.
# Uso: mlc.py <árbol> <tag> <semillas> [episodios] [json de kwargs del Thinker]
import sys, json, os, re
root = sys.argv[1]
sys.path.insert(0, f'{root}/experiments'); sys.path.insert(0, root)
import numpy as np
import exp_composicion as C
from bioelastic.thinker import Thinker
tag = sys.argv[2]; seeds = [int(x) for x in sys.argv[3].split(",")]
n_meta = int(sys.argv[4]) if len(sys.argv) > 4 else 300
kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
L = '/home/claude/wt/logs_comp5'
log = f'{L}/mlc_{tag}.log'
done = {int(m.group(1)) for m in re.finditer(r'^MLC \S+ (\d+) val', open(log).read(), re.M)} if os.path.exists(log) else set()
OPEN = []; keep = {}


class Rec(Thinker):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); keep['net'] = s

    def _note_alias(self, s, a):
        self._alias_ser = bool(len(s) and self._is_ser_state(s[0]))
        super()._note_alias(s, a)
        self._alias_ser = None

    def _open_gate(self, m, cue, why):
        if cue not in self._open[m]:
            OPEN.append((self._n_ep, cue, m, why, getattr(self, '_alias_ser', None)))
        super()._open_gate(m, cue, why)


C.Thinker = Rec
for sd in seeds:
    if sd in done:
        continue
    OPEN.clear(); keep.clear()
    conf = C.ucfg(); conf.update(kw)
    r = C.mlc_serial_run(sd, n_meta, conf=conf, test=n_meta >= 300)
    net = keep['net']
    line = (f"MLC {tag} {sd} val {round(r['val'], 3)} personas {r.get('human_task')} uno a uno {r.get('one2one')} "
            f"errores {r.get('n_errors')} |Wc| {round(float(np.abs(net.Wc).sum()), 1)} abiertas {OPEN}")
    print(line, flush=True); open(log, 'a').write(line + '\n')
    if r.get('outputs'):
        open(log.replace('.log', '_personas.log'), 'a').write(f"{sd} {json.dumps(r['outputs'], ensure_ascii=False)}\n")
