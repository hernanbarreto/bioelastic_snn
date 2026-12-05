# Diagnóstico de la selección de trayectorias (P1, SCAN 8 %): qué trayectoria imita la red en cada
# episodio, comparada con la del oráculo de diag_control, y conflictos estado -> acción entre episodios.
import sys, json, os, pickle
sys.path.insert(0, ''+sys.argv[5]+'/experiments'); sys.path.insert(0, sys.argv[5])
import numpy as np
from collections import Counter, defaultdict
import exp_composicion as C, diag_control as D
from bioelastic.thinker import Thinker
seed = int(sys.argv[1]); passes = int(sys.argv[2]); tag = sys.argv[3]
over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
cur = {}
REC = []
class Rec(Thinker):
    def _traj_close(self):
        if self.plastic and 'cmd' in cur:
            segs = list(self._traj_done) + ([min(self._beam, key=lambda h: h[0])[2]] if self._beam else [])
            acts = [int(a) for sg in segs for _, _, a in sg]
            keys = [st[0].tobytes() + st[1].tobytes() for sg in segs for st, _, _ in sg]
            try:
                orc = [a for r in D.oracle(cur['cmd'], self._glances) for a in r]
            except Exception:
                orc = None
            REC.append(dict(cmd=" ".join(cur['cmd']), acts=acts, orc=orc, dead=self._traj_n[1], keys=keys,
                            cost=(min(self._beam, key=lambda h: h[0])[0] if self._beam else None)))
        super()._traj_close()
orig = C.serial_item
def item(net, cmd, acts, V, learn, **kw):
    cur['cmd'] = tuple(cmd)
    return orig(net, cmd, acts, V, learn, **kw)
C.serial_item = item
r = C.scan_serial_run(8, seed, C.ucfg(imitate=3.0, td_actor=False, **over), passes=passes, n_seen=100, val=True,
                      curve_every=1, lexicon=C.SCAN_LEXICON, cls=Rec)
by = r['val']['by']
print('FINAL', tag, seed, 'val', round(r['val']['exact'], 3), {k: round(v[0], 2) for k, v in by.items() if k.startswith('largo') or k.startswith('conj')}, flush=True)
# resumen
n = len(REC); third = max(n // 6, 1)
def kind(c):
    w = c.split()
    return ('after' if 'after' in w else 'and' if 'and' in w else 'simple') + ('/around' if 'around' in w else '') + ('/opp' if 'opposite' in w else '')
for lab, sl in (('primer sexto', REC[:third]), ('último sexto', REC[-third:])):
    agg = defaultdict(lambda: [0, 0])
    for e in sl:
        k = kind(e['cmd']); agg[k][0] += int(e['acts'] == e['orc']); agg[k][1] += 1
    print(lab, 'igual al oráculo', round(np.mean([e['acts'] == e['orc'] for e in sl]), 3),
          {k: f"{a}/{b}" for k, (a, b) in sorted(agg.items())}, flush=True)
seen = defaultdict(Counter)
for e in REC[-n // 3:]:
    for k, a in zip(e['keys'], e['acts']):
        seen[k][a] += 1
conf = sum(sum(c.values()) - max(c.values()) for c in seen.values()); tot = sum(sum(c.values()) for c in seen.values())
print('último tercio: estados', len(seen), 'pasos', tot, 'pasos en conflicto con la mayoría de su estado', conf, round(conf / max(tot, 1), 4), flush=True)
pickle.dump(REC, open(f'/home/claude/wt/logs_comp5/sel_{tag}_{seed}.pkl', 'wb'))
# estabilidad de los objetivos de la imitación: por estado, cuántas veces cambia la acción imitada
# entre visitas consecutivas (por tercio de la corrida)
for lab, sl in (('primer tercio', REC[:n // 3]), ('segundo tercio', REC[n // 3:2 * n // 3]), ('último tercio', REC[2 * n // 3:])):
    last = {}; flips = 0; rev = 0
    for e in sl:
        for k, a in zip(e['keys'], e['acts']):
            if k in last:
                rev += 1; flips += int(last[k] != a)
            last[k] = a
    print(lab, 'revisitas', rev, 'cambios de acción imitada', flips, round(flips / max(rev, 1), 4), flush=True)
