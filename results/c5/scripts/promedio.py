# Diagnóstico de la inestabilidad de lo serial (P1): la validación con Wc tal cual contra Wc promediado
# (Polyak-Ruppert: media móvil exponencial por episodio, constante `tau` episodios), cada 250 comandos,
# sobre 100 comandos fijos de la validación. Si la oscilación es del paso de aprendizaje (M), el
# promedio la achica; si fuera de la selección de trayectorias (E), no.
import sys, copy, json
root = sys.argv[1]; seed = int(sys.argv[2]); tau = float(sys.argv[3]); passes = int(sys.argv[4]) if len(sys.argv) > 4 else 3
sys.path.insert(0, f'{root}/experiments'); sys.path.insert(0, root)
import numpy as np
import exp_composicion as C, exp_external as X
from bioelastic.thinker import Thinker
d = X.SCAN / "simple_split" / "size_variations"
train = X.scan_read(d / "tasks_train_simple_p8.txt")
rng = np.random.default_rng(seed); order = rng.permutation(len(train))
held = [train[int(i)] for i in order[:max(1, len(train) // 10)]][:100]
V = C.scan_vocab_serial()
ST = {'n': 0, 'net': None, 'avg': None}


class Avg(Thinker):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); ST['net'] = self

    def reset(self):
        super().reset()
        if self.plastic:
            if ST['avg'] is None or ST['avg'].shape != self.Wc.shape:
                ST['avg'] = self.Wc.copy()
            else:
                ST['avg'] += (self.Wc - ST['avg']) / tau


orig = C.serial_item
def item(net, cmd, acts, V_, learn, free=False, **kw):
    r = orig(net, cmd, acts, V_, learn, free=free, **kw)
    if not free and net.plastic:
        ST['n'] += 1
        if ST['n'] % 250 == 0:
            res = []
            for which in ('Wc', 'promedio'):
                fz = copy.deepcopy(net); fz.reset(); fz.plastic = False
                if which == 'promedio':
                    fz.Wc = ST['avg'].copy()
                res.append(C.scan_eval(fz, held, V, False)['exact'])
            print(f"{ST['n']} Wc {res[0]:.2f} promedio {res[1]:.2f} |Wc| {np.abs(net.Wc).sum():.0f}", flush=True)
    return r
C.serial_item = item
r = C.scan_serial_run(8, seed, C.ucfg(imitate=3.0, td_actor=False), passes=passes, n_seen=10, val=True,
                      curve_every=0, lexicon=C.SCAN_LEXICON, cls=Avg)
print('FINAL val (Wc)', round(r['val']['exact'], 3), flush=True)
