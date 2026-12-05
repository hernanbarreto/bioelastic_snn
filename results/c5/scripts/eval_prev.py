# Diagnóstico: la red de P1 ya entrenada (pickle), evaluada en la validación con distintos `prev`
# en la producción libre: (a) como siempre (sin veredicto: _prev queda None -> código 0 en cada paso);
# (b) prev = (respuesta, acertó según el oro) en cada paso (el veredicto del maestro, como en el
# entrenamiento); (c) prev = (respuesta, True) siempre.
import sys, pickle, copy
root = sys.argv[1]; pk = sys.argv[2]; seed = int(sys.argv[3])
sys.path.insert(0, f'{root}/experiments'); sys.path.insert(0, root)
import numpy as np
import exp_composicion as C, exp_external as X
from bioelastic.thinker import Thinker


class Rec(Thinker):          # (la clase con que se guardó la red en p1.py)
    pass


net0 = pickle.load(open(pk, 'rb'))
d = X.SCAN / "simple_split" / "size_variations"
train = X.scan_read(d / "tasks_train_simple_p8.txt")
rng = np.random.default_rng(seed); order = rng.permutation(len(train))
held = [train[int(i)] for i in order[:max(1, len(train) // 10)]]
V = C.scan_vocab_serial(); EOS = V["<fin>"]
print('abiertas', net0.opened)
for mode in (sys.argv[4].split(',') if len(sys.argv) > 4 else ('libre', 'maestro', 'acierto')):
    net = copy.deepcopy(net0); net.plastic = False
    ok = []
    for cmd, acts in held:
        net.reset()
        for w in cmd:
            net.observe(V[w])
        net.observe(None)
        gold = [V[a] for a in acts] + [EOS]; outs = []
        for t in range(X.SCAN_MAX + 1):
            o = net.answer(None)
            if mode == 'maestro':
                net._prev = (int(o), t < len(gold) and o == gold[t])
            elif mode == 'propio':                 # el veredicto propio: ¿la respuesta salió de conocimiento establecido?
                net._prev = (int(o), bool(net._consults[-1][1]) if net._consults else True)
            elif mode == 'acierto':
                net._prev = (int(o), True)
            if o == EOS:
                break
            outs.append(o)
        ok.append(outs == gold[:-1])
    print(mode, round(float(np.mean(ok)), 3), flush=True)
