# ¿P1 da lo mismo en dos árboles? 400 comandos de la semilla 1 (con prev_io abriendo o no), Wc y salidas.
import sys, hashlib
root = sys.argv[1]; n = int(sys.argv[2])
sys.path.insert(0, f'{root}/experiments'); sys.path.insert(0, root)
import numpy as np
import exp_composicion as C, exp_external as X
from bioelastic.thinker import Thinker
d = X.SCAN / "simple_split" / "size_variations"
train = X.scan_read(d / "tasks_train_simple_p8.txt")
rng = np.random.default_rng(1); order = rng.permutation(len(train))
train = [train[int(i)] for i in order[len(train) // 10:]][:n]
V = C.scan_vocab_serial()
net = Thinker(len(V), seed=1, **C.ucfg(imitate=3.0, td_actor=False)); C.give_lexicon(net, V, C.SCAN_LEXICON)
outs = [C.serial_item(net, c, a, V, False)[1] for c, a in train]
print(root, hashlib.md5(net.Wc.tobytes()).hexdigest(), hashlib.md5(str(outs).encode()).hexdigest(), net.opened)
