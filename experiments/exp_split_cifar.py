"""Split-CIFAR-10 y Split-CIFAR-100 por clases, en línea y en una sola pasada.

Benchmark estándar del aprendizaje continuo en línea (escalón D de la hoja de ruta). Se
compara la red con las cifras publicadas de ER y ER-ACE, verificadas en la fuente
primaria (ver PUBLISHED), y con líneas base locales corridas acá con las mismas
imágenes, el mismo orden y la misma cantidad de imágenes guardadas.

Protocolo (el de Caccia et al. 2022 y Mai et al. 2022, salvo lo que se declara):
  tareas     CIFAR-10: 5 de 2 clases (0-1, 2-3, ...); CIFAR-100: 20 de 5 (0-4, 5-9, ...),
             en el orden de las clases
  flujo      una sola pasada por todas las imágenes de entrenamiento de cada tarea
             (orden dentro de la tarea fijado por la semilla), sin identidad de tarea
  memoria    M imágenes guardadas en total: el presupuesto del almacén de la red (cada
             neurona guarda la huella de una imagen) o el reservorio de las referencias
  prueba     test oficial completo, cabeza única (argmax entre todas las clases)
  métricas   exactitud final (= «Acc» de Caccia, A_T de Mai), olvido medio (máximo
             previo - final por tarea, medido al terminar cada tarea con `n_small`
             imágenes de prueba por clase) y exactitud de cada tarea al aprenderla
  split      "test": las 50 000 de entrenamiento y el test oficial (como los papers);
             "val": sin las últimas 10 % por clase del entrenamiento, que hacen de prueba
             (para elegir hiperparámetros de las referencias locales; el test no se mira)

Diferencias declaradas: la percepción de la red es local, sin backprop; la red publicada
es una ResNet-18 reducida con backprop. La red aprende de a una imagen; las referencias,
en lotes de 10 (+ 10 del repaso). La huella de la red es la retina codificada (6 144
bytes por imagen, el doble que la imagen cruda): mismo número de imágenes, más bytes.

Modelos:
  c2+...                      Cortex con la configuración c2 de exp_continual (mods
                              iguales; budget=M fija el almacén)
  {mlp,cnn}_{er,erace}+mem=M+lr=X[+iters=N]
                              ER (Chaudhry et al. 2019) y ER-ACE (Caccia et al. 2022)
                              locales: MLP 6144-256-C (SGD) o la CNN de 2 capas de
                              cnn_backprop.py (Adam), sobre la misma retina; reservorio de
                              M imágenes; lotes de 10 que llegan + 10 del reservorio

  OMP_NUM_THREADS=1 python experiments/exp_split_cifar.py val_lr cifar10
  OMP_NUM_THREADS=1 python experiments/exp_split_cifar.py run cifar10 --models c2+proj.ace=true \
      --mems 200 1000 --seeds 3 4 5
  python experiments/exp_split_cifar.py summary
Todo se guarda al terminar cada corrida en results/split_cifar_cache/<fase>.jsonl (se
reanuda sin repetir lo hecho) y, dentro de cada corrida de la red, en un punto de control
por tarea (.ckpt/, fuera de git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from common import RESULTS, ROOT, CsvLog
from bioelastic import Cortex
from bioelastic.datasets import load_cifar10, load_cifar100
from cnn_backprop import ARCH, CNN
from exp_consolidation import _parts, agg, fmt
from exp_continual import CortexAgent, cortex_spec
from exp_vision import cifar_retina

SHAPE = (32, 32, 6)
DIM = int(np.prod(SHAPE))
TASKS = {"cifar10": [(2 * k, 2 * k + 1) for k in range(5)],
         "cifar100": [tuple(range(5 * k, 5 * k + 5)) for k in range(20)]}
N_OUT = {"cifar10": 10, "cifar100": 100}
N_SMALL = {"cifar10": 100, "cifar100": 50}         # imágenes por clase en cada frontera
VAL_FRAC = 0.1
CACHE = RESULTS / "split_cifar_cache"
CKPT = ROOT / ".ckpt" / "split_cifar"
TEST_SEEDS = (3, 4, 5)
VAL_SEEDS = (10,)

PUBLISHED = {
    "cifar10": dict(
        source="Caccia, Aljundi, Asadi, Tuytelaars, Pineau y Belilovsky 2022, ICLR, «New Insights on "
               "Reducing Abrupt Representation Change in Online Continual Learning» (arXiv 2104.05025v3), "
               "tabla 1",
        protocol="ResNet-18 reducida (1.09 M parámetros) con backprop; lotes de 10 + 10 de repaso; una "
                 "pasada; cabeza única; 10 corridas, media ± error estándar; exactitud final («Acc»)",
        memory="M por clase: 5, 20 y 100 = 50, 200 y 1000 imágenes (inferido de la columna de memoria, "
               "4 a 7 MB = 1.09 M parámetros + hasta 1000 imágenes de 3 KB; el texto no dice «por clase»)",
        values={"ER": {50: (19.7, 0.3), 200: (26.7, 1.0), 1000: (38.7, 0.8)},
                "ER-ACE": {50: (35.6, 1.0), 200: (42.6, 0.7), 1000: (52.2, 0.7)},
                "iid, una pasada": {0: (62.7, 0.7)}},
        values_aug={"ER": {50: (28.4, 1.0), 200: (40.3, 0.6), 1000: (49.4, 1.3)},
                    "ER-ACE": {50: (35.1, 0.8), 200: (43.4, 1.6), 1000: (53.7, 1.1)}},
        note="filas sin aumentación de datos: la de arriba de cada celda (coincide con el ER de su tabla 7, "
             "26.7 a M=20); con aumentación en values_aug"),
    "cifar100": dict(
        source="Caccia et al. 2022 (ídem), tabla 2; Mai, Li, Jeong, Quispe, Kim y Sanner 2022, "
               "Neurocomputing 469, «Online continual learning in image classification: An empirical "
               "survey» (arXiv 2101.10423v4, versión aceptada), tabla 7",
        protocol="ResNet-18 reducida con backprop; lotes de 10 + 10 de repaso; una pasada; 20 tareas de 5 "
                 "clases. Caccia: 10 corridas, media ± e.e., mejor resultado entre con y sin aumentación. "
                 "Mai: 15 corridas con la composición de las tareas sorteada, sin aumentación",
        values={"ER (Caccia)": {10000: (19.8, 0.4)}, "ER-ACE (Caccia)": {10000: (25.8, 0.4)},
                "ER (Mai)": {1000: (7.6, 0.5), 5000: (17.0, 1.9), 10000: (18.4, 1.4)}},
        note="Caccia: M=100 por clase = 10 000 imágenes (35 MB en su columna de memoria)"),
}


# ====================================================================== datos
_RAW: dict = {}


def raw(ds: str):
    if ds not in _RAW:
        _RAW[ds] = (load_cifar10 if ds == "cifar10" else load_cifar100)()
    return _RAW[ds]


def get_data(ds: str, split: str):
    """(pools, evals): imágenes uint8 por clase para el flujo y para la prueba. "val" deja
    afuera del flujo el último 10 % por clase (permutación fija) y lo usa de prueba."""
    Xtr, ytr, Xte, yte = raw(ds)
    pools, evals = {}, {}
    for c in range(N_OUT[ds]):
        P = Xtr[ytr == c]
        if split == "val":
            perm = np.random.default_rng([4321, c]).permutation(len(P))
            nv = int(round(VAL_FRAC * len(P)))
            pools[c] = P[perm[nv:]]; evals[c] = P[perm[:nv]]
        else:
            pools[c] = P; evals[c] = Xte[yte == c]
    return pools, evals


def enc(img) -> np.ndarray:
    return cifar_retina(img)


# ====================================================================== modelos
class SheetAgent(CortexAgent):
    """`Cortex` sobre la retina de color, con el número de salidas del conjunto."""

    def __init__(self, seed: int = 0, shape=SHAPE, n_out: int = 10, **cfg):
        self.net = Cortex(shape, n_out, seed=seed, **cfg)

    def predict(self, s) -> int:
        self.net.forward(s)
        return int(np.argmax(self.net._V))

    def stats(self) -> dict:
        net = self.net; C = net.C
        st = net.stats()
        nb = sum(h.layer.nbytes() + h.layer.n * C * 4 for h in net.heads)
        nb += sum(h.layer.n * h.layer.D for h in net.heads if h.episodes is not None)
        nb += sum(int(a.alive.sum()) * a.D * 4 for a in net.areas)
        if net.proj is not None:
            nb += net.proj.n * C * 4
        return dict(neurons=st["neurons"], features=st["features"], bytes=int(nb),
                    replays=st["replays"], evicted=sum(h.layer.evicted for h in net.heads),
                    stored=sum(h.layer.n for h in net.heads if h.episodes is not None))


class MaskedCNN(CNN):
    """La CNN de cnn_backprop.py con entropía cruzada enmascarada (por fila)."""

    def train_masked(self, X, y, M):
        logits, (cache, h) = self.forward(X, keep=True)
        logits = np.where(M, logits, -1e9)
        p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        d = p; d[np.arange(len(y)), y] -= 1.0; d *= M; d /= len(y)
        grads = [None] * (2 * len(self.convs)) + [h.T @ d, d.sum(0)]
        dX = (d @ self.Wo.T).reshape((len(y),) + self._top_shape(cache))
        for li in range(len(self.convs) - 1, -1, -1):
            k, W, b = self.convs[li]
            xshape, cols, Z, mask, (oh, ow) = cache[li]
            B, H, Wd, C = xshape
            dA = np.zeros_like(Z)
            ph, pw = oh // 2, ow // 2
            dA[:, :ph * 2, :pw * 2] = (mask * dX[:, :, None, :, None, :]).reshape(B, ph * 2, pw * 2, -1)
            dZ = (dA * (Z > 0)).reshape(B * oh * ow, -1)
            grads[2 * li] = cols.T @ dZ; grads[2 * li + 1] = dZ.sum(0)
            if li:
                dcols = (dZ @ W.T).reshape(B, oh, ow, k, k, C)
                dX = np.zeros(xshape, dtype=np.float32)
                for i in range(k):
                    for j in range(k):
                        dX[:, i:i + oh, j:j + ow] += dcols[:, :, :, i, j]
        self._adam(grads)


class Replay:
    """ER / ER-ACE en línea con reservorio de M imágenes (retina codificada, uint8).

    Cada `batch` ejemplos que llegan se hace `iters` pasos con el lote entrante y un lote
    del mismo tamaño sacado del reservorio; después el lote entra al reservorio (muestreo
    de Vitter). ER: entropía cruzada entre las clases vistas para los dos lotes. ER-ACE: el
    lote entrante compite sólo entre las clases presentes en él; el repaso, entre las
    vistas (Caccia et al. 2022). La predicción es el argmax entre las clases vistas."""

    def __init__(self, seed: int, n_out: int, net: str = "mlp", ace: bool = False, mem: int = 200,
                 lr: float = 0.1, batch: int = 10, iters: int = 1, hidden: int = 256):
        self.rng = np.random.default_rng(seed)
        self.C = int(n_out); self.ace = bool(ace); self.batch = int(batch); self.iters = int(iters)
        self.kind = net; self.lr = float(lr)
        if net == "mlp":
            r = self.rng
            self.W1 = r.normal(0, np.sqrt(2 / DIM), (DIM, hidden)).astype(np.float32)
            self.b1 = np.zeros(hidden, dtype=np.float32)
            self.W2 = r.normal(0, np.sqrt(1 / hidden), (hidden, self.C)).astype(np.float32)
            self.b2 = np.zeros(self.C, dtype=np.float32)
        else:
            self.cnn = MaskedCNN(ARCH[net], n_out=self.C, side=SHAPE[0], channels=SHAPE[2], lr=lr, seed=seed)
        self.size = int(mem)
        self.X = np.zeros((self.size, DIM), dtype=np.uint8)
        self.y = np.zeros(self.size, dtype=np.int64)
        self.n = 0; self.seen_n = 0
        self.seen = np.zeros(self.C, dtype=bool)
        self._inX, self._inY = [], []

    def logits(self, S: np.ndarray) -> np.ndarray:
        if self.kind == "mlp":
            H = np.maximum(S.reshape(len(S), -1) @ self.W1 + self.b1, 0.0)
            return H @ self.W2 + self.b2
        return np.concatenate([self.cnn.forward(S[i:i + 200].reshape((-1,) + SHAPE))[0]
                               for i in range(0, len(S), 200)])

    def predict_batch(self, S) -> np.ndarray:
        Z = np.asarray(self.logits(np.asarray(S, dtype=np.float32)), dtype=np.float64)
        if self.seen.any():
            Z[:, ~self.seen] = -np.inf
        return Z.argmax(axis=1)

    def _step(self, X, Y, M):
        if self.kind != "mlp":
            self.cnn.train_masked(X.reshape((-1,) + SHAPE), Y, M)
            return
        H = np.maximum(X @ self.W1 + self.b1, 0.0)
        Z = np.where(M, H @ self.W2 + self.b2, -1e9)
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(Y)), Y] -= 1.0
        G = P * M / len(Y)
        gW2 = H.T @ G; gH = (G @ self.W2.T) * (H > 0)
        self.W2 -= self.lr * gW2; self.b2 -= self.lr * G.sum(0)
        self.W1 -= self.lr * (X.T @ gH); self.b1 -= self.lr * gH.sum(0)

    def sup(self, s, y: int):
        self.seen[y] = True
        self._inX.append(np.round(np.clip(s, 0, 1) * 255).astype(np.uint8).ravel()); self._inY.append(int(y))
        if len(self._inY) < self.batch:
            return
        Xi = np.stack(self._inX); Yi = np.array(self._inY, dtype=np.int64)
        self._inX, self._inY = [], []
        Xf = Xi.astype(np.float32) / 255.0
        for _ in range(self.iters):
            if self.ace:
                m_in = np.zeros((len(Yi), self.C), dtype=bool); m_in[:, np.unique(Yi)] = True
            else:
                m_in = np.broadcast_to(self.seen, (len(Yi), self.C))
            X, Y, M = [Xf], [Yi], [m_in]
            if self.n:
                k = self.rng.integers(0, self.n, size=self.batch)
                X.append(self.X[k].astype(np.float32) / 255.0); Y.append(self.y[k])
                M.append(np.broadcast_to(self.seen, (len(k), self.C)))
            self._step(np.vstack(X), np.concatenate(Y), np.vstack(M).astype(np.float32))
        for xi, yi in zip(Xi, Yi):                           # reservorio (Vitter)
            self.seen_n += 1
            if self.n < self.size:
                self.X[self.n] = xi; self.y[self.n] = yi; self.n += 1
            else:
                j = int(self.rng.integers(0, self.seen_n))
                if j < self.size:
                    self.X[j] = xi; self.y[j] = yi

    def stats(self) -> dict:
        if self.kind == "mlp":
            npar = self.W1.size + self.W2.size + self.b1.size + self.b2.size
        else:
            npar = sum(p.size for p in self.cnn.params())
        return dict(neurons=0, bytes=int(self.X.nbytes + self.y.nbytes + npar * 4), stored=self.n,
                    params=int(npar))


def parse(spec: str) -> tuple[str, dict]:
    base, *mods = spec.split("+")
    return base, dict((m.split("=") + [None])[:2] for m in mods)


def make(spec: str, seed: int, ds: str):
    base, kv = parse(spec)
    if base.startswith(("mlp_", "cnn_")):
        net, method = base.split("_", 1)
        net = "cnn2" if net == "cnn" else net
        return Replay(seed, N_OUT[ds], net=net, ace=(method == "erace"), mem=int(kv["mem"]),
                      lr=float(kv.get("lr", 0.1)), iters=int(kv.get("iters", 1)))
    _, cfg = cortex_spec(spec)
    return SheetAgent(seed, SHAPE, N_OUT[ds], **cfg)


def memory_of(spec: str) -> int:
    base, kv = parse(spec)
    if base.startswith(("mlp_", "cnn_")):
        return int(kv["mem"])
    return int(kv.get("budget", 2000))


# ====================================================================== puntos de control
def _unwire(net: Cortex):
    saved = [(a, a.on_reuse) for a in net.areas]
    for a in net.areas:
        a.on_reuse = None
    return saved


def _rewire(net: Cortex):
    for i, a in enumerate(net.areas):
        a.on_reuse = lambda f, i=i, net=net: net._on_reuse(i, f)


def save_ckpt(path: Path, state: dict):
    """El estado entero de la corrida (agente incluido) en un pickle propio. Las dos
    función anónima de las áreas se saca antes y se rehacen al cargar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    agent = state["agent"]
    saved = _unwire(agent.net) if isinstance(agent, SheetAgent) else []
    try:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        for obj, fn in saved:
            obj.on_reuse = fn


def load_ckpt(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("rb") as f:                         # archivo escrito por este mismo script
        state = pickle.load(f)
    if isinstance(state["agent"], SheetAgent):
        _rewire(state["agent"].net)
    return state


# ====================================================================== corrida
def split_run(ds: str, spec: str, seed: int, split: str, iid: bool = False, ckpt_key: str = "") -> dict:
    pools, evals = get_data(ds, split)
    tasks = TASKS[ds]
    cls = np.array([c for t in tasks for c in t])
    rng = np.random.default_rng([seed, 555])
    n_small = N_SMALL[ds]
    small = {int(c): rng.choice(len(evals[c]), min(n_small, len(evals[c])), replace=False) for c in cls}
    train = [tuple(int(c) for c in cls)] if iid else tasks
    orders = []
    for t in train:
        items = np.array([(c, i) for c in t for i in range(len(pools[c]))], dtype=np.int64)
        orders.append(items[rng.permutation(len(items))])
    path = CKPT / f"{ckpt_key}.pkl"
    state = load_ckpt(path) if ckpt_key else None
    if state is None:
        state = dict(k=0, hist=[], learn=[], secs=0.0, agent=make(spec, seed, ds))
    agent = state["agent"]
    cortex = isinstance(agent, SheetAgent)

    def predict_many(X) -> np.ndarray:
        if cortex:
            return np.array([agent.predict(enc(x)) for x in X])
        out = []
        for i in range(0, len(X), 500):
            out.append(agent.predict_batch(np.stack([enc(x).ravel() for x in X[i:i + 500]])))
        return np.concatenate(out)

    while state["k"] < len(train):
        k = state["k"]
        t0 = time.time()
        for c, i in orders[k]:
            agent.sup(enc(pools[int(c)][int(i)]), int(c))
        state["secs"] += time.time() - t0
        seen = [c for tt in train[:k + 1] for c in tt]
        h = {int(c): float(np.mean(predict_many(evals[c][small[c]]) == c)) for c in seen}
        state["hist"].append(h)
        state["learn"].append(float(np.mean([h[c] for c in train[k]])))
        state["k"] = k + 1
        print(f"  [{ds} {spec} s{seed} {split}] tarea {k + 1}/{len(train)}: al aprender "
              f"{state['learn'][-1]:.3f}, vistas {np.mean(list(h.values())):.3f}, "
              f"{state['secs']:.0f}s {agent.stats().get('stored', '')}", flush=True)
        if ckpt_key and cortex and state["k"] < len(train):
            save_ckpt(path, state)
    hist = state["hist"]
    per_task, hits, hs, hq = [], [], [], []
    for t in tasks:
        h = []
        for c in t:
            if cortex:
                for x in evals[c]:
                    agent.predict(enc(x))
                    h.append(agent.net.pred == c)
                    Vs, Vq = _parts(agent.net)
                    hs.append(int(np.argmax(Vs)) == c); hq.append(int(np.argmax(Vq)) == c)
            else:
                h += list(predict_many(evals[c]) == c)
        per_task.append(float(np.mean(h))); hits += h
    task_acc = lambda d, t: float(np.mean([d[c] for c in t]))
    forget = [] if iid else [max(task_acc(hh, t) for hh in hist[k:-1]) - task_acc(hist[-1], t)
                             for k, t in enumerate(tasks[:-1])]
    st = agent.stats()
    row = dict(bench="split", scenario=ds, model=spec, seed=seed, split=split, order="iid" if iid else "tasks",
               memory=memory_of(spec), acc=float(np.mean(hits)),
               forgetting=float(np.mean(forget)) if forget else float("nan"),
               learn_acc=float(np.mean(state["learn"])) if not iid else float("nan"),
               seconds=state["secs"], **{k: v for k, v in st.items()})
    if hs:
        row["slow_acc"] = float(np.mean(hs)); row["fast_acc"] = float(np.mean(hq))
    if getattr(agent, "net", None) is not None and hasattr(agent.net, "heads"):   # veredictos (y los frenados)
        for k in ("reassigned", "silenced"):
            row[k] = int(sum(getattr(h, k, 0) for h in agent.net.heads))
    row.update({f"task{k + 1}": v for k, v in enumerate(per_task)})
    if ckpt_key and path.exists():
        path.unlink()
    return row


def cached(phase: str, key: dict, compute):
    """Fila ya medida o la mide y la agrega a results/split_cifar_cache/<fase>.jsonl."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{phase}.jsonl"
    k = json.dumps(key, sort_keys=True)
    if path.exists():
        for line in path.read_text().splitlines():
            d = json.loads(line)
            if d["key"] == k:
                return d["row"]
    row = compute(hashlib.sha1(k.encode()).hexdigest()[:16])
    with path.open("a") as f:
        f.write(json.dumps({"key": k, "row": row}, default=float) + "\n")
    return row


def with_mem(model: str, m: int) -> str:
    base, kv = parse(model)
    if base.startswith(("mlp_", "cnn_")):
        return f"{model}+mem={m}"
    return f"{model}+budget={m}"


def run_grid(phase, ds, models, mems, seeds, split, iid=False, tag=""):
    rows = []
    for m in mems:
        for model in models:
            spec = with_mem(model, m)
            for seed in seeds:
                key = dict(ds=ds, spec=spec, seed=seed, split=split, iid=iid)
                row = cached(phase, key, lambda ck, spec=spec, seed=seed: split_run(ds, spec, seed, split, iid, ck))
                if tag:                                # la variante de la red (commit o control) en el resumen
                    row = dict(row, model=f"{spec}{tag}")
                rows.append(row)
                print(f"[{phase}] {ds} {spec} s{seed} {split}: acc={row['acc']:.4f} olvido={row['forgetting']:.3f} "
                      f"al aprender={row['learn_acc']:.3f} {row['seconds']:.0f}s", flush=True)
    return rows


# ====================================================================== fases
LRS = {"mlp": (0.1, 0.01, 0.001), "cnn": (3e-4, 1e-3, 3e-3)}
VAL_MEM = {"cifar10": 1000, "cifar100": 1000}


def phase_val_lr(a):
    """Tasa de las referencias locales elegida en validación (semilla 10, split "val",
    M = 1000): la de mayor exactitud final por (red, método). Grillas: MLP con SGD, la de
    Caccia et al. (0.1, 0.01, 0.001); CNN con Adam, la de cnn_backprop.py."""
    out = {}
    for net in a.nets:
        for method in ("er", "erace"):
            scores = {}
            for lr in LRS[net]:
                spec = f"{net}_{method}+lr={lr:g}"
                rows = run_grid("val_lr", a.ds, [spec], [VAL_MEM[a.ds]], VAL_SEEDS, "val")
                scores[lr] = float(np.mean([r["acc"] for r in rows]))
            best = max(scores, key=lambda v: scores[v])
            out[f"{net}_{method}"] = dict(lr=best, scores=scores)
            print(f"[val_lr] {a.ds} {net}_{method}: {scores} -> lr={best:g}", flush=True)
    path = RESULTS / "split_cifar_val_lr.json"
    allv = json.loads(path.read_text()) if path.exists() else {}
    allv.setdefault(a.ds, {}).update(out)
    allv["rule"] = phase_val_lr.__doc__
    path.write_text(json.dumps(allv, indent=1))


def chosen_lr(ds: str, base: str) -> float:
    return json.loads((RESULTS / "split_cifar_val_lr.json").read_text())[ds][base]["lr"]


def resolve(models, ds):
    """Las referencias sin `lr` toman la elegida en validación."""
    out = []
    for m in models:
        base, kv = parse(m)
        if base.startswith(("mlp_", "cnn_")) and "lr" not in kv:
            m = f"{m}+lr={chosen_lr(ds, base):g}"
        out.append(m)
    return out


def phase_run(a):
    if a.gain_lr is not None:                          # control: 0 = votos sin pesar (la red de antes)
        Cortex.GAIN_LR = float(a.gain_lr)
    rows = run_grid(f"{a.ds}_{a.split}{a.tag}", a.ds, resolve(a.models, a.ds), a.mems, a.seeds, a.split,
                    iid=a.iid, tag=a.tag)
    return rows


def phase_summary(a):
    rows = []
    for p in sorted(CACHE.glob("*.jsonl")):
        if p.stem.startswith("val_lr"):
            continue
        tag = p.stem[p.stem.index("@"):] if "@" in p.stem else ""
        rows += [dict(r, model=r["model"] + tag) for r in (json.loads(line)["row"] for line in p.read_text().splitlines())]
    keys = ["acc", "forgetting", "learn_acc", "slow_acc", "fast_acc", "neurons", "stored", "evicted", "bytes",
            "seconds"] + [f"task{k}" for k in range(1, 21)]
    summary = agg(rows, ("scenario", "split", "order", "memory", "model"), keys)
    for d in sorted(summary, key=lambda d: (d["scenario"], d["split"], d["order"], d["memory"], d["model"])):
        print(f"  {d['scenario']:8s} {d['split']:4s} {d['order']:5s} M={d['memory']:<6d} {d['model'][:48]:48s} "
              f"n={d['seeds']} " + fmt(d, ["acc", "forgetting", "learn_acc", "slow_acc", "fast_acc"]), flush=True)
    cfg = dict(tasks=TASKS, n_small=N_SMALL, val_frac=VAL_FRAC, test_seeds=TEST_SEEDS, val_seeds=VAL_SEEDS,
               protocol=__doc__, published=PUBLISHED,
               val_lr=json.loads((RESULTS / "split_cifar_val_lr.json").read_text())
               if (RESULTS / "split_cifar_val_lr.json").exists() else None)
    (RESULTS / "split_cifar.json").write_text(json.dumps(dict(config=cfg, summary=summary, rows=rows),
                                                         indent=1, default=float))
    log = CsvLog("split_cifar", ["scenario", "split", "order", "memory", "model", "seed"] + keys)
    for r in rows:
        log._w.writerow([r.get(k, "") for k in ("scenario", "split", "order", "memory", "model", "seed")] +
                        [f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "") for k in keys])
    log.close()


PHASES = {"val_lr": phase_val_lr, "run": phase_run, "summary": phase_summary}


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=sorted(PHASES))
    ap.add_argument("ds", nargs="?", default="cifar10", choices=sorted(TASKS))
    ap.add_argument("--models", nargs="+", default=["c2+proj.ace=true"])
    ap.add_argument("--mems", nargs="+", type=int, default=[200, 1000])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(TEST_SEEDS))
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--iid", action="store_true", help="control sin secuencia: las mismas imágenes mezcladas")
    ap.add_argument("--nets", nargs="+", default=["mlp", "cnn"])
    ap.add_argument("--tag", default="", help="sufijo de la fase y del modelo (p. ej. @fiab, @base)")
    ap.add_argument("--gain-lr", type=float, default=None,
                    help="Cortex.GAIN_LR para esta corrida (0: votos sin pesar, la red de d48dba9)")
    a = ap.parse_args()
    PHASES[a.phase](a)


if __name__ == "__main__":
    main()
