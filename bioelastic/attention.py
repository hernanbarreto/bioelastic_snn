"""Área recurrente de atención sobre el código de un área sensorial (opción de `Cortex`).

En lugar de apilar otra área hacia adelante (V2, V3), el área mira el código de V1 en T
vistazos. Cada vistazo lo elige una consulta que sale del propio estado del área:

  consulta    q_t = Q ŝ_{t-1} + q0 («qué»: un vector en el espacio de rasgos de V1) y
              l_t = L ŝ_{t-1} + l0 («dónde»: un sesgo por posición). Con ŝ_0 = 0 el primer
              vistazo lo deciden los sesgos aprendidos.
  puntaje     a_p = beta * e_p + q_t · Ĉ_p + l_t[p] - ior * IOR_t[p] en las posiciones con
              energía (e_p = ||C_p|| / max, Ĉ_p = C_p / ||C_p||); IOR_t marca las ventanas ya
              miradas (inhibición de retorno).
  atención    α_t = softmax(a / tau). Con `explore` (al aprender) el centro se muestrea de α_t;
              si no, es el de mayor α_t.
  vistazo     x_t = [ventana win x win de C alrededor del centro, normalizada ;
              omega * φ(p_t - c)], con φ un código de lugar gaussiano sobre una grilla de
              `grid` x `grid` desplazamientos y c el centroide de energía de C: el «dónde» es
              relativo al objeto (un desplazamiento de la imagen no lo cambia).
  unidades    una `ElasticLayer` sobre x_t (k-WTA por tiempo al primer spike, neurogénesis,
              poda y tope `max_units` con desalojo por utilidad). Cada vistazo suma la fuerza
              de sus ganadoras a la traza s_t = s_{t-1} + y_t. El código del área es ŝ_T.
  lector      `Readout` de 3 factores sobre ŝ_t: p_t = softmax(R ŝ_t / temperatura).

Aprendizaje (todo local, en línea; ningún error vuelve a V1):
  lector      regla delta de 3 factores sobre ŝ_t en cada vistazo.
  unidades    Hebb + 3 factores por vistazo: la ganadora más temprana cuya clase preferida
              (columna del lector) es el objetivo hace STDP hacia x_t; la primera, si prefiere
              otra clase, anti-STDP. Nace una unidad si x_t es novedoso (ninguna sobre θ) o, si
              el lector falla al final, con el vistazo menos explicado.
  consulta    3 factores con dopamina escalar por vistazo: δ_t = log p_t(y) - log p_{t-1}(y)
              (p_0 uniforme), d_t = δ_t - b_t con b_t su media móvil por índice de vistazo
              (error de predicción de recompensa). Elegibilidad local de la política
              (Williams 1992): e^Q = (Ĉ_{p_t} - Σ_p α_p Ĉ_p) / tau, e^L = (1_{p_t} - α_t) / tau;
              ΔQ = lr * d_t e^Q ŝ_{t-1}^T, Δq0 = lr * d_t e^Q (L y l0 igual). Cada elección
              recibe el crédito de lo que su propio vistazo cambió en la clase correcta.

`mode`: "learn" (por defecto), "fixed" (la consulta no aprende: mira por energía con IOR) o
"random" (vistazos al azar entre las posiciones con energía). `where=False` quita el «dónde».

Las unidades tienen un identificador estable (su lugar en el código, en el lector y en la
consulta): si una unidad muere, su lugar se limpia y lo reusa la próxima que nazca.
"""
from __future__ import annotations

import json

import numpy as np

from .layer import ElasticLayer
from .readout import Readout

_EPS = 1e-3


class AttentionArea:
    def __init__(self, in_shape, n_classes: int, *, T: int = 3, win: int = 3, tau: float = 0.1,
                 beta: float = 1.0, ior: float = 4.0, min_energy: float = 0.2, grid: int = 7,
                 omega: float = 0.5, where: bool = True, max_units: int = 2048, k: int = 4,
                 theta: float = 0.6, fan_in: int = 256, lr_units: float = 0.3,
                 probation: int = 6000, survival_hits: int = 3, anti: float = 0.3,
                 maintain_every: int = 300, lr_readout: float = 0.5, temperature: float = 0.25,
                 w_init: float = 1.0, lr_query: float = 0.02, base_tau: float = 500.0,
                 d_clip: float = 2.0, grow_on_error: bool = True, mode: str = "learn",
                 seed: int = 0):
        if mode not in ("learn", "fixed", "random"):
            raise ValueError(f"mode desconocido: {mode}")
        self._config = dict(T=int(T), win=int(win), tau=float(tau), beta=float(beta), ior=float(ior),
                            min_energy=float(min_energy), grid=int(grid), omega=float(omega),
                            where=bool(where), max_units=int(max_units), k=int(k), theta=float(theta),
                            fan_in=int(fan_in), lr_units=float(lr_units), probation=int(probation),
                            survival_hits=int(survival_hits), anti=float(anti),
                            maintain_every=int(maintain_every), lr_readout=float(lr_readout),
                            temperature=float(temperature), w_init=float(w_init),
                            lr_query=float(lr_query), base_tau=float(base_tau), d_clip=float(d_clip),
                            grow_on_error=bool(grow_on_error), mode=mode, seed=int(seed))
        H, W, F = (int(v) for v in in_shape)
        self.in_shape = (H, W, F); self.P = H * W; self.F = F
        self.C = int(n_classes)
        self.T = int(T); self.win = int(win); self.tau = float(tau); self.beta = float(beta)
        self.ior = float(ior); self.min_energy = float(min_energy)
        self.omega = float(omega); self.use_where = bool(where); self.mode = mode
        self.U = int(max_units); self.anti = float(anti); self.maintain_every = int(maintain_every)
        self.w_init = float(w_init); self.lr_query = float(lr_query); self.base_tau = float(base_tau)
        self.d_clip = float(d_clip); self.grow_on_error = bool(grow_on_error)
        self.rng = np.random.default_rng(seed)
        self.explore = True                                   # al aprender, el centro se muestrea

        # ventanas: índices de posición (con -1 fuera de la lámina) alrededor de cada centro
        r = self.win // 2
        ys, xs = np.divmod(np.arange(self.P), W)
        dy, dx = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
        wy = ys[:, None] + dy.ravel()[None, :]; wx = xs[:, None] + dx.ravel()[None, :]
        inside = (wy >= 0) & (wy < H) & (wx >= 0) & (wx < W)
        self._win = np.where(inside, wy * W + wx, -1)        # (P, win*win)
        self._pos = np.stack([ys, xs], axis=1).astype(np.float32)
        # código de lugar: grilla de desplazamientos relativos al centroide
        g = int(grid)
        cy = np.linspace(-(H - 1) / 2.0, (H - 1) / 2.0, g); cx = np.linspace(-(W - 1) / 2.0, (W - 1) / 2.0, g)
        self._centers = np.stack(np.meshgrid(cy, cx, indexing="ij"), axis=-1).reshape(-1, 2).astype(np.float32)
        self._sigma = np.float32(max((H - 1) / max(g - 1, 1), 1.0))
        self.G = len(self._centers) if self.use_where else 0
        self.D = self.win * self.win * F + self.G

        self.layer = ElasticLayer(self.D, fan_in=int(fan_in), k=int(k), theta=float(theta),
                                  lr=float(lr_units), max_neurons=self.U, probation=int(probation),
                                  survival_hits=int(survival_hits), evict="utility",
                                  capacity=min(256, self.U))
        self.layer.on_add = self._on_add
        self.layer.on_remove = self._on_remove
        self.ids = np.zeros(self.U, dtype=np.int64)          # unidad de la capa -> lugar estable
        self._free = list(range(self.U - 1, -1, -1))         # lugares libres (se usa el menor)
        self.R = Readout(self.C, capacity=self.U, consolidation=0.0, lr=float(lr_readout),
                         temperature=float(temperature))
        self.R.n = self.U
        self.Qf = np.zeros((F, self.U), dtype=np.float32); self.qf0 = np.zeros(F, dtype=np.float32)
        self.Ql = np.zeros((self.P, self.U), dtype=np.float32); self.ql0 = np.zeros(self.P, dtype=np.float32)
        self.base = np.zeros(self.T, dtype=np.float64); self.base_n = np.zeros(self.T, dtype=np.int64)
        self._last = None
        self.code = np.zeros(self.U, dtype=np.float32)
        self.recruited = 0; self.grown = 0; self.steps = 0

    # ------------------------------------------------------------------ identificadores
    def _on_add(self, j: int):
        sid = self._free.pop()
        self.ids[j] = sid
        self.R.W[:, sid] = 0.0; self.Qf[:, sid] = 0.0; self.Ql[:, sid] = 0.0
        if self._pending is not None:
            self.R.W[self._pending, sid] = np.float32(self.w_init)   # asociación de un ensayo

    def _on_remove(self, j: int, last: int):
        sid = int(self.ids[j])
        self.R.W[:, sid] = 0.0; self.Qf[:, sid] = 0.0; self.Ql[:, sid] = 0.0
        self._free.append(sid)
        self.ids[j] = self.ids[last]

    _pending = None

    def units(self) -> int:
        return self.layer.n

    # ------------------------------------------------------------------ pase
    def _where(self, p: int, c: np.ndarray) -> np.ndarray:
        d = self._pos[p] - c
        z = np.exp(-((self._centers - d) ** 2).sum(axis=1) / (2.0 * self._sigma ** 2)).astype(np.float32)
        return z / np.float32(max(float(np.sqrt(z @ z)), 1e-12))

    def _glimpse(self, Cf: np.ndarray, p: int, c) -> tuple:
        w = self._win[p]
        X = np.zeros((len(w), self.F), dtype=np.float32)
        ok = w >= 0
        X[ok] = Cf[w[ok]]
        x = X.ravel()
        nx = float(np.sqrt(x @ x))
        if nx > 0:
            x = x / np.float32(nx)
        idx = np.flatnonzero(x)
        val = x[idx]
        if self.use_where:
            z = self._where(p, c) * np.float32(self.omega)
            zi = np.flatnonzero(z > 1e-3)
            idx = np.concatenate([idx, self.win * self.win * self.F + zi])
            val = np.concatenate([val, z[zi]])
        return idx.astype(np.int64), val.astype(np.float32)

    def forward(self, code: np.ndarray) -> np.ndarray:
        """Código del área de abajo (H, W, F) -> potenciales del lector (C,). Guarda la
        trayectoria para aprender después."""
        Cf = np.asarray(code, dtype=np.float32).reshape(self.P, self.F)
        e = np.sqrt(np.einsum("pf,pf->p", Cf, Cf))
        mx = float(e.max())
        valid = e >= max(self.min_energy * mx, 1e-6) if mx > 0 else np.zeros(self.P, dtype=bool)
        Ch = Cf / np.maximum(e, 1e-6)[:, None]
        c = (e[:, None] * self._pos).sum(axis=0) / np.float32(e.sum()) if mx > 0 else \
            self._pos.mean(axis=0)
        eh = e / np.float32(max(mx, 1e-6))
        s = np.zeros(self.U, dtype=np.float32)
        ior = np.zeros(self.P, dtype=np.float32)
        logp = [np.full(self.C, -np.log(self.C))]
        steps = []
        for t in range(self.T):
            sn = float(np.sqrt(s @ s))
            sh = s / np.float32(sn) if sn > 0 else s
            if not valid.any():
                break
            if self.mode == "random":
                a = np.zeros(self.P, dtype=np.float32)
                alpha = valid / valid.sum()
                cand = np.flatnonzero(valid & (ior == 0))
                p = int(self.rng.choice(cand if len(cand) else np.flatnonzero(valid)))
            else:
                q = self.qf0 + (self.Qf @ sh if sn > 0 else 0.0)
                l = self.ql0 + (self.Ql @ sh if sn > 0 else 0.0)
                a = (self.beta * eh + Ch @ q + l - self.ior * ior).astype(np.float64)
                a[~valid] = -np.inf
                z = (a - a.max()) / self.tau
                alpha = np.exp(z); alpha /= alpha.sum()
                if self.explore:
                    p = int(self.rng.choice(self.P, p=alpha))
                else:
                    p = int(np.argmax(alpha))
            idx, val = self._glimpse(Cf, p, c)
            v = self.layer.forward(idx, val)
            y = np.zeros(0, dtype=np.float32); sids = np.zeros(0, dtype=np.int64)
            if len(v.winners):
                sids = self.ids[v.winners]
                y = (1.0 - v.times + _EPS).astype(np.float32) if not v.novel else \
                    np.maximum(v.cos, 0.0).astype(np.float32)
                np.add.at(s, sids, y)
            w = self._win[p]
            ior[w[w >= 0]] = 1.0
            nz = np.flatnonzero(s)
            sv = s[nz]
            ns = float(np.sqrt(sv @ sv))
            V = self.R.potentials(nz, sv / np.float32(ns)) if ns > 0 else np.zeros(self.C, dtype=np.float32)
            zz = (V - V.max()) / self.R.temperature
            lp = zz - np.log(np.exp(zz).sum())
            logp.append(lp)
            steps.append(dict(p=p, alpha=alpha, sh=sh, v=v, sids=sids, nz=nz,
                              hs=(sv / np.float32(ns)) if ns > 0 else sv, V=V))
        self.code = s
        self._last = dict(Ch=Ch, steps=steps, logp=logp, valid=valid)
        self.steps += 1
        return steps[-1]["V"] if steps else np.zeros(self.C, dtype=np.float32)

    def potentials(self) -> np.ndarray:
        st = self._last
        if st is None or not st["steps"]:
            return np.zeros(self.C, dtype=np.float32)
        return st["steps"][-1]["V"]

    # ------------------------------------------------------------------ aprendizaje
    def learn(self, target: int):
        st = self._last
        if st is None or not st["steps"]:
            return
        self._last = None
        target = int(target)
        L, R = self.layer, self.R
        steps = st["steps"]
        # dopamina por vistazo (con el lector de antes de aprender)
        lp = st["logp"]
        delta = [float(lp[t + 1][target] - lp[t][target]) for t in range(len(steps))]
        wrong_end = int(np.argmax(lp[-1])) != target
        # consulta: 3 factores (antes de que cambien las unidades: los ids siguen valiendo)
        if self.mode == "learn" and self.lr_query > 0.0:
            Ch = st["Ch"]
            for t, sp in enumerate(steps):
                self.base_n[t] += 1
                d = delta[t] - self.base[t]
                self.base[t] += (delta[t] - self.base[t]) / min(self.base_n[t], self.base_tau)
                d = float(np.clip(d, -self.d_clip, self.d_clip))
                if d == 0.0:
                    continue
                al = sp["alpha"].astype(np.float32)
                eQ = (Ch[sp["p"]] - al @ Ch) / np.float32(self.tau)
                eL = -al / np.float32(self.tau); eL[sp["p"]] += np.float32(1.0 / self.tau)
                g = np.float32(self.lr_query * d)
                self.qf0 += g * eQ; self.ql0 += g * eL
                sh = sp["sh"]; nzs = np.flatnonzero(sh)
                if len(nzs):
                    self.Qf[:, nzs] += (g * eQ)[:, None] * sh[nzs][None, :]
                    self.Ql[:, nzs] += (g * eL)[:, None] * sh[nzs][None, :]
        # lector: regla delta en cada vistazo
        for sp in steps:
            if len(sp["nz"]):
                R.learn(sp["nz"], sp["hs"], target)
        # unidades: Hebb + 3 factores por vistazo, neurogénesis por novedad o error
        # (los nacimientos van al final: un desalojo mueve índices de la capa)
        novel = []
        worst, worst_cos = None, np.inf
        for sp in steps:
            v = sp["v"]
            L.tick()
            if v.novel:
                novel.append(v)
                continue
            wn = v.winners
            sids = self.ids[wn]
            pref = R.preferred(sids)
            agree = np.flatnonzero(pref == target)
            if len(agree):
                j = int(wn[agree[0]])
                L.stdp(j, v, +1.0); L.credit(j)
            if pref[0] >= 0 and pref[0] != target:
                L.stdp(int(wn[0]), v, -self.anti)
            c0 = float(v.cos[0]) if len(v.cos) else 0.0
            if c0 < worst_cos:
                worst, worst_cos = v, c0
        grew = False
        for v in novel:
            self._pending = target
            if L.recruit(v) >= 0:
                grew = True; self.recruited += 1
            self._pending = None
        if wrong_end and self.grow_on_error and not grew and worst is not None:
            self._pending = target
            if L.recruit(worst) >= 0:
                self.grown += 1
            self._pending = None
        if self.maintain_every and L.t % self.maintain_every < len(steps):
            L.maintain()

    # ------------------------------------------------------------------ estado
    def stats(self) -> dict:
        L = self.layer
        return dict(units=L.n, created=L.created, pruned=L.pruned, evicted=L.evicted,
                    recruited=self.recruited, grown=self.grown)

    def cost(self) -> dict:
        L = self.layer
        kf = int(L.fill[:L.n].max()) if L.n else 0
        macs = self.T * (L.n * kf + self.P * (self.F + 1) + self.C * self.U)
        if self.mode == "learn":
            macs += self.T * (self.F + self.P) * self.U
        mem = (L.memory()["total"] + self.R.W.nbytes + self.Qf.nbytes + self.Ql.nbytes
               + self.qf0.nbytes + self.ql0.nbytes)
        return dict(macs=int(macs), memory_bytes=int(mem))

    def state(self) -> dict:
        L = self.layer
        n = L.n
        out = {f"L_{name}": getattr(L, name)[:n] for name in L._STATS}
        out.update(config=np.array(json.dumps(dict(self._config, in_shape=list(self.in_shape),
                                                   n_classes=self.C))),
                   L_pre=L.pre[:n], L_w=L.w[:n],
                   L_meta=np.array([L.t, L.created, L.pruned, L.evicted], dtype=np.int64),
                   ids=self.ids[:n], free=np.array(self._free, dtype=np.int64),
                   R_W=self.R.W, Qf=self.Qf, qf0=self.qf0, Ql=self.Ql, ql0=self.ql0,
                   base=self.base, base_n=self.base_n,
                   meta=np.array([self.recruited, self.grown, self.steps], dtype=np.int64))
        return out

    @classmethod
    def from_state(cls, z) -> "AttentionArea":
        cfg = json.loads(str(z["config"]))
        shape = cfg.pop("in_shape"); C = cfg.pop("n_classes")
        a = cls(tuple(shape), C, **cfg)
        L = a.layer
        n = z["L_pre"].shape[0]
        while L.cap < n:
            L._grow_capacity()
        L.pre[:n] = z["L_pre"]; L.w[:n] = z["L_w"]
        for name in L._STATS:
            getattr(L, name)[:n] = z[f"L_{name}"]
        L.t, L.created, L.pruned, L.evicted = (int(v) for v in z["L_meta"])
        L.n = n
        L.reindex()
        a.ids[:n] = z["ids"]; a._free = [int(v) for v in z["free"]]
        a.R.W[:] = z["R_W"]; a.Qf[:] = z["Qf"]; a.qf0[:] = z["qf0"]; a.Ql[:] = z["Ql"]; a.ql0[:] = z["ql0"]
        a.base[:] = z["base"]; a.base_n[:] = z["base_n"]
        a.recruited, a.grown, a.steps = (int(v) for v in z["meta"])
        return a
