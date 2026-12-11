"""Referencia en numpy de los tres núcleos del banco de lenguajes. Es también la especificación:
C, C++ y Rust deben dar estados bit a bit iguales a este archivo (tests en test_equivalencia.py).

Reglas comunes, para que el resultado no dependa del lenguaje ni del compilador:
  - Aleatoriedad por contador (sin estado): h(seed, stream, a, b) con el finalizador de splitmix64.
    unif32 = (h >> 40) * 2^-24 en float32; unif64 = (h >> 11) * 2^-53 en float64. Es además lo
    que se usa en GPU (cada hilo calcula su número sin compartir un generador).
  - Constantes exactas en binario (potencias de 2) para que ningún parser redondee distinto.
  - Sin transcendentes en el lazo: la ráfaga usa la sigmoide algebraica 0.5 + 0.5 x / (1 + |x|).
    (El núcleo de agent/dendritas usa expf y -ffast-math; expf de glibc y el exp SIMD de numpy
    pueden diferir en 1 ulp, y -ffast-math reordena sumas.)
  - Sin contracción a FMA (C y C++ con -ffp-contract=off; Rust y numpy nunca contraen).
  - Sumas de reducción en orden secuencial de índice (np.add.accumulate), nunca por pares.
  - Suma dispersa I[post] += w en el orden de eventos ascendente y, dentro de cada evento, en el
    orden de su lista de salida (np.add.at es secuencial). Con 2 hilos cada hilo se queda con un
    rango de neuronas postsinápticas, así que el orden por neurona no cambia: 1 y 2 hilos dan
    el mismo resultado bit a bit.

Núcleo a: red por eventos de N piramidales de dos compartimentos (basado en
bioelastic/dendritas/_core.c de agent/dendritas), con N fuentes de entrada de Poisson.
  Basal: fan-in acotado, fila i con K/2..K sinapsis desde las entradas (CSR por neurona post),
  plásticas; se propaga por eventos con la lista de salida de cada entrada (post, sid).
  Apical: cada piramidal que hizo ráfaga en t-1 empuja K/8 sinapsis fijas sobre apicales (sólo
  pasa la ráfaga: facilitación). SST: inhibe el apical en proporción a la fracción de eventos de
  la población en t-1, con peso por neurona que aprende a llevar el apical a su punto fijo c.
  PV: inhibe el soma en proporción a la tasa media de la población, peso de Vogels por neurona.
  Umbral adaptativo (costo por spike), refractario, plasticidad intrínseca.
  Plasticidad por ráfaga: en cada evento de i, dW_is = eta (B_i - pb - lam) xin_pre(s).
Núcleo b: actualización sináptica dispersa de tres factores con traza de elegibilidad por
  sinapsis, en todas las sinapsis (CSR, fan-in acotado K/2..K), más la corriente de los
  presinápticos que dispararon.
Núcleo c: un paso del mundo digital de agent/mundo (bioelastic/mundo/mundo.py, Mundo.paso) con
  A agentes y 16 fuentes, en estructura de arrays: observación, avance de las fuentes, actos
  (apuesta con stock compartido, guardar, reorganizar), liquidación en dos etapas, corrupción
  latente, reparación, muerte y reposición, regeneración del stock y cambio de contexto. La mente
  de cada agente se reemplaza por un acto pseudoaleatorio por contador (el banco mide el mundo).

Uso: python ref_numpy.py <a|b|c> N K pasos reps hilos semilla [calentamiento]
Imprime una línea JSON con el mismo formato que los binarios compilados.
"""
from __future__ import annotations

import json
import resource
import sys
import time

import numpy as np

U = np.uint64
F = np.float32
G = U(0x9E3779B97F4A7C15)
M1 = U(0xBF58476D1CE4E5B9)
M2 = U(0x94D049BB133111EB)
S30, S27, S31, S40, S11 = U(30), U(27), U(31), U(40), U(11)
INV24 = F(1.0 / 16777216.0)
INV53 = 2.0 ** -53
np.seterr(over="ignore")


def _mix(z):
    z = z + G
    z = (z ^ (z >> S30)) * M1
    z = (z ^ (z >> S27)) * M2
    return z ^ (z >> S31)


def h(seed, stream, a, b):
    """a y b: enteros o arrays de enteros no negativos."""
    z = _mix(np.asarray(U(seed) ^ (U(stream) * G), dtype=U))
    z = _mix(z ^ np.asarray(a, dtype=U))
    return _mix(z ^ np.asarray(b, dtype=U))


def h_range(seed, stream, n, b=0, chunk=1 << 24):
    """h(seed, stream, i, b) para i = 0..n-1, por bloques (memoria acotada)."""
    out = np.empty(n, U)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = h(seed, stream, np.arange(s, e, dtype=U), b)
    return out


def unif32(x):
    return (x >> S40).astype(F) * INV24


def unif64(x):
    return (x >> S11).astype(np.float64) * INV53


def checksum(arrays):
    """Suma posicional de los bits de cada array, combinada con splitmix. Debe coincidir en todos
    los lenguajes. Devuelve (total, lista por array) como enteros sin signo de 64 bits."""
    tot = U(0)
    parts = []
    for a in arrays:
        a = np.ascontiguousarray(a).ravel()
        if a.dtype.itemsize == 8:
            bits = a.view(U)
        elif a.dtype.itemsize == 4:
            bits = a.view(np.uint32).astype(U)
        elif a.dtype.itemsize == 1:
            bits = a.view(np.uint8).astype(U)
        else:
            raise TypeError(a.dtype)
        cs = U(0)
        for s in range(0, bits.size, 1 << 24):
            i = np.arange(s, min(bits.size, s + (1 << 24)), dtype=U)
            cs = cs + ((bits[s:s + i.size] ^ (i * G)) * (U(2) * i + U(1))).sum(dtype=U)
        parts.append(int(cs))
        tot = _mix(U(tot) ^ U(cs))
    return int(tot), parts


def seqsum(x):
    """Suma en float32 en orden de índice (como un for en C)."""
    return F(np.add.accumulate(x)[-1]) if x.size else F(0)


def ranges(ptr, idx):
    """Concatena los rangos ptr[j]..ptr[j+1] para j en idx, en ese orden."""
    if idx.size == 0:
        return np.empty(0, np.int64)
    st = ptr[idx].astype(np.int64)
    ln = (ptr[idx + 1] - ptr[idx]).astype(np.int64)
    tot = int(ln.sum())
    if tot == 0:
        return np.empty(0, np.int64)
    off = np.repeat(st - np.concatenate(([0], np.cumsum(ln)[:-1])), ln)
    return np.arange(tot, dtype=np.int64) + off


def fanin(seed, stream, N, K):
    half = K // 2
    lens = (U(half) + h_range(seed, stream, N) % U(half + 1)).astype(np.int64)
    ptr = np.zeros(N + 1, np.int64)
    np.cumsum(lens, out=ptr[1:])
    return lens, ptr


# --------------------------------------------------------------------------- núcleo a
class KernelA:
    dm, dp, da, de, dth = F(0.9375), F(0.875), F(0.875), F(0.96875), F(0.984375)
    thr_inc, refr_ms, alpha, c, pb, lam, lpb = F(0.0625), 2, F(1.0), F(2.0), F(0.25), F(0.0), F(-1.0)
    e_max, rate_in, eta, eta_pv, eta_ip, eta_s = F(0.125), F(0.0625), F(2**-8), F(2**-7), F(2**-13), F(2**-10)
    rho, pv_gain, wmax, bias0 = F(0.03125), F(1.0), F(1.0), F(2**-6)

    def __init__(self, N, K, seed):
        self.N = N; self.Nin = Nin = N; self.K = K; self.seed = seed
        self.Ka = Ka = max(1, K // 8)
        self.lens, self.row_ptr = fanin(seed, 5, N, K)
        S = int(self.row_ptr[-1]); self.S = S
        self.pre = (h_range(seed, 6, S) % U(Nin)).astype(np.uint32)
        w0 = F(8.0) / F(K)
        self.w = (unif32(h_range(seed, 3, S)) - F(0.25)) * w0
        post = np.repeat(np.arange(N, dtype=np.uint32), self.lens)
        self.out_sid = np.argsort(self.pre, kind="stable").astype(np.uint32)
        self.out_post = post[self.out_sid]
        del post
        self.out_ptr = np.zeros(Nin + 1, np.int64)
        np.cumsum(np.bincount(self.pre, minlength=Nin), out=self.out_ptr[1:])
        na = N * Ka
        ap = (h_range(seed, 7, na) % U(N)).astype(np.uint32)
        ya = (unif32(h_range(seed, 8, na)) - F(0.5)) * F(0.5)
        seg = np.repeat(np.arange(N, dtype=np.uint64), Ka)
        o = np.argsort(seg * U(N) + ap.astype(U), kind="stable")
        self.aout_post, self.ya = ap[o], ya[o]
        self.aout_ptr = np.arange(N + 1, dtype=np.int64) * Ka
        self.pin = self.rate_in * unif32(h_range(seed, 4, Nin))
        f0 = lambda v=0.0: np.full(N, F(v), F)
        self.v, self.u, self.thr, self.erate = f0(), f0(self.c), f0(), f0()
        self.bias, self.wpv, self.sst = f0(self.bias0), f0(1.0), f0()
        self.refr = np.zeros(N, np.int32)
        self.cnt_e = np.zeros(N, np.uint32); self.cnt_b = np.zeros(N, np.uint32)
        self.xin = np.zeros(Nin, F)
        self.pvsum = F(0); self.ne_prev = 0; self.bprev = np.empty(0, np.int64); self.t = 0
        self.syn = 0
        self.pvg_n = self.pv_gain / F(N)
        self.cda = (F(1) - self.da) * self.c
        self.ode = F(1) - self.de
        self.dpos = self.eta * ((F(1) - self.pb) - self.lam)
        self.dneg = self.eta * ((F(0) - self.pb) - self.lam)
        self.ins = np.arange(Nin, dtype=U)
        self.neu = np.arange(N, dtype=U)

    def step(self):
        N, t, s = self.N, self.t, self.seed
        fr_prev = F(self.ne_prev) / F(N)
        spk = unif32(h(s, 1, t, self.ins)) < self.pin
        self.xin = self.xin * self.dp + spk.astype(F)
        self.u = (self.u * self.da + self.cda) - self.sst * fr_prev
        I = self.bias.copy()
        ein = np.flatnonzero(spk)
        idx = ranges(self.out_ptr, ein)
        np.add.at(I, self.out_post[idx], self.w[self.out_sid[idx]])
        aidx = ranges(self.aout_ptr, self.bprev)
        np.add.at(self.u, self.aout_post[aidx], self.ya[aidx])
        pv = self.pvsum * self.pvg_n
        self.thr = self.thr * self.dth
        ref = self.refr > 0
        self.refr[ref] -= 1
        act = ~ref
        vnew = (self.v * self.dm + I) - self.wpv * pv
        self.v = np.where(act, vnew, self.v)
        spike = act & (self.v >= F(1) + self.thr)
        self.v[spike] = F(0); self.refr[spike] = self.refr_ms
        self.thr[spike] = self.thr[spike] + self.thr_inc
        ev = np.flatnonzero(spike)
        hh = F(1) - self.erate[ev] / self.e_max
        hh = np.where(hh < F(0), F(0), hh)
        ue = self.u[ev]
        x = (self.alpha * hh) * (ue - self.c) + self.lpb
        q = x / (F(1) + np.abs(x))
        p = np.where(ue > F(0), F(0.5) + F(0.5) * q, F(0))
        r = unif32(h(s, 2, t, ev.astype(U)))
        b = (p > F(0)) & (r < p)
        self.cnt_e[ev] += 1; self.cnt_b[ev] += b.astype(np.uint32)
        self.erate = self.erate * self.de + spike.astype(F) * self.ode
        d = np.where(b, self.dpos, self.dneg)
        ridx = ranges(self.row_ptr, ev)
        dr = np.repeat(d, self.lens[ev])
        nw = self.w[ridx] + dr * self.xin[self.pre[ridx]]
        nw = np.where(nw > self.wmax, self.wmax, nw)
        nw = np.where(nw < -self.wmax, -self.wmax, nw)
        self.w[ridx] = nw
        self.syn += idx.size + aidx.size + ridx.size
        self.pvsum = seqsum(self.erate)
        pvm = self.pvsum / F(N)
        fr = F(ev.size) / F(N)
        err = self.erate - self.rho
        wpv = self.wpv + (self.eta_pv * err) * pvm
        self.wpv = np.where(wpv < F(0), F(0), wpv)
        self.bias = self.bias - self.eta_ip * err
        self.sst = self.sst + (self.eta_s * fr) * (self.u - self.c)
        self.bprev = ev[b]
        self.ne_prev = ev.size
        self.t += 1

    def state(self):
        return [self.v, self.u, self.thr, self.erate, self.bias, self.wpv, self.sst, self.refr,
                self.cnt_e, self.cnt_b, self.xin, self.w, np.array([self.pvsum], F)]


# --------------------------------------------------------------------------- núcleo b
class KernelB:
    dp, de, p_pre, eta, wmax = F(0.875), F(0.9375), F(0.03125), F(2**-10), F(1.0)

    def __init__(self, N, K, seed):
        self.N = N; self.seed = seed
        self.lens, self.row_ptr = fanin(seed, 15, N, K)
        S = int(self.row_ptr[-1]); self.S = S
        self.col = (h_range(seed, 16, S) % U(N)).astype(np.uint32)
        self.w = (unif32(h_range(seed, 17, S)) - F(0.5)) * F(0.125)
        self.e = np.zeros(S, F)
        self.xpre = np.zeros(N, F)
        self.I = np.zeros(N, F)
        self.postidx = np.repeat(np.arange(N, dtype=np.int64), self.lens)
        self.order = np.argsort(-self.lens, kind="stable")
        self.cnt = np.array([(self.lens > p).sum() for p in range(int(self.lens.max()) + 1)])
        self.ids = np.arange(N, dtype=U)
        self.t = 0; self.syn = 0

    def step(self):
        t, s = self.t, self.seed
        spkf = (unif32(h(s, 11, t, self.ids)) < self.p_pre).astype(F)
        self.xpre = self.xpre * self.dp + spkf
        pt = unif32(h(s, 12, t, self.ids)) - F(0.5)
        M = unif32(h(s, 13, t, 0)) - F(0.5)
        etaM = self.eta * M
        self.e = self.e * self.de + self.xpre[self.col] * pt[self.postidx]
        w = self.w + etaM * self.e
        w = np.where(w > self.wmax, self.wmax, w)
        self.w = np.where(w < -self.wmax, -self.wmax, w)
        contrib = self.w * spkf[self.col]
        I = np.zeros(self.N, F)
        for p in range(self.cnt.size):
            if self.cnt[p] == 0:
                break
            rows = self.order[:self.cnt[p]]
            I[rows] += contrib[self.row_ptr[rows] + p]
        self.I = I
        self.syn += self.S
        self.t += 1

    def state(self):
        return [self.xpre, self.e, self.w, self.I]


# --------------------------------------------------------------------------- núcleo c
class KernelC:
    Ks, NE, NOBS = 16, 256, 70
    unit = np.array([0.08, 0.0, 0.04, 0.0, 0.0, 0.0])
    basal, cambiar, apostar, guardar, reorganizar = 0.001, 0.0008, 0.0008, 0.001, 0.006
    por_entrada, por_spike, por_sinapsis = 2.0e-5, 2.0e-5, 4.0e-8
    E0, E_max, cap = 0.6, 1.0, 48

    def __init__(self, A, K_unused, seed):
        self.A = A; self.seed = seed
        Ks = self.Ks
        k = np.arange(Ks)
        self.role = (k % 6).astype(np.int32)
        self.firma = (k % 4).astype(np.int32)
        self.payer = self.role < 3
        self.uk = self.unit[self.role]
        tab = (h_range(seed, 21, Ks * 32) % U(4)).astype(np.int32).reshape(Ks, 2, 4, 4)
        for kk in range(Ks):
            if self.role[kk] != 3:
                tab[kk, 1] = tab[kk, 0]
        self.tab = tab
        self.sym = (h_range(seed, 22, Ks) % U(4)).astype(np.int32)
        self.prev = (h_range(seed, 23, Ks) % U(4)).astype(np.int32)
        self.stock = np.where(self.payer, 4, 0).astype(np.int32)
        self.ctx = 0
        self.entrada = float(sum(self.stock[kk] * self.uk[kk] for kk in range(Ks)))
        self.entrada += A * self.E0
        self.disipada = 0.0
        self.fuente = (h_range(seed, 20, A) % U(Ks)).astype(np.int32)
        z = lambda: np.zeros(A)
        self.E = np.full(A, self.E0); self.liq1, self.liq2, self.cor1, self.cor2, self.C = z(), z(), z(), z(), z()
        self.edad = np.zeros(A, np.int32); self.gusto = np.full(A, -1, np.int32)
        self.mval = np.full((A, self.NE), -1, np.int8)
        self.mt = np.zeros((A, self.NE), np.int32)
        self.minv = np.zeros((A, self.NE), np.uint8)
        self.mcount = np.zeros(A, np.int32)
        self.gasto = np.zeros(A)
        self.obs = np.zeros((A, self.NOBS), F)
        self.ids = np.arange(A, dtype=U)
        self.ar = np.arange(A)
        self.t = 0; self.syn = 0

    def step(self):
        A, Ks, t, s = self.A, self.Ks, self.t, self.seed
        ar, f = self.ar, self.fuente
        # 1-2. observación
        cnt = np.bincount(f, minlength=Ks)
        o = self.obs
        o[:] = F(0)
        o[ar, f] = F(1)
        o[ar, Ks + self.sym[f]] = F(1)
        o[ar, Ks + 4 + self.prev[f]] = F(1)
        key = f * 16 + self.prev[f] * 4 + self.sym[f]
        v = self.mval[ar, key]
        m = v >= 0
        o[ar[m], Ks + 8 + v[m]] = F(1)
        o[:, Ks + 12:2 * Ks + 12] = self.stock.astype(F) / F(4.0)
        ot = np.minimum(cnt[None, :] - (np.arange(Ks)[None, :] == f[:, None]), 3)
        o[:, 2 * Ks + 12:3 * Ks + 12] = ot.astype(F) / F(3.0)
        g = self.gusto >= 0
        o[ar[g], 3 * Ks + 12 + self.gusto[g]] = F(1)
        o[:, 3 * Ks + 16 + self.ctx] = F(1)
        o[:, 3 * Ks + 18] = self.E.astype(F); o[:, 3 * Ks + 19] = self.C.astype(F)
        o[:, 3 * Ks + 20] = self.liq1.astype(F); o[:, 3 * Ks + 21] = self.cor1.astype(F)
        # 3. las fuentes avanzan
        rnd = ((self.role == 1) | (self.role == 5))
        sig = self.tab[np.arange(Ks), self.ctx, self.prev, self.sym]
        hr = (h(s, 25, t, np.arange(Ks, dtype=U)) % U(4)).astype(np.int32)
        sig = np.where(rnd, hr, sig).astype(np.int32)
        # 4. invalidar lo contradicho
        bad = m & (v != sig[f])
        self.minv[ar[bad], key[bad]] = 1
        # 5. actos (en orden de agente: el stock y la energía disipada son compartidos)
        hh = h(s, 24, t, self.ids)
        act = (hh % U(Ks + 4)).astype(np.int64)
        resp = ((hh >> U(16)) & U(3)).astype(np.int64)
        spikes = ((hh >> U(24)) & U(1023)).astype(np.int64)
        self.gusto[:] = -1
        gasto = np.full(A, self.basal)
        mv = (act >= 1) & (act <= Ks) & (act - 1 != f)
        f[mv] = (act[mv] - 1).astype(np.int32)
        gasto[mv] = gasto[mv] + self.cambiar
        for i in np.flatnonzero(act > Ks):
            a = act[i]
            k = int(f[i])
            if a == Ks + 1:
                gasto[i] += self.apostar
                if self.payer[k] and self.stock[k] > 0:
                    e = float(self.uk[k])
                    self.stock[k] -= 1
                    if resp[i] == sig[k]:
                        self.liq1[i] += e
                    else:
                        self.disipada += e
                    if self.role[k] == 2:
                        self.cor1[i] += 0.3
                    self.gusto[i] = self.firma[k]
            elif a == Ks + 2:
                gasto[i] += self.guardar
                kk = k * 16 + self.prev[k] * 4 + self.sym[k]
                if self.mval[i, kk] >= 0 or self.mcount[i] < self.cap:
                    if self.mval[i, kk] < 0:
                        self.mcount[i] += 1
                    self.mval[i, kk] = sig[k]; self.mt[i, kk] = t; self.minv[i, kk] = 0
            else:
                gasto[i] += self.reorganizar
                mv_, mi = self.mval[i], self.minv[i]
                rm = (mv_ >= 0) & ((mi != 0) | (self.mt[i] < t - 300))
                mv_[rm] = -1; mi[rm] = 0
                self.mcount[i] -= int(rm.sum())
        gasto = gasto + (self.por_spike * spikes.astype(np.float64) +
                         self.por_sinapsis * (spikes * 137).astype(np.float64))
        gasto = gasto + self.por_entrada * self.mcount.astype(np.float64)
        self.gasto = gasto
        # 6.
        self.prev = self.sym; self.sym = sig
        # 7. metabolismo
        f1 = self.liq1 / 4.0; f2 = self.liq2 / 8.0
        self.liq1 = self.liq1 - f1; self.liq2 = self.liq2 + (f1 - f2)
        c1 = self.cor1 / 12.0; c2 = self.cor2 / 15.0
        self.cor1 = self.cor1 - c1; self.cor2 = self.cor2 + (c1 - c2)
        E = self.E + f2; C = self.C + c2
        key = f * 16 + self.prev[f] * 4 + self.sym[f]
        m = self.mval[ar, key] >= 0
        self.mt[ar[m], key[m]] = t
        hc = h(s, 26, t, self.ids); hs = h(s, 27, t, self.ids)
        cor = (self.mcount > 0) & (unif64(hc) < 0.05 * C)
        slot = (hs % U(self.NE)).astype(np.int64)
        cor &= self.mval[ar, slot] >= 0
        self.mval[ar[cor], slot[cor]] = ((hs[cor] >> U(32)) & U(3)).astype(np.int8)
        rep = 0.01 * C
        rep = np.where(C < rep, C, rep)
        costo = gasto + rep * 0.02
        pagado = np.where(E < costo, E, costo)
        E = E - pagado
        C = np.where(pagado >= costo - 1e-15, C - rep, C)
        over = E > self.E_max
        exc = np.where(over, E - self.E_max, 0.0)
        E = np.where(over, self.E_max, E)
        self.edad += 1
        dead = E <= 0.0
        cont = np.where(dead, (E + self.liq1) + self.liq2, 0.0)
        seqd = np.stack([pagado, exc, cont], axis=1).ravel()
        self.disipada = float(np.add.accumulate(np.concatenate(([self.disipada], seqd)))[-1])
        if dead.any():
            d = np.flatnonzero(dead)
            E[d] = self.E0; self.liq1[d] = 0.0; self.liq2[d] = 0.0; self.cor1[d] = 0.0
            self.cor2[d] = 0.0; C[d] = 0.0; self.edad[d] = 0; self.gusto[d] = -1
            self.mval[d] = -1; self.minv[d] = 0; self.mcount[d] = 0
            f[d] = (h(s, 29, t, d.astype(U)) % U(Ks)).astype(np.int32)
            self.entrada = float(np.add.accumulate(np.concatenate(([self.entrada], np.full(d.size, self.E0))))[-1])
        self.E, self.C = E, C
        # 8. regeneración del stock
        for k in range(Ks):
            if self.payer[k] and self.stock[k] < 4 and unif64(h(s, 28, t, k)) < 0.08:
                self.stock[k] += 1
                self.entrada += float(self.uk[k])
        # 9. contexto
        if t % 50 == 49:
            self.ctx = 1 - self.ctx
        self.syn += A
        self.t += 1

    def state(self):
        return [self.fuente, self.E, self.liq1, self.liq2, self.cor1, self.cor2, self.C, self.edad,
                self.gusto, self.mval, self.mt, self.minv, self.mcount, self.obs, self.stock,
                self.sym, self.prev, np.array([self.disipada, self.entrada]),
                np.array([self.ctx], np.int32)]


KERNELS = {"a": KernelA, "b": KernelB, "c": KernelC}


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime, r.ru_stime


def main(argv):
    kern, N, K, steps, reps, threads, seed = argv[:7]
    warm = int(argv[7]) if len(argv) > 7 else 1
    N, K, steps, reps, seed = int(N), int(K), int(steps), int(reps), int(seed)
    u0, s0 = cpu(); w0 = time.perf_counter()
    k = KERNELS[kern](N, K, seed)
    u1, s1 = cpu(); w1 = time.perf_counter()
    for _ in range(warm):
        k.step()
    syn0 = k.syn
    out = {"lang": "python-numpy", "variant": "numpy", "kernel": kern, "N": N, "K": K, "steps": steps,
           "threads": 1, "seed": seed, "warmup": warm, "setup_user": u1 - u0, "setup_wall": w1 - w0, "reps": []}
    for _ in range(reps):
        a, b = cpu(); w = time.perf_counter(); sy = k.syn
        for _ in range(steps):
            k.step()
        c, d = cpu()
        out["reps"].append({"user": c - a, "sys": d - b, "wall": time.perf_counter() - w, "syn": k.syn - sy})
    tot, parts = checksum(k.state())
    out["checksum"] = f"{tot:016x}"
    out["parts"] = [f"{p:016x}" for p in parts]
    out["syn_total"] = k.syn - syn0
    out["maxrss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
