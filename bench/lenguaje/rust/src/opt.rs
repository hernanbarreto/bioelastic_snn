//! Rust optimizado: estructura de arrays, sin asignaciones en el lazo, hilos persistentes por
//! repetición (std::thread::scope + Barrier). Cada hilo es dueño de un rango de neuronas
//! postsinápticas (y de sus filas de sinapsis), igual que en C: 1 y 2 hilos dan el mismo resultado.
//!
//! Lo inseguro está concentrado en `Shared` y `Lanes`: arrays que los hilos comparten por fases,
//! con escrituras en rangos disjuntos y lecturas completas sólo en fases sin escritores (las
//! separa una barrera). Con la característica `unchecked`, los accesos indirectos de los lazos
//! calientes (dispersión y recolección por índice) se hacen sin control de límites.
#![allow(unused_unsafe)]
use crate::common::*;
use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::Barrier;

macro_rules! at {
    ($s:expr, $i:expr) => {{
        #[cfg(feature = "unchecked")]
        let r = unsafe { *$s.get_unchecked($i) };
        #[cfg(not(feature = "unchecked"))]
        let r = $s[$i];
        r
    }};
}
macro_rules! at_mut {
    ($s:expr, $i:expr) => {{
        #[cfg(feature = "unchecked")]
        let r = unsafe { $s.get_unchecked_mut($i) };
        #[cfg(not(feature = "unchecked"))]
        let r = &mut $s[$i];
        r
    }};
}

/// Array compartido por fases entre hilos.
pub struct Shared<T>(UnsafeCell<Vec<T>>);
// SAFETY: el acceso concurrente sigue el protocolo de fases descrito arriba.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn new(v: Vec<T>) -> Self {
        Shared(UnsafeCell::new(v))
    }
    /// SAFETY: en la fase actual ningún otro hilo accede a `r`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn part(&self, r: Range<usize>) -> &mut [T] {
        let v = &mut *self.0.get();
        let p = v.as_mut_ptr().add(r.start);
        std::slice::from_raw_parts_mut(p, r.end - r.start)
    }
    /// SAFETY: en la fase actual ningún hilo escribe.
    unsafe fn all(&self) -> &[T] {
        &*self.0.get()
    }
    fn inner(&self) -> &Vec<T> {
        // SAFETY: sólo se llama fuera de run(), con &self y sin hilos vivos.
        unsafe { &*self.0.get() }
    }
}

/// Estado por hilo, leído por los demás en otras fases.
pub struct Lanes<T>(Vec<UnsafeCell<T>>);
// SAFETY: como `Shared`.
unsafe impl<T: Send> Sync for Lanes<T> {}
impl<T> Lanes<T> {
    /// SAFETY: sólo el hilo dueño, en una fase en la que nadie lee este carril.
    #[allow(clippy::mut_from_ref)]
    unsafe fn own(&self, k: usize) -> &mut T {
        &mut *self.0[k].get()
    }
    /// SAFETY: en una fase en la que nadie escribe este carril.
    unsafe fn get(&self, k: usize) -> &T {
        &*self.0[k].get()
    }
}

fn parallel<F: Fn(usize, Option<&Barrier>) + Sync>(t: usize, f: F) {
    if t == 1 {
        f(0, None);
        return;
    }
    let bar = Barrier::new(t);
    std::thread::scope(|s| {
        for k in 1..t {
            let (f, bar) = (&f, &bar);
            s.spawn(move || f(k, Some(bar)));
        }
        f(0, Some(&bar));
    });
}
#[inline(always)]
fn sync(b: Option<&Barrier>) {
    if let Some(b) = b {
        b.wait();
    }
}

// ============================================================================ núcleo a
/// Eventos de entrada del hilo: se escriben en P1 y los leen todos en P2.
struct LaneIn {
    ein: Vec<u32>,
    nein: usize,
}
/// Eventos y ráfagas del paso: sólo el dueño en P2; el hilo 0 en P3.
struct LaneEv {
    ev: Vec<u32>,
    evb: Vec<u8>,
    nev: usize,
    bcur: Vec<u32>,
    nbcur: usize,
    syn: u64,
}
/// Ráfagas del paso anterior: las leen todos en P2; el hilo 0 las intercambia en P3.
struct LaneB {
    bprev: Vec<u32>,
    nbprev: usize,
}
#[derive(Default)]
struct ScA {
    ne_prev: u32,
    pvsum: f32,
    pvm: f32,
    fr: f32,
}

pub struct KA {
    g: NetA,
    seed: u64,
    t: u64,
    nt: usize,
    nlo: Vec<usize>,
    w: Shared<f32>,
    v: Shared<f32>,
    u: Shared<f32>,
    thr: Shared<f32>,
    er: Shared<f32>,
    bias: Shared<f32>,
    wpv: Shared<f32>,
    sst: Shared<f32>,
    cur: Shared<f32>,
    xin: Shared<f32>,
    refr: Shared<i32>,
    cnt_e: Shared<u32>,
    cnt_b: Shared<u32>,
    lin: Lanes<LaneIn>,
    lev: Lanes<LaneEv>,
    lb: Lanes<LaneB>,
    sc: UnsafeCell<ScA>,
}
// SAFETY: `sc` sólo lo escribe el hilo 0 en la fase 3, con los demás esperando en la barrera.
unsafe impl Sync for KA {}

#[inline(always)]
fn lower_bound(a: &[u32], lo: usize, hi: usize, key: u32) -> usize {
    lo + a[lo..hi].partition_point(|&x| x < key)
}

impl KA {
    pub fn new(n: usize, k: usize, seed: u64, t: usize) -> Self {
        let mut g = build_a(n, k, seed);
        let nt = t.clamp(1, 8);
        let nlo: Vec<usize> = (0..=nt).map(|x| n * x / nt).collect();
        let m = |x: usize| nlo[x + 1] - nlo[x];
        let lin = (0..nt).map(|x| UnsafeCell::new(LaneIn { ein: vec![0; m(x)], nein: 0 })).collect();
        let lev = (0..nt)
            .map(|x| UnsafeCell::new(LaneEv { ev: vec![0; m(x)], evb: vec![0; m(x)], nev: 0, bcur: vec![0; m(x)], nbcur: 0, syn: 0 }))
            .collect();
        let lb = (0..nt).map(|x| UnsafeCell::new(LaneB { bprev: vec![0; m(x)], nbprev: 0 })).collect();
        let w = Shared::new(std::mem::take(&mut g.w));
        let f = |x: f32, m: usize| Shared::new(vec![x; m]);
        KA {
            seed,
            t: 0,
            nt,
            w,
            v: f(0.0, n),
            u: f(pa::C, n),
            thr: f(0.0, n),
            er: f(0.0, n),
            bias: f(pa::BIAS0, n),
            wpv: f(1.0, n),
            sst: f(0.0, n),
            cur: f(0.0, n),
            xin: f(0.0, g.nin),
            refr: Shared::new(vec![0; n]),
            cnt_e: Shared::new(vec![0; n]),
            cnt_b: Shared::new(vec![0; n]),
            lin: Lanes(lin),
            lev: Lanes(lev),
            lb: Lanes(lb),
            sc: UnsafeCell::new(ScA::default()),
            nlo,
            g,
        }
    }

    fn body(&self, tid: usize, steps: usize, bar: Option<&Barrier>) {
        use pa::*;
        let g = &self.g;
        let (n, nt, ka, seed) = (g.n, self.nt, g.ka, self.seed);
        let (lo, hi) = (self.nlo[tid], self.nlo[tid + 1]);
        let (slo, shi) = (g.row_ptr[lo] as usize, g.row_ptr[hi] as usize);
        let (pvg_n, cda, ode) = (PV_GAIN / n as f32, (1.0 - DA) * C, 1.0 - DE);
        let (dpos, dneg) = (ETA * ((1.0 - PB) - LAM), ETA * ((0.0 - PB) - LAM));
        let (opost, osid, optr, aout, ya) = (&g.out_post[..], &g.out_sid[..], &g.out_ptr[..], &g.aout_post[..], &g.ya[..]);
        let mut syn = 0u64;
        for st in 0..steps {
            let t = self.t + st as u64;
            // SAFETY: `sc` se escribe sólo en la fase 3.
            let (ne_prev, pvsum) = unsafe { ((*self.sc.get()).ne_prev, (*self.sc.get()).pvsum) };
            let fr_prev = ne_prev as f32 / n as f32;
            // P1: entrada de Poisson, apical, corriente tónica (rangos propios)
            unsafe {
                let lane = self.lin.own(tid);
                let xin = self.xin.part(lo..hi);
                let mut ne = 0;
                for (k, (x, &p)) in xin.iter_mut().zip(&g.pin[lo..hi]).enumerate() {
                    let j = lo + k;
                    let sp = unif32(hsh(seed, 1, t, j as u64)) < p;
                    *x = *x * DP + sp as u8 as f32;
                    lane.ein[ne] = j as u32;
                    ne += sp as usize;
                }
                lane.nein = ne;
                let (u, cur) = (self.u.part(lo..hi), self.cur.part(lo..hi));
                let (sst, bias) = (self.sst.part(lo..hi), self.bias.part(lo..hi));
                for k in 0..hi - lo {
                    u[k] = (u[k] * DA + cda) - sst[k] * fr_prev;
                    cur[k] = bias[k];
                }
            }
            sync(bar);
            // P2: propagación hacia el rango propio, soma y ráfagas, plasticidad
            unsafe {
                let cur = self.cur.part(lo..hi);
                let u = self.u.part(lo..hi);
                let w = self.w.part(slo..shi);
                for k in 0..nt {
                    let l = self.lin.get(k);
                    for &j in &l.ein[..l.nein] {
                        let (mut a, mut b) = (optr[j as usize] as usize, optr[j as usize + 1] as usize);
                        if nt > 1 {
                            if tid > 0 { a = lower_bound(opost, a, b, lo as u32); }
                            if tid < nt - 1 { b = lower_bound(opost, a, b, hi as u32); }
                        }
                        for (&p, &s) in opost[a..b].iter().zip(&osid[a..b]) {
                            *at_mut!(cur, p as usize - lo) += at!(w, s as usize - slo);
                        }
                        syn += (b - a) as u64;
                    }
                }
                for k in 0..nt {
                    let l = self.lb.get(k);
                    for &bn in &l.bprev[..l.nbprev] {
                        let (mut a, mut b) = (bn as usize * ka, bn as usize * ka + ka);
                        if nt > 1 {
                            if tid > 0 { a = lower_bound(aout, a, b, lo as u32); }
                            if tid < nt - 1 { b = lower_bound(aout, a, b, hi as u32); }
                        }
                        for (&p, &y) in aout[a..b].iter().zip(&ya[a..b]) {
                            *at_mut!(u, p as usize - lo) += y;
                        }
                        syn += (b - a) as u64;
                    }
                }
                let pv = pvsum * pvg_n;
                let lane = self.lev.own(tid);
                let (v, thr, er) = (self.v.part(lo..hi), self.thr.part(lo..hi), self.er.part(lo..hi));
                let (refr, wpv) = (self.refr.part(lo..hi), self.wpv.part(lo..hi));
                let (ce, cb) = (self.cnt_e.part(lo..hi), self.cnt_b.part(lo..hi));
                let (mut ne, mut nb) = (0usize, 0usize);
                for k in 0..hi - lo {
                    let mut th = thr[k] * DTH;
                    let mut spk = 0u8;
                    if refr[k] > 0 {
                        refr[k] -= 1;
                    } else {
                        let mut vv = (v[k] * DM + cur[k]) - wpv[k] * pv;
                        if vv >= 1.0 + th {
                            vv = 0.0;
                            refr[k] = REFR;
                            th += THR_INC;
                            spk = 1;
                            let mut hh = 1.0 - er[k] / EMAX;
                            if hh < 0.0 { hh = 0.0; }
                            let ui = u[k];
                            let mut p = 0.0f32;
                            if ui > 0.0 {
                                let x = (ALPHA * hh) * (ui - C) + LPB;
                                p = 0.5 + 0.5 * (x / (1.0 + x.abs()));
                            }
                            let i = lo + k;
                            let b = p > 0.0 && unif32(hsh(seed, 2, t, i as u64)) < p;
                            lane.ev[ne] = i as u32;
                            lane.evb[ne] = b as u8;
                            ne += 1;
                            if b {
                                lane.bcur[nb] = i as u32;
                                nb += 1;
                            }
                            ce[k] += 1;
                            cb[k] += b as u32;
                        }
                        v[k] = vv;
                    }
                    thr[k] = th;
                    er[k] = er[k] * DE + spk as f32 * ode;
                }
                lane.nev = ne;
                lane.nbcur = nb;
                let xin = self.xin.all();
                for q in 0..ne {
                    let i = lane.ev[q] as usize;
                    let d = if lane.evb[q] != 0 { dpos } else { dneg };
                    let (a, b) = (g.row_ptr[i] as usize, g.row_ptr[i + 1] as usize);
                    for (wx, &p) in w[a - slo..b - slo].iter_mut().zip(&g.pre[a..b]) {
                        let mut nw = *wx + d * at!(xin, p as usize);
                        nw = if nw > WMAX { WMAX } else { nw };
                        nw = if nw < -WMAX { -WMAX } else { nw };
                        *wx = nw;
                    }
                    syn += (b - a) as u64;
                }
            }
            sync(bar);
            // P3 (hilo 0): suma secuencial de la tasa, eventos, ráfagas al paso siguiente
            if tid == 0 {
                unsafe {
                    let acc = self.er.all().iter().fold(0.0f32, |a, &x| a + x);
                    let mut tot = 0u32;
                    for k in 0..nt {
                        let (le, lb) = (self.lev.own(k), self.lb.own(k));
                        tot += le.nev as u32;
                        std::mem::swap(&mut lb.bprev, &mut le.bcur);
                        lb.nbprev = le.nbcur;
                    }
                    let sc = &mut *self.sc.get();
                    sc.pvsum = acc;
                    sc.pvm = acc / n as f32;
                    sc.fr = tot as f32 / n as f32;
                    sc.ne_prev = tot;
                }
            }
            sync(bar);
            // P4: homeostasis y SST
            unsafe {
                let (pvm, ks) = ((*self.sc.get()).pvm, ETA_S * (*self.sc.get()).fr);
                let (er, wpv, bias) = (self.er.part(lo..hi), self.wpv.part(lo..hi), self.bias.part(lo..hi));
                let (sst, u) = (self.sst.part(lo..hi), self.u.part(lo..hi));
                for k in 0..hi - lo {
                    let err = er[k] - RHO;
                    let nw = wpv[k] + (ETA_PV * err) * pvm;
                    wpv[k] = if nw < 0.0 { 0.0 } else { nw };
                    bias[k] -= ETA_IP * err;
                    sst[k] += ks * (u[k] - C);
                }
            }
        }
        // SAFETY: cada hilo suma en su propio carril.
        unsafe { self.lev.own(tid).syn += syn };
    }
}

impl Kernel for KA {
    fn run(&mut self, steps: usize) {
        let me = &*self;
        parallel(me.nt, |tid, bar| me.body(tid, steps, bar));
        self.t += steps as u64;
    }
    fn syn(&self) -> u64 {
        (0..self.nt).map(|k| unsafe { self.lev.get(k).syn }).sum()
    }
    fn state(&self, c: &mut Checksum) {
        for x in [&self.v, &self.u, &self.thr, &self.er, &self.bias, &self.wpv, &self.sst] {
            c.add(x.inner());
        }
        c.add(self.refr.inner());
        c.add(self.cnt_e.inner());
        c.add(self.cnt_b.inner());
        c.add(self.xin.inner());
        c.add(self.w.inner());
        c.add(&[unsafe { (*self.sc.get()).pvsum }]);
    }
}

// ============================================================================ núcleo b
pub struct KB {
    g: NetB,
    seed: u64,
    t: u64,
    syn: u64,
    nt: usize,
    rlo: Vec<usize>,
    plo: Vec<usize>,
    w: Shared<f32>,
    e: Shared<f32>,
    xpre: Shared<f32>,
    spkf: Shared<f32>,
    pt: Shared<f32>,
    cur: Shared<f32>,
}

impl KB {
    pub fn new(n: usize, k: usize, seed: u64, t: usize) -> Self {
        let mut g = build_b(n, k, seed);
        let nt = t.clamp(1, 8);
        let mut rlo: Vec<usize> = (0..=nt)
            .map(|x| {
                let target = (g.s as u64 * x as u64 / nt as u64) as u32;
                if x == nt { n } else { g.row_ptr[..n].partition_point(|&p| p < target) }
            })
            .collect();
        rlo[0] = 0;
        let plo = (0..=nt).map(|x| n * x / nt).collect();
        let w = Shared::new(std::mem::take(&mut g.w));
        KB {
            seed,
            t: 0,
            syn: 0,
            nt,
            rlo,
            plo,
            w,
            e: Shared::new(vec![0.0; g.s]),
            xpre: Shared::new(vec![0.0; n]),
            spkf: Shared::new(vec![0.0; n]),
            pt: Shared::new(vec![0.0; n]),
            cur: Shared::new(vec![0.0; n]),
            g,
        }
    }

    fn body(&self, tid: usize, steps: usize, bar: Option<&Barrier>) {
        use pb::*;
        let g = &self.g;
        let (rl, rh, pl, ph) = (self.rlo[tid], self.rlo[tid + 1], self.plo[tid], self.plo[tid + 1]);
        let (slo, shi) = (g.row_ptr[rl] as usize, g.row_ptr[rh] as usize);
        for st in 0..steps {
            let t = self.t + st as u64;
            unsafe {
                let (sk, xp) = (self.spkf.part(pl..ph), self.xpre.part(pl..ph));
                for k in 0..ph - pl {
                    let sp = if unif32(hsh(self.seed, 11, t, (pl + k) as u64)) < PPRE { 1.0 } else { 0.0 };
                    sk[k] = sp;
                    xp[k] = xp[k] * DP + sp;
                }
                for (k, p) in self.pt.part(rl..rh).iter_mut().enumerate() {
                    *p = unif32(hsh(self.seed, 12, t, (rl + k) as u64)) - 0.5;
                }
            }
            let eta_m = ETA * (unif32(hsh(self.seed, 13, t, 0)) - 0.5);
            sync(bar);
            unsafe {
                let (xp, sk) = (self.xpre.all(), self.spkf.all());
                let (w, e) = (self.w.part(slo..shi), self.e.part(slo..shi));
                let (pt, cur) = (self.pt.part(rl..rh), self.cur.part(rl..rh));
                for i in rl..rh {
                    let pi = pt[i - rl];
                    let (a, b) = (g.row_ptr[i] as usize - slo, g.row_ptr[i + 1] as usize - slo);
                    let cols = &g.col[a + slo..b + slo];
                    for ((ex, wx), &c) in e[a..b].iter_mut().zip(&mut w[a..b]).zip(cols) {
                        let en = *ex * DE + at!(xp, c as usize) * pi;
                        *ex = en;
                        let mut wn = *wx + eta_m * en;
                        wn = if wn > WMAX { WMAX } else { wn };
                        wn = if wn < -WMAX { -WMAX } else { wn };
                        *wx = wn;
                    }
                    let mut acc = 0.0f32;
                    for (wx, &c) in w[a..b].iter().zip(cols) {
                        acc += *wx * at!(sk, c as usize);
                    }
                    cur[i - rl] = acc;
                }
            }
            sync(bar);
        }
    }
}

impl Kernel for KB {
    fn run(&mut self, steps: usize) {
        let me = &*self;
        parallel(me.nt, |tid, bar| me.body(tid, steps, bar));
        self.t += steps as u64;
        self.syn += steps as u64 * self.g.s as u64;
    }
    fn syn(&self) -> u64 {
        self.syn
    }
    fn state(&self, c: &mut Checksum) {
        c.add(self.xpre.inner());
        c.add(self.e.inner());
        c.add(self.w.inner());
        c.add(self.cur.inner());
    }
}

// ============================================================================ núcleo c (un hilo, código seguro)
pub struct KC {
    a: usize,
    seed: u64,
    t: u64,
    syn: u64,
    role: [i32; pc::KS],
    firma: [i32; pc::KS],
    payer: [bool; pc::KS],
    stock: [i32; pc::KS],
    sym: [i32; pc::KS],
    prev: [i32; pc::KS],
    sig: [i32; pc::KS],
    uk: [f64; pc::KS],
    tab: [[[[i32; 4]; 4]; 2]; pc::KS],
    ctx: i32,
    entrada: f64,
    disipada: f64,
    fuente: Vec<i32>,
    edad: Vec<i32>,
    gusto: Vec<i32>,
    mcount: Vec<i32>,
    key: Vec<usize>,
    e: Vec<f64>,
    liq1: Vec<f64>,
    liq2: Vec<f64>,
    cor1: Vec<f64>,
    cor2: Vec<f64>,
    cc: Vec<f64>,
    gasto: Vec<f64>,
    mval: Vec<i8>,
    mt: Vec<i32>,
    minv: Vec<u8>,
    obs: Vec<f32>,
}

impl KC {
    pub fn new(a: usize, seed: u64) -> Self {
        use pc::*;
        let mut s = KC {
            a,
            seed,
            t: 0,
            syn: 0,
            role: [0; KS],
            firma: [0; KS],
            payer: [false; KS],
            stock: [0; KS],
            sym: [0; KS],
            prev: [0; KS],
            sig: [0; KS],
            uk: [0.0; KS],
            tab: [[[[0; 4]; 4]; 2]; KS],
            ctx: 0,
            entrada: 0.0,
            disipada: 0.0,
            fuente: (0..a).map(|i| (hsh(seed, 20, i as u64, 0) % KS as u64) as i32).collect(),
            edad: vec![0; a],
            gusto: vec![-1; a],
            mcount: vec![0; a],
            key: vec![0; a],
            e: vec![0.6; a],
            liq1: vec![0.0; a],
            liq2: vec![0.0; a],
            cor1: vec![0.0; a],
            cor2: vec![0.0; a],
            cc: vec![0.0; a],
            gasto: vec![0.0; a],
            mval: vec![-1; a * NE],
            mt: vec![0; a * NE],
            minv: vec![0; a * NE],
            obs: vec![0.0; a * NOBS],
        };
        for k in 0..KS {
            s.role[k] = (k % 6) as i32;
            s.firma[k] = (k % 4) as i32;
            s.payer[k] = s.role[k] < 3;
            s.uk[k] = UNIT[s.role[k] as usize];
            for x in 0..32 {
                s.tab[k][x / 16][(x / 4) % 4][x % 4] = (hsh(seed, 21, (k * 32 + x) as u64, 0) % 4) as i32;
            }
            if s.role[k] != 3 {
                s.tab[k][1] = s.tab[k][0];
            }
            s.sym[k] = (hsh(seed, 22, k as u64, 0) % 4) as i32;
            s.prev[k] = (hsh(seed, 23, k as u64, 0) % 4) as i32;
            s.stock[k] = if s.payer[k] { 4 } else { 0 };
        }
        let mut en = 0.0;
        for k in 0..KS {
            en += s.stock[k] as f64 * s.uk[k];
        }
        s.entrada = en + a as f64 * 0.6;
        s
    }
}

impl Kernel for KC {
    fn run(&mut self, steps: usize) {
        use pc::*;
        let seed = self.seed;
        for _ in 0..steps {
            let t = self.t;
            let mut cnt = [0i32; KS];
            for &f in &self.fuente {
                cnt[f as usize] += 1;
            }
            for i in 0..self.a {
                let f = self.fuente[i] as usize;
                let o = &mut self.obs[i * NOBS..(i + 1) * NOBS];
                o.fill(0.0);
                o[f] = 1.0;
                o[KS + self.sym[f] as usize] = 1.0;
                o[KS + 4 + self.prev[f] as usize] = 1.0;
                let key = f * 16 + self.prev[f] as usize * 4 + self.sym[f] as usize;
                self.key[i] = key;
                let v = self.mval[i * NE + key];
                if v >= 0 {
                    o[KS + 8 + v as usize] = 1.0;
                }
                for k in 0..KS {
                    o[KS + 12 + k] = self.stock[k] as f32 / 4.0;
                    let ot = (cnt[k] - (k == f) as i32).min(3);
                    o[2 * KS + 12 + k] = ot as f32 / 3.0;
                }
                if self.gusto[i] >= 0 {
                    o[3 * KS + 12 + self.gusto[i] as usize] = 1.0;
                }
                o[3 * KS + 16 + self.ctx as usize] = 1.0;
                o[3 * KS + 18] = self.e[i] as f32;
                o[3 * KS + 19] = self.cc[i] as f32;
                o[3 * KS + 20] = self.liq1[i] as f32;
                o[3 * KS + 21] = self.cor1[i] as f32;
            }
            for k in 0..KS {
                self.sig[k] = if self.role[k] == 1 || self.role[k] == 5 {
                    (hsh(seed, 25, t, k as u64) % 4) as i32
                } else {
                    self.tab[k][self.ctx as usize][self.prev[k] as usize][self.sym[k] as usize]
                };
            }
            for i in 0..self.a {
                let x = i * NE + self.key[i];
                let v = self.mval[x];
                if v >= 0 && v as i32 != self.sig[self.fuente[i] as usize] {
                    self.minv[x] = 1;
                }
            }
            for i in 0..self.a {
                let hh = hsh(seed, 24, t, i as u64);
                let act = (hh % (KS as u64 + 4)) as usize;
                let resp = ((hh >> 16) & 3) as i32;
                let spikes = ((hh >> 24) & 1023) as i64;
                self.gusto[i] = -1;
                let mut g = 0.001;
                let f = self.fuente[i] as usize;
                if (1..=KS).contains(&act) {
                    if act - 1 != f {
                        self.fuente[i] = (act - 1) as i32;
                        g += 0.0008;
                    }
                } else if act == KS + 1 {
                    g += 0.0008;
                    if self.payer[f] && self.stock[f] > 0 {
                        self.stock[f] -= 1;
                        if resp == self.sig[f] {
                            self.liq1[i] += self.uk[f];
                        } else {
                            self.disipada += self.uk[f];
                        }
                        if self.role[f] == 2 {
                            self.cor1[i] += 0.3;
                        }
                        self.gusto[i] = self.firma[f];
                    }
                } else if act == KS + 2 {
                    g += 0.001;
                    let x = i * NE + f * 16 + self.prev[f] as usize * 4 + self.sym[f] as usize;
                    if self.mval[x] >= 0 || self.mcount[i] < 48 {
                        if self.mval[x] < 0 {
                            self.mcount[i] += 1;
                        }
                        self.mval[x] = self.sig[f] as i8;
                        self.mt[x] = t as i32;
                        self.minv[x] = 0;
                    }
                } else if act == KS + 3 {
                    g += 0.006;
                    let b = i * NE;
                    let mut rm = 0;
                    for x in b..b + NE {
                        if self.mval[x] >= 0 && (self.minv[x] != 0 || (self.mt[x] as i64) < t as i64 - 300) {
                            self.mval[x] = -1;
                            self.minv[x] = 0;
                            rm += 1;
                        }
                    }
                    self.mcount[i] -= rm;
                }
                g += 2.0e-5 * spikes as f64 + 4.0e-8 * (spikes * 137) as f64;
                g += 2.0e-5 * self.mcount[i] as f64;
                self.gasto[i] = g;
            }
            for k in 0..KS {
                self.prev[k] = self.sym[k];
                self.sym[k] = self.sig[k];
            }
            for i in 0..self.a {
                let (f1, f2) = (self.liq1[i] / 4.0, self.liq2[i] / 8.0);
                self.liq1[i] -= f1;
                self.liq2[i] += f1 - f2;
                let (c1, c2) = (self.cor1[i] / 12.0, self.cor2[i] / 15.0);
                self.cor1[i] -= c1;
                self.cor2[i] += c1 - c2;
                let mut e = self.e[i] + f2;
                let mut c = self.cc[i] + c2;
                let f = self.fuente[i] as usize;
                let b = i * NE;
                let key = f * 16 + self.prev[f] as usize * 4 + self.sym[f] as usize;
                if self.mval[b + key] >= 0 {
                    self.mt[b + key] = t as i32;
                }
                if self.mcount[i] > 0 && unif64(hsh(seed, 26, t, i as u64)) < 0.05 * c {
                    let hs = hsh(seed, 27, t, i as u64);
                    let slot = b + (hs % NE as u64) as usize;
                    if self.mval[slot] >= 0 {
                        self.mval[slot] = ((hs >> 32) & 3) as i8;
                    }
                }
                let mut rep = 0.01 * c;
                rep = if c < rep { c } else { rep };
                let costo = self.gasto[i] + rep * 0.02;
                let pagado = if e < costo { e } else { costo };
                e -= pagado;
                if pagado >= costo - 1e-15 {
                    c -= rep;
                }
                let mut exc = 0.0;
                if e > 1.0 {
                    exc = e - 1.0;
                    e = 1.0;
                }
                self.edad[i] += 1;
                let dead = e <= 0.0;
                let cont = if dead { (e + self.liq1[i]) + self.liq2[i] } else { 0.0 };
                self.disipada += pagado;
                self.disipada += exc;
                self.disipada += cont;
                if dead {
                    e = 0.6;
                    self.liq1[i] = 0.0;
                    self.liq2[i] = 0.0;
                    self.cor1[i] = 0.0;
                    self.cor2[i] = 0.0;
                    c = 0.0;
                    self.edad[i] = 0;
                    self.gusto[i] = -1;
                    self.mval[b..b + NE].fill(-1);
                    self.minv[b..b + NE].fill(0);
                    self.mcount[i] = 0;
                    self.fuente[i] = (hsh(seed, 29, t, i as u64) % KS as u64) as i32;
                    self.entrada += 0.6;
                }
                self.e[i] = e;
                self.cc[i] = c;
            }
            for k in 0..KS {
                if self.payer[k] && self.stock[k] < 4 && unif64(hsh(seed, 28, t, k as u64)) < 0.08 {
                    self.stock[k] += 1;
                    self.entrada += self.uk[k];
                }
            }
            if t % 50 == 49 {
                self.ctx = 1 - self.ctx;
            }
            self.syn += self.a as u64;
            self.t += 1;
        }
    }
    fn syn(&self) -> u64 {
        self.syn
    }
    fn state(&self, c: &mut Checksum) {
        c.add(&self.fuente);
        for x in [&self.e, &self.liq1, &self.liq2, &self.cor1, &self.cor2, &self.cc] {
            c.add(x);
        }
        c.add(&self.edad);
        c.add(&self.gusto);
        c.add(&self.mval);
        c.add(&self.mt);
        c.add(&self.minv);
        c.add(&self.mcount);
        c.add(&self.obs);
        c.add(&self.stock);
        c.add(&self.sym);
        c.add(&self.prev);
        c.add(&[self.disipada, self.entrada]);
        c.add(&[self.ctx]);
    }
}

pub fn make(kern: char, n: usize, k: usize, seed: u64, t: usize) -> Box<dyn Kernel> {
    match kern {
        'a' => Box::new(KA::new(n, k, seed, t)),
        'b' => Box::new(KB::new(n, k, seed, t)),
        _ => Box::new(KC::new(n, seed)),
    }
}
