//! Rust idiomático: structs en Vec, Vec de Vec por fila y por lista de salida, iteradores,
//! push en vectores de eventos que se limpian en cada paso, índices con control de límites,
//! un solo hilo y sin una sola línea unsafe.
use crate::common::*;

// ============================================================================ núcleo a
#[derive(Clone)]
struct Neuron {
    v: f32,
    u: f32,
    thr: f32,
    erate: f32,
    bias: f32,
    wpv: f32,
    sst: f32,
    i: f32,
    refr: i32,
    cnt_e: u32,
    cnt_b: u32,
}
struct Synapse {
    pre: usize,
    w: f32,
}
struct OutLink {
    post: usize,
    idx: usize,
}
struct Input {
    out: Vec<OutLink>,
    pin: f32,
    xin: f32,
}
struct ALink {
    post: usize,
    y: f32,
}

pub struct IA {
    n: usize,
    seed: u64,
    t: u64,
    syn: u64,
    nrn: Vec<Neuron>,
    rows: Vec<Vec<Synapse>>,
    inputs: Vec<Input>,
    apical: Vec<Vec<ALink>>,
    ein: Vec<usize>,
    ev: Vec<(usize, bool)>,
    burst: Vec<usize>,
    bprev: Vec<usize>,
    pvsum: f32,
}

impl IA {
    pub fn new(n: usize, k: usize, seed: u64) -> Self {
        let g = build_a(n, k, seed);
        let nrn = vec![
            Neuron { v: 0.0, u: pa::C, thr: 0.0, erate: 0.0, bias: pa::BIAS0, wpv: 1.0, sst: 0.0, i: 0.0, refr: 0, cnt_e: 0, cnt_b: 0 };
            n
        ];
        let rows = (0..n)
            .map(|i| {
                (g.row_ptr[i] as usize..g.row_ptr[i + 1] as usize)
                    .map(|s| Synapse { pre: g.pre[s] as usize, w: g.w[s] })
                    .collect()
            })
            .collect();
        let inputs = (0..g.nin)
            .map(|j| Input {
                out: (g.out_ptr[j] as usize..g.out_ptr[j + 1] as usize)
                    .map(|p| {
                        let post = g.out_post[p] as usize;
                        OutLink { post, idx: (g.out_sid[p] - g.row_ptr[post]) as usize }
                    })
                    .collect(),
                pin: g.pin[j],
                xin: 0.0,
            })
            .collect();
        let apical = (0..n)
            .map(|b| (0..g.ka).map(|x| ALink { post: g.aout_post[b * g.ka + x] as usize, y: g.ya[b * g.ka + x] }).collect())
            .collect();
        IA { n, seed, t: 0, syn: 0, nrn, rows, inputs, apical, ein: vec![], ev: vec![], burst: vec![], bprev: vec![], pvsum: 0.0 }
    }
}

impl Kernel for IA {
    fn run(&mut self, steps: usize) {
        use pa::*;
        for _ in 0..steps {
            let t = self.t;
            let fr_prev = self.ev.len() as f32 / self.n as f32;
            self.ein.clear();
            for (j, inp) in self.inputs.iter_mut().enumerate() {
                let sp = unif32(hsh(self.seed, 1, t, j as u64)) < inp.pin;
                inp.xin = inp.xin * DP + if sp { 1.0 } else { 0.0 };
                if sp {
                    self.ein.push(j);
                }
            }
            for n in self.nrn.iter_mut() {
                n.u = (n.u * DA + (1.0 - DA) * C) - n.sst * fr_prev;
                n.i = n.bias;
            }
            for &j in &self.ein {
                for l in &self.inputs[j].out {
                    self.nrn[l.post].i += self.rows[l.post][l.idx].w;
                }
                self.syn += self.inputs[j].out.len() as u64;
            }
            for &b in &self.bprev {
                for l in &self.apical[b] {
                    self.nrn[l.post].u += l.y;
                }
                self.syn += self.apical[b].len() as u64;
            }
            let pv = self.pvsum * (PV_GAIN / self.n as f32);
            self.ev.clear();
            self.burst.clear();
            for (i, n) in self.nrn.iter_mut().enumerate() {
                n.thr *= DTH;
                let mut spk = false;
                if n.refr > 0 {
                    n.refr -= 1;
                } else {
                    n.v = (n.v * DM + n.i) - n.wpv * pv;
                    if n.v >= 1.0 + n.thr {
                        n.v = 0.0;
                        n.refr = REFR;
                        n.thr += THR_INC;
                        spk = true;
                        let hh = (1.0 - n.erate / EMAX).max(0.0);
                        let p = if n.u > 0.0 {
                            let x = (ALPHA * hh) * (n.u - C) + LPB;
                            0.5 + 0.5 * (x / (1.0 + x.abs()))
                        } else {
                            0.0
                        };
                        let b = p > 0.0 && unif32(hsh(self.seed, 2, t, i as u64)) < p;
                        self.ev.push((i, b));
                        if b {
                            self.burst.push(i);
                        }
                        n.cnt_e += 1;
                        n.cnt_b += b as u32;
                    }
                }
                n.erate = n.erate * DE + if spk { 1.0 - DE } else { 0.0 };
            }
            for &(i, b) in &self.ev {
                let d = if b { ETA * ((1.0 - PB) - LAM) } else { ETA * ((0.0 - PB) - LAM) };
                for s in self.rows[i].iter_mut() {
                    s.w = (s.w + d * self.inputs[s.pre].xin).clamp(-WMAX, WMAX);
                }
                self.syn += self.rows[i].len() as u64;
            }
            self.pvsum = self.nrn.iter().fold(0.0f32, |a, n| a + n.erate);
            let pvm = self.pvsum / self.n as f32;
            let fr = self.ev.len() as f32 / self.n as f32;
            for n in self.nrn.iter_mut() {
                let err = n.erate - RHO;
                n.wpv = (n.wpv + (ETA_PV * err) * pvm).max(0.0);
                n.bias -= ETA_IP * err;
                n.sst += (ETA_S * fr) * (n.u - C);
            }
            std::mem::swap(&mut self.bprev, &mut self.burst);
            self.t += 1;
        }
    }
    fn syn(&self) -> u64 {
        self.syn
    }
    fn state(&self, c: &mut Checksum) {
        let f = |get: fn(&Neuron) -> f32| self.nrn.iter().map(get).collect::<Vec<f32>>();
        c.add(&f(|n| n.v));
        c.add(&f(|n| n.u));
        c.add(&f(|n| n.thr));
        c.add(&f(|n| n.erate));
        c.add(&f(|n| n.bias));
        c.add(&f(|n| n.wpv));
        c.add(&f(|n| n.sst));
        c.add(&self.nrn.iter().map(|n| n.refr).collect::<Vec<_>>());
        c.add(&self.nrn.iter().map(|n| n.cnt_e).collect::<Vec<_>>());
        c.add(&self.nrn.iter().map(|n| n.cnt_b).collect::<Vec<_>>());
        c.add(&self.inputs.iter().map(|x| x.xin).collect::<Vec<_>>());
        c.add(&self.rows.iter().flatten().map(|s| s.w).collect::<Vec<_>>());
        c.add(&[self.pvsum]);
    }
}

// ============================================================================ núcleo b
struct BSyn {
    col: usize,
    w: f32,
    e: f32,
}
#[derive(Clone, Default)]
struct Pre {
    xpre: f32,
    spk: f32,
    i: f32,
}
pub struct IB {
    seed: u64,
    t: u64,
    syn: u64,
    s: u64,
    rows: Vec<Vec<BSyn>>,
    pre: Vec<Pre>,
}
impl IB {
    pub fn new(n: usize, k: usize, seed: u64) -> Self {
        let g = build_b(n, k, seed);
        let rows = (0..n)
            .map(|i| {
                (g.row_ptr[i] as usize..g.row_ptr[i + 1] as usize)
                    .map(|s| BSyn { col: g.col[s] as usize, w: g.w[s], e: 0.0 })
                    .collect()
            })
            .collect();
        IB { seed, t: 0, syn: 0, s: g.s as u64, rows, pre: vec![Pre::default(); n] }
    }
}
impl Kernel for IB {
    fn run(&mut self, steps: usize) {
        use pb::*;
        for _ in 0..steps {
            let t = self.t;
            for (j, p) in self.pre.iter_mut().enumerate() {
                p.spk = if unif32(hsh(self.seed, 11, t, j as u64)) < PPRE { 1.0 } else { 0.0 };
                p.xpre = p.xpre * DP + p.spk;
            }
            let eta_m = ETA * (unif32(hsh(self.seed, 13, t, 0)) - 0.5);
            for (i, row) in self.rows.iter_mut().enumerate() {
                let pt = unif32(hsh(self.seed, 12, t, i as u64)) - 0.5;
                let mut acc = 0.0f32;
                for s in row.iter_mut() {
                    s.e = s.e * DE + self.pre[s.col].xpre * pt;
                    s.w = (s.w + eta_m * s.e).clamp(-WMAX, WMAX);
                    acc += s.w * self.pre[s.col].spk;
                }
                self.pre[i].i = acc;
            }
            self.syn += self.s;
            self.t += 1;
        }
    }
    fn syn(&self) -> u64 {
        self.syn
    }
    fn state(&self, c: &mut Checksum) {
        c.add(&self.pre.iter().map(|p| p.xpre).collect::<Vec<_>>());
        c.add(&self.rows.iter().flatten().map(|s| s.e).collect::<Vec<_>>());
        c.add(&self.rows.iter().flatten().map(|s| s.w).collect::<Vec<_>>());
        c.add(&self.pre.iter().map(|p| p.i).collect::<Vec<_>>());
    }
}

// ============================================================================ núcleo c
#[derive(Clone, Copy)]
struct Entry {
    val: i8,
    inv: bool,
    t: i32,
}
#[derive(Clone)]
struct Agent {
    fuente: usize,
    edad: i32,
    gusto: i32,
    mcount: i32,
    e: f64,
    liq1: f64,
    liq2: f64,
    cor1: f64,
    cor2: f64,
    c: f64,
    gasto: f64,
    mem: Vec<Entry>,
    obs: Vec<f32>,
}
#[derive(Clone, Copy, Default)]
struct Source {
    role: i32,
    firma: i32,
    payer: bool,
    stock: i32,
    sym: usize,
    prev: usize,
    sig: usize,
    unit: f64,
    tab: [[[usize; 4]; 4]; 2],
}
impl Source {
    fn key(&self, f: usize) -> usize {
        f * 16 + self.prev * 4 + self.sym
    }
}
pub struct IC {
    seed: u64,
    t: u64,
    syn: u64,
    src: [Source; pc::KS],
    ag: Vec<Agent>,
    ctx: usize,
    entrada: f64,
    disipada: f64,
}
impl IC {
    pub fn new(a: usize, seed: u64) -> Self {
        use pc::*;
        let mut src = [Source::default(); KS];
        let mut en = 0.0;
        for (k, r) in src.iter_mut().enumerate() {
            r.role = (k % 6) as i32;
            r.firma = (k % 4) as i32;
            r.payer = r.role < 3;
            r.unit = UNIT[r.role as usize];
            for x in 0..32 {
                r.tab[x / 16][(x / 4) % 4][x % 4] = (hsh(seed, 21, (k * 32 + x) as u64, 0) % 4) as usize;
            }
            if r.role != 3 {
                r.tab[1] = r.tab[0];
            }
            r.sym = (hsh(seed, 22, k as u64, 0) % 4) as usize;
            r.prev = (hsh(seed, 23, k as u64, 0) % 4) as usize;
            r.stock = if r.payer { 4 } else { 0 };
            en += r.stock as f64 * r.unit;
        }
        let ag = (0..a)
            .map(|i| Agent {
                fuente: (hsh(seed, 20, i as u64, 0) % KS as u64) as usize,
                edad: 0,
                gusto: -1,
                mcount: 0,
                e: 0.6,
                liq1: 0.0,
                liq2: 0.0,
                cor1: 0.0,
                cor2: 0.0,
                c: 0.0,
                gasto: 0.0,
                mem: vec![Entry { val: -1, inv: false, t: 0 }; NE],
                obs: vec![0.0; NOBS],
            })
            .collect();
        IC { seed, t: 0, syn: 0, src, ag, ctx: 0, entrada: en + a as f64 * 0.6, disipada: 0.0 }
    }
}
impl Kernel for IC {
    fn run(&mut self, steps: usize) {
        use pc::*;
        let seed = self.seed;
        for _ in 0..steps {
            let t = self.t;
            let mut cnt = [0i32; KS];
            for a in &self.ag {
                cnt[a.fuente] += 1;
            }
            for a in self.ag.iter_mut() {
                let f = a.fuente;
                let r = &self.src[f];
                a.obs.fill(0.0);
                a.obs[f] = 1.0;
                a.obs[KS + r.sym] = 1.0;
                a.obs[KS + 4 + r.prev] = 1.0;
                let v = a.mem[r.key(f)].val;
                if v >= 0 {
                    a.obs[KS + 8 + v as usize] = 1.0;
                }
                for k in 0..KS {
                    a.obs[KS + 12 + k] = self.src[k].stock as f32 / 4.0;
                    a.obs[2 * KS + 12 + k] = (cnt[k] - (k == f) as i32).min(3) as f32 / 3.0;
                }
                if a.gusto >= 0 {
                    a.obs[3 * KS + 12 + a.gusto as usize] = 1.0;
                }
                a.obs[3 * KS + 16 + self.ctx] = 1.0;
                a.obs[3 * KS + 18] = a.e as f32;
                a.obs[3 * KS + 19] = a.c as f32;
                a.obs[3 * KS + 20] = a.liq1 as f32;
                a.obs[3 * KS + 21] = a.cor1 as f32;
            }
            for (k, r) in self.src.iter_mut().enumerate() {
                r.sig = if r.role == 1 || r.role == 5 { (hsh(seed, 25, t, k as u64) % 4) as usize } else { r.tab[self.ctx][r.prev][r.sym] };
            }
            for a in self.ag.iter_mut() {
                let r = &self.src[a.fuente];
                let e = &mut a.mem[r.key(a.fuente)];
                if e.val >= 0 && e.val as usize != r.sig {
                    e.inv = true;
                }
            }
            for (i, a) in self.ag.iter_mut().enumerate() {
                let hh = hsh(seed, 24, t, i as u64);
                let act = (hh % (KS as u64 + 4)) as usize;
                let resp = ((hh >> 16) & 3) as usize;
                let spikes = ((hh >> 24) & 1023) as i64;
                a.gusto = -1;
                let mut g = 0.001;
                let r = &mut self.src[a.fuente];
                match act {
                    1..=KS => {
                        if act - 1 != a.fuente {
                            a.fuente = act - 1;
                            g += 0.0008;
                        }
                    }
                    x if x == KS + 1 => {
                        g += 0.0008;
                        if r.payer && r.stock > 0 {
                            r.stock -= 1;
                            if resp == r.sig {
                                a.liq1 += r.unit;
                            } else {
                                self.disipada += r.unit;
                            }
                            if r.role == 2 {
                                a.cor1 += 0.3;
                            }
                            a.gusto = r.firma;
                        }
                    }
                    x if x == KS + 2 => {
                        g += 0.001;
                        let e = &mut a.mem[r.key(a.fuente)];
                        if e.val >= 0 || a.mcount < 48 {
                            if e.val < 0 {
                                a.mcount += 1;
                            }
                            *e = Entry { val: r.sig as i8, inv: false, t: t as i32 };
                        }
                    }
                    x if x == KS + 3 => {
                        g += 0.006;
                        for e in a.mem.iter_mut() {
                            if e.val >= 0 && (e.inv || (e.t as i64) < t as i64 - 300) {
                                e.val = -1;
                                e.inv = false;
                                a.mcount -= 1;
                            }
                        }
                    }
                    _ => {}
                }
                g += 2.0e-5 * spikes as f64 + 4.0e-8 * (spikes * 137) as f64;
                g += 2.0e-5 * a.mcount as f64;
                a.gasto = g;
            }
            for r in self.src.iter_mut() {
                r.prev = r.sym;
                r.sym = r.sig;
            }
            for (i, a) in self.ag.iter_mut().enumerate() {
                let (f1, f2) = (a.liq1 / 4.0, a.liq2 / 8.0);
                a.liq1 -= f1;
                a.liq2 += f1 - f2;
                let (c1, c2) = (a.cor1 / 12.0, a.cor2 / 15.0);
                a.cor1 -= c1;
                a.cor2 += c1 - c2;
                a.e += f2;
                a.c += c2;
                let key = self.src[a.fuente].key(a.fuente);
                if a.mem[key].val >= 0 {
                    a.mem[key].t = t as i32;
                }
                if a.mcount > 0 && unif64(hsh(seed, 26, t, i as u64)) < 0.05 * a.c {
                    let hs = hsh(seed, 27, t, i as u64);
                    let e = &mut a.mem[(hs % NE as u64) as usize];
                    if e.val >= 0 {
                        e.val = ((hs >> 32) & 3) as i8;
                    }
                }
                let rep = (0.01 * a.c).min(a.c);
                let costo = a.gasto + rep * 0.02;
                let pagado = costo.min(a.e);
                a.e -= pagado;
                self.disipada += pagado;
                if pagado >= costo - 1e-15 {
                    a.c -= rep;
                }
                if a.e > 1.0 {
                    self.disipada += a.e - 1.0;
                    a.e = 1.0;
                }
                a.edad += 1;
                if a.e <= 0.0 {
                    self.disipada += (a.e + a.liq1) + a.liq2;
                    a.e = 0.6;
                    (a.liq1, a.liq2, a.cor1, a.cor2, a.c) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    a.edad = 0;
                    a.gusto = -1;
                    a.mcount = 0;
                    for e in a.mem.iter_mut() {
                        e.val = -1;
                        e.inv = false;
                    }
                    a.fuente = (hsh(seed, 29, t, i as u64) % KS as u64) as usize;
                    self.entrada += 0.6;
                }
            }
            for (k, r) in self.src.iter_mut().enumerate() {
                if r.payer && r.stock < 4 && unif64(hsh(seed, 28, t, k as u64)) < 0.08 {
                    r.stock += 1;
                    self.entrada += r.unit;
                }
            }
            if t % 50 == 49 {
                self.ctx = 1 - self.ctx;
            }
            self.syn += self.ag.len() as u64;
            self.t += 1;
        }
    }
    fn syn(&self) -> u64 {
        self.syn
    }
    fn state(&self, c: &mut Checksum) {
        let i32s = |get: fn(&Agent) -> i32| self.ag.iter().map(get).collect::<Vec<i32>>();
        let f64s = |get: fn(&Agent) -> f64| self.ag.iter().map(get).collect::<Vec<f64>>();
        c.add(&i32s(|a| a.fuente as i32));
        c.add(&f64s(|a| a.e));
        c.add(&f64s(|a| a.liq1));
        c.add(&f64s(|a| a.liq2));
        c.add(&f64s(|a| a.cor1));
        c.add(&f64s(|a| a.cor2));
        c.add(&f64s(|a| a.c));
        c.add(&i32s(|a| a.edad));
        c.add(&i32s(|a| a.gusto));
        c.add(&self.ag.iter().flat_map(|a| a.mem.iter().map(|e| e.val)).collect::<Vec<_>>());
        c.add(&self.ag.iter().flat_map(|a| a.mem.iter().map(|e| e.t)).collect::<Vec<_>>());
        c.add(&self.ag.iter().flat_map(|a| a.mem.iter().map(|e| e.inv as u8)).collect::<Vec<_>>());
        c.add(&i32s(|a| a.mcount));
        c.add(&self.ag.iter().flat_map(|a| a.obs.iter().copied()).collect::<Vec<_>>());
        c.add(&self.src.iter().map(|r| r.stock).collect::<Vec<_>>());
        c.add(&self.src.iter().map(|r| r.sym as i32).collect::<Vec<_>>());
        c.add(&self.src.iter().map(|r| r.prev as i32).collect::<Vec<_>>());
        c.add(&[self.disipada, self.entrada]);
        c.add(&[self.ctx as i32]);
    }
}

pub fn make(kern: char, n: usize, k: usize, seed: u64, _t: usize) -> Box<dyn Kernel> {
    match kern {
        'a' => Box::new(IA::new(n, k, seed)),
        'b' => Box::new(IB::new(n, k, seed)),
        _ => Box::new(IC::new(n, seed)),
    }
}
