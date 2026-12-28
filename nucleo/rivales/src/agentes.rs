//! Los cuatro aprendices. Todos ven lo mismo y se manejan igual: `ver` prepara la observación, `actuar` elige, `aprender` recibe lo que
//! pasó. Un corte por tiempo no es un final, y el mundo no muestra dónde quedó: el último paso no enseña nada y el valor sale del estado en que
//! se actuó por última vez. Es la misma cuenta que si el corte hubiera caído un paso antes.

use std::collections::VecDeque;

use nucleo_tasas::azar::Azar;

use crate::red::{barajar, mayor, recortar, softmax, sortear, Act, Adam, Cinta, Nace, Red};

#[derive(Clone, Copy, PartialEq)]
pub enum Modo {
    /// Aprende y elige como vive.
    Vive,
    /// Congelada, elige siempre lo que cree mejor.
    Mejor,
    /// Congelada, elige con el azar que tiene.
    Azar,
}

pub struct Paso<'a> {
    pub r: f32,
    pub fin: bool,
    pub corte: bool,
    /// La observación que sigue, ya vista.
    pub x: &'a [f32],
}

pub trait Agente {
    /// `copia` es una vida paralela: solo PPO las usa, para validarse contra lo publicado.
    fn ver(&mut self, _copia: usize, _x: &mut [f32], _aprende: bool) {}
    fn actuar(&mut self, copia: usize, x: &[f32], modo: Modo) -> usize;
    fn aprender(&mut self, copia: usize, p: Paso);
    fn clonar(&self) -> Box<dyn Agente>;
    /// Productos hechos por las sinapsis, de ida, de vuelta y al cambiar pesos.
    fn cuentas(&self) -> f64;
    /// Números que guarda: pesos, trazas y memoria.
    fn numeros(&self) -> usize;
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(tag = "algo", rename_all = "lowercase", deny_unknown_fields)]
pub enum Conf {
    Dqn(ConfDqn),
    Ppo(ConfPpo),
    Acl(ConfAcl),
    Stream(ConfStream),
    Azar,
}

pub fn crear(c: &Conf, n: usize, actos: usize, copias: usize, semilla: u64) -> Box<dyn Agente> {
    let rng = Azar::nuevo(&[semilla, 404]);
    match c {
        Conf::Dqn(c) => Box::new(Dqn::nuevo(c.clone(), n, actos, rng)),
        Conf::Ppo(c) => Box::new(Ppo::nuevo(c.clone(), n, actos, copias, rng)),
        Conf::Acl(c) => Box::new(Acl::nuevo(c.clone(), n, actos, rng)),
        Conf::Stream(c) => Box::new(Stream::nuevo(c.clone(), n, actos, rng)),
        Conf::Azar => Box::new(Suerte { actos, rng }),
    }
}

fn forma(n: usize, ocultas: &[usize], sale: usize) -> Vec<usize> {
    [&[n], ocultas, &[sale]].concat()
}

#[derive(Clone)]
struct Suerte {
    actos: usize,
    rng: Azar,
}

impl Agente for Suerte {
    fn actuar(&mut self, _: usize, _: &[f32], _: Modo) -> usize {
        self.rng.entero(self.actos)
    }
    fn aprender(&mut self, _: usize, _: Paso) {}
    fn clonar(&self) -> Box<dyn Agente> {
        Box::new(self.clone())
    }
    fn cuentas(&self) -> f64 {
        0.0
    }
    fn numeros(&self) -> usize {
        0
    }
}

// ---------------------------------------------------------------------- DQN
/// Mnih et al. 2015, con lo que usa Stable-Baselines3 (Huber, Adam, gradiente recortado a 10) y dos mejoras opcionales: doble y n pasos.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfDqn {
    pub lr: f32,
    pub ocultas: Vec<usize>,
    pub gamma: f32,
    pub memoria: usize,
    pub lote: usize,
    /// Pasos entre copias a la red objetivo.
    pub objetivo: u64,
    pub inicio: u64,
    pub eps_fin: f64,
    /// Pasos en que epsilon baja de 1 a eps_fin.
    pub eps_pasos: f64,
    pub cada: u64,
    pub ajustes: usize,
    #[serde(default)]
    pub doble: bool,
    #[serde(default = "uno")]
    pub n_pasos: usize,
}

fn uno() -> usize {
    1
}

#[derive(Clone)]
struct Dqn {
    c: ConfDqn,
    n: usize,
    actos: usize,
    rng: Azar,
    q: Red,
    qt: Red,
    adam: Adam,
    s: Vec<f32>,
    s2: Vec<f32>,
    a: Vec<u8>,
    r: Vec<f32>,
    /// Cuánto pesa el valor que sigue: gamma^n, o 0 si terminó.
    sigue: Vec<f32>,
    llenos: usize,
    i: usize,
    t: u64,
    cola: VecDeque<(Vec<f32>, u8, f32)>,
    x: Vec<f32>,
    acto: usize,
    cinta: Cinta,
    g: Vec<f32>,
    cuentas: f64,
}

impl Dqn {
    fn nuevo(c: ConfDqn, n: usize, actos: usize, mut rng: Azar) -> Self {
        let q = Red::nueva(forma(n, &c.ocultas, actos), Act::Relu, false, Nace::Torch, &mut rng);
        let k = c.memoria;
        Self {
            qt: q.clone(),
            adam: Adam::nuevo(q.p.len(), 1e-8),
            g: vec![0.0; q.p.len()],
            q,
            n,
            actos,
            rng,
            s: vec![0.0; k * n],
            s2: vec![0.0; k * n],
            a: vec![0; k],
            r: vec![0.0; k],
            sigue: vec![0.0; k],
            llenos: 0,
            i: 0,
            t: 0,
            cola: VecDeque::new(),
            x: vec![0.0; n],
            acto: 0,
            cinta: Cinta::default(),
            cuentas: 0.0,
            c,
        }
    }

    fn eps(&self) -> f64 {
        if self.t < self.c.inicio {
            return 1.0;
        }
        self.c.eps_fin.max(1.0 - (1.0 - self.c.eps_fin) * self.t as f64 / self.c.eps_pasos)
    }

    /// La transición más vieja de la cola pasa a la memoria, con lo que cobró hasta acá.
    fn guardar(&mut self, x2: &[f32], fin: bool) {
        let (mut r, mut k) = (0.0, 1.0);
        for q in &self.cola {
            r += k * q.2;
            k *= self.c.gamma;
        }
        let (s, a, _) = self.cola.pop_front().unwrap();
        let (i, n) = (self.i, self.n);
        self.s[i * n..(i + 1) * n].copy_from_slice(&s);
        self.s2[i * n..(i + 1) * n].copy_from_slice(x2);
        (self.a[i], self.r[i], self.sigue[i]) = (a, r, if fin { 0.0 } else { k });
        self.i = (i + 1) % self.c.memoria;
        self.llenos = (self.llenos + 1).min(self.c.memoria);
    }

    fn entrenar(&mut self) {
        let n = self.n;
        self.g.fill(0.0);
        let mut d = vec![0.0; self.actos];
        for _ in 0..self.c.lote {
            let i = self.rng.entero(self.llenos);
            let mut y = self.r[i];
            if self.sigue[i] != 0.0 {
                let s2 = &self.s2[i * n..(i + 1) * n];
                let v = if self.c.doble {
                    let a = mayor(self.q.adelante(s2, &mut self.cinta));
                    self.cuentas += self.q.p.len() as f64;
                    self.qt.adelante(s2, &mut self.cinta)[a]
                } else {
                    let q = self.qt.adelante(s2, &mut self.cinta);
                    q[mayor(q)]
                };
                y += self.sigue[i] * v;
            }
            let a = self.a[i] as usize;
            let e = self.q.adelante(&self.s[i * n..(i + 1) * n], &mut self.cinta)[a] - y;
            d.fill(0.0);
            d[a] = e.clamp(-1.0, 1.0) / self.c.lote as f32;
            self.q.atras(&mut self.cinta, &d, &mut self.g);
        }
        recortar(&mut [&mut self.g], 10.0);
        self.adam.paso(&mut self.q.p, &self.g, self.c.lr);
        self.cuentas += self.q.p.len() as f64 * (4.0 * self.c.lote as f64 + 1.0);
    }
}

impl Agente for Dqn {
    fn actuar(&mut self, _: usize, x: &[f32], modo: Modo) -> usize {
        let eps = if modo == Modo::Mejor { 0.0 } else { self.eps() };
        let a = if eps > 0.0 && self.rng.uniforme01() < eps {
            self.rng.entero(self.actos)
        } else {
            self.cuentas += self.q.p.len() as f64;
            mayor(self.q.adelante(x, &mut self.cinta))
        };
        if modo == Modo::Vive {
            self.x.copy_from_slice(x);
            self.acto = a;
        }
        a
    }

    fn aprender(&mut self, _: usize, p: Paso) {
        if p.corte {
            let ultimo = self.x.clone();
            while !self.cola.is_empty() {
                self.guardar(&ultimo, false);
            }
        } else {
            self.cola.push_back((self.x.clone(), self.acto as u8, p.r));
            while !self.cola.is_empty() && (p.fin || self.cola.len() == self.c.n_pasos) {
                self.guardar(p.x, p.fin);
            }
        }
        self.t += 1;
        if self.t % self.c.objetivo == 0 {
            self.qt.p.copy_from_slice(&self.q.p);
        }
        if self.t >= self.c.inicio && self.t % self.c.cada == 0 && self.llenos > 0 {
            for _ in 0..self.c.ajustes {
                self.entrenar();
            }
        }
    }

    fn clonar(&self) -> Box<dyn Agente> {
        // para el examen no hace falta la memoria
        let q = Self { s: vec![], s2: vec![], a: vec![], r: vec![], sigue: vec![], ..self.clone_sin_memoria() };
        Box::new(q)
    }
    fn cuentas(&self) -> f64 {
        self.cuentas
    }
    fn numeros(&self) -> usize {
        4 * self.q.p.len() + self.c.memoria * (2 * self.n + 3)
    }
}

impl Dqn {
    fn clone_sin_memoria(&self) -> Self {
        Self {
            c: self.c.clone(),
            rng: self.rng.clone(),
            q: self.q.clone(),
            qt: self.qt.clone(),
            adam: self.adam.clone(),
            s: vec![],
            s2: vec![],
            a: vec![],
            r: vec![],
            sigue: vec![],
            cola: VecDeque::new(),
            x: self.x.clone(),
            cinta: Cinta::default(),
            g: vec![],
            ..*self
        }
    }
}

// ---------------------------------------------------------------------- medias que corren
/// Media y varianza de cada entrada, en línea (Welford).
#[derive(Clone)]
struct Medias {
    n: f64,
    m: Vec<f64>,
    s: Vec<f64>,
}

impl Medias {
    fn nuevas(k: usize) -> Self {
        Self { n: 0.0, m: vec![0.0; k], s: vec![0.0; k] }
    }
    fn sumar(&mut self, x: impl Iterator<Item = f64>) {
        self.n += 1.0;
        for ((x, m), s) in x.zip(&mut self.m).zip(&mut self.s) {
            let d = x - *m;
            *m += d / self.n;
            *s += d * (x - *m);
        }
    }
    fn var(&self, i: usize) -> f64 {
        if self.n < 2.0 { 1.0 } else { self.s[i] / (self.n - 1.0) }
    }
    fn normalizar(&self, x: &mut [f32], tope: f64) {
        for (i, x) in x.iter_mut().enumerate() {
            *x = ((*x as f64 - self.m[i]) / (self.var(i) + 1e-8).sqrt()).clamp(-tope, tope) as f32;
        }
    }
}

/// La recompensa dividida por el desvío de su suma descontada.
#[derive(Clone)]
struct Escala {
    medias: Medias,
    suma: Vec<f64>,
    gamma: f64,
}

impl Escala {
    fn nueva(copias: usize, gamma: f32) -> Self {
        Self { medias: Medias::nuevas(1), suma: vec![0.0; copias], gamma: gamma as f64 }
    }
    fn escalar(&mut self, copia: usize, r: f32, acaba: bool) -> f32 {
        let s = &mut self.suma[copia];
        *s = *s * self.gamma + r as f64;
        self.medias.sumar(std::iter::once(*s));
        if acaba {
            *s = 0.0;
        }
        (r as f64 / (self.medias.var(0) + 1e-8).sqrt()) as f32
    }
}

// ---------------------------------------------------------------------- PPO
/// Schulman et al. 2017 como en Stable-Baselines3: actor y crítico separados, GAE, ventajas normalizadas por lote chico.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfPpo {
    pub lr: f32,
    pub ocultas: Vec<usize>,
    pub gamma: f32,
    pub lam: f32,
    /// Pasos de cada copia entre ajustes.
    pub tramo: usize,
    pub epocas: usize,
    pub lote: usize,
    pub recorte: f32,
    pub entropia: f32,
    #[serde(default)]
    pub normaliza: bool,
    /// Si no es 0, la velocidad y el recorte bajan en línea recta a 0 en esos pasos.
    #[serde(default)]
    pub lineal: f64,
}

#[derive(Clone)]
struct Vivido {
    x: Vec<f32>,
    a: usize,
    r: f32,
    acaba: bool,
    corte: bool,
    logp: f32,
    v: f32,
    ventaja: f32,
}

#[derive(Clone)]
struct Ppo {
    c: ConfPpo,
    rng: Azar,
    pi: Red,
    v: Red,
    adam: [Adam; 2],
    g: [Vec<f32>; 2],
    cinta: [Cinta; 2],
    p: Vec<f32>,
    tramos: Vec<Vec<Vivido>>,
    ultimo: Vec<Vec<f32>>,
    medias: Medias,
    escala: Escala,
    t: u64,
    cuentas: f64,
}

impl Ppo {
    fn nuevo(c: ConfPpo, n: usize, actos: usize, copias: usize, mut rng: Azar) -> Self {
        let pi = Red::nueva(forma(n, &c.ocultas, actos), Act::Tanh, false, Nace::Orto(0.01), &mut rng);
        let v = Red::nueva(forma(n, &c.ocultas, 1), Act::Tanh, false, Nace::Orto(1.0), &mut rng);
        Self {
            adam: [Adam::nuevo(pi.p.len(), 1e-5), Adam::nuevo(v.p.len(), 1e-5)],
            g: [vec![0.0; pi.p.len()], vec![0.0; v.p.len()]],
            cinta: Default::default(),
            p: vec![],
            tramos: vec![vec![]; copias],
            ultimo: vec![vec![0.0; n]; copias],
            medias: Medias::nuevas(n),
            escala: Escala::nueva(copias, c.gamma),
            t: 0,
            cuentas: 0.0,
            pi,
            v,
            rng,
            c,
        }
    }

    fn entrenar(&mut self) {
        let c = self.c.clone();
        let mut todo: Vec<Vivido> = Vec::new();
        for (t, x) in self.tramos.iter_mut().zip(&self.ultimo) {
            let (mut g, mut sig) = (0.0, self.v.adelante(x, &mut self.cinta[1])[0]);
            for q in t.iter_mut().rev() {
                let vale = if q.acaba { 0.0 } else { 1.0 };
                g = if q.corte { 0.0 } else { q.r + c.gamma * sig * vale - q.v + c.gamma * c.lam * vale * g };
                q.ventaja = g;
                sig = q.v;
            }
            todo.append(t);
        }
        let resta = if c.lineal > 0.0 { (1.0 - self.t as f64 / c.lineal).max(0.0) as f32 } else { 1.0 };
        let (lr, recorte) = (c.lr * resta, c.recorte * resta);
        let mut idx: Vec<usize> = (0..todo.len()).collect();
        let mut d = Vec::new();
        for _ in 0..c.epocas {
            barajar(&mut idx, &mut self.rng);
            for lote in idx.chunks(c.lote) {
                let k = lote.len() as f32;
                let m = lote.iter().map(|&i| todo[i].ventaja).sum::<f32>() / k;
                let s = (lote.iter().map(|&i| (todo[i].ventaja - m).powi(2)).sum::<f32>() / (k - 1.0).max(1.0)).sqrt() + 1e-8;
                self.g.iter_mut().for_each(|g| g.fill(0.0));
                for &i in lote {
                    let q = &todo[i];
                    let adv = if lote.len() > 1 { (q.ventaja - m) / s } else { q.ventaja };
                    let h = softmax(self.pi.adelante(&q.x, &mut self.cinta[0]), &mut self.p);
                    let razon = (self.p[q.a].max(1e-30).ln() - q.logp).exp();
                    let frenado = (adv > 0.0 && razon > 1.0 + recorte) || (adv < 0.0 && razon < 1.0 - recorte);
                    let f = if frenado { 0.0 } else { adv * razon };
                    d.clear();
                    d.extend(self.p.iter().enumerate().map(|(a, p)| {
                        let uno = (a == q.a) as u8 as f32;
                        (-f * (uno - p) + c.entropia * p * (p.max(1e-30).ln() + h)) / k
                    }));
                    self.pi.atras(&mut self.cinta[0], &d, &mut self.g[0]);
                    let e = self.v.adelante(&q.x, &mut self.cinta[1])[0] - (q.ventaja + q.v);
                    self.v.atras(&mut self.cinta[1], &[e / k], &mut self.g[1]);
                }
                let [g0, g1] = &mut self.g;
                recortar(&mut [g0, g1], 0.5);
                self.adam[0].paso(&mut self.pi.p, &self.g[0], lr);
                self.adam[1].paso(&mut self.v.p, &self.g[1], lr);
                self.cuentas += (self.pi.p.len() + self.v.p.len()) as f64 * (3.0 * k as f64 + 1.0);
            }
        }
    }
}

impl Agente for Ppo {
    fn ver(&mut self, _: usize, x: &mut [f32], aprende: bool) {
        if self.c.normaliza {
            if aprende {
                self.medias.sumar(x.iter().map(|v| *v as f64));
            }
            self.medias.normalizar(x, 10.0);
        }
    }

    fn actuar(&mut self, copia: usize, x: &[f32], modo: Modo) -> usize {
        let z = self.pi.adelante(x, &mut self.cinta[0]);
        self.cuentas += self.pi.p.len() as f64;
        if modo == Modo::Mejor {
            return mayor(z);
        }
        softmax(z, &mut self.p);
        let a = sortear(&self.p, &mut self.rng);
        if modo == Modo::Vive {
            self.cuentas += self.v.p.len() as f64;
            let v = self.v.adelante(x, &mut self.cinta[1])[0];
            self.tramos[copia].push(Vivido { x: x.to_vec(), a, r: 0.0, acaba: false, corte: false, logp: self.p[a].max(1e-30).ln(), v, ventaja: 0.0 });
        }
        a
    }

    fn aprender(&mut self, copia: usize, p: Paso) {
        let acaba = p.fin || p.corte;
        let r = if self.c.normaliza { self.escala.escalar(copia, p.r, acaba).clamp(-10.0, 10.0) } else { p.r };
        let q = self.tramos[copia].last_mut().unwrap();
        (q.r, q.acaba, q.corte) = (r, p.fin, p.corte);
        self.ultimo[copia].copy_from_slice(p.x);
        self.t += 1;
        if self.tramos.iter().all(|t| t.len() == self.c.tramo) {
            self.entrenar();
        }
    }

    fn clonar(&self) -> Box<dyn Agente> {
        Box::new(self.clone())
    }
    fn cuentas(&self) -> f64 {
        self.cuentas
    }
    fn numeros(&self) -> usize {
        3 * (self.pi.p.len() + self.v.p.len()) + self.tramos.len() * self.c.tramo * (self.ultimo[0].len() + 6)
    }
}

// ---------------------------------------------------------------------- AC(lambda)
/// El actor-crítico en línea con trazas de MinAtar (Young y Tian 2019): una red común con salida doble, dSiLU, traza de V + 0.5 log π,
/// bono de entropía y RMSProp sin sesgo inicial.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfAcl {
    pub alfa: f32,
    pub ocultas: Vec<usize>,
    pub lam: f32,
    pub gamma: f32,
    pub entropia: f32,
    #[serde(default = "g_rms")]
    pub g_rms: f64,
    #[serde(default = "e_rms")]
    pub e_rms: f32,
}

fn g_rms() -> f64 {
    0.999
}
fn e_rms() -> f32 {
    1e-4
}

#[derive(Clone)]
struct Acl {
    c: ConfAcl,
    actos: usize,
    rng: Azar,
    red: Red,
    traza: Vec<f32>,
    ms: Vec<f32>,
    gh: Vec<f32>,
    cinta: Cinta,
    otra: Cinta,
    p: Vec<f32>,
    x: Vec<f32>,
    v: f32,
    t: i32,
    cuentas: f64,
}

impl Acl {
    fn nuevo(c: ConfAcl, n: usize, actos: usize, mut rng: Azar) -> Self {
        let red = Red::nueva(forma(n, &c.ocultas, actos + 1), Act::Dsilu, false, Nace::Torch, &mut rng);
        let k = red.p.len();
        Self { traza: vec![0.0; k], ms: vec![0.0; k], gh: vec![0.0; k], cinta: Cinta::default(), otra: Cinta::default(), p: vec![], x: vec![0.0; n], v: 0.0, t: 0, cuentas: 0.0, c, actos, rng, red }
    }
}

impl Agente for Acl {
    fn actuar(&mut self, _: usize, x: &[f32], modo: Modo) -> usize {
        let (n, k) = (self.actos, self.red.p.len() as f64);
        let z = self.red.adelante(x, &mut self.cinta);
        self.cuentas += k;
        if modo == Modo::Mejor {
            return mayor(&z[..n]);
        }
        let v = z[n];
        let h = softmax(&z[..n], &mut self.p);
        let a = sortear(&self.p, &mut self.rng);
        if modo == Modo::Vive {
            self.v = v;
            self.x.copy_from_slice(x);
            let mut d: Vec<f32> = self.p.iter().enumerate().map(|(i, p)| 0.5 * ((i == a) as u8 as f32 - p)).collect();
            d.push(1.0);
            let gl = self.c.gamma * self.c.lam;
            self.traza.iter_mut().for_each(|e| *e *= gl);
            self.red.atras(&mut self.cinta, &d, &mut self.traza);
            for (d, p) in d.iter_mut().zip(&self.p) {
                *d = -p * (p.max(1e-30).ln() + h);
            }
            d[n] = 0.0;
            self.gh.fill(0.0);
            self.red.atras(&mut self.cinta, &d, &mut self.gh);
            self.cuentas += 5.0 * k;
        }
        a
    }

    fn aprender(&mut self, _: usize, p: Paso) {
        if p.corte {
            return self.traza.fill(0.0);
        }
        let sig = if p.fin { 0.0 } else { self.red.adelante(p.x, &mut self.otra)[self.actos] };
        let delta = p.r + self.c.gamma * sig - self.v;
        self.t += 1;
        let g = self.c.g_rms as f32;
        let sesgo = (1.0 / (1.0 - self.c.g_rms.powi(self.t))) as f32;
        for (((w, e), m), h) in self.red.p.iter_mut().zip(&self.traza).zip(&mut self.ms).zip(&self.gh) {
            let u = e * delta + self.c.entropia * h;
            *m = g * *m + (1.0 - g) * u * u;
            *w += self.c.alfa * u / (*m * sesgo + self.c.e_rms).sqrt();
        }
        if p.fin {
            self.traza.fill(0.0);
        }
        self.cuentas += 2.0 * self.red.p.len() as f64;
    }

    fn clonar(&self) -> Box<dyn Agente> {
        Box::new(self.clone())
    }
    fn cuentas(&self) -> f64 {
        self.cuentas
    }
    fn numeros(&self) -> usize {
        4 * self.red.p.len()
    }
}

// ---------------------------------------------------------------------- stream AC(lambda)
/// Elsayed, Vasan y Mahmood 2024 (arXiv 2410.14606). Dos redes con LayerNorm, nacimiento ralo, observación normalizada y recompensa
/// escalada. El paso, de dos maneras: la de 2024 (ObGD, que lo acota por el tamaño de la traza) y la de la implementación de 2026, que
/// divide cada traza por su mayor valor reciente y reparte los ceros entre las capas por su tamaño.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfStream {
    pub ocultas: Vec<usize>,
    pub gamma: f32,
    pub lam: f32,
    pub entropia: f32,
    pub rala: f32,
    pub paso: PasoStream,
}

#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PasoStream {
    Obgd { lr: f32, kappa_pi: f32, kappa_v: f32 },
    Maximo { lr_pi: f32, lr_v: f32, beta: f32 },
}

#[derive(Clone)]
struct Mitad {
    red: Red,
    e: Vec<f32>,
    /// El mayor |δ·traza| de cada peso, que se va olvidando.
    max: Vec<f32>,
    g: Vec<f32>,
    cinta: Cinta,
}

impl Mitad {
    fn nueva(red: Red) -> Self {
        let k = red.p.len();
        Self { red, e: vec![0.0; k], max: vec![0.0; k], g: vec![0.0; k], cinta: Cinta::default() }
    }

    fn aprender(&mut self, paso: PasoStream, soy_pi: bool, gl: f32, delta: f32, reinicia: bool) {
        self.e.iter_mut().zip(&self.g).for_each(|(e, g)| *e = gl * *e + g);
        match paso {
            PasoStream::Obgd { lr, kappa_pi, kappa_v } => {
                let z: f32 = self.e.iter().map(|e| e.abs()).sum();
                let m = delta.abs().max(1.0) * z * lr * if soy_pi { kappa_pi } else { kappa_v };
                let k = delta * if m > 1.0 { lr / m } else { lr };
                self.red.p.iter_mut().zip(&self.e).for_each(|(w, e)| *w += k * e);
            }
            PasoStream::Maximo { lr_pi, lr_v, beta } => {
                let k = delta * if soy_pi { lr_pi } else { lr_v };
                for ((w, e), m) in self.red.p.iter_mut().zip(&self.e).zip(&mut self.max) {
                    *m = (*m * beta).max(e.abs() * delta.abs());
                    *w += k * e / (*m + 1e-8);
                }
            }
        }
        if reinicia {
            self.e.fill(0.0);
        }
    }
}

#[derive(Clone)]
struct Stream {
    c: ConfStream,
    rng: Azar,
    pi: Mitad,
    v: Mitad,
    otra: Cinta,
    p: Vec<f32>,
    h: f32,
    x: Vec<f32>,
    acto: usize,
    medias: Medias,
    escala: Escala,
    cuentas: f64,
}

impl Stream {
    fn nuevo(c: ConfStream, n: usize, actos: usize, mut rng: Azar) -> Self {
        let mut r = [actos, 1].map(|k| Red::nueva(forma(n, &c.ocultas, k), Act::Fuga, true, Nace::Rala(c.rala), &mut rng));
        if matches!(c.paso, PasoStream::Maximo { .. }) {
            repartir(&mut r, c.rala as f64, &mut rng);
        }
        let [pi, v] = r.map(Mitad::nueva);
        Self { medias: Medias::nuevas(n), escala: Escala::nueva(1, c.gamma), otra: Cinta::default(), p: vec![], h: 0.0, x: vec![0.0; n], acto: 0, cuentas: 0.0, c, rng, pi, v }
    }
}

/// Los ceros, repartidos entre las capas de las dos redes: la densidad de cada una va con (entradas + salidas) / pesos, sin pasar de 1.
fn repartir(r: &mut [Red; 2], rala: f64, rng: &mut Azar) {
    let capas: Vec<(usize, usize, f64, f64)> = r.iter().enumerate()
        .flat_map(|(k, r)| (0..r.capas()).map(move |l| (k, l, (r.forma[l] + r.forma[l + 1]) as f64, (r.forma[l] * r.forma[l + 1]) as f64))).collect();
    let quedan = (1.0 - rala) * capas.iter().map(|c| c.3).sum::<f64>();
    let mut densa = vec![false; capas.len()];
    let eps = loop {
        let s = |d: bool, f: fn(&(usize, usize, f64, f64)) -> f64| capas.iter().zip(&densa).filter(|x| *x.1 == d).map(|x| f(x.0)).sum::<f64>();
        let e = (quedan - s(true, |c| c.3)) / s(false, |c| c.2).max(1e-12);
        let nuevas: Vec<usize> = (0..capas.len()).filter(|&i| !densa[i] && e * capas[i].2 / capas[i].3 >= 1.0).collect();
        if nuevas.is_empty() {
            break e;
        }
        nuevas.into_iter().for_each(|i| densa[i] = true);
    };
    for (c, d) in capas.iter().zip(&densa) {
        let q = if *d { 1.0 } else { (eps * c.2 / c.3).clamp(0.0, 1.0) };
        r[c.0].ralear(c.1, 1.0 - q, rng);
    }
}

impl Agente for Stream {
    fn ver(&mut self, _: usize, x: &mut [f32], aprende: bool) {
        if aprende {
            self.medias.sumar(x.iter().map(|v| *v as f64));
        }
        self.medias.normalizar(x, f64::INFINITY);
    }

    fn actuar(&mut self, _: usize, x: &[f32], modo: Modo) -> usize {
        let z = self.pi.red.adelante(x, &mut self.pi.cinta);
        self.cuentas += self.pi.red.p.len() as f64;
        if modo == Modo::Mejor {
            return mayor(z);
        }
        self.h = softmax(z, &mut self.p);
        let a = sortear(&self.p, &mut self.rng);
        if modo == Modo::Vive {
            self.x.copy_from_slice(x);
            self.acto = a;
        }
        a
    }

    fn aprender(&mut self, _: usize, p: Paso) {
        let r = self.escala.escalar(0, p.r, p.fin || p.corte);
        if p.corte {
            self.pi.e.fill(0.0);
            return self.v.e.fill(0.0);
        }
        let sig = if p.fin { 0.0 } else { self.v.red.adelante(p.x, &mut self.otra)[0] };
        let v = self.v.red.adelante(&self.x, &mut self.v.cinta)[0];
        let delta = r + self.c.gamma * sig - v;
        let ent = self.c.entropia * if delta > 0.0 { 1.0 } else if delta < 0.0 { -1.0 } else { 0.0 };
        let d: Vec<f32> = self.p.iter().enumerate()
            .map(|(i, q)| (i == self.acto) as u8 as f32 - q - ent * q * (q.max(1e-30).ln() + self.h)).collect();
        for m in [&mut self.pi, &mut self.v] {
            m.g.fill(0.0);
        }
        self.pi.red.atras(&mut self.pi.cinta, &d, &mut self.pi.g);
        self.v.red.atras(&mut self.v.cinta, &[1.0], &mut self.v.g);
        let gl = self.c.gamma * self.c.lam;
        self.pi.aprender(self.c.paso, true, gl, delta, p.fin);
        self.v.aprender(self.c.paso, false, gl, delta, p.fin);
        self.cuentas += 4.0 * self.pi.red.p.len() as f64 + 6.0 * self.v.red.p.len() as f64;
    }

    fn clonar(&self) -> Box<dyn Agente> {
        Box::new(self.clone())
    }
    fn cuentas(&self) -> f64 {
        self.cuentas
    }
    fn numeros(&self) -> usize {
        3 * (self.pi.red.p.len() + self.v.red.p.len()) + 2 * self.x.len()
    }
}

#[cfg(test)]
mod pruebas {
    use super::*;

    /// Dos situaciones y dos actos: en cada una paga uno distinto. Cada aprendiz tiene que resolverlo.
    fn acierta(c: &str, pasos: usize) -> f64 {
        let c: Conf = serde_json::from_str(c).unwrap();
        let (mut ag, mut rng) = (crear(&c, 3, 2, 1, 7), Azar::nuevo(&[9]));
        let mut ver = |ag: &mut Box<dyn Agente>, aprende| {
            let q = rng.entero(2);
            let mut x = vec![(q == 0) as u8 as f32, (q == 1) as u8 as f32, 1.0];
            ag.ver(0, &mut x, aprende);
            (q, x)
        };
        let (mut q, mut x) = ver(&mut ag, true);
        for _ in 0..pasos {
            let a = ag.actuar(0, &x, Modo::Vive);
            let r = if a == q { 1.0 } else { -1.0 };
            let (q2, x2) = ver(&mut ag, true);
            ag.aprender(0, Paso { r, fin: true, corte: false, x: &x2 });
            (q, x) = (q2, x2);
        }
        let mut z = ag.clonar();
        (0..200).filter(|_| {
            let (q, x) = ver(&mut z, false);
            z.actuar(0, &x, Modo::Mejor) == q
        }).count() as f64 / 200.0
    }

    #[test]
    fn cada_uno_resuelve_lo_minimo() {
        for c in [
            r#"{"algo":"dqn","lr":0.003,"ocultas":[16],"gamma":0.9,"memoria":500,"lote":16,"objetivo":50,"inicio":50,"eps_fin":0.1,"eps_pasos":300,"cada":1,"ajustes":1,"doble":true,"n_pasos":3}"#,
            r#"{"algo":"ppo","lr":0.003,"ocultas":[16],"gamma":0.9,"lam":0.9,"tramo":64,"epocas":4,"lote":32,"recorte":0.2,"entropia":0.0,"normaliza":true}"#,
            r#"{"algo":"acl","alfa":0.003,"ocultas":[16],"lam":0.8,"gamma":0.9,"entropia":0.01}"#,
            r#"{"algo":"stream","ocultas":[16,16],"gamma":0.9,"lam":0.8,"entropia":0.01,"rala":0.5,"paso":{"obgd":{"lr":1.0,"kappa_pi":3.0,"kappa_v":2.0}}}"#,
            r#"{"algo":"stream","ocultas":[16,16],"gamma":0.9,"lam":0.8,"entropia":0.01,"rala":0.5,"paso":{"maximo":{"lr_pi":0.001,"lr_v":0.003,"beta":0.99995}}}"#,
        ] {
            let a = acierta(c, 6000);
            assert!(a == 1.0, "{a} {c}");
        }
    }

    /// Un peso y un umbral, dos pasos seguidos, contra las fórmulas publicadas hechas a mano.
    #[test]
    fn los_dos_pasos_de_stream() {
        let nueva = || {
            let mut m = Mitad::nueva(Red::nueva(vec![1, 1], Act::Fuga, true, Nace::Torch, &mut Azar::nuevo(&[1])));
            m.red.p.copy_from_slice(&[0.5, -0.25]);
            m
        };
        let cerca = |a: &[f32], b: [f32; 2]| assert!((a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6, "{a:?} {b:?}");
        let mut m = nueva();
        let paso = PasoStream::Obgd { lr: 1.0, kappa_pi: 3.0, kappa_v: 2.0 };
        m.g = vec![0.2, 0.1];
        m.aprender(paso, false, 0.5, -2.0, false);      // traza (0.2, 0.1); 2 · 0.3 · 2 = 1.2 pasa de 1
        cerca(&m.red.p, [0.5 - 2.0 / 1.2 * 0.2, -0.25 - 2.0 / 1.2 * 0.1]);
        let p = [m.red.p[0], m.red.p[1]];
        m.g = vec![0.0, 0.05];
        m.aprender(paso, true, 0.5, 0.5, true);         // traza (0.1, 0.1); 1 · 0.2 · 3 = 0.6 no pasa
        cerca(&m.red.p, [p[0] + 0.05, p[1] + 0.05]);
        cerca(&m.e, [0.0, 0.0]);
        let mut m = nueva();
        let paso = PasoStream::Maximo { lr_pi: 0.01, lr_v: 0.03, beta: 0.5 };
        m.g = vec![0.2, -0.1];
        m.aprender(paso, true, 0.5, 2.0, false);        // cada peso se mueve lr · signo
        cerca(&m.red.p, [0.51, -0.26]);
        m.g = vec![0.0, 0.0];
        m.aprender(paso, true, 0.5, -1.0, false);       // traza (0.1, -0.05); el mayor, max(0.4/2, 0.1) y max(0.2/2, 0.05)
        cerca(&m.red.p, [0.51 - 0.01 * 0.5, -0.26 + 0.01 * 0.5]);
    }

    /// Una caminata de premio −1 que el tiempo siempre corta: con gamma 0.9 vale −10, y no menos ni más por el corte.
    #[test]
    fn el_corte_no_es_un_final() {
        let c = r#"{"algo":"dqn","lr":0.01,"ocultas":[8],"gamma":0.9,"memoria":500,"lote":16,"objetivo":20,"inicio":20,"eps_fin":0.1,"eps_pasos":100,"cada":1,"ajustes":1,"n_pasos":3}"#;
        let Conf::Dqn(c) = serde_json::from_str(c).unwrap() else { unreachable!() };
        let mut ag = Dqn::nuevo(c, 1, 2, Azar::nuevo(&[4]));
        for t in 1..8000 {
            ag.actuar(0, &[1.0], Modo::Vive);
            ag.aprender(0, Paso { r: -1.0, fin: false, corte: t % 5 == 0, x: &[1.0] });
        }
        let q = ag.q.adelante(&[1.0], &mut Cinta::default()).to_vec();
        assert!(q.iter().all(|v| (v + 10.0).abs() < 0.3), "{q:?}");
    }

    #[test]
    fn normaliza_como_welford() {
        let mut m = Medias::nuevas(1);
        [1.0, 2.0, 4.0].iter().for_each(|x| m.sumar(std::iter::once(*x)));
        assert!((m.m[0] - 7.0 / 3.0).abs() < 1e-12 && (m.var(0) - 7.0 / 3.0).abs() < 1e-12);
        assert!(crate::red::punto(&[1.0; 20], &[2.0; 20]) == 40.0);
    }
}
