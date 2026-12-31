//! Redes estándar en las mismas vidas que la red (`mundo/rivales.py`, la referencia): actor-crítico con trazas, DQN con y sin memoria de repaso, y EWC.
//! Aprenden con retropropagación. Una vida por vez; el mismo azar y las mismas cuentas que en Python, salvo el orden de las sumas.

use serde_json::{json, Map, Value};

use crate::azar::Azar;
use crate::mate::Funciones;
use crate::mundos::desafios::{Bases, Desafio, Desafios};
use crate::mundos::{acrobot, carro, montana, Episodio, Mundo};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Propios {
    lr: f64,
    gamma: f64,
    eps_fin: f64,
    eps_pasos: f64,
    objetivo: f64,
    memoria: f64,
    reservorio: f64,
    lam: f64,
    entropia: f64,
    ewc: f64,
    consolida: f64,
    retiene: f64,
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(tag = "tipo", content = "cfg", rename_all = "lowercase")]
pub enum Suelto {
    Carro(carro::Conf),
    Acrobot(acrobot::Conf),
    Montana(montana::Conf),
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfRival {
    clase: String,
    semilla: u64,
    propios: Propios,
    ocultas: Vec<usize>,
    lote: usize,
    cada: u64,
    /// +1 al lograrlo y -1 al fallar, o el premio de Gym dividido 10.
    por_intento: bool,
    #[serde(default)]
    guion: Vec<Desafio>,
    #[serde(default)]
    desafios: Vec<Desafio>,
    #[serde(default)]
    bases: Option<Bases>,
    #[serde(default)]
    suelto: Option<Suelto>,
    #[serde(default)]
    pasos: u64,
    examen: u64,
    /// Devuelve los primeros actos, para comparar con la referencia.
    #[serde(default)]
    registrar: usize,
}

/// Una matriz por capa (n de abajo, n de arriba) y su sesgo; las salidas, al final, leen la última oculta.
struct Forma {
    tam: Vec<usize>,
    /// Dónde empieza la matriz y el sesgo de cada capa y de cada salida.
    w: Vec<usize>,
    b: Vec<usize>,
    total: usize,
}

struct Red {
    f: Forma,
    p: Vec<f32>,
    /// Las actividades de cada capa, de la entrada a la última oculta.
    h: Vec<Vec<f32>>,
    d: Vec<Vec<f32>>,
    on: Vec<usize>,
}

fn suma_por(y: &mut [f32], a: f32, x: &[f32]) {
    for (v, x) in y.iter_mut().zip(x) {
        *v += a * x;
    }
}

fn punto(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let r: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    r + s.iter().sum::<f32>()
}

impl Red {
    fn nueva(tam: &[usize], salidas: &[(usize, f64)], r: &mut Azar) -> Self {
        let mut f = Forma { tam: tam.to_vec(), w: Vec::new(), b: Vec::new(), total: 0 };
        let ult = *tam.last().unwrap();
        let capas: Vec<(usize, usize, f64)> =
            tam.windows(2).map(|q| (q[0], q[1], (2.0 / q[0] as f64).sqrt())).chain(salidas.iter().map(|&(n, e)| (ult, n, e / (ult as f64).sqrt()))).collect();
        let mut p = Vec::new();
        for (a, b, e) in capas {
            f.w.push(p.len());
            p.extend((0..a * b).map(|_| (0.0 + e * r.normal()) as f32));
            f.b.push(p.len());
            p.extend(std::iter::repeat_n(0f32, b));
        }
        f.total = p.len();
        Self { h: tam.iter().map(|n| vec![0.0; *n]).collect(), d: tam.iter().map(|n| vec![0.0; *n]).collect(), f, p, on: Vec::new() }
    }

    /// Las ocultas con esa entrada. con: los pesos con que se calcula.
    fn ocultas(&mut self, x: &[f32], con: Option<&[f32]>) {
        let p = con.unwrap_or(&self.p);
        self.h[0].copy_from_slice(x);
        self.on.clear();
        self.on.extend((0..x.len()).filter(|&i| x[i] != 0.0));
        for l in 1..self.f.tam.len() {
            let (abajo, arriba) = self.h.split_at_mut(l);
            let (x, y) = (&abajo[l - 1], &mut arriba[0]);
            let n = y.len();
            y.copy_from_slice(&p[self.f.b[l - 1]..self.f.b[l - 1] + n]);
            let mut una = |i: usize| {
                if x[i] != 0.0 {
                    suma_por(y, x[i], &p[self.f.w[l - 1] + i * n..self.f.w[l - 1] + (i + 1) * n]);
                }
            };
            if l == 1 {
                self.on.iter().for_each(|&i| una(i));
            } else {
                (0..x.len()).for_each(una);
            }
            y.iter_mut().for_each(|v| *v = v.max(0.0));
        }
    }

    fn salida(&self, k: usize, con: Option<&[f32]>, y: &mut [f32]) {
        let (p, c) = (con.unwrap_or(&self.p), self.f.tam.len() - 1 + k);
        let n = y.len();
        y.copy_from_slice(&p[self.f.b[c]..self.f.b[c] + n]);
        for (i, x) in self.h.last().unwrap().iter().enumerate() {
            if *x != 0.0 {
                suma_por(y, *x, &p[self.f.w[c] + i * n..self.f.w[c] + (i + 1) * n]);
            }
        }
    }

    /// Suma en g el gradiente de lo que pide cada salida, con las ocultas de la última pasada.
    fn gradiente(&mut self, dy: &[&[f32]], g: &mut [f32]) {
        let u = self.f.tam.len() - 1;
        self.d[u].fill(0.0);
        for (k, d) in dy.iter().enumerate() {
            let (w, b, n) = (self.f.w[u + k], self.f.b[u + k], d.len());
            for (i, x) in self.h[u].iter().enumerate() {
                if *x != 0.0 {
                    suma_por(&mut g[w + i * n..w + (i + 1) * n], *x, d);
                }
                self.d[u][i] += punto(d, &self.p[w + i * n..w + (i + 1) * n]);
            }
            suma_por(&mut g[b..b + n], 1.0, d);
        }
        for l in (1..=u).rev() {
            for (d, h) in self.d[l].iter_mut().zip(&self.h[l]) {
                *d = if *h > 0.0 { *d } else { 0.0 };
            }
            let (abajo, arriba) = self.d.split_at_mut(l);
            let (d, n, w, b) = (&arriba[0], self.f.tam[l], self.f.w[l - 1], self.f.b[l - 1]);
            suma_por(&mut g[b..b + n], 1.0, d);
            if l == 1 {
                for &i in &self.on {
                    suma_por(&mut g[w + i * n..w + (i + 1) * n], self.h[0][i], d);
                }
            } else {
                for (i, x) in self.h[l - 1].iter().enumerate() {
                    if *x != 0.0 {
                        suma_por(&mut g[w + i * n..w + (i + 1) * n], *x, d);
                    }
                    abajo[l - 1][i] = punto(d, &self.p[w + i * n..w + (i + 1) * n]);
                }
            }
        }
    }
}

struct Memoria {
    cap: usize,
    n: usize,
    vistas: usize,
    s: Vec<f32>,
    s2: Vec<f32>,
    a: Vec<u8>,
    r: Vec<f32>,
    d: Vec<f32>,
}

struct Rival {
    c: ConfRival,
    n_in: usize,
    n_act: usize,
    red: Red,
    rng: Azar,
    t: u64,
    x: Vec<f32>,
    a: usize,
    g: Vec<f32>,
    v: Vec<f32>,
    // DQN
    qt: Vec<f32>,
    m: Vec<f32>,
    adam: i32,
    mem: Memoria,
    importa: [Vec<f32>; 3],
    // AC(lambda)
    z: Vec<f32>,
    ge: Vec<f32>,
    valor: f64,
}

/// (premio, terminó el intento, se cortó por tiempo) del paso anterior.
type Aviso = (f64, bool, bool);

fn mayor(q: &[f32]) -> usize {
    (1..q.len()).fold(0, |m, i| if q[i] > q[m] { i } else { m })
}

impl Rival {
    fn nuevo(c: ConfRival, n_in: usize, n_act: usize) -> Result<Self, String> {
        if !["ac", "dqn_sin", "dqn", "ewc"].contains(&c.clase.as_str()) || c.ocultas.is_empty() {
            return Err(format!("rival {:?} con ocultas {:?}", c.clase, c.ocultas));
        }
        let mut rng = Azar::nuevo(&[c.semilla, 404]);
        let mut tam = vec![n_in];
        tam.extend(&c.ocultas);
        let ac = c.clase == "ac";
        let red = if ac { Red::nueva(&tam, &[(n_act, 0.01), (1, 0.01)], &mut rng) } else { Red::nueva(&tam, &[(n_act, 1.0)], &mut rng) };
        let n = red.f.total;
        let cero = |si: bool| if si { vec![0f32; n] } else { Vec::new() };
        let cap = if ac { 0 } else if c.clase == "dqn_sin" { 1 } else { c.propios.memoria as usize };
        let ewc = c.clase == "ewc";
        Ok(Self {
            n_in,
            n_act,
            rng,
            t: 0,
            x: vec![0.0; n_in],
            a: 0,
            g: vec![0.0; n],
            v: vec![0.0; n],
            qt: if ac { Vec::new() } else { red.p.clone() },
            m: cero(!ac),
            adam: 0,
            mem: Memoria { cap, n: 0, vistas: 0, s: vec![0.0; cap * n_in], s2: vec![0.0; cap * n_in], a: vec![0; cap], r: vec![0.0; cap], d: vec![0.0; cap] },
            importa: [cero(ewc), cero(ewc), cero(ewc)],
            z: cero(ac),
            ge: cero(ac),
            valor: 0.0,
            red,
            c,
        })
    }

    fn actuar(&mut self, x: &[f32], aviso: Aviso, fx: &Funciones) -> usize {
        let a = if self.c.clase == "ac" { self.ac(x, aviso, fx) } else { self.dqn(x, aviso) };
        self.t += 1;
        self.x.copy_from_slice(x);
        self.a = a;
        a
    }

    fn dqn(&mut self, x: &[f32], (r, fin, corta): Aviso) -> usize {
        let sin = self.c.clase == "dqn_sin";
        if self.t > 0 {
            if !corta {
                self.guardar(x, r, fin);
            }
            if self.t % if sin { 1 } else { self.c.cada } == 0 && self.mem.n > 0 && (sin || self.t >= 200) {
                self.entrenar();
            }
            if self.t % (self.c.propios.objetivo as u64).max(1) == 0 {
                self.qt.copy_from_slice(&self.red.p);
            }
        }
        let mut q = [0f32; 8];
        let q = &mut q[..self.n_act];
        self.red.ocultas(x, None);
        self.red.salida(0, None, q);
        let h = &self.c.propios;
        let eps = h.eps_fin.max(1.0 - (1.0 - h.eps_fin) * self.t as f64 / h.eps_pasos);
        if self.rng.uniforme01() < eps { self.rng.entero(self.n_act) } else { mayor(q) }
    }

    fn guardar(&mut self, x: &[f32], r: f64, fin: bool) {
        let (m, n) = (&mut self.mem, self.n_in);
        let k = m.vistas;
        m.vistas += 1;
        let mut j = k % m.cap;
        if self.c.propios.reservorio > 0.0 && k >= m.cap {
            j = self.rng.entero(k + 1);
            if j >= m.cap {
                return;
            }
        }
        m.s[j * n..(j + 1) * n].copy_from_slice(&self.x);
        m.s2[j * n..(j + 1) * n].copy_from_slice(x);
        (m.a[j], m.r[j], m.d[j]) = (self.a as u8, r as f32, fin as u8 as f32);
        m.n = (m.n + 1).min(m.cap);
    }

    fn entrenar(&mut self) {
        let b = if self.c.clase == "dqn_sin" { 1 } else { self.c.lote };
        let (n, na, gamma) = (self.n_in, self.n_act, self.c.propios.gamma as f32);
        let cuales: Vec<usize> = (0..b).map(|_| self.rng.entero(self.mem.n)).collect();
        self.g.fill(0.0);
        let (mut q, mut dy) = ([0f32; 8], [0f32; 8]);
        for j in cuales {
            let s2 = &self.mem.s2[j * n..(j + 1) * n];
            self.red.ocultas(s2, None);
            self.red.salida(0, None, &mut q[..na]);
            let mejor = mayor(&q[..na]);
            self.red.ocultas(s2, Some(&self.qt));
            self.red.salida(0, Some(&self.qt), &mut q[..na]);
            let y = self.mem.r[j] + gamma * (1.0 - self.mem.d[j]) * q[mejor];
            self.red.ocultas(&self.mem.s[j * n..(j + 1) * n], None);
            self.red.salida(0, None, &mut q[..na]);
            let a = self.mem.a[j] as usize;
            dy.fill(0.0);
            dy[a] = (q[a] - y).clamp(-1.0, 1.0) / b as f32;
            self.red.gradiente(&[&dy[..na]], &mut self.g);
        }
        if self.c.clase == "ewc" {
            self.consolidar(b as f32);
        }
        // Adam, con la norma recortada a 10
        let norma = self.g.iter().map(|d| (d * d) as f64).sum::<f64>().sqrt();
        let e = (10.0 / norma.max(1e-9)).min(1.0) as f32;
        self.adam += 1;
        let (c1, c2) = (1.0 - 0.9f64.powi(self.adam), 1.0 - 0.999f64.powi(self.adam));
        let (lr, c2) = ((self.c.propios.lr / c1) as f32, c2 as f32);
        for (((p, d), m), v) in self.red.p.iter_mut().zip(&self.g).zip(&mut self.m).zip(&mut self.v) {
            let d = d * e;
            *m += 0.1 * (d - *m);
            *v += 0.001 * (d * d - *v);
            *p -= lr * *m / ((*v / c2).sqrt() + 1e-8);
        }
    }

    fn consolidar(&mut self, b: f32) {
        let l = self.c.propios.ewc as f32;
        let [ahora, f, ancla] = &mut self.importa;
        for ((((x, f), a), p), d) in ahora.iter_mut().zip(f.iter()).zip(ancla.iter()).zip(&self.red.p).zip(&mut self.g) {
            *x += 0.001 * (*d * *d * b - *x);
            *d += l * f * (p - a);
        }
        if self.t % (self.c.propios.consolida as u64).max(1) < self.c.cada {
            // por bloque, la matriz o el sesgo de cada capa, como en la referencia
            let q = &self.red.f;
            let mut cortes: Vec<usize> = q.w.iter().zip(&q.b).flat_map(|(w, b)| [*w, *b]).collect();
            cortes.push(q.total);
            let ret = self.c.propios.retiene as f32;
            for c in cortes.windows(2) {
                let max = ahora[c[0]..c[1]].iter().fold(0f32, |m, x| m.max(*x)).max(1e-12);
                for i in c[0]..c[1] {
                    f[i] = ret * f[i] + ahora[i] / max;
                    ancla[i] = self.red.p[i];
                }
            }
        }
    }

    fn ac(&mut self, x: &[f32], (r, fin, corta): Aviso, fx: &Funciones) -> usize {
        let (na, h) = (self.n_act, self.c.propios.clone());
        let mut v = [0f32];
        self.red.ocultas(x, None);
        self.red.salida(1, None, &mut v);
        if self.t > 0 {
            if !corta {
                let delta = (r + h.gamma * v[0] as f64 * (1.0 - fin as u8 as f64) - self.valor) as f32;
                let c = (1.0 - 0.999f64.powi(self.t as i32)) as f32;
                let (lr, be) = (h.lr as f32, h.entropia as f32);
                for (((p, z), v), g) in self.red.p.iter_mut().zip(&self.z).zip(&mut self.v).zip(&self.ge) {
                    let u = z * delta + be * g;
                    *v += 0.001 * (u * u - *v);
                    *p += lr * u / (*v / c + 1e-4).sqrt();
                }
                self.red.ocultas(x, None);
                self.red.salida(1, None, &mut v);
            }
            if fin || corta {
                self.z.fill(0.0);
            }
        }
        let mut l = [0f32; 8];
        self.red.salida(0, None, &mut l[..na]);
        let max = l[..na].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut pi: Vec<f64> = l[..na].iter().map(|v| (v - max) as f64).collect();
        fx.exp(&mut pi);
        let s: f64 = pi.iter().sum();
        pi.iter_mut().for_each(|p| *p /= s);
        let u = self.rng.uniforme01() * (1.0 - 1e-12);
        let (mut a, mut ac) = (na - 1, 0.0);
        for (i, p) in pi.iter().enumerate() {
            ac += p;
            if ac >= u {
                a = i;
                break;
            }
        }
        let gl = (h.gamma * h.lam) as f32;
        self.z.iter_mut().for_each(|z| *z *= gl);
        let d: Vec<f32> = pi.iter().enumerate().map(|(i, p)| (0.5 * ((i == a) as u8 as f64 - p)) as f32).collect();
        self.red.gradiente(&[&d, &[1.0]], &mut self.z);
        let lp: Vec<f64> = pi.iter().map(|p| (p + 1e-4).ln()).collect();
        let e: f64 = pi.iter().zip(&lp).map(|(p, l)| p * l).sum();
        let d: Vec<f32> = pi.iter().zip(&lp).map(|(p, l)| (-p * (l - e)) as f32).collect();
        self.ge.fill(0.0);
        self.red.gradiente(&[&d, &[0.0]], &mut self.ge);
        self.valor = v[0] as f64;
        a
    }

    /// Lo que elige congelada, sin azar.
    fn elige(&mut self, x: &[f32]) -> usize {
        let mut q = [0f32; 8];
        self.red.ocultas(x, None);
        self.red.salida(0, None, &mut q[..self.n_act]);
        mayor(&q[..self.n_act])
    }
}

/// Lo que se ve, en 32 bits.
fn mirar<M: Mundo>(m: &mut M, a: i64, x: &mut [f64], y: &mut [f32]) {
    x.fill(0.0);
    m.simbolo();
    m.codificar(a, x);
    y.iter_mut().zip(x).for_each(|(y, x)| *y = *x as f32);
}

trait Juego: Mundo {
    /// (terminó, se cortó por tiempo) en el último paso.
    fn como(&self) -> (bool, bool);
}
macro_rules! juego {
    ($($t:ty),*) => { $(impl Juego for $t { fn como(&self) -> (bool, bool) { (self.fin, self.corte) } })* };
}
juego!(carro::Carro, acrobot::Acrobot, montana::Montana);

fn jugar<M: Juego>(nace: impl Fn(u64) -> M, c: ConfRival, fx: Funciones, es_carro: bool) -> Result<Value, String> {
    let mut m = nace(c.semilla);
    let mut q = Rival::nuevo(c.clone(), m.n_sentidos(), m.n_actos())?;
    let (mut x, mut y) = (vec![0f64; q.n_in], vec![0f32; q.n_in]);
    let (mut a, mut aviso, mut actos) = (-1i64, (0.0, false, false), Vec::new());
    for _ in 0..c.pasos {
        mirar(&mut m, if aviso.1 || aviso.2 { -1 } else { a }, &mut x, &mut y);
        let k = q.actuar(&y, aviso, &fx);
        if actos.len() < c.registrar {
            actos.push(k);
        }
        a = k as i64;
        m.paso(k, 0.0, 0.0);
        let (fin, corte) = m.como();
        aviso = if c.por_intento {
            if fin || corte { (if if es_carro { corte } else { fin } { 1.0 } else { -1.0 }, true, false) } else { (0.0, false, false) }
        } else {
            // el premio de Gym: +1 por paso en pie; -1 por paso hasta llegar, y en Acrobot 0 al llegar
            let r = if es_carro { 1.0 } else if fin && c.suelto.as_ref().is_some_and(|s| matches!(s, Suelto::Acrobot(_))) { 0.0 } else { -1.0 };
            (r / 10.0, fin, corte)
        };
    }
    let ep: Vec<Episodio> = m.episodios().to_vec();
    let mut e = nace(c.semilla + 500_000);
    let mut a = -1i64;
    for _ in 0..c.examen {
        mirar(&mut e, a, &mut x, &mut y);
        let k = q.elige(&y);
        e.paso(k, 0.0, 0.0);
        let (fin, corte) = e.como();
        a = if fin || corte { -1 } else { k as i64 };
    }
    Ok(json!({"episodios": ep, "examen": e.episodios(), "parametros": q.red.f.total, "actos": actos}))
}

fn desafiar(c: ConfRival, fx: Funciones) -> Result<Value, String> {
    let bases = c.bases.clone().ok_or("faltan las bases")?;
    let mut m = Desafios::nuevo(c.guion.clone(), bases.clone(), c.semilla, false, 0.5, fx)?;
    let mut q = Rival::nuevo(c.clone(), m.n_sentidos(), 3)?;
    let (mut x, mut y) = (vec![0f64; q.n_in], vec![0f32; q.n_in]);
    let (mut a, mut aviso, mut actos) = (-1i64, (0.0, false, false), Vec::new());
    while !m.fin {
        mirar(&mut m, if aviso.1 { -1 } else { a }, &mut x, &mut y);
        let k = q.actuar(&y, aviso, &fx);
        if actos.len() < c.registrar {
            actos.push(k);
        }
        a = k as i64;
        m.paso(k, 0.0, 0.0);
        aviso = m.intento.map_or((0.0, false, false), |i| (if i == 1 { 1.0 } else { -1.0 }, true, false));
    }
    let fases: Vec<Value> = m.fases.iter().map(|f| json!({"t0": f.t0, "t1": f.t1, "domina": f.domina, "intentos": f.intentos})).collect();
    let mut sabe = Map::new();
    for d in &c.desafios {
        let d1 = Desafio { racha: None, tope: None, pasos: Some(c.examen), ..d.clone() };
        let mut e = Desafios::nuevo(vec![d1], bases.clone(), c.semilla + 500_000, false, 0.5, fx)?;
        let mut a = -1i64;
        while !e.fin {
            mirar(&mut e, a, &mut x, &mut y);
            let k = q.elige(&y);
            e.paso(k, 0.0, 0.0);
            a = k as i64;
        }
        let i = &e.fases[0].intentos;
        let bien = i.iter().filter(|x| x.1 == 1).count();
        sabe.insert(d.nombre.clone(), json!({"acierto": if i.is_empty() { 0.0 } else { bien as f64 / i.len() as f64 }, "n": i.len()}));
    }
    Ok(json!({"pasos": m.t, "fases": fases, "sabe_final": sabe, "parametros": q.red.f.total, "actos": actos}))
}

pub fn correr_rival(c: ConfRival, fx: Funciones) -> Result<Value, String> {
    if c.semilla > u64::MAX - 500_000 || c.lote == 0 || c.cada == 0 {
        return Err("rival: lote y cada, desde 1".into());
    }
    match c.suelto.clone() {
        None => desafiar(c, fx),
        Some(Suelto::Carro(k)) => jugar(|s| carro::Carro::nuevo(k.clone(), s, fx), c, fx, true),
        Some(Suelto::Acrobot(k)) => jugar(|s| acrobot::Acrobot::nuevo(k.clone(), s, fx), c, fx, false),
        Some(Suelto::Montana(k)) => jugar(|s| montana::Montana::nueva(k.clone(), s, fx), c, fx, false),
    }
}
