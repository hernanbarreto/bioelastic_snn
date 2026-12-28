//! ¿Mis actos hacen lo que espero? (`mundo/actos.py`): qué efecto tiene cada acto, y cuál hace ahora lo que quiero.

use std::collections::VecDeque;

const VEINTE: usize = 20;

#[derive(Clone)]
pub struct Actos {
    n: usize,
    /// Efectos que distingue: ninguno, y atrás y adelante en cada eje.
    pub efectos: usize,
    /// Qué acto se hace para cada intención.
    pub mapa: Vec<usize>,
    /// Con cada intención, la frecuencia de cada efecto, sin los veinte últimos.
    f: Vec<f64>,
    vistos: Vec<f64>,
    espera: VecDeque<(usize, usize)>,
    /// Cuánto mejor se explica lo que hace el acto de la intención b como si fuera el de j: acumulado desde cero, en logaritmos.
    s: Vec<f64>,
    /// Lo más que llegó cada uno estando en lo suyo, por tramos de veinte; los últimos diez todavía no cuentan.
    marca: Vec<f64>,
    tramo: Vec<f64>,
    tramos: VecDeque<Vec<f64>>,
    k: usize,
    contados: u32,
    total: f64,
}

impl Actos {
    pub fn nuevo(n: usize, ejes: usize) -> Self {
        let c = 1 + 2 * ejes;
        Self {
            n,
            efectos: c,
            mapa: (0..n).collect(),
            f: vec![0.0; n * c],
            vistos: vec![0.0; n],
            espera: VecDeque::new(),
            s: vec![0.0; n * n],
            marca: vec![0.0; n * n],
            tramo: vec![0.0; n * n],
            tramos: VecDeque::new(),
            k: 0,
            contados: 0,
            total: 0.0,
        }
    }

    fn p(&self, i: usize, c: usize) -> f64 {
        let n = self.vistos[i].min(VEINTE as f64);
        (n * self.f[i * self.efectos + c] + 1.0) / (n + self.efectos as f64)
    }

    fn de_nuevo(&mut self) {
        self.s.fill(0.0);
        self.tramo.fill(0.0);
        self.tramos.clear();
        self.espera.clear();
        self.k = 0;
    }

    /// La intención i tuvo el efecto c. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, i: usize, c: usize) -> bool {
        let n = self.n;
        let mio = self.p(i, c).ln();
        for j in (0..n).filter(|&j| j != i) {
            let x = &mut self.s[i * n + j];
            *x = (*x + (((self.vistos[j].min(VEINTE as f64) * self.f[j * self.efectos + c] + 1.0) / (self.vistos[j].min(VEINTE as f64) + self.efectos as f64)).ln() - mio)).max(0.0);
        }
        for (t, s) in self.tramo.iter_mut().zip(&self.s) {
            *t = t.max(*s);
        }
        self.k += 1;
        if self.k >= VEINTE {
            self.k = 0;
            self.tramos.push_back(std::mem::replace(&mut self.tramo, self.s.clone()));
            if self.tramos.len() > 10 {
                for (m, t) in self.marca.iter_mut().zip(self.tramos.pop_front().unwrap()) {
                    *m = m.max(t);
                }
                self.contados += 1;
            }
        }
        self.espera.push_back((i, c));
        if self.espera.len() > VEINTE {
            let (i, c) = self.espera.pop_front().unwrap();
            self.vistos[i] += 1.0;
            self.total += 1.0;
            let a = (1.0 / VEINTE as f64).max(1.0 / self.vistos[i]);
            for (k, f) in self.f[i * self.efectos..(i + 1) * self.efectos].iter_mut().enumerate() {
                *f += a * ((k == c) as u8 as f64 - *f);
            }
        }
        self.contados >= 10 && self.reasignar(i)
    }

    /// El acto de cada intención que ahora se parece a otra, a esa otra. Solo si se cierra el ciclo: si nadie hace lo que hacía el primero, no hay a quién pasárselo.
    fn reasignar(&mut self, i: usize) -> bool {
        let n = self.n;
        let minimo = (VEINTE as f64).ln();
        let como = |b: usize| (0..n).filter(|&j| j != b && self.s[b * n + j] > minimo.max(2.0 * self.marca[b * n + j])).max_by(|&x, &y| self.s[b * n + x].total_cmp(&self.s[b * n + y]));
        let (mut ciclo, mut b) = (vec![i], i);
        loop {
            match como(b) {
                Some(j) if j == i => break,
                Some(j) if !ciclo.contains(&j) => {
                    ciclo.push(j);
                    b = j;
                }
                _ => return false,
            }
        }
        let junto: f64 = ciclo.iter().enumerate().map(|(k, &b)| self.s[b * n + ciclo[(k + 1) % ciclo.len()]]).sum();
        if junto <= (VEINTE as f64 * self.total).ln() {
            return false;
        }
        // si las cambia otra vez enseguida, lo anterior era una racha, y puede volver a pasar
        let pronto = self.tramos.len() < 10;
        let antes = self.mapa.clone();
        for (k, &b) in ciclo.iter().enumerate() {
            let j = ciclo[(k + 1) % ciclo.len()];
            self.mapa[j] = antes[b];
            if pronto {
                self.marca[b * n + j] = self.marca[b * n + j].max(self.s[b * n + j]);
            }
        }
        self.de_nuevo();
        true
    }

    /// Se ve distinto: con los mismos actos, qué efecto tienen se aprende de nuevo.
    pub fn otra_cosa(&mut self) {
        *self = Self { mapa: std::mem::take(&mut self.mapa), ..Self::nuevo(self.n, self.efectos / 2) };
    }

    /// Se abre la rama que las tenía: lo de la otra no cuenta.
    pub fn abrir(&mut self) {
        self.de_nuevo();
    }
}
