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
    pub registro: Vec<(usize, usize, f64)>,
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
            registro: Vec::new(),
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

    pub fn ver_marcas(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (self.marca.clone(), self.f.clone(), self.s.clone())
    }

    /// La intención i tuvo el efecto c; peso: cuánto se conoce la línea en que se vio. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, i: usize, c: usize, peso: f64) -> bool {
        self.registro.push((i, c, self.s.iter().copied().fold(0.0, f64::max)));
        let n = self.n;
        let mio = self.p(i, c).ln();
        for j in (0..n).filter(|&j| j != i) {
            let x = &mut self.s[i * n + j];
            *x = (*x + peso * (((self.vistos[j].min(VEINTE as f64) * self.f[j * self.efectos + c] + 1.0) / (self.vistos[j].min(VEINTE as f64) + self.efectos as f64)).ln() - mio)).max(0.0);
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
        let como = |b: usize, j: usize| (self.s[b * n + j] > minimo.max(2.0 * self.marca[b * n + j])).then_some(self.s[b * n + j]);
        // el ciclo que pasa por i y mejor explica todo junto
        let mut ciclo = Vec::new();
        let mut junto = (VEINTE as f64 * self.total).ln();
        let mut caminos = vec![(vec![i], 0.0)];
        while let Some((c, x)) = caminos.pop() {
            let b = *c.last().unwrap();
            if let Some(y) = como(b, i).filter(|y| c.len() > 1 && x + y > junto) {
                junto = x + y;
                ciclo.clone_from(&c);
            }
            for j in (0..n).filter(|j| !c.contains(j)) {
                if let Some(y) = como(b, j) {
                    caminos.push(([&c[..], &[j]].concat(), x + y));
                }
            }
        }
        if ciclo.is_empty() {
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

    /// Se abre una rama que usaba otra asignación: lo que venía midiendo era con la otra.
    pub fn abrir(&mut self, mapa: &[usize]) {
        if self.mapa != mapa {
            self.mapa.copy_from_slice(mapa);
            self.de_nuevo();
        }
    }
}
