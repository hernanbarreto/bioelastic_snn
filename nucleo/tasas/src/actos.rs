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
    /// Lo mismo en cada línea.
    f_en: Vec<f64>,
    vistos_en: Vec<f64>,
    espera: VecDeque<(usize, usize, usize)>,
    /// Cuánto mejor se explica lo que hace el acto de la intención b como si fuera el de j: acumulado desde cero, en logaritmos.
    s: Vec<f64>,
    /// Desde que b se empezó a parecer a j, cuánto muestra j que sigue siendo j.
    sigue: Vec<f64>,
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
    pub fn nuevo(n: usize, ejes: usize, lineas: usize) -> Self {
        let c = 1 + 2 * ejes;
        Self {
            n,
            efectos: c,
            mapa: (0..n).collect(),
            f: vec![0.0; n * c],
            vistos: vec![0.0; n],
            f_en: vec![0.0; lineas * n * c],
            vistos_en: vec![0.0; lineas * n],
            espera: VecDeque::new(),
            s: vec![0.0; n * n],
            sigue: vec![0.0; n * n],
            marca: vec![0.0; n * n],
            tramo: vec![0.0; n * n],
            tramos: VecDeque::new(),
            k: 0,
            contados: 0,
            total: 0.0,
            registro: Vec::new(),
        }
    }

    /// Con qué probabilidad la intención i tiene el efecto c estando en la línea v: lo visto ahí, y mientras es poco, lo visto en todas.
    fn p(&self, v: usize, i: usize, c: usize) -> f64 {
        let (n, e) = (self.n, self.efectos);
        let m = self.vistos[i].min(VEINTE as f64);
        let toda = (m * self.f[i * e + c] + 1.0) / (m + e as f64);
        let a = v * n + i;
        let m = self.vistos_en[a].min(VEINTE as f64);
        (m * self.f_en[a * e + c] + toda) / (m + 1.0)
    }

    fn de_nuevo(&mut self) {
        self.s.fill(0.0);
        self.sigue.fill(0.0);
        self.tramo.fill(0.0);
        self.tramos.clear();
        self.espera.clear();
        self.k = 0;
    }

    pub fn ver_marcas(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (self.marca.clone(), self.f.clone(), self.s.clone())
    }

    /// La intención i, estando en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, v: usize, i: usize, c: usize, peso: f64) -> bool {
        self.registro.push((i, c, self.s.iter().copied().fold(0.0, f64::max)));
        let n = self.n;
        let mio = self.p(v, i, c).ln();
        for j in (0..n).filter(|&j| j != i) {
            let d = peso * (self.p(v, j, c).ln() - mio);
            self.s[i * n + j] = (self.s[i * n + j] + d).max(0.0);
            // desde que b empezó a parecerse a i, cuánto dice i que sigue siendo i y no b
            self.sigue[j * n + i] -= d;
        }
        for j in (0..n).filter(|&j| j != i && self.s[i * n + j] == 0.0) {
            self.sigue[i * n + j] = 0.0;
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
        self.espera.push_back((v, i, c));
        if self.espera.len() > VEINTE {
            let (v, i, c) = self.espera.pop_front().unwrap();
            let e = self.efectos;
            self.total += 1.0;
            for (vistos, f, a) in [(&mut self.vistos, &mut self.f, i), (&mut self.vistos_en, &mut self.f_en, v * n + i)] {
                vistos[a] += 1.0;
                let r = (1.0 / VEINTE as f64).max(1.0 / vistos[a]);
                for (k, f) in f[a * e..(a + 1) * e].iter_mut().enumerate() {
                    *f += r * ((k == c) as u8 as f64 - *f);
                }
            }
        }
        self.contados >= 10 && self.reasignar(i)
    }

    /// Si el acto de i hace ahora lo de j, j se hace con ese acto. Lo que hacía i lo hará el que quede sin dueño, siguiendo la cadena; si ese
    /// sigue haciendo lo suyo, nadie hace lo de i y no hay nada que cambiar.
    fn reasignar(&mut self, i: usize) -> bool {
        let n = self.n;
        let alarma = (VEINTE as f64 * self.total).ln();
        let duda = (VEINTE as f64).ln();
        let como = |b: usize, piso: f64| {
            let j = (0..n).filter(|&j| j != b).max_by(|&x, &y| self.s[b * n + x].total_cmp(&self.s[b * n + y]))?;
            (self.s[b * n + j] > piso.max(2.0 * self.marca[b * n + j])).then_some(j)
        };
        let Some(mut j) = como(i, alarma) else { return false };
        let mut ciclo = vec![i];
        while j != i {
            if ciclo.contains(&j) {
                return false;
            }
            ciclo.push(j);
            match como(j, duda) {
                Some(k) => j = k,
                None if self.sigue[ciclo[ciclo.len() - 2] * n + j] > duda => return false,
                None => break,
            }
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
