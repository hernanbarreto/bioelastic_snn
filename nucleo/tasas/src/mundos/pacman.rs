//! Laberinto con perseguidores (`mundo/pacman.py`): comer todas las bolitas sin que lo atrapen. Mapas, reglas y dibujo propios.

use std::collections::VecDeque;

use super::{Economia, Episodio, Mundo};
use crate::azar::Azar;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    pub mapa: Vec<String>,
    pub conductas: Vec<String>,
    pub torpeza: f64,
    pub descansa: u64,
    pub salida: u64,
    pub susto: u64,
    pub espera: u64,
    pub lejos: usize,
    pub limite: u64,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub pago_bolita: f64,
    pub pago_presa: f64,
    pub costo_atrapado: f64,
}

const PASOS: [(i32, i32); 5] = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)];
const CONTRARIO: [usize; 5] = [0, 2, 1, 4, 3];
const CERCA: usize = 4;
const ADELANTE: usize = 4;
const VENTANA: i32 = 2;

#[derive(Clone, Copy, PartialEq)]
enum Conducta {
    Sigue,
    Corta,
    Cuida,
    Vaga,
}

#[derive(Clone)]
struct Perseguidor {
    conducta: Conducta,
    donde: usize,
    casa: usize,
    /// El último paso; 0, quieto.
    hacia: usize,
    /// El último rumbo, para no volver sobre sus pasos.
    viene: usize,
    asustado: bool,
    sale: u64,
}

#[derive(Clone)]
pub struct Pacman {
    c: Conf,
    eco: Economia,
    rng: Azar,
    filas: i32,
    columnas: i32,
    celdas: Vec<(i32, i32)>,
    /// La celda en cada lugar del mapa; pared: `usize::MAX`.
    ide: Vec<usize>,
    va: Vec<[usize; 5]>,
    dist: Vec<Vec<usize>>,
    con_pastillas: bool,
    nacen: Vec<usize>,
    lejos: Vec<usize>,
    origen: usize,
    todas: [Vec<bool>; 2],
    /// Bolitas y pastillas que quedan.
    quedan: [Vec<bool>; 2],
    k: u64,
    cuerpo: usize,
    rumbo: usize,
    miedo: u64,
    p: Vec<Perseguidor>,
    nuevo: bool,
    comidas: f64,
    t0: u64,
    pub t: u64,
    pub e: f64,
    pub gasto: f64,
    pub episodios: Vec<Episodio>,
}

const PARED: usize = usize::MAX;

impl Pacman {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let mapa: Vec<Vec<char>> = c.mapa.iter().map(|f| f.chars().collect()).collect();
        let (filas, columnas) = (mapa.len() as i32, mapa[0].len() as i32);
        let (mut celdas, mut ide) = (Vec::new(), vec![PARED; (filas * columnas) as usize]);
        for f in 0..filas {
            for q in 0..columnas {
                if mapa[f as usize][q as usize] != '#' {
                    ide[(f * columnas + q) as usize] = celdas.len();
                    celdas.push((f, q));
                }
            }
        }
        let lugar = |f: i32, q: i32| if (0..filas).contains(&f) && (0..columnas).contains(&q) { ide[(f * columnas + q) as usize] } else { PARED };
        let va: Vec<[usize; 5]> = celdas.iter().map(|(f, q)| PASOS.map(|(df, dq)| lugar(f + df, q + dq))).collect();
        let n = celdas.len();
        let dist: Vec<Vec<usize>> = (0..n)
            .map(|i| {
                let (mut d, mut cola) = (vec![PARED; n], VecDeque::from([i]));
                d[i] = 0;
                while let Some(u) = cola.pop_front() {
                    for v in va[u][1..].iter().filter(|v| **v != PARED) {
                        if d[*v] == PARED {
                            d[*v] = d[u] + 1;
                            cola.push_back(*v);
                        }
                    }
                }
                d
            })
            .collect();
        let hay = |s: char| celdas.iter().map(|(f, q)| mapa[*f as usize][*q as usize] == s).collect::<Vec<bool>>();
        let cuales = |s: char| hay(s).iter().enumerate().filter(|x| *x.1).map(|x| x.0).collect::<Vec<usize>>();
        let origen = cuales('C')[0];
        let todas = [hay('.'), hay('o')];
        let p = c
            .conductas
            .iter()
            .map(|q| Perseguidor {
                conducta: match q.as_str() {
                    "sigue" => Conducta::Sigue,
                    "corta" => Conducta::Corta,
                    "cuida" => Conducta::Cuida,
                    _ => Conducta::Vaga,
                },
                donde: 0,
                casa: 0,
                hacia: 0,
                viene: 0,
                asustado: false,
                sale: 0,
            })
            .collect();
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Azar::nuevo(&[semilla, 4343]),
            filas,
            columnas,
            con_pastillas: todas[1].iter().any(|x| *x),
            nacen: cuales('P'),
            lejos: (0..n).filter(|i| dist[origen][*i] >= c.lejos).collect(),
            origen,
            quedan: todas.clone(),
            todas,
            k: 0,
            cuerpo: origen,
            rumbo: 0,
            miedo: 0,
            p,
            nuevo: true,
            comidas: 0.0,
            t0: 0,
            t: 0,
            e: c.e0,
            gasto: 0.0,
            episodios: Vec::with_capacity(8192),
            celdas,
            ide,
            va,
            dist,
            c,
        };
        m.nacer();
        m
    }

    fn nacer(&mut self) {
        (self.k, self.cuerpo, self.rumbo, self.miedo, self.comidas) = (0, self.origen, 0, 0, 0.0);
        self.quedan = self.todas.clone();
        for (i, p) in self.p.iter_mut().enumerate() {
            p.donde = if self.nacen.is_empty() { self.lejos[self.rng.entero(self.lejos.len())] } else { self.nacen[i] };
            (p.casa, p.hacia, p.viene, p.asustado, p.sale) = (p.donde, 0, 0, false, i as u64 * self.c.salida);
        }
    }

    fn meta(&self, i: usize) -> usize {
        match self.p[i].conducta {
            Conducta::Corta => {
                let mut q = self.cuerpo;
                for _ in 0..ADELANTE {
                    let s = self.va[q][self.rumbo];
                    if s == PARED {
                        break;
                    }
                    q = s;
                }
                q
            }
            Conducta::Cuida if self.dist[self.p[i].donde][self.cuerpo] > CERCA => {
                (0..self.celdas.len()).filter(|b| self.quedan[0][*b]).min_by_key(|b| (self.dist[self.cuerpo][*b], *b)).unwrap_or(self.cuerpo)
            }
            _ => self.cuerpo,
        }
    }

    fn mover(&mut self, i: usize) {
        self.p[i].hacia = 0;
        let p = &self.p[i];
        let d = self.c.descansa;
        if self.k <= p.sale || (p.asustado && self.k % 2 == 1) || (d > 0 && (self.k + i as u64) % d == 0) {
            return;
        }
        let (u, vuelta) = (p.donde, CONTRARIO[p.viene]);
        let mut op: Vec<usize> = (1..5).filter(|a| self.va[u][*a] != PARED && *a != vuelta).collect();
        if op.is_empty() {
            op.push(vuelta);
        }
        let a = if p.conducta == Conducta::Vaga || self.rng.uniforme01() < self.c.torpeza {
            op[self.rng.entero(op.len())]
        } else if p.asustado {
            *op.iter().max_by_key(|a| (self.dist[self.va[u][**a]][self.cuerpo], -(**a as i64))).unwrap()
        } else {
            let m = self.meta(i);
            *op.iter().min_by_key(|a| (self.dist[self.va[u][**a]][m], **a)).unwrap()
        };
        let p = &mut self.p[i];
        (p.donde, p.hacia, p.viene) = (self.va[u][a], a, a);
    }

    /// ¿Lo atraparon? Al asustado lo atrapa él, y cobra.
    fn choque(&mut self, cobra: &mut f64) -> bool {
        for p in &mut self.p {
            if p.donde == self.cuerpo {
                if !p.asustado {
                    return true;
                }
                *cobra += self.c.pago_presa;
                (p.donde, p.hacia, p.viene, p.asustado, p.sale) = (p.casa, 0, 0, false, self.k + self.c.espera);
            }
        }
        false
    }

    fn hay(&self, q: usize, f: i32, c: i32) -> bool {
        (0..self.filas).contains(&f) && (0..self.columnas).contains(&c) && {
            let i = self.ide[(f * self.columnas + c) as usize];
            i != PARED && self.quedan[q][i]
        }
    }
}

impl Mundo for Pacman {
    fn n_sentidos(&self) -> usize {
        let (l, p) = ((self.filas + self.columnas) as usize, self.con_pastillas as usize);
        let v = (2 * VENTANA + 1) as usize;
        l + self.p.len() * (2 * l + 2 + p) + 8 + (v * v - 1) * (1 + p) + 4 + 5
    }
    fn n_actos(&self) -> usize {
        5
    }
    fn simbolo(&mut self) -> Option<usize> {
        let (f0, c0) = self.celdas[self.cuerpo];
        let p = self.p.iter().min_by_key(|p| (self.celdas[p.donde].0 - f0).abs() + (self.celdas[p.donde].1 - c0).abs())?;
        if self.nuevo { None } else { p.hacia.checked_sub(1) }
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let (f0, c0) = self.celdas[self.cuerpo];
        let (nf, nc) = (self.filas, self.columnas);
        x[c0 as usize] = 1.0;
        x[(nc + f0) as usize] = 1.0;
        let mut k = (nc + nf) as usize;
        for p in &self.p {
            let (f, c) = self.celdas[p.donde];
            x[k + (c - c0 + nc - 1) as usize] = 1.0;
            x[k + (2 * nc - 1 + f - f0 + nf - 1) as usize] = 1.0;
            k += (2 * (nc + nf) - 2) as usize;
            if p.hacia > 0 {
                x[k + p.hacia - 1] = 1.0;
            }
            k += 4;
            if self.con_pastillas {
                x[k] = p.asustado as u8 as f64;
                k += 1;
            }
        }
        for df in -1..=1 {
            for dc in -1..=1 {
                if df != 0 || dc != 0 {
                    let (f, c) = (f0 + df, c0 + dc);
                    let libre = (0..nf).contains(&f) && (0..nc).contains(&c) && self.ide[(f * nc + c) as usize] != PARED;
                    x[k] = !libre as u8 as f64;
                    k += 1;
                }
            }
        }
        for q in 0..1 + self.con_pastillas as usize {
            for df in -VENTANA..=VENTANA {
                for dc in -VENTANA..=VENTANA {
                    if df != 0 || dc != 0 {
                        x[k] = self.hay(q, f0 + df, c0 + dc) as u8 as f64;
                        k += 1;
                    }
                }
            }
        }
        let (mut lado, mut n) = ([0u32; 4], 0u32);
        for (i, (f, c)) in self.celdas.iter().enumerate() {
            if self.quedan[0][i] {
                n += 1;
                for (l, si) in lado.iter_mut().zip([*c < c0, *c > c0, *f < f0, *f > f0]) {
                    *l += si as u32;
                }
            }
        }
        for l in lado {
            x[k] = if n > 0 { l as f64 / n as f64 } else { 0.0 };
            k += 1;
        }
        if previa >= 0 {
            x[k + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, a: usize, spikes: f64, sinapsis: f64) {
        self.t += 1;
        self.k += 1;
        let mut cobra = 0.0;
        let v = self.va[self.cuerpo][a];
        if a > 0 && v != PARED {
            (self.cuerpo, self.rumbo) = (v, a);
        }
        let mut mal = self.choque(&mut cobra);
        if !mal {
            if self.quedan[0][self.cuerpo] {
                self.quedan[0][self.cuerpo] = false;
                self.comidas += 1.0;
                cobra += self.c.pago_bolita;
            } else if self.quedan[1][self.cuerpo] {
                self.quedan[1][self.cuerpo] = false;
                self.miedo = self.c.susto + 1;
                self.p.iter_mut().for_each(|p| (p.asustado, p.viene) = (true, 0));
            }
            if self.quedan[0].iter().any(|b| *b) {
                for i in 0..self.p.len() {
                    self.mover(i);
                    mal = self.choque(&mut cobra);
                    if mal {
                        break;
                    }
                }
            }
        }
        if self.miedo > 0 {
            self.miedo -= 1;
            if self.miedo == 0 {
                self.p.iter_mut().for_each(|p| p.asustado = false);
            }
        }
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e = (self.e - g + cobra - if mal { self.c.costo_atrapado } else { 0.0 }).min(self.eco.e_max);
        let fin = mal || !self.quedan[0].iter().any(|b| *b);
        self.nuevo = fin || self.k >= self.c.limite;
        if self.nuevo {
            self.episodios.push((self.t0, self.t, self.comidas, self.k, fin));
            self.t0 = self.t;
            self.nacer();
        }
    }
    fn t(&self) -> u64 {
        self.t
    }
    fn gasto(&self) -> f64 {
        self.gasto
    }
    fn episodios(&self) -> &[Episodio] {
        &self.episodios
    }
    /// `Regla` de pacman.py: no quedar a menos de 3 del que persigue, y si no, ir a la bolita más cercana.
    fn maestro(&self) -> Option<Vec<bool>> {
        let v = self.va[self.cuerpo].map(|q| {
            if q == PARED {
                return i64::MIN;
            }
            let otro = self.p.iter().map(|p| self.dist[q][p.donde]).min().unwrap_or(9) as i64;
            let bolita = (0..self.celdas.len()).filter(|b| self.quedan[0][*b]).map(|b| self.dist[q][b]).min().unwrap_or(0) as i64;
            -100 * (3 - otro).max(0) - bolita
        });
        let m = *v.iter().max().unwrap();
        Some(v.iter().map(|x| *x == m).collect())
    }
}
