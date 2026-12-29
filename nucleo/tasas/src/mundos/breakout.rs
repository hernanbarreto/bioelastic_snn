//! Breakout de MinAtar (`mundo/breakout.py` y el paquete minatar 1.0.15; Young y Tian 2019, GPL-3.0: acá están las reglas, escritas de nuevo).

use super::{Economia, Episodio, Mundo};
use crate::azar::{Antiguo, SecuenciaSemilla};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    pub pegajosa: f64,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub pago_ladrillo: f64,
    pub costo_perdida: f64,
}

const N: usize = 10;
const REL: usize = 2 * N - 1;
const ESPEJO_X: [u8; 4] = [1, 0, 3, 2];
const ESPEJO_Y: [u8; 4] = [3, 2, 1, 0];
const VUELTA: [u8; 4] = [2, 3, 0, 1];

#[derive(Clone)]
pub struct Breakout {
    c: Conf,
    eco: Economia,
    rng: Antiguo,
    x: i32,
    y: i32,
    antes: (i32, i32),
    /// 0 arriba-izquierda, 1 arriba-derecha, 2 abajo-derecha, 3 abajo-izquierda.
    dir: u8,
    paleta: i32,
    muro: [[bool; N]; N],
    toco: bool,
    /// El último acto que se hizo: con probabilidad `pegajosa` se repite.
    ultimo: usize,
    pub t: u64,
    pub e: f64,
    pub gasto: f64,
    pub nuevo: bool,
    /// La pelota llegó al piso en el último paso.
    pub fin: bool,
    /// Ladrillos rotos en el último paso.
    pub r: f64,
    ep: (u64, f64, u64),
    pub episodios: Vec<Episodio>,
}

impl Breakout {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Antiguo::semilla(SecuenciaSemilla::nueva(&[semilla, 5150]).estado32(1)[0]),
            x: 0,
            y: 0,
            antes: (0, 0),
            dir: 0,
            paleta: 0,
            muro: [[false; N]; N],
            toco: false,
            ultimo: 1,
            t: 0,
            e: c.e0,
            gasto: 0.0,
            nuevo: true,
            fin: false,
            r: 0.0,
            ep: (0, 0.0, 0),
            episodios: Vec::with_capacity(8192),
            c,
        };
        m.reiniciar();
        m
    }

    fn levantar(&mut self) {
        self.muro[1..4].iter_mut().for_each(|f| f.fill(true));
    }

    fn reiniciar(&mut self) {
        self.y = 3;
        (self.x, self.dir) = if self.rng.moneda() { (9, 3) } else { (0, 2) };
        self.paleta = 4;
        self.muro = [[false; N]; N];
        self.levantar();
        self.toco = false;
        self.antes = (self.x, self.y);
    }

    /// Un paso de la pelota: (ladrillos rotos, llegó al piso).
    fn mover(&mut self, acto: usize) -> (f64, bool) {
        self.paleta = (self.paleta + acto as i32 - 1).clamp(0, 9);
        self.antes = (self.x, self.y);
        let mut x = self.x + if matches!(self.dir, 0 | 3) { -1 } else { 1 };
        let mut y = self.y + if self.dir < 2 { -1 } else { 1 };
        let (mut r, mut toca, mut fin) = (0.0, false, false);
        if !(0..=9).contains(&x) {
            x = x.clamp(0, 9);
            self.dir = ESPEJO_X[self.dir as usize];
        }
        if y < 0 {
            y = 0;
            self.dir = ESPEJO_Y[self.dir as usize];
        } else if self.muro[y as usize][x as usize] {
            toca = true;
            if !self.toco {
                r = 1.0;
                self.toco = true;
                self.muro[y as usize][x as usize] = false;
                y = self.y;
                self.dir = ESPEJO_Y[self.dir as usize];
            }
        } else if y == 9 {
            if !self.muro.iter().flatten().any(|l| *l) {
                self.levantar();
            }
            if self.x == self.paleta {
                self.dir = ESPEJO_Y[self.dir as usize];
                y = self.y;
            } else if x == self.paleta {
                self.dir = VUELTA[self.dir as usize];
                y = self.y;
            } else {
                fin = true;
            }
        }
        if !toca {
            self.toco = false;
        }
        (self.x, self.y) = (x, y);
        (r, fin)
    }

    fn desplazamiento(&self) -> (i32, i32) {
        ((self.x - self.antes.0).signum(), (self.y - self.antes.1).signum())
    }
}

impl Mundo for Breakout {
    fn n_sentidos(&self) -> usize {
        REL + 4 * N + 6 + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        match self.desplazamiento() {
            _ if self.nuevo => None,
            (0, _) | (_, 0) => None,
            (dx, dy) => Some(if dy < 0 { (dx > 0) as usize } else { 2 + (dx < 0) as usize }),
        }
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let (bx, by, pos) = (self.x as usize, self.y as usize, self.paleta as usize);
        x[bx + N - 1 - pos] = 0.1 + 0.9 * by as f64 / 9.0;
        x[REL + by] = 1.0;
        x[REL + N + bx] = 1.0;
        x[REL + 2 * N + pos] = 1.0;
        let k = REL + 3 * N;
        if !self.nuevo {
            let (dx, dy) = self.desplazamiento();
            x[k + (dx + 1) as usize] = 1.0;
            x[k + 3 + (dy + 1) as usize] = 1.0;
        }
        for (i, y) in x[k + 6..k + 6 + N].iter_mut().enumerate() {
            *y = self.muro.iter().filter(|f| f[i]).count() as f64 / 3.0;
        }
        if previa >= 0 {
            x[k + 6 + N + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        if self.rng.uniforme01() >= self.c.pegajosa {
            self.ultimo = accion;
        }
        (self.r, self.fin) = self.mover(self.ultimo);
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        self.e += self.c.pago_ladrillo * self.r;
        if self.fin {
            self.e -= self.c.costo_perdida;
        }
        self.e = self.e.min(self.eco.e_max);
        self.t += 1;
        self.ep.1 += self.r;
        self.ep.2 += 1;
        self.nuevo = self.fin;
        if self.fin {
            self.episodios.push((self.ep.0, self.t, self.ep.1, self.ep.2, true));
            self.ep = (self.t, 0.0, 0);
            self.reiniciar();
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
}
