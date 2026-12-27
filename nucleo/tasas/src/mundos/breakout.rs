//! Breakout de MinAtar (`mundo/breakout.py`): el juego de Young y Tian (2019), sin cambios, con la economía de energía de los demás.
//! Las reglas siguen el código de MinAtar, con licencia GPL (ver LICENCIAS.md).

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
/// La pelota va en diagonal: 0 arriba a la izquierda, y después en el sentido del reloj.
const ESPEJO_X: [usize; 4] = [1, 0, 3, 2];
const ESPEJO_Y: [usize; 4] = [3, 2, 1, 0];
const VUELVE: [usize; 4] = [2, 3, 0, 1];

pub struct Breakout {
    c: Conf,
    eco: Economia,
    rng: Antiguo,
    ultima: usize,
    x: i64,
    y: i64,
    antes: (i64, i64),
    dir: usize,
    paleta: i64,
    /// Las filas 1 a 3, un bit por columna.
    muro: [u16; 3],
    golpeando: bool,
    pub t: u64,
    pub e: f64,
    pub gasto: f64,
    nuevo: bool,
    ep: (u64, f64, u64),
    ep_golpes: u64,
    ep_muros: u64,
    pub episodios: Vec<Episodio>,
    /// Golpes de paleta y muros limpiados de cada episodio.
    pub maestria: Vec<(u64, u64)>,
    pub golpes: u64,
    pub ladrillos_arriba: u64,
    pub limpiezas: u64,
}

impl Breakout {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Antiguo::semilla(SecuenciaSemilla::nueva(&[semilla, 5150]).estado32(1)[0]),
            ultima: 1,
            x: 0,
            y: 0,
            antes: (0, 0),
            dir: 0,
            paleta: 4,
            muro: [0; 3],
            golpeando: false,
            t: 0,
            e: c.e0,
            gasto: 0.0,
            nuevo: true,
            ep: (0, 0.0, 0),
            ep_golpes: 0,
            ep_muros: 0,
            episodios: Vec::with_capacity(8192),
            maestria: Vec::with_capacity(8192),
            golpes: 0,
            ladrillos_arriba: 0,
            limpiezas: 0,
            c,
        };
        m.reiniciar();
        m
    }

    fn reiniciar(&mut self) {
        (self.x, self.dir) = if self.rng.moneda() { (9, 3) } else { (0, 2) };
        self.y = 3;
        self.antes = (self.x, self.y);
        self.paleta = 4;
        self.muro = [0x3ff; 3];
        self.golpeando = false;
    }

    fn quedan(&self) -> u32 {
        self.muro.iter().map(|f| f.count_ones()).sum()
    }

    /// Un paso del juego, con las reglas de MinAtar: (ladrillos rotos, terminó).
    fn mover(&mut self, a: usize) -> (u64, bool) {
        self.paleta = (self.paleta + a as i64 - 1).clamp(0, 9);
        self.antes = (self.x, self.y);
        let (mut x, mut y) = (self.x + if matches!(self.dir, 0 | 3) { -1 } else { 1 }, self.y + if self.dir < 2 { -1 } else { 1 });
        let (mut rotos, mut toca, mut fin) = (0, false, false);
        if !(0..=9).contains(&x) {
            x = x.clamp(0, 9);
            self.dir = ESPEJO_X[self.dir];
        }
        if y < 0 {
            y = 0;
            self.dir = ESPEJO_Y[self.dir];
        } else if (1..=3).contains(&y) && self.muro[y as usize - 1] >> x & 1 == 1 {
            toca = true;
            if !self.golpeando {
                rotos = 1;
                self.golpeando = true;
                self.muro[y as usize - 1] &= !(1 << x);
                y = self.antes.1;
                self.dir = ESPEJO_Y[self.dir];
            }
        } else if y == 9 {
            if self.quedan() == 0 {
                self.muro = [0x3ff; 3];
            }
            if self.x == self.paleta {
                self.dir = ESPEJO_Y[self.dir];
                y = self.antes.1;
            } else if x == self.paleta {
                self.dir = VUELVE[self.dir];
                y = self.antes.1;
            } else {
                fin = true;
            }
        }
        if !toca {
            self.golpeando = false;
        }
        (self.x, self.y) = (x, y);
        (rotos, fin)
    }

    fn desplazamiento(&self) -> (i64, i64) {
        ((self.x - self.antes.0).signum(), (self.y - self.antes.1).signum())
    }
}

impl Mundo for Breakout {
    fn n_sentidos(&self) -> usize {
        REL + 3 * N + 6 + N + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        let (dx, dy) = self.desplazamiento();
        (!self.nuevo && dx != 0 && dy != 0).then_some(match (dx < 0, dy < 0) {
            (true, true) => 0,
            (false, true) => 1,
            (false, false) => 2,
            (true, false) => 3,
        })
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        x[(self.x - self.paleta + 9) as usize] = 0.1 + 0.9 * self.y as f64 / 9.0;
        let mut k = REL;
        x[k + self.y as usize] = 1.0;
        x[k + N + self.x as usize] = 1.0;
        x[k + 2 * N + self.paleta as usize] = 1.0;
        k += 3 * N;
        if !self.nuevo {
            let (dx, dy) = self.desplazamiento();
            x[k + (dx + 1) as usize] = 1.0;
            x[k + 3 + (dy + 1) as usize] = 1.0;
        }
        k += 6;
        for j in 0..N {
            x[k + j] = self.muro.iter().map(|f| f >> j & 1).sum::<u16>() as f64 / 3.0;
        }
        if previa >= 0 {
            x[k + N + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        let (y0, bajaba, quedaban) = (self.y, self.dir >= 2, self.quedan() as u64);
        let a = if self.rng.uniforme01() < self.c.pegajosa { self.ultima } else { accion };
        self.ultima = a;
        let (rotos, fin) = self.mover(a);
        // los contadores de la maestría no cambian el juego
        let golpe = !fin && y0 == 8 && bajaba && self.dir < 2;
        let limpio = quedaban > 0 && rotos > 0 && quedaban == rotos;
        self.golpes += golpe as u64;
        self.ladrillos_arriba += if bajaba { rotos } else { 0 };
        self.limpiezas += limpio as u64;
        self.ep_golpes += golpe as u64;
        self.ep_muros += limpio as u64;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        self.e += self.c.pago_ladrillo * rotos as f64;
        if fin {
            self.e -= self.c.costo_perdida;
        }
        self.e = self.e.min(self.eco.e_max);
        self.t += 1;
        self.ep.1 += rotos as f64;
        self.ep.2 += 1;
        self.nuevo = fin;
        if fin {
            self.episodios.push((self.ep.0, self.t, self.ep.1, self.ep.2, true));
            self.maestria.push((self.ep_golpes, self.ep_muros));
            self.ep = (self.t, 0.0, 0);
            (self.ep_golpes, self.ep_muros) = (0, 0);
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
