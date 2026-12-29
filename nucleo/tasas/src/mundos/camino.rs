//! El camino corto y el largo (`mundo/camino.py`).

use super::{Economia, Mundo};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub pago_acierto: f64,
    pub costo_error: f64,
}

const CORTO: i64 = 4;
const LARGO: i64 = 12;
const LIMITE: u64 = 24;
const CASILLAS: usize = 15;
/// Las casillas, y el corto abierto o cerrado.
pub const LINEAS: usize = CASILLAS + 2;

pub struct Camino {
    c: Conf,
    eco: Economia,
    pub cerrado: bool,
    /// Pasos desde A: negativo hacia el corto.
    lugar: i64,
    pub t: u64,
    t0: u64,
    pub e: f64,
    pub gasto: f64,
    nuevo: bool,
    /// 1 llegó, -1 no llegó, 0 sigue.
    pub r: f64,
    /// Por dónde terminó cada intento: c el corto, l el largo, x no llegó; y lo gastado hasta ahí.
    pub por: String,
    pub gastado: Vec<f64>,
}

impl Camino {
    pub fn nuevo(c: Conf, cerrado: bool) -> Self {
        let eco = Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max };
        Self { eco, cerrado, lugar: 0, t: 0, t0: 0, e: c.e0, gasto: 0.0, nuevo: true, r: 0.0, por: String::new(), gastado: Vec::new(), c }
    }
}

impl Mundo for Camino {
    fn n_sentidos(&self) -> usize {
        LINEAS + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        (!self.nuevo).then_some(match self.lugar {
            i64::MIN..=-1 => 0,
            0 => 1,
            x if x <= LARGO / 2 => 2,
            _ => 3,
        })
    }
    fn codificar(&mut self, _previa: i64, x: &mut [f64]) {
        x[(self.lugar + CORTO - 1) as usize] = 1.0;
        x[CASILLAS + self.cerrado as usize] = 1.0;
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        self.t += 1;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        let x = self.lugar;
        let mut y = x + accion as i64 - 1;
        // la pared, en la mitad del tramo corto
        if self.cerrado && x != y && x.min(y) == -CORTO / 2 - 1 {
            y = x;
        }
        self.r = if y == -CORTO || y == LARGO {
            1.0
        } else if self.t - self.t0 >= LIMITE {
            -1.0
        } else {
            0.0
        };
        if self.r != 0.0 {
            self.e += if self.r > 0.0 { self.c.pago_acierto } else { -self.c.costo_error };
            self.por.push(if self.r < 0.0 {
                'x'
            } else if y < 0 {
                'c'
            } else {
                'l'
            });
            self.gastado.push(self.gasto);
            self.t0 = self.t;
            y = 0;
        }
        self.e = self.e.min(self.eco.e_max);
        self.lugar = y;
        self.nuevo = self.r != 0.0;
    }
    fn t(&self) -> u64 {
        self.t
    }
    fn gasto(&self) -> f64 {
        self.gasto
    }
}
