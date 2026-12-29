//! Buscar: llevar el cuerpo hasta un blanco en una grilla de dos dimensiones, con cinco actos (`mundo/buscar.py`, con los dos ejes en juego). Con
//! `luego`, a esa altura de la vida sigue en otro mundo igual, dibujado en otras líneas, con la energía que traía.

use super::{Economia, Episodio, Mundo};
use crate::azar::Azar;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    pub largo: u64,
    pub deriva: f64,
    #[serde(rename = "E0")]
    pub e0: f64,
    /// La primera línea del dibujo.
    #[serde(default)]
    pub desde: usize,
    /// La semilla del mundo; sin ella, la de la vida.
    #[serde(default)]
    pub semilla: Option<u64>,
    /// (paso, primera línea, semilla del mundo)
    #[serde(default)]
    pub luego: Option<(u64, usize, u64)>,
}

const L: usize = 5;
const OJO: usize = 90;
const EJE: usize = 3 * L - 1;
const PAGA: f64 = 0.05;
const CUESTA: f64 = 0.1;

pub struct Buscar {
    c: Conf,
    eco: Economia,
    rng: Azar,
    k: u64,
    cuerpo: [usize; 2],
    blanco: [usize; 2],
    pub t: u64,
    t0: u64,
    pub e: f64,
    pub gasto: f64,
    pub episodios: Vec<Episodio>,
}

impl Buscar {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let mut m = Self {
            eco: Economia { basal: 0.0004, por_spike: 1.0e-6, por_sinapsis: 4.0e-8, e_max: 0.7 },
            rng: Azar::nuevo(&[c.semilla.unwrap_or(semilla), 4242]),
            k: 0,
            cuerpo: [L / 2; 2],
            blanco: [L / 2; 2],
            t: 0,
            t0: 0,
            e: c.e0,
            gasto: 0.0,
            episodios: Vec::with_capacity(8192),
            c,
        };
        m.otro();
        m
    }

    fn otro(&mut self) {
        self.k = 0;
        self.cuerpo = [L / 2; 2];
        self.blanco = [self.rng.entero(L), 0];
        self.blanco[1] = self.rng.entero(L);
    }
}

fn mover(x: usize, adelante: bool) -> usize {
    if adelante { (x + 1).min(L - 1) } else { x.saturating_sub(1) }
}

impl Mundo for Buscar {
    fn n_sentidos(&self) -> usize {
        OJO + 5
    }
    fn n_actos(&self) -> usize {
        5
    }
    fn simbolo(&mut self) -> Option<usize> {
        None
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        for e in 0..2 {
            let i = self.c.desde + e * EJE;
            x[i + self.blanco[e] + L - 1 - self.cuerpo[e]] = 1.0;
            x[i + 2 * L - 1 + self.cuerpo[e]] = 1.0;
        }
        if previa >= 0 {
            x[OJO + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, a: usize, spikes: f64, sinapsis: f64) {
        self.t += 1;
        self.k += 1;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        if a > 0 {
            let e = (a - 1) / 2;
            self.cuerpo[e] = mover(self.cuerpo[e], (a - 1) % 2 == 1);
        }
        if self.k >= self.c.largo {
            for e in 0..2 {
                let paga = if self.cuerpo[e] == self.blanco[e] { PAGA } else { -CUESTA };
                self.e += paga / 2.0;
            }
            let r = if self.cuerpo == self.blanco { 1.0 } else { -1.0 };
            self.episodios.push((self.t0, self.t, r, self.t - self.t0, true));
            self.t0 = self.t;
            self.otro();
        } else if self.c.deriva > 0.0 && self.rng.uniforme01() < self.c.deriva {
            let e = self.rng.entero(2);
            self.blanco[e] = mover(self.blanco[e], self.rng.uniforme01() < 0.5);
        }
        self.e = self.e.min(self.eco.e_max);
        if let Some((_, desde, semilla)) = self.c.luego.filter(|l| l.0 == self.t) {
            (self.c.desde, self.rng, self.t0) = (desde, Azar::nuevo(&[semilla, 4242]), self.t);
            self.otro();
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
