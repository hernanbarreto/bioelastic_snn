//! Acrobot de Gymnasium (`mundo/acrobot.py`).

use std::f64::consts::PI;

use super::carro::{centros, semilla_entorno};
use super::{reparto, Economia, Episodio, Mundo};
use crate::azar::Azar;
use crate::mate::Funciones;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    pub limite: u64,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub pago_cima: f64,
    /// Quién más busca lo mismo: desde qué paso de la vida, y en cuántos pasos llega (0: nadie). El premio es del que llega primero; al segundo le queda
    /// `resto`. Rige lo que había al empezar el intento.
    #[serde(default)]
    pub rivales: Vec<(u64, u64)>,
    #[serde(default)]
    pub resto: f64,
}

const CAMPOS: usize = 11;
const LINEAS: usize = 4 * CAMPOS;
const VEL: [f64; 2] = [4.0 * PI, 9.0 * PI];

pub struct Acrobot {
    pub(crate) c: Conf,
    pub(crate) eco: Economia,
    pub(crate) rng: Azar,
    pub(crate) fx: Funciones,
    pub(crate) s: [f64; 4],
    pub t: u64,
    pub(crate) t_ep: u64,
    pub e: f64,
    pub gasto: f64,
    pub nuevo: bool,
    pub fin: bool,
    pub corte: bool,
    pub(crate) ep: (u64, f64, u64),
    pub episodios: Vec<Episodio>,
    /// Lo gastado hasta el final de cada intento.
    pub gastado: Vec<f64>,
    /// En una carrera de dos redes: si la otra todavía no llegó en este intento.
    pub primero: Option<bool>,
    pub(crate) centros: [f64; CAMPOS],
}

/// Las ecuaciones del libro, con brazos y masas de 1 y centros a 0.5.
fn derivada(fx: &Funciones, s: &[f64; 4], a: f64) -> [f64; 4] {
    let [t1, t2, d1t, d2t] = *s;
    let g = 9.8;
    let (c2, s2) = (fx.cos(t2), fx.sen(t2));
    let d1 = 0.25 + (1.25 + 1.0 * c2) + 1.0 + 1.0;
    let d2 = (0.25 + 0.5 * c2) + 1.0;
    let phi2 = 0.5 * g * fx.cos(t1 + t2 - PI / 2.0);
    let phi1 = -0.5 * fx.cuadrado(d2t) * s2 - 1.0 * d2t * d1t * s2 + 1.5 * g * fx.cos(t1 - PI / 2.0) + phi2;
    let dd2 = (a + d2 / d1 * phi1 - 0.5 * fx.cuadrado(d1t) * s2 - phi2) / (0.25 + 1.0 - fx.cuadrado(d2) / d1);
    let dd1 = -(d2 * dd2 + phi1) / d1;
    [d1t, d2t, dd1, dd2]
}

fn sumar(s: &[f64; 4], h: f64, k: &[f64; 4]) -> [f64; 4] {
    std::array::from_fn(|i| s[i] + h * k[i])
}

fn envolver(mut x: f64) -> f64 {
    let vuelta = PI - -PI;
    while x > PI {
        x -= vuelta;
    }
    while x < -PI {
        x += vuelta;
    }
    x
}

/// `x % 1.0` de NumPy.
fn modulo1(x: f64) -> f64 {
    let m = x % 1.0;
    if m < 0.0 {
        m + 1.0
    } else {
        m + 0.0
    }
}

impl Acrobot {
    pub fn nuevo(c: Conf, semilla: u64, fx: Funciones) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Azar::semilla(semilla_entorno(semilla, 8181)),
            fx,
            s: [0.0; 4],
            t: 0,
            t_ep: 0,
            e: c.e0,
            gasto: 0.0,
            nuevo: true,
            fin: false,
            corte: false,
            ep: (0, 0.0, 0),
            episodios: Vec::with_capacity(4096),
            gastado: Vec::new(),
            primero: None,
            centros: centros(),
            c,
        };
        m.reiniciar();
        m
    }

    /// Para el lote.
    pub(crate) fn estado(&self) -> [f64; 4] {
        self.s
    }
    pub(crate) fn poner(&mut self, s: &[f64; 12]) {
        self.s.copy_from_slice(&s[..4]);
    }
    pub(crate) fn ancho_de_sitio(&self) -> f64 {
        0.0
    }

    fn parte(&self) -> f64 {
        match self.primero {
            Some(si) => if si { 1.0 } else { self.c.resto },
            None => reparto(&self.c.rivales, self.c.resto, self.ep.0, self.t_ep),
        }
    }

    fn reiniciar(&mut self) {
        self.s = std::array::from_fn(|_| self.rng.uniforme(-0.1, 0.1) as f32 as f64);
    }

    fn dinamica(&mut self, torque: f64) -> bool {
        let dt = 0.2;
        let h = dt / 2.0;
        let y = self.s;
        let k1 = derivada(&self.fx, &y, torque);
        let k2 = derivada(&self.fx, &sumar(&y, h, &k1), torque);
        let k3 = derivada(&self.fx, &sumar(&y, h, &k2), torque);
        let k4 = derivada(&self.fx, &sumar(&y, dt, &k3), torque);
        let n: [f64; 4] = std::array::from_fn(|i| y[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        self.s = [envolver(n[0]), envolver(n[1]), n[2].max(-VEL[0]).min(VEL[0]), n[3].max(-VEL[1]).min(VEL[1])];
        -self.fx.cos(self.s[0]) - self.fx.cos(self.s[1] + self.s[0]) > 1.0
    }
}

impl Mundo for Acrobot {
    fn n_sentidos(&self) -> usize {
        LINEAS + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        (!self.nuevo).then(|| 2 * (self.s[2] >= 0.0) as usize + (self.s[0] >= 0.0) as usize)
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let n = CAMPOS as f64;
        for j in 0..2 {
            let u = modulo1(self.s[j] / (2.0 * PI));
            for (i, y) in x[j * CAMPOS..(j + 1) * CAMPOS].iter_mut().enumerate() {
                let d = (u - i as f64 / n).abs();
                let d = d.min(1.0 - d) * n;
                *y = -(d * d) / 2.0;
            }
            let w = ((self.s[2 + j] + VEL[j]) / (2.0 * VEL[j])).clamp(0.0, 1.0);
            for (y, c) in x[(2 + j) * CAMPOS..(3 + j) * CAMPOS].iter_mut().zip(&self.centros) {
                let d = (w - c) * (n - 1.0);
                *y = -(d * d) / 2.0;
            }
        }
        self.fx.exp(&mut x[..LINEAS]);
        if previa >= 0 {
            x[LINEAS + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        self.fin = self.dinamica(accion as f64 - 1.0);
        self.t += 1;
        self.t_ep += 1;
        self.corte = !self.fin && self.t_ep >= self.c.limite;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e = (self.e - g + if self.fin { self.c.pago_cima * self.parte() } else { 0.0 }).min(self.eco.e_max);
        self.ep.1 -= 1.0;
        self.ep.2 += 1;
        self.nuevo = self.fin || self.corte;
        if self.nuevo {
            self.episodios.push((self.ep.0, self.t, self.ep.1, self.ep.2, self.fin));
            self.gastado.push(self.gasto);
            self.ep = (self.t, 0.0, 0);
            self.reiniciar();
            self.t_ep = 0;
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
