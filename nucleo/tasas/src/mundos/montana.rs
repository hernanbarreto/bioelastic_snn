//! MountainCar de Gymnasium (`mundo/montana.py`).

use super::carro::{centros, semilla_entorno};
use super::{reparto, Economia, Episodio, Mundo};
use crate::azar::Azar;
use crate::mate::{cuadrado, Funciones};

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
    pub moldeado: f64,
    /// El tiempo partido en k: el camino a la cima lleva k veces más pasos.
    #[serde(default = "uno")]
    pub lentitud: u64,
    /// Quién más busca lo mismo: desde qué paso de la vida, y en cuántos pasos llega (0: nadie). El premio es del que llega primero; al segundo le queda
    /// `resto`. Rige lo que había al empezar el intento.
    #[serde(default)]
    pub rivales: Vec<(u64, u64)>,
    #[serde(default)]
    pub resto: f64,
}

fn uno() -> u64 {
    1
}

const K: usize = 9;
pub const LINEAS: usize = K * K;
const GRAVEDAD: f64 = 0.0025;

fn potencial(fx: &Funciones, x: f64, v: f64) -> f64 {
    let (min, meta) = (-GRAVEDAD / 3.0, GRAVEDAD * fx.sen(3.0f64 * 0.5) / 3.0);
    (GRAVEDAD * fx.sen(3.0 * x) / 3.0 + 0.5 * v * v - min) / (meta - min)
}

pub struct Montana {
    pub(crate) c: Conf,
    pub(crate) eco: Economia,
    pub(crate) rng: Azar,
    pub(crate) fx: Funciones,
    pub(crate) s: (f64, f64),
    pub x: f64,
    pub v: f64,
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
    pub(crate) centros: [f64; K],
    pub(crate) sig2: f64,
}

impl Montana {
    pub fn nueva(c: Conf, semilla: u64, fx: Funciones) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Azar::semilla(semilla_entorno(semilla, 6060)),
            fx,
            s: (0.0, 0.0),
            x: 0.0,
            v: 0.0,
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
            sig2: 2.0 * cuadrado(1.0 / (K - 1) as f64),
            c,
        };
        m.reiniciar();
        m
    }

    fn parte(&self) -> f64 {
        match self.primero {
            Some(si) => if si { 1.0 } else { self.c.resto },
            None => reparto(&self.c.rivales, self.c.resto, self.ep.0, self.t_ep),
        }
    }

    fn reiniciar(&mut self) {
        self.s = (self.rng.uniforme(-0.6, -0.4), 0.0);
        self.mirar();
    }

    /// Para el lote: el estado y dos veces la varianza de un sitio.
    pub(crate) fn estado(&self) -> [f64; 2] {
        [self.s.0, self.s.1]
    }
    pub(crate) fn poner(&mut self, s: &[f64; 12]) {
        self.s = (s[0], s[1]);
    }
    pub(crate) fn ancho_de_sitio(&self) -> f64 {
        self.sig2
    }

    pub(crate) fn mirar(&mut self) {
        self.x = self.s.0 as f32 as f64;
        self.v = self.s.1 as f32 as f64;
    }
}

impl Mundo for Montana {
    fn n_sentidos(&self) -> usize {
        LINEAS + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        (!self.nuevo).then(|| 2 * (self.v >= 0.0) as usize + (self.x >= -std::f64::consts::PI / 6.0) as usize)
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let u = (self.x - -1.2) / (0.6 - -1.2);
        let w = (self.v + 0.07) / (2.0 * 0.07);
        let mut g = [0.0; 2 * K];
        for (i, c) in self.centros.iter().enumerate() {
            g[i] = -((u - c) * (u - c)) / self.sig2;
            g[K + i] = -((w - c) * (w - c)) / self.sig2;
        }
        self.fx.exp(&mut g);
        for (a, f) in g[..K].iter().zip(x.chunks_exact_mut(K)) {
            for (y, b) in f.iter_mut().zip(&g[K..]) {
                *y = a * b;
            }
        }
        if previa >= 0 {
            x[LINEAS + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        let (mut p, mut v) = self.s;
        let k = self.c.lentitud as f64;
        v += ((accion as f64 - 1.0) * 0.001 + self.fx.cos(3.0 * p) * (-GRAVEDAD)) / k;
        v = v.clamp(-0.07, 0.07);
        p += v / k;
        p = p.clamp(-1.2, 0.6);
        if p == -1.2 && v < 0.0 {
            v = 0.0;
        }
        self.fin = p >= 0.5 && v >= 0.0;
        self.s = (p, v);
        let antes = (self.x, self.v);
        self.mirar();
        self.t += 1;
        self.t_ep += 1;
        self.corte = !self.fin && self.t_ep >= self.c.limite * self.c.lentitud;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        if self.fin {
            self.e += self.c.pago_cima * k * self.parte();
        }
        self.e = self.e.min(self.eco.e_max);
        self.ep.1 -= 1.0;
        self.ep.2 += 1;
        if self.c.moldeado != 0.0 {
            let d = potencial(&self.fx, self.x, self.v) - potencial(&self.fx, antes.0, antes.1);
            self.e = (self.e + self.c.moldeado * d).min(self.eco.e_max);
        }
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
