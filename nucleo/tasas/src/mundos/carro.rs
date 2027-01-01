//! CartPole de Gymnasium (`mundo/carro.py`).

use super::{Economia, Episodio, Mundo};
use crate::azar::{Azar, SecuenciaSemilla};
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
    pub pago_paso: f64,
    pub costo_caida: f64,
}

const CAMPOS: usize = 11;
const RANGOS: [(f64, f64); 4] = [(-2.4, 2.4), (-3.0, 3.0), (-0.2095, 0.2095), (-3.5, 3.5)];
pub const LINEAS: usize = 4 * CAMPOS;

/// La semilla de un entorno de Gymnasium en los mundos: `SeedSequence([semilla, sal]).generate_state(1)[0]`.
pub fn semilla_entorno(semilla: u64, sal: u64) -> u64 {
    SecuenciaSemilla::nueva(&[semilla, sal]).estado32(1)[0] as u64
}

/// `np.linspace(0, 1, n)`.
pub fn centros<const N: usize>() -> [f64; N] {
    let paso = 1.0 / (N - 1) as f64;
    std::array::from_fn(|i| if i == N - 1 { 1.0 } else { i as f64 * paso })
}

#[derive(Clone)]
pub struct Carro {
    pub(crate) c: Conf,
    pub(crate) eco: Economia,
    pub(crate) rng: Azar,
    pub(crate) fx: Funciones,
    pub(crate) s: [f64; 4],
    /// Lo que se ve: el estado redondeado a f32, como lo entrega Gymnasium.
    pub obs: [f64; 4],
    pub fuerza: f64,
    pub t: u64,
    pub(crate) t_ep: u64,
    pub e: f64,
    pub gasto: f64,
    pub nuevo: bool,
    pub fin: bool,
    pub corte: bool,
    pub(crate) ep: (u64, f64, u64),
    pub episodios: Vec<Episodio>,
    pub finales: Vec<[f64; 4]>,
    pub(crate) centros: [f64; CAMPOS],
    pub(crate) sig2: f64,
}

impl Carro {
    pub fn nuevo(c: Conf, semilla: u64, fx: Funciones) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Azar::semilla(semilla_entorno(semilla, 7272)),
            fx,
            s: [0.0; 4],
            obs: [0.0; 4],
            fuerza: 10.0,
            t: 0,
            t_ep: 0,
            e: c.e0,
            gasto: 0.0,
            nuevo: true,
            fin: false,
            corte: false,
            ep: (0, 0.0, 0),
            episodios: Vec::with_capacity(8192),
            finales: Vec::new(),
            centros: centros(),
            sig2: 2.0 * cuadrado(1.0 / (CAMPOS - 1) as f64),
            c,
        };
        m.reiniciar();
        m
    }

    fn reiniciar(&mut self) {
        self.s = std::array::from_fn(|_| self.rng.uniforme(-0.05, 0.05));
        self.mirar();
    }

    /// Para el lote: el estado y dos veces la varianza de un sitio.
    pub(crate) fn estado(&self) -> [f64; 4] {
        self.s
    }
    pub(crate) fn poner(&mut self, s: &[f64; 12]) {
        self.s.copy_from_slice(&s[..4]);
    }
    pub(crate) fn ancho_de_sitio(&self) -> f64 {
        self.sig2
    }

    pub(crate) fn mirar(&mut self) {
        self.obs = self.s.map(|v| v as f32 as f64);
    }

    fn dinamica(&mut self, derecha: bool) -> bool {
        let [x, xp, th, thp] = self.s;
        let (g, mp) = (9.8, 0.1);
        let total = mp + 1.0;
        let largo = 0.5;
        let ml = mp * largo;
        let f = if derecha { self.fuerza } else { -self.fuerza };
        let (cos, sen) = (self.fx.cos(th), self.fx.sen(th));
        let temp = (f + ml * (thp * thp) * sen) / total;
        let thpp = (g * sen - cos * temp) / (largo * (4.0 / 3.0 - mp * (cos * cos) / total));
        let xpp = temp - ml * thpp * cos / total;
        let tau = 0.02;
        self.s = [x + tau * xp, xp + tau * xpp, th + tau * thp, thp + tau * thpp];
        let lim = 12.0 * 2.0 * std::f64::consts::PI / 360.0;
        !(-2.4..=2.4).contains(&self.s[0]) || !(-lim..=lim).contains(&self.s[2])
    }
}

impl Mundo for Carro {
    fn n_sentidos(&self) -> usize {
        LINEAS + 2
    }
    fn n_actos(&self) -> usize {
        2
    }
    fn simbolo(&mut self) -> Option<usize> {
        (!self.nuevo).then(|| 2 * (self.obs[3] >= 0.0) as usize + (self.obs[2] >= 0.0) as usize)
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        for ((v, (a, b)), f) in self.obs.iter().zip(RANGOS).zip(x.chunks_exact_mut(CAMPOS)) {
            let u = ((v - a) / (b - a)).clamp(0.0, 1.0);
            for (y, c) in f.iter_mut().zip(&self.centros) {
                *y = -((u - c) * (u - c)) / self.sig2;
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
        self.fin = self.dinamica(accion == 1);
        self.mirar();
        self.t += 1;
        self.t_ep += 1;
        self.corte = !self.fin && self.t_ep >= self.c.limite;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        self.e += if self.fin { -self.c.costo_caida } else { self.c.pago_paso };
        self.e = self.e.min(self.eco.e_max);
        self.ep.1 += 1.0;
        self.ep.2 += 1;
        self.nuevo = self.fin || self.corte;
        if self.nuevo {
            self.episodios.push((self.ep.0, self.t, self.ep.1, self.ep.2, self.fin));
            self.finales.push(self.s);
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
