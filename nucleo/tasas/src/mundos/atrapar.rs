//! Atrapar, el Catch de bsuite (`mundo/atrapar.py`).

use super::{Economia, Episodio, Mundo};
use crate::azar::Azar;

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
    /// Cada cuántos pasos de la caída el viento corre la paleta una columna a la izquierda (0: nunca).
    #[serde(default)]
    pub viento: usize,
}

const FILAS: usize = 10;
const COLS: usize = 5;
pub const LINEAS: usize = 3 * COLS - 1;
/// Desde qué línea se dibuja la posición de la paleta.
pub const CUERPO: usize = 2 * COLS - 1;

#[derive(Clone)]
pub struct Atrapar {
    pub(crate) c: Conf,
    pub(crate) eco: Economia,
    pub(crate) rng: Azar,
    pub(crate) fila: usize,
    pub(crate) col: usize,
    pub(crate) paleta: usize,
    /// Cuántas columnas mueve cada acto.
    pub salto: usize,
    /// Se ve lo mismo y gana quien termina a dos columnas o más: hay que apartarse.
    pub esquiva: bool,
    pub t: u64,
    pub(crate) t0: u64,
    pub e: f64,
    pub gasto: f64,
    pub nuevo: bool,
    pub fin: bool,
    /// 1 atrapó, -1 erró, en el paso en que termina la caída.
    pub r: f64,
    pub episodios: Vec<Episodio>,
}

impl Atrapar {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let mut rng = Azar::nuevo(&[semilla, 9191]);
        let col = rng.entero(COLS);
        Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng,
            fila: 0,
            col,
            paleta: COLS / 2,
            salto: 1,
            esquiva: false,
            t: 0,
            t0: 0,
            e: c.e0,
            gasto: 0.0,
            nuevo: true,
            fin: false,
            r: 0.0,
            episodios: Vec::with_capacity(16384),
            c,
        }
    }
}

impl Atrapar {
    pub fn alineada(&self) -> bool {
        self.col == self.paleta
    }

    /// El lado y la distancia de la pelota en cuatro grupos, como el símbolo de Pong; nada si está alineada o recién aparece.
    pub fn lado(&self) -> Option<usize> {
        if self.nuevo {
            return None;
        }
        match self.col as i64 - self.paleta as i64 {
            0 => None,
            r if r < -1 => Some(0),
            -1 => Some(1),
            1 => Some(2),
            _ => Some(3),
        }
    }
}

impl Mundo for Atrapar {
    fn n_sentidos(&self) -> usize {
        LINEAS + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        (!self.nuevo).then(|| match self.col.cmp(&self.paleta) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        })
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        x[self.col + COLS - 1 - self.paleta] = (1 + self.fila) as f64 / FILAS as f64;
        x[2 * COLS - 1 + self.paleta] = 1.0;
        if previa >= 0 {
            x[LINEAS + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        self.t += 1;
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        let sopla = usize::from(self.c.viento > 0 && (self.fila + 1) % self.c.viento == 0);
        self.paleta = (self.paleta + self.salto * accion).saturating_sub(self.salto + sopla).min(COLS - 1);
        self.fila += 1;
        self.fin = self.fila == FILAS - 1;
        self.r = 0.0;
        if self.fin {
            let gana = if self.esquiva { self.paleta.abs_diff(self.col) >= 2 } else { self.paleta == self.col };
            self.r = if gana { 1.0 } else { -1.0 };
            self.e += if self.r > 0.0 { self.c.pago_acierto } else { -self.c.costo_error };
        }
        self.e = self.e.min(self.eco.e_max);
        self.nuevo = self.fin;
        if self.fin {
            self.episodios.push((self.t0, self.t, self.r, self.t - self.t0, true));
            self.t0 = self.t;
            self.fila = 0;
            self.col = self.rng.entero(COLS);
            self.paleta = COLS / 2;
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
