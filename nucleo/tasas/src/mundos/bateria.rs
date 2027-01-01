//! La batería: cargar, esperar o descargar cada media hora con precios reales (`mundo/bateria.py`). Lo que se ve en cada media hora, salvo la carga, llega
//! ya calculado de Python: así hay un solo lugar donde se decide qué se sabe y cuándo.

use super::{Economia, Episodio, Mundo};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    /// Por media hora, las líneas encendidas sin la de la carga. Una más que las que se juegan: la última se mira y no se decide.
    pub vista: Vec<Vec<usize>>,
    pub simbolo: Vec<usize>,
    pub precio: Vec<f64>,
    pub habitual: Vec<f64>,
    pub desde_carga: usize,
    pub n_ojo: usize,
    pub niveles: usize,
    pub mwh: f64,
    pub dia: u64,
    pub rinde: f64,
    pub cambio: f64,
    pub bocado: f64,
    pub cuenta: String,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
}

#[derive(Clone)]
pub struct Bateria {
    eco: Economia,
    margen: bool,
    carga: usize,
    costo: f64,
    del_dia: f64,
    t: u64,
    e: f64,
    /// La energía con la otra cuenta, para los diagnósticos «premio» y «fallos».
    otra: f64,
    gasto: f64,
    pub actos: String,
    episodios: Vec<Episodio>,
    c: Conf,
}

impl Bateria {
    pub fn nueva(c: Conf) -> Self {
        Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            margen: c.cuenta == "margen",
            carga: 0,
            costo: 0.0,
            del_dia: 0.0,
            t: 0,
            e: c.e0,
            otra: c.e0,
            gasto: 0.0,
            actos: String::with_capacity(c.precio.len()),
            episodios: Vec::with_capacity(c.precio.len() / c.dia as usize + 1),
            c,
        }
    }
    fn i(&self) -> usize {
        (self.t as usize).min(self.c.vista.len() - 1)
    }
}

impl Mundo for Bateria {
    fn n_sentidos(&self) -> usize {
        self.c.n_ojo + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        Some(self.c.simbolo[self.i()])
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        for &l in &self.c.vista[self.i()] {
            x[l] = 1.0;
        }
        x[self.c.desde_carga + self.carga] = 1.0;
        if previa >= 0 {
            x[self.c.n_ojo + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn energias(&self) -> (f64, f64) {
        match self.c.cuenta.as_str() {
            "premio" => (self.otra, self.e),
            "fallos" => (self.e, self.otra),
            _ => (self.e, self.e),
        }
    }
    fn paso(&mut self, a: usize, spikes: f64, sinapsis: f64) {
        let t = self.t as usize;
        let (p, u) = (self.c.precio[t], self.c.cambio / self.c.habitual[t]);
        let (mut plata, mut gana, mut neta) = (0.0, 0.0, 0.0);
        if a == 2 && self.carga < self.c.niveles {
            plata = -p * self.c.mwh / self.c.rinde;
            self.costo += -plata;
            self.carga += 1;
            gana = if self.margen { 0.0 } else { plata };
        } else if a == 0 && self.carga > 0 {
            plata = p * self.c.mwh;
            let parte = self.costo / self.carga as f64;
            self.costo -= parte;
            self.carga -= 1;
            gana = if self.margen { plata - parte } else { plata };
            neta = plata - parte;
        }
        let r = (gana * u).max(-self.c.bocado).min(self.c.bocado);
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e = (self.e - g + r).min(self.eco.e_max);
        self.otra = (self.otra - g + (neta * u).max(-self.c.bocado).min(self.c.bocado)).min(self.eco.e_max);
        self.del_dia += plata;
        self.actos.push((b'0' + a as u8) as char);
        self.t += 1;
        if self.t % self.c.dia == 0 {
            self.episodios.push((self.t - self.c.dia, self.t, self.del_dia, self.c.dia, true));
            self.del_dia = 0.0;
        }
    }
    fn t(&self) -> u64 {
        self.t
    }
    fn gasto(&self) -> f64 {
        self.gasto
    }
    fn vivo(&self) -> bool {
        (self.t as usize) < self.c.precio.len()
    }
    fn episodios(&self) -> &[Episodio] {
        &self.episodios
    }
}
