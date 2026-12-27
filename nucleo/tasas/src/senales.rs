//! Señales internas (`mundo/senales.py`): el impulso de energía y la emoción, que dan la recompensa, la temperatura y la ganancia.

use crate::cerebro::Genes;
use crate::mate::Funciones;

/// El impulso D(H) de Keramati y Gutkin sobre energía, memoria ocupada y corrupción.
pub fn impulso(g: &Genes, fx: &Funciones, e: f64, ocupacion: f64, c: f64) -> f64 {
    let s = fx.elevar((g.E_eq - e).abs(), g.imp_n)
        + g.w_memoria * fx.elevar((ocupacion - g.M_eq).max(0.0), g.imp_n)
        + g.w_corrupcion * fx.elevar(c.abs(), g.imp_n);
    fx.elevar(s, 1.0 / g.imp_m)
}

/// Valencia y activación, lentas; con tendencia > 0, la temperatura lee la caída de la utilidad y no su nivel.
#[derive(Clone)]
pub struct Emocion {
    pub v: f64,
    pub a: f64,
    tendencia: f64,
    v_lento: f64,
}

impl Emocion {
    pub fn nueva(tendencia: f64) -> Self {
        Self { v: 0.0, a: 0.0, tendencia, v_lento: 0.0 }
    }

    pub fn paso(&mut self, g: &Genes, fx: &Funciones, r: f64, excitacion: f64) {
        let u = fx.tanh1(r);
        self.v += (u - self.v) / g.tau_valencia;
        self.a += (excitacion.min(5.0) - self.a) / g.tau_activacion;
        if self.tendencia > 0.0 {
            self.v_lento += (u - self.v_lento) / self.tendencia;
        }
    }

    pub fn temperatura(&self, g: &Genes, fx: &Funciones) -> f64 {
        let caida = if self.tendencia > 0.0 { (self.v_lento - self.v).max(0.0) } else { (-self.v).max(0.0) };
        (g.temperatura * fx.exp1(g.k_temp_valencia * caida * 5.0 - g.k_temp_activacion * self.a)).clamp(0.05, 3.0)
    }

    pub fn ganancia(&self, g: &Genes) -> f64 {
        1.0 + g.k_plast_activacion * self.a
    }

    pub fn umbral(&self, fx: &Funciones, base: f64) -> f64 {
        base * fx.exp1(-self.a)
    }
}
