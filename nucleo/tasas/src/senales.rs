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

/// El resultado del propio desafío como premio, aparte del hambre (`mundo/senales.py`, Logro).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfLogro {
    pub piso: f64,
    pub contra: f64,
    pub alfa: f64,
    pub sequia: f64,
    pub olvido: f64,
    /// Al cobrar, premia haber tardado menos que lo habitual.
    pub prisa: f64,
}

impl Default for ConfLogro {
    fn default() -> Self {
        Self { piso: 0.0, contra: 0.0, alfa: 0.05, sequia: 2.0, olvido: 0.02, prisa: 0.0 }
    }
}

#[derive(Clone)]
pub struct Logro {
    c: ConfLogro,
    precios: [f64; 3],
    memoria: f64,
    e_previa: Option<f64>,
    tope: f64,
    premio: f64,
    costo: f64,
    sin_cobrar: f64,
    pub m: f64,
    t: u64,
    tarda: f64,
}

impl Logro {
    pub fn nuevo(c: &ConfLogro, precios: [f64; 3]) -> Self {
        Self { c: c.clone(), precios, memoria: 1.0 - c.olvido, e_previa: None, tope: 0.0, premio: 0.0, costo: 0.0, sin_cobrar: 0.0, m: 0.0, t: 0, tarda: 0.0 }
    }

    /// El premio de este paso: el del impulso, `r`, y el del resultado. `gastado`: los spikes y las sinapsis del paso anterior.
    pub fn paso(&mut self, e: f64, gastado: (f64, f64), mut r: f64) -> f64 {
        let Some(antes) = self.e_previa.replace(e) else {
            self.tope = e;
            return r;
        };
        let [b, s, y] = self.precios;
        let gasto = b + s * gastado.0 + y * gastado.1;
        let ingreso = e - antes + gasto;
        let tol = 0.01 * gasto;
        self.sin_cobrar += gasto;
        let mut u = 0.0;
        let mut evento = false;
        if ingreso > tol {
            let lleno = e >= self.tope;
            let cobro = if lleno { ingreso.max(self.premio) } else { ingreso };
            self.premio = if lleno { cobro } else { ingreso.max(self.premio * self.memoria) };
            self.sin_cobrar = 0.0;
            (u, evento) = (cobro / self.premio.max(self.costo), true);
        } else if ingreso < -tol {
            self.costo = if self.costo == 0.0 { -ingreso } else { self.costo + 0.1 * (-ingreso - self.costo) };
            self.sin_cobrar = 0.0;
            (u, evento) = ((ingreso / self.premio.max(self.costo)).max(-1.0), true);
        } else if self.premio > 0.0 && self.sin_cobrar > self.c.sequia * self.premio.max(self.costo) {
            self.sin_cobrar = 0.0;
            evento = true;
        }
        self.tope = self.tope.max(e);
        if u > 0.0 {
            r = r.max(self.c.piso * u);
        }
        if evento && self.c.contra > 0.0 {
            r += self.c.contra * (u - self.m);
            self.m += self.c.alfa * (u - self.m);
        }
        self.t += 1;
        if evento && self.c.prisa > 0.0 {
            if u > 0.0 {
                let t = self.t as f64;
                if self.tarda > 0.0 {
                    r += self.c.prisa * ((self.tarda - t) / self.tarda).clamp(-1.0, 1.0);
                    self.tarda += self.c.alfa * (t - self.tarda);
                } else {
                    self.tarda = t;
                }
            }
            self.t = 0;
        }
        r
    }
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
