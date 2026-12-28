//! ¿Lo que sé alcanza? (`mundo/suficiencia.py`): la prueba secuencial sobre los fallos, leída en la energía y el gasto propios.

use std::collections::VecDeque;

use crate::blas::sdot;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfSuficiencia {
    pub tasa: f64,
    pub razon: f64,
    pub alfa: f64,
    pub sequia: f64,
    pub tau_gasto: f64,
    pub alerta: bool,
    /// Fallar al anticipar también despierta: "siempre", o "sin_pago", solo donde no hay energía que contar.
    pub despierta: Option<String>,
}

impl Default for ConfSuficiencia {
    fn default() -> Self {
        Self { tasa: 0.05, razon: 10.0, alfa: 0.05, sequia: 2.0, tau_gasto: 1000.0, alerta: false, despierta: None }
    }
}

const CADA: u64 = 100;
const ESPERA: usize = 10;

/// El error de anticipación contra su propia variación (Sorpresa). Una por rama.
#[derive(Clone)]
pub struct Sorpresa {
    a: f64,
    media: f64,
    desvio: f64,
    t: u64,
    n: usize,
    /// En el paso anterior no aprendía.
    quieta: bool,
    pub s: f64,
    tramo: f64,
    marca: f64,
    /// Los tramos que todavía no cuentan, para que el cambio no se compare consigo mismo.
    cola: VecDeque<f64>,
    /// Lo que ve desde que empezó a sorprenderse.
    visto: Vec<f64>,
    van: u64,
}

impl Sorpresa {
    pub fn nueva(lineas: usize) -> Self {
        Self { a: 1.0 / 1000.0, media: 0.0, desvio: 0.0, t: 0, n: 0, quieta: false, s: 0.0, tramo: 0.0, marca: 0.0, cola: VecDeque::with_capacity(ESPERA + 1), visto: vec![0.0; lineas], van: 0 }
    }

    /// x: lo que ve, o nada si ahora no puede despertar y no hace falta. quieta: en reposo, sin aprender ni practicar. Devuelve las sinapsis que cuesta.
    pub fn paso(&mut self, err: f64, x: Option<&[f32]>, quieta: bool) -> f64 {
        self.t += 1;
        if quieta && !self.quieta {
            // lo suyo es lo de los últimos tramos, y no lo de mientras aprendía
            self.marca = self.cola.iter().fold(self.tramo.max(0.0), |m, v| m.max(*v));
            self.s = 0.0;
            self.tramo = 0.0;
            self.cola.clear();
        }
        self.quieta = quieta;
        let madura = self.n >= ESPERA;
        let s = if self.t > CADA { (self.s + (err - self.media - self.desvio)).max(0.0) } else { 0.0 };
        let x = x.filter(|_| s > 0.0);
        if let Some(x) = x {
            self.van += 1;
            let norma = (sdot(x, x).sqrt() as f64).max(1e-9) as f32;
            let van = self.van as f64;
            for (v, x) in self.visto.iter_mut().zip(x) {
                *v += ((*x / norma) as f64 - *v) / van;
            }
        } else {
            self.van = 0;
        }
        self.s = s;
        self.tramo = self.tramo.max(s);
        if !quieta || !madura || s <= self.marca {
            // lo que se sale de lo suyo no cambia lo que es suyo
            let a = self.a.max(1.0 / self.t as f64);
            self.desvio += a * ((err - self.media).abs() - self.desvio);
            self.media += a * (err - self.media);
        }
        if self.t % CADA == 0 {
            self.cola.push_back(self.tramo);
            self.tramo = s;
            if self.cola.len() > ESPERA {
                let v = self.cola.pop_front().unwrap();
                self.n += 1;
                if quieta {
                    self.marca = self.marca.max(v);
                }
            }
        }
        x.map_or(0.0, |x| x.iter().filter(|v| **v != 0.0).count() as f64)
    }

    pub fn avisa(&self) -> bool {
        self.quieta && self.n >= ESPERA && self.s > (2.0 * self.marca).max(1.0)
    }

    /// Ya despertó: la marca sube hasta ahí. Devuelve lo que se veía.
    pub fn avisada(&mut self) -> Vec<f64> {
        self.marca = self.marca.max(self.s);
        self.s = 0.0;
        self.tramo = 0.0;
        self.van = 0;
        self.cola.clear();
        self.visto.clone()
    }
}

#[derive(Clone)]
pub struct Suficiencia {
    pub golpe: f64,
    pub pend: f64,
    pub h: f64,
    sequia: f64,
    a_g: f64,
    alerta: bool,
    memoria: f64,
    pub gasto: f64,
    pub premio: f64,
    pub costo: f64,
    pub sin_cobrar: f64,
    pub m: f64,
    pub a: f64,
    pub cerrada: bool,
    pub fallo: bool,
    /// Lo que el mundo dio o quitó en este paso, sin lo que la red gastó.
    pub ingreso: f64,
    pub t: u64,
    pub fallos: u64,
    /// (paso, queda cerrada).
    pub cambios: Vec<(u64, bool)>,
}

impl Suficiencia {
    pub fn nueva(c: &ConfSuficiencia) -> Self {
        let golpe = c.razon.ln();
        let pend = c.tasa - c.tasa / c.razon;
        Self {
            golpe,
            pend,
            h: ((1.0 - c.alfa) / c.alfa).ln(),
            sequia: c.sequia,
            a_g: 1.0 / c.tau_gasto,
            alerta: c.alerta,
            memoria: 1.0 - pend / golpe,
            gasto: 0.0,
            premio: 0.0,
            costo: 0.0,
            sin_cobrar: 0.0,
            m: 0.0,
            a: 0.0,
            cerrada: false,
            fallo: false,
            ingreso: 0.0,
            t: 0,
            fallos: 0,
            cambios: Vec::with_capacity(256),
        }
    }

    pub fn oportunidad(&self) -> f64 {
        let s = if self.costo > 0.0 { self.costo } else { self.premio };
        if self.gasto > 0.0 {
            (s / self.gasto).max(1.0)
        } else {
            1.0
        }
    }

    /// Lo que ve la sorprende: deja el reposo sin haber fallado.
    pub fn abrir(&mut self) {
        self.cerrada = false;
        self.fallo = false;
        self.a = 0.0;
        self.m = 0.0;
        self.cambios.push((self.t, false));
    }

    /// En reposo, con la vigilancia desde cero.
    pub fn poner_cerrada(&mut self) {
        self.cerrada = true;
        self.a = 0.0;
        self.m = 0.0;
    }

    pub fn paso(&mut self, de: f64, gasto: f64, sorpresa: bool) -> bool {
        self.t += 1;
        self.gasto += self.a_g.max(1.0 / self.t as f64) * (gasto - self.gasto);
        let ingreso = de + gasto;
        self.ingreso = ingreso;
        let tol = 0.01 * gasto;
        self.sin_cobrar += gasto;
        let mut pierde = 0.0;
        if ingreso > tol {
            self.premio = ingreso.max(self.premio * self.memoria);
            self.sin_cobrar = 0.0;
        } else if ingreso < -tol {
            pierde = -ingreso;
            self.sin_cobrar = 0.0;
        } else if self.premio > 0.0 && self.sin_cobrar > self.sequia * self.premio.max(self.costo) {
            pierde = self.premio.max(self.costo);
            self.sin_cobrar = 0.0;
        }
        self.fallo = pierde > 0.0;
        if self.fallo {
            self.fallos += 1;
            self.costo = if self.costo == 0.0 { pierde } else { self.costo + 0.1 * (pierde - self.costo) };
        }
        if self.premio <= 0.0 {
            return false;
        }
        let x = (if self.fallo { self.golpe } else { 0.0 }) - self.pend / self.oportunidad();
        if self.cerrada {
            if self.alerta && sorpresa {
                self.a = self.a.max(0.5 * self.h);
            }
            self.a = (self.a + x).max(0.0);
            if self.a >= self.h {
                self.cerrada = false;
                self.m = 0.0;
                self.cambios.push((self.t, false));
            }
        } else {
            self.m = (self.m + x).min(0.0);
            if self.m <= -self.h {
                self.cerrada = true;
                self.a = 0.0;
                self.cambios.push((self.t, true));
            }
        }
        self.cerrada
    }
}
