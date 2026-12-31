//! ¿Lo que sé alcanza? (`mundo/suficiencia.py`): la prueba secuencial sobre los fallos, leída en la energía y el gasto propios.

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfSuficiencia {
    pub tasa: f64,
    pub razon: f64,
    pub alfa: f64,
    pub sequia: f64,
    pub tau_gasto: f64,
    pub alerta: bool,
}

impl Default for ConfSuficiencia {
    fn default() -> Self {
        Self { tasa: 0.05, razon: 10.0, alfa: 0.05, sequia: 2.0, tau_gasto: 1000.0, alerta: false }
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
    /// Lo que gastó en este paso, y si cobró.
    pub gasto_paso: f64,
    /// La reserva, y la que le alcanza; las pone la red.
    pub energia: f64,
    pub e_eq: f64,
    pub cobro: bool,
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
            gasto_paso: 0.0,
            energia: 0.0,
            e_eq: 1.0,
            cobro: false,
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
        (self.gasto_paso, self.cobro) = (gasto, ingreso > tol);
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
