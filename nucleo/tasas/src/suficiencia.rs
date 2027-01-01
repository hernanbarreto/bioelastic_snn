//! ¿Lo que sé alcanza? (`mundo/suficiencia.py`): la prueba secuencial sobre los fallos, leída en la energía y el gasto propios.

use crate::ramas::evidencia;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfSuficiencia {
    pub tasa: f64,
    pub razon: f64,
    pub alfa: f64,
    pub sequia: f64,
    pub tau_gasto: f64,
    pub alerta: bool,
    /// Candidatas (suficiencia.py, su propio nivel).
    #[serde(default)]
    pub propio: bool,
    #[serde(default)]
    pub cae: bool,
    #[serde(default)]
    pub perdona: bool,
    #[serde(default)]
    pub examina: bool,
    #[serde(default)]
    pub cobra: bool,
    #[serde(default)]
    pub azarosa: bool,
    #[serde(default)]
    pub llena: bool,
    #[serde(default)]
    pub descansa: bool,
    #[serde(default)]
    pub mejorando: bool,
    #[serde(default)]
    pub ya: bool,
    #[serde(default)]
    pub cierra: bool,
    #[serde(default)]
    pub pobre: bool,
    #[serde(default)]
    pub vara: bool,
}

impl Default for ConfSuficiencia {
    fn default() -> Self {
        Self { tasa: 0.05, razon: 10.0, alfa: 0.05, sequia: 2.0, tau_gasto: 1000.0, alerta: false, propio: false, cae: false, perdona: false, examina: false, cobra: false, azarosa: false, llena: false, descansa: false, mejorando: false, ya: false, cierra: false, pobre: false, vara: false }
    }
}

#[derive(Clone)]
pub struct Suficiencia {
    pub golpe: f64,
    pub pend: f64,
    pub h: f64,
    pub propio: bool,
    /// Dejó de mejorar.
    pub quieto: bool,
    pub cae: bool,
    perdona: bool,
    examina: bool,
    cobra: bool,
    azarosa: bool,
    llena: bool,
    pub descansa: bool,
    mejorando: bool,
    ya: bool,
    cierra: bool,
    pobre: bool,
    /// Si todavía mejora, el examen se aprueba solo con lo que pide la vara de siempre.
    vara: bool,
    temprano: bool,
    /// El nivel más bajo de sus bloques, también viviendo a pérdida.
    mas_bajo: f64,
    /// Las oportunidades del último bloque entero.
    ult_n: f64,
    ref_g: f64,
    x_e: f64,
    /// Pasó el examen: en reposo hace lo que prefiere.
    pub serena: bool,
    pub examen: bool,
    en_examen: Option<u64>,
    /// (empieza, termina, aprobó): para diagnosticar.
    pub examenes: Vec<(u64, u64, bool)>,
    x_k: i64,
    x_n: f64,
    ref_n: f64,
    falta: i64,
    espera: i64,
    razon: f64,
    pub piso_nivel: f64,
    /// Los fallos por oportunidad que se espera de la rama abierta cuando sabe.
    pub nivel: f64,
    pub lleva: u64,
    b_k: u64,
    b_n: f64,
    b_e: Option<f64>,
    pub mejor: Option<f64>,
    c: f64,
    pub es_mejor: bool,
    pub cayo: bool,
    tope: f64,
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
    pub gasto_u: f64,
    pub mayor: f64,
    pub lleno: bool,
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
            propio: c.propio,
            quieto: false,
            cae: c.cae,
            perdona: c.perdona,
            examina: c.examina,
            cobra: c.cobra,
            azarosa: c.azarosa,
            llena: c.llena,
            descansa: c.descansa,
            mejorando: c.mejorando,
            ya: c.ya,
            cierra: c.cierra,
            pobre: c.pobre,
            vara: c.vara,
            temprano: false,
            mas_bajo: f64::INFINITY,
            ult_n: 0.0,
            ref_g: 0.0,
            x_e: 0.0,
            serena: false,
            examen: false,
            en_examen: None,
            examenes: Vec::new(),
            x_k: 0,
            x_n: 0.0,
            ref_n: 0.0,
            falta: 0,
            espera: 1,
            razon: c.razon,
            piso_nivel: c.tasa / c.razon,
            nivel: c.tasa / c.razon,
            lleva: 0,
            b_k: 0,
            b_n: 0.0,
            b_e: None,
            mejor: None,
            c: 0.0,
            es_mejor: false,
            cayo: false,
            tope: 0.0,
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
            gasto_u: 0.0,
            mayor: 0.0,
            lleno: false,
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

    /// Otra rama o una que vuelve a aprender: su nivel, desde cero.
    pub fn empezar(&mut self) {
        (self.b_k, self.b_n, self.b_e, self.mejor, self.c, self.lleva) = (0, 0.0, None, None, 0.0, 0);
        (self.es_mejor, self.cayo, self.quieto, self.examen) = (false, false, false, false);
        self.serena = false;
        self.mas_bajo = f64::INFINITY;
        (self.x_k, self.x_n, self.ref_n, self.falta, self.espera, self.ult_n) = (0, 0.0, 0.0, 0, 1, 0.0);
    }

    /// Mientras aprende: el nivel de cada bloque de fallos.
    fn bloque(&mut self, u: f64, de: f64, e: f64) {
        if self.examen {
            self.x_n += u;
            self.x_k += self.fallo as i64;
            return;
        }
        self.b_n += u;
        if let (true, Some(m)) = (self.cae, self.mejor) {
            self.c = (self.c + if self.fallo { self.golpe } else { 0.0 } - m * (self.razon - 1.0) * u).max(0.0);
            self.lleva += self.fallo as u64;
            self.cayo = self.c >= self.h + (self.lleva as f64).ln_1p();
        }
        if !self.fallo {
            if self.ya && self.falta <= 0 && self.ult_n > 0.0 && (self.pobre || e >= 0.99 * self.tope) && evidencia(self.razon as i64, self.ult_n, self.b_k as i64, self.b_n) >= 20f64.ln() {
                (self.examen, self.x_k, self.x_n, self.ref_n) = (true, 0, 0.0, self.ult_n);
                (self.ref_g, self.x_e) = (0.0, e);
                self.temprano = self.vara && !self.quieto;
            }
            return;
        }
        let antes = e - de;
        let Some(e0) = self.b_e else {
            (self.b_e, self.b_n) = (Some(antes), 0.0);
            return;
        };
        self.b_k += 1;
        if (self.b_k as f64) < self.razon {
            return;
        }
        let n = self.b_n;
        let nivel = self.piso_nivel.max(self.b_k as f64 / self.b_n.max(1e-9));
        let vive = antes >= e0 || antes >= 0.99 * self.tope;
        let mejora = self.mejor.is_none_or(|m| nivel < m);
        let gana = (antes - e0) / n.max(1e-9);
        (self.b_k, self.b_n, self.b_e) = (0, 0.0, Some(antes));
        if vive && mejora {
            (self.mejor, self.es_mejor, self.cayo, self.c, self.lleva) = (Some(nivel), true, false, 0.0, 0);
        }
        self.quieto = self.quieto || vive && !mejora;
        self.ult_n = n;
        let menos = self.mas_bajo.is_finite() && nivel < self.mas_bajo;
        self.mas_bajo = self.mas_bajo.min(nivel);
        if self.examina && (self.quieto || self.mejorando) && (if self.llena { antes >= 0.99 * self.tope } else { vive } || self.pobre && menos) {
            self.falta -= 1;
            if self.falta < 0 {
                (self.examen, self.x_k, self.x_n, self.ref_n) = (true, 0, 0.0, n);
                (self.ref_g, self.x_e) = (gana, antes);
                self.temprano = self.vara && !self.quieto;
            }
        }
    }

    /// Durante el examen: ¿ya demostró que sin azar falla mucho menos?
    fn aprobo(&mut self, e: f64) -> bool {
        if !self.temprano
            && evidencia(self.razon as i64, self.ref_n, self.x_k, self.x_n) >= 20f64.ln()
            && (!self.cobra || e >= 0.99 * self.tope || (e - self.x_e) / self.x_n >= self.ref_g)
        {
            return true;
        }
        // ya no puede pasar
        if !self.temprano && self.x_n >= self.ref_n || evidencia(self.razon as i64, self.ref_n, self.x_k, self.ref_n) < 20f64.ln() {
            (self.examen, self.falta, self.espera) = (false, self.espera, 2 * self.espera);
            (self.b_k, self.b_n, self.b_e, self.ult_n) = (0, 0.0, None, 0.0);
        }
        false
    }

    /// En reposo, con la vigilancia desde cero.
    pub fn poner_cerrada(&mut self) {
        self.cerrada = true;
        self.a = 0.0;
        self.m = 0.0;
    }

    pub fn paso(&mut self, de: f64, gasto: f64, sorpresa: bool, e: f64, desobedecio: bool) -> bool {
        if let (false, Some(t)) = (self.examen, self.en_examen) {
            self.examenes.push((t, self.t, self.cerrada && self.serena));
            self.en_examen = None;
        } else if self.examen && self.en_examen.is_none() {
            self.en_examen = Some(self.t);
        }
        self.t += 1;
        (self.es_mejor, self.cayo) = (false, false);
        self.gasto += self.a_g.max(1.0 / self.t as f64) * (gasto - self.gasto);
        let ingreso = de + gasto;
        self.ingreso = ingreso;
        self.gasto_u = gasto;
        self.lleno = self.tope > 0.0 && e >= self.tope;
        let tol = 0.01 * gasto;
        self.sin_cobrar += gasto;
        let mut pierde = 0.0;
        if ingreso > tol {
            self.mayor = self.mayor.max(ingreso);
            self.premio = if e >= self.tope && crate::rev::llave("pre") { ingreso.max(self.premio) } else { ingreso.max(self.premio * self.memoria) };
            self.sin_cobrar = 0.0;
        } else if ingreso < -tol {
            pierde = -ingreso;
            self.sin_cobrar = 0.0;
        } else if self.premio > 0.0 && self.sin_cobrar > self.sequia * self.premio.max(self.costo) {
            pierde = self.premio.max(self.costo);
            crate::rev::mas(if self.premio < 0.5 * self.mayor { "sequía con el premio achicado" } else { "sequía" }, 1.0);
            if self.cerrada { crate::rev::mas("sequía en reposo", 1.0); crate::rev::mas("premio sobre el mayor, en esas", self.premio / self.mayor); }
            self.sin_cobrar = 0.0;
        }
        self.fallo = pierde > 0.0;
        if self.fallo {
            self.fallos += 1;
            self.costo = if self.costo == 0.0 { pierde } else { self.costo + 0.1 * (pierde - self.costo) };
        }
        self.tope = self.tope.max(e);
        if self.premio <= 0.0 {
            return false;
        }
        let cuenta = self.fallo && !(self.perdona && desobedecio);
        let u = 1.0 / self.oportunidad();
        let golpe = if cuenta { self.golpe } else { 0.0 };
        let (mut x, mut h) = (golpe - self.pend / self.oportunidad(), self.h);
        if self.cerrada && self.nivel > self.piso_nivel {
            self.lleva += cuenta as u64;
            x = golpe - self.nivel * (self.razon - 1.0) * u;
            h = self.h + (self.lleva as f64).ln_1p();
        }
        if self.examen && self.cerrada {
            crate::rev::mas(if self.serena { "examen sobre una serena" } else { "examen sobre una que no es serena" }, 1.0);
        }
        if self.examen && !self.cerrada {
            crate::rev::mas("en examen", 1.0);
        }
        let mut aprobo = false;
        if !self.cerrada && (self.propio || self.cae || self.examina) {
            self.bloque(u, de, e);
            aprobo = self.examen && self.aprobo(e);
        }
        if self.cerrada {
            if self.alerta && sorpresa {
                self.a = self.a.max(0.5 * self.h);
            }
            self.a = (self.a + x).max(0.0);
            if self.a >= h {
                self.cerrada = false;
                self.m = 0.0;
                self.cambios.push((self.t, false));
            }
        } else {
            self.m = (self.m + x).min(0.0);
            if self.m <= -self.h || aprobo {
                aprobo = aprobo || self.cierra && self.examen;
                self.nivel = if aprobo { self.piso_nivel.max(self.x_k as f64 / self.x_n) } else { self.piso_nivel };
                (self.serena, self.examen) = (aprobo && !self.azarosa, false);
                self.lleva = 0;
                self.cerrada = true;
                self.a = 0.0;
                self.cambios.push((self.t, true));
            }
        }
        self.cerrada
    }
}
