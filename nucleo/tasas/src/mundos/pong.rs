//! Pong (`mundo/pong.py`): la sesión de DishBrain, la vida larga y el mundo que evoluciona.

use super::{Economia, Mundo};
use crate::azar::Azar;
use crate::mate::Funciones;

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    pub ancho: f64,
    pub alto: f64,
    pub paleta: f64,
    pub radio: f64,
    pub v_pelota: f64,
    pub v_paleta: f64,
    pub angulo_max: f64,
    pub giro_golpe: f64,
    pub pausa: i64,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub pago_golpe: f64,
    pub costo_error: f64,
    pub muerte: bool,
    pub sitios: usize,
    pub sitios_paleta: usize,
    pub evolucion_desde: i64,
    pub nivel_max: i64,
    #[serde(rename = "dv_nivel")]
    pub dv_nivel: f64,
    #[serde(rename = "dL_nivel")]
    pub dl_nivel: f64,
    pub paleta_min: f64,
    pub dominio_llegadas: usize,
    pub dominio_tasa: f64,
}

/// [inicio, fin, golpes, terminado].
pub type Peloteo = (u64, Option<u64>, u64, bool);

#[derive(Clone)]
pub struct Pong {
    pub c: Conf,
    pub(crate) eco: Economia,
    pub(crate) rng: Azar,
    pub(crate) fx: Funciones,
    pub t: u64,
    pub e: f64,
    pub vivo: bool,
    pub py: f64,
    pub bola: bool,
    pub bx: f64,
    pub by: f64,
    pub vx: f64,
    pub vy: f64,
    pub(crate) espera: i64,
    pub golpe: bool,
    pub error: bool,
    pub gasto: f64,
    pub nivel: i64,
    pub(crate) v_pel: f64,
    pub(crate) pal: f64,
    pub(crate) llegadas: usize,
    pub(crate) golpes: u64,
    pub peloteos: Vec<Peloteo>,
    /// (paso, golpe, nivel).
    pub eventos: Vec<(u64, u8, i64)>,
    pub cambios: Vec<(u64, i64)>,
    pub bloques_subida: Vec<u64>,
    pub(crate) previo: Vec<f64>,
    pub(crate) sitio_previo: Option<usize>,
}

fn radianes(g: f64) -> f64 {
    g * (std::f64::consts::PI / 180.0)
}

impl Pong {
    pub fn nuevo(c: Conf, semilla: u64, fx: Funciones) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Azar::nuevo(&[semilla, 7071]),
            fx,
            t: 0,
            e: c.e0,
            vivo: true,
            py: c.alto / 2.0,
            bola: false,
            bx: 0.0,
            by: 0.0,
            vx: 0.0,
            vy: 0.0,
            espera: 0,
            golpe: false,
            error: false,
            gasto: 0.0,
            nivel: 0,
            v_pel: c.v_pelota,
            pal: c.paleta,
            llegadas: 0,
            golpes: 0,
            peloteos: Vec::with_capacity(4096),
            eventos: Vec::with_capacity(8192),
            cambios: Vec::with_capacity(64),
            bloques_subida: Vec::with_capacity(64),
            previo: vec![0.0; c.sitios],
            sitio_previo: None,
            c,
        };
        m.sacar();
        m
    }

    fn sacar(&mut self) {
        let (r, c) = (self.c.radio, &self.c);
        self.bx = self.rng.uniforme(r, c.ancho / 2.0);
        self.by = self.rng.uniforme(r, c.alto - r);
        let th = radianes(self.rng.uniforme(-c.angulo_max, c.angulo_max));
        let sx = if self.rng.uniforme01() < 0.5 { 1.0 } else { -1.0 };
        self.vx = sx * self.v_pel * self.fx.cos(th);
        self.vy = self.v_pel * self.fx.sen(th);
        self.bola = true;
        self.peloteos.push((self.t, None, 0, false));
    }

    fn llegada(&mut self, golpe: bool) {
        self.eventos.push((self.t + 1, golpe as u8, self.nivel));
        let c = &self.c;
        if c.evolucion_desde <= 0 || (self.t as i64) + 1 < c.evolucion_desde || self.nivel >= c.nivel_max {
            return;
        }
        self.llegadas += 1;
        self.golpes += golpe as u64;
        if self.llegadas < c.dominio_llegadas {
            return;
        }
        let golpes = self.golpes;
        let domina = golpes as f64 / self.llegadas as f64 >= c.dominio_tasa;
        self.llegadas = 0;
        self.golpes = 0;
        if domina {
            self.bloques_subida.push(golpes);
            self.nivel += 1;
            let n = self.nivel as f64;
            let v = c.v_pelota * (1.0 + c.dv_nivel * n);
            let l = c.paleta_min.max(c.paleta - c.dl_nivel * n);
            let k = v / self.v_pel;
            self.vx *= k;
            self.vy *= k;
            self.v_pel = v;
            self.pal = l;
            self.py = self.py.max(l / 2.0).min(c.alto - l / 2.0);
            self.cambios.push((self.t + 1, self.nivel));
        }
    }

    /// El sitio que se vio al pedir el símbolo de este paso.
    pub fn sitio_visto(&self) -> Option<usize> {
        self.sitio_previo
    }

    /// El sitio de la altura de la paleta, en n franjas.
    pub fn sitio_paleta(&self, n: usize) -> usize {
        ((self.py / self.c.alto * n as f64) as usize).min(n - 1)
    }

    /// El sitio de la altura de la pelota relativa a la paleta.
    pub fn sitio(&self) -> Option<usize> {
        self.bola.then(|| {
            let s = self.c.sitios as f64;
            let rel = (self.by - self.py) / self.c.alto + 0.5;
            (rel * s).floor().clamp(0.0, s - 1.0) as usize
        })
    }
}

impl Mundo for Pong {
    fn n_sentidos(&self) -> usize {
        2 * self.c.sitios + 3 + self.c.sitios_paleta
    }
    fn n_actos(&self) -> usize {
        3
    }

    fn simbolo(&mut self) -> Option<usize> {
        let s = self.sitio();
        let antes = std::mem::replace(&mut self.sitio_previo, s);
        antes.and(s).map(|s| s * 4 / self.c.sitios)
    }

    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let n = self.c.sitios;
        if let Some(s) = self.sitio() {
            x[s] = 0.1 + 0.9 * (self.bx / self.c.ancho).clamp(0.0, 1.0);
        }
        x[n..2 * n].copy_from_slice(&self.previo);
        self.previo.copy_from_slice(&x[..n]);
        if previa >= 0 {
            x[2 * n + previa as usize] = 1.0;
        }
        let sp = self.c.sitios_paleta;
        if sp > 0 {
            let k = (self.py / self.c.alto * sp as f64).floor().clamp(0.0, sp as f64 - 1.0) as usize;
            x[2 * n + 3 + k] = 1.0;
        }
    }

    fn energia(&self) -> f64 {
        self.e
    }

    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64) {
        self.golpe = false;
        self.error = false;
        let (alto, ancho, r) = (self.c.alto, self.c.ancho, self.c.radio);
        let d = (accion as f64 - 1.0) * self.c.v_paleta;
        let h = self.pal / 2.0;
        self.py = (self.py + d).max(h).min(alto - h);
        if !self.bola {
            self.espera -= 1;
            if self.espera <= 0 {
                self.sacar();
            }
        } else {
            self.bx += self.vx;
            self.by += self.vy;
            if self.by < r {
                self.by = 2.0 * r - self.by;
                self.vy = -self.vy;
            } else if self.by > alto - r {
                self.by = 2.0 * (alto - r) - self.by;
                self.vy = -self.vy;
            }
            if self.bx < r {
                self.bx = 2.0 * r - self.bx;
                self.vx = -self.vx;
            } else if self.bx >= ancho - r && self.vx > 0.0 {
                if (self.by - self.py).abs() <= h + r {
                    self.golpe = true;
                    self.peloteos.last_mut().unwrap().2 += 1;
                    self.bx = 2.0 * (ancho - r) - self.bx;
                    let mut th = self.fx.atan2(self.vy, self.vx.abs());
                    th += radianes(self.rng.uniforme(-self.c.giro_golpe, self.c.giro_golpe));
                    let max = radianes(self.c.angulo_max);
                    th = th.max(-max).min(max);
                    self.vx = -self.v_pel * self.fx.cos(th);
                    self.vy = self.v_pel * self.fx.sen(th);
                    self.llegada(true);
                } else {
                    self.error = true;
                    self.bola = false;
                    self.espera = self.c.pausa;
                    let t = self.t + 1;
                    let p = self.peloteos.last_mut().unwrap();
                    p.1 = Some(t);
                    p.3 = true;
                    self.llegada(false);
                }
            }
        }
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e -= g;
        if self.golpe {
            self.e += self.c.pago_golpe;
        }
        if self.error {
            self.e -= self.c.costo_error;
        }
        self.e = self.e.min(self.eco.e_max);
        if self.c.muerte && self.e <= 0.0 {
            self.e = 0.0;
            self.vivo = false;
        }
        self.t += 1;
    }

    fn t(&self) -> u64 {
        self.t
    }
    fn gasto(&self) -> f64 {
        self.gasto
    }
    fn vivo(&self) -> bool {
        self.vivo
    }
}
