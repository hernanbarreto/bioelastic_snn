//! El tren simulado (`mundo/tren.py`, que es la referencia y dice de dónde sale cada número). Simulación con física pública: no apta para uso real.

use super::{Economia, Episodio, Mundo};
use crate::azar::Azar;

/// Los números de la física y de lo que se ve llegan de Python: así hay un solo lugar donde están escritos.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conf {
    pub tarea: String,
    pub lluvia: [f64; 2],
    pub pago: f64,
    pub falla: f64,
    pub kwh: f64,
    pub tiron: f64,
    pub sacude: f64,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub tara: f64,
    pub gente: f64,
    pub coches: f64,
    pub ejes: f64,
    pub gira: f64,
    pub nominal: f64,
    pub freno: f64,
    pub traccion: f64,
    pub v_base: f64,
    pub v_max: f64,
    pub tiron_max: f64,
    pub seco: f64,
    pub mojado: [f64; 2],
    pub motrices: f64,
    pub dt: f64,
    pub sub: usize,
    pub tope: i64,
    pub marca: f64,
    pub lejos: f64,
    pub tramos: Vec<(f64, Vec<(f64, f64)>)>,
    pub horario: Vec<(Vec<f64>, Vec<f64>)>,
    pub falta: Vec<f64>,
    pub v: Vec<f64>,
    pub frena: Vec<f64>,
    pub a: Vec<f64>,
    pub atraso: Vec<f64>,
}

const G: f64 = 9.81;

#[derive(Clone, Copy)]
struct Estado {
    x: f64,
    v: f64,
    f: f64,
    punto: i64,
    a: f64,
    patina: bool,
    julios: f64,
}

/// Un viaje: paso, tramo, lluvia, adherencia, masa, paró, error, atraso, kWh, mayor aceleración, tirón, pasos, cuánto sacude y si fue entero.
type Viaje = (u64, usize, bool, f64, f64, bool, f64, f64, f64, f64, f64, u64, f64, bool);

#[derive(Clone)]
pub struct Tren {
    eco: Economia,
    rng: Azar,
    viaje: bool,
    practica: bool,
    entero: bool,
    k0: u64,
    sacude: f64,
    s: Estado,
    tramo: usize,
    llueve: bool,
    masa: f64,
    mu: f64,
    k: u64,
    mayor: f64,
    r_ep: f64,
    largo: f64,
    nuevo: bool,
    t: u64,
    e: f64,
    gasto: f64,
    pub viajes: Vec<Viaje>,
    episodios: Vec<Episodio>,
    c: Conf,
}

fn busca(c: &[f64], x: f64) -> usize {
    c.partition_point(|v| *v < x)
}

fn a_que_hora(x: &[f64], t: &[f64], va: f64) -> f64 {
    let k = busca(x, va);
    if k == 0 || k == x.len() { t[k.min(t.len() - 1)] } else { t[k - 1] + (va - x[k - 1]) / (x[k] - x[k - 1]) * (t[k] - t[k - 1]) }
}

fn sitios(x: f64, c: &[f64], out: &mut [f64]) {
    let k = busca(c, x);
    if k == 0 || k == c.len() {
        out[k.min(c.len() - 1)] = 1.0;
    } else {
        let q = (x - c[k - 1]) / (c[k] - c[k - 1]);
        out[k - 1] = 1.0 - q;
        out[k] = q;
    }
}

impl Tren {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let mut m = Self {
            eco: Economia { basal: c.basal, por_spike: c.por_spike, por_sinapsis: c.por_sinapsis, e_max: c.e_max },
            rng: Azar::nuevo(&[semilla, 7447]),
            viaje: c.tarea != "freno",
            practica: c.tarea == "tramo",
            entero: true,
            k0: 0,
            sacude: 0.0,
            s: Estado { x: 0.0, v: 0.0, f: 0.0, punto: 0, a: 0.0, patina: false, julios: 0.0 },
            tramo: c.tramos.len() - 1,
            llueve: false,
            masa: c.tara + 0.5 * c.gente,
            mu: c.seco,
            k: 0,
            mayor: 0.0,
            r_ep: 0.0,
            largo: 0.0,
            nuevo: true,
            t: 0,
            e: c.e0,
            gasto: 0.0,
            viajes: Vec::with_capacity(4096),
            episodios: Vec::with_capacity(4096),
            c,
        };
        m.salir();
        m
    }

    fn salir(&mut self) {
        let (c, r) = (&self.c, &mut self.rng);
        self.tramo = (self.tramo + 1) % c.tramos.len();
        let u = r.uniforme01();
        self.llueve = if self.llueve { u >= c.lluvia[1] } else { u < c.lluvia[0] };
        self.mu = if self.llueve { r.uniforme(c.mojado[0], c.mojado[1]) } else { c.seco };
        self.masa = c.tara + (self.masa - c.tara + (0.0 + 0.25 * r.normal()) * c.gente).max(0.0).min(c.gente);
        self.k = 0;
        self.k0 = 0;
        self.sacude = 0.0;
        self.entero = self.viaje;
        self.mayor = 0.0;
        self.r_ep = 0.0;
        self.largo = c.tramos[self.tramo].0;
        self.s = Estado { x: 0.0, v: 0.0, f: 0.0, punto: 0, a: 0.0, patina: false, julios: 0.0 };
        if !self.viaje {
            let v = r.uniforme(10.0, 18.0);
            self.s.x = self.largo - v * v / (2.0 * 0.4) - r.uniforme(10.0, 40.0);
            self.s.v = v;
        } else if self.practica && r.uniforme01() >= 0.2 {
            let (xs, ts) = &c.horario[self.tramo];
            let x = r.uniforme(0.0, self.largo - 1.0);
            let i = busca(xs, x).max(1).min(xs.len() - 1);
            self.s.v = (xs[i] - xs[i - 1]) / (ts[i] - ts[i - 1]);
            self.s.x = x;
            self.entero = false;
            self.k = (a_que_hora(xs, ts, x) / c.dt) as u64;
            self.k0 = self.k;
        }
    }

    fn resistencia(&self, v: f64) -> f64 {
        let c = &self.c;
        let w = self.masa / 907.185 / c.ejes;
        let u = v * 2.23694;
        (1.3 + 29.0 / w + 0.045 * u + 0.0005 * 110.0 * u * u / (w * c.ejes / c.coches)) / 2000.0 * self.masa * G
    }

    fn pendiente(&self, x: f64) -> f64 {
        let mut i = 0.0;
        for (desde, p) in &self.c.tramos[self.tramo].1 {
            if x >= *desde {
                i = *p;
            }
        }
        i / 1000.0
    }

    fn avanzar(&mut self, punto: i64) -> f64 {
        let c = &self.c;
        let Estado { mut x, mut v, mut f, mut a, mut julios, .. } = self.s;
        let pide = punto as f64 / c.tope as f64 * if punto > 0 { c.traccion } else { c.freno };
        let h = c.dt / c.sub as f64;
        let (mut mayor, mut patina) = (0.0f64, false);
        let inercia = self.masa + c.gira * c.tara;
        for _ in 0..c.sub {
            if v <= 0.0 && pide <= 0.0 {
                a = 0.0;
                f = pide;
                break;
            }
            f += (pide - f).max(-c.tiron_max * h).min(c.tiron_max * h);
            let mut fuerza = f * c.nominal;
            let tope = if fuerza > 0.0 {
                fuerza = if v >= c.v_max { 0.0 } else { fuerza * (c.v_base / v.max(0.1)).min(1.0) };
                self.mu * self.masa * c.motrices * G
            } else {
                self.mu * self.masa * G
            };
            if fuerza.abs() > tope {
                fuerza = tope.copysign(fuerza);
                patina = true;
            }
            a = (fuerza - if v > 0.0 { self.resistencia(v) } else { 0.0 } - self.masa * G * self.pendiente(x)) / inercia;
            if v <= 0.0 && a <= 0.0 {
                a = 0.0;
                continue;
            }
            let w = v + a * h;
            if w <= 0.0 {
                x += v * v / (-2.0 * a);
                v = 0.0;
            } else {
                x += 0.5 * (v + w) * h;
                julios += fuerza.max(0.0) * 0.5 * (v + w) * h;
                v = w;
            }
            mayor = mayor.max(a.abs());
        }
        self.s = Estado { x, v, f, punto, a, patina, julios };
        mayor
    }

    fn nota(&self, error: f64, atraso: f64, tiron: f64) -> f64 {
        let c = &self.c;
        let cerca = (-(error.abs() - c.marca).max(0.0)).exp();
        let hora = if self.viaje { 1.0 - 0.5 * ((atraso.abs() - 5.0).max(0.0) / 20.0).min(1.0) } else { 1.0 };
        c.pago * if self.viaje { 1.0 } else { 0.5 } * cerca * hora - c.tiron * (tiron - 0.3).max(0.0)
    }

    fn atraso(&self) -> f64 {
        if !self.viaje {
            return 0.0;
        }
        let (x, t) = &self.c.horario[self.tramo];
        self.k as f64 * self.c.dt - a_que_hora(x, t, self.s.x)
    }

    fn hay(&self) -> f64 {
        let s = &self.s;
        if s.v > 0.0 { (s.v * s.v / (2.0 * (self.largo - s.x).max(0.05))).min(9.0) } else { 0.0 }
    }

    fn n_ojo(&self) -> usize {
        let c = &self.c;
        c.falta.len() + c.v.len() + c.frena.len() + c.a.len() + 2 * c.tope as usize + 1 + c.atraso.len() + c.tramos.len() + 2
    }
}

impl Mundo for Tren {
    fn n_sentidos(&self) -> usize {
        self.n_ojo() + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        (!self.nuevo).then(|| busca(&[-0.15, 0.0, 0.15], self.hay() + self.s.a))
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let (c, s) = (&self.c, &self.s);
        let mut k = 0;
        for (v, sit) in [(self.largo - s.x, &c.falta), (s.v, &c.v), (self.hay(), &c.frena), (s.a, &c.a)] {
            sitios(v, sit, &mut x[k..k + sit.len()]);
            k += sit.len();
        }
        x[k + (s.punto + c.tope) as usize] = 1.0;
        k += 2 * c.tope as usize + 1;
        sitios(self.atraso(), &c.atraso, &mut x[k..k + c.atraso.len()]);
        k += c.atraso.len();
        x[k + self.tramo] = 1.0;
        k += c.tramos.len();
        x[k + s.patina as usize] = 1.0;
        k += 2;
        if previa >= 0 {
            x[k + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        self.e
    }
    fn paso(&mut self, acto: usize, spikes: f64, sinapsis: f64) {
        let (julios, venia, traia) = (self.s.julios, self.s.v, self.s.a);
        let mayor = self.avanzar((self.s.punto + acto as i64 - 1).max(-self.c.tope).min(self.c.tope));
        self.k += 1;
        self.mayor = self.mayor.max(mayor);
        self.sacude += (self.s.a - traia).abs();
        let falta = self.largo - self.s.x;
        let cambio = self.s.a - traia;
        let mut r = -self.c.kwh * (self.s.julios - julios) / 3.6e6 - self.c.sacude * (cambio * cambio);
        let paro = self.s.v == 0.0 && venia > 0.0 && falta.abs() <= self.c.lejos;
        let fin_horario = *self.c.horario[self.tramo].1.last().unwrap();
        let hora = self.k as f64 * self.c.dt;
        let mal = falta < -self.c.lejos || hora > 1.5 * fin_horario;
        let fin = paro || mal;
        if fin {
            let tarde = if self.viaje { hora - fin_horario } else { 0.0 };
            let tiron = if paro { -self.s.a } else { 0.0 };
            r += if paro && !mal { self.nota(falta, tarde, tiron) } else { -self.c.falla };
            self.viajes.push((self.t + 1, self.tramo, self.llueve, self.mu, self.masa, paro && !mal, falta, tarde, self.s.julios / 3.6e6, self.mayor, tiron, self.k - self.k0, self.sacude / ((self.k - self.k0) as f64 * self.c.dt), self.entero));
        }
        let g = self.eco.gasto(spikes, sinapsis);
        self.gasto += g;
        self.e = (self.e - g + r).min(self.eco.e_max);
        self.t += 1;
        self.r_ep += r;
        if fin {
            self.episodios.push((self.t - self.k + self.k0, self.t, self.r_ep, self.k - self.k0, true));
            self.salir();
        }
        self.nuevo = fin;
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
