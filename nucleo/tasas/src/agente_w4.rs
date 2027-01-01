//! El agente del mundo digital (`mundo/agente.py`): las señales internas de los recursos, los reflejos innatos y la apuesta con la
//! anticipación del cerebro. Sin memoria explícita y sin otros agentes, que en W4 no hay.

use crate::azar::Azar;
use crate::blas::ddot;
use crate::cerebro::{mayor, Cerebro, ConfCerebro, Genes};
use crate::mate::{cuadrado, Funciones};
use crate::mundos::w4::{Vitales, W4};
use crate::senales::{impulso, ConfLogro, Emocion, Logro};
use crate::suma::suma;

const FIRMAS: usize = 4;
const K_REF: f64 = 0.08;
/// Rasgos de la ínsula: sabe a comida, firma (4), señal (2), contexto (2).
const RASGOS: usize = 1 + FIRMAS + 4;

/// Los genes que solo usa este agente.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct GenesW4 {
    pub w_lp: f64,
    pub w_amenaza: f64,
    pub s_r: f64,
    pub s_amenaza: f64,
    pub s_novedad: f64,
    pub s_umbral: f64,
    pub huida_umbral: f64,
    pub huida_fuga: f64,
    pub huida_fuerza: f64,
    pub innato_aprox: f64,
    pub innato_inercia: f64,
    pub innato_ingesta: f64,
    pub innato_rechazo: f64,
    pub innato_paralisis: f64,
    pub innato_guardar: f64,
    pub innato_reorg: f64,
    #[serde(rename = "Khat_innato")]
    pub khat_innato: f64,
    pub eta_insula: f64,
    pub eta_pavlov: f64,
    pub eta_extincion: f64,
    pub ext_contexto: f64,
    pub g_relevancia: f64,
}

/// Lo que se calcula una vez en Python: la preparación (modalidad x consecuencia) y las ventanas de Pavlov.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preparacion {
    pub prep: [[f64; 3]; 3],
    /// gamma_c ^ n para n = 0..=H_c, por consecuencia.
    pub potencias: [Vec<f64>; 2],
}

/// El valor nutritivo aprendido de cada firma.
#[derive(Clone)]
struct Insula {
    w: [f64; RASGOS],
    prep: [f64; RASGOS],
    est: [f64; RASGOS],
    inte: [f64; RASGOS],
    est_k: f64,
    int_k: f64,
}

fn rasgos(sabor: usize, ctx: &[f64; 2]) -> [f64; RASGOS] {
    let mut f = [0.0; RASGOS];
    f[0] = 1.0;
    f[1 + sabor] = 1.0;
    f[3 + FIRMAS..].copy_from_slice(ctx);
    f
}

impl Insula {
    fn nueva(g: &GenesW4, p: &Preparacion) -> Self {
        let mut w = [0.0; RASGOS];
        w[0] = g.khat_innato;
        let q = |m: usize| p.prep[m][2];
        Self {
            w,
            prep: [q(0), q(0), q(0), q(0), q(0), q(1), q(1), q(2), q(2)],
            est: [0.0; RASGOS],
            inte: [0.0; RASGOS],
            est_k: 0.0,
            int_k: 0.0,
        }
    }

    fn k(&self, f: &[f64; RASGOS]) -> f64 {
        ddot(&self.w, f).clamp(-0.1, 0.3)
    }

    fn probar(&mut self, f: &[f64; RASGOS]) -> f64 {
        let k = self.k(f);
        for (a, b) in self.est.iter_mut().zip(f) {
            *a += b;
        }
        self.est_k += k;
        k
    }

    /// Avanza la cinética predicha, aprende de la diferencia y devuelve lo que predecía absorber.
    fn absorber(&mut self, g: &GenesW4, absorbido: f64) -> f64 {
        let mut u = [0.0; RASGOS];
        for i in 0..RASGOS {
            let a1 = self.est[i] / 4.0;
            u[i] = self.inte[i] / 8.0;
            self.est[i] -= a1;
            self.inte[i] += a1 - u[i];
        }
        let k1 = self.est_k / 4.0;
        let pk = self.int_k / 8.0;
        self.est_k -= k1;
        self.int_k += k1 - pk;
        let nu = ddot(&u, &u);
        if nu > 1e-8 && g.eta_insula > 0.0 {
            let err = absorbido - ddot(&self.w, &u);
            for i in 0..RASGOS {
                self.w[i] += g.eta_insula * self.prep[i] * err * u[i] / (nu + 1e-3);
                self.w[i] = self.w[i].clamp(-0.3, 0.4);
            }
        }
        pk
    }
}

/// Una ventana abierta: estímulos, contexto, predicción, ganancia, desenlace y edad.
#[derive(Clone, Copy)]
struct Ventana {
    z: [f64; 8],
    c: [f64; 2],
    p: f64,
    g: f64,
    o: f64,
    edad: i64,
}

/// Las predicciones de malestar (0) y dolor (1).
#[derive(Clone)]
struct Pavlov {
    prep: [[f64; 8]; 2],
    potencias: [Vec<f64>; 2],
    wa: [[f64; 8]; 2],
    we: [[[f64; 2]; 8]; 2],
    ventanas: [Vec<Ventana>; 2],
    pos: [usize; 2],
}

impl Pavlov {
    fn nuevo(p: &Preparacion) -> Self {
        const MODALIDAD: [usize; 8] = [0, 0, 0, 0, 1, 1, 2, 2];
        let vacia = Ventana { z: [0.0; 8], c: [0.0; 2], p: 0.0, g: 0.0, o: 0.0, edad: -1 };
        Self {
            prep: std::array::from_fn(|c| MODALIDAD.map(|m| p.prep[m][c])),
            ventanas: std::array::from_fn(|c| vec![vacia; p.potencias[c].len() - 1]),
            potencias: p.potencias.clone(),
            wa: [[0.0; 8]; 2],
            we: [[[0.0; 2]; 8]; 2],
            pos: [0, 0],
        }
    }

    fn predecir(&self, c: usize, z: &[f64; 8], ctx: &[f64; 2]) -> f64 {
        let mut inhibe = 0.0;
        for i in 0..8 {
            for j in 0..2 {
                inhibe += self.we[c][i][j] * z[i] * ctx[j];
            }
        }
        (ddot(&self.wa[c], z) - inhibe).max(0.0)
    }

    fn malestar_de_firma(&self, firma: usize, ctx: &[f64; 2]) -> f64 {
        let mut z = [0.0; 8];
        z[6..].copy_from_slice(ctx);
        let base = self.predecir(0, &z, ctx);
        z[firma] = 1.0;
        self.predecir(0, &z, ctx) - base
    }

    fn paso(&mut self, g: &GenesW4, z: &[f64; 8], ctx: &[f64; 2], us: [f64; 2], ganancia: f64) -> [f64; 2] {
        let mut out = [0.0; 2];
        for c in 0..2 {
            let largo = self.ventanas[c].len();
            for v in self.ventanas[c].iter_mut().filter(|v| v.edad >= 0) {
                if us[c] != 0.0 {
                    v.o += us[c] * self.potencias[c][v.edad as usize];
                }
                v.g = v.g.max(ganancia);
                v.edad += 1;
            }
            let j = self.pos[c];
            let v = self.ventanas[c][j];
            if v.edad >= largo as i64 {
                let d = v.o - v.p;
                let pr = &self.prep[c];
                if (d > 0.0 && g.eta_pavlov > 0.0) || (d < 0.0 && g.eta_extincion > 0.0) {
                    let mut total = [0.0; 8];
                    for w in self.ventanas[c].iter().filter(|w| w.edad >= 0) {
                        for (t, x) in total.iter_mut().zip(&w.z) {
                            *t += x;
                        }
                    }
                    for i in 0..8 {
                        let zz = v.z[i] / total[i].max(1.0);
                        if d > 0.0 {
                            self.wa[c][i] += g.eta_pavlov * pr[i] * (1.0 + (v.g - 1.0) * pr[i]) * d * zz;
                        } else {
                            let dd = g.eta_extincion * pr[i] * (-d) * zz;
                            for k in 0..2 {
                                self.we[c][i][k] += g.ext_contexto * (dd * v.c[k]);
                            }
                            self.wa[c][i] -= (1.0 - g.ext_contexto) * dd;
                        }
                    }
                }
                for i in 0..8 {
                    self.wa[c][i] = self.wa[c][i].clamp(0.0, 1.5);
                    for k in 0..2 {
                        self.we[c][i][k] = self.we[c][i][k].clamp(0.0, 1.5);
                    }
                }
            }
            out[c] = self.predecir(c, z, ctx);
            self.ventanas[c][j] = Ventana { z: *z, c: *ctx, p: out[c], g: ganancia, o: us[c], edad: 0 };
            self.pos[c] = (j + 1) % largo;
        }
        out
    }
}

/// El progreso al aprender por fuente, con el error de anticipación del cerebro.
#[derive(Clone)]
struct Curiosidad {
    rapido: Vec<f64>,
    lento: Vec<f64>,
    var: Vec<f64>,
    lp: Vec<f64>,
    previa: Option<usize>,
}

impl Curiosidad {
    fn paso(&mut self, k: usize, p_simbolo: f64) -> f64 {
        if self.previa == Some(k) {
            let (r, l) = (30.0, 150.0);
            let err = 1.0 - p_simbolo;
            self.var[k] += (cuadrado(err - self.rapido[k]) - self.var[k]) / r;
            self.rapido[k] += (err - self.rapido[k]) / r;
            self.lento[k] += (err - self.lento[k]) / l;
            let ee = 2.0 * (self.var[k] / r).sqrt();
            self.lp[k] = (self.lento[k] - self.rapido[k] - ee).max(0.0);
        }
        self.previa = Some(k);
        self.lp[k]
    }
}

#[derive(Clone)]
pub struct AgenteW4 {
    pub cerebro: Cerebro,
    g: Genes,
    w: GenesW4,
    fx: Funciones,
    k: usize,
    pub pred: [f64; 4],
    k_previa: Option<usize>,
    insula: Insula,
    pavlov: Pavlov,
    curio: Curiosidad,
    novedad: Vec<u32>,
    pub emo: Emocion,
    logro: Option<Logro>,
    previo: Option<Vitales>,
    v_previo: Option<f64>,
    exp_previa: f64,
    integ: f64,
    gusto_traza: [f64; 4],
    firma_vista: Vec<Option<usize>>,
    k_actual: f64,
    apuesta: Option<usize>,
    tasa: Vec<f64>,
    tasa_global: f64,
    visita: u64,
    s_m: f64,
    s_v: f64,
    x: Vec<f64>,
    b: Vec<f64>,
    pal: Vec<f64>,
    ol: Vec<f64>,
}

/// Lo que las señales le dejan al resto del paso.
struct Senales {
    hambre: f64,
    huida: f64,
    p_malestar: f64,
    p_dolor: f64,
    r_total: f64,
}

pub fn n_entrada(k: usize) -> usize {
    5 * k + 16 + 4 + 1 + 2 + FIRMAS + 2 + FIRMAS + 5 + 7 + 2 + 2 + 1
}

/// La corriente sensorial dentro de la entrada: fuente, símbolos, recuerdo y contexto.
pub fn sentidos(k: usize) -> Vec<usize> {
    (0..k + 12).chain(5 * k + 27..5 * k + 29).collect()
}

fn maximo(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

impl AgenteW4 {
    #[allow(clippy::too_many_arguments)]
    pub fn nuevo(k: usize, semilla: u64, g: Genes, w: GenesW4, p: &Preparacion, c: ConfCerebro, tendencia: f64, fx: Funciones) -> Result<Self, String> {
        let n = n_entrada(k);
        Ok(Self {
            cerebro: Cerebro::nuevo(n, k + 4, sentidos(k), g.clone(), c, Azar::semilla(semilla), fx)?,
            insula: Insula::nueva(&w, p),
            pavlov: Pavlov::nuevo(p),
            g,
            w,
            fx,
            k,
            pred: [0.25; 4],
            k_previa: None,
            curio: Curiosidad { rapido: vec![0.75; k], lento: vec![0.75; k], var: vec![0.19; k], lp: vec![0.0; k], previa: None },
            novedad: vec![0; k * 4 * 4 * 5 * 2],
            emo: Emocion::nueva(tendencia),
            logro: None,
            previo: None,
            v_previo: None,
            exp_previa: 0.0,
            integ: 0.0,
            gusto_traza: [0.0; 4],
            firma_vista: vec![None; k],
            k_actual: 0.0,
            apuesta: None,
            tasa: vec![f64::NAN; k],
            tasa_global: 0.0,
            visita: 0,
            s_m: 0.5,
            s_v: 0.25,
            x: vec![0.0; n],
            b: vec![0.0; k + 4],
            pal: vec![0.0; k],
            ol: vec![0.0; k],
        })
    }

    /// Con el resultado del propio desafío como premio.
    pub fn con_logro(mut self, c: &Option<ConfLogro>) -> Self {
        self.logro = c.as_ref().map(|c| Logro::nuevo(c, self.cerebro.precios()));
        self
    }

    fn senales(&mut self, m: &W4, k: usize, simbolo: usize, previo: usize, ctx: &[f64; 2]) -> Senales {
        let (g, w) = (&self.g, &self.w);
        let v = m.v;
        let p = *self.previo.get_or_insert(v);
        let dp = impulso(g, &self.fx, p.e, 0.0, p.c);
        let r_h = (dp - impulso(g, &self.fx, v.e, 0.0, v.c)).min(dp);
        let hambre = (2.0 * (g.E_eq - v.e) / g.E_eq).clamp(0.0, 1.0);
        let (mut r_rap, mut ingreso) = (0.0, 0.0);
        if let Some(f) = m.gusto {
            self.firma_vista[k] = Some(f);
            let ras = rasgos(f, ctx);
            self.k_actual = self.insula.k(&ras);
            if self.apuesta == Some(simbolo) {
                let kk = self.insula.probar(&ras);
                let d0 = impulso(g, &self.fx, v.e, 0.0, v.c);
                r_rap = (d0 - impulso(g, &self.fx, v.e + kk, 0.0, v.c)).min(d0);
                ingreso = kk.max(0.0);
            }
        }
        if self.tasa[k].is_nan() {
            self.tasa[k] = self.tasa_global;
        }
        self.tasa[k] += (ingreso - self.tasa[k]) / 30.0;
        self.tasa_global += (ingreso - self.tasa_global) / 300.0;
        let pk = self.insula.absorber(w, v.absorbido);
        let r_real = dp - impulso(g, &self.fx, p.e + v.absorbido, 0.0, p.c);
        let r_pred = dp - impulso(g, &self.fx, p.e + pk, 0.0, p.c);
        let r_homeo = r_h - r_real;
        let r_correccion = r_real - r_pred;
        let expansion = m.alarma(k);
        let dexp = (expansion - self.exp_previa).max(0.0);
        self.exp_previa = expansion;
        self.integ = w.huida_fuga * self.integ + dexp;
        let thr = self.emo.umbral(&self.fx, w.huida_umbral);
        let huida = 1.0 / (1.0 + self.fx.exp1(-(self.integ - thr) / 0.02));
        let r_amenaza = -w.w_amenaza * dexp * 5.0;
        for (i, t) in self.gusto_traza.iter_mut().enumerate() {
            *t = 0.5 * *t + if m.gusto == Some(i) { 1.0 } else { 0.0 };
        }
        let mut z = [0.0; 8];
        for (a, t) in z.iter_mut().zip(&self.gusto_traza) {
            *a = t.min(1.0);
        }
        z[6..].copy_from_slice(ctx);
        let us = [(v.malestar * 3.0).min(1.0), (v.dolor / 0.1).min(1.0)];
        let s_ev = w.s_amenaza * (us[1] + self.integ) + w.s_r * (g.g_recompensa * r_h).abs();
        let z_ev = (s_ev - self.s_m) / (self.s_v.sqrt() + 0.05);
        let gan = 1.0 + w.g_relevancia * ((z_ev - self.emo.umbral(&self.fx, w.s_umbral)).max(0.0) / 4.0).min(1.0);
        let [p_malestar, p_dolor] = self.pavlov.paso(w, &z, ctx, us, gan);
        let lp = self.curio.paso(k, self.pred[simbolo]);
        let r_lp = w.w_lp * (1.0 - hambre) * lp;
        let mut r_total = g.g_recompensa * (r_homeo + r_rap + r_correccion) + r_amenaza + r_lp + 0.0;
        if let Some(l) = self.logro.as_mut() {
            r_total = l.paso(v.e, self.cerebro.actividad(), r_total);
            self.cerebro.bien = l.bien;
        }
        let n = &mut self.novedad[(((k * 4 + previo) * 4 + simbolo) * 5 + m.gusto.map_or(0, |f| f + 1)) * 2 + ctx[1] as usize];
        let nov = 1.0 / (1.0 + *n as f64).sqrt();
        *n += 1;
        let rel = w.s_r * r_total.abs() + w.s_amenaza * (self.integ + p_dolor) + w.s_novedad * nov;
        self.s_v += (cuadrado(rel - self.s_m) - self.s_v) / 500.0;
        self.s_m += (rel - self.s_m) / 500.0;
        self.emo.paso(g, &self.fx, r_total, r_total.abs() + 5.0 * self.integ + p_dolor + p_malestar + 30.0 * v.malestar);
        self.previo = Some(v);
        Senales { hambre, huida, p_malestar, p_dolor, r_total }
    }

    fn entrada(&mut self, m: &W4, s: &Senales, k: usize, simbolo: usize, previo: usize, ctx: &[f64; 2]) {
        let n = self.k;
        let x = &mut self.x;
        x.fill(0.0);
        x[k] = 1.0;
        x[n + simbolo] = 1.0;
        x[n + 4 + previo] = 1.0;
        let mut i = n + 16;
        for j in 0..n {
            x[i + j] = formato(m, j);
            x[i + n + j] = oferta(m, j);
            x[i + 2 * n + j] = m.alarma(j);
        }
        i += 4 * n;
        x[i] = formato(m, k);
        x[i + 1] = oferta(m, k);
        x[i + 4] = m.alarma(k);
        i += 7;
        for (a, t) in x[i..].iter_mut().zip(&self.gusto_traza) {
            *a = t.min(1.0);
        }
        i += 4;
        x[i..i + 2].copy_from_slice(ctx);
        i += 6;
        let v = &m.v;
        for (j, a) in x[i..i + 5].iter_mut().enumerate() {
            let d = (v.e - j as f64 * 0.25) / 0.15;
            *a = -(d * d);
        }
        self.fx.exp(&mut x[i..i + 5]);
        i += 5;
        x[i + 1] = (v.c * 3.0).min(1.0);
        x[i + 2] = ((v.liq1 + v.liq2 + v.cor1 + v.cor2) * 5.0).min(1.0);
        x[i + 3] = (v.dolor * 10.0).min(1.0);
        x[i + 4] = (v.malestar * 30.0).min(1.0);
        x[i + 5] = s.hambre;
        i += 7;
        x[i] = self.emo.v * 5.0;
        x[i + 1] = self.emo.a;
        x[i + 2] = s.p_malestar;
        x[i + 3] = s.p_dolor;
        x[i + 4] = 1.0;
    }

    /// Los reflejos innatos, en self.b.
    fn sesgo(&mut self, m: &W4, s: &Senales, k: usize, ctx: &[f64; 2]) {
        let (g, w, n) = (&self.g, &self.w, self.k);
        let (apostar, guardar, reorg) = (n + 1, n + 2, n + 3);
        let b = &mut self.b;
        b.fill(0.0);
        for (p, f) in self.pal.iter_mut().zip(&self.firma_vista) {
            *p = match f {
                None => self.insula.w[0] / K_REF,
                Some(f) => self.insula.k(&rasgos(*f, ctx)) / K_REF - 0.5 * w.innato_rechazo * self.pavlov.malestar_de_firma(*f, ctx),
            };
        }
        let pal_k = if maximo(&self.gusto_traza) > 0.2 { self.k_actual / K_REF } else { self.pal[k] };
        for (j, o) in self.ol.iter_mut().enumerate() {
            *o = oferta(m, j) * formato(m, j) * (0.5 + self.pal[j]).clamp(0.0, 2.0);
        }
        let max = maximo(&self.ol);
        if max > 0.0 {
            let media = suma(&self.ol) / n as f64;
            for (v, o) in b[1..=n].iter_mut().zip(&self.ol) {
                *v += w.innato_aprox * s.hambre * (o - media) / max;
            }
        }
        b[1 + k] += w.innato_inercia;
        if self.tasa_global > 0.0 {
            let peor = (1.0 - self.tasa[k] / self.tasa_global).max(0.0);
            b[1 + k] -= (w.innato_inercia + w.innato_aprox) * s.hambre * (self.visita as f64 / 20.0).min(1.0) * peor;
        }
        let aqui = formato(m, k) * if m.stock[k] > 0 { 1.0 } else { 0.0 };
        let conf = ((maximo(&self.pred) - 0.25) / 0.75).max(0.0);
        b[apostar] += w.innato_ingesta * s.hambre * aqui * conf * (0.5 + pal_k).clamp(-2.0, 2.0);
        b[apostar] -= w.innato_rechazo * s.p_malestar;
        b[0] += w.innato_paralisis * s.p_dolor;
        b[apostar] -= w.innato_paralisis * s.p_dolor;
        b[guardar] += w.innato_guardar * formato(m, k);
        b[reorg] += w.innato_reorg * (0.0 - g.M_eq).max(0.0) * 4.0 - 1.0;
        if s.huida > 0.01 {
            for j in 0..n {
                let lejos = if j == k { -1.0 } else { 1.0 - m.alarma(j) * 3.0 };
                b[1 + j] += w.huida_fuerza * s.huida * lejos;
            }
            b[0] -= w.huida_fuerza * s.huida;
            b[apostar] -= w.huida_fuerza * s.huida;
        }
    }

    /// Un paso: devuelve (acto, respuesta, spikes, sinapsis).
    pub fn paso(&mut self, m: &W4) -> (usize, usize, f64, f64) {
        let k = m.fuente;
        let (simbolo, previo) = (m.simbolo[k], m.previo[k]);
        let mut ctx = [0.0; 2];
        ctx[m.contexto] = 1.0;
        let mut s = self.senales(m, k, simbolo, previo, &ctx);
        self.entrada(m, &s, k, simbolo, previo, &ctx);
        let (antes, e0) = (self.cerebro.en_suspenso(), self.cerebro.e_previa.unwrap_or(m.v.e));
        self.cerebro.mira(&self.x, m.v.e);
        let ahora = self.cerebro.en_suspenso();
        if antes != 0.0 || ahora != 0.0 {
            let d = |e: f64| impulso(&self.g, &self.fx, e, 0.0, m.v.c);
            s.r_total += self.g.g_recompensa * ((d(e0 + antes) - d(m.v.e + ahora)) - (d(e0) - d(m.v.e))); // lo gastado que va a volver todavía no duele
        }
        self.cerebro.resultado(simbolo, self.k_previa == Some(k), s.hambre, Some(m.v.e));
        let v = self.cerebro.percibir(&self.x);
        self.pred = self.cerebro.pred;
        self.k_previa = Some(k);
        if let Some(antes) = self.v_previo {
            self.cerebro.aprender(s.r_total + self.cerebro.gamma * v - antes, self.emo.ganancia(&self.g));
        }
        self.v_previo = Some(v);
        self.sesgo(m, &s, k, &ctx);
        let a = self.cerebro.actuar(&self.b, self.emo.temperatura(&self.g, &self.fx));
        let corte = maximo(&self.pred) - 1e-12;
        let empatan = self.pred.iter().filter(|p| **p >= corte).count();
        let resp = if empatan == 1 {
            mayor(&self.pred)
        } else {
            let j = self.cerebro.rng.entero(empatan);
            (0..4).filter(|&i| self.pred[i] >= corte).nth(j).unwrap()
        };
        self.visita = if a == 1 + k || a == 0 || a > self.k { self.visita + 1 } else { 0 };
        self.apuesta = (a == self.k + 1).then_some(resp);
        let (spk, syn) = self.cerebro.actividad();
        (a, resp, spk.trunc(), syn)         // W4 cobra spikes enteros (mundo.Salida); los del repaso hacia atrás no lo son
    }
}

/// 1 si la fuente tiene formato pagante.
fn formato(m: &W4, j: usize) -> f64 {
    m.c.fuentes[j].paga() as u8 as f64
}

/// El pago disponible a la vista.
fn oferta(m: &W4, j: usize) -> f64 {
    m.stock[j] as f64 / m.c.stock_max as f64
}
