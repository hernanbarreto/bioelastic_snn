//! El agente de los juegos (`juegos.AgenteCerebro` y `pong.AgentePong`): la recompensa es la reducción del impulso de energía.

use crate::azar::Azar;
use crate::cerebro::{Cerebro, ConfCerebro, Genes};
use crate::mate::Funciones;
use crate::mundos::Mundo;
use crate::senales::{impulso, ConfLogro, Emocion, Logro};

#[derive(Clone)]
pub struct Agente {
    pub cerebro: Cerebro,
    pub(crate) g: Genes,
    pub(crate) fx: Funciones,
    pub emo: Emocion,
    logro: Option<Logro>,
    /// Elige siempre lo que más vale: solo para examinar.
    pub sin_azar: bool,
    pub(crate) accion: i64,
    pub(crate) v_previo: Option<f64>,
    pub(crate) impulso_previo: Option<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) sesgo: Vec<f64>,
    /// Solo diagnóstico (variable SIN): qué de tener hambre no le llega. h, la entrada; p, el premio más grande; t, la temperatura y la ganancia.
    sin: String,
    reserva: Option<f64>,
    /// El ánimo de la otra: el del segundo intento cuando juega la primera, y al revés.
    emo_otra: Emocion,
    reserva_otra: Option<f64>,
    con_otra: bool,
    ant: f64,
}

impl Agente {
    pub fn nuevo(m: &impl Mundo, semilla: u64, g: Genes, c: ConfCerebro, tendencia: f64, fx: Funciones) -> Result<Self, String> {
        let n = m.n_sentidos();
        Ok(Self {
            cerebro: Cerebro::nuevo(n + 2, m.n_actos(), (0..n).collect(), g.clone(), c, Azar::semilla(semilla), fx)?,
            g,
            fx,
            emo: Emocion::nueva(tendencia),
            logro: None,
            sin_azar: false,
            accion: -1,
            v_previo: None,
            impulso_previo: None,
            x: vec![0.0; n + 2],
            sesgo: vec![0.0; m.n_actos()],
            sin: std::env::var("SIN").unwrap_or_default(),
            ant: f64::NAN,
            reserva: None,
            emo_otra: Emocion::nueva(tendencia),
            reserva_otra: None,
            con_otra: false,
        })
    }

    /// Con el resultado del propio desafío como premio.
    pub fn con_logro(mut self, c: &Option<ConfLogro>) -> Self {
        self.logro = c.as_ref().map(|c| Logro::nuevo(c, self.cerebro.precios()));
        self
    }

    /// La entrada del último paso, con la copia del acto que se acaba de elegir.
    pub fn entrada_con_acto(&self, n_lineas: usize, x: &mut [f64]) {
        x.copy_from_slice(&self.x);
        let n = x.len();
        x[n_lineas..n - 2].fill(0.0);
        x[n_lineas + self.accion as usize] = 1.0;
    }

    /// Una copia que no aprende nada y empieza de nuevo: lo que la red sabe en este momento.
    pub fn para_examen(&self) -> Self {
        let mut a = self.clone();
        a.cerebro.congelar(true);
        a.accion = -1;
        a.v_previo = None;
        a.impulso_previo = None;
        a
    }

    /// Un paso: mira, aprende y elige. Devuelve el acto y lo que gastó (spikes, sinapsis).
    pub fn paso(&mut self, m: &mut impl Mundo) -> (usize, f64, f64) {
        let g = &self.g;
        let e = m.energia();
        let dn = impulso(g, &self.fx, e, 0.0, 0.0);
        let dp = self.impulso_previo.replace(dn).unwrap_or(dn);
        let mut r = g.g_recompensa * (dp - dn).min(dp);
        if let Some(l) = self.logro.as_mut() {
            r = l.paso(e, self.cerebro.actividad(), r);
            self.cerebro.bien = l.bien;
        }
        const LLENA: f64 = 0.565; // como está la reserva sin rival antes de cobrar
        let baja = !self.sin.is_empty() && self.ant < 0.4 && m.t() >= 200_000; // desde que aparece el rival
        if baja && self.sin.contains('p') {
            let de = e - self.ant;
            r = g.g_recompensa * (impulso(g, &self.fx, LLENA, 0.0, 0.0) - impulso(g, &self.fx, (LLENA + de).min(g.E_eq), 0.0, 0.0));
        }
        self.ant = e;
        let e_h = if baja && self.sin.contains('h') { LLENA } else { e };
        let hambre = (2.0 * (g.E_eq - e_h) / g.E_eq).clamp(0.0, 1.0);
        let s = m.simbolo();
        self.cerebro.resultado(s.unwrap_or(0), s.is_some(), hambre, Some(e));
        if self.con_otra != self.cerebro.con_otra {
            self.con_otra = self.cerebro.con_otra;
            std::mem::swap(&mut self.emo, &mut self.emo_otra);
        }
        if let Some((gasto, gana)) = self.cerebro.deuda_otra {
            let antes = self.reserva_otra.unwrap_or(e);
            let ahora = (antes - gasto + gana).min(g.E_eq);
            self.reserva_otra = Some(ahora);
            let dp = impulso(g, &self.fx, antes, 0.0, 0.0);
            r = g.g_recompensa * (dp - impulso(g, &self.fx, ahora, 0.0, 0.0)).min(dp);
        } else if let Some((gasto, gana)) = self.cerebro.imagina {
            let antes = self.reserva.unwrap_or(e);
            let ahora = (antes - gasto + gana).min(g.E_eq);
            self.reserva = Some(ahora);
            let dp = impulso(g, &self.fx, antes, 0.0, 0.0);
            r = g.g_recompensa * (dp - impulso(g, &self.fx, ahora, 0.0, 0.0)).min(dp);
        } else if let Some(cobro) = self.cerebro.tarde {
            r = g.g_recompensa * (dp - impulso(g, &self.fx, e - cobro, 0.0, 0.0)).min(dp); // practica, y llegó después que su propia marca
        } else if let Some((p, veces)) = self.cerebro.parejo {
            r = veces * g.g_recompensa * impulso(g, &self.fx, g.E_eq - p, 0.0, 0.0);
        }
        if !(baja && self.sin.contains('t')) {
            if self.cerebro.imagina.is_none() {
            self.reserva = None;
        }
        self.emo.paso(g, &self.fx, r, r.abs());
        }
        let n = self.x.len();
        self.x.fill(0.0);
        m.codificar(self.accion, &mut self.x[..n - 2]);
        self.x[n - 2] = hambre;
        self.x[n - 1] = 1.0;
        let v = self.cerebro.percibir(&self.x);
        if let Some(antes) = self.v_previo {
            self.cerebro.aprender(r + self.cerebro.gamma * v - antes, self.emo.ganancia(g));
        }
        self.v_previo = Some(v);
        let t = if self.sin_azar || self.cerebro.preferida() { 0.0 } else { self.emo.temperatura(g, &self.fx) };
        let a = self.cerebro.actuar(&self.sesgo, t);
        self.accion = a as i64;
        let (spk, syn) = self.cerebro.actividad();
        (self.cerebro.que_hace(a), spk, syn)
    }
}
