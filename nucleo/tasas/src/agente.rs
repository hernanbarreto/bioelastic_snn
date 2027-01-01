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
    /// Solo diagnóstico: el premio es esto por la energía que ganó o perdió, tenga la reserva como la tenga; 0: la reducción del impulso.
    pub plano: f64,
    e_previa: Option<f64>,
    /// Solo diagnóstico: le dicen si el acto anterior era el correcto. 1: eso es el premio; 2: es el error con que aprende a elegir, sin pasar por el crítico.
    pub senal: u8,
    pub acerto: Option<bool>,
    /// El error del crítico en el último paso, antes de recortarlo, y el premio que sintió.
    pub delta: f64,
    pub premio: f64,
    pub hambre: f64,
    /// Solo diagnóstico: el crítico ve además si llega a la pelota: lo que espera por cuánto le sobra y cuánto falta, aprendido con el mismo error. Vacía, no.
    pub tabla: Vec<f64>,
    huella: Vec<f64>,
    /// En estudio: la capa propia del crítico.
    pub capa: Option<crate::critico::CapaCritico>,
    pub aparte: Option<crate::critico::CriticoAparte>,
    pub(crate) accion: i64,
    pub(crate) v_previo: Option<f64>,
    pub(crate) impulso_previo: Option<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) sesgo: Vec<f64>,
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
            plano: 0.0,
            e_previa: None,
            senal: 0,
            acerto: None,
            delta: 0.0,
            premio: 0.0,
            hambre: 0.0,
            tabla: Vec::new(),
            huella: Vec::new(),
            capa: None,
            aparte: None,
            accion: -1,
            v_previo: None,
            impulso_previo: None,
            x: vec![0.0; n + 2],
            sesgo: vec![0.0; m.n_actos()],
        })
    }

    /// Con el resultado del propio desafío como premio.
    pub fn con_logro(mut self, c: &Option<ConfLogro>) -> Self {
        self.logro = c.as_ref().map(|c| Logro::nuevo(c, self.cerebro.precios()));
        self
    }

    pub fn entrada(&self) -> &[f64] {
        &self.x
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
        a.e_previa = None;
        a
    }

    /// Un paso: mira, aprende y elige. Devuelve el acto y lo que gastó (spikes, sinapsis).
    pub fn paso(&mut self, m: &mut impl Mundo) -> (usize, f64, f64) {
        let g = &self.g;
        let e = m.energia();
        let dn = impulso(g, &self.fx, e, 0.0, 0.0);
        let dp = self.impulso_previo.replace(dn).unwrap_or(dn);
        let mut r = g.g_recompensa * (dp - dn).min(dp);
        let antes = self.e_previa.replace(e).unwrap_or(e);
        if self.plano > 0.0 {
            r = self.plano * (e - antes);
        }
        let bien = self.acerto.take().map(|b| if b { 1.0 } else { -1.0 });
        if let (1, Some(x)) = (self.senal, bien) {
            r = x;
        }
        if let Some(l) = self.logro.as_mut() {
            r = l.paso(e, self.cerebro.actividad(), r);
            self.cerebro.bien = l.bien;
        }
        let hambre = (2.0 * (g.E_eq - e) / g.E_eq).clamp(0.0, 1.0);
        self.emo.paso(g, &self.fx, r, r.abs());
        let s = m.simbolo();
        self.cerebro.resultado(s.unwrap_or(0), s.is_some(), hambre, Some(e));
        let n = self.x.len();
        self.x.fill(0.0);
        m.codificar(self.accion, &mut self.x[..n - 2]);
        self.x[n - 2] = hambre;
        self.hambre = hambre;
        self.x[n - 1] = 1.0;
        let mut v = self.cerebro.percibir(&self.x);
        let lugar = m.margen().filter(|_| !self.tabla.is_empty()).map(|(d, f)| lugar(d, f));
        v += lugar.map_or(0.0, |i| self.tabla[i]);
        let x = &self.x;
        v += self.capa.as_mut().map_or(0.0, |q| q.ver(x));
        if let Some(q) = self.aparte.as_mut().filter(|_| !self.cerebro.congelada_()) {
            q.paso(&self.x, r);
        }
        if let Some(antes) = self.v_previo {
            let delta = match (self.senal, bien) {
                (2, Some(x)) => x,
                _ => r + self.cerebro.gamma * v - antes,
            };
            (self.delta, self.premio) = (delta, r);
            if !self.tabla.is_empty() && !self.cerebro.congelada_() {
                let x = delta.clamp(-5.0, 5.0);
                self.tabla.iter_mut().zip(&self.huella).for_each(|(w, e)| *w += 0.1 * x * e);
            }
            if let Some(q) = self.capa.as_mut().filter(|_| !self.cerebro.congelada_()) {
                q.aprender(delta.clamp(-5.0, 5.0));
            }
            self.cerebro.aprender(delta, self.emo.ganancia(g));
        }
        self.v_previo = Some(v);
        if let Some(q) = self.capa.as_mut() {
            q.anotar(self.cerebro.gamma * g.lam);
        }
        if let Some(i) = lugar {
            self.huella.resize(self.tabla.len(), 0.0);
            let k = self.cerebro.gamma * g.lam;
            self.huella.iter_mut().for_each(|e| *e *= k);
            self.huella[i] += 1.0;
        }
        let t = if self.sin_azar { 0.0 } else { self.emo.temperatura(g, &self.fx) };
        let a = self.cerebro.actuar(&self.sesgo, t);
        self.accion = a as i64;
        let (spk, syn) = self.cerebro.actividad();
        (self.cerebro.que_hace(a), spk, syn)
    }
}

/// Cuánto le sobra (de -3 a 6) por cuánto falta (de 1 a 12 o más).
pub fn lugar(dist: i32, falta: i32) -> usize {
    ((falta - dist.abs()).clamp(-3, 6) + 3) as usize * 12 + (falta.clamp(1, 12) - 1) as usize
}
pub const LUGARES: usize = 120;
