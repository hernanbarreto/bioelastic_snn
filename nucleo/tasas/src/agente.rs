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
    /// Solo diagnóstico: le dicen si el acto anterior era bueno. 1: eso es el premio; 2: es el error con que aprende, sin pasar por el crítico.
    pub senal: u8,
    pub acerto: Option<bool>,
    /// En estudio: un golpe (el mundo le quitó energía) cierra la cuenta. Lo que venga después no compensa lo que hizo antes: no suma lo que espera del
    /// paso siguiente y borra las trazas. Nadie le avisa que terminó un intento: lo lee en su energía y su gasto, como suficiencia.rs.
    pub golpe_corta: bool,
    e_previa: Option<f64>,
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
            senal: 0,
            acerto: None,
            golpe_corta: false,
            e_previa: None,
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
        let (spk, syn) = self.cerebro.actividad();
        let [b, cs, cy] = self.cerebro.precios();
        let gasto = b + cs * spk + cy * syn;
        let golpe = self.e_previa.replace(e).is_some_and(|antes| self.golpe_corta && e - antes + gasto < -0.01 * gasto);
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
        self.x[n - 1] = 1.0;
        let v = self.cerebro.percibir(&self.x);
        if let Some(antes) = self.v_previo {
            let delta = match (self.senal, bien) {
                (2, Some(x)) => x,
                _ if golpe => r - antes,
                _ => r + self.cerebro.gamma * v - antes,
            };
            self.cerebro.aprender(delta, self.emo.ganancia(g));
            if golpe {
                self.cerebro.ea.fill(0.0);
                self.cerebro.ec.fill(0.0);
            }
        }
        self.v_previo = Some(v);
        let t = if self.sin_azar { 0.0 } else { self.emo.temperatura(g, &self.fx) };
        let a = self.cerebro.actuar(&self.sesgo, t);
        self.accion = a as i64;
        let (spk, syn) = self.cerebro.actividad();
        (self.cerebro.que_hace(a), spk, syn)
    }
}
