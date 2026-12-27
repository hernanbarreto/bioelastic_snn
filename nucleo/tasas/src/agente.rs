//! El agente de los juegos (`juegos.AgenteCerebro` y `pong.AgentePong`): la recompensa es la reducción del impulso de energía.

use crate::azar::Azar;
use crate::cerebro::{Cerebro, ConfCerebro, Genes};
use crate::mate::Funciones;
use crate::mundos::Mundo;
use crate::senales::{impulso, Emocion};

pub struct Agente {
    pub cerebro: Cerebro,
    g: Genes,
    fx: Funciones,
    pub emo: Emocion,
    accion: i64,
    v_previo: Option<f64>,
    impulso_previo: Option<f64>,
    x: Vec<f64>,
    sesgo: Vec<f64>,
}

impl Agente {
    pub fn nuevo(m: &impl Mundo, semilla: u64, g: Genes, c: ConfCerebro, tendencia: f64, fx: Funciones) -> Result<Self, String> {
        let n = m.n_sentidos();
        Ok(Self {
            cerebro: Cerebro::nuevo(n + 2, m.n_actos(), (0..n).collect(), g.clone(), c, Azar::semilla(semilla), fx)?,
            g,
            fx,
            emo: Emocion::nueva(tendencia),
            accion: -1,
            v_previo: None,
            impulso_previo: None,
            x: vec![0.0; n + 2],
            sesgo: vec![0.0; m.n_actos()],
        })
    }

    /// Un paso: mira, aprende y elige. Devuelve el acto y lo que gastó (spikes, sinapsis).
    pub fn paso(&mut self, m: &mut impl Mundo) -> (usize, f64, f64) {
        let g = &self.g;
        let e = m.energia();
        let dn = impulso(g, e, 0.0, 0.0);
        let dp = self.impulso_previo.replace(dn).unwrap_or(dn);
        let r = g.g_recompensa * (dp - dn).min(dp);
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
            self.cerebro.aprender(r + g.gamma * v - antes, self.emo.ganancia(g));
        }
        self.v_previo = Some(v);
        let a = self.cerebro.actuar(&self.sesgo, self.emo.temperatura(g, &self.fx));
        self.accion = a as i64;
        let (spk, syn) = self.cerebro.actividad();
        (a, spk, syn)
    }
}
