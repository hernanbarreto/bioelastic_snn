//! Una vida: un agente en su mundo, tantos pasos. Es una estructura cerrada que no comparte nada con otra: muchas corren a la vez, una
//! por hilo. La configuración y el resultado van en JSON; los nombres son los de la referencia.

use serde_json::{json, Value};

use crate::agente::Agente;
use crate::cerebro::{Cerebro, ConfCerebro, Genes};
use crate::mate::Funciones;
use crate::mundos::{acrobot, atrapar, carro, montana, pong, Mundo};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(tag = "tipo", content = "cfg", rename_all = "lowercase")]
pub enum ConfMundo {
    Pong(pong::Conf),
    Carro(carro::Conf),
    Montana(montana::Conf),
    Acrobot(acrobot::Conf),
    Atrapar(atrapar::Conf),
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfVida {
    pub mundo: ConfMundo,
    pub semilla: u64,
    pub genes: Genes,
    pub cerebro: ConfCerebro,
    #[serde(default)]
    pub tendencia: f64,
    pub pasos: u64,
    #[serde(default)]
    pub serie: u64,
    /// Guarda, paso a paso, acto, spikes, sinapsis, energía y valor (para comparar con la referencia).
    #[serde(default)]
    pub registrar: bool,
    /// Devuelve los pesos y las medias al final.
    #[serde(default)]
    pub estado: bool,
}

/// Lo que queda de la red: para comparar con la referencia y para seguir una vida en otro lado.
pub fn estado(c: &Cerebro) -> Value {
    let f = &c.red.forma;
    let v = |x: &[f32]| x.iter().map(|a| *a as f64).collect::<Vec<_>>();
    let capas = 1..=f.capas();
    let mut e = json!({
        "W": capas.clone().map(|l| v(&c.red.w[f.rw(l)])).collect::<Vec<_>>(),
        "b": capas.clone().map(|l| v(&c.red.b[f.rb(l)])).collect::<Vec<_>>(),
        "H": capas.map(|l| c.circuitos[l].as_ref().map(|k| v(&k.h))).collect::<Vec<_>>(),
        "W_a": c.wa, "w_c": c.wc, "eleg_a": c.ea, "eleg_c": c.ec,
        "balance": c.balance, "error": c.error, "error_lento": c.error_lento, "aprendiendo": c.aprendiendo,
    });
    if let Some((h, _)) = c.sueno() {
        let a = &h.asambleas;
        e["debil"] = json!(a.iter().map(|a| a.debil).collect::<Vec<_>>());
        e["ref"] = json!(a.iter().map(|a| a.referencia).collect::<Vec<_>>());
    }
    e
}

pub fn resumen_sueno(c: &Cerebro) -> Value {
    match c.sueno() {
        None => Value::Null,
        Some((h, v)) => json!({
            "asambleas": h.asambleas.len(), "contextos_abiertos": h.contextos_abiertos, "episodios": h.n_episodios(),
            "confirmados": h.confirmados, "refutados": h.refutados, "bytes_memoria": h.bytes_memoria(),
            "sondas": v.sondas, "muestras_sonda": v.muestras_sonda, "alarmas": v.alarmas, "habituaciones": v.habituaciones,
            "ausentes_sondeadas": v.ausentes_sondeadas, "brecha_fidelidad": v.brecha, "fiel": v.fiel(),
        }),
    }
}

/// Lo que se anota en cada ventana de `serie` pasos, además de los spikes por paso.
trait Ventana: Mundo {
    /// Al final de cada paso.
    fn anotar(&mut self) {}
    /// La fila de la ventana: [paso, spikes por paso, energía] o la propia del mundo.
    fn fila(&mut self, t: u64, spk: f64) -> Value {
        json!([t, spk, self.energia()])
    }
    fn agregar(&self, _r: &mut Value) {}
}

impl Ventana for carro::Carro {}
impl Ventana for montana::Montana {}
impl Ventana for acrobot::Acrobot {}
impl Ventana for atrapar::Atrapar {}

struct PongAnotado {
    m: pong::Pong,
    golpes: u64,
    errores: u64,
}

impl Mundo for PongAnotado {
    fn n_sentidos(&self) -> usize {
        self.m.n_sentidos()
    }
    fn n_actos(&self) -> usize {
        self.m.n_actos()
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        self.m.codificar(previa, x)
    }
    fn simbolo(&mut self) -> Option<usize> {
        self.m.simbolo()
    }
    fn energia(&self) -> f64 {
        self.m.energia()
    }
    fn paso(&mut self, a: usize, spk: f64, syn: f64) {
        self.m.paso(a, spk, syn)
    }
    fn t(&self) -> u64 {
        self.m.t
    }
    fn gasto(&self) -> f64 {
        self.m.gasto
    }
    fn vivo(&self) -> bool {
        self.m.vivo
    }
}

impl Ventana for PongAnotado {
    fn anotar(&mut self) {
        self.golpes += self.m.golpe as u64;
        self.errores += self.m.error as u64;
    }
    fn fila(&mut self, t: u64, spk: f64) -> Value {
        let f = json!([t, self.golpes, self.errores, spk, self.m.e, self.m.nivel]);
        self.golpes = 0;
        self.errores = 0;
        f
    }
    fn agregar(&self, r: &mut Value) {
        let m = &self.m;
        r["vivo"] = json!(m.vivo);
        r["rallies"] = json!(m.peloteos.iter().map(|p| (p.0, p.1.unwrap_or(m.t), p.2, p.3)).collect::<Vec<_>>());
        r["eventos"] = json!(m.eventos);
        r["cambios"] = json!(m.cambios);
        r["bloques_subida"] = json!(m.bloques_subida);
        r["nivel_final"] = json!(m.nivel);
    }
}

fn vivir(mut m: impl Ventana, c: ConfVida, fx: Funciones) -> Result<Value, String> {
    let mut ag = Agente::nuevo(&m, c.semilla, c.genes, c.cerebro, c.tendencia, fx)?;
    let (mut spk, mut syn, mut vs) = (0.0, 0.0, 0.0);
    let mut serie = Vec::new();
    let mut registro: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(if c.registrar { c.pasos as usize } else { 0 });
    let mut sin_energia = None;
    for t in 1..=c.pasos {
        let (a, s, y) = ag.paso(&mut m);
        spk += s;
        syn += y;
        vs += s;
        m.paso(a, s, y);
        m.anotar();
        if c.registrar {
            registro.push((a, s, y, m.energia(), ag.cerebro.valor));
        }
        if sin_energia.is_none() && m.energia() <= 0.0 {
            sin_energia = Some(t);
        }
        if c.serie > 0 && t % c.serie == 0 {
            serie.push(m.fila(t, vs / c.serie as f64));
            vs = 0.0;
        }
        if !m.vivo() {
            break;
        }
    }
    let n = m.t().max(1) as f64;
    let cer = &ag.cerebro;
    let mut r = json!({
        "pasos": m.t(), "E_final": m.energia(), "t_sin_energia": sin_energia, "spikes_por_paso": spk / n, "sinapsis_por_paso": syn / n,
        "gasto": m.gasto(), "serie": serie, "episodios": m.episodios(), "cuenta": cer.cuenta, "sueno": resumen_sueno(cer),
        "pasos_acotados": cer.acotados(),
    });
    m.agregar(&mut r);
    if let Some(s) = &cer.suf {
        r["suficiencia"] = json!({"cambios": s.cambios, "fallos": s.fallos, "cerrada": s.cerrada});
    }
    if c.registrar {
        r["registro"] = json!(registro);
    }
    if c.estado {
        r["estado"] = estado(cer);
    }
    Ok(r)
}

/// Corre una vida entera.
pub fn correr(c: ConfVida, fx: Funciones) -> Result<Value, String> {
    let s = c.semilla;
    match c.mundo.clone() {
        ConfMundo::Pong(k) => vivir(PongAnotado { m: pong::Pong::nuevo(k, s, fx), golpes: 0, errores: 0 }, c, fx),
        ConfMundo::Carro(k) => vivir(carro::Carro::nuevo(k, s, fx), c, fx),
        ConfMundo::Montana(k) => vivir(montana::Montana::nueva(k, s, fx), c, fx),
        ConfMundo::Acrobot(k) => vivir(acrobot::Acrobot::nuevo(k, s, fx), c, fx),
        ConfMundo::Atrapar(k) => vivir(atrapar::Atrapar::nuevo(k, s), c, fx),
    }
}
