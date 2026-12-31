//! Una vida: un agente en su mundo, tantos pasos. Es una estructura cerrada que no comparte nada con otra: muchas corren a la vez, una
//! por hilo. La configuración y el resultado van en JSON; los nombres son los de la referencia.

use serde_json::{json, Value};

use crate::senales::ConfLogro;
use crate::agente::Agente;
use crate::agente_w4::{AgenteW4, GenesW4, Preparacion};
use crate::cerebro::{mayor, Cerebro, ConfCerebro, Genes};
use crate::mate::Funciones;
use crate::mundos::{acrobot, atrapar, breakout, buscar, carro, montana, pong, w4, Mundo};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(tag = "tipo", content = "cfg", rename_all = "lowercase")]
pub enum ConfMundo {
    Pong(pong::Conf),
    Carro(carro::Conf),
    Montana(montana::Conf),
    Acrobot(acrobot::Conf),
    Atrapar(atrapar::Conf),
    Breakout(breakout::Conf),
    Buscar(buscar::Conf),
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
    /// El resultado del propio desafío como premio.
    #[serde(default)]
    pub logro: Option<ConfLogro>,
    pub pasos: u64,
    #[serde(default)]
    pub serie: u64,
    /// Pasos de cada examen al terminar la vida, con la red congelada: con su azar y eligiendo lo mejor. 0: no se examina.
    #[serde(default)]
    pub examen: u64,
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
        "Y": (1..f.capas()).map(|l| v(&c.red.y[f.ry(l)])).collect::<Vec<_>>(),
        "H": capas.map(|l| c.circuitos[l].as_ref().map(|k| v(&k.h))).collect::<Vec<_>>(),
        "W_a": c.wa, "w_c": c.wc, "eleg_a": c.ea, "eleg_c": c.ec,
        "balance": c.balance, "error": c.error, "error_lento": c.error_lento, "aprendiendo": c.aprendiendo,
    });
    if let Some(q) = &c.expl {
        e["explorar"] = json!({"u": q.u, "e": q.e, "v": q.v, "p": q.p, "delta": q.delta, "W": q.wx, "potencia": c.potencia, "cobrado": c.cobrado});
    }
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
            // las muestras de vigilia son los eventos de plasticidad; cada alarma es un sueño por dormir
            "suenos": v.alarmas, "repasos": c.cuenta.repasos, "repasos_por_muestra": c.cuenta.repasos / c.cuenta.eventos.max(1.0),
            "floats_memoria": h.floats() + 3 * h.asambleas.len(),
            "sonda_por_muestra": v.muestras_sonda as f64 / c.cuenta.eventos.max(1.0),
            "asambleas": h.asambleas.len(), "contextos_abiertos": h.contextos_abiertos, "episodios": h.n_episodios(),
            "confirmados": h.confirmados, "refutados": h.refutados, "bytes_memoria": h.bytes_memoria(),
            "sondas": v.sondas, "muestras_sonda": v.muestras_sonda, "alarmas": v.alarmas, "habituaciones": v.habituaciones,
            "ausentes_sondeadas": v.ausentes_sondeadas, "brecha_fidelidad": v.brecha, "fiel": v.fiel(),
        }),
    }
}

/// Lo que se anota en cada ventana de `serie` pasos, además de los spikes por paso.
pub(crate) trait Ventana: Mundo {
    /// Al final de cada paso.
    fn anotar(&mut self) {}
    /// La fila de la ventana: [paso, spikes por paso, energía] o la propia del mundo.
    fn fila(&mut self, t: u64, spk: f64) -> Value {
        json!([t, spk, self.energia()])
    }
    fn agregar(&self, _r: &mut Value) {}
}

impl Ventana for carro::Carro {}
impl Ventana for montana::Montana {
    fn agregar(&self, r: &mut Value) {
        if !self.c.rivales.is_empty() {
            r["gastado"] = json!(self.gastado);
        }
    }
}
impl Ventana for acrobot::Acrobot {
    fn agregar(&self, r: &mut Value) {
        if !self.c.rivales.is_empty() {
            r["gastado"] = json!(self.gastado);
        }
    }
}
impl Ventana for atrapar::Atrapar {}
impl Ventana for breakout::Breakout {}
impl Ventana for buscar::Buscar {}

pub(crate) struct PongAnotado {
    pub m: pong::Pong,
    pub golpes: u64,
    pub errores: u64,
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

fn vivir<M: Ventana>(nace: impl Fn(u64) -> M, c: ConfVida, fx: Funciones) -> Result<Value, String> {
    let mut m = nace(c.semilla);
    let mut ag = Agente::nuevo(&m, c.semilla, c.genes, c.cerebro, c.tendencia, fx)?.con_logro(&c.logro);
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
    let mut r = resumir(&m, &ag, spk, syn, serie, sin_energia, c.estado);
    if c.registrar {
        r["registro"] = json!(registro);
    }
    for (nombre, sin_azar) in [("azar", false), ("mejor", true)] {
        if c.examen > 0 {
            r["examen"][nombre] = examinar(&ag, nace(c.semilla + 500_000), sin_azar, c.examen);
        }
    }
    Ok(r)
}

/// Una copia congelada juega en un mundo nuevo: lo que sabe, sin aprender ni explorar; con `sin_azar`, eligiendo siempre lo mejor.
fn examinar(ag: &Agente, mut m: impl Ventana, sin_azar: bool, pasos: u64) -> Value {
    let mut q = ag.para_examen();
    q.sin_azar = sin_azar;
    for _ in 0..pasos {
        let (a, s, y) = q.paso(&mut m);
        m.paso(a, s, y);
        m.anotar();
        if !m.vivo() {
            break;
        }
    }
    let mut r = json!({"episodios": m.episodios(), "pasos": m.t()});
    m.agregar(&mut r);
    r
}

/// Lo que se devuelve de una vida.
pub(crate) fn resumir(m: &impl Ventana, ag: &Agente, spk: f64, syn: f64, serie: Vec<Value>, sin_energia: Option<u64>, con_estado: bool) -> Value {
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
    if let Some(q) = &cer.ramas {
        r["ramas"] = json!(q.historia);
    }
    if con_estado {
        r["estado"] = estado(cer);
    }
    r
}

/// Corre una vida entera.
pub fn correr(c: ConfVida, fx: Funciones) -> Result<Value, String> {
    match c.mundo.clone() {
        ConfMundo::Pong(k) => vivir(|s| PongAnotado { m: pong::Pong::nuevo(k.clone(), s, fx), golpes: 0, errores: 0 }, c, fx),
        ConfMundo::Carro(k) => vivir(|s| carro::Carro::nuevo(k.clone(), s, fx), c, fx),
        ConfMundo::Montana(k) => vivir(|s| montana::Montana::nueva(k.clone(), s, fx), c, fx),
        ConfMundo::Acrobot(k) => vivir(|s| acrobot::Acrobot::nuevo(k.clone(), s, fx), c, fx),
        ConfMundo::Atrapar(k) => vivir(|s| atrapar::Atrapar::nuevo(k.clone(), s), c, fx),
        ConfMundo::Breakout(k) => vivir(|s| breakout::Breakout::nuevo(k.clone(), s), c, fx),
        ConfMundo::Buscar(k) => vivir(|s| buscar::Buscar::nuevo(k.clone(), s), c, fx),
    }
}

/// Un juego donde llegar antes importa.
trait Carrera: Ventana {
    fn primero(&mut self, si: bool);
    /// (terminó un intento, y llegó)
    fn termino(&self) -> (bool, bool);
}

impl Carrera for montana::Montana {
    fn primero(&mut self, si: bool) {
        self.primero = Some(si);
    }
    fn termino(&self) -> (bool, bool) {
        (self.nuevo, self.fin)
    }
}

impl Carrera for acrobot::Acrobot {
    fn primero(&mut self, si: bool) {
        self.primero = Some(si);
    }
    fn termino(&self) -> (bool, bool) {
        (self.nuevo, self.fin)
    }
}

/// Dos redes en el mismo mundo. Cada una vive sola sus primeros `solas` pasos; después largan juntas cada intento, y el premio es de la que llega primero.
/// Empatar paga a las dos. La que termina espera a la otra para volver a largar, sin gastar.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfPareja {
    pub vidas: [ConfVida; 2],
    #[serde(default)]
    pub semilla: u64,
    pub solas: u64,
}

fn competir<M: Carrera>(mut m: [M; 2], c: ConfPareja, fx: Funciones) -> Result<Value, String> {
    let (pasos, solas) = (c.vidas[0].pasos, c.solas);
    let mut ag = Vec::new();
    for (m, c) in m.iter().zip(c.vidas) {
        ag.push(Agente::nuevo(m, c.semilla, c.genes, c.cerebro, c.tendencia, fx)?.con_logro(&c.logro));
    }
    let mut desde = [0; 2];
    for i in 0..2 {
        while m[i].t() < solas || !m[i].termino().0 {
            let (a, s, y) = ag[i].paso(&mut m[i]);
            m[i].paso(a, s, y);
        }
        desde[i] = m[i].episodios().len();
    }
    while m[0].t() < pasos && m[1].t() < pasos {
        let (mut corre, mut llego) = ([true; 2], [false; 2]);
        while corre[0] || corre[1] {
            let antes = llego;
            for i in 0..2 {
                if corre[i] {
                    m[i].primero(!antes[1 - i]);
                    let (a, s, y) = ag[i].paso(&mut m[i]);
                    m[i].paso(a, s, y);
                    let (fin, si) = m[i].termino();
                    (corre[i], llego[i]) = (!fin, si);
                }
            }
        }
    }
    let r: Vec<Value> = (0..2)
        .map(|i| {
            let mut r = resumir(&m[i], &ag[i], 0.0, 0.0, Vec::new(), None, false);
            r["desde"] = json!(desde[i]);
            r
        })
        .collect();
    Ok(json!(r))
}

pub fn correr_pareja(c: ConfPareja, fx: Funciones) -> Result<Value, String> {
    let s = [c.vidas[0].semilla, c.vidas[1].semilla];
    match (c.vidas[0].mundo.clone(), c.vidas[1].mundo.clone()) {
        (ConfMundo::Montana(a), ConfMundo::Montana(b)) => competir([montana::Montana::nueva(a, s[0], fx), montana::Montana::nueva(b, s[1], fx)], c, fx),
        (ConfMundo::Acrobot(a), ConfMundo::Acrobot(b)) => competir([acrobot::Acrobot::nuevo(a, s[0], fx), acrobot::Acrobot::nuevo(b, s[1], fx)], c, fx),
        _ => Err("compiten en MountainCar o en Acrobot, las dos en el mismo".into()),
    }
}

/// Una vida de W4 (`experiments/exp_necesidad.py`, vida): la crianza sostiene al agente y después vive de lo que apuesta.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfVidaW4 {
    pub mundo: w4::Conf,
    pub semilla_mundo: u64,
    pub semilla: u64,
    pub genes: Genes,
    pub genes_w4: GenesW4,
    pub preparacion: Preparacion,
    pub cerebro: ConfCerebro,
    pub tendencia: f64,
    /// El resultado del propio desafío como premio.
    #[serde(default)]
    pub logro: Option<ConfLogro>,
    pub horizonte: u64,
    pub crianza: u64,
    #[serde(rename = "E_cria")]
    pub e_cria: f64,
    pub racion_max: f64,
    pub ventana_actividad: u64,
    pub registrar: bool,
    pub estado: bool,
}

/// Devuelve lo que se fue anotando; las medidas salen de ahí en Python, con el código de la referencia.
pub fn correr_w4(c: ConfVidaW4, fx: Funciones) -> Result<Value, String> {
    let k = c.mundo.fuentes.len();
    let mut ag = AgenteW4::nuevo(k, c.semilla, c.genes, c.genes_w4, &c.preparacion, c.cerebro, c.tendencia, fx)?.con_logro(&c.logro);
    let mut m = w4::W4::nuevo(c.mundo, c.semilla_mundo);
    let (mut gasto, mut racion, mut ingreso, mut spk, mut syn) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut apuestas = [[0u64; 2]; 3];
    let mut pred: Vec<(u64, u8)> = Vec::with_capacity(c.horizonte as usize);
    let (mut serie_e, mut serie_act, mut cambios) = (Vec::new(), Vec::new(), Vec::new());
    let mut registro: Vec<(usize, usize, f64, f64, f64, f64)> = Vec::new();
    let (mut spk_v, mut n_v) = (0.0, 0u64);
    let mut h_v = vec![0f64; ag.cerebro.ocultas_vistas().len()];
    let mut destete = None;
    let mut t = 0;
    while t < c.horizonte {
        if t < c.crianza {
            let r = c.racion_max.min((c.e_cria - m.contenido()).max(0.0));
            if r > 0.0 {
                m.pagar(r);
                racion += r;
            }
        }
        let fuente = m.fuente;
        let antes = m.cambios;
        let (a, resp, s, y) = ag.paso(&m);
        m.paso(a, resp, s, y);
        t += 1;
        if c.registrar {
            registro.push((a, resp, s, y, m.v.e, ag.cerebro.valor));
        }
        if m.cambios > antes {
            cambios.push((t, if m.ultimo_nuevo { "nueva" } else { "vuelve" }));
        }
        if t == c.crianza && m.causa.is_none() {
            destete = Some(m.flujos);
        }
        if let Some((f, ok)) = m.apuesta {
            let (i, e) = match m.c.fuentes[f] {
                w4::Rol::Real => (0, m.c.k_pago),
                w4::Rol::Falsa => (1, 0.0),
                _ => (2, m.c.k_toxico),
            };
            apuestas[i][0] += 1;
            apuestas[i][1] += ok as u64;
            if ok {
                ingreso += e;
            }
        }
        if m.causa.is_some() {
            break;
        }
        gasto += m.gasto_paso;
        spk += s;
        syn += y;
        if m.c.fuentes[fuente] == w4::Rol::Real {
            pred.push((t, (mayor(&ag.pred) == m.simbolo[fuente]) as u8));
        }
        if t % 100 == 0 {
            serie_e.push(m.v.e);
        }
        n_v += 1;
        for (h, x) in h_v.iter_mut().zip(ag.cerebro.ocultas_vistas()) {
            *h += x;
        }
        if t % c.ventana_actividad == 0 {
            let q = ag.cerebro.cuenta.spk_percibir;
            let quietas = h_v.iter().map(|h| h / n_v as f64).filter(|h| *h > 0.95 || *h < 0.01).count();
            serie_act.push((t, (q - spk_v) / n_v as f64, quietas as f64 / h_v.len() as f64));
            spk_v = q;
            h_v.fill(0.0);
            n_v = 0;
        }
    }
    let cer = &ag.cerebro;
    let mut r = json!({
        "t": t, "causa": m.causa, "gasto": gasto, "racion": racion, "ingreso": ingreso, "spikes": spk, "sinapsis": syn,
        "apuestas": {"real": apuestas[0], "falsa": apuestas[1], "toxica": apuestas[2]}, "pred": pred, "serie_E": serie_e,
        "serie_act": serie_act, "cambios": cambios, "flujos": m.flujos, "flujos_destete": destete, "cuenta": cer.cuenta,
        "sueno": resumen_sueno(cer), "pasos_acotados": cer.acotados(),
    });
    if c.registrar {
        r["registro"] = json!(registro);
    }
    if c.estado {
        r["estado"] = estado(cer);
    }
    Ok(r)
}
