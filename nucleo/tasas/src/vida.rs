//! Una vida: un agente en su mundo, tantos pasos. Es una estructura cerrada que no comparte nada con otra: muchas corren a la vez, una
//! por hilo. La configuración y el resultado van en JSON; los nombres son los de la referencia.

use serde_json::{json, Value};

use crate::senales::ConfLogro;
use crate::agente::Agente;
use crate::agente_w4::{AgenteW4, GenesW4, Preparacion};
use crate::cerebro::{mayor, Cerebro, ConfCerebro, Genes};
use crate::mate::Funciones;
use crate::mundos::{acrobot, atrapar, breakout, buscar, carro, montana, pacman, pong, w4, Mundo};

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
    Pacman(pacman::Conf),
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
    /// Solo diagnóstico: `Agente::senal`.
    #[serde(default)]
    pub senal: u8,
    /// En estudio: `Agente::golpe_corta`.
    #[serde(default)]
    pub golpe_corta: bool,
    /// Solo diagnóstico: hasta este paso vive sin mirar adelante; desde ahí lo demás queda congelado y solo eso aprende. 0: no.
    #[serde(default)]
    pub adelante_desde: u64,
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

impl Ventana for carro::Carro {
    fn agregar(&self, r: &mut Value) {
        // solo para diagnosticar: el estado al terminar cada intento
        if std::env::var_os("BIOELASTIC_MODOS").is_some() {
            r["finales"] = json!(self.finales);
        }
    }
}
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
impl Ventana for pacman::Pacman {}

#[derive(Clone)]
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

fn vivir<M: Ventana + Clone>(nace: impl Fn(u64) -> M, c: ConfVida, fx: Funciones) -> Result<Value, String> {
    let mut m = nace(c.semilla);
    let mut ag = Agente::nuevo(&m, c.semilla, c.genes, c.cerebro, c.tendencia, fx)?.con_logro(&c.logro);
    (ag.senal, ag.golpe_corta) = (c.senal, c.golpe_corta);
    let (mut spk, mut syn, mut vs) = (0.0, 0.0, 0.0);
    let mut serie = Vec::new();
    let mut registro: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(if c.registrar { c.pasos as usize } else { 0 });
    let mut sin_energia = None;
    // diagnóstico, no cambia la vida: en cada intento, si la misma red eligiendo siempre lo que prefiere lo habría logrado, y cuántas veces
    // el acto no fue el preferido: (el intento sin azar, actos no preferidos, pasos)
    let mira = std::env::var_os("BIOELASTIC_FALLOS").is_some();
    let mut fallos: Vec<(Option<Value>, u32, u32)> = Vec::new();
    let mut hechos = usize::MAX;
    let cuantos = |m: &M| m.episodios().len();
    let desvio = std::env::var_os("BIOELASTIC_DESVIO").is_some();
    let mut desvios: Vec<Value> = Vec::new();
    let modos = std::env::var_os("BIOELASTIC_MODOS").is_some();
    let mut modo: Vec<u8> = Vec::new();
    if c.adelante_desde > 0 {
        ag.cerebro.adelante_modo = 0;
    }
    for t in 1..=c.pasos {
        if t == c.adelante_desde {
            ag.cerebro.congelar(false);
            ag.cerebro.adelante_modo = 2;
        }
        if mira && hechos != cuantos(&m) {
            hechos = cuantos(&m);
            let (mut q, mut w) = (ag.para_examen(), m.clone());
            q.sin_azar = true;
            let mut tope = 2000;
            while tope > 0 && cuantos(&w) == hechos && w.vivo() {
                let (a, s, y) = q.paso(&mut w);
                w.paso(a, s, y);
                tope -= 1;
            }
            fallos.push((json!(w.episodios()).get(hechos).cloned(), 0, 0));
        }
        let foto = (desvio && t as f64 > 0.8 * c.pasos as f64).then(|| (ag.clone(), m.clone()));
        let (a, s, y) = ag.paso(&mut m);
        if let Some((q0, m0)) = foto {
            // ¿cae la copia que desde acá hace siempre lo que prefiere? ¿y si antes hace una vez lo que no prefiere?
            let z = &ag.cerebro.logit;
            let pref = (0..z.len()).fold(0, |b, i| if z[i] > z[b] { i } else { b });
            let mira_cae = std::env::var_os("BIOELASTIC_SIN_COPIAS").is_none();
            let cae = |forzado: Option<usize>| {
                if !mira_cae {
                    return false;
                }
                let (mut q, mut w) = (q0.para_examen(), m0.clone());
                q.sin_azar = true;
                let n0 = cuantos(&w);
                for k in 0..80 {
                    let (a, s, y) = q.paso(&mut w);
                    let a = if let (0, Some(f)) = (k, forzado) {
                        q.accion = f as i64;
                        f
                    } else {
                        a
                    };
                    w.paso(a, s, y);
                    if cuantos(&w) > n0 {
                        return true;
                    }
                }
                false
            };
            let otro = (0..z.len()).filter(|i| *i != pref).fold(usize::MAX, |b, i| if b == usize::MAX || z[i] > z[b] { i } else { b });
            let d = ag.cerebro.pi.clone();
            desvios.push(json!([t, a, pref, d[pref], d[otro], z[pref] - z[otro], ag.cerebro.valor, cae(None) as u8, cae(Some(otro)) as u8, cuantos(&m),
                (ag.cerebro.error <= ag.cerebro.error_lento) as u8, ag.cerebro.v_media, (ag.cerebro.v_cuad - ag.cerebro.v_media * ag.cerebro.v_media).max(0.0).sqrt()]));
        }
        if mira {
            let z = &ag.cerebro.logit;
            let f = fallos.last_mut().unwrap();
            f.1 += z.iter().any(|v| *v > z[a]) as u32;
            f.2 += 1;
        }
        spk += s;
        syn += y;
        vs += s;
        if c.senal > 0 {
            ag.acerto = m.maestro().map(|b| b[a]);
        }
        m.paso(a, s, y);
        m.anotar();
        if c.registrar {
            registro.push((a, s, y, m.energia(), ag.cerebro.valor));
        }
        if modos {
            // 0 aprende, 1 se examina, 2 en reposo con azar, 3 en reposo sin azar, 4 practica en una copia, 5 a prueba
            let c = &ag.cerebro;
            let r = c.ramas.as_ref();
            let u = c.suf.as_ref().map_or(0, |u| {
                if r.is_some_and(|r| r.practicando()) {
                    4
                } else if r.is_some_and(|r| r.prueba) {
                    5
                } else if u.cerrada {
                    2 + u.serena as u8
                } else {
                    u.examen as u8
                }
            });
            modo.push(u);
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
    if desvio {
        r["desvios"] = json!(desvios);
    }
    if modos {
        r["modos"] = json!(modo);
        r["historia"] = json!(ag.cerebro.ramas.as_ref().map(|r| r.historia.clone()));
    }
    if mira {
        r["fallos"] = json!(fallos);
    }
    if std::env::var_os("BIOELASTIC_SORTEOS").is_some() {
        for k in [0, -1, -2, -3] {
            let mut q = ag.clone();
            q.cerebro.sorteo = k;
            r["sorteos"][k.to_string()] = examinar(&q, nace(c.semilla + 500_000), false, 4 * c.examen);
        }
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
    q.senal = 0;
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
        ConfMundo::Pacman(k) => vivir(|s| pacman::Pacman::nuevo(k.clone(), s), c, fx),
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
    let traza = std::env::var_os("BIOELASTIC_TRAZA_W4").is_some();
    let desvio = std::env::var_os("BIOELASTIC_DESVIO").is_some();
    let mut desvios: Vec<Value> = Vec::new();
    let (mut vm, mut vv) = (0.0f64, 0.0f64);
    let mut paso_a_paso: Vec<(f64, usize, u8, usize, u8, f64, i8, u8, u8, f64)> = Vec::new();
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
        let foto = (desvio && t > c.crianza).then(|| (ag.clone(), m.clone()));
        let (a, resp, s, y) = ag.paso(&m);
        if let Some((q0, m0)) = foto {
            let q = &ag.cerebro;
            let (v, p) = (q.valor, q.preferido());
            let bajo = v < vm - (vv - vm * vm).max(0.0).sqrt();
            let cumple = q.error <= q.error_lento;
            vm += (v - vm) / 1000.0;
            vv += (v * v - vv) / 1000.0;
            let mut f = json!([t, a, p, v, vm, bajo as u8, cumple as u8, m.v.e, q.pi[p]]);
            if bajo && a != p {
                // las dos siguen 300 pasos desde acá: una como fue, la otra haciendo esta vez lo que prefería
                let sigue = |forzar: bool| {
                    let (mut q, mut w) = (q0.clone(), m0.clone());
                    q.cerebro.forzar = forzar;
                    let mut e = Vec::new();
                    for k in 1..=300 {
                        let (a, r, s, y) = q.paso(&w);
                        w.paso(a, r, s, y);
                        if k == 50 || k == 300 {
                            e.push(w.v.e);
                        }
                        if w.causa.is_some() {
                            e.resize(2, 0.0);
                            break;
                        }
                    }
                    e
                };
                f.as_array_mut().unwrap().extend([json!(sigue(false)), json!(sigue(true))]);
            }
            desvios.push(f);
        }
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
        if traza {
            let q = &ag.cerebro;
            let rol = |f: usize| match m.c.fuentes[f] {
                w4::Rol::Real => 0,
                w4::Rol::Falsa => 1,
                _ => 2,
            };
            let ok = m.apuesta.map_or(-1, |x| x.1 as i8);
            let bien = (mayor(&ag.pred) == m.simbolo[fuente]) as u8;
            let s = q.suf.as_ref().unwrap();
            let max = q.pi.iter().copied().fold(0.0, f64::max);
            paso_a_paso.push((m.v.e, fuente, rol(fuente), a, s.cerrada as u8, q.falta, ok, bien, s.fallo as u8, max));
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
    if desvio {
        r["desvios"] = json!(desvios);
    }
    if traza {
        r["traza"] = json!(paso_a_paso);
        r["ramas"] = json!(cer.ramas.as_ref().map(|r| r.historia.clone()));
    }
    if c.registrar {
        r["registro"] = json!(registro);
    }
    if c.estado {
        r["estado"] = estado(cer);
    }
    Ok(r)
}
