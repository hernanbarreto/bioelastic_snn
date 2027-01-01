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
    /// Solo diagnóstico: con qué pesos y sesgos nacen las ocultas, por capa. Con `eta` 0, quedan fijas.
    #[serde(default)]
    pub ocultas_dadas: Vec<(Vec<f32>, Vec<f32>)>,
    /// Solo diagnóstico: con qué pesos nace lo que elige; vacío, en 0.
    #[serde(default)]
    pub actor_dado: Vec<f64>,
    /// Solo diagnóstico: hasta qué paso, y en qué fracción de los pasos, el acto es el del programa que sabe jugar.
    #[serde(default)]
    pub guia: (u64, f64),
    /// Solo diagnóstico: los pasos, desde y hasta, en que se anota cada decisión con lo que el crítico esperaría de cada acto.
    #[serde(default)]
    pub decisiones: (u64, u64),
    #[serde(default)]
    pub entradas: bool,
    /// Solo diagnóstico: compara los tres actos con el paso siguiente que calcula el juego y lo que el crítico espera de cada uno: cuánto pesa (0, no), y si
    /// se suma al error del crítico.
    #[serde(default)]
    pub compara: (f64, bool),
    /// Compara solo si los actos difieren en más que esto; negativo, en más que tantas veces la duda del crítico aparte.
    #[serde(default)]
    pub compara_si: f64,
    /// Desde qué paso compara.
    #[serde(default)]
    pub compara_desde: u64,
    /// En estudio: el crítico aparte que compara los actos: unidades, los dos pasos, hasta dónde mira y cuántas transiciones repasa por paso.
    #[serde(default)]
    pub aparte: Option<(usize, f64, f64, f64, usize)>,
    /// En estudio: la capa propia del crítico: unidades, y el paso de su lectura y de sus ocultas.
    #[serde(default)]
    pub capa_critico: Option<(usize, f64, f64)>,
    /// Solo diagnóstico: `Agente::tabla`.
    #[serde(default)]
    pub ve_si_llega: bool,
    /// Solo diagnóstico: `Agente::senal`.
    #[serde(default)]
    pub senal: u8,
    /// Solo diagnóstico: `Agente::plano`.
    #[serde(default)]
    pub plano: f64,
    /// El mundo del examen, si no es el de la vida: sin las ayudas del diagnóstico.
    #[serde(default)]
    pub examen_mundo: Option<ConfMundo>,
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
impl Ventana for montana::Montana {}
impl Ventana for acrobot::Acrobot {}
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
    vivir_y_examinar(&nace, &nace, c, fx)
}

fn vivir_y_examinar<M: Ventana>(nace: impl Fn(u64) -> M, prueba: impl Fn(u64) -> M, c: ConfVida, fx: Funciones) -> Result<Value, String> {
    let mut m = nace(c.semilla);
    let mut ag = Agente::nuevo(&m, c.semilla, c.genes, c.cerebro, c.tendencia, fx)?.con_logro(&c.logro);
    (ag.plano, ag.senal) = (c.plano, c.senal);
    if let Some((n, a, b, g, k)) = c.aparte {
        ag.aparte = Some(crate::critico::CriticoAparte::nuevo(m.n_sentidos() + 2, n, (a, b), g, k, c.semilla));
    }
    if let Some((n, a, b)) = c.capa_critico {
        ag.capa = Some(crate::critico::CapaCritico::nueva(m.n_sentidos() + 2, n, (a, b), c.semilla));
    }
    if c.ve_si_llega {
        ag.tabla = vec![0.0; crate::agente::LUGARES];
    }
    if !c.actor_dado.is_empty() {
        ag.cerebro.wa.copy_from_slice(&c.actor_dado);
    }
    let mut azar = crate::azar::Azar::nuevo(&[c.semilla, 7707]);
    for (l, (w, b)) in c.ocultas_dadas.iter().enumerate() {
        let r = &mut ag.cerebro.red;
        let (iw, ib) = (r.forma.rw(l + 1), r.forma.rb(l + 1));
        r.w[iw].copy_from_slice(w);
        r.b[ib].copy_from_slice(b);
    }
    let (mut spk, mut syn, mut vs) = (0.0, 0.0, 0.0);
    // actos que no son el que más vale, en el último quinto de la vida
    let (mut otros, mut cuantos) = (0u64, 0u64);
    let mut serie = Vec::new();
    let mut registro: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(if c.registrar { c.pasos as usize } else { 0 });
    let mut sin_energia = None;
    let mut decisiones: Vec<Vec<f64>> = Vec::new();
    let mut compara = None;
    let mut entradas: Vec<Vec<Vec<(usize, f32)>>> = Vec::new();
    for t in 1..=c.pasos {
        let anota = t >= c.decisiones.0 && t < c.decisiones.1;
        let si = if anota || c.compara.0 > 0.0 && t > c.compara_desde { m.si_hiciera() } else { None };
        if t <= c.guia.0 && azar.uniforme01() < c.guia.1 {
            ag.cerebro.forzado = m.maestro();
        }
        ag.cerebro.error_actor = compara.take();
        let correcto = if c.senal > 0 { m.maestro() } else { None };
        let (a, s, y) = ag.paso(&mut m);
        ag.acerto = correcto.map(|q| q == a);
        // lo que la tabla espera después de cada acto
        let de_tabla = |ag: &Agente, d: i32, f: i32, b: usize| if ag.tabla.is_empty() { 0.0 } else { ag.tabla[crate::agente::lugar(d - (b as i32 - 1), f - 1)] };
        if let (true, Some((d, f, actos))) = (c.compara.0 > 0.0 && t > c.compara_desde, &si) {
            let mut v: Vec<f64> = actos.iter().map(|(_, _, x)| {
                let x = [&x[..], &[ag.hambre, 1.0]].concat();
                if let Some(q) = &ag.aparte {
                    return q.valor(&x);
                }
                ag.cerebro.valor_si(&x).unwrap_or(0.0) + ag.capa.as_ref().map_or(0.0, |q| q.valor(&x))
            }).collect();
            let peor = v.iter().copied().fold(f64::INFINITY, f64::min);
            v.iter_mut().enumerate().for_each(|(b, q)| *q += de_tabla(&ag, *d, *f, b));
            // perder ahí mismo vale lo peor de los tres menos lo que duele perder
            v.iter_mut().zip(actos).filter(|q| q.1 .0).for_each(|q| *q.0 = peor - 1.0);
            let media: f64 = v.iter().zip(&ag.cerebro.pi).map(|(v, p)| v * p).sum();
            let (min, max) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
            let u = if c.compara_si < 0.0 { -c.compara_si * ag.aparte.as_ref().map_or(0.0, |q| q.duda()) } else { c.compara_si };
            // si no alcanza la diferencia, aprende como siempre
            let sabe = max - min > u;
            compara = (sabe || c.compara_si == 0.0).then(|| (c.compara.0 * (v[a] - media), c.compara.1));
        }
        if let Some((dist, falta, actos)) = si.filter(|_| anota) {
            let mut fila = vec![t as f64, a as f64, dist as f64, falta as f64, ag.delta, ag.premio, ag.cerebro.gamma, ag.cerebro.valor];
            fila.extend(&ag.cerebro.pi);
            // lo que ve ahora y lo que vería tras cada acto: dónde y cuánto, sin los ceros
            let junta = |x: &[f64]| x.iter().enumerate().filter(|q| *q.1 != 0.0).map(|(i, v)| (i, *v as f32)).collect::<Vec<_>>();
            let mut vistas = vec![junta(ag.entrada())];
            for (b, (fin, rompe, mut x)) in actos.into_iter().enumerate() {
                x.extend([ag.hambre, 1.0]);
                vistas.push(junta(&x));
                let v = ag.aparte.as_ref().map(|q| q.valor(&x)).unwrap_or_else(|| ag.cerebro.valor_si(&x).unwrap_or(f64::NAN) + de_tabla(&ag, dist, falta, b) + ag.capa.as_ref().map_or(0.0, |q| q.valor(&x)));
                fila.extend([v, fin as u8 as f64, rompe as u8 as f64]);
            }
            decisiones.push(fila);
            if c.entradas {
                entradas.push(vistas);
            }
        }
        spk += s;
        syn += y;
        vs += s;
        if 5 * t > 4 * c.pasos {
            cuantos += 1;
            otros += (a != mayor(&ag.cerebro.pi)) as u64;
        }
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
    if !decisiones.is_empty() {
        r["decisiones"] = json!(decisiones);
        r["entradas"] = json!(entradas);
    }
    if c.examen > 0 {
        r["desvio"] = json!(otros as f64 / cuantos.max(1) as f64);
    }
    if c.registrar {
        r["registro"] = json!(registro);
    }
    for (nombre, sin_azar) in [("azar", false), ("mejor", true)] {
        if c.examen > 0 {
            r["examen"][nombre] = examinar(&ag, prueba(c.semilla + 500_000), sin_azar, c.examen, c.registrar);
        }
    }
    Ok(r)
}

/// Una copia congelada juega en un mundo nuevo: lo que sabe, sin aprender ni explorar; con `sin_azar`, eligiendo siempre lo mejor.
/// Con `registrar`, también sus actos.
fn examinar(ag: &Agente, mut m: impl Ventana, sin_azar: bool, pasos: u64, registrar: bool) -> Value {
    let mut q = ag.para_examen();
    q.sin_azar = sin_azar;
    let mut actos = Vec::new();
    for _ in 0..pasos {
        let (a, s, y) = q.paso(&mut m);
        if registrar {
            actos.push(a);
        }
        m.paso(a, s, y);
        m.anotar();
        if !m.vivo() {
            break;
        }
    }
    let mut r = json!({"episodios": m.episodios(), "pasos": m.t()});
    if registrar {
        r["actos"] = json!(actos);
    }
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
        ConfMundo::Breakout(k) => {
            let q = match &c.examen_mundo {
                Some(ConfMundo::Breakout(q)) => q.clone(),
                _ => k.clone(),
            };
            vivir_y_examinar(|s| breakout::Breakout::nuevo(k.clone(), s), |s| breakout::Breakout::nuevo(q.clone(), s), c, fx)
        }
        ConfMundo::Buscar(k) => vivir(|s| buscar::Buscar::nuevo(k.clone(), s), c, fx),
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
