//! El cerebro (`mundo/cerebro.py`, CerebroTasas): percibir, aprender, actuar, la compuerta de la plasticidad y el sueño de episodios.
//! Nada reserva memoria en un paso; solo abrir una asamblea nueva del hipocampo.

use std::collections::VecDeque;

use crate::azar::Azar;
use crate::blas::{ddot, dgemv, sgemv};
use crate::marco::Ejes;
use crate::hipocampo::{ConfSueno, Hipocampo, Vigilancia};
use crate::mate::Funciones;
use crate::modos::Circuito;
use crate::profunda::{nacer, volver, ConfProfundidad, Siguiente};
use crate::turnos::Turnos;
use crate::ramas::{ConfRamas, Decisor, Ramas, Vivos};
use crate::red::Red;
use crate::suficiencia::{ConfSuficiencia, Suficiencia};
use crate::suma::suma;

/// Los genes que usa la vida (`mundo/genoma.py`); los valores llegan de Python.
#[allow(non_snake_case)]
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Genes {
    pub E_eq: f64,
    pub imp_n: f64,
    pub imp_m: f64,
    pub M_eq: f64,
    pub w_memoria: f64,
    pub w_corrupcion: f64,
    pub g_recompensa: f64,
    pub eta_actor: f64,
    pub eta_critico: f64,
    pub lam: f64,
    pub gamma: f64,
    pub tau_valencia: f64,
    pub tau_activacion: f64,
    pub k_temp_valencia: f64,
    pub k_temp_activacion: f64,
    pub k_plast_activacion: f64,
    pub temperatura: f64,
}

/// El actor y el crítico leen también lo que la salida anticipa; con azar, lo que diría la salida del nacimiento.
#[derive(Clone, Copy, Default, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfAnticipo {
    pub k: f64,
    pub azar: bool,
    /// El símbolo que acaba de llegar, sin corteza.
    pub verdad: bool,
}

/// Los argumentos de CerebroTasas que el núcleo conoce. Los valores por defecto están en la referencia y llegan todos escritos.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfCerebro {
    pub plasticidad: String,
    pub compuerta: String,
    pub ocultas: Vec<usize>,
    pub eta: f64,
    pub amp: f64,
    pub resolucion: f64,
    pub semilla: u64,
    pub escala_rasgos: f64,
    pub p_azar: f64,
    pub tau: f64,
    pub kappa: f64,
    pub tau_balance: f64,
    pub tau_error: f64,
    pub eps_pred: f64,
    pub theta: f64,
    pub delta: f64,
    pub tau_lento: f64,
    pub periodo_critico: i64,
    pub salida: String,
    pub modos: f64,
    pub sueno: Option<ConfSueno>,
    pub accion_reposo: Option<usize>,
    pub explorar: f64,
    pub tau_explorar: f64,
    pub silencio: bool,
    pub sustento: bool,
    /// Control de la dirección del sesgo de explorar: aprende con el delta de un momento al azar de los últimos 1 000. La semilla del sorteo.
    #[serde(default)]
    pub explorar_azar: Option<u64>,
    pub suficiencia: Option<ConfSuficiencia>,
    pub precios: [f64; 3],
    pub sin: Vec<String>,
    pub ramas: Option<ConfRamas>,
    #[serde(default)]
    pub profundidad: Option<ConfProfundidad>,
    #[serde(default)]
    pub lee_anticipo: ConfAnticipo,
    /// Con qué rapidez se achican las preferencias por los actos mientras falla y anticipa bien.
    #[serde(default)]
    pub soltar: f64,
    #[serde(default)]
    pub tau_soltar: f64,
    /// Qué más pide, además de fallar: «anticipo», «critico» (que el fracaso no sorprenda) o «siempre».
    #[serde(default)]
    pub soltar_por: String,
    /// El marco propio: una coordenada por línea, aprendida del efecto de los actos, que leen el actor y el crítico.
    #[serde(default)]
    pub marco: f64,
    #[serde(default)]
    pub eta_marco: f64,
    /// Hasta cuántas líneas sigue la onda que acomoda el mapa (marco.rs).
    pub marco_onda: usize,
    /// Cuánto empuja a hacer lo que todavía no sabe a dónde lleva (marco.rs, averiguar).
    pub averigua: f64,
    /// Control: coordenadas sorteadas al nacer, que no aprenden.
    #[serde(default)]
    pub marco_azar: bool,
    /// «todas» las líneas encendidas dan la coordenada, o la más «ajeno»: la que más cambia sin que el acto lo explique.
    #[serde(default)]
    pub marco_por: String,
    /// Pares de actos opuestos: la forma con cualquier cantidad de ejes (marco.rs). Vacío: la de una recta con tres actos.
    #[serde(default)]
    pub marco_ejes: Vec<[usize; 2]>,
    /// Con ramas: cada una guarda sus coordenadas, en lugar de una sola para todas.
    pub marco_rama: bool,
    /// Hasta dónde mira, en intervalos entre cobros (0: el descuento del genoma).
    #[serde(default)]
    pub horizonte: f64,
    /// El error de TD más grande que siente.
    #[serde(default = "cinco")]
    pub recorte: f64,
    /// El horizonte sale de cada cuánto el mundo da o quita algo, y no solo de cada cuánto cobra.
    #[serde(default)]
    pub consecuencia: bool,
    /// Lo cobrado sin esperarlo no calla la exploración.
    #[serde(default)]
    pub suerte: bool,
    /// Al cobrar lo que no esperaba, repasa hacia atrás el camino con este paso.
    #[serde(default)]
    pub rastro: f64,
    /// El premio se siente contra el habitual.
    #[serde(default)]
    pub media: bool,
    /// También repasa el camino que llevó a lo malo, y aprende de lo que salió peor.
    #[serde(default)]
    pub rastro_malo: bool,
    /// Una consecuencia no corta el camino (candidata).
    #[serde(default)]
    pub rastro_sigue: bool,
    /// Un gasto que trae más de lo que cuesta no es una pérdida (candidata): «cobros» o «neto».
    #[serde(default)]
    pub invierte: Option<String>,
    /// El gasto que vuelve queda en suspenso: se siente recién contra lo que se cobre, o de a poco si no se cobra (candidata; pide invierte).
    #[serde(default)]
    pub suspende: bool,
    /// Control: repasa siempre con todo el paso, y no según cuánto hacía que no le salía.
    #[serde(default)]
    pub rastro_siempre: bool,
    /// 1: todo el camino responde por el final; menos: más, el paso en que el valor cambió.
    #[serde(default = "entera")]
    pub rastro_lam: f64,
    /// Cuánto azar le queda al elegir cuando no le falta nada (1: el de siempre).
    #[serde(default = "entera")]
    pub pulso: f64,
    /// Prueba menos en el peligro conocido (candidata).
    #[serde(default)]
    pub cuida: bool,
    /// El mismo azar, sin rachas: hace el acto que más debe (candidata).
    #[serde(default)]
    pub reparte: bool,
    /// Solo cuando no aprende.
    #[serde(default)]
    pub reparte_sabe: bool,
    /// El sorteo avanza siempre la parte áurea (candidata).
    #[serde(default)]
    pub parejo: bool,
    /// De dónde sale lo que falta: energia, fallo, ambos o margen.
    #[serde(default = "por_energia")]
    pub pulso_por: String,
}

fn por_energia() -> String {
    "energia".into()
}

fn entera() -> f64 {
    1.0
}

fn cinco() -> f64 {
    5.0
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Compuerta {
    Siempre,
    Deficit,
    Azar,
    Alostatica,
    AlostaticaSorpresa,
    AlostaticaInformacion,
}

/// La cuenta de la vida, con los nombres de la referencia.
#[derive(Clone, Default, Debug, serde::Serialize)]
pub struct Cuenta {
    pub spk_percibir: f64,
    pub spk_aprender: f64,
    pub syn_red: f64,
    pub syn_lectura: f64,
    pub eventos: f64,
    pub necesidad: f64,
    pub compuerta: f64,
    pub pasos: i64,
    pub validos: f64,
    pub modo_aprender: f64,
    pub syn_lateral: f64,
    pub spk_lateral: f64,
    pub suenos: f64,
    pub repasos: f64,
    pub pasos_dormido: f64,
    pub spk_sueno: f64,
    pub syn_sueno: f64,
    pub spk_sonda: f64,
    pub sondas: f64,
    pub alarmas: f64,
    pub necesidad_explorar: f64,
    pub syn_desconocido: f64,
    pub delta_u_abs: f64,
    pub valor_desconocido: f64,
    pub syn_explorar: f64,
    pub sesgo_explorar: f64,
    pub silencio: f64,
    pub pasos_sabe: f64,
    pub syn_ramas: f64,
    /// Lo que cuesta el hipocampo, se cobre o no.
    pub spk_giro: f64,
    pub syn_guardar: f64,
    pub syn_vuelta: f64,
    pub syn_siguiente: f64,
    pub spk_siguiente: f64,
    pub eventos_siguiente: f64,
    pub soltar: f64,
    pub syn_marco: f64,
}

/// Lo que se saca del default (SACABLES).
#[derive(Clone, Copy, Default)]
struct Sin {
    reactivacion: bool,
    sesgos: bool,
    rasgos_actor: bool,
    rasgos_critico: bool,
    no_sensorial: bool,
    norma_paso: bool,
    prevista: bool,
    energia: bool,
    informacion: bool,
    modo: bool,
}

/// Cuántos momentos guarda el control de `explorar_azar`.
const BARAJA: usize = 1000;

/// El crítico de lo desconocido y las preferencias de explorar.
#[derive(Clone)]
pub(crate) struct Explora {
    w: f64,
    tau: f64,
    pub(crate) u: Vec<f64>,
    pub(crate) e: Vec<f64>,
    z: Vec<f64>,
    pub(crate) v: Option<f64>,
    pub(crate) p: f64,
    pub(crate) delta: f64,
    baraja: Option<(Azar, VecDeque<f64>)>,
    pub(crate) wx: Vec<f64>,
    b: Vec<f64>,
}

/// El marco propio (`marco`): la coordenada de cada línea, cuánto la vio cambiar, y dónde está lo que percibe.
#[derive(Clone)]
struct Marco {
    w: Vec<f64>,
    visto: Vec<f64>,
    fe: Vec<f64>,
    antes: Vec<f64>,
    z: Vec<f64>,
    dz: Vec<f64>,
    hay: bool,
    lugar: [f64; 3],
    /// Qué anuncia cada línea con cada acto (acto x línea x línea que se enciende), cuánto sorprende y cuánto se vio, y la que mandaba. Vacío sin la pieza.
    a: Vec<f64>,
    ajeno: Vec<f64>,
    cambia: Vec<f64>,
    /// Líneas que alguna vez se encendieron a la vez.
    juntas: Vec<bool>,
    gana: usize,
}

impl Marco {
    /// Una sola línea por vez, la que más cambia por su cuenta (`_ubicar_ajeno`). Devuelve las sinapsis que cambian.
    fn ajeno_manda(&mut self, acto: usize, eta: f64, lento: f64, res: f64, plastica: bool) -> f64 {
        let n = self.z.len();
        let aprende = self.hay && plastica;
        let mut k = 0u64;
        if aprende {
            let s = &mut self.a[acto * n * n..(acto + 1) * n * n];
            let vino: Vec<usize> = (0..n).filter(|&j| self.antes[j] != 0.0).collect();
            for q in (0..n).filter(|&q| self.z[q] != 0.0 && self.antes[q] == 0.0) {
                let max = vino.iter().fold(f64::NEG_INFINITY, |m, v| m.max(s[v * n + q]));
                self.ajeno[q] += lento * ((1.0 - max) - self.ajeno[q]);
                self.cambia[q] += lento * (1.0 - self.cambia[q]);
                for v in &vino {
                    for (i, x) in s[v * n..(v + 1) * n].iter_mut().enumerate() {
                        let d = -eta * *x + if i == q { eta } else { 0.0 };
                        if d.abs() >= res && (i == q || !self.juntas[q * n + i]) {
                            *x += d;
                            k += 1;
                        }
                    }
                }
            }
        }
        let on: Vec<usize> = (0..n).filter(|&j| self.z[j] != 0.0).collect();
        if plastica {
            for &a in &on {
                for &b in &on {
                    k += !self.juntas[a * n + b] as u64;
                    self.juntas[a * n + b] = true;
                }
            }
        }
        let (mut i, mut mejor) = (on[0], -1.0);
        for &q in &on {
            for (r, v) in self.dz.iter_mut().enumerate() {
                *v = if r == q || !self.juntas[q * n + r] { 1.0 } else { 0.0 };
            }
            let u = ddot(&self.dz, &self.ajeno) / ddot(&self.dz, &self.cambia).max(1e-12);
            if u > mejor {
                (i, mejor) = (q, u);
            }
        }
        let j = self.gana;
        if aprende && self.z[j] == 0.0 && self.antes[i] == 0.0 {
            let d = 0.5 * eta * ((acto as f64 - 1.0) - (self.w[i] - self.w[j]));
            if d.abs() >= res {
                self.w[i] += d;
                self.w[j] -= d;
                k += 2;
            }
            self.visto[i] += 1.0;
            self.visto[j] += 1.0;
        }
        self.antes.copy_from_slice(&self.z);
        self.hay = true;
        self.gana = i;
        let c = self.w[i].clamp(-1.0, 1.0);
        let f = self.visto[i] / (self.visto[i] + 5.0);
        self.lugar = [(-c).max(0.0), 1.0 - c.abs(), c.max(0.0)].map(|v| f * (v - 1.0 / 3.0));
        k as f64
    }
}

#[derive(Clone)]
pub(crate) struct Profunda {
    pub(crate) olvido: f64,
    pub(crate) dw: Vec<f32>,
    pub(crate) siguiente: Option<Siguiente>,
    /// El evento anterior: su paso, sus actividades y las trazas de cada capa, y si la transición de entonces valía.
    pub(crate) paso: Option<i64>,
    pub(crate) e: Vec<f32>,
    pub(crate) trazas: Vec<f32>,
    pub(crate) valia: bool,
    pub(crate) d: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct Sueno {
    pub(crate) c: ConfSueno,
    pub(crate) hip: Hipocampo,
    pub(crate) vig: Vigilancia,
    pub(crate) chequeo: i64,
    pub(crate) alarma: bool,
    pub(crate) repasos_alarma: i64,
    pub(crate) x: Vec<f32>,
    pub(crate) y: Vec<usize>,
    pub(crate) errores: Vec<f64>,
}

#[derive(Clone)]
pub struct Cerebro {
    pub red: Red,
    pub circuitos: Vec<Option<Circuito>>,
    pub(crate) n_entrada: usize,
    pub(crate) n_acc: usize,
    pub(crate) nf: usize,
    pub(crate) sentidos: Vec<usize>,
    pub(crate) g: Genes,
    pub(crate) c: ConfCerebro,
    sin: Sin,
    pub(crate) compuerta: Compuerta,
    pub(crate) desde_capa: usize,
    pub(crate) congelada: bool,
    pub rng: Azar,
    pub(crate) azar_evento: Azar,
    // lectura: actor y crítico, con sus elegibilidades
    pub wa: Vec<f64>,
    pub ea: Vec<f64>,
    /// Los pesos de salida del nacimiento, para el control de lee_anticipo; vacío sin él.
    salida0: Vec<f32>,
    /// Medias móviles de lo que el mundo da y quita (solo con soltar).
    gana: f64,
    pierde: f64,
    v_ant: Option<f64>,
    err2: f64,
    pre2: f64,
    marco: Option<Marco>,
    ejes: Option<Ejes>,
    ultimo: Option<usize>,
    pub wc: Vec<f64>,
    pub ec: Vec<f64>,
    pub phi: Vec<f64>,
    pub(crate) h: Vec<f64>,
    pub(crate) norma0: Option<f64>,
    pub valor: f64,
    pub pred: [f64; 4],
    // la percepción anterior: sus actividades (e[0] es la entrada) y si los pesos siguen siendo los de entonces
    pub(crate) e: Vec<f32>,
    pub(crate) hay_previo: bool,
    pub(crate) e_vale: bool,
    pub(crate) e_previa: Option<f64>,
    pub balance: f64,
    pub potencia: f64,
    pub cobrado: f64,
    /// El descuento de ahora, los pasos desde el último cobro y cada cuánto cobra.
    pub gamma: f64,
    pub t_cobro: u64,
    pub intervalo: f64,
    comun: f64,
    bal_exp: f64,
    pago: Option<f64>,
    v_antes: f64,
    temp: f64,
    hubo: i8,
    t_bien: u64,
    /// Lo cobrado en este paso sobre lo que está en juego: lo pone el agente.
    pub bien: f64,
    t_mal: u64,
    fallo: f64,
    fallo_max: f64,
    confianza: f64,
    por: (bool, bool, bool),
    raro: f64,
    n_exp: f64,
    r_media: f64,
    /// El camino desde el último cobro: lo que leía el actor, el acto y el premio que siguió.
    camino: std::collections::VecDeque<(Vec<f64>, usize, f64, f64)>,
    /// Cuánto espera cobrar desde lo que percibe (invierte).
    inv: Option<Invierte>,
    repasos_camino: u64,
    vuelve: f64,
    /// Los arreglos del camino olvidado, para no reservar en cada paso.
    sueltos: Vec<Vec<f64>>,
    pub error: f64,
    pub error_lento: f64,
    pub aprendiendo: bool,
    pub(crate) spk: f64,
    pub(crate) syn: f64,
    pub(crate) sueno: Option<Sueno>,
    pub(crate) pendientes: i64,
    pub(crate) a_prev: usize,
    pub(crate) expl: Option<Explora>,
    pub suf: Option<Suficiencia>,
    pub ramas: Option<Ramas>,
    /// Las ramas son solo del actor y del crítico.
    pub ramas_accion: bool,
    pub(crate) durmio: bool,
    pub(crate) prof: Option<Profunda>,
    pub cuenta: Cuenta,
    pub(crate) fx: Funciones,
    // lugar de trabajo
    pub(crate) e2: Vec<f32>,
    pub(crate) d: Vec<f32>,
    pub(crate) xa: Vec<f32>,
    pub(crate) xp: Vec<f32>,
    pub(crate) logit: Vec<f64>,
    /// En este intento hizo algo distinto de lo que prefería.
    desobedecio: bool,
    pub v_media: f64,
    pub v_cuad: f64,
    /// Diagnóstico: la parte del azar que le quedó en el último acto.
    pub falta: f64,
    /// Diagnóstico: en el próximo acto hace lo que prefiere, con el azar ya sorteado.
    pub forzar: bool,
    /// Diagnóstico: cómo sortea. 0, en cada paso; k > 0, el mismo sorteo k pasos; -1, el opuesto cada dos; -2, reparte: hace el acto que más debe.
    pub sorteo: i64,
    previo_u: f64,
    fase_u: Option<f64>,
    va: i64,
    debe: Vec<f64>,
    pub(crate) pi: Vec<f64>,
}

/// La normalización de la predicción: 1 - p(clase).
fn error_de(salida: &[f32], clase: usize, eps: f64) -> f64 {
    let o = |i: usize| salida[i] as f64;
    let s = 0.0 + (((-0.0 + o(0)) + o(1)) + o(2)) + o(3);
    1.0 - (o(clase) + eps) / (s + 4.0 * eps)
}

/// W += d donde |d| llega a la resolución; devuelve cuántas sinapsis cambian. d = k e.
fn aplicar(w: &mut [f64], e: &[f64], k: f64, res: f64) -> f64 {
    let mut n = 0u64;
    for (w, e) in w.iter_mut().zip(e) {
        let d = k * e;
        let m = d.abs() >= res;
        *w += if m { d } else { 0.0 };
        n += m as u64;
    }
    n as f64
}

/// La predicción aparte de lo que va a cobrar, lineal en lo que percibe, y cuánto viene acertando contra decir siempre la media (cerebro.py, mira_gasto).
#[derive(Clone)]
pub(crate) struct Invierte {
    neto: bool,
    /// Control: todo lo que pierde vuelve.
    siempre: bool,
    /// «acto»: es un gasto si lo trajo el acto que eligió y había otro que no lo traía. Por acto, lo que espera que pase en el paso que viene.
    actos: Option<Vec<f64>>,
    w: Vec<f64>,
    e: Vec<f64>,
    x: Vec<f64>,
    hay: bool,
    n: f64,
    err: f64,
    med: f64,
    var: f64,
    syn: f64,
    /// Gastos que juzgó, porque su predicción acertaba, y los que según ella vuelven.
    juzga: u64,
    vuelven: u64,
    suspenso: f64,
    /// Los gastos que todavía no se sintieron: cuándo y cuánto. Cada cobro se siente contra uno.
    cola: std::collections::VecDeque<(i64, f64)>,
}

impl Invierte {
    fn nueva(que: &str, n: usize, n_acc: usize) -> Self {
        Self { neto: que == "neto", siempre: que == "siempre", actos: (que == "acto").then(|| vec![0.0; n * n_acc]), w: vec![0.0; n], e: vec![0.0; n], x: vec![0.0; n], hay: false, n: 0.0, err: 0.0, med: 0.0, var: 0.0, syn: 0.0, juzga: 0, vuelven: 0, suspenso: 0.0, cola: Default::default() }
    }
}

impl Cuenta {
    /// Las cuentas que lleva el lote, en el orden de `CUENTAS` en nucleo/lote/plano.h.
    pub(crate) fn del_lote(&mut self) -> [&mut f64; 32] {
        [
            &mut self.spk_percibir,
            &mut self.spk_aprender,
            &mut self.syn_red,
            &mut self.syn_lectura,
            &mut self.eventos,
            &mut self.necesidad,
            &mut self.compuerta,
            &mut self.validos,
            &mut self.modo_aprender,
            &mut self.syn_lateral,
            &mut self.spk_lateral,
            &mut self.suenos,
            &mut self.repasos,
            &mut self.pasos_dormido,
            &mut self.spk_sueno,
            &mut self.syn_sueno,
            &mut self.spk_sonda,
            &mut self.sondas,
            &mut self.alarmas,
            &mut self.spk_giro,
            &mut self.syn_guardar,
            &mut self.syn_vuelta,
            &mut self.syn_siguiente,
            &mut self.spk_siguiente,
            &mut self.eventos_siguiente,
            &mut self.necesidad_explorar,
            &mut self.syn_desconocido,
            &mut self.delta_u_abs,
            &mut self.valor_desconocido,
            &mut self.syn_explorar,
            &mut self.sesgo_explorar,
            &mut self.silencio,
        ]
    }
}

impl Cerebro {
    pub fn nuevo(n_entrada: usize, n_acc: usize, sentidos: Vec<usize>, g: Genes, c: ConfCerebro, rng: Azar, fx: Funciones) -> Result<Self, String> {
        let hay = |s: &str| c.sin.iter().any(|x| x == s);
        let sin = Sin {
            reactivacion: hay("reactivacion"),
            sesgos: hay("sesgos"),
            rasgos_actor: hay("rasgos_actor"),
            rasgos_critico: hay("rasgos_critico"),
            no_sensorial: hay("no_sensorial"),
            norma_paso: hay("norma_paso"),
            prevista: hay("prevista"),
            energia: hay("energia"),
            informacion: hay("informacion"),
            modo: hay("modo"),
        };
        let compuerta = match c.compuerta.as_str() {
            "siempre" => Compuerta::Siempre,
            "deficit" => Compuerta::Deficit,
            "azar" => Compuerta::Azar,
            "alostatica" => Compuerta::Alostatica,
            "alostatica_sorpresa" => Compuerta::AlostaticaSorpresa,
            "alostatica_informacion" => Compuerta::AlostaticaInformacion,
            x => return Err(format!("compuerta {x:?} desconocida")),
        };
        if c.explorar_azar.is_some() && !(c.explorar > 0.0) {
            return Err("explorar_azar pide explorar".into());
        }
        if n_acc < 2 {
            return Err("hacen falta al menos 2 actos".into());
        }
        let mut tam = vec![sentidos.len()];
        tam.extend(&c.ocultas);
        tam.push(4);
        let mut red = Red::nueva(&tam, c.eta, c.amp, c.semilla, c.salida == "logodds", hay("rafaga"));
        let capas = red.forma.capas();
        if let Some(p) = &c.profundidad {
            if c.plasticidad != "completa" || !(0.0..1.0).contains(&p.olvido) {
                return Err("profundidad pide toda la plasticidad y el olvido en [0, 1)".into());
            }
            if p.siguiente > 0.0 && c.ramas.as_ref().is_some_and(|r| r.donde == "toda") {
                return Err("siguiente con ramas en toda la red no está en el núcleo".into());
            }
            nacer(&mut red, p);
        }
        let desde_capa = match c.plasticidad.as_str() {
            "completa" => 1,
            "reservorio" => capas,
            "congelada" => capas + 1,
            x => return Err(format!("plasticidad {x:?} desconocida")),
        };
        if hay("modos_2") && capas < 3 {
            return Err("sin modos_2 pide dos ocultas".into());
        }
        let mut circuitos: Vec<Option<Circuito>> = (0..=capas).map(|_| None).collect();
        if c.modos > 0.0 {
            let mut r = Azar::semilla(c.semilla + 9001);
            for (l, lugar) in circuitos.iter_mut().enumerate().skip(desde_capa) {
                let x = Circuito::nuevo(tam[l - 1] + 1, &mut r);
                let fuera = (l == 1 && hay("modos_1")) || (l == 2 && hay("modos_2")) || (l == capas && hay("modos_salida"));
                if !fuera {
                    *lugar = Some(x);
                }
            }
        }
        let ns = sentidos.len();
        let sueno = match &c.sueno {
            Some(s) if s.memoria != "episodica" => return Err("el núcleo solo tiene el sueño de episodios".into()),
            Some(s) => {
                let m = s.repasos_por_paso.max(1) as usize;
                Some(Sueno {
                    hip: Hipocampo::nuevo(ns, c.semilla, s),
                    vig: Vigilancia::nueva(ns, c.semilla, s),
                    chequeo: 0,
                    alarma: false,
                    repasos_alarma: 0,
                    x: vec![0.0; m * ns],
                    y: vec![0; m],
                    errores: vec![0.0; m],
                    c: s.clone(),
                })
            }
            None => None,
        };
        if c.sueno.as_ref().is_some_and(|s| s.reposo) && c.suficiencia.is_none() {
            return Err("el sueño en reposo pide la suficiencia".into());
        }
        if c.sueno.as_ref().is_some_and(|s| s.goteo && (!s.seguro || s.reposo || !(s.reserva > 0.0 && s.reserva <= 1.0))) {
            return Err("goteo pide el sueño seguro, no va con el sueño solo en reposo, y la reserva está en (0, 1]".into());
        }
        if c.sustento && !(c.silencio && c.explorar > 0.0) {
            return Err("sustento pide explorar y silencio".into());
        }
        let mut ramas_accion = false;
        if let Some(r) = &c.ramas {
            ramas_accion = match r.donde.as_str() {
                "accion" => true,
                "toda" => false,
                x => return Err(format!("ramas: donde {x:?}: accion o toda")),
            };
            if hay("reactivacion") {
                return Err("sin reactivacion no se combina con ramas".into());
            }
            if c.suficiencia.is_none() || c.plasticidad != "completa" || c.sueno.as_ref().is_some_and(|s| s.reposo) {
                return Err("ramas pide la suficiencia y toda la plasticidad, y no se combina con el sueño solo en reposo".into());
            }
            if c.sueno.as_ref().is_some_and(|s| !s.goteo && !s.hasta_ramas) && !ramas_accion {
                return Err("ramas en toda la red no se combinan con el sueño".into());
            }
        }
        let n_oculta = red.forma.ocultas();
        let por = match c.pulso_por.as_str() {
            "energia" => (false, false, false),
            "fallo" => (true, false, false),
            "ambos" => (true, true, false),
            "margen" => (false, false, true),
            "rama" | "sabe" | "rama_evi" | "rama_nec" | "rama_dos" => (true, false, false),
            q => return Err(format!("pulso_por {q}")),
        };
        if c.lee_anticipo.k < 0.0 || c.soltar < 0.0 || (c.soltar > 0.0 && c.tau_soltar < 1.0) {
            return Err("lee_anticipo y soltar no pueden ser negativos, y tau_soltar es 1 o más".into());
        }
        if c.lee_anticipo.k > 0.0 && c.ramas.is_some() {
            return Err("lee_anticipo no se combina todavía con ramas".into());
        }
        if c.marco < 0.0 || (c.marco > 0.0 && n_acc != 3 && c.marco_ejes.is_empty()) {
            return Err("marco pide tres actos".into());
        }
        if c.marco > 0.0 && c.ramas.as_ref().is_some_and(|r| r.mantiene || c.marco_ejes.is_empty()) {
            return Err("el marco se combina con ramas en la forma con ejes, y todavía no con el mantenimiento".into());
        }
        if c.marco_rama && (c.marco <= 0.0 || c.marco_ejes.is_empty() || c.ramas.is_none()) {
            return Err("marco_rama pide marco_ejes y ramas".into());
        }
        let nf = n_entrada + n_oculta + if c.lee_anticipo.k > 0.0 { 4 } else { 0 } + if c.marco > 0.0 { 3 * c.marco_ejes.len().max(1) } else { 0 };
        let mut ejes = if c.marco > 0.0 && !c.marco_ejes.is_empty() {
            let mut r = Azar::nuevo(&[c.semilla, 6390]);
            let sorteadas = c.marco_azar.then(|| (0..c.marco_ejes.len() * (ns - n_acc)).map(|_| r.normal()).collect());
            let mut m = Ejes::nuevo(ns - n_acc, n_acc, &c.marco_ejes, c.eta_marco, 1.0 / c.tau_lento, c.resolucion, sorteadas)?;
            (m.onda, m.averigua) = (c.marco_onda, c.averigua);
            Some(m)
        } else {
            None
        };
        let ancho = tam.iter().max().unwrap() + 1;
        let expl = (c.explorar > 0.0).then(|| Explora {
            w: c.explorar,
            tau: c.tau_explorar,
            u: vec![1.0; ns],
            e: vec![0.0; ns],
            z: vec![0.0; ns],
            v: None,
            p: 1.0,
            delta: 0.0,
            baraja: c.explorar_azar.map(|s| (Azar::semilla(s), VecDeque::with_capacity(BARAJA + 1))),
            wx: vec![0.0; n_acc * nf],
            b: vec![0.0; n_acc],
        });
        let ramas = match &c.ramas {
            Some(r) => {
                let vuelta = if c.profundidad.is_some() { red.y.len() } else { 0 };
                let corteza = if ramas_accion { 0 } else { red.w.len() + red.b.len() + vuelta };
                let mut q = Ramas::nuevas(r, (n_acc + 1) * nf + corteza + if c.marco_rama { (2 * c.marco_ejes.len() + 3) * (ns - n_acc) } else { 0 }, ns, c.semilla)?;
                q.ojo = ns - n_acc;
                if r.turnos && ejes.is_some() {
                    q.turnos = Some(Turnos::nuevos(nf, nf - 3 * c.marco_ejes.len(), c.marco, r.turnos_en_lo_nuevo));
                }
                if (r.tantea || r.repetido || r.cuerpo || r.origen || r.mapas || r.termina) && !r.actos {
                    return Err("tantea, repetido y cuerpo: solo con actos".into());
                }
                if r.actos {
                    let Some(m) = ejes.as_mut().filter(|_| c.marco_rama) else { return Err("actos: solo con marco_rama".into()) };
                    m.compara = true;
                    q.actos = crate::actos::Actos::nuevo(n_acc, c.marco_ejes.len(), ns - n_acc, m.lento, r.tantea, r.repetido);
                    q.actos.limpia = r.limpia;
                }
                Some(q)
            }
            None => None,
        };
        Ok(Self {
            ramas,
            ramas_accion,
            durmio: false,
            prof: c.profundidad.as_ref().map(|p| Profunda {
                olvido: p.olvido,
                dw: vec![0.0; (1..=capas).map(|l| red.forma.rw(l).len()).max().unwrap()],
                siguiente: (p.siguiente > 0.0).then(|| Siguiente::nueva(&red.forma, p.siguiente, c.semilla)),
                paso: None,
                e: vec![0.0; red.forma.n_act()],
                trazas: vec![0.0; red.forma.n_act() + capas],
                valia: false,
                d: vec![0.0; red.forma.n_act()],
            }),
            circuitos,
            n_entrada,
            n_acc,
            nf,
            sentidos,
            sin,
            compuerta,
            desde_capa,
            congelada: c.plasticidad == "congelada",
            rng,
            azar_evento: Azar::semilla(c.semilla + 7919),
            wa: vec![0.0; n_acc * nf],
            ea: vec![0.0; n_acc * nf],
            salida0: if c.lee_anticipo.k > 0.0 && c.lee_anticipo.azar { red.w[red.forma.rw(capas)].to_vec() } else { Vec::new() },
            gana: 0.0,
            pierde: 0.0,
            v_ant: None,
            err2: 0.0,
            pre2: 0.0,
            ejes,
            marco: (c.marco > 0.0 && c.marco_ejes.is_empty()).then(|| {
                let v = vec![0.0; ns - n_acc];
                let mut r = Azar::nuevo(&[c.semilla, 6390]);
                let w = if c.marco_azar { v.iter().map(|_| r.normal()).collect() } else { v.clone() };
                Marco { w, visto: v.clone(), fe: v.clone(), antes: v.clone(), z: v.clone(), dz: v.clone(), hay: false, lugar: [0.0; 3], a: vec![0.0; if c.marco_por == "ajeno" { n_acc * v.len() * v.len() } else { 0 }], ajeno: v.clone(), cambia: v.clone(), juntas: vec![false; if c.marco_por == "ajeno" { v.len() * v.len() } else { 0 }], gana: 0 }
            }),
            ultimo: None,
            wc: vec![0.0; nf],
            ec: vec![0.0; nf],
            phi: vec![0.0; nf],
            h: vec![0.0; n_oculta],
            norma0: None,
            valor: 0.0,
            pred: [0.25; 4],
            e: vec![0.0; red.forma.n_act()],
            hay_previo: false,
            e_vale: false,
            e_previa: None,
            balance: 0.0,
            potencia: 0.0,
            cobrado: 0.0,
            gamma: g.gamma,
            t_cobro: 0,
            intervalo: 0.0,
            comun: 0.0,
            bal_exp: 0.0,
            pago: None,
            v_antes: 0.0,
            temp: 1.0,
            hubo: 0,
            t_bien: 0,
            bien: 0.0,
            t_mal: 0,
            fallo: 0.0,
            fallo_max: 0.0,
            confianza: 0.0,
            por,
            raro: 0.0,
            n_exp: 0.0,
            r_media: 0.0,
            camino: Default::default(),
            inv: c.invierte.as_ref().map(|q| Invierte::nueva(q, n_entrada, n_acc)),
            vuelve: 0.0,
            repasos_camino: 0,
            sueltos: Vec::new(),
            error: 0.75,
            error_lento: 0.75,
            aprendiendo: true,
            spk: 0.0,
            syn: 0.0,
            sueno,
            pendientes: 0,
            a_prev: 0,
            expl,
            suf: c.suficiencia.as_ref().map(Suficiencia::nueva),
            cuenta: Cuenta::default(),
            fx,
            e2: vec![0.0; red.forma.n_act()],
            d: vec![0.0; red.forma.n_act()],
            xa: vec![0.0; ancho],
            xp: vec![0.0; ancho],
            logit: vec![0.0; n_acc],
            desobedecio: false,
            v_media: 0.0,
            v_cuad: 0.0,
            falta: 1.0,
            forzar: false,
            sorteo: 0,
            previo_u: 0.5,
            fase_u: None,
            va: 0,
            debe: vec![0.0; n_acc],
            pi: vec![0.0; n_acc],
            red,
            g,
            c,
        })
    }

    // ------------------------------------------------------------------ compuerta
    /// Cuenta fallos para notar que dejó de alcanzar.
    fn vigila(&self) -> bool {
        self.suf.as_ref().is_some_and(|s| s.cerrada) && self.cuenta.pasos > self.c.periodo_critico
    }

    /// Lo que sabe alcanza.
    pub fn sabe(&self) -> bool {
        self.vigila() && !self.ramas.as_ref().is_some_and(|r| r.practicando())
    }

    /// Las ramas y la suficiencia, con las sinapsis que cambian de rama.
    fn con_ramas(&mut self) -> Option<(&mut Ramas, Option<&mut Suficiencia>, Vivos<'_>)> {
        let toda = !self.ramas_accion;
        let r = self.ramas.as_mut()?;
        let red = &mut self.red;
        let (corteza, comun) = if toda {
            let vuelta = if self.prof.is_some() { &mut red.y[..] } else { &mut [][..] };
            ([&mut red.w[..], &mut red.b[..], vuelta], None)
        } else {
            ([&mut [][..], &mut [], &mut []], Some((&red.w[..], &red.b[..])))
        };
        let decisor = Decisor {
            forma: &red.forma,
            comun,
            sentidos: &self.sentidos,
            k_spk: red.k_spk,
            escala: self.c.escala_rasgos,
            temperatura: self.g.temperatura,
            fx: self.fx,
            gasto: 0.0,
        };
        let (marco, lenta) = self.ejes.as_mut().filter(|_| self.c.marco_rama).map(|m| m.de_cada_situacion()).unzip();
        Some((r, self.suf.as_mut(), Vivos { wa: &mut self.wa, wc: &mut self.wc, corteza, marco, lenta, decisor }))
    }

    fn hambre(&self, e: f64) -> f64 {
        (2.0 * (self.g.E_eq - e) / self.g.E_eq).clamp(0.0, 1.0)
    }

    fn probabilidad_evento(&self, necesidad: f64, e: Option<f64>) -> f64 {
        if self.sabe() || (self.ramas_accion && self.vigila()) {
            return 0.0;
        }
        if self.compuerta == Compuerta::Siempre || (0 < self.cuenta.pasos && self.cuenta.pasos <= self.c.periodo_critico) {
            return 1.0;
        }
        if self.compuerta == Compuerta::Azar {
            return self.c.p_azar;
        }
        let Some(e) = e.filter(|_| self.compuerta != Compuerta::Deficit) else { return necesidad.clamp(0.0, 1.0) };
        let mut n = self.hambre(e);
        if !self.sin.prevista {
            n = n.max(self.hambre(e + self.c.tau * self.balance));
        }
        if self.sin.energia {
            n = 0.0;
        }
        if self.compuerta == Compuerta::AlostaticaSorpresa {
            n = (n + self.c.kappa * self.error).min(1.0);
        } else if self.compuerta == Compuerta::AlostaticaInformacion && !self.sin.informacion {
            let aprende = self.aprendiendo && !self.sin.modo;
            n = n.max(if aprende { 1.0 } else { (self.c.kappa * self.error).min(1.0) });
        }
        n
    }

    /// Llegó el símbolo que la percepción anterior debía anticipar.
    pub fn resultado(&mut self, simbolo: usize, valido: bool, necesidad: f64, energia: Option<f64>) {
        let hubo = self.hay_previo && self.pendientes <= 0;
        self.llega(simbolo, valido, necesidad, energia);
        if let Some(p) = self.prof.as_mut() {
            p.valia = valido && hubo;
        }
        if self.sueno.as_ref().is_some_and(|s| s.c.goteo && s.alarma) {
            self.gotear(energia);
        }
    }

    /// Lo gastado que todavía no se siente.
    pub fn en_suspenso(&self) -> f64 {
        self.inv.as_ref().map_or(0.0, |q| q.suspenso)
    }

    /// Lo que deja la candidata: para mirar adentro.
    pub fn sobre_invertir(&self) -> Option<serde_json::Value> {
        let q = self.inv.as_ref();
        (q.is_some() || self.c.rastro_sigue).then(|| {
            serde_json::json!({"juzga": q.map(|q| q.juzga), "vuelven": q.map(|q| q.vuelven), "error": q.map(|q| q.err), "sin_saber": q.map(|q| q.var),
                "w": q.map(|q| q.w.clone()), "repasos_camino": self.repasos_camino, "gamma": self.gamma, "intervalo": self.intervalo})
        })
    }

    /// Antes de juzgar lo que acaba de pasar: cuánto espera cobrar desde lo que ahora percibe, y si lo que perdió vuelve.
    pub fn mira(&mut self, x: &[f64], energia: f64) {
        let Some(mut q) = self.inv.take() else { return };
        self.vuelve = 0.0;
        q.syn = 0.0;
        let n = ddot(&q.w, x);
        if let (true, Some(antes), false) = (q.hay, self.e_previa, self.tanteando()) {
            let [b, p, y] = self.c.precios;
            let gasto = b + p * self.spk + y * self.syn;
            let da = energia - antes + gasto;
            let da = if da.abs() > 0.01 * gasto { da } else { 0.0 };
            let cobro = if q.neto { da } else { da.max(0.0) };
            let sube = self.gamma * n - q.n;
            let mut d = cobro + sube;
            let (mut del_acto, mut otro) = (0.0, false);          // lo que esperaba de lo que hizo, y si había otro que no traía nada
            if let Some(c) = q.actos.as_mut() {
                for (a, fila) in c.chunks_exact(q.x.len()).enumerate() {
                    let v = ddot(fila, &q.x);
                    if a == self.a_prev {
                        del_acto = v;
                    } else {
                        otro |= v.abs() < -0.5 * da;
                    }
                }
                d = da - del_acto;
                let k = self.c.eta * d / (1.0 + ddot(&q.x, &q.x));
                let m = q.x.len();
                for (w, v) in c[self.a_prev * m..(self.a_prev + 1) * m].iter_mut().zip(&q.x) {
                    *w += k * v;
                }
            }
            if da < 0.0 && (q.siempre || q.err < q.var) {
                q.juzga += 1;
                if if q.actos.is_some() { del_acto <= 0.5 * da && otro } else { q.siempre || sube >= -da } {
                    self.vuelve = -da;
                    q.vuelven += 1;
                }
            }
            let a = 1.0 / self.c.tau;
            if self.c.suspende {
                let t = self.cuenta.pasos;
                if self.vuelve > 0.0 {
                    q.cola.push_back((t, self.vuelve));
                }
                let vence = q.cola.front().is_some_and(|g| (t - g.0) as f64 > self.c.tau);
                if (da > 0.0 || vence) && !q.cola.is_empty() {
                    let parte = q.suspenso / q.cola.len() as f64;          // el gasto medio de los que esperan
                    q.cola.pop_front();
                    self.vuelve -= parte;
                }
                q.suspenso = if q.cola.is_empty() { 0.0 } else { q.suspenso + self.vuelve };
            }
            q.err += a * (d * d - q.err);
            let cobro = if q.actos.is_some() { da } else { cobro };
            q.med += a * (cobro - q.med);
            let e = cobro - q.med;
            q.var += a * (e * e - q.var);
            if !self.sabe() && !self.congelada {
                let k = self.g.eta_critico * d / (1.0 + ddot(&q.x, &q.x));
                q.syn = aplicar(&mut q.w, &q.e, k, self.c.resolucion * 1e-3);
            }
        }
        let gl = self.gamma * self.g.lam;
        for (e, v) in q.e.iter_mut().zip(x) {
            *e = gl * *e + v;
        }
        q.x.copy_from_slice(x);
        q.n = n;
        q.hay = true;
        self.inv = Some(q);
    }

    fn llega(&mut self, simbolo: usize, valido: bool, necesidad: f64, energia: Option<f64>) {
        self.ultimo = valido.then_some(simbolo);
        // con ramas, lo que pasó mientras dormía no juzga a la rama abierta
        let tantea = self.tanteando(); // tampoco lo que pasa mientras prueba sus actos: no está haciendo lo que sabe
        let dormia = std::mem::take(&mut self.durmio) && self.ramas.is_some() || tantea;
        let vigilaba = self.vigila();
        let mut conto = false;
        if let (Some(e), Some(antes), false) = (energia, self.e_previa, dormia) {
            if let Some(s) = self.suf.as_mut() {
                let [b, p, y] = self.c.precios;
                s.paso(e - antes + self.vuelve, b + p * self.spk + y * self.syn, self.error - self.error_lento > self.c.delta, e, self.desobedecio);
                self.cuenta.pasos_sabe += self.sabe() as u8 as f64;
                conto = true;
            }
        }
        let mut turno = 0.0;
        if let (true, Some(e), Some(antes)) = (self.c.soltar > 0.0 && !tantea, energia, self.e_previa) {
            let [b, p, y] = self.c.precios;
            let gasto = b + p * self.spk + y * self.syn;
            let da = e - antes + self.vuelve + gasto;
            let da = if da.abs() > 0.01 * gasto { da } else { 0.0 };
            let a = 1.0 / self.c.tau_soltar;
            self.gana += a * (da.max(0.0) - self.gana);
            self.pierde += a * ((-da).max(0.0) - self.pierde);
            if da != 0.0 && self.con_turnos() {
                turno = self.ramas.as_mut().unwrap().resultado(da > 0.0, self.pierde > self.gana, &mut self.wa);
            }
        }
        let mut pasa = matches!((energia, self.e_previa), (Some(e), Some(antes)) if e > antes);
        self.hubo = 0;
        if let (true, Some(e), Some(antes)) = ((self.c.consecuencia || self.c.suerte || self.c.rastro > 0.0 || self.por.0) && !tantea, energia, self.e_previa) {
            let [b, p, y] = self.c.precios;
            let gasto = b + p * self.spk + y * self.syn;
            let bien = e - antes + self.vuelve + gasto > 0.0;
            let da = (e - antes + self.vuelve + gasto).abs();
            let da = if da > 0.01 * gasto { da } else { 0.0 };
            if da > 3.0 * self.comun {
                self.hubo = if bien { 1 } else { -1 };
            }
            self.t_bien += 1;
            self.t_mal += 1;
            self.fallo += ((self.hubo < 0) as u8 as f64 - self.fallo) / self.c.tau;
            self.fallo_max = self.fallo_max.max(self.fallo);
            if let Some(r) = self.ramas.as_mut() {
                let q = &mut r.cuentas[r.cuenta];
                q[0] += ((self.hubo < 0) as u8 as f64 - q[0]) / self.c.tau;
                q[1] = q[1].max(q[0]);
                q[2] += (self.bien - q[2]) / self.c.tau;
                q[3] = q[3].max(q[2]);
            }
            if self.hubo > 0 {
                self.raro = (self.t_bien as f64 / self.c.tau).min(1.0);
                self.t_bien = 0;
            } else if self.hubo < 0 {
                self.raro = (self.t_mal as f64 / self.c.tau).min(1.0);
                self.t_mal = 0;
            }
            if self.c.consecuencia {
                pasa = self.hubo != 0;
            }
            self.comun += (da - self.comun) / self.c.tau;
        }
        if self.hubo != 0 || self.suf.as_ref().is_some_and(|s| s.fallo) {
            self.desobedecio = false;
        }
        self.spk = 0.0;
        self.syn = turno + self.inv.as_ref().map_or(0.0, |q| q.syn);
        if self.ramas.is_some() {
            if conto && self.cuenta.pasos > self.c.periodo_critico {
                let vigila = self.vigila();
                let (r, s, mut v) = self.con_ramas().unwrap();
                let (n, otra) = r.paso(&mut v, s.unwrap(), vigilaba, vigila);
                let decidir = v.decisor.gasto;
                self.spk += decidir;
                self.cuenta.spk_percibir += decidir;
                self.syn += n;
                self.cuenta.syn_ramas += n;
                if self.sueno.as_ref().is_some_and(|s| s.c.hasta_ramas) && !self.ramas.as_ref().unwrap().vacia() {
                    // desde la primera rama guardada, lo que hay que conservar está en las ramas: el sueño deja de hacer falta
                    self.sueno = None;
                    self.pendientes = 0;
                }
                if otra {
                    self.olvidar_camino();
                    self.separa();
                    self.ea.fill(0.0);
                    self.ec.fill(0.0);
                    self.e_vale = false;
                }
            } else if dormia {
                let n = self.ramas.as_mut().unwrap().sostener();
                self.syn += n;
                self.cuenta.syn_ramas += n;
            }
        }
        self.cuenta.pasos += 1;
        self.cuenta.necesidad += necesidad.clamp(0.0, 1.0);
        if let Some(e) = energia {
            if let Some(antes) = self.e_previa {
                let a = 1.0 / self.c.tau_balance;
                let de = e - antes;
                if self.c.horizonte > 0.0 {
                    self.t_cobro += 1;
                    if pasa {
                        self.intervalo += (self.t_cobro as f64 - self.intervalo) * if self.intervalo > 0.0 { 0.1 } else { 1.0 };
                        self.t_cobro = 0;
                    }
                    let h = self.c.horizonte * self.intervalo.max(self.t_cobro as f64);
                    self.gamma = self.g.gamma.max(1.0 - 1.0 / h.max(1.0).min(self.c.tau));
                }
                self.balance += a * (de - self.balance);
                if self.c.suerte {
                    if self.pago.is_some() {
                        self.que_sabia(0.0);
                    }
                    self.pago = Some(de);
                }
                if self.c.silencio && !self.c.suerte {
                    self.potencia += a * (self.fx.cuadrado(de) - self.potencia);
                }
                if self.c.sustento && !self.c.suerte {
                    self.cobrado = self.g.E_eq.min((self.cobrado + de).max(0.0));
                }
            }
            self.e_previa = Some(e);
        }
        if self.pendientes > 0 {
            self.dormir_paso();
            return;
        }
        let sabe = self.sabe();
        if let Some(s) = &self.sueno {
            if s.alarma && !s.c.goteo && (sabe || !s.c.reposo) && self.rato_seguro(simbolo, valido, energia) {
                self.pendientes = s.c.bloque.min(s.vig.max_repasos - s.repasos_alarma);
                self.cuenta.suenos += 1.0;
                self.dormir_paso();
                return;
            }
        }
        if valido && self.hay_previo {
            let err = 1.0 - self.pred[simbolo];
            self.error += 1.0 / self.c.tau_error * (err - self.error);
            self.error_lento += 1.0 / self.c.tau_lento * (err - self.error_lento);
            let dif = self.error - self.error_lento;
            let (theta, delta) = (self.c.theta, self.c.delta);
            self.aprendiendo = if self.aprendiendo {
                !(self.error < theta && dif.abs() < delta)
            } else {
                self.error > theta + delta || dif > delta
            };
            self.cuenta.modo_aprender += self.aprendiendo as u8 as f64;
        }
        if self.congelada || !valido || !self.hay_previo {
            return;
        }
        self.cuenta.validos += 1.0;
        if let Some(s) = self.sueno.as_mut() {
            if s.c.reposo && sabe && s.vig.vigilia() {
                self.sondear();
            }
        }
        let p = self.probabilidad_evento(necesidad, energia);
        self.cuenta.compuerta += p;
        if p <= 0.0 || (p < 1.0 && self.azar_evento.uniforme01() >= p) {
            return;
        }
        self.evento(simbolo);
    }

    /// El evento de plasticidad: la corteza aprende con la percepción anterior y el símbolo que llegó.
    fn evento(&mut self, simbolo: usize) {
        // la reactivación da las mismas actividades mientras los pesos no cambien desde que percibió: no se vuelven a calcular
        if !self.e_vale {
            self.red.propagar(&mut self.e, &self.fx);
        }
        if !self.sin.reactivacion {
            let s = self.red.spikes(&self.e);
            self.spk += s;
            self.cuenta.spk_aprender += s;
        }
        self.cuenta.eventos += 1.0;
        let ns = self.sentidos.len();
        if let Some(s) = self.sueno.as_mut() {
            let g0 = s.hip.guardados;
            s.hip.observar(&self.e[..ns], simbolo, &self.fx);
            // el giro dentado, con el conteo de la capa rala, y al guardar, una sinapsis por línea activa y por unidad del índice
            let k = s.c.k_dg as f64;
            let giro = (self.red.k_spk * k).round_ties_even();
            let escribe = (s.hip.guardados - g0) as f64 * (self.e[..ns].iter().filter(|v| **v != 0.0).count() as f64 + k);
            self.cuenta.spk_giro += giro;
            self.cuenta.syn_guardar += escribe;
            if s.c.cobra_hipocampo {
                self.spk += giro;
                self.syn += escribe;
                self.cuenta.spk_aprender += giro;
                self.cuenta.syn_red += escribe;
            }
            s.hip.error_real(simbolo, 1.0 - self.pred[simbolo]);
        }
        let res = self.c.resolucion as f32;
        // lo que viene de la percepción del evento anterior es la de este: su error llega con un paso de retraso
        let mut hay_mas = false;
        if let Some(p) = self.prof.as_mut() {
            if let Some(s) = p.siguiente.as_mut() {
                if p.paso == Some(self.cuenta.pasos - 1) && p.valia {
                    let (act, n) = s.llega(&self.red.forma, self.c.amp, &p.e, &self.e, res, &mut p.d);
                    let spk = (self.red.k_spk * act).round_ties_even();
                    self.spk += spk;
                    self.syn += n as f64;
                    self.cuenta.spk_aprender += spk;
                    self.cuenta.spk_siguiente += spk;
                    self.cuenta.syn_red += n as f64;
                    self.cuenta.syn_siguiente += n as f64;
                    self.cuenta.eventos_siguiente += 1.0;
                    hay_mas = true;
                }
                p.paso = Some(self.cuenta.pasos);
                p.e.copy_from_slice(&self.e);
            }
        }
        self.red.deltas(&self.e, simbolo, &mut self.d);
        for l in self.desde_capa..=self.red.forma.capas() {
            let n = self.red.forma.tam[l - 1];
            self.xa[..n].copy_from_slice(&self.e[self.red.forma.re(l - 1)]);
            self.xa[n] = 1.0;
            let traza = if let Some(ci) = self.circuitos[l].as_mut() {
                let h0 = ci.syn;
                let s = ci.traza(&self.xa[..=n], self.c.modos, 2000.0, true, &mut self.xp[..=n]);
                self.spk += s;
                self.cuenta.spk_aprender += s;
                self.cuenta.spk_lateral += s;
                let y = (ci.syn - h0) as f64;
                self.syn += y;
                self.cuenta.syn_lateral += y;
                &self.xp[..=n]
            } else {
                &self.xa[..=n]
            };
            let r = self.red.forma.re(l);
            let k = match self.prof.as_mut() {
                None => self.red.aplicar(l, &self.d[r], traza, res, !self.sin.sesgos),
                Some(p) => {
                    let i = self.red.forma.e[l - 1] + l - 1;
                    let mas = (hay_mas && l < self.red.forma.capas()).then(|| (&p.d[r.clone()], &p.trazas[i..i + n + 1]));
                    let dw = &mut p.dw[..self.red.forma.rw(l).len()];
                    let k = self.red.aplicar_y_anotar(l, &self.d[r], traza, mas, res, !self.sin.sesgos, dw);
                    if p.siguiente.is_some() {
                        p.trazas[i..i + n + 1].copy_from_slice(traza);
                    }
                    let v = volver(&mut self.red, l, dw, p.olvido);
                    self.cuenta.syn_vuelta += v as f64;
                    k + v
                }
            } as f64;
            self.syn += k;
            self.cuenta.syn_red += k;
        }
        self.e_vale = false;
        if let Some(s) = self.sueno.as_mut() {
            if !s.c.reposo && s.vig.vigilia() {
                self.sondear();
            }
        }
    }

    // ------------------------------------------------------------------ sueño
    fn sondear(&mut self) {
        self.cuenta.sondas += 1.0;
        let Some(s) = self.sueno.as_mut() else { return };
        if s.alarma {
            return;
        }
        let mut gasto = 0.0;
        let mut f = sonda(&self.red, &mut self.e2, &self.fx, self.c.eps_pred, &mut gasto);
        let duerme = s.vig.sondear(&mut s.hip, &mut f);
        if duerme {
            self.cuenta.alarmas += 1.0;
            s.chequeo = 0;
            if s.c.seguro {
                s.alarma = true;
                s.repasos_alarma = 0;
            } else {
                self.cuenta.suenos += 1.0;
                self.pendientes = s.vig.max_repasos;
            }
        }
        drop(f);
        self.cobrar_sonda(gasto);
    }

    fn cobrar_sonda(&mut self, s: f64) {
        self.spk += s;
        self.cuenta.spk_aprender += s;
        self.cuenta.spk_sonda += s;
    }

    /// La energía llena, ahora y la que trae el balance propio, y sin racha en juego.
    fn rato_seguro(&self, simbolo: usize, valido: bool, energia: Option<f64>) -> bool {
        if let Some(e) = energia {
            if self.hambre(e).max(self.hambre(e + self.c.tau * self.balance)) > 0.0 {
                return false;
            }
        }
        let racha = valido && self.hay_previo && mayor(&self.pred) == simbolo;
        !racha
    }

    /// Repasar sin dormir: con la alarma encendida, cada paso vivido repasa además unos episodios, con lo que sobra de energía.
    fn gotear(&mut self, energia: Option<f64>) {
        let hambre = energia.map_or(0.0, |e| self.hambre(e));
        let s = self.sueno.as_ref().unwrap();
        let m = (s.c.repasos_por_paso as f64 * (1.0 - hambre / s.c.reserva).max(0.0)) as i64;
        let m = m.min(s.vig.max_repasos - s.repasos_alarma);
        if m <= 0 || self.congelada || !self.repasar(m as usize) {
            return;
        }
        let s = self.sueno.as_mut().unwrap();
        s.repasos_alarma += m;
        s.chequeo += m;
        let tope = s.repasos_alarma >= s.vig.max_repasos;
        if s.chequeo < s.c.bloque && !tope {
            return;
        }
        s.chequeo = 0;
        let mut gasto = 0.0;
        let mut f = sonda(&self.red, &mut self.e2, &self.fx, self.c.eps_pred, &mut gasto);
        if s.vig.rechequear(&mut s.hip, &mut f) {
            s.alarma = false;
        } else if tope {
            s.vig.habituar(&mut s.hip);
            s.alarma = false;
        }
        drop(f);
        self.cobrar_sonda(gasto);
    }

    fn dormir_paso(&mut self) {
        self.durmio = true;
        self.cuenta.pasos_dormido += 1.0;
        let m = self.sueno.as_ref().unwrap().c.repasos_por_paso.min(self.pendientes) as usize;
        if self.repasar(m) {
            self.fin_de_rato(m);
        } else {
            self.pendientes = 0;
        }
    }

    /// m episodios del hipocampo, con la misma plasticidad que la vigilia. Falso si no hay nada que repasar.
    fn repasar(&mut self, m: usize) -> bool {
        let s = self.sueno.as_mut().unwrap();
        let ns = self.sentidos.len();
        if !s.vig.fiel() || !s.hip.generar(m, &mut s.x[..m * ns], &mut s.y[..m]) {
            return false;
        }
        self.e_vale = false;
        let res = self.c.resolucion as f32;
        for r in 0..m {
            let y = s.y[r];
            self.e2[..ns].copy_from_slice(&s.x[r * ns..(r + 1) * ns]);
            self.red.propagar(&mut self.e2, &self.fx);
            let mut sp = self.red.spikes(&self.e2);
            let salida = self.red.forma.re(self.red.forma.capas());
            s.errores[r] = error_de(&self.e2[salida], y, self.c.eps_pred);
            self.red.deltas(&self.e2, y, &mut self.d);
            let mut n_syn = 0.0;
            for l in self.desde_capa..=self.red.forma.capas() {
                let n = self.red.forma.tam[l - 1];
                self.xa[..n].copy_from_slice(&self.e2[self.red.forma.re(l - 1)]);
                self.xa[n] = 1.0;
                let traza = if let Some(ci) = self.circuitos[l].as_mut() {
                    let q = ci.traza(&self.xa[..=n], self.c.modos, 2000.0, false, &mut self.xp[..=n]);
                    sp += q;
                    self.cuenta.spk_lateral += q;
                    &self.xp[..=n]
                } else {
                    &self.xa[..=n]
                };
                let r = self.red.forma.re(l);
                n_syn += match self.prof.as_mut() {
                    None => self.red.aplicar(l, &self.d[r], traza, res, !self.sin.sesgos),
                    Some(p) => {
                        let dw = &mut p.dw[..self.red.forma.rw(l).len()];
                        let k = self.red.aplicar_y_anotar(l, &self.d[r], traza, None, res, !self.sin.sesgos, dw);
                        let v = volver(&mut self.red, l, dw, p.olvido);
                        self.cuenta.syn_vuelta += v as f64;
                        k + v
                    }
                } as f64;
            }
            self.spk += sp;
            self.syn += n_syn;
            self.cuenta.spk_aprender += sp;
            self.cuenta.syn_red += n_syn;
            self.cuenta.spk_sueno += sp;
            self.cuenta.syn_sueno += n_syn;
        }
        s.hip.repaso_error(&s.errores[..m]);
        self.cuenta.repasos += m as f64;
        true
    }

    fn fin_de_rato(&mut self, m: usize) {
        self.pendientes -= m as i64;
        let s = self.sueno.as_mut().unwrap();
        let mut gasto = 0.0;
        let mut f = sonda(&self.red, &mut self.e2, &self.fx, self.c.eps_pred, &mut gasto);
        if s.c.seguro {
            s.repasos_alarma += m as i64;
            if self.pendientes <= 0 {
                if s.vig.rechequear(&mut s.hip, &mut f) {
                    s.alarma = false;
                } else if s.repasos_alarma >= s.vig.max_repasos {
                    s.vig.habituar(&mut s.hip);
                    s.alarma = false;
                }
            }
        } else {
            s.chequeo += m as i64;
            if self.pendientes <= 0 {
                s.vig.rechequear(&mut s.hip, &mut f);
                s.vig.habituar(&mut s.hip);
            } else if s.chequeo >= s.vig.chequeo {
                s.chequeo = 0;
                if s.vig.rechequear(&mut s.hip, &mut f) {
                    self.pendientes = 0;
                }
            }
        }
        drop(f);
        self.cobrar_sonda(gasto);
        if self.pendientes <= 0 {
            self.pendientes = 0;
            self.hay_previo = false;
        }
    }

    // ------------------------------------------------------------------ interfaz
    /// x: la entrada entera, con lo que no es de los sentidos. Devuelve el valor del estado.
    pub fn percibir(&mut self, x: &[f64]) -> f64 {
        debug_assert_eq!(x.len(), self.n_entrada);
        if self.pendientes > 0 {
            self.hay_previo = false;
            if let Some(m) = self.marco.as_mut() {
                m.hay = false;
            }
            if let Some(m) = self.ejes.as_mut() {
                m.olvidar_paso();
            }
            if let Some(q) = self.expl.as_mut() {
                q.v = None;
                q.delta = 0.0;
            }
            return self.valor;
        }
        for (v, i) in self.e.iter_mut().zip(&self.sentidos) {
            *v = (x[*i] as f32).clamp(0.0, 1.0);
        }
        if self.expl.is_some() {
            self.conocer();
        }
        if self.marco.is_some() {
            self.ubicar();
        }
        let quieta = self.c.marco_rama && self.sabe();
        if let Some(m) = self.ejes.as_mut() {
            let k = m.ver(&self.e, self.a_prev, !self.congelada, quieta);
            self.syn += k;
            self.cuenta.syn_marco += k;
            if let Some(r) = self.ramas.as_mut() {
                let recuerda = r.prueba || !r.suelta();
                r.actos.ahora(self.suf.as_ref().is_some_and(|s| s.cerrada), recuerda);
                let tanteaba = r.actos.tanteo.is_some();
                if r.termina && self.suf.as_ref().is_some_and(|s| s.sin_cobrar == 0.0) {
                    m.efectos.clear();
                }
                for (v, c, peso) in m.efectos.drain(..) {
                    if !r.actos.vive(v, r.actos.hizo, c, peso) {
                        continue;
                    }
                    // sus actos cambiaron: usa para cada cosa el que ahora la hace, y el marco vuelve a ser el de siempre; si se desmiente, todo
                    // queda como estaba
                    if r.actos.cambio {
                        r.anduvo();
                    }
                    if r.actos.cambio && (r.cuerpo || r.origen || r.mapas) {
                        self.suf.as_mut().unwrap().a = 0.0; // los fallos de antes eran de los actos
                    }
                    if r.actos.cambio {
                        r.actos.w_antes.clone_from(&m.w);
                        m.w.copy_from_slice(&m.lenta);
                    } else {
                        m.w.copy_from_slice(&r.actos.w_antes);
                    }
                    r.anota("actos");
                }
                if r.actos.tanteo.is_some() && !tanteaba {
                    r.anota("tantea");
                }
            }
        }
        if let Some(r) = self.ramas.as_mut() {
            r.suele(self.intervalo);
            let n = r.ver(&self.e[..self.sentidos.len()]) + r.caso(x);
            self.syn += n;
            self.cuenta.syn_ramas += n;
        }
        self.red.propagar(&mut self.e, &self.fx);
        self.e_vale = true;
        let s = self.red.spikes(&self.e);
        self.spk += s;
        self.cuenta.spk_percibir += s;
        self.hay_previo = true;
        let f = &self.red.forma;
        let salida = &self.e[f.re(f.capas())];
        let o = |i: usize| salida[i] as f64;
        let total = 0.0 + (((-0.0 + o(0)) + o(1)) + o(2)) + o(3);
        let eps = self.c.eps_pred;
        for i in 0..4 {
            self.pred[i] = (o(i) + eps) / (total + 4.0 * eps);
        }
        let (ent, ocu) = self.phi.split_at_mut(self.n_entrada);
        ent.copy_from_slice(x);
        if self.sin.no_sensorial {
            // lo que no es de los sentidos no llega: queda lo sensorial y el resto en 0
            ent.fill(0.0);
            for i in &self.sentidos {
                ent[*i] = x[*i];
            }
        }
        let norma = ddot(ent, ent).sqrt() + 1e-9;
        for v in ent.iter_mut() {
            *v = 3.0 * (*v / norma);
        }
        for ((v, h), e) in ocu.iter_mut().zip(self.h.iter_mut()).zip(&self.e[f.e[1]..]) {
            *h = *e as f64;
            *v = self.c.escala_rasgos * *h;
        }
        if self.c.lee_anticipo.k > 0.0 {
            let mut q = self.pred;
            if !self.salida0.is_empty() {
                let mut z = [0f32; 4];
                sgemv(&self.salida0, &self.e[f.re(f.capas() - 1)], &mut z);
                z.iter_mut().for_each(|v| *v = -(4.0 * *v - 2.0));
                self.fx.exp_f(&mut z);
                let z = z.map(|v| (1.0 / (1.0 + v)) as f64);
                let total = 0.0 + (((-0.0 + z[0]) + z[1]) + z[2]) + z[3];
                q = z.map(|v| (v + eps) / (total + 4.0 * eps));
            }
            if self.c.lee_anticipo.verdad {
                q = [0.25; 4];
                if let Some(s) = self.ultimo {
                    q = [0.0; 4];
                    q[s] = 1.0;
                }
            }
            for (v, p) in ocu[self.h.len()..].iter_mut().zip(&q) {
                *v = self.c.lee_anticipo.k * (*p - 0.25);
            }
        }
        if let Some(m) = &self.ejes {
            let n = ocu.len() - m.lugar.len();
            for (v, l) in ocu[n..].iter_mut().zip(&m.lugar) {
                *v = self.c.marco * l;
            }
        }
        if let Some(m) = &self.marco {
            let n = ocu.len() - 3;
            for (v, l) in ocu[n..].iter_mut().zip(&m.lugar) {
                *v = self.c.marco * l;
            }
        }
        self.v_antes = self.valor;
        self.valor = ddot(&self.wc, &self.phi);
        self.valor
    }

    /// Las ocultas en la última percepción; en 0 antes de la primera. Dormida, las de antes de dormir.
    pub fn ocultas_vistas(&self) -> &[f64] {
        &self.h
    }

    /// Ajusta la coordenada de las líneas que cambiaron con el último acto y deja dónde está lo que percibe.
    fn ubicar(&mut self) {
        let m = self.marco.as_mut().unwrap();
        let mut n = 0.0;
        for (z, x) in m.z.iter_mut().zip(&self.e) {
            *z = if *x > 0.0 { 1.0 } else { 0.0 };
            n += *z;
        }
        if n == 0.0 {
            m.hay = false;
            m.lugar = [0.0; 3];
            return;
        }
        if !m.a.is_empty() {
            let k = m.ajeno_manda(self.a_prev, self.c.eta_marco, 1.0 / self.c.tau_lento, self.c.resolucion, !self.congelada);
            self.syn += k;
            self.cuenta.syn_marco += k;
            return;
        }
        m.z.iter_mut().for_each(|z| *z /= n);
        if m.hay && !self.congelada {
            for ((d, z), a) in m.dz.iter_mut().zip(&m.z).zip(&m.antes) {
                *d = z - a;
            }
            let q = ddot(&m.dz, &m.dz);
            if q > 0.0 {
                let k = self.c.eta_marco * ((self.a_prev as f64 - 1.0) - ddot(&m.dz, &m.w)) / q;
                let mut cambian = 0u64;
                for ((w, v), dz) in m.w.iter_mut().zip(m.visto.iter_mut()).zip(&m.dz) {
                    let d = k * dz;
                    if d.abs() >= self.c.resolucion && !self.c.marco_azar {
                        *w += d;
                        cambian += 1;
                    }
                    *v += (*dz != 0.0) as u8 as f64;
                }
                self.syn += cambian as f64;
                self.cuenta.syn_marco += cambian as f64;
            }
        }
        m.antes.copy_from_slice(&m.z);
        m.hay = true;
        let c = ddot(&m.z, &m.w).clamp(-1.0, 1.0);
        for (f, v) in m.fe.iter_mut().zip(&m.visto) {
            *f = v / (v + 5.0);
        }
        let f = ddot(&m.z, &m.fe);
        m.lugar = [(-c).max(0.0), 1.0 - c.abs(), c.max(0.0)].map(|v| f * (v - 1.0 / 3.0));
    }

    /// Un paso del crítico de lo desconocido.
    fn conocer(&mut self) {
        let q = self.expl.as_mut().unwrap();
        for (z, x) in q.z.iter_mut().zip(&self.e) {
            *z = *x as f64;
        }
        let s = suma(&q.z).max(1e-9);
        for z in q.z.iter_mut() {
            *z /= s;
        }
        if let Some(v) = q.v {
            q.delta = self.gamma * ddot(&q.z, &q.u) - v;
            if !self.congelada {
                let k = self.g.eta_critico * q.delta / q.p;
                let mut n = 0u64;
                for (u, e) in q.u.iter_mut().zip(&q.e) {
                    let d = k * e;
                    let m = d.abs() >= self.c.resolucion;
                    *u = (*u + if m { d } else { 0.0 }).clamp(0.0, 1.0);
                    n += m as u64;
                }
                self.syn += n as f64;
                self.cuenta.syn_desconocido += n as f64;
            }
        }
        let gl = self.gamma * self.g.lam;
        for (e, z) in q.e.iter_mut().zip(&q.z) {
            *e = gl * *e + z;
        }
        q.p = ddot(&q.z, &q.z).max(1e-9);
        let v = ddot(&q.z, &q.u);
        q.v = Some(v);
        self.cuenta.delta_u_abs += q.delta.abs();
        self.cuenta.valor_desconocido += v;
    }

    /// La cuenta de lo que sabe conseguir, sin la parte f que no esperaba.
    fn que_sabia(&mut self, f: f64) {
        let d = self.pago.take().unwrap() * (1.0 - f);
        let a = 1.0 / self.c.tau_balance;
        self.bal_exp += a * (d - self.bal_exp);
        self.potencia += a * (d * d - self.potencia);
        self.cobrado = self.g.E_eq.min((self.cobrado + d).max(0.0));
    }

    /// Hacia atrás desde el cobro: donde salió mejor de lo que creía, el crítico y el actor aprenden con más paso.
    fn repasar_camino(&mut self, ganancia: f64) {
        let (mut vale, mut n, mut spk) = (self.valor, 0.0, 0.0);
        let mut p = vec![0.0; self.n_acc];
        let mut d = vec![0.0; self.wa.len()];
        let res = self.c.resolucion;
        let paso = self.c.rastro * if self.c.rastro_siempre { 1.0 } else { self.raro };
        let (mut v, lam) = (self.valor, self.c.rastro_lam);
        for (phi, a, r, w) in self.camino.iter().rev() {
            vale = r + self.gamma * ((1.0 - lam) * v + lam * vale);
            v = ddot(&self.wc, phi);
            let w = if self.hubo < 0 { 1.0 } else { *w };
            if w < 0.01 {
                continue;
            }
            spk += suma(&phi[self.n_entrada..self.n_entrada + self.h.len()]);
            let adv = (vale - ddot(&self.wc, phi)).clamp(-self.c.recorte, self.c.recorte);
            if adv * self.hubo as f64 <= 0.0 {
                continue;
            }
            dgemv(&self.wa, phi, &mut p);
            p.iter_mut().for_each(|z| *z /= self.temp);
            let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            p.iter_mut().for_each(|z| *z -= max);
            self.fx.exp(&mut p);
            let total = suma(&p);
            p.iter_mut().for_each(|z| *z /= total);
            let resta = if self.hubo < 0 { p[*a] } else { 1.0 };
            p.iter_mut().for_each(|z| *z = -*z);
            p[*a] += 1.0;
            let k = paso * w * ganancia * adv / (1.0 + ddot(phi, phi));
            n += aplicar(&mut self.wc, phi, self.g.eta_critico * k, res);
            for (f, q) in d.chunks_exact_mut(self.nf).zip(&p) {
                f.iter_mut().zip(phi).for_each(|(d, x)| *d = q * x);
            }
            n += aplicar(&mut self.wa, &d, self.g.eta_actor * (k * resta), res);
        }
        let s = self.red.k_spk * spk;
        self.spk += s;
        self.syn += n;
        self.cuenta.spk_aprender += s;
        self.cuenta.syn_lectura += n;
    }

    pub fn aprender(&mut self, delta: f64, ganancia: f64) {
        if self.tanteando() {
            self.olvidar_camino();
            self.ea.fill(0.0);
            self.ec.fill(0.0);
            return;
        }
        if self.c.soltar > 0.0 && self.c.soltar_por == "critico" {
            let antes = self.v_ant.replace(self.valor);
            if let (Some(v), true) = (antes, self.pendientes <= 0) {
                let r = delta - self.gamma * self.valor + v;
                let a = 1.0 / self.c.tau_soltar;
                self.err2 += a * (delta * delta - self.err2);
                self.pre2 += a * (r * r - self.pre2);
            }
        }
        if self.pendientes <= 0 && self.sabe() {
            self.olvidar_camino();
        }
        if self.pendientes > 0 || self.sabe() || !(self.c.suerte || self.c.media || self.c.rastro > 0.0) {
            return self.aprender_(delta, ganancia);
        }
        let (mut delta, mut r) = (delta, delta - self.gamma * self.valor + self.v_antes);
        if self.c.media {
            let antes = self.r_media;
            self.r_media += (r - antes) / self.c.tau;
            delta -= antes;
            r -= antes;
        }
        let f = if r > 0.0 { (delta / r).clamp(0.0, 1.0) } else { 0.0 };
        if self.pago.is_some() {
            self.que_sabia(if self.hubo > 0 { f * self.raro } else { 0.0 });
        }
        self.aprender_(delta, ganancia);
        if self.c.rastro > 0.0 && !self.camino.is_empty() {
            self.camino.back_mut().unwrap().2 = r;
            let mal = self.c.rastro_malo && self.hubo < 0 && r < 0.0 && delta / r > 0.5;
            if (f > 0.5 && self.hubo > 0 || mal) && self.raro > 0.05 && !self.congelada {
                self.repasar_camino(ganancia);
                self.repasos_camino += 1;
            }
            if self.hubo != 0 && !self.c.rastro_sigue {
                self.olvidar_camino();
            }
        }
    }

    fn aprender_(&mut self, delta: f64, ganancia: f64) {
        if let Some((q, azar, cola)) = self.expl.as_mut().and_then(|q| q.baraja.take().map(|(a, c)| (q, a, c))) {
            let (mut azar, mut cola) = (azar, cola);
            cola.push_back(q.delta);
            if cola.len() > BARAJA {
                cola.pop_front();
            }
            q.delta = cola[azar.entero(cola.len())];
            q.baraja = Some((azar, cola));
        }
        if self.pendientes > 0 || self.sabe() {
            return;
        }
        let delta = delta.clamp(-self.c.recorte, self.c.recorte);
        let g = &self.g;
        let res = self.c.resolucion;
        if let Some(q) = self.expl.as_mut().filter(|_| !self.congelada) {
            let du = (q.w * q.delta).clamp(-5.0, 5.0);
            let k = g.eta_actor * ganancia * du / (1.0 + ddot(&self.phi, &self.phi));
            let mut n = 0u64;
            for (w, e) in q.wx.iter_mut().zip(&self.ea) {
                let d = -*w / q.tau + k * e;
                let m = d.abs() >= res;
                *w += if m { d } else { 0.0 };
                n += m as u64;
            }
            self.syn += n as f64;
            self.cuenta.syn_explorar += n as f64;
        }
        if delta == 0.0 {
            return;
        }
        let mut norma = 1.0 + ddot(&self.phi, &self.phi);
        if self.sin.norma_paso {
            norma = *self.norma0.get_or_insert(norma);
        }
        let k = ganancia * delta / norma;
        if !self.congelada {
            let mut n = aplicar(&mut self.wc, &self.ec, g.eta_critico * k, res) + aplicar(&mut self.wa, &self.ea, g.eta_actor * k, res);
            if self.c.soltar > 0.0 && self.ramas.as_ref().is_none_or(|r| r.suelta()) {
                let f = if self.pierde > self.gana { (self.pierde - self.gana) / (self.pierde + self.gana) } else { 0.0 };
                let a = match self.c.soltar_por.as_str() {
                    "critico" if self.pre2 > 0.0 => (1.0 - self.err2 / self.pre2).max(0.0),
                    "critico" => 0.0,
                    "siempre" => 1.0,
                    _ => (1.0 - self.error / 0.75).max(0.0),
                };
                let c = self.c.soltar * f * a / norma;
                self.cuenta.soltar += c * norma;
                if c > 0.0 {
                    dgemv(&self.wa, &self.phi, &mut self.logit);
                    let media = suma(&self.logit) / self.n_acc as f64;
                    let mut m = 0u64;
                    for (fila, l) in self.wa.chunks_exact_mut(self.nf).zip(&self.logit) {
                        for (w, x) in fila.iter_mut().zip(&self.phi) {
                            let d = (l - media) * x * -c;
                            if d.abs() >= res {
                                *w += d;
                                m += 1;
                            }
                        }
                    }
                    n += m as f64;
                }
            }
            self.syn += n;
            self.cuenta.syn_lectura += n;
        }
    }

    /// Cuánto explorar ahora, en [0, 1].
    fn necesidad_explorar(&mut self) -> f64 {
        if self.sabe() {
            return 0.0;
        }
        let bal = if self.c.suerte { self.bal_exp } else { self.balance };
        let mut n = (-self.c.tau * bal / self.g.E_eq).clamp(0.0, 1.0);
        if self.c.silencio {
            let s = if self.potencia > 0.0 { self.fx.cuadrado(bal) / self.potencia } else { 0.0 };
            self.cuenta.silencio += s;
            n *= s;
        }
        if self.c.sustento && self.cobrado > 0.0 {
            n = 0.0;
        }
        n
    }

    /// Al abrir otra rama, el marco vuelve a ver qué líneas son lugares de una misma cosa.
    fn separa(&mut self) {
        if self.c.ramas.as_ref().is_some_and(|r| r.separa) {
            if let Some(m) = self.ejes.as_mut() {
                m.otra_situacion();
            }
        }
    }

    /// Prueba por turnos, solo en la rama que todavía aprende (turnos.rs).
    fn con_turnos(&self) -> bool {
        self.ramas.as_ref().is_some_and(|r| r.turnos.is_some() && r.suelta() && !r.prueba) && !self.sabe()
    }

    /// Está probando a propósito qué hacen sus actos (actos.rs).
    fn tanteando(&self) -> bool {
        self.ramas.as_ref().is_some_and(|r| r.actos.tanteo.is_some())
    }

    /// El acto que ahora hace lo que quiere (actos.rs).
    pub fn que_hace(&mut self, a: usize) -> usize {
        let Some(r) = self.ramas.as_mut() else { return a };
        let Some(&hace) = r.actos.mapa.get(a) else { return a };
        r.actos.hizo = hace;
        hace
    }

    fn olvidar_camino(&mut self) {
        self.sueltos.extend(self.camino.drain(..).map(|q| q.0));
    }

    pub fn preferido(&self) -> usize {
        let z = &self.logit;
        (0..z.len()).fold(0, |b, i| if z[i] > z[b] { i } else { b })
    }

    pub fn actuar(&mut self, sesgo: &[f64], temperatura: f64) -> usize {
        if self.pendientes > 0 {
            return self.c.accion_reposo.unwrap_or(self.a_prev);
        }
        let mut temperatura = temperatura;
        if self.c.pulso < 1.0 {
            let mut falta = (-self.c.tau * self.balance / self.g.E_eq).clamp(0.0, 1.0);
            let (fallo, ambos, margen) = self.por;
            if self.c.pulso_por.starts_with("rama") || self.c.pulso_por == "sabe" {
                let [f, peor, b, mejor] = self.ramas.as_ref().map_or([self.fallo, self.fallo_max, 0.0, 0.0], |r| r.cuentas[r.cuenta]);
                falta = if peor > 0.0 && (self.c.pulso_por != "sabe" || self.vigila()) { f / peor } else { 1.0 };
                let (evi, nec) = (self.c.pulso_por == "rama_evi" || self.c.pulso_por == "rama_dos", self.c.pulso_por == "rama_nec" || self.c.pulso_por == "rama_dos");
                if evi && mejor > 0.0 {
                    falta = falta.max(1.0 - b / mejor);
                }
                if let (true, Some(e)) = (nec, self.e_previa) {
                    falta = falta.max(self.hambre(e)).max(self.hambre(e + self.c.tau * self.balance));
                }
            } else if fallo {
                let f = if self.fallo_max > 0.0 { self.fallo / self.fallo_max } else { 1.0 };
                falta = if ambos { f.max(falta) } else { f };
            } else if margen {
                falta = 1.0 - self.confianza;
            }
            self.falta = falta;
            temperatura *= self.c.pulso + (1.0 - self.c.pulso) * falta;
        }
        if self.suf.as_ref().is_some_and(|s| s.examen || s.serena && self.sabe()) {
            temperatura = 0.0;
        }
        if self.c.cuida {
            let d = (self.v_cuad - self.v_media * self.v_media).max(0.0).sqrt();
            if self.valor < self.v_media && self.error <= self.error_lento {
                temperatura *= (1.0 - (self.v_media - self.valor) / d.max(1e-9)).max(0.0);
            }
            self.v_media += (self.valor - self.v_media) / self.c.tau;
            self.v_cuad += (self.valor * self.valor - self.v_cuad) / self.c.tau;
        }
        dgemv(&self.wa, &self.phi, &mut self.logit);
        if self.con_turnos() {
            self.ramas.as_mut().unwrap().actua(&self.wa, &self.phi, &mut self.logit);
        }
        for (l, s) in self.logit.iter_mut().zip(sesgo) {
            *l += s;
        }
        if let Some(m) = self.ejes.as_ref().filter(|m| m.averigua > 0.0) {
            m.averiguar(&mut self.logit);
        }
        if self.expl.is_some() {
            let n = self.necesidad_explorar();
            self.n_exp = n;
            let q = self.expl.as_mut().unwrap();
            dgemv(&q.wx, &self.phi, &mut q.b);
            for b in q.b.iter_mut() {
                *b *= n;
            }
            let media = suma(&q.b) / q.b.len() as f64;
            let mut max = f64::NEG_INFINITY;
            for (l, b) in self.logit.iter_mut().zip(q.b.iter_mut()) {
                *b -= media;
                *l += *b;
                max = max.max(b.abs());
            }
            self.cuenta.necesidad_explorar += n;
            self.cuenta.sesgo_explorar += max;
        }
        if let Some(a) = self.ramas.as_mut().and_then(|r| r.actos.pide()) {
            self.logit[a] += crate::actos::EMPUJON;
        }
        let t = temperatura.max(1e-3);
        for (z, l) in self.pi.iter_mut().zip(&self.logit) {
            *z = l / t;
        }
        let max = self.pi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for z in self.pi.iter_mut() {
            *z -= max;
        }
        self.fx.exp(&mut self.pi);
        let total = suma(&self.pi);
        for p in self.pi.iter_mut() {
            *p /= total;
        }
        if self.por.2 {
            let (u, max) = (1.0 / self.n_acc as f64, self.pi.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            self.confianza += ((max - u) / (1.0 - u) - self.confianza) / self.c.tau;
        }
        let mut u = self.rng.uniforme01();
        if self.c.parejo || self.sorteo == -3 {
            u = self.fase_u.map_or(u, |f| (f + 0.6180339887498949) % 1.0);
            self.fase_u = Some(u);
        }
        u *= 1.0 - 1e-12;
        if self.sorteo > 0 && self.va % self.sorteo != 0 {
            u = self.previo_u;
        } else if self.sorteo == -1 && self.va % 2 == 1 {
            u = (1.0 - self.previo_u) * (1.0 - 1e-12);
        }
        (self.previo_u, self.va) = (u, self.va + 1);
        let mut acum = 0.0;
        let mut a = self.n_acc;
        for (i, p) in self.pi.iter().enumerate() {
            acum = if i == 0 { *p } else { acum + p };
            if acum >= u {
                a = i;
                break;
            }
        }
        assert!(a < self.n_acc, "la probabilidad acumulada no llega a 1");
        let sabe = self.sabe();
        if self.c.reparte_sabe && !sabe {
            self.debe.fill(0.0);
        }
        if self.sorteo == -2 || (self.c.reparte || self.c.reparte_sabe && sabe) && temperatura > 1e-3 {
            for (d, p) in self.debe.iter_mut().zip(&self.pi) {
                *d += p;
            }
            a = (0..self.n_acc).fold(0, |b, i| if self.debe[i] > self.debe[b] { i } else { b });
            self.debe[a] -= 1.0;
        }
        if std::mem::take(&mut self.forzar) {
            a = self.preferido();
        }
        self.desobedecio = self.desobedecio || self.logit.iter().any(|l| *l > self.logit[a]);
        let gl = self.gamma * self.g.lam;
        for (e, f) in self.ec.iter_mut().zip(&self.phi) {
            *e = *e * gl + f;
        }
        for (i, (fila, p)) in self.ea.chunks_exact_mut(self.nf).zip(&self.pi).enumerate() {
            let c = if i == a { 1.0 } else { 0.0 } - p;
            for (e, f) in fila.iter_mut().zip(&self.phi) {
                *e = *e * gl + c * f;
            }
        }
        let ocultas = self.n_entrada..self.n_entrada + self.h.len();
        if self.sin.rasgos_actor {
            for f in self.ea.chunks_exact_mut(self.nf) {
                f[ocultas.clone()].fill(0.0);
            }
        }
        if self.sin.rasgos_critico {
            self.ec[ocultas].fill(0.0);
        }
        self.a_prev = a;
        if self.c.rastro > 0.0 {
            self.temp = temperatura.max(1e-3);
            let w = if self.c.rastro_siempre { 1.0 } else { self.n_exp };
            let mut phi = self.sueltos.pop().unwrap_or_default();
            phi.clone_from(&self.phi);
            self.camino.push_back((phi, a, 0.0, w));
            while self.camino.len() as f64 > 1.0 / (1.0 - self.gamma) {
                self.sueltos.extend(self.camino.pop_front().map(|q| q.0));
            }
        }
        a
    }

    /// La deja como lo que sabe ahora: despierta, sin aprender nada y sin explorar. Con ramas, lo que sabe incluye recordar.
    pub fn congelar(&mut self, para_examen: bool) {
        self.congelada = true;
        if !para_examen {
            return;
        }
        self.e_previa = None;
        self.pendientes = 0;
        if let Some(s) = self.sueno.as_mut() {
            s.alarma = false;
        }
        self.expl = None;
        if self.ramas.is_none() {
            self.suf = None;
            return;
        }
        let (r, _, mut v) = self.con_ramas().unwrap();
        r.sin_practica(&mut v);
        let sabe = self.sabe();
        let (r, s, mut v) = self.con_ramas().unwrap();
        if !sabe {
            r.guardar(&mut v, false);
        }
        r.prueba = false;
        let s = s.unwrap();
        s.cerrada = true;
        s.a = 0.0;
        self.e_vale = false;
    }

    /// La rama i sola, sin las demás.
    pub fn solo_con(&mut self, i: usize) {
        let (r, _, mut v) = self.con_ramas().unwrap();
        r.abrir(&mut v, i);
        self.ramas = None;
        self.e_vale = false;
    }

    /// Diagnóstico: trae una parte de otra red del mismo tamaño. `ojo`: cuántas líneas son del ojo; después van la copia del acto, el
    /// hambre y la constante.
    pub fn injertar(&mut self, parte: &str, otra: &Cerebro, ojo: usize) -> Result<(), String> {
        let (n, nf) = (self.n_entrada, self.nf);
        let mut lectura = |r: std::ops::Range<usize>, actor: bool| {
            if actor {
                for (a, b) in self.wa.chunks_exact_mut(nf).zip(otra.wa.chunks_exact(nf)) {
                    a[r.clone()].copy_from_slice(&b[r.clone()]);
                }
            } else {
                self.wc[r.clone()].copy_from_slice(&otra.wc[r]);
            }
        };
        let f = &otra.red.forma;
        let c = f.capas();
        match parte {
            "actor" => lectura(0..nf, true),
            "actor_ojo" => lectura(0..ojo, true),
            "actor_comun" => lectura(ojo..n, true),
            "actor_ocultas" => lectura(n..n + f.ocultas(), true),
            "actor_anticipo" => lectura(n + f.ocultas()..nf, true),
            "critico" => lectura(0..nf, false),
            "critico_ojo" => lectura(0..ojo, false),
            "critico_comun" => lectura(ojo..n, false),
            "critico_ocultas" => lectura(n..nf, false),
            "ocultas" => {
                self.red.w[..f.w[c]].copy_from_slice(&otra.red.w[..f.w[c]]);
                self.red.b[..f.b[c]].copy_from_slice(&otra.red.b[..f.b[c]]);
            }
            "salida" => {
                self.red.w[f.rw(c)].copy_from_slice(&otra.red.w[f.rw(c)]);
                self.red.b[f.rb(c)].copy_from_slice(&otra.red.b[f.rb(c)]);
            }
            "modos" => self.circuitos.clone_from(&otra.circuitos),
            "contadores" => {
                self.cuenta.pasos = otra.cuenta.pasos;
                self.balance = otra.balance;
                self.error = otra.error;
                self.error_lento = otra.error_lento;
                self.aprendiendo = otra.aprendiendo;
            }
            "sueno" => {
                self.sueno.clone_from(&otra.sueno);
                self.pendientes = 0;
            }
            x => return Err(format!("parte {x:?} desconocida")),
        }
        self.olvidar_camino();
        self.ea.fill(0.0);
        self.ec.fill(0.0);
        self.e_vale = false;
        self.hay_previo = false;
        Ok(())
    }

    /// Los pesos cambiaron desde afuera.
    pub fn pesos_nuevos(&mut self) {
        self.e_vale = false;
    }

    /// Spikes y sinapsis cambiadas desde el último `resultado`.
    pub fn precios(&self) -> [f64; 3] {
        self.c.precios
    }

    pub fn actividad(&self) -> (f64, f64) {
        (self.spk, self.syn)
    }

    pub fn durmiendo(&self) -> bool {
        self.pendientes > 0
    }

    pub fn sueno(&self) -> Option<(&Hipocampo, &Vigilancia)> {
        self.sueno.as_ref().map(|s| (&s.hip, &s.vig))
    }

    pub fn acotados(&self) -> u64 {
        self.circuitos.iter().flatten().map(|c| c.acotados).sum()
    }
}

/// `np.argmax`: el primero de los mayores.
pub fn mayor(x: &[f64]) -> usize {
    let mut j = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[j] {
            j = i;
        }
    }
    j
}

/// La sonda del olvido: el error de la corteza en una entrada guardada, sin aprender, anotando sus spikes en `gasto`.
fn sonda<'a>(red: &'a Red, e: &'a mut [f32], fx: &'a Funciones, eps: f64, gasto: &'a mut f64) -> impl FnMut(&[f32], usize) -> f64 + 'a {
    move |x, clase| {
        e[..x.len()].copy_from_slice(x);
        red.propagar(e, fx);
        *gasto += red.spikes(e);
        error_de(&e[red.forma.re(red.forma.capas())], clase, eps)
    }
}
