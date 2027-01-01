//! El lote (nucleo/lote): muchas vidas iguales, con otra semilla, avanzan juntas. Acá nacen y se resumen con el mismo código que una vida suelta;
//! en el medio pasan a un bloque de memoria y las lleva el motor, que hoy es la biblioteca de CPU y en una placa, la de CUDA: las dos tienen las
//! mismas entradas.

use std::ffi::{c_char, CString};
use std::os::raw::c_int;

use serde_json::{json, Value};

use crate::agente::Agente;
use crate::azar::Azar;
use crate::cerebro::ConfCerebro;
use crate::hipocampo::{huella, Asamblea, ConfSueno, Hipocampo, Vigilancia};
use crate::mate::Funciones;
use crate::mundos::{acrobot, atrapar, carro, montana, pong, Economia};
use crate::vida::{correr, resumir, ConfMundo, ConfVida, PongAnotado, Ventana};

const CAPAS: usize = 8;

/// `Conf` en nucleo/lote/plano.h.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
struct Conf {
    mundo: i64,
    capas: i64,
    tam: [i64; CAPAS + 1],
    n_entrada: i64,
    n_acc: i64,
    con_modos: i64,
    con_sueno: i64,
    con_profundidad: i64,
    con_siguiente: i64,
    reposo: i64,
    periodo_critico: i64,
    /// Si explora, con silencio y con sustento.
    explorar: [i64; 3],
    sueno: [i64; 14],
    red: [f64; 18],
    umbrales: [f64; 4],
    genes: [f64; 14],
    eco: [f64; 4],
    m: [f64; 24],
}

type Avanzar = unsafe extern "C" fn(*const u64, *mut u8, i64, i64, c_int) -> c_int;
type Bajar = unsafe extern "C" fn(*const u64, *mut u8, i64) -> c_int;
type Campo = unsafe extern "C" fn(*const u64, *const c_char, *mut i64, *mut i64, *mut c_int, *mut c_int) -> c_int;

/// Las entradas de la biblioteca del motor.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Motor {
    plano: unsafe extern "C" fn(*const Conf, *mut u64) -> i64,
    campo: Campo,
    avanzar: Avanzar,
    ancho: unsafe extern "C" fn() -> c_int,
    /// Trae los bloques enteros a la memoria del anfitrión y suelta los de la placa; en CPU no hace nada.
    bajar: Bajar,
}

/// Lo que un mundo le da al lote: su número, sus constantes y su estado.
trait EnLote: Ventana + Sized {
    const CUAL: i64;
    fn constantes(&self) -> Result<([f64; 24], Economia), String>;
    /// (estado, enteros, azar), como los ordena nucleo/lote/mundos.h.
    fn sale(&self) -> ([f64; 12], [i64; 12], &Azar);
    fn vuelve(&mut self, s: &[f64; 12], i: &[i64; 12], r: Azar, e: f64, gasto: f64);
    fn energia_y_gasto(&self) -> (f64, f64);
    fn linea(&mut self, l: &[f64]);
    /// La energía y el nivel de ahora, para la serie.
    fn al_dia(&mut self, e: f64, nivel: i64);
}

macro_rules! con_episodios {
    () => {
        fn al_dia(&mut self, e: f64, _: i64) {
            self.e = e;
        }
        fn energia_y_gasto(&self) -> (f64, f64) {
            (self.e, self.gasto)
        }
        fn linea(&mut self, l: &[f64]) {
            self.episodios.push((l[1] as u64, l[2] as u64, l[3], (l[2] - l[1]) as u64, l[4] != 0.0));
        }
    };
}

macro_rules! mundo_de_gimnasio {
    ($t:ty, $cual:expr, $c:ident => [$($m:expr),*], $n:expr, $signo:expr, $m2:ident => $mirar:expr) => {
        impl EnLote for $t {
            const CUAL: i64 = $cual;
            fn constantes(&self) -> Result<([f64; 24], Economia), String> {
                let $c = self;
                let mut m = [0.0; 24];
                for (a, b) in m.iter_mut().zip([$($m),*]) {
                    *a = b;
                }
                m[23] = $c.ancho_de_sitio();
                Ok((m, self.eco))
            }
            fn sale(&self) -> ([f64; 12], [i64; 12], &Azar) {
                let mut s = [0.0; 12];
                s[..$n].copy_from_slice(&self.estado()[..$n]);
                let mut i = [0; 12];
                i[..4].copy_from_slice(&[self.t as i64, self.t_ep as i64, self.nuevo as i64, self.ep.0 as i64]);
                (s, i, &self.rng)
            }
            fn vuelve(&mut self, s: &[f64; 12], i: &[i64; 12], r: Azar, e: f64, gasto: f64) {
                self.poner(s);
                (self.t, self.t_ep, self.nuevo) = (i[0] as u64, i[1] as u64, i[2] != 0);
                self.ep = (i[3] as u64, $signo * i[1] as f64, i[1] as u64);
                (self.rng, self.e, self.gasto) = (r, e, gasto);
                let $m2 = self;
                $mirar;
            }
            con_episodios!();
        }
    };
}
mundo_de_gimnasio!(carro::Carro, 0, x => [x.c.limite as f64, x.c.pago_paso, x.c.costo_caida], 4, 1.0, x => x.mirar());
mundo_de_gimnasio!(montana::Montana, 1, x => [x.c.limite as f64, x.c.pago_cima, x.c.moldeado], 2, -1.0, x => x.mirar());
mundo_de_gimnasio!(acrobot::Acrobot, 2, x => [x.c.limite as f64, x.c.pago_cima], 4, -1.0, _x => ());

impl EnLote for atrapar::Atrapar {
    const CUAL: i64 = 3;
    fn constantes(&self) -> Result<([f64; 24], Economia), String> {
        let mut m = [0.0; 24];
        (m[0], m[1]) = (self.c.pago_acierto, self.c.costo_error);
        Ok((m, self.eco))
    }
    fn sale(&self) -> ([f64; 12], [i64; 12], &Azar) {
        let mut i = [0; 12];
        let v = [self.t as i64, (self.t - self.t0) as i64, self.nuevo as i64, self.t0 as i64, self.fila as i64, self.col as i64, self.paleta as i64];
        i[..7].copy_from_slice(&v);
        ([0.0; 12], i, &self.rng)
    }
    fn vuelve(&mut self, _: &[f64; 12], i: &[i64; 12], r: Azar, e: f64, gasto: f64) {
        (self.t, self.nuevo, self.t0) = (i[0] as u64, i[2] != 0, i[3] as u64);
        (self.fila, self.col, self.paleta) = (i[4] as usize, i[5] as usize, i[6] as usize);
        (self.rng, self.e, self.gasto) = (r, e, gasto);
    }
    con_episodios!();
}

impl EnLote for PongAnotado {
    const CUAL: i64 = 4;
    fn constantes(&self) -> Result<([f64; 24], Economia), String> {
        let c = &self.m.c;
        if c.muerte {
            return Err("pong con muerte no está en el lote".into());
        }
        let v = [
            c.ancho,
            c.alto,
            c.radio,
            c.v_paleta,
            c.angulo_max,
            c.giro_golpe,
            c.pausa as f64,
            c.pago_golpe,
            c.costo_error,
            c.evolucion_desde as f64,
            c.nivel_max as f64,
            c.dv_nivel,
            c.dl_nivel,
            c.sitios as f64,
            c.sitios_paleta as f64,
            c.paleta_min,
            c.dominio_llegadas as f64,
            c.dominio_tasa,
            c.v_pelota,
            c.paleta,
        ];
        let mut m = [0.0; 24];
        m[..v.len()].copy_from_slice(&v);
        Ok((m, self.m.eco))
    }
    fn sale(&self) -> ([f64; 12], [i64; 12], &Azar) {
        let m = &self.m;
        let sitio = |x: &[f64]| x.iter().position(|v| *v != 0.0);
        let previo = sitio(&m.previo);
        let s = [m.py, m.bx, m.by, m.vx, m.vy, m.v_pel, m.pal, previo.map_or(0.0, |j| m.previo[j]), 0.0, 0.0, 0.0, 0.0];
        let i = [
            m.t as i64,
            0,
            0,
            0,
            m.bola as i64,
            m.sitio_previo.map_or(-1, |v| v as i64),
            m.espera,
            m.nivel,
            m.llegadas as i64,
            m.golpes as i64,
            previo.map_or(-1, |v| v as i64),
            0,
        ];
        (s, i, &m.rng)
    }
    fn vuelve(&mut self, s: &[f64; 12], i: &[i64; 12], r: Azar, e: f64, gasto: f64) {
        let m = &mut self.m;
        [m.py, m.bx, m.by, m.vx, m.vy, m.v_pel, m.pal] = s[..7].try_into().unwrap();
        m.previo.fill(0.0);
        if i[10] >= 0 {
            m.previo[i[10] as usize] = s[7];
        }
        (m.t, m.bola, m.sitio_previo, m.espera) = (i[0] as u64, i[4] != 0, (i[5] >= 0).then_some(i[5] as usize), i[6]);
        (m.nivel, m.llegadas, m.golpes) = (i[7], i[8] as usize, i[9] as u64);
        (m.rng, m.e, m.gasto) = (r, e, gasto);
    }
    fn energia_y_gasto(&self) -> (f64, f64) {
        (self.m.e, self.m.gasto)
    }
    fn al_dia(&mut self, e: f64, nivel: i64) {
        (self.m.e, self.m.nivel) = (e, nivel);
    }
    fn linea(&mut self, l: &[f64]) {
        let m = &mut self.m;
        let t = l[1] as u64;
        match l[0] as i64 {
            1 => m.peloteos.push((t, None, 0, false)),
            2 => {
                let golpe = l[2] != 0.0;
                m.eventos.push((t, golpe as u8, l[3] as i64));
                let p = m.peloteos.last_mut().unwrap();
                if golpe {
                    p.2 += 1;
                    self.golpes += 1;
                } else {
                    (p.1, p.3) = (Some(t), true);
                    self.errores += 1;
                }
            }
            _ => {
                m.cambios.push((t, l[2] as i64));
                m.bloques_subida.push(l[3] as u64);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------- memoria
/// Un número de cualquiera de los tipos del bloque.
trait Dato: Copy {
    fn de(x: f64) -> Self;
    fn a(self) -> f64;
}
macro_rules! dato {
    ($t:ty) => {
        impl Dato for $t {
            fn de(x: f64) -> Self {
                x as $t
            }
            fn a(self) -> f64 {
                self as f64
            }
        }
    };
}
dato!(f32);
dato!(f64);
dato!(i32);
dato!(u8);
dato!(u16);

/// Una línea de caché: así los paquetes de registros quedan alineados.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Linea([u64; 8]);

struct Bloques {
    motor: Motor,
    plano: Vec<u64>,
    datos: Vec<Linea>,
    por_vida: usize,
    ancho: usize,
    grupos: usize,
}

#[derive(Clone, Copy)]
struct Lugar {
    en: usize,
    largo: usize,
    tipo: c_int,
    tejido: bool,
}

impl Bloques {
    fn nuevos(motor: Motor, c: &Conf, vidas: usize) -> Self {
        let mut plano = vec![0u64; 2048];
        // SEGURIDAD: el plano entra de sobra en 2 048 palabras (se comprueba), y `c` es la configuración que espera.
        let (n, ancho) = unsafe { ((motor.plano)(c, plano.as_mut_ptr()), (motor.ancho)() as usize) };
        assert!(n as usize <= 8 * plano.len(), "el plano no entra");
        let por_vida = plano[(n as usize) / 8 - 1] as usize;
        let grupos = vidas.div_ceil(ancho);
        Self { motor, plano, datos: vec![Linea([0; 8]); (por_vida * ancho * grupos).div_ceil(64)], por_vida, ancho, grupos }
    }

    fn lugar(&self, nombre: &str) -> Lugar {
        let (mut en, mut largo, mut tipo, mut tejido) = (0, 0, 0, 0);
        let c = CString::new(nombre).unwrap();
        // SEGURIDAD: punteros a variables de esta función.
        let hay = unsafe { (self.motor.campo)(self.plano.as_ptr(), c.as_ptr(), &mut en, &mut largo, &mut tipo, &mut tejido) };
        assert!(hay != 0, "el lote no tiene {nombre}");
        Lugar { en: en as usize, largo: largo as usize, tipo, tejido: tejido != 0 }
    }

    /// El elemento i de la vida v: su dirección en el bloque, en elementos de T.
    fn direccion<T>(&self, l: Lugar, v: usize, i: usize) -> usize {
        debug_assert!(i < l.largo);
        let (g, c, a) = (v / self.ancho, v % self.ancho, self.ancho);
        let ini = (g * self.por_vida * a + l.en * a) / std::mem::size_of::<T>();
        ini + if l.tejido { i * a + c } else { c * l.largo + i }
    }

    fn mem<T: Copy>(&mut self) -> &mut [T] {
        let n = self.datos.len() * 64 / std::mem::size_of::<T>();
        // SEGURIDAD: números sueltos sobre memoria inicializada y alineada a 8 bytes.
        unsafe { std::slice::from_raw_parts_mut(self.datos.as_mut_ptr() as *mut T, n) }
    }

    fn poner_en<T: Dato>(&mut self, l: Lugar, v: usize, x: impl Iterator<Item = f64>) {
        for (i, x) in x.enumerate() {
            let d = self.direccion::<T>(l, v, i);
            self.mem::<T>()[d] = T::de(x);
        }
    }
    fn sacar_de<T: Dato>(&mut self, l: Lugar, v: usize, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let d = self.direccion::<T>(l, v, i);
                self.mem::<T>()[d].a()
            })
            .collect()
    }

    fn poner(&mut self, nombre: &str, v: usize, x: impl ExactSizeIterator<Item = f64>) {
        let l = self.lugar(nombre);
        assert!(x.len() <= l.largo, "{nombre}: {} y entran {}", x.len(), l.largo);
        match l.tipo {
            0 => self.poner_en::<f32>(l, v, x),
            1 => self.poner_en::<f64>(l, v, x),
            2 => self.poner_en::<i32>(l, v, x),
            4 => self.poner_en::<u8>(l, v, x),
            _ => self.poner_en::<u16>(l, v, x),
        }
    }
    fn uno(&mut self, nombre: &str, v: usize, x: f64) {
        self.poner(nombre, v, std::iter::once(x));
    }
    fn sacar(&mut self, nombre: &str, v: usize) -> Vec<f64> {
        let l = self.lugar(nombre);
        self.sacar_n(l, v, l.largo)
    }
    fn sacar_n(&mut self, l: Lugar, v: usize, n: usize) -> Vec<f64> {
        match l.tipo {
            0 => self.sacar_de::<f32>(l, v, n),
            1 => self.sacar_de::<f64>(l, v, n),
            2 => self.sacar_de::<i32>(l, v, n),
            4 => self.sacar_de::<u8>(l, v, n),
            _ => self.sacar_de::<u16>(l, v, n),
        }
    }
    fn dame(&mut self, nombre: &str, v: usize) -> f64 {
        let l = self.lugar(nombre);
        self.sacar_n(l, v, 1)[0]
    }

    fn azar(&mut self, cual: usize, v: usize, r: &Azar) {
        let l = self.lugar("AZAR");
        for (i, x) in r.a_estado().into_iter().enumerate() {
            let d = self.direccion::<u64>(l, v, 6 * cual + i);
            self.mem::<u64>()[d] = x;
        }
    }
    fn sacar_azar(&mut self, cual: usize, v: usize) -> Azar {
        let l = self.lugar("AZAR");
        let e = std::array::from_fn(|i| {
            let d = self.direccion::<u64>(l, v, 6 * cual + i);
            self.mem::<u64>()[d]
        });
        Azar::de_estado(&e)
    }
}

fn si(x: bool) -> f64 {
    x as u8 as f64
}
fn f(x: &[f32]) -> impl ExactSizeIterator<Item = f64> + '_ {
    x.iter().map(|v| *v as f64)
}
fn d(x: &[f64]) -> impl ExactSizeIterator<Item = f64> + '_ {
    x.iter().copied()
}
fn a_f32(x: Vec<f64>) -> Vec<f32> {
    x.into_iter().map(|v| v as f32).collect()
}

// ---------------------------------------------------------------------------------------- una vida entra y sale
fn configurar(m: &impl EnLote, c: &ConfVida, cual: i64) -> Result<Conf, String> {
    let (k, g) = (&c.cerebro, &c.genes);
    let no = |hay: bool, que: &str| if hay { Err(format!("{que} no está en el lote")) } else { Ok(()) };
    no(k.plasticidad != "completa" || k.compuerta != "alostatica_informacion" || k.salida != "logodds", "otra plasticidad, compuerta o salida")?;
    // todos los campos, por su nombre: una pieza nueva del cerebro o del sueño no compila hasta decidir acá qué hace el lote con ella
    #[rustfmt::skip]
    let ConfCerebro {
        // las lleva
        ocultas: _, eta: _, amp: _, resolucion: _, semilla: _, escala_rasgos: _, tau: _, kappa: _, tau_balance: _, tau_error: _, eps_pred: _, theta: _,
        delta: _, tau_lento: _, periodo_critico: _, modos: _, accion_reposo: _, explorar: _, tau_explorar: _, silencio: _, sustento: _, profundidad: _,
        // solo cuentan con una pieza que se rechaza
        p_azar: _, precios: _, tau_soltar: _, eta_marco: _, marco_azar: _, premio_critico: _, soltar_por: _, marco_por: _, marco_ejes: _, marco_rama: _, marco_onda: _, averigua: _,
        // se miran acá o arriba
        plasticidad: _, compuerta: _, salida: _, sueno, suficiencia, ramas, sin, explorar_azar, lee_anticipo, soltar, marco, premio_ocultas, anticipa_ocultas, horizonte, recorte, consecuencia: _, suerte, rastro, media, rastro_malo: _, rastro_siempre: _, rastro_lam: _, pulso, pulso_por: _,
    } = k;
    no(suficiencia.is_some() || ramas.is_some() || !sin.is_empty(), "la suficiencia, las ramas o sacar piezas")?;
    no(explorar_azar.is_some() || lee_anticipo.k > 0.0 || *soltar > 0.0 || *marco > 0.0, "explorar_azar, lee_anticipo, soltar o el marco propio")?;
    no(*horizonte > 0.0 || *recorte != 5.0 || *suerte || *rastro > 0.0 || *media || *pulso != 1.0, "el horizonte, otro recorte, la suerte o el rastro")?;
    no(*premio_ocultas != 0.0 || *anticipa_ocultas != 1.0, "el premio hasta las ocultas")?;
    no(!c.ocultas_dadas.is_empty() || !c.actor_dado.is_empty() || c.guia.1 > 0.0 || c.plano > 0.0 || c.senal > 0 || c.decisiones.1 > 0 || c.ve_si_llega || c.capa_critico.is_some() || c.aparte.is_some() || c.compara.0 > 0.0 || c.examen_mundo.is_some(), "una intervención de diagnóstico")?;
    no(c.tendencia != 0.0 || c.registrar || c.logro.is_some() || c.examen > 0, "la tendencia, el resultado como premio, el examen o el registro paso a paso")?;
    no(k.ocultas.is_empty() || k.ocultas.len() + 1 > CAPAS, "esa cantidad de capas")?;
    let ns = m.n_sentidos();
    no(k.modos > 0.0 && k.ocultas.iter().chain([&ns]).any(|n| *n > 255), "una capa de más de 255 con modos")?;
    if let Some(s) = sueno {
        #[rustfmt::skip]
        let ConfSueno {
            por_asamblea: _, k_dg: _, n_sonda: _, muestras: _, max_ausentes: _, n_ausente: _, max_repasos: _, margen_fiel: _, bloque: _,
            repasos_por_paso: _, theta_on: _, theta_off: _, n_max: _, n_min: _, theta_ctx: _, semilla_giro: _,
            // `chequeo` es del sueño que no es seguro; `reserva`, del goteo; `k` y `memoria`, del generativo, que el cerebro ya rechaza
            chequeo: _, reserva: _, k: _, memoria: _,
            seguro: _, goteo: _, reposo: _, cobra_hipocampo: _, prioridad: _, separacion: _, indice: _, n_dg: _, hasta_ramas: _,
        } = s;
        no(!s.seguro || s.goteo || s.reposo || s.cobra_hipocampo || !s.prioridad || !s.separacion || !s.indice || s.n_dg % 16 != 0, "ese sueño")?;
    }
    let mut tam = [0; CAPAS + 1];
    tam[0] = ns as i64;
    for (a, b) in tam[1..].iter_mut().zip(k.ocultas.iter().chain([&4])) {
        *a = *b as i64;
    }
    let p = k.profundidad.as_ref();
    let s = k.sueno.clone().unwrap_or_default();
    // un tope generoso; la vida que abra más asambleas se corre suelta
    let tope = (8 + c.pasos as i64 / 250).clamp(16, 512);
    let (mm, eco) = m.constantes()?;
    Ok(Conf {
        mundo: cual,
        capas: k.ocultas.len() as i64 + 1,
        tam,
        n_entrada: ns as i64 + 2,
        n_acc: m.n_actos() as i64,
        con_modos: (k.modos > 0.0) as i64,
        con_sueno: k.sueno.is_some() as i64,
        con_profundidad: p.is_some() as i64,
        con_siguiente: p.is_some_and(|p| p.siguiente > 0.0) as i64,
        reposo: k.accion_reposo.map_or(-1, |a| a as i64),
        periodo_critico: k.periodo_critico,
        explorar: [(k.explorar > 0.0) as i64, k.silencio as i64, k.sustento as i64],
        sueno: [
            tope,
            s.por_asamblea as i64,
            s.n_dg as i64,
            s.k_dg as i64,
            s.n_sonda,
            s.muestras as i64,
            s.max_ausentes as i64,
            s.n_ausente,
            s.max_repasos,
            s.bloque,
            s.repasos_por_paso,
            s.n_min,
            s.n_max,
            s.semilla_giro.is_some() as i64,
        ],
        red: [
            k.eta,
            k.amp,
            25.0,
            k.resolucion,
            k.escala_rasgos,
            k.eps_pred,
            k.kappa,
            k.theta,
            k.delta,
            k.tau,
            1.0 / k.tau_balance,
            1.0 / k.tau_error,
            1.0 / k.tau_lento,
            k.modos,
            p.map_or(0.0, |p| p.olvido),
            p.map_or(0.0, |p| p.siguiente),
            k.explorar,
            k.tau_explorar,
        ],
        umbrales: [s.theta_on, s.theta_off.unwrap_or(s.theta_on / 2.0), s.theta_ctx, s.margen_fiel],
        genes: [
            g.E_eq,
            g.imp_n,
            g.imp_m,
            g.g_recompensa,
            g.eta_actor,
            g.eta_critico,
            g.lam,
            g.gamma,
            g.tau_valencia,
            g.tau_activacion,
            g.k_temp_valencia,
            g.k_temp_activacion,
            g.k_plast_activacion,
            g.temperatura,
        ],
        eco: [eco.basal, eco.por_spike, eco.por_sinapsis, eco.e_max],
        m: mm,
    })
}

fn meter(b: &mut Bloques, v: usize, m: &impl EnLote, ag: &mut Agente) {
    let c = &mut ag.cerebro;
    b.poner("W", v, f(&c.red.w));
    b.poner("B", v, f(&c.red.b));
    b.poner("Y", v, f(&c.red.y));
    b.poner("ACT", v, f(&c.e));
    for (n, x) in [("WA", &c.wa), ("EA", &c.ea), ("WC", &c.wc), ("EC", &c.ec), ("PHI", &c.phi)] {
        b.poner(n, v, d(x));
    }
    b.poner("PRED", v, d(&c.pred));
    b.poner("CUENTA", v, c.cuenta.del_lote().map(|x| *x).into_iter());
    let (e, gasto) = m.energia_y_gasto();
    for (n, x) in [
        ("VALOR", c.valor),
        ("HAY_PREVIO", si(c.hay_previo)),
        ("HAY_E", si(c.e_previa.is_some())),
        ("E_PREVIA", c.e_previa.unwrap_or(0.0)),
        ("HAY_IMPULSO", si(ag.impulso_previo.is_some())),
        ("IMPULSO", ag.impulso_previo.unwrap_or(0.0)),
        ("HAY_V", si(ag.v_previo.is_some())),
        ("V_PREV", ag.v_previo.unwrap_or(0.0)),
        ("APRENDIENDO", si(c.aprendiendo)),
        ("PENDIENTES", c.pendientes as f64),
        ("A_PREV", c.a_prev as f64),
        ("ACCION", ag.accion as f64),
        ("PASOS", c.cuenta.pasos as f64),
        ("BALANCE", c.balance),
        ("ERR", c.error),
        ("ERR_LENTO", c.error_lento),
        ("EMO_V", ag.emo.v),
        ("EMO_A", ag.emo.a),
        ("ENERGIA", e),
        ("GASTO", gasto),
        ("P_PASO", c.prof.as_ref().and_then(|p| p.paso).unwrap_or(-5) as f64),
        ("P_VALIA", si(c.prof.as_ref().is_some_and(|p| p.valia))),
    ] {
        b.uno(n, v, x);
    }
    if let Some(q) = &c.expl {
        b.poner("X_U", v, d(&q.u));
        b.poner("X_E", v, d(&q.e));
        b.poner("X_W", v, d(&q.wx));
        for (n, x) in [("X_HAY", si(q.v.is_some())), ("X_V", q.v.unwrap_or(0.0)), ("X_P", q.p), ("X_D", q.delta), ("POT_MOV", c.potencia), ("COBRADO", c.cobrado)] {
            b.uno(n, v, x);
        }
    }
    let ci: Vec<_> = c.circuitos.iter().flatten().collect();
    if !ci.is_empty() {
        let todos = |g: &dyn Fn(&crate::modos::Circuito) -> Vec<f64>| ci.iter().flat_map(|q| g(q)).collect::<Vec<f64>>();
        b.poner("H", v, todos(&|q| f(&q.h).collect()).into_iter());
        b.poner("U", v, todos(&|q| q.u.clone()).into_iter());
        b.poner("AT", v, todos(&|q| q.a.clone()).into_iter());
        b.poner("LAM", v, todos(&|q| q.lam.clone()).into_iter());
        b.poner("BUF", v, todos(&|q| f(&q.buf).collect()).into_iter());
        // por capa, desde la 1
        let capa = |g: &dyn Fn(&crate::modos::Circuito) -> f64| std::iter::once(0.0).chain(ci.iter().map(|q| g(q))).collect::<Vec<f64>>();
        b.poner("POT", v, capa(&|q| q.pot.unwrap_or(0.0)).into_iter());
        b.poner("CON_POT", v, capa(&|q| si(q.pot.is_some())).into_iter());
        b.poner("POTENCIA", v, capa(&|q| q.potencia.unwrap_or(0.0)).into_iter());
        b.poner("AL_DIA", v, capa(&|q| si(q.base_al_dia)).into_iter());
        b.poner("NBUF", v, capa(&|q| q.nbuf as f64).into_iter());
        b.poner("SYN_H", v, capa(&|q| q.syn as f64).into_iter());
        b.poner("SPK_L", v, capa(&|q| q.spk).into_iter());
        b.poner("SPK_SO", v, capa(&|q| q.spk_sin_observar).into_iter());
        b.poner("ACOTADOS", v, capa(&|q| q.acotados as f64).into_iter());
    }
    if let Some((p, s)) = c.prof.as_ref().and_then(|p| p.siguiente.as_ref().map(|s| (p, s))) {
        b.poner("P_ACT", v, f(&p.e));
        b.poner("P_TRAZA", v, f(&p.trazas));
        for (n, g) in [("S_A", 0), ("S_P", 1), ("S_C", 2), ("S_Q", 3)] {
            let x: Vec<f64> = s.capas.iter().flat_map(|k| f([&k.a, &k.p, &k.c, &k.q][g]).collect::<Vec<_>>()).collect();
            b.poner(n, v, x.into_iter());
        }
    }
    b.azar(0, v, &c.rng);
    b.azar(1, v, &c.azar_evento);
    let (s, i, r) = m.sale();
    b.poner("M_S", v, d(&s));
    b.poner("M_I", v, i.map(|x| x as f64).into_iter());
    b.azar(2, v, r);
    if let Some(s) = &c.sueno {
        b.azar(3, v, &s.hip.rng);
        b.azar(4, v, &s.hip.rng_ep);
        b.azar(5, v, &s.vig.rng);
        assert!(s.hip.asambleas.is_empty(), "el lote toma vidas recién nacidas");
        b.poner("DG", v, f(&s.hip.dg));
        b.uno("NOVEDAD", v, s.hip.nov);
        b.uno("NECESIDAD", v, s.vig.necesidad);
    }
}

fn sacar(b: &mut Bloques, v: usize, m: &mut impl EnLote, ag: &mut Agente) {
    let c = &mut ag.cerebro;
    c.red.w = a_f32(b.sacar("W", v));
    c.red.b = a_f32(b.sacar("B", v));
    c.red.y = a_f32(b.sacar("Y", v));
    c.e = a_f32(b.sacar("ACT", v));
    c.e_vale = false;
    (c.wa, c.ea, c.wc, c.ec, c.phi) = (b.sacar("WA", v), b.sacar("EA", v), b.sacar("WC", v), b.sacar("EC", v), b.sacar("PHI", v));
    c.pred.copy_from_slice(&b.sacar("PRED", v));
    for (a, x) in c.cuenta.del_lote().into_iter().zip(b.sacar("CUENTA", v)) {
        *a = x;
    }
    let mut n = |k: &str| b.dame(k, v);
    c.valor = n("VALOR");
    c.hay_previo = n("HAY_PREVIO") != 0.0;
    c.e_previa = (n("HAY_E") != 0.0).then_some(n("E_PREVIA"));
    ag.impulso_previo = (n("HAY_IMPULSO") != 0.0).then_some(n("IMPULSO"));
    ag.v_previo = (n("HAY_V") != 0.0).then_some(n("V_PREV"));
    c.aprendiendo = n("APRENDIENDO") != 0.0;
    c.pendientes = n("PENDIENTES") as i64;
    c.a_prev = n("A_PREV") as usize;
    ag.accion = n("ACCION") as i64;
    c.cuenta.pasos = n("PASOS") as i64;
    (c.balance, c.error, c.error_lento) = (n("BALANCE"), n("ERR"), n("ERR_LENTO"));
    (ag.emo.v, ag.emo.a) = (n("EMO_V"), n("EMO_A"));
    let (e, gasto) = (n("ENERGIA"), n("GASTO"));
    if let Some(p) = c.prof.as_mut() {
        let paso = n("P_PASO") as i64;
        p.paso = (paso >= 0).then_some(paso);
        p.valia = n("P_VALIA") != 0.0;
        if let Some(s) = p.siguiente.as_mut() {
            p.e = a_f32(b.sacar("P_ACT", v));
            p.trazas = a_f32(b.sacar("P_TRAZA", v));
            let todo = ["S_A", "S_P", "S_C", "S_Q"].map(|k| a_f32(b.sacar(k, v)));
            let mut de = [0; 4];
            for k in s.capas.iter_mut() {
                for (g, x) in [&mut k.a, &mut k.p, &mut k.c, &mut k.q].into_iter().enumerate() {
                    let n = x.len();
                    x.copy_from_slice(&todo[g][de[g]..de[g] + n]);
                    de[g] += n;
                }
            }
        }
    }
    if let Some(q) = c.expl.as_mut() {
        (q.u, q.e, q.wx) = (b.sacar("X_U", v), b.sacar("X_E", v), b.sacar("X_W", v));
        let mut n = |k: &str| b.dame(k, v);
        q.v = (n("X_HAY") != 0.0).then_some(n("X_V"));
        (q.p, q.delta) = (n("X_P"), n("X_D"));
        (c.potencia, c.cobrado) = (n("POT_MOV"), n("COBRADO"));
    }
    if c.circuitos.iter().any(|q| q.is_some()) {
        let [h, u, a, lam, buf] = ["H", "U", "AT", "LAM", "BUF"].map(|k| b.sacar(k, v));
        let capa = ["POT", "CON_POT", "POTENCIA", "AL_DIA", "NBUF", "SYN_H", "SPK_L", "SPK_SO", "ACOTADOS"].map(|k| b.sacar(k, v));
        let (mut ih, mut ia, mut il, mut ib) = (0, 0, 0, 0);
        for (l, q) in c.circuitos.iter_mut().enumerate() {
            let Some(q) = q else { continue };
            let (nh, na, nl, nb) = (q.h.len(), q.a.len(), q.lam.len(), q.buf.len());
            q.h = h[ih..ih + nh].iter().map(|x| *x as f32).collect();
            q.u = u[ih..ih + nh].to_vec();
            q.a = a[ia..ia + na].to_vec();
            q.lam = lam[il..il + nl].to_vec();
            q.buf = buf[ib..ib + nb].iter().map(|x| *x as f32).collect();
            (ih, ia, il, ib) = (ih + nh, ia + na, il + nl, ib + nb);
            let k: [f64; 9] = std::array::from_fn(|j| capa[j][l]);
            q.pot = (k[1] != 0.0).then_some(k[0]);
            q.potencia = (k[1] != 0.0).then_some(k[2]);
            (q.base_al_dia, q.nbuf, q.syn, q.spk, q.spk_sin_observar, q.acotados) = (k[3] != 0.0, k[4] as usize, k[5] as u64, k[6], k[7], k[8] as u64);
        }
    }
    c.rng = b.sacar_azar(0, v);
    c.azar_evento = b.sacar_azar(1, v);
    let (s, i) = (b.sacar("M_S", v), b.sacar("M_I", v));
    let r = b.sacar_azar(2, v);
    m.vuelve(&s.try_into().unwrap(), &std::array::from_fn(|j| i[j] as i64), r, e, gasto);
    if let Some(s) = c.sueno.as_mut() {
        s.alarma = b.dame("ALARMA", v) != 0.0;
        s.repasos_alarma = b.dame("REP_ALARMA", v) as i64;
        s.hip.rng = b.sacar_azar(3, v);
        s.hip.rng_ep = b.sacar_azar(4, v);
        s.vig.rng = b.sacar_azar(5, v);
        sacar_hipocampo(b, v, &mut s.hip);
        sacar_vigilancia(b, v, &mut s.vig);
    }
}

fn sacar_hipocampo(b: &mut Bloques, v: usize, h: &mut Hipocampo) {
    let n = b.dame("N_ASAM", v) as usize;
    let mut u = |k: &str| b.dame(k, v);
    (h.contexto, h.nov) = (u("CONTEXTO") as usize, u("NOVEDAD"));
    (h.contextos_abiertos, h.n_vigilia) = (u("ABIERTOS") as u64, u("N_VIGILIA") as i64);
    (h.confirmados, h.refutados, h.guardados) = (u("CONFIRMADOS") as u64, u("REFUTADOS") as u64, u("GUARDADOS") as u64);
    let actual = b.sacar("ACTUAL", v);
    h.actual = std::array::from_fn(|j| (actual[j] > 0.0).then(|| actual[j] as usize - 1));
    let mut col = |k: &str, por: usize| {
        let l = b.lugar(k);
        b.sacar_n(l, v, n * por)
    };
    let [clase, ctx, nn, ult, of, gu, va, hay, dd, de, re, so, rr] =
        ["AS_CLASE", "AS_CONTEXTO", "AS_N", "AS_ULTIMA", "AS_OFRECIDOS", "AS_GUARDADOS", "AS_VALIDOS", "AS_HAY", "AS_D", "AS_DEBIL", "AS_REF", "AS_SONDA", "AS_REAL"]
            .map(|k| col(k, 1));
    let mu = col("AS_MU", h.n);
    h.asambleas = (0..n)
        .map(|i| {
            let tiene = |b: u32| hay[i] as u32 & b != 0;
            Asamblea {
                clase: clase[i] as usize,
                contexto: ctx[i] as usize,
                n: nn[i] as i64,
                mu: mu[i * h.n..(i + 1) * h.n].to_vec(),
                d: dd[i],
                debil: de[i],
                ultima: ult[i] as i64,
                referencia: tiene(1).then_some(re[i]),
                e_sonda: tiene(2).then_some(so[i]),
                e_real: tiene(4).then_some(rr[i]),
                ofrecidos: of[i] as usize,
                guardados: gu[i] as usize,
                validos: va[i] as usize,
            }
        })
        .collect();
    let m = h.c.por_asamblea;
    h.x = col("EP_X", m * h.n).iter().map(|x| *x as u8).collect();
    h.y = col("EP_Y", m).iter().map(|x| *x as u8).collect();
    h.refutado = col("EP_REF", m).iter().map(|x| *x != 0.0).collect();
    h.clave = col("EP_CLAVE", m * h.c.k_dg).iter().flat_map(|x| (*x as u16).to_le_bytes()).collect();
    let largo = h.largo_clave;
    h.indice = b.sacar("TABLA", v).iter().filter(|e| **e > 0.0).map(|e| *e as usize - 1).map(|e| (huella(&h.clave[e * largo..(e + 1) * largo]), e)).collect();
}

fn sacar_vigilancia(b: &mut Bloques, v: usize, g: &mut Vigilancia) {
    let n = b.dame("N_ALARMA", v) as usize;
    g.alarma = b.sacar("L_ALARMA", v)[..n].iter().map(|x| *x as usize).collect();
    let mut u = |k: &str| b.dame(k, v);
    g.brecha = (u("HAY_BRECHA") != 0.0).then_some(u("BRECHA"));
    (g.desde, g.necesidad) = (u("DESDE") as i64, u("NECESIDAD"));
    (g.sondas, g.muestras_sonda, g.alarmas) = (u("V_SONDAS") as u64, u("V_MUESTRAS") as u64, u("V_ALARMAS") as u64);
    (g.habituaciones, g.ausentes_sondeadas) = (u("V_HABITUACIONES") as u64, u("V_AUSENTES") as u64);
}

// ---------------------------------------------------------------------------------------- correr
/// Pasos por llamada: con el diario de 256 líneas por vida sobra en todos los mundos.
const TRAMO: u64 = 1000;

fn vivir<M: EnLote>(motor: Motor, c: &[ConfVida], hilos: usize, solo_bytes: bool, nace: impl Fn(&ConfVida) -> M) -> Result<Vec<Value>, String> {
    let fx = Funciones::propias();
    let mut vidas: Vec<(M, Agente)> = Vec::with_capacity(c.len());
    let mut conf: Option<Conf> = None;
    for k in c {
        let m = nace(k);
        let q = configurar(&m, k, M::CUAL)?;
        if conf.is_some_and(|x| x != q) || k.pasos != c[0].pasos || k.serie != c[0].serie {
            return Err("en un lote las vidas solo difieren en la semilla".into());
        }
        conf = Some(q);
        let ag = Agente::nuevo(&m, k.semilla, k.genes.clone(), k.cerebro.clone(), k.tendencia, fx)?;
        vidas.push((m, ag));
    }
    let conf = conf.ok_or("un lote sin vidas")?;
    let mut b = Bloques::nuevos(motor, &conf, vidas.len());
    if solo_bytes {
        return Ok(vec![json!(b.por_vida)]);
    }
    // los carriles que sobran repiten la primera vida
    for v in 0..b.ancho * b.grupos {
        let i = if v < vidas.len() { v } else { 0 };
        let (m, ag) = &mut vidas[i];
        meter(&mut b, v, m, ag);
    }
    let (pasos, serie) = (c[0].pasos, c[0].serie);
    let (nd, ld) = (b.lugar("N_DIARIO"), b.lugar("L_DIARIO"));
    let mut series: Vec<Vec<Value>> = vec![Vec::new(); vidas.len()];
    let mut antes = vec![0.0; vidas.len()];
    let mut t = 0;
    while t < pasos {
        let mut k = TRAMO.min(pasos - t);
        if serie > 0 {
            k = k.min(serie - t % serie);
        }
        // SEGURIDAD: los bloques tienen el tamaño del plano y nadie más los usa durante la llamada.
        let e = unsafe { (b.motor.avanzar)(b.plano.as_ptr(), b.datos.as_mut_ptr() as *mut u8, b.grupos as i64, k as i64, hilos as c_int) };
        if e != 0 {
            return Err(format!("el motor del lote dio el error {e}"));
        }
        t += k;
        for (v, (m, _)) in vidas.iter_mut().enumerate() {
            let n = b.sacar_n(nd, v, 1)[0] as usize;
            for l in b.sacar_n(ld, v, 5 * n).chunks_exact(5) {
                m.linea(l);
            }
            b.uno("N_DIARIO", v, 0.0);
            if serie > 0 && t % serie == 0 {
                let s = b.dame("SPK_T", v);
                m.al_dia(b.dame("ENERGIA", v), b.sacar("M_I", v)[7] as i64);
                series[v].push(m.fila(t, (s - antes[v]) / serie as f64));
                antes[v] = s;
            }
        }
    }
    // SEGURIDAD: los mismos bloques que recibió `avanzar`.
    let e = unsafe { (b.motor.bajar)(b.plano.as_ptr(), b.datos.as_mut_ptr() as *mut u8, b.grupos as i64) };
    if e != 0 {
        return Err(format!("el motor del lote dio el error {e} al bajar"));
    }
    let mut r = Vec::with_capacity(c.len());
    for ((v, (mut m, mut ag)), serie) in vidas.into_iter().enumerate().zip(series) {
        if b.dame("ROTA", v) != 0.0 {
            // abrió más asambleas de las que entran: se corre suelta
            r.push(correr(c[v].clone(), fx)?);
            continue;
        }
        sacar(&mut b, v, &mut m, &mut ag);
        let sin = b.dame("T_SIN", v);
        r.push(resumir(&m, &ag, b.dame("SPK_T", v), b.dame("SYN_T", v), serie, (sin > 0.0).then_some(sin as u64), c[v].estado));
    }
    Ok(r)
}

/// Un lote de vidas de un juego. Con `solo_bytes` no corre: devuelve cuánta memoria ocupa cada vida en el motor.
pub fn correr_lote(motor: Motor, c: Vec<ConfVida>, hilos: usize, solo_bytes: bool) -> Result<Value, String> {
    let fx = Funciones::propias();
    macro_rules! con {
        ($t:ident, $nace:expr) => {
            vivir(motor, &c, hilos, solo_bytes, |k| {
                let ConfMundo::$t(q) = k.mundo.clone() else { unreachable!() };
                $nace(q, k.semilla)
            })
        };
    }
    let primero = c.first().ok_or("un lote sin vidas")?.mundo.clone();
    if c.iter().any(|k| std::mem::discriminant(&k.mundo) != std::mem::discriminant(&primero)) {
        return Err("en un lote todas las vidas son del mismo mundo".into());
    }
    let r = match primero {
        ConfMundo::Breakout(_) | ConfMundo::Buscar(_) => Err("Breakout y buscar no están en el lote".into()),
        ConfMundo::Carro(_) => con!(Carro, |q, s| carro::Carro::nuevo(q, s, fx)),
        ConfMundo::Montana(q) if q.lentitud != 1 => Err("MountainCar lento no está en el lote".into()),
        ConfMundo::Montana(_) => con!(Montana, |q, s| montana::Montana::nueva(q, s, fx)),
        ConfMundo::Acrobot(_) => con!(Acrobot, |q, s| acrobot::Acrobot::nuevo(q, s, fx)),
        ConfMundo::Atrapar(_) => con!(Atrapar, |q, s| atrapar::Atrapar::nuevo(q, s)),
        ConfMundo::Pong(_) => con!(Pong, |q, s| PongAnotado { m: pong::Pong::nuevo(q, s, fx), golpes: 0, errores: 0 }),
    }?;
    Ok(json!(r))
}
