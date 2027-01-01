//! La corteza de una red grande, afuera (nucleo/grande): una biblioteca con las mismas entradas en CPU y en la placa. El cerebro decide acá y le pide
//! cuatro cosas: propagar, aprender, copiar la red a un lugar y traer los pesos.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Weak};

use crate::modos::Circuito;
use crate::red::{Forma, Red};

const CAPAS: usize = 8;

#[repr(C)]
struct Conf {
    capas: i64,
    tam: [i64; CAPAS + 1],
    k: [i64; CAPAS + 1],
    eta: f64,
    amp: f64,
    resolucion: f64,
    eps_modos: f64,
}

extern "C" {
    fn dlopen(nombre: *const c_char, modo: c_int) -> *mut c_void;
    fn dlsym(de: *mut c_void, nombre: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type P = *mut c_void;
#[derive(Clone, Copy)]
struct Entradas {
    nace: unsafe extern "C" fn(*const Conf, *const f32, *const f32, *const f32, *const f32) -> P,
    clona: unsafe extern "C" fn(P) -> P,
    muere: unsafe extern "C" fn(P),
    propaga: unsafe extern "C" fn(P, *mut f32),
    aprende: unsafe extern "C" fn(P, *const f32, c_int, c_int, *mut f64),
    copia: unsafe extern "C" fn(P, i64, i64),
    borra: unsafe extern "C" fn(P, i64),
    trae: unsafe extern "C" fn(P, *mut f32, *mut f32, *mut f32, *mut f32),
}

/// Lo que cambió en un evento.
#[derive(Default)]
pub struct Cambio {
    pub ida: f64,
    pub vuelta: f64,
    pub spk_lateral: f64,
    pub syn_lateral: f64,
}

/// Una red guardada en la biblioteca. El número no se repite nunca, tampoco entre una red y sus copias.
pub struct Lugar(i64);

pub struct Grande {
    f: Entradas,
    p: P,
    n_act: usize,
    largos: [usize; 4],
    siguiente: Arc<AtomicI64>,
    /// Las guardadas: la que ya no tiene nadie se borra al guardar otra.
    puestas: Vec<(i64, Weak<Lugar>)>,
}
// SEGURIDAD: cada red es de una sola vida, y una vida corre en un solo hilo por vez.
unsafe impl Send for Grande {}
unsafe impl Sync for Grande {}

impl Clone for Grande {
    fn clone(&self) -> Self {
        // SEGURIDAD: `p` lo dio `nace` o `clona` y sigue vivo.
        Self { p: unsafe { (self.f.clona)(self.p) }, siguiente: self.siguiente.clone(), puestas: self.puestas.clone(), ..*self }
    }
}
impl Drop for Grande {
    fn drop(&mut self) {
        // SEGURIDAD: nadie más lo tiene.
        unsafe { (self.f.muere)(self.p) }
    }
}

impl Grande {
    pub fn nueva(ruta: &str, red: &Red, circuitos: &[Option<Circuito>], resolucion: f64, eps_modos: f64) -> Result<Self, String> {
        let forma: &Forma = &red.forma;
        if forma.capas() > CAPAS {
            return Err("el motor grande lleva hasta 7 ocultas".into());
        }
        let f = Entradas::de(ruta)?;
        let mut c = Conf { capas: forma.capas() as i64, tam: [0; CAPAS + 1], k: [0; CAPAS + 1], eta: red.eta as f64, amp: red.amp as f64, resolucion, eps_modos };
        for (a, b) in c.tam.iter_mut().zip(&forma.tam) {
            *a = *b as i64;
        }
        let mut h = Vec::new();
        for (l, q) in circuitos.iter().enumerate() {
            if let Some(q) = q {
                c.k[l] = q.k as i64;
                h.extend_from_slice(&q.h);
            }
        }
        // SEGURIDAD: los cuatro arreglos tienen los largos que dicen `tam` y `k`.
        let p = unsafe { (f.nace)(&c, red.w.as_ptr(), red.b.as_ptr(), red.y.as_ptr(), h.as_ptr()) };
        if p.is_null() {
            return Err("el motor grande no pudo nacer".into());
        }
        Ok(Self { f, p, n_act: forma.n_act(), largos: [red.w.len(), red.b.len(), red.y.len(), h.len()], siguiente: Arc::new(AtomicI64::new(1)), puestas: Vec::new() })
    }
    pub fn propagar(&self, e: &mut [f32]) {
        assert!(e.len() == self.n_act);
        // SEGURIDAD: `e` tiene una actividad por unidad.
        unsafe { (self.f.propaga)(self.p, e.as_mut_ptr()) }
    }
    pub fn aprender(&mut self, e: &[f32], simbolo: usize, observa: bool) -> Cambio {
        assert!(e.len() == self.n_act && simbolo < 4);
        let mut r = [0f64; 4 * (CAPAS + 1)];
        // SEGURIDAD: como en `propagar`; r tiene cuatro lugares por capa.
        unsafe { (self.f.aprende)(self.p, e.as_ptr(), simbolo as c_int, observa as c_int, r.as_mut_ptr()) };
        let mut c = Cambio::default();
        for q in r.chunks_exact(4) {
            c.ida += q[0];
            c.vuelta += q[1];
            c.spk_lateral += (crate::modos::SPK_POR_UNIDAD * q[2]).round_ties_even();
            c.syn_lateral += q[3];
        }
        c
    }
    /// Guarda la red viva en un lugar nuevo.
    pub fn guardar(&mut self) -> Arc<Lugar> {
        let (f, p) = (self.f, self.p);
        self.puestas.retain(|(i, q)| {
            let queda = q.strong_count() > 0;
            if !queda {
                // SEGURIDAD: `p` vive; nadie más nombra ese lugar.
                unsafe { (f.borra)(p, *i) };
            }
            queda
        });
        let i = self.siguiente.fetch_add(1, Ordering::Relaxed);
        // SEGURIDAD: `p` vive; la biblioteca reserva el lugar.
        unsafe { (self.f.copia)(self.p, 0, i) };
        let l = Arc::new(Lugar(i));
        self.puestas.push((i, Arc::downgrade(&l)));
        l
    }
    pub fn abrir(&mut self, l: &Lugar) {
        // SEGURIDAD: el lugar se llenó con `guardar` en esta red o en la que se copió para hacerla.
        unsafe { (self.f.copia)(self.p, l.0, 0) }
    }
    /// w, b, y, h de la red viva.
    pub fn traer(&self) -> [Vec<f32>; 4] {
        let mut v = self.largos.map(|n| vec![0f32; n]);
        let [w, b, y, h] = &mut v;
        // SEGURIDAD: los largos son los del nacimiento.
        unsafe { (self.f.trae)(self.p, w.as_mut_ptr(), b.as_mut_ptr(), y.as_mut_ptr(), h.as_mut_ptr()) };
        v
    }
}

impl Entradas {
    fn de(ruta: &str) -> Result<Self, String> {
        let c = CString::new(ruta).map_err(|e| e.to_string())?;
        // SEGURIDAD: la ruta la arma `nucleo.motor_grande`; los nombres y los tipos son los de nucleo/grande/grande.h.
        unsafe {
            let so = dlopen(c.as_ptr(), 2);
            if so.is_null() {
                return Err(format!("motor grande: {}", CStr::from_ptr(dlerror()).to_string_lossy()));
            }
            let s = |n: &CStr| {
                let p = dlsym(so, n.as_ptr());
                if p.is_null() { Err(format!("motor grande: falta {n:?}")) } else { Ok(p) }
            };
            use std::mem::transmute as t;
            Ok(Self {
                nace: t::<P, unsafe extern "C" fn(*const Conf, *const f32, *const f32, *const f32, *const f32) -> P>(s(c"grande_nace")?),
                clona: t::<P, unsafe extern "C" fn(P) -> P>(s(c"grande_clona")?),
                muere: t::<P, unsafe extern "C" fn(P)>(s(c"grande_muere")?),
                propaga: t::<P, unsafe extern "C" fn(P, *mut f32)>(s(c"grande_propaga")?),
                aprende: t::<P, unsafe extern "C" fn(P, *const f32, c_int, c_int, *mut f64)>(s(c"grande_aprende")?),
                copia: t::<P, unsafe extern "C" fn(P, i64, i64)>(s(c"grande_copia")?),
                borra: t::<P, unsafe extern "C" fn(P, i64)>(s(c"grande_borra")?),
                trae: t::<P, unsafe extern "C" fn(P, *mut f32, *mut f32, *mut f32, *mut f32)>(s(c"grande_trae")?),
            })
        }
    }
}
