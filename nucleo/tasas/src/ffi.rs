//! La frontera con Python (`bioelastic/mundo/nucleo.py`). Lo inseguro está acá y en `mate.rs`: convertir punteros en datos de Rust.

use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::{json, Value};

use crate::desafios::{correr_cadena, correr_desafios, ConfCadena, ConfVidaDesafios};
use crate::mate::{Desempate, Funciones, Lazo};
use crate::vida::{correr, correr_w4, ConfVida, ConfVidaW4};

/// El asignador del sistema, que además cuenta: una vida no reserva memoria por paso, y un test lo mide.
struct Contador;
static RESERVAS: AtomicUsize = AtomicUsize::new(0);

// SEGURIDAD: todo lo hace el asignador del sistema con los mismos argumentos.
unsafe impl std::alloc::GlobalAlloc for Contador {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        RESERVAS.fetch_add(1, Ordering::Relaxed);
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        RESERVAS.fetch_add(1, Ordering::Relaxed);
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}

#[global_allocator]
static ASIGNADOR: Contador = Contador;

/// Reservas de memoria hechas por el núcleo desde que se cargó.
#[no_mangle]
pub extern "C" fn tasas_reservas() -> usize {
    RESERVAS.load(Ordering::Relaxed)
}

/// Los lazos de NumPy, o todos nulos para usar las funciones propias.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lazos {
    pub exp32: Option<Lazo>,
    pub exp64: Option<Lazo>,
    pub tanh64: Option<Lazo>,
    pub atan2: Option<Lazo>,
    pub desempate: Option<Desempate>,
}

impl Lazos {
    /// # Safety
    /// La de `Funciones::de_numpy`.
    pub(crate) unsafe fn funciones(self) -> Funciones {
        // SEGURIDAD: lo garantiza quien llama.
        unsafe { Funciones::de_numpy(self.exp32, self.exp64, self.tanh64, self.atan2, self.desempate) }
    }
}

pub(crate) fn protegida(f: impl FnOnce() -> Result<Value, String>) -> Value {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => json!({ "error": e }),
        Err(p) => {
            let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            json!({ "error": m.unwrap_or_else(|| "pánico en el núcleo".into()) })
        }
    }
}

pub(crate) fn a_c(v: Value) -> *mut c_char {
    CString::new(v.to_string()).unwrap_or_default().into_raw()
}

/// Corre una lista de vidas independientes, a lo sumo `hilos` a la vez: de un juego (tipo 0), de desafíos (1), de W4 (2) o
/// cadenas de llegadas (3), o de una red externa (4). Devuelve la lista
/// de resultados, en JSON; se libera con `tasas_liberar`.
///
/// # Safety
/// `json` son `n` bytes de UTF-8 válidos durante la llamada, y cada lazo no nulo es el de NumPy de esa función.
#[no_mangle]
pub unsafe extern "C" fn tasas_vidas(tipo: i32, json: *const u8, n: usize, hilos: usize, lazos: Lazos) -> *mut c_char {
    // SEGURIDAD: lo garantiza quien llama.
    let (datos, fx) = unsafe { (std::slice::from_raw_parts(json, n), lazos.funciones()) };
    a_c(protegida(|| match tipo {
        0 => varias(datos, hilos, |c: ConfVida| correr(c, fx)),
        1 => varias(datos, hilos, |c: ConfVidaDesafios| correr_desafios(c, fx)),
        2 => varias(datos, hilos, |c: ConfVidaW4| correr_w4(c, fx)),
        3 => varias(datos, hilos, |c: ConfCadena| correr_cadena(c, fx)),
        4 => varias(datos, hilos, |c: crate::rivales::ConfRival| crate::rivales::correr_rival(c, fx)),
        _ => Err(format!("tipo de vida {tipo} desconocido")),
    }))
}

/// Un lote de vidas de un juego, que solo difieren en la semilla. Devuelve lo mismo que `tasas_vidas` con las funciones propias.
///
/// # Safety
/// `json` son `n` bytes de UTF-8 válidos durante la llamada, y `motor`, las entradas de una biblioteca de nucleo/lote.
#[no_mangle]
pub unsafe extern "C" fn tasas_lote(json: *const u8, n: usize, hilos: usize, motor: *const crate::lote::Motor, solo_bytes: std::os::raw::c_int) -> *mut c_char {
    // SEGURIDAD: lo garantiza quien llama.
    let (datos, motor) = unsafe { (std::slice::from_raw_parts(json, n), *motor) };
    a_c(protegida(|| {
        let vidas: Vec<ConfVida> = serde_json::from_slice(datos).map_err(|e| e.to_string())?;
        crate::lote::correr_lote(motor, vidas, hilos, solo_bytes != 0)
    }))
}

fn varias<C: serde::de::DeserializeOwned + Send>(datos: &[u8], hilos: usize, f: impl Fn(C) -> Result<Value, String> + Sync) -> Result<Value, String> {
    let vidas: Vec<C> = serde_json::from_slice(datos).map_err(|e| e.to_string())?;
    Ok(Value::Array(en_paralelo(vidas, hilos, |c| protegida(|| f(c)))))
}

/// Cada hilo toma la siguiente tarea que falta; los resultados salen en el orden de entrada.
pub fn en_paralelo<T: Send, R: Send>(tareas: Vec<T>, hilos: usize, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let n = tareas.len();
    if hilos <= 1 || n <= 1 {
        return tareas.into_iter().map(f).collect();
    }
    let cola: Vec<Mutex<Option<T>>> = tareas.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let salida: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let sigue = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..hilos.min(n) {
            s.spawn(|| loop {
                let i = sigue.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let t = cola[i].lock().unwrap().take().unwrap();
                *salida[i].lock().unwrap() = Some(f(t));
            });
        }
    });
    salida.into_iter().map(|r| r.into_inner().unwrap().unwrap()).collect()
}

/// # Safety
/// `p` es lo que devolvió una función de este módulo, y se libera una sola vez.
#[no_mangle]
pub unsafe extern "C" fn tasas_liberar(p: *mut c_char) {
    if !p.is_null() {
        // SEGURIDAD: viene de `CString::into_raw`.
        drop(unsafe { CString::from_raw(p) });
    }
}
