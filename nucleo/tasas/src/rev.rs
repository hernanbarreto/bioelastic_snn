//! Revisión: cuentas y llaves de diagnóstico, solo en esta rama. REV: llaves separadas por comas. REV_SAL: archivo donde anotar.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::OnceLock;
thread_local!(static C: RefCell<(BTreeMap<String, f64>, Vec<String>)> = const { RefCell::new((BTreeMap::new(), Vec::new())) });
thread_local!(pub static NACIO: RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) });
thread_local!(pub static EJES: RefCell<Option<crate::marco::Ejes>> = const { RefCell::new(None) });
pub fn llave(k: &str) -> bool {
    static L: OnceLock<Vec<String>> = OnceLock::new();
    L.get_or_init(|| std::env::var("REV").unwrap_or_default().split(',').map(String::from).collect()).iter().any(|x| x == k)
}
thread_local!(static P: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
pub fn pausa(p: bool) { P.with(|c| c.set(p)) }
pub fn mas(k: &str, x: f64) { if P.with(|c| c.get()) { return } C.with(|c| *c.borrow_mut().0.entry(k.into()).or_insert(0.0) += x) }
pub fn mayor(k: &str, x: f64) { if P.with(|c| c.get()) { return } C.with(|c| { let mut c = c.borrow_mut(); let y = c.0.entry(k.into()).or_insert(0.0); *y = y.max(x) }) }
pub fn nota(s: String) { if P.with(|c| c.get()) { return } C.with(|c| c.borrow_mut().1.push(s)) }
pub fn empieza() { C.with(|c| *c.borrow_mut() = Default::default()) }
pub fn cierra(semilla: u64) {
    if let Ok(f) = std::env::var("REV_SAL") {
        use std::io::Write;
        let s = C.with(|c| { let c = c.borrow(); serde_json::json!({"s": semilla, "N": c.0, "L": c.1}).to_string() });
        writeln!(std::fs::OpenOptions::new().create(true).append(true).open(f).unwrap(), "{s}").unwrap();
    }
}
