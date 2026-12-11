//! Banco: mismo protocolo y misma salida JSON que c/harness.c. getrusage por FFI (sin crates).
use crate::common::{Checksum, Kernel};
use std::time::Instant;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Timeval {
    sec: i64,
    usec: i64,
}
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    maxrss: i64,
    rest: [i64; 13],
}
extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}
fn rus() -> Rusage {
    let mut r = Rusage::default();
    // SAFETY: getrusage escribe un struct rusage de Linux x86-64 (144 bytes) en memoria propia.
    unsafe { getrusage(0, &mut r) };
    r
}
fn tv(t: Timeval) -> f64 {
    t.sec as f64 + t.usec as f64 * 1e-6
}

/// Función medida: callgrind cuenta instrucciones sólo dentro de ella (--toggle-collect).
#[no_mangle]
#[inline(never)]
pub fn lenguaje_timed(k: &mut dyn Kernel, steps: usize) {
    k.run(steps)
}

pub type Make = fn(char, usize, usize, u64, usize) -> Box<dyn Kernel>;

pub fn main_with(lang: &str, variant: &str, make: Make) {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("uso: {} <a|b|c> N K pasos reps hilos semilla [calent]", a[0]);
        std::process::exit(2);
    }
    let kern = a[1].chars().next().unwrap();
    let p = |i: usize| a[i].parse::<usize>().unwrap();
    let (n, k, steps, reps, th) = (p(2), p(3), p(4), p(5), p(6));
    let seed: u64 = a[7].parse().unwrap();
    let warm = if a.len() > 8 { p(8) } else { 1 };
    let r0 = rus();
    let w0 = Instant::now();
    let mut kk = make(kern, n, k, seed, th);
    let r1 = rus();
    let setup_wall = w0.elapsed().as_secs_f64();
    if warm > 0 {
        kk.run(warm);
    }
    let syn0 = kk.syn();
    let mut s = format!(
        "{{\"lang\": \"{lang}\", \"variant\": \"{variant}\", \"kernel\": \"{kern}\", \"N\": {n}, \"K\": {k}, \"steps\": {steps}, \"threads\": {th}, \"seed\": {seed}, \"warmup\": {warm}, \"setup_user\": {:.6}, \"setup_wall\": {:.6}, \"reps\": [",
        tv(r1.utime) - tv(r0.utime),
        setup_wall
    );
    for i in 0..reps {
        let sy = kk.syn();
        let ra = rus();
        let w = Instant::now();
        lenguaje_timed(kk.as_mut(), steps);
        let we = w.elapsed().as_secs_f64();
        let rb = rus();
        s += &format!(
            "{}{{\"user\": {:.6}, \"sys\": {:.6}, \"wall\": {:.6}, \"syn\": {}}}",
            if i > 0 { ", " } else { "" },
            tv(rb.utime) - tv(ra.utime),
            tv(rb.stime) - tv(ra.stime),
            we,
            kk.syn() - sy
        );
    }
    let mut c = Checksum::default();
    kk.state(&mut c);
    let rf = rus();
    let parts: Vec<String> = c.parts.iter().map(|p| format!("\"{p:016x}\"")).collect();
    s += &format!(
        "], \"checksum\": \"{:016x}\", \"parts\": [{}], \"syn_total\": {}, \"maxrss_kb\": {}}}",
        c.total,
        parts.join(", "),
        kk.syn() - syn0,
        rf.maxrss
    );
    println!("{s}");
}
