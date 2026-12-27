//! Entradas C solo para los tests de Python: cada pieza numérica contra NumPy.

use crate::azar::Azar;
use crate::{blas, mate::Funciones, suma};

unsafe fn v<'a, T>(p: *const T, n: usize) -> &'a [T] {
    std::slice::from_raw_parts(p, n)
}
unsafe fn vm<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    std::slice::from_raw_parts_mut(p, n)
}

/// # Safety
/// Punteros válidos con los tamaños de cada operación (los arma el test).
#[no_mangle]
pub unsafe extern "C" fn prueba_f32(op: i32, m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32) {
    match op {
        0 => blas::sgemv(v(a, m * n), v(b, n), vm(c, m)),
        1 => blas::ssyrk_inferior(v(a, m * n), m, vm(c, m * m)),
        2 => blas::sgemm(v(a, m * k), v(b, k * n), k, n, vm(c, m * n)),
        3 => *c = suma::suma_f(v(a, n)),
        4 => {
            vm(c, n).copy_from_slice(v(a, n));
            Funciones::propias().exp_f(vm(c, n))
        }
        6 => blas::sgevm(v(b, m), v(a, m * k), k, vm(c, n)),
        5 => *c = blas::sdot(v(a, n), v(b, n)),
        _ => unreachable!(),
    }
}

/// # Safety
/// Punteros válidos con los tamaños de cada operación (los arma el test).
#[no_mangle]
pub unsafe extern "C" fn prueba_f64(op: i32, m: usize, n: usize, a: *const f64, b: *const f64, c: *mut f64) {
    match op {
        0 => blas::dgemv(v(a, m * n), v(b, n), vm(c, m)),
        1 => blas::dgevm(v(b, m), v(a, m * n), vm(c, n)),
        2 => *c = blas::ddot(v(a, n), v(b, n)),
        3 => {
            vm(c, n).copy_from_slice(v(b, n));
            blas::resolver_unitaria(v(a, n * n), vm(c, n))
        }
        4 => blas::dsyrk_inferior(v(a, m * n), n, vm(c, m * m)),
        5 => *c = suma::suma(v(a, n)),
        _ => unreachable!(),
    }
}

/// Las funciones propias en f64, en el orden de `lote_prueba_funcion`.
///
/// # Safety
/// `x`, `y` y `r` con n elementos.
#[no_mangle]
pub unsafe extern "C" fn prueba_funcion(cual: i32, n: usize, x: *const f64, y: *const f64, r: *mut f64) {
    use crate::mate::{exp32, propias as p};
    for ((r, x), y) in vm(r, n).iter_mut().zip(v(x, n)).zip(v(y, n)) {
        *r = match cual {
            0 => exp32(*x as f32) as f64,
            1 => p::exp(*x),
            2 => p::tanh(*x),
            3 => p::ln(*x),
            4 => p::elevar(*x, *y),
            5 => p::sen_cos(*x).0,
            6 => p::sen_cos(*x).1,
            7 => p::atan2(*x, *y),
            8 => suma::redondear(*x),
            _ => unreachable!(),
        };
    }
}

/// # Safety
/// `ent` con n_ent palabras y `out` con n lugares.
#[no_mangle]
pub unsafe extern "C" fn prueba_azar(op: i32, ent: *const u64, n_ent: usize, tope: usize, n: usize, out: *mut f64) {
    let mut r = Azar::nuevo(v(ent, n_ent));
    let o = vm(out, n);
    let mut idx = Vec::new();
    match op {
        0 => o.iter_mut().for_each(|x| *x = r.uniforme01()),
        1 => o.iter_mut().for_each(|x| *x = r.normal()),
        2 => o.iter_mut().for_each(|x| *x = r.entero(tope) as f64),
        3 => {
            r.elegir_sin_reposicion(tope, n, &mut idx);
            o.iter_mut().zip(&idx).for_each(|(x, i)| *x = *i as f64)
        }
        5 => o.iter_mut().zip(crate::azar::SecuenciaSemilla::nueva(v(ent, n_ent)).estado32(n)).for_each(|(x, i)| *x = i as f64),
        // mezcla de 32 y 64 bits: el medio que queda guardado
        6 => o.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 3 == 0 { r.entero(tope) as f64 } else { r.uniforme(-2.0, 3.0) }),
        _ => unreachable!(),
    }
}
