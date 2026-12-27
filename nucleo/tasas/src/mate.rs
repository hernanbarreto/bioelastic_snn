//! exp, tanh y arcotangente. Con `Funciones::propias` son las de este archivo y las de la biblioteca matemática del sistema. Con
//! `Funciones::de_numpy` son los lazos compilados que NumPy usa en esta máquina, que se le pasan por puntero: sus últimos bits dependen
//! del procesador (AVX-512 o no) y no se pueden escribir una sola vez; así la vida es la de la referencia en cualquier máquina.

use std::os::raw::{c_char, c_void};

/// Un lazo de ufunc de NumPy: (args, dimensions, steps, data).
pub type Lazo = unsafe extern "C" fn(*const *mut c_char, *const isize, *const isize, *mut c_void);

/// Las k mayores de n valores cuando hay un empate en el borde: escribe sus índices. Es `argpartition` de NumPy, cuyo desempate depende de
/// su algoritmo de selección.
pub type Desempate = unsafe extern "C" fn(*const f32, usize, usize, *mut i64);

#[derive(Clone, Copy)]
pub struct Funciones {
    exp32: Option<Lazo>,
    exp64: Option<Lazo>,
    tanh64: Option<Lazo>,
    atan2: Option<Lazo>,
    desempate: Option<Desempate>,
}

fn unario<T>(f: Lazo, x: &mut [T]) {
    let paso = std::mem::size_of::<T>() as isize;
    let p = x.as_mut_ptr() as *mut c_char;
    let (args, n, pasos) = ([p, p], [x.len() as isize], [paso, paso]);
    // SEGURIDAD: `f` es un lazo unario de NumPy del tipo T (lo garantiza quien construye `Funciones`), que admite entrada y salida en el
    // mismo lugar; lee y escribe solo los x.len() elementos de x.
    unsafe { f(args.as_ptr(), n.as_ptr(), pasos.as_ptr(), std::ptr::null_mut()) }
}

impl Funciones {
    pub const fn propias() -> Self {
        Self { exp32: None, exp64: None, tanh64: None, atan2: None, desempate: None }
    }

    /// # Safety
    /// Cada puntero no nulo tiene que ser el lazo de NumPy de esa función: exp f->f, exp d->d, tanh d->d, arctan2 dd->d; y `desempate` tiene
    /// que escribir k índices menores que n.
    pub const unsafe fn de_numpy(
        exp32: Option<Lazo>,
        exp64: Option<Lazo>,
        tanh64: Option<Lazo>,
        atan2: Option<Lazo>,
        desempate: Option<Desempate>,
    ) -> Self {
        Self { exp32, exp64, tanh64, atan2, desempate }
    }

    /// Los índices de los k mayores de `a` cuando el k-ésimo empata con el siguiente. Falso si no hay a quién preguntar: vale el orden propio.
    pub fn desempatar(&self, a: &[f32], idx: &mut [i64]) -> bool {
        let Some(f) = self.desempate else { return false };
        // SEGURIDAD: lee a.len() valores y escribe idx.len() índices.
        unsafe { f(a.as_ptr(), a.len(), idx.len(), idx.as_mut_ptr()) }
        true
    }

    /// x <- exp(x).
    #[inline]
    pub fn exp_f(&self, x: &mut [f32]) {
        match self.exp32 {
            Some(f) => unario(f, x),
            None => x.iter_mut().for_each(|v| *v = exp32(*v)),
        }
    }

    /// x <- exp(x).
    #[inline]
    pub fn exp(&self, x: &mut [f64]) {
        match self.exp64 {
            Some(f) => unario(f, x),
            None => x.iter_mut().for_each(|v| *v = v.exp()),
        }
    }

    #[inline]
    pub fn exp1(&self, x: f64) -> f64 {
        let mut v = [x];
        self.exp(&mut v);
        v[0]
    }

    #[inline]
    pub fn tanh1(&self, x: f64) -> f64 {
        let mut v = [x];
        match self.tanh64 {
            Some(f) => unario(f, &mut v),
            None => v[0] = x.tanh(),
        }
        v[0]
    }

    pub fn atan2(&self, y: f64, x: f64) -> f64 {
        let Some(f) = self.atan2 else { return y.atan2(x) };
        let (mut a, mut b, mut r) = ([y], [x], [0.0f64]);
        let args = [a.as_mut_ptr() as *mut c_char, b.as_mut_ptr() as *mut c_char, r.as_mut_ptr() as *mut c_char];
        let (n, pasos) = ([1isize], [8isize; 3]);
        // SEGURIDAD: `f` es el lazo dd->d de arctan2; un elemento por arreglo.
        unsafe { f(args.as_ptr(), n.as_ptr(), pasos.as_ptr(), std::ptr::null_mut()) }
        r[0]
    }
}

/// `x ** y` de Python y de los escalares de NumPy: el `pow` de la biblioteca del sistema. El exponente va oculto para que el compilador no
/// lo cambie por un producto, que puede redondear distinto.
#[inline]
pub fn potencia(x: f64, y: f64) -> f64 {
    x.powf(std::hint::black_box(y))
}

#[inline]
pub fn cuadrado(x: f64) -> f64 {
    potencia(x, 2.0)
}

/// exp en f32: el algoritmo de NumPy (reducción de Cody y Waite y cociente de polinomios; loops_exponent_log, BSD de 3 cláusulas).
#[inline(always)]
pub fn exp32(x: f32) -> f32 {
    if x >= 88.722_839_355_468_75 {
        return f32::INFINITY;
    }
    if x <= -103.972_084_045_410_156_25 {
        return 0.0;
    }
    const MAGIA: f32 = 12_582_912.0;
    let q = (x * std::f32::consts::LOG2_E + MAGIA) - MAGIA;
    let r = q.mul_add(-6.931_457_52e-1, x);
    let r = q.mul_add(-1.428_606_77e-6, r);
    let num = P[5].mul_add(r, P[4]).mul_add(r, P[3]).mul_add(r, P[2]).mul_add(r, P[1]).mul_add(r, P[0]);
    let den = Q[2].mul_add(r, Q[1]).mul_add(r, Q[0]);
    escalar(num / den, q as i32)
}

/// p 2^q, con los subnormales redondeados una sola vez.
#[inline(always)]
fn escalar(p: f32, q: i32) -> f32 {
    if q > -126 && q < 128 {
        p * f32::from_bits(((q + 127) as u32) << 23)
    } else {
        ((p as f64) * f64::from_bits(((q + 1023) as u64) << 52)) as f32
    }
}

const P: [f32; 6] =
    [9.999999999980870924916e-01, 7.257664613233124478488e-01, 2.473615434895520810817e-01, 5.114512081637298353406e-02,
     6.757896990527504603057e-03, 5.082762527590693718096e-04];
const Q: [f32; 3] = [1.0, -2.742335390411667452936e-01, 2.159509375685829852307e-02];
