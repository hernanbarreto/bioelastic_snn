//! exp, tanh, arcotangente, seno, coseno y potencia. Con `Funciones::propias` son las de este archivo, sin biblioteca matemática. Con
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
            None => x.iter_mut().for_each(|v| *v = propias::exp(*v)),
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
            None => v[0] = propias::tanh(x),
        }
        v[0]
    }

    /// Con los lazos de NumPy, el resto sale de la biblioteca del sistema, como en Python; si no, también es propio.
    #[inline]
    fn del_sistema(&self) -> bool {
        self.exp64.is_some()
    }

    #[inline]
    pub fn sen(&self, x: f64) -> f64 {
        if self.del_sistema() {
            x.sin()
        } else {
            propias::sen_cos(x).0
        }
    }

    #[inline]
    pub fn cos(&self, x: f64) -> f64 {
        if self.del_sistema() {
            x.cos()
        } else {
            propias::sen_cos(x).1
        }
    }

    /// x^y con x >= 0 e y > 0.
    #[inline]
    pub fn elevar(&self, x: f64, y: f64) -> f64 {
        if self.del_sistema() {
            potencia(x, y)
        } else {
            propias::elevar(x, y)
        }
    }

    #[inline]
    pub fn cuadrado(&self, x: f64) -> f64 {
        if self.del_sistema() {
            cuadrado(x)
        } else {
            x * x
        }
    }

    pub fn atan2(&self, y: f64, x: f64) -> f64 {
        let Some(f) = self.atan2 else { return propias::atan2(y, x) };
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

/// Las funciones propias en f64: solo sumas, productos, FMA y bits, así que dan lo mismo en cualquier procesador y en una placa. Son las de
/// `nucleo/lote/mate.h`, línea por línea; un test las compara.
pub mod propias {
    const MAGIA: f64 = 6755399441055744.0;
    const LN2: (f64, f64) = (6.93147180369123816490e-01, 1.90821492927058770002e-10);

    fn serie(z: f64, c: &[f64]) -> f64 {
        c[1..].iter().fold(c[0], |p, c| p.mul_add(z, *c))
    }

    /// x = k ln 2 + r, con |r| <= ln 2 / 2.
    fn reduce(x: f64) -> (i64, f64) {
        let t = x.mul_add(1.4426950408889634074, MAGIA);
        let k = t - MAGIA;
        let r = k.mul_add(-LN2.1, k.mul_add(-LN2.0, x));
        (((t.to_bits() << 12 >> 12) as i64) - 0x8000000000000, r)
    }

    /// (exp(r) - 1 - r) / r^2
    fn cola(r: f64) -> f64 {
        const C: [f64; 12] = [
            1.0 / 6227020800.0,
            1.0 / 479001600.0,
            1.0 / 39916800.0,
            1.0 / 3628800.0,
            1.0 / 362880.0,
            1.0 / 40320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
        ];
        serie(r, &C)
    }

    fn dos_a_la(k: i64) -> f64 {
        f64::from_bits(((k + 1023) as u64) << 52)
    }

    pub fn exp(x: f64) -> f64 {
        let (k, r) = reduce(x.clamp(-1000.0, 1000.0));
        let p = (r * r).mul_add(cola(r), r) + 1.0;
        let h = k >> 1;
        p * dos_a_la(h) * dos_a_la(k - h)
    }

    pub fn tanh(x: f64) -> f64 {
        let (k, r) = reduce(2.0 * x.abs().min(20.0));
        let s = dos_a_la(k);
        let e = s.mul_add((r * r).mul_add(cola(r), r), s - 1.0);
        let y = e / (e + 2.0);
        if x < 0.0 {
            -y
        } else {
            y
        }
    }

    /// Para x normal y positivo.
    pub fn ln(x: f64) -> f64 {
        const C: [f64; 10] =
            [1.0 / 21.0, 1.0 / 19.0, 1.0 / 17.0, 1.0 / 15.0, 1.0 / 13.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0];
        let b = x.to_bits();
        let mut k = ((b >> 52) as i64 - 1023) as f64;
        let mut m = f64::from_bits((b & 0xfffffffffffff) | 1f64.to_bits());
        if m > std::f64::consts::SQRT_2 {
            m *= 0.5;
            k += 1.0;
        }
        let s = (m - 1.0) / (m + 1.0);
        let z = s * s;
        let p = 2.0 * (s * z).mul_add(serie(z, &C), s);
        k.mul_add(LN2.0, k.mul_add(LN2.1, p))
    }

    /// x^y para x >= 0 e y > 0.
    pub fn elevar(x: f64, y: f64) -> f64 {
        if x > 0.0 {
            exp(y * ln(x))
        } else {
            0.0
        }
    }

    pub fn sen_cos(x: f64) -> (f64, f64) {
        const S: [f64; 8] = [
            1.0 / 355687428096000.0,
            -1.0 / 1307674368000.0,
            1.0 / 6227020800.0,
            -1.0 / 39916800.0,
            1.0 / 362880.0,
            -1.0 / 5040.0,
            1.0 / 120.0,
            -1.0 / 6.0,
        ];
        const C: [f64; 8] = [
            1.0 / 20922789888000.0,
            -1.0 / 87178291200.0,
            1.0 / 479001600.0,
            -1.0 / 3628800.0,
            1.0 / 40320.0,
            -1.0 / 720.0,
            1.0 / 24.0,
            -0.5,
        ];
        let t = x.mul_add(0.63661977236758134308, MAGIA);
        let k = t - MAGIA;
        let r = k.mul_add(-1.57079632673412561417e+00, x);
        let r = k.mul_add(-6.07710050630396597660e-11, r);
        let r = k.mul_add(-2.02226624879595063154e-21, r);
        let z = r * r;
        let s = (r * z).mul_add(serie(z, &S), r);
        let c = z.mul_add(serie(z, &C), 1.0);
        let q = t.to_bits();
        let (a, b) = if q & 1 == 1 { (c, s) } else { (s, c) };
        (if q & 2 != 0 { -a } else { a }, if q.wrapping_add(1) & 2 != 0 { -b } else { b })
    }

    pub fn atan2(y: f64, x: f64) -> f64 {
        const C: [f64; 10] =
            [1.0 / 21.0, -1.0 / 19.0, 1.0 / 17.0, -1.0 / 15.0, 1.0 / 13.0, -1.0 / 11.0, 1.0 / 9.0, -1.0 / 7.0, 1.0 / 5.0, -1.0 / 3.0];
        let (a, b) = (y.abs(), x.abs());
        let g = a.max(b);
        let mut t = if g > 0.0 { a.min(b) / g } else { 0.0 };
        // dos veces el ángulo mitad
        t /= 1.0 + (1.0 + t * t).sqrt();
        t /= 1.0 + (1.0 + t * t).sqrt();
        let z = t * t;
        let mut r = 4.0 * (t * z).mul_add(serie(z, &C), t);
        if a > b {
            r = std::f64::consts::FRAC_PI_2 - r;
        }
        if x < 0.0 {
            r = std::f64::consts::PI - r;
        }
        if y < 0.0 {
            -r
        } else {
            r
        }
    }
}
