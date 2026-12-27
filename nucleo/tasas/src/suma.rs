//! Las sumas de NumPy (`add.reduce` por pares, bloques de 8 acumuladores) y las reducciones que se apoyan en ellas.

macro_rules! por_pares {
    ($nombre:ident, $t:ty) => {
        /// `np.add.reduce` de f(0), ..., f(n - 1), con la asociación de NumPy.
        #[inline]
        pub fn $nombre(n: usize, f: &impl Fn(usize) -> $t) -> $t {
            fn tramo(a: usize, n: usize, f: &impl Fn(usize) -> $t) -> $t {
                if n < 8 {
                    let mut r: $t = -0.0;
                    for i in a..a + n {
                        r += f(i);
                    }
                    r
                } else if n <= 128 {
                    let mut r = [0.0 as $t; 8];
                    for (k, x) in r.iter_mut().enumerate() {
                        *x = f(a + k);
                    }
                    let m = n - n % 8;
                    let mut i = 8;
                    while i < m {
                        for (k, x) in r.iter_mut().enumerate() {
                            *x += f(a + i + k);
                        }
                        i += 8;
                    }
                    let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                    while i < n {
                        s += f(a + i);
                        i += 1;
                    }
                    s
                } else {
                    let mut m = n / 2;
                    m -= m % 8;
                    tramo(a, m, f) + tramo(a + m, n - m, f)
                }
            }
            0.0 + tramo(0, n, f)
        }
    };
}
por_pares!(suma64, f64);
por_pares!(suma32, f32);

pub fn suma(x: &[f64]) -> f64 {
    suma64(x.len(), &|i| x[i])
}

pub fn suma_f(x: &[f32]) -> f32 {
    suma32(x.len(), &|i| x[i])
}

/// `(x.astype(float64) ** 2).sum()`.
pub fn suma_cuad_f(x: &[f32]) -> f64 {
    suma64(x.len(), &|i| {
        let v = x[i] as f64;
        v * v
    })
}

/// `round(x)` de Python para un flotante: al par más cercano.
#[inline]
pub fn redondear(x: f64) -> f64 {
    x.round_ties_even()
}
