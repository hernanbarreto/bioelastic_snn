//! Productos con el orden de sumas de OpenBLAS en Haswell, el que NumPy usa en este proyecto (OPENBLAS_CORETYPE=Haswell, un hilo).
//! Cada función reproduce el núcleo del mismo nombre (kernel/x86_64 de OpenBLAS, licencia BSD de 3 cláusulas): qué se acumula en qué
//! carril, dónde hay FMA y cómo se reduce. Lo que da es igual bit a bit con cualquier procesador: el orden está escrito, no lo elige el
//! compilador. Las matrices van por filas (C).
//! Hasta 2 047 columnas en f64, 4 095 en f32 y 319 en el producto de matrices, es lo mismo que da OpenBLAS bit a bit. Más allá OpenBLAS parte la
//! cuenta en bloques: acá sigue de largo, y la diferencia es solo de redondeo.

#[inline(always)]
fn fma32<const N: usize>(acc: &mut [f32; N], a: &[f32], x: &[f32]) {
    let (a, x): (&[f32; N], &[f32; N]) = (a.try_into().unwrap(), x.try_into().unwrap());
    for i in 0..N {
        acc[i] = a[i].mul_add(x[i], acc[i]);
    }
}

#[inline(always)]
fn fma64<const N: usize>(acc: &mut [f64; N], a: &[f64], x: &[f64]) {
    let (a, x): (&[f64; N], &[f64; N]) = (a.try_into().unwrap(), x.try_into().unwrap());
    for i in 0..N {
        acc[i] = a[i].mul_add(x[i], acc[i]);
    }
}

#[inline(always)]
fn ma32<const N: usize>(acc: &mut [f32; N], a: &[f32], x: &[f32]) {
    let (a, x): (&[f32; N], &[f32; N]) = (a.try_into().unwrap(), x.try_into().unwrap());
    for i in 0..N {
        acc[i] += a[i] * x[i];
    }
}

#[inline(always)]
fn ma64<const N: usize>(acc: &mut [f64; N], a: &[f64], x: &[f64]) {
    let (a, x): (&[f64; N], &[f64; N]) = (a.try_into().unwrap(), x.try_into().unwrap());
    for i in 0..N {
        acc[i] += a[i] * x[i];
    }
}

/// Resto de la fila (1 a 3 columnas) en f64, como lo contrae gcc con FMA.
macro_rules! resto {
    ($y:expr, $a:expr, $x:expr) => {
        match $a.len() {
            0 => $y,
            1 => $a[0].mul_add($x[0], $y),
            2 => $y + $a[0].mul_add($x[0], $a[1] * $x[1]),
            _ => $y + $a[2].mul_add($x[2], $a[0].mul_add($x[0], $a[1] * $x[1])),
        }
    };
}

/// Resto de la fila en f32: ese núcleo se compila sin FMA.
#[inline(always)]
fn resto32(y: f32, a: &[f32], x: &[f32]) -> f32 {
    match a.len() {
        0 => y,
        1 => y + a[0] * x[0],
        2 => y + (a[0] * x[0] + a[1] * x[1]),
        _ => y + ((a[0] * x[0] + a[1] * x[1]) + a[2] * x[2]),
    }
}

/// Las filas de a 4 de `sgemv_t`, con las mismas sumas que el camino portable de abajo: 8 acumuladores por fila, reducidos de a pares.
/// Devuelve cuántas filas hizo.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
fn de_a_cuatro(a: &[f32], x: &[f32], y: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let n = x.len();
    let nb = n & !3;
    let filas = y.len() & !3;
    for (f, y) in a.chunks_exact(4 * n).zip(y.chunks_exact_mut(4)) {
        let mut t = [0f32; 4];
        // SEGURIDAD: f tiene 4 filas de n y cada lectura termina en i + 8 <= nb <= n; el procesador tiene AVX2 y FMA (cfg).
        unsafe {
            let p = [f.as_ptr(), f.as_ptr().add(n), f.as_ptr().add(2 * n), f.as_ptr().add(3 * n)];
            let px = x.as_ptr();
            let mut c = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            if nb & 4 != 0 {
                let v = _mm_loadu_ps(px);
                for (c, p) in c.iter_mut().zip(p) {
                    *c = _mm256_zextps128_ps256(_mm_fmadd_ps(_mm_loadu_ps(p), v, _mm_setzero_ps()));
                }
                i = 4;
            }
            while i < nb {
                let v = _mm256_loadu_ps(px.add(i));
                c[0] = _mm256_fmadd_ps(_mm256_loadu_ps(p[0].add(i)), v, c[0]);
                c[1] = _mm256_fmadd_ps(_mm256_loadu_ps(p[1].add(i)), v, c[1]);
                c[2] = _mm256_fmadd_ps(_mm256_loadu_ps(p[2].add(i)), v, c[2]);
                c[3] = _mm256_fmadd_ps(_mm256_loadu_ps(p[3].add(i)), v, c[3]);
                i += 8;
            }
            let s = c.map(|c| _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps::<1>(c)));
            _mm_storeu_ps(t.as_mut_ptr(), _mm_hadd_ps(_mm_hadd_ps(s[0], s[1]), _mm_hadd_ps(s[2], s[3])));
        }
        for ((y, t), f) in y.iter_mut().zip(t).zip(f.chunks_exact(n)) {
            *y = resto32(t, &f[nb..], &x[nb..]);
        }
    }
    filas
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
fn de_a_cuatro(_: &[f32], _: &[f32], _: &mut [f32]) -> usize {
    0
}

/// `y = A @ x` con A (m x n) en f32: `sgemv_t`.
pub fn sgemv(a: &[f32], x: &[f32], y: &mut [f32]) {
    let (m, n) = (y.len(), x.len());
    assert!(a.len() == m * n);
    if n == 0 {
        y.fill(0.0);
        return;
    }
    let hechas = if n >= 4 { de_a_cuatro(a, x, y) } else { 0 };
    let nb = n & !3;
    let (xb, xr) = x.split_at(nb);
    let de_a_4 = m & !3;
    for (j, (fila, yj)) in a.chunks_exact(n).zip(y.iter_mut()).enumerate().skip(hechas) {
        let (f, r) = fila.split_at(nb);
        let t = if nb == 0 {
            0.0
        } else if j < de_a_4 {
            let mut c = [0f32; 8];
            let mut i = 0;
            if nb & 4 != 0 {
                let mut c4 = [0f32; 4];
                fma32::<4>(&mut c4, &f[..4], &xb[..4]);
                c[..4].copy_from_slice(&c4);
                i = 4;
            }
            for (p, q) in f[i..].chunks_exact(8).zip(xb[i..].chunks_exact(8)) {
                fma32::<8>(&mut c, p, q);
            }
            let s = [c[0] + c[4], c[1] + c[5], c[2] + c[6], c[3] + c[7]];
            (s[0] + s[1]) + (s[2] + s[3])
        } else if m & 2 != 0 && j < de_a_4 + 2 {
            let mut c = [0f32; 4];
            for (p, q) in f.chunks_exact(4).zip(xb.chunks_exact(4)) {
                ma32::<4>(&mut c, p, q);
            }
            (c[0] + c[1]) + (c[2] + c[3])
        } else {
            let (mut c, mut d) = ([0f32; 4], [0f32; 4]);
            let mut i = 0;
            if nb & 4 != 0 {
                ma32::<4>(&mut c, &f[..4], &xb[..4]);
                i = 4;
            }
            for (p, q) in f[i..].chunks_exact(8).zip(xb[i..].chunks_exact(8)) {
                ma32::<4>(&mut c, &p[..4], &q[..4]);
                ma32::<4>(&mut d, &p[4..], &q[4..]);
            }
            for k in 0..4 {
                c[k] += d[k];
            }
            (c[0] + c[1]) + (c[2] + c[3])
        };
        *yj = resto32(t, r, xr);
    }
}

/// `y += alfa A @ x` con A (m x n) en f64: `dgemv_t`. Con alfa 1 e y en 0, `y = A @ x`.
fn dgemv_t(alfa: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let (m, n) = (y.len(), x.len());
    assert!(n > 0 && a.len() >= (m.max(1) - 1) * lda + n);
    let nb = n & !3;
    let (xb, xr) = x.split_at(nb);
    let xr = [xr.first().map_or(0.0, |v| v * alfa), xr.get(1).map_or(0.0, |v| v * alfa), xr.get(2).map_or(0.0, |v| v * alfa)];
    let de_a_4 = m & !3;
    for (j, yj) in y.iter_mut().enumerate() {
        let (f, r) = a[j * lda..j * lda + n].split_at(nb);
        if nb > 0 {
            let t = if j < de_a_4 {
                let mut c = [0f64; 4];
                for (p, q) in f.chunks_exact(4).zip(xb.chunks_exact(4)) {
                    fma64::<4>(&mut c, p, q);
                }
                (c[0] + c[2]) + (c[1] + c[3])
            } else if m & 2 != 0 && j < de_a_4 + 2 {
                let mut c = [0f64; 2];
                for (p, q) in f.chunks_exact(2).zip(xb.chunks_exact(2)) {
                    ma64::<2>(&mut c, p, q);
                }
                c[0] + c[1]
            } else {
                let mut c = [0f64; 4];
                for (p, q) in f.chunks_exact(4).zip(xb.chunks_exact(4)) {
                    ma64::<4>(&mut c, p, q);
                }
                (c[0] + c[2]) + (c[1] + c[3])
            };
            *yj += t * alfa;
        }
        *yj = resto!(*yj, r, xr);
    }
}

/// `y = A @ x` con A (m x n) en f64.
pub fn dgemv(a: &[f64], x: &[f64], y: &mut [f64]) {
    y.fill(0.0);
    dgemv_t(1.0, a, x.len(), x, y);
}

/// `y = x @ A` con A (k x n) en f64: `dgemv_n`. Con n < 4 OpenBLAS tiene otro camino, que acá no hace falta.
pub fn dgevm(x: &[f64], a: &[f64], y: &mut [f64]) {
    let (k, n) = (x.len(), y.len());
    assert!(a.len() == k * n && n >= 4);
    y.fill(0.0);
    let nb = n & !3;
    let (yb, yr) = y.split_at_mut(nb);
    let mut i = 0;
    while i + 4 <= k {
        let f = |j: usize| &a[(i + j) * n..(i + j) * n + nb];
        let (f0, f1, f2, f3) = (f(0), f(1), f(2), f(3));
        for (c, v) in yb.iter_mut().enumerate() {
            let s = f2[c].mul_add(x[i + 2], f0[c] * x[i]);
            let t = f3[c].mul_add(x[i + 3], f1[c] * x[i + 1]);
            *v += s + t;
        }
        i += 4;
    }
    if k & 2 != 0 {
        let (f0, f1) = (&a[i * n..i * n + nb], &a[(i + 1) * n..(i + 1) * n + nb]);
        for (c, v) in yb.iter_mut().enumerate() {
            *v += f0[c] * x[i] + f1[c] * x[i + 1];
        }
        i += 2;
    }
    if k & 1 != 0 {
        let f0 = &a[i * n..i * n + nb];
        for (c, v) in yb.iter_mut().enumerate() {
            *v += f0[c] * x[i];
        }
    }
    for (c, v) in yr.iter_mut().enumerate() {
        let mut t = 0.0;
        for (i, xi) in x.iter().enumerate() {
            t += a[i * n + nb + c] * *xi;
        }
        *v += t;
    }
}

/// `y = x @ A` con A de k filas de n, separadas `lda`, en f32: `sgemv_n`. Las filas de y van de a 4, 8 y 16; las dos primeras llevan dos
/// cadenas (las columnas pares y las impares) y las de 16 una sola.
pub fn sgevm(x: &[f32], a: &[f32], lda: usize, y: &mut [f32]) {
    let (k, n) = (x.len(), y.len());
    assert!(k > 0 && n > 0 && a.len() >= (k - 1) * lda + n);
    y.fill(0.0);
    let nb = n & !3;
    let (yb, yr) = y.split_at_mut(nb);
    let mut i = 0;
    while i + 8 <= k {
        nucleo_n::<8>(&x[i..], &a[i * lda..], lda, yb);
        i += 8;
    }
    if k & 4 != 0 {
        nucleo_n::<4>(&x[i..], &a[i * lda..], lda, yb);
        i += 4;
    }
    for i in i..k {
        for (v, p) in yb.iter_mut().zip(&a[i * lda..]) {
            *v += p * x[i];
        }
    }
    for (c, v) in yr.iter_mut().enumerate() {
        let mut t = 0f32;
        for (i, xi) in x.iter().enumerate() {
            t += a[i * lda + nb + c] * xi;
        }
        *v += t;
    }
}

#[inline(always)]
fn nucleo_n<const K: usize>(x: &[f32], a: &[f32], lda: usize, y: &mut [f32]) {
    let f: [&[f32]; K] = std::array::from_fn(|t| &a[t * lda..t * lda + y.len()]);
    let mut j = 0;
    if y.len() & 4 != 0 {
        doble::<K, 4>(x, &f, j, y);
        j += 4;
    }
    if y.len() & 8 != 0 {
        doble::<K, 8>(x, &f, j, y);
        j += 8;
    }
    while j < y.len() {
        let mut c = [0f32; 16];
        for t in 0..K {
            let g: &[f32; 16] = f[t][j..j + 16].try_into().unwrap();
            for q in 0..16 {
                c[q] = g[q].mul_add(x[t], c[q]);
            }
        }
        for (v, c) in y[j..j + 16].iter_mut().zip(&c) {
            *v += c;
        }
        j += 16;
    }
}

#[inline(always)]
fn doble<const K: usize, const N: usize>(x: &[f32], f: &[&[f32]; K], j: usize, y: &mut [f32]) {
    let (mut p, mut i) = ([0f32; N], [0f32; N]);
    for t in 0..K {
        let g: &[f32; N] = f[t][j..j + N].try_into().unwrap();
        let c = if t % 2 == 0 { &mut p } else { &mut i };
        for q in 0..N {
            c[q] = g[q].mul_add(x[t], c[q]);
        }
    }
    for q in 0..N {
        y[j + q] += p[q] + i[q];
    }
}

/// `x @ y` en f64: `ddot`.
pub fn ddot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    assert!(y.len() == n);
    let nb = n & !15;
    let mut s = 0.0;
    if nb > 0 {
        let mut c = [0f64; 16];
        for (p, q) in x[..nb].chunks_exact(16).zip(y[..nb].chunks_exact(16)) {
            fma64::<16>(&mut c, p, q);
        }
        let r = |k: usize| [c[k] + c[k + 2], c[k + 1] + c[k + 3]];
        let (a, b, d, e) = (r(0), r(4), r(8), r(12));
        s = ((a[0] + b[0]) + (d[0] + e[0])) + ((a[1] + b[1]) + (d[1] + e[1]));
    }
    for i in nb..n {
        s += y[i] * x[i];
    }
    s
}

/// `x @ y` en f32: `sdot`; el resto se acumula en f64.
pub fn sdot(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    assert!(y.len() == n);
    let nb = n & !31;
    let mut s = 0f32;
    if nb > 0 {
        let mut c = [0f32; 32];
        for (p, q) in x[..nb].chunks_exact(32).zip(y[..nb].chunks_exact(32)) {
            fma32::<32>(&mut c, p, q);
        }
        let r: [f32; 4] = std::array::from_fn(|k| {
            let v = |j: usize| c[8 * j + k + 4] + c[8 * j + k];
            (v(1) + v(0)) + (v(3) + v(2))
        });
        s = (r[0] + r[1]) + (r[2] + r[3]);
    }
    let mut resto = 0f64;
    for i in nb..n {
        resto += (y[i] * x[i]) as f64;
    }
    (resto + s as f64) as f32
}

/// Resuelve (I + L) y = b en el lugar, con L la parte estrictamente inferior de a (k x k): `dtrsv` de LAPACK (`trtrs`) con una columna.
pub fn resolver_unitaria(a: &[f64], b: &mut [f64]) {
    let k = b.len();
    const BLOQUE: usize = 64;
    let mut is = 0;
    while is < k {
        let m = BLOQUE.min(k - is);
        let (antes, ahora) = b.split_at_mut(is);
        if is > 0 {
            dgemv_t(-1.0, &a[is * k..], k, antes, &mut ahora[..m]);
        }
        for i in 1..m {
            let f = &a[(is + i) * k + is..(is + i) * k + is + i];
            let d = ddot(f, &ahora[..i]);
            ahora[i] -= d;
        }
        is += BLOQUE;
    }
}

/// Una fila de `sgemm`: c[r] = suma_t a[t] B[t][r], cada elemento una cadena de FMA en el orden de t.
#[inline(always)]
fn cadena(a: &[f32], b: &[f32], n: usize, r: std::ops::Range<usize>, c: &mut [f32]) {
    let c = &mut c[r.clone()];
    c.fill(0.0);
    for (x, fb) in a.iter().zip(b.chunks_exact(n)) {
        for (v, y) in c.iter_mut().zip(&fb[r.clone()]) {
            *v = x.mul_add(*y, *v);
        }
    }
}

/// Lo mismo con dos cadenas, la de los t pares y la de los impares hasta el último múltiplo de 8; el resto va a la primera.
#[inline(always)]
fn cadena_doble(a: &[f32], b: &[f32], n: usize, r: std::ops::Range<usize>, c: &mut [f32]) {
    let k8 = a.len() & !7;
    for j0 in r.step_by(8) {
        let (mut p, mut q) = ([0f32; 8], [0f32; 8]);
        for t in (0..k8).step_by(2) {
            let (f, g) = (&b[t * n + j0..][..8], &b[(t + 1) * n + j0..][..8]);
            for i in 0..8 {
                p[i] = a[t].mul_add(f[i], p[i]);
                q[i] = a[t + 1].mul_add(g[i], q[i]);
            }
        }
        for t in k8..a.len() {
            let f = &b[t * n + j0..][..8];
            for i in 0..8 {
                p[i] = a[t].mul_add(f[i], p[i]);
            }
        }
        for i in 0..8 {
            c[j0 + i] = p[i] + q[i];
        }
    }
}

/// `c = A @ B` con A (m x k) y B (k x n) en f32: `sgemm`, igual bit a bit con k y n menores que un bloque de OpenBLAS (320). El núcleo reparte las
/// filas de c de a 12, después de a 4; en algunos bloques de 8 columnas lleva dos cadenas.
pub fn sgemm(a: &[f32], b: &[f32], k: usize, n: usize, c: &mut [f32]) {
    assert!(b.len() == k * n);
    let m = c.len() / n;
    let q = n / 8;
    let doce = m - m % 12;
    let cuatro = doce + (m - doce) / 4 * 4;
    for (i, (fa, fc)) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)).enumerate() {
        if i < doce {
            // de los bloques de 8 columnas, llevan dos cadenas el primero en las filas 0 a 5, y el último en la mitad que le toca
            let baja = i % 12 < 6;
            let ultimo = q >= 2 && baja == (q % 2 == 0);
            let desde = if q >= 2 && baja { 8 } else { 0 };
            let hasta = if ultimo { 8 * (q - 1) } else { n };
            cadena(fa, b, n, desde..hasta.max(desde), fc);
            if desde > 0 {
                cadena_doble(fa, b, n, 0..8, fc);
            }
            if ultimo {
                cadena_doble(fa, b, n, 8 * (q - 1)..8 * q, fc);
                cadena(fa, b, n, 8 * q..n, fc);
            }
        } else if i < cuatro {
            cadena_doble(fa, b, n, 0..8 * q, fc);
            cadena(fa, b, n, 8 * q..n, fc);
        } else {
            cadena(fa, b, n, 0..n, fc);
        }
    }
}

/// `Y^T @ Y` en su parte inferior con la diagonal, y 0 arriba (`ssyrk` y `tril`); yt es Y^T (k x m).
pub fn ssyrk_inferior(yt: &[f32], k: usize, c: &mut [f32]) {
    let m = yt.len() / k;
    c.fill(0.0);
    for i in 0..k {
        for j in 0..=i {
            let (a, b) = (&yt[i * m..(i + 1) * m], &yt[j * m..(j + 1) * m]);
            let mut s = 0f32;
            for t in 0..m {
                s = a[t].mul_add(b[t], s);
            }
            c[i * k + j] = s;
        }
    }
}

pub fn trasponer(a: &[f32], n: usize, t: &mut [f32]) {
    let m = a.len() / n;
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
}

/// La parte estrictamente inferior de `U @ U^T` (`dsyrk`), con U (k x n); el resto de c no se toca.
pub fn dsyrk_inferior(u: &[f64], n: usize, c: &mut [f64]) {
    let k = u.len() / n;
    for i in 1..k {
        for j in 0..i {
            let (a, b) = (&u[i * n..(i + 1) * n], &u[j * n..(j + 1) * n]);
            let mut s = 0f64;
            for t in 0..n {
                s = a[t].mul_add(b[t], s);
            }
            c[i * k + j] = s;
        }
    }
}
