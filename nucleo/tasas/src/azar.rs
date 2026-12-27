//! El azar de NumPy, número por número: `SeedSequence`, PCG64 (XSL-RR 128/64) y las distribuciones de `Generator` que usa la red.
//! Referencia: numpy/random (bit_generator.pyx, src/pcg64, src/distributions), licencia BSD de 3 cláusulas.

use crate::zigurat::{FI, KI, WI};

const MULT: u128 = ((2549297995355413924u64 as u128) << 64) | 4865540595714422341u64 as u128;

fn hashmix(mut v: u32, h: &mut u32) -> u32 {
    v ^= *h;
    *h = h.wrapping_mul(0x931e_8875);
    v = v.wrapping_mul(*h);
    v ^ (v >> 16)
}

fn mezclar(x: u32, y: u32) -> u32 {
    let r = 0xca01_f9ddu32.wrapping_mul(x).wrapping_sub(0x4973_f715u32.wrapping_mul(y));
    r ^ (r >> 16)
}

/// `np.random.SeedSequence(entropia)`: cada entero, en palabras de 32 bits, la baja primero.
pub struct SecuenciaSemilla([u32; 4]);

impl SecuenciaSemilla {
    pub fn nueva(entropia: &[u64]) -> Self {
        let mut e: Vec<u32> = Vec::new();
        for &x in entropia {
            e.push(x as u32);
            if x >> 32 != 0 {
                e.push((x >> 32) as u32);
            }
        }
        let mut h = 0x43b0_d7e5u32;
        let mut p = [0u32; 4];
        for (i, q) in p.iter_mut().enumerate() {
            *q = hashmix(e.get(i).copied().unwrap_or(0), &mut h);
        }
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    p[j] = mezclar(p[j], hashmix(p[i], &mut h));
                }
            }
        }
        for &x in e.iter().skip(4) {
            for q in p.iter_mut() {
                *q = mezclar(*q, hashmix(x, &mut h));
            }
        }
        Self(p)
    }

    /// `generate_state(n)` en uint32.
    pub fn estado32(&self, n: usize) -> Vec<u32> {
        let mut h = 0x8b51_f9ddu32;
        (0..n)
            .map(|i| {
                let mut d = self.0[i % 4] ^ h;
                h = h.wrapping_mul(0x58f3_8ded);
                d = d.wrapping_mul(h);
                d ^ (d >> 16)
            })
            .collect()
    }
}

/// `np.random.default_rng(entropia)`.
#[derive(Clone)]
pub struct Azar {
    pub(crate) estado: u128,
    pub(crate) inc: u128,
    pub(crate) resto: Option<u32>,
}

impl Azar {
    pub fn nuevo(entropia: &[u64]) -> Self {
        let s = SecuenciaSemilla::nueva(entropia).estado32(8);
        let u = |i: usize| (s[2 * i] as u64 | ((s[2 * i + 1] as u64) << 32)) as u128;
        let (ini, sec) = ((u(0) << 64) | u(1), (u(2) << 64) | u(3));
        let mut r = Self { estado: 0, inc: (sec << 1) | 1, resto: None };
        r.avanzar();
        r.estado = r.estado.wrapping_add(ini);
        r.avanzar();
        r
    }

    /// Desde el estado de un `np.random.PCG64`: estado e incremento, cada uno la palabra alta y la baja, y el medio guardado.
    pub fn de_estado(e: &[u64; 6]) -> Self {
        let u = |a: u64, b: u64| ((a as u128) << 64) | b as u128;
        Self { estado: u(e[0], e[1]), inc: u(e[2], e[3]), resto: (e[4] != 0).then_some(e[5] as u32) }
    }

    pub fn a_estado(&self) -> [u64; 6] {
        let (a, b) = ((self.estado >> 64) as u64, self.estado as u64);
        [a, b, (self.inc >> 64) as u64, self.inc as u64, self.resto.is_some() as u64, self.resto.unwrap_or(0) as u64]
    }

    pub fn semilla(s: u64) -> Self {
        Self::nuevo(&[s])
    }

    #[inline]
    fn avanzar(&mut self) {
        self.estado = self.estado.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    #[inline]
    pub fn u64(&mut self) -> u64 {
        self.avanzar();
        let s = self.estado;
        (((s >> 64) as u64) ^ (s as u64)).rotate_right((s >> 122) as u32)
    }

    #[inline]
    pub fn u32(&mut self) -> u32 {
        if let Some(x) = self.resto.take() {
            return x;
        }
        let x = self.u64();
        self.resto = Some((x >> 32) as u32);
        x as u32
    }

    /// `random()`, en [0, 1).
    #[inline]
    pub fn uniforme01(&mut self) -> f64 {
        (self.u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// `uniform(a, b)`.
    #[inline]
    pub fn uniforme(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.uniforme01()
    }

    /// Entero en [0, tope], los dos incluidos (Lemire de 32 bits, el de `integers` para rangos chicos).
    #[inline]
    fn hasta(&mut self, tope: u32) -> u32 {
        if tope == 0 {
            return 0;
        }
        let n = tope.wrapping_add(1);
        let mut m = self.u32() as u64 * n as u64;
        if (m as u32) < n {
            let umbral = (u32::MAX - tope) % n;
            while (m as u32) < umbral {
                m = self.u32() as u64 * n as u64;
            }
        }
        (m >> 32) as u32
    }

    /// `integers(n)`, en [0, n).
    #[inline]
    pub fn entero(&mut self, n: usize) -> usize {
        self.hasta((n - 1) as u32) as usize
    }

    pub fn normal(&mut self) -> f64 {
        const R: f64 = 3.6541528853610087963519472518;
        const INV_R: f64 = 0.27366123732975827203338247596;
        loop {
            let mut r = self.u64();
            let i = (r & 0xff) as usize;
            r >>= 8;
            let signo = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * f64::from_bits(WI[i]);
            if signo == 1 {
                x = -x;
            }
            if rabs < KI[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let xx = -INV_R * (-self.uniforme01()).ln_1p();
                    let yy = -(-self.uniforme01()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 { -(R + xx) } else { R + xx };
                    }
                }
            } else {
                let (a, b) = (f64::from_bits(FI[i - 1]), f64::from_bits(FI[i]));
                if (a - b) * self.uniforme01() + b < (-0.5 * x * x).exp() {
                    return x;
                }
            }
        }
    }

    /// `choice(n, m, replace=False)`: Floyd con dispersión abierta y mezcla final (n <= 10 000). Escribe los m índices.
    pub fn elegir_sin_reposicion(&mut self, n: usize, m: usize, idx: &mut Vec<usize>) {
        assert!(m <= n && n <= 10_000, "elegir_sin_reposicion: m <= n <= 10 000");
        idx.clear();
        for j in n - m..n {
            let v = self.hasta(j as u32) as usize;
            let nuevo = if idx.contains(&v) { j } else { v };
            idx.push(nuevo);
        }
        for i in (1..m).rev() {
            let j = self.hasta(i as u32) as usize;
            idx.swap(i, j);
        }
    }
}

/// `np.random.RandomState(semilla)`: Mersenne Twister, el azar que usa MinAtar.
#[derive(Clone)]
pub struct Antiguo {
    k: [u32; 624],
    i: usize,
}

impl Antiguo {
    pub fn semilla(mut s: u32) -> Self {
        let k = std::array::from_fn(|i| {
            let v = s;
            s = 1_812_433_253u32.wrapping_mul(s ^ (s >> 30)).wrapping_add(i as u32 + 1);
            v
        });
        Self { k, i: 624 }
    }

    fn u32(&mut self) -> u32 {
        if self.i == 624 {
            for i in 0..624 {
                let y = (self.k[i] & 0x8000_0000) | (self.k[(i + 1) % 624] & 0x7fff_ffff);
                self.k[i] = self.k[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) * 0x9908_b0df);
            }
            self.i = 0;
        }
        let mut y = self.k[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `rand()`, en [0, 1).
    pub fn uniforme01(&mut self) -> f64 {
        let (a, b) = ((self.u32() >> 5) as f64, (self.u32() >> 6) as f64);
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    /// `randint(2)`.
    pub fn moneda(&mut self) -> bool {
        self.u32() & 1 == 1
    }
}
