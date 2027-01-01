//! El sueño de episodios (`dendritas/repaso.py`: HipocampoEpisodico, VigilanciaOlvido): qué se guarda, cuándo se detecta el olvido y qué
//! se repasa. Los episodios de todas las asambleas van en arreglos contiguos; una asamblea ocupa `por_asamblea` lugares seguidos.

use std::collections::HashMap;

use crate::azar::Azar;
use crate::mate::Funciones;
use crate::suma::{redondear, suma, suma64};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfSueno {
    pub memoria: String,
    pub por_asamblea: usize,
    pub n_dg: usize,
    pub k_dg: usize,
    pub n_sonda: i64,
    pub muestras: usize,
    pub max_ausentes: usize,
    pub n_ausente: i64,
    pub max_repasos: i64,
    pub chequeo: i64,
    pub margen_fiel: f64,
    pub k: usize,
    pub seguro: bool,
    pub bloque: i64,
    pub repasos_por_paso: i64,
    pub theta_on: f64,
    pub theta_off: Option<f64>,
    pub n_max: i64,
    pub n_min: i64,
    pub theta_ctx: f64,
    pub prioridad: bool,
    pub separacion: bool,
    pub indice: bool,
    pub reposo: bool,
    /// Repasar sin dormir, mientras el hambre no llegue a `reserva`.
    pub goteo: bool,
    /// El goteo no toca lo que ya sabe, en reposo o a prueba.
    pub solo_aprende: bool,
    pub hasta_ramas: bool,
    pub reserva: f64,
    /// El giro dentado y guardar un episodio se pagan.
    pub cobra_hipocampo: bool,
    /// La semilla de la expansión fija del giro dentado, si no es la de la vida: en un lote, las vidas con la misma la comparten.
    pub semilla_giro: Option<u64>,
}

impl Default for ConfSueno {
    fn default() -> Self {
        Self {
            memoria: "generativa".into(),
            por_asamblea: 50,
            n_dg: 512,
            k_dg: 16,
            n_sonda: 100,
            muestras: 8,
            max_ausentes: 16,
            n_ausente: 100,
            max_repasos: 2000,
            chequeo: 50,
            margen_fiel: 0.15,
            k: 12,
            seguro: false,
            bloque: 20,
            repasos_por_paso: 10,
            theta_on: 0.1,
            theta_off: None,
            n_max: 1000,
            n_min: 20,
            theta_ctx: 1.5,
            prioridad: true,
            separacion: true,
            indice: true,
            reposo: false,
            goteo: false,
            solo_aprende: false,
            hasta_ramas: false,
            reserva: 0.05,
            cobra_hipocampo: false,
            semilla_giro: None,
        }
    }
}

/// Una clase en un contexto.
#[derive(Clone)]
pub struct Asamblea {
    pub clase: usize,
    pub contexto: usize,
    pub n: i64,
    pub mu: Vec<f64>,
    pub d: f64,
    pub debil: f64,
    pub ultima: i64,
    pub referencia: Option<f64>,
    pub e_sonda: Option<f64>,
    pub e_real: Option<f64>,
    pub(crate) ofrecidos: usize,
    /// Episodios guardados y cuántos de ellos no están refutados.
    pub(crate) guardados: usize,
    pub(crate) validos: usize,
}

#[derive(Clone)]
pub struct Hipocampo {
    pub(crate) n: usize,
    pub(crate) c: ConfSueno,
    pub(crate) rng: Azar,
    pub(crate) rng_ep: Azar,
    pub asambleas: Vec<Asamblea>,
    pub(crate) actual: [Option<usize>; 4],
    pub(crate) contexto: usize,
    pub(crate) nov: f64,
    pub contextos_abiertos: u64,
    pub n_vigilia: i64,
    pub(crate) dg: Vec<f32>,
    // los episodios: entrada, clase, refutado, clave
    pub(crate) x: Vec<u8>,
    pub(crate) y: Vec<u8>,
    pub(crate) refutado: Vec<bool>,
    pub(crate) clave: Vec<u8>,
    pub(crate) largo_clave: usize,
    pub(crate) indice: HashMap<u64, usize>,
    pub confirmados: u64,
    pub refutados: u64,
    /// Episodios escritos en la vida.
    pub guardados: u64,
    // lugar de trabajo
    pub(crate) act: Vec<f32>,
    pub(crate) orden: Vec<u16>,
    pub(crate) mayores: Vec<f32>,
    pub(crate) empate: Vec<i64>,
    pub(crate) q: Vec<u8>,
    pub(crate) clave_ahora: Vec<u8>,
    pub elegidas: Vec<usize>,
    pub(crate) lista: Vec<usize>,
    pub(crate) cdf: Vec<f64>,
}

pub(crate) fn huella(clave: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in clave.chunks(8) {
        let mut b = [0u8; 8];
        b[..p.len()].copy_from_slice(p);
        h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 29;
    }
    h
}

/// Unidades por bloque en la matriz del giro dentado.
pub(crate) const BLOQUE: usize = 16;
type Paquete = [f32; BLOQUE];

/// Lo mismo que `giro` y `k_esimo`, con registros de 512 bits.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
mod rapido {
    use super::BLOQUE;
    use std::arch::x86_64::*;

    pub fn giro(a: &[f32], x: &[f32], y: &mut [f32]) {
        let n = x.len();
        let (nb, corre) = (n & !3, if n & 4 != 0 { 4 } else { 0 });
        assert!(a.len() % (BLOQUE * n) == 0 && y.len() * n == a.len());
        // las columnas activas, juntas las de un mismo acumulador
        let mut activa = [0u16; 512];
        let mut hasta = [0usize; 8];
        assert!(nb <= activa.len());
        let mut hay = 0;
        for (k, h) in hasta.iter_mut().enumerate() {
            for i in (k < corre).then_some(k).into_iter().chain((corre + k..nb).step_by(8)) {
                if x[i] != 0.0 {
                    activa[hay] = i as u16;
                    hay += 1;
                }
            }
            *h = hay;
        }
        for (a, y) in a.chunks_exact(BLOQUE * n).zip(y.chunks_exact_mut(BLOQUE)) {
            // SEGURIDAD: cada columna i < n tiene sus 16 valores en a, y `y` tiene 16; el procesador tiene AVX-512 (cfg).
            unsafe {
                let col = |i: usize| _mm512_loadu_ps(a.as_ptr().add(BLOQUE * i));
                let v = |i: usize| _mm512_set1_ps(*x.get_unchecked(i));
                let cero = _mm512_setzero_ps();
                let (mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7) = (cero, cero, cero, cero, cero, cero, cero, cero);
                if hay == nb {
                    if corre > 0 {
                        c0 = _mm512_fmadd_ps(col(0), v(0), cero);
                        c1 = _mm512_fmadd_ps(col(1), v(1), cero);
                        c2 = _mm512_fmadd_ps(col(2), v(2), cero);
                        c3 = _mm512_fmadd_ps(col(3), v(3), cero);
                    }
                    let mut i = corre;
                    while i < nb {
                        c0 = _mm512_fmadd_ps(col(i), v(i), c0);
                        c1 = _mm512_fmadd_ps(col(i + 1), v(i + 1), c1);
                        c2 = _mm512_fmadd_ps(col(i + 2), v(i + 2), c2);
                        c3 = _mm512_fmadd_ps(col(i + 3), v(i + 3), c3);
                        c4 = _mm512_fmadd_ps(col(i + 4), v(i + 4), c4);
                        c5 = _mm512_fmadd_ps(col(i + 5), v(i + 5), c5);
                        c6 = _mm512_fmadd_ps(col(i + 6), v(i + 6), c6);
                        c7 = _mm512_fmadd_ps(col(i + 7), v(i + 7), c7);
                        i += 8;
                    }
                } else {
                    let mut h = 0;
                    for (c, fin) in [&mut c0, &mut c1, &mut c2, &mut c3, &mut c4, &mut c5, &mut c6, &mut c7].into_iter().zip(hasta) {
                        let mut s = cero;
                        while h < fin {
                            let i = activa[h] as usize;
                            s = _mm512_fmadd_ps(col(i), v(i), s);
                            h += 1;
                        }
                        *c = s;
                    }
                }
                let s = _mm512_add_ps;
                let mut t = s(s(s(c0, c4), s(c1, c5)), s(s(c2, c6), s(c3, c7)));
                let z = |i: usize| _mm512_mul_ps(col(nb + i), v(nb + i));
                t = match n - nb {
                    0 => t,
                    1 => s(t, z(0)),
                    2 => s(t, s(z(0), z(1))),
                    _ => s(t, s(s(z(0), z(1)), z(2))),
                };
                _mm512_storeu_ps(y.as_mut_ptr(), t);
            }
        }
    }

    pub fn k_esimo(a: &[f32], k: usize, m: &mut [f32]) -> f32 {
        // SEGURIDAD: lecturas de 16 valores sobre tramos de 16; `quedan` tiene lugar para todos más un registro.
        unsafe {
            let mut alto = _mm512_set1_ps(f32::NEG_INFINITY);
            for t in a.chunks_exact(BLOQUE) {
                alto = _mm512_max_ps(alto, _mm512_loadu_ps(t.as_ptr()));
            }
            let piso = _mm512_reduce_min_ps(alto);
            let mut quedan = [0f32; 1040];
            assert!(a.len() <= 1024);
            let mut n = 0;
            for t in a.chunks_exact(BLOQUE) {
                let v = _mm512_loadu_ps(t.as_ptr());
                let q = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v, _mm512_set1_ps(piso));
                _mm512_storeu_ps(quedan.as_mut_ptr().add(n), _mm512_maskz_compress_ps(q, v));
                n += q.count_ones() as usize;
            }
            m.fill(f32::NEG_INFINITY);
            let mut corte = f32::NEG_INFINITY;
            for v in &quedan[..n] {
                if *v > corte {
                    let mut i = k - 1;
                    while i > 0 && m[i - 1] < *v {
                        m[i] = m[i - 1];
                        i -= 1;
                    }
                    m[i] = *v;
                    corte = m[k - 1];
                }
            }
            corte
        }
    }
}

/// El giro dentado: y = A @ x, con las sumas de `sgemv_t` (8 acumuladores por unidad) y A en bloques de 16 unidades, cada uno por columnas. Una
/// entrada en 0 no cambia ninguna suma, así que su columna no se lee.
fn giro(a: &[f32], x: &[f32], y: &mut [f32]) {
    let n = x.len();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if n >= 4 {
        return rapido::giro(a, x, y);
    }
    let (nb, corre) = (n & !3, if n & 4 != 0 { 4 } else { 0 });
    let resto = &x[nb..];
    let acum = |i: usize| if i < corre { i } else { (i - corre) % 8 };
    let todas = x[..nb].iter().all(|v| *v != 0.0);
    let suma = |c: &mut Paquete, f: &[f32], v: f32| {
        let f: &Paquete = f.try_into().unwrap();
        for i in 0..BLOQUE {
            c[i] = f[i].mul_add(v, c[i]);
        }
    };
    for (a, y) in a.chunks_exact(BLOQUE * n).zip(y.chunks_exact_mut(BLOQUE)) {
        let mut c = [[0f32; BLOQUE]; 8];
        if todas {
            let (corta, larga) = a[..BLOQUE * nb].split_at(BLOQUE * corre);
            for ((c, f), v) in c.iter_mut().zip(corta.chunks_exact(BLOQUE)).zip(x) {
                suma(c, f, *v);
            }
            for (f, v) in larga.chunks_exact(8 * BLOQUE).zip(x[corre..nb].chunks_exact(8)) {
                for k in 0..8 {
                    suma(&mut c[k], &f[k * BLOQUE..(k + 1) * BLOQUE], v[k]);
                }
            }
        } else {
            for (i, (f, v)) in a.chunks_exact(BLOQUE).zip(&x[..nb]).enumerate() {
                if *v != 0.0 {
                    suma(&mut c[acum(i)], f, *v);
                }
            }
        }
        let g = &a[BLOQUE * nb..];
        for (u, y) in y.iter_mut().enumerate() {
            let t = ((c[0][u] + c[4][u]) + (c[1][u] + c[5][u])) + ((c[2][u] + c[6][u]) + (c[3][u] + c[7][u]));
            let z = |i: usize| g[i * BLOQUE + u] * resto[i];
            *y = match resto.len() {
                0 => t,
                1 => t + z(0),
                2 => t + (z(0) + z(1)),
                _ => t + ((z(0) + z(1)) + z(2)),
            };
        }
    }
}

/// El k-ésimo mayor valor. `m` guarda los k mayores vistos, de mayor a menor. De 16 columnas de `a`, cada una tiene un máximo: el menor de los
/// 16 no pasa al k-ésimo mayor si k <= 16, y lo que queda por debajo no puede entrar.
fn k_esimo(a: &[f32], k: usize, m: &mut [f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if k <= BLOQUE && a.len() % BLOQUE == 0 {
        return rapido::k_esimo(a, k, m);
    }
    m.fill(f32::NEG_INFINITY);
    let mut piso = f32::NEG_INFINITY;
    if k <= BLOQUE {
        let mut alto = [f32::NEG_INFINITY; BLOQUE];
        for t in a.chunks_exact(BLOQUE) {
            for (h, v) in alto.iter_mut().zip(t) {
                *h = if *v > *h { *v } else { *h };
            }
        }
        piso = alto.into_iter().fold(f32::INFINITY, f32::min);
    }
    let mut corte = f32::NEG_INFINITY;
    for t in a.chunks(BLOQUE) {
        let pasa = piso.max(corte);
        if t.iter().map(|v| (*v >= pasa) as u32).sum::<u32>() == 0 {
            continue;
        }
        for v in t {
            if *v > corte && *v >= piso {
                let mut i = k - 1;
                while i > 0 && m[i - 1] < *v {
                    m[i] = m[i - 1];
                    i -= 1;
                }
                m[i] = *v;
                corte = m[k - 1];
            }
        }
    }
    corte
}

impl Hipocampo {
    pub fn nuevo(n: usize, semilla: u64, c: &ConfSueno) -> Self {
        assert!(c.memoria == "episodica", "el núcleo solo tiene el hipocampo de episodios");
        assert!(0 < c.k_dg && c.k_dg < c.n_dg && c.n_dg <= u16::MAX as usize);
        let mut r = Azar::semilla(c.semilla_giro.unwrap_or(semilla) + 4091 + 4243);
        let f = (n as f64).sqrt();
        // se sortea por filas, una por unidad, y se guarda en bloques de 16 unidades, cada uno por columnas
        let filas: Vec<f32> = (0..c.n_dg * n).map(|_| (r.normal() / f) as f32).collect();
        let mut dg = vec![0.0; c.n_dg.div_ceil(BLOQUE) * BLOQUE * n];
        for (u, fila) in filas.chunks_exact(n).enumerate() {
            for (i, v) in fila.iter().enumerate() {
                dg[(u / BLOQUE * n + i) * BLOQUE + u % BLOQUE] = *v;
            }
        }
        let largo_clave = if !c.indice { 0 } else if c.separacion { 2 * c.k_dg } else { n };
        Self {
            n,
            rng: Azar::semilla(semilla + 4049),
            rng_ep: Azar::semilla(semilla + 4093),
            asambleas: Vec::new(),
            actual: [None; 4],
            contexto: 0,
            nov: 1.0,
            contextos_abiertos: 0,
            n_vigilia: 0,
            dg,
            x: Vec::new(),
            y: Vec::new(),
            refutado: Vec::new(),
            clave: Vec::new(),
            largo_clave,
            indice: HashMap::new(),
            confirmados: 0,
            refutados: 0,
            guardados: 0,
            act: vec![0.0; c.n_dg.div_ceil(BLOQUE) * BLOQUE],
            orden: Vec::with_capacity(c.n_dg),
            mayores: vec![0.0; c.k_dg],
            empate: vec![0; c.k_dg],
            q: vec![0; n],
            clave_ahora: vec![0; largo_clave],
            elegidas: Vec::new(),
            lista: Vec::new(),
            cdf: Vec::new(),
            c: c.clone(),
        }
    }

    fn calcular_clave(&mut self, x: &[f32], fx: &Funciones) {
        if !self.c.indice {
            return;
        }
        if !self.c.separacion {
            self.clave_ahora.copy_from_slice(&self.q);
            return;
        }
        giro(&self.dg, x, &mut self.act);
        let (act, k) = (&self.act[..self.c.n_dg], self.c.k_dg);
        let corte = k_esimo(act, k, &mut self.mayores);
        self.orden.clear();
        for (b, t) in act.chunks(16).enumerate() {
            if t.iter().map(|v| (*v >= corte) as u32).sum::<u32>() > 0 {
                self.orden.extend((0..t.len()).filter(|i| t[*i] >= corte).map(|i| (16 * b + i) as u16));
            }
        }
        if self.orden.len() > k {
            // un empate en el borde: lo decide NumPy, o el índice menor
            if fx.desempatar(act, &mut self.empate) {
                self.orden.clear();
                self.orden.extend(self.empate.iter().map(|i| *i as u16));
                self.orden.sort_unstable();
            } else {
                let mut lugar = k - self.orden.iter().filter(|u| act[**u as usize] > corte).count();
                self.orden.retain(|u| {
                    let entra = act[*u as usize] > corte || lugar > 0;
                    lugar -= (entra && act[*u as usize] == corte) as usize;
                    entra
                });
            }
        }
        let activas = &self.orden[..k];
        for (b, u) in self.clave_ahora.chunks_exact_mut(2).zip(activas.iter()) {
            b.copy_from_slice(&u.to_le_bytes());
        }
    }

    fn abrir(&mut self, clase: usize) -> usize {
        let m = self.c.por_asamblea;
        self.asambleas.push(Asamblea {
            clase,
            contexto: self.contexto,
            n: 0,
            mu: vec![0.0; self.n],
            d: 0.0,
            debil: 1.0,
            ultima: 0,
            referencia: None,
            e_sonda: None,
            e_real: None,
            ofrecidos: 0,
            guardados: 0,
            validos: 0,
        });
        let t = self.asambleas.len() * m;
        self.x.resize(t * self.n, 0);
        self.y.resize(t, 0);
        self.refutado.resize(t, false);
        self.clave.resize(t * self.largo_clave, 0);
        if self.c.indice {
            self.indice.reserve(t + 1 - self.indice.len());
        }
        self.elegidas.reserve(self.c.repasos_por_paso.max(0) as usize);
        self.lista.reserve(self.asambleas.len());
        self.cdf.reserve(self.asambleas.len());
        self.asambleas.len() - 1
    }

    /// Una muestra despierta: la entrada y el símbolo que le siguió.
    pub fn observar(&mut self, xf: &[f32], clase: usize, fx: &Funciones) {
        self.n_vigilia += 1;
        let n = self.n;
        if let Some(i) = self.actual[clase] {
            let a = &self.asambleas[i];
            if a.n >= self.c.n_min && a.d > 0.0 {
                let d = suma64(n, &|j| (xf[j] as f64 - a.mu[j]) * (xf[j] as f64 - a.mu[j])) / a.d;
                self.nov += 1.0 / 100.0 * (d - self.nov);
                if self.nov > self.c.theta_ctx {
                    self.contexto += 1;
                    self.contextos_abiertos += 1;
                    self.actual = [None; 4];
                    self.nov = 1.0;
                }
            }
        }
        let i = match self.actual[clase] {
            Some(i) => i,
            None => {
                let i = self.abrir(clase);
                self.actual[clase] = Some(i);
                i
            }
        };
        let a = &mut self.asambleas[i];
        let n0 = a.n;
        a.n += 1;
        let b = (1.0 / a.n.min(self.c.n_max) as f64).min(1.0);
        let d2 = if n0 > 0 { suma64(n, &|j| (xf[j] as f64 - a.mu[j]) * (xf[j] as f64 - a.mu[j])) } else { 0.0 };
        for (m, x) in a.mu.iter_mut().zip(xf) {
            *m += b * (*x as f64 - *m);
        }
        if n0 > 0 {
            a.d += b * (d2 - a.d);
        } else {
            a.d = suma64(n, &|j| (xf[j] as f64 - a.mu[j]) * (xf[j] as f64 - a.mu[j]));
        }
        a.ultima = self.n_vigilia;
        for (q, x) in self.q.iter_mut().zip(xf) {
            *q = redondear(*x as f64 * 255.0).clamp(0.0, 255.0) as u8;
        }
        self.calcular_clave(xf, fx);
        let h = huella(&self.clave_ahora);
        if self.c.indice {
            if let Some(&ep) = self.indice.get(&h) {
                let k = self.largo_clave;
                assert!(self.clave[ep * k..(ep + 1) * k] == self.clave_ahora, "dos claves con la misma huella");
                if !self.refutado[ep] {
                    if self.y[ep] as usize == clase {
                        self.confirmados += 1;
                        return;
                    }
                    self.refutado[ep] = true;
                    self.refutados += 1;
                    self.asambleas[ep / self.c.por_asamblea].validos -= 1;
                }
            }
        }
        self.guardar(i, clase, h);
    }

    fn guardar(&mut self, i: usize, clase: usize, h: u64) {
        let (m, k, n) = (self.c.por_asamblea, self.largo_clave, self.n);
        let a = &mut self.asambleas[i];
        a.ofrecidos += 1;
        let ini = i * m;
        let ep = if a.guardados < m {
            a.guardados += 1;
            a.validos += 1;
            ini + a.guardados - 1
        } else {
            let ep = match self.refutado[ini..ini + m].iter().position(|r| *r) {
                Some(j) => {
                    a.validos += 1;
                    ini + j
                }
                None => {
                    let j = self.rng_ep.entero(a.ofrecidos);
                    if j >= m {
                        return;
                    }
                    ini + j
                }
            };
            if self.c.indice {
                let hv = huella(&self.clave[ep * k..(ep + 1) * k]);
                if self.indice.get(&hv) == Some(&ep) {
                    self.indice.remove(&hv);
                }
            }
            ep
        };
        self.guardados += 1;
        self.x[ep * n..(ep + 1) * n].copy_from_slice(&self.q);
        self.y[ep] = clase as u8;
        self.refutado[ep] = false;
        self.clave[ep * k..(ep + 1) * k].copy_from_slice(&self.clave_ahora);
        if self.c.indice {
            self.indice.insert(h, ep);
        }
    }

    pub fn error_real(&mut self, clase: usize, e: f64) {
        if let Some(i) = self.actual[clase] {
            let a = &mut self.asambleas[i];
            a.e_real = Some(a.e_real.map_or(e, |r| r + 0.1 * (e - r)));
        }
    }

    fn madura(&self, i: usize) -> bool {
        let a = &self.asambleas[i];
        a.n >= self.c.n_min && a.validos > 0
    }

    /// El j-ésimo episodio no refutado de la asamblea i, como entrada de la red.
    fn leer(&self, i: usize, j: usize, x: &mut [f32]) {
        let ini = i * self.c.por_asamblea;
        let ep = (ini..ini + self.asambleas[i].guardados).filter(|&e| !self.refutado[e]).nth(j).unwrap();
        for (v, q) in x.iter_mut().zip(&self.x[ep * self.n..(ep + 1) * self.n]) {
            *v = (*q as f64 / 255.0) as f32;
        }
    }

    /// m episodios para repasar, con más probabilidad los de las asambleas más débiles. Escribe las entradas y las clases; false si no
    /// hay nada que repasar.
    pub fn generar(&mut self, m: usize, xs: &mut [f32], ys: &mut [usize]) -> bool {
        self.lista.clear();
        for i in 0..self.asambleas.len() {
            if self.madura(i) {
                self.lista.push(i);
            }
        }
        if self.lista.is_empty() {
            return false;
        }
        self.elegidas.clear();
        if self.c.prioridad {
            let w = |i: usize| self.asambleas[i].debil + 0.05;
            let total = suma64(self.lista.len(), &|j| w(self.lista[j]));
            self.cdf.clear();
            let mut s = 0.0;
            for (j, i) in self.lista.iter().enumerate() {
                let p = w(*i) / total;
                s = if j == 0 { p } else { s + p };
                self.cdf.push(s);
            }
            for v in self.cdf.iter_mut() {
                *v /= s;
            }
            for _ in 0..m {
                let u = self.rng.uniforme01();
                self.elegidas.push(self.cdf.partition_point(|c| *c <= u));
            }
        } else {
            for _ in 0..m {
                let j = self.rng.entero(self.lista.len());
                self.elegidas.push(j);
            }
        }
        for j in 0..self.lista.len() {
            let i = self.lista[j];
            for r in 0..m {
                if self.elegidas[r] == j {
                    let v = self.rng.entero(self.asambleas[i].validos);
                    self.leer(i, v, &mut xs[r * self.n..(r + 1) * self.n]);
                    ys[r] = self.asambleas[i].clase;
                }
            }
        }
        true
    }

    /// La debilidad de lo recién repasado.
    pub fn repaso_error(&mut self, errores: &[f64]) {
        for (j, e) in self.elegidas.iter().zip(errores) {
            let a = &mut self.asambleas[self.lista[*j]];
            a.debil += 0.1 * (e - a.debil);
        }
    }

    pub fn n_episodios(&self) -> usize {
        self.asambleas.iter().map(|a| a.guardados).sum()
    }

    pub fn bytes_memoria(&self) -> usize {
        self.n_episodios() * (self.n + 4) + self.indice.len() * self.largo_clave + 8 * self.floats()
    }

    pub fn floats(&self) -> usize {
        self.asambleas.len() * (self.n + 6)
    }
}

/// La necesidad de dormir: el olvido que la red detecta en sí misma.
#[derive(Clone)]
pub struct Vigilancia {
    pub theta_on: f64,
    pub theta_off: f64,
    pub max_repasos: i64,
    pub chequeo: i64,
    pub(crate) n_sonda: i64,
    pub(crate) m: usize,
    pub(crate) max_aus: usize,
    pub(crate) n_ausente: i64,
    pub(crate) margen_fiel: f64,
    pub brecha: Option<f64>,
    pub(crate) rng: Azar,
    pub(crate) desde: i64,
    pub necesidad: f64,
    pub alarma: Vec<usize>,
    pub sondas: u64,
    pub muestras_sonda: u64,
    pub alarmas: u64,
    pub habituaciones: u64,
    pub ausentes_sondeadas: u64,
    pub(crate) lista: Vec<usize>,
    pub(crate) elegidos: Vec<usize>,
    pub(crate) x: Vec<f32>,
    pub(crate) errores: Vec<f64>,
}

impl Vigilancia {
    pub fn nueva(n: usize, semilla: u64, c: &ConfSueno) -> Self {
        Self {
            theta_on: c.theta_on,
            theta_off: c.theta_off.unwrap_or(c.theta_on / 2.0),
            max_repasos: c.max_repasos,
            chequeo: c.chequeo,
            n_sonda: c.n_sonda,
            m: c.muestras,
            max_aus: c.max_ausentes,
            n_ausente: c.n_ausente,
            margen_fiel: c.margen_fiel,
            brecha: None,
            rng: Azar::semilla(semilla + 4057),
            desde: 0,
            necesidad: 0.0,
            alarma: Vec::with_capacity(c.max_ausentes),
            sondas: 0,
            muestras_sonda: 0,
            alarmas: 0,
            habituaciones: 0,
            ausentes_sondeadas: 0,
            lista: Vec::new(),
            elegidos: Vec::with_capacity(c.muestras.max(c.max_ausentes)),
            x: vec![0.0; n * c.muestras],
            errores: vec![0.0; c.muestras],
        }
    }

    /// Una muestra aprendida; verdadero si toca sondear.
    pub fn vigilia(&mut self) -> bool {
        self.desde += 1;
        if self.desde >= self.n_sonda {
            self.desde = 0;
            return true;
        }
        false
    }

    /// El error de la corteza en m episodios de la asamblea i. `error(x, clase)` propaga y cobra.
    fn sonda(&mut self, h: &mut Hipocampo, i: usize, error: &mut impl FnMut(&[f32], usize) -> f64) -> Option<f64> {
        let v = h.asambleas[i].validos;
        if v == 0 {
            return None;
        }
        self.elegidos.clear();
        for _ in 0..self.m {
            let j = self.rng.entero(v);
            self.elegidos.push(j);
        }
        let (n, clase) = (h.n, h.asambleas[i].clase);
        for (r, j) in self.elegidos.iter().enumerate() {
            h.leer(i, *j, &mut self.x[r * n..(r + 1) * n]);
        }
        for (x, e) in self.x.chunks_exact(n).zip(self.errores.iter_mut()) {
            *e = error(x, clase);
        }
        let e = suma(&self.errores) / self.m as f64;
        self.muestras_sonda += self.m as u64;
        let a = &mut h.asambleas[i];
        a.debil += 0.1 * (e - a.debil);
        Some(e)
    }

    pub fn fiel(&self) -> bool {
        self.brecha.is_none_or(|b| b <= self.margen_fiel)
    }

    fn medir_necesidad(h: &Hipocampo, q: &[usize]) -> f64 {
        if q.is_empty() {
            return 0.0;
        }
        let f = |j: usize| {
            let a = &h.asambleas[q[j]];
            (a.e_sonda.unwrap() - a.referencia.unwrap()).max(0.0)
        };
        suma64(q.len(), &f) / q.len() as f64
    }

    /// Verdadero si hay que dormir.
    pub fn sondear(&mut self, h: &mut Hipocampo, error: &mut impl FnMut(&[f32], usize) -> f64) -> bool {
        self.sondas += 1;
        let presente = |h: &Hipocampo, i: usize, s: &Self| h.n_vigilia - h.asambleas[i].ultima < s.n_ausente;
        self.lista.clear();
        self.lista.reserve(h.asambleas.len());
        for i in 0..h.asambleas.len() {
            if h.madura(i) && presente(h, i, self) {
                self.lista.push(i);
            }
        }
        if !self.lista.is_empty() {
            let i = self.lista[self.rng.entero(self.lista.len())];
            if let Some(e) = self.sonda(h, i, error) {
                let a = &mut h.asambleas[i];
                let r = a.referencia.map_or(e, |r| r + 0.5 * (e - r));
                a.referencia = Some(r);
                a.e_sonda = Some(r);
                if let Some(real) = a.e_real {
                    let g = e - real;
                    self.brecha = Some(self.brecha.map_or(g, |b| b + 0.1 * (g - b)));
                }
            }
        }
        self.lista.clear();
        if self.fiel() {
            for i in 0..h.asambleas.len() {
                if h.madura(i) && !presente(h, i, self) && h.asambleas[i].referencia.is_some() {
                    self.lista.push(i);
                }
            }
        }
        if self.lista.len() > self.max_aus {
            let mut e = std::mem::take(&mut self.elegidos);
            self.rng.elegir_sin_reposicion(self.lista.len(), self.max_aus, &mut e);
            for j in e.iter_mut() {
                *j = self.lista[*j];
            }
            self.lista.clear();
            self.lista.extend_from_slice(&e);
            self.elegidos = e;
        }
        let mut k = 0;
        for j in 0..self.lista.len() {
            let i = self.lista[j];
            if let Some(e) = self.sonda(h, i, error) {
                let a = &mut h.asambleas[i];
                a.e_sonda = Some(a.e_sonda.map_or(e, |s| s + 0.5 * (e - s)));
                self.lista[k] = i;
                k += 1;
            }
        }
        self.lista.truncate(k);
        self.ausentes_sondeadas += k as u64;
        self.necesidad = Self::medir_necesidad(h, &self.lista);
        if k > 0 && self.necesidad >= self.theta_on {
            self.alarma.clear();
            self.alarma.extend_from_slice(&self.lista);
            self.alarmas += 1;
            return true;
        }
        false
    }

    /// Dormida, sobre lo que dio la alarma; verdadero si hay que despertar.
    pub fn rechequear(&mut self, h: &mut Hipocampo, error: &mut impl FnMut(&[f32], usize) -> f64) -> bool {
        for j in 0..self.alarma.len() {
            let i = self.alarma[j];
            if let Some(e) = self.sonda(h, i, error) {
                let a = &mut h.asambleas[i];
                a.e_sonda = a.e_sonda.map(|s| s + 0.5 * (e - s));
            }
        }
        self.necesidad = Self::medir_necesidad(h, &self.alarma);
        self.necesidad <= self.theta_off
    }

    /// Lo que el sueño no reparó se acepta como cambiado.
    pub fn habituar(&mut self, h: &mut Hipocampo) {
        if self.necesidad < self.theta_on {
            return;
        }
        for i in &self.alarma {
            let a = &mut h.asambleas[*i];
            a.referencia = Some(a.referencia.unwrap().max(a.e_sonda.unwrap()));
        }
        self.habituaciones += 1;
    }
}
