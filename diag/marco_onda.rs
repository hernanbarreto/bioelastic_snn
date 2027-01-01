//! El marco propio con cualquier cantidad de ejes (`mundo/marco.py`): dónde está lo que importa, según el efecto de los propios actos.

/// Lo menos que se tiene que anunciar un paso, ida y vuelta, para que la onda pase.
const PASO: f64 = 0.25;

/// PILOTO (tomógrafo): cuenta por dónde pasa la onda, y las reglas de prueba. ONDA_MODO: 1 la onda decide por grupo; 2 abrir una rama no borra `juntas`;
/// 4 lo aprendido de a pares también decide por grupo.
pub struct Cuenta { pub t: u32, pub filas: std::collections::BTreeMap<(u32, u16, u16), (u32, u32)>, pub veta: u32 }
pub static CUENTA: std::sync::Mutex<Cuenta> = std::sync::Mutex::new(Cuenta { t: 0, filas: std::collections::BTreeMap::new(), veta: 0 });
fn modo() -> u32 {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("ONDA_MODO").ok().and_then(|x| x.parse().ok()).unwrap_or(0))
}
/// Las filas (bloque de 100 pasos, de, a, veces, primer paso); vacía la cuenta. Devuelve cuántas filas hay.
#[no_mangle]
pub extern "C" fn onda_cuenta(salida: *mut u32, cabe: usize) -> usize {
    let mut c = CUENTA.lock().unwrap();
    let n = c.filas.len();
    for (k, ((b, v, i), (veces, t))) in c.filas.iter().enumerate().take(cabe) {
        for (j, x) in [*b, *v as u32, *i as u32, *veces, *t].into_iter().enumerate() {
            unsafe { *salida.add(5 * k + j) = x }
        }
    }
    c.filas.clear();
    c.t = 0;
    c.veta = 0;
    n
}

#[derive(Clone)]
pub struct Ejes {
    n: usize,
    eta: f64,
    pub lento: f64,
    res: f64,
    /// Lo que cada acto empuja en cada eje (acto x eje).
    m: Vec<f64>,
    d: usize,
    /// El acto que deshace cada uno.
    contrario: Vec<usize>,
    /// Hasta cuántas líneas sigue la onda; 0, no hay.
    pub onda: usize,
    /// Cuánto empuja a averiguar, y cuántas veces hizo cada acto frente a cada línea (acto x línea).
    pub averigua: f64,
    hizo: Vec<f64>,
    /// Una fila por eje.
    pub w: Vec<f64>,
    /// El control: las coordenadas quedan como nacieron.
    fija: bool,
    obedece: Vec<f64>,
    visto: Vec<f64>,
    ajeno: Vec<f64>,
    cambia: Vec<f64>,
    /// Qué anuncia cada línea con cada acto (acto x línea x línea que se enciende).
    s: Vec<f64>,
    juntas: Vec<bool>,
    antes: Vec<bool>,
    hay: bool,
    pub lugar: Vec<f64>,
    /// ¿Mis actos hacen lo que espero? (actos.rs). Las coordenadas de siempre siguen a `w` despacio, para que un cambio no se borre solo.
    pub compara: bool,
    pub lenta: Vec<f64>,
    /// Qué hizo lo último, en cada eje, con lo que más obedece ahí: dónde estaba; 0, no lo movió; 1 + 2e, atrás en el eje e; 2 + 2e, adelante; y
    /// cuánto se conoce. Nada, si no se sabe.
    pub efectos: Vec<(usize, usize, f64)>,
    /// De trabajo, para no reservar en cada paso: líneas encendidas, las de antes, lo que obedece y la que manda en cada eje.
    on: Vec<usize>,
    vino: Vec<usize>,
    ob: Vec<f64>,
    manda: Vec<(Option<usize>, f64)>,
}

impl Ejes {
    pub fn nuevo(n: usize, n_actos: usize, ejes: &[[usize; 2]], eta: f64, lento: f64, res: f64, sorteadas: Option<Vec<f64>>) -> Result<Self, String> {
        if ejes.iter().flatten().any(|a| *a >= n_actos) {
            return Err("ejes: pares de actos que existan".into());
        }
        let d = ejes.len();
        let mut m = vec![0.0; n_actos * d];
        for (i, [a, b]) in ejes.iter().enumerate() {
            m[a * d + i] = -1.0;
            m[b * d + i] = 1.0;
        }
        let mut contrario: Vec<usize> = (0..n_actos).collect();
        for [a, b] in ejes {
            (contrario[*a], contrario[*b]) = (*b, *a);
        }
        let v = vec![0.0; n];
        Ok(Self {
            n,
            eta,
            lento,
            res,
            m,
            d,
            contrario,
            onda: 0,
            averigua: 0.0,
            hizo: vec![0.0; n_actos * n],
            fija: sorteadas.is_some(),
            w: sorteadas.unwrap_or(vec![0.0; d * n]),
            obedece: vec![0.0; d * n],
            visto: v.clone(),
            ajeno: v.clone(),
            cambia: v,
            s: vec![0.0; n_actos * n * n],
            juntas: vec![false; n * n],
            antes: vec![false; n],
            hay: false,
            lugar: vec![0.0; 3 * d],
            compara: false,
            lenta: vec![0.0; d * n],
            efectos: Vec::new(),
            on: Vec::with_capacity(n),
            vino: Vec::with_capacity(n),
            ob: vec![0.0; d],
            manda: vec![(None, -1.0); d],
        })
    }

    /// Lo que cada rama guarda si las coordenadas no son comunes (marco_rama). `s` y `juntas` son de todas.
    pub fn de_cada_situacion(&mut self) -> ([&mut [f64]; 5], &mut [f64]) {
        ([&mut self.w, &mut self.visto, &mut self.ajeno, &mut self.cambia, &mut self.obedece], &mut self.lenta)
    }

    /// Qué líneas son lugares de una misma cosa se ve de nuevo (`separa` de ramas.rs).
    pub fn otra_situacion(&mut self) {
        if modo() & 2 == 0 {
            self.juntas.fill(false);
        }
        self.hay = false;
    }

    /// Cuánto se anuncian una a la otra, ida y vuelta, con el acto que más.
    fn lazo(&self, v: usize, i: usize) -> f64 {
        let n = self.n;
        (0..self.contrario.len()).filter(|a| self.contrario[*a] != *a).map(|a| self.s[(a * n + v) * n + i].min(self.s[(self.contrario[a] * n + i) * n + v])).fold(0.0, f64::max)
    }

    /// v e i no son la misma cosa si una ya se vio encendida junto con otra que se mueve con la otra, más atada que ellas dos.
    fn otra_cosa(&self, v: usize, i: usize) -> bool {
        let (n, x) = (self.n, self.lazo(v, i));
        (0..n).any(|b| b != v && b != i && (self.juntas[b * n + i] && !self.juntas[b * n + v] && { let y = self.lazo(v, b); y >= PASO && y > x }
            || self.juntas[b * n + v] && !self.juntas[b * n + i] && { let y = self.lazo(i, b); y >= PASO && y > x }))
    }

    /// Lo que se vio antes no se compara con lo que viene (al despertar).
    pub fn olvidar_paso(&mut self) {
        self.hay = false;
    }

    /// Empuja a los actos de los que falta saber a dónde llevan, frente a lo que se ve.
    pub fn averiguar(&self, logit: &mut [f64]) {
        let (n, dd) = (self.n, self.d);
        let hay = self.antes.iter().filter(|z| **z).count();
        if !self.hay {
            return;
        }
        for (a, l) in logit.iter_mut().enumerate().filter(|(a, _)| self.m[a * dd..(a + 1) * dd].iter().any(|x| *x != 0.0)) {
            let (ida, vuelta) = (&self.s[a * n * n..(a + 1) * n * n], &self.s[self.contrario[a] * n * n..]);
            for q in (0..n).filter(|&q| self.antes[q]) {
                if !(0..n).any(|j| j != q && !self.juntas[q * n + j] && ida[q * n + j].min(vuelta[j * n + q]) >= PASO) {
                    *l += self.averigua / (1.0 + self.hizo[a * n + q]) / hay as f64;
                }
            }
        }
    }

    /// Desde la línea `q`, para los dos lados de cada eje. Devuelve cuántas sinapsis cambiaron.
    fn ondear(&mut self, q: usize) -> u64 {
        let (n, dd, mut k) = (self.n, self.d, 0);
        for a in 0..self.contrario.len() {
            if self.m[a * dd..(a + 1) * dd].iter().all(|x| *x == 0.0) {
                continue;
            }
            let mut v = q;
            for _ in 0..self.onda {
                let (ida, vuelta) = (&self.s[(a * n + v) * n..(a * n + v + 1) * n], &self.s[self.contrario[a] * n * n..]);
                let (mut i, mut p) = (v, 0.0);
                for (j, y) in ida.iter().enumerate() {
                    let y = y.min(vuelta[j * n + v]);
                    if y > p && y >= PASO && j != v && !self.juntas[v * n + j] && !(modo() & 1 != 0 && self.otra_cosa(v, j)) {
                        (i, p) = (j, y);
                    }
                }
                if p < PASO {
                    break;
                }
                for e in (0..dd).filter(|e| self.m[a * dd + e] != 0.0) {
                    let d = 0.5 * self.eta * p * (self.m[a * dd + e] - (self.w[e * n + i] - self.w[e * n + v]));
                    self.w[e * n + i] += d;
                    self.w[e * n + v] -= d;
                    k += 2 * (d.abs() >= self.res) as u64;
                }
                {
                    let mut c = CUENTA.lock().unwrap();
                    let t = c.t;
                    c.filas.entry((t / 100, v as u16, i as u16)).or_insert((0, t)).0 += 1;
                }
                v = i;
            }
        }
        k
    }

    fn comparar(&mut self, x: &[f32], on: &[usize]) {
        let n = self.n;
        for (l, w) in self.lenta.iter_mut().zip(&self.w) {
            *l += self.lento * (w - *l);
        }
        self.efectos.clear();
        for e in (0..self.d).filter(|_| self.hay) {
            let (mut sabe, mut q) = (0.0, 0);
            for &l in on {
                if self.obedece[e * n + l] > sabe {
                    (sabe, q) = (self.obedece[e * n + l], l);
                }
            }
            if sabe <= 0.0 {
                continue;
            }
            let peso = self.visto[q] / (self.visto[q] + 5.0);
            if self.antes[q] {
                self.efectos.push((q, 0, peso));
                continue;
            }
            let movio = (0..n).filter(|&v| self.antes[v] && x[v] <= 0.0 && !self.juntas[q * n + v]).map(|v| (v, self.lenta[e * n + q] - self.lenta[e * n + v]));
            // de lo que se apagó, lo que más cerca estaba
            if let Some((v, d)) = movio.filter(|d| d.1 != 0.0).min_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) {
                self.efectos.push((v, 1 + 2 * e + (d > 0.0) as usize, peso));
            }
        }
    }

    /// Llegó una percepción después de hacer `acto`. Deja `lugar` y devuelve cuántas sinapsis cambiaron. `quieta`: solo aprende lo que es de
    /// todas las ramas, `s` y `juntas`.
    pub fn ver(&mut self, x: &[f32], acto: usize, aprende: bool, quieta: bool) -> f64 {
        let (n, dd) = (self.n, self.d);
        let (mut on, mut vino, mut ob, mut manda) =
            (std::mem::take(&mut self.on), std::mem::take(&mut self.vino), std::mem::take(&mut self.ob), std::mem::take(&mut self.manda));
        on.clear();
        on.extend((0..n).filter(|&i| x[i] > 0.0));
        if self.compara {
            self.comparar(x, &on);
        }
        if on.is_empty() {
            self.hay = false;
            self.lugar.fill(0.0);
            (self.on, self.vino, self.ob, self.manda) = (on, vino, ob, manda);
            return 0.0;
        }
        if aprende {
            CUENTA.lock().unwrap().t += 1;
        }
        let mut k = 0u64;
        let otras: Vec<bool> = if modo() & 4 != 0 && self.hay {
            (0..n * n).map(|z| { let (v, q) = (z / n, z % n); x[q] > 0.0 && !self.antes[q] && self.antes[v] && x[v] <= 0.0 && !self.juntas[q * n + v] && self.otra_cosa(v, q) }).collect()
        } else { Vec::new() };
        if aprende && self.hay {
            if self.averigua > 0.0 {
                for (h, z) in self.hizo[acto * n..(acto + 1) * n].iter_mut().zip(&self.antes) {
                    *h += *z as u8 as f64;
                }
            }
            vino.clear();
            vino.extend((0..n).filter(|&i| self.antes[i]));
            let s = &mut self.s[acto * n * n..(acto + 1) * n * n];
            let m = &self.m[acto * dd..(acto + 1) * dd];
            for &q in on.iter().filter(|&&q| !self.antes[q]) {
                let max = vino.iter().fold(f64::NEG_INFINITY, |a, v| a.max(s[v * n + q]));
                if !quieta {
                    self.ajeno[q] += self.lento * (1.0 - max - self.ajeno[q]);
                    self.cambia[q] += self.lento * (1.0 - self.cambia[q]);
                }
                ob.fill(0.0);
                for &v in &vino {
                    let anuncio = s[v * n + q];
                    for (i, y) in s[v * n..(v + 1) * n].iter_mut().enumerate() {
                        let d = -self.eta * *y + if i == q { self.eta } else { 0.0 };
                        if d.abs() >= self.res && (i == q || !self.juntas[q * n + i]) {
                            *y += d;
                            k += 1;
                        }
                    }
                    if quieta || x[v] > 0.0 || self.juntas[q * n + v] || !otras.is_empty() && otras[v * n + q] {
                        continue;
                    }
                    // la misma cosa, que pasó de v a q
                    for e in 0..dd {
                        let dif = self.w[e * n + q] - self.w[e * n + v];
                        ob[e] = m[e] * dif;
                        let d = 0.5 * self.eta * anuncio * (m[e] - dif) * if m[e] != 0.0 { 1.0 } else { 0.0 };
                        if self.fija {
                            continue;
                        }
                        self.w[e * n + q] += d;
                        self.w[e * n + v] -= d;
                        k += 2 * (d.abs() >= self.res) as u64;
                    }
                    // las dos líneas emparejan lo que saben de la cosa, tanto como ese paso estaba anunciado
                    let g = 0.5 * self.eta * anuncio;
                    let empareja = |x: &mut [f64]| {
                        let d = g * (x[v] - x[q]);
                        x[q] += d;
                        x[v] -= d;
                    };
                    empareja(&mut self.ajeno);
                    empareja(&mut self.cambia);
                    self.obedece.chunks_exact_mut(n).for_each(empareja);
                    self.visto[q] += 1.0;
                    self.visto[v] += 1.0;
                }
                for (e, o) in ob.iter().enumerate().filter(|_| !quieta) {
                    let p = &mut self.obedece[e * n + q];
                    *p += self.lento * (o - *p);
                }
            }
        }
        if aprende && !quieta && !self.fija && self.onda > 0 {
            for &q in &on {
                k += self.ondear(q);
            }
        }
        if aprende {
            for &a in &on {
                for &b in &on {
                    k += !self.juntas[a * n + b] as u64;
                    self.juntas[a * n + b] = true;
                }
            }
        }
        for (a, x) in self.antes.iter_mut().zip(x) {
            *a = *x > 0.0;
        }
        self.hay = true;
        // cada cosa es del eje al que más obedece, y en cada eje manda la más ajena de las suyas
        manda.fill((None, -1.0));
        for &q in &on {
            let a = self.ajeno[q] / self.cambia[q].max(1e-12);
            let (mut e, mut max) = (0, f64::NEG_INFINITY);
            for i in 0..dd {
                if self.obedece[i * n + q] > max {
                    (e, max) = (i, self.obedece[i * n + q]);
                }
            }
            if a > manda[e].1 {
                manda[e] = (Some(q), a);
            }
        }
        self.lugar.fill(0.0);
        for (e, (q, _)) in manda.iter().enumerate() {
            let Some(q) = *q else { continue };
            let x = self.w[e * n + q].clamp(-1.0, 1.0);
            let f = self.visto[q] / (self.visto[q] + 5.0);
            for (l, v) in self.lugar[3 * e..3 * e + 3].iter_mut().zip([(-x).max(0.0), 1.0 - x.abs(), x.max(0.0)]) {
                *l = f * (v - 1.0 / 3.0);
            }
        }
        (self.on, self.vino, self.ob, self.manda) = (on, vino, ob, manda);
        k as f64
    }
}
