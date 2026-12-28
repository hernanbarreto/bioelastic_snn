//! El marco propio con cualquier cantidad de ejes (`mundo/marco.py`): dónde está lo que importa, según el efecto de los propios actos.

#[derive(Clone)]
pub struct Ejes {
    n: usize,
    eta: f64,
    lento: f64,
    res: f64,
    /// Lo que cada acto empuja en cada eje (acto x eje).
    m: Vec<f64>,
    d: usize,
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
    /// Prototipo: la primera vez aprende de una, y después promedia, sin bajar de `eta`. `veces`: por acto y línea de la que sale.
    cuenta: bool,
    medio: f64,
    onda: usize,
    /// Prototipos: el salto que sigue a un cobro o un golpe no es efecto del acto; lo que no ubica, no lo actúa con su hábito.
    pub corte: bool,
    pub salto: bool,
    /// Prototipo: 1, la onda solo sigue lo que se deshace con el acto contrario; 2, también la coordenada aprende solo de eso.
    deshace: u8,
    contrario: Vec<usize>,
    pub suelta: u8,
    veces: Vec<f64>,
    pub lugar: Vec<f64>,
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
        let v = vec![0.0; n];
        Ok(Self {
            n,
            eta,
            lento,
            res,
            m,
            d,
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
            cuenta: std::env::var("MARCO_CUENTA").is_ok(),
            medio: std::env::var("MARCO_MEDIO").map_or(5.0, |x| x.parse().unwrap()),
            salto: false,
            deshace: std::env::var("MARCO_DESHACE").map_or(0, |x| x.parse().unwrap()),
            contrario: {
                let mut c: Vec<usize> = (0..n_actos).collect();
                for [a, b] in ejes {
                    (c[*a], c[*b]) = (*b, *a);
                }
                c
            },
            corte: std::env::var("MARCO_CORTE").is_ok(),
            suelta: std::env::var("MARCO_SUELTA").map_or(0, |x| x.parse().unwrap()),
            onda: std::env::var("MARCO_ONDA").map_or(0, |x| x.parse().unwrap()),
            veces: vec![0.0; n_actos * n],
            lugar: vec![0.0; 3 * d],
            on: Vec::with_capacity(n),
            vino: Vec::with_capacity(n),
            ob: vec![0.0; d],
            manda: vec![(None, -1.0); d],
        })
    }

    /// Lo que cada rama guarda si las coordenadas no son comunes (marco_rama). `s` y `juntas` son de todas.
    pub fn de_cada_situacion(&mut self) -> [&mut [f64]; 5] {
        [&mut self.w, &mut self.visto, &mut self.ajeno, &mut self.cambia, &mut self.obedece]
    }

    /// Diagnóstico: de `desde` en adelante, lo que otra ya sabe de esas líneas. Lo de las demás no se toca.
    pub fn traer(&mut self, otra: &Self, desde: usize) {
        let n = self.n;
        for (a, b) in self.s.chunks_exact_mut(n).zip(otra.s.chunks_exact(n)).enumerate().filter(|(i, _)| i % n >= desde).map(|(_, x)| x) {
            a[desde..].copy_from_slice(&b[desde..]);
        }
        for (a, b) in self.juntas.chunks_exact_mut(n).zip(otra.juntas.chunks_exact(n)).skip(desde) {
            a[desde..].copy_from_slice(&b[desde..]);
        }
        self.hay = false;
    }

    /// Qué líneas son lugares de una misma cosa se ve de nuevo (`separa` de ramas.rs).
    pub fn otra_situacion(&mut self) {
        self.juntas.fill(false);
        self.hay = false;
    }

    /// Lo que se vio antes no se compara con lo que viene (al despertar).
    pub fn olvidar_paso(&mut self) {
        self.hay = false;
    }

    /// Cuánto sabe ubicar de lo que ve, de 0 a 1.
    pub fn ubica(&self) -> f64 {
        let (s, k) = (0..self.n).filter(|&q| self.antes[q]).fold((0.0, 0.0), |(s, k), q| (s + self.visto[q] / (self.visto[q] + 5.0), k + 1.0));
        if k > 0.0 { s / k } else { 1.0 }
    }

    /// Llegó una percepción después de hacer `acto`. Deja `lugar` y devuelve cuántas sinapsis cambiaron. `quieta`: solo aprende lo que es de
    /// todas las ramas, `s` y `juntas`.
    pub fn ver(&mut self, x: &[f32], acto: usize, aprende: bool, quieta: bool) -> f64 {
        let (n, dd) = (self.n, self.d);
        let (mut on, mut vino, mut ob, mut manda) =
            (std::mem::take(&mut self.on), std::mem::take(&mut self.vino), std::mem::take(&mut self.ob), std::mem::take(&mut self.manda));
        on.clear();
        on.extend((0..n).filter(|&i| x[i] > 0.0));
        if on.is_empty() {
            self.hay = false;
            self.lugar.fill(0.0);
            (self.on, self.vino, self.ob, self.manda) = (on, vino, ob, manda);
            return 0.0;
        }
        let mut k = 0u64;
        if aprende && self.hay {
            vino.clear();
            vino.extend((0..n).filter(|&i| self.antes[i]));
            let otro = self.contrario[acto];
            let vuelve: Vec<f64> = if self.deshace == 2 && otro != acto { on.iter().flat_map(|q| vino.iter().map(move |v| (q, v))).map(|(q, v)| self.s[otro * n * n + q * n + v]).collect() } else { Vec::new() };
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
                    let c = &mut self.veces[acto * n + v];
                    *c += 1.0;
                    let eta = if self.cuenta { self.eta.max(1.0 / *c) } else { self.eta };
                    let anuncio = if self.cuenta { s[v * n + q] + eta * (1.0 - s[v * n + q]) } else { s[v * n + q] };
                    for (i, y) in s[v * n..(v + 1) * n].iter_mut().enumerate() {
                        let d = -eta * *y + if i == q { eta } else { 0.0 };
                        if d.abs() >= self.res && (i == q || !self.juntas[q * n + i]) {
                            *y += d;
                            k += 1;
                        }
                    }
                    if quieta || x[v] > 0.0 || self.juntas[q * n + v] {
                        continue;
                    }
                    let anuncio = if vuelve.is_empty() { anuncio } else { anuncio.min(vuelve[on.iter().position(|x| *x == q).unwrap() * vino.len() + vino.iter().position(|x| *x == v).unwrap()]) };
                    // la misma cosa, que pasó de v a q
                    for e in 0..dd {
                        let dif = self.w[e * n + q] - self.w[e * n + v];
                        ob[e] = m[e] * dif;
                        let d = 0.5 * eta * anuncio * (m[e] - dif) * if m[e] != 0.0 { 1.0 } else { 0.0 };
                        if self.fija || self.salto {
                            continue;
                        }
                        self.w[e * n + q] += d;
                        self.w[e * n + v] -= d;
                        k += 2 * (d.abs() >= self.res) as u64;
                    }
                    // las dos líneas emparejan lo que saben de la cosa, tanto como ese paso estaba anunciado
                    let g = 0.5 * eta * anuncio;
                    let empareja = |x: &mut [f64]| {
                        let d = g * (x[v] - x[q]);
                        x[q] += d;
                        x[v] -= d;
                    };
                    empareja(&mut self.ajeno);
                    empareja(&mut self.cambia);
                    self.obedece.chunks_exact_mut(n).for_each(empareja);
                    if !self.salto {
                        self.visto[q] += 1.0;
                        self.visto[v] += 1.0;
                    }
                }
                for (e, o) in ob.iter().enumerate().filter(|_| !quieta) {
                    let p = &mut self.obedece[e * n + q];
                    *p += self.lento * (o - *p);
                }
            }
        }
        if aprende && !quieta && !self.fija && self.onda > 0 {
            for &q in &on {
                for a in 0..self.m.len() / dd {
                    if self.m[a * dd..(a + 1) * dd].iter().all(|x| *x == 0.0) {
                        continue;
                    }
                    let mut v = q;
                    for _ in 0..self.onda {
                        let f = &self.s[a * n * n + v * n..a * n * n + (v + 1) * n];
                        let (mut i, mut p) = (v, 0.0);
                        for (j, y) in f.iter().enumerate() {
                            let y = if self.deshace > 0 { y.min(self.s[self.contrario[a] * n * n + j * n + v]) } else { *y };
                            if j != v && !self.juntas[v * n + j] && y > p {
                                (i, p) = (j, y);
                            }
                        }
                        if p < if self.deshace > 0 { 0.25 } else { 0.5 } {
                            break;
                        }
                        for e in 0..dd {
                            let m = self.m[a * dd + e];
                            if m != 0.0 {
                                let d = 0.5 * self.eta * p * (m - (self.w[e * n + i] - self.w[e * n + v]));
                                self.w[e * n + i] += d;
                                self.w[e * n + v] -= d;
                                k += 2 * (d.abs() >= self.res) as u64;
                            }
                        }
                        v = i;
                    }
                }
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
        self.salto = false;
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
            let f = self.visto[q] / (self.visto[q] + self.medio);
            for (l, v) in self.lugar[3 * e..3 * e + 3].iter_mut().zip([(-x).max(0.0), 1.0 - x.abs(), x.max(0.0)]) {
                *l = f * (v - 1.0 / 3.0);
            }
        }
        (self.on, self.vino, self.ob, self.manda) = (on, vino, ob, manda);
        k as f64
    }
}
