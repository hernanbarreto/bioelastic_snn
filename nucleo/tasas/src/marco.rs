//! El marco propio con cualquier cantidad de ejes (`mundo/marco.py`): dónde está lo que importa, según el efecto de los propios actos.

/// Lo menos que se tiene que anunciar un paso, ida y vuelta, para que la onda pase.
const PASO: f64 = 0.25;

#[derive(Clone)]
pub struct Ejes {
    n: usize,
    eta: f64,
    lento: f64,
    res: f64,
    /// Lo que cada acto empuja en cada eje (acto x eje).
    m: Vec<f64>,
    d: usize,
    /// El acto que deshace cada uno.
    contrario: Vec<usize>,
    /// Hasta cuántas líneas sigue la onda; 0, no hay.
    pub onda: usize,
    encaja: u8,
    entera: f64,
    /// Averiguar: cuánto empuja a hacer, frente a una línea, el acto del que todavía no sabe a dónde lleva; y cuántas veces lo hizo ahí (acto x línea).
    averigua: f64,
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
            averigua: std::env::var("AVERIGUA").map_or(0.0, |x| x.parse().unwrap()),
            hizo: vec![0.0; n_actos * n],
            entera: std::env::var("ENTERA").map_or(0.0, |x| x.parse().unwrap()),
            encaja: std::env::var("ENCAJA").map_or(0, |x| x.parse().unwrap()),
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

    /// Desde la línea `q`, para los dos lados de cada eje. Devuelve cuántas sinapsis cambiaron.
    fn ondear(&mut self, q: usize) -> u64 {
        let (n, dd, mut k) = (self.n, self.d, 0);
        let centro = std::env::var("CENTRO").map_or(0.0, |x| x.parse::<f64>().unwrap());
        if self.entera > 0.0 || centro > 0.0 {
            // la fila entera a la vez: cada línea a un paso de la que sigue, sin mover el centro de todas
            for e in 0..dd {
                let mut fila = vec![(q, 0.0)];
                for a in (0..self.contrario.len()).filter(|a| self.m[a * dd + e] != 0.0) {
                    let (mut v, mut x) = (q, 0.0);
                    loop {
                        let (mut i, mut p) = (v, 0.0);
                        for j in (0..n).filter(|&j| j != v && !self.juntas[v * n + j]) {
                            let y = self.s[(a * n + v) * n + j].min(self.s[(self.contrario[a] * n + j) * n + v]);
                            if y > p {
                                (i, p) = (j, y);
                            }
                        }
                        if p < PASO || fila.iter().any(|f| f.0 == i) {
                            break;
                        }
                        x += self.m[a * dd + e];
                        fila.push((i, x));
                        v = i;
                    }
                }
                let c = fila.iter().map(|(i, x)| self.w[e * n + i] - x).sum::<f64>() / fila.len() as f64;
                let (a, b) = fila.iter().fold((0.0f64, 0.0f64), |(a, b), f| (a.min(f.1), b.max(f.1)));
                if self.entera == 0.0 {
                    // solo corre la fila, y no su forma: el cero, a la misma distancia de cada punta
                    let ya = fila.iter().map(|(i, _)| self.w[e * n + i]).sum::<f64>() / fila.len() as f64;
                    let va = fila.iter().map(|f| f.1).sum::<f64>() / fila.len() as f64 - (a + b) / 2.0;
                    let d = centro * (va - ya);
                    for (i, _) in &fila {
                        self.w[e * n + i] += d;
                        k += (d.abs() >= self.res) as u64;
                    }
                    continue;
                }
                let (c, r) = if centro > 0.0 { (-(a + b) / 2.0, centro) } else { (c, self.entera) };
                for (i, x) in fila {
                    let d = r * (c + x - self.w[e * n + i]);
                    self.w[e * n + i] += d;
                    k += (d.abs() >= self.res) as u64;
                }
            }
            if self.entera > 0.0 {
                return k;
            }
        }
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
                    if y > p && j != v && !self.juntas[v * n + j] {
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
                v = i;
            }
        }
        k
    }

    /// Lo que falta averiguar de lo que tiene enfrente, por acto: baja con cada vez que lo hizo ahí y termina al saber a dónde lleva.
    pub fn averiguar(&self, logit: &mut [f64]) {
        let (n, dd) = (self.n, self.d);
        let hay = (0..n).filter(|&q| self.antes[q]).count();
        if self.averigua == 0.0 || !self.hay || hay == 0 {
            return;
        }
        for (a, l) in logit.iter_mut().enumerate().filter(|(a, _)| self.m[a * dd..(a + 1) * dd].iter().any(|x| *x != 0.0)) {
            for q in (0..n).filter(|&q| self.antes[q]) {
                let sabe = (0..n).any(|j| j != q && !self.juntas[q * n + j] && self.s[(a * n + q) * n + j].min(self.s[(self.contrario[a] * n + j) * n + q]) >= PASO);
                if !sabe {
                    *l += self.averigua / (1.0 + self.hizo[a * n + q]) / hay as f64;
                }
            }
        }
    }

    /// Cuánto encaja la coordenada de una línea con las de sus vecinas: 1 si están a un paso, 0 si no conoce ninguna o no se separó de ellas.
    fn encaje(&self, e: usize, q: usize) -> f64 {
        let (n, dd, mut peor, mut hay) = (self.n, self.d, 0.0f64, false);
        for a in (0..self.contrario.len()).filter(|a| self.m[a * dd + e] != 0.0) {
            let (mut i, mut p) = (q, 0.0);
            for j in (0..n).filter(|&j| j != q && !self.juntas[q * n + j]) {
                let y = self.s[(a * n + q) * n + j].min(self.s[(self.contrario[a] * n + j) * n + q]);
                if y > p {
                    (i, p) = (j, y);
                }
            }
            if p >= PASO {
                hay = true;
                peor = peor.max((self.m[a * dd + e] - (self.w[e * n + i] - self.w[e * n + q])).abs());
            }
        }
        if hay { (1.0 - peor).max(0.0) } else { 0.0 }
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
        if aprende && self.hay && self.averigua > 0.0 {
            for v in 0..n {
                self.hizo[acto * n + v] += self.antes[v] as u8 as f64;
            }
        }
        if aprende && self.hay {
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
                    if quieta || x[v] > 0.0 || self.juntas[q * n + v] {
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
            let f = match self.encaja {
                0 => self.visto[q] / (self.visto[q] + 5.0),
                1 => self.encaje(e, q),
                _ => self.visto[q] / (self.visto[q] + 5.0) * self.encaje(e, q),
            };
            for (l, v) in self.lugar[3 * e..3 * e + 3].iter_mut().zip([(-x).max(0.0), 1.0 - x.abs(), x.max(0.0)]) {
                *l = f * (v - 1.0 / 3.0);
            }
        }
        (self.on, self.vino, self.ob, self.manda) = (on, vino, ob, manda);
        k as f64
    }
}
