//! Probar por turnos lo que ya sabe (`mundo/turnos.py`).

pub const SEGUIDAS: u32 = 5;

#[derive(Clone, Default)]
pub struct Turnos {
    /// Columnas del actor, la primera del marco y cuánto pesa el marco.
    pub nf: usize,
    pub desde: usize,
    pub escala: f64,
    /// La rama que tiene el turno; ninguna, lo propio.
    pub activa: Option<usize>,
    busca: bool,
    probada: bool,
    /// Opinar: en cada paso, cuánto más que el azar habría hecho cada experiencia lo que se hizo; el resultado le da o le quita la razón.
    pub opina: f64,
    /// Lo que se le anotó en este intento y la razón que lleva: lo propio, y después cada rama.
    dicho: Vec<f64>,
    razon: Vec<f64>,
    dichos: f64,
    pub nada: bool,
    /// Lo que ve es lo normal de otra guardada: de eso se ocupan las ramas.
    pub conocida: bool,
    /// Lo propio, y después cada rama: cobró, perdió, y pérdidas seguidas.
    cuenta: Vec<(f64, f64, u32)>,
    ve: f64,
    bien: u32,
    mal: u32,
}

impl Turnos {
    pub fn nuevos(nf: usize, desde: usize, escala: f64) -> Self {
        Self { nf, desde, escala, probada: std::env::var("PROBADA").is_ok(), opina: std::env::var("OPINA").map_or(0.0, |x| x.parse().unwrap()), ..Self::default() }
    }

    pub fn olvidar(&mut self) {
        self.dicho.fill(0.0);
        self.razon.fill(0.0);
        (self.dichos, self.nada) = (0.0, false);
        self.cuenta.fill((0.0, 0.0, 0));
        (self.activa, self.ve, self.bien, self.mal) = (None, 0.0, 0, 0);
    }

    pub fn abrir(&mut self) {
        self.olvidar();
        self.busca = true;
    }

    /// Lo que habría hecho cada una, leyendo el marco sola, contra lo que se hizo.
    pub fn opinar<'a>(&mut self, a: usize, phi: &[f64], t: f64, w: &[f64], ramas: impl Iterator<Item = (usize, &'a [f64])>, n: usize) {
        self.dicho.resize(n + 1, 0.0);
        self.razon.resize(n + 1, 0.0);
        if !self.busca {
            return;
        }
        let l = &phi[self.desde..];
        let (nf, desde) = (self.nf, self.desde);
        let dice = |q: &[f64]| {
            let z: Vec<f64> = q.chunks_exact(nf).map(|f| l.iter().zip(&f[desde..]).map(|(x, b)| x * b).sum::<f64>() / t).collect();
            let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = z.iter().map(|x| (x - m).exp()).sum();
            (((z[a] - m).exp() / s).ln() + (z.len() as f64).ln()).max(-2.0)
        };
        self.dicho[0] += dice(w);
        for (i, q) in ramas {
            self.dicho[i + 1] += dice(q);
        }
        self.dichos += 1.0;
    }

    fn resultado_opina<'a>(&mut self, cobro: bool, w: &mut [f64], ramas: impl Iterator<Item = usize>, pesos: impl Fn(usize) -> &'a [f64], n: usize) -> f64 {
        self.dicho.resize(n + 1, 0.0);
        self.razon.resize(n + 1, 0.0);
        let v = (self.ve / self.escala).min(1.0) * self.opina / self.dichos.max(1.0) * if cobro { 1.0 } else { -1.0 };
        self.ve = 0.0;
        for (r, d) in self.razon.iter_mut().zip(self.dicho.iter_mut()) {
            *r += v * *d;
            *d = 0.0;
        }
        self.dichos = 0.0;
        if !self.busca || self.conocida && self.activa.is_none() && !self.nada {
            return 0.0;
        }
        let ramas: Vec<usize> = ramas.collect();
        if ramas.is_empty() {
            return 0.0;
        }
        let (mut mejor, mut valor) = (None, self.razon[0]);
        for i in ramas {
            if self.razon[i + 1] > valor {
                (mejor, valor) = (Some(i), self.razon[i + 1]);
            }
        }
        // ninguna hace falta que sea: actuar sin nada de esto vale 0
        self.nada = valor < 0.0;
        self.activa = if self.nada { None } else { mejor };
        if valor.abs() < 3.0 {
            return 0.0;
        }
        self.busca = false;
        let nada = std::mem::take(&mut self.nada);
        let Some(i) = self.activa.take().filter(|_| !nada) else {
            if nada {
                for f in w.chunks_exact_mut(self.nf) {
                    f[self.desde..].fill(0.0);
                }
                return (w.len() / self.nf * (self.nf - self.desde)) as f64;
            }
            return 0.0;
        };
        for (f, q) in w.chunks_exact_mut(self.nf).zip(pesos(i).chunks_exact(self.nf)) {
            f[self.desde..].copy_from_slice(&q[self.desde..]);
        }
        (w.len() / self.nf * (self.nf - self.desde)) as f64
    }

    /// `otro`: los pesos del actor de la que tiene el turno.
    pub fn actua(&mut self, w: &[f64], otro: Option<&[f64]>, phi: &[f64], logit: &mut [f64]) {
        let l = &phi[self.desde..];
        for e in l.chunks_exact(3) {
            self.ve = self.ve.max(e[0].max(e[2]) - e[0].min(e[1]).min(e[2]));
        }
        if self.nada {
            for (z, f) in logit.iter_mut().zip(w.chunks_exact(self.nf)) {
                *z -= l.iter().zip(&f[self.desde..]).map(|(x, c)| x * c).sum::<f64>();
            }
            return;
        }
        let Some(q) = otro else { return };
        for ((z, f), q) in logit.iter_mut().zip(w.chunks_exact(self.nf)).zip(q.chunks_exact(self.nf)) {
            let mut s = 0.0;
            for ((x, b), c) in l.iter().zip(&q[self.desde..]).zip(&f[self.desde..]) {
                s += x * (b - c);
            }
            *z += s;
        }
    }

    /// Cobró o perdió. `pierde`: viene perdiendo más de lo que cobra. `ramas`: las guardadas menos la abierta. Devuelve cuántas sinapsis cambió.
    pub fn resultado<'a>(&mut self, cobro: bool, pierde: bool, w: &mut [f64], ramas: impl Iterator<Item = usize>, pesos: impl Fn(usize) -> &'a [f64], n: usize) -> f64 {
        if self.opina > 0.0 {
            return self.resultado_opina(cobro, w, ramas, pesos, n);
        }
        self.cuenta.resize(n + 1, (0.0, 0.0, 0));
        let v = (self.ve / self.escala).min(1.0);
        self.ve = 0.0;
        let i = self.activa.map_or(0, |i| i + 1);
        let c = &mut self.cuenta[i];
        if cobro {
            (c.0, c.2) = (c.0 + v, 0);
            (self.bien, self.mal) = (self.bien + 1, 0);
        } else {
            (c.1, c.2) = (c.1 + v, c.2 + (v > 0.5) as u32);
            (self.bien, self.mal) = (0, self.mal + 1);
        }
        let del_marco = (w.len() / self.nf * (self.nf - self.desde)) as f64;
        let mut cambio = 0.0;
        if let (Some(a), true) = (self.activa, self.bien >= SEGUIDAS) {
            for (f, q) in w.chunks_exact_mut(self.nf).zip(pesos(a).chunks_exact(self.nf)) {
                f[self.desde..].copy_from_slice(&q[self.desde..]);
            }
            self.cuenta[0] = self.cuenta[i];
            self.activa = None;
            cambio = del_marco;
        }
        if self.probada {
            // lo propio que ya cobró seguido acá sirve: si después pierde, es que se puso difícil
            self.busca &= self.bien < SEGUIDAS;
        } else {
            self.busca |= self.bien >= SEGUIDAS;
        }
        let mut ramas = ramas.peekable();
        if cobro || !self.busca || self.conocida && self.activa.is_none() || !(pierde || self.mal >= 2) || ramas.peek().is_none() {
            return cambio;
        }
        let (mut mejor, mut valor) = (None, -1.0);
        for r in [None].into_iter().chain(ramas.map(Some)) {
            let c = self.cuenta[r.map_or(0, |i| i + 1)];
            let x = (1.0 + c.0) / (2.0 + c.0 + c.1);
            if c.2 < SEGUIDAS && x > valor {
                (mejor, valor) = (r, x);
            }
        }
        if valor < 0.0 {
            // ninguna sirve, tampoco la que traía
            for f in w.chunks_exact_mut(self.nf) {
                f[self.desde..].fill(0.0);
            }
            self.busca = false;
            cambio = del_marco;
        }
        self.activa = mejor;
        cambio
    }
}
