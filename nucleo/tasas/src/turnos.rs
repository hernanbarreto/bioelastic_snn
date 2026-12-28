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
    /// Lo propio que ya cobró seguido acá no se pone en duda (turnos=nuevo).
    nuevo: bool,
    /// Lo que ve es lo normal de otra guardada: de eso se ocupan las ramas.
    pub conocida: bool,
    /// Lo propio, y después cada rama: cobró, perdió, y pérdidas seguidas.
    cuenta: Vec<(f64, f64, u32)>,
    ve: f64,
    bien: u32,
    mal: u32,
}

impl Turnos {
    pub fn nuevos(nf: usize, desde: usize, escala: f64, nuevo: bool) -> Self {
        Self { nf, desde, escala, nuevo, ..Self::default() }
    }

    pub fn olvidar(&mut self) {
        self.cuenta.fill((0.0, 0.0, 0));
        (self.activa, self.ve, self.bien, self.mal) = (None, 0.0, 0, 0);
    }

    pub fn no_busca(&mut self) {
        self.busca = false;
    }

    pub fn abrir(&mut self) {
        self.olvidar();
        self.busca = true;
    }

    /// `otro`: los pesos del actor de la que tiene el turno.
    pub fn actua(&mut self, w: &[f64], otro: Option<&[f64]>, phi: &[f64], logit: &mut [f64]) {
        let l = &phi[self.desde..];
        for e in l.chunks_exact(3) {
            self.ve = self.ve.max(e[0].max(e[2]) - e[0].min(e[1]).min(e[2]));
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
        if self.nuevo {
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
