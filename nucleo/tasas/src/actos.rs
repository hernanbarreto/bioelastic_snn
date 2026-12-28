//! ¿Mis actos hacen lo que espero? (`mundo/actos.py`): qué efecto tiene cada acto en cada lugar, y qué acto hace ahora lo que quiero.

use std::collections::VecDeque;

const VEINTE: usize = 20;
/// Cuántas veces lo más que llegó a parecerlo, y sobre cuántas memorias del marco se olvida eso.
const MARGEN: f64 = 5.0;

/// Una línea, el acto que hizo, su efecto, cuánto se conoce la línea; y por intención, cuánto lo explica y cuánto suele explicar lo suyo.
type Paso = (usize, usize, usize, f64, Vec<[f64; 2]>);

/// El último cambio, mientras no se confirma: cómo estaba, cuánto mejor se explica lo de después si nada cambió, qué asignación fue, y con cuánto.
type Prueba = (Vec<usize>, f64, usize, f64);

#[derive(Clone)]
pub struct Actos {
    n: usize,
    /// Efectos que distingue: ninguno, y atrás y adelante en cada eje.
    efectos: usize,
    /// La lentitud del marco.
    lento: f64,
    /// Qué acto se hace para cada intención.
    pub mapa: Vec<usize>,
    /// El último que hizo.
    pub hizo: usize,
    /// Lo que podría haber pasado: el acto de la intención i hace ahora lo de otras[q][i]. Las que cambian menos actos, primero.
    otras: Vec<Vec<usize>>,
    /// Con cada intención, la frecuencia de cada efecto: en total, y en cada línea.
    f: Vec<f64>,
    vistos: Vec<f64>,
    /// Los veinte últimos, que todavía no aprendió: más atrás estaría comparando con lo que aprendió del cambio.
    ultimos: VecDeque<Paso>,
    total: f64,
    /// Cuánto le sirvió saber qué acto hacía para anticipar lo que vio, en logaritmos. Antes de eso no espera nada de ellos.
    sirve: f64,
    sabe: bool,
    /// Lo más que llegó cada asignación estando en lo suyo, por tramos de veinte; los últimos once todavía no cuentan.
    marca: Vec<f64>,
    tramo: Vec<f64>,
    tramos: VecDeque<Vec<f64>>,
    k: usize,
    contados: u32,
    prueba: Option<Prueba>,
    /// Las coordenadas que había al hacerlo.
    pub w_antes: Vec<f64>,
}

impl Actos {
    pub fn nuevo(n: usize, ejes: usize, lineas: usize, lento: f64) -> Self {
        let c = 1 + 2 * ejes;
        let mut otras: Vec<Vec<usize>> = vec![vec![]];
        for _ in 0..n {
            otras = otras.iter().flat_map(|p| (0..n).filter(|j| !p.contains(j)).map(|j| [&p[..], &[j]].concat()).collect::<Vec<_>>()).collect();
        }
        let cambia = |p: &Vec<usize>| p.iter().enumerate().filter(|(i, j)| i != *j).count();
        otras.retain(|p| cambia(p) > 0);
        otras.sort_by_key(cambia);
        let q = otras.len();
        Self {
            n,
            efectos: c,
            lento,
            mapa: (0..n).collect(),
            hizo: 0,
            otras,
            f: vec![0.0; (1 + lineas) * n * c],
            vistos: vec![0.0; (1 + lineas) * n],
            ultimos: VecDeque::new(),
            total: 0.0,
            sirve: 0.0,
            sabe: false,
            marca: vec![0.0; q],
            tramo: vec![0.0; q],
            tramos: VecDeque::new(),
            k: 0,
            contados: 0,
            prueba: None,
            w_antes: Vec::new(),
        }
    }

    /// Con qué probabilidad la intención i tiene el efecto c estando en la línea v: lo visto ahí, y mientras es poco, lo visto en todas.
    fn p(&self, v: usize, i: usize, c: usize) -> f64 {
        let (n, e) = (self.n, self.efectos);
        let mut p = 1.0 / e as f64;
        for (q, previo) in [(i, e as f64), ((1 + v) * n + i, 1.0)] {
            let m = self.vistos[q].min(1.0 / self.lento);
            p = (m * self.f[q * e + c] + previo * p) / (m + previo);
        }
        p
    }

    fn de_nuevo(&mut self) {
        self.tramo.fill(0.0);
        self.tramos.clear();
        self.k = 0;
    }

    /// ¿El último cambio está a prueba?
    pub fn a_prueba(&self) -> bool {
        self.prueba.is_some()
    }

    /// Lo que se guarda no puede ser lo que está a prueba: los actos y las coordenadas de antes.
    pub fn firme(&self) -> Option<(&[usize], &[f64])> {
        self.prueba.as_ref().map(|p| (&p.0[..], &self.w_antes[..]))
    }

    fn intencion(mapa: &[usize], acto: usize) -> usize {
        mapa.iter().position(|a| *a == acto).unwrap()
    }

    /// El acto, estando en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, v: usize, acto: usize, c: usize, peso: f64) -> bool {
        let i = Self::intencion(&self.mapa, acto);
        let cada: Vec<[f64; 2]> =
            (0..self.n).map(|j| [self.p(v, j, c).ln(), (0..self.efectos).map(|x| self.p(v, j, x)).fold(0.0, |s, p| s + p * p.ln())]).collect();
        if !self.sabe {
            let media = cada.iter().fold(0.0, |s, x| s + x[0].exp());
            self.sirve = (self.sirve + peso * (cada[i][0] - (media / self.n as f64).ln())).max(0.0);
            self.sabe = self.sirve > (VEINTE as f64 * self.total.max(1.0)).ln();
        }
        self.ultimos.push_back((v, acto, c, peso, cada));
        if self.ultimos.len() > VEINTE {
            self.aprende();
        }
        if self.prueba.is_some() {
            return self.confirma(i);
        }
        let s: Vec<([f64; 2], usize)> = (0..self.otras.len()).map(|q| self.explica(q)).collect();
        for (t, s) in self.tramo.iter_mut().zip(&s) {
            *t = t.max(s.0[0]);
        }
        self.k += self.sabe as usize;
        if self.k >= VEINTE {
            self.k = 0;
            self.tramos.push_back(std::mem::replace(&mut self.tramo, s.iter().map(|s| s.0[0]).collect()));
            if self.tramos.len() > 11 {
                let olvido = (-(VEINTE as f64) * self.lento / MARGEN).exp();
                for (m, t) in self.marca.iter_mut().zip(self.tramos.pop_front().unwrap()) {
                    *m = (*m * olvido).max(t);
                }
                self.contados += 1;
            }
        }
        self.contados >= 10 && self.reasigna(&s)
    }

    /// El final de los veinte que más dice que pasó la asignación q: cuánto mejor lo explica, cuánto peor que lo que explica lo suyo, y cuántos son.
    fn explica(&self, q: usize) -> ([f64; 2], usize) {
        let (mut x, mut mejor) = ([0.0; 2], ([0.0; 2], 0));
        for (k, (_, acto, _, peso, cada)) in self.ultimos.iter().rev().enumerate() {
            let i = Self::intencion(&self.mapa, *acto);
            let j = self.otras[q][i];
            x = [x[0] + peso * (cada[j][0] - cada[i][0]), x[1] + peso * (cada[j][1] - cada[j][0])];
            if x[0] > mejor.0[0] {
                mejor = (x, k + 1);
            }
        }
        mejor
    }

    /// Cuánto mejor se explican los n últimos si cada acto puede hacer cualquier cosa, también lo mismo que otro, que con esa asignación.
    fn sobra(&self, mapa: &[usize], n: usize) -> f64 {
        let mut suma = vec![0.0; self.n * self.n];
        for (_, acto, _, peso, cada) in self.ultimos.iter().skip(self.ultimos.len() - n) {
            for j in 0..self.n {
                suma[acto * self.n + j] += peso * cada[j][0];
            }
        }
        mapa.iter().enumerate().fold(0.0, |s, (i, a)| {
            let de = &suma[a * self.n..(a + 1) * self.n];
            s + (de.iter().copied().fold(f64::NEG_INFINITY, f64::max) - de[i])
        })
    }

    fn aprende(&mut self) {
        let (v, acto, c, _, _) = self.ultimos.pop_front().unwrap();
        let i = Self::intencion(&self.mapa, acto);
        self.total += 1.0;
        for q in [i, (1 + v) * self.n + i] {
            self.vistos[q] += 1.0;
            let r = self.lento.max(1.0 / self.vistos[q]);
            for (k, f) in self.f[q * self.efectos..(q + 1) * self.efectos].iter_mut().enumerate() {
                *f += r * ((k == c) as u8 as f64 - *f);
            }
        }
    }

    /// Si otra asignación explica mucho mejor lo que ve que la de siempre, cinco veces más que lo que llegó a parecerlo estando en lo suyo, y tan bien
    /// como explicaba lo suyo, cada cosa se hace con el acto que ahora la hace. Si lo que pasa es que un acto dejó de servir, no hay qué cambiar.
    fn reasigna(&mut self, s: &[([f64; 2], usize)]) -> bool {
        let q = (1..s.len()).fold(0, |b, q| if s[q].0[0] > s[b].0[0] + 1e-9 { q } else { b });
        let ([x, raro], n) = s[q];
        let duda = (VEINTE as f64).ln();
        if x <= (VEINTE as f64 * self.total).ln().max(MARGEN * self.marca[q]) || raro >= duda {
            return false;
        }
        let mut mapa = self.mapa.clone();
        for (b, &j) in self.otras[q].iter().enumerate() {
            mapa[j] = self.mapa[b];
        }
        if self.sobra(&mapa, n) > duda {
            return false;
        }
        while self.ultimos.len() > n {
            self.aprende(); // lo de antes del cambio ya no hace falta para comparar
        }
        self.prueba = Some((std::mem::replace(&mut self.mapa, mapa), 0.0, q, x));
        self.de_nuevo();
        true
    }

    /// El cambio es una prueba. Lo que vio de cada acto desde que cambió sigue contando.
    fn confirma(&mut self, i: usize) -> bool {
        let (_, acto, _, peso, cada) = self.ultimos.back().unwrap();
        let (antes, x, q, s) = self.prueba.as_mut().unwrap();
        *x += peso * (cada[Self::intencion(antes, *acto)][0] - cada[i][0]);
        let (x, q, s) = (*x, *q, *s);
        let (duda, alarma) = ((VEINTE as f64).ln(), (VEINTE as f64 * self.total).ln());
        if x > duda || self.sobra(&self.mapa, self.ultimos.len()) > alarma {
            if x > duda {
                self.marca[q] = self.marca[q].max(s); // lo de antes explica lo que ve: la engañó
            }
            self.mapa = self.prueba.take().unwrap().0;
            self.de_nuevo();
            return true;
        }
        if x < -alarma {
            self.prueba = None;
        }
        false
    }

    /// Se abre una rama que usaba otra asignación: lo que venía midiendo era con la otra.
    pub fn abrir(&mut self, mapa: &[usize]) {
        if self.mapa != mapa {
            self.mapa.copy_from_slice(mapa);
            self.prueba = None;
            self.ultimos.clear();
            self.de_nuevo();
        }
    }
}
