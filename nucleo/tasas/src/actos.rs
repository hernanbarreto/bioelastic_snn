//! ¿Mis actos hacen lo que espero? (`mundo/actos.py`): qué efecto tiene cada acto en cada lugar, y qué acto hace ahora lo que quiero.

use std::collections::VecDeque;

const VEINTE: usize = 20;

/// De qué lugar, con qué intención, qué efecto; y para cada asignación, cuánto mejor lo explica, y cuánto peor que lo que explica lo suyo.
type Paso = (usize, usize, usize, Vec<[f64; 2]>);

#[derive(Clone)]
pub struct Actos {
    n: usize,
    /// Efectos que distingue: ninguno, y atrás y adelante en cada eje.
    efectos: usize,
    /// La lentitud del marco.
    lento: f64,
    /// Qué acto se hace para cada intención.
    pub mapa: Vec<usize>,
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
    /// El último cambio, mientras no se confirma: cómo estaba, y cuánto mejor, y cuánto peor que lo suyo, se explica lo que vio después si nada
    /// hubiera cambiado; y qué asignación la llevó a cambiar, con cuánto: si se desmiente, es lo que tiene que superar la próxima.
    prueba: Option<(Vec<usize>, [f64; 2], usize, f64)>,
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
        self.ultimos.clear();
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

    /// La intención i, estando en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, v: usize, i: usize, c: usize, peso: f64) -> bool {
        // para cada intención: cuánto explica lo que vio, y cuánto suele explicar lo suyo
        let cada: Vec<[f64; 2]> = (0..self.n)
            .map(|j| [self.p(v, j, c).ln(), (0..self.efectos).map(|x| self.p(v, j, x)).map(|p| p * p.ln()).sum()])
            .collect();
        let explica = |j: usize| [peso * (cada[j][0] - cada[i][0]), peso * (cada[j][1] - cada[j][0])];
        if let Some((antes, x, q, s)) = self.prueba.as_mut() {
            // el cambio es una prueba: si con el acto nuevo ve lo que ese acto hacía siempre, nada había cambiado
            let j = antes.iter().position(|a| *a == self.mapa[i]).unwrap();
            if j != i {
                let d = explica(j);
                *x = [x[0] + d[0], x[1] + d[1]];
            }
            let duda = (VEINTE as f64).ln();
            if x[0] < -(VEINTE as f64 * self.total).ln() || x[1] > duda {
                self.prueba = None;
            } else if x[0] > duda {
                self.marca[*q] = self.marca[*q].max(*s);
                self.mapa = self.prueba.take().unwrap().0;
                self.de_nuevo();
                return true;
            }
        }
        if !self.sabe {
            let media = cada.iter().map(|x| x[0].exp()).sum::<f64>() / self.n as f64;
            self.sirve = (self.sirve + peso * (cada[i][0] - media.ln())).max(0.0);
            self.sabe = self.sirve > (VEINTE as f64 * self.total.max(1.0)).ln();
        }
        let esto = self.otras.iter().map(|p| explica(p[i])).collect();
        self.ultimos.push_back((v, i, c, esto));
        if self.ultimos.len() > VEINTE {
            let (v, i, c, _) = self.ultimos.pop_front().unwrap();
            self.aprende(v, i, c);
        }
        // el final de los veinte que más lo dice
        let s: Vec<[f64; 2]> = (0..self.otras.len())
            .map(|q| {
                let (mut x, mut mejor) = ([0.0; 2], [0.0; 2]);
                for u in self.ultimos.iter().rev() {
                    x = [x[0] + u.3[q][0], x[1] + u.3[q][1]];
                    if x[0] > mejor[0] {
                        mejor = x;
                    }
                }
                mejor
            })
            .collect();
        for (t, s) in self.tramo.iter_mut().zip(&s) {
            *t = t.max(s[0]);
        }
        self.k += self.sabe as usize;
        if self.k >= VEINTE {
            self.k = 0;
            self.tramos.push_back(std::mem::replace(&mut self.tramo, s.iter().map(|s| s[0]).collect()));
            if self.tramos.len() > 11 {
                for (m, t) in self.marca.iter_mut().zip(self.tramos.pop_front().unwrap()) {
                    *m = m.max(t);
                }
                self.contados += 1;
            }
        }
        self.contados >= 10 && self.reasigna(&s)
    }

    fn aprende(&mut self, v: usize, i: usize, c: usize) {
        self.total += 1.0;
        for q in [i, (1 + v) * self.n + i] {
            self.vistos[q] += 1.0;
            let r = self.lento.max(1.0 / self.vistos[q]);
            for (k, f) in self.f[q * self.efectos..(q + 1) * self.efectos].iter_mut().enumerate() {
                *f += r * ((k == c) as u8 as f64 - *f);
            }
        }
    }

    /// Si otra asignación explica mucho mejor lo que ve que la de siempre, tres veces más que lo que llegó a parecerlo estando en lo suyo, y tan bien
    /// como explicaba lo suyo, cada cosa se hace con el acto que ahora la hace.
    fn reasigna(&mut self, s: &[[f64; 2]]) -> bool {
        let q = (1..s.len()).fold(0, |b, q| if s[q][0] > s[b][0] + 1e-9 { q } else { b });
        let [x, raro] = s[q];
        if x <= (VEINTE as f64 * self.total).ln().max(3.0 * self.marca[q]) || raro >= (VEINTE as f64).ln() {
            return false;
        }
        let antes = self.mapa.clone();
        for (b, &j) in self.otras[q].iter().enumerate() {
            self.mapa[j] = antes[b];
        }
        self.prueba = Some((antes, [0.0; 2], q, x));
        self.de_nuevo();
        true
    }

    /// Se abre una rama que usaba otra asignación: lo que venía midiendo era con la otra.
    pub fn abrir(&mut self, mapa: &[usize]) {
        if self.mapa != mapa {
            self.mapa.copy_from_slice(mapa);
            self.prueba = None;
            self.de_nuevo();
        }
    }
}
