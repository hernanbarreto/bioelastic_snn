//! ¿Mis actos hacen lo que espero? (`mundo/actos.py`): qué efecto tiene cada acto, y cuál hace ahora lo que quiero.

use std::collections::VecDeque;

const VEINTE: usize = 20;

#[derive(Clone)]
pub struct Actos {
    n: usize,
    /// Efectos que distingue: ninguno, y atrás y adelante en cada eje.
    pub efectos: usize,
    /// Qué acto se hace para cada intención.
    pub mapa: Vec<usize>,
    /// Con cada intención, la frecuencia de cada efecto, sin los veinte últimos: en total, y en cada línea.
    f: Vec<f64>,
    vistos: Vec<f64>,
    espera: VecDeque<(usize, usize, usize)>,
    /// Cuánto mejor se explica lo que hace el acto de la intención b como si fuera el de j: acumulado desde cero, en logaritmos.
    s: Vec<f64>,
    /// Desde que b se empezó a parecer a j, cuánto muestra j que sigue siendo j.
    sigue: Vec<f64>,
    /// Y cuánto peor explica j lo que se ve que lo que explica lo suyo: si ninguno de los dos lo explica, no es que b haga lo de j.
    raro: Vec<f64>,
    /// Y en cuántos usos.
    usos: Vec<f64>,
    /// Cuánto le sirvió saber qué acto hacía para anticipar lo que vio: acumulado desde cero, en logaritmos. Antes de eso no espera nada de ellos.
    sirve: f64,
    sabe: bool,
    /// Lo más que llegó cada uno estando en lo suyo, por tramos de veinte; los últimos diez todavía no cuentan.
    marca: Vec<f64>,
    tramo: Vec<f64>,
    tramos: VecDeque<Vec<f64>>,
    k: usize,
    contados: u32,
    total: f64,
    /// De los veinte últimos, qué intención fue, y para cada otra: cuánto mejor lo explica, y cuánto peor que lo suyo.
    ultimos: VecDeque<(usize, Vec<[f64; 2]>)>,
    /// El último cambio, mientras no se confirma: cómo estaba, cuánto dice lo que vio después que nada había cambiado, cuánto peor que
    /// lo suyo lo explica eso, y las alarmas que lo pidieron.
    prueba: Option<(Vec<usize>, [f64; 2], Vec<(usize, f64)>)>,
}

impl Actos {
    pub fn nuevo(n: usize, ejes: usize, lineas: usize) -> Self {
        let c = 1 + 2 * ejes;
        Self {
            n,
            efectos: c,
            mapa: (0..n).collect(),
            f: vec![0.0; (1 + lineas) * n * c],
            vistos: vec![0.0; (1 + lineas) * n],
            espera: VecDeque::new(),
            s: vec![0.0; n * n],
            sigue: vec![0.0; n * n],
            raro: vec![0.0; n * n],
            usos: vec![0.0; n * n],
            sirve: 0.0,
            sabe: false,
            marca: vec![0.0; n * n],
            tramo: vec![0.0; n * n],
            tramos: VecDeque::new(),
            k: 0,
            contados: 0,
            total: 0.0,
            ultimos: VecDeque::new(),
            prueba: None,
        }
    }

    /// Con qué probabilidad la intención i tiene el efecto c estando en la línea v: lo visto ahí, y mientras es poco, lo visto en todas.
    fn p(&self, v: usize, i: usize, c: usize) -> f64 {
        let (n, e) = (self.n, self.efectos);
        let mut p = 1.0 / e as f64;
        for (k, q) in [i, (1 + v) * n + i].into_iter().enumerate() {
            let m = self.vistos[q].min(VEINTE as f64);
            let previo = if k == 0 { e as f64 } else { 1.0 };
            p = (m * self.f[q * e + c] + previo * p) / (m + previo);
        }
        p
    }

    /// Cuánto mejor que la intención i explica j el efecto c, y cuánto peor que lo que explica lo suyo.
    fn explica(&self, v: usize, i: usize, j: usize, c: usize, peso: f64) -> [f64; 2] {
        let azar: f64 = (0..self.efectos).map(|x| self.p(v, j, x)).map(|p| p * p.ln()).sum();
        let p = self.p(v, j, c).ln();
        [peso * (p - self.p(v, i, c).ln()), peso * (azar - p)]
    }

    fn de_nuevo(&mut self) {
        self.s.fill(0.0);
        self.sigue.fill(0.0);
        self.raro.fill(0.0);
        self.tramo.fill(0.0);
        self.tramos.clear();
        self.espera.clear();
        self.ultimos.clear();
        self.k = 0;
    }

    /// La intención i, estando en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, v: usize, i: usize, c: usize, peso: f64) -> bool {
        let n = self.n;
        let esto = (0..n).map(|j| self.explica(v, i, j, c, peso)).collect();
        let mio = self.p(v, i, c).ln();
        self.ultimos.push_back((i, esto));
        if self.ultimos.len() > VEINTE {
            self.ultimos.pop_front();
        }
        // de los veinte que todavía no aprendió, el final que más lo dice: más atrás ya estaría comparando con lo que aprendió del cambio
        self.s.fill(0.0);
        let mut va = vec![[0.0; 4]; n * n];
        for (i, d) in self.ultimos.iter().rev() {
            for j in (0..n).filter(|j| j != i) {
                va[j * n + i][1] -= d[j][0];
                let x = &mut va[i * n + j];
                x[0] += d[j][0];
                x[2] += d[j][1];
                x[3] += 1.0;
                if x[0] > self.s[i * n + j] {
                    [self.s[i * n + j], _, self.raro[i * n + j], self.usos[i * n + j]] = *x;
                    self.sigue[i * n + j] = x[1];
                }
            }
        }
        if !self.sabe {
            let media = (0..n).map(|j| self.p(v, j, c)).sum::<f64>() / n as f64;
            self.sirve = (self.sirve + peso * (mio - media.ln())).max(0.0);
            self.sabe = self.sirve > (VEINTE as f64 * self.total.max(1.0)).ln();
        }
        for (t, s) in self.tramo.iter_mut().zip(&self.s) {
            *t = t.max(*s);
        }
        self.k += self.sabe as usize;
        if self.k >= VEINTE {
            self.k = 0;
            self.tramos.push_back(std::mem::replace(&mut self.tramo, self.s.clone()));
            if self.tramos.len() > 10 {
                for (m, t) in self.marca.iter_mut().zip(self.tramos.pop_front().unwrap()) {
                    *m = m.max(t);
                }
                self.contados += 1;
            }
        }
        self.espera.push_back((v, i, c));
        if self.espera.len() > VEINTE {
            let (v, i, c) = self.espera.pop_front().unwrap();
            let e = self.efectos;
            self.total += 1.0;
            for q in [i, (1 + v) * n + i] {
                self.vistos[q] += 1.0;
                let r = (1.0 / VEINTE as f64).max(1.0 / self.vistos[q]);
                for (k, f) in self.f[q * e..(q + 1) * e].iter_mut().enumerate() {
                    *f += r * ((k == c) as u8 as f64 - *f);
                }
            }
        }
        self.desmentido(v, i, c, peso) || self.contados >= 10 && self.reasignar(i)
    }

    /// Si el acto de i hace ahora lo de j, j se hace con ese acto. Lo que hacía i lo hará el que quede sin dueño, siguiendo la cadena; si ese
    /// sigue haciendo lo suyo, nadie hace lo de i y no hay nada que cambiar.
    fn reasignar(&mut self, i: usize) -> bool {
        let n = self.n;
        let alarma = (VEINTE as f64 * self.total).ln();
        let duda = (VEINTE as f64).ln();
        let como = |b: usize, piso: f64| {
            let j = (0..n).filter(|&j| j != b).max_by(|&x, &y| self.s[b * n + x].total_cmp(&self.s[b * n + y]))?;
            (self.s[b * n + j] > piso.max(2.0 * self.marca[b * n + j]) && self.raro[b * n + j] < duda).then_some(j)
        };
        let Some(mut j) = como(i, alarma) else { return false };
        let mut ciclo = vec![i];
        while j != i {
            if ciclo.contains(&j) {
                return false;
            }
            let a = ciclo[ciclo.len() - 1];
            ciclo.push(j);
            match como(j, duda) {
                Some(k) => j = k,
                // sin haberlo visto en j, solo si no muestra que sigue siendo j, y si cada uso del anterior ya lo decía solo
                None if self.sigue[a * n + j] > duda || self.s[a * n + j] < duda * self.usos[a * n + j] => return false,
                None => break,
            }
        }
        let antes = self.mapa.clone();
        let mut alarmas = Vec::new();
        for (k, &b) in ciclo.iter().enumerate() {
            let j = ciclo[(k + 1) % ciclo.len()];
            self.mapa[j] = antes[b];
            alarmas.push((b * n + j, self.s[b * n + j]));
        }
        self.prueba = Some((antes, [0.0; 2], alarmas));
        self.de_nuevo();
        true
    }

    /// El cambio es una prueba: si con el acto nuevo ve lo que ese acto hacía siempre, nada había cambiado, y lo deshace. Lo que la engañó es lo
    /// que tiene que superar la próxima.
    fn desmentido(&mut self, v: usize, i: usize, c: usize, peso: f64) -> bool {
        let Some((antes, x, _)) = self.prueba.as_ref() else { return false };
        let k = antes.iter().position(|a| *a == self.mapa[i]).unwrap();
        let d = self.explica(v, i, k, c, peso);
        let x = [x[0] + d[0], x[1] + if k == i { 0.0 } else { d[1] }];
        let duda = (VEINTE as f64).ln();
        if x[0] < -(VEINTE as f64 * self.total).ln() || x[1] > duda {
            self.prueba = None;
        } else if x[0] > duda {
            let (antes, _, alarmas) = self.prueba.take().unwrap();
            for (q, s) in alarmas {
                self.marca[q] = self.marca[q].max(s);
            }
            self.mapa = antes;
            self.de_nuevo();
            return true;
        } else {
            self.prueba.as_mut().unwrap().1 = x;
        }
        false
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
