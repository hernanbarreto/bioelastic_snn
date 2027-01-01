//! ¿Mis actos hacen lo que espero? (`mundo/actos.py`): qué efecto tiene cada acto en cada lugar, y qué acto hace ahora lo que quiero.

use std::collections::VecDeque;

const VEINTE: usize = 20;
/// Cuántas veces lo más que llegó a parecerlo, y sobre cuántas memorias del marco se olvida eso.
const MARGEN: f64 = 5.0;
/// Cuánto empuja a hacer el acto que quiere ver, y hasta cuántos pasos tantea.
pub const EMPUJON: f64 = 12.0;
const HASTA: usize = 50 * VEINTE;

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
    /// Lo último fue un cambio, y no volver a como estaba.
    pub cambio: bool,
    /// Si sus actos cambiaron y jugando no hay cómo saberlo, los prueba a propósito.
    tantea: bool,
    /// Lo que no movió nada se aprende y no elige: se compara hacia dónde, dado que se movió.
    solo: bool,
    /// La que cuenta solo lo que se movió: propone, y esta confirma. Y si el cambio a prueba lo propuso ella.
    otra: Option<Box<Actos>>,
    propuso: bool,
    /// Lo que sabe alcanza; alcanzaba, y no se tanteó desde entonces; está probando una rama.
    alcanza: bool,
    sabia: bool,
    conocia: Vec<bool>,
    vio: Vec<bool>,
    rato: usize,
    /// Lo más que la llevó a tantear por nada: es lo que tiene que superar la próxima.
    engano: f64,
    /// Hace cuántos pasos que no alcanza.
    hace: usize,
    buscando: bool,
    /// Cuánto mejor se explica lo que ve si nada de lo que hace mueve algo, acumulado desde cero.
    quieto: f64,
    /// Cuánto explica cada asignación, la de siempre primero; cuántos pasos lleva; con cuánto empezó.
    pub tanteo: Option<(Vec<f64>, usize, f64)>,
    /// Lo que podría haber pasado: el acto de la intención i hace ahora lo de otras[q][i]. Las que cambian menos actos, primero.
    otras: Vec<Vec<usize>>,
    /// Con cada intención, la frecuencia de cada efecto: en total, y en cada línea.
    f: Vec<f64>,
    vistos: Vec<f64>,
    /// Los veinte últimos, que todavía no aprendió: más atrás estaría comparando con lo que aprendió del cambio.
    ultimos: VecDeque<Paso>,
    /// Con `mueve`: desde lo último que se movió, por acto y por intención, cuánto peor que siempre explica lo quieto; y lo quieto anterior a cada
    /// uno de los últimos.
    quieta: Vec<f64>,
    quietas: VecDeque<Vec<f64>>,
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
    /// La sospecha: el mapa con que venía cuando abrió una rama que aprendió con uno distinto.
    otro: Option<Vec<usize>>,
    /// Las sospechas al abrir una rama: el mapa y cuánto mejor explica lo visto desde que abrió.
    pub otros: Vec<(Vec<usize>, f64)>,
    /// Estrena una rama: no cree en cambios hasta que lo que sabe alcance.
    callado: bool,
    /// Lo mismo visto otra vez dice menos; y cuánto vale cada uno de los últimos, del más nuevo al más viejo.
    repetido: bool,
    pub limpia: bool,
    vale: Vec<f64>,
}

impl Actos {
    pub fn nuevo(n: usize, ejes: usize, lineas: usize, lento: f64, tantea: bool, repetido: bool, mueve: bool) -> Self {
        let c = 1 + 2 * ejes;
        let mut otras: Vec<Vec<usize>> = vec![vec![]];
        for _ in 0..n {
            otras = otras.iter().flat_map(|p| (0..n).filter(|j| !p.contains(j)).map(|j| [&p[..], &[j]].concat()).collect::<Vec<_>>()).collect();
        }
        let cambia = |p: &Vec<usize>| p.iter().enumerate().filter(|(i, j)| i != *j).count();
        otras.retain(|p| cambia(p) > 0);
        otras.sort_by_key(cambia);
        let q = otras.len() + tantea as usize; // la última es la de que lo que hace no mueve nada
        Self {
            n,
            efectos: c,
            lento,
            mapa: (0..n).collect(),
            hizo: 0,
            cambio: false,
            tantea,
            solo: false,
            otra: mueve.then(|| {
                let mut o = Self::nuevo(n, ejes, lineas, lento, false, false, false);
                o.solo = true;
                Box::new(o)
            }),
            propuso: false,
            alcanza: false,
            sabia: false,
            conocia: vec![false; lineas],
            vio: vec![false; lineas],
            rato: 0,
            engano: 0.0,
            hace: 0,
            buscando: false,
            quieto: 0.0,
            tanteo: None,
            otras,
            f: vec![0.0; (1 + lineas) * n * c],
            vistos: vec![0.0; (1 + lineas) * n],
            ultimos: VecDeque::new(),
            quieta: vec![0.0; n * n],
            quietas: VecDeque::new(),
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
            otro: None,
            otros: Vec::new(),
            callado: false,
            repetido,
            limpia: false,
            vale: Vec::new(),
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

    /// Lo que se guarda no puede ser lo que está a prueba: los actos y las coordenadas de antes.
    pub fn firme(&self) -> Option<(&[usize], &[f64])> {
        self.prueba.as_ref().map(|p| (&p.0[..], &self.w_antes[..]))
    }

    fn intencion(mapa: &[usize], acto: usize) -> usize {
        mapa.iter().position(|a| *a == acto).unwrap()
    }

    /// El acto, estando en la línea v, tuvo el efecto c; peso: cuánto se conoce la línea. Devuelve si cambió qué acto se hace para alguna.
    pub fn vive(&mut self, v: usize, acto: usize, c: usize, peso: f64) -> bool {
        let Some(mut o) = self.otra.take() else { return self.vive_una(v, acto, c, peso) };
        let r = self.con_otra(&mut o, v, acto, c, peso);
        self.otra = Some(o);
        r
    }

    fn con_otra(&mut self, o: &mut Actos, v: usize, acto: usize, c: usize, peso: f64) -> bool {
        o.abrir(&self.mapa); // si se abrió otra rama
        let (era, i) = (self.prueba.as_ref().map(|p| p.3), Self::intencion(&self.mapa, acto));
        if self.vive_una(v, acto, c, peso) {
            if let (false, true, Some(s)) = (self.cambio, self.propuso, era) {
                o.marca.iter_mut().for_each(|m| *m = m.max(s)); // la engañó: que no lo proponga otra vez con tan poco
            }
            self.propuso = false;
            return true;
        }
        if era.is_some() {
            o.cuenta(v, i, c); // mientras se prueba un cambio, la otra aprende y no opina
            return false;
        }
        if !o.vive_una(v, acto, c, peso) {
            return false;
        }
        self.prueba = o.prueba.take();
        self.mapa.copy_from_slice(&o.mapa);
        (self.cambio, self.propuso, self.otro) = (true, true, None);
        self.otros.clear();
        self.de_nuevo();
        true
    }

    fn vive_una(&mut self, v: usize, acto: usize, c: usize, peso: f64) -> bool {
        let i = Self::intencion(&self.mapa, acto);
        if self.tanteo.is_some() {
            return self.tantear(v, i, c, peso);
        }
        let mut cada: Vec<[f64; 2]> =
            (0..self.n).map(|j| [self.p(v, j, c).ln(), (0..self.efectos).map(|x| self.p(v, j, x)).fold(0.0, |s, p| s + p * p.ln())]).collect();
        if self.solo {
            if c == 0 {
                // no movió nada: se aprende, no dice qué acto fue, y sí si esto es lo de siempre
                for (j, x) in cada.iter().enumerate() {
                    self.quieta[acto * self.n + j] += peso * (x[1] - x[0]);
                }
                self.cuenta(v, i, c);
                return false;
            }
            for (j, x) in cada.iter_mut().enumerate() {
                // hacia dónde, dado que se movió; lo segundo menos lo primero sigue siendo lo de todo
                let dado = (self.p(v, j, c) / (1.0 - self.p(v, j, 0))).ln();
                *x = [dado, dado + (x[1] - x[0])];
            }
            self.quietas.push_back(std::mem::replace(&mut self.quieta, vec![0.0; self.n * self.n]));
        }
        if !self.sabe {
            let media = cada.iter().fold(0.0, |s, x| s + x[0].exp());
            self.sirve = (self.sirve + peso * (cada[i][0] - (media / self.n as f64).ln())).max(0.0);
            self.sabe = self.sirve > (VEINTE as f64 * self.total.max(1.0)).ln();
        }
        if self.tantea {
            self.mira_quieto(i, c, peso);
        }
        self.ultimos.push_back((v, acto, c, peso, cada));
        if self.ultimos.len() > VEINTE {
            self.aprende();
        }
        self.valen();
        if self.prueba.is_some() {
            return self.confirma(i);
        }
        if !self.otros.is_empty() && !self.callado && self.sospecha(acto, i) {
            return true;
        }
        let mut s: Vec<([f64; 2], usize)> = (0..self.otras.len()).map(|q| self.explica(q)).collect();
        if self.tantea {
            s.push(([self.quieto, 0.0], 0));
        }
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
        if self.contados < 10 || self.callado {
            return false;
        }
        if self.reasigna(&s[..self.otras.len()]) {
            return true;
        }
        if self.tantea && self.sabia && !self.alcanza && !self.buscando && self.quieto > (VEINTE as f64 * self.total).ln().max(*self.marca.last().unwrap()).max(self.engano)
            && 2 * self.ultimos.iter().filter(|u| self.conocia[u.0]).count() > self.ultimos.len()
            && HASTA as f64 * self.distingue() > (VEINTE as f64 * self.total).ln()
        {
            self.tanteo = Some((vec![0.0; 1 + self.otras.len()], 0, self.quieto));
            self.sabia = false;
        }
        false
    }

    /// Si lo que sabe alcanza, y si todavía está recordando: primero prueba lo que ya sabe, y recién si nada alcanza duda de sus actos.
    pub fn ahora(&mut self, alcanza: bool, buscando: bool) {
        if alcanza {
            // las líneas que ya había visto hace rato, no las de la situación que recién aparece
            self.rato += 1;
            if self.rato >= HASTA {
                self.rato = 0;
                self.conocia.copy_from_slice(&self.vio);
                for (c, v) in self.vio.iter_mut().zip(self.vistos[self.n..].chunks(self.n)) {
                    *c = v.iter().sum::<f64>() > 0.0;
                }
            }
        }
        (self.alcanza, self.buscando) = (alcanza, buscando);
        self.callado &= !alcanza;
        self.hace = if alcanza { 0 } else { self.hace + 1 };
        self.sabia = (self.sabia || alcanza) && self.hace <= HASTA; // más tarde ya está aprendiendo otra cosa
    }

    /// Compara lo que hace con el acto que menos mueve.
    fn mira_quieto(&mut self, i: usize, c: usize, peso: f64) {
        let nada: Vec<f64> = (0..self.n)
            .map(|j| {
                let m = self.vistos[j].min(1.0 / self.lento);
                (m * self.f[j * self.efectos] + 1.0) / (m + self.efectos as f64)
            })
            .collect();
        let q = (1..self.n).fold(0, |b, j| if nada[j] > nada[b] { j } else { b });
        if i != q && self.vistos[q] > VEINTE as f64 && nada[q] > nada[i] {
            let x = if c == 0 { nada[q] / nada[i] } else { (1.0 - nada[q]) / (1.0 - nada[i]) };
            self.quieto = (self.quieto + peso * x.ln()).max(0.0);
        }
    }

    /// Cuánto dice en promedio cada efecto, donde está, sobre qué acto lo hizo.
    fn distingue(&self) -> f64 {
        let mut g = 0.0;
        for (v, ..) in &self.ultimos {
            for c in 0..self.efectos {
                let media = (0..self.n).fold(0.0, |s, j| s + self.p(*v, j, c)) / self.n as f64;
                g += (0..self.n).fold(0.0, |s, j| s + self.p(*v, j, c) * (self.p(*v, j, c) / media).ln()) / self.n as f64;
            }
        }
        g / self.ultimos.len() as f64
    }

    /// El acto que quiere ver ahora, si está tanteando.
    pub fn pide(&mut self) -> Option<usize> {
        let t = self.tanteo.as_mut()?;
        t.1 += 1;
        Some((t.1 - 1) / VEINTE % self.n)
    }

    fn tantear(&mut self, v: usize, i: usize, c: usize, peso: f64) -> bool {
        let l: Vec<f64> = (0..self.n).map(|j| peso * self.p(v, j, c).ln()).collect();
        let (suma, pasos, desde) = self.tanteo.as_mut().unwrap();
        suma[0] += l[i];
        for (s, otra) in suma[1..].iter_mut().zip(&self.otras) {
            *s += l[otra[i]];
        }
        let q = (1..suma.len()).fold(0, |b, k| if suma[k] > suma[b] { k } else { b });
        let otra = suma.iter().enumerate().filter(|(k, _)| *k != q).fold(f64::NEG_INFINITY, |m, (_, x)| m.max(*x));
        let gana = suma[q] - otra > (VEINTE as f64 * self.total).ln();
        if !gana && *pasos < HASTA {
            return false;
        }
        let desde = *desde;
        self.tanteo = None;
        self.quieto = 0.0;
        self.ultimos.clear();
        self.quietas.clear();
        self.quieta.fill(0.0);
        self.de_nuevo();
        if !gana || q == 0 {
            // nada había cambiado, o no hay cómo saberlo
            self.engano = self.engano.max(desde);
            return false;
        }
        let antes = self.mapa.clone();
        for (b, &j) in self.otras[q - 1].iter().enumerate() {
            self.mapa[j] = antes[b];
        }
        self.prueba = Some((antes, 0.0, q - 1, desde)); // y queda a prueba, como cualquier cambio
        self.cambio = true;
        true
    }

    /// Cuánto vale cada uno de los últimos: 1, o uno sobre las veces que ya se vio lo mismo, la misma línea, el mismo acto y el mismo efecto.
    fn valen(&mut self) {
        self.vale.clear();
        for (k, u) in self.ultimos.iter().rev().enumerate() {
            let antes = if self.repetido { self.ultimos.iter().rev().take(k).filter(|w| (w.0, w.1, w.2) == (u.0, u.1, u.2)).count() } else { 0 };
            self.vale.push(1.0 / (1 + antes) as f64);
        }
    }

    /// El final de los veinte que más dice que pasó la asignación q: cuánto mejor lo explica, cuánto peor que lo que explica lo suyo, y cuántos son.
    fn explica(&self, q: usize) -> ([f64; 2], usize) {
        let (mut x, mut mejor) = ([0.0; 2], ([0.0; 2], 0));
        for (k, (_, acto, _, peso, cada)) in self.ultimos.iter().rev().enumerate() {
            let i = Self::intencion(&self.mapa, *acto);
            let j = self.otras[q][i];
            let peso = peso * self.vale[k];
            x = [x[0] + peso * (cada[j][0] - cada[i][0]), x[1] + peso * (cada[j][1] - cada[j][0])];
            if self.solo {
                for (h, z) in self.quietas[self.quietas.len() - 1 - k].chunks_exact(self.n).enumerate() {
                    x[1] += z[self.otras[q][Self::intencion(&self.mapa, h)]];
                }
            }
            if x[0] > mejor.0[0] && (!self.limpia || x[1] < (VEINTE as f64).ln()) {
                mejor = (x, k + 1);
            }
        }
        mejor
    }

    /// Cuánto mejor se explican los n últimos si cada acto puede hacer cualquier cosa, también lo mismo que otro, que con esa asignación.
    fn sobra(&self, mapa: &[usize], n: usize) -> f64 {
        let mut suma = vec![0.0; self.n * self.n];
        for (k, (_, acto, _, peso, cada)) in (0..n).rev().zip(self.ultimos.iter().skip(self.ultimos.len() - n)) {
            let peso = peso * self.vale[k];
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
        if self.solo {
            self.quietas.pop_front();
        }
        let i = Self::intencion(&self.mapa, acto);
        self.total += 1.0;
        self.cuenta(v, i, c);
    }

    fn cuenta(&mut self, v: usize, i: usize, c: usize) {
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
        let mut mapa = self.mapa.clone();
        for (b, &j) in self.otras[q].iter().enumerate() {
            mapa[j] = self.mapa[b];
        }
        let vara = if self.otro.as_ref() == Some(&mapa) { duda } else { (VEINTE as f64 * self.total).ln().max(MARGEN * self.marca[q]) };
        if x <= vara || raro >= duda {
            return false;
        }
        if self.sobra(&mapa, n) > duda {
            return false;
        }
        while self.ultimos.len() > n {
            self.aprende(); // lo de antes del cambio ya no hace falta para comparar
        }
        self.prueba = Some((std::mem::replace(&mut self.mapa, mapa), 0.0, q, x));
        self.cambio = true;
        self.otro = None;
        self.otros.clear();
        self.de_nuevo();
        true
    }

    /// El cambio es una prueba. Lo que vio de cada acto desde que cambió sigue contando.
    fn confirma(&mut self, i: usize) -> bool {
        let (_, acto, _, peso, cada) = self.ultimos.back().unwrap();
        let (antes, x, q, s) = self.prueba.as_mut().unwrap();
        let d = peso * (cada[Self::intencion(antes, *acto)][0] - cada[i][0]) * self.vale[0];
        *x += if self.repetido { d.min((VEINTE as f64).ln()) } else { d }; // una sola vista no alcanza
        let (x, q, s) = (*x, *q, *s);
        let (duda, alarma) = ((VEINTE as f64).ln(), (VEINTE as f64 * self.total).ln());
        if x > duda || self.sobra(&self.mapa, self.ultimos.len()) > alarma {
            if x > duda {
                self.marca[q] = self.marca[q].max(s); // lo de antes explica lo que ve: la engañó
            }
            self.mapa = self.prueba.take().unwrap().0;
            self.cambio = false;
            self.de_nuevo();
            return true;
        }
        if x < -alarma {
            self.prueba = None;
        }
        false
    }

    /// Lo que sigue es nuevo para ella.
    pub fn estrena(&mut self, mide: bool, calla: bool) {
        if mide {
            self.marca.fill(0.0);
            self.otros.clear();
            self.contados = 0;
            self.de_nuevo();
        }
        self.callado = calla;
        if let Some(o) = self.otra.as_mut() {
            o.estrena(mide, false);
        }
    }

    /// Se abre una rama que anduvo con estos mapas. Si el que trae el cuerpo es uno, sigue; si no, el último suyo. Los otros quedan de sospecha.
    pub fn elige(&mut self, suyos: &[Vec<usize>]) {
        self.callado = false;
        let trae = match self.prueba.take() {
            Some((antes, x, ..)) if x >= 0.0 => antes,
            _ => self.mapa.clone(),
        };
        self.mapa = if suyos.contains(&trae) { trae.clone() } else { suyos.last().unwrap().clone() };
        self.otros = suyos.iter().chain([&trae]).filter(|m| **m != self.mapa).map(|m| (m.clone(), 0.0)).collect();
        self.tanteo = None;
        self.ultimos.clear();
        self.quietas.clear();
        self.quieta.fill(0.0);
        self.de_nuevo();
    }

    /// Se cambia al primero que es veinte veces más probable, y se descarta el que es veinte veces menos.
    fn sospecha(&mut self, acto: usize, i: usize) -> bool {
        let duda = (VEINTE as f64).ln();
        let (_, _, _, peso, cada) = self.ultimos.back().unwrap();
        for o in self.otros.iter_mut() {
            o.1 += peso * (cada[Self::intencion(&o.0, acto)][0] - cada[i][0]);
        }
        self.otros.retain(|o| o.1 >= -duda);
        let mut m: Option<usize> = None;
        for (k, o) in self.otros.iter().enumerate() {
            if m.is_none_or(|b| o.1 > self.otros[b].1) {
                m = Some(k);
            }
        }
        let Some(k) = m.filter(|&k| self.otros[k].1 > duda) else { return false };
        let (otro, x) = self.otros.swap_remove(k);
        let q = self.otras.iter().position(|p| p.iter().enumerate().all(|(b, &j)| otro[j] == self.mapa[b])).unwrap();
        self.prueba = Some((std::mem::replace(&mut self.mapa, otro), 0.0, q, x));
        self.cambio = true;
        self.otros.clear();
        self.de_nuevo();
        true
    }

    /// Se abre una rama que aprendió con este mapa; el que el cuerpo traía queda de sospecha.
    pub fn duda(&mut self, mapa: &[usize]) {
        let firme = match self.prueba.take() {
            Some((antes, x, ..)) if x >= 0.0 => antes,
            _ => self.mapa.clone(),
        };
        self.otro = Some(firme).filter(|f| f[..] != *mapa);
        self.mapa.copy_from_slice(mapa);
        self.tanteo = None;
        self.ultimos.clear();
        self.quietas.clear();
        self.quieta.fill(0.0);
        self.de_nuevo();
    }

    /// Se abre otra rama y el cuerpo es el mismo: el mapa queda. Un cambio a prueba se resuelve con lo visto hasta acá.
    pub fn sigue(&mut self) {
        if let Some((antes, x, ..)) = self.prueba.take() {
            if x >= 0.0 {
                self.mapa = antes;
            }
        }
        self.tanteo = None;
        self.ultimos.clear();
        self.quietas.clear();
        self.quieta.fill(0.0);
        self.de_nuevo();
    }

    /// Se abre una rama que usaba otra asignación: lo que venía midiendo era con la otra.
    pub fn abrir(&mut self, mapa: &[usize]) {
        if self.mapa != mapa {
            self.mapa.copy_from_slice(mapa);
            self.prueba = None;
            self.tanteo = None;
            self.ultimos.clear();
            self.quietas.clear();
            self.quieta.fill(0.0);
            self.de_nuevo();
        }
    }
}
