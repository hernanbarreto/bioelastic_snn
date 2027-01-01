//! Una vida de desafíos (`mundo/desafios.py`): un juego detrás de otro para la misma red, con un ojo y un cuerpo comunes.

use super::{atrapar, camino, carro, montana, pong, Mundo};
use crate::azar::SecuenciaSemilla;
use crate::mate::Funciones;

/// Las configuraciones de base de cada juego, que llegan de Python (CartPole, con su límite de 200 pasos).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bases {
    pub pong: pong::Conf,
    pub carro: carro::Conf,
    pub montana: montana::Conf,
    pub atrapar: atrapar::Conf,
    pub camino: camino::Conf,
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Desafio {
    pub juego: String,
    #[serde(default)]
    pub nombre: String,
    #[serde(default)]
    pub nivel: i64,
    #[serde(default)]
    pub cruce: bool,
    #[serde(default)]
    pub espejo: bool,
    /// En el camino, el corto está cerrado.
    #[serde(default)]
    pub cerrado: bool,
    /// En el camino: cuánto paga llegar, y con cuánta reserva empieza la fase, en lugar de lo de siempre.
    #[serde(default)]
    pub pago: Option<f64>,
    #[serde(default)]
    pub reserva: Option<f64>,
    /// Qué hace cada acto, cambiado: el acto i hace lo del actos[i].
    #[serde(default)]
    pub actos: Option<[usize; 3]>,
    /// En atrapar, cada acto mueve dos columnas.
    #[serde(default)]
    pub doble: bool,
    /// En atrapar: gana quien se aparta de lo que cae.
    #[serde(default)]
    pub esquiva: bool,
    /// En atrapar, el símbolo dice el lado como en Pong, en cuatro grupos; alineada no hay nada que anticipar.
    #[serde(default)]
    pub lado: bool,
    /// Qué quiere decir cada símbolo, cambiado.
    #[serde(default)]
    pub simbolos: Option<[usize; 4]>,
    /// En atrapar, la posición de la paleta no se dibuja: solo se ve la pelota respecto de ella.
    #[serde(default)]
    pub sin_cuerpo: bool,
    /// En Pong, se dibuja también la altura de la paleta, en 5 sitios después de los del juego.
    #[serde(default)]
    pub con_cuerpo: bool,
    /// No da ningún símbolo.
    #[serde(default)]
    pub mudo: bool,
    /// La primera línea del ojo donde se dibuja, en lugar de la de siempre.
    #[serde(default)]
    pub desde: Option<usize>,
    #[serde(default)]
    pub racha: Option<u64>,
    #[serde(default)]
    pub tope: Option<u64>,
    #[serde(default)]
    pub quedarse: u64,
    #[serde(default)]
    pub pasos: Option<u64>,
    #[serde(default)]
    pub visita: bool,
}

/// Líneas de cada juego en el ojo, en el orden del ojo propio.
const CAMPOS: [(&str, usize); 4] = [("pong", 16), ("carro", carro::LINEAS), ("montana", montana::LINEAS), ("atrapar", atrapar::LINEAS)];
const SITIO_CRUCE: usize = 6;

/// Cuántas líneas dibuja. El camino llegó después y solo va en el ojo común: el propio no cambia de tamaño.
fn lineas(juego: &str) -> Option<usize> {
    if juego == "camino" {
        return Some(camino::LINEAS);
    }
    CAMPOS.iter().find(|c| c.0 == juego).map(|c| c.1)
}

enum Juego {
    Pong(pong::Pong),
    Carro(carro::Carro),
    Montana(montana::Montana),
    Atrapar(atrapar::Atrapar),
    Camino(camino::Camino),
}

pub struct Fase {
    pub t0: u64,
    pub t1: u64,
    pub domina: bool,
    /// (paso, 1 acierto | 0 fallo).
    pub intentos: Vec<(u64, u8)>,
    pub t_domina: u64,
    /// En el camino: por dónde terminó cada intento, y lo gastado hasta ahí.
    pub por: String,
    pub gastado: Vec<f64>,
}

pub struct Desafios {
    guion: Vec<Desafio>,
    bases: Bases,
    semilla: u64,
    propio: bool,
    fx: Funciones,
    pub t: u64,
    pub fases: Vec<Fase>,
    pub fin: bool,
    /// El resultado del intento que terminó en este paso, si terminó uno.
    pub intento: Option<u8>,
    j: Juego,
    desde: usize,
    lineas: usize,
    racha: u64,
}

impl Desafios {
    pub fn nuevo(guion: Vec<Desafio>, bases: Bases, semilla: u64, propio: bool, e0: f64, fx: Funciones) -> Result<Self, String> {
        if let Some(d) = guion.iter().find(|d| lineas(&d.juego).is_none() || (propio && d.juego == "camino")) {
            return Err(format!("juego {:?} desconocido", d.juego));
        }
        if let Some(d) = guion.iter().find(|d| d.pasos.is_none() && d.tope.is_none()) {
            return Err(format!("{:?}: hace falta pasos o tope", d.juego));
        }
        if let Some(d) = guion.iter().find(|d| d.desde.is_some_and(|i| i + lineas(&d.juego).unwrap() + if d.con_cuerpo { 5 } else { 0 } > Self::n_ojo(propio))) {
            return Err(format!("{:?} no entra en el ojo desde esa línea", d.juego));
        }
        if guion.iter().any(|d| d.simbolos.is_some_and(|c| c.iter().any(|x| *x > 3))) {
            return Err("simbolos: cuatro números de 0 a 3".into());
        }
        let primero = guion.first().ok_or("el guion está vacío")?;
        let j = crear(primero, &bases, semilla, 0, fx);
        let mut m = Self {
            j,
            guion,
            bases,
            semilla,
            propio,
            fx,
            t: 0,
            fases: Vec::new(),
            fin: false,
            intento: None,
            desde: 0,
            lineas: 0,
            racha: 0,
        };
        m.empezar(e0);
        Ok(m)
    }

    pub fn n_ojo(propio: bool) -> usize {
        if propio {
            CAMPOS.iter().map(|c| c.1).sum()
        } else {
            CAMPOS.iter().map(|c| c.1).max().unwrap()
        }
    }

    /// Deja listo el juego recién creado de la fase que empieza.
    fn empezar(&mut self, e: f64) {
        let d = &self.guion[self.fases.len()];
        let i = CAMPOS.iter().position(|c| c.0 == d.juego).unwrap_or(0);
        self.lineas = lineas(&d.juego).unwrap();
        self.desde = d.desde.unwrap_or(if self.propio { CAMPOS[..i].iter().map(|c| c.1).sum() } else { 0 });
        match &mut self.j {
            Juego::Pong(m) => m.e = e,
            Juego::Carro(m) => m.e = e,
            Juego::Montana(m) => m.e = e,
            Juego::Atrapar(m) => m.e = e,
            Juego::Camino(m) => m.e = d.reserva.unwrap_or(e),
        }
        self.racha = 0;
        self.fases.push(Fase { t0: self.t, t1: self.t, domina: false, intentos: Vec::with_capacity(4096), t_domina: 0, por: String::new(), gastado: Vec::new() });
    }
}

impl Desafios {
    /// En atrapar, la pelota está encima de la paleta.
    pub fn alineada(&self) -> bool {
        matches!(&self.j, Juego::Atrapar(m) if m.alineada())
    }
}

fn crear(d: &Desafio, b: &Bases, semilla: u64, i: u64, fx: Funciones) -> Juego {
    let s = SecuenciaSemilla::nueva(&[semilla, 1234, i]).estado32(1)[0] as u64;
    match d.juego.as_str() {
        "pong" => {
            let mut c = b.pong.clone();
            let n = d.nivel as f64;
            c.v_pelota *= 1.0 + c.dv_nivel * n;
            c.paleta = c.paleta_min.max(c.paleta - c.dl_nivel * n);
            Juego::Pong(pong::Pong::nuevo(c, s, fx))
        }
        "camino" => {
            let mut c = b.camino.clone();
            c.pago_acierto = d.pago.unwrap_or(c.pago_acierto);
            Juego::Camino(camino::Camino::nuevo(c, d.cerrado))
        }
        "carro" => Juego::Carro(carro::Carro::nuevo(b.carro.clone(), s, fx)),
        "montana" => Juego::Montana(montana::Montana::nueva(b.montana.clone(), s, fx)),
        _ => {
            let mut a = atrapar::Atrapar::nuevo(b.atrapar.clone(), s);
            a.esquiva = d.esquiva;
            a.salto = if d.doble { 2 } else { 1 };
            Juego::Atrapar(a)
        }
    }
}

impl Mundo for Desafios {
    fn n_sentidos(&self) -> usize {
        Self::n_ojo(self.propio) + 3
    }
    fn n_actos(&self) -> usize {
        3
    }
    fn simbolo(&mut self) -> Option<usize> {
        let d = &self.guion[self.fases.len() - 1];
        let (lado, mudo, cambio) = (d.lado, d.mudo, d.simbolos);
        let s = match &mut self.j {
            Juego::Atrapar(m) if lado => m.lado(),
            Juego::Pong(m) => m.simbolo(),
            Juego::Carro(m) => m.simbolo(),
            Juego::Montana(m) => m.simbolo(),
            Juego::Atrapar(m) => m.simbolo(),
            Juego::Camino(m) => m.simbolo(),
        };
        if mudo { None } else { s.map(|s| cambio.map_or(s, |c| c[s])) }
    }
    fn codificar(&mut self, previa: i64, x: &mut [f64]) {
        let ojo = Self::n_ojo(self.propio);
        let y = &mut x[self.desde..self.desde + self.lineas];
        match &mut self.j {
            Juego::Pong(m) => m.codificar(-1, y),
            Juego::Carro(m) => m.codificar(-1, y),
            Juego::Montana(m) => m.codificar(-1, y),
            Juego::Camino(m) => m.codificar(-1, y),
            Juego::Atrapar(m) => {
                m.codificar(-1, y);
                if self.guion[self.fases.len() - 1].sin_cuerpo {
                    y[atrapar::CUERPO..].fill(0.0);
                }
            }
        }
        if let (Juego::Pong(m), true) = (&self.j, self.guion[self.fases.len() - 1].con_cuerpo) {
            x[self.desde + self.lineas + m.sitio_paleta(5)] = 1.0;
        }
        if previa >= 0 {
            x[ojo + previa as usize] = 1.0;
        }
    }
    fn energia(&self) -> f64 {
        match &self.j {
            Juego::Pong(m) => m.e,
            Juego::Carro(m) => m.e,
            Juego::Montana(m) => m.e,
            Juego::Atrapar(m) => m.e,
            Juego::Camino(m) => m.e,
        }
    }
    fn paso(&mut self, a: usize, spk: f64, syn: f64) {
        let i = self.fases.len() - 1;
        let d = &self.guion[i];
        let si = |b: bool| Some(b as u8);
        let a = d.actos.map_or(a, |q| q[a]);
        let r = match &mut self.j {
            Juego::Pong(m) => {
                let cruza = d.cruce && m.sitio_visto().is_some_and(|s| s >= SITIO_CRUCE);
                m.paso(if cruza { 2 - a } else { a }, spk, syn);
                if m.golpe || m.error { si(m.golpe) } else { None }
            }
            Juego::Carro(m) => {
                m.fuerza = if a == 1 { 0.0 } else { 10.0 };
                m.paso((a == 2) as usize, spk, syn);
                if m.fin || m.corte { si(m.corte) } else { None }
            }
            Juego::Montana(m) => {
                m.paso(a, spk, syn);
                if m.fin || m.corte { si(m.fin) } else { None }
            }
            Juego::Atrapar(m) => {
                m.paso(if d.espejo { 2 - a } else { a }, spk, syn);
                if m.fin { si(m.r > 0.0) } else { None }
            }
            Juego::Camino(m) => {
                m.paso(if d.espejo { 2 - a } else { a }, spk, syn);
                if m.r != 0.0 { si(m.r > 0.0) } else { None }
            }
        };
        self.t += 1;
        self.intento = r;
        let f = &mut self.fases[i];
        if let Some(x) = r {
            f.intentos.push((self.t, x));
            self.racha = if x == 1 { self.racha + 1 } else { 0 };
            if d.racha.is_some_and(|n| !f.domina && self.racha >= n) {
                f.domina = true;
                f.t_domina = self.t;
            }
        }
        let n = self.t - f.t0;
        let termina = match d.pasos {
            Some(p) => n >= p,
            None if f.domina => self.t >= f.t_domina + d.quedarse,
            None => n >= d.tope.unwrap(),
        };
        if termina {
            f.t1 = self.t;
            if let Juego::Camino(m) = &mut self.j {
                (f.por, f.gastado) = (std::mem::take(&mut m.por), std::mem::take(&mut m.gastado));
            }
            if i + 1 == self.guion.len() {
                self.fin = true;
            } else {
                let e = self.energia();
                self.j = crear(&self.guion[i + 1], &self.bases, self.semilla, i as u64 + 1, self.fx);
                self.empezar(e);
            }
        }
    }
    fn t(&self) -> u64 {
        self.t
    }
    fn gasto(&self) -> f64 {
        0.0
    }
}
