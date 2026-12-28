//! Las vidas: un juego suelto o una vida de desafíos, los mismos mundos que vive la red, y el examen final de una copia congelada.

use nucleo_tasas::mate::Funciones;
use nucleo_tasas::mundos::desafios::{Bases, Desafio, Desafios};
use nucleo_tasas::mundos::{acrobot, atrapar, breakout, carro, montana, pong, Mundo};
use serde_json::{json, Map, Value};

use crate::agentes::{crear, Agente, Conf, Modo, Paso};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(tag = "tipo", content = "cfg", rename_all = "lowercase")]
pub enum ConfMundo {
    Pong(pong::Conf),
    Carro(carro::Conf),
    Montana(montana::Conf),
    Acrobot(acrobot::Conf),
    Atrapar(atrapar::Conf),
    Breakout(breakout::Conf),
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Premio {
    /// La recompensa publicada de cada juego.
    Juego,
    /// +1 si el intento salió y −1 si falló, y nada en el medio: el intento termina ahí.
    Intento,
}

/// Lo que ven y cobran los rivales, igual en los dos tipos de vida.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trato {
    pub premio: Premio,
    /// Agrega a la entrada el símbolo que la red aprende a anticipar.
    pub simbolo: bool,
}

enum Juego {
    Carro(carro::Carro),
    Montana(montana::Montana),
    Acrobot(acrobot::Acrobot),
    Atrapar(atrapar::Atrapar),
    Pong(pong::Pong),
    Breakout(breakout::Breakout),
    Desafios(Box<Desafios>),
}

/// Qué juego se juega ahora, para saber qué paga.
#[derive(Clone, Copy, PartialEq)]
enum Paga {
    PorPaso(f32),
    PorIntento,
}

struct Lugar {
    j: Juego,
    trato: Trato,
    crudo: bool,
    previa: i64,
    y: Vec<f64>,
}

macro_rules! con {
    ($s:expr, $m:ident => $e:expr) => {
        match $s {
            Juego::Carro($m) => $e,
            Juego::Montana($m) => $e,
            Juego::Acrobot($m) => $e,
            Juego::Atrapar($m) => $e,
            Juego::Pong($m) => $e,
            Juego::Breakout($m) => $e,
            Juego::Desafios($m) => $e,
        }
    };
}

impl Lugar {
    fn nuevo(j: Juego, trato: Trato, crudo: bool) -> Self {
        let n = con!(&j, m => m.n_sentidos());
        Self { j, trato, crudo, previa: -1, y: vec![0.0; n] }
    }

    fn suelto(m: &ConfMundo, semilla: u64, trato: Trato, crudo: bool, fx: Funciones) -> Self {
        let j = match m.clone() {
            ConfMundo::Carro(c) => Juego::Carro(carro::Carro::nuevo(c, semilla, fx)),
            ConfMundo::Montana(c) => Juego::Montana(montana::Montana::nueva(c, semilla, fx)),
            ConfMundo::Acrobot(c) => Juego::Acrobot(acrobot::Acrobot::nuevo(c, semilla, fx)),
            ConfMundo::Atrapar(c) => Juego::Atrapar(atrapar::Atrapar::nuevo(c, semilla)),
            ConfMundo::Breakout(c) => Juego::Breakout(breakout::Breakout::nuevo(c, semilla)),
            ConfMundo::Pong(c) => Juego::Pong(pong::Pong::nuevo(c, semilla, fx)),
        };
        Self::nuevo(j, trato, crudo)
    }

    fn actos(&self) -> usize {
        con!(&self.j, m => m.n_actos())
    }

    fn mirar(&mut self, x: &mut Vec<f32>) -> Result<(), String> {
        x.clear();
        if self.crudo {
            match &self.j {
                Juego::Carro(m) => x.extend(m.obs.map(|v| v as f32)),
                Juego::Montana(m) => x.extend([m.x as f32, m.v as f32]),
                Juego::Acrobot(m) => x.extend(m.crudo().map(|v| v as f32)),
                _ => return Err("sin observación cruda".into()),
            }
            return Ok(());
        }
        let s = con!(&mut self.j, m => m.simbolo());
        self.y.fill(0.0);
        con!(&mut self.j, m => m.codificar(self.previa, &mut self.y));
        x.extend(self.y.iter().map(|v| *v as f32));
        if self.trato.simbolo {
            x.extend((0..4).map(|i| (s == Some(i)) as u8 as f32));
        }
        Ok(())
    }

    /// (premio, terminó, cortado por tiempo).
    fn paso(&mut self, a: usize) -> (f32, bool, bool) {
        self.previa = a as i64;
        let paga = |juego: &str| match juego {
            "carro" => Paga::PorPaso(1.0),
            "montana" | "acrobot" => Paga::PorPaso(-1.0),
            _ => Paga::PorIntento,
        };
        // el intento que terminó, si terminó uno, y si el juego sigue después de él
        let (paga, intento, sigue, fin) = match &mut self.j {
            Juego::Carro(m) => {
                m.paso(a, 0.0, 0.0);
                (paga("carro"), m.nuevo.then_some(m.corte), false, m.fin)
            }
            Juego::Montana(m) => {
                m.paso(a, 0.0, 0.0);
                (paga("montana"), m.nuevo.then_some(m.fin), false, m.fin)
            }
            Juego::Acrobot(m) => {
                m.paso(a, 0.0, 0.0);
                (paga("acrobot"), m.nuevo.then_some(m.fin), false, m.fin)
            }
            Juego::Atrapar(m) => {
                m.paso(a, 0.0, 0.0);
                (paga("atrapar"), m.fin.then_some(m.r > 0.0), false, m.fin)
            }
            Juego::Pong(m) => {
                m.paso(a, 0.0, 0.0);
                (paga("pong"), (m.golpe || m.error).then_some(m.golpe), m.golpe, m.error)
            }
            // cada ladrillo paga y cada pérdida termina; por intento, además, la pérdida cuesta
            Juego::Breakout(m) => {
                m.paso(a, 0.0, 0.0);
                let pierde = if m.fin && self.trato.premio == Premio::Intento { 1.0 } else { 0.0 };
                return (m.r as f32 - pierde, m.fin, false);
            }
            Juego::Desafios(m) => {
                let juego = m.juego().to_string();
                m.paso(a, 0.0, 0.0);
                let i = m.intento.map(|x| x == 1);
                let fin = match juego.as_str() {
                    "carro" => i == Some(false),
                    "montana" => i == Some(true),
                    "pong" => i == Some(false),
                    _ => i.is_some(),
                };
                (paga(&juego), i, juego == "pong" && i == Some(true), fin)
            }
        };
        let r = intento.map_or(0.0, |x| if x { 1.0 } else { -1.0 });
        if self.trato.premio == Premio::Intento {
            return (r, intento.is_some() && !sigue, false);
        }
        match paga {
            Paga::PorPaso(p) => (p, fin, intento.is_some() && !fin),
            Paga::PorIntento => (r, fin, false),
        }
    }

    fn resumen(&self) -> Value {
        match &self.j {
            Juego::Pong(m) => json!({"eventos": m.eventos, "nivel_final": m.nivel}),
            Juego::Desafios(_) => Value::Null,
            j => json!({"episodios": con!(j, m => m.episodios())}),
        }
    }
}

/// Una copia congelada en un mundo nuevo.
fn examinar(ag: &dyn Agente, mut l: Lugar, pasos: u64, modo: Modo) -> Result<Lugar, String> {
    let mut q = ag.clonar();
    let mut x = Vec::new();
    let mut t = 0;
    while !(matches!(&l.j, Juego::Desafios(m) if m.fin) || t >= pasos) {
        l.mirar(&mut x)?;
        q.ver(0, &mut x, false);
        let a = q.actuar(0, &x, modo);
        l.paso(a);
        t += 1;
    }
    Ok(l)
}

const MODOS: [(&str, Modo); 2] = [("mejor", Modo::Mejor), ("azar", Modo::Azar)];

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfSuelta {
    /// Actos fijos en lugar de un aprendiz: devuelve lo que se vio en cada paso, para comparar el mundo con el de Python.
    #[serde(default)]
    pub actos: Vec<usize>,
    pub mundo: ConfMundo,
    pub semilla: u64,
    pub agente: Conf,
    pub trato: Trato,
    /// Pasos de toda la vida, sumando las copias.
    pub pasos: u64,
    pub examen: u64,
    /// La observación de Gymnasium y no el código de la red: para validarse contra lo publicado.
    #[serde(default)]
    pub crudo: bool,
    #[serde(default = "una")]
    pub copias: usize,
}

fn una() -> usize {
    1
}

pub fn suelta(c: ConfSuelta) -> Result<Value, String> {
    let fx = Funciones::propias();
    let sem = |i: usize| if c.copias == 1 { c.semilla } else { c.semilla * 1000 + i as u64 };
    let mut l: Vec<Lugar> = (0..c.copias).map(|i| Lugar::suelto(&c.mundo, sem(i), c.trato.clone(), c.crudo, fx)).collect();
    if !c.actos.is_empty() {
        let (m, mut x, mut ve) = (&mut l[0], Vec::new(), Vec::new());
        for a in &c.actos {
            m.mirar(&mut x)?;
            m.paso(*a);
            ve.push(x.clone());
        }
        return Ok(json!({"ve": ve, "episodios": con!(&m.j, m => m.episodios())}));
    }
    let mut xs = vec![Vec::new(); c.copias];
    l[0].mirar(&mut xs[0])?;
    let mut ag = crear(&c.agente, xs[0].len(), l[0].actos(), c.copias, c.semilla);
    for i in 0..c.copias {
        if i > 0 {
            l[i].mirar(&mut xs[i])?;
        }
        ag.ver(i, &mut xs[i], true);
    }
    let mut x2 = Vec::new();
    let mut t = 0;
    while t < c.pasos {
        for i in 0..c.copias {
            let a = ag.actuar(i, &xs[i], Modo::Vive);
            let (r, fin, corte) = l[i].paso(a);
            l[i].mirar(&mut x2)?;
            ag.ver(i, &mut x2, true);
            ag.aprender(i, Paso { r, fin, corte, x: &x2 });
            std::mem::swap(&mut xs[i], &mut x2);
            t += 1;
        }
    }
    let mut out = l[0].resumen();
    let mut ex = Map::new();
    if c.examen > 0 {
        for (n, m) in MODOS {
            let q = Lugar::suelto(&c.mundo, c.semilla + 500_000, c.trato.clone(), c.crudo, fx);
            ex.insert(n.into(), examinar(&*ag, q, c.examen, m)?.resumen());
        }
    }
    out["examen"] = Value::Object(ex);
    out["cuentas_por_paso"] = json!(ag.cuentas() / t as f64);
    out["numeros"] = json!(ag.numeros());
    Ok(out)
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfDesafios {
    pub guion: Vec<Desafio>,
    /// Los desafíos por nombre, para examinarlos.
    pub desafios: Vec<Desafio>,
    pub bases: Bases,
    #[serde(default)]
    pub ojo_propio: bool,
    pub semilla: u64,
    pub agente: Conf,
    pub trato: Trato,
    pub examen: u64,
}

pub fn desafios(c: ConfDesafios) -> Result<Value, String> {
    let fx = Funciones::propias();
    let g = &c.guion;
    let lugar = |guion: Vec<Desafio>, s: u64| -> Result<Lugar, String> {
        Ok(Lugar::nuevo(Juego::Desafios(Box::new(Desafios::nuevo(guion, c.bases.clone(), s, c.ojo_propio, 0.5, fx)?)), c.trato.clone(), false))
    };
    let sabe = |ag: &dyn Agente, nombres: &[&str]| -> Result<Value, String> {
        let mut o = Map::new();
        for n in nombres {
            let d = c.desafios.iter().find(|d| d.nombre == *n).ok_or_else(|| format!("no hay desafío {n:?}"))?;
            let d = Desafio { racha: None, tope: None, pasos: Some(c.examen), ..d.clone() };
            let mut v = Map::new();
            for (k, m) in MODOS {
                let l = examinar(ag, lugar(vec![d.clone()], c.semilla + 500_000)?, u64::MAX, m)?;
                let Juego::Desafios(m) = &l.j else { unreachable!() };
                let i = &m.fases[0].intentos;
                v.insert(k.into(), json!(media(i)));
                v.insert("n".into(), json!(i.len()));
            }
            v.insert("acierto".into(), v["mejor"].clone());
            o.insert(n.to_string(), Value::Object(v));
        }
        Ok(Value::Object(o))
    };
    let unicos = |k: usize| {
        let mut v: Vec<&str> = Vec::new();
        g[..k].iter().for_each(|d| if !v.contains(&d.nombre.as_str()) { v.push(&d.nombre) });
        v
    };
    let mut l = lugar(g.clone(), c.semilla)?;
    let (mut x, mut x2) = (Vec::new(), Vec::new());
    l.mirar(&mut x)?;
    let mut ag = crear(&c.agente, x.len(), 3, 1, c.semilla);
    ag.ver(0, &mut x, true);
    let (mut fases, mut k, mut c0, mut t) = (Vec::new(), 0, 0.0, 0u64);
    loop {
        let a = ag.actuar(0, &x, Modo::Vive);
        let (r, fin, corte) = l.paso(a);
        l.mirar(&mut x2)?;
        ag.ver(0, &mut x2, true);
        ag.aprender(0, Paso { r, fin, corte, x: &x2 });
        std::mem::swap(&mut x, &mut x2);
        t += 1;
        let Juego::Desafios(m) = &l.j else { unreachable!() };
        if !(m.fin || m.fases.len() - 1 > k) {
            continue;
        }
        let (f, i, d) = (&m.fases[k], &m.fases[k].intentos, &g[k]);
        let mut r = json!({
            "nombre": d.nombre, "t0": f.t0, "t1": f.t1, "domina": f.domina, "pasos": f.t1 - f.t0, "quedarse": d.quedarse, "acierto": media(i), "n": i.len(),
            "intentos": i.iter().map(|x| if x.1 == 1 { '1' } else { '0' }).collect::<String>(),
            "primeros": i.iter().take(40).map(|x| x.1).collect::<Vec<_>>(), "cuentas": ag.cuentas() - c0,
        });
        c0 = ag.cuentas();
        if !d.visita && c.examen > 0 {
            r["sabe"] = sabe(&*ag, &unicos(k + 1))?;
        }
        fases.push(r);
        k += 1;
        if m.fin {
            break;
        }
    }
    let mut out = json!({"pasos": t, "fases": fases, "cuentas_por_paso": ag.cuentas() / t as f64, "numeros": ag.numeros()});
    if c.examen > 0 {
        out["sabe_final"] = sabe(&*ag, &unicos(g.len()))?;
    }
    Ok(out)
}

fn media(i: &[(u64, u8)]) -> f64 {
    if i.is_empty() { 0.0 } else { i.iter().filter(|x| x.1 == 1).count() as f64 / i.len() as f64 }
}
