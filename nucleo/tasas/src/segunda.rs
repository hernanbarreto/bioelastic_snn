//! Un segundo intento desde el nacimiento (`ramas.segunda`; candidata, solo en el núcleo mientras es diseño).
//!
//! Quedar en una solución lenta es suerte de los primeros pasos, y desde adentro no se nota: no hay con qué comparar. Apenas la primera solución alcanza y hay
//! reserva, la red aprende otra desde como nació, no desde una copia, que arranca en el mismo pozo.
//!
//!   por ratos   la segunda actúa mientras la reserva no baja a hambre plena; entonces la primera vuelve, termina lo que haya empezado y llena la reserva. Sigue
//!               la segunda cuando está llena otra vez.
//!   tope        lo que gastó la primera en nacer, desde el primer paso hasta que alcanzó. Ningún número puesto a mano.
//!   compara     las dos quietas y con su jugada preferida, una vez cada una, de cobro a cobro. Gana la segunda si falla menos o cobra gastando menos, con la
//!               evidencia de siempre, 20 a 1. Si con ese mismo tope no se distinguen, queda la primera.

use crate::ramas::{evidencia, Pesos, Vivos};
use crate::suficiencia::Suficiencia;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fase {
    /// Todavía no hay una primera que alcance.
    Nace,
    /// Juega la primera, y espera a tener la reserva llena.
    Espera,
    /// Juega y aprende la segunda.
    Aprende,
    Compara,
    Listo,
}

#[derive(Clone)]
pub struct Segunda {
    pub fase: Fase,
    /// Cómo nació la red; después, la segunda.
    pub otra: Pesos,
    /// De qué rama es la primera.
    de: usize,
    tope: f64,
    gasto: f64,
    /// Lo gastado desde el último cobro.
    llevo: f64,
    turno_otra: bool,
    /// Ya gastó en aprenderla lo que tenía: se compara.
    formada: bool,
    /// De a pares: el costo de la primera que espera el de la segunda. Cuántos pares, y en cuántos gastó menos la segunda.
    costo: Option<f64>,
    pub n: f64,
    pub k: f64,
    /// Cuántas veces cobró la segunda mientras aprendía.
    pub cobros: u64,
    corrida: bool,
    cuerpo: bool,
    /// Hasta qué reserva juega la segunda: la más baja que la red ya vivió mientras nacía la primera. Donde estuvo, sabe que sobrevive. Más de 0, para medir: esa parte
    /// de la que le alcanza.
    piso: f64,
    vivida: f64,
    /// Fallos y oportunidades de cada una mientras se comparan: la primera y la segunda.
    pub f: [(i64, f64); 2],
    umbral: f64,
}

/// Logaritmo de la evidencia de que k de n no es una moneda, sino más de la mitad.
fn mas(k: f64, n: f64) -> f64 {
    let v = [0.6f64, 0.7, 0.8, 0.9, 0.95].map(|p| k * (2.0 * p).ln() + (n - k) * (2.0 * (1.0 - p)).ln());
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + (v.iter().map(|x| (x - m).exp()).sum::<f64>() / 5.0).ln()
}

/// Qué hay que hacer con los pesos.
pub enum Pone {
    Nada,
    Primera(&'static str),
    Otra(&'static str),
    /// La segunda pasa a ser la guardada.
    Adopta,
}

impl Segunda {
    pub fn nueva(nacio: Pesos, corrida: bool, piso: f64, cuerpo: bool) -> Self {
        Self { fase: Fase::Nace, otra: nacio, de: 0, tope: 0.0, gasto: 0.0, llevo: 0.0, turno_otra: false, formada: false, costo: None, n: 0.0, k: 0.0, cobros: 0, corrida, cuerpo, piso, vivida: f64::INFINITY, f: [(0, 0.0); 2], umbral: 20f64.ln() }
    }

    /// Juega y aprende la segunda: lo que sabe la primera no la calla.
    pub fn aprende(&self) -> bool {
        self.fase == Fase::Aprende
    }

    pub fn juega_otra(&self) -> bool {
        self.fase == Fase::Aprende || (self.fase == Fase::Compara && self.turno_otra)
    }

    /// Para comparar, cada una con su jugada preferida.
    pub fn preferida(&self) -> bool {
        self.fase == Fase::Compara
    }

    /// La practica espera a que termine.
    pub fn ocupada(&self) -> bool {
        matches!(self.fase, Fase::Espera | Fase::Aprende | Fase::Compara)
    }

    /// Lo que gastó en este paso, también antes de que haya ramas.
    pub fn gasta(&mut self, suf: &Suficiencia) {
        if self.fase == Fase::Nace {
            self.tope += suf.gasto_paso;
            self.vivida = self.vivida.min(suf.energia);
        }
    }

    /// Un paso con la rama `o` abierta, que alcanza (o ninguna). `sabe`: si lo que juega sigue alcanzando.
    pub fn paso(&mut self, v: &Vivos, suf: &Suficiencia, o: Option<usize>, sabe: bool) -> Pone {
        let Some(o) = o else { return Pone::Nada };
        if self.fase == Fase::Listo {
            return Pone::Nada;
        }
        if self.fase == Fase::Nace {
            (self.fase, self.de) = (Fase::Espera, o);
            return Pone::Nada;
        }
        if self.de != o {
            return Pone::Nada; // es otra situación: espera a volver a esta
        }
        let (llena, hambre) = (suf.energia >= suf.e_eq, suf.energia <= if self.piso < 0.0 { self.vivida } else { self.piso * suf.e_eq });
        self.llevo += suf.gasto_paso;
        match self.fase {
            Fase::Espera if suf.cobro && llena && sabe => {
                self.llevo = 0.0;
                if std::mem::take(&mut self.cuerpo) {
                    let nacio = std::mem::replace(&mut self.otra, v.copia());
                    (self.otra.wa, self.otra.wc) = (nacio.wa, nacio.wc);
                }
                if !self.formada && self.gasto >= self.tope {
                    (self.formada, self.gasto) = (true, 0.0); // y compararlas no puede costar más que lo que costó aprenderla
                }
                (self.fase, self.turno_otra) = if self.formada { (Fase::Compara, true) } else { (Fase::Aprende, false) };
                Pone::Otra(if self.formada { "compara la segunda" } else { "segunda" })
            }
            Fase::Aprende => {
                self.gasto += suf.gasto_paso;
                self.cobros += suf.cobro as u64;
                if !self.corrida && (hambre || self.piso >= 0.0 && (suf.fallo || !sabe)) || self.gasto >= self.tope && suf.cobro {
                    self.otra = v.copia();
                    self.fase = Fase::Espera;
                    return Pone::Primera("la primera");
                }
                Pone::Nada
            }
            Fase::Compara => {
                self.gasto += suf.gasto_paso;
                let q = &mut self.f[self.turno_otra as usize];
                q.1 += 1.0 / suf.oportunidad();
                let corta = suf.fallo || self.turno_otra && (hambre || !sabe) && !suf.cobro; // la reserva es de la primera
                q.0 += corta as i64;
                if !suf.cobro && !corta {
                    return Pone::Nada;
                }
                let c = if corta { f64::INFINITY } else { self.llevo };
                self.llevo = 0.0;
                if self.turno_otra {
                    self.costo = Some(c);
                } else if let Some(otra) = self.costo.take() {
                    if otra != c {
                        self.n += 1.0;
                        self.k += (otra < c) as u8 as f64;
                    }
                }
                let ([(ka, na), (kb, nb)], u) = (self.f, self.umbral);
                let peor = evidencia(kb, nb, ka, na) >= u || mas(self.n - self.k, self.n) >= u;
                let mejor = evidencia(ka, na, kb, nb) >= u || mas(self.k, self.n) >= u;
                if mejor != peor && mejor {
                    self.fase = Fase::Listo;
                    return Pone::Adopta;
                }
                if peor || self.gasto >= self.tope {
                    self.fase = Fase::Listo;
                    return Pone::Primera(if peor { "gana la primera" } else { "no se distinguen" });
                }
                if self.turno_otra {
                    self.turno_otra = false;
                    return Pone::Primera("");
                }
                if !llena {
                    return Pone::Nada; // la primera sigue hasta llenar la reserva
                }
                self.turno_otra = true;
                Pone::Otra("")
            }
            _ => Pone::Nada,
        }
    }

    /// Cambió la situación, o se la examina: la segunda queda guardada y espera.
    pub fn suspende(&mut self, v: &Vivos) -> bool {
        let jugaba = self.juega_otra();
        if self.fase == Fase::Aprende {
            self.otra = v.copia();
        }
        if self.ocupada() {
            (self.fase, self.turno_otra, self.costo) = (Fase::Espera, false, None);
        }
        jugaba
    }
}
