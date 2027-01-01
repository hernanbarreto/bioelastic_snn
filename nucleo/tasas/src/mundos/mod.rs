//! Los mundos. La energía la escribe solo el mundo: el basal, los spikes y las sinapsis cuestan, y el juego paga o cobra.

pub mod acrobot;
pub mod atrapar;
pub mod breakout;
pub mod buscar;
pub mod carro;
pub mod desafios;
pub mod montana;
pub mod pong;
pub mod w4;

/// Lo que cobra vivir un paso, igual en todos los mundos de juego.
#[derive(Clone, Copy, Debug)]
pub struct Economia {
    pub basal: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub e_max: f64,
}

impl Economia {
    #[inline]
    pub fn gasto(&self, spikes: f64, sinapsis: f64) -> f64 {
        self.basal + self.por_spike * spikes + self.por_sinapsis * sinapsis
    }
}

/// Un episodio terminado: [inicio, fin, retorno, largo, terminado].
pub type Episodio = (u64, u64, f64, u64, bool);

/// Lo que un juego le da al agente: la codificación, el símbolo que la red anticipa y la energía.
pub trait Mundo {
    fn n_sentidos(&self) -> usize;
    fn n_actos(&self) -> usize;
    /// Escribe la corriente sensorial de ahora (x llega en 0) con la copia del último acto (-1: ninguno).
    fn codificar(&mut self, previa: i64, x: &mut [f64]);
    /// El símbolo que llega con la observación de ahora, si hay; se pide una vez por paso y antes de `codificar`.
    fn simbolo(&mut self) -> Option<usize>;
    fn energia(&self) -> f64;
    fn paso(&mut self, accion: usize, spikes: f64, sinapsis: f64);
    fn t(&self) -> u64;
    fn gasto(&self) -> f64;
    fn vivo(&self) -> bool {
        true
    }
    fn episodios(&self) -> &[Episodio] {
        &[]
    }
    /// Solo diagnóstico: a cuántas columnas va a caer, cuántas veces más se mueve la paleta antes, y por acto si pierde, si rompe y qué se vería después.
    #[allow(clippy::type_complexity)]
    fn si_hiciera(&self) -> Option<(i32, i32, Vec<(bool, bool, Vec<f64>)>)> {
        None
    }
    /// Solo diagnóstico: a cuántas columnas va a caer y cuántas veces más se mueve la paleta antes.
    fn margen(&self) -> Option<(i32, i32)> {
        None
    }
    /// Solo diagnóstico: el acto que haría ahora un programa que sabe jugar, si el mundo lo tiene.
    fn maestro(&self) -> Option<usize> {
        None
    }
}
