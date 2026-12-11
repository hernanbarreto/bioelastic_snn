//! Esqueleto del paso a GPU (sin implementar).
//!
//! Qué queda preparado:
//!   - `Backend`: las cinco fases de un paso de `run_layers` como operaciones separadas, que es
//!     la forma en que se lanzan en GPU (un kernel por fase y capa; el paso de tiempo es un lazo
//!     del anfitrión o un grafo CUDA).
//!   - `Cpu`: la referencia (el núcleo actual de lib.rs). Toda implementación GPU se valida
//!     contra ella con el mismo test bit a bit.
//!   - `Cuda` (característica `cuda`): tipos y firmas; cada método devuelve `NoImplementado`.
//!
//! Mapa fase -> kernel previsto (una red densa por capas como la de dendritas):
//!   1. entrada de Poisson            un hilo por entrada
//!   2. corriente por eventos          un bloque por unidad postsináptica; recorre la lista de
//!                                     eventos de la capa de abajo (sin atómicos: cada bloque es
//!                                     dueño de su suma, orden determinista)
//!      soma, umbral, ráfaga           un hilo por neurona; compactación de eventos con un scan
//!   3. apicales (SST, feedback)       como 2, de arriba hacia abajo
//!   4. trazas y tasas                 un hilo por neurona; media por ensamble con reducción
//!   5. plasticidad                    un hilo por sinapsis de las columnas de los eventos
//!
//! Requisitos para que la GPU sea bit a bit igual a la CPU:
//!   a. Azar por contador (hecho: `Contador`, Philox4x32-10): cada número depende sólo de
//!      (semilla, presentación, paso, flujo, capa, neurona), no del orden de las llamadas. Un
//!      kernel puede calcular el mismo bloque Philox en cada hilo (es el de cuRAND).
//!   b. Reducciones (PV, sumas de corriente): en orden secuencial fijo o en árbol fijo, el mismo
//!      en CPU y GPU; y nvcc con -fmad=false (sin contracción a FMA), como aquí -ffp-contract=off.

use crate::{Contador, Layer, Params};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    NoImplementado,
}

/// Una fase de un paso de simulación, sobre todas las capas.
pub trait Backend {
    fn nombre(&self) -> &'static str;
    /// Una presentación completa de `p.t` pasos (equivalente a `run_layers`).
    fn presentacion(&mut self, ly: &mut [Layer], p: &Params, rng: &mut Contador, x: &[f32], label: i32, classes: i32, learn: bool) -> Result<i32, Error>;
}

/// Referencia: el núcleo de CPU.
pub struct Cpu;

impl Backend for Cpu {
    fn nombre(&self) -> &'static str {
        "cpu"
    }
    fn presentacion(&mut self, ly: &mut [Layer], p: &Params, rng: &mut Contador, x: &[f32], label: i32, classes: i32, learn: bool) -> Result<i32, Error> {
        Ok(crate::run_layers(ly, p, rng, x, label, classes, learn))
    }
}

/// Backend CUDA: anfitrión en Rust (cudarc o cust cargan PTX); kernels en CUDA C++ al
/// principio (lo maduro) y en Rust (cuda-oxide / cutile-rs) cuando dejen de ser alfa.
#[cfg(feature = "cuda")]
pub struct Cuda {
    /// Dispositivo elegido (índice CUDA).
    pub dispositivo: usize,
}

#[cfg(feature = "cuda")]
impl Backend for Cuda {
    fn nombre(&self) -> &'static str {
        "cuda"
    }
    fn presentacion(&mut self, _ly: &mut [Layer], _p: &Params, _rng: &mut Contador, _x: &[f32], _label: i32, _classes: i32, _learn: bool) -> Result<i32, Error> {
        Err(Error::NoImplementado)
    }
}
