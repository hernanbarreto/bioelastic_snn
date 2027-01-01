//! ¿Habrá una manera mejor? Cuando ya sabe y le sobra, prueba lo que nunca probó (`mundo/busca.py`).

use std::collections::HashMap;

const VEINTE: u64 = 20;

#[derive(Clone)]
pub struct Busca {
    contrario: Vec<usize>,
    por_fallo: u64,
    /// Por situación, cuántas veces hizo cada acto, y cuáles ya probó ahí a propósito.
    hizo: HashMap<Vec<u16>, (Vec<u64>, Vec<bool>)>,
    /// Consecuencias en la vida, fallos de intentos en que buscó, y cuántos empezó.
    pub intentos: u64,
    pub fallos: u64,
    pub pruebas: u64,
    pub va: bool,
    ultimo: Option<usize>,
}

impl Busca {
    pub fn nueva(contrario: Vec<usize>, por_fallo: u64) -> Self {
        Self { contrario, por_fallo, hizo: HashMap::new(), intentos: 0, fallos: 0, pruebas: 0, va: false, ultimo: None }
    }

    /// El acto que hace: el que iba a hacer, o uno que casi nunca hizo acá.
    pub fn elige(&mut self, ve: &[f32], a: usize, puede: bool) -> usize {
        let k: Vec<u16> = ve.iter().enumerate().filter(|(_, x)| **x >= 0.5).map(|(i, _)| i as u16).collect();
        let (h, probo) = self.hizo.entry(k).or_insert_with(|| (vec![0; self.contrario.len()], vec![false; self.contrario.len()]));
        let (mut a, mut empieza) = (a, false);
        if !self.va && puede && self.intentos >= self.por_fallo * (self.fallos + 1) {
            let n = h.iter().sum::<u64>();
            if let Some(q) = (0..h.len()).filter(|q| VEINTE * (h[*q] + 1) <= n && !probo[*q]).min_by_key(|q| h[*q]) {
                a = q;
                (self.va, self.ultimo, empieza) = (true, Some(q), true);
                probo[q] = true;
                self.pruebas += 1;
            }
        }
        if self.va && !empieza {
            let nunca = |q: usize| h[q] == 0 && self.ultimo.is_none_or(|u| q != self.contrario[u]);
            a = self.ultimo.filter(|u| nunca(*u)).or_else(|| (0..h.len()).find(|q| nunca(*q))).unwrap_or(a);
            self.ultimo = Some(a);
        }
        h[a] += 1;
        a
    }

    /// Cobró o falló: terminó el intento.
    pub fn termina(&mut self, bien: bool) {
        self.intentos += 1;
        self.fallos += (self.va && !bien) as u64;
        self.va = false;
    }
}
