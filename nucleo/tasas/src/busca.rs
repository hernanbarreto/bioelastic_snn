//! ¿Habrá una manera mejor? Cuando ya sabe y le sobra, prueba lo que nunca probó (`mundo/busca.py`).

use std::collections::{HashMap, HashSet};

/// Las líneas del ojo encendidas a más de la mitad.
pub fn situacion(ve: &[f32]) -> Vec<u16> {
    ve.iter().enumerate().filter(|(_, x)| **x >= 0.5).map(|(i, _)| i as u16).collect()
}

#[derive(Clone)]
pub struct Busca {
    contrario: Vec<usize>,
    por_fallo: u64,
    veces: u64,
    /// Por situación, cuántas veces hizo cada acto, y cuáles ya probó ahí a propósito.
    hizo: HashMap<Vec<u16>, (Vec<u64>, Vec<bool>)>,
    /// Consecuencias en la vida, fallos de intentos en que buscó, y cuántos empezó.
    pub intentos: u64,
    pub fallos: u64,
    pub pruebas: u64,
    /// Por dónde pasó en este intento.
    anduvo: HashSet<Vec<u16>>,
    pub va: bool,
    /// Todavía se está apartando de lo que prefiere.
    sigue: bool,
    ultimo: Option<usize>,
}

impl Busca {
    pub fn nueva(contrario: Vec<usize>, por_fallo: u64, veces: u64) -> Self {
        Self { contrario, por_fallo, veces, hizo: HashMap::new(), intentos: 0, fallos: 0, pruebas: 0, anduvo: HashSet::new(), va: false, sigue: false, ultimo: None }
    }

    /// El acto que hace: el que iba a hacer, o uno que casi nunca hizo acá.
    pub fn elige(&mut self, ve: &[f32], a: usize, puede: bool) -> usize {
        let k = situacion(ve);
        self.sigue = !self.anduvo.contains(&k) && self.sigue; // volver por donde vino no es nuevo
        self.anduvo.insert(k.clone());
        let (h, probo) = self.hizo.entry(k).or_insert_with(|| (vec![0; self.contrario.len()], vec![false; self.contrario.len()]));
        let mut a = a;
        if self.sigue || !self.va && puede && self.intentos >= self.por_fallo * (self.fallos + 1) {
            let (n, u) = (h.iter().sum::<u64>(), self.ultimo.filter(|_| self.sigue));
            let otro = |q: &usize| u.is_none_or(|u| *q != self.contrario[u]); // sin deshacer lo último
            let menos = |q: &usize| (h[*q], Some(*q) != u); // lo que menos hizo, y a igualdad sigue
            // pendiente: lo que hizo pocas veces, o muy pocas de las que estuvo ahí, y nunca a propósito. Para empezar, en un lugar que conoce
            let pocas = |q: &usize| (h[*q] < self.veces || self.veces * h[*q] <= n) && !probo[*q];
            let falta = (0..h.len()).filter(|_| self.sigue || n >= self.veces).filter(otro).filter(pocas).min_by_key(menos);
            self.sigue = falta.is_some();
            if let Some(q) = falta {
                a = q;
                self.ultimo = Some(q);
                probo[q] = true;
                self.pruebas += !self.va as u64;
                self.va = true;
            }
        }
        h[a] += 1;
        a
    }

    /// Cobró o falló: terminó el intento.
    pub fn termina(&mut self, bien: bool) {
        self.intentos += 1;
        self.fallos += (self.va && !bien) as u64;
        self.va = false;
        self.sigue = false;
        self.anduvo.clear();
    }
}
