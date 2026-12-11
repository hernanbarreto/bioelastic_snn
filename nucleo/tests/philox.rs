//! Vectores de respuesta conocida de Random123 (kat_vectors, philox4x32 con 10 rondas).
use nucleo_dendritas::philox::philox4x32_10;

#[test]
fn philox4x32_10_kat() {
    assert_eq!(philox4x32_10([0, 0, 0, 0], [0, 0]), [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
    assert_eq!(philox4x32_10([u32::MAX; 4], [u32::MAX; 2]), [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]);
    assert_eq!(
        philox4x32_10([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0]),
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    );
}

use nucleo_dendritas::philox::{u01, Contador, ENTRADA};
use nucleo_dendritas::Azar;

/// Cada entrada recibe una palabra distinta: la entrada j es la palabra j % 4 del bloque j / 4,
/// ningún par (bloque, palabra) se repite, y el valor no depende del orden de los sorteos ni de
/// qué entradas se saltean (el caché sólo evita recalcular).
#[test]
fn cada_entrada_recibe_una_palabra_distinta() {
    let n = 1001;
    for &(clave, pres, t) in &[(12345u64, 0u64, 0usize), (7, 3, 99), (u64::MAX, 1 << 33, 4)] {
        let directo = |j: usize| u01(Contador::new(clave, pres).bloque(t, ENTRADA, j / 4)[j % 4]);
        let mut az = Contador::new(clave, pres);
        let en_orden: Vec<f32> = (0..n).map(|j| az.entrada(t, j)).collect();
        let mut pares = std::collections::HashSet::new();
        for (j, &v) in en_orden.iter().enumerate() {
            assert_eq!(v.to_bits(), directo(j).to_bits());
            assert!(pares.insert((j / 4, j % 4)));
        }
        // las cuatro entradas de un bloque reciben valores distintos (palabras independientes)
        let distintos = en_orden.chunks(4).filter(|c| {
            let mut v: Vec<u32> = c.iter().map(|x| x.to_bits()).collect();
            v.sort();
            v.dedup();
            v.len() == c.len()
        }).count();
        assert!(distintos as f64 >= 0.999 * en_orden.chunks(4).count() as f64);
        // al revés y salteando: mismos valores
        let mut az2 = Contador::new(clave, pres);
        for j in (0..n).rev().step_by(3) {
            assert_eq!(az2.entrada(t, j).to_bits(), en_orden[j].to_bits());
        }
        // otro paso: otros valores
        let mut az3 = Contador::new(clave, pres);
        assert_ne!(az3.entrada(t + 1, 5).to_bits(), en_orden[5].to_bits());
    }
}
