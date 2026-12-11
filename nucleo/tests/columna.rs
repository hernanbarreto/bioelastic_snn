//! columna_segura y columna_rapida dan lo mismo bit a bit (y la rápida rechaza lo que no entra).
use nucleo_dendritas::{columna_rapida, columna_segura};

fn datos(n: usize, s: u64) -> Vec<f32> {
    let mut z = s;
    (0..n)
        .map(|_| {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((z >> 40) as f32 / 16777216.0 - 0.5) * 3.0
        })
        .collect()
}

#[test]
fn iguales_bit_a_bit() {
    for (filas, uu) in [(1, 1), (1, 7), (5, 1), (784, 300), (300, 10), (8, 8), (13, 31)] {
        for v in [0, uu / 2, uu - 1] {
            for (k, &d) in [0.0f32, 1e-3, -2.5, 7.0e-12].iter().enumerate() {
                let x = datos(filas, 3 + k as u64);
                let mut a = datos(filas * uu + 5, 11);
                let mut b = a.clone();
                columna_segura(&mut a, uu, v, &x, d);
                columna_rapida(&mut b, uu, v, &x, d);
                assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "filas {filas} uu {uu} v {v}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "no caben")]
fn rechaza_matriz_chica() {
    let mut m = vec![0.0f32; 10];
    columna_rapida(&mut m, 4, 1, &[1.0, 2.0, 3.0], 1.0);
}

#[test]
#[should_panic(expected = "fuera de")]
fn rechaza_columna_fuera() {
    let mut m = vec![0.0f32; 12];
    columna_rapida(&mut m, 4, 4, &[1.0, 2.0, 3.0], 1.0);
}
