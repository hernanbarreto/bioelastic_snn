//! Lee de la entrada un pedido por línea, {"suelta": {...}} o {"desafios": {...}}, y escribe el resultado de cada uno en una línea.

mod agentes;
mod red;
mod vida;

use std::io::{BufRead, Write};

#[derive(serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Pedido {
    Suelta(vida::ConfSuelta),
    Desafios(vida::ConfDesafios),
}

fn main() {
    let mut sale = std::io::stdout().lock();
    for linea in std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
        let r = serde_json::from_str(&linea).map_err(|e| e.to_string()).and_then(|p| match p {
            Pedido::Suelta(c) => vida::suelta(c),
            Pedido::Desafios(c) => vida::desafios(c),
        });
        let r = r.unwrap_or_else(|e| serde_json::json!({ "error": e }));
        writeln!(sale, "{r}").unwrap();
        sale.flush().unwrap();
    }
}
