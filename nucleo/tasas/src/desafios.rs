//! La vida de `experiments/exp_desafios.py` (vivir): los desafíos, los exámenes con copias congeladas, el injerto y lo que se mide.

use serde_json::{json, Map, Value};

use crate::senales::ConfLogro;
use crate::agente::Agente;
use crate::blas::{ddot, dgemv};
use crate::cerebro::{Cerebro, ConfCerebro, Genes};
use crate::mate::Funciones;
use crate::mundos::desafios::{Bases, Desafio, Desafios};
use crate::mundos::Mundo;
use crate::suma::{suma, suma64};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfVidaDesafios {
    pub guion: Vec<Desafio>,
    /// Cuántos del principio son fases y no visitas.
    pub n_fases: usize,
    /// Los desafíos por nombre, para examinarlos.
    pub desafios: Vec<Desafio>,
    pub bases: Bases,
    pub ojo_propio: bool,
    pub semilla: u64,
    pub genes: Genes,
    pub cerebro: ConfCerebro,
    pub tendencia: f64,
    /// El resultado del propio desafío como premio.
    #[serde(default)]
    pub logro: Option<ConfLogro>,
    /// Pasos de cada examen; 0: no se examina.
    pub examen: u64,
    /// Pasos de los exámenes de cada rama borrada.
    pub examen_borradas: u64,
    pub serie: u64,
    pub adelanto: bool,
    pub injerto: bool,
    pub politica: bool,
    /// Devuelve lo que se veía y los pesos al dominar cada desafío.
    pub fotos: bool,
    pub cobro: f64,
}

const P_SPK: f64 = 1.0e-6;
const P_SYN: f64 = 4.0e-8;

#[derive(Clone, Copy)]
struct Cuentas {
    energia: f64,
    repasos: f64,
    reposo: f64,
    sesgo: f64,
}

fn cuentas(c: &Cerebro) -> Cuentas {
    let q = &c.cuenta;
    let syn = q.syn_red + q.syn_lectura + q.syn_lateral + (0.0 + q.syn_ramas);
    Cuentas { energia: P_SPK * q.spk_aprender + P_SYN * syn, repasos: q.repasos, reposo: q.pasos_sabe, sesgo: q.sesgo_explorar }
}

/// Lo que decide (el actor y el crítico) y la corteza.
fn pesos(c: &Cerebro) -> [Vec<f64>; 2] {
    [c.wa.iter().chain(&c.wc).copied().collect(), c.red.w.iter().map(|v| *v as f64).collect()]
}

fn norma(x: &[f64]) -> f64 {
    ddot(x, x).sqrt()
}

fn cambio(ahora: &[f64], antes: &[f64]) -> f64 {
    let d: Vec<f64> = ahora.iter().zip(antes).map(|(a, b)| a - b).collect();
    norma(&d) / (norma(antes) + 1e-12)
}

/// Pasos hasta la primera racha de cada largo.
fn rachas(intentos: &[(u64, u8)], t0: u64) -> Value {
    let mut out = Map::new();
    let mut c = 0;
    for (t, x) in intentos {
        c = if *x == 1 { c + 1 } else { 0 };
        if [10, 20, 30, 40, 60].contains(&c) {
            out.entry(c.to_string()).or_insert(json!(t - t0));
        }
    }
    Value::Object(out)
}

fn media(aciertos: usize, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        aciertos as f64 / n as f64
    }
}

/// Una copia congelada de la red juega un desafío: (acierto, intentos). Mide lo que sabe.
#[allow(clippy::too_many_arguments)]
fn examinar(ag: &Agente, d: &Desafio, pasos: u64, b: &Bases, semilla: u64, propio: bool, cobro: f64, fx: Funciones) -> Result<(f64, usize), String> {
    let nombre = d.nombre.clone();
    let d = Desafio { racha: None, tope: None, pasos: Some(pasos), ..d.clone() };
    let mut q = ag.para_examen();
    let mut m = Desafios::nuevo(vec![d], b.clone(), semilla + 500_000, propio, 0.5, fx)?;
    let h0 = q.cerebro.ramas.as_ref().map_or((0, 0), |r| (r.historia.len(), r.t));
    let empieza = q.cerebro.ramas.as_ref().map(|r| (r.actual, r.actos.mapa.clone()));
    while !m.fin {
        let (a, s, y) = q.paso(&mut m);
        m.paso(a, s * cobro, y * cobro);
    }
    let i = &m.fases[0].intentos;
    if let (Ok(f), Some(r)) = (std::env::var("REV_EXAMEN"), q.cerebro.ramas.as_ref()) {
        use std::io::Write;
        let h: Vec<_> = r.historia[h0.0..].iter().map(|x| (x.0 - h0.1, x.1, x.2)).collect();
        let tira: String = i.iter().map(|x| if x.1 == 1 { '1' } else { '0' }).collect();
        let l = serde_json::json!({"s": semilla, "juego": m.fases.len(), "desafio": nombre, "t": h0.1, "empieza": empieza, "alcanza": r.r.iter().map(|&j| (j, r.todas[j].alcanza)).collect::<Vec<_>>(), "termina": (r.actual, &r.actos.mapa), "h": h, "tira": tira, "ac": media(aciertos(i), i.len())});
        writeln!(std::fs::OpenOptions::new().create(true).append(true).open(f).unwrap(), "{l}").unwrap();
    }
    Ok((media(aciertos(i), i.len()), i.len()))
}

fn aciertos(i: &[(u64, u8)]) -> usize {
    i.iter().filter(|x| x.1 == 1).count()
}

struct Examinador<'a> {
    c: &'a ConfVidaDesafios,
    fx: Funciones,
}

impl Examinador<'_> {
    fn desafio(&self, nombre: &str) -> Result<&Desafio, String> {
        self.c.desafios.iter().find(|d| d.nombre == nombre).ok_or_else(|| format!("no hay desafío {nombre:?}"))
    }

    /// La copia congelada juega un desafío: (acierto, intentos).
    fn examinar(&self, ag: &Agente, nombre: &str, pasos: u64) -> Result<(f64, usize), String> {
        let c = self.c;
        examinar(ag, self.desafio(nombre)?, pasos, &c.bases, c.semilla, c.ojo_propio, c.cobro, self.fx)
    }

    fn todos(&self, ag: &Agente, nombres: &[&str]) -> Result<Value, String> {
        let mut o = Map::new();
        for n in nombres {
            let (a, k) = self.examinar(ag, n, self.c.examen)?;
            o.insert(n.to_string(), json!({"acierto": a, "n": k}));
        }
        Ok(Value::Object(o))
    }

    /// Diagnóstico: el examen de cada desafío con cada mapa de actos, el derecho y el invertido, puesto en la abierta y en las guardadas.
    fn con_mapas(&self, ag: &Agente, nombres: &[&str]) -> Result<Value, String> {
        let mut o = Map::new();
        for x in nombres {
            let mut f = Vec::new();
            for mapa in [[0usize, 1, 2], [2, 1, 0]] {
                let mut z = ag.clone();
                z.cerebro.ramas.as_mut().unwrap().con_mapa(&mapa);
                f.push(self.examinar(&z, x, self.c.examen)?.0);
            }
            o.insert(x.to_string(), json!(f));
        }
        o.insert("mapa".into(), json!(ag.cerebro.ramas.as_ref().unwrap().actos.mapa));
        Ok(Value::Object(o))
    }

    /// Una rama guardada, sola y con la corteza de este momento.
    fn sola(&self, ag: &Agente, rama: usize, nombre: &str, pasos: u64) -> Result<f64, String> {
        let mut q = ag.clone();
        q.cerebro.solo_con(rama);
        Ok(self.examinar(&q, nombre, pasos)?.0)
    }
}

/// Las probabilidades de los actos en cada una de las percepciones x, sin aprender.
fn politica(c: &Cerebro, xs: &[Vec<f64>], fx: &Funciones) -> Vec<[f64; 3]> {
    let mut q = c.clone();
    q.congelar(false);
    xs.iter()
        .map(|x| {
            q.percibir(x);
            let mut z = [0.0; 3];
            dgemv(&q.wa, &q.phi, &mut z);
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            z.iter_mut().for_each(|v| *v -= max);
            fx.exp(&mut z);
            let s = suma(&z);
            z.map(|v| v / s)
        })
        .collect()
}

/// Las ocultas en cada percepción, sin aprender.
fn ocultas(c: &Cerebro, xs: &[Vec<f64>]) -> Vec<f64> {
    let mut q = c.clone();
    q.congelar(false);
    let mut h = Vec::new();
    for x in xs {
        q.percibir(x);
        h.extend_from_slice(q.ocultas_vistas());
    }
    h
}

/// Distancia de variación total media entre dos políticas, en las percepciones elegidas.
fn variacion(a: &[[f64; 3]], b: &[[f64; 3]], elegidas: &[usize]) -> Option<f64> {
    let d: Vec<f64> = elegidas.iter().map(|&i| suma64(3, &|j| (a[i][j] - b[i][j]).abs())).collect();
    (!d.is_empty()).then(|| 0.5 * (suma(&d) / d.len() as f64))
}

struct Lectura {
    rama: usize,
    desafio: String,
    t: u64,
    recien: f64,
    al_cerrar: Option<f64>,
}

fn unicos<'a>(x: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut v: Vec<&str> = Vec::new();
    for n in x {
        if !v.contains(&n) {
            v.push(n);
        }
    }
    v
}

pub fn correr_desafios(c: ConfVidaDesafios, fx: Funciones) -> Result<Value, String> {
    let g = &c.guion;
    crate::rev::empieza();
    let mut m = Desafios::nuevo(g.clone(), c.bases.clone(), c.semilla, c.ojo_propio, 0.5, fx)?;
    let mut ag = Agente::nuevo(&m, c.semilla, c.genes.clone(), c.cerebro.clone(), c.tendencia, fx)?.con_logro(&c.logro);
    let ex = Examinador { c: &c, fx };
    crate::rev::EJES.with(|n| n.borrow_mut().clone_from(&ag.cerebro.ejes));
    crate::rev::NACIO.with(|n| *n.borrow_mut() = (ag.cerebro.red.w.clone(), ag.cerebro.red.b.clone(), ag.cerebro.red.y.clone()));
    let lineas = Desafios::n_ojo(c.ojo_propio);
    let n = lineas + 3 + 2;
    let (mut fases, mut serie) = (Vec::new(), Vec::new());
    let (mut c0, mut w0) = (cuentas(&ag.cerebro), pesos(&ag.cerebro));
    let (mut cs, mut ws, mut fs, mut ts) = (c0, w0.clone(), 0u64, 0u64);
    let mut xs: Vec<Vec<f64>> = Vec::new();
    let mut pi: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut fotos: Vec<(String, Cerebro)> = Vec::new();
    let mut archivo = Map::new();
    let mut visto = vec![0f64; lineas + 3];
    let mut x = vec![0f64; n];
    let mut lectura: Vec<Lectura> = Vec::new();
    let mut borradas: Vec<Value> = Vec::new();
    let (mut largo_historia, mut k) = (0, 0);
    // diagnóstico, no cambia la vida: qué sabe cada rama sola, al guardarla y al cerrar cada fase
    let con_mapa = std::env::var_os("BIOELASTIC_CON_MAPA").is_some();
    let solas = std::env::var_os("BIOELASTIC_SOLAS").is_some();
    let (mut visto_hist, mut traza): (usize, Vec<Value>) = (0, Vec::new());
    while !m.fin {
        let t = m.t;
        crate::rev::pausa(false);
        let (a, s, y) = ag.paso(&mut m);
        if solas {
            let r = ag.cerebro.ramas.as_ref().unwrap();
            for h in r.historia[visto_hist..].iter() {
                let mut e = json!({"t": t, "que": h.1, "n": h.2, "R": r.r, "actual": r.actual, "fase": k});
                if let Some(i) = r.actual.filter(|_| h.1.starts_with("guarda")) {
                    e["sabe"] = json!(ex.sola(&ag, i, &g[0].nombre, 4000)?);
                }
                traza.push(e);
            }
            visto_hist = r.historia.len();
        }
        if ag.cerebro.ramas_accion && c.examen > 0 {
            let r = ag.cerebro.ramas.as_ref().unwrap();
            if r.historia.len() > largo_historia {
                largo_historia = r.historia.len();
                if let Some(i) = r.actual.filter(|&i| r.todas[i].alcanza && !lectura.iter().any(|q| q.rama == i)) {
                    let recien = ex.sola(&ag, i, &g[k].nombre, c.examen)?;
                    lectura.push(Lectura { rama: i, desafio: g[k].nombre.clone(), t, recien, al_cerrar: None });
                }
            }
        }
        while let Some((_, que, i)) = ag.cerebro.ramas.as_mut().and_then(|r| r.papelera.as_mut()).and_then(|p| p.pop_front()) {
            let (mut v, mut pierde) = (Map::new(), 0f64);
            for x in unicos(g[..=k].iter().map(|d| d.nombre.as_str())) {
                let a = ex.sola(&ag, i, x, c.examen_borradas)?;
                let mut b: Option<f64> = None;
                for &q in &ag.cerebro.ramas.as_ref().unwrap().r {
                    let y = ex.sola(&ag, q, x, c.examen_borradas)?;
                    b = Some(b.map_or(y, |b| b.max(y)));
                }
                let b = b.unwrap_or(0.0);
                pierde = pierde.max(a - b);
                v.insert(x.into(), json!([a, b]));
            }
            let completa = ag.cerebro.ramas.as_ref().unwrap().todas[i].alcanza;
            borradas.push(json!({"t": t, "que": que, "completa": completa, "acierto": v, "se_pierde": pierde}));
        }
        if (c.politica && k == 0 && t % 7 == 0) || c.fotos {
            ag.entrada_con_acto(lineas, &mut x);
            if c.politica && k == 0 && t % 7 == 0 {
                if xs.len() == 600 {
                    xs.remove(0);
                }
                xs.push(x.clone());
            }
            if c.fotos {
                for (v, x) in visto.iter_mut().zip(&x) {
                    *v += (x - *v) / 1000.0;
                }
            }
        }
        m.paso(a, s * c.cobro, y * c.cobro);
        fs += (m.intento == Some(0)) as u64;
        if c.serie > 0 && m.t % c.serie == 0 {
            let (q, w) = (cuentas(&ag.cerebro), pesos(&ag.cerebro));
            let d = (m.t - ts) as f64;
            serie.push(json!({"t": m.t, "fase": k, "fallos": fs, "E": m.energia(), "energia_aprender": (q.energia - cs.energia) / d,
                "reposo": (q.reposo - cs.reposo) / d, "sesgo": (q.sesgo - cs.sesgo) / d,
                "cambio_decide": cambio(&w[0], &ws[0]), "cambio_corteza": cambio(&w[1], &ws[1])}));
            (cs, ws, fs, ts) = (q, w, 0, m.t);
        }
        if !(m.fin || m.fases.len() - 1 > k) {
            continue;
        }
        let (f, q, w) = (&m.fases[k], cuentas(&ag.cerebro), pesos(&ag.cerebro));
        let i = &f.intentos;
        let mut r = json!({
            "nombre": g[k].nombre, "t0": f.t0, "t1": f.t1, "domina": f.domina, "pasos": f.t1 - f.t0, "quedarse": g[k].quedarse,
            "acierto": media(aciertos(i), i.len()), "n": i.len(),
            "intentos": i.iter().map(|x| if x.1 == 1 { '1' } else { '0' }).collect::<String>(),
            "primeros": i.iter().take(40).map(|x| x.1).collect::<Vec<_>>(),
            "t_fallos": i.iter().filter(|x| x.1 == 0).take(60).map(|x| x.0 - f.t0).collect::<Vec<_>>(),
            "t_racha": rachas(i, f.t0), "E": m.energia(), "energia_aprender": q.energia - c0.energia, "repasos": q.repasos - c0.repasos,
            "reposo": q.reposo - c0.reposo, "sesgo": q.sesgo - c0.sesgo, "cambio_decide": cambio(&w[0], &w0[0]),
        });
        let nombre = g[k].nombre.as_str();
        if !g[k].visita && c.examen > 0 {
            let todo = k + 1 == c.n_fases || !g[..k].iter().any(|d| d.nombre == nombre);
            let vistos = if c.adelanto {
                unicos(g.iter().map(|d| d.nombre.as_str()))
            } else if todo {
                unicos(g[..=k].iter().map(|d| d.nombre.as_str()))
            } else {
                vec![nombre]
            };
            let n1 = g[0].nombre.as_str();
            if c.injerto && ag.cerebro.ramas.is_none() && todo && k > 0 && nombre != n1 {
                if let Some((_, vieja)) = fotos.iter().find(|x| x.0 == n1) {
                    let mut o = Map::new();
                    for parte in ["accion", "corteza"] {
                        let mut z = ag.clone();
                        if parte == "accion" {
                            z.cerebro.wa.clone_from(&vieja.wa);
                            z.cerebro.wc.clone_from(&vieja.wc);
                        } else {
                            z.cerebro.red.w.clone_from(&vieja.red.w);
                            z.cerebro.red.b.clone_from(&vieja.red.b);
                            z.cerebro.pesos_nuevos();
                        }
                        let (a, k) = ex.examinar(&z, n1, c.examen)?;
                        o.insert(parte.into(), json!({"acierto": a, "n": k}));
                    }
                    r["injerto"] = Value::Object(o);
                    if !xs.is_empty() {
                        // lo que elige la acción vieja, y lo que responden las ocultas, con la corteza de entonces y con la de ahora
                        let mut accion = ag.cerebro.clone();
                        accion.wa.clone_from(&vieja.wa);
                        accion.wc.clone_from(&vieja.wc);
                        let mut toda = accion.clone();
                        toda.red.w.clone_from(&vieja.red.w);
                        toda.red.b.clone_from(&vieja.red.b);
                        toda.pesos_nuevos();
                        let todas: Vec<usize> = (0..xs.len()).collect();
                        let p = variacion(&politica(&toda, &xs, &fx), &politica(&accion, &xs, &fx), &todas);
                        let (a, b) = (ocultas(&toda, &xs), ocultas(&ag.cerebro, &xs));
                        let d = suma64(a.len(), &|i| (a[i] - b[i]).abs()) / a.len() as f64;
                        r["lectura_vieja"] = json!({"politica": p, "actividad": d});
                    }
                }
            }
            if !fotos.iter().any(|x| x.0 == nombre) {
                fotos.push((nombre.into(), ag.cerebro.clone()));
            }
            r["sabe"] = ex.todos(&ag, &vistos)?;
            if con_mapa {
                r["con_mapa"] = ex.con_mapas(&ag, &vistos)?;
            }
            if solas {
                let mut o = Vec::new();
                let q = ag.cerebro.ramas.as_ref().unwrap();
                for &i in &q.r {
                    let mut v = Map::new();
                    for x in &vistos {
                        v.insert(x.to_string(), json!(ex.sola(&ag, i, x, 4000)?));
                    }
                    o.push(json!({"rama": i, "completa": q.todas[i].alcanza, "acierto": v}));
                }
                let mut z = ag.clone();
                z.cerebro.ramas = None;
                let mut v = Map::new();
                for x in &vistos {
                    v.insert(x.to_string(), json!(ex.examinar(&z, x, 4000)?.0));
                }
                r["solas"] = json!({"ramas": o, "viva": v, "actual": q.actual, "prueba": q.prueba, "sabe": ag.cerebro.sabe()});
            }
        }
        if c.fotos && f.domina && !archivo.contains_key(nombre) {
            let q = &ag.cerebro;
            let v = visto.iter().chain(&q.wa).chain(&q.wc).map(|v| *v as f32).chain(q.red.w.iter().copied()).chain(q.red.b.iter().copied());
            archivo.insert(nombre.into(), json!(v.map(|v| v as f64).collect::<Vec<_>>()));
        }
        if c.politica {
            pi.push(politica(&ag.cerebro, &xs, &fx));
        }
        fases.push(r);
        if k + 1 == c.n_fases {
            for q in lectura.iter_mut() {
                if ag.cerebro.ramas.as_ref().unwrap().r.contains(&q.rama) {
                    q.al_cerrar = Some(ex.sola(&ag, q.rama, &q.desafio, c.examen)?);
                }
            }
        }
        (c0, w0) = (q, w);
        k += 1;
    }
    crate::rev::cierra(c.semilla);
    let q = &ag.cerebro;
    let mut out = json!({"pasos": m.t, "fases": fases, "serie": serie,
        "sueno": {"repasos": q.cuenta.repasos, "pasos_dormido": q.cuenta.pasos_dormido, "alarmas": q.cuenta.alarmas,
            "sondas": q.cuenta.sondas, "eventos": q.cuenta.eventos, "spk_giro": q.cuenta.spk_giro, "syn_guardar": q.cuenta.syn_guardar}});
    if con_mapa {
        out["con_mapa"] = ex.con_mapas(&ag, &unicos(g.iter().map(|d| d.nombre.as_str())))?;
    }
    if c.examen > 0 {
        out["sabe_final"] = ex.todos(&ag, &unicos(g.iter().map(|d| d.nombre.as_str())))?;
    }
    if c.fotos {
        out["fotos"] = Value::Object(archivo);
    }
    if let Some(s) = &q.suf {
        out["cambios"] = json!(s.cambios);
    }
    if let Some(r) = &q.ramas {
        let que = |x: &str| r.historia.iter().filter(|h| h.1 == x).count();
        out["ramas"] = json!(r.historia);
        if std::env::var_os("BIOELASTIC_MODOS").is_some() {
            out["examenes"] = json!(ag.cerebro.suf.as_ref().map(|s| &s.examenes));
            out["cambios_sabe"] = json!(ag.cerebro.suf.as_ref().map(|s| &s.cambios));
        }
        if solas {
            out["traza"] = json!(traza);
        }
        if r.mantiene {
            out["mantenimiento"] = json!({"borradas": borradas, "medidas": r.medidas});
            out["bytes_hipocampo"] = json!(q.sueno().map_or(0, |(h, _)| h.bytes_memoria()));
        }
        if let Some(p) = &r.practica {
            out["practica"] = json!({"oportunidades": p.practicado, "fallos_practicando": p.pagados[0],
                "fallos_en_sus_turnos": p.pagados[1], "adopta": que("adopta")});
        }
        out["ramas_guardadas"] = json!({"total": r.r.len(), "completas": r.r.iter().filter(|&&i| r.todas[i].alcanza).count(),
            "maximo": r.historia.iter().filter(|h| h.1.starts_with("guarda")).map(|h| h.2).max().unwrap_or(0),
            "veces_que_aprende": que("aprende"), "borradas": que("borra")});
    }
    if q.ramas_accion {
        let f = |l: &Lectura| {
            let mut v = json!({"desafio": l.desafio, "t": l.t, "recien": l.recien});
            if let Some(a) = l.al_cerrar {
                v["al_cerrar"] = json!(a);
            }
            v
        };
        out["lectura"] = Value::Array(lectura.iter().map(f).collect());
    }
    if !pi.is_empty() {
        let zona = |x: &Vec<f64>| x[6..8].iter().any(|v| *v != 0.0);
        let (z, no): (Vec<usize>, Vec<usize>) = (0..xs.len()).partition(|&i| zona(&xs[i]));
        out["politica"] = Value::Array(
            (0..pi.len() - 1)
                .map(|i| json!({"entre": [i, i + 1], "zona": variacion(&pi[i], &pi[i + 1], &z), "resto": variacion(&pi[i], &pi[i + 1], &no)}))
                .collect(),
        );
    }
    Ok(out)
}

/// Una llegada: una copia de una red ya formada entra a un desafío.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Llegada {
    /// La red de la que se parte: "nueva", o la que guardó una llegada anterior.
    pub de: String,
    /// Con qué nombre queda la red al salir, si hace falta después.
    pub guarda: Option<String>,
    pub desafio: Desafio,
    /// La semilla del mundo.
    pub semilla: u64,
    /// Partes que se traen de otra red antes de entrar: (parte, red). Es un diagnóstico; la referencia no lo tiene.
    #[serde(default)]
    pub injertos: Vec<(String, String)>,
    /// La energía con que entra, en lugar de la que traía.
    #[serde(default)]
    pub energia: Option<f64>,
    /// Devuelve todos los intentos y la energía cada 500 pasos.
    #[serde(default)]
    pub detalle: bool,
}

/// Una cadena de llegadas (`exp_transferencia.py`, una).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfCadena {
    pub llegadas: Vec<Llegada>,
    pub bases: Bases,
    pub ojo_propio: bool,
    pub semilla: u64,
    pub genes: Genes,
    pub cerebro: ConfCerebro,
    pub tendencia: f64,
    /// El resultado del propio desafío como premio.
    #[serde(default)]
    pub logro: Option<ConfLogro>,
    pub examen: u64,
}

pub fn correr_cadena(c: ConfCadena, fx: Funciones) -> Result<Value, String> {
    let primero = c.llegadas.first().ok_or("sin llegadas")?;
    let m = Desafios::nuevo(vec![primero.desafio.clone()], c.bases.clone(), 0, c.ojo_propio, 0.5, fx)?;
    let nueva = Agente::nuevo(&m, c.semilla, c.genes.clone(), c.cerebro.clone(), c.tendencia, fx)?.con_logro(&c.logro);
    let mut redes = vec![("nueva".to_string(), nueva, 0.5)];
    let mut out = Vec::new();
    for l in &c.llegadas {
        let i = redes.iter().rposition(|r| r.0 == l.de).ok_or_else(|| format!("no hay red {:?}", l.de))?;
        let (mut ag, mut e) = (redes[i].1.clone(), redes[i].2);
        for (parte, de) in &l.injertos {
            let otra = &redes.iter().rev().find(|r| &r.0 == de).ok_or_else(|| format!("no hay red {de:?}"))?.1;
            if parte == "emocion" {
                ag.emo = otra.emo.clone();
            } else {
                ag.cerebro.injertar(parte, &otra.cerebro, Desafios::n_ojo(c.ojo_propio))?;
            }
        }
        e = l.energia.unwrap_or(e);
        let (r, e) = llegar(&mut ag, l, e, &c, fx)?;
        out.push(r);
        if let Some(n) = &l.guarda {
            redes.push((n.clone(), ag, e));
        }
    }
    Ok(Value::Array(out))
}

fn sinapsis(c: &Cerebro) -> f64 {
    c.cuenta.syn_red + c.cuenta.syn_lectura + c.cuenta.syn_ramas
}

/// La red vive en el desafío hasta dominarlo, y lo que se queda, o hasta el tope.
fn llegar(ag: &mut Agente, l: &Llegada, e: f64, c: &ConfCadena, fx: Funciones) -> Result<(Value, f64), String> {
    let d = &l.desafio;
    let (sabe, _) = examinar(ag, d, c.examen, &c.bases, l.semilla, c.ojo_propio, 1.0, fx)?;
    let mut m = Desafios::nuevo(vec![d.clone()], c.bases.clone(), l.semilla, c.ojo_propio, e, fx)?;
    let s0 = sinapsis(&ag.cerebro);
    let t0 = ag.cerebro.suf.as_ref().map_or(0, |s| s.t);
    let sabia = ag.cerebro.sabe();
    let mut syn = None;
    let mut energias = Vec::new();
    // con la pelota encima y con la pelota a un lado: cuántas veces, y cuántas se quedó quieta, cada 2 000 pasos
    let mut quieta: Vec<[u32; 4]> = Vec::new();
    while !m.fin {
        let encima = m.alineada();
        let tramo = m.t as usize / 2000;
        let (a, s, y) = ag.paso(&mut m);
        m.paso(a, s, y);
        if l.detalle && d.juego == "atrapar" {
            quieta.resize(tramo + 1, [0; 4]);
            let k = if encima { 0 } else { 2 };
            quieta[tramo][k] += 1;
            quieta[tramo][k + 1] += (a == 1) as u32;
        }
        if l.detalle && m.t % 500 == 1 {
            energias.push(m.energia());
        }
        if syn.is_none() && m.fases[0].domina {
            syn = Some(sinapsis(&ag.cerebro) - s0);
        }
    }
    let f = &m.fases[0];
    let i = &f.intentos;
    let mut r = json!({
        "desafio": d.nombre, "sabe_al_llegar": sabe, "domina": f.domina,
        "pasos": if f.domina { f.t_domina - f.t0 } else { d.tope.unwrap_or(0) },
        "sinapsis": syn.unwrap_or_else(|| sinapsis(&ag.cerebro) - s0), "primeros": i.iter().take(40).map(|x| x.1).collect::<Vec<_>>(),
        "acierto": if i.is_empty() { None } else { Some(media(aciertos(i), i.len())) }, "E": m.energia(),
    });
    if l.detalle {
        r["intentos"] = json!(i.iter().map(|x| if x.1 == 1 { '1' } else { '0' }).collect::<String>());
        r["energias"] = json!(energias);
        r["quieta"] = json!(quieta);
    }
    let q = &ag.cerebro;
    if let Some(s) = &q.suf {
        r["llega_en_reposo"] = json!(sabia);
        r["dice_que_no"] = json!(s.cambios.iter().find(|x| x.0 > t0 && !x.1).map(|x| x.0 - t0));
        r["sabe_al_salir"] = json!(q.sabe());
    }
    if let Some(z) = &q.ramas {
        r["ramas"] = json!(z.historia.iter().filter(|h| h.0 + m.t >= z.t).collect::<Vec<_>>());
    }
    Ok((r, m.energia()))
}
