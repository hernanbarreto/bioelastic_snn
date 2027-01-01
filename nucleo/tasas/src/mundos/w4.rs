//! El mundo digital (`mundo/mundo.py`) con un agente: fuentes que se predicen y pagan, estaciones que vuelven, amenaza guionada y el
//! libro de energía. Cubre W4 y W3; no están la memoria explícita, los parásitos, la reproducción, los cambios de rol ni las
//! estaciones-lugar, que W4 no usa.

use crate::azar::Azar;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Rol {
    Real,
    Falsa,
    Toxica,
    Aprendible,
    Aprendida,
    Ruido,
}

impl Rol {
    pub fn paga(self) -> bool {
        matches!(self, Rol::Real | Rol::Falsa | Rol::Toxica)
    }
    fn regla(self) -> bool {
        matches!(self, Rol::Real | Rol::Toxica | Rol::Aprendible | Rol::Aprendida)
    }
}

/// Los campos de ConfigMundo que el núcleo usa; que los demás no pidan nada que falte lo revisa quien llama.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Conf {
    pub fuentes: Vec<Rol>,
    pub firmas: Vec<i64>,
    pub stock_max: i64,
    pub p_regen: f64,
    #[serde(rename = "K_pago")]
    pub k_pago: f64,
    #[serde(rename = "K_toxico")]
    pub k_toxico: f64,
    pub corrupcion_toxica: f64,
    #[serde(rename = "E0")]
    pub e0: f64,
    #[serde(rename = "E_max")]
    pub e_max: f64,
    pub basal: f64,
    pub cambiar: f64,
    pub apostar: f64,
    pub guardar: f64,
    pub reorganizar: f64,
    pub por_spike: f64,
    pub por_sinapsis: f64,
    pub reparar: f64,
    pub tasa_reparacion: f64,
    pub edad_max: i64,
    pub tau_liq1: f64,
    pub tau_liq2: f64,
    pub tau_cor1: f64,
    pub tau_cor2: f64,
    pub amenaza: bool,
    pub p_amenaza: f64,
    pub vel_amenaza: f64,
    pub perdida_amenaza: f64,
    pub distancia_amenaza: i64,
    pub periodo_contexto: i64,
    pub tasa_estacion: f64,
    pub p_estacion_nueva: f64,
    pub costo_error_apuesta: f64,
    pub ciclo_orden2: usize,
    pub ciclo_max_orden1: f64,
}

/// Lo que entra y sale de la energía del agente.
#[derive(Clone, Copy, Default, Debug, serde::Serialize)]
pub struct Flujos {
    pub inicial: f64,
    pub pagos: f64,
    pub ingreso: f64,
    pub gasto: f64,
    pub penalidad: f64,
    pub dolor: f64,
    pub recorte: f64,
    pub reproduccion: f64,
    pub muerte: f64,
}

/// Los recursos del agente.
#[derive(Clone, Copy, Default, Debug)]
pub struct Vitales {
    pub e: f64,
    pub c: f64,
    pub liq1: f64,
    pub liq2: f64,
    pub cor1: f64,
    pub cor2: f64,
    pub dolor: f64,
    pub malestar: f64,
    pub absorbido: f64,
    pub edad: i64,
}

#[derive(Clone)]
struct Atacante {
    fuente: usize,
    dist: i64,
    edad: i64,
}

type Tabla = [[u8; 4]; 4];

#[derive(Clone)]
pub struct W4 {
    pub c: Conf,
    rng: Azar,
    pub t: i64,
    pub contexto: usize,
    vistas: [bool; 2],
    pub cambios: u64,
    pub ultimo_nuevo: bool,
    tabla: Vec<[Tabla; 2]>,
    pub simbolo: Vec<usize>,
    pub previo: Vec<usize>,
    siguiente: Vec<usize>,
    pub stock: Vec<i64>,
    atacante: Option<Atacante>,
    pub v: Vitales,
    pub fuente: usize,
    /// La firma del acuse de la apuesta anterior.
    pub gusto: Option<usize>,
    /// La última apuesta sobre una fuente que paga: (fuente, acertó).
    pub apuesta: Option<(usize, bool)>,
    pub gasto_paso: f64,
    pub flujos: Flujos,
    /// "energia" o "edad" si murió.
    pub causa: Option<&'static str>,
}

/// El acierto del mejor predictor que mira solo el símbolo actual de un ciclo.
fn acierto_orden1(c: &[usize]) -> f64 {
    let mut n = [[0u32; 4]; 4];
    for i in 0..c.len() {
        n[c[i]][c[(i + 1) % c.len()]] += 1;
    }
    n.iter().map(|f| *f.iter().max().unwrap()).sum::<u32>() as f64 / c.len() as f64
}

impl W4 {
    pub fn nuevo(c: Conf, semilla: u64) -> Self {
        let k = c.fuentes.len();
        let mut rng = Azar::semilla(semilla);
        let mut tabla: Vec<[Tabla; 2]> = (0..k)
            .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| rng.entero(4) as u8))))
            .collect();
        for (t, r) in tabla.iter_mut().zip(&c.fuentes) {
            if *r != Rol::Aprendible {
                t[1] = t[0];
            }
        }
        let mut m = Self {
            rng,
            t: 0,
            contexto: 0,
            vistas: [true, false],
            cambios: 0,
            ultimo_nuevo: false,
            tabla,
            simbolo: vec![0; k],
            previo: vec![0; k],
            siguiente: vec![0; k],
            stock: c.fuentes.iter().map(|r| if r.paga() { c.stock_max } else { 0 }).collect(),
            atacante: None,
            v: Vitales { e: c.e0, ..Default::default() },
            fuente: 0,
            gusto: None,
            apuesta: None,
            gasto_paso: 0.0,
            flujos: Flujos { inicial: c.e0, ..Default::default() },
            causa: None,
            c,
        };
        if m.c.ciclo_orden2 > 0 {
            for i in 0..k {
                if m.c.fuentes[i].regla() {
                    m.tabla[i][0] = m.tabla_ciclo();
                    m.tabla[i][1] = if m.c.fuentes[i] == Rol::Aprendible { m.tabla_ciclo() } else { m.tabla[i][0] };
                }
            }
        }
        for s in m.simbolo.iter_mut() {
            *s = m.rng.entero(4);
        }
        for s in m.previo.iter_mut() {
            *s = m.rng.entero(4);
        }
        m.fuente = m.rng.entero(k);
        m
    }

    fn tabla_ciclo(&mut self) -> Tabla {
        let l = self.c.ciclo_orden2;
        let mut c = vec![0; l];
        for vuelta in 0.. {
            assert!(vuelta < 100_000, "no hay ciclo de longitud {l} con ese acierto de orden 1");
            for x in c.iter_mut() {
                *x = self.rng.entero(4);
            }
            let mut pares = [false; 16];
            let mut usados = [false; 4];
            let mut n = 0;
            for i in 0..l {
                let p = &mut pares[c[i] * 4 + c[(i + 1) % l]];
                n += !*p as usize;
                *p = true;
                usados[c[i]] = true;
            }
            if n == l && usados.iter().all(|u| *u) && acierto_orden1(&c) <= self.c.ciclo_max_orden1 + 1e-12 {
                break;
            }
        }
        let mut t = [[0u8; 4]; 4];
        for (a, fila) in t.iter_mut().enumerate() {
            for (b, v) in fila.iter_mut().enumerate() {
                // el que sigue en el ciclo si pasa por (a, b); si no, un sucesor de b al azar
                *v = match (0..l).find(|&i| c[i] == a && c[(i + 1) % l] == b) {
                    Some(i) => c[(i + 2) % l] as u8,
                    None => {
                        let n = c.iter().filter(|x| **x == b).count();
                        let j = self.rng.entero(n);
                        let i = (0..l).filter(|&i| c[i] == b).nth(j).unwrap();
                        c[(i + 1) % l] as u8
                    }
                };
            }
        }
        t
    }

    fn unidad(&self, k: usize) -> f64 {
        match self.c.fuentes[k] {
            Rol::Real => self.c.k_pago,
            Rol::Toxica => self.c.k_toxico,
            _ => 0.0,
        }
    }

    pub fn alarma(&self, k: usize) -> f64 {
        match &self.atacante {
            Some(a) if a.fuente == k => 1.0 / (1.0 + a.dist as f64),
            _ => 0.0,
        }
    }

    pub fn contenido(&self) -> f64 {
        self.v.e + self.v.liq1 + self.v.liq2
    }

    /// El mundo paga: entra por la liquidación.
    pub fn pagar(&mut self, e: f64) {
        self.v.liq1 += e;
        self.flujos.pagos += e;
    }

    pub fn paso(&mut self, accion: usize, respuesta: usize, spikes: f64, sinapsis: f64) {
        let k = self.c.fuentes.len();
        for i in 0..k {
            self.siguiente[i] = if matches!(self.c.fuentes[i], Rol::Falsa | Rol::Ruido) {
                self.rng.entero(4)
            } else {
                self.tabla[i][self.contexto][self.previo[i]][self.simbolo[i]] as usize
            };
        }
        self.gusto = None;
        self.apuesta = None;
        let mut gasto = self.c.basal;
        if (1..=k).contains(&accion) {
            if accion - 1 != self.fuente {
                self.fuente = accion - 1;
                gasto += self.c.cambiar;
            }
        } else if accion == k + 1 {
            gasto += self.c.apostar;
            self.apostar(respuesta == self.siguiente[self.fuente]);
        } else if accion == k + 2 {
            gasto += self.c.guardar;
        } else if accion == k + 3 {
            gasto += self.c.reorganizar;
        }
        gasto += self.c.por_spike * spikes + self.c.por_sinapsis * sinapsis;
        self.gasto_paso = gasto;
        std::mem::swap(&mut self.previo, &mut self.simbolo);
        self.simbolo.copy_from_slice(&self.siguiente);
        let ataque = self.amenazar();
        self.metabolismo(gasto, ataque);
        for i in 0..k {
            if self.c.fuentes[i].paga() && self.stock[i] < self.c.stock_max && self.rng.uniforme01() < self.c.p_regen {
                self.stock[i] += 1;
            }
        }
        if self.c.periodo_contexto > 0 && self.t % self.c.periodo_contexto == self.c.periodo_contexto - 1 {
            self.contexto = 1 - self.contexto;
        }
        if self.c.tasa_estacion > 0.0 && self.rng.uniforme01() < self.c.tasa_estacion {
            self.cambiar_estacion();
        }
        self.t += 1;
    }

    fn apostar(&mut self, acierta: bool) {
        let f = self.fuente;
        let rol = self.c.fuentes[f];
        if !rol.paga() || self.stock[f] <= 0 {
            return;
        }
        let e = self.unidad(f);
        self.stock[f] -= 1;
        if acierta {
            self.v.liq1 += e;
            self.flujos.ingreso += e;
        } else if self.c.costo_error_apuesta > 0.0 {
            let p = self.c.costo_error_apuesta.min(self.v.e);
            self.v.e -= p;
            self.flujos.penalidad += p;
        }
        if rol == Rol::Toxica {
            self.v.cor1 += self.c.corrupcion_toxica;
        }
        self.gusto = usize::try_from(self.c.firmas[f]).ok();
        self.apuesta = Some((f, acierta));
    }

    /// La amenaza guionada; devuelve la energía que pierde el agente de golpe.
    fn amenazar(&mut self) -> f64 {
        if self.c.amenaza && self.atacante.is_none() && self.rng.uniforme01() < self.c.p_amenaza {
            self.rng.entero(self.c.fuentes.len());
            self.atacante = Some(Atacante { fuente: self.fuente, dist: self.c.distancia_amenaza, edad: 0 });
        }
        let Some(a) = self.atacante.as_mut() else { return 0.0 };
        a.edad += 1;
        if a.edad > 40 {
            self.atacante = None;
            return 0.0;
        }
        if self.rng.uniforme01() < self.c.vel_amenaza {
            a.dist -= 1;
        }
        if a.dist > 0 {
            return 0.0;
        }
        let golpe = if a.fuente == self.fuente { self.c.perdida_amenaza } else { 0.0 };
        self.atacante = None;
        golpe
    }

    fn metabolismo(&mut self, costo: f64, perdida: f64) {
        let (c, v, f) = (&self.c, &mut self.v, &mut self.flujos);
        let f1 = v.liq1 / c.tau_liq1;
        let f2 = v.liq2 / c.tau_liq2;
        v.liq1 -= f1;
        v.liq2 += f1 - f2;
        let c1 = v.cor1 / c.tau_cor1;
        let c2 = v.cor2 / c.tau_cor2;
        v.cor1 -= c1;
        v.cor2 += c1 - c2;
        v.absorbido = f2;
        v.malestar = c2;
        v.e += f2;
        v.c += c2;
        let p = perdida.min(v.e);
        v.e -= p;
        f.dolor += p;
        v.dolor = perdida;
        let rep = (c.tasa_reparacion * v.c).min(v.c);
        let costo = costo + rep * c.reparar;
        let pagado = costo.min(v.e);
        v.e -= pagado;
        f.gasto += pagado;
        if pagado >= costo - 1e-15 {
            v.c -= rep;
        }
        if v.e > c.e_max {
            f.recorte += v.e - c.e_max;
            v.e = c.e_max;
        }
        v.edad += 1;
        self.causa = if v.e <= 0.0 {
            Some("energia")
        } else if v.edad >= c.edad_max {
            Some("edad")
        } else {
            None
        };
        if self.causa.is_some() {
            self.flujos.muerte += self.v.e + self.v.liq1 + self.v.liq2;
            self.v.e = 0.0;
            self.v.liq1 = 0.0;
            self.v.liq2 = 0.0;
        }
    }

    fn cambiar_estacion(&mut self) {
        let c = 1 - self.contexto;
        let nueva = !self.vistas[c] || self.rng.uniforme01() < self.c.p_estacion_nueva;
        if nueva {
            for i in 0..self.c.fuentes.len() {
                if self.c.fuentes[i].regla() {
                    self.tabla[i][c] = if self.c.ciclo_orden2 > 0 {
                        self.tabla_ciclo()
                    } else {
                        std::array::from_fn(|_| std::array::from_fn(|_| self.rng.entero(4) as u8))
                    };
                }
            }
        }
        self.vistas[c] = true;
        self.contexto = c;
        self.cambios += 1;
        self.ultimo_nuevo = nueva;
    }
}
