//! Recordar antes de aprender (`mundo/ramas.py`) y mejorar sin arruinar (`mundo/practica.py`).

use std::collections::VecDeque;

use crate::turnos::Turnos;

use crate::actos::Actos;
use crate::azar::Azar;
use crate::blas::{ddot, dgemv, sdot};
use crate::mate::Funciones;
use crate::red::{propagar, spikes, Forma};
use crate::suficiencia::Suficiencia;
use crate::suma::{suma, suma64};

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConfRamas {
    pub donde: String,
    pub maximo: usize,
    pub sosten: f64,
    pub tau_corto: f64,
    pub tau_largo: f64,
    pub minimo: u64,
    pub azar: bool,
    pub orden: String,
    pub reconoce: Option<String>,
    pub practica: bool,
    pub directa: bool,
    pub mejora: bool,
    pub desmiente: bool,
    pub contrasta: bool,
    pub vuelve: bool,
    /// ¿Mis actos hacen lo que espero? (actos.rs). Cada rama recuerda qué hacía cada acto.
    pub actos: bool,
    /// Y si cambiaron y jugando no hay cómo saberlo, los prueba a propósito.
    pub tantea: bool,
    /// Lo mismo visto otra vez dice menos.
    pub repetido: bool,
    /// La rama guarda el mapa con que aprendió, no el de después de notar un cambio.
    pub origen: bool,
    /// Cada rama recuerda con qué mapas anduvo, y al abrirla deciden los efectos.
    pub mapas: bool,
    /// En el paso en que cobra o pierde, lo que cambia de lugar no es efecto de su acto.
    pub termina: bool,
    #[serde(default)]
    pub vieron: bool,
    /// Si va a aprender algo que no conoce, lo que sabía ya no alcanza.
    #[serde(default)]
    pub despierta: bool,
    /// Lo que empieza a aprender no hereda las sospechas de la rama de la que se copia.
    #[serde(default)]
    pub sin_dudas: bool,
    #[serde(default)]
    pub mide: bool,
    #[serde(default)]
    pub calla: bool,
    #[serde(default)]
    pub mira: bool,
    /// Para creer que sus actos cambiaron mira el final más largo que el cambio explica bien.
    #[serde(default)]
    pub limpia: bool,
    /// Lo que vio hacer a sus actos es del cuerpo: abrir otra rama con el mismo mapa no lo borra.
    #[serde(default)]
    pub junta: bool,
    /// Qué hace cada acto es del cuerpo de ahora, y no de cada rama.
    pub cuerpo: bool,
    /// Probar por turnos lo que saben las otras ramas (turnos.rs).
    pub turnos: bool,
    /// Los turnos, solo si lo que ve no es lo normal de ninguna otra guardada.
    pub turnos_en_lo_nuevo: bool,
    /// Ver algo que no vio nunca en esta rama durante el doble de lo que suele pasar entre dos consecuencias es otra situación.
    pub nunca_visto: bool,
    /// Al abrir otra rama, el marco vuelve a ver qué líneas son lugares de una misma cosa.
    pub separa: bool,
    pub mantiene: bool,
    pub igual: f64,
    pub n_casos: usize,
    pub papelera: bool,
}

impl Default for ConfRamas {
    fn default() -> Self {
        Self {
            donde: "toda".into(),
            maximo: 8,
            sosten: 1000.0,
            tau_corto: 100.0,
            tau_largo: 1000.0,
            minimo: 19,
            azar: false,
            orden: "vista".into(),
            reconoce: None,
            practica: false,
            directa: false,
            mejora: false,
            desmiente: false,
            contrasta: false,
            vuelve: false,
            actos: false,
            tantea: false,
            repetido: false,
            origen: false,
            mapas: false,
            termina: false,
            vieron: false,
            despierta: false,
            sin_dudas: false,
            mide: false,
            calla: false,
            mira: false,
            limpia: false,
            junta: false,
            cuerpo: false,
            turnos: false,
            turnos_en_lo_nuevo: false,
            nunca_visto: false,
            separa: false,
            mantiene: false,
            igual: 0.08,
            n_casos: 32,
            papelera: false,
        }
    }
}

/// Las sinapsis de la rama abierta: el actor y el crítico y, con ramas en toda la red, la corteza (si no, vacía).
pub struct Vivos<'a> {
    pub wa: &'a mut [f64],
    pub wc: &'a mut [f64],
    pub corteza: [&'a mut [f32]; 3],
    /// Las coordenadas del marco, si cada rama tiene las suyas (marco_rama).
    pub marco: Option<[&'a mut [f64]; 5]>,
    pub lenta: Option<&'a mut [f64]>,
    pub decisor: Decisor<'a>,
}

/// Lo que hace falta para saber qué haría una rama guardada en un caso, sin abrirla.
pub struct Decisor<'a> {
    pub forma: &'a Forma,
    /// La corteza de todas, si las ramas son solo de la acción; si no, cada rama tiene la suya.
    pub comun: Option<(&'a [f32], &'a [f32])>,
    pub sentidos: &'a [usize],
    pub k_spk: f64,
    pub escala: f64,
    pub temperatura: f64,
    pub fx: Funciones,
    /// Los spikes de las propagaciones, que se cobran como percibir.
    pub gasto: f64,
}

impl Decisor<'_> {
    /// La probabilidad de cada acto en cada caso, a la temperatura del genoma.
    fn decide(&mut self, p: &Pesos, casos: &[Vec<u8>]) -> Vec<Vec<f64>> {
        let f = self.forma;
        let (w, b) = self.comun.unwrap_or((&p.corteza[0], &p.corteza[1]));
        let mut e = vec![0f32; f.n_act()];
        let nf = p.wc.len();
        let mut phi = vec![0f64; nf];
        casos
            .iter()
            .map(|u| {
                let x: Vec<f64> = u.iter().map(|v| *v as f64 / 255.0).collect();
                for (v, i) in e.iter_mut().zip(self.sentidos) {
                    *v = (x[*i] as f32).clamp(0.0, 1.0);
                }
                propagar(f, w, b, &mut e, &self.fx);
                self.gasto += spikes(f, self.k_spk, &e);
                let norma = ddot(&x, &x).sqrt() + 1e-9;
                let (ent, ocu) = phi.split_at_mut(x.len());
                for (v, x) in ent.iter_mut().zip(&x) {
                    *v = 3.0 * x / norma;
                }
                for (v, h) in ocu.iter_mut().zip(&e[f.e[1]..]) {
                    *v = self.escala * *h as f64;
                }
                let mut z = vec![0f64; p.wa.len() / nf];
                dgemv(&p.wa, &phi, &mut z);
                z.iter_mut().for_each(|v| *v /= self.temperatura);
                let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                z.iter_mut().for_each(|v| *v -= max);
                self.fx.exp(&mut z);
                let s = suma(&z);
                z.iter_mut().for_each(|v| *v /= s);
                z
            })
            .collect()
    }
}

#[derive(Clone, Default)]
struct Pesos {
    wa: Vec<f64>,
    wc: Vec<f64>,
    corteza: [Vec<f32>; 3],
    marco: Vec<Vec<f64>>,
}

impl Vivos<'_> {
    fn copia(&self) -> Pesos {
        Pesos { wa: self.wa.to_vec(), wc: self.wc.to_vec(), corteza: std::array::from_fn(|i| self.corteza[i].to_vec()), marco: self.marco.iter().flatten().map(|m| m.to_vec()).collect() }
    }
    fn poner(&mut self, p: &Pesos) {
        self.wa.copy_from_slice(&p.wa);
        self.wc.copy_from_slice(&p.wc);
        for (a, b) in self.corteza.iter_mut().zip(&p.corteza) {
            a.copy_from_slice(b);
        }
        for (a, b) in self.marco.iter_mut().flatten().zip(&p.marco) {
            a.copy_from_slice(b);
        }
    }
}

/// Contraste entre la rama abierta y otra guardada: cuánto más se parece lo que ve a la otra, acumulado desde cero.
#[derive(Clone)]
struct Lado {
    otra: usize,
    s: f64,
    /// El mayor de estos cien pasos, los que todavía no cuentan, y el mayor de los que cuentan.
    tramo: f64,
    espera: VecDeque<f64>,
    marca: f64,
    n: u64,
}

#[derive(Clone)]
pub struct Rama {
    pesos: Pesos,
    visto: Vec<f64>,
    pub alcanza: bool,
    usada: u64,
    /// El último paso de cada vez que sirvió.
    usos: Vec<u64>,
    n: f64,
    k: i64,
    vueltas: i32,
    rango: Option<f64>,
    /// Cuál de las cuentas es la suya.
    cuenta: usize,
    /// Percepciones de su situación.
    casos: Vec<Vec<u8>>,
    /// Búsquedas seguidas en que se la probó y no se la eligió.
    saltos: u32,
    /// Las que se ven igual que esta aunque el rango no lo diga: lo mostraron los fallos.
    iguales: Vec<usize>,
    /// Lo que llegó a parecerse a cada una de las otras estando en lo suyo: (otra, marca, tramos).
    marcas: Vec<(usize, f64, u64)>,
    /// Lo que cobró por paso la mejor vuelta de práctica, y si la última todavía mejoraba.
    tasa: Option<f64>,
    mejoraba: bool,
    /// Qué acto hacía para cada intención.
    mapa: Vec<usize>,
    /// Los mapas con que anduvo, el último al final.
    mapas: Vec<Vec<usize>>,
    /// Las coordenadas de siempre (marco.rs).
    lenta: Vec<f64>,
    /// Los fallos por oportunidad que tenía cuando se guardó, y si pasó el examen.
    nivel: f64,
    serena: bool,
}

fn parecido(a: &[f64], b: &[f64]) -> f64 {
    let n = ddot(a, a).sqrt() * ddot(b, b).sqrt();
    if n > 0.0 {
        ddot(a, b) / n
    } else {
        0.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reconoce {
    No,
    Previo,
    Ahora,
    Ver,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Orden {
    Vista,
    Mano,
    Azar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fase {
    Reposo,
    Practica,
    Compara,
}

#[derive(Clone)]
pub struct Practica {
    umbral: f64,
    fase: Fase,
    de: Option<usize>,
    copia: Option<Pesos>,
    n: f64,
    k: i64,
    turno_copia: bool,
    quedan: f64,
    espera: f64,
    pub practicado: f64,
    /// Sin turnos: la copia que practicó una vuelta sin dos fallos cercanos pasa a ser lo guardado.
    directa: bool,
    /// Practica mientras mejore, aunque no falle: la vuelta se adopta si cobró más por paso que la mejor anterior.
    mejora: bool,
    ingreso: f64,
    corr: f64,
    gas: f64,
    llenos: f64,
    esperas: std::collections::BTreeMap<usize, f64>,
    pasos: u64,
    pub pagados: [i64; 2],
}

/// `sum` de Python sobre flotantes: con la compensación de Neumaier que lleva desde la 3.12.
fn sum_py(x: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for v in x {
        let t = s + v;
        c += if s.abs() >= v.abs() { (s - t) + v } else { (v - t) + s };
        s = t;
    }
    if c.is_finite() {
        s + c
    } else {
        s
    }
}

pub(crate) fn evidencia(k_o: i64, n_o: f64, k_c: i64, n_c: f64) -> f64 {
    if n_o <= 0.0 || n_c <= 0.0 {
        return 0.0;
    }
    let v = [0.1, 0.2, 0.35, 0.5, 0.7f64].map(|r| k_c as f64 * r.ln() - (k_o + k_c) as f64 * ((n_o + r * n_c) / (n_o + n_c)).ln());
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + (sum_py(v.iter().map(|x| (x - m).exp())) / 5.0).ln()
}

#[derive(Clone)]
pub struct Ramas {
    azar: Option<Azar>,
    /// Entre las que la vista no separa, cuál se prueba primero.
    orden: Orden,
    moneda: Azar,
    /// Cuándo se abrió la rama abierta.
    abierta: u64,
    reconoce: Reconoce,
    pub practica: Option<Practica>,
    abre: u64,
    intento: u64,
    corta: Vec<f64>,
    suya: bool,
    conocido: Vec<usize>,
    fuera: u32,
    /// Notar al ver: lo que ve desde que salió de lo suyo, hace cuántos pasos salió y lo más lejos que llegó.
    aqui: Vec<f64>,
    salida: u64,
    hondo: f64,
    /// Notar al ver: la que se dejó por no alcanzar, y si lo que veía podía ser todavía lo suyo.
    vino: Option<usize>,
    dudosa: bool,
    /// La que se dejó por lo que se veía, y las que se ven igual que la nueva, todavía sin guardar.
    partida: Option<usize>,
    heredadas: Vec<usize>,
    /// Búsquedas seguidas que volvieron a donde estaba: cada una dobla los pasos afuera que pide la vista para la próxima.
    vanas: u32,
    /// Los fallos corrigen a la vista: anota las que se ven igual y le pide más.
    desmiente: bool,
    contrasta: bool,
    /// Si buscó mientras aprendía y ninguna sirvió, sigue desde lo último que aprendió, salvo que una a medias sea de esto.
    vuelve: bool,
    /// Qué hace cada acto en la rama abierta.
    pub actos: Actos,
    pub cuerpo: bool,
    pub origen: bool,
    base: Option<Vec<usize>>,
    pub mapas: bool,
    pub termina: bool,
    vieron: bool,
    despierta: bool,
    sin_dudas: bool,
    mide: bool,
    calla: bool,
    mira: bool,
    /// Empezó a buscar porque lo que ve es otra cosa, y no porque falló.
    por_ver: bool,
    vio_otra: bool,
    mios: Vec<Vec<usize>>,
    puesta: Option<usize>,
    /// La pone la red, si tiene marco.
    pub turnos: Option<Turnos>,
    en_lo_nuevo: bool,
    lados: Vec<Lado>,
    /// De quién son esos lados; ninguna si es una copia nueva.
    duena: Option<usize>,
    /// La otra que propuso la vista, y con cuánto.
    aviso: Option<(usize, f64)>,
    /// Sinapsis de una rama.
    pub n: usize,
    maximo: usize,
    sosten: f64,
    minimo: u64,
    a_c: f64,
    a_l: f64,
    cerca: Vec<f64>,
    propio: Vec<f64>,
    /// Todas las ramas que hubo; las guardadas son las de `r`, en orden. El índice es la identidad.
    pub todas: Vec<Rama>,
    pub r: Vec<usize>,
    pub actual: Option<usize>,
    pub rev_nuevo: bool,
    rev_pend: bool,
    rev_suyo: Vec<f64>,
    rev_vieja: Vec<f64>,
    pub no_aprende: bool,
    rev_mapas: Vec<Vec<usize>>,
    rev_bien: f64,
    rev_desc: Vec<usize>,
    rev_ajena: bool,
    pub rev_ya: bool,
    rev_f: std::collections::BTreeMap<usize, (Vec<f64>, Vec<f64>)>,
    rev_habia: Option<(usize, Vec<f64>, f64, u64)>,
    /// Con cada rama abierta, cuánto le pasa lo malo y lo peor que le fue; y cuál es la de la abierta. Una copia nueva empieza de cero.
    pub cuentas: Vec<[f64; 4]>,
    pub cuenta: usize,
    pub prueba: bool,
    cola: Vec<usize>,
    aguante: Vec<(f64, usize)>,
    van: f64,
    muestras: VecDeque<f64>,
    piso: f64,
    nunca_visto: bool,
    /// Las líneas que no son la copia del acto; las que vio en esta rama; pasos seguidos sin ver ninguna de esas, y cuántos hacen falta (0: no lo sabe).
    pub ojo: usize,
    lineas: Vec<bool>,
    /// Las que ve desde que no ve ninguna de esas.
    nuevas_l: Vec<bool>,
    extrana: u64,
    pide: u64,
    contadas: u64,
    lejos: u32,
    cada: u64,
    espera: usize,
    pasos_vistos: u64,
    dejada: Option<usize>,
    pub t: u64,
    deuda: f64,
    /// El nivel de la abierta, y cómo era al terminar su mejor bloque: sus pesos y lo que veía.
    nivel: f64,
    serena: bool,
    foto: Option<(Pesos, Vec<f64>)>,
    pub historia: Vec<(u64, &'static str, i64)>,
    xn: Vec<f32>,
    xd: Vec<f64>,
    pub mantiene: bool,
    igual: f64,
    n_casos: usize,
    casos: VecDeque<Vec<u8>>,
    /// La distancia de cada par de ramas mirado.
    pub medidas: Vec<(u64, f64)>,
    /// (paso, motivo, rama) de lo borrado, para medir lo que se perdió.
    pub papelera: Option<VecDeque<(u64, &'static str, usize)>>,
}

impl Ramas {
    pub fn nuevas(c: &ConfRamas, n: usize, lineas: usize, semilla: u64) -> Result<Self, String> {
        let reconoce = match c.reconoce.as_deref() {
            None => Reconoce::No,
            Some("previo") => Reconoce::Previo,
            Some("ahora") => Reconoce::Ahora,
            Some("ver") => Reconoce::Ver,
            Some(x) => return Err(format!("reconoce {x:?}: previo, ahora o ver")),
        };
        if c.vuelve && reconoce != Reconoce::Ver {
            return Err("vuelve: solo con reconoce ver".into());
        }
        if (c.desmiente || c.contrasta) && reconoce != Reconoce::Ver || c.desmiente && c.contrasta {
            return Err("desmiente y contrasta: solo con reconoce ver, y de a una".into());
        }
        if c.maximo < 2 {
            return Err("ramas: al menos 2".into());
        }
        let orden = match c.orden.as_str() {
            "vista" => Orden::Vista,
            "mano" => Orden::Mano,
            "azar" => Orden::Azar,
            x => return Err(format!("orden {x:?}: vista, mano o azar")),
        };
        if orden != Orden::Vista && reconoce != Reconoce::Ver {
            return Err("orden: solo con reconoce ver".into());
        }
        if c.azar && reconoce != Reconoce::No {
            return Err("ramas: reconocer y elegir al azar no se combinan".into());
        }
        Ok(Self {
            orden,
            moneda: Azar::nuevo(&[semilla, 8117]),
            abierta: 0,
            azar: c.azar.then(|| Azar::nuevo(&[semilla, 8111])),
            reconoce,
            practica: c.practica.then(|| Practica {
                umbral: 20f64.ln(),
                fase: Fase::Reposo,
                de: None,
                copia: None,
                n: 0.0,
                k: 0,
                turno_copia: false,
                quedan: 0.0,
                espera: 0.0,
                practicado: 0.0,
                directa: c.directa,
                mejora: c.mejora,
                ingreso: 0.0,
                corr: 0.0,
                gas: 0.0,
                llenos: 0.0,
                esperas: Default::default(),
                pasos: 0,
                pagados: [0, 0],
            }),
            abre: 0,
            intento: 0,
            corta: vec![0.0; lineas],
            suya: false,
            conocido: Vec::new(),
            fuera: 0,
            aqui: vec![0.0; lineas],
            salida: 0,
            hondo: f64::INFINITY,
            vino: None,
            dudosa: false,
            partida: None,
            heredadas: Vec::new(),
            vanas: 0,
            desmiente: c.desmiente,
            contrasta: c.contrasta,
            vuelve: c.vuelve,
            actos: Actos::nuevo(1, 1, 0, 1.0, false, false),
            cuerpo: c.cuerpo,
            origen: c.origen,
            base: None,
            mapas: c.mapas,
            termina: c.termina,
            vieron: c.vieron,
            despierta: c.despierta,
            sin_dudas: c.sin_dudas,
            mide: c.mide,
            calla: c.calla,
            mira: c.mira,
            por_ver: false,
            vio_otra: false,
            mios: Vec::new(),
            puesta: None,
            turnos: None,
            en_lo_nuevo: c.turnos_en_lo_nuevo,
            lados: Vec::new(),
            duena: None,
            aviso: None,
            n,
            maximo: c.maximo,
            sosten: c.sosten,
            minimo: c.minimo,
            a_c: 1.0 / c.tau_corto,
            a_l: 1.0 / c.tau_largo,
            cerca: vec![0.0; lineas],
            propio: vec![0.0; lineas],
            todas: Vec::new(),
            r: Vec::new(),
            actual: None,
            rev_nuevo: false,
            rev_pend: false,
            rev_suyo: Vec::new(),
            rev_vieja: Vec::new(),
            no_aprende: false,
            rev_mapas: Vec::new(),
            rev_bien: 0.0,
            rev_desc: Vec::new(),
            rev_ajena: false,
            rev_ya: false,
            rev_f: Default::default(),
            rev_habia: None,
            cuentas: vec![[0.0; 4]],
            cuenta: 0,
            prueba: false,
            cola: Vec::new(),
            aguante: Vec::new(),
            van: 0.0,
            muestras: VecDeque::with_capacity(16),
            piso: f64::INFINITY,
            nunca_visto: c.nunca_visto,
            ojo: lineas,
            lineas: vec![false; lineas],
            nuevas_l: vec![false; lineas],
            extrana: 0,
            pide: 0,
            contadas: 0,
            lejos: 0,
            cada: c.tau_corto as u64,
            espera: (c.tau_largo / c.tau_corto).ceil() as usize,
            pasos_vistos: 0,
            dejada: None,
            t: 0,
            deuda: 0.0,
            nivel: 0.0,
            serena: false,
            foto: None,
            historia: Vec::new(),
            xn: vec![0.0; lineas],
            xd: Vec::with_capacity(lineas),
            mantiene: c.mantiene,
            igual: c.igual,
            n_casos: c.n_casos,
            casos: VecDeque::with_capacity(c.n_casos + 1),
            medidas: Vec::new(),
            papelera: c.papelera.then(VecDeque::new),
        })
    }

    // ------------------------------------------------------------------ lo que ve
    /// Cada percepción despierta; devuelve las sinapsis de las dos medias.
    pub fn ver(&mut self, x: &[f32]) -> f64 {
        let (mut a_c, mut a_l) = (self.a_c, self.a_l);
        self.xn.copy_from_slice(x);
        if self.reconoce != Reconoce::No {
            let norma = (sdot(x, x).sqrt() as f64).max(1e-9) as f32;
            self.xn.iter_mut().for_each(|v| *v /= norma);
            self.abre += 1;
            self.intento += 1;
            if self.reconoce != Reconoce::Ver {
                a_c = a_c.max(1.0 / self.intento as f64);
            }
            if self.actual.is_none_or(|i| !self.todas[i].alcanza) {
                a_l = a_l.max(1.0 / (self.abre + self.cada) as f64);
            }
            media(&mut self.corta, &self.xn, self.a_c);
        }
        if self.nunca_visto {
            self.reparar();
        }
        media(&mut self.cerca, &self.xn, a_c);
        if self.contrasta {
            self.contrastar();
        }
        if self.reconoce == Reconoce::Ver {
            self.mirar();
        }
        if self.salida == 0 {
            media(&mut self.propio, &self.xn, a_l);
        }
        self.pasos_vistos += 1;
        if self.pasos_vistos % self.cada == 0 && self.salida == 0 && (self.reconoce != Reconoce::Ahora || self.intento >= self.cada) {
            let de = if self.reconoce == Reconoce::Previo { &self.corta } else { &self.cerca };
            self.muestras.push_back(parecido(de, &self.propio));
            if self.muestras.len() > self.espera {
                self.piso = self.piso.min(self.muestras.pop_front().unwrap());
                self.contadas += 1;
            }
        }
        (2 + self.lados.len()) as f64 * self.xn.iter().filter(|v| **v != 0.0).count() as f64
    }

    /// Con cada otra guardada: suma lo que se parece esto a la otra menos lo que se parece a lo propio, y nunca baja de cero.
    fn contrastar(&mut self) {
        let mut x = std::mem::take(&mut self.xd);
        x.clear();
        x.extend(self.xn.iter().map(|v| *v as f64));
        let mio = parecido(&x, &self.propio);
        let actual = self.actual;
        self.lados.retain(|l| self.r.contains(&l.otra) && Some(l.otra) != actual);
        for &i in &self.r {
            if Some(i) != actual && !self.lados.iter().any(|l| l.otra == i) {
                let (marca, n) = actual.and_then(|a| self.todas[a].marcas.iter().find(|m| m.0 == i)).map_or((0.0, 0), |m| (m.1, m.2));
                self.lados.push(Lado { otra: i, s: 0.0, tramo: 0.0, espera: VecDeque::new(), marca, n });
            }
        }
        let cierra = (self.pasos_vistos + 1) % self.cada == 0;
        for l in &mut self.lados {
            l.s = (l.s + parecido(&x, &self.todas[l.otra].visto) - mio).max(0.0);
            l.tramo = l.tramo.max(l.s);
            if cierra {
                l.espera.push_back(l.tramo);
                l.tramo = l.s;
                if l.espera.len() > self.espera {
                    l.marca = l.marca.max(l.espera.pop_front().unwrap());
                    l.n += 1;
                }
            }
        }
        self.xd = x;
    }

    /// La otra a la que lo que se ve se parece el doble de lo que nunca se pareció estando en lo suyo. Una sola percepción no alcanza.
    fn avisa(&self) -> Option<(usize, f64)> {
        let mut m: Option<(usize, f64)> = None;
        for l in &self.lados {
            if l.n >= self.espera as u64 && l.s > (2.0 * l.marca).max(1.0) && self.todas[l.otra].rango.is_some() && m.is_none_or(|x| l.s > x.1) {
                m = Some((l.otra, l.s));
            }
        }
        m
    }

    /// Lo que midió la abierta contra las otras, a su memoria.
    fn guardar_marcas(&mut self) {
        if let Some(a) = self.duena {
            for l in &self.lados {
                let z = &mut self.todas[a].marcas;
                match z.iter_mut().find(|m| m.0 == l.otra) {
                    Some(m) => *m = (l.otra, l.marca, l.n),
                    None => z.push((l.otra, l.marca, l.n)),
                }
            }
        }
    }

    /// Notar al ver: ¿sigue viendo lo normal de la rama abierta, o de las guardadas en lo mismo?
    fn mirar(&mut self) {
        if self.conocido.is_empty() || self.salida == 0 && self.pasos_vistos % self.cada == 0 {
            // las que se guardaron viendo lo mismo que se venía viendo: entre ellas deciden los fallos, y no lo que se ve
            self.conocido = self.r.iter().copied().filter(|&i| Some(i) == self.actual || self.normal(&self.propio, i)).collect();
        }
        let madura = self.contadas >= self.minimo;
        let s = if madura { parecido(&self.cerca, &self.propio) } else { 0.0 };
        let dentro = madura && s >= self.piso || self.conocido.iter().any(|&i| self.normal(&self.cerca, i));
        if dentro {
            if self.salida > 0 {
                // volvió: lo que vio en el medio también era lo suyo
                self.piso = self.piso.min(self.hondo);
                self.salida = 0;
            }
            self.suya = true;
        } else if self.suya {
            if self.salida == 0 {
                self.hondo = f64::INFINITY;
            }
            self.salida += 1;
            self.hondo = self.hondo.min(parecido(&self.cerca, &self.propio));
            media(&mut self.aqui, &self.xn, self.a_c.max(1.0 / self.salida as f64));
        }
    }

    /// Lo que vio una es normal para la otra: lo que se ve no las distingue.
    fn se_ven_igual(&self, a: usize, b: usize) -> bool {
        self.todas[a].iguales.contains(&b)
            || self.todas[b].iguales.contains(&a)
            || self.normal(&self.todas[a].visto, b)
            || self.normal(&self.todas[b].visto, a)
    }

    /// Es de las conocidas, o se ve igual que una.
    fn igual_a_lo_conocido(&self, i: usize) -> bool {
        self.heredadas.contains(&i) || self.conocido.iter().any(|&k| k == i || self.se_ven_igual(k, i))
    }

    /// Lo que se veía propuso otras, fallaron, y se volvió a la que se había dejado: la vista no las distingue.
    fn desmentida(&mut self, i: usize) {
        if self.contrasta {
            if let (true, Some((q, s))) = (self.partida.take() == Some(i), self.aviso.take()) {
                if let Some(m) = self.todas[i].marcas.iter_mut().find(|m| m.0 == q) {
                    m.1 = m.1.max(s);
                }
            }
            return;
        }
        if self.partida.take() == Some(i) {
            for k in 0..self.aguante.len() {
                let q = self.aguante[k].1;
                if q != i && !self.todas[i].iguales.contains(&q) {
                    self.todas[i].iguales.push(q);
                }
            }
        }
    }

    /// Otra guardada para la que esto es lo normal, y para la abierta no.
    fn otra_situacion(&self) -> bool {
        let v = if self.salida > self.cada * ((1 << self.vanas.min(20)) - 1) {
            &self.aqui
        } else if self.salida == 0 && !self.suya && !self.prueba && (!self.desmiente || self.abre >= self.cada << self.vanas.min(20)) {
            // recién abierta, lo que ve todavía es en parte de lo que hacía la anterior
            &self.cerca
        } else {
            return false;
        };
        self.r.iter().any(|&i| self.normal(v, i) && !self.igual_a_lo_conocido(i))
    }

    /// Una percepción entera de la situación de la rama abierta, cada tau_corto pasos. Devuelve las sinapsis que cuesta.
    pub fn caso(&mut self, x: &[f64]) -> f64 {
        if !self.mantiene || self.prueba || self.pasos_vistos % self.cada != 0 {
            return 0.0;
        }
        self.casos.push_back(x.iter().map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8).collect());
        if self.casos.len() > self.n_casos {
            self.casos.pop_front();
        }
        x.iter().filter(|v| **v != 0.0).count() as f64
    }

    fn borrar(&mut self, i: usize, que: &'static str) {
        self.r.retain(|q| *q != i);
        if let Some(p) = self.papelera.as_mut() {
            p.push_back((self.t, que, i));
        }
        self.historia.push((self.t, que, self.r.len() as i64));
    }

    /// La recién guardada, que es la abierta, contra todas las demás: las que deciden lo mismo se juntan.
    fn juntar(&mut self, v: &mut Vivos) {
        let r = self.actual.unwrap();
        let otras: Vec<usize> =
            self.r.iter().copied().filter(|&q| q != r && !self.todas[q].casos.is_empty() && !self.todas[r].casos.is_empty()).collect();
        for q in otras {
            let distancia = |casos: &[Vec<u8>], v: &mut Vivos| {
                let a = v.decisor.decide(&self.todas[r].pesos, casos);
                let b = v.decisor.decide(&self.todas[q].pesos, casos);
                let filas: Vec<f64> = a.iter().zip(&b).map(|(a, b)| suma64(a.len(), &|i| 0.5 * (a[i] - b[i]).abs())).collect();
                suma(&filas) / filas.len() as f64
            };
            let d = distancia(&self.todas[r].casos, v);
            let d = d.max(distancia(&self.todas[q].casos, v));
            self.medidas.push((self.t, format!("{d:.4}").parse().unwrap()));
            if d > self.igual {
                continue;
            }
            let (queda, sale) = if self.todas[q].alcanza && !self.todas[r].alcanza { (q, r) } else { (r, q) };
            let m = self.n_casos / 2;
            let ultimos = |c: &[Vec<u8>]| c[c.len().saturating_sub(m)..].to_vec();
            let mut casos = ultimos(&self.todas[sale].casos);
            casos.extend(ultimos(&self.todas[queda].casos));
            let rango = self.todas[r].rango.zip(self.todas[q].rango).map(|(a, b)| a.min(b));
            let z = &mut self.todas[queda];
            (z.casos, z.rango, z.usada) = (casos, rango, self.t);
            self.borrar(sale, "junta");
            self.actual = Some(queda);
            if queda == q {
                return;
            }
        }
    }

    /// Terminó una búsqueda: las probadas que se parecían tanto o más a lo que se ve, y no se eligieron, sobraron en lo suyo.
    fn elegida(&mut self, r: usize) {
        let s = parecido(&self.cerca, &self.todas[r].visto);
        for k in 0..self.aguante.len() {
            let q = self.aguante[k].1;
            if q != r && parecido(&self.cerca, &self.todas[q].visto) >= s {
                self.todas[q].saltos += 1;
            }
        }
        self.todas[r].saltos = 0;
        if self.mantiene {
            let sobran: Vec<usize> =
                self.r.iter().copied().filter(|&q| q != r && !self.todas[q].alcanza && self.todas[q].saltos >= 2).collect();
            for q in sobran {
                self.borrar(q, "olvida");
            }
        }
    }

    /// La posición de una rama entre las guardadas, o -1.
    fn lugar(&self, i: Option<usize>) -> i64 {
        i.and_then(|i| self.r.iter().position(|q| *q == i)).map_or(-1, |p| p as i64)
    }

    pub fn anota(&mut self, que: &'static str) {
        let i = self.lugar(self.actual);
        self.historia.push((self.t, que, i));
    }

    /// ¿Se puede soltar el hábito? Solo en la copia nueva o en una que quedó a medias: nunca en una que ya alcanzaba.
    pub fn suelta(&self) -> bool {
        self.actual.is_none_or(|i| !self.todas[i].alcanza)
    }

    pub fn vacia(&self) -> bool {
        self.r.is_empty()
    }

    pub fn practicando(&self) -> bool {
        self.practica.as_ref().is_some_and(|p| p.fase == Fase::Practica)
    }

    /// Lo que hace la que tiene el turno.
    pub fn actua(&mut self, wa: &[f64], phi: &[f64], logit: &mut [f64]) {
        let t = self.turnos.as_mut().unwrap();
        let otro = t.activa.map(|i| &self.todas[i].pesos.wa[..]);
        t.actua(wa, otro, phi, logit);
    }

    pub fn resultado(&mut self, cobro: bool, pierde: bool, wa: &mut [f64]) -> f64 {
        let (todas, abierta) = (&self.todas, self.actual);
        let conocida = self.en_lo_nuevo && self.r.iter().any(|&i| Some(i) != abierta && self.normal(&self.cerca, i));
        self.turnos.as_mut().unwrap().conocida = conocida;
        let ramas = self.r.iter().copied().filter(|&i| Some(i) != abierta);
        self.turnos.as_mut().unwrap().resultado(cobro, pierde, wa, ramas, |i| &todas[i].pesos.wa[..], todas.len())
    }

    // ------------------------------------------------------------------ guardar y abrir
    /// Lo que sabe la rama abierta, a la memoria.
    pub fn guardar(&mut self, v: &mut Vivos, alcanza: bool) -> usize {
        let suyo = self.suyo();
        if let Some(t) = self.turnos.as_mut() {
            t.olvidar();
        }
        let i = match self.actual {
            None => {
                if self.r.len() >= self.maximo {
                    let clave = |i: &usize| (self.todas[*i].alcanza, self.todas[*i].usada);
                    let viejo = *self.r.iter().min_by_key(|i| clave(i)).unwrap();
                    self.r.retain(|q| *q != viejo);
                    self.historia.push((self.t, "borra", self.r.len() as i64));
                }
                self.todas.push(Rama {
                    pesos: v.copia(),
                    visto: suyo,
                    alcanza,
                    usada: self.t,
                    usos: vec![self.t],
                    n: 0.0,
                    k: 0,
                    vueltas: 0,
                    rango: None,
                    cuenta: self.cuenta,
                    casos: Vec::new(),
                    saltos: 0,
                    iguales: std::mem::take(&mut self.heredadas),
                    marcas: Vec::new(),
                    tasa: None,
                    mejoraba: true,
                    mapa: Vec::new(),
                    mapas: Vec::new(),
                    lenta: Vec::new(),
                    nivel: 0.0,
                    serena: false,
                });
                let i = self.todas.len() - 1;
                self.r.push(i);
                self.actual = Some(i);
                self.duena = Some(i);
                i
            }
            Some(i) => {
                let r = &mut self.todas[i];
                r.pesos = v.copia();
                r.visto.copy_from_slice(&suyo);
                (r.alcanza, r.usada, r.n, r.k, r.vueltas) = (alcanza, self.t, 0.0, 0, 0);
                (r.tasa, r.mejoraba) = (None, true);
                self.usar(i);
                i
            }
        };
        if self.reconoce != Reconoce::No && self.contadas >= self.minimo {
            self.todas[i].rango = Some(self.piso);
        }
        self.todas[i].cuenta = self.cuenta;
        self.todas[i].mapa = self.actos.mapa.clone();
        if let Some((mapa, w)) = self.actos.firme() {
            self.todas[i].mapa.copy_from_slice(mapa);
            self.todas[i].pesos.marco[0].copy_from_slice(w);
        }
        if self.mapas {
            self.todas[i].mapas = self.suyos();
            self.puesta = Some(i);
        }
        if self.origen {
            self.todas[i].mapa = self.base.clone().unwrap_or_else(|| (0..self.actos.mapa.len()).collect());
        }
        self.todas[i].lenta = v.lenta.as_ref().map(|l| l.to_vec()).unwrap_or_default();
        (self.todas[i].nivel, self.todas[i].serena) = (self.nivel, self.serena);
        if self.mantiene {
            self.todas[i].casos = self.casos.iter().cloned().collect();
        }
        if crate::rev::llave("fV") {
            self.rev_f.insert(i, (self.actos.f.clone(), self.actos.vistos.clone()));
        }
        self.historia.push((self.t, if alcanza { "guarda" } else { "guarda a medias" }, self.r.len() as i64));
        if self.mantiene {
            self.juntar(v);
        }
        self.n
    }

    /// Diagnóstico: ese mapa de actos en la abierta y en todas las guardadas.
    pub fn con_mapa(&mut self, mapa: &[usize]) {
        for i in self.r.clone() {
            self.todas[i].mapa = mapa.to_vec();
        }
        self.actos.abrir(mapa);
    }

    /// Notó un cambio: hasta acá anduvo con el de antes. Si no se anota ahora, al guardarla solo se vería el de después.
    pub fn anduvo(&mut self) {
        if crate::rev::llave("map") {
            for l in &mut self.lados {
                (l.s, l.tramo) = (0.0, 0.0);      // lo que se vio era jugando con otros actos
            }
        }
        if let Some(m) = self.actos.firme().filter(|_| self.mapas).map(|f| f.0.to_vec()) {
            self.mios.retain(|q| *q != m);
            self.mios.push(m);
        }
    }

    /// Los mapas con que anduvo la abierta, con el de ahora al final. Uno a prueba todavía no cuenta.
    /// Diagnóstico (map): falló en algo de lo que ve líneas conocidas. Antes de descartar la rama, la prueba con cada mapa que conoce.
    fn otro_mapa(&mut self, suf: &mut Suficiencia) -> bool {
        let Some(i) = self.actual.filter(|&i| crate::rev::llave("map") && self.mapas && self.actos.sabe() && self.extrana == 0 && self.todas[i].alcanza) else { return false };
        for m in [self.actos.mapa.clone(), self.actos.firme().map_or_else(|| self.actos.mapa.clone(), |f| f.0.to_vec())] {
            if !self.rev_mapas.contains(&m) {
                self.rev_mapas.push(m);
            }
        }
        let todos = self.mios.iter().chain(self.todas[i].mapas.iter()).chain(self.r.iter().flat_map(|&j| self.todas[j].mapas.iter()));
        let Some(m) = todos.into_iter().find(|m| !self.rev_mapas.contains(m)).cloned() else { return false };
        self.actos.prueba_con(&m);
        for l in &mut self.lados {
            (l.s, l.tramo) = (0.0, 0.0);
        }
        suf.poner_cerrada();
        suf.cambios.push((suf.t, true));
        (self.lejos, self.salida, self.rev_bien) = (0, 0, 0.0);
        self.anota("otro mapa");
        true
    }

    fn suyos(&self) -> Vec<Vec<usize>> {
        let firme = self.actos.firme().map_or_else(|| self.actos.mapa.clone(), |f| f.0.to_vec());
        self.mios.iter().filter(|m| **m != firme).cloned().chain([firme.clone()]).collect()
    }

    /// Pone la rama i como la abierta.
    pub fn abrir(&mut self, v: &mut Vivos, i: usize) -> usize {
        if self.contrasta {
            self.guardar_marcas();
            self.duena = Some(i);
        }
        v.poner(&self.todas[i].pesos);
        self.rev_mapas.clear();
        if let Some((f, n)) = self.rev_f.get(&i) {
            self.actos.f.clone_from(f);
            self.actos.vistos.clone_from(n);
        }
        if let Some(t) = self.turnos.as_mut() {
            t.abrir();
        }
        let visto = self.todas[i].visto.clone();
        self.abierta = self.t;
        self.cuenta = self.todas[i].cuenta;
        if self.mapas {
            if let Some(p) = self.puesta {
                self.todas[p].mapas = self.suyos();
            }
            self.puesta = Some(i);
            self.mios = self.todas[i].mapas.clone();
            self.actos.elige(&self.mios);
        } else if self.cuerpo {
            self.actos.sigue();
        } else if self.origen {
            self.base = Some(self.todas[i].mapa.clone());
            self.actos.duda(&self.todas[i].mapa);
        } else {
            self.actos.abrir(&self.todas[i].mapa);
        }
        if let Some(l) = v.lenta.as_mut() {
            l.copy_from_slice(&self.todas[i].lenta);
        }
        self.desde(&visto);
        self.n
    }

    /// Sirvió: una vez por cada tramo que estuvo abierta, con el último paso del tramo.
    fn usar(&mut self, i: usize) {
        let (t, abierta) = (self.t, self.abierta);
        match self.todas[i].usos.last_mut() {
            Some(u) if *u >= abierta => *u = t,
            _ => self.todas[i].usos.push(t),
        }
    }

    /// Cuán a mano está: cada uso pesa la inversa del tiempo que pasó.
    fn a_mano(&self, i: usize) -> f64 {
        sum_py(self.todas[i].usos.iter().map(|&u| 1.0 / (self.t - u + 1) as f64))
    }

    /// Las que la vista no separa, en el orden en que se prueban. No borra ni cambia nada.
    fn entre_iguales(&mut self, c: Vec<usize>) -> Vec<usize> {
        let mut c = self.ordenar(c);
        match self.orden {
            Orden::Vista => {}
            Orden::Mano => {
                let m: Vec<f64> = (0..self.todas.len()).map(|i| self.a_mano(i)).collect();
                c.sort_by(|a, b| m[*b].total_cmp(&m[*a]));
            }
            Orden::Azar => {
                let k = self.moneda.entero(c.len());
                let i = c.remove(k);
                c.insert(0, i);
            }
        }
        c
    }

    /// Cuánto suele pasar entre dos consecuencias: lo sabe la red.
    pub fn suele(&mut self, intervalo: f64) {
        if self.nunca_visto && self.extrana == 0 {
            self.pide = (2.0 * intervalo).ceil() as u64;
        }
    }

    /// ¿Hace cuánto que no ve ninguna línea conocida? Si vuelve a ver una, lo que vio en el medio también es de acá.
    fn reparar(&mut self) {
        let x = &self.xn[..self.ojo];
        if !x.iter().any(|x| *x > 0.0) {
            return;
        }
        if self.lineas.iter().any(|l| *l) && !self.lineas.iter().zip(x).any(|(l, x)| *l && *x > 0.0) {
            self.extrana += 1;
            self.nuevas_l.iter_mut().zip(x).for_each(|(l, x)| *l |= *x > 0.0);
            return;
        }
        self.extrana = 0;
        self.rev_ajena = false;
        self.lineas.iter_mut().zip(x).zip(&mut self.nuevas_l).for_each(|((l, x), n)| *l |= std::mem::take(n) || *x > 0.0);
    }

    fn ajena(&self) -> bool {
        self.nunca_visto && (self.rev_ajena || self.pide > 0 && self.extrana >= self.pide)
    }

    /// ¿Esa guardada vio alguna vez algo de lo que se ve ahora? Si no, a prueba no puede servir. Solo se pregunta si esto es de otra situación.
    fn conoce(&self, i: usize) -> bool {
        !self.ajena() || self.xn[..self.ojo].iter().zip(&self.todas[i].visto).any(|(x, v)| *x > 0.0 && *v > 0.0)
    }

    fn desde(&mut self, visto: &[f64]) {
        self.rev_suyo.clear();
        self.lineas.clear();
        self.lineas.extend(visto[..self.ojo].iter().map(|v| *v > 0.0));
        self.casos.clear();
        self.lados.clear();
        self.propio.copy_from_slice(visto);
        self.muestras.clear();
        self.abre = 0;
        self.fuera = 0;
        self.suya = false;
        self.conocido.clear();
        self.piso = f64::INFINITY;
        self.contadas = 0;
        self.lejos = 0;
        self.salida = 0;
    }

    fn normal(&self, v: &[f64], i: usize) -> bool {
        if !self.conoce(i) {
            return false;
        }
        let r = &self.todas[i];
        r.rango.is_some_and(|g| parecido(v, &r.visto) >= g)
    }

    /// Falló mientras aprende: ¿lo que ve se fue de lo conocido, y de lo que venía viendo?
    fn salio(&mut self) -> bool {
        let rango = |i: usize| self.todas[i].rango.unwrap();
        if self.reconoce == Reconoce::Ahora {
            let con: Vec<usize> = self.r.iter().copied().filter(|&i| self.normal(&self.propio, i)).collect();
            let s = parecido(&self.cerca, &self.propio);
            return !con.is_empty() && con.iter().all(|&i| s.max(parecido(&self.cerca, &self.todas[i].visto)) < rango(i));
        }
        let con = &self.conocido;
        let mio = con.iter().fold(parecido(&self.corta, &self.propio), |m, &i| m.max(parecido(&self.corta, &self.todas[i].visto)));
        let salio = !con.is_empty()
            && con.iter().all(|&i| mio < rango(i))
            && self.r.iter().any(|&i| parecido(&self.corta, &self.todas[i].visto) > mio);
        if !salio {
            self.conocido = self.r.iter().copied().filter(|&i| self.normal(&self.propio, i)).collect();
        }
        salio
    }

    // ------------------------------------------------------------------ recordar
    /// Las de `c`, primero la que se guardó viendo lo más parecido a lo de ahora.
    fn ordenar(&self, mut c: Vec<usize>) -> Vec<usize> {
        let p: Vec<f64> = self.todas.iter().map(|r| parecido(&self.cerca, &r.visto)).collect();
        c.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
        c
    }

    fn recordar(&mut self, v: &mut Vivos, suf: &mut Suficiencia) -> usize {
        self.vio_otra = std::mem::take(&mut self.por_ver);
        // diagnóstico: falló, y de lo que ve ahora no conoce nada. No hace falta esperar más para buscar entre lo guardado
        if crate::rev::llave("ya") && self.nunca_visto && suf.fallo && self.extrana > 0 {
            self.rev_ajena = true;
            self.cerca.iter_mut().zip(&self.xn).for_each(|(c, x)| *c = *x as f64);
            self.corta.clone_from(&self.cerca);
            self.vio_otra = true;
            crate::rev::mas("busca ya", 1.0);
        }
        self.cola = if self.reconoce == Reconoce::Ver && self.salida > 0 {
            // salió de lo suyo y falló antes de poder decir de quién es lo que ve: las que se guardaron viendo otra cosa
            self.ordenar(self.r.iter().copied().filter(|&i| !self.igual_a_lo_conocido(i)).collect())
        } else if self.reconoce == Reconoce::Ver {
            // no conoce nada de lo que ve: las que alguna vez vieron algo de esto, aunque no se les parezca tanto como lo suyo de siempre
            if self.vieron && self.ajena() {
                self.ordenar(self.r.iter().copied().filter(|&i| self.conoce(i)).collect())
            } else {
                Vec::new()
            }
        } else {
            self.ordenar(self.r.clone())
        };
        self.aguante.clear();
        // la abierta acaba de mostrar que no alcanza: no se la vuelve a probar, y es de donde se sigue
        self.vino = self.actual.filter(|&i| self.reconoce == Reconoce::Ver && suf.fallo && !self.prueba && self.todas[i].alcanza);
        self.dudosa = self.salida < self.cada;
        self.heredadas.clear();
        self.historia.push((self.t, "recuerda", self.cola.len() as i64));
        if let Some(a) = self.azar.as_mut() {
            let i = self.r[a.entero(self.r.len())];
            self.cola.clear();
            self.aguante.push((0.0, i));
        }
        self.siguiente(v, suf)
    }

    /// Abre la candidata que sigue, a prueba; sin candidatas, a aprender.
    fn siguiente(&mut self, v: &mut Vivos, suf: &mut Suficiencia) -> usize {
        self.van = 0.0;
        if self.reconoce == Reconoce::Ver {
            // las que se guardaron viendo esto; si ninguna, las que dejó `recordar`
            // diagnóstico (noins): lo que ya se probó y no servía mientras aprende esto no se prueba otra vez, salvo que sea a la que se parece lo que ve ahora
            let avisada = self.aviso.map(|a| a.0);
            let probada = |i: usize| self.vino == Some(i) || self.aguante.iter().any(|q| q.1 == i) || avisada != Some(i) && self.rev_desc.contains(&i);
            let c: Vec<usize> = self.r.iter().copied().filter(|&i| !probada(i) && self.normal(&self.cerca, i)).collect();
            self.cola = if c.is_empty() { self.cola.iter().copied().filter(|&i| !probada(i) && self.conoce(i)).collect() } else { self.entre_iguales(c) };
            if self.cola.is_empty() && self.aguante.is_empty() && !self.no_aprende && crate::rev::llave("viva") {
                // falló y no reconoce a ninguna: antes de una copia, las que alguna vez vieron algo de lo que ve ahora
                let ve = |i: usize| self.xn[..self.ojo].iter().zip(&self.todas[i].visto).any(|(x, v)| *x > 0.0 && *v > 0.0);
                self.cola = self.ordenar(self.r.iter().copied().filter(|&i| !probada_(self.vino, i) && Some(i) != self.actual && ve(i)).collect());
                crate::rev::mas("prueba las que vieron algo", self.cola.len() as f64);
            }
            if self.cola.is_empty() && self.no_aprende && crate::rev::llave("otra") {
                // no puede aprender: una copia nueva no le sirve. Vuelve a las guardadas, primero la que más aguantó, y al final la que acaba de fallar
                let van = |i: usize| self.aguante.iter().rev().find(|q| q.1 == i).map_or(f64::INFINITY, |q| q.0);
                let ultima = self.aguante.last().map(|q| q.1).or(self.vino).or(self.actual);
                let mut c: Vec<usize> = self.ordenar(self.r.clone());
                c.sort_by(|&a, &b| (Some(a) == ultima).cmp(&(Some(b) == ultima)).then(van(b).total_cmp(&van(a))));
                self.cola = c;
                self.aguante.clear();
                self.vino = None;
            }
            if self.cola.is_empty() {
                let n = self.a_aprender(v);
                if self.despierta && suf.cerrada {
                    (suf.cerrada, suf.a, suf.m) = (false, 0.0, 0.0);
                    suf.cambios.push((suf.t, false));
                }
                return n;
            }
        } else if self.reconoce != Reconoce::No {
            let p = |i: usize| parecido(&self.cerca, &self.todas[i].visto);
            let suelo = self.r.iter().filter(|&&i| self.normal(&self.cerca, i)).map(|&i| p(i)).fold(None, |m: Option<f64>, x| {
                Some(m.map_or(x, |m| m.min(x)))
            });
            let suelo = suelo.unwrap_or(-1.0);
            let c = self
                .r
                .iter()
                .copied()
                .filter(|&i| !self.aguante.iter().any(|q| q.1 == i) && (self.todas[i].rango.is_none() || p(i) >= suelo))
                .collect();
            self.cola = self.ordenar(c);
        }
        if !self.cola.is_empty() {
            let i = self.cola.remove(0);
            self.actual = Some(i);
            self.prueba = true;
            suf.poner_cerrada();
            (suf.nivel, suf.lleva, suf.serena) = (suf.piso_nivel.max(self.todas[i].nivel), 0, self.todas[i].serena);
            if suf.examen {
                crate::rev::mas("abre en pleno examen", 1.0);
                if crate::rev::llave("exa") {
                    suf.examen = false;
                }
            }
            suf.cambios.push((suf.t, true));
            self.anota("prueba");
            return self.abrir(v, i);
        }
        let valor = |q: &(f64, usize)| if self.reconoce != Reconoce::No { parecido(&self.cerca, &self.todas[q.1].visto) } else { q.0 };
        let mut mejor = self.aguante[0];
        for q in &self.aguante[1..] {
            if valor(q) > valor(&mejor) {
                mejor = *q;
            }
        }
        let mejor = mejor.1;
        let n = self.abrir(v, mejor);
        let sigue = !self.todas[mejor].alcanza
            && self.dejada != Some(mejor)
            && (mejor == self.aguante[0].1 || (self.reconoce != Reconoce::No && self.normal(&self.cerca, mejor)));
        self.actual = sigue.then_some(mejor);
        if self.mapas && !sigue {
            self.puesta = None;
            self.mios = vec![self.actos.mapa.clone()];
            if self.sin_dudas {
                self.actos.otros.clear();
            }
            // lo notó por lo que ve, y eso no es lo normal de ninguna guardada
            let nuevo = !self.mira || self.vio_otra && !self.r.iter().any(|&i| self.normal(&self.cerca, i));
            self.actos.estrena(self.mide && nuevo, self.calla && nuevo);
        }
        if !sigue {
            self.cuentas.push([0.0; 4]);
            self.cuenta = self.cuentas.len() - 1;
        }
        self.dejada = None;
        self.prueba = false;
        self.elegida(mejor);
        let cerca = self.cerca.clone();
        self.desde(&cerca);
        let i = self.lugar(Some(mejor));
        self.historia.push((self.t, "aprende", i));
        n
    }

    /// Notar al ver: ninguna de las que vieron esto alcanza. Si estaba aprendiendo, sigue desde ahí y no pierde lo que llevaba, salvo que lo
    /// que ve no sea lo suyo y haya probado otras; si no, desde la que más aguantó. En la misma rama si es suya la situación y estaba a medias; si no, en una copia.
    fn a_aprender(&mut self, v: &mut Vivos) -> usize {
        // diagnóstico (cria): lo que ve es lo que venía viendo con la que acaba de fallar: no es otra cosa
        let piso = self.r.iter().filter_map(|&i| self.todas[i].rango).fold(1.0, f64::min);
        self.rev_vieja.clone_from(&self.propio);
        let misma_ = crate::rev::llave("cria") && parecido(&self.cerca, &self.propio) >= piso;
        // la que venía aprendiendo es de esto si lo que ve es lo suyo, o si se ve igual que una probada de la que sí lo es
        let suya = |d: usize| {
            self.normal(&self.cerca, d) || self.desmiente && self.aguante.iter().any(|q| self.normal(&self.cerca, q.1) && self.se_ven_igual(d, q.1))
        };
        // con contraste: la que estaba a prueba dice si lo que se vio desde que se abrió se parece más a la que se dejó
        let mas = |d: usize| self.contrasta && self.lados.iter().any(|l| l.otra == d && l.s > 0.0);
        // una completa que falló acá no es la de esto: no hay por qué empezar de ella. Una a medias, fallando y todo, sí
        let ajena = self.aguante.iter().any(|q| !self.todas[q.1].alcanza && self.normal(&self.cerca, q.1));
        let es_suya = self.dejada.is_some_and(|d| suya(d) || mas(d));
        let mejor = self.dejada.filter(|_| es_suya || self.vuelve && !ajena || self.aguante.is_empty()).or_else(|| {
            let mut m: Option<(f64, usize)> = None;
            for q in &self.aguante {
                if m.is_none_or(|x| q.0 > x.0) {
                    m = Some(*q);
                }
            }
            m.map(|q| q.1).or(self.actual)
        });
        let mejor = mejor.unwrap();
        let n = self.abrir(v, mejor);
        // se volvió a la que se había dejado, y lo que se ve es lo suyo: la vista se había equivocado
        let vuelve = self.dejada == Some(mejor) && (self.contrasta || self.desmiente && self.normal(&self.cerca, mejor));
        self.vanas = if vuelve && !self.contrasta { self.vanas + 1 } else { 0 };
        let es_suya = es_suya && self.dejada == Some(mejor);
        let sigue = !self.todas[mejor].alcanza && (es_suya || self.normal(&self.cerca, mejor));
        self.actual = sigue.then_some(mejor);
        self.rev_ajena = false;
        self.rev_pend = !sigue;
        if crate::rev::llave("noins") {
            for q in &self.aguante {
                if !self.rev_desc.contains(&q.1) && q.1 != mejor {
                    self.rev_desc.push(q.1);
                }
            }
        }
        self.rev_nuevo = !sigue && !misma_ && !self.r.iter().any(|&i| self.normal(&self.cerca, i));
        let habia = self.rev_habia.take().filter(|h| sigue && vuelve && h.0 == mejor && crate::rev::llave("piso"));
        if self.mapas && !sigue {
            self.puesta = None;
            self.mios = vec![self.actos.mapa.clone()];
            if self.sin_dudas {
                self.actos.otros.clear();
            }
            // lo notó por lo que ve, y eso no es lo normal de ninguna guardada
            let nuevo = !self.mira || self.vio_otra && !self.r.iter().any(|&i| self.normal(&self.cerca, i));
            self.actos.estrena(self.mide && nuevo, self.calla && nuevo);
        }
        if !sigue {
            self.cuentas.push([0.0; 4]);
            self.cuenta = self.cuentas.len() - 1;
        }
        if !sigue {
            self.lados.clear();
            self.duena = None;
        }
        self.dejada = None;
        self.prueba = false;
        self.elegida(mejor);
        // si recién salió de lo suyo puede ser la caída misma: la copia empieza en la situación de la que viene
        let misma = self.normal(&self.cerca, mejor) || self.vino == Some(mejor) && self.dudosa;
        if vuelve {
            self.desmentida(mejor);
        }
        self.partida = None;
        if !sigue && misma && self.desmiente {
            self.heredadas = self.todas[mejor].iguales.clone();
            self.heredadas.push(mejor);
        }
        if !sigue && !misma {
            let cerca = self.cerca.clone();
            self.desde(&cerca);
        }
        if let Some((_, propio, piso, contadas)) = habia {
            crate::rev::mas("recupera lo que había visto", 1.0);
            self.propio = propio;
            (self.piso, self.contadas, self.suya) = (piso, contadas, true);
        }
        let i = self.lugar(Some(mejor));
        self.historia.push((self.t, "aprende", i));
        n
    }

    /// El sostén de lo guardado; dormida, es lo único que ocurre.
    pub fn sostener(&mut self) -> f64 {
        self.t += 1;
        self.deuda += (self.n * self.r.len()) as f64 / self.sosten;
        let n = self.deuda.trunc();
        self.deuda -= n;
        n
    }

    /// El paso, con la cuenta del nivel propio de cada rama.
    pub fn paso(&mut self, v: &mut Vivos, suf: &mut Suficiencia, antes: bool, sabe: bool) -> (f64, bool) {
        if suf.ingreso > 0.01 * suf.gasto_u {
            self.rev_suyo.clone_from(&self.propio);
        }
        self.nivel = if sabe || antes { suf.nivel } else { 0.0 };
        self.serena = (sabe || antes) && suf.serena;
        let aprende = !antes && !sabe;
        let mut n = 0.0;
        if aprende && suf.es_mejor {
            self.foto = Some((v.copia(), self.propio.clone()));
            n = self.n as f64;
        }
        let (m, otra) = if aprende && suf.cayo && self.foto.is_some() { (self.sostener() + self.cayo(v, suf) as f64, true) } else { self.paso_(v, suf, antes, sabe) };
        if otra {
            self.foto = None;
            if !suf.cerrada {
                suf.empezar();
            }
        }
        (n + m, otra)
    }

    /// Diagnóstico (sirve): lo que vio cuenta como suyo hasta la última vez que cobró. Lo de después puede ser ya de otro juego, y todavía no lo notó.
    fn suyo(&self) -> Vec<f64> {
        if crate::rev::llave("sirve") && !self.rev_suyo.is_empty() {
            self.rev_suyo.clone()
        } else {
            self.propio.clone()
        }
    }

    /// Revisión: cuánto se alejó la corteza con que juega de la que tiene guardada, relativo.
    pub fn deriva(&self, w: &[f32]) -> Option<f64> {
        let g = &self.todas[self.actual?].pesos.corteza[0];
        let (mut d, mut n) = (0.0f64, 0.0f64);
        for (a, b) in w.iter().zip(g) {
            d += ((a - b) as f64).powi(2);
            n += (*b as f64).powi(2);
        }
        Some((d / n).sqrt())
    }

    /// Guarda como completo lo que era al terminar su mejor bloque.
    fn mejor_momento(&mut self, v: &mut Vivos, suf: &Suficiencia) -> usize {
        let (pesos, propio) = self.foto.take().unwrap();
        v.poner(&pesos);
        (self.propio, self.nivel) = (propio, suf.mejor.unwrap());
        self.guardar(v, true)
    }

    /// Falla mucho más que en su mejor momento: cambió el desafío. Aquello se guarda como completo, y lo de ahora se aprende en otra rama.
    fn cayo(&mut self, v: &mut Vivos, suf: &mut Suficiencia) -> usize {
        self.intento = 0;
        let n = self.mejor_momento(v, suf);
        self.anota("cayó");
        self.partida = None;
        self.usar(self.actual.unwrap());
        n + self.recordar(v, suf)
    }

    /// Un paso, después de contar fallos: (sinapsis cambiadas, si se abrió otra rama).
    fn paso_(&mut self, v: &mut Vivos, suf: &mut Suficiencia, antes: bool, sabe: bool) -> (f64, bool) {
        // diagnóstico: recién cuando la vista se asentó decide si es algo que no conoce
        self.rev_ya = false;
        if self.rev_pend && (self.prueba || self.actual.is_some()) {
            self.rev_pend = false;
        }
        let tarda = if crate::rev::llave("tarde3") { 3 } else { 1 } * self.cada;
        if self.rev_pend && self.abre >= tarda {
            self.rev_pend = false;
            let piso = self.r.iter().filter_map(|&i| self.todas[i].rango).fold(1.0, f64::min);
            let igual = crate::rev::llave("vieja") && parecido(&self.cerca, &self.rev_vieja) >= piso;       // lo mismo que venía viendo con la que falló
            self.rev_ya = !igual && !self.r.iter().any(|&i| self.normal(&self.cerca, i));
            self.rev_nuevo = self.rev_ya;
        }
        let n = self.sostener();
        if suf.fallo {
            self.intento = 0;
        }
        // diagnóstico: mientras aprende, después de la primera búsqueda, no vuelve a buscar
        let firme = crate::rev::llave("firme") && !self.prueba && !antes && !sabe && self.historia.iter().any(|h| h.1 == "aprende");
        // diagnóstico (pac): recién abierta, mientras junta los veinte efectos que dicen qué hacen sus actos, la vista sola no la cambia
        let junta = crate::rev::llave("pac") && self.actos.juntando();
        let aviso = if self.contrasta && !firme && !junta { self.avisa() } else { None };
        if sabe || self.ajena() {
            self.rev_desc.clear();
        }
        if sabe && !self.rev_mapas.is_empty() {
            self.rev_bien = if suf.fallo { 0.0 } else { self.rev_bien + 1.0 / suf.oportunidad() };
            if self.rev_bien >= suf.h / suf.pend {
                self.rev_mapas.clear();
            }
        }
        let ajena = !firme && self.ajena() && suf.premio > 0.0 && !self.prueba && (self.actual.is_some() || antes || self.abre >= self.cada);
        if ajena {
            self.historia.push((self.t, "nada conocido", -1));
        }
        if ajena || self.reconoce == Reconoce::Ver && suf.premio > 0.0 && if self.contrasta { aviso.is_some() } else { self.otra_situacion() } {
            // cambió el desafío, y no hizo falta fallar: lo que se ve es de otra
            if let Some((i, _)) = aviso {
                self.cerca.clone_from(&self.todas[i].visto);
                self.corta.clone_from(&self.todas[i].visto);
            } else if ajena {
                self.cerca.iter_mut().zip(&self.xn).for_each(|(c, x)| *c = *x as f64);
                self.corta.clone_from(&self.cerca);
            } else if self.salida > 0 {
                self.cerca.copy_from_slice(&self.aqui);
                self.corta.copy_from_slice(&self.aqui);
            }
            let mut m = 0;
            if let Some(p) = self.practica.as_mut().filter(|p| p.fase != Fase::Reposo) {
                (p.fase, p.copia) = (Fase::Reposo, None);
                v.poner(&self.todas[self.actual.unwrap()].pesos);
            }
            // una rama que se abrió hace menos de lo que tarda en saber qué ve no es de nadie: no se guarda
            if !self.prueba && (self.actual.is_some() || antes || self.abre >= self.cada) {
                let entero = !antes && suf.propio && suf.quieto && self.foto.is_some();
                if entero {
                    m += self.mejor_momento(v, suf);
                } else if !antes || self.actual.is_none() {
                    m += self.guardar(v, antes);
                }
                let i = self.actual.unwrap();
                self.todas[i].usada = self.t;
                self.usar(i);
                if !antes && !entero {
                    self.dejada = Some(i);
                }
            }
            self.anota("ve otra");
            if !self.prueba {
                self.partida = self.actual;
                self.aviso = aviso;
            }
            self.por_ver = true;
            m += self.recordar(v, suf);
            if ajena {
                self.lineas.iter_mut().zip(&mut self.nuevas_l).for_each(|(l, n)| *l |= std::mem::take(n));
                self.extrana = 0;
            }
            return (n + m as f64, true);
        }
        if let Some(mut p) = self.practica.take() {
            let q = p.paso(self, v, suf, antes, sabe);
            self.practica = Some(p);
            if let Some((m, otra)) = q {
                return (n + m as f64, otra);
            }
        }
        if self.prueba {
            self.van += 1.0 / suf.oportunidad();
            self.suya = self.suya || (self.reconoce != Reconoce::No && self.normal(&self.cerca, self.actual.unwrap()));
        }
        if sabe {
            if !antes && !self.prueba {
                self.vanas = 0;
                return (n + self.guardar(v, true) as f64, false);
            }
            if self.prueba && self.van >= suf.h / suf.pend {
                self.prueba = false;
                self.cola.clear();
                self.dejada = None;
                let i = self.actual.unwrap();
                self.todas[i].usada = self.t;
                self.usar(i);
                if self.reconoce == Reconoce::Ver {
                    // se sostuvo: lo que ve es suyo, aunque no lo pareciera
                    let s = parecido(&self.cerca, &self.todas[i].visto);
                    if let Some(g) = self.todas[i].rango.as_mut() {
                        *g = g.min(s);
                    }
                }
                if self.contrasta {
                    self.desmentida(i);
                }
                if self.desmiente {
                    self.vanas = if self.partida == Some(i) { self.vanas + 1 } else { 0 };
                    self.desmentida(i);
                }
                self.elegida(i);
                self.anota("alcanza");
            }
            return (n, false);
        }
        if antes && self.otro_mapa(suf) {
            return (n, false);
        }
        if antes {
            if self.prueba {
                let i = self.actual.unwrap();
                if self.reconoce != Reconoce::Ver && self.suya && !self.normal(&self.cerca, i) {
                    return (n + self.recordar(v, suf) as f64, true);
                }
                self.aguante.push((self.van, i));
                return (n + self.siguiente(v, suf) as f64, true);
            }
            let mut m = 0;
            if self.actual.is_none() {
                m += self.guardar(v, true);
            }
            self.todas[self.actual.unwrap()].usada = self.t;
            self.usar(self.actual.unwrap());
            self.partida = None;
            m += self.recordar(v, suf);
            return (n + m as f64, true);
        }
        if suf.fallo && suf.premio > 0.0 {
            let propio = self.reconoce != Reconoce::Ver || self.desmiente;
            let lejos = self.salida > 0 || propio && self.contadas >= self.minimo && parecido(&self.cerca, &self.propio) < self.piso;
            self.lejos = if lejos { self.lejos + 1 } else { 0 };
            self.fuera = if matches!(self.reconoce, Reconoce::Previo | Reconoce::Ahora) && self.salio() { self.fuera + 1 } else { 0 };
            let nada = crate::rev::llave("noins") && !self.rev_desc.is_empty() && self.r.iter().all(|i| Some(*i) == self.actual || self.rev_desc.contains(i));
            if nada && self.lejos >= 2 {
                crate::rev::mas("no insiste", 1.0);
            }
            if (self.lejos >= 2 || self.fuera >= 2) && !firme && !nada {
                let entero = suf.propio && suf.quieto && self.foto.is_some();
                let m = if entero { self.mejor_momento(v, suf) } else { self.guardar(v, false) };
                self.dejada = self.actual.filter(|_| !entero);
                if let Some(d) = self.dejada {
                    let p = self.piso.min(self.hondo).min(parecido(&self.cerca, &self.propio));
                    self.rev_habia = Some((d, self.propio.clone(), p, self.contadas));
                }
                self.partida = None;
                return (n + (m + self.recordar(v, suf)) as f64, true);
            }
        }
        (n, false)
    }

    /// Termina una práctica con la original puesta y la apaga: para examinar lo que sabe.
    pub fn sin_practica(&mut self, v: &mut Vivos) {
        if let Some(p) = self.practica.take() {
            if p.fase != Fase::Reposo {
                v.poner(&self.todas[p.de.unwrap()].pesos);
            }
        }
    }
}

fn media(m: &mut [f64], x: &[f32], a: f64) {
    for (m, x) in m.iter_mut().zip(x) {
        *m += a * (*x as f64 - *m);
    }
}

impl Practica {
    fn volver(&mut self, r: &mut Ramas, v: &mut Vivos, suf: &mut Suficiencia, que: &'static str) -> usize {
        if !suf.cerrada {
            suf.cambios.push((suf.t, true));
        }
        suf.poner_cerrada();
        self.fase = Fase::Reposo;
        r.anota(que);
        v.poner(&r.todas[self.de.unwrap()].pesos);
        r.n
    }

    /// None: sigue lo de siempre. Si no, sinapsis cambiadas y si cambió de pesos.
    fn paso(&mut self, r: &mut Ramas, v: &mut Vivos, suf: &mut Suficiencia, antes: bool, sabe: bool) -> Option<(usize, bool)> {
        let o = r.actual?;
        if !antes || r.prueba || !r.todas[o].alcanza {
            return None;
        }
        let (tt, u, fallo) = (suf.h / suf.pend, 1.0 / suf.oportunidad(), suf.fallo as i64);
        let cuatro = |k: i32| 4f64.powi(k);
        if self.fase == Fase::Reposo {
            if self.de != Some(o) {
                if self.espera > 0.0 {
                    crate::rev::mas("esperas perdidas", 1.0);
                }
                if let Some(d) = self.de {
                    self.esperas.insert(d, self.espera);
                }
                self.de = Some(o);
                self.copia = None;
                self.espera = 0.0;
                if crate::rev::llave("esp") {
                    self.espera = self.esperas.get(&o).copied().unwrap_or(0.0).max(0.0);
                }
            }
            let q = &mut r.todas[o];
            if !sabe {
                q.k = (q.k - 1).max(0);
                self.copia = None;
                return None;
            }
            q.n += u;
            q.k += fallo;
            self.espera -= u;
            if q.k == 0 && !(self.mejora && q.mejoraba && !(suf.descansa && suf.serena)) || self.espera > 0.0 || fallo > 0 {
                return None;
            }
            let copia = self.copia.get_or_insert_with(|| q.pesos.clone());
            self.fase = Fase::Practica;
            self.quedan = tt * 2f64.powi(q.vueltas);
            (self.n, self.k) = (0.0, 0);
            (self.ingreso, self.pasos) = (0.0, 0);
            (self.corr, self.gas, self.llenos) = (0.0, 0.0, 0.0);
            if self.esperas.remove(&o).is_some_and(|e| e > 0.0) {
                crate::rev::mas("practica antes de su espera", 1.0);
            }
            crate::rev::mas("practicas", 1.0);
            v.poner(copia);
            r.anota("practica");
            return Some((r.n, true));
        }
        self.quedan -= u;
        if self.fase == Fase::Practica {
            self.practicado += u;
            self.pagados[0] += fallo;
            if !sabe {
                self.copia = None;
                self.espera = tt * cuatro(r.todas[o].vueltas);
                r.todas[o].vueltas += 1;
                return Some((self.volver(r, v, suf, "descarta la copia"), true));
            }
            if self.directa {
                (self.n, self.k) = (self.n + u, self.k + fallo);
                self.ingreso += suf.ingreso;
                let c = suf.ingreso > 0.01 * suf.gasto_u;
                self.corr += if c && suf.lleno { suf.ingreso.max(suf.premio) } else { suf.ingreso };
                self.llenos += (c && suf.lleno) as u8 as f64;
                self.gas += suf.gasto_u;
                self.pasos += 1;
            }
            if self.quedan > 0.0 {
                return Some((0, false));
            }
            if self.directa {
                // siguió aprendiendo una vuelta entera y siempre alcanzó: lo guardado se pone al día. Si falló alguna vez, sigue
                let q = &mut r.todas[o];
                let p = self.pasos as f64;
                let tasa = if crate::rev::llave("tasa") { self.corr } else { self.ingreso } / p;
                crate::rev::nota(format!("vuelta {} {} {:.6e} {:.6e} {:.6e} {:?} {} {}", r.t, o, self.ingreso / p, self.corr / p, self.gas / p, q.tasa, self.llenos, self.pasos));
                if self.mejora && q.tasa.is_some_and(|m| tasa <= m) {
                    // dejó de mejorar: vuelve lo guardado, y descansa hasta el próximo fallo
                    (q.mejoraba, q.k) = (false, 0);
                    self.espera = tt * cuatro(q.vueltas);
                    q.vueltas += 1;
                    self.copia = None;
                    return Some((self.volver(r, v, suf, "no mejora"), true));
                }
                (q.tasa, q.mejoraba) = (Some(tasa), true);
                suf.nivel = suf.piso_nivel.max(suf.nivel.min(self.k as f64 / self.n));
                q.nivel = suf.nivel;
                q.pesos = v.copia();
                (q.n, q.k, q.vueltas) = (self.n, self.k, 0);
                self.copia = None;
                self.espera = 0.0;
                return Some((self.volver(r, v, suf, "adopta"), false));
            }
            self.copia = Some(v.copia());
            self.n = 0.0;
            self.k = 0;
            self.fase = Fase::Compara;
            self.turno_copia = true;
            self.quedan = tt * cuatro(r.todas[o].vueltas);
            r.anota("compara");
            return Some((r.n, false));
        }
        let q = &mut r.todas[o];
        if self.turno_copia {
            self.n += u;
            self.k += fallo;
            self.pagados[1] += fallo;
        } else if sabe {
            q.n += u;
            q.k += fallo;
        }
        if !sabe && !self.turno_copia {
            q.k = (q.k - 1).max(0);
            self.fase = Fase::Reposo;
            self.copia = None;
            return None;
        }
        let peor = !sabe || evidencia(self.k, self.n, q.k, q.n) >= self.umbral;
        if !peor && evidencia(q.k, q.n, self.k, self.n) >= self.umbral {
            q.pesos = self.copia.take().unwrap();
            (q.n, q.k, q.vueltas) = (self.n, self.k, 0);
            self.espera = 0.0;
            return Some((self.volver(r, v, suf, "adopta"), true));
        }
        if peor || self.quedan <= 0.0 {
            self.espera = self.quedan.max(0.0);
            q.vueltas += 1;
            if peor {
                self.copia = None;
            }
            return Some((self.volver(r, v, suf, if peor { "descarta la copia" } else { "sin decidir" }), true));
        }
        if self.turno_copia && self.n >= q.n + tt {
            self.turno_copia = false;
            v.poner(&q.pesos);
            return Some((r.n, true));
        }
        if !self.turno_copia && q.n >= self.n + tt {
            self.turno_copia = true;
            v.poner(self.copia.as_ref().unwrap());
            return Some((r.n, true));
        }
        Some((0, false))
    }
}

fn probada_(vino: Option<usize>, i: usize) -> bool {
    vino == Some(i)
}
