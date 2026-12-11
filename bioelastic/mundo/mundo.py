"""El mundo: una grilla chica, determinista por semilla, que escribe los cuerpos.

Contiene parches de comida que se regeneran (con sabores: real, falsa idéntica a la vista y sin
energía, tóxica), una amenaza que se acerca con expansión visual (o depredadores que evolucionan,
en la fase 4), dos contextos A y B, tres zonas con pantallas (aprendible, ya aprendida, ruido),
un refugio, dos señales exteroceptivas, y otros agentes.

Aislamiento: el agente ("mente") recibe sólo una `Observacion` inmutable y devuelve una `Salida`
(acción y gasto contado). No tiene referencia al mundo, al cuerpo, a archivos, a la red ni al reloj:
la vida y la muerte son variables del cuerpo que escribe el mundo.

Balance de energía (se verifica en cada paso):
    sum(cuerpos) + sum(parches) + sum(depredadores) + disipada == entrada
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, NamedTuple

import numpy as np

from .cuerpo import N_SABORES, Cuerpo, Interocepcion

ACCIONES = ("quieto", "norte", "sur", "este", "oeste", "comer")
N_ACCIONES = len(ACCIONES)
_MOV = np.array([[0, 0], [-1, 0], [1, 0], [0, 1], [0, -1], [0, 0]])
CANALES = ("comida", "amenaza", "pared", "agente", "refugio", "pantalla")
ROLES = ("real", "falsa", "toxica")


@dataclass
class ConfigMundo:
    lado: int = 14
    radio: int = 2
    n_parches: int = 6
    stock_max: int = 4
    p_regen: float = 0.03            # prob. por paso y parche de regenerar un bocado
    K_bocado: float = 0.08           # energía de un bocado real
    K_toxico: float = 0.02           # energía de un bocado tóxico
    toxina_bocado: float = 0.3
    roles: tuple = ("real", "falsa", "toxica", "real")   # rol de cada sabor
    sabores_parches: tuple = (0, 0, 0, 0, 3, 3)          # sabor de cada parche inicial
    # gasto
    E0: float = 0.6
    E_max: float = 1.0
    basal: float = 0.0010
    mover: float = 0.0008            # también cuesta intentar comer (morder, masticar)
    por_spike: float = 2.0e-5
    por_sinapsis: float = 4.0e-8
    reparar: float = 0.05            # energía por unidad de integridad reparada
    tasa_reparacion: float = 0.002
    desintox: float = 0.02           # energía por unidad de toxina eliminada
    tasa_desintox: float = 0.01
    edad_max: int = 10 ** 9
    T_letal: float = 1.0
    # intestino: constantes de tiempo de los dos compartimentos
    tau_est_E: float = 4.0
    tau_int_E: float = 8.0
    tau_est_T: float = 12.0
    tau_int_T: float = 15.0
    # amenaza guionada (fases 1-3)
    amenaza: bool = True
    p_amenaza: float = 0.004
    vel_amenaza: float = 0.6
    dano_amenaza: float = 0.3
    persistencia_amenaza: int = 40
    # zonas y refugio
    zonas: bool = True
    refugio: bool = True
    # mundo que cambia (fase 4): cambios de regla por paso (Poisson)
    tasa_cambio: float = 0.0
    # contexto que alterna solo (fase 4); 0 = lo fija el experimento
    periodo_contexto: int = 0
    # depredadores que evolucionan (fase 4)
    depredadores: bool = False
    n_depredadores_max: int = 6
    pred_gasto: float = 0.002
    pred_robo: float = 0.15
    pred_umbral_repro: float = 1.6
    pred_inmigracion: bool = True
    p_ruido_senal: float = 0.01      # señal exteroceptiva no informativa
    senal_peligro: int = 0           # qué señal anuncia al depredador (cambia con el mundo)
    radio_senal: int = 5
    # reproducción (fase 4)
    reproduccion: bool = False
    costo_repro: float = 0.10
    E_hijo: float = 0.4
    n_max_agentes: int = 32
    tasa_mutacion: float = 1.0


class Observacion(NamedTuple):
    """Lo único que entra al agente. Arreglos de sólo lectura y floats."""
    vision: np.ndarray       # (6, 2r+1, 2r+1)
    olfato: np.ndarray       # (4,) N S E O
    expansion: float         # tamaño visual de la amenaza más cercana, [0, 1]
    dir_amenaza: np.ndarray  # (4,) N S E O
    senal: np.ndarray        # (2,)
    gusto: np.ndarray        # (4,) sabor del bocado del paso anterior
    contexto: np.ndarray     # (2,)
    pantalla: np.ndarray     # (4,) símbolo
    tinte: np.ndarray        # (3,) qué pantalla
    aliento: np.ndarray      # (4,) sabor que huele en un congénere adyacente
    lugar: np.ndarray        # (16,) campos de lugar gruesos (puntos de referencia lejanos)
    intero: Interocepcion


class Salida(NamedTuple):
    accion: int
    spikes: int
    sinapsis: int


class ConductaInvalida(RuntimeError):
    """El agente devolvió algo que no es una acción del mundo."""


@dataclass
class _Agente:
    cuerpo: Cuerpo
    mente: object
    pos: np.ndarray
    genoma: object = None
    accion: int = 0
    gusto: int = -1
    madre: int = -1
    nacimiento: int = 0
    confin: tuple | None = None
    registro: dict = field(default_factory=dict)


@dataclass
class _Depredador:
    pos: np.ndarray
    vel: float
    sigilo: float          # 1 = se ve entero; menor = se ve más chico (expansión débil)
    persistencia: int
    E: float = 0.0
    objetivo: int = -1
    edad: int = 0
    caza: int = 0
    guionado: bool = True


class Mundo:
    def __init__(self, cfg: ConfigMundo | None = None, semilla: int = 0,
                 fabrica: Callable | None = None):
        self.cfg = cfg = cfg or ConfigMundo()
        self.rng = np.random.default_rng(semilla)
        self._llave = object()
        self.fabrica = fabrica                     # (genoma, semilla) -> mente; sólo fase 4
        self.t = 0
        self.entrada = 0.0
        self.disipada = 0.0
        self.contexto = 0
        self.senal_global = np.zeros(2)
        self.roles = list(cfg.roles)
        self.senal_peligro = cfg.senal_peligro
        self.agentes: dict[int, _Agente] = {}
        self.muertos: list[dict] = []
        self._sig_id = 0
        self.depredadores: list[_Depredador] = []
        self.cambios = 0
        self.choques_pendientes: dict[int, float] = {}
        self.toxina_pendiente: dict[int, float] = {}
        self.eventos: list[tuple] = []             # (t, tipo, id, dato) para los experimentos
        L = cfg.lado
        # zonas: tres bloques 3x3 en esquinas; refugio en la cuarta
        self.zonas = []
        if cfg.zonas:
            for (r0, c0) in [(1, 1), (1, L - 4), (L - 4, 1)]:
                self.zonas.append((r0, c0, r0 + 3, c0 + 3))
        self.refugio = (L - 4, L - 4, L - 1, L - 1) if cfg.refugio else None
        # dinámica de las pantallas: 0 aprendible, 1 ya aprendida, 2 ruido
        self.tablas = [self.rng.integers(0, 4, size=(4, 4, N_ACCIONES)) for _ in range(2)]
        self.simbolo = np.zeros(3, dtype=int)
        self.simbolo_prev = np.zeros(3, dtype=int)
        self.rol_zona = [0, 1, 2]
        r = cfg.radio
        self._estatico = np.zeros((3, L + 2 * r, L + 2 * r))        # pared, refugio, pantalla
        self._estatico[0] = 1.0
        self._estatico[0, r:r + L, r:r + L] = 0.0
        for z in self.zonas:
            self._estatico[2, r + z[0]:r + z[2], r + z[1]:r + z[3]] = 1.0
        if self.refugio is not None:
            q = self.refugio
            self._estatico[1, r + q[0]:r + q[2], r + q[1]:r + q[3]] = 1.0
        # parches
        self.parche_pos = np.zeros((0, 2), dtype=int)
        self.parche_stock = np.zeros(0, dtype=int)
        self.parche_sabor = np.zeros(0, dtype=int)
        for s in cfg.sabores_parches[:cfg.n_parches]:
            self.agregar_parche(int(s))

    # ------------------------------------------------------------------ geometría
    def _ocupable(self, p) -> bool:
        L = self.cfg.lado
        return 0 <= p[0] < L and 0 <= p[1] < L

    def _en(self, rect, p) -> bool:
        return rect is not None and rect[0] <= p[0] < rect[2] and rect[1] <= p[1] < rect[3]

    def zona_de(self, p) -> int:
        for z, rect in enumerate(self.zonas):
            if self._en(rect, p):
                return z
        return -1

    def en_refugio(self, p) -> bool:
        return self._en(self.refugio, p)

    def _celda_libre(self) -> np.ndarray:
        L = self.cfg.lado
        for _ in range(1000):
            p = self.rng.integers(0, L, 2)
            if self.zona_de(p) < 0 and not self.en_refugio(p) and not any(
                    (q == p).all() for q in self.parche_pos):
                return p
        return self.rng.integers(0, L, 2)

    # ------------------------------------------------------------------ energía
    def energia_bocado(self, sabor: int) -> float:
        rol = self.roles[sabor]
        return {"real": self.cfg.K_bocado, "falsa": 0.0, "toxica": self.cfg.K_toxico}[rol]

    def energia_parches(self) -> float:
        return float(sum(st * self.energia_bocado(s) for st, s in zip(self.parche_stock, self.parche_sabor)))

    def balance(self) -> float:
        """Residuo del balance de energía; debe ser 0 (a redondeo)."""
        cuerpos = sum(a.cuerpo.contenido_energia() for a in self.agentes.values())
        preds = sum(d.E for d in self.depredadores)
        return cuerpos + self.energia_parches() + preds + self.disipada - self.entrada

    # ------------------------------------------------------------------ población
    def agregar_parche(self, sabor: int, pos=None, stock=None) -> int:
        p = np.asarray(pos if pos is not None else self._celda_libre(), dtype=int)
        st = self.cfg.stock_max if stock is None else int(stock)
        self.parche_pos = np.vstack([self.parche_pos, p[None]])
        self.parche_stock = np.append(self.parche_stock, st)
        self.parche_sabor = np.append(self.parche_sabor, sabor)
        self.entrada += st * self.energia_bocado(sabor)
        return len(self.parche_stock) - 1

    def quitar_parches(self):
        self.entrada -= self.energia_parches()
        self.parche_pos = np.zeros((0, 2), dtype=int)
        self.parche_stock = np.zeros(0, dtype=int)
        self.parche_sabor = np.zeros(0, dtype=int)

    def agregar_agente(self, mente, pos=None, E0=None, genoma=None, madre=-1) -> int:
        E0 = self.cfg.E0 if E0 is None else E0
        i = self._sig_id
        self._sig_id += 1
        c = Cuerpo(self._llave, E0, self.cfg.E_max, self.cfg.T_letal)
        self.entrada += E0
        p = np.asarray(pos if pos is not None else self._celda_libre(), dtype=int)
        self.agentes[i] = _Agente(c, mente, p.copy(), genoma=genoma, madre=madre, nacimiento=self.t)
        return i

    def semilla_hija(self) -> int:
        return int(self.rng.integers(0, 2 ** 31 - 1))

    # ------------------------------------------------------------------ intervenciones del experimento
    def choque(self, i: int, dano: float):
        self.choques_pendientes[i] = self.choques_pendientes.get(i, 0.0) + dano

    def envenenar(self, i: int, toxina: float):
        """Toxina directo al estómago (inyección i.p. en Garcia y Koelling): malestar tardío."""
        self.toxina_pendiente[i] = self.toxina_pendiente.get(i, 0.0) + toxina

    def mover_agente(self, i: int, pos):
        self.agentes[i].pos = np.asarray(pos, dtype=int).copy()

    def cambiar_regla(self):
        """El mundo cambia: roles de los sabores, qué señal anuncia peligro, dónde está la comida."""
        antes = self.energia_parches()
        perm = self.rng.permutation(N_SABORES)
        self.roles = [self.roles[k] for k in perm]
        self.senal_peligro = 1 - self.senal_peligro
        for k in range(len(self.parche_pos)):
            self.parche_pos[k] = self._celda_libre()
        self.entrada += self.energia_parches() - antes
        self.cambios += 1

    # ------------------------------------------------------------------ observación
    def observar(self, i: int, refrescar: bool = True) -> Observacion:
        """refrescar=False sólo dentro de paso(), donde el cache ya está al día."""
        if refrescar:
            self._actualizar_cache()
        cfg = self.cfg
        a = self.agentes[i]
        r = cfg.radio
        w = 2 * r + 1
        vis = np.zeros((len(CANALES), w, w))
        p = a.pos
        est = self._estatico[:, p[0]:p[0] + w, p[1]:p[1] + w]
        vis[2] = est[0]
        vis[4] = est[1]
        vis[5] = est[2]
        if len(self.parche_pos):
            d = self.parche_pos - p
            hay = (self.parche_stock > 0)
            cerca = hay & (np.abs(d).max(1) <= r)
            dc = d[cerca]
            vis[0, dc[:, 0] + r, dc[:, 1] + r] = 1.0
            dist = np.abs(d).sum(1)
            pes = hay * np.exp(-dist / 3.0)
            olf = np.array([(pes * (d[:, 0] < 0)).sum(), (pes * (d[:, 0] > 0)).sum(),
                            (pes * (d[:, 1] > 0)).sum(), (pes * (d[:, 1] < 0)).sum()])
            olf = np.tanh(olf)
        else:
            olf = np.zeros(4)
        ids, P, al = self._cache
        if len(ids) > 1:
            d = P - p
            cheb = np.abs(d).max(1)
            otro = ids != i
            m = otro & (cheb <= r)
            vis[3, d[m, 0] + r, d[m, 1] + r] = 1.0
            ady = otro & (cheb <= 1) & (al >= 0)
        expansion = 0.0
        dir_am = np.zeros(4)
        senal = self.senal_global.copy()
        for dp in self.depredadores:
            dd = dp.pos - p
            dist = float(np.sqrt((dd ** 2).sum()))
            tam = dp.sigilo / (1.0 + dist)
            if np.abs(dd).max() <= r:
                vis[1, dd[0] + r, dd[1] + r] = 1.0
            if tam > expansion:
                expansion = tam
                n = max(dist, 1e-9)
                dir_am = np.array([max(-dd[0], 0), max(dd[0], 0), max(dd[1], 0), max(-dd[1], 0)]) / n
            if cfg.depredadores and dp.objetivo >= 0 and dist <= cfg.radio_senal:
                senal[self.senal_peligro] = 1.0
        if cfg.depredadores and self.rng.random() < cfg.p_ruido_senal:
            senal[1 - self.senal_peligro] = 1.0
        gusto = np.zeros(N_SABORES)
        if a.gusto >= 0:
            gusto[a.gusto] = 1.0
        ctx = np.zeros(2)
        ctx[self.contexto] = 1.0
        pant = np.zeros(4)
        tinte = np.zeros(3)
        z = self.zona_de(p)
        if z >= 0:
            pant[self.simbolo[z]] = 1.0
            tinte[z] = 1.0
        aliento = np.zeros(N_SABORES)
        if len(ids) > 1 and ady.any():
            aliento[al[ady]] = 1.0
        c4 = (np.arange(4) + 0.5) * cfg.lado / 4.0
        sig = cfg.lado / 4.0
        lugar = np.outer(np.exp(-((p[0] - c4) / sig) ** 2), np.exp(-((p[1] - c4) / sig) ** 2)).ravel()
        arrs = [vis, olf, dir_am, senal, gusto, ctx, pant, tinte, aliento, lugar]
        for x in arrs:
            x.setflags(write=False)
        return Observacion(vis, olf, float(expansion), dir_am, senal, gusto, ctx, pant, tinte, aliento,
                           lugar, a.cuerpo.interocepcion())

    # ------------------------------------------------------------------ dinámica
    def paso(self) -> None:
        cfg = self.cfg
        L = cfg.lado
        ids = sorted(i for i, a in self.agentes.items() if a.cuerpo.vivo)
        self._actualizar_cache(ids)
        # 1. cada mente actúa sobre su observación
        salidas = {}
        for i in ids:
            a = self.agentes[i]
            s = a.mente.paso(self.observar(i, refrescar=False))
            if not isinstance(s, Salida) or not isinstance(s.accion, (int, np.integer)) or \
                    not (0 <= int(s.accion) < N_ACCIONES) or s.spikes < 0 or s.sinapsis < 0:
                raise ConductaInvalida(f"agente {i}: {s!r}")
            salidas[i] = s
        # 2. acciones
        for i in ids:
            a = self.agentes[i]
            s = salidas[i]
            act = int(s.accion)
            a.accion = act
            a.gusto = -1
            movio = False
            if 1 <= act <= 4:
                q = a.pos + _MOV[act]
                if self._ocupable(q) and (a.confin is None or self._en(a.confin, q)):
                    a.pos = q
                    movio = True
            elif act == 5:
                k = self._parche_en(a.pos)
                if k >= 0 and self.parche_stock[k] > 0:
                    sab = int(self.parche_sabor[k])
                    e = self.energia_bocado(sab)
                    tox = cfg.toxina_bocado if self.roles[sab] == "toxica" else 0.0
                    self.parche_stock[k] -= 1
                    with a.cuerpo.escritura(self._llave) as c:
                        c.est_E += e
                        c.est_T += tox
                        c.aliento = sab
                        c.aliento_edad = 0
                    a.gusto = sab
                    self.eventos.append((self.t, "bocado", i, sab))
            gasto = cfg.basal + (cfg.mover if (movio or act == 5) else 0.0) + cfg.por_spike * s.spikes + \
                cfg.por_sinapsis * s.sinapsis
            a.registro["gasto"] = gasto
            a.registro["spikes"] = s.spikes
            a.registro["sinapsis"] = s.sinapsis
            a.registro["movio"] = movio
        # 3. amenaza / depredadores
        self._amenazas(ids)
        # 4. fisiología
        for i in ids:
            self._fisiologia(i)
        # 5. pantallas, comida, cambios del mundo, contexto
        self._pantallas()
        self._regenerar()
        if cfg.tasa_cambio > 0 and self.rng.random() < cfg.tasa_cambio:
            self.cambiar_regla()
        if cfg.periodo_contexto > 0 and self.t % cfg.periodo_contexto == cfg.periodo_contexto - 1:
            self.contexto = 1 - self.contexto
        # 6. reproducción
        if cfg.reproduccion:
            self._reproducir()
        self.t += 1

    def _actualizar_cache(self, ids=None):
        if ids is None:
            ids = sorted(i for i, a in self.agentes.items() if a.cuerpo.vivo)
        P = np.array([self.agentes[i].pos for i in ids]).reshape(-1, 2)
        al = np.array([self.agentes[i].cuerpo.aliento if self.agentes[i].cuerpo.aliento_edad < 30 else -1
                       for i in ids], dtype=int)
        self._cache = (np.array(ids, dtype=int), P, al)

    def _parche_en(self, p) -> int:
        if not len(self.parche_pos):
            return -1
        m = np.nonzero((self.parche_pos == p).all(1))[0]
        return int(m[0]) if len(m) else -1

    def _fisiologia(self, i: int):
        cfg = self.cfg
        a = self.agentes[i]
        c = a.cuerpo
        with c.escritura(self._llave):
            dano = self.choques_pendientes.pop(i, 0.0) + a.registro.pop("dano", 0.0)
            c.est_T += self.toxina_pendiente.pop(i, 0.0)
            # intestino: dos compartimentos (absorción con demora y forma de campana)
            fE = c.est_E / cfg.tau_est_E
            gE = c.int_E / cfg.tau_int_E
            fT = c.est_T / cfg.tau_est_T
            gT = c.int_T / cfg.tau_int_T
            c.est_E -= fE
            c.int_E += fE - gE
            c.est_T -= fT
            c.int_T += fT - gT
            c.absorbido = gE
            c.malestar = gT
            c.E += gE
            c.T += gT
            # daño (dolor inmediato)
            c.dolor = float(dano)
            c.H = max(0.0, c.H - dano)
            # gasto: actividad + movimiento + reparación + desintoxicación
            rep = min(cfg.tasa_reparacion, 1.0 - c.H)
            dtx = min(cfg.tasa_desintox * c.T, c.T)
            costo = a.registro.get("gasto", cfg.basal) + rep * cfg.reparar + dtx * cfg.desintox
            pagado = min(costo, c.E)
            c.E -= pagado
            self.disipada += pagado
            if pagado >= costo - 1e-15:
                c.H += rep
                c.T -= dtx
            # exceso por encima de la capacidad: se pierde
            if c.E > c.E_max:
                self.disipada += c.E - c.E_max
                c.E = c.E_max
            c.edad += 1
            c.aliento_edad += 1
            causa = ""
            if c.E <= 0.0:
                causa = "inanicion"
            elif c.H <= 0.0:
                causa = "heridas"
            elif c.T >= c.T_letal:
                causa = "toxina"
            elif c.edad >= cfg.edad_max:
                causa = "edad"
            if causa:
                c.vivo = False
                c.causa = causa
        if causa:
            self._morir(i)

    def _morir(self, i: int):
        a = self.agentes.pop(i)
        c = a.cuerpo
        self.disipada += c.contenido_energia()
        with c.escritura(self._llave):
            c.E = 0.0
            c.est_E = 0.0
            c.int_E = 0.0
        reg = {"id": i, "t": self.t, "causa": c.causa, "edad": c.edad, "hijos": c.reproducciones,
               "madre": a.madre, "genoma": a.genoma}
        if hasattr(a.mente, "descriptor"):
            reg["conducta"] = a.mente.descriptor()
        self.muertos.append(reg)
        self.eventos.append((self.t, "muerte", i, c.causa))

    def _pantallas(self):
        if not self.zonas:
            return
        for z in range(3):
            rol = self.rol_zona[z]
            if rol == 2:
                self.simbolo_prev[z] = self.simbolo[z]
                self.simbolo[z] = int(self.rng.integers(0, 4))
                continue
            act = 0
            for i in sorted(self.agentes):
                if self.zona_de(self.agentes[i].pos) == z:
                    act = self.agentes[i].accion
                    break
            nuevo = int(self.tablas[rol][self.simbolo_prev[z], self.simbolo[z], act])
            self.simbolo_prev[z] = self.simbolo[z]
            self.simbolo[z] = nuevo

    def _regenerar(self):
        cfg = self.cfg
        if not len(self.parche_stock):
            return
        nuevos = (self.rng.random(len(self.parche_stock)) < cfg.p_regen) & (self.parche_stock < cfg.stock_max)
        for k in np.nonzero(nuevos)[0]:
            self.parche_stock[k] += 1
            self.entrada += self.energia_bocado(int(self.parche_sabor[k]))

    # ------------------------------------------------------------------ amenaza
    def _amenazas(self, ids):
        cfg = self.cfg
        if not ids:
            return
        if not cfg.depredadores:
            if cfg.amenaza and not self.depredadores and self.rng.random() < cfg.p_amenaza:
                self.lanzar_amenaza(int(ids[self.rng.integers(len(ids))]))
        elif cfg.pred_inmigracion and not self.depredadores:
            self.depredadores.append(self._nuevo_depredador(guionado=False))
            self.entrada += self.depredadores[-1].E
        nuevos = []
        for dp in list(self.depredadores):
            dp.edad += 1
            vivos = [i for i in ids if i in self.agentes]
            if dp.guionado:
                if dp.objetivo not in self.agentes or dp.edad > dp.persistencia:
                    self.depredadores.remove(dp)
                    continue
            else:
                pago = min(cfg.pred_gasto, dp.E)
                dp.E -= pago
                self.disipada += pago
                if dp.E <= 0:
                    self.depredadores.remove(dp)
                    continue
                if dp.objetivo not in self.agentes or dp.caza > dp.persistencia:
                    dp.objetivo = -1
                    dp.caza = 0
                    cand = [i for i in vivos if not self.en_refugio(self.agentes[i].pos)
                            and np.abs(self.agentes[i].pos - dp.pos).max() <= 6]
                    if cand:
                        dp.objetivo = int(cand[self.rng.integers(len(cand))])
            if dp.objetivo < 0:
                q = dp.pos + _MOV[1 + int(self.rng.integers(4))]
                if self._ocupable(q):
                    dp.pos = q
                continue
            dp.caza += 1
            obj = self.agentes[dp.objetivo]
            if self.rng.random() < dp.vel:
                d = obj.pos - dp.pos
                ax = 0 if abs(d[0]) >= abs(d[1]) else 1
                step = np.zeros(2, dtype=int)
                step[ax] = np.sign(d[ax])
                q = dp.pos + step
                if not self.en_refugio(q):
                    dp.pos = q
            if (dp.pos == obj.pos).all() and not self.en_refugio(obj.pos):
                obj.registro["dano"] = obj.registro.get("dano", 0.0) + cfg.dano_amenaza
                self.eventos.append((self.t, "ataque", dp.objetivo, 0))
                if dp.guionado:
                    self.depredadores.remove(dp)
                else:
                    with obj.cuerpo.escritura(self._llave) as c:
                        robo = min(cfg.pred_robo, c.E)
                        c.E -= robo
                    dp.E += robo
                    dp.objetivo = -1
                    dp.caza = 0
                    dp.pos = self._borde()
                    if dp.E > cfg.pred_umbral_repro and len(self.depredadores) + len(nuevos) < cfg.n_depredadores_max:
                        hijo = self._nuevo_depredador(guionado=False, madre=dp)
                        hijo.E = dp.E / 2
                        dp.E -= hijo.E
                        nuevos.append(hijo)
        self.depredadores.extend(nuevos)

    def _borde(self) -> np.ndarray:
        L = self.cfg.lado
        lado = int(self.rng.integers(4))
        k = int(self.rng.integers(L))
        return np.array([[0, k], [L - 1, k], [k, 0], [k, L - 1]][lado])

    def _nuevo_depredador(self, guionado=True, madre: _Depredador | None = None) -> _Depredador:
        cfg = self.cfg
        if madre is None:
            return _Depredador(self._borde(), cfg.vel_amenaza, 1.0, cfg.persistencia_amenaza,
                               E=0.0 if guionado else 1.0, guionado=guionado)
        r = self.rng.normal(0, 1, 3)
        return _Depredador(self._borde(), float(np.clip(madre.vel + 0.05 * r[0], 0.2, 1.0)),
                           float(np.clip(madre.sigilo + 0.05 * r[1], 0.2, 1.0)),
                           int(np.clip(madre.persistencia + 4 * r[2], 5, 200)), guionado=False)

    def lanzar_amenaza(self, objetivo: int, dist_min: int = 6):
        for _ in range(100):
            p = self._borde()
            if np.abs(p - self.agentes[objetivo].pos).max() >= dist_min:
                break
        dp = self._nuevo_depredador(guionado=True)
        dp.pos = p
        dp.objetivo = objetivo
        self.depredadores.append(dp)

    # ------------------------------------------------------------------ reproducción
    def _reproducir(self):
        cfg = self.cfg
        if self.fabrica is None:
            return
        for i in sorted(self.agentes):
            if len(self.agentes) >= cfg.n_max_agentes:
                break
            a = self.agentes[i]
            g = a.genoma
            umbral = g.umbral_repro if g is not None else 0.9
            c = a.cuerpo
            if c.E > max(umbral, cfg.E_hijo + cfg.costo_repro + 0.05):
                with c.escritura(self._llave):
                    c.E -= cfg.E_hijo + cfg.costo_repro
                    c.reproducciones += 1
                self.disipada += cfg.costo_repro
                hg = g.mutar(self.rng, cfg.tasa_mutacion) if g is not None else None
                mente = self.fabrica(hg, self.semilla_hija())
                pos = np.clip(a.pos + self.rng.integers(-1, 2, 2), 0, cfg.lado - 1)
                self.entrada -= cfg.E_hijo     # agregar_agente la suma: es transferencia, no entrada
                self.agregar_agente(mente, pos=pos, E0=cfg.E_hijo, genoma=hg, madre=i)
                self.eventos.append((self.t, "nacimiento", i, self._sig_id - 1))


def config(**kw) -> ConfigMundo:
    return replace(ConfigMundo(), **kw)
