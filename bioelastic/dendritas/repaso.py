"""Sueño con repaso generativo, gobernado por la presión de sueño (etapa 5, sexta prueba, registrada en
sus criterios como cuarta; README 3.7 y 6.13).

Hipocampo generativo. Una asamblea por clase enseñada y por contexto: la clase es la del apical de
salida que recibe la enseñanza, y el contexto lo abre la novedad. Cada asamblea aprende en vigilia,
con plasticidad local y sin guardar ninguna entrada, un modelo generativo de la entrada de su clase:

  mu   la media de la entrada, por promedio móvil con tasa 1 / min(n, n_max);
  V    k neuronas de factores que aprenden con la regla hebbiana de CCIPCA (Weng, Zhang y Hwang 2003):
       con el residuo u = x - mu, cada neurona i responde y_i = u . v_i / |v_i| y cambia
       v_i <- (1 - b) v_i + b y_i u, una regla de Hebb con olvido; la inhibición lateral le resta a u
       lo que la neurona ya explica, u <- u - y_i v_i / |v_i|, antes de pasar a la siguiente. v_i
       tiende a lambda_i e_i: la dirección es la componente principal i del residuo y el tamaño de la
       sinapsis, su varianza.

Generar es reinstalar un patrón en la capa sensorial, sin estímulo: x = clip(mu + sum_i z_i
sqrt(|v_i|) v_i / |v_i|, 0, 1), con z ~ N(0, 1). Es un modelo de factores (PPCA sin ruido isótropo).

Contexto. Cada muestra de una clase con asamblea madura en el contexto actual da su distancia
normalizada d = |x - mu|^2 / D, con D la media móvil de esa distancia en la asamblea (d vale 1 en
promedio si el mundo no cambió). Si la media rápida de d (100 muestras) supera el umbral theta_ctx,
el hipocampo abre un contexto nuevo: las muestras siguientes forman asambleas nuevas y las viejas
quedan fijas, como el remapeo global ante un ambiente nuevo.

Presión de sueño (Borbély). Crece con el error de anticipación de cada muestra aprendida en vigilia,
1 - p(clase enseñada) con la normalización de cerebro.py, el mismo error del detector de g3. Cuando
supera el umbral Theta, la red duerme: repasa r P muestras generadas, por lotes, y aplica la misma
plasticidad por ráfagas con la clase de la asamblea como enseñanza del apical de salida. Cada muestra
repasada disipa 1 / r de presión: la presión se disipa con el trabajo hecho, no con el tiempo. Durante
el sueño no hay entrada sensorial, ni detector de sorpresa, ni aprendizaje del hipocampo.

Prioridad por debilidad (Schapiro et al. 2018). Cada asamblea lleva su debilidad, la media móvil (0.1)
del error de anticipación de la corteza sobre sus propios repasos; nace en 1. La asamblea que se repasa
se elige con probabilidad proporcional a debilidad + 0.05: lo que la corteza completa peor se repasa
más.

MemoriaEjemplos es el control con ejemplos crudos: guarda hasta m entradas por clase por muestreo de
reservorio (ER) y las devuelve tal cual. No es parte de la red; sirve para medir cuánto cuesta no
guardar ejemplos.

Sueño por necesidad (etapa 5, novena prueba; README 3.7 y 6.23). Nadie duerme porque sí: el sueño lo
dispara el olvido que el propio cerebro detecta, no el tiempo despierto ni el error acumulado.

  reloj      cada n_sonda muestras aprendidas en vigilia (eventos de plasticidad), el cerebro se sondea
             a sí mismo: sin aprendizaje no puede haber interferencia y no hace falta mirar. La integral
             del cambio sináptico relativo, sum_l |dW_l| / |W_l| (la presión de la hipótesis de
             homeostasis sináptica, Tononi y Cirelli 2014), se lleva como medida descriptiva: no
             dispara nada (README 6.23: en W4 crece 23 veces más por muestra que en el MNIST dividido,
             donde sí hay olvido).
  sonda      el hipocampo genera m muestras de una asamblea y la corteza, sin plasticidad, dice qué
             clase anticipa; el error 1 - p(clase) es el reconocimiento de esa memoria. Cada asamblea
             presente (observada en las últimas n_ausente muestras de vigilia) da su referencia: en
             cada sonda se refresca la de una presente al azar. Las ausentes (sin observar desde
             n_ausente muestras), hasta max_ausentes al azar, dan su error actual (media móvil, alfa
             0.5).
  necesidad  N = media, sobre las ausentes sondeadas, de max(0, error - referencia): cuánto se olvidó
             lo que no se está viendo. Lo presente no se olvida: lo reaprende la vigilia.
  disparo    histéresis de Schmitt, como los umbrales alto y bajo del proceso S de Borbély: duerme si
             N >= theta_on y despierta cuando N <= theta_off (theta_on / 2), rechequeando cada
             `chequeo` repasos, o al llegar a max_repasos. Si llega al tope con N todavía >= theta_on,
             la referencia de lo no reparado pasa a su error actual: lo que el sueño no repara se acepta
             como cambiado y no vuelve a pedir sueño (habituación).
  fidelidad  control de realidad: la memoria es fiel si la corteza reconoce lo que el hipocampo genera
             de las asambleas presentes casi como las muestras reales de su clase (brecha, media móvil
             del error en lo generado menos el error real de vigilia, <= margen_fiel). Si no es fiel,
             no se sondean las ausentes ni se repasa: el sueño queda sin disparo. En W4, cuyas
             entradas son conjunciones de orden 2, el modelo de factores genera conjunciones falsas y
             la brecha es de 0.26 a 0.30, contra 0.05 en el MNIST dividido (pilotos, README 6.23).
El repaso es el de la sexta prueba: muestras generadas con prioridad por debilidad; la debilidad
también se actualiza con las sondas.
"""
from __future__ import annotations

import copy

import numpy as np


class Asamblea:
    """Modelo generativo de la entrada de una clase en un contexto."""

    __slots__ = ("clase", "contexto", "n", "mu", "V", "D", "debil", "ultima", "ref", "e_sonda", "e_real")

    def __init__(self, clase: int, contexto: int, n_entrada: int, k: int):
        self.clase, self.contexto = int(clase), int(contexto)
        self.n = 0
        self.mu = np.zeros(n_entrada)
        self.V = np.zeros((k, n_entrada))
        self.D = 0.0
        self.debil = 1.0
        self.ultima = 0          # muestras de vigilia del hipocampo en su última observación
        self.ref = None          # sueño por necesidad: error de la corteza cuando estaba presente
        self.e_sonda = None      # y su error en las sondas (media móvil)
        self.e_real = None       # error de la corteza en las muestras reales de vigilia (media móvil)

    def observar(self, X: np.ndarray, n_max: int, l: float) -> None:
        """Aprende con las muestras X (m x n) de su clase: media, distancia típica y factores."""
        m = len(X)
        n0 = self.n
        self.n += m
        ne = min(self.n, n_max)
        b_mu = min(1.0, m / ne)
        d2 = ((X - self.mu) ** 2).sum(1).mean() if n0 else 0.0
        self.mu += b_mu * (X.mean(0) - self.mu)
        U = X - self.mu
        if n0:
            self.D += b_mu * (d2 - self.D)
        else:
            self.D = float((U ** 2).sum(1).mean())
        if not len(self.V):
            return
        b = min(1.0, m * (1.0 + l) / max(ne, 1.0))
        for i in range(len(self.V)):
            v = self.V[i]
            nv = np.sqrt(v @ v)
            if nv < 1e-12:
                j = int(np.argmax((U ** 2).sum(1)))
                if (U[j] @ U[j]) < 1e-12:
                    return
                v[:] = U[j]
                nv = np.sqrt(v @ v)
            vh = v / nv
            y = U @ vh
            v *= 1.0 - b
            v += (b / m) * (y @ U)
            U = U - np.outer(y, vh)

    def generar(self, z: np.ndarray) -> np.ndarray:
        """Muestras mu + sum_i z_i sqrt(lambda_i) e_i (z: m x k)."""
        nv = np.sqrt((self.V ** 2).sum(1)) + 1e-12
        E = self.V / nv[:, None]
        return self.mu + (z * np.sqrt(nv)) @ E

    def floats(self) -> int:
        return int(self.mu.size + self.V.size + 1)


class Hipocampo:
    """Asambleas generativas por clase y contexto; abre contextos por novedad."""

    def __init__(self, n_entrada: int, k: int, semilla: int, n_max: int = 1000, n_min: int = 20,
                 theta_ctx: float = 1.5, tau_novedad: float = 100.0, l: float = 2.0, prioridad: bool = True):
        self.n_entrada, self.k = int(n_entrada), int(k)
        self.n_max, self.n_min = int(n_max), int(n_min)
        self.theta_ctx, self.a_nov, self.l = float(theta_ctx), 1.0 / float(tau_novedad), float(l)
        self.rng = np.random.default_rng(semilla + 4049)
        self.asambleas: list[Asamblea] = []
        self.actual: dict[int, Asamblea] = {}
        self.contexto = 0
        self.nov = 1.0
        self.contextos_abiertos = 0
        self.prioridad = bool(prioridad)
        self._ultimo = None
        self.n_vigilia = 0

    def observar(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, np.float64)
        y = np.asarray(y)
        self.n_vigilia += len(y)
        dist = []
        for c in np.unique(y):
            a = self.actual.get(int(c))
            if a is not None and a.n >= self.n_min and a.D > 0:
                Xc = X[y == c]
                dist.extend((((Xc - a.mu) ** 2).sum(1) / a.D).tolist())
        for d in dist:
            self.nov += self.a_nov * (d - self.nov)
        if dist and self.nov > self.theta_ctx:
            self.contexto += 1
            self.contextos_abiertos += 1
            self.actual = {}
            self.nov = 1.0
        for c in np.unique(y):
            a = self.actual.get(int(c))
            if a is None:
                a = Asamblea(int(c), self.contexto, self.n_entrada, self.k)
                self.asambleas.append(a)
                self.actual[int(c)] = a
            a.observar(X[y == c], self.n_max, self.l)
            a.ultima = self.n_vigilia

    def maduras(self) -> list[Asamblea]:
        return [a for a in self.asambleas if a.n >= self.n_min]

    def muestras_de(self, a: Asamblea, m: int, rng: np.random.Generator) -> np.ndarray:
        """m muestras generadas de la asamblea a (las sondas del sueño por necesidad)."""
        return np.clip(a.generar(rng.standard_normal((m, len(a.V)))), 0.0, 1.0)

    def bytes_memoria(self) -> int:
        """Bytes reales guardados, con el tipo de la implementación (float64)."""
        return int(8 * self.floats())

    def error_real(self, y, errores, alfa: float = 0.1) -> None:
        """Error de anticipación de la corteza en las muestras reales de vigilia de cada clase, en la
        asamblea vigente de esa clase (media móvil)."""
        for c, e in zip(np.atleast_1d(y), np.atleast_1d(errores)):
            a = self.actual.get(int(c))
            if a is not None:
                a.e_real = float(e) if a.e_real is None else a.e_real + alfa * (float(e) - a.e_real)

    def generar(self, m: int, A: list[Asamblea] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """m muestras: asambleas al azar entre las maduras (o entre las de A), z ~ N(0, 1); recortadas
        a [0, 1]."""
        A = self.maduras() if A is None else A
        if not A:
            return None
        if self.prioridad:
            w = np.array([a.debil for a in A]) + 0.05
            idx = self.rng.choice(len(A), size=m, p=w / w.sum())
        else:
            idx = self.rng.integers(len(A), size=m)
        self._ultimo = (A, idx)
        X = np.empty((m, self.n_entrada))
        y = np.empty(m, np.int64)
        for j in np.unique(idx):
            sel = np.flatnonzero(idx == j)
            z = self.rng.standard_normal((len(sel), self.k))
            X[sel] = A[j].generar(z)
            y[sel] = A[j].clase
        return np.clip(X, 0.0, 1.0), y

    def repaso_error(self, errores) -> None:
        """Debilidad de cada asamblea repasada: media móvil (0.1) del error de anticipación."""
        if self._ultimo is None:
            return
        A, idx = self._ultimo
        for j, e in zip(idx, errores):
            A[j].debil += 0.1 * (float(e) - A[j].debil)

    def floats(self) -> int:
        """Números guardados: medias, factores y distancia típica de todas las asambleas."""
        return int(sum(a.floats() for a in self.asambleas))


class MemoriaEjemplos:
    """Control con ejemplos crudos (ER): hasta m entradas por clase, por muestreo de reservorio."""

    def __init__(self, n_entrada: int, por_clase: int, semilla: int):
        self.n_entrada, self.m = int(n_entrada), int(por_clase)
        self.rng = np.random.default_rng(semilla + 4051)
        self.mem: dict[int, list[np.ndarray]] = {}
        self.vistos: dict[int, int] = {}
        self.contextos_abiertos = 0

    def observar(self, X: np.ndarray, y: np.ndarray) -> None:
        for x, c in zip(np.asarray(X), np.asarray(y)):
            c = int(c)
            L = self.mem.setdefault(c, [])
            n = self.vistos.get(c, 0) + 1
            self.vistos[c] = n
            if len(L) < self.m:
                L.append(np.array(x, np.float32))
            else:
                j = int(self.rng.integers(n))
                if j < self.m:
                    L[j] = np.array(x, np.float32)

    def generar(self, m: int) -> tuple[np.ndarray, np.ndarray] | None:
        pares = [(c, x) for c, L in self.mem.items() for x in L]
        if not pares:
            return None
        idx = self.rng.integers(len(pares), size=m)
        return (np.stack([pares[i][1] for i in idx]).astype(np.float64),
                np.array([pares[i][0] for i in idx], np.int64))

    def floats(self) -> int:
        return int(sum(len(L) for L in self.mem.values()) * self.n_entrada)


class PresionSueno:
    """Presión de sueño: crece con el error de anticipación de cada muestra aprendida en vigilia y se
    disipa con el repaso hecho. El error de una muestra bien anticipada no es cero (con la
    normalización de cerebro.py, 0.3 con 10 clases): la presión crece con el tiempo despierto y más
    con la sorpresa, como el proceso S de Borbély y el sueño local que sube con el aprendizaje."""

    def __init__(self, umbral: float, repasos_por_unidad: float):
        self.umbral, self.r = float(umbral), float(repasos_por_unidad)
        self.P = 0.0
        self.suenos = 0
        self.repasos = 0

    def vigilia(self, errores) -> bool:
        """Suma los errores de anticipación de las muestras aprendidas; True si hay que dormir."""
        self.P += float(np.sum(errores))
        return self.P >= self.umbral

    def dormir(self) -> int:
        """Repasos de este sueño (r P); la presión queda en cero."""
        n = int(round(self.r * self.P))
        self.P = 0.0
        self.suenos += 1
        self.repasos += n
        return n


class Sueno:
    """El hipocampo y la presión de sueño de una red."""

    def __init__(self, n_entrada: int, semilla: int, k: int = 12, umbral: float = 10.0,
                 repasos_por_unidad: float = 4.0, memoria: str = "generativa", por_clase: int = 50,
                 **kw):
        if memoria == "generativa":
            self.hip = Hipocampo(n_entrada, k, semilla, **kw)
        elif memoria == "ejemplos":
            self.hip = MemoriaEjemplos(n_entrada, por_clase, semilla)
        else:
            raise ValueError(memoria)
        self.presion = PresionSueno(umbral, repasos_por_unidad)
        self.vigilia_muestras = 0

    def vigilia(self, X, y, errores) -> bool:
        self.hip.observar(X, y)
        self.vigilia_muestras += len(y)
        return self.presion.vigilia(errores)

    def resumen(self) -> dict:
        return {"suenos": self.presion.suenos, "repasos": self.presion.repasos,
                "repasos_por_muestra": self.presion.repasos / max(1, self.vigilia_muestras),
                "asambleas": len(getattr(self.hip, "asambleas", [])),
                "contextos_abiertos": self.hip.contextos_abiertos,
                "floats_memoria": self.hip.floats()}


class VigilanciaOlvido:
    """Necesidad de dormir: el olvido que el cerebro detecta en sí mismo (docstring del módulo).

    error_fn(X, y) -> errores 1 - p(y) de la corteza, sin plasticidad (lo da la red, que cobra sus
    spikes)."""

    def __init__(self, theta_on: float, theta_off: float | None = None, n_sonda: int = 100,
                 muestras: int = 8, max_ausentes: int = 16, n_ausente: int = 100, max_repasos: int = 2000,
                 chequeo: int = 50, alfa: float = 0.5, margen_fiel: float = 0.15, semilla: int = 0):
        self.n_sonda = int(n_sonda)
        self.margen_fiel = float(margen_fiel)
        self.brecha = None
        self._hip = None
        self.theta_on = float(theta_on)
        self.theta_off = float(theta_on) / 2.0 if theta_off is None else float(theta_off)
        self.m, self.max_aus, self.n_ausente = int(muestras), int(max_ausentes), int(n_ausente)
        self.max_repasos, self.chequeo, self.alfa = int(max_repasos), int(chequeo), float(alfa)
        self.rng = np.random.default_rng(semilla + 4057)
        self._desde = 0
        self.S = 0.0               # integral del cambio sináptico relativo desde el último sueño
        self.S_total = 0.0
        self.S_al_dormir: list[float] = []
        self.N = 0.0
        self.alarma: list[Asamblea] = []
        self.sondas = 0
        self.muestras_sonda = 0
        self.alarmas = 0
        self.habituaciones = 0
        self.ausentes_sondeadas = 0

    def vigilia(self, n: int, cambio: float = 0.0) -> bool:
        """Un paso de vigilia con n muestras aprendidas y su cambio sináptico relativo (descriptivo);
        True si toca sondear."""
        self.S += float(cambio)
        self.S_total += float(cambio)
        self._desde += int(n)
        if self._desde >= self.n_sonda:
            self._desde = 0
            return True
        return False

    def _sonda(self, a: Asamblea, error_fn) -> float | None:
        """Error de la corteza en m muestras de la memoria a: generadas (Hipocampo) o episodios reales
        (HipocampoEpisodico). None si la memoria no tiene muestras."""
        X = self._hip.muestras_de(a, self.m, self.rng)
        if X is None:
            return None
        e = float(np.mean(error_fn(X, np.full(len(X), a.clase))))
        self.muestras_sonda += self.m
        a.debil += 0.1 * (e - a.debil)
        return e

    def fiel(self) -> bool:
        """Fidelidad de la memoria (control de realidad): la corteza reconoce lo que el hipocampo
        genera de las asambleas presentes casi como las muestras reales de su clase. brecha es la
        media móvil (0.1), sobre las sondas de presentes, de su error en lo generado menos su error
        real de vigilia; fiel si brecha <= margen_fiel o si todavía no hay medida."""
        return self.brecha is None or self.brecha <= self.margen_fiel

    def candidatas(self, hip: Hipocampo):
        """(presentes, ausentes con referencia); sin ausentes si la memoria no es fiel."""
        A = hip.maduras()
        pres = [a for a in A if hip.n_vigilia - a.ultima < self.n_ausente]
        aus = [a for a in A if hip.n_vigilia - a.ultima >= self.n_ausente and a.ref is not None] \
            if self.fiel() else []
        return pres, aus

    def repasables(self, hip: Hipocampo) -> list[Asamblea]:
        """Lo que el sueño repasa: las maduras; nada si la memoria no es fiel."""
        return hip.maduras() if self.fiel() else []

    @staticmethod
    def necesidad(Q) -> float:
        return float(np.mean([max(0.0, a.e_sonda - a.ref) for a in Q])) if Q else 0.0

    def sondear(self, hip: Hipocampo, error_fn) -> bool:
        """Sonda de vigilia: refresca la referencia de una asamblea presente al azar y mide el olvido
        de las ausentes. True si hay que dormir (N >= theta_on); la alarma guarda las sondeadas."""
        self.sondas += 1
        self._hip = hip
        pres = [a for a in hip.maduras() if hip.n_vigilia - a.ultima < self.n_ausente]
        e = None
        if pres:
            p = pres[int(self.rng.integers(len(pres)))]
            e = self._sonda(p, error_fn)
        if e is not None:
            p.ref = e if p.ref is None else p.ref + self.alfa * (e - p.ref)
            p.e_sonda = p.ref
            if p.e_real is not None:
                g = e - p.e_real
                self.brecha = g if self.brecha is None else self.brecha + 0.1 * (g - self.brecha)
        pres, aus = self.candidatas(hip)
        if len(aus) > self.max_aus:
            aus = [aus[i] for i in self.rng.choice(len(aus), self.max_aus, replace=False)]
        sondeadas = []
        for a in aus:
            e = self._sonda(a, error_fn)
            if e is None:
                continue
            a.e_sonda = e if a.e_sonda is None else a.e_sonda + self.alfa * (e - a.e_sonda)
            sondeadas.append(a)
        aus = sondeadas
        self.ausentes_sondeadas += len(aus)
        self.N = self.necesidad(aus)
        if aus and self.N >= self.theta_on:
            self.alarma = aus
            self.alarmas += 1
            self.S_al_dormir.append(self.S)
            self.S = 0.0
            return True
        return False

    def rechequear(self, error_fn) -> bool:
        """Durante el sueño, sobre las asambleas de la alarma: True si hay que despertar."""
        for a in self.alarma:
            e = self._sonda(a, error_fn)
            if e is not None:
                a.e_sonda += self.alfa * (e - a.e_sonda)
        self.N = self.necesidad(self.alarma)
        return self.N <= self.theta_off

    def habituar(self) -> None:
        """El sueño llegó a su tope de repasos. Si la necesidad sigue en el nivel de disparo (N >=
        theta_on), el sueño no repara: la referencia de lo no reparado pasa a su error actual. Si bajó
        de theta_on, repara lento y no se habitúa: la próxima sonda decide."""
        if self.N < self.theta_on:
            return
        for a in self.alarma:
            a.ref = max(a.ref, a.e_sonda)
        self.habituaciones += 1


class Episodio:
    """Un episodio real: la entrada en uint8, su clase, las confirmaciones y si el mundo lo refutó."""

    __slots__ = ("x", "y", "conf", "refutado", "clave", "h")

    def __init__(self, x: np.ndarray, y: int, clave: bytes):
        self.x, self.y, self.clave = x, int(y), clave
        self.h = None               # la actividad de la corteza al vivirlo, en uint8 (candidata; restituir.py)
        self.conf = 0
        self.refutado = False


class HipocampoEpisodico(Hipocampo):
    """Hipocampo de episodios (etapa 5, décima prueba; README 6.26). Guarda episodios reales, no un
    modelo que genera.

      giro dentado  cada entrada pasa por una expansión rala fija (rala.CapaRala: n_dg unidades, k_dg
                    activas por inhibición global): separación de patrones (Marr 1971; McNaughton y
                    Morris 1987; Yassa y Stark 2011). Entradas distintas dan códigos distintos.
      CA3, índice   el código ralo es la clave de un índice (Teyler y DiScenna 1986): una entrada que
                    vuelve completa su episodio. Si vuelve con la misma clase, el episodio se confirma.
                    Si vuelve con otra, el mundo lo refutó: no se repasa más, y lo nuevo se guarda como
                    episodio propio (reconsolidación por error de predicción, Sevenster et al. 2013).
      almacén       por asamblea (clase y contexto, las de Hipocampo con k = 0, que llevan la media, la
                    distancia típica y los contextos), hasta por_asamblea episodios por muestreo de
                    reservorio; al llenarse, primero se descartan los refutados. La entrada se guarda en
                    uint8 (el tipo de ER y A-GEM en MNIST).
      repaso        episodios reales no refutados, con la prioridad por debilidad de su asamblea. Las
                    sondas del sueño por necesidad usan los mismos episodios.

    Con n_act > 0 cada episodio guarda además la actividad de n_act neuronas de la corteza (candidata; restituir.py).
    Para probar si cada parte hace falta (README 6.38): separacion=False usa como clave la entrada misma, sin giro dentado;
    indice=False no reconoce entradas que vuelven, así que no confirma ni refuta nada; prioridad=False repasa por igual.

    Memoria en bytes reales (bytes_memoria): n + 4 + n_act por episodio (entrada, clase, confirmaciones y
    marca), 2 k_dg por entrada del índice y 8 (n + 6) por asamblea (media y escalares en float64)."""

    def __init__(self, n_entrada: int, semilla: int, por_asamblea: int = 50, n_dg: int = 512, k_dg: int = 16,
                 separacion: bool = True, indice: bool = True, n_act: int = 0, **kw):
        from .rala import CapaRala
        super().__init__(n_entrada, 0, semilla, **kw)
        self.m = int(por_asamblea)
        self.separacion, self.con_indice = bool(separacion), bool(indice)
        self.dg = CapaRala(n_entrada, int(n_dg), int(k_dg), semilla + 4091)
        self.rng_ep = np.random.default_rng(semilla + 4093)
        self.indice: dict[bytes, Episodio] = {}
        self.episodios: dict[int, list[Episodio]] = {}          # por id de la asamblea: __deepcopy__ las vuelve a unir
        self.ofrecidos: dict[int, int] = {}
        self.confirmados = 0
        self.refutados = 0
        self.n_act = int(n_act)
        self.guardados = 0                              # episodios escritos en la vida: lo que cuesta guardar
        self._lote: list[tuple[bytes, int]] = []        # clave y clase de las últimas muestras observadas
        self.tocados: list = []                         # episodios de la última sonda
        self.elegidos: list = []                        # episodios del último repaso

    def actividad(self, H: np.ndarray) -> None:
        """La actividad (uint8, m x n_act) que tuvo la corteza en las muestras recién observadas: se escribe en sus episodios."""
        for (clave, c), h in zip(self._lote, H):
            ep = self.indice.get(clave)
            if ep is not None and ep.y == c and not ep.refutado:
                ep.h = h.copy()

    def renovar(self, X: np.ndarray, H: np.ndarray) -> None:
        """Sin aprender ni guardar nada nuevo: los episodios que vuelven toman la actividad de ahora."""
        for clave, h in zip(self._claves(X), H):
            ep = self.indice.get(clave)
            if ep is not None and not ep.refutado:
                ep.h = h.copy()

    POR_ID = ("episodios", "ofrecidos")

    def __deepcopy__(self, memo):
        """La copia conserva sus episodios: están guardados por el id de su asamblea, y las asambleas copiadas tienen otro."""
        q = object.__new__(type(self))
        memo[id(self)] = q
        q.__dict__.update({k: copy.deepcopy(v, memo) for k, v in self.__dict__.items() if k not in self.POR_ID})
        for k in self.POR_ID:
            d, P = getattr(self, k), [(id(a), id(b)) for a, b in zip(self.asambleas, q.asambleas)]
            setattr(q, k, {b for a, b in P if a in d} if isinstance(d, set) else {b: copy.deepcopy(d[a], memo) for a, b in P if a in d})
        return q

    def __getstate__(self) -> dict:
        """Para guardar en disco: lo que está por id de la asamblea va por su lugar en la lista, que es lo que se puede volver a unir."""
        lugar = {id(a): i for i, a in enumerate(self.asambleas)}
        q = dict(self.__dict__)
        for k in self.POR_ID:
            d = q[k]
            q[k] = {lugar[i] for i in d if i in lugar} if isinstance(d, set) else {lugar[i]: v for i, v in d.items() if i in lugar}
        return q

    def __setstate__(self, q: dict) -> None:
        self.__dict__.update(q)
        ids = [id(a) for a in self.asambleas]
        for k in self.POR_ID:
            d = q[k]
            setattr(self, k, {ids[i] for i in d} if isinstance(d, set) else {ids[i]: v for i, v in d.items()})

    def _claves(self, X: np.ndarray) -> list[bytes]:
        if not self.con_indice:
            return [None] * len(X)
        if not self.separacion:
            return [q.tobytes() for q in np.clip(np.rint(np.asarray(X) * 255.0), 0, 255).astype(np.uint8)]
        Z = self.dg(np.asarray(X, np.float32))
        return [np.flatnonzero(z).astype(np.int16).tobytes() for z in Z]

    def observar(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, np.float64)
        y = np.asarray(y)
        super().observar(X, y)
        Q = np.clip(np.rint(X * 255.0), 0, 255).astype(np.uint8)
        claves = self._claves(X)
        self._lote = [(k, int(c)) for k, c in zip(claves, y)] if self.n_act else []
        for q, c, clave in zip(Q, y, claves):
            c = int(c)
            ep = self.indice.get(clave)
            if ep is not None and not ep.refutado:
                if ep.y == c:
                    ep.conf += 1
                    self.confirmados += 1
                    continue
                ep.refutado = True          # el mundo cambió lo que este episodio decía
                self.refutados += 1
            self._guardar(Episodio(q, c, clave), self.actual[c])

    def _guardar(self, ep: Episodio, a: Asamblea) -> None:
        i = id(a)
        L = self.episodios.setdefault(i, [])
        self.ofrecidos[i] = self.ofrecidos.get(i, 0) + 1
        if len(L) < self.m:
            L.append(ep)
        else:
            j = next((j for j, e in enumerate(L) if e.refutado), None)
            if j is None:
                j = int(self.rng_ep.integers(self.ofrecidos[i]))
                if j >= self.m:
                    return
            viejo = L[j]
            if self.indice.get(viejo.clave) is viejo:
                del self.indice[viejo.clave]
            L[j] = ep
        self.guardados += 1
        if self.con_indice:
            self.indice[ep.clave] = ep

    def validos(self, a: Asamblea) -> list[Episodio]:
        return [e for e in self.episodios.get(id(a), []) if not e.refutado]

    def maduras(self) -> list[Asamblea]:
        return [a for a in self.asambleas if a.n >= self.n_min and self.validos(a)]

    def muestras_de(self, a: Asamblea, m: int, rng: np.random.Generator) -> np.ndarray | None:
        V = self.validos(a)
        if not V:
            return None
        idx = rng.integers(len(V), size=m)
        self.tocados = [V[i] for i in idx]
        return np.stack([e.x for e in self.tocados]).astype(np.float64) / 255.0

    def generar(self, m: int, A: list[Asamblea] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """m episodios reales: asamblea por prioridad de debilidad, episodio al azar entre sus válidos."""
        self.elegidos = []
        A = [a for a in (self.maduras() if A is None else A) if self.validos(a)]
        if not A:
            return None
        if self.prioridad:
            w = np.array([a.debil for a in A]) + 0.05
            idx = self.rng.choice(len(A), size=m, p=w / w.sum())
        else:
            idx = self.rng.integers(len(A), size=m)
        self._ultimo = (A, idx)
        X = np.empty((m, self.n_entrada))
        y = np.empty(m, np.int64)
        self.elegidos = [None] * m
        for j in np.unique(idx):
            sel = np.flatnonzero(idx == j)
            X[sel] = self.muestras_de(A[j], len(sel), self.rng)
            y[sel] = A[j].clase
            for s, e in zip(sel, self.tocados):
                self.elegidos[s] = e
        return X, y

    def n_episodios(self) -> int:
        return int(sum(len(L) for L in self.episodios.values()))

    def floats(self) -> int:
        return int(sum(a.mu.size + 6 for a in self.asambleas))

    def bytes_memoria(self) -> int:
        return int(self.n_episodios() * (self.n_entrada + 4 + self.n_act) +
                   len(self.indice) * (2 * self.dg.k if self.separacion else self.n_entrada) +
                   8 * self.floats())


class SuenoPorNecesidad:
    """El hipocampo de la sexta prueba (o el de episodios, memoria="episodica") con la vigilancia del
    olvido como disparador del sueño."""

    def __init__(self, n_entrada: int, semilla: int, k: int = 12, theta_on: float = 0.1,
                 theta_off: float | None = None, n_sonda: int = 100, muestras: int = 8, max_ausentes: int = 16,
                 n_ausente: int = 100, max_repasos: int = 2000, chequeo: int = 50, margen_fiel: float = 0.15,
                 memoria: str = "generativa", por_asamblea: int = 50, n_dg: int = 512, k_dg: int = 16,
                 acotado: dict | None = None, bytes_corteza: int = 0, n_act: int = 0, **kw):
        if n_act and memoria != "episodica":
            raise ValueError("restituir la actividad pide la memoria episodica")
        if n_act:
            kw["n_act"] = int(n_act)
        Vigilancia, kv = VigilanciaOlvido, {}
        if acotado is not None:
            # hipocampo con tope (candidata; tope.py)
            from .tope import ACOTADO, HipocampoConTope, VigilanciaAcotada
            if memoria != "episodica" or set(acotado) - set(ACOTADO):
                raise ValueError(f"acotado: con la memoria episodica y solo {sorted(ACOTADO)}")
            ac = {**ACOTADO, **acotado}
            Vigilancia, kv = VigilanciaAcotada, {k: ac.pop(k) for k in ("revisar", "reloj")}
            self.hip = HipocampoConTope(n_entrada, semilla, bytes_corteza, piso=muestras, por_asamblea=por_asamblea,
                                        n_dg=n_dg, k_dg=k_dg, n_ausente=n_ausente, **ac, **kw)
        elif memoria == "episodica":
            self.hip = HipocampoEpisodico(n_entrada, semilla, por_asamblea=por_asamblea, n_dg=n_dg, k_dg=k_dg,
                                          **kw)
        elif memoria == "generativa":
            self.hip = Hipocampo(n_entrada, k, semilla, **kw)
        else:
            raise ValueError(memoria)
        self.vig = Vigilancia(theta_on, theta_off, n_sonda, muestras, max_ausentes, n_ausente,
                              max_repasos, chequeo, margen_fiel=margen_fiel, semilla=semilla, **kv)
        self.vigilia_muestras = 0
        self.suenos = 0
        self.repasos = 0

    def vigilia(self, X, y) -> None:
        self.hip.observar(X, y)
        self.vigilia_muestras += len(y)

    def generar(self, m: int):
        """Muestras del repaso, solo de las memorias repasables (prioridad por debilidad)."""
        A = self.vig.repasables(self.hip)
        return self.hip.generar(m, A) if A else None

    def resumen(self) -> dict:
        v = self.vig
        return {"suenos": self.suenos, "repasos": self.repasos,
                "repasos_por_muestra": self.repasos / max(1, self.vigilia_muestras),
                "asambleas": len(self.hip.asambleas), "contextos_abiertos": self.hip.contextos_abiertos,
                "floats_memoria": self.hip.floats() + 3 * len(self.hip.asambleas),
                "sondas": v.sondas, "muestras_sonda": v.muestras_sonda,
                "sonda_por_muestra": v.muestras_sonda / max(1, self.vigilia_muestras),
                "alarmas": v.alarmas, "habituaciones": v.habituaciones,
                "ausentes_sondeadas": v.ausentes_sondeadas,
                "brecha_fidelidad": v.brecha, "fiel": v.fiel(),
                "bytes_memoria": self.hip.bytes_memoria(),
                "episodios": self.hip.n_episodios() if hasattr(self.hip, "n_episodios") else None,
                "confirmados": getattr(self.hip, "confirmados", None),
                "refutados": getattr(self.hip, "refutados", None),
                "cambio_sinaptico_por_muestra": v.S_total / max(1, self.vigilia_muestras),
                "cambio_sinaptico_al_dormir": float(np.mean(v.S_al_dormir)) if v.S_al_dormir else None}
