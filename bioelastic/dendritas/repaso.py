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
"""
from __future__ import annotations

import numpy as np


class Asamblea:
    """Modelo generativo de la entrada de una clase en un contexto."""

    __slots__ = ("clase", "contexto", "n", "mu", "V", "D", "debil")

    def __init__(self, clase: int, contexto: int, n_entrada: int, k: int):
        self.clase, self.contexto = int(clase), int(contexto)
        self.n = 0
        self.mu = np.zeros(n_entrada)
        self.V = np.zeros((k, n_entrada))
        self.D = 0.0
        self.debil = 1.0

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

    def observar(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.asarray(X, np.float64)
        y = np.asarray(y)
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

    def maduras(self) -> list[Asamblea]:
        return [a for a in self.asambleas if a.n >= self.n_min]

    def generar(self, m: int) -> tuple[np.ndarray, np.ndarray] | None:
        """m muestras: asambleas al azar entre las maduras, z ~ N(0, 1); recortadas a [0, 1]."""
        A = self.maduras()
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
