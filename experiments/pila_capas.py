"""Red en tasas de varias capas para los bancos de profundidad, con las semillas apiladas en un eje.

La misma neurona y las mismas reglas del cerebro (bioelastic/mundo/cerebro.py, _RedH3c), con lo que hace falta para medir la
profundidad: capas de campo receptivo local o completas, la regla exacta (bp) como techo, y la forma candidata de
bioelastic/dendritas/profunda.py. Con una semilla, lote 1 y capas completas es la red del cerebro (tests/test_capas.py).

  e_l = sig(gain (W_l e_{l-1} + b_l) - 2)
  lectura "ultima": la salida lee la última oculta; "todas": lee todas las ocultas juntas
  d_L = t - y                                       error de la salida en log-odds
  oculta: u_l = relevo Y_l d_{l+1} + directo F_l d_L;   d_l = gain e_l (1 - e_l) u_l     (h3c: recortado como en _RedH3c)
  bp:     u_l con los pesos de ida transpuestos
  kp:     Y y F cambian con el mismo producto local que el peso de ida, y los dos decaen (Kolen y Pollack)

Una capa es (tipo, ...): ("llena", n) o ("local", parche, paso, C) sobre una grilla (alto, ancho, canales). No hay pesos compartidos.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bioelastic.dendritas.local import grid_layer  # noqa: E402

F = np.float32
SPK = 25.0                      # spikes esperados por unidad con tasa 1 (README 4.1)


class Conexion:
    """Sinapsis de una capa, (S, posiciones, C, entradas), y su camino de ida y de vuelta."""

    def __init__(self, n_in, idx, C, azar, semillas):
        self.n_in, self.idx, self.C = n_in, idx, C
        self.pos, self.fan = (1, n_in) if idx is None else idx.shape
        self.n = self.pos * C
        self.W = np.stack([(a.standard_normal((self.pos, C, self.fan)) / np.sqrt(self.fan)).astype(F) for a in azar])
        self.b = np.zeros((semillas, self.pos, 1, C), F)
        if idx is not None:
            m = idx.size
            self.sel = sparse.csr_matrix((np.ones(m, F), (idx.ravel(), np.arange(m))), shape=(n_in, m))

    def juntar(self, E):
        """Lo que ve cada posición: (S, B, n_in) -> (S, pos, B, entradas)."""
        if self.idx is None:
            return E[:, None]
        S, B, _ = E.shape
        return E[:, :, self.idx.ravel()].reshape(S, B, self.pos, self.fan).transpose(0, 2, 1, 3)

    def ida(self, G):
        A = G @ self.W.transpose(0, 1, 3, 2) + self.b
        return A.transpose(0, 2, 1, 3).reshape(A.shape[0], A.shape[2], -1)

    def partir(self, D):
        """(S, B, n) -> (S, pos, B, C)."""
        S, B, _ = D.shape
        return D.reshape(S, B, self.pos, self.C).transpose(0, 2, 1, 3)

    def vuelta(self, D, M):
        """El error de esta capa llevado a la de abajo por M, con la forma de W: (S, B, n_in)."""
        U = self.partir(D) @ M
        if self.idx is None:
            return U[:, 0]
        S, _, B, _ = U.shape
        U = U.transpose(0, 2, 1, 3).reshape(S * B, -1)
        return (self.sel @ U.T).T.reshape(S, B, self.n_in)


class ModosApilados:
    """dendritas/modos.VelocidadPorModo y su circuito de Sanger para una capa, con las semillas apiladas: las mismas cuentas, con
    (I + L)^-1 U guardada entre cambios del circuito en lugar de resolver el triángulo en cada muestra."""

    def __init__(self, n_in, n, eps, semillas):
        from bioelastic.dendritas.modos import VelocidadPorModo
        from bioelastic.dendritas.proyeccion import NORMA_MAX
        v = [VelocidadPorModo([n_in, n], [1], eps, int(s)) for s in semillas]
        c = v[0].circ[1]
        self.H = np.stack([x.circ[1].H for x in v]).astype(F)
        self.eps, self.a, self.alfa, self.lote, self.n, self.tope = v[0].eps, v[0].a, c.alfa, c.lote_hebb, c.n, NORMA_MAX
        self.lam = self.pot = self.P = self.U = None
        self.buf, self.nbuf, self.pasos = [], 0, 0
        self.acotados = np.zeros(len(v), int)

    def traza(self, X, observar=True):
        """X (S, B, n), con el 1 agregado."""
        if self.U is None:
            H = self.H.astype(np.float64)
            self.U = H / (np.linalg.norm(H, axis=2, keepdims=True) + 1e-12)
            A = np.tril(self.U @ self.U.transpose(0, 2, 1), -1) + np.eye(H.shape[1])
            self.M = np.linalg.solve(A, self.U).transpose(0, 2, 1)
        X8, B = X.astype(np.float64), X.shape[1]
        Y = X8 @ self.M
        if self.lam is None:
            Xp = X
        else:
            m = (self.pot / self.n)[:, None]
            g = np.minimum(1.0, (1.0 + self.eps) * m / (self.lam + self.eps * m))
            Xp = (X8 - (Y * (1.0 - g)[:, None]) @ self.U).astype(F)
        if not observar:
            return Xp
        lam, pot = (Y ** 2).mean(1), (X8 ** 2).sum(2).mean(1)
        if self.lam is None:
            self.lam, self.pot, self.P = lam, pot, pot.copy()
        else:
            w = 1.0 - (1.0 - self.a) ** B
            self.lam += w * (lam - self.lam)
            self.pot += w * (pot - self.pot)
            self.P += (1.0 - (1.0 - 1e-3) ** B) * (pot - self.P)
        self.buf.append(X.copy())
        self.nbuf += B
        if self.nbuf >= self.lote:
            R = np.concatenate(self.buf, 1)
            self.buf, self.nbuf = [], 0
            Y = R @ self.H.transpose(0, 2, 1)
            C = np.tril(Y.transpose(0, 2, 1) @ Y)
            self.H += ((Y.transpose(0, 2, 1) @ R - C @ self.H) * (self.alfa / self.P / R.shape[1])[:, None, None]).astype(F)
            norma = np.linalg.norm(self.H, axis=2)
            pasa = norma.max(1) > self.tope
            if pasa.any():
                self.H *= np.minimum(1.0, self.tope / np.maximum(norma, 1e-12)).astype(F)[:, :, None]
            self.acotados += pasa
            self.pasos += 1
            self.U = None
        return Xp


def _por_miembro(v, S):
    """Un hiperparámetro igual para todos, o uno por miembro de la pila: (S, 1, 1)."""
    v = np.asarray(v, F)
    return np.broadcast_to(v.reshape(-1, 1, 1), (S, 1, 1)).copy()


class Pila:
    """Miembros independientes: semillas[s] fija los pesos del miembro s, y eta, relevo, directo, abajo y kp pueden ser uno por
    miembro, así un barrido entero corre junto.

    columna > 0    las capas completas del mismo ancho nacen en columna (identidad por columna, más el azar por azar_ida).
    abajo > 0      cada capa anticipa la actividad de la de abajo, r = sig(gain (P e_l + c) - 2), y aprende de ese error por una
                   vuelta propia: u_l += abajo Q (e_{l-1} - r). P aprende con la regla delta. Con espejo, Q = P^T (el techo).
    siguiente > 0  cada capa anticipa el estado que viene de la de abajo, con lo que sabe ahora (dendritas/profunda.py, Siguiente). Pide un
                   flujo con tiempo: aprender(..., sigue). blanco: "propia", lo que la de abajo no anticipa sola; "estado", el estado que
                   viene, sin descontar nada; "barajado", el control: el estado de un momento cualquiera de los últimos 200.
    control        separa la dirección del error que baja de su tamaño (pide kp). Con la vuelta que aprende y la fija al azar en la misma
                   red, cada muestra y cada capa: "tamano", la dirección de la fija con la norma de la que aprende; "direccion", la
                   dirección de la que aprende con la norma de la fija.
    costo > 0      cada spike cuesta: una inhibición tónica en el apical de las ocultas, u_l -= costo, la misma en todas. Es la derivada local
                   de costo por la suma de las tasas. El núcleo en Rust no la tiene: con costo, en Python.
    vueltas > 1    cada capa tiene además sinapsis laterales R sobre su propia actividad de la vuelta anterior. La salida anticipa en
                   cada vuelta y cada vuelta aprende con su propio error, sin guardar la historia (nada de retropropagar en el
                   tiempo). En bp, la retropropagación en el tiempo completa. Con quieta > 0 una muestra para cuando su salida cambió
                   menos que eso en una vuelta (solo cuenta el gasto y congela su respuesta).
    """

    def __init__(self, entrada, capas, n_out, semillas, regla="h3c", eta=0.1, lectura="ultima", relevo=1.0, directo=0.0,
                 kp=None, modos=None, amp=0.125, gain=4.0, abajo=0.0, espejo=False, vueltas=1, quieta=0.0, columna=0.0,
                 azar_ida=1.0, entrada_lineal=False, siguiente=0.0, blanco="propia", eta_p=0.1, control=None, costo=0.0):
        self.regla, self.lectura, self.amp, self.gain = regla, lectura, amp, gain
        self.semillas = list(semillas)
        S = self.S = len(self.semillas)
        self.eta, self.relevo, self.directo, self.abajo = (_por_miembro(v, S) for v in (eta, relevo, directo, abajo))
        self.con_directo, self.con_relevo, self.con_abajo = (bool(np.any(v)) for v in (self.directo, self.relevo, self.abajo))
        self.kp = None if kp is None else _por_miembro(kp, S)[:, None]
        self.entrada_lineal = bool(entrada_lineal)
        self.espejo, self.vueltas, self.quieta = bool(espejo), int(vueltas), float(quieta)
        azar = [np.random.default_rng(int(s)) for s in self.semillas]
        grilla = entrada if isinstance(entrada, tuple) else None
        n_in = int(np.prod(entrada))
        self.con: list[Conexion] = []
        for c in capas:
            if c[0] == "llena":
                con, grilla = Conexion(n_in, None, c[1], azar, S), None
            else:
                idx, hw = grid_layer(grilla[:2], grilla[2], c[1], c[2], 1)
                con, grilla = Conexion(n_in, idx, c[3], azar, S), (*hw, c[3])
            self.con.append(con)
            n_in = con.n
        self.L = len(self.con)                                    # ocultas
        self.n = [c.n for c in self.con]
        n_lee = sum(self.n) if lectura == "todas" else self.n[-1]
        self.sal = Conexion(n_lee, None, n_out, azar, S)
        self.corte = np.cumsum([0, *self.n])
        # la vuelta: Y[l] de la capa l + 1 a la l, con la conectividad de la ida; F_[l] de la salida a la l
        self.Y = [np.stack([(a.standard_normal(c.W.shape[1:]) / np.sqrt(c.C)).astype(F) for a in azar]) for c in self.con[1:]]
        self.F_ = [np.stack([(a.standard_normal((1, n_out, n)) / np.sqrt(n)).astype(F) for a in azar]) for n in self.n]
        if columna:
            # nace en columna: cada unidad recibe, además del azar, una sinapsis fuerte de su par en la capa de abajo, y le devuelve
            # otra. Es solo el punto de partida: las dos cambian con su regla
            for l in range(1, self.L):
                c = self.con[l]
                if c.idx is None and c.n_in == c.n:
                    I = np.eye(c.n, dtype=F)[None, None] * columna
                    c.W = azar_ida * c.W + I
                    self.Y[l - 1] = azar_ida * self.Y[l - 1] + I
        if self.con_abajo:
            # P con la forma de W: de C unidades a las entradas de su parche; Q, la vuelta del error de la de abajo
            self.P = [np.stack([(a.standard_normal(c.W.shape[1:]) * 0.1 / np.sqrt(c.C)).astype(F) for a in azar]) for c in self.con]
            self.c = [np.zeros((S, c.pos, 1, c.fan), F) for c in self.con]
            self.Q = [np.stack([(a.standard_normal(c.W.shape[1:]) / np.sqrt(c.C)).astype(F) for a in azar]) for c in self.con]
        self.siguiente = _por_miembro(siguiente, S)
        self.con_siguiente, self.blanco, self.eta_p, self.antes = bool(np.any(self.siguiente)), blanco, float(eta_p), None
        if self.con_siguiente:
            if any(c.idx is not None for c in self.con) or self.vueltas > 1 or blanco not in ("propia", "estado", "barajado"):
                raise ValueError("siguiente: capas completas, una vuelta, y blanco propia, estado o barajado")
            t = [c.n_in for c in self.con]
            self.A = [np.broadcast_to(np.eye(m, dtype=F), (S, m, m)).copy() for m in t]
            self.PS = [np.zeros((S, m, c.n), F) for m, c in zip(t, self.con)]
            self.cs = [np.zeros((S, 1, m), F) for m in t]
            self.QS = [np.stack([(a.standard_normal((m, c.n)) / np.sqrt(c.n)).astype(F) for a in azar]) for m, c in zip(t, self.con)]
            self.guardados, self.azar_b = [], np.random.default_rng(97)
        if self.vueltas > 1:
            self.R = [np.stack([(a.standard_normal((c.pos, c.C, c.C)) * azar_ida / np.sqrt(c.C)).astype(F) for a in azar]) for c in self.con]
        self.costo = _por_miembro(costo, S)
        self.con_costo = bool(np.any(self.costo))
        self.control = control
        if control is not None:
            if control not in ("tamano", "direccion") or kp is None or lectura != "ultima" or self.con_directo or self.con_abajo:
                raise ValueError("control: tamano o direccion, con la vuelta que aprende y la lectura de la última oculta")
            self.Y0, self.F0 = [y.copy() for y in self.Y], self.F_[-1].copy()       # la vuelta fija al azar, la de nacimiento
        self.modos = None
        if modos:
            self.modos = [ModosApilados(c.n_in, c.n, modos, self.semillas) if c.idx is None else None for c in (*self.con, self.sal)]

    # ------------------------------------------------------------------
    def sinapsis(self):
        """Sinapsis de ida, por miembro: las que deciden. Las de aprender (vuelta, anticipar) se informan aparte."""
        return int(sum(c.W[0].size for c in (*self.con, self.sal)) + (sum(r[0].size for r in self.R) if self.vueltas > 1 else 0))

    def sinapsis_de_aprender(self):
        n = sum(y[0].size for y in self.Y) if self.con_relevo else 0
        n += sum(f[0].size for f in self.F_) if self.con_directo else self.F_[-1][0].size
        return int(n + (sum(2 * p[0].size for p in self.P) if self.con_abajo else 0))

    def _sig(self, z):
        return (1.0 / (1.0 + np.exp(np.clip(2.0 - self.gain * z, -60, 60)))).astype(F)

    def pasada(self, X, antes=None):
        """Una vuelta por todas las capas. antes: las actividades de la vuelta anterior."""
        E, G = [np.asarray(X, F)], []
        for l, c in enumerate(self.con):
            g = c.juntar(E[-1])
            G.append(g)
            a = c.ida(g)
            if antes is not None:
                r = c.partir(antes[l + 1]) @ self.R[l].transpose(0, 1, 3, 2)
                a = a + r.transpose(0, 2, 1, 3).reshape(a.shape)
            E.append(self._sig(a))
        lee = np.concatenate(E[1:], 2) if self.lectura == "todas" else E[-1]
        G.append(self.sal.juntar(lee))
        return E, G, self._sig(self.sal.ida(G[-1]))

    def forward(self, X):
        """Todas las vueltas: lista de (E, G, y)."""
        V = [self.pasada(X)]
        for _ in range(1, self.vueltas):
            V.append(self.pasada(X, V[-1][0]))
        return V

    def deltas(self, E, y, T, regla=None, futuro=None):
        """El cambio que pide cada capa en una vuelta. futuro: los de la vuelta siguiente (solo bp, retropropagar en el tiempo)."""
        regla = regla or self.regla
        L = self.L
        dL = np.nan_to_num(T - y)
        D = [None] * L
        if regla == "res":
            return D, dL
        exacta = regla == "bp"
        for l in range(L - 1, -1, -1):
            u = 0.0
            if exacta:
                if self.lectura == "todas":
                    u = dL @ self.sal.W[:, 0][:, :, self.corte[l]:self.corte[l + 1]]
                elif l == L - 1:
                    u = dL @ self.sal.W[:, 0]
                if l < L - 1:
                    u = u + self.con[l + 1].vuelta(D[l + 1], self.con[l + 1].W)
                if futuro is not None:
                    c = self.con[l]
                    u = u + (c.partir(futuro[l]) @ self.R[l]).transpose(0, 2, 1, 3).reshape(E[l + 1].shape)
            elif self.control is not None:
                a, b = ((dL @ M[:, 0] for M in (self.F_[l], self.F0)) if l == L - 1 else
                        (self.con[l + 1].vuelta(D[l + 1], M) for M in (self.Y[l], self.Y0[l])))
                if self.control == "tamano":
                    a, b = b, a                                                      # a pone la dirección y b la norma
                u = a * (np.linalg.norm(b, axis=2, keepdims=True) / (np.linalg.norm(a, axis=2, keepdims=True) + 1e-12)).astype(F)
            else:
                if l == L - 1 and self.lectura == "ultima":
                    u = dL @ self.F_[l][:, 0]
                elif self.con_directo:
                    u = self.directo * (dL @ self.F_[l][:, 0])
                if l < L - 1 and self.con_relevo:
                    u = u + self.relevo * self.con[l + 1].vuelta(D[l + 1], self.Y[l])
                if self.con_abajo:
                    u = u + self.abajo * self._error_abajo(l, E)[1]
            if self.con_costo and not exacta:
                u = u - self.costo
            e = E[l + 1]
            if regla == "h3c":
                p = np.clip(0.5 + self.amp * self.gain * (1.0 - e) * u, 0.0, 1.0)
                D[l] = ((p - 0.5) * e / self.amp).astype(F)
            else:
                D[l] = (self.gain * e * (1.0 - e) * u).astype(F)
        return D, dL

    def _error_abajo(self, l, E):
        """(error de anticipar la capa de abajo, por posición; ese error de vuelta en la capa l)."""
        c = self.con[l]
        z = c.partir(E[l + 1])
        g = c.juntar(E[l])
        a = z @ self.P[l] + self.c[l]
        err = g - (a if l == 0 and self.entrada_lineal else self._sig(a))      # lo percibido no es una tasa: se anticipa lineal
        u = err @ (self.P[l] if self.espejo else self.Q[l]).transpose(0, 1, 3, 2) / np.sqrt(c.fan)
        return err, u.transpose(0, 2, 1, 3).reshape(E[l + 1].shape)

    def _traza(self, j, G):
        """La traza presináptica con los modos fuertes frenados (README 6.14), por semilla, en las capas completas."""
        if self.modos is None or self.modos[j] is None:
            return G, None
        X = self.modos[j].traza(aumentar(G[:, 0]))
        return X[:, None, :, :-1].astype(F), X[:, None, :, -1:].astype(F)

    def _anticipar_lo_que_viene(self, E, sigue):
        """Llegó E: cada capa corrige, en el estado de antes, lo que anticipaba de la de abajo. sigue (S,): si es el mismo flujo."""
        ant, self.antes = self.antes, None
        if ant is not None and sigue.any():
            Ea, Ga = ant
            Ev = E
            if self.blanco == "barajado":
                self.guardados = [*self.guardados[-199:], E]
                Ev = self.guardados[int(self.azar_b.integers(len(self.guardados)))]
            m = sigue.astype(F).reshape(-1, 1, 1)
            for l, c in enumerate(self.con):
                x, z = Ea[l], Ea[l + 1]
                nx, nz = (self.eta_p * m / (1.0 + (v * v).sum((1, 2), keepdims=True)) for v in (x, z))
                viene = Ev[l]
                if self.blanco != "estado":
                    sola = viene - x @ self.A[l].transpose(0, 2, 1)
                    self.A[l] += nx * (sola.transpose(0, 2, 1) @ x)
                    viene = sola
                err = viene - z @ self.PS[l].transpose(0, 2, 1) - self.cs[l]
                u = self.siguiente * (err @ self.QS[l])
                d = (np.clip(0.5 + self.amp * self.gain * (1.0 - z) * u, 0.0, 1.0) - 0.5) * z / self.amp
                dP = nz * (err.transpose(0, 2, 1) @ z)
                self.PS[l] += dP
                self.QS[l] += dP
                self.cs[l] += nz * err.sum(1, keepdims=True)
                d = (d * m * self.eta).astype(F)
                Xh, uno = self._traza_sin_observar(l, Ga[l])
                c.W += (d.transpose(0, 2, 1) @ Xh[:, 0])[:, None]
                c.b += (d if uno is None else d * uno[:, 0]).sum(1, keepdims=True)[:, None]

    def _traza_sin_observar(self, j, G):
        if self.modos is None:
            return G, None
        X = self.modos[j].traza(aumentar(G[:, 0]), observar=False)
        return X[:, None, :, :-1].astype(F), X[:, None, :, -1:].astype(F)

    def aprender(self, X, y, llega=None, sigue=None):
        """Un lote: X (S, B, n), y (S, B). llega (S, B): dónde llega la consecuencia; sin ella la salida no tiene error y solo
        queda lo que cada capa anticipa de la de abajo. Devuelve los aciertos (S, B) de antes de aprender."""
        if self.con_siguiente:
            self._anticipar_lo_que_viene(self.pasada(X)[0], np.ones(self.S, bool) if sigue is None else sigue)
        V = self.forward(X)
        if self.con_siguiente:
            self.antes = (V[-1][0], V[-1][1])
        S, B = y.shape
        T = np.zeros_like(V[-1][2])
        np.put_along_axis(T, y[:, :, None], 1.0, 2)
        if llega is not None:
            T = np.where(llega[:, :, None], T, np.nan)
        K = len(V)
        eta4 = (self.eta / (B * K))[:, None]
        fut, cambios = None, []
        for k in range(K - 1, -1, -1):
            E, G, o = V[k]
            D, dL = self.deltas(E, o, T, futuro=fut)
            fut = D
            cambios.append((k, D, dL))
        for k, D, dL in cambios:
            E, G, _ = V[k]
            if self.con_abajo:
                ab = [self._error_abajo(l, E)[0] for l in range(self.L)]
            for j, (c, d) in enumerate(zip((*self.con, self.sal), (*D, dL))):
                if d is None:
                    continue
                Xh, uno = self._traza(j, G[j])
                dp = c.partir(d)
                dW = eta4 * (dp.transpose(0, 1, 3, 2) @ Xh)
                c.W += dW
                c.b += eta4 * (dp if uno is None else dp * uno).sum(2, keepdims=True)
                if j < self.L and k > 0:
                    self.R[j] += eta4 * (dp.transpose(0, 1, 3, 2) @ c.partir(V[k - 1][0][j + 1]))
                if self.kp is not None:
                    self._vuelta_aprende(j, c, dW)
            if self.con_abajo:
                for l, (c, err) in enumerate(zip(self.con, ab)):
                    dP = eta4 * (c.partir(E[l + 1]).transpose(0, 1, 3, 2) @ err)
                    self.P[l] += dP
                    self.c[l] += eta4 * err.sum(2, keepdims=True)
                    if self.kp is not None:
                        self.P[l] *= 1.0 - self.kp
                        self.Q[l] = (1.0 - self.kp) * self.Q[l] + dP
        return V[-1][2].argmax(2) == y

    def _vuelta_aprende(self, j, c, dW):
        """Kolen y Pollack: la vuelta cambia lo mismo que la ida, y los dos decaen. La vuelta directa aprende del bloque de la
        salida que lee esa capa."""
        f = 1.0 - self.kp
        c.W *= f
        if j == self.L:
            for l in range(self.L):
                if self.lectura == "todas":
                    self.F_[l] = f * self.F_[l] + dW[:, :, :, self.corte[l]:self.corte[l + 1]]
                elif l == self.L - 1:
                    self.F_[l] = f * self.F_[l] + dW
        elif j > 0:
            self.Y[j - 1] = f * self.Y[j - 1] + dW

    # ------------------------------------------------------------------ medidas
    def codigos(self, X, trozo=500):
        """Actividad de cada capa en la última vuelta, la salida, y los spikes por inferencia y las vueltas usadas de cada miembro,
        sobre X (n, d), igual para todos, o (S, n, d)."""
        X = np.asarray(X, F)
        if X.ndim == 2:
            X = np.broadcast_to(X, (self.S, *X.shape))
        Z, O, spk, vu = [], [], np.zeros(self.S), np.zeros(self.S)
        for i in range(0, X.shape[1], trozo):
            V = self.forward(X[:, i:i + trozo])
            sigue = np.ones(V[0][2].shape[:2], bool)
            o = V[0][2]
            for k, (E, _, y) in enumerate(V):
                gasto = SPK * (sum(e.sum(2) for e in E[1:]) + y.sum(2))
                spk += (gasto * sigue).sum(1)
                vu += sigue.sum(1)
                o2 = np.where(sigue[:, :, None], y, o)
                if k and self.quieta:
                    sigue = sigue & (np.abs(o2 - o).max(2) >= self.quieta)
                o = o2
            Z.append(V[-1][0][1:])
            O.append(o)
        n = X.shape[1]
        return [np.concatenate([z[l] for z in Z], 1) for l in range(self.L)], np.concatenate(O, 1), spk / n, vu / n

    def credito(self, X, y):
        """Coseno, por miembro y capa, entre el cambio que pide la regla y el exacto en el mismo estado (última vuelta)."""
        E, _, o = self.forward(X)[-1]
        T = np.zeros_like(o)
        np.put_along_axis(T, y[:, :, None], 1.0, 2)
        D, _ = self.deltas(E, o, T)
        R, _ = self.deltas(E, o, T, "bp")
        if D[0] is None:
            return np.zeros((self.S, self.L))
        out = []
        for l, c in enumerate(self.con):
            g = c.juntar(E[l])
            a, b = (np.einsum("spbc,spbf->spcf", c.partir(d), g).reshape(self.S, -1) for d in (D[l], R[l]))
            out.append((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12))
        return np.stack(out, 1)


def estado_lateral(p):
    """Por miembro y capa (ocultas y salida): cuánto trabaja la cota de la norma del circuito de Sanger. (fracción de sus pasos en que
    actuó, norma mayor de una fila al final); None sin velocidad por modo."""
    if p.modos is None:
        return None
    return [[[float(m.acotados[s] / max(1, m.pasos)), float(np.linalg.norm(m.H[s], axis=1).max())] for m in p.modos] for s in range(p.S)]


def reflejar(p):
    """Cada oculta que dispara más de la mitad del tiempo se cambia por su espejo, 1 - e, sin cambiar lo que la red calcula: sus pesos de
    entrada, -W, y su sesgo, 1 - b (con ganancia 4 y umbral 2, sig(-z)); la capa que la lee, -W, y su sesgo, + W. Es el gasto que sobra solo por
    el signo con que quedó la unidad. rate: la tasa media de cada una, por capa (S, n). Solo capas completas y la lectura de la última."""
    def espejo(rate):
        for l, c in enumerate(p.con):
            m = (rate[l] > 0.5)[:, None]                                    # (S, 1, n)
            sig = np.where(m, -1.0, 1.0).astype(F)
            c.W *= sig[..., None]
            c.b[...] = np.where(m[:, :, None], 4.0 / p.gain - c.b, c.b)
            a = p.con[l + 1] if l + 1 < p.L else p.sal
            a.b += (a.W * m[:, :, None]).sum(3)[:, :, None]
            a.W *= sig[:, :, None]
    return espejo


def aumentar(X):
    return np.concatenate([X, np.ones((*X.shape[:-1], 1), X.dtype)], -1)


def dimension(Z):
    """Dimensión efectiva (razón de participación) del código Z (n, d)."""
    Z = Z - Z.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Z.T.astype(np.float64))), 0, None)
    return float(ev.sum() ** 2 / ((ev ** 2).sum() + 1e-18))


def sonda(Ztr, ytr, Zte, yte, lam=1e-2):
    """Acierto de una lectura lineal ridge sobre el código congelado."""
    m, s = Ztr.mean(0), Ztr.std(0) + 1e-6
    A, B = ((Ztr - m) / s).astype(np.float64), ((Zte - m) / s).astype(np.float64)
    T = np.eye(int(max(ytr.max(), yte.max())) + 1)[ytr]
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (T - T.mean(0)))
    return float(((B @ W + T.mean(0)).argmax(1) == yte).mean())
