"""Tres diagnósticos de actos.py, en Python y sobre la red de la 0.6.0 (exp_actos.py). No deciden nada.

    diag_actos.py sostener a b    Pong 22 000 pasos y después los mandos invertidos, o iguales: sigue jugando, o sostiene cada acto diez pasos.
                                  Cuánto mejor explica "invertido" que "igual" lo que ve, con las frecuencias de los últimos 6 000 efectos.
    diag_actos.py probar a b      Pong 22 000 pasos; después, con los mandos invertidos o iguales, sostiene cada acto veinte pasos con un empujón de 12 a los
                                  logits, hasta que una asignación les gana a las demás. Dice cuál, y en cuántos pasos.
    diag_actos.py un_eje a b      buscar.py, cinco actos y dos ejes: 30 000 pasos, 4 000 con el segundo eje invertido y 4 000 como al principio.
"""
from __future__ import annotations

import copy
import itertools
import sys
from math import log

import exp_actos as E
import numpy as np

from bioelastic.mundo import actos as A
from bioelastic.mundo import buscar as B
from bioelastic.mundo import desafios as D
from bioelastic.mundo import pong as PG
from bioelastic.mundo.juegos import AgenteCerebro


def sostener(s: int, prueba: bool, invertido: bool, T: int = 22_000) -> tuple:
    visto, vive = [], A.Actos.vive
    A.Actos.vive = lambda self, v, a, c, p: visto.append((v, a, c)) and False         # anota y no actúa
    try:
        PG.VERSIONES["_diag"] = E.brazo("v06_actos")
        bajo = E.X.criterios()["desafios"]["bajo"]
        m = D.MundoDesafios([{**bajo, "pasos": T}, {**bajo, "pasos": 1500, "actos": [2, 1, 0] if invertido else [0, 1, 2]}], s)
        ag, o, r, queda = D.agente(s, "_diag"), m.observar(), np.random.default_rng(s), [0, 0]
        red, actuar, k = ag.red, ag.red.actuar, 0

        def bloque(sesgo, temperatura):
            actuar(sesgo, temperatura)
            if queda[1] == 0:
                queda[:] = [int(r.integers(3)), 10]
            queda[1] -= 1
            red._a_prev = queda[0]
            return queda[0]
        while m.t < T + 600:
            if m.t == T:
                k, red.actuar = len(visto), bloque if prueba else actuar
            o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    finally:
        A.Actos.vive = vive
    V, I, C = np.array(visto).T
    a = max(0, k - 6000)
    F = np.zeros((V.max() + 1, 3, 3))
    np.add.at(F, (V[a:k], I[a:k], C[a:k]), 1)
    G = F.sum(0) + 1
    P = (F + 3 * G / G.sum(1, keepdims=True)) / (F.sum(2, keepdims=True) + 3)
    out = {}
    for w in (50, 100, 200, 400):
        v, i, c = V[k:k + w], I[k:k + w], C[k:k + w]
        L = {f: float(np.log(P[v, np.array(f)[i], c]).sum()) for f in itertools.product(range(3), repeat=3)}
        out[w] = (round(L[2, 1, 0] - L[0, 1, 2], 1), max(L, key=L.get))
    return out, round(float((C[k:k + 200] == 0).mean()), 2)


def probar(s: int, T: int = 22_000, dura: int = A.VEINTE, tope: int = 1500) -> dict:
    """La red entrenada se copia: el mismo punto de partida para los dos mundos."""
    PG.VERSIONES["_diag"], bajo = E.brazo("hr_actos"), E.X.criterios()["desafios"]["bajo"]
    m = D.MundoDesafios([{**bajo, "pasos": T}, {**bajo, "pasos": 2 * tope, "actos": [0, 1, 2]}], s)
    ag, o, orden, asigna, out = D.agente(s, "_diag"), m.observar(), (0, 2, 1), list(itertools.permutations(range(3))), {}
    while m.t < T:
        o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    vive = A.Actos.vive
    for nombre, actos in (("invertido", [2, 1, 0]), ("igual", [0, 1, 2])):
        g, w, x = copy.deepcopy((ag, m, o))
        w.d["actos"] = actos                    # la fase ya está abierta: cambiar el guion no la cambia
        suma, k, ultimo, actuar = np.zeros(6), 0, None, g.red.actuar

        def anota(self, v, a, c, peso):
            suma[:] += [peso * log(self.p(v, p[a], c)) for p in asigna]                 # noqa: B023
            return False

        def empuja(sesgo, temperatura):
            nonlocal k
            b = np.array(sesgo, float)
            b[orden[k // dura % 3]] += 12.0
            k += 1
            return actuar(b, temperatura)                                               # noqa: B023
        A.Actos.vive, g.red.actuar, alarma = anota, empuja, log(A.VEINTE * g.red.ram.actos.total)
        try:
            while w.t < T + tope and ultimo is None:
                x = w.paso(g.paso(x), g.spikes, g.sinapsis)
                q = np.argsort(suma)[::-1]
                if suma[q[0]] - suma[q[1]] > alarma:
                    ultimo = asigna[q[0]]
        finally:
            A.Actos.vive = vive
        out[nombre] = (ultimo, w.t - T, "bien" if ultimo == tuple(actos) else "mal")
    return out


class _Cambiado(B.MundoBuscar):
    acto = (0, 1, 2, 3, 4)

    def paso(self, a, spikes=0.0, sinapsis=0.0):
        return super().paso(self.acto[a], spikes, sinapsis)


def un_eje(s: int, b: str) -> dict:
    reg, de_antes, otro = [], A.Actos._reasigna, (0, 1, 2, 4, 3)

    def mira(self, S):
        i = self.otras.index(otro)
        reg.append((S[i][0], A.MARGEN * self.marca[i], log(A.VEINTE * self.total)))
        return de_antes(self, S)
    A.Actos._reasigna = mira
    try:
        PG.VERSIONES["_diag"] = {**E.brazo(b), "marco_ejes": B.Interfaz.OPUESTOS}
        ag, m, corte = AgenteCerebro(B.Interfaz, s, "_diag"), _Cambiado(s, (0, 1), 0), []
        o = m.observar()
        for n, m.acto in ((30_000, (0, 1, 2, 3, 4)), (4_000, otro), (4_000, (0, 1, 2, 3, 4))):
            corte.append((m.t, m.t + n, len(reg)))
            while m.t < corte[-1][1]:
                o = m.paso(ag.paso(o), ag.spikes, ag.sinapsis)
    finally:
        A.Actos._reasigna = de_antes
    I = [[r for t, r in m.intentos if a < t <= z] for a, z, _ in corte]
    d = dict(antes=np.mean(I[0][-400:]), cambio_40=np.mean(I[1][:40]), cambio_200=np.mean(I[1][:200]), volver_40=np.mean(I[2][:40]), volver_200=np.mean(I[2][:200]))
    if reg:
        d |= dict(zip(("evidencia", "vara", "azar"), max(reg[corte[1][2]:corte[1][2] + 200])))
    d["cambios"] = sum(x[1] == "actos" for x in ag.red.ram.historia)
    return {k: round(float(v), 3) for k, v in d.items()}


if __name__ == "__main__":
    for s in range(int(sys.argv[2]), int(sys.argv[3])):
        if sys.argv[1] == "sostener":
            for prueba, invertido in ((False, True), (True, True), (True, False)):
                print(s, "sostiene" if prueba else "juega", "invertido" if invertido else "igual", *sostener(s, prueba, invertido), flush=True)
        elif sys.argv[1] == "probar":
            print(s, probar(s), flush=True)
        else:
            for b in ("hr", "hr_actos"):
                print(s, b, un_eje(s, b), flush=True)
