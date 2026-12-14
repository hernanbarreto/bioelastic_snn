"""Sustituto en tasas de la red de spikes de dos compartimentos, para la búsqueda evolutiva de
reglas locales de la etapa 3 (criterios en results/dendritas/criterios_etapa3_evolucion.json).

Igual que el default de spikes: capas locales sin pesos compartidos, retroalimentación directa de
la salida al apical de cada capa oculta (proyección fija al azar), apical normalizado por su
desvío propio (gnorm), compuerta 1 - tasa (SST local), probabilidad de ráfaga sigmoide alrededor
de pb y ráfagas muestreadas: E ~ Poisson(R z) eventos por presentación y B ~ Binomial(K E, p) / K
(meseta graduada K 3). Lo que la búsqueda cambia es la regla de las capas ocultas, en cada
neurona con señales locales:

    g_i = th_b (B_i - pb E_i) + th_u E_i u_i + th_h E_i (z_i - th_thr) - lam E_i
    dW_ij = eta g_i x_j / R          (x_j: tasa presináptica)

El default de spikes es th_b = 1 y los demás términos en 0. La salida aprende siempre con su
propia ráfaga (B_o - pb E_o).
"""
from __future__ import annotations

import numpy as np

from .local import LocalNet, _sig

GENOMA = ("th_b", "th_u", "th_h", "th_thr", "lam", "pb", "alpha", "log10_eta")
DEFAULT = dict(th_b=1.0, th_u=0.0, th_h=0.0, th_thr=0.12, lam=0.0, pb=0.3, alpha=1.0, log10_eta=-2.0)


class SurrogateNet(LocalNet):
    def __init__(self, img_hw, specs, genoma=None, R=50.0, K=3, eta_v=1e-3, seed=0, ruido=True, **kw):
        g = dict(DEFAULT, **(genoma or {}))
        g["pb"] = float(np.clip(g["pb"], 0.02, 0.98))
        super().__init__(img_hw, specs, mode="genoma", seed=seed, eta=10 ** g["log10_eta"],
                         alpha=g["alpha"], pb=g["pb"], **kw)
        self.g, self.R, self.K, self.eta_v, self.ruido = g, R, K, eta_v, ruido
        rng = np.random.default_rng(seed + 1)
        n_out = self.Wo.shape[0]
        self.Bd = [(rng.standard_normal((n_out, n)) / np.sqrt(n_out)).astype(np.float32) for n in self.n[1:]]
        self.avar = [np.ones(n, np.float32) for n in self.n[1:]]
        self.rs = np.random.default_rng(seed + 2)

    def _muestreo(self, z, p):
        """Eventos y ráfagas de una presentación (o su valor esperado si ruido=False)."""
        if not self.ruido:
            E = self.R * z
            return E, E * p
        E = self.rs.poisson(self.R * z).astype(np.float32)
        B = self.rs.binomial((self.K * E).astype(np.int64), np.clip(p, 0, 1)).astype(np.float32) / self.K
        return E, B

    def step_sup(self, x, target):
        g = self.g
        self._adapt_stats(x)
        z = self.forward(x)
        zo = _sig(self.gain * (self.Wo @ z[-1] + self.bo) - 2.0)
        po = _sig(self.alpha * (1 - zo) * (target - zo) * 4.0 + self.lpb)
        Eo, Bo = self._muestreo(zo, po)
        so = (Bo - self.pb * Eo) / self.R
        self.Wo += self.eta * np.outer(so, z[-1]); self.bo += self.eta * so
        for l in range(self.L - 1, -1, -1):
            zl = z[l + 1]
            u = self.Bd[l].T @ so
            self.avar[l] += self.eta_v * (u * u - self.avar[l])
            u = u / np.sqrt(self.avar[l] + 1e-6)
            p = _sig(self.alpha * (1 - zl) * u + self.lpb)
            E, B = self._muestreo(zl, p)
            gi = (g["th_b"] * (B - self.pb * E) + g["th_u"] * E * u + g["th_h"] * E * (zl - g["th_thr"])
                  - g["lam"] * E) / self.R
            self.W[l] += self.eta * gi[:, None] * z[l][self.idx[l]]
            self.b[l] += self.eta * gi

    def predict_out(self, x):
        z = self.forward(x)
        return int(np.argmax(self.Wo @ z[-1] + self.bo))
