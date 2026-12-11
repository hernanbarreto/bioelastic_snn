"""Piezas del sueño como funciones independientes (bioelastic/sueno.py)."""
import numpy as np

from bioelastic import sueno as Z


def test_mascara_respetada_marca_el_quintil_superior_de_cada_fila():
    W = np.array([[1, 2, 3, 4, 5, 0], [0, 0, -9, 1, 1, 1]], dtype=np.float32)
    m = Z.mascara_respetada(W, [0, 1], 0.8)
    assert m[0].tolist() == [False, False, False, False, True, False]
    assert m[1, 2] and m[1].sum() == 1


def test_escalado_selectivo_baja_solo_la_neurona_que_dispara_de_mas():
    rng = np.random.default_rng(0)
    Vt = rng.normal(0, 0.1, (200, 4)); Vr = np.zeros((200, 4)); Vr[:, 2] = 0.5   # la 2 invade
    lam = Z.escalado_selectivo(Vt, Vr, 0.25, 0.9)
    assert lam[2] > 0 and np.allclose(np.delete(lam, 2), 0.0)
    assert lam.max() <= 0.9


def test_podar_y_prioridad_y_plan():
    W = np.array([[1.0, 0.001, -0.5], [0.2, 0.0, 0.0019]], dtype=np.float32)
    assert Z.podar(W, 0.01) == 2 and W[0, 1] == 0 and W[1, 2] == 0
    p = Z.pesos_prioridad(np.array([-1.0, 0.9, 0.9]), np.array([0.5, 0.5, 0.5]), np.array([0, 0, 3]))
    assert p[0] > p[1] > p[2] and np.isclose(p.sum(), 1.0)
    plan = Z.plan_ciclos(60, 30, 3)
    n = [k for f, k in plan if f == "N"]; r = [k for f, k in plan if f == "R"]
    assert n == sorted(n, reverse=True) and r == sorted(r) and sum(n) == 60 and sum(r) == 30


def test_relajar_cae_en_un_episodio_desde_una_version_ruidosa():
    rng = np.random.default_rng(1)
    E = (rng.random((10, 50)) < 0.2).astype(np.uint8) * 255
    norm = np.linalg.norm(E.astype(np.float32), axis=1)

    def recall(idx, val, k=3):
        sim = (E[:, idx].astype(np.float32) @ val) / (norm * np.linalg.norm(val) + 1e-9)
        ids = np.argsort(-sim)[:k]
        return ids, sim[ids]
    x = E[4].astype(np.float32) / 255; x[rng.choice(50, 5)] = 1.0
    out, ids, w = Z.relajar(x, recall, E, tau=0.02)
    assert ids[np.argmax(w)] == 4
    c = out @ (E[4] / 255.0) / (np.linalg.norm(out) * np.linalg.norm(E[4] / 255.0))
    assert c > 0.95


class _Delta:
    """Lectura lineal con regla delta: lo único que tenía el sueño de Cortex."""

    def __init__(self, D, C, lr=0.5):
        self.W = np.zeros((C, D)); self.lr = lr

    def repasar(self, x, y):
        z = self.W @ x; p = np.exp(z - z.max()); p /= p.sum()
        e = -p; e[y] += 1.0
        self.W += self.lr * np.outer(e, x)


class _DeltaHebb(_Delta):
    """La misma lectura más plasticidad sin etiqueta: la salida que gana refuerza lo coactivo."""

    def plasticidad_sin_etiqueta(self, x, eta=0.05):
        o = int(np.argmax(self.W @ x))
        self.W[o] += eta * x


class _SinHebb(_Delta):
    """Tiene el método pero no aprende nada sin etiqueta."""

    def plasticidad_sin_etiqueta(self, x):
        pass


def _clave_redundante():
    rng = np.random.default_rng(3)
    D, C = 12, 2
    X, Y = [], []
    for i in range(40):                     # rasgo fuerte (0-3 / 4-7) y una clave débil (8 / 9) redundante
        y = i % 2
        x = np.zeros(D); x[rng.choice(4) + 4 * y] = 1.0; x[8 + y] = 0.1
        X.append(x); Y.append(y)
    return X, Y


def test_requisito_del_sueno_falta_en_una_red_solo_supervisada():
    assert Z.faltantes(_Delta(12, 2)) == ["plasticidad_sin_etiqueta"]
    assert Z.faltantes(_DeltaHebb(12, 2)) == []


def test_requisito_del_sueno_la_plasticidad_sin_etiqueta_fortalece_la_clave_bloqueada():
    X, Y = _clave_redundante()
    red = _DeltaHebb(12, 2)
    clave = lambda: float(red.W[0, 8] - red.W[1, 8] + red.W[1, 9] - red.W[0, 9])
    assert Z.aprende_por_correlacion(red, X, Y, clave, veces=300)
    assert not Z.aprende_por_correlacion(_SinHebb(12, 2), X, Y, lambda: 0.0, veces=1)
