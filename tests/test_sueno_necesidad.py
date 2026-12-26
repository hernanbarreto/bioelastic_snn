"""Etapa 5, novena prueba: sueño por necesidad (bioelastic/dendritas/repaso.py: VigilanciaOlvido y
SuenoPorNecesidad), en la red del banco (experiments/exp_externo.py) y en el cerebro del mundo
(bioelastic/mundo/cerebro.py); diagnóstico del sueño en W4 (experiments/diag_sueno_w4.py)."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from bioelastic.dendritas.repaso import Hipocampo, SuenoPorNecesidad, VigilanciaOlvido  # noqa: E402
import experiments.exp_externo as X  # noqa: E402


def _hip_dos_clases(n=40, d=12, seed=0):
    rng = np.random.default_rng(seed)
    h = Hipocampo(d, 2, semilla=0, n_min=5)
    base = rng.random((2, d))
    for c in range(2):
        h.observar(np.clip(base[c] + 0.05 * rng.standard_normal((n, d)), 0, 1), np.full(n, c))
    return h


def _error_fijo(tabla):
    """error_fn que da a cada clase un error fijo (tabla: clase -> error)."""
    return lambda X_, y: np.array([tabla[int(c)] for c in y], float)


def test_ausencia_referencia_y_disparo_por_olvido():
    h = _hip_dos_clases()
    v = VigilanciaOlvido(theta_on=0.1, n_sonda=10, n_ausente=50, muestras=4)
    err = {0: 0.2, 1: 0.2}
    # las dos presentes: dan su referencia, sin alarma
    for _ in range(20):
        assert not v.sondear(h, _error_fijo(err))
    assert all(a.ref is not None for a in h.asambleas)
    # la clase 0 deja de verse; la corteza la sigue reconociendo: sin alarma
    rng = np.random.default_rng(1)
    h.observar(rng.random((40, 12)) * 0.01 + h.asambleas[1].mu, np.ones(40, int))
    pres, aus = v.candidatas(h)
    assert [a.clase for a in aus] == [0] and [a.clase for a in pres] == [1]
    assert not v.sondear(h, _error_fijo(err))
    # la corteza la olvida: N sube a 0.3 y pide dormir
    err[0] = 0.5
    assert v.sondear(h, _error_fijo(err)) or v.sondear(h, _error_fijo(err))
    assert v.N >= 0.1 and v.alarmas == 1 and [a.clase for a in v.alarma] == [0]


def test_histeresis_y_habituacion():
    h = _hip_dos_clases()
    v = VigilanciaOlvido(theta_on=0.1, n_sonda=10, n_ausente=50, muestras=4)
    for _ in range(5):
        v.sondear(h, _error_fijo({0: 0.2, 1: 0.2}))
    h.observar(h.asambleas[1].mu[None].repeat(40, 0), np.ones(40, int))
    assert v.sondear(h, _error_fijo({0: 0.6, 1: 0.2}))
    # con N entre theta_off y theta_on sigue dormida; bajo theta_off despierta
    assert not v.rechequear(_error_fijo({0: 0.35, 1: 0.2}))
    assert v.rechequear(_error_fijo({0: 0.2, 1: 0.2})) or v.rechequear(_error_fijo({0: 0.2, 1: 0.2}))
    # al tope con N bajo theta_on no se habitúa; con N >= theta_on la referencia sube al error
    v.habituar()
    assert v.habituaciones == 0
    v.N = 0.4
    v.alarma[0].e_sonda = 0.6
    v.habituar()
    assert v.habituaciones == 1 and abs(v.alarma[0].ref - 0.6) < 1e-12


def test_control_de_realidad_apaga_sondas_y_repaso():
    h = _hip_dos_clases()
    for a in h.asambleas:
        a.e_real = 0.1
    v = VigilanciaOlvido(theta_on=0.1, n_sonda=10, n_ausente=50, muestras=4, margen_fiel=0.15)
    for _ in range(30):
        v.sondear(h, _error_fijo({0: 0.2, 1: 0.2}))
    assert v.fiel() and abs(v.brecha - 0.1) < 0.02 and v.repasables(h)
    for _ in range(60):
        v.sondear(h, _error_fijo({0: 0.6, 1: 0.6}))
    assert not v.fiel() and v.repasables(h) == []
    h.observar(h.asambleas[1].mu[None].repeat(40, 0), np.ones(40, int))
    assert v.candidatas(h)[1] == [] and not v.sondear(h, _error_fijo({0: 0.9, 1: 0.6}))


def test_reloj_por_muestras_y_cambio_sinaptico_descriptivo():
    v = VigilanciaOlvido(theta_on=0.1, n_sonda=25)
    toca = [v.vigilia(10, 0.01) for _ in range(10)]
    assert toca == [False, False, True] * 3 + [False]
    assert abs(v.S_total - 0.1) < 1e-12


def test_sin_suenos_la_red_es_el_default_bit_a_bit():
    rng = np.random.default_rng(5)
    Xd = rng.random((300, 20)).astype(np.float32)
    y = rng.integers(0, 4, 300)
    a = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, salida="logodds", modos_eps=0.3)
    b = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, salida="logodds", modos_eps=0.3,
                   sueno={"k": 2, "theta_on": 1e9, "n_sonda": 20, "n_ausente": 20})
    for i in range(0, 300, 10):
        assert np.array_equal(a.train_batch(Xd[i:i + 10], y[i:i + 10]), b.train_batch(Xd[i:i + 10], y[i:i + 10]))
    for l in range(1, 4):
        assert np.array_equal(a.W[l], b.W[l]) and np.array_equal(a.b[l], b.b[l])
    s = b.sueno.resumen()
    assert s["suenos"] == 0 and s["sondas"] == 15 and s["muestras_sonda"] > 0 and s["cambio_sinaptico_por_muestra"] > 0


def test_el_sueno_por_necesidad_repasa_sin_tocar_la_velocidad_por_modo():
    rng = np.random.default_rng(6)
    Xd = rng.random((200, 20)).astype(np.float32)
    y = rng.integers(0, 2, 200)
    r = X.RedTasas([20, 8, 6, 4], "h3c", 0.1, 3, salida="logodds", modos_eps=0.3,
                   sueno={"k": 2, "theta_on": 0.05, "n_sonda": 20, "n_ausente": 20, "max_repasos": 100,
                          "chequeo": 20})
    for i in range(0, 200, 10):
        r.train_batch(Xd[i:i + 10], y[i:i + 10])
    est = {l: (c.muestras, r.vm.lam[l].copy(), r.vm.pot[l]) for l, c in r.vm.circ.items()}
    W = [w.copy() for w in r.W[1:]]
    v = r.sueno.vig
    v.alarma = r.sueno.hip.maduras()
    for a in v.alarma:
        a.ref, a.e_sonda = 0.0, 1.0
    v.N = 1.0
    r.dormir_por_necesidad(10)
    for l, c in r.vm.circ.items():
        assert c.muestras == est[l][0] and np.array_equal(r.vm.lam[l], est[l][1]) and r.vm.pot[l] == est[l][2]
    assert any(not np.array_equal(w, u) for w, u in zip(W, r.W[1:]))
    assert r.sueno.suenos == 1 and 0 < r.sueno.repasos <= 100 and r.vm.spk_sin_observar > 0


def test_corrida_corta_de_h3c_lo_vm_sn(monkeypatch):
    rng = np.random.default_rng(7)
    Xtr = rng.random((2000, 784)).astype(np.float32)
    ytr = rng.integers(0, 10, 2000)
    Xte = rng.random((300, 784)).astype(np.float32)
    yte = rng.integers(0, 10, 300)
    monkeypatch.setitem(X.BANCOS, "smnist_mir", dict(X.BANCOS["smnist_mir"], por_tarea=60, ocultas=(16, 16)))
    r = X.correr("smnist_mir", "h3c_lo_vm_sn", {"eta": 0.1, "eps": 0.3, "k": 2, "theta_on": 0.01, "n_sonda": 20,
                                                "n_ausente": 20, "max_repasos": 100},
                 0, "med", datos=(Xtr, ytr, Xte, yte))
    s = r["sueno"]
    assert s["sondas"] > 0 and s["asambleas"] >= 10
    assert set(s) >= {"suenos", "repasos_por_muestra", "alarmas", "habituaciones", "brecha_fidelidad", "fiel",
                      "cambio_sinaptico_por_muestra", "sonda_por_muestra"}


def _cerebro(sueno, semilla=0):
    from bioelastic.mundo.cerebro import CerebroTasas
    from bioelastic.mundo.genoma import Genoma
    return CerebroTasas(20, 5, Genoma.defecto(), np.random.default_rng(0), sentidos=np.arange(17), semilla=semilla,
                        periodo_critico=10 ** 6, sueno=sueno)


def test_cerebro_con_sueno_por_necesidad_sondea_cobra_y_duerme():
    c = _cerebro({"k": 2, "theta_on": 0.05, "n_sonda": 10, "n_ausente": 20, "max_repasos": 40, "chequeo": 20,
                  "repasos_por_paso": 10, "n_min": 5})
    assert c.sn is not None and c.presion is None
    rng = np.random.default_rng(3)
    P = (rng.random((4, 20)) < 0.3).astype(float)
    for t in range(300):
        k = 0 if t < 150 else 1 + t % 3          # el símbolo 0 deja de verse a la mitad
        c.percibir(P[k], np.zeros(2))
        c.resultado(k, True, 0.5, E=0.5)
    cu = c.cuenta
    assert cu["sondas"] > 0 and cu["spk_sonda"] > 0 and cu["spk_sonda"] <= cu["spk_aprender"]
    # forzar una alarma: la red duerme, repasa y no actualiza la velocidad por modo
    v = c.sn.vig
    v.alarma = c.hip.maduras()
    for a in v.alarma:
        a.ref, a.e_sonda = 0.0, 1.0
    v.N = 1.0
    c.pendientes = v.max_repasos
    est = {l: ci.muestras for l, ci in c.vm.circ.items()}
    lat = cu["spk_lateral"]
    while c.pendientes > 0:
        c.resultado(0, True, 0.5, E=0.5)
    assert cu["repasos"] > 0 and cu["pasos_dormido"] > 0 and cu["spk_lateral"] > lat
    assert {l: ci.muestras for l, ci in c.vm.circ.items()} == est


def test_criterios_del_sueno_por_necesidad():
    cb = json.loads((RAIZ / "results/externo/criterios_etapa5_sn.json").read_text())
    cw = json.loads((RAIZ / "results/mundo/criterios_necesidad_sn.json").read_text())
    assert set(cb["sueno_fijo"]) <= set(X.CLAVES_SN)
    assert cb["semillas_medicion"] == {"smnist_mir": list(range(30, 50)), "pmnist_agem": list(range(30, 40)),
                                      "pmnist_hlop": list(range(30, 40))}
    assert cb["calibracion"]["semillas"] == list(range(120, 130))
    assert cw["semillas_medicion"] == list(range(2786, 3058)) and cw["margenes"] == {"vida": 0.1, "anticipacion": 0.03}
    su = dict(cw["diseno"]["sueno"])
    su.pop("theta_on")
    su.pop("repasos_por_paso")
    assert su == cb["sueno_fijo"]
    assert cw["diseno"]["eta_modos"] == 0.3 and cw["diseno"]["eps_modos"] == 0.3


def test_diagnostico_del_sueno_en_w4_ciclo_y_entradas():
    from bioelastic.mundo import Mundo, config
    import experiments.diag_sueno_w4 as dg
    d = dg.diseno_diag()
    mk = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d["mundo"].items()}
    m = Mundo(config(**mk), semilla=3)
    for k in range(m.cfg.K):
        if m.rol[k] == "real":
            pares = dg.ciclo(m.tabla[k, 0])
            assert len(set(pares)) == 12
            for (p, c), (p2, c2) in zip(pares, pares[1:]):
                assert p2 == c and c2 == m.tabla[k, 0, p, c]
    Xe, ye = dg.entradas_mundo(m, 0)
    assert Xe.shape == (24, 17) and np.all(Xe.sum(1) == 4) and set(ye) <= {0, 1, 2, 3}


# ------------------------------------------------------------------ décima prueba: sueño de episodios
def test_hipocampo_episodico_guarda_real_confirma_y_refuta():
    from bioelastic.dendritas.repaso import HipocampoEpisodico
    rng = np.random.default_rng(11)
    P = (rng.random((6, 40)) < 0.3).astype(float)
    h = HipocampoEpisodico(40, semilla=0, por_asamblea=3, n_dg=128, k_dg=8, n_min=1)
    h.observar(P[:3], np.array([0, 0, 1]))
    assert h.n_episodios() == 3 and len(h.indice) == 3
    # la misma entrada con la misma clase confirma y no duplica
    h.observar(P[:1], np.array([0]))
    assert h.confirmados == 1 and h.n_episodios() == 3
    # la misma entrada con otra clase refuta el episodio y guarda el nuevo
    h.observar(P[1:2], np.array([1]))
    assert h.refutados == 1
    a0 = next(a for a in h.asambleas if a.clase == 0)
    assert len(h.validos(a0)) == 1
    # lo que se genera son episodios reales (uint8 / 255) con su clase, nunca los refutados
    X, y = h.generar(50)
    reales = {(tuple(np.rint(P[i] * 255).astype(int)), c) for i, c in ((0, 0), (2, 1), (1, 1))}
    assert all((tuple(np.rint(x * 255).astype(int)), int(c)) in reales for x, c in zip(X, y))
    assert h.bytes_memoria() == h.n_episodios() * 44 + len(h.indice) * 16 + 8 * h.floats()


def test_hipocampo_episodico_reservorio_descarta_primero_lo_refutado():
    from bioelastic.dendritas.repaso import HipocampoEpisodico
    rng = np.random.default_rng(12)
    P = rng.random((10, 30))
    h = HipocampoEpisodico(30, semilla=0, por_asamblea=2, n_dg=256, k_dg=8, n_min=1)
    h.observar(P[:2], np.zeros(2, int))
    h.observar(P[:1], np.ones(1, int))          # refuta el primero
    a0 = next(a for a in h.asambleas if a.clase == 0)
    h.observar(P[2:3], np.zeros(1, int))        # entra en el lugar del refutado
    L = h.episodios[id(a0)]
    assert len(L) == 2 and not any(e.refutado for e in L)
    for i in range(3, 10):
        h.observar(P[i:i + 1], np.zeros(1, int))
    assert len(h.episodios[id(a0)]) == 2 and h.ofrecidos[id(a0)] == 10


def test_red_del_banco_con_sueno_de_episodios(monkeypatch):
    rng = np.random.default_rng(13)
    Xtr = (rng.random((2000, 784)) < 0.2).astype(np.float32)
    ytr = rng.integers(0, 10, 2000)
    Xte = (rng.random((300, 784)) < 0.2).astype(np.float32)
    yte = rng.integers(0, 10, 300)
    monkeypatch.setitem(X.BANCOS, "smnist_mir", dict(X.BANCOS["smnist_mir"], por_tarea=60, ocultas=(16, 16)))
    r = X.correr("smnist_mir", "h3c_lo_vm_se", {"eta": 0.1, "eps": 0.3, "theta_on": 0.01, "n_sonda": 20,
                                                "n_ausente": 20, "max_repasos": 100, "por_asamblea": 5,
                                                "n_dg": 128, "k_dg": 8},
                 0, "med", datos=(Xtr, ytr, Xte, yte))
    s = r["sueno"]
    assert s["episodios"] > 0 and s["bytes_memoria"] > s["episodios"] * 784 and s["sondas"] > 0


def test_cerebro_sueno_seguro_espera_energia_llena_y_duerme_en_ratos():
    c = _cerebro({"k": 2, "theta_on": 0.05, "n_sonda": 10, "n_ausente": 20, "max_repasos": 60, "chequeo": 20,
                  "repasos_por_paso": 10, "n_min": 5, "memoria": "episodica", "seguro": True, "bloque": 20,
                  "margen_fiel": 1e9, "n_dg": 128, "k_dg": 8}, semilla=1)
    assert c.seguro and c.bloque == 20 and c.sn.hip.__class__.__name__ == "HipocampoEpisodico"
    rng = np.random.default_rng(4)
    P = (rng.random((4, 20)) < 0.3).astype(float)
    for t in range(200):
        c.percibir(P[t % 4], np.zeros(2))
        c.resultado(t % 4, True, 0.5, E=0.5)
    c._alarma, c._repasos_alarma = True, 0
    v = c.sn.vig
    v.alarma = c.hip.maduras()
    for a in v.alarma:
        a.ref, a.e_sonda = 0.0, 1.0
    E_eq = c.g.E_eq
    # con hambre no duerme
    c.percibir(P[0], np.zeros(2))
    c.resultado(1, True, 0.5, E=0.3 * E_eq)
    assert c.pendientes == 0 and c.cuenta["pasos_dormido"] == 0
    # con la energía llena y la última anticipación errada, duerme un rato de a lo sumo `bloque` repasos
    c.balance = 0.0
    c.pred = np.array([0.97, 0.01, 0.01, 0.01])
    c.resultado(2, True, 0.0, E=1.2 * E_eq)
    assert c.cuenta["pasos_dormido"] == 1 and 0 < c.pendientes <= 10
    assert c.actuar(np.zeros(5), 1.0) == 0             # el acto de reposo (0 en W4)
    c.resultado(2, True, 0.0, E=1.2 * E_eq)
    assert c.pendientes == 0 and c.cuenta["repasos"] == 20 and c._repasos_alarma == 20


def test_reposo_del_cerebro_en_los_juegos():
    from bioelastic.mundo import breakout, montana, carro
    assert breakout.Interfaz.ACTO_REPOSO == 1 and montana.Interfaz.ACTO_REPOSO == montana.NADA
    assert not hasattr(carro.Interfaz, "ACTO_REPOSO")
    c = _cerebro({"k": 2, "theta_on": 0.05, "repasos_por_paso": 10, "memoria": "episodica", "n_dg": 64,
                  "k_dg": 4})
    c.accion_reposo = None
    c._a_prev = 3
    c.pendientes = 5
    assert c.actuar(np.zeros(5), 1.0) == 3


def test_criterios_del_sueno_de_episodios():
    cb = json.loads((RAIZ / "results/externo/criterios_etapa5_se.json").read_text())
    cw = json.loads((RAIZ / "results/mundo/criterios_necesidad_se.json").read_text())
    assert set(cb["sueno_fijo"]) <= set(X.CLAVES_SN) and cb["sueno_fijo"]["memoria"] == "episodica"
    assert cb["semillas_medicion"] == {"smnist_mir": list(range(50, 70)), "pmnist_agem": list(range(40, 50)),
                                      "pmnist_hlop": list(range(40, 50))}
    assert cb["calibracion"]["semillas"] == list(range(130, 140))
    assert cw["semillas_medicion"] == list(range(3900, 4172)) and cw["margenes"] == {"vida": 0.1, "anticipacion": 0.03}
    su = dict(cw["diseno"]["sueno"])
    assert su.pop("seguro") is True and su.pop("bloque") == 20 and su.pop("repasos_por_paso") == 10
    su.pop("theta_on")
    assert su == cb["sueno_fijo"]
