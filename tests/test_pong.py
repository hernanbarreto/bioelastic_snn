"""Mundo Pong y su interfaz con el cerebro (README 6.19)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from bioelastic.mundo.cerebro import CerebroTasas
from bioelastic.mundo.pong import (BAJAR, N_ENTRADA, N_SENTIDOS, N_SITIOS, QUIETO, SUBIR, VERSIONES, AgenteAzar,
                                   AgenteInterceptor, AgentePong, AgenteSeguidor, ConfigPong, MundoPong, ObsPong,
                                   codificar, jugar, llegada, metricas, recortar, simbolo, sitio, tasa)
from bioelastic.mundo.pong_rl import MLP, AgenteA2C, AgenteDQN, AgentePPO

CFG = ConfigPong()


def test_pelota_queda_en_la_arena_y_conserva_la_rapidez():
    m = MundoPong(CFG, 3)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        o = m.paso(int(rng.integers(3)))
        if o.bola:
            assert CFG.radio - 1e-9 <= o.by <= CFG.alto - CFG.radio + 1e-9
            assert 0 <= o.bx <= CFG.ancho
            assert abs(np.hypot(o.vx, o.vy) - CFG.v_pelota) < 1e-9
        h = CFG.paleta / 2
        assert h - 1e-9 <= o.py <= CFG.alto - h + 1e-9


def test_golpe_refleja_y_error_abre_la_pausa():
    m = MundoPong(CFG, 0)
    # pelota a punto de llegar, alineada con la paleta: golpe
    m.bx, m.by, m.vx, m.vy, m.py = CFG.ancho - CFG.radio - 0.5, 20.0, 1.0, 0.0, 20.0
    E0 = m.E
    o = m.paso(QUIETO)
    assert o.golpe and not o.error and o.vx < 0
    assert m.rallies[-1][2] == 1
    assert o.E == pytest.approx(min(E0 - CFG.basal + CFG.pago_golpe, CFG.E_max))
    # pelota a punto de llegar, lejos de la paleta: error, pausa y nuevo saque
    m.bx, m.by, m.vx, m.vy, m.py = CFG.ancho - CFG.radio - 0.5, 5.0, 1.0, 0.0, 30.0
    E1 = m.E
    o = m.paso(QUIETO)
    assert o.error and not o.bola
    assert o.E == pytest.approx(E1 - CFG.basal - CFG.costo_error)
    assert m.rallies[-1][3]
    n = len(m.rallies)
    for _ in range(CFG.pausa - 1):
        assert not m.paso(QUIETO).bola
    assert m.paso(QUIETO).bola and len(m.rallies) == n + 1


def test_energia_tope_deuda_y_muerte():
    m = MundoPong(CFG, 1)
    m.E = CFG.E_max
    m.bx, m.by, m.vx, m.vy, m.py = CFG.ancho - CFG.radio - 0.5, 20.0, 1.0, 0.0, 20.0
    assert m.paso(QUIETO).E == CFG.E_max              # la reserva llena no crece
    m.E = 0.01
    m.bx, m.by, m.vx, m.vy, m.py = CFG.ancho - CFG.radio - 0.5, 5.0, 1.0, 0.0, 30.0
    o = m.paso(QUIETO)
    assert o.E < 0 and m.vivo                         # sin muerte: deuda
    c2 = replace(CFG, muerte=True)
    m2 = MundoPong(c2, 1)
    m2.E = 0.01
    m2.bx, m2.by, m2.vx, m2.vy, m2.py = c2.ancho - c2.radio - 0.5, 5.0, 1.0, 0.0, 30.0
    m2.paso(QUIETO)
    assert not m2.vivo
    r = jugar(AgenteAzar(c2, 5), c2, 5, 20000)
    assert not r["vivo"] and r["pasos"] < 20000


def test_codificacion_de_dishbrain():
    o = ObsPong(True, 30.0, 22.0, 1.0, 0.0, 20.0, False, False, 0.5)
    s = sitio(o, CFG)
    assert s == 4                                      # apenas arriba del centro de la paleta
    assert simbolo(s) == 2
    assert tasa(o, CFG) == pytest.approx(0.1 + 0.9 * 30 / 40)
    assert sitio(o._replace(by=0.0, py=40.0), CFG) == 0
    assert sitio(o._replace(by=40.0, py=0.0), CFG) == N_SITIOS - 1
    assert sitio(o._replace(bola=False), CFG) == -1
    prev = np.zeros(N_SITIOS)
    prev[2] = 0.5
    x = codificar(o, CFG, prev, SUBIR, 0.3)
    assert x.shape == (N_ENTRADA,)
    assert x[4] == pytest.approx(tasa(o, CFG)) and x[:N_SITIOS].sum() == pytest.approx(tasa(o, CFG))
    assert x[N_SITIOS + 2] == 0.5
    assert x[2 * N_SITIOS + SUBIR] == 1.0 and x[2 * N_SITIOS:N_SENTIDOS].sum() == 1.0
    assert x[N_SENTIDOS] == 0.3 and x[-1] == 1.0
    # sin pelota, la corriente sensorial de este paso queda en silencio
    assert codificar(o._replace(bola=False), CFG, prev, BAJAR, 0.0)[:N_SITIOS].sum() == 0


def test_llegada_por_el_metodo_de_las_imagenes():
    """La altura de llegada predicha desplegando los rebotes es la que la pelota alcanza al llegar a la
    línea de la paleta (con la paleta fuera del camino)."""
    c = replace(CFG, paleta=2.0)
    for s in range(30):
        m = MundoPong(c, s)
        o = m.observar()
        pred = llegada(o, c)
        m.py = 1.0 if pred > 20 else 39.0
        prev = o
        for _ in range(400):
            o = m.paso(QUIETO)
            if o.error or o.golpe:
                break
            prev = o
        # la llegada ocurre entre el último paso antes de la línea y el siguiente
        frac = (c.ancho - c.radio - prev.bx) / prev.vx
        y = prev.by + prev.vy * frac
        if y < c.radio:
            y = 2 * c.radio - y
        elif y > c.alto - c.radio:
            y = 2 * (c.alto - c.radio) - y
        assert y == pytest.approx(pred, abs=1e-6)


def test_controles_calibrados():
    """El azar queda cerca del control in silico de DishBrain (largo medio 0.81 a 0.83); el seguidor y
    el interceptor no erran con la paleta tan rápida como la pelota."""
    q, largo = [], []
    for s in range(100, 110):
        m = metricas(jugar(AgenteAzar(CFG, s), CFG, s, 10000))["total"]
        q.append(m["tasa_golpe"])
        largo.append(m["largo_medio"])
        assert 50 <= m["peloteos"] <= 90
    assert 0.38 < np.mean(q) < 0.5
    assert 0.65 < np.mean(largo) < 0.95
    for A in (AgenteSeguidor, AgenteInterceptor):
        m = metricas(jugar(A(CFG, 0), CFG, 100, 5000))["total"]
        assert m["errores"] == 0 and m["golpes"] > 40


def test_metricas_por_ventana_y_recorte():
    r = jugar(AgenteAzar(CFG, 7), CFG, 7, 12000)
    m = metricas(r)
    ev = np.array(r["eventos"])
    assert m["total"]["golpes"] == int((ev[:, 1] == 1).sum())
    assert m["primera"]["golpes"] + m["resto"]["golpes"] == m["total"]["golpes"]
    assert m["total"]["largo_medio"] == pytest.approx(m["total"]["golpes"] / m["total"]["errores"])
    # los primeros T pasos de una vida son una sesión de T pasos
    a = metricas(recortar(r, 8000))
    b = metricas(jugar(AgenteAzar(CFG, 7), CFG, 7, 8000))
    for w in ("primera", "resto", "total"):
        for k in ("golpes", "errores", "peloteos", "aces", "largos"):
            assert a[w][k] == pytest.approx(b[w][k], nan_ok=True)


def test_grabar_no_cambia_la_sesion():
    a = jugar(AgentePong(CFG, 3, "h3c_sin_modos"), CFG, 3, 1500)
    b = jugar(AgentePong(CFG, 3, "h3c_sin_modos"), CFG, 3, 1500, grabar=[(0, 100), (1000, 1200)])
    assert a["eventos"] == b["eventos"] and a["E_final"] == b["E_final"]
    g = b["grabacion"]
    assert len(g[0]["cuadros"]) == 100 and len(g[1]["cuadros"]) == 200
    assert g[1]["cuadros"][0][0] == 1001


@pytest.mark.parametrize("version", list(VERSIONES))
def test_interfaz_usa_el_cerebro_tal_como_esta(version):
    """Pong mide la red tal como está: el cerebro es CerebroTasas con sus defaults salvo lo que define
    cada versión pasada, 3 actos, y la corriente sensorial como sentidos."""
    ag = AgentePong(CFG, 11, version)
    red = ag.red
    assert type(red) is CerebroTasas
    assert red.n_acciones == 3 and len(red.sentidos) == N_SENTIDOS
    esperado = {"default": ("logodds", True, 0.1, "completa"), "v060": ("logodds", True, 0.1, "completa"), "v050": ("logodds", True, 0.1, "completa"), "v040": ("logodds", True, 0.1, "completa"), "v030": ("logodds", True, 0.3, "completa"),
                "sin_sueno": ("logodds", True, 0.3, "completa"),
                "logodds_sin_modos": ("logodds", False, 0.1, "completa"),
                "h3c_sin_modos": ("h3c", False, 0.1, "completa"), "reservorio": ("logodds", True, 0.3, "reservorio"),
                "actor_directo": ("logodds", True, 0.3, "completa")}
    sal, modos, eta, plast = esperado[version]
    assert red.red.salida == sal and (red.vm is not None) == modos and red.red.eta == pytest.approx(eta)
    assert red.plasticidad == plast and red.compuerta == "alostatica_informacion" and red.periodo_critico == 4000
    assert red.escala_rasgos == (0.0 if version == "actor_directo" else 1.0)
    assert (red.sn is not None) == (version in ("default", "v060", "v050", "v040", "v030"))
    assert (red.prof is not None) == (red.w_exp > 0) == (version in ("default", "v060", "v050", "v040"))
    assert (red.ram is not None) == (red.ejes is not None) == (red.rho > 0) == red.goteo == (version in ("default", "v060", "v050"))
    assert (red.rastro > 0) == (red.horizonte > 0) == red.consecuencia == (version in ("default", "v060")) and ag.logro is None and red.pulso == 1.0
    r = jugar(ag, CFG, 11, 600)
    assert r["spikes_por_paso"] > 0 and red.cuenta["eventos"] > 0
    assert len(r["eventos"]) > 0


def test_mlp_gradiente():
    rng = np.random.default_rng(0)
    net = MLP(5, 7, 3, rng, lr=0.0)
    X = rng.normal(size=(4, 5))
    Y, cache = net.forward(X)
    dY = rng.normal(size=Y.shape)
    # gradiente analítico de sum(Y * dY) respecto de W1[0, 0], comparado con diferencias finitas
    X_, z, h = cache
    gW1 = X_.T @ ((dY @ net.W2.T) * (z > 0))
    eps = 1e-6
    net.W1[0, 0] += eps
    f1 = float((net.forward(X)[0] * dY).sum())
    net.W1[0, 0] -= 2 * eps
    f0 = float((net.forward(X)[0] * dY).sum())
    net.W1[0, 0] += eps
    assert (f1 - f0) / (2 * eps) == pytest.approx(gW1[0, 0], rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("cls", [AgenteDQN, AgenteA2C, AgentePPO])
def test_rl_juega_y_aprende_algo(cls):
    kw = {AgenteDQN: dict(lr=3e-4, eps_pasos=2000), AgenteA2C: dict(lr=1e-2),
          AgentePPO: dict(lr=1e-3, horizonte=128, minilote=32, epocas=10)}[cls]
    qs = []
    for s in (100, 101):
        m = metricas(jugar(cls(CFG, s, **kw), CFG, s, 12000), corte=0.5)
        qs.append(m["resto"]["tasa_golpe"])
    assert np.mean(qs) > 0.5               # el azar queda en 0.44


def test_mundo_que_evoluciona():
    """Desde evolucion_desde, un bloque de 40 llegadas con 90 % de golpes sube un nivel: la pelota se
    acelera y la paleta se achica. Antes de ese paso la vida es idéntica a la de dificultad fija."""
    c = replace(CFG, evolucion_desde=3000)
    a = jugar(AgenteInterceptor(c, 0), c, 5, 3000)
    b = jugar(AgenteInterceptor(CFG, 0), CFG, 5, 3000)
    assert a["eventos"] == b["eventos"]
    r = jugar(AgenteInterceptor(c, 0), c, 5, 40000, grabar_niveles=50)
    assert r["nivel_final"] >= 5 and all(t > 3000 for t, _ in r["cambios"])
    m = MundoPong(c, 0)
    v, L = m.parametros_nivel(4)
    assert v == pytest.approx(1.6) and L == pytest.approx(15 - 2.4)
    assert m.parametros_nivel(30)[1] == c.paleta_min
    e = r["escalones"][0]
    assert len(e["antes"]) == 50 and len(e["despues"]) == 50 and e["despues"][0][8] == 1
    assert e["despues"][0][9] == pytest.approx(m.parametros_nivel(1)[1])
    assert 36 <= e["bloque"][0] <= 40 and e["bloque"][1] == 40
    assert len(r["bloques_subida"]) == len(r["cambios"])
    # el azar no domina ni el primer nivel
    assert jugar(AgenteAzar(c, 1), c, 1, 20000)["nivel_final"] == 0


def test_codigo_mas_fino_y_paleta_absoluta():
    """Variante diagnóstica de la maestría: más sitios y la altura absoluta de la paleta. Con 8 sitios y
    sin paleta, la entrada es la de DishBrain."""
    from bioelastic.mundo.pong import AgenteSeguidorCodificado, n_entrada, n_sentidos
    assert n_sentidos(CFG) == N_SENTIDOS and n_entrada(CFG) == N_ENTRADA
    c = replace(CFG, sitios=32, sitios_paleta=32)
    assert n_sentidos(c) == 2 * 32 + 3 + 32
    o = ObsPong(True, 30.0, 22.0, 1.0, 0.0, 20.0, False, False, 0.5)
    assert sitio(o, c) == 17 and simbolo(17, 32) == 2 and simbolo(4) == 2
    x = codificar(o, c, np.zeros(32), BAJAR, 0.0)
    assert x.shape == (n_entrada(c),) and x[2 * 32 + 3 + 16] == 1.0
    ag = AgentePong(c, 2, "default")
    assert len(ag.red.sentidos) == n_sentidos(c)
    jugar(ag, c, 2, 300)
    # el seguidor que ve solo el código de 8 sitios no erra en el nivel 0
    m = metricas(jugar(AgenteSeguidorCodificado(CFG, 0), CFG, 100, 5000))["total"]
    assert m["errores"] == 0
