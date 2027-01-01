"""La vida entera en Rust (nucleo/tasas) contra la referencia en Python, bit a bit: cada mundo, con sueño y sin él, y cada pieza."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments"))
from bioelastic.mundo import acrobot, atrapar, carro, juegos, montana, nucleo, pong  # noqa: E402
from bioelastic.mundo.cerebro import DEFECTO_030, DEFECTO_040  # noqa: E402

try:
    nucleo.verificar()
except (nucleo.OrdenDistinto, RuntimeError, OSError) as e:
    pytest.skip(f"núcleo exacto no disponible: {e}", allow_module_level=True)

def _sueno():
    """Un sueño que llega pronto: con el del default una vida corta no alcanza a dormir."""
    from bioelastic.mundo.cerebro import SUENO_DEFECTO
    return {**SUENO_DEFECTO, "theta_on": 0.004, "n_sonda": 30, "n_ausente": 30, "max_repasos": 200}


MUNDOS = {"carro": (carro, "MundoCarro"), "montana": (montana, "MundoMontana"), "acrobot": (acrobot, "MundoAcrobot"), "atrapar": (atrapar, "MundoAtrapar")}


def _referencia(mundo, s, pasos, cer, cfg):
    pong.VERSIONES["_nucleo"] = {**pong.VERSIONES["default"], **cer}
    try:
        if mundo == "pong":
            ag, m = pong.AgentePong(cfg, s, "_nucleo"), pong.MundoPong(cfg, s)
        else:
            mod, clase = MUNDOS[mundo]
            ag, m = juegos.AgenteCerebro(mod.Interfaz(), s, "_nucleo"), getattr(mod, clase)(cfg, s)
    finally:
        del pong.VERSIONES["_nucleo"]
    reg, o = [], m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, float(ag.spikes), float(ag.sinapsis))
        reg.append((a, ag.spikes, ag.sinapsis, o.E, ag.red.valor))
    return ag.red, m, np.array(reg, float)


def _comparar(mundo, s, pasos, cer=None, cfg=None):
    cer = dict(cer or {})
    cfg = cfg or nucleo._mundo(mundo)[0]()
    red, m, reg = _referencia(mundo, s, pasos, cer, cfg)
    r = nucleo.vida(mundo, s, pasos, cerebro=cer, cfg=cfg, registrar=True, estado=True)
    assert np.array_equal(reg, np.array(r["registro"], float))
    e = r["estado"]
    for l in range(1, red.red.L + 1):
        assert np.array_equal(red.red.W[l].ravel(), np.array(e["W"][l - 1], np.float32))
        assert np.array_equal(red.red.b[l], np.array(e["b"][l - 1], np.float32))
        if red.vm is not None and l in red.vm.circ:
            assert np.array_equal(red.vm.circ[l].H.ravel(), np.array(e["H"][l - 1], np.float32))
    assert np.array_equal(red.W_a.w.ravel(), e["W_a"]) and np.array_equal(red.W_a.eleg.ravel(), e["eleg_a"])
    assert {k: float(v) for k, v in red.cuenta.items() if k in r["cuenta"]} == {k: r["cuenta"][k] for k in red.cuenta if k in r["cuenta"]}
    return red, m, r


@pytest.mark.parametrize("mundo", ("pong", "carro", "montana", "acrobot", "atrapar"))
def test_cada_mundo_con_el_default(mundo):
    _, m, r = _comparar(mundo, 11, 2500)
    if mundo != "pong":
        assert [list(e) for e in m.episodios] == [list(e) for e in r["episodios"]] and r["gasto"] == m.gasto


@pytest.mark.parametrize("mundo, semilla, seguro, base", (("pong", 7, True, DEFECTO_030), ("carro", 3, False, {})))
def test_dormir(mundo, semilla, seguro, base):
    # con el default 0.4.0, Pong no llega a dormir en una vida tan corta
    red, _, r = _comparar(mundo, semilla, 5000, {**base, "sueno": {**_sueno(), "seguro": seguro}})
    assert red.cuenta["repasos"] > 0 and r["sueno"]["repasos"] == red.cuenta["repasos"]


def test_pong_que_evoluciona():
    """El mundo cambia de nivel: se pone el dominio al alcance de una vida corta."""
    cfg = pong.ConfigPong(evolucion_desde=1, dominio_llegadas=5, dominio_tasa=0.2)
    _, m, r = _comparar("pong", 5, 3000, cfg=cfg)
    assert r["nivel_final"] == m.nivel > 0 and [tuple(c) for c in m.cambios] == r["cambios"]


PIEZAS = {
    "explorar": {"explorar": 500.0, "silencio": True, "sustento": True},
    "suficiencia": {"suficiencia": True},
    "ramas": {"suficiencia": True, "ramas": {"maximo": 4, "donde": "accion", "reconoce": "previo"}},
    "ramas_ver": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver"}, "sueno": None},
    "ramas_ver_directa": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True}, "sueno": None},
    **{f"ramas_ver_{o}": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "orden": o}, "sueno": None} for o in ("mano", "azar")},
    "ramas_ver_contrasta": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True}, "sueno": None},
    "ramas_contrasta_sobre_04": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True}, "sueno": None,
                                 "explorar": 1000.0, "silencio": True, "sustento": True, "retro": 0.0, "eta": 0.1, "soltar": 0.01},
    "ramas_vuelve": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True, "vuelve": True}, "sueno": None},
    "ramas_mejora": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "practica": True, "directa": True, "contrasta": True, "vuelve": True, "mejora": True}, "sueno": None},
    "ramas_ver_explorar": {"suficiencia": True, "ramas": {"maximo": 8, "reconoce": "ver", "desmiente": True}, "sueno": None,
                           "explorar": 500.0, "silencio": True, "sustento": True},
    "sin_varias": {"sin": ("reactivacion", "rafaga", "sesgos")},
    "tres_ocultas": {"ocultas": (16, 24, 40), "sueno": None},
    "sin_modos": {"modos": 0.0, "sueno": None},
    "pocos_modos": {"modos_tope": 5},
    "horizonte_y_rastro": {"horizonte": 1.0, "consecuencia": True, "rastro": 10.0},
    "suerte_media_y_rastro_malo": {"horizonte": 1.0, "suerte": True, "media": True, "rastro": 10.0, "rastro_malo": True, "recorte": 20.0},
}


CONJUNTA = {"logro": {"contra": 2.0}, "horizonte": 1.0, "consecuencia": True, "rastro": 10.0, "pulso": 0.2, "pulso_por": "rama"}


@pytest.mark.parametrize("mundo, semilla, pasos", (("carro", 21, 2500), ("atrapar", 21, 2500), ("acrobot", 21, 2500), ("montana", 61002, 5000), ("pong", 21, 2500)))
def test_las_piezas_de_la_conjunta_a_la_vez(mundo, semilla, pasos):
    """El premio por el resultado, el horizonte, el repaso hacia atrás y el azar que baja, sobre el default."""
    red, _, _ = _comparar(mundo, semilla, pasos, CONJUNTA)
    assert red.gamma != 0.97 or mundo not in ("montana", "carro")


@pytest.mark.parametrize("por", ("rama", "sabe"))
def test_el_azar_que_baja_con_la_cuenta_de_cada_rama(por, monkeypatch):
    """La vida de dos desafíos y una visita abre ramas, vuelve y empieza copias nuevas."""
    X = pytest.importorskip("exp_desafios")
    C = copy.deepcopy(X.criterios())
    C["guiones"]["corta"] = {"fases": ["carro", "bajo"], "visitas": {"de": ["carro", "bajo"], "rondas": 1, "pasos": 600}, "examen": 200}
    for d in C["desafios"].values():
        if "tope" in d:
            d["tope"], d["quedarse"] = 6000, 500
    monkeypatch.setitem(X.CONDICIONES, "_por", {**CONJUNTA, "pulso_por": por})
    a = X.vivir("corta", "_por", 5, C)
    assert any(q == "aprende" for _, q, _ in a["ramas"])
    _iguales(a, X.vivir_nucleo("corta", "_por", 5, C))


@pytest.mark.parametrize("pieza", PIEZAS)
def test_cada_pieza(pieza):
    _comparar("carro", 21, 2500, PIEZAS[pieza])


def test_el_repaso_del_camino_al_llegar():
    """En MountainCar, hasta pasar la primera cima: el horizonte se alarga y el camino se repasa hacia atrás."""
    red, _, _ = _comparar("montana", 61002, 5000, PIEZAS["horizonte_y_rastro"])
    assert red.cuenta["repasos_camino"] > 0 and 0.97 < red.gamma <= 0.999


def test_montana_lenta():
    from bioelastic.mundo.montana import AgenteBombeo, ConfigMontana, MundoMontana
    _comparar("montana", 11, 2500, cfg=ConfigMontana(lentitud=4))
    largos = {}
    for k in (1, 4):
        m, a = MundoMontana(ConfigMontana(lentitud=k), 3), AgenteBombeo()
        o = m.observar()
        while len(m.episodios) < 3:
            o = m.paso(a.paso(o))
        assert all(e[4] for e in m.episodios)
        largos[k] = sum(e[3] for e in m.episodios)
    assert 3.5 < largos[4] / largos[1] < 4.5


def test_explorar_azar(monkeypatch):
    """El control de la dirección del sesgo de explorar (`sus_azar` de exp_progreso): el mismo delta, de otro momento."""
    from collections import deque

    from bioelastic.mundo.cerebro import CerebroTasas
    azar, cola, base = np.random.default_rng(77), deque(maxlen=1000), CerebroTasas.aprender

    def aprender(self, delta, ganancia):
        cola.append(self.delta_u)
        self.delta_u = cola[int(azar.integers(len(cola)))]
        base(self, delta, ganancia)
    monkeypatch.setattr(CerebroTasas, "aprender", aprender)
    cer = {"explorar": 1000.0, "silencio": True, "sustento": True}
    _, _, reg = _referencia("montana", 7, 2500, cer, montana.ConfigMontana())
    r = nucleo.vida("montana", 7, 2500, cerebro=cer, registrar=True, explorar_azar=77)
    assert np.array_equal(reg, np.array(r["registro"], float))


def test_corteza_profunda():
    if "profundidad" not in nucleo._DEFECTO:
        pytest.skip("cerebro.py sin profundidad")
    _comparar("carro", 9, 2500, {**DEFECTO_040, "profundidad": {"siguiente": 0.3, "olvido": 1e-4, "azar": 0.5}, "ocultas": (20, 20, 20)})     # sin ramas


def test_buscar_en_dos_dimensiones():
    from bioelastic.mundo import buscar
    s, pasos = 11, 6000
    r = nucleo.vida("buscar", s, pasos, registrar=True)
    ag, m, reg = juegos.AgenteCerebro(buscar.Interfaz, s), buscar.MundoBuscar(s), []
    o = m.observar()
    for _ in range(pasos):
        a = ag.paso(o)
        o = m.paso(a, ag.spikes, ag.sinapsis)
        reg.append((a, ag.spikes, ag.sinapsis, o.E, ag.red.valor))
    assert np.array_equal(np.array(reg, float), np.array(r["registro"], float))
    assert [t for t, _ in m.intentos] == [e[1] for e in r["episodios"]] and [x for _, x in m.intentos] == [int(e[2] > 0) for e in r["episodios"]]


def test_breakout_de_minatar(monkeypatch):
    pytest.importorskip("minatar")
    from bioelastic.mundo import breakout
    monkeypatch.setitem(MUNDOS, "breakout", (breakout, "MundoBreakout"))
    _, m, r = _comparar("breakout", 11, 6000)
    assert [e[:5] for e in m.episodios] == [list(e) for e in r["episodios"]] and r["gasto"] == m.gasto


def test_lo_que_no_esta_da_un_error_claro():
    with pytest.raises(nucleo.SinNucleo):
        nucleo.pedido("carro", 1, 10, cerebro={"curiosidad": 0.1})
    with pytest.raises(TypeError):
        nucleo.pedido("carro", 1, 10, cerebro={"no_existe": 1})


def test_otro_orden_de_sumas_da_un_error_claro():
    r = subprocess.run([sys.executable, "-c", "from bioelastic.mundo import nucleo\ntry: nucleo.vida('carro', 1, 10)\nexcept nucleo.OrdenDistinto: print('bien')"],
                       cwd=RAIZ, env={**os.environ, "OPENBLAS_CORETYPE": "Nehalem"}, capture_output=True, text=True, timeout=300)
    assert r.stdout.strip() == "bien", r.stderr


def test_varias_vidas_a_la_vez_dan_lo_mismo():
    P = [nucleo.pedido("carro", s, 1500) for s in range(4)]
    assert nucleo.vidas(P, hilos=1) == nucleo.vidas(P, hilos=2)


def test_casi_no_reserva_memoria_por_paso():
    """Lo único que reserva al vivir es lo que se guarda: episodios del juego y recuerdos del hipocampo."""
    L = nucleo.biblioteca()

    def reservas(pasos):
        a = L.tasas_reservas()
        nucleo.vida("montana", 3, pasos)
        return L.tasas_reservas() - a
    reservas(500)
    assert (reservas(12_000) - reservas(2_000)) / 10_000 < 0.05


# ---------------------------------------------------------------------- las vidas de los bancos
FUERA = {"segundos", "codigo", "motor", "cpu_s", "pasos_por_segundo", "cambio_sinaptico_por_muestra", "cambio_sinaptico_al_dormir"}


def _distinto(a, b, donde=""):
    """El primer lugar en que b no es a, o None. b puede traer cuentas de más."""
    if isinstance(a, dict):
        for k in a.keys() - FUERA:
            if k not in b:
                return f"{donde}/{k} falta"
            if d := _distinto(a[k], b[k], f"{donde}/{k}"):
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{donde}: largos {len(a)} y {len(b)}"
        return next((d for i, (x, y) in enumerate(zip(a, b)) if (d := _distinto(x, y, f"{donde}[{i}]"))), None)
    return None if a == b else f"{donde}: {a} y {b}"


def _iguales(a, b):
    a, b = (json.loads(json.dumps(x, default=float)) for x in (a, b))
    assert _distinto(a, b) is None


def test_una_vida_de_desafios(monkeypatch):
    X = pytest.importorskip("exp_desafios")
    C = copy.deepcopy(X.criterios())
    C["guiones"]["corta"] = {"fases": ["carro", "bajo"], "visitas": {"de": ["carro", "bajo"], "rondas": 1, "pasos": 600}, "examen": 200}
    for d in C["desafios"].values():
        if "tope" in d:
            d["tope"], d["quedarse"] = 2500, 500
    cond = next(c for c in ("suf_acc_rec_pra", "suf_acc_rec", "suf_acc") if c in X.CONDICIONES)
    _iguales(X.vivir("corta", cond, 5, C), X.vivir_nucleo("corta", cond, 5, C))


def test_una_vida_de_w4(monkeypatch):
    XN, EX = pytest.importorskip("exp_necesidad"), pytest.importorskip("examen")
    d = EX.condicion_w4({"cerebro": {}}, "_nucleo")
    d["horizonte"] = 3000
    monkeypatch.setenv("BIOELASTIC_NUCLEO", "0")
    a = XN.vida("_nucleo", 5, d)
    monkeypatch.setenv("BIOELASTIC_NUCLEO", "1")
    _iguales(a, XN.vida("_nucleo", 5, d))


def test_w4_con_las_piezas_de_la_conjunta(monkeypatch):
    """El repaso hacia atrás gasta spikes con decimales y W4 los cobra enteros: en 60 pasos la semilla 90100 ya repasó uno."""
    XN, EX = pytest.importorskip("exp_necesidad"), pytest.importorskip("examen")
    d = EX.condicion_w4({"cerebro": CONJUNTA}, "_nucleo")
    d["horizonte"] = 3000
    r = []
    for motor in "01":
        monkeypatch.setenv("BIOELASTIC_NUCLEO", motor)
        r.append(XN.vida("_nucleo", 90100, d))
    _iguales(*r)


def test_una_cadena_de_llegadas():
    T = pytest.importorskip("exp_transferencia")
    C = copy.deepcopy(T.criterios())
    C["examen"] = 200
    for d in C["desafios"].values():
        if "tope" in d:
            d["tope"], d["quedarse"] = 1200, min(d.get("quedarse", 0), 300)
    cond = next(iter(C["condiciones"])) if "condiciones" in C else "default"
    ojo = next(iter(C["llegadas"]))
    _iguales(T.una(cond, ojo, 3, C), T.una_nucleo(cond, ojo, 3, C))


def test_copiar_un_hipocampo_conserva_sus_episodios():
    """Están guardados por el id de su asamblea, y la copia tiene otras."""
    from bioelastic.dendritas.repaso import HipocampoEpisodico
    h, r = HipocampoEpisodico(12, 3), np.random.default_rng(0)
    for _ in range(40):
        h.observar(r.random((1, 12)), np.array([r.integers(3)]))
    q = copy.deepcopy(h)
    assert q.n_episodios() == h.n_episodios() > 0
    assert [len(q.validos(a)) for a in q.asambleas] == [len(h.validos(a)) for a in h.asambleas]


def test_el_peso_del_marco_se_reparte_entre_los_ejes():
    """Con un eje, o sin ejes, la red es la de siempre, bit a bit; con dos, cada uno pesa la mitad. Lo que se pide a mano no se toca."""
    from bioelastic.mundo.cerebro import MARCO, resolver
    uno, dos = ((0, 2),), ((1, 2), (3, 4))
    assert resolver({"marco_ejes": uno})["marco"] == MARCO and resolver({})["marco"] == 0.0
    assert resolver({"marco_ejes": dos})["marco"] == MARCO / 2 and resolver({"marco": 6.0, "marco_ejes": dos})["marco"] == 6.0
    igual = lambda f, a, b: f(a) == f(b)  # noqa: E731
    for m in ("atrapar", "pong"):
        assert igual(lambda k: nucleo.vida(m, 5, 4000, cerebro=k, registrar=True)["registro"], {}, {"marco": 6.0, "marco_ejes": uno})  # noqa: B023
    G = [dict(juego="atrapar", pasos=1500, nombre="atrapar"), dict(juego="pong", pasos=1500, nombre="pong")]
    D = {g["nombre"]: g for g in G}
    assert igual(lambda k: nucleo.vidas_desafios([nucleo.pedido_desafios(G, 2, D, 5, cerebro=k)])[0], {}, {"marco": 6.0, "marco_ejes": uno})
    assert igual(lambda k: nucleo.vida("buscar", 5, 3000, cerebro=k)["episodios"], {}, {"marco": 3.0, "marco_ejes": dos})


def test_las_capas_grandes_dan_lo_mismo_salvo_el_redondeo():
    """Más allá de los bloques de OpenBLAS el orden de las sumas ya no es el de NumPy (blas.rs): los productos coinciden con tolerancia, y el comienzo de una vida también."""
    L, rng = nucleo.biblioteca(), np.random.default_rng(3)
    for m, n in ((130, 513), (700, 2101), (9, 4500)):
        A, x, z = rng.standard_normal((m, n)), rng.standard_normal(n), rng.standard_normal(m)
        Af, B = A.astype(np.float32), rng.standard_normal((n, 340)).astype(np.float32)
        for f, op, t, a, b, da in ((L.prueba_f64, 0, (m, n), A, x, A @ x), (L.prueba_f64, 1, (m, n), A, z, z @ A),
                                   (L.prueba_f32, 0, (m, n, 0), Af, x.astype(np.float32), Af @ x.astype(np.float32)), (L.prueba_f32, 2, (m, 340, n), Af, B, Af @ B)):
            c = np.zeros_like(da)
            f(op, *t, a.ctypes.data, b.ctypes.data, c.ctypes.data)
            assert np.abs(c - da).max() < (1e-12 if c.dtype == np.float64 else 1e-4) * np.sqrt(n)
    cer, cfg = {"ocultas": (600, 600)}, nucleo._mundo("carro")[0]()
    _, _, reg = _referencia("carro", 11, 150, cer, cfg)
    r = np.array(nucleo.vida("carro", 11, 150, cerebro=cer, cfg=cfg, registrar=True)["registro"], float)
    assert np.array_equal(reg[:, 0], r[:, 0]) and np.allclose(reg[:, 4], r[:, 4], atol=1e-4)
