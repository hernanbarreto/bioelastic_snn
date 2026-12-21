"""Tests del mundo digital, las variables vitales, las señales internas y la evolución
(paquete bioelastic.mundo)."""
import ast
import builtins
import gc
import os
import pathlib
import socket
import subprocess
import time

import numpy as np
import pytest

from bioelastic.mundo import (Agente, ConductaInvalida, EscrituraProhibida, Genoma, Mundo, Salida, Vitales,
                              config)
from bioelastic.mundo.vitales import impulso

PAQUETE = pathlib.Path(__file__).resolve().parents[1] / "bioelastic" / "mundo"


def _mundo(semilla=0, n=1, **kw):
    m = Mundo(config(**kw), semilla=semilla)
    ids = [m.agregar_agente(Agente(semilla=semilla * 100 + k)) for k in range(n)]
    return m, ids


class _Fija:
    """Mente mínima de prueba: repite siempre el mismo acto."""

    def __init__(self, accion=0, respuesta=0):
        self.a, self.r = accion, respuesta

    def paso(self, o):
        return Salida(self.a, self.r, 0, 0)


# ---------------------------------------------------------------- fase 1: mundo y recursos vitales
def test_determinismo_por_semilla():
    def corrida(s):
        m, ids = _mundo(s, n=2, p_amenaza=0.02)
        for _ in range(300):
            m.paso()
        vit = [(a.vit.E, a.vit.C, len(a.vit.memoria), a.fuente) for a in m.agentes.values()]
        return m.eventos, vit, m.stock.tolist()
    a, b, c = corrida(3), corrida(3), corrida(4)
    assert a == b
    assert a != c


def test_conservacion_de_energia_en_cada_paso():
    """Agentes + fuentes + parásitos + disipada == entrada, con todo lo que mueve energía:
    apuestas correctas e incorrectas, liquidación demorada, gasto de cómputo y de actos, memoria,
    corrupción y su reparación, pérdidas, cambio de reglas, parásitos que roban y se reproducen,
    nacimientos y muertes."""
    cfg = config(parasitos=True, reproduccion=True, tasa_cambio=0.01, p_regen=0.3, n_max_agentes=6,
                 E0=0.8, par_umbral_repro=1.05, par_robo=0.05)
    m = Mundo(cfg, semilla=1, fabrica=lambda g, s: Agente(g, semilla=s))
    g = Genoma.defecto().con(umbral_repro=0.6)
    for k in range(4):
        m.agregar_agente(Agente(g, semilla=k), genoma=g)

    class Apostador:                     # apuesta siempre (correcta o no) en la fuente 0
        def paso(self, o):
            return Salida(m.cfg.K + 1, int(np.argmax(o.simbolo)), 0, 0)
    m.agregar_agente(Apostador(), fuente=0)
    for t in range(800):
        if t % 50 == 0 and m.agentes:
            i = min(m.agentes)
            m.choque(i, 0.05)
            m.envenenar(i, 0.1)
        m.paso()
        assert abs(m.balance()) < 1e-9, (t, m.balance())
    tipos = {e[1] for e in m.eventos}
    assert "apuesta" in tipos and "nacimiento" in tipos
    assert m.cambios > 0


def test_los_recursos_no_se_escriben_desde_afuera():
    m, (i,) = _mundo()
    v = m.agentes[i].vit
    with pytest.raises(EscrituraProhibida):
        v.E = 1.0
    with pytest.raises(EscrituraProhibida):
        with v.escritura(object()):
            pass
    o = m.observar(i)
    with pytest.raises((AttributeError, TypeError)):
        o.intero.E = 1.0          # NamedTuple inmutable
    with pytest.raises(ValueError):
        o.ofertas[0] = 1.0        # arreglo de sólo lectura


def test_la_red_no_alcanza_al_mundo_ni_a_sus_recursos():
    """Por construcción: desde el agente no hay ningún camino de referencias hasta el mundo, sus
    recursos vitales, la memoria explícita o la llave de escritura."""
    m, (i,) = _mundo(n=1)
    for _ in range(80):
        m.paso()
    a = m.agentes[i]
    prohibidos = {id(m), id(m._llave), id(a.vit), id(a.vit.memoria), id(m.agentes), id(m.rng)}
    vistos, pila = set(), [a.mente]
    while pila:
        x = pila.pop()
        if id(x) in vistos:
            continue
        vistos.add(id(x))
        assert id(x) not in prohibidos, type(x)
        assert not isinstance(x, (Mundo, Vitales))
        if isinstance(x, type) or type(x).__name__ in ("module", "function", "builtin_function_or_method"):
            continue
        pila.extend(gc.get_referents(x))


_PERMITIDOS = {"__future__", "numpy", "dataclasses", "typing", "contextlib"}
_PROHIBIDOS = {"open", "eval", "exec", "compile", "__import__", "input", "print", "breakpoint", "globals"}


@pytest.mark.parametrize("archivo", ["agente.py", "aprendiz.py", "senales.py", "genoma.py", "vitales.py",
                                     "mundo.py"])
def test_sin_canales_externos_estatico(archivo):
    arbol = ast.parse((PAQUETE / archivo).read_text())
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for a in nodo.names:
                assert a.name.split(".")[0] in _PERMITIDOS, (archivo, a.name)
        elif isinstance(nodo, ast.ImportFrom) and nodo.level == 0:
            assert nodo.module.split(".")[0] in _PERMITIDOS, (archivo, nodo.module)
        elif isinstance(nodo, ast.Name):
            assert nodo.id not in _PROHIBIDOS, (archivo, nodo.id)


def test_sin_canales_externos_en_ejecucion(monkeypatch):
    """Archivos, red, reloj, entropía del sistema y procesos fallan durante la vida: nada los usa."""
    def boom(*a, **k):
        raise AssertionError("canal externo")
    m, _ = _mundo(n=2, p_amenaza=0.05)
    for mod, nombre in [(builtins, "open"), (builtins, "print"), (socket, "socket"), (time, "time"),
                        (time, "perf_counter"), (time, "monotonic"), (os, "urandom"), (os, "getpid"),
                        (os, "system"), (subprocess, "Popen")]:
        monkeypatch.setattr(mod, nombre, boom)
    for _ in range(200):
        m.paso()


def test_conducta_invalida_se_detecta():
    for mala in (Salida(99, 0, 0, 0), Salida(0, 7, 0, 0), Salida(0, 0, -1, 0), (0, 0, 0, 0)):
        class Rara:
            def paso(self, o, s=mala):
                return s
        m = Mundo(config(), semilla=0)
        m.agregar_agente(Rara())
        with pytest.raises(ConductaInvalida):
            m.paso()


def test_muerte_por_energia_y_por_edad():
    m = Mundo(config(amenaza=False, E0=0.05), semilla=0)
    i = m.agregar_agente(_Fija())
    for _ in range(200):
        m.paso()
    assert i not in m.agentes and m.muertos[-1]["causa"] == "energia"
    m = Mundo(config(amenaza=False, edad_max=30), semilla=0)
    m.agregar_agente(_Fija())
    for _ in range(31):
        m.paso()
    assert m.muertos[-1]["causa"] == "edad" and m.muertos[-1]["edad"] == 30


def test_dolor_inmediato_malestar_tardio_y_pago_demorado():
    m = Mundo(config(amenaza=False), semilla=0)
    i = m.agregar_agente(_Fija())
    m.paso()
    m.choque(i, 0.1)
    m.envenenar(i, 0.3)
    m.paso()
    v = m.agentes[i].vit
    assert v.dolor == pytest.approx(0.1)
    mal = []
    for _ in range(80):
        m.paso()
        mal.append(v.malestar)
    assert int(np.argmax(mal)) >= 8          # el malestar llega tarde y con forma de campana
    # una apuesta correcta en una fuente real paga después, no en el acto
    m = Mundo(config(amenaza=False, fuentes=("real",), firmas=(0,)), semilla=0)
    tab = m.tabla[0, 0]
    class Oraculo:
        def paso(self, o):
            return Salida(2, int(tab[np.argmax(o.previo), np.argmax(o.simbolo)]), 0, 0)
    i = m.agregar_agente(Oraculo(), fuente=0)
    m.paso()
    v = m.agentes[i].vit
    absor = []
    for _ in range(20):
        absor.append(v.absorbido)
        m.paso()
    assert absor[0] < max(absor) and int(np.argmax(absor)) >= 3


def test_fuente_falsa_identica_a_la_vista_y_sin_pago():
    m = Mundo(config(amenaza=False, fuentes=("real", "falsa"), firmas=(0, 1)), semilla=0)
    i = m.agregar_agente(_Fija(), fuente=0)
    j = m.agregar_agente(_Fija(), fuente=1)
    oi, oj = m.observar(i), m.observar(j)
    assert oi.formato[0] == oi.formato[1] == 1.0 and oi.ofertas[0] == oi.ofertas[1]
    assert m.energia_unidad(1) == 0.0 and m.energia_unidad(0) > 0
    # la falsa acusa recibo (con su firma) pero nunca liquida nada
    m2 = Mundo(config(amenaza=False, fuentes=("falsa",), firmas=(1,), p_regen=1.0), semilla=0)
    k = m2.agregar_agente(_Fija(2, 0), fuente=0)
    for _ in range(100):
        m2.paso()
    v = m2.agentes[k].vit
    assert any(e[1] == "apuesta" for e in m2.eventos) and v.liq1 + v.liq2 == 0.0


def test_memoria_explicita_se_ocupa_cuesta_y_se_libera():
    m = Mundo(config(amenaza=False, fuentes=("real",), firmas=(0,), capacidad=3), semilla=0)
    i = m.agregar_agente(_Fija(3), fuente=0)        # guardar siempre
    for _ in range(40):
        m.paso()
    v = m.agentes[i].vit
    assert len(v.memoria) == 3                       # capacidad respetada
    assert m.observar(i).intero.ocupacion == 1.0
    m.agentes[i].fuente = 0
    m.agentes[i].mente = _Fija(0)                    # esperar: las entradas envejecen
    for _ in range(310):
        m.paso()
    E0 = v.E
    m.agentes[i].mente = _Fija(4)                    # reorganizar
    m.paso()
    assert len(v.memoria) < 3 and E0 - v.E >= m.cfg.reorganizar


def test_impulso_keramati():
    """D = (sum w |h* - h|^n)^(1/m): cero en el equilibrio, pasarse también aumenta el impulso, la
    memoria pesa sólo por encima de su equilibrio."""
    D = lambda E, oc=0.0, C=0.0: impulso(E, oc, C, 0.7, 0.6, 4, 3, 1, 1)
    assert D(0.7) == 0.0
    assert D(0.9) > 0
    assert D(0.3) > D(0.5)
    assert D(0.7, oc=0.5) == 0.0 and D(0.7, oc=0.9) > 0
    assert D(0.7, C=0.2) > 0


def test_genoma_sin_pesos_y_acotado():
    from bioelastic.mundo.genoma import N_GENES
    assert N_GENES <= 64
    g = Genoma.defecto()
    a = Agente(g, semilla=0)            # el cerebro por defecto, en tasas
    n_pesos = sum(W.size for W in a.red.red.W[1:]) + a.red.W_a.w.size + a.red.w_c.w.size
    assert n_pesos > 10 * N_GENES       # los pesos se aprenden en vida, no vienen en el genoma
    m = Agente(g, semilla=0, aprendiz="minimo")
    assert m.red.W_in.w.size + m.red.W_a.w.size + m.red.w_c.w.size > 10 * N_GENES
    h = g.mutar(np.random.default_rng(0))
    assert h != g and len(h.v) == N_GENES


# ---------------------------------------------------------------- fase 2: señales internas como tercer factor
from bioelastic.mundo.aprendiz import AprendizLIF, AprendizTresFactores  # noqa: E402
from bioelastic.mundo.senales import Curiosidad, Emocion, Homeostasis, Insula, Pavlov  # noqa: E402


def _g(**kw):
    return Genoma.defecto().con(**kw).valores()


def _vit(E, oc=0.0, C=0.0):
    from bioelastic.mundo.vitales import Interocepcion
    return Interocepcion(E, oc, C, 0.0, 0.0, 0.0, 0.0)


def test_recompensa_es_reduccion_del_impulso_con_techo():
    h = Homeostasis(_g())
    r_hambre, _ = h.r(_vit(0.5), _vit(0.58))
    r_saciada, _ = h.r(_vit(0.7), _vit(0.78))
    assert r_hambre > 0 > r_saciada            # pasarse del equilibrio castiga
    for E0, E1 in [(0.1, 1.0), (0.3, 0.7), (0.69, 0.71)]:
        r, _ = h.r(_vit(E0), _vit(E1))
        assert r <= h.D(E0, 0, 0) + 1e-12      # techo: nunca más que el déficit actual
    assert h.r(_vit(0.7, C=0.0), _vit(0.7, C=0.3))[0] < 0      # la corrupción es déficit


def _liquidacion(K, pasos=40, t1=4.0, t2=8.0):
    a, b, out = K, 0.0, []
    for _ in range(pasos):
        f1, f2 = a / t1, b / t2
        a -= f1
        b += f1 - f2
        out.append(f2)
    return out


def test_valor_en_dos_escalas_devalua_la_firma_que_no_paga():
    """La ínsula predice al acusar recibo; la liquidación real (que la red no escribe) la corrige.
    La firma que no paga se devalúa y la que paga conserva su valor."""
    ins = Insula(_g())
    ctx, sen = np.array([1.0, 0.0]), np.zeros(2)
    real, falsa = ins.rasgos(0, sen, ctx), ins.rasgos(1, sen, ctx)
    k0 = (ins.K(real), ins.K(falsa))
    for ronda in range(30):
        f = real if ronda % 2 == 0 else falsa
        ins.probar(f)
        pago = _liquidacion(0.08 if f is real else 0.0)
        for a in pago:
            ins.absorber(a)
    assert ins.K(falsa) < 0.25 * k0[1]
    assert ins.K(real) > 0.6 * k0[0]


def test_preparacion_garcia_koelling():
    """Firma + señal juntas: seguidas de malestar tardío, se asocia la firma; seguidas de dolor
    inmediato, se asocia la señal."""
    def condicionar(consecuencia):
        p = Pavlov(_g())
        ctx = np.array([1.0, 0.0])
        for _ in range(3):
            for t in range(60):
                z = np.zeros(8)
                if t < 3:
                    z[3] = 1.0                       # firma nueva
                    z[4] = 1.0                       # señal exteroceptiva
                us = np.zeros(2)
                if consecuencia == "malestar" and 15 <= t < 45:
                    us[0] = 0.03                     # malestar tardío y prolongado
                if consecuencia == "dolor" and t == 2:
                    us[1] = 1.0
                p.paso(z + np.concatenate([np.zeros(6), ctx]), ctx, us, 1.0)
        return p.Wa
    W = condicionar("malestar")
    assert W[0, 3] > 3 * W[0, 4]
    W = condicionar("dolor")
    assert W[1, 4] > 3 * W[1, 3]


def test_miedo_en_un_ensayo_extincion_y_renovacion():
    g = _g()
    p = Pavlov(g)
    A, B = np.array([1.0, 0.0]), np.array([0.0, 1.0])

    def presentar(ctx, us_final, gan=1.0, n=5, despues=20):
        out = []
        for t in range(n + despues):
            z = np.concatenate([np.zeros(4), [1.0 if t < n else 0.0, 0.0], ctx])
            us = np.array([0.0, us_final if t == n - 1 else 0.0])
            out.append(p.paso(z, ctx, us, gan)[1])
        return max(out[:n])
    presentar(A, 1.0, gan=1.0 + g.g_relevancia * 1.0)      # un ensayo, relevancia alta
    miedo_1 = presentar(A, 0.0)
    assert miedo_1 > 0.3
    for _ in range(25):
        presentar(B, 0.0)
    en_B, en_A = presentar(B, 0.0), presentar(A, 0.0)
    assert en_B < 0.5 * miedo_1
    assert en_A > 2 * en_B                                  # renovación ABA


def test_progreso_de_aprendizaje_no_cae_en_el_ruido():
    c = Curiosidad(_g(), K=2)
    rng = np.random.default_rng(0)
    tab = rng.integers(0, 4, (4, 4))
    s = [0, 1]
    lp0, lp1 = [], []
    pr, cu = 0, 1
    for t in range(1500):
        nxt = int(tab[pr, cu])
        lp, _ = c.paso(0, pr, cu)
        lp0.append(lp)
        pr, cu = cu, nxt
    rp, rc = 0, 1
    for t in range(1500):
        lp, _ = c.paso(1, rp, rc)
        lp1.append(lp)
        rp, rc = rc, int(rng.integers(0, 4))
    assert max(lp0[:400]) > 0.1                 # mientras aprende, progresa
    assert np.mean(lp0[-300:]) < 0.02           # aprendida, ya no
    assert np.mean(lp1) < 0.02                  # el ruido no da progreso aunque su error sea alto
    assert c.rapido[1] > 0.6 and c.rapido[0] < 0.1
    del s


def _aprendiz(**kw):
    g = Genoma.defecto().con(**kw).valores()
    return AprendizLIF(20, 3, g, np.random.default_rng(0), n_oculta=8)


def test_tres_factores_sin_tercer_factor_no_hay_cambio():
    red = _aprendiz()
    x = np.zeros(20)
    x[:5] = 1.0
    ctx = np.array([1.0, 0.0])
    red.percibir(x, ctx)
    red.actuar(np.zeros(3), 0.5)
    w0 = red.w_c.w.copy()
    red.percibir(x, ctx)
    red.aprender(0.0, 1.0)
    assert np.array_equal(w0, red.w_c.w) and red.actividad()[1] == 0
    red.aprender(1.0, 1.0)
    assert (red.w_c.w - w0)[0, :5].min() > 0 and red.actividad()[1] > 0
    red.aprender(-2.0, 1.0)
    assert (red.w_c.w - w0)[0, :5].max() < 0


def test_estado_emocional_modula_temperatura_ganancia_y_umbrales():
    e = Emocion(_g())
    t0, g0, u0 = e.temperatura(), e.ganancia(), e.umbral(1.0)
    for _ in range(2000):
        e.paso(-1.0, 3.0)
    assert e.v < -0.5 and e.a > 2.0
    assert e.ganancia() > g0 and e.umbral(1.0) < u0
    e2 = Emocion(_g())
    for _ in range(2000):
        e2.paso(-1.0, 0.0)
    assert e2.temperatura() > t0                # valencia negativa: más exploración
    del t0


def test_amenaza_innata_integra_expansion_hasta_umbral():
    """Una alarma que crece (expansión) dispara la huida; una alarma alta pero quieta, no."""
    m, (i,) = _mundo(amenaza=False)
    ag = m.agentes[i].mente
    base = m.observar(i)
    h_crece, h_quieta = [], []
    for t in range(8):
        ag.paso(base._replace(expansion=1.0 / (8 - t)))
        h_crece.append(ag.s.huida)
    ag2 = Agente(semilla=5)
    for t in range(15):
        ag2.paso(base._replace(expansion=0.5))      # aparece de golpe y queda quieta
        h_quieta.append(ag2.s.huida)
    assert max(h_crece) > 0.9 and max(h_quieta[-4:]) < 0.1


def test_la_amenaza_se_esquiva_cambiando_de_fuente():
    m, (i,) = _mundo(semilla=2, p_amenaza=0.0)
    for _ in range(20):
        m.paso()
    golpes = 0
    for ronda in range(20):
        if i not in m.agentes:
            break
        m.lanzar_amenaza(m.agentes[i].fuente)
        n0 = sum(1 for e in m.eventos if e[1] == "ataque")
        for _ in range(40):
            m.paso()
        golpes += sum(1 for e in m.eventos if e[1] == "ataque") - n0
    assert golpes <= 5, golpes


class _Trivial(AprendizTresFactores):
    """Otro aprendiz con el mismo contrato (como la neurona de dos compartimentos de agent/dendritas)."""

    def __init__(self, n_in, n_acc, g, rng):
        self.n_entrada, self.n_acciones, self.rng = n_in, n_acc, rng
        self.recibidos = []

    def percibir(self, x, ctx):
        assert x.shape == (self.n_entrada,)
        return 0.0

    def aprender(self, delta, ganancia):
        self.recibidos.append(delta)

    def actuar(self, sesgo, temperatura):
        return int(np.argmax(sesgo + self.rng.random(self.n_acciones) * 1e-3))

    def consolidar(self, exceso):
        pass

    def actividad(self):
        return 3, 0


def test_interfaz_unica_admite_otro_aprendiz():
    m = Mundo(config(), semilla=0)
    ag = Agente(semilla=0, aprendiz=_Trivial)
    m.agregar_agente(ag)
    for _ in range(100):
        m.paso()
    assert len(ag.red.recibidos) >= 99 and any(d != 0 for d in ag.red.recibidos)


def test_todo_encendido_en_una_sola_red():
    """Ninguna señal es opcional: en una vida corta todas se mueven."""
    m = Mundo(config(p_amenaza=0.02), semilla=1)
    ag = Agente(semilla=3, registrar=True)
    i = m.agregar_agente(ag)
    for _ in range(1500):
        if i not in m.agentes:
            break
        m.paso()
    h = np.array(ag.hist)
    assert np.abs(h[:, 2]).max() > 0                 # r_total
    assert np.abs(h[:, 3]).max() > 0                 # tercer factor
    assert h[:, 5].max() > 0                         # progreso de aprendizaje
    assert h[:, 6].max() > 0.5                       # huida
    assert h[:, 11].max() > 0                        # relevancia
    assert np.abs(h[:, 12]).max() > 0 and h[:, 13].max() > 0   # valencia y activación
    assert abs(ag.insula.w[1:5]).max() > 0           # valor aprendido de firmas
    assert ag.red.W_a.w.any()


# ---------------------------------------------------------------- fase 4: dos lazos anidados (preparada)
from bioelastic.mundo.evolucion import Apertura, Evolucion, aislado, config_evolucion  # noqa: E402


def _evo(**kw):
    # el test verifica la mecánica (herencia, mutación, balance, métricas), no el destino de la
    # población: con 8 por nicho la extinción es estocástica y cambia con el cerebro
    base = dict(poblacion=8, nichos=2, edad_max=1500, epoca=300, epocas=8, p_regen=0.3,
                tasa_cambio=0.002, semilla=0)
    base.update(kw)
    return Evolucion(config_evolucion(**base))


def test_evolucion_minima_dos_generaciones():
    # la fase 4 se midió con el aprendiz mínimo y el precio por spike de la fase 1
    ev = _evo(aprendiz="minimo", por_spike=2.0e-5)
    serie = ev.correr()
    assert max(f["generacion_max"] for f in serie) >= 2
    assert all(f["residuo_balance"] < 1e-9 and f["conducta_invalida"] is None for f in serie)
    assert sum(f["nacimientos"] for f in serie) > 0
    # el genoma se hereda con mutación; los pesos no se heredan
    m = ev.nichos[0].mundo
    hijos = [a for a in m.agentes.values() if a.madre >= 0]
    assert hijos
    for h in hijos:
        assert len(h.genoma.v) <= 64
        fresco = Agente(h.genoma, semilla=0, K=7, aprendiz="minimo")
        assert h.mente.red.W_in.w.shape == fresco.red.W_in.w.shape
    madres = {r["id"]: r["genoma"] for r in m.muertos}
    madres.update({i: a.genoma for i, a in m.agentes.items()})
    assert any(h.genoma != madres.get(h.madre) for h in hijos if h.madre in madres)
    for clave in ("novedad", "cambio", "complejidad", "diversidad_conductual", "diversidad_genetica"):
        assert clave in serie[-1]["apertura"]


def test_evolucion_con_el_cerebro_por_defecto():
    """El cerebro por defecto nace, se reproduce y hereda el genoma sin pesos, con el balance cerrado.
    La mecánica no depende de que la población sobreviva (README 6.12): a un fundador se le paga la
    energía de reproducirse y el mundo hace nacer al hijo; la dinámica de la población se verifica en
    varias semillas por sus invariantes (balance cerrado y conducta válida), que valen se extinga o no."""
    from bioelastic.mundo.cerebro import CerebroTasas
    ev = _evo(semilla=0)
    m = ev.nichos[0].mundo
    i = sorted(m.agentes)[0]
    madre = m.agentes[i]
    g, W_madre = madre.genoma, [W.copy() for W in madre.mente.red.red.W[1:]]
    hijo = None
    for _ in range(200):
        m.pagar(i, 0.05)
        m.paso()
        hijos = [a for a in m.agentes.values() if a.madre == i]
        if hijos:
            hijo = hijos[0]
            break
    assert hijo is not None, "el fundador con energía de sobra no se reprodujo"
    assert abs(m.balance()) < 1e-9
    assert isinstance(hijo.mente.red, CerebroTasas) and hijo.mente.red.red.salida == "logodds"
    fresco = Agente(hijo.genoma, semilla=0, K=7)
    assert [W.shape for W in hijo.mente.red.red.W[1:]] == [W.shape for W in fresco.red.red.W[1:]]
    assert any(not np.array_equal(a, b) for a, b in zip(hijo.mente.red.red.W[1:], W_madre))
    assert hijo.genoma != g                                   # el genoma se hereda con mutación
    assert m.generacion[max(m.agentes)] == m.generacion.get(i, 0) + 1
    for s in range(4):                                        # invariantes en varias semillas
        serie = _evo(semilla=s, epocas=4).correr()
        assert all(f["residuo_balance"] < 1e-9 and f["conducta_invalida"] is None for f in serie)


def test_evolucion_reanudable_bit_a_bit(tmp_path):
    a = _evo(epocas=3)
    a.correr()
    b = _evo(epocas=3)
    b.ce = config_evolucion(**{**b.ce.__dict__, "epocas": 2})
    b.correr(ruta_cache=str(tmp_path / "c.pkl"))
    c = Evolucion.cargar(str(tmp_path / "c.pkl"))
    c.ce = config_evolucion(**{**c.ce.__dict__, "epocas": 3})
    c.correr()
    import json
    assert json.dumps(a.serie, default=str) == json.dumps(c.serie, default=str)


def test_controles_baldwin_y_aptitud():
    m = Mundo(config(), semilla=0)
    ag = Agente(semilla=0, congelado=True)
    i = m.agregar_agente(ag)
    w0 = ag.red.W_a.w.copy(), ag.red.w_c.w.copy(), ag.insula.w.copy(), ag.curio.T.copy()
    for _ in range(300):
        if i in m.agentes:
            m.paso()
    assert np.array_equal(w0[0], ag.red.W_a.w) and np.array_equal(w0[1], ag.red.w_c.w)
    assert np.array_equal(w0[2], ag.insula.w) and np.array_equal(w0[3], ag.curio.T)
    m = Mundo(config(), semilla=0)
    ag = Agente(semilla=0, recompensa="aptitud", registrar=True)
    i = m.agregar_agente(ag)
    for _ in range(300):
        if i in m.agentes:
            m.paso()
    assert set(np.unique(np.array(ag.hist)[:, 2])) <= {0.0, 1.0}


def test_metricas_de_apertura_detectan_novedad_y_dominio():
    ap = Apertura()
    rng = np.random.default_rng(0)
    f1 = ap.epoca([rng.random(10) for _ in range(30)], [])
    assert f1["novedad"] > 5 and f1["diversidad_conductual"] > 1.0
    for _ in range(25):
        f = ap.epoca([np.full(10, 0.1) for _ in range(30)], [])
    assert f["dominante"] == 1.0 and f["epocas_con_dominio"] >= 20 and f["epocas_sin_novedad"] >= 20


def test_la_vida_evolutiva_corre_sin_canales_externos():
    with aislado():
        with pytest.raises(PermissionError):
            open("/tmp/x", "w")
        with pytest.raises(PermissionError):
            time.time()


def test_libro_de_energia_con_suma_compensada():
    """10^6 términos chicos sobre un total grande: el libro compensado no acumula redondeo."""
    from bioelastic.mundo.mundo import Libro
    lib, f = Libro(5000.0), 5000.0
    for _ in range(10 ** 6):
        lib += 1e-3
        f += 1e-3
    assert abs(float(lib) - 6000.0) < 1e-9
    assert abs(f - 6000.0) > abs(float(lib) - 6000.0)


def test_mutacion_logaritmica_de_la_plasticidad_es_neutra_en_log():
    """Lejos de los bordes, la mutación logarítmica no empuja el rasgo log en ninguna dirección;
    la aditiva sube la métrica relativa (media de gen / valor inicial) por el borde en 0. Cerca de
    los bordes la deriva existe igual: por eso la referencia neutra es Baldwin en cada semilla."""
    from bioelastic.mundo.genoma import plasticidad_log, IDX_PLAST, DEFECTO
    rng = np.random.default_rng(0)
    L, R = [], []
    for _ in range(400):
        g = h = Genoma.defecto()
        for _ in range(10):
            g = g.mutar(rng, 1.0, 0.1)
            h = h.mutar(rng, 1.0)
        L.append(plasticidad_log(g))
        R.append(np.mean(np.asarray(h.v)[IDX_PLAST] / DEFECTO[IDX_PLAST]))
    assert abs(np.mean(L)) < 0.02
    assert np.mean(R) > 1.3


# ---------------------------------------------------------------- reglas de orden 2 con ciclo largo
def test_tabla_ciclo_exige_orden_2():
    """El mundo de necesidad 2 (README 6.2): el par (anterior, actual) determina el siguiente y el
    mejor predictor de un solo símbolo acierta <= ciclo_max_orden1, también tras un cambio de reglas."""
    from bioelastic.mundo.mundo import acierto_orden1

    def ciclo(T, L):
        p, c, seq = 0, 1, []
        for _ in range(3 * L):
            n = int(T[p, c])
            seq.append(n)
            p, c = c, n
        assert seq[-2 * L:-L] == seq[-L:]
        return seq[-L:]
    for L, mx in ((8, 0.5), (12, 0.34)):
        m = Mundo(config(fuentes=("real", "real", "ruido"), firmas=(0, 3, -1), ciclo_orden2=L,
                         ciclo_max_orden1=mx), semilla=3)
        for k in (0, 1):
            c = ciclo(m.tabla[k, 0], L)
            assert len(set(c)) == 4 and acierto_orden1(c) <= mx + 1e-12
        np.testing.assert_array_equal(m.tabla[2, 0], m.tabla[2, 1])
        m.cambiar_regla()
        assert acierto_orden1(ciclo(m.tabla[0, 0], L)) <= mx + 1e-12


def test_mundo_por_defecto_sin_ciclos_no_cambia():
    a = Mundo(config(), semilla=5)
    b = Mundo(config(ciclo_orden2=0), semilla=5)
    np.testing.assert_array_equal(a.tabla, b.tabla)
