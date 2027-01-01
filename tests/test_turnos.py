"""Probar por turnos lo que ya sabe y volver a separar las cosas al abrir otra rama (README 6.41): turnos.py, ramas.py y marco.py."""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from bioelastic.mundo import desafios as D  # noqa: E402
from bioelastic.mundo import pong as PG  # noqa: E402
from bioelastic.mundo.marco import MarcoPropio  # noqa: E402
from bioelastic.mundo.turnos import SEGUIDAS, Turnos  # noqa: E402


class R:
    def __init__(self, marco):
        self.pesos = [np.c_[np.zeros((3, 2)), np.full((3, 3), float(marco))]]


PHI = np.array([0.5, 0.5, 4.0, -2.0, -2.0])          # una cosa que el marco ubica bien, a un lado


def vivir(t, w, rs, sirve, n, abierta=None):
    """n resultados: cobra si actúa `sirve`. Devuelve quién actuó."""
    quien = []
    for _ in range(n):
        t.actua(w, PHI, np.zeros(3))
        quien.append(t.activa)
        t.resultado(t.activa is sirve, True, w, rs, abierta)
    return quien


def test_encuentra_la_que_sirve_y_la_hace_propia():
    a, b, t, w = R(1), R(2), Turnos(2, 6.0), np.full((3, 5), 9.0)
    t.abrir()
    quien = []
    while not (w[:, 2:] == 2.0).all():
        quien += vivir(t, w, [a, b], b, 1)
        assert len(quien) < 6 * SEGUIDAS
    assert quien[-SEGUIDAS:] == [b] * SEGUIDAS and t.activa is None
    assert (w[:, :2] == 9.0).all() and (a.pesos[0][:, 2:] == 1.0).all()


def test_si_ninguna_sirve_empieza_de_cero_y_no_busca_mas():
    a, b, t, w = R(1), R(2), Turnos(2, 6.0), np.full((3, 5), 9.0)
    t.abrir()
    quien = vivir(t, w, [a, b], "nadie", 3 * SEGUIDAS)
    assert {id(x) for x in quien} == {id(None), id(a), id(b)}
    assert t.activa is None and not t.busca and (w[:, 2:] == 0.0).all() and (w[:, :2] == 9.0).all()
    assert vivir(t, w, [a, b], "nadie", 20) == [None] * 20


def test_sin_otra_experiencia_o_sin_ubicar_nada_no_descarta():
    a, t, w = R(1), Turnos(2, 6.0), np.full((3, 5), 9.0)
    t.abrir()
    assert vivir(t, w, [a], "nadie", 20, abierta=a) == [None] * 20 and (w == 9.0).all()
    b = R(2)
    t.abrir()
    for _ in range(40):                         # recién visto: el marco no ubica y el fallo no dice nada de nadie
        t.resultado(False, True, w, [b], None)
    assert t.busca and (w == 9.0).all()


def test_actua_pone_lo_de_la_otra_solo_en_el_marco():
    a, t, w = R(1), Turnos(2, 6.0), np.arange(15.0).reshape(3, 5)
    t.activa, z = a, w @ PHI
    t.actua(w, PHI, z)
    v = w.copy()
    v[:, 2:] = 1.0
    assert np.allclose(z, v @ PHI)


def test_separar_vuelve_a_ubicar_lineas_que_se_encendieron_juntas():
    """CartPole enciende todo a la vez: después, en las mismas líneas, el marco no ubicaba nada."""
    def despues(separa):
        m, r, i = MarcoPropio(8, 3, ((0, 2),)), np.random.default_rng(0), 4
        for _ in range(5):
            m.ver(np.ones(8), 1)
        if separa:
            m.otra_situacion()
        for _ in range(1500):
            a = int(r.integers(3))
            i = min(7, max(0, i + a - 1))
            m.ver(np.eye(8)[i], a)
        return np.ptp(m.W[0])
    assert despues(False) == 0.0 and despues(True) > 3.0


def test_sin_marco_no_hay_turnos_y_apagadas_no_estan():
    import exp_desafios as X
    from bioelastic.mundo.agente import Agente
    from bioelastic.mundo.cerebro import RECUERDOS
    assert not {"turnos", "separa"} & set(RECUERDOS) and Agente(semilla=0).red.ram.turnos is None
    k = {**X.CONDICIONES["v08"], "ramas": {**X.CONDICIONES["v08"]["ramas"], "turnos": True}}
    PG.VERSIONES["_prueba"] = k
    r = D.agente(0, "_prueba").red
    assert r.ram.turnos.desde == r.nf - 3 and r.ram.separa
    PG.VERSIONES["_prueba"] = X.con_cuerpo({**k, "marco_ejes": ()}, "w4")
    red = D.agente(0, "_prueba").red
    assert red.ram.turnos is None and red.ejes is None


@pytest.mark.parametrize("cond", ["v08", "siempre por turnos", "sin turnos", "sin mapa"])
def test_iguales_en_el_nucleo(cond, monkeypatch):
    if os.environ.get("OPENBLAS_CORETYPE") != "Haswell":
        pytest.skip("pide OPENBLAS_CORETYPE=Haswell")
    import exp_desafios as X
    from bioelastic.mundo import nucleo
    if nucleo.shutil.which("cargo") is None and not nucleo._SO.exists():
        pytest.skip("sin núcleo")
    C, k = X.criterios(), X.CONDICIONES["v08"]
    for n, q in (("siempre por turnos", dict(k, ramas=dict(k["ramas"], turnos=True))), ("sin turnos", dict(k, ramas=dict(k["ramas"], turnos=False))), ("sin mapa", dict(k, marco_onda=0, averigua=0.0))):
        monkeypatch.setitem(X.CONDICIONES, n, q)
    d = dict(juego="atrapar", mudo=True, racha=15, tope=2500, quedarse=300)
    C["desafios"].update(a=dict(d, desde=0, tope=5000), e=dict(d, desde=20, esquiva=True), t=dict(d, desde=44, esquiva=True), carro=dict(C["desafios"]["carro"], tope=2000))
    C["guiones"]["corto"] = {"fases": ["a", "e", "carro", "t"], "examen": 100}
    a, b = X.vivir("corto", cond, 13, C), X.vivir_nucleo("corto", cond, 13, C)
    for r in (a, b):
        for k in ("segundos", "motor", "codigo"):
            r.pop(k, None)
    assert a["ramas_guardadas"]["veces_que_aprende"] >= 1
    assert json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def _pasear(m, n: int, semilla: int = 0, dura: int = 9) -> list[np.ndarray]:
    """Una cosa en nueve lugares, que se corre a la izquierda cuando el cuerpo va a la derecha; cada `dura` pasos salta a cualquiera."""
    r, i, W = np.random.default_rng(semilla), 4, []
    for t in range(n):
        a = int(r.integers(3))
        i = int(r.integers(9)) if t % dura == 0 else min(8, max(0, i - (a - 1)))
        m.ver(np.eye(9)[i], a)
        W.append(m.W[0].copy())
    return W


def _ubicadas(W) -> np.ndarray:
    return (np.abs(np.clip(W, -1, 1) - np.clip(4 - np.arange(9), -1, 1)) < 0.5).sum(1)


def test_la_onda_ubica_antes_y_deja_cada_linea_en_su_lugar():
    sin, con = (np.array([_pasear(MarcoPropio(9, 3, ((0, 2),), onda=k), 1500, s) for s in range(8)]) for k in (0, 8))
    antes = [np.mean([np.argmax(_ubicadas(w) >= 8) if (_ubicadas(w) >= 8).any() else 1500 for w in x]) for x in (sin, con)]
    assert antes[1] < 0.6 * antes[0], antes
    pasos = np.diff(con[:, -1], axis=1)
    assert np.abs(pasos + 1.0).max() < 0.35, pasos          # de una línea a la que sigue, un paso


def test_la_onda_no_pasa_por_un_salto():
    """Del borde, cada intento salta al otro lado: el acto lo anuncia, pero el contrario no lo deshace."""
    m = MarcoPropio(9, 3, ((0, 2),), onda=8)
    m.S[0, 8, 0] = 1.0                                       # el salto
    m.S[0, 0, 1] = m.S[2, 1, 0] = 1.0                        # un paso y su vuelta
    assert m._ondear(8) == 0 and not m.W.any()
    assert m._ondear(0) > 0 and m.W[0, 1] < 0 < m.W[0, 0] and not m.W[0, 2:].any()


def test_la_onda_no_toca_una_rama_en_reposo_ni_corre_apagada():
    m = MarcoPropio(9, 3, ((0, 2),), onda=8)
    _pasear(m, 300)
    W = m.W.copy()
    m.ver(np.eye(9)[4], 0, quieta=True)
    assert (m.W == W).all()
    a, b = MarcoPropio(9, 3, ((0, 2),)), MarcoPropio(9, 3, ((0, 2),), onda=0)
    assert (np.array(_pasear(a, 300)) == np.array(_pasear(b, 300))).all()
    with pytest.raises(ValueError, match="onda"):
        MarcoPropio(9, 3, ((0, 2),), onda=-1)


def test_turnos_en_lo_nuevo_no_empiezan_si_reconoce_otra():
    a, t, w = R(1), Turnos(2, 6.0), np.full((3, 5), 9.0)
    t.abrir()
    for _ in range(20):
        t.actua(w, PHI, np.zeros(3))
        t.resultado(False, True, w, [a], None, conocida=True)
        assert t.activa is None
    assert (w == 9.0).all() and t.busca


def test_en_lo_nuevo_lo_que_ya_sirvio_no_se_pone_en_duda_por_una_racha_mala():
    a = R(1)
    for nuevo in (False, True):
        t, w = Turnos(2, 6.0, nuevo), np.full((3, 5), 9.0)
        t.abrir()
        vivir(t, w, [a], None, SEGUIDAS)                    # lo propio cobra seguido
        quien = vivir(t, w, [a], "nadie", 2 * SEGUIDAS)     # y después se pone difícil
        assert (quien == [None] * len(quien)) is nuevo
        assert (w == 9.0).all() or not nuevo
    t.abrir()                                               # otra rama: vuelve a buscar
    assert a in vivir(t, w, [a], "nadie", SEGUIDAS)


def test_no_saber_a_donde_lleva_un_acto_empuja_a_hacerlo_y_se_gasta():
    m = MarcoPropio(9, 3, ((0, 2),), averigua=12.0)
    empuje = lambda: (lambda z: (m.averiguar(z), z)[1])(np.zeros(3))  # noqa: E731
    assert (empuje() == 0.0).all()                          # todavía no vio nada
    m.ver(np.eye(9)[4], 1)
    assert empuje().tolist() == [12.0, 0.0, 12.0]           # quedarse no averigua nada
    m.ver(np.eye(9)[5], 0)
    m.ver(np.eye(9)[4], 2)
    m.ver(np.eye(9)[5], 0)
    assert empuje()[2] == 0.0 and empuje()[0] == 12.0       # de vuelta ya sabe; más allá, no
    m.ver(np.eye(9)[8], 0)
    for _ in range(50):
        m.ver(np.eye(9)[8], 0)                              # una pared: se gasta
    assert empuje()[0] < 0.3


def test_averiguar_hace_que_quien_se_queda_quieto_ubique_las_lineas():
    """Quien sabe atrapar lee «sin ubicar» como «lo tengo encima» y se queda."""
    def ubica(averigua):
        n = []
        for s in range(6):
            m, r, i, a = MarcoPropio(9, 3, ((0, 2),), onda=8, averigua=averigua), np.random.default_rng(s), 4, 1
            for t in range(270):
                i = int(r.integers(2, 7)) if t % 9 == 0 else min(8, max(0, i - (a - 1)))
                m.ver(np.eye(9)[i], a)
                x = m.lugar
                z = np.array([6 * x[0] - 3 * x[2], 3.0 + 6 * x[1], 6 * x[2] - 3 * x[0]])
                m.averiguar(z)
                p = np.exp(z - z.max())
                a = int(r.choice(3, p=p / p.sum()))
            n.append(_ubicadas(m.W)[0])
        return np.mean(n)
    assert ubica(12.0) > ubica(0.0) + 1.5


def test_donde_no_hay_actos_opuestos_las_piezas_del_mapa_no_estan():
    """W4: el cuerpo no tiene actos opuestos, no hay marco, y la red es la misma sin ellas."""
    import exp_desafios as X
    from bioelastic.mundo.cerebro import CerebroTasas
    from bioelastic.mundo.genoma import Genoma
    k = X.con_cuerpo(X.CONDICIONES["v08"], "w4")
    assert not {"marco", "marco_ejes", "marco_onda", "averigua"} & set(k)
    r = CerebroTasas(10, 5, Genoma.defecto().valores(), np.random.default_rng(0), **k)
    assert r.ejes is None and r.ram is not None and r.ram.turnos is None


def _ramas(**k):
    from bioelastic.mundo.ramas import Ramas
    r = Ramas([np.zeros((3, 4))], 13, **{**dict(maximo=8, reconoce="ver", contrasta=True, vuelve=True, nunca_visto=True), **k})
    r.ojo = 10                                              # tres son la copia del acto
    return r


def _mirar(r, suf, lineas, n: int, acto: int = 0) -> int:
    """n pasos viendo esas líneas de a una, siempre con el mismo acto. Devuelve cuántas veces abrió otra."""
    otras = 0
    for t in range(n):
        x = np.zeros(13)
        x[lineas[t % len(lineas)]] = x[10 + acto] = 1.0
        r.suele(9.0)
        r.ver(x)
        otras += r.paso(suf, False, False)[1]
    return otras


def test_no_ver_nada_conocido_es_otra_situacion_aunque_el_acto_sea_el_mismo():
    from bioelastic.mundo.suficiencia import Suficiencia
    r, suf = _ramas(), Suficiencia()
    suf.premio = 1.0
    assert _mirar(r, suf, [0, 1, 2], 400) == 0
    assert _mirar(r, suf, [6, 7], 17) == 0                  # todavía no pasó el doble de lo que suele pasar
    r.vivos[0][...] = 5.0
    assert _mirar(r, suf, [6, 7], 1) == 1 and [h[1] for h in r.historia].count("nada conocido") == 1
    assert len(r.R) == 1 and r.actual is None and not r.prueba           # guardó lo que venía aprendiendo y sigue en una copia, sin probar nada
    assert _mirar(r, suf, [6, 7, 8], 300) == 0              # ya es lo suyo
    r2 = _ramas(nunca_visto=False)
    assert _mirar(r2, suf, [0, 1, 2], 400) + _mirar(r2, suf, [6, 7], 300) == 0


def test_lo_nuevo_junto_a_lo_conocido_no_es_otra_situacion():
    """Un juego que cambia de a poco: cada línea nueva llega cuando todavía se ven las de antes."""
    from bioelastic.mundo.suficiencia import Suficiencia
    r, suf = _ramas(), Suficiencia()
    suf.premio = 1.0
    assert _mirar(r, suf, [0], 200) == 0
    for k in range(1, 10):
        assert _mirar(r, suf, [k - 1, k], 60) == 0
    with pytest.raises(ValueError, match="nunca_visto"):
        _ramas(reconoce="ahora", contrasta=False, vuelve=False)
