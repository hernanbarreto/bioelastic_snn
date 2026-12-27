"""La medición de ¿hace falta dormir? en chico (experiments/exp_repaso.py)."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


@pytest.fixture
def chico(tmp_path, monkeypatch):
    """Cuatro tareas de dos clases, de 12 líneas."""
    import exp_repaso as R
    import exp_externo as XE
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(8), 150)
    X = np.clip(0.8 * np.eye(12)[y] + 0.15 * rng.standard_normal((1200, 12)), 0, 1).astype(np.float32)
    monkeypatch.setattr(XE, "mnist", lambda: (X, y, X, y))

    def lista(banco, s):
        r = np.random.default_rng(s)
        T = [np.flatnonzero(np.isin(y, (2 * t, 2 * t + 1))) for t in range(4)]
        return [dict(perm=None, orden=r.permutation(i), test=i) for i in T], [12, 16, 16, 8], 10
    monkeypatch.setattr(R, "lista", lista)
    monkeypatch.setattr(R, "ETA", {"smnist_mir": 0.3})
    monkeypatch.setattr(R, "SALIDA", tmp_path)
    monkeypatch.setattr(R, "CRIT", tmp_path / "c.json")
    C = json.loads((R.RAIZ / "experiments" / "repaso_criterios.json").read_text())
    C["bancos"]["semillas"] = {"smnist_mir": {"primera": [3, 5]}}
    C["eleccion"] = {"goteo": {"maximo": 4.0}, "reconoce": "previo"}
    R.CRIT.write_text(json.dumps(C))
    return R


def test_todas_las_formas_corren_con_el_mismo_presupuesto(chico, capsys):
    R = chico
    R.banco("smnist_mir", ",".join(R.FORMAS), 3, 5)
    r = {x: json.loads((R.SALIDA / "bancos" / "smnist_mir" / x / "s3.json").read_text()) for x in R.FORMAS}
    assert r["bloque"]["repasos"] > 0 and r["ninguno"]["repasos"] == r["ram_tod"]["repasos"] == r["ram_sal"]["repasos"] == 0
    assert r["acoplado"]["repasos"] == pytest.approx(r["bloque"]["repasos"], abs=20) and r["acoplado"]["muestras_sonda"] == 0
    assert r["goteo"]["repasos"] > 0 and r["goteo"]["giro_por_muestra"] == 400
    assert r["bloque"]["A"] > r["ninguno"]["A"] and r["goteo"]["A"] > r["ninguno"]["A"]
    assert all(r[x]["ramas"] >= 1 for x in R.FORMAS if x.startswith("ram"))
    o = R.leer()
    assert {"acoplado contra bloque", "goteo contra bloque", "ram_tod contra bloque"} <= set(o["bancos"]["smnist_mir"])


def test_el_bloque_es_el_del_banco_de_siempre(chico):
    import exp_externo as XE
    R = chico
    T, z, B = R.lista("smnist_mir", 3)
    X, y, _, _ = XE.mnist()
    net = XE.construir("h3c_lo_vm_se", z, {"eta": 0.3, "eps": 0.3, **R.hp_sueno()}, 20_003)
    for t in T:
        for i in range(0, len(t["orden"]), B):
            net.train_batch(X[t["orden"][i:i + B]], y[t["orden"][i:i + B]])
    A = np.mean([(np.argmax(net.salida(X[t["test"]]), 1) == y[t["test"]]).mean() for t in T])
    assert R.una("smnist_mir", "bloque", 3)["A"] == A


def test_el_piloto_elige_con_su_regla(chico):
    R = chico
    C = json.loads(R.CRIT.read_text())
    C["eleccion"] = None
    R.CRIT.write_text(json.dumps(C))
    for b in ("smnist_mir", "pcorto"):
        for x, (A, q) in {"bloque": (0.8, 1000), "goteo_2": (0.7, 700), "goteo_4": (0.75, 1200), "goteo_8": (0.9, 1300), "ram_tod": (0.5, 0),
                          "ram_tod_previo": (0.6, 0)}.items():
            R._guardar(R.SALIDA / "piloto" / b / x / "s1.json", {"A": A, "repasos": q})
    R.fijar()
    assert json.loads(R.CRIT.read_text())["eleccion"] == {"goteo": {"maximo": 4.0}, "reconoce": "previo"}       # el de 8 gasta de más


def test_w4_corre_las_condiciones(tmp_path, monkeypatch, capsys):
    import exp_necesaria as N
    import exp_repaso as R
    monkeypatch.setattr(R, "SALIDA", tmp_path)
    vida = N.vida_w4
    monkeypatch.setattr(N, "vida_w4", lambda k, s: vida(k, s, 300))
    c = R.criterios()["w4"]
    R.w4("default,duerme,gotea,duerme_c,gotea_c", 1, 2)
    assert len(list(tmp_path.glob("w4/*/s1.json"))) == 5 and {x for q in c["comparaciones"] for x in q} <= {p.name for p in (tmp_path / "w4").iterdir()}


def test_la_forma_que_queda_sale_de_la_regla(monkeypatch):
    import exp_desafios as X
    C = X.criterios()
    C["eleccion"] = {"pieza": "suf", "ramas": "suf_ram", "reconoce": "suf_ram_rec"}
    monkeypatch.setattr(X, "criterios", lambda: C)

    def informe(olvido, contra_toda, reconocer):
        q = lambda a, b: {"carro_tras_los_nuevos": {"estado": a}, "visitas": {"bajo": {"estado": b}, "energia_aprender": {"estado": "daña"}}}  # noqa: E731
        return lambda: {"suf_acc contra duerme": q(olvido, "duda"), "suf_acc contra suf_ram": q("no daña", contra_toda), "suf_acc_rec contra suf_acc": q("duda", reconocer)}
    monkeypatch.setattr(X, "leer_visitas", lambda *a, **k: {"bajo": {"estado": "gana"}})
    monkeypatch.setattr(X, "cargar", lambda *a: {})
    for caso, forma in ((("gana", "no daña", "gana"), "suf_acc_rec"), (("gana", "no daña", "duda"), "suf_acc"), (("gana", "daña", "gana"), "suf_ram_rec"),
                        (("duda", "no daña", "gana"), "suf_ram_rec")):
        monkeypatch.setattr(X, "leer_convivencia", informe(*caso))
        assert X.forma_que_queda()[0] == forma
    C["eleccion"]["forma"] = "suf_ram"
    assert X.resolver("FORMA,FORMA_MAN,FORMA_MAN_TOPE") == ["suf_ram", "suf_ram_man"]
    C["eleccion"]["forma"] = "suf_acc_rec"
    assert X.resolver("FORMA,FORMA_MAN,FORMA_MAN_TOPE") == ["suf_acc_rec", "suf_acc_rec_man", "suf_acc_rec_man_tope"]
