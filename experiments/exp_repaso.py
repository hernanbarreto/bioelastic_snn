"""¿Hace falta dormir? Bancos, vida de desafíos y W4 (README, «Lo que sigue» 20). Preinscripción en repaso_criterios.json.

  python experiments/exp_repaso.py banco smnist_mir <formas> 19000-19020
  python experiments/exp_repaso.py w4 <condiciones> 19100-19200
  python experiments/exp_repaso.py piloto | fijar | leer
La vida de desafíos la corre exp_desafios.py, con las condiciones gotea*, para compartir las vidas de la enmienda 6.

Formas en los bancos. Todas parten del default (h3c_lo_vm), con el hipocampo de episodios del default.
  ninguno       no repasa
  bloque        el sueño del default: en bloque, cuando la alarma suena
  acoplado      los mismos repasos que gastó «bloque» en esa semilla, repartidos por igual entre todas las muestras. Solo cambia cuándo
  goteo         repasar sin dormir (dendritas/goteo.py): cuántos los decide la red con la misma alarma
  ram_tod       ramas en la red entera, sin repaso
  ram_sal       ramas en la salida, con las ocultas compartidas, sin repaso
  ram_sal_aco   lo mismo, con los repasos de «acoplado»
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "experiments")]

import exp_externo as XE  # noqa: E402

from bioelastic.dendritas.goteo import Goteo  # noqa: E402
from bioelastic.dendritas.proyeccion import error_de_anticipacion  # noqa: E402
from bioelastic.mundo.cerebro import SUENO_DEFECTO  # noqa: E402
from bioelastic.mundo.ramas import Ramas  # noqa: E402
from bioelastic.mundo.suficiencia import Suficiencia  # noqa: E402

CRIT = RAIZ / "experiments" / "repaso_criterios.json"
SALIDA = RAIZ / "results" / "repaso"
FORMAS = ("ninguno", "bloque", "acoplado", "goteo", "ram_tod", "ram_sal", "ram_sal_aco")
ETA = {"smnist_mir": 0.03, "pmnist_hlop": 0.1, "pmnist_agem": 0.01, "pcorto": 0.1}      # la calibrada del default en cada banco (examen)
K_DG = SUENO_DEFECTO["k_dg"]


def criterios() -> dict:
    return json.loads(CRIT.read_text())


# ---------------------------------------------------------------------- redes de los bancos
class ConRepaso(XE.RedTasas):
    """rho: repasos por muestra fijos, o None si los decide la red. ramas: None, "sal" o "tod"; cada imagen es un paso y errarla, un fallo."""

    def __init__(self, sizes, *a, rho: float | None = 0.0, goteo: dict | None = None, ramas: str | None = None, reconoce=None, **kw):
        super().__init__(sizes, *a, **kw)
        self.fija, self.got = rho, Goteo(**(goteo or {}))
        self.got.rho = rho or 0.0
        self.got.tope = float("inf")
        self.repasos_dados = 0
        self.ram = None
        if ramas:
            L = self.L
            vivos = [self.W[L], self.b[L]] if ramas == "sal" else [*self.W[1:], *self.b[1:]]
            self.suf, self.ram = Suficiencia(), Ramas(vivos, sizes[0], maximo=32, reconoce=reconoce)      # sin que el tope de 8 decida nada

    def _ver(self, X, y, dicho) -> int:
        """Las ramas miran cada imagen y su resultado. Devuelve desde cuál se aprende, y corrige lo dicho si se abrió otra."""
        i0 = 0
        for i in range(len(y)):
            antes = self.suf.cerrada
            self.ram.ver(X[i].astype(float))
            # acertar paga 1 y errar cuesta 1; cada imagen cuesta 1: una oportunidad por imagen
            self.suf.paso(0.0 if dicho[i] == y[i] else -2.0, 1.0)
            _, otra = self.ram.paso(self.suf, antes, self.suf.cerrada)
            if otra:
                i0 = i + 1
                if i0 < len(y):
                    dicho[i0:] = np.argmax(self.forward(X[i0:])[-1], 1)
        return i0

    def train_batch(self, X, y):
        E = self.forward(X)
        dicho, su = np.argmax(E[-1], 1), self.sueno
        i0 = self._ver(X, y, dicho) if self.ram is not None else 0
        aprende = i0 < len(y) and (self.ram is None or not self.suf.cerrada)
        if aprende:
            if i0:
                E = self.forward(X[i0:])
            n, yb = len(y) - i0, y[i0:]
            T = np.zeros((n, self.sizes[-1]), self.f32)
            T[np.arange(n), yb] = 1.0
            if su is not None:
                su.vigilia(E[0], yb)
                su.hip.error_real(yb, error_de_anticipacion(E[-1], yb))
            cambio = self._plasticidad(E, T, despierto=True, medir=True)
            if su is not None:
                if su.vig.vigilia(n, cambio) and self.fija is None:
                    su.vig.sondear(su.hip, self._error_sonda)
                    if self.got.sonda(su.vig.N, su.vig.theta_on, su.vig.theta_off):
                        su.vig.habituar()
                self.got.evento(n)
        if su is not None:
            lote = len(y)
            while self.got.cuota >= lote:
                g = su.generar(lote)
                if g is None:               # todavía no hay nada maduro que repasar: se debe
                    break
                self.got.cuota -= lote
                self.got.al_maximo += lote if self.got.rho >= self.got.maximo else 0
                self._repasar(*g)
                su.repasos += lote
        return dicho

    # -------------------------------------------------- examen con ramas: sin etiqueta y sin fallos, la elige lo que se ve
    def salida(self, X):
        if self.ram is None or not self.ram.R:
            return super().salida(X)
        S, V = self.por_rama(X)
        return S[V.argmax(1), np.arange(len(X))]

    def por_rama(self, X):
        R, g = self.ram.R, [w.copy() for w in self.ram.vivos]
        S = []
        for r in R:
            for w, a in zip(self.ram.vivos, r.pesos):
                w[...] = a
            S.append(self.forward(X)[-1])
        for w, a in zip(self.ram.vivos, g):
            w[...] = a
        V = np.stack([r.visto / max(float(np.linalg.norm(r.visto)), 1e-9) for r in R])
        return np.stack(S), X @ V.T

    def cerrar(self):
        """Fin de la corriente: lo que sabe la rama abierta cuenta."""
        r = self.ram.actual
        if r is None:
            self.ram.guardar(self.suf.cerrada)
        else:
            for a, w in zip(r.pesos, self.ram.vivos):
                a[...] = w


def hp_sueno() -> dict:
    return {k: v for k, v in SUENO_DEFECTO.items() if k not in ("seguro", "bloque", "repasos_por_paso")}


def red(forma: str, sizes, eta: float, semilla: int, rho: float = 0.0, op: dict | None = None):
    """op: lo que fija el piloto, {"goteo": {...}, "reconoce": ...}."""
    op, kw = op or {}, dict(salida="logodds", modos_eps=0.3)
    if forma == "ninguno":
        return XE.RedTasas(sizes, "h3c", eta, semilla, **kw)
    if forma == "bloque":
        return XE.RedTasas(sizes, "h3c", eta, semilla, sueno=hp_sueno(), **kw)
    if forma == "goteo":
        return ConRepaso(sizes, "h3c", eta, semilla, sueno=hp_sueno(), rho=None, goteo=op.get("goteo"), **kw)
    if forma == "acoplado":
        return ConRepaso(sizes, "h3c", eta, semilla, sueno=hp_sueno(), rho=rho, **kw)
    if forma in ("ram_tod", "ram_sal"):
        return ConRepaso(sizes, "h3c", eta, semilla, ramas=forma[4:], reconoce=op.get("reconoce"), **kw)
    if forma == "ram_sal_aco":
        return ConRepaso(sizes, "h3c", eta, semilla, sueno=hp_sueno(), rho=rho, ramas="sal", reconoce=op.get("reconoce"), **kw)
    raise ValueError(forma)


def lista(banco: str, semilla: int):
    """Tareas, tamaños y lote. Las mismas que exp_externo.correr; pcorto es solo para el piloto."""
    _, ytr, _, yte = XE.mnist()
    if banco == "pcorto":
        T = XE.tareas("pmnist_hlop", semilla, ytr, yte)
        return [dict(t, orden=t["orden"][:3000], test=t["test"][:2000]) for t in T[:8]], [784, 256, 256, 10], 10
    q = XE.BANCOS[banco]
    a, b = q["med"]
    return XE.tareas(banco, semilla, ytr, yte)[a:b], [784, *q["ocultas"], 10], q["lote"]


def una(banco: str, forma: str, semilla: int, rho: float = 0.0, op: dict | None = None) -> dict:
    Xtr, ytr, Xte, yte = XE.mnist()
    T, sizes, B = lista(banco, semilla)
    net = red(forma, sizes, ETA[banco], 20_000 + semilla, rho, op)
    ver = lambda t, X: X if t["perm"] is None else X[:, t["perm"]]  # noqa: E731
    acierto = lambda f, t: float((np.argmax(f(ver(t, Xte[t["test"]])), 1) == yte[t["test"]]).mean())  # noqa: E731
    abierta = lambda X: net.forward(X)[-1]  # noqa: E731
    t0, linea, recien, n = time.process_time(), [], [], 0
    for t in T:
        ok = []
        for i in range(0, len(t["orden"]), B):
            j = t["orden"][i:i + B]
            ok.append(net.train_batch(ver(t, Xtr[j]), ytr[j]) == ytr[j])
            n += len(j)
        linea.append(float(np.mean(np.concatenate(ok))))
        recien.append(acierto(abierta, t))
    out = {"banco": banco, "forma": forma, "semilla": semilla, "rho": rho, "muestras": n}
    ram = getattr(net, "ram", None)
    if ram is not None:
        net.cerrar()
        m, el = [], []
        for t in T:
            S, V = net.por_rama(ver(t, Xte[t["test"]]))
            A = (np.argmax(S, 2) == yte[t["test"]]).mean(1)
            m.append(float(A.max()))
            el.append(float((V.argmax(1) == A.argmax()).mean()))
        out.update(ramas=len(ram.R), completas=sum(r.alcanza for r in ram.R), si_supiera_cual=float(np.mean(m)), elige_la_mejor=float(np.mean(el)))
    out.update(A=float(np.mean([acierto(net.salida, t) for t in T])), en_linea=float(np.mean(linea)), recien=float(np.mean(recien)))
    spk = net.actividad(ver(T[-1], Xte[:500]))
    out["repasos"] = out["muestras_sonda"] = out["guardados"] = 0
    if net.sueno is not None:
        s = net.sueno.resumen()
        out.update(repasos=s["repasos"], muestras_sonda=s["muestras_sonda"], guardados=net.sueno.hip.guardados, bytes_memoria=s["bytes_memoria"])
    # propagaciones y su precio en spikes por muestra; aparte, el giro dentado, que hoy no se cobra (README 6.38)
    out["spikes_por_muestra"] = float(spk * (2 * n + out["repasos"] + out["muestras_sonda"]) / n)
    out["giro_por_muestra"] = XE.SPK_POR_UNIDAD * K_DG if net.sueno is not None else 0.0
    out["cpu_s"] = time.process_time() - t0
    return out


def _guardar(f: pathlib.Path, r: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r, indent=1, ensure_ascii=False))


def banco(b: str, formas: str, a: int, z: int, op: dict | None = None, donde: str = "bancos") -> None:
    op = op if op is not None else criterios()["eleccion"]
    for s in range(a, z):
        for x in formas.split(","):
            f = SALIDA / donde / b / x / f"s{s}.json"
            if f.exists():
                continue
            rho = 0.0
            if x.endswith("aco") or x == "acoplado":
                r = json.loads((SALIDA / donde / b / "bloque" / f"s{s}.json").read_text())
                rho = r["repasos"] / r["muestras"]
            r = una(b, x, s, rho, op)
            _guardar(f, r)
            print(b, x, s, {k: round(v, 3) for k, v in r.items() if isinstance(v, (int, float)) and k != "semilla"}, flush=True)


PILOTO = {**{f"goteo_{m}": ("goteo", {"goteo": {"maximo": float(m)}}) for m in (2, 4, 8)},
          "ram_tod": ("ram_tod", {}), "ram_tod_previo": ("ram_tod", {"reconoce": "previo"})}


def piloto() -> None:
    """Semillas piloto: solo eligen la tasa máxima del goteo y la forma de reconocer."""
    for b, (a, z) in (("smnist_mir", (100, 106)), ("pcorto", (100, 103))):
        for s in range(a, z):
            for x, (forma, op) in {"bloque": ("bloque", {}), "ninguno": ("ninguno", {}), **PILOTO}.items():
                f = SALIDA / "piloto" / b / x / f"s{s}.json"
                if not f.exists():
                    _guardar(f, una(b, forma, s, 0.0, op))
                r = json.loads(f.read_text())
                print(b, x, s, {k: round(r[k], 3) for k in ("A", "en_linea", "repasos", "muestras_sonda", "ramas") if k in r}, flush=True)


def fijar() -> None:
    """La regla del piloto, antes de medir."""
    C = criterios()
    if C.get("eleccion"):
        return
    A = lambda x: float(np.mean([np.mean([json.loads(f.read_text())["A"] for f in sorted((SALIDA / "piloto" / b / x).glob("s*.json"))])  # noqa: E731
                                 for b in ("smnist_mir", "pcorto")]))
    R = lambda x: float(np.mean([json.loads(f.read_text())["repasos"] for f in (SALIDA / "piloto" / "smnist_mir" / x).glob("s*.json")]))  # noqa: E731
    G = {m: {"A": A(f"goteo_{m}"), "repasos": R(f"goteo_{m}")} for m in (2, 4, 8)}
    tope = 1.25 * R("bloque")
    m = max([m for m in G if G[m]["repasos"] <= tope], key=lambda m: G[m]["A"], default=2)
    r = {x: A(x) for x in ("ram_tod", "ram_tod_previo")}
    C["eleccion"] = {"goteo": {"maximo": float(m)}, "reconoce": "previo" if r["ram_tod_previo"] > r["ram_tod"] else None}
    C["eleccion_por"] = {"goteo": G, "bloque": {"A": A("bloque"), "repasos": R("bloque")}, "ramas": r}
    CRIT.write_text(json.dumps(C, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(C["eleccion"], ensure_ascii=False), json.dumps(C["eleccion_por"], ensure_ascii=False))


# ---------------------------------------------------------------------- W4
def w4(conds: str, a: int, z: int) -> None:
    import exp_desafios as X
    import exp_necesaria as N
    for s in range(a, z):
        for c in conds.split(","):
            f = SALIDA / "w4" / c / f"s{s}.json"
            if not f.exists():
                r = N.vida_w4(X.CONDICIONES[c], s)
                _guardar(f, r)
                print("w4", c, s, {k: round(float(v), 4) for k, v in N.medidas("w4", r).items()}, r.get("suenos"), flush=True)


# ---------------------------------------------------------------------- lectura, con la regla 9
def _pares(D: pathlib.Path, a: str, b: str, sem, saca):
    q = [{int(f.stem[1:]): json.loads(f.read_text()) for f in (D / c).glob("s*.json")} for c in (a, b)]
    S = [s for s in sorted(set(q[0]) & set(q[1])) if any(i <= s < j for i, j in sem)]
    return [[saca(m[s]) for s in S] for m in q]


def leer() -> dict:
    import exp_desafios as X
    import exp_necesaria as N
    C, out = criterios(), {"bancos": {}, "w4": {}, "vida": {}}
    for b in C["bancos"]["semillas"]:
        D, sem = SALIDA / "bancos" / b, list(C["bancos"]["semillas"][b].values())
        o = out["bancos"][b] = {}
        for x in FORMAS:
            q, _ = _pares(D, x, x, sem, lambda r: r)
            if q:
                o[x] = {k: float(np.mean([r[k] for r in q])) for k in ("A", "en_linea", "recien", "repasos", "muestras_sonda", "guardados", "ramas",
                                                                      "si_supiera_cual", "elige_la_mejor", "spikes_por_muestra") if k in q[0]}
                o[x]["spikes_con_giro"] = float(np.mean([r["spikes_por_muestra"] + r["giro_por_muestra"] for r in q]))
        for x, y in C["bancos"]["comparaciones"]:
            p, q = _pares(D, x, y, sem, lambda r: r)
            if len(p) > 1:
                o[f"{x} contra {y}"] = {"A": X.comparar([r["A"] for r in p], [r["A"] for r in q], techo=True),
                                        "en_linea": X.comparar([r["en_linea"] for r in p], [r["en_linea"] for r in q], techo=True)}
    for x, y in C["w4"]["comparaciones"]:
        p, q = _pares(SALIDA / "w4", x, y, list(C["w4"]["semillas"].values()), lambda r: N.medidas("w4", r))
        if len(p) > 1:
            out["w4"][f"{x} contra {y}"] = {k: X.comparar([r[k] for r in p], [r[k] for r in q], techo=k == "anticipacion") for k in ("vida", "anticipacion", "gasto")}
    K, V = X.criterios(), {g: list(v.values()) for g, v in C["vida"]["semillas"].items()}
    L = lambda g, c: X.cargar(g, c, V[g])  # noqa: E731
    for x, y in C["vida"]["comparaciones"]:
        A, B = L("secuencia", x), L("secuencia", y)
        o = out["vida"][f"{x} contra {y}"] = {"visitas": X.leer_visitas(A, B, techo=True), "aprender": X.leer_aprender("secuencia", A, B, K),
                                              "quietud": {g: X.leer_quietud(L(g, x), L(g, y), techo=True) for g in ("quietud", "quietud_carro")}}
        S = [s for s in sorted(set(A) & set(B)) if X.fase(A[s], "carro")["domina"] and X.fase(B[s], "carro")["domina"]]
        if len(S) > 1:
            o["carro_tras_los_nuevos"] = X.comparar(*([X.fase(R[s], "alto")["sabe"]["carro"]["acierto"] for s in S] for R in (A, B)), techo=True)
            o["repasos"] = [float(np.mean([R[s]["sueno"]["repasos"] for s in S])) for R in (A, B)]
    _guardar(SALIDA / "informe.json", out)
    print(json.dumps(X._redondo(out), indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "banco":
        banco(sys.argv[2], sys.argv[3], *map(int, sys.argv[4].split("-")))
    elif c == "w4":
        w4(sys.argv[2], *map(int, sys.argv[3].split("-")))
    else:
        {"piloto": piloto, "fijar": fijar, "leer": leer}[c]()
