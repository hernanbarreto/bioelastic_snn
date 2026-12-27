"""¿Hace falta dormir? Sondeo por función, en los bancos, con semillas piloto. Nada de acá decide: fija qué preinscribir.

1. Repasar. Ramas sin sueño contra el sueño del default. El error es el fallo, sin etiqueta de tarea. Cada rama guarda la salida («sal») o la
   red entera («tod»). Al examinar no hay etiqueta ni fallo: la rama la elige lo que se ve («visto», el parecido con lo que esa rama vio) o la
   propia salida («seguro», la que responde más fuerte). Cotas, que no son formas posibles: con «aviso» el banco le dice cuándo cambió la tarea,
   y «oráculo» le dice qué rama usar. Si ni con la cota alcanza al sueño, las ramas no lo reemplazan.
2. Dormir contra repasar de a poco. El mismo hipocampo, la misma alarma y el mismo criterio de reparado; en lugar de un bloque sin mundo,
   k lotes de repaso con cada lote de vida («poco1», «poco4»). Al terminar la corriente la red descansa: se mide antes («A») y después de
   terminar lo que quedó pendiente («A_descansada»). «siempre1», «siempre2»: k lotes con cada lote, sin sondas ni alarma. «final8000»: no
   repasa en la vida, y repasa 8 000 juntos en el descanso del final.

  python experiments/diag_dormir.py correr smnist duerme,despierta,poco1 100 105
  python experiments/diag_dormir.py leer
Bancos: smnist (smnist_mir entero), pcorto (pmnist con 8 tareas de 3 000 imágenes, 256-256 y tasa 0.1: el
pmnist entero son horas, y con pocas imágenes la tasa del banco, 0.01, no llega a aprender).
"""
from __future__ import annotations

import json
import sys

import examen as EX
import exp_externo as XE
import numpy as np

from bioelastic.dendritas.proyeccion import error_de_anticipacion
from bioelastic.mundo.ramas import Ramas
from bioelastic.mundo.suficiencia import Suficiencia

DESTINO = XE.RAIZ / "results" / "desafios" / "sondeo_dormir"
ETA = {"smnist": 0.03, "pcorto": 0.1}


class Repartida(XE.RedTasas):
    """El sueño del default sin bloque: mientras dura la alarma, k lotes de repaso con cada lote de vida."""

    def __init__(self, *a, k: int = 1, siempre: bool = False, **kw):
        super().__init__(*a, **kw)
        self.k, self.siempre, self.alarma, self.hechos, self.desde = k, siempre, False, 0, 0
        self.lotes_con_repaso = 0

    def train_batch(self, X, y):
        E = self.forward(X)
        T = np.zeros((len(y), self.sizes[-1]), self.f32)
        T[np.arange(len(y)), y] = 1.0
        su, vig = self.sueno, self.sueno.vig
        su.vigilia(E[0], y)
        su.hip.error_real(y, error_de_anticipacion(E[-1], y))
        cambio = self._plasticidad(E, T, despierto=True, medir=True)
        toca = vig.vigilia(len(y), cambio)
        if self.siempre:
            if self.k:
                self._un_poco(len(y))
        elif self.alarma:
            self._con_alarma(len(y))
        elif toca and vig.sondear(su.hip, self._error_sonda):
            self.alarma, self.hechos, self.desde = True, 0, 0
            su.suenos += 1
        return np.argmax(E[-1], 1)

    def _con_alarma(self, lote):
        vig = self.sueno.vig
        self._un_poco(lote)
        if self.desde >= vig.chequeo or self.hechos >= vig.max_repasos:
            self.desde = 0
            if vig.rechequear(self._error_sonda):
                self.alarma = False
            elif self.hechos >= vig.max_repasos:
                vig.habituar()
                self.alarma = False

    def descansar(self, lote=10, repasos=0):
        while self.alarma:
            self._con_alarma(lote)
        self.k = max(self.k, 1)
        for _ in range(repasos // (lote * self.k)):
            self._un_poco(lote)

    def _un_poco(self, lote):
        self.lotes_con_repaso += 1
        for _ in range(self.k):
            g = self.sueno.generar(lote)
            if g is None:
                return
            self._repasar(*g)
            self.hechos += len(g[1])
            self.desde += len(g[1])
            self.sueno.repasos += len(g[1])


class ConRamas(XE.RedTasas):
    """Las ramas del cerebro (ramas.py, suficiencia.py) en un banco: cada imagen es un paso y una oportunidad, y errarla es un fallo."""

    def __init__(self, sizes, *a, donde: str = "sal", aviso: bool = False, reposo: bool = True, reconoce=None, **kw):
        super().__init__(sizes, *a, **kw)
        L = self.L
        vivos = [self.W[L], self.b[L]] if donde == "sal" else [*self.W[1:], *self.b[1:]]
        self.aviso, self.reposo, self.elige = aviso, reposo, "visto"
        self.suf, self.ram = Suficiencia(), Ramas(vivos, sizes[0], reconoce=reconoce)
        self.nueva = [w.copy() for w in vivos]
        self.descanso = 0

    def cambia_la_tarea(self):
        """Solo con aviso: guarda lo que sabía y empieza una rama nueva, copia de la abierta."""
        self.ram.guardar(True)
        self.ram.actual = None
        self.ram._desde(np.zeros_like(self.ram.propio))
        self.ram.abre = 0

    def train_batch(self, X, y):
        E = self.forward(X)
        dicho = np.argmax(E[-1], 1)
        i0 = 0
        for i in range(len(y)):
            if self.aviso:
                self.ram.abre += 1
                self.ram.propio += (X[i] / max(np.linalg.norm(X[i]), 1e-9) - self.ram.propio) / self.ram.abre
                continue
            antes = self.suf.cerrada
            self.ram.ver(X[i].astype(float))
            # acertar paga 1 y errar cuesta 1; cada imagen cuesta 1: una oportunidad por imagen
            self.suf.paso(0.0 if dicho[i] == y[i] else -2.0, 1.0)
            _, otra = self.ram.paso(self.suf, antes, self.suf.cerrada)
            if otra:
                i0 = i + 1
                dicho[i0:] = np.argmax(self.forward(X[i0:])[-1], 1) if i0 < len(y) else dicho[i0:]
        if i0 < len(y) and not (self.reposo and self.suf.cerrada):
            E = self.forward(X[i0:])
            T = np.zeros((len(y) - i0, self.sizes[-1]), self.f32)
            T[np.arange(len(y) - i0), y[i0:]] = 1.0
            self._plasticidad(E, T)
        else:
            self.descanso += 1
        return dicho

    def al_final(self):
        if self.ram.actual is None:
            self.ram.guardar(self.suf.cerrada)
        else:
            for a, w in zip(self.ram.actual.pesos, self.ram.vivos):
                a[...] = w

    def por_rama(self, X):
        """Las salidas de cada rama y el parecido de cada imagen con lo que vio cada una. No deja nada cambiado."""
        g = [w.copy() for w in self.ram.vivos]
        S = []
        for r in self.ram.R:
            for w, a in zip(self.ram.vivos, r.pesos):
                w[...] = a
            S.append(self.forward(X)[-1])
        for w, a in zip(self.ram.vivos, g):
            w[...] = a
        V = np.stack([r.visto / max(np.linalg.norm(r.visto), 1e-9) for r in self.ram.R])
        return np.stack(S), (X @ V.T) / np.maximum(np.linalg.norm(X, axis=1), 1e-9)[:, None]


def red(forma: str, sizes, eta: float, semilla: int):
    kw = dict(salida="logodds", modos_eps=0.3)
    s = {**EX.hp_sueno()}
    if forma == "despierta":
        return XE.RedTasas(sizes, "h3c", eta, semilla, **kw)
    if forma == "duerme":
        return XE.RedTasas(sizes, "h3c", eta, semilla, sueno=s, **kw)
    if forma.startswith(("poco", "siempre", "final")):
        n = int(forma.lstrip("abcdefghijklmnopqrstuvwxyz") or 1)
        return Repartida(sizes, "h3c", eta, semilla, sueno=s, k=0 if forma.startswith("final") else n, siempre=not forma.startswith("poco"), **kw)
    if forma.startswith("ram_"):           # ram_sal, ram_tod; _aviso; _rec
        p = forma.split("_")
        return ConRamas(sizes, "h3c", eta, semilla, donde=p[1], aviso="aviso" in p, reconoce="previo" if "rec" in p else None, **kw)
    raise SystemExit(f"forma {forma!r}")


def lista(banco: str, semilla: int):
    Xtr, ytr, Xte, yte = XE.mnist()
    if banco == "smnist":
        return XE.tareas("smnist_mir", semilla, ytr, yte), [784, 400, 400, 10]
    T = XE.tareas("pmnist_hlop", semilla, ytr, yte)
    return [dict(t, orden=t["orden"][:3000], test=t["test"][:2000]) for t in T[:8]], [784, 256, 256, 10]


def una(banco: str, forma: str, semilla: int) -> dict:
    Xtr, ytr, Xte, yte = XE.mnist()
    T, sizes = lista(banco, semilla)
    net = red(forma, sizes, ETA[banco], 20_000 + semilla)
    ver = lambda t, X: X if t["perm"] is None else X[:, t["perm"]]  # noqa: E731
    con = isinstance(net, ConRamas)
    linea, diag = [], []
    for k, t in enumerate(T):
        if con and net.aviso and k:
            net.cambia_la_tarea()
        ok = []
        for i in range(0, len(t["orden"]), 10):
            j = t["orden"][i:i + 10]
            ok.append(net.train_batch(ver(t, Xtr[j]), ytr[j]) == ytr[j])
        linea.append(float(np.mean(np.concatenate(ok))))
        diag.append(float((np.argmax(net.salida(ver(t, Xte[t["test"]])), 1) == yte[t["test"]]).mean()))
    out = {"banco": banco, "forma": forma, "semilla": semilla, "en_linea": float(np.mean(linea)), "recien": float(np.mean(diag)), "por_tarea": linea}
    if con:
        net.al_final()
        r = {"visto": [], "seguro": [], "oraculo": [], "elige_bien": []}
        for k, t in enumerate(T):
            y = yte[t["test"]]
            S, V = net.por_rama(ver(t, Xte[t["test"]]))
            A = np.argmax(S, 2) == y                    # rama x imagen
            v, c = V.argmax(1), S.max(2).argmax(0)
            n = np.arange(len(y))
            r["visto"].append(float(A[v, n].mean()))
            r["seguro"].append(float(A[c, n].mean()))
            mejor = int(A.mean(1).argmax())
            r["oraculo"].append(float(A[mejor].mean()))
            r["elige_bien"].append(float((v == mejor).mean()))
        out.update({x: float(np.mean(q)) for x, q in r.items()}, ramas=len(net.ram.R), completas=sum(q.alcanza for q in net.ram.R),
                   reposo=net.descanso * 10 / sum(len(t["orden"]) for t in T), A=float(np.mean(r["visto"])))
    else:
        A = lambda: float(np.mean([(np.argmax(net.salida(ver(t, Xte[t["test"]])), 1) == yte[t["test"]]).mean() for t in T]))  # noqa: E731
        out["A"] = A()
        if isinstance(net, Repartida):
            net.descansar(repasos=int(forma[5:]) if forma.startswith("final") else 0)
            out["A_descansada"] = A()
        if net.sueno is not None:
            s = net.sueno.resumen()
            out.update({x: s[x] for x in ("suenos", "repasos", "sondas", "muestras_sonda", "bytes_memoria")},
                       lotes_con_repaso=getattr(net, "lotes_con_repaso", None))
    return out


def correr(banco: str, formas: str, a: int, b: int) -> None:
    for s in range(a, b):
        for forma in formas.split(","):
            f = DESTINO / banco / forma / f"s{s}.json"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(una(banco, forma, s), indent=1, ensure_ascii=False))
            r = json.loads(f.read_text())
            print(banco, forma, s, {k: round(v, 3) for k, v in r.items() if isinstance(v, (int, float)) and k != "semilla"}, flush=True)


def leer() -> None:
    from exp_desafios import ic
    for d in sorted(DESTINO.glob("*")):
        R = {f.name: {int(p.stem[1:]): json.loads(p.read_text()) for p in f.glob("s*.json")} for f in sorted(d.glob("*")) if f.is_dir()}
        B = R["duerme"]
        for f, q in R.items():
            S = sorted(set(q) & set(B))
            if not S:
                continue
            x = np.array([q[s]["A"] - B[s]["A"] for s in S])
            print(d.name, f"{f:16s} n {len(S)}", {k: round(float(np.mean([q[s][k] for s in S])), 3) for k in
                  ("A", "A_descansada", "en_linea", "recien", "seguro", "oraculo", "elige_bien", "ramas", "reposo", "repasos", "bytes_memoria") if k in q[S[0]]},
                  "A contra duerme", round(float(x.mean()), 3), [round(z, 3) for z in ic(x, 0.95)] if len(S) > 1 and f != "duerme" else "")


if __name__ == "__main__":
    if sys.argv[1] == "leer":
        leer()
    else:
        correr(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
