"""Comprobación de identidad bit a bit de la percepción entre dos commits.

  python experiments/battery/identidad.py <commit> <salida.npz>     (un commit por proceso)
  python experiments/battery/identidad.py comparar <a.npz> <b.npz>
  python experiments/battery/identidad.py equivalencia <a.npz> <b.npz>   (escribe la equivalencia)
  python experiments/battery/identidad.py pruebas <commit>                (un commit por proceso)
  python experiments/battery/identidad.py equivalencia_arbol <a.npz> <b.npz>

Con la configuración por defecto, sobre una muestra: la red depth2 entrenada con 1 000
imágenes de MNIST (sus decisiones y potenciales en 300 del test), V1 sin etiquetas con 500
imágenes de Omniglot (los códigos de 20) y la red de texto con 5 000 bytes (sus decisiones y
probabilidades en 1 000 bytes siguientes). Si todo es idéntico bit a bit, la batería puede
reusar entre esos commits la cache de percepción y los resultados de las pruebas que no
usan el Thinker (lo declara en results/bateria/equivalencias.json).

Las pruebas que la muestra no cubre (usan el Thinker, que depende de `BioElasticNet`, o un
perfil de opciones) se repiten con `pruebas` a escala reducida y semilla 0 en cada commit. Si
además dan lo mismo salvo los tiempos, `equivalencia_arbol` declara equivalentes los dos
árboles bioelastic/ y el informe hereda todas las pruebas. Es una muestra: no prueba que la
corrida completa dé lo mismo, sólo que los caminos de código que recorre la escala reducida
no cambiaron.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def muestra(commit: str, salida: str):
    from battery import version
    info = version.preparar(commit)
    from bioelastic import BioElasticNet, Cortex, FeatureArea, TextEncoder
    from battery import lenguaje, omniglot, percepcion
    out = {}
    Xtr, ytr, Xte, _ = percepcion.mnist()
    E = percepcion.encoder()
    net = Cortex((28, 28, 1), 10, seed=0, **percepcion.DEPTH2)
    for i in np.random.default_rng(0).permutation(len(Xtr) - 5000)[:1000]:
        net.step(E(Xtr[i]), int(ytr[i]))
    for a in net.areas:
        a._cache = None
    pred, pot = [], []
    for x in Xte[:300]:
        pred.append(net.forward(E(x))); pot.append(np.asarray(net._V, dtype=np.float32).copy())
    out["cortex_pred"] = np.array(pred); out["cortex_V"] = np.stack(pot)
    X, _, _ = omniglot.cargar_fondo()
    area = FeatureArea((28, 28, 1), seed=100, **omniglot.V1)
    Eo = omniglot._encoder()
    for i in range(500):
        area.encode(Eo(X[i])); area.learn(None)
    out["v1_codigos"] = np.stack([area.encode(Eo(X[i])) for i in range(500, 520)])
    data = TextEncoder()(lenguaje.CORPUS.read_bytes()[:6001])
    tn = BioElasticNet(256, 256, seed=0, **lenguaje.CFG)
    for t in range(5000):
        tn.forward(int(data[t])); tn.teach(int(data[t + 1]))
    tp, pp = [], []
    for t in range(5000, 6000):
        tp.append(tn.forward(int(data[t]))); pp.append(tn.readout.probs(tn._last.V).astype(np.float64))
    out["texto_pred"] = np.array(tp); out["texto_p"] = np.stack(pp)
    np.savez(salida, commit=np.array(info["sha"]), **out)


def comparar(a: str, b: str) -> dict:
    za, zb = np.load(a), np.load(b)
    res = {}
    for k in za.files:
        if k == "commit":
            continue
        x, y = za[k], zb[k]
        res[k] = bool(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes())
    return dict(identico=all(res.values()), por_parte=res, commits=[str(za["commit"]), str(zb["commit"])])


def equivalencia(a_npz: str, b_npz: str) -> dict:
    """Si las dos muestras son idénticas bit a bit y las huellas de percepción difieren,
    registra en results/bateria/equivalencias.json que la del segundo commit equivale a la
    del primero (el informe hereda entonces las pruebas de percepción con opciones por
    defecto)."""
    import json
    import time
    from battery import version
    r = comparar(a_npz, b_npz)
    ca, cb = r["commits"]
    ha, hb = version.huella_percepcion(ca), version.huella_percepcion(cb)
    r.update(huellas=[ha, hb], escrita=False)
    if r["identico"] and ha != hb:
        eq = json.loads(version.EQUIVALENCIAS.read_text()) if version.EQUIVALENCIAS.exists() else {}
        eq.setdefault("percepcion", {})[hb] = dict(
            igual_a=ha, commits=[ca, cb], comprobacion=r["por_parte"], fecha=time.strftime("%Y-%m-%d %H:%M"),
            metodo="battery/identidad.py: depth2 con 1 000 imágenes de MNIST (decisiones y potenciales en 300 del "
                   "test), V1 con 500 de Omniglot (códigos de 20) y red de texto con 5 000 bytes (decisiones y "
                   "probabilidades en 1 000), configuración por defecto, idénticos bit a bit")
        version.EQUIVALENCIAS.parent.mkdir(parents=True, exist_ok=True)
        version.EQUIVALENCIAS.write_text(json.dumps(eq, indent=1, ensure_ascii=False) + "\n")
        r["escrita"] = True
    return r


ESCALA_PRUEBAS = 0.1
RAIZ_PRUEBAS = Path(__file__).resolve().parents[2] / "ext_data" / "identidad" / "pruebas"


def no_cubiertas(p) -> bool:
    """Las pruebas que la muestra de percepción no cubre: usan el Thinker o un perfil de
    opciones (son las que `exp_battery._herencia` no hereda por percepción)."""
    return bool(p.perfiles or p.usa_thinker or p.perfil != "defecto")


def pruebas(commit: str, escala: float = ESCALA_PRUEBAS, raiz: Path = RAIZ_PRUEBAS) -> str:
    """Repite a escala reducida, con la semilla 0, cada prueba no cubierta por la muestra de
    percepción, con su validación y sus controles, y guarda los resultados crudos en
    <raiz>/bateria/<commit>/ (reanudable). Un commit por proceso."""
    from battery import version
    info = version.preparar(commit)
    from battery import almacen as alm, registro
    a = alm.Almacen(info["commit"], raiz)
    for p in registro.pruebas():
        if not no_cubiertas(p):
            continue
        _, sel, _ = registro.correr(p, a, escala, [0], log=lambda m: print(m, flush=True))
        if sel and sel.get("elegida"):
            registro.controles(p, a, escala, sel, [0], log=lambda m: print(m, flush=True))
    return info["sha"]


def _sin_tiempos(x):
    if isinstance(x, dict):
        return {k: _sin_tiempos(v) for k, v in x.items() if k != "segundos"}
    if isinstance(x, list):
        return [_sin_tiempos(v) for v in x]
    return x


def comparar_pruebas(a: str, b: str, raiz: Path = RAIZ_PRUEBAS) -> dict:
    """Compara los resultados crudos de `pruebas` de dos commits (etiquetas de 12 caracteres),
    todo salvo los tiempos. Idéntico si son los mismos archivos y el mismo contenido."""
    import json
    da, db = Path(raiz) / "bateria" / a, Path(raiz) / "bateria" / b
    fa = sorted(str(p.relative_to(da)) for p in da.rglob("s*.json"))
    fb = sorted(str(p.relative_to(db)) for p in db.rglob("s*.json"))
    distintos = [f for f in sorted(set(fa) & set(fb))
                 if _sin_tiempos(json.loads((da / f).read_text())) != _sin_tiempos(json.loads((db / f).read_text()))]
    solo = sorted(set(fa) ^ set(fb))
    return dict(identico=bool(fa) and not distintos and not solo, archivos=len(fa), distintos=distintos,
                solo_en_uno=solo)


def equivalencia_arbol(a_npz: str, b_npz: str, raiz: Path = RAIZ_PRUEBAS) -> dict:
    """Si la muestra de percepción es idéntica bit a bit (`comparar`) y las pruebas no
    cubiertas por ella dan lo mismo a escala reducida (`comparar_pruebas`), registra en
    results/bateria/equivalencias.json que el árbol bioelastic/ del segundo commit equivale al
    del primero: el informe hereda entonces todas las pruebas (también las del Thinker)."""
    import json
    import time
    from battery import version
    r = comparar(a_npz, b_npz)
    ca, cb = r["commits"]
    rp = comparar_pruebas(ca[:12], cb[:12], raiz)
    ta, tb = version.arbol_bioelastic(ca), version.arbol_bioelastic(cb)
    out = dict(percepcion=r, pruebas=rp, arboles=[ta, tb], escrita=False)
    if r["identico"] and rp["identico"] and ta != tb:
        eq = json.loads(version.EQUIVALENCIAS.read_text()) if version.EQUIVALENCIAS.exists() else {}
        eq.setdefault("arbol", {})[tb] = dict(
            igual_a=ta, commits=[ca, cb], comprobacion=dict(percepcion=r["por_parte"], pruebas=rp["archivos"]),
            fecha=time.strftime("%Y-%m-%d %H:%M"),
            metodo=(f"battery/identidad.py: la muestra de percepción idéntica bit a bit y las pruebas que usan el "
                    f"Thinker o un perfil de opciones (con validación y controles) repetidas a escala "
                    f"{ESCALA_PRUEBAS:g} con la semilla 0: {rp['archivos']} resultados crudos idénticos salvo los "
                    f"tiempos"))
        version.EQUIVALENCIAS.parent.mkdir(parents=True, exist_ok=True)
        version.EQUIVALENCIAS.write_text(json.dumps(eq, indent=1, ensure_ascii=False) + "\n")
        out["escrita"] = True
    return out


if __name__ == "__main__":
    import json
    if sys.argv[1] == "comparar":
        print(json.dumps(comparar(sys.argv[2], sys.argv[3]), indent=1))
    elif sys.argv[1] == "equivalencia":
        print(json.dumps(equivalencia(sys.argv[2], sys.argv[3]), indent=1))
    elif sys.argv[1] == "pruebas":                       # pruebas <commit>
        print(pruebas(sys.argv[2]))
    elif sys.argv[1] == "comparar_pruebas":              # comparar_pruebas <a12> <b12>
        print(json.dumps(comparar_pruebas(sys.argv[2], sys.argv[3]), indent=1))
    elif sys.argv[1] == "equivalencia_arbol":            # equivalencia_arbol <a.npz> <b.npz>
        print(json.dumps(equivalencia_arbol(sys.argv[2], sys.argv[3]), indent=1))
    else:
        muestra(sys.argv[1], sys.argv[2])
