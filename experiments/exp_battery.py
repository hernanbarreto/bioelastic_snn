"""Batería de medición: la red contra experimentos publicados con humanos y animales.

Corre las pruebas de `experiments/battery/` contra el paquete `bioelastic/` de un commit,
guarda cada prueba y semilla en results/bateria/<commit>/ (reanudable: lo hecho se salta),
ingiere los resultados publicados por otras ramas y escribe el perfil en
results/bateria_<commit>.json y .csv, con una tabla compacta por consola.

  python experiments/exp_battery.py correr  [--pruebas id,id] [--semillas 0,1,2] [--commit REF]
                                            [--escala 1.0] [--minutos 9]
  python experiments/exp_battery.py informe [--commit REF]
  python experiments/exp_battery.py listar

`--commit`: cualquier referencia de git (HEAD por defecto). `--minutos`: después de ese
tiempo no se empiezan semillas nuevas (para encadenar corridas cortas). Correr con
OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from battery import version  # noqa: E402  (no importa bioelastic)


def _args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", choices=("correr", "informe", "listar", "criterio_f"))
    ap.add_argument("--pruebas", default="", help="ids separados por coma (por defecto, todas)")
    ap.add_argument("--semillas", default="", help="semillas separadas por coma (por defecto, las de cada prueba)")
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--escala", type=float, default=1.0)
    ap.add_argument("--minutos", type=float, default=None)
    ap.add_argument("--resultados", default=None, help="carpeta de resultados (por defecto results/)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="no rehace las semillas ya guardadas; es lo que hace siempre el almacén (se acepta por "
                         "uniformidad con los otros experimentos)")
    return ap.parse_args(argv)


def _elegidas(todas, spec: str):
    if not spec:
        return todas
    ids = [x.strip() for x in spec.split(",") if x.strip()]
    out = [p for p in todas if p.id in ids or p.clave in ids]
    faltan = [i for i in ids if not any(p.id == i or p.clave == i for p in todas)]
    if faltan:
        raise SystemExit(f"pruebas desconocidas: {faltan}")
    return out


def _herencia(p, info, almacen, escala):
    """Resultados de otro commit para una prueba que no se corrió en este. Tres casos:
      * «arbol»: el árbol bioelastic/ es idéntico (mismo hash git): vale para toda prueba,
        con su validación y sus controles, porque el código medido es el mismo;
      * «arbol_equivalente»: los árboles difieren pero una comprobación de identidad.py
        (percepción bit a bit y las pruebas del Thinker y de perfiles a escala reducida) los
        declaró equivalentes en results/bateria/equivalencias.json: vale para toda prueba;
      * «percepcion»: misma huella de percepción (o equivalencia comprobada bit a bit) y la
        prueba no usa el Thinker ni un perfil de opciones (la comprobación no los cubre).
    Devuelve (crudos, carpeta del otro commit, caso) o (None, None, None)."""
    from battery import almacen as alm
    dirs = sorted(almacen.dir.parent.iterdir()) if almacen.dir.parent.exists() else []
    otros = [d for d in dirs if d.is_dir() and d.name != almacen.dir.name and (d / p.clave).exists()]

    def cargar(d):
        otro = alm.Almacen(d.name, almacen.dir.parent.parent)
        return [c for s in p.semillas if (c := otro.cargar(p.clave, s, p.version, escala)) is not None]
    if not info.get("sucio"):
        propio = version.arbol_bioelastic(info["sha"])
        for caso, mismo in (("arbol", lambda t: t == propio),
                            ("arbol_equivalente",
                             lambda t: version.arbol_equivalente(t) == version.arbol_equivalente(propio))):
            for d in otros:
                if "+" in d.name:
                    continue
                try:
                    if not mismo(version.arbol_bioelastic(d.name)):
                        continue
                except Exception:
                    continue
                if crudos := cargar(d):
                    return crudos, d.name, caso
    if p.perfiles or p.usa_thinker or p.perfil != "defecto":
        return None, None, None
    propia = version.huella_equivalente(version.huella_percepcion(info["sha"]))
    for d in otros:
        try:
            if version.huella_equivalente(version.huella_percepcion(d.name.split("+")[0])) != propia:
                continue
        except Exception:
            continue
        if crudos := cargar(d):
            return crudos, d.name, "percepcion"
    return None, None, None


def informe(info: dict, pruebas, almacen, catalogo, resultados: Path, escala: float, log=print) -> dict:
    from battery import esquema, ingesta, registro
    filas = []
    for p in pruebas:
        crudos = [c for s in p.semillas
                  if (c := almacen.cargar(p.clave, s, p.version, escala)) is not None]
        heredado = caso = None
        if not crudos:
            crudos, heredado, caso = _herencia(p, info, almacen, escala)
        if not crudos:
            continue
        from battery import almacen as alm
        fuente = alm.Almacen(heredado, almacen.dir.parent.parent) if caso in ("arbol", "arbol_equivalente") else almacen
        sel = registro.seleccionar(p, fuente, escala, log=lambda *a: None, calcular=False) if p.configs else None
        ctrl = None
        if sel and sel.get("elegida"):
            crudos = [c for c in crudos if c.get("config") == sel["elegida"]]
            ctrl = registro.controles(p, fuente, escala, sel, limite=0.0, log=lambda *a: None)
        f = registro.fila(p, crudos, sel, catalogo, info["commit"], ctrl)
        if caso == "arbol":
            f["fuente_resultado"] = (f"medicion@{heredado} (heredado: el árbol bioelastic/ de {info['commit']} es "
                                     f"idéntico, mismo hash git)")
            f["commit"] = heredado
        elif caso == "arbol_equivalente":
            f["fuente_resultado"] = (f"medicion@{heredado} (heredado: el árbol bioelastic/ de {info['commit']} es "
                                     f"equivalente según results/bateria/equivalencias.json: percepción idéntica bit "
                                     f"a bit y las pruebas del Thinker y de perfiles de opciones idénticas a escala "
                                     f"reducida)")
            f["commit"] = heredado
        elif caso == "percepcion":
            f["fuente_resultado"] = (f"medicion@{heredado} (heredado: la percepción de {info['commit']} es la misma, "
                                     f"por archivos idénticos o por la comprobación bit a bit de "
                                     f"results/bateria/equivalencias.json, y la prueba no usa el Thinker)")
            f["commit"] = heredado
        filas.append(f)
    filas += ingesta.filas(catalogo)
    for f in filas:
        err = esquema.validar_fila(f)
        if err:
            raise RuntimeError(f"fila inválida {f['prueba']}/{f['variante']}: {err}")
    perfil = esquema.perfil(filas, catalogo)
    otros = {po: esquema.perfil(filas, catalogo, po) for po in esquema.perfiles_presentes(filas)[1:]}
    especies = esquema.por_especie(filas)
    import numpy
    out = dict(meta=dict(commit=info["commit"], sha=info["sha"], sucio=info["sucio"], escala=escala,
                         fecha=time.strftime("%Y-%m-%d %H:%M:%S"), python=platform.python_version(),
                         numpy=numpy.__version__, catalogo=dict(estado=catalogo.get("estado"),
                                                                actualizado=catalogo.get("actualizado")),
                         convenciones=catalogo["convenciones"]),
               perfil=perfil, perfiles_de_opciones=otros, por_especie=especies, filas=filas)
    nombre = f"bateria_{info['commit']}"
    esquema.escribir_json(out, resultados / f"{nombre}.json")
    esquema.escribir_csv(filas, resultados / f"{nombre}.csv")
    esquema.escribir_perfil_csv([perfil, *otros.values()], resultados / f"{nombre}_perfil.csv")
    esquema.escribir_perfiles_csv(filas, resultados / f"{nombre}_perfiles_thinker.csv")
    esquema.escribir_especies_csv(especies, resultados / f"{nombre}_especies.csv")
    log(esquema.tabla(filas))
    log("")
    for tipo in ("equivalentes", "todas"):
        log(f"perfil ({'sólo comparaciones equivalentes' if tipo == 'equivalentes' else 'todas las condiciones'}):")
        if tipo == "todas":
            log(f"  ADVERTENCIA: {esquema.ADVERTENCIA_TODAS}")
        for pf in (perfil, *otros.values()):
            po = pf["perfil_opciones"]
            g = pf[tipo]["global_"]
            if po != "defecto":
                log(f"  con el perfil {po} (en {', '.join(pf['pruebas_con_el_perfil'])}; el resto con las opciones "
                    f"por defecto):")
            for d, v in pf[tipo]["por_dimension"].items():
                log(f"  {d:28s} {v['min']:.2f}" + ("" if f"{v['max']:.2f}" == f"{v['min']:.2f}" else f" a {v['max']:.2f}")
                    + f"  ({', '.join(x['prueba'] for x in v['pruebas'])})")
            if g:
                log(f"  promedio entre dimensiones (convención): {g['min']:.2f}"
                    + ("" if f"{g['max']:.2f}" == f"{g['min']:.2f}" else f" a {g['max']:.2f}")
                    + f", {g['dimensiones']} de {g['de']} dimensiones")
    log("perfil por especie (sólo comparaciones equivalentes, misma métrica, opciones por defecto):")
    for esp, dims in especies["por_dimension"].items():
        for d, v in dims.items():
            log(f"  {esp:16s} {d:28s} {v['min']:.2f}" + ("" if f"{v['max']:.2f}" == f"{v['min']:.2f}" else f" a {v['max']:.2f}")
                + f"  ({', '.join(x['prueba'] for x in v['pruebas'])})")
    log(f"\n-> {resultados / (nombre + '.json')}")
    return out


def criterio_f(info: dict, resultados: Path, log=print) -> dict:
    """El criterio F (lenguaje) con lo que haya de las series de escalado del commit medido:
    results/bateria_lenguaje_criterio_f_<commit>.json y .csv."""
    import csv
    from battery import almacen as alm, esquema, lenguaje as L, lenguaje_escala as LE
    neur = {}
    a = alm.Almacen(info["commit"], resultados)
    for clave in ("blimp__curva_escalado_tope_triple", "blimp__curva_tope_triple_5_4MB_exploratorio"):
        c = a.cargar(clave, 0, 1)
        if c and c.get("medidas"):
            m = c["medidas"]
            for n, v in zip(LE.ESCALAS, m.get("curva_neuronas") or []):
                neur[n] = v
            if m.get("neuronas_5.4MB") is not None:
                neur[LE.N_EXPLORATORIO] = m["neuronas_5.4MB"]
    r = LE.criterio_f(L._huella(), neur)
    r["commit"] = info["commit"]
    nombre = resultados / f"bateria_lenguaje_criterio_f_{info['commit']}"
    esquema.escribir_json(r, nombre.with_suffix(".json"))
    cols = ["mb", "bits_principal", "bits_tope_triple", "bits_kn", "neuronas_tope_triple"]
    with open(nombre.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols + ["tope_triple_menos_kn", "ic95_inf", "ic95_sup", "principal_menos_kn", "ic95_inf",
                           "ic95_sup", "tope_triple_menos_principal", "ic95_inf", "ic95_sup"])
        for f in r["escalas"]:
            fila = ["" if f.get(c) is None else round(f[c], 4) for c in cols]
            for k in ("tope_triple_menos_kn", "principal_menos_kn", "tope_triple_menos_principal"):
                b = f.get(k)
                fila += ["", "", ""] if b is None else [round(b["media"], 4), round(b["ic95"][0], 4), round(b["ic95"][1], 4)]
            w.writerow(fila)
    for f in r["escalas"]:
        t = lambda k: "—" if f.get(k) is None else f"{f[k]:.3f}"
        g = f.get("tope_triple_menos_kn")
        log(f"{f['mb']:>4g} MB  principal {t('bits_principal')}  tope triple {t('bits_tope_triple')}  KN {t('bits_kn')}"
            + ("" if g is None else f"  triple − KN {g['media']:.3f} [{g['ic95'][0]:.3f}; {g['ic95'][1]:.3f}]"))
    for p in r["pasos_tope_triple"]:
        c = p["cambio_bits"]
        log(f"  paso {p['de']:g} → {p['a']:g} MB: {c['media']:+.3f} [{c['ic95'][0]:+.3f}; {c['ic95'][1]:+.3f}]")
    if r["completa"]:
        log(f"brecha se cierra: {r['brecha_se_cierra']}; sigue bajando en 3 escalas: {r['sigue_bajando_en_3_escalas']}; "
            f"llega al tope: {r['satura_tope_triple']}; criterio F cumplido: {r['criterio_f_cumplido']}; "
            f"corresponde 5,4 MB: {r['corresponde_5_4MB']}")
    else:
        log("serie de tope triple incompleta: el criterio no se decide todavía")
    log(f"-> {nombre.with_suffix('.json')}")
    return r


def main(argv=None):
    a = _args(argv)
    info = version.preparar(a.commit)
    from battery import almacen as alm, esquema, registro
    catalogo = esquema.cargar_catalogo()
    todas = registro.pruebas()
    if a.accion == "criterio_f":
        return criterio_f(info, resultados=Path(a.resultados) if a.resultados else alm.RESULTS)
    if a.accion == "listar":
        for p in todas:
            print(f"{p.clave:40s} {p.condicion:9s} semillas={list(p.semillas)}  {p.metrica}")
        return
    pruebas = _elegidas(todas, a.pruebas)
    resultados = Path(a.resultados) if a.resultados else alm.RESULTS
    almacen = alm.Almacen(info["commit"], resultados)
    print(f"commit {info['commit']} (bioelastic desde {info['raiz']})", flush=True)
    if a.accion == "correr":
        limite = time.time() + 60 * a.minutos if a.minutos else None
        semillas = [int(x) for x in a.semillas.split(",")] if a.semillas else None
        pendientes = []
        for p in pruebas:
            print(f"{p.clave}", flush=True)
            _, sel, completa = registro.correr(p, almacen, a.escala, semillas, limite,
                                               log=lambda m: print(m, flush=True))
            if sel and sel.get("elegida"):
                registro.controles(p, almacen, a.escala, sel, semillas, limite, log=lambda m: print(m, flush=True))
            if not completa:
                pendientes.append(p.clave)
        if pendientes:
            print(f"quedan semillas sin correr (límite de tiempo): {pendientes}")
    informe(info, todas, almacen, catalogo, resultados, a.escala)


if __name__ == "__main__":
    main()
