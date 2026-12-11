"""Harlow con símbolos en distintos commits (cada uno con su propio arnés y su red), caché por condición.
uso: harlow_bisect.py SHA[:cfg] ... --semillas 0,1   (cfg: 'viejo' = CONFIG de a0b909b, gate+prev_io)"""
import json, subprocess, sys, os
from pathlib import Path
ROOT = Path("/home/claude/wt/estabilidad7")
sys.path.insert(0, str(ROOT / "experiments"))
import exp_estabilidad as X
OUT = ROOT / "results" / "poda" / "harlow_biseccion.json"
VIEJO = dict(memory=True, speak=True, judge=True, max_steps=10, gate=True, prev_io=True)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
sem = [int(s) for s in sys.argv[sys.argv.index("--semillas") + 1].split(",")] if "--semillas" in sys.argv else [0, 1]
args = [a for a in args if a not in (",".join(map(str, sem)),)]
res = json.loads(OUT.read_text()) if OUT.exists() else {}
for spec in args:
    ref, _, cfg = spec.partition(":")
    info = X.preparar(ref)
    for s in sem:
        key = f"{info['etiqueta']}:{cfg or 'arnes'} s{s}"
        if key in res:
            continue
        conf = "None" if not cfg else repr(VIEJO if cfg == "viejo" else json.loads(cfg))
        code = (f"import sys,json; sys.path[:0]=[{info['raiz']+'/experiments'!r},{info['raiz']!r}]\n"
                f"from battery import harlow as H\nr=H.correr({s}, config={conf})\n"
                "print(json.dumps(dict(puntaje=r['puntaje'], medidas={k:v for k,v in r['medidas'].items() if k!='curva_ensayo2_por25'}, segundos=r['segundos'])))")
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        p = subprocess.run(["nice", "-n", "10", sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd="/tmp", env=env)
        if p.returncode != 0:
            res[key] = dict(error=p.stderr[-400:])
        else:
            res[key] = json.loads(p.stdout.strip().splitlines()[-1])
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        print(key, res[key].get("puntaje", res[key].get("error")), flush=True)
