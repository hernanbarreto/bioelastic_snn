"""Verifica la igualdad bit a bit entre el núcleo Rust y la referencia C.

DESDE EL CORTE (11 de diciembre, agent/corte-rust): el motor de dendritas es el Rust y el C se
borró de bioelastic/dendritas. La referencia C quedó congelada en nucleo/ref/ tal como estaba en
main 25e1c64 (_core.c 9e5d4bd). Sin argumentos, este script re-deriva _core_contador.c desde esa
copia, compila el Rust y corre nucleo/ (los dos azares). Si un cambio de la red se hace en Rust,
hay que hacerlo también en nucleo/ref/dendritas/_core.c para conservar la referencia.
Con --rama R vuelve a copiar la referencia desde una rama que todavía tenga el C.

Historia (antes del corte):

El agente dendritas sigue cambiando su núcleo en origin/agent/dendritas. Este script:
  1. trae esa rama (sólo lectura: no la toca),
  2. copia _core.c, net.py, rate.py, __init__.py y tests/test_dendritas.py a nucleo/ref/
     (los tests con la importación cambiada a la copia),
  3. anota el commit de origen en nucleo/ref/origen.json y deriva _core_contador.c: el mismo
     núcleo con el azar por contador (Philox4x32-10), reescribiendo cada sorteo con su contexto;
     si aparece un sorteo que no se sabe reescribir, falla (hay que agregarlo aquí y en Rust),
  4. compila el puerto en Rust y corre nucleo/ con pytest: en cada llamada a run() se ejecutan
     el C (IEEE estricto) y el Rust sobre copias idénticas del estado y se comparan todos los
     arrays bit a bit; además pasan los asserts propios de los tests de dendritas.

Si el C cambió, los tests fallan y dicen en qué array y capa: el puerto hay que actualizarlo
a mano (y volver a correr esto). Salida: 0 si todo es igual.

python nucleo/sync.py              verifica contra la referencia congelada
python nucleo/sync.py --rama R     copia la referencia desde la rama R y verifica
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REF = HERE / "ref"
FILES = {"bioelastic/dendritas/__init__.py": "dendritas/__init__.py",
         "bioelastic/dendritas/_core.c": "dendritas/_core.c",
         "bioelastic/dendritas/net.py": "dendritas/net.py",
         "bioelastic/dendritas/rate.py": "dendritas/rate.py",
         "tests/test_dendritas.py": "test_dendritas.py"}
BRANCH = "main"   # desde la fusión de dendritas (25e1c64); antes, agent/dendritas


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], check=True, capture_output=True, text=True).stdout


def sync(fetch=True, rama=None):
    global BRANCH
    BRANCH = rama or BRANCH
    if fetch:
        git("fetch", "-q", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    rev = git("rev-parse", f"origin/{BRANCH}").strip()
    (REF / "dendritas").mkdir(parents=True, exist_ok=True)
    (REF / "__init__.py").write_text('"""Copia de referencia del núcleo de agent/dendritas (ver origen.json)."""\n')
    for src, dst in FILES.items():
        txt = git("show", f"{rev}:{src}")
        if dst == "test_dendritas.py":
            txt = txt.replace("bioelastic.dendritas", "ref.dendritas")
        (REF / dst).write_text(txt)
    core = (REF / "dendritas" / "_core.c").read_bytes()
    (REF / "dendritas" / "_core_contador.c").write_text(derivar_contador(core.decode()))
    old = json.loads((REF / "origen.json").read_text()) if (REF / "origen.json").exists() else {}
    info = {"rama": BRANCH, "commit": rev, "sha1_core": hashlib.sha1(core).hexdigest(),
            "sincronizado": time.strftime("%Y-%m-%d %H:%M:%S")}
    (REF / "origen.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    changed = old.get("sha1_core") != info["sha1_core"]
    estado = "primera sincronización" if not old else ("CAMBIÓ desde la última sincronización" if changed else "sin cambios")
    print(f"origen {rev[:10]}; _core.c: {estado}")
    return info


PHILOX_C = r"""
/* ---- azar por contador (agregado por nucleo/sync.py; ver nucleo/src/lib.rs, mod philox) ----
 * Philox4x32-10 (Random123). clave = rng[0]; contador = (índice, paso, flujo | capa << 8,
 * presentación); rng[1] cuenta las presentaciones. */
static inline void philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1) {
    for (int r = 0; r < 10; r++) {
        if (r > 0) { k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
        uint64_t p0 = (uint64_t)0xD2511F53u * c[0], p1 = (uint64_t)0xCD9E8D57u * c[2];
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c[1] ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c[3] ^ k1;
        c[0] = n0; c[1] = (uint32_t)p1; c[2] = n2; c[3] = (uint32_t)p0;
    }
}
static inline void ctr_bloque(const Net *N, int t, uint32_t flujo, int i, uint32_t c[4]) {
    c[0] = (uint32_t)i; c[1] = (uint32_t)t; c[2] = flujo; c[3] = (uint32_t)N->rng[1];
    philox4x32_10(c, (uint32_t)N->rng[0], (uint32_t)(N->rng[0] >> 32) ^ (uint32_t)(N->rng[1] >> 32));
}
static inline float ctr_u01(uint32_t w) { return (float)(w >> 8) * (1.0f / 16777216.0f); }
static inline float ctr_unif(const Net *N, int t, uint32_t flujo, int i) {
    uint32_t c[4]; ctr_bloque(N, t, flujo, i, c); return ctr_u01(c[0]);
}
static inline float ctr_gauss(const Net *N, int t, uint32_t flujo, int i) {
    uint32_t c[4]; ctr_bloque(N, t, flujo, i, c);
    return (ctr_u01(c[0]) + ctr_u01(c[1]) + ctr_u01(c[2]) + ctr_u01(c[3]) - 2.0f) * 1.7320508f;
}
#define CTR_ENTRADA 1u
/* entrada de Poisson: la entrada j usa la palabra j % 4 del bloque j / 4; el último bloque se
 * guarda (función pura de clave, presentación, paso y bloque: el caché no cambia resultados) */
static inline float ctr_entrada(const Net *N, int t, int j) {
    static uint64_t c0 = ~0ULL, c1 = ~0ULL; static int ct = -1, cb = -1; static uint32_t cw[4];
    const int b = j >> 2;
    if (ct != t || cb != b || c0 != N->rng[0] || c1 != N->rng[1]) {
        ctr_bloque(N, t, CTR_ENTRADA, b, cw); ct = t; cb = b; c0 = N->rng[0]; c1 = N->rng[1];
    }
    return ctr_u01(cw[j & 3]);
}
#define CTR_RAFAGA(l) (2u | ((uint32_t)(l) << 8))
#define CTR_RUIDO(l) (3u | ((uint32_t)(l) << 8))
"""


def derivar_contador(src: str) -> str:
    """El núcleo de dendritas con el azar por contador. Cada sorteo se reescribe según su
    contexto; cualquier sorteo que no esté en la lista hace fallar la sincronización."""
    import re
    ancla = "static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }"
    if ancla not in src:
        raise SystemExit("sync: no encuentro la sigmoide donde insertar el azar por contador")
    out = src.replace(ancla, ancla + "\n" + PHILOX_C)
    reglas = [("unif(N->rng) < N->rate_in * x[j]", "ctr_entrada(N, t, j) < N->rate_in * x[j]"),
              ("gauss(N->rng)", "ctr_gauss(N, t, CTR_RUIDO(l), i)"),
              ("unif(N->rng) < kp - f", "ctr_unif(N, t, CTR_RAFAGA(l), i) < kp - f"),
              ("unif(N->rng) < p)", "ctr_unif(N, t, CTR_RAFAGA(l), i) < p)")]
    for a, b in reglas:
        if out.count(a) != 1:
            raise SystemExit(f"sync: el sorteo {a!r} aparece {out.count(a)} veces (se esperaba 1)")
        out = out.replace(a, b)
    cuerpo = out.split("int run(", 1)[1].split("\nvoid seed(", 1)[0]
    resto = re.findall(r"\b(unif|gauss|xs)\(N->rng\)", cuerpo)
    if resto:
        raise SystemExit(f"sync: quedan sorteos sin reescribir en run(): {resto}")
    fin = "    return 0;\n}\n\nvoid seed("
    if out.count(fin) != 1:
        raise SystemExit("sync: no encuentro el final de run()")
    out = out.replace(fin, "    N->rng[1]++;   /* una presentación más (azar por contador) */\n    return 0;\n}\n\nvoid seed(")
    out = re.sub(r"void seed\(Net \*N, uint64_t s\) \{.*?\n\}", "void seed(Net *N, uint64_t s) { N->rng[0] = s; N->rng[1] = 0; }", out, flags=re.S)
    return "/* DERIVADO de _core.c por nucleo/sync.py (azar por contador). No editar a mano. */\n" + out


def build_rust():
    env = dict(os.environ, PATH=f"/root/.cargo/bin:{os.environ.get('PATH', '')}")
    subprocess.run(["nice", "-n", "19", "cargo", "build", "--release", "--quiet"], cwd=HERE, env=env, check=True)


def rederivar():
    core = (REF / "dendritas" / "_core.c").read_text()
    (REF / "dendritas" / "_core_contador.c").write_text(derivar_contador(core))
    print("referencia C congelada:", json.loads((REF / "origen.json").read_text()).get("commit", "?")[:10])


def main(argv):
    if "--rama" in argv:
        sync(fetch=True, rama=argv[argv.index("--rama") + 1])
    else:
        rederivar()
    build_rust()
    r = subprocess.run(["nice", "-n", "19", sys.executable, "-m", "pytest", "-q", str(HERE)], cwd=REPO)
    print("IGUALES bit a bit" if r.returncode == 0 else "DIFERENCIAS o fallas: ver arriba")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
