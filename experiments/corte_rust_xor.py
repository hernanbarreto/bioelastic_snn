"""Control del corte a Rust: XOR con 3 capas de 4, meseta K 16 + gnorm, T 400, 5 semillas, con el
núcleo Rust (Philox). Criterio fijado antes en results/corte_rust/criterios.json: el número de
semillas resueltas (> 0.9) debe estar entre 2 y 4 de 5 (antes del corte: 3 de 5, media 84.4 %).

python experiments/corte_rust_xor.py  ->  results/corte_rust/xor_t400_d3_s<k>.json y resumen
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import exp_dendritas as E  # noqa: E402

OUT = ROOT / "results" / "corte_rust"
KW = dict(eta=2e-3, eta_out=2e-3, T=400, graded=16, gnorm=1)   # como hipotesis_t400()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    accs = []
    for s in range(5):
        p = OUT / f"xor_t400_d3_s{s}.json"
        if p.exists():
            r = json.loads(p.read_text())
        else:
            r = E.task_run("par2", "spk", 3, 4, s, 50_000, KW)
            p.write_text(json.dumps(r, indent=1))
        accs.append(r["acc"])
        print(s, r["acc"], r.get("curve"), flush=True)
    antes = [json.loads((ROOT / "results" / "dendritas" / f"hip_xor_grad16_gnorm_T400_d3_s{s}.json").read_text())["acc"] for s in range(5)]
    res = sum(a > 0.9 for a in accs)
    out = {"antes_C_fastmath_xorshift": {"acc": antes, "resueltas": sum(a > 0.9 for a in antes), "media": sum(antes) / 5},
           "despues_rust_philox": {"acc": accs, "resueltas": res, "media": sum(accs) / 5},
           "criterio": "resueltas entre 2 y 4 de 5", "pasa": 2 <= res <= 4}
    (OUT / "xor_t400_resumen.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
