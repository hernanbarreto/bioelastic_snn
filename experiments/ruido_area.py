"""¿De dónde viene la fragilidad al ruido del área visual nueva? (CIFAR-10, ruido de perturb.py)

Las áreas por defecto (V1, V2 de exp_vision) aprenden sin etiquetas en una pasada sobre las
primeras `--train` imágenes (como criba_area.py) y se guardan. Después, con los mismos pesos, se
recalcula el código con variantes del pase (reimplementado acá, igual al de FeatureArea salvo la
variante) y se mide, por nivel:
  cos       coseno entre el código de la imagen limpia y el de la ruidosa (validación)
  ridge     ridge ajustada con códigos limpios (últimas `--n-ridge` de entrenamiento), evaluada en
            validación limpia y ruidosa
Variantes:
  base      el pase por defecto: BN con medias móviles, triángulo sobre u = W x
  bn_img    BN con la media y la varianza de la propia imagen (sin medias móviles)
  tri_cos   triángulo sobre el coseno (parche normalizado) en vez de sobre W x
  kwta      los k rasgos con mayor u por posición (u - piso 0), en vez del triángulo
  pow2      triángulo al cuadrado (más disperso)
  smooth    los rasgos pasados por un filtro espacial 3x3 (quita alta frecuencia) antes del pase

  python experiments/ruido_area.py --variants base,bn_img,tri_cos,kwta,pow2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from criba_area import OUT, build
from exp_predictive import _ridge_dual
from exp_vision import V1, V2, V1_V02, V2_V02, encoder, sheet_shape, split
from perturb import perturb


def encode(a, X, v, k=8):
    """Pase de un área con la variante v (sin aprender)."""
    H, W_, C = a.in_shape
    P = a.oh * a.ow; n = a.n
    Xs = np.asarray(X, dtype=np.float32).reshape(H * W_, C)
    raw = Xs[a._gather].reshape(P, a.D)
    if v == "bn_img":
        mu, sq = Xs.mean(axis=0), (Xs * Xs).mean(axis=0)
    else:
        mu, sq = a.bn_mu, a.bn_m2
    sd = np.sqrt(np.maximum(sq - mu * mu, 0.0) + np.float32(a.bn["eps"]))
    Pm = ((Xs - mu) / sd)[a._gather].reshape(P, a.D)
    norms = np.sqrt(np.einsum("pd,pd->p", Pm, Pm))
    rn = np.sqrt(np.einsum("pd,pd->p", raw, raw))
    valid = (rn >= max(a.min_energy * float(rn.max()), 1e-6)) & (norms > 1e-6)
    Wm = a.W[:n]
    if v == "smooth":
        rf = a.rf; Wr = Wm.reshape(n, rf[0], rf[1], -1)
        Wp = np.pad(Wr, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        Wm = sum(Wp[:, i:i + rf[0], j:j + rf[1]] for i in range(3) for j in range(3)).reshape(n, -1) / 9.0
        Wm = Wm / np.maximum(np.linalg.norm(Wm, axis=1, keepdims=True), 1e-8)
    live = a.alive[:n]
    if v == "tri_cos":
        u = (Pm @ Wm.T) / np.maximum(norms, 1e-6)[:, None]
    else:
        u = (Pm @ Wm.T) * a.gn[:n]
    if v == "kwta":
        kth = np.partition(u, n - k, axis=1)[:, n - k]
        out = np.where(u >= kth[:, None], np.maximum(u, 0.0), 0.0)
    else:
        out = np.maximum(u - u[:, live].mean(axis=1, keepdims=True), 0.0)
        if v == "pow2":
            out = out * out
    out[:, ~live] = 0.0
    out[~valid] = 0.0
    code = np.zeros(a.out_shape, dtype=np.float32)
    code[:, :, :n] = out[a._pool_pos].max(axis=1).reshape(a.ph, a.pw, n)
    return code


def codes(areas, E, X, v):
    out = [[] for _ in areas]
    for img in X:
        x = E(img)
        for j, a in enumerate(areas):
            x = a.encode(x) if v == "own" else encode(a, x, v)
            out[j].append(x.ravel().astype(np.float32))
    return [np.stack(o) for o in out]


def unit_rows(M):
    M = M.astype(np.float32)
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cifar10")
    ap.add_argument("--train", type=int, default=5000)
    ap.add_argument("--n-ridge", type=int, default=1500)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="base,bn_img,tri_cos,kwta,pow2,smooth")
    ap.add_argument("--tag", default="f10r")
    ap.add_argument("--areas", default="nuevo", help="nuevo | base (k-WTA de antes; variante own)")
    ap.add_argument("--v1", default="", help="JSON: cambios a la `soft` de V1 (nombre en --areas)")
    ap.add_argument("--v2", default="", help="JSON: cambios a la `soft` de V2")
    args = ap.parse_args()
    E = encoder(args.name)
    (Xtr, ytr), (Xva, yva), _ = split(args.name, args.seed)
    specs = [V1, V2] if args.areas != "base" else [V1_V02, dict(V2_V02, nonneg=True)]
    if args.v1 or args.v2:
        specs = [dict(V1, soft=dict(V1["soft"], **json.loads(args.v1 or "{}"))),
                 dict(V2, soft=dict(V2["soft"], **json.loads(args.v2 or "{}")))]
    areas = build(specs, sheet_shape(args.name), args.seed)
    for a in areas:
        a.plastic = True
    ck = OUT / f"{args.tag}_{args.name}_{args.areas}_areas_s{args.seed}.npz"
    if ck.exists():
        z = np.load(ck)
        for j, a in enumerate(areas):
            a.restore(z, prefix=f"a{j}_")
    else:
        for i in range(args.train):
            x = E(Xtr[i])
            for a in areas:
                x = a.encode(x)
            for a in areas:
                a.learn()
        np.savez(ck, **{f"a{j}_{k}": v for j, a in enumerate(areas) for k, v in a.state().items()})
    lo = args.train - args.n_ridge
    Xn = perturb(Xva[:args.val], "noise")
    res = {}
    for v in args.variants.split(","):
        t0 = time.time()
        A = codes(areas, E, Xtr[lo:args.train], v)
        B = codes(areas, E, Xva[:args.val], v)
        N = codes(areas, E, Xn, v)
        row = {}
        for j in range(len(areas)):
            cs = (unit_rows(B[j]) * unit_rows(N[j])).sum(axis=1)
            row[f"V{j + 1}"] = dict(
                cos=float(cs.mean()),
                ridge_clean=_ridge_dual(unit_rows(A[j]), ytr[lo:args.train], unit_rows(B[j]), yva[:args.val]),
                ridge_noise=_ridge_dual(unit_rows(A[j]), ytr[lo:args.train], unit_rows(N[j]), yva[:args.val]),
                density=float((B[j] > 0).mean()))
        res[v] = row
        del A, B, N
        print(v, json.dumps(row), round(time.time() - t0), flush=True)
    for a in areas:
        a.plastic = False
    (OUT / f"{args.tag}_{args.name}_{args.areas}_s{args.seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
