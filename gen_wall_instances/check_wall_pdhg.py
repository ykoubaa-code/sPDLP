#!/usr/bin/env python3
"""Reference check of the plateau-and-wall instances with plain PDHG (fixed steps, no
preconditioning, no presolve), mirroring the hypotheses of Theorem 1.

Schemes:
  plain     PDHG from the origin, no restarts
  average   PDHG from the origin, restarted to the running average every R iterations
  geometric PDHG restarted with probability p per iteration; a restart draws each
            wall variable uniformly from {0,1} and returns the block (x, y) to zero

Termination follows PDLP: relative primal residual + relative dual residual +
relative gap <= eps (l2 norms), checked every iteration.
"""
import argparse
import math
import sys

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def read_mps(path):
    rows, rtype, obj_name = [], {}, None
    cols, colidx, c, entries, rhs, ub = [], {}, [], [], {}, {}
    section = None
    with open(path) as fh:
        for line in fh:
            tok = line.split()
            if not tok:
                continue
            if not line[0].isspace():
                section = tok[0]
                continue
            if section == "ROWS":
                if tok[0] == "N":
                    obj_name = tok[1]
                else:
                    rtype[tok[1]] = tok[0]
                    rows.append(tok[1])
            elif section == "COLUMNS":
                nm = tok[0]
                if nm not in colidx:
                    colidx[nm] = len(cols)
                    cols.append(nm)
                    c.append(0.0)
                for rn, val in zip(tok[1::2], tok[2::2]):
                    if rn == obj_name:
                        c[colidx[nm]] = float(val)
                    else:
                        entries.append((rn, colidx[nm], float(val)))
            elif section == "RHS":
                for rn, val in zip(tok[1::2], tok[2::2]):
                    rhs[rn] = float(val)
            elif section == "BOUNDS":
                assert tok[0] == "UP"
                ub[tok[2]] = float(tok[3])
    assert all(t == "G" for t in rtype.values()), "only >= rows supported"
    ridx = {r: i for i, r in enumerate(rows)}
    K = sparse.csr_matrix(([v for _, _, v in entries],
                           ([ridx[r] for r, _, _ in entries], [j for _, j, _ in entries])),
                          shape=(len(rows), len(cols)))
    b = np.array([rhs.get(r, 0.0) for r in rows])
    u = np.array([ub.get(nm, np.inf) for nm in cols])
    wall = np.array([nm.startswith("w") for nm in cols])
    return np.array(c), K, b, np.zeros(len(cols)), u, wall


def score(c, K, b, l, u, x, y):
    Kx, Kty = K @ x, K.T @ y
    rp = np.linalg.norm(np.maximum(b - Kx, 0.0)) / (1 + np.linalg.norm(b))
    lam = c - Kty                                  # all variables have two finite bounds
    rd = 0.0
    pobj = c @ x
    dobj = b @ y + l @ np.maximum(lam, 0) - u @ np.maximum(-lam, 0)
    gap = abs(dobj - pobj) / (1 + abs(dobj) + abs(pobj))
    return rp + rd + gap


def run(c, K, b, l, u, wall, eps, max_iter, scheme, rng=None, p=0.0, R=64, x0=None):
    m, n = K.shape
    tau = sigma = 0.9 / op_norm(K)
    x = np.zeros(n) if x0 is None else x0.copy()
    y = np.zeros(m)
    xs, ys, cnt = np.zeros(n), np.zeros(m), 0
    for k in range(1, max_iter + 1):
        xn = np.clip(x - tau * (c - K.T @ y), l, u)
        y = np.maximum(y + sigma * (b - K @ (2 * xn - x)), 0.0)
        x = xn
        if score(c, K, b, l, u, x, y) <= eps:
            return k
        if scheme == "average":
            xs += x; ys += y; cnt += 1
            if cnt == R:
                x, y = xs / cnt, ys / cnt
                xs[:], ys[:], cnt = 0.0, 0.0, 0
        elif scheme == "geometric" and rng.random() < p:
            x = np.zeros(n)
            x[wall] = rng.integers(0, 2, wall.sum())
            y = np.zeros(m)
    return math.inf


def op_norm(K, iters=200):
    v = np.ones(K.shape[1]) / math.sqrt(K.shape[1])
    for _ in range(iters):
        v = K.T @ (K @ v)
        v /= np.linalg.norm(v)
    return math.sqrt(np.linalg.norm(K.T @ (K @ v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--max_iter", type=int, default=200000)
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()
    print(f"{'instance':>16} {'LP opt':>10} {'||K||':>7} {'L=1/(tau*delta)':>15} "
          f"{'plain':>7} {'average':>8} {'f':>4} {'geometric (mean over runs)':>27}")
    for path in args.files:
        c, K, b, l, u, wall = read_mps(path)
        res = linprog(c, A_ub=-K.toarray(), b_ub=-b, bounds=list(zip(l, u)), method="highs")
        nK = op_norm(K)
        delta = -c[wall][0]
        L = math.ceil(1 / ((0.9 / nK) * delta))
        plain = run(c, K, b, l, u, wall, args.eps, args.max_iter, "plain")
        avg = run(c, K, b, l, u, wall, args.eps, args.max_iter, "average")
        x1 = np.zeros(len(c)); x1[wall] = 1.0
        f = run(c, K, b, l, u, wall, args.eps, args.max_iter, "plain", x0=x1)
        rng = np.random.default_rng(0)
        geo = [run(c, K, b, l, u, wall, args.eps, args.max_iter, "geometric", rng, p=1 / max(f, 2))
               for _ in range(args.runs)]
        print(f"{path.split('/')[-1]:>16} {res.fun:>10.6f} {nK:>7.2f} {L:>15d} {plain:>7} {avg:>8} "
              f"{f:>4} {np.mean(geo):>12.1f} (max {max(geo)})")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
