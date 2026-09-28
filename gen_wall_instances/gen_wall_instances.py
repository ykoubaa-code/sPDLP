#!/usr/bin/env python3
"""Generate plateau-and-wall LP instances (Theorem 1 of the paper) in free MPS format.

Instance with block dimension n and n_w wall variables:

    min  -delta * sum_i w_i
    s.t. sum_j x_j >= n/2          (row "block": dense, norm sqrt(n))
         w_i >= 0                  (rows "wall_i": redundant singleton rows; they keep
                                    each w_i out of reach of the empty-column presolve
                                    of FirstOrderLp.jl and never bind)
         0 <= x_j <= 1,  0 <= w_i <= 1

The optimum has w = 1 (the wall) and any x with sum x >= n/2; the optimal value is
-delta * n_w.  The block has zero cost, so the objective stays O(delta) and the
relative gap sees the wall.

Family A: delta fixed (default 0.01).  The sqrt(n) growth comes from the operator
          norm, so run it WITHOUT diagonal preconditioning.
Family B: delta = delta0 / sqrt(n) (default delta0 = 0.5).  The plateau then grows
          with n even after diagonal preconditioning rescales the dense row.
"""
import argparse
import math
import os


def build(n, delta, n_w=1):
    """Return (c, rows, b, lb, ub, names) with rows as lists of (col, coef); all rows are '>='."""
    names = [f"x{j+1}" for j in range(n)] + [f"w{i+1}" for i in range(n_w)]
    c = [0.0] * n + [-delta] * n_w
    rows = [[(j, 1.0) for j in range(n)]] + [[(n + i, 1.0)] for i in range(n_w)]
    b = [n / 2.0] + [0.0] * n_w
    lb = [0.0] * (n + n_w)
    ub = [1.0] * (n + n_w)
    return c, rows, b, lb, ub, names


def write_mps(path, name, n, delta, n_w=1):
    c, rows, b, lb, ub, names = build(n, delta, n_w)
    row_names = ["block"] + [f"wall{i+1}" for i in range(n_w)]
    col_entries = [[] for _ in names]
    for r, row in enumerate(rows):
        for col, coef in row:
            col_entries[col].append((row_names[r], coef))
    with open(path, "w") as fh:
        fh.write(f"NAME {name}\nROWS\n N obj\n")
        for rn in row_names:
            fh.write(f" G {rn}\n")
        fh.write("COLUMNS\n")
        for j, nm in enumerate(names):
            if c[j] != 0.0:
                fh.write(f" {nm} obj {c[j]:.17g}\n")
            for rn, coef in col_entries[j]:
                fh.write(f" {nm} {rn} {coef:.17g}\n")
        fh.write("RHS\n")
        for rn, val in zip(row_names, b):
            if val != 0.0:
                fh.write(f" rhs {rn} {val:.17g}\n")
        fh.write("BOUNDS\n")
        for j, nm in enumerate(names):
            fh.write(f" UP bnd {nm} {ub[j]:.17g}\n")
        fh.write("ENDATA\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", default=[1000, 2000, 3000, 4000, 5000])
    ap.add_argument("--walls", type=int, default=1, help="number of wall variables n_w")
    ap.add_argument("--delta", type=float, default=0.01, help="family A: fixed reduced cost")
    ap.add_argument("--delta0", type=float, default=0.5, help="family B: delta = delta0/sqrt(n)")
    ap.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    for n in args.dims:
        for fam, delta in (("A", args.delta), ("B", args.delta0 / math.sqrt(n))):
            name = f"wall{fam}_n{n}" + (f"_w{args.walls}" if args.walls > 1 else "")
            write_mps(os.path.join(args.outdir, name + ".mps"), name, n, delta, args.walls)
            print(f"{name}.mps  delta={delta:.6g}  optimal value={-delta*args.walls:.6g}")


if __name__ == "__main__":
    main()
