#!/usr/bin/env python3
"""Generate PageRank LPs with wall variables, in free MPS format.

PageRank block (Nesterov 2014; the same model as
benchmarking/generate_pagerank_lp.jl), on a Barabasi-Albert graph with N nodes,
damping d and column-stochastic transition matrix S:

    x_i - d * sum_{j in N(i)} x_j / deg_j  >=  (1 - d) / N     (row "pr_i")
    c_l1 * sum_i x_i                        =  c_l1             (row "l1")
    x >= 0

c_l1 = sqrt(N) as in the original generator (--l1_scale sqrt), or c_l1 = 1
(--l1_scale one).  With c_l1 = 1 the l1 row has norm sqrt(N), like the dense
row of the plateau-and-wall family; with sqrt(N) its norm is N.

Note that the feasible set of the block is a single point, the PageRank
vector: summing the rows "pr_i" gives (1 - d) * sum_i x_i >= 1 - d, which with
sum_i x_i = 1 forces every row "pr_i" to hold with equality.  The block is
therefore a feasibility problem with a unique solution; a variable must not
be coupled into its rows, or it is forced to a fixed value.

A real optimization block (--rhs_scale theta < 1 and --x_cost s > 0): the
right-hand sides become theta * (1 - d) / N, so summing the rows only gives
sum_i x_i >= theta and the rows are no longer all tight.  The x-part is then
{(I - d S)^{-1} (b + t) : t >= 0, sum_i t_i = (1 - d)(1 - theta)}, a
simplex with N vertices mapped linearly, and a random cost c_i ~ U[0, s] on
each x_i makes the LP pick one of them.  x >= 0 is still implied.

Walls (--walls k > 0), as in the plateau-and-wall family: variables
w_1..w_k in [0, 1] with cost -delta, each in its own redundant row

    w_l >= 0                                                    (row "wall_l")

The optimum is the PageRank vector with w = 1, of value -k * delta.  The row
keeps w out of reach of the empty-column presolve of FirstOrderLp.

Coupled walls (--coupling balanced, for Appendix C.4 of the paper): instead
of its own row, wall l enters two PageRank rows a_l and b_l, with all pairs
disjoint, with coefficients -eps and +eps:

    row a_l:  ... - eps * w_l >= b      row b_l:  ... + eps * w_l >= b

The coupling column sums to zero, so the sum of the rows is unchanged: for
every w in [0, 1]^k the x-part is the single point
x(w) = (I - d S)^{-1} (b + eps * B w), and every w is feasible.  With zero
cost on x the optimum is w = 1, of value -k * delta.  eps = rho * b with
0 < rho <= 1 (--coupling_rho) keeps b + eps * B w >= 0, so x >= 0 is still
implied and x can be declared free.

Two communities (--communities c > 0): the graph is two Barabasi-Albert
graphs on N/2 nodes each, joined by c random cross edges, and with balanced
coupling each b_l is drawn from the first community and each a_l from the
second.  Wall l then moves eps * w_l of the restart probability from page
b_l in one community to page a_l in the other.

With --free_x, the bounds x >= 0 are dropped.  They are implied by the
PageRank rows, since (I - d S)^{-1} = sum_k d^k S^k is entrywise nonnegative,
so the LP and its solution are unchanged; but a free variable has no finite
bound to snap to, so snapping can only move the wall variables.
"""
import argparse
import math
import random


def barabasi_albert(num_nodes, degree, rng):
    """Undirected Barabasi-Albert graph as a list of neighbour sets."""
    neighbours = [set() for _ in range(num_nodes)]
    # Start from a clique on degree + 1 nodes.
    for i in range(degree + 1):
        for j in range(i):
            neighbours[i].add(j)
            neighbours[j].add(i)
    # Each node appears in 'targets' once per incident edge end.
    targets = [v for v in range(degree + 1) for _ in range(degree)]
    for new in range(degree + 1, num_nodes):
        chosen = set()
        while len(chosen) < degree:
            chosen.add(targets[rng.randrange(len(targets))])
        for j in chosen:
            neighbours[new].add(j)
            neighbours[j].add(new)
            targets.append(j)
        targets.extend([new] * degree)
    return neighbours


def two_communities(num_nodes, degree, cross_edges, rng):
    """Two Barabasi-Albert graphs on nodes 0..N/2-1 and N/2..N-1, joined by
    cross_edges distinct random edges between them."""
    half = num_nodes // 2
    first = barabasi_albert(half, degree, rng)
    second = barabasi_albert(num_nodes - half, degree, rng)
    neighbours = first + [{j + half for j in s} for s in second]
    added = 0
    while added < cross_edges:
        u = rng.randrange(half)
        v = half + rng.randrange(num_nodes - half)
        if v not in neighbours[u]:
            neighbours[u].add(v)
            neighbours[v].add(u)
            added += 1
    return neighbours


def write_mps(path, name, num_nodes, degree, damping, walls, delta, seed,
              l1_scale, free_x, rhs_scale=1.0, x_cost=0.0,
              coupling="own_row", coupling_rho=0.5, communities=0):
    rng = random.Random(seed)
    if communities > 0:
        nb = two_communities(num_nodes, degree, communities, rng)
    else:
        nb = barabasi_albert(num_nodes, degree, rng)
    deg = [len(s) for s in nb]
    cost_rng = random.Random(seed + 1)
    rhs = rhs_scale * (1.0 - damping) / num_nodes
    c_l1 = math.sqrt(num_nodes) if l1_scale == "sqrt" else 1.0
    balanced = coupling == "balanced"
    if balanced:
        # Disjoint pairs (a_l, b_l) of PageRank rows, one pair per wall.
        pair_rng = random.Random(seed + 2)
        if communities > 0:
            # b_l in the first community, a_l in the second.
            half = num_nodes // 2
            b_nodes = pair_rng.sample(range(half), walls)
            a_nodes = pair_rng.sample(range(half, num_nodes), walls)
            pairs = list(zip(a_nodes, b_nodes))
        else:
            nodes = pair_rng.sample(range(num_nodes), 2 * walls)
            pairs = [(nodes[2 * l], nodes[2 * l + 1]) for l in range(walls)]
        eps = coupling_rho * rhs

    with open(path, "w") as fh:
        fh.write(f"NAME {name}\nROWS\n N obj\n")
        for i in range(num_nodes):
            fh.write(f" G pr{i}\n")
        fh.write(" E l1\n")
        if not balanced:
            for l in range(walls):
                fh.write(f" G wall{l + 1}\n")

        fh.write("COLUMNS\n")
        for j in range(num_nodes):
            col = f"x{j}"
            if x_cost > 0:
                fh.write(f" {col} obj {cost_rng.uniform(0, x_cost):.17g}\n")
            # x_j appears in its own row with +1 ...
            fh.write(f" {col} pr{j} 1\n")
            # ... and in each neighbour's row with -d/deg_j.
            coef = -damping / deg[j]
            for i in sorted(nb[j]):
                fh.write(f" {col} pr{i} {coef:.17g}\n")
            fh.write(f" {col} l1 {c_l1:.17g}\n")
        for l in range(walls):
            fh.write(f" w{l + 1} obj {-delta:.17g}\n")
            if balanced:
                a, b = pairs[l]
                fh.write(f" w{l + 1} pr{a} {-eps:.17g}\n")
                fh.write(f" w{l + 1} pr{b} {eps:.17g}\n")
            else:
                fh.write(f" w{l + 1} wall{l + 1} 1\n")

        fh.write("RHS\n")
        for i in range(num_nodes):
            fh.write(f" rhs pr{i} {rhs:.17g}\n")
        fh.write(f" rhs l1 {c_l1:.17g}\n")

        if walls or free_x:
            fh.write("BOUNDS\n")
            if free_x:
                for j in range(num_nodes):
                    fh.write(f" FR bnd x{j}\n")
            for l in range(walls):
                fh.write(f" UP bnd w{l + 1} 1\n")
        fh.write("ENDATA\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", type=int, nargs="+", required=True)
    ap.add_argument("--degree", type=int, default=3,
                    help="edges added per new node (average degree about 2x)")
    ap.add_argument("--damping", type=float, default=0.99)
    ap.add_argument("--walls", type=int, default=0)
    ap.add_argument("--delta", type=float, default=0.01,
                    help="reduced cost of each wall variable")
    ap.add_argument("--l1_scale", choices=["sqrt", "one"], default="sqrt",
                    help="coefficient of the l1 row: sqrt(N) (original) or 1")
    ap.add_argument("--free_x", action="store_true",
                    help="drop the (implied) bounds x >= 0")
    ap.add_argument("--rhs_scale", type=float, default=1.0,
                    help="theta: right-hand sides theta * (1 - d) / N")
    ap.add_argument("--x_cost", type=float, default=0.0,
                    help="s: random cost c_i ~ U[0, s] on each x_i")
    ap.add_argument("--coupling", choices=["own_row", "balanced"],
                    default="own_row",
                    help="walls in their own row, or in two PageRank rows "
                         "with -eps and +eps")
    ap.add_argument("--coupling_rho", type=float, default=0.5,
                    help="rho in (0, 1]: eps = rho * right-hand side")
    ap.add_argument("--communities", type=int, default=0,
                    help="c > 0: two Barabasi-Albert communities joined by "
                         "c cross edges, walls from one to the other")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    for n in args.nodes:
        name = (f"pagerank_n{n}"
                + ("_l1one" if args.l1_scale == "one" else "")
                + ("_free" if args.free_x else "")
                + (f"_rhs{args.rhs_scale:g}" if args.rhs_scale != 1.0 else "")
                + (f"_c{args.x_cost:g}" if args.x_cost > 0 else "")
                + (f"_com{args.communities}" if args.communities else "")
                + ("_bal" if args.coupling == "balanced" else "")
                + (f"_w{args.walls}" if args.walls else ""))
        path = f"{args.outdir}/{name}.mps"
        write_mps(path, name, n, args.degree, args.damping, args.walls,
                  args.delta, args.seed, args.l1_scale, args.free_x,
                  args.rhs_scale, args.x_cost, args.coupling,
                  args.coupling_rho, args.communities)
        print(path)


if __name__ == "__main__":
    main()
