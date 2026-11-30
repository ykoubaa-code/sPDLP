# The controlled test on danoint (Appendix G.2)

This branch holds the code for Appendix G.2 of *First Passage Time in
Geometric Resetting of First-Order Methods in Linear Programming*. The rest
of the paper (sPDLP, snapping, the benchmark of Section 7 and the wall and
PageRank experiments) is on the branch `main`.

The test checks the renewal formula of Section 4 on one instance. The base
method is PDLP with its own restart switched off. It is restarted at random,
with a fixed probability `p` at every check, to an independent draw from a
fixed law `mu`: the primal variables with finite bounds uniform on their
box, the other primal variables at 0, and the dual at 0. The solver mode
that does this is the restart scheme `PURE_STOCHASTIC_STATE` in fixed-law
mode, added on this branch in `src/saddle_point.jl` and
`src/primal_dual_hybrid_gradient.jl`.

## Setup

The scripts need **Julia 1.11** (they use `Random.Xoshiro`, which Julia 1.6
does not have). From the root of this branch:

```bash
julia +1.11 --project=. -e 'using Pkg; Pkg.instantiate()'
```

They read the instance `benchmarking/mittelmann/danoint.mps.gz` (LP
relaxation of the MIPLIB 2017 model danoint) and must be run from the root
of this branch.

## Settings

As in PDLP, apart from the restart: Ruiz rescaling (10 iterations),
Pock-Chambolle rescaling with alpha = 1, adaptive step sizes. The target is
the convergence score `s_k <= 1e-4`, and `N`, the number of steps to reach
it, is counted in **checks**, one check every 40 iterations; the restart
probability `p` is applied once per check.

## Scripts

| Script | What it computes | Paper |
|---|---|---|
| [scripts/theory_validation_corrected_danoint.jl](scripts/theory_validation_corrected_danoint.jl) | 15 restart-free counts `N` (seeds 1 to 15), the predicted `T_p` from formula (12) on a grid of `p`, and observed `T_p` for comparison | Table 5 |
| [scripts/danoint_p01_extended_validation.jl](scripts/danoint_p01_extended_validation.jl) | observed `T_p` at `p = 0.01` over 50 runs | Table 5, `p = 0.01` |
| [scripts/danoint_replay_test.jl](scripts/danoint_replay_test.jl) | restart-free counts from the states reached after restarts of a `p = 0.01` run, against the 15 counts from fresh draws of `mu` | the replay result of G.2 |

Run each one from the root of this branch, for example:

```bash
julia +1.11 --project=. scripts/theory_validation_corrected_danoint.jl
```

## Expected results

The random numbers are seeded, so the results are reproducible:

- restart-free counts: mean 171.6 checks, standard deviation 2.13 (15 runs);
- predicted `T_p`: 179.1, 187.1, 204.6, 271.3, 456.3 and 1519.3 checks at
  `p` = 0.0005, 0.001, 0.002, 0.005, 0.01 and 0.02;
- observed `T_p` at `p = 0.01`: mean 361.2 checks, standard error 28.1
  (50 runs);
- replay: mean 154.8 checks after a restart, against 171.6 from fresh draws.
