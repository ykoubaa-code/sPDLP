# sPDLP: state-dependent stochastic restarts for PDLP

Code and experiments for *First Passage Time in Geometric Resetting of
First-Order Methods in Linear Programming*. The repository implements
**sPDLP**, a stochastic restart rule for the primal-dual hybrid gradient
(PDHG) method used in PDLP, and **snapping**, an
extra restart destination that can leave the convex hull of the trajectory.

The code is a fork of
[FirstOrderLp.jl](https://github.com/google-research/FirstOrderLp.jl), the
Julia implementation of PDLP released by Google Research. Only the restart
logic was changed; the PDHG iteration, presolve, preconditioning, step sizes
and termination criteria are those of FirstOrderLp. The original README is
kept in [README_FirstOrderLp.md](README_FirstOrderLp.md).

---

## Contents

1. [Where each part of the paper is in the code](#1-where-each-part-of-the-paper-is-in-the-code)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [The method as implemented](#4-the-method-as-implemented)
5. [Command-line options](#5-command-line-options)
6. [Reproducing the experiments](#6-reproducing-the-experiments)
7. [Output files](#7-output-files)
8. [Reproducibility notes](#8-reproducibility-notes)
9. [Changes with respect to FirstOrderLp](#9-changes-with-respect-to-firstorderlp)
10. [Known limitations](#10-known-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [License](#12-license)
13. [Acknowledgments](#13-acknowledgments)

---

## 1. Where each part of the paper is in the code

| Paper | Code |
|---|---|
| Algorithm 1 (sPDLP restart rule), eqs. (18)–(22) | `run_restart_scheme` and `stochastic_restart_decision` in [src/saddle_point.jl](src/saddle_point.jl) |
| Restart merit `M_k` | `weighted_restart_merit` in [src/saddle_point.jl](src/saddle_point.jl) |
| Snapping (Section 6) | snapping block of `run_restart_scheme` in [src/saddle_point.jl](src/saddle_point.jl) |
| PDHG loop, restart and termination checks, seeding | `optimize` in [src/primal_dual_hybrid_gradient.jl](src/primal_dual_hybrid_gradient.jl) |
| Command-line interface | [scripts/solve_qp.jl](scripts/solve_qp.jl) |
| Benchmark of Section 7 (Tables 2–3, Figure 2) | [run_spdlp.py](run_spdlp.py), instance lists in [benchmarking/](benchmarking/) |
| Plateau-and-wall family (Section 1.1, Theorem 1, Figure 1, Appendix C) | [gen_wall_instances/](gen_wall_instances/), [run_wall.py](run_wall.py), [run_wall_mosek.jl](run_wall_mosek.jl) |
| PageRank LPs with coupled walls (appendix of that name) | [gen_wall_instances/gen_pagerank_wall.py](gen_wall_instances/gen_pagerank_wall.py), [run_wall_mosek_native.jl](run_wall_mosek_native.jl), [output/c4_communities/scripts/](output/c4_communities/scripts/) |
| Controlled test on danoint (Appendix G.2) | branch [`danoint-g2`](../../tree/danoint-g2), see its `README_G2.md` |

---

## 2. Installation

### 2.1 Julia for the solver (required)

The experiments were run with **Julia 1.6.7**. With
[juliaup](https://github.com/JuliaLang/juliaup):

```bash
juliaup add 1.6.7
```

From the repository root, install the dependencies once:

```bash
julia +1.6.7 --project=scripts -e 'using Pkg; Pkg.instantiate()'
```

Check that the package loads:

```bash
julia +1.6.7 --project=scripts -e 'using FirstOrderLp; println("OK")'
```

### 2.2 Python (for the experiment drivers)

Python 3.8 or later. The drivers `run_spdlp.py` and `run_wall.py` use only
the standard library. The reference check of the wall instances,
`gen_wall_instances/check_wall_pdhg.py`, also needs `numpy` and `scipy`:

```bash
pip install numpy scipy
```

### 2.3 MOSEK and HiGHS (optional, wall-instance comparison only)

[run_wall_mosek.jl](run_wall_mosek.jl) needs a recent Julia (tested with
1.11) with `JuMP`, `MosekTools` and `HiGHS`, and a MOSEK license (free for
academic use):

```bash
julia +1.11 -e 'using Pkg; Pkg.add(["JuMP", "MosekTools", "HiGHS"])'
```

This environment is separate from the Julia 1.6.7 environment of the solver.

The PageRank instances use
[run_wall_mosek_native.jl](run_wall_mosek_native.jl) instead, which calls
the native MPS readers of MOSEK and HiGHS (building a JuMP model takes far
more memory at large N). It needs `Mosek` and `HiGHS` in the same Julia 1.11
environment:

```bash
julia +1.11 -e 'using Pkg; Pkg.add(["Mosek", "HiGHS"])'
```

### 2.4 Path to Julia in the drivers

The Python drivers call Julia through an absolute path set at the top of
each file. Edit these lines before running:

| File | Variable | Julia version |
|---|---|---|
| [run_spdlp.py](run_spdlp.py) | `JULIA` | 1.6.7 |
| [run_wall.py](run_wall.py) | `JULIA` | 1.6.7 |
| [run_wall.py](run_wall.py) | `JULIA_MOSEK` | 1.11 (MOSEK/HiGHS step) |
| [output/c4_communities/scripts/](output/c4_communities/scripts/)`*.ps1` | `$J16`, `$J11` | 1.6.7 (solver), 1.11 (MOSEK/HiGHS) |
To find the path of an installed version:
`julia +1.6.7 -e 'println(Sys.BINDIR)'` (then append `julia` or
`julia.exe`).

---

## 3. Quick start

All commands are run from the repository root.

**sPDLP** on one instance:

```bash
julia +1.6.7 --project=scripts scripts/solve_qp.jl \
  --instance_path path/to/instance.mps.gz \
  --output_dir output/spdlp \
  --method pdhg \
  --restart_scheme stochastic_restart_best_destination \
  --seed 11
```

**sPDLP with snapping**: add `--with_snapping true`.

**PDLP baseline** (the original adaptive restart of FirstOrderLp):

```bash
julia +1.6.7 --project=scripts scripts/solve_qp.jl \
  --instance_path path/to/instance.mps.gz \
  --output_dir output/pdlp \
  --method pdhg \
  --restart_scheme adaptive_normalized
```

The defaults of the sPDLP options are the values used in the paper
(Sections 6 and 7), and the default tolerance is `1e-4`, as in Section 7. On
Windows PowerShell, replace the line continuations `\` by a backtick `` ` ``
or write the command on one line.

---

## 4. The method as implemented

sPDLP replaces the restart rule of PDLP and leaves everything else
unchanged. Like the original rule, it is called at every termination check:
every 40 iterations (`--termination_evaluation_frequency`) and at each of
the first 10 iterations.

At each call, with current iterate `z_k = (x_k, y_k)`, previous iterate
`z_{k-1}`, running average `z̄_k`, epoch length `L_k` (iterations since the
last restart) and restart count `ν_k`:

1. **No-restart region.** If `s(z̄_k) ≤ κ·ε_opt`, do not restart. Here
   `s` is the convergence score of the paper (relative primal residual +
   relative dual residual + relative gap) of the running average, which is
   the point the termination check evaluates, and `κ = 2.5`.
2. **Merit.** In the norm PDLP uses for its own restarts, on the
   preconditioned problem, with the current step sizes `τ`, `σ`:

   ```text
   M_k = ( (1/τ)·‖x_k − x_{k−1}‖² + (1/σ)·‖y_k − y_{k−1}‖² )^(1/2)
   ```

3. **Restart probability** (eqs. (19)–(21), `L0 = 200`, `d = 3`):

   ```text
   c      = −log(1 − p_max)
   χ_k    = 1 − exp(−M_k)
   L_eff  = L0 · sqrt(M_k) · 2^(0.6 · floor(ν_k / d))
   α_k    = L_k / (L_k + L_eff)
   ζ_k    = α_k · (χ_k + (1 − χ_k) · α_k)
   p_k    = max(1 − exp(−c · ζ_k), p_min)
   ```

   A restart fires when a uniform draw is below `p_k`.
4. **Destination.** Among the current iterate `z_k`, the average `z̄_k` and
   the random interpolation `θ·z̄_k + (1 − θ)·z_k` with `θ ~ U(0, 1)`, move
   to the one with the smallest score `s`. Choosing `z_k` only resets the
   averaging window, so a restart never increases the score.
5. Reset the running average and set `ν_{k+1} = ν_k + 1`. The primal weight
   is then updated with PDLP's own rule.

### Snapping (`--with_snapping true`)

When a restart fires, a fourth candidate `(x̂, y_k)` joins step 4. `x̂`
equals `x_k` except that each coordinate `j` whose reduced cost
`(c − Kᵀy_k)_j` is negative (positive) is moved, independently with
probability 1/2, to its upper (lower) bound when that bound is finite.
Coordinates with zero reduced cost, or whose target bound is infinite, are
left unchanged. The dual is not changed. The candidate costs one product
with `Kᵀ` and one score evaluation.

`--snap_only true` is an ablation: every restart moves to the snapped
candidate, without comparing scores. It implies `--with_snapping true`.

---

## 5. Command-line options

The options added for sPDLP in [scripts/solve_qp.jl](scripts/solve_qp.jl).
All other options are those of FirstOrderLp (`--help` lists them).

| Option | Default | Meaning |
|---|---|---|
| `--restart_scheme` | `adaptive_normalized` | `stochastic_restart_best_destination` selects sPDLP |
| `--stochastic_restart_probability_high` | `0.7` | `p_max` |
| `--stochastic_restart_probability_low` | `0.003` | `p_min` |
| `--best_destination_reff_divisor` | `3` | `d`: the restart count enters as `floor(ν/d)` |
| `--best_destination_near_convergence_multiple` | `2.5` | `κ` of the no-restart region |
| `--with_snapping` | `false` | add the snapped candidate |
| `--snap_only` | `false` | always move to the snapped candidate (ablation) |
| `--seed` | `2` | seed of Julia's random number generator |

The constants `L0 = 200` and the exponent `0.6` are fixed in
`stochastic_restart_decision` in [src/saddle_point.jl](src/saddle_point.jl).

---

## 6. Reproducing the experiments

### 6.1 Benchmark of Section 7 (Tables 2–3, Figure 2)

**Instances.** The 68 instances are listed in
[benchmarking/spdlp_benchmark_instance_list](benchmarking/spdlp_benchmark_instance_list);
the 14 used to choose the hyperparameters are in
[benchmarking/spdlp_tuning_instance_list](benchmarking/spdlp_tuning_instance_list).
Download each `<name>.mps.gz` from the
[MIPLIB 2017 collection](https://miplib.zib.de). The MPS reader ignores
integrality markers, so the solver solves the LP relaxation. The script
[benchmarking/collect_mip_relaxations.sh](benchmarking/collect_mip_relaxations.sh)
shows how to extract a list of instances from the MIPLIB archive:

```bash
bash benchmarking/collect_mip_relaxations.sh /tmp/miplib \
  benchmarking/spdlp_benchmark_instance_list ./instances
```

**Configure** the top of [run_spdlp.py](run_spdlp.py):

```python
JULIA = r"...\julia.exe"          # Julia 1.6.7 (section 2.4)
instances_dir = Path("./instances")
output_root = Path("./results_benchmark")
WITHSNAP = False                   # True: sPDLP with snapping
SNAPONLY = False                   # True: snap-only ablation
```

**Run** from the repository root:

```bash
python run_spdlp.py
```

For every instance, the script runs sPDLP with seeds 11, 22 and 33 and the
PDLP baseline once, with a limit of 3600 s and 10⁶ iterations, and computes

```text
ratio = sPDLP iterations / PDLP iterations      (below 1 favours sPDLP)
```

per seed, the geometric mean per instance over seeds, and the overall
geometric mean. A pair enters the geometric mean only when both runs reach
`TERMINATION_REASON_OPTIMAL`. Results are written to

```text
<output_root>/raw_results.csv          every run: instance, config, seed, status, iterations
<output_root>/comparison_results.csv   valid pairs and their ratios
<output_root>/gm_summary.json          configuration, per-instance and overall geometric means
```

An interrupted batch can be restarted: runs whose summary JSON already
exists are reused. Use a new `output_root` for each configuration, so that
runs of different configurations are not mixed.

### 6.2 Plateau-and-wall instances (Section 1.1, Theorem 1, Figure 1)

**The instances.** For a block of `n` variables and one wall variable `w`:

```text
min  −δ·w
s.t. Σ_j x_j ≥ n/2          (dense row, operator norm √n)
     w ≥ 0                  (redundant row; it keeps w out of reach of
                             the empty-column presolve of FirstOrderLp)
     0 ≤ x_j ≤ 1,  0 ≤ w ≤ 1
```

The optimum has `w = 1` and value `−δ`. Family A has `δ = 0.01`; family B
has `δ = 0.5/√n`. More walls: `--walls k` (Appendix C).

**Generate** the instances used for the scaling experiment:

```bash
mkdir -p gen_wall_instances/scale
python gen_wall_instances/gen_wall_instances.py \
  --dims 1000 3000 10000 30000 100000 300000 1000000 \
  --outdir gen_wall_instances/scale
```

The files for n = 1000 to 5000 of Figure 1 are already in
[gen_wall_instances/](gen_wall_instances/).

**Settings of Theorem 1.** The theorem assumes a fixed step size and
`τ = σ`. [run_wall.py](run_wall.py) therefore runs every PDLP/sPDLP solve
with

```text
--l_inf_ruiz_iterations 0 --l2_norm_rescaling false --pock_chambolle_rescaling false
--step_size_policy constant
--scale_invariant_initial_primal_weight false --primal_importance 1.0
--primal_weight_update_smoothing 0.0
--relative_optimality_tol 1e-4 --absolute_optimality_tol 1e-4
```

The primal-weight options matter: with PDLP's default initial primal weight
`‖c‖/‖b‖`, the primal step is so large that `w` reaches the wall in one
step, and the instance is solved in a few iterations by every method.

**Run** from the repository root:

```bash
python run_wall.py
```

It runs four configurations on every instance in
`gen_wall_instances/scale`:

| Name | Configuration | Seeds |
|---|---|---|
| `pdlp` | PDLP, adaptive restart | one run |
| `spdlp` | sPDLP (Algorithm 1) | 11, 22, 33 |
| `spdlp_snap` | sPDLP with snapping | 11, 22, 33 |
| `spdlp_snaponly` | snap-only ablation | 11, 22, 33 |

Then it runs [run_wall_mosek.jl](run_wall_mosek.jl) (MOSEK with presolve,
MOSEK without presolve, HiGHS) and prints a summary.

Useful options:

```bash
python run_wall.py --dims 1000 10000          # only these sizes
python run_wall.py --configs pdlp spdlp_snap  # only these configurations
python run_wall.py --no_mosek                 # skip MOSEK/HiGHS
python run_wall.py --summary_only             # recompute the summary from the CSVs
```

Outputs, in `wall_results/`:

```text
wall_pdlp.csv          every PDLP/sPDLP run: status, iterations, time, number of restarts
wall_commercial.csv    MOSEK/HiGHS: status, objective, time, iterations
wall_ratios.csv        ratios method / reference
<instance>/<config>[_seed<s>]/   solver output of each run (section 7)
```

The summary reports, for `spdlp`, `spdlp_snap` and `spdlp_snaponly`, the
geometric mean over seeds of *method / reference* per instance, then the
geometric mean over instances per family and overall. The references are
PDLP (iterations and time), and MOSEK and HiGHS (time only: interior-point
and simplex iterations are not comparable with PDHG iterations). When a
reference stopped at the time or iteration limit, the ratio is an upper
bound and is printed as `<=`; when the method stopped at a limit, it is a
lower bound, `>=`, and it is left out of the geometric means.

**Run time.** Without snapping, the number of iterations grows like `√n`
in family A and like `n` in family B, and each iteration costs `O(n)`. Up to
n = 10⁵ the whole grid takes a few hours on a laptop; at n = 3·10⁵ and 10⁶
the runs without snapping reach the one-hour limit. Runs with snapping take
seconds at every size.

**Reference check (Figure 1).**
[gen_wall_instances/check_wall_pdhg.py](gen_wall_instances/check_wall_pdhg.py)
is an independent NumPy implementation of plain PDHG (fixed steps, no
preconditioning) with three restart schemes; its output for the files of
Figure 1 is in
[gen_wall_instances/check_results.txt](gen_wall_instances/check_results.txt):

```bash
python gen_wall_instances/check_wall_pdhg.py gen_wall_instances/wall*_n*.mps
```

### 6.3 PageRank LPs with coupled walls (appendix)

**The instances.** A PageRank block (Nesterov 2014) on a graph of `N`
nodes made of two Barabási–Albert communities of `N/2` nodes joined by 50
random cross edges, with `k` wall variables `w_l ∈ [0, 1]` of cost `−δ`.
Wall `l` enters two PageRank rows, one in each community, with
coefficients `−ε` and `+ε`, so it moves restart probability from one
community to the other. Every `w ∈ [0, 1]^k` is feasible and the optimum is
`w = 1`, of value `−k·δ`. With `--free_x` the bounds `x ≥ 0` are dropped
(they are implied by the PageRank rows), so snapping can move only the
walls. The docstring of
[gen_wall_instances/gen_pagerank_wall.py](gen_wall_instances/gen_pagerank_wall.py)
gives the full model. One instance of the appendix:

```bash
python gen_wall_instances/gen_pagerank_wall.py --nodes 10000 --l1_scale one \
  --free_x --walls 8 --delta 0.001 --coupling balanced --communities 50 \
  --outdir output/c4_communities/runs
```

This writes `pagerank_n10000_l1one_free_com50_bal_w8.mps`.
[output/c4_communities/scripts/check_properties.jl](output/c4_communities/scripts/check_properties.jl)
checks the properties the appendix uses (`‖K‖₂` against `√N`, the PageRank
vector, the reduced cost `−δ` of every wall):

```bash
julia +1.6.7 --project=scripts output/c4_communities/scripts/check_properties.jl \
  output/c4_communities/runs/pagerank_n10000_l1one_free_com50_bal_w8.mps
```

**The runs.** The batch scripts are PowerShell; set `$J16` and `$J11` at
the top of each (section 2.4). They generate the missing instances, skip
every run that already has a result, and run one job at a time so that
timings are not shared. Every PDLP run uses the settings of Theorem 1
(section 6.2), `ε = 10⁻⁴`, a one-hour limit and a limit of 10⁶ iterations.

| Script | What it runs |
|---|---|
| [c4com_table.ps1](output/c4_communities/scripts/c4com_table.ps1) | `N ∈ {10⁴, 3·10⁴, 10⁵}`, `k ∈ {1, 8, 32}`: sPDLP with snapping (seeds 11, 22, 33), sPDLP (seed 11), PDLP, MOSEK and HiGHS |
| [c4com_large.ps1](output/c4_communities/scripts/c4com_large.ps1) | `N ∈ {3·10⁵, 5·10⁵, 7·10⁵, 10⁶}`, same configurations without HiGHS |
| [c4com_mosek1t.ps1](output/c4_communities/scripts/c4com_mosek1t.ps1) | MOSEK on a single thread, as PDLP, for `N ≤ 10⁵` |
| [peakmem_cap.ps1](output/c4_communities/scripts/peakmem_cap.ps1) | helper: runs one job, records its peak memory and stops it above 13 GB of working set or 32 GB committed |

```powershell
& .\output\c4_communities\scripts\c4com_table.ps1
& .\output\c4_communities\scripts\c4com_large.ps1
& .\output\c4_communities\scripts\c4com_mosek1t.ps1
```

Once a solver stops without optimality at some size (time limit, iteration
limit or out of memory), it is not run at larger sizes and the failure is
recorded in `<instance>_<label>.skipped`. A run that reports optimality with
an objective more than `10⁻³` (relative) from `−k·δ` counts as a failure:
sPDLP and PDLP without snapping sometimes stop on the plateau with `w ≈ 0.9`.

**The table.**
[table_rows.py](output/c4_communities/scripts/table_rows.py) reads the run
folders and prints the rows of the table of the appendix, in LaTeX:

```bash
python output/c4_communities/scripts/table_rows.py
```

---

## 7. Output files

Each call of `solve_qp.jl` writes to `--output_dir`:

| File | Content |
|---|---|
| `<instance>_summary.json` | termination reason, iteration count, solve time, final statistics |
| `<instance>_full_log.json.gz` | statistics at every termination check |
| `<instance>_primal.txt`, `<instance>_dual.txt` | solution vectors |

It also writes `performance_profile.json` and `convergence_score_log.txt`
(score at every check, with restarts marked) to the **working directory**.
`run_wall.py` runs each solve inside its output directory, so these files
stay with the run.

At `--verbosity 1`, the log shows the lines `===== BEFORE RESTART =====` and
`===== RESTART POINT =====` at every restart (used by `run_wall.py` to count
restarts); at `--verbosity 2` and above, it also shows the statistics of the
restart point.

---

## 8. Reproducibility notes

- **Randomness.** sPDLP is stochastic. `--seed` seeds Julia's global random
  number generator at the start of the solve; with the same instance,
  options, seed and Julia version, a run is reproduced exactly. The random
  draws are, in order: the restart decision, `θ`, then one draw per
  eligible coordinate for snapping. With snapping off, no draws are made for
  it.
- **Evaluation schedule.** Restart and termination checks happen every 40
  iterations and at the first 10 iterations, for both PDLP and sPDLP, as in
  FirstOrderLp.
- **Fixed settings.** Keep the Julia and package versions (the
  `Manifest.toml` files), the tolerances, the limits and the evaluation
  frequency fixed when comparing runs.
- **Times.** `solve_time_sec` includes Julia's compilation of the solver on
  its first call, a few seconds per run, because each run starts a new Julia
  process. Iteration counts are not affected. MOSEK and HiGHS times in
  `run_wall_mosek.jl` are measured after a warm-up solve.
- **Hardware.** The experiments of the paper were run on a laptop with an
  Intel Core i5-1145G7 (2.6 GHz) and 16 GB of memory, under Windows.

---

## 9. Changes with respect to FirstOrderLp

- New restart scheme `STOCHASTIC_RESTART_BEST_DESTINATION`, with snapping
  and the snap-only ablation (`src/saddle_point.jl`).
- `run_restart_scheme` receives the previous iterate, the step size, the
  score of the running average and the termination criteria.
- After any restart, the product `Kᵀy` is recomputed, since sPDLP can move
  the dual iterate.
- `--seed` option; the random number generator is seeded in `optimize`.
- Default optimality tolerances changed from `1e-6` to `1e-4`
  (`src/termination.jl`).
- Extra logging: restart markers, the convergence-score log and
  performance-profile statistics (first iteration and time at which the
  tolerances `1e-1`, …, `1e-4` are reached).
- With `NO_RESTARTS`, the artificial restart of FirstOrderLp is disabled.

The PDLP baseline (`--restart_scheme adaptive_normalized`) follows the
original code path; on the instances we checked, it gives the same iteration
counts as the original FirstOrderLp.

---

## 10. Known limitations

- Only `--method pdhg` supports the new options. The mirror-prox method of
  FirstOrderLp (`--method mirror-prox`) was not updated to the new restart
  interface and does not run.
- The unit tests in [test/](test/) are those of FirstOrderLp and were not
  updated to the new constructor signatures (`construct_restart_parameters`
  and `PdhgParameters`).
- `L0 = 200` and the exponent `0.6` are constants in the code, not options.

---

## 11. Troubleshooting

- **`Package FirstOrderLp does not have JSON3 in its dependencies`.** A
  warning, not an error. It disappears after
  `julia +1.6.7 --project=scripts -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'`.
- **A benchmark entry shows `solver_failed_returncode_<N>`.** The Julia
  error is in `log.txt` of that run's output directory.
- **`PermissionError` when writing a CSV on Windows.** The file is open in
  another program (for example Excel). Close it and run the script again;
  finished runs are reused.
- **Errors when several runs start at once.** Julia 1.6 can fail while
  compiling the package in parallel processes (`EBUSY`). The drivers run
  solves one at a time; do not start two drivers at the same time.

---

## 12. License

The code is based on FirstOrderLp.jl and is distributed under the Apache
License 2.0; see [LICENSE](LICENSE) and the headers of the source files.

---

## 13. Acknowledgments

This work has been supported by European Union's HORIZON-MSCA-2022-DN-JD
programme under the Horizon Europe (HORIZON) Marie Skłodowska-Curie Actions,
grant agreement 101120296 (TENORS).
