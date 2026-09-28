# sPDLP

**sPDLP** is a stochastic restart extension of PDLP/PDHG implemented in the
[`FirstOrderLp`](https://github.com/google-research/FirstOrderLp) codebase.
The implementation in this repository is designed for reproducible comparison
against the standard PDLP **adaptive-normalized** restart baseline.

This repository accompanies an ICLR submission. The code focuses on the
restart mechanism and keeps the underlying PDHG updates and the original PDLP
adaptive restart logic unchanged except where required to support sPDLP.

---

## 1. Method overview

sPDLP augments PDLP with a stochastic restart rule. At each restart evaluation
checkpoint, the method:

1. checks a near-convergence cutoff;
2. computes a movement-based restart merit from the change between consecutive
   primal-dual iterates;
3. converts that merit, the current restart-epoch length, and an effective
   restart count into a restart probability;
4. samples a Bernoulli restart decision;
5. if a restart is triggered, evaluates three candidate restart destinations:
   - the current iterate,
   - the running average iterate,
   - a random interpolation between the current and average iterates;
6. selects the candidate with the smallest restart score;
7. resets the running average and starts a new restart epoch.

The implementation uses the solver's weighted primal and dual norms for the
movement merit.

### Restart score

The destination score used by sPDLP is

```text
relative_l2_primal_residual
+ relative_l2_dual_residual
+ relative_optimality_gap
```

and the restart destination with the smallest score is selected.

### Restart merit

Let the current and previous iterates be

```text
(x_k, y_k), (x_{k-1}, y_{k-1}).
```

The implementation uses

```text
M_k =
sqrt(
    ||x_k - x_{k-1}||_P^2
    +
    ||y_k - y_{k-1}||_D^2
)
```

where `P` and `D` are the current primal and dual norm weights.

### Restart probability

The implementation computes

```text
c              = -log(1 - p_max)
merit_factor   = 1 - exp(-M_k)
effective_len  = sqrt(M_k) * 200 * 2^(0.6 r)
length_factor  = L_k / (L_k + effective_len)

activation =
    length_factor *
    (
        merit_factor
        +
        (1 - merit_factor) * length_factor
    )

p_k = max(1 - exp(-c * activation), p_min)
```

and restarts when a uniform random draw is smaller than `p_k`.

The effective restart count is

```text
r = number_of_previous_stochastic_restarts ÷ reff_divisor
```

using integer division.

### Near-convergence cutoff

sPDLP disables stochastic restarts once the score supplied to the restart
routine is sufficiently close to the solver tolerance:

```text
score <= near_convergence_multiple * eps_optimal_relative
```

For the experiments reported with this code, the multiplier is `2.5`.

---

## 2. Experimental configuration

The main sPDLP configuration used by the benchmark driver is:

| Parameter | Value |
|---|---:|
| `restart_scheme` | `stochastic_restart_best_destination` |
| `p_max` | `0.7` |
| `p_min` | `0.003` |
| `reff_divisor` | `3` |
| `near_convergence_multiple` | `2.5` |
| seeds | `11, 22, 33` |

The PDLP baseline is:

```text
restart_scheme = adaptive_normalized
```

The benchmark driver runs sPDLP for all three seeds and runs the
adaptive-normalized baseline once per instance.

---

## 3. Repository components

The main files involved in the implementation are:

```text
src/saddle_point.jl
    Restart data structures, original PDLP restart rules, and the sPDLP
    stochastic restart rule.

src/primal_dual_hybrid_gradient.jl
    PDHG solver loop, restart evaluation calls, RNG seeding, and primal-weight
    updates after a restart.

scripts/solve_qp.jl
    Command-line interface for running PDHG/PDLP on MPS/QPS instances.

<benchmark script>
    Python driver used to run sPDLP and the adaptive-normalized baseline over
    a benchmark directory and compute iteration-count ratios.
```

---

## 4. Requirements

The experiments were run with:

```text
Julia 1.6.7
Python 3
```

The benchmark script in this repository contains a local path to the Julia
binary. Edit `JULIA` in the Python benchmark driver to match your installation.

The solver is run with the Julia environment in `scripts`:

```bash
julia --project=scripts
```

Before running experiments, instantiate the Julia environment:

```bash
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
```

A quick package-load check is:

```bash
julia --project=scripts -e 'using FirstOrderLp; println("PACKAGE LOAD OK")'
```

---

## 5. Running a single sPDLP solve

Example:

```bash
julia --project=scripts scripts/solve_qp.jl \
  --instance_path path/to/instance.mps \
  --output_dir output/spdlp_seed11 \
  --time_sec_limit 3600 \
  --iteration_limit 1000000 \
  --method pdhg \
  --verbosity 3 \
  --restart_scheme stochastic_restart_best_destination \
  --stochastic_restart_probability_high 0.7 \
  --stochastic_restart_probability_low 0.003 \
  --best_destination_reff_divisor 3 \
  --best_destination_near_convergence_multiple 2.5 \
  --seed 11
```

On Windows PowerShell, the same command can be written as:

```powershell
julia.exe `
  --project=scripts `
  scripts/solve_qp.jl `
  --instance_path path\to\instance.mps `
  --output_dir output\spdlp_seed11 `
  --time_sec_limit 3600 `
  --iteration_limit 1000000 `
  --method pdhg `
  --verbosity 3 `
  --restart_scheme stochastic_restart_best_destination `
  --stochastic_restart_probability_high 0.7 `
  --stochastic_restart_probability_low 0.003 `
  --best_destination_reff_divisor 3 `
  --best_destination_near_convergence_multiple 2.5 `
  --seed 11
```

---

## 6. Running the PDLP adaptive-normalized baseline

```bash
julia --project=scripts scripts/solve_qp.jl \
  --instance_path path/to/instance.mps \
  --output_dir output/baseline_adaptive_normalized \
  --time_sec_limit 3600 \
  --iteration_limit 1000000 \
  --method pdhg \
  --verbosity 3 \
  --restart_scheme adaptive_normalized
```

The sPDLP and baseline runs use the same PDHG solver implementation and differ
in the restart scheme.

---

## 7. Benchmark protocol

The supplied Python benchmark driver performs the following procedure for each
instance:

1. run sPDLP with seeds `11`, `22`, and `33`;
2. run the PDLP adaptive-normalized baseline;
3. read the solver summary JSON files;
4. retain a comparison only when both sPDLP and the baseline terminate with
   `TERMINATION_REASON_OPTIMAL`;
5. compute

```text
ratio = sPDLP iteration count / baseline iteration count
```

Therefore:

```text
ratio < 1    sPDLP used fewer iterations
ratio = 1    both methods used the same number of iterations
ratio > 1    the adaptive-normalized baseline used fewer iterations
```

The script reports:

- the ratio for each valid instance/seed pair;
- the geometric mean across valid seeds for each instance;
- the overall geometric mean across all valid instance/seed pairs.

The benchmark accepts both:

```text
*.mps
*.mps.gz
```

files.

### Benchmark directory

The current benchmark script searches:

```text
./Final_check
```

for instances and writes results under:

```text
./check_instances
```

Edit these paths in the benchmark driver if your local layout is different.

### Resuming interrupted experiments

The benchmark driver reuses an existing run when its summary JSON already
exists and contains a termination reason. This allows long experiment batches
to be stopped and restarted without rerunning completed solves.

---

## 8. Benchmark outputs

The benchmark driver creates:

```text
check_instances/raw_results.csv
check_instances/comparison_results.csv
check_instances/gm_summary.json
```

Individual solver output directories also contain the standard
`solve_qp.jl` outputs, including the summary JSON used by the benchmark
driver.

`raw_results.csv` records:

```text
instance
config
seed
termination_reason
iteration_count
```

`comparison_results.csv` records valid optimal comparisons:

```text
instance
seed
treatment_iterations
baseline_iterations
ratio_treatment_over_baseline
```

`gm_summary.json` stores the experiment configuration, per-instance geometric
means, and the overall geometric mean.

---

## 9. Reproducibility

sPDLP is stochastic. Reproducibility therefore requires fixing the RNG seed.

The solver accepts:

```text
--seed <integer>
```

and seeds Julia's random number generator at the start of the PDHG solve.

The benchmark configuration uses:

```text
11
22
33
```

For exact reproduction of a reported run, keep fixed:

- the problem instance;
- Julia and package versions;
- the sPDLP parameters;
- the RNG seed;
- termination tolerances;
- restart/termination evaluation frequency;
- iteration and time limits.

The benchmark commands explicitly pass all four sPDLP restart parameters, so
the reported experiments do not depend on their command-line default values.

---

## 10. Default restart-evaluation schedule

The command-line solver uses a termination/restart evaluation frequency of
`40` iterations by default.

This frequency is controlled by:

```text
--termination_evaluation_frequency
```

and should be kept fixed when reproducing the reported experiments.

---

## 11. Implementation notes

### Weighted movement merit

The current implementation uses the weighted primal and dual norms employed by
PDHG when computing the sPDLP movement merit. This is the behavior used by the
benchmark code.

### Restart destination

When a restart is triggered, sPDLP evaluates:

```text
average iterate
current iterate
random interpolation
```

where the interpolation is

```text
theta * average + (1 - theta) * current,
theta ~ Uniform(0, 1).
```

The candidate with the smallest restart score is used as the new restart
point.

### Original PDLP restart baseline

The original `ADAPTIVE_NORMALIZED` restart implementation remains available
and is used as the main baseline in the benchmark driver.

---

## 12. Troubleshooting

### `JSON3` dependency warning

Some local configurations may print a warning similar to:

```text
Package FirstOrderLp does not have JSON3 in its dependencies
```

If `JSON3` is intentionally used by the current repository version, make sure
the active Julia project declares it consistently and run:

```bash
julia --project=scripts -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
```

The warning itself is different from a solver runtime error; inspect the first
`ERROR:` and its stack trace when debugging a failed run.

### Failed benchmark run

The Python benchmark driver records a nonzero Julia exit status as:

```text
solver_failed_returncode_<N>
```

The detailed Julia exception is stored in that run's:

```text
log.txt
```

Always inspect that file before interpreting a failed benchmark entry.

---

## 13. Citation

This repository accompanies an anonymous ICLR submission. Citation information
can be added here after the review process or publication.

```bibtex
@inproceedings{spdlp,
  title  = {sPDLP},
  author = {Anonymous},
  booktitle = {International Conference on Learning Representations},
  year   = {TBD}
}
```

---

## 14. License

The code is based on FirstOrderLp source files distributed under the
Apache License, Version 2.0. See the repository license and source-file headers
for details.
