"""
Run PDLP and the sPDLP variants on the plateau-and-wall instances
(Theorem 1 of the paper) under the hypotheses of the theorem:

    no diagonal preconditioning,
    constant step size,
    primal weight fixed at 1 (so tau = sigma) and never updated.

Configurations:
    pdlp            PDLP adaptive-normalized restart (deterministic, one run)
    spdlp           sPDLP, Algorithm 1 as stated
    spdlp_snap      sPDLP with snapping (snapped candidate joins the argmin)
    spdlp_snaponly  every restart moves to the snapped candidate (ablation)

Each run writes to its own directory
    <output_root>/<instance>/<config>[_seed<s>]/
and a run whose summary JSON already exists is reused, so an interrupted
batch can be restarted.  Results are collected in
    <output_root>/wall_pdlp.csv

At the end it also runs run_wall_mosek.jl (MOSEK and HiGHS on every
instance), which writes <output_root>/wall_commercial.csv, and prints a
summary: for spdlp, spdlp_snap and spdlp_snaponly, the geometric mean over
seeds of the ratio method / reference per instance, then the geometric mean
over instances per family and overall.  References: PDLP (iterations and
time), MOSEK and HiGHS (time).  Written to <output_root>/wall_ratios.csv.

Usage (from the repository root):
    python run_wall.py
    python run_wall.py --dims 1000 --configs pdlp spdlp_snap
    python run_wall.py --no_mosek
    python run_wall.py --summary_only   # recompute the summary only
"""

import argparse
import csv
import json
import re
import statistics
import subprocess
from pathlib import Path


# ===========================================================================
# Paths
# ===========================================================================

# Julia 1.6.7 runs the FirstOrderLp solver (PDLP / sPDLP).  Both paths are
# those of juliaup on Windows; change them to your executables (README,
# section 2.4).
JULIA = str(
    Path.home() / ".julia" / "juliaup"
    / "julia-1.6.7+0.x64.w64.mingw32" / "bin" / "julia.exe"
)

# Julia 1.11 (with JuMP, MosekTools and HiGHS) runs run_wall_mosek.jl.
JULIA_MOSEK = str(
    Path.home() / ".julia" / "juliaup"
    / "julia-1.11.8+0.x64.w64.mingw32" / "bin" / "julia.exe"
)
MOSEK_SCRIPT = Path("./run_wall_mosek.jl").resolve()

# Run this script from the repository root, as run_spdlp.py.
SOLVER = Path("./scripts/solve_qp.jl").resolve()
PROJECT = Path("./scripts").resolve()

# Wall instances produced by gen_wall_instances.py.
instances_dir = Path("./gen_wall_instances/scale")


# All experiment results go here.
output_root = Path("./wall_results")
output_root.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Experiment configuration
# ===========================================================================

SEEDS = [11, 22, 33]

# Hypotheses of Theorem 1.
THEOREM_FLAGS = [
    "--l_inf_ruiz_iterations", "0",
    "--l2_norm_rescaling", "false",
    "--pock_chambolle_rescaling", "false",
    "--step_size_policy", "constant",
    "--scale_invariant_initial_primal_weight", "false",
    "--primal_importance", "1.0",
    "--primal_weight_update_smoothing", "0.0",
]

COMMON_FLAGS = [
    "--method", "pdhg",
    "--verbosity", "1",
    "--relative_optimality_tol", "1e-4",
    "--absolute_optimality_tol", "1e-4",
    "--iteration_limit", "5000000",
    "--time_sec_limit", "3600",
]

SPDLP_FLAGS = [
    "--restart_scheme", "stochastic_restart_best_destination",
    "--stochastic_restart_probability_high", "0.7",
    "--stochastic_restart_probability_low", "0.003",
    "--best_destination_reff_divisor", "3",
    "--best_destination_near_convergence_multiple", "2.5",
]

# name -> (extra flags, stochastic?)
CONFIGS = {
    "pdlp": (["--restart_scheme", "adaptive_normalized"], False),
    "spdlp": (SPDLP_FLAGS + ["--with_snapping", "false"], True),
    "spdlp_snap": (SPDLP_FLAGS + ["--with_snapping", "true"], True),
    "spdlp_snaponly": (SPDLP_FLAGS + ["--snap_only", "true"], True),
}


# ===========================================================================
# Instances
# ===========================================================================

def parse_instance(path):
    """Return (name, family, n, delta) for a wallA_n1000.mps style file."""
    name = path.name[:-7] if path.name.endswith(".mps.gz") else path.stem
    match = re.fullmatch(r"wall([AB])_n(\d+)(?:_w\d+)?", name)
    if match is None:
        raise ValueError(f"Not a wall instance name: {path.name}")
    family, n = match.group(1), int(match.group(2))

    # delta is minus the objective coefficient of the first wall variable.
    delta = None
    with open(path) as fh:
        for line in fh:
            tokens = line.split()
            if len(tokens) == 3 and tokens[0] == "w1" and tokens[1] == "obj":
                delta = -float(tokens[2])
                break
    return name, family, n, delta


# ===========================================================================
# Running the solver
# ===========================================================================

def read_summary(summary_path):
    with open(summary_path) as f:
        data = json.load(f)
    return {
        "termination_reason": data.get("termination_reason"),
        "iteration_count": data.get("iteration_count"),
        "solve_time_sec": data.get("solve_time_sec"),
    }


def count_restarts(log_path):
    """Number of restarts printed in the solver log."""
    if not log_path.exists():
        return None
    with open(log_path, errors="replace") as f:
        return sum(1 for line in f if "===== RESTART POINT =====" in line)


def run_solve(name, instance_path, out_dir, flags, seed):
    """Run one configuration, or reuse it if it already finished."""
    summary_path = out_dir / f"{name}_summary.json"
    log_path = out_dir / "log.txt"

    if summary_path.exists():
        try:
            result = read_summary(summary_path)
            if result["termination_reason"] is not None:
                result["restarts"] = count_restarts(log_path)
                result["resumed"] = True
                return result
        except (OSError, json.JSONDecodeError):
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        JULIA,
        f"--project={PROJECT}",
        str(SOLVER),
        "--instance_path", str(instance_path),
        "--output_dir", str(out_dir),
    ] + THEOREM_FLAGS + COMMON_FLAGS + flags
    if seed is not None:
        cmd += ["--seed", str(seed)]

    # Run inside out_dir: the solver writes performance_profile.json and
    # convergence_score_log.txt to its working directory.
    with open(log_path, "w") as log:
        proc = subprocess.run(
            cmd, cwd=out_dir, stdout=log, stderr=subprocess.STDOUT
        )

    if proc.returncode != 0:
        result = {
            "termination_reason": f"solver_failed_returncode_{proc.returncode}",
            "iteration_count": None,
            "solve_time_sec": None,
        }
    elif not summary_path.exists():
        result = {
            "termination_reason": "summary_missing",
            "iteration_count": None,
            "solve_time_sec": None,
        }
    else:
        result = read_summary(summary_path)
    result["restarts"] = count_restarts(log_path)
    result["resumed"] = False
    return result


# ===========================================================================
# Summary: ratios with respect to PDLP, MOSEK and HiGHS
# ===========================================================================

OPTIMAL_PDLP = "TERMINATION_REASON_OPTIMAL"
OPTIMAL_COMMERCIAL = "OPTIMAL"
METHODS = ["spdlp", "spdlp_snap", "spdlp_snaponly"]

# A ratio is "exact" when both runs reached the tolerance.  When only the
# reference stopped at a limit, the ratio is at most the value shown ("<=");
# when only the method stopped at a limit, it is at least the value (">=").


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def geomean(values):
    return statistics.geometric_mean(values) if values else None


def pair_ratio(method_value, method_ok, ref_value, ref_ok):
    """Return (ratio, bound) for one method run against one reference run."""
    if method_value is None or ref_value is None or ref_value <= 0:
        return None, None
    if method_value <= 0:
        return None, None
    ratio = method_value / ref_value
    if method_ok and ref_ok:
        return ratio, "exact"
    if method_ok and not ref_ok:
        return ratio, "at_most"
    if ref_ok and not method_ok:
        return ratio, "at_least"
    return None, None


def combine_bounds(bounds):
    """Bound of a geometric mean of ratios with the given bounds."""
    kinds = set(bounds)
    if kinds == {"exact"}:
        return "exact"
    if kinds <= {"exact", "at_most"}:
        return "at_most"
    if kinds <= {"exact", "at_least"}:
        return "at_least"
    return None


def format_ratio(ratio, bound):
    if ratio is None or bound is None:
        return "-"
    prefix = {"exact": "", "at_most": "<=", "at_least": ">="}[bound]
    return f"{prefix}{ratio:.3g}"


def summarize(pdlp_csv, commercial_csv, ratios_csv):
    if not pdlp_csv.exists():
        print(f"No results in {pdlp_csv}")
        return
    with open(pdlp_csv, newline="") as f:
        runs = list(csv.DictReader(f))
    commercial = []
    if commercial_csv.exists():
        with open(commercial_csv, newline="") as f:
            commercial = list(csv.DictReader(f))

    instances = sorted(
        {(int(r["n"]), r["family"], r["instance"]) for r in runs}
    )

    # References: PDLP (iterations and time), commercial solvers (time only,
    # since interior-point or simplex iterations are not comparable with
    # PDHG iterations).
    references = [("pdlp", "iterations"), ("pdlp", "time")]
    for solver in sorted({r["solver"] for r in commercial}):
        references.append((solver, "time"))

    field = {"iterations": "iteration_count", "time": "solve_time_sec"}
    out_rows = []

    for ref, metric in references:
        for n, family, name in instances:
            if ref == "pdlp":
                ref_runs = [r for r in runs
                            if r["instance"] == name and r["config"] == "pdlp"]
                if not ref_runs:
                    continue
                ref_value = _to_float(ref_runs[0][field[metric]])
                ref_ok = ref_runs[0]["termination_reason"] == OPTIMAL_PDLP
            else:
                ref_runs = [r for r in commercial
                            if r["instance"] == name and r["solver"] == ref]
                if not ref_runs:
                    continue
                ref_value = _to_float(ref_runs[0]["solve_time_sec"])
                ref_ok = ref_runs[0]["status"] == OPTIMAL_COMMERCIAL

            for method in METHODS:
                ratios, bounds = [], []
                for r in runs:
                    if r["instance"] != name or r["config"] != method:
                        continue
                    ratio, bound = pair_ratio(
                        _to_float(r[field[metric]]),
                        r["termination_reason"] == OPTIMAL_PDLP,
                        ref_value, ref_ok,
                    )
                    if ratio is not None:
                        ratios.append(ratio)
                        bounds.append(bound)
                bound = combine_bounds(bounds) if bounds else None
                out_rows.append({
                    "instance": name, "family": family, "n": n,
                    "method": method, "reference": ref, "metric": metric,
                    "seeds_used": len(ratios),
                    "gm_ratio": geomean(ratios) if bound else None,
                    "bound": bound,
                })

    with open(ratios_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]) if out_rows
                                else ["instance"])
        writer.writeheader()
        writer.writerows(out_rows)

    # Print one table per (reference, metric).
    print("\n" + "=" * 80)
    print("SUMMARY: geometric mean over seeds of method / reference")
    print("(below 1 favours the method; <= / >= mark runs stopped at a limit)")
    print("=" * 80)
    for ref, metric in references:
        print(f"\n{metric} ratio with respect to {ref}")
        print(f"{'instance':18s}" + "".join(f"{m:>16s}" for m in METHODS))
        for n, family, name in instances:
            line = f"{name:18s}"
            for method in METHODS:
                row = next((r for r in out_rows
                            if r["instance"] == name and r["method"] == method
                            and r["reference"] == ref
                            and r["metric"] == metric), None)
                cell = format_ratio(row["gm_ratio"], row["bound"]) if row else "-"
                line += f"{cell:>16s}"
            print(line)

        # Geometric mean over instances: per family and overall.  Instances
        # where the reference stopped at a limit enter with their "<=" ratio,
        # which makes the GM an upper bound; instances where the method
        # stopped at a limit (">=") are left out.  (k) = instances used.
        families = sorted({f for _, f, _ in instances})
        for label, fams in [(f"GM family {f}", [f]) for f in families] + \
                           [("GM all", families)]:
            line = f"{label:18s}"
            for method in METHODS:
                rows = [r for r in out_rows
                        if r["family"] in fams and r["method"] == method
                        and r["reference"] == ref and r["metric"] == metric
                        and r["bound"] in ("exact", "at_most")]
                if rows:
                    gm = geomean([r["gm_ratio"] for r in rows])
                    prefix = "<=" if any(r["bound"] == "at_most"
                                         for r in rows) else ""
                    cell = f"{prefix}{gm:.3g} ({len(rows)})"
                else:
                    cell = "-"
                line += f"{cell:>16s}"
            print(line)

    print("\nNote: PDLP/sPDLP times include Julia's compilation of the solver "
          "(a few seconds per run); MOSEK/HiGHS times do not.")
    print(f"Ratios: {ratios_csv}")


# ===========================================================================
# Main
# ===========================================================================

FIELDS = [
    "instance", "family", "n", "delta", "config", "seed",
    "termination_reason", "iteration_count", "solve_time_sec", "restarts",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+",
                    help="only run instances with these n")
    ap.add_argument("--families", nargs="+", default=["A", "B"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS),
                    choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--no_mosek", action="store_true",
                    help="skip the MOSEK/HiGHS comparison at the end")
    ap.add_argument("--summary_only", action="store_true",
                    help="only recompute the summary from the existing CSVs")
    args = ap.parse_args()

    pdlp_csv = output_root / "wall_pdlp.csv"
    commercial_csv = output_root / "wall_commercial.csv"
    ratios_csv = output_root / "wall_ratios.csv"
    if args.summary_only:
        summarize(pdlp_csv, commercial_csv, ratios_csv)
        return

    instances = []
    for path in sorted(instances_dir.glob("wall*.mps")):
        name, family, n, delta = parse_instance(path)
        if family in args.families and (args.dims is None or n in args.dims):
            instances.append((n, family, name, delta, path.resolve()))
    instances.sort()
    if not instances:
        raise SystemExit(f"No matching instances in {instances_dir.resolve()}")

    csv_path = pdlp_csv
    rows = []

    total = sum(
        len(args.seeds) if CONFIGS[c][1] else 1 for c in args.configs
    ) * len(instances)
    done = 0

    for n, family, name, delta, path in instances:
        for config in args.configs:
            flags, stochastic = CONFIGS[config]
            for seed in (args.seeds if stochastic else [None]):
                done += 1
                run_name = config if seed is None else f"{config}_seed{seed}"
                out_dir = (output_root / name / run_name).resolve()
                result = run_solve(name, path, out_dir, flags, seed)
                rows.append({
                    "instance": name, "family": family, "n": n,
                    "delta": delta, "config": config,
                    "seed": "" if seed is None else seed,
                    **{k: result[k] for k in FIELDS[6:]},
                })
                tag = " [resumed]" if result["resumed"] else ""
                print(f"[{done}/{total}] {name:18s} {run_name:22s} "
                      f"{result['termination_reason']} "
                      f"iters={result['iteration_count']} "
                      f"time={result['solve_time_sec']} "
                      f"restarts={result['restarts']}{tag}", flush=True)

                # Save after every run.
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)

    # Median iteration count over seeds, optimal runs only.
    print("\nMedian iterations (optimal runs only)")
    header = f"{'instance':18s}" + "".join(f"{c:>16s}" for c in args.configs)
    print(header)
    for n, family, name, delta, path in instances:
        line = f"{name:18s}"
        for config in args.configs:
            iters = [
                r["iteration_count"] for r in rows
                if r["instance"] == name and r["config"] == config
                and r["termination_reason"] == "TERMINATION_REASON_OPTIMAL"
            ]
            line += f"{statistics.median(iters):>16.0f}" if iters else f"{'-':>16s}"
        print(line)
    print(f"\nResults: {csv_path}")

    # MOSEK and HiGHS on every instance in instances_dir.
    if not args.no_mosek:
        print("\n" + "=" * 80)
        print("MOSEK / HiGHS")
        print("=" * 80, flush=True)
        proc = subprocess.run([JULIA_MOSEK, str(MOSEK_SCRIPT)])
        if proc.returncode != 0:
            print(f"run_wall_mosek.jl failed with return code {proc.returncode}")

    summarize(pdlp_csv, commercial_csv, ratios_csv)


if __name__ == "__main__":
    main()
