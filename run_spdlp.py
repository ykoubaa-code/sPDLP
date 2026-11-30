"""
Run the current sPDLP method on a NEW benchmark set and compare it
against the PDLP adaptive-normalized baseline.

Order:
    1. Run sPDLP first:
         stochastic_restart_best_destination
         p_max = 0.7
         p_min = 0.003
         reff_divisor = 3
         near_convergence_multiple = 2.5

       Seeds: 11, 22, 33

    2. Run the baseline:
         PDLP / PDHG
         restart_scheme = adaptive_normalized

    3. Compute:
         ratio = sPDLP_iterations / baseline_iterations

       Therefore:
         ratio < 1.0  -> sPDLP uses fewer iterations
         ratio = 1.0  -> same iteration count
         ratio > 1.0  -> baseline uses fewer iterations

    4. Report:
         - geometric mean per instance across seeds
         - overall geometric mean across all valid instance/seed pairs

Only runs where BOTH sPDLP and the baseline terminate optimally are
included in the GM.

The script accepts BOTH:
    *.mps
    *.mps.gz
"""

import csv
import json
import math
import subprocess
from pathlib import Path


# ===========================================================================
# Paths
# ===========================================================================

# Julia 1.6.7 as installed by juliaup on Windows; change it to the path of
# your Julia 1.6.7 executable (README, section 2.4).
JULIA = str(
    Path.home() / ".julia" / "juliaup"
    / "julia-1.6.7+0.x64.w64.mingw32" / "bin" / "julia.exe"
)

# The <name>.mps.gz files of the instances to solve: the 68 instances of
# benchmarking/spdlp_benchmark_instance_list for Section 7, or the 14 of
# benchmarking/spdlp_tuning_instance_list for the tuning.
instances_dir = Path("./instances")


# All experiment results go here.
output_root = Path("./results_benchmark")
output_root.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Experiment configuration
# ===========================================================================

SEEDS = [11, 22, 33]

REFF_DIVISOR = 3
P_MAX = 0.7
P_MIN = 0.003
CUTOFF = 2.5
# Section 7: both False.  WITHSNAP = True gives sPDLP with snapping
# (Appendix G.1), SNAPONLY = True the snap-only ablation.
WITHSNAP = False
SNAPONLY = False

COMMON_FLAGS = [
    "--time_sec_limit", "3600",
    "--iteration_limit", "1000000",
    "--method", "pdhg",
    "--verbosity", "3",
]


# ---------------------------------------------------------------------------
# sPDLP
# ---------------------------------------------------------------------------

TREATMENT_FLAGS = [
    "--restart_scheme", "stochastic_restart_best_destination",
    "--stochastic_restart_probability_high", str(P_MAX),
    "--stochastic_restart_probability_low", str(P_MIN),
    "--best_destination_reff_divisor", str(REFF_DIVISOR),
    "--best_destination_near_convergence_multiple", str(CUTOFF),
    "--with_snapping", str(WITHSNAP).lower(),
    "--snap_only", str(SNAPONLY).lower(),
]


# ---------------------------------------------------------------------------
# PDLP adaptive-normalized baseline
# ---------------------------------------------------------------------------

BASELINE_FLAGS = [
    "--restart_scheme", "adaptive_normalized",
]


# ===========================================================================
# Instance discovery
# ===========================================================================

def get_instance_name(path):
    """
    Convert:

        wallA_n1000.mps       -> wallA_n1000
        wallA_n1000.mps.gz    -> wallA_n1000
    """

    name = path.name

    if name.endswith(".mps.gz"):
        return name[:-7]

    if name.endswith(".mps"):
        return name[:-4]

    return path.stem


# Accept BOTH compressed and uncompressed MPS files.
INSTANCE_PATHS = sorted(
    list(instances_dir.glob("*.mps")) +
    list(instances_dir.glob("*.mps.gz")),
    key=lambda p: p.name,
)


if not INSTANCE_PATHS:
    raise RuntimeError(
        "\nNo .mps or .mps.gz instances found.\n"
        f"Searched directory:\n  {instances_dir.resolve()}\n"
    )


# Build (instance_name, instance_path) pairs.
INSTANCES = []

seen_names = set()

for path in INSTANCE_PATHS:
    name = get_instance_name(path)

    if name in seen_names:
        raise RuntimeError(
            f"Duplicate instance name detected: {name}\n"
            "You probably have both .mps and .mps.gz versions "
            "of the same problem."
        )

    seen_names.add(name)
    INSTANCES.append((name, path))


print()
print("=" * 80)
print("INSTANCES FOUND")
print("=" * 80)

print(f"\nDirectory:")
print(f"  {instances_dir.resolve()}")

print(f"\nFound {len(INSTANCES)} instance(s):")

for name, path in INSTANCES:
    print(f"  {path.name}")

print()


# ===========================================================================
# Helpers
# ===========================================================================

def summary_path_for(out_dir, instance_name):
    return out_dir / f"{instance_name}_summary.json"


def read_summary(summary_path):
    """Read the fields needed from a solver summary."""

    with open(summary_path, "r") as f:
        data = json.load(f)

    return {
        "termination_reason": data.get("termination_reason"),
        "iteration_count": data.get("iteration_count"),
    }


def load_existing_run(out_dir, instance_name):
    """
    Reuse an already completed run if its summary exists.

    This lets the experiment be stopped and restarted without rerunning
    everything.
    """

    summary_path = summary_path_for(
        out_dir,
        instance_name,
    )

    if not summary_path.exists():
        return None

    try:
        result = read_summary(summary_path)
    except (OSError, json.JSONDecodeError):
        return None

    if result.get("termination_reason") is None:
        return None

    return result


def run_solve(
    instance_name,
    instance_path,
    out_dir,
    extra_flags,
    seed=None,
):
    """
    Run one solver configuration.
    """

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cmd = [
        JULIA,
        "--project=scripts",
        "scripts/solve_qp.jl",
        "--instance_path", str(instance_path),
        "--output_dir", str(out_dir),
    ] + COMMON_FLAGS + extra_flags

    if seed is not None:
        cmd += [
            "--seed",
            str(seed),
        ]

    log_file = out_dir / "log.txt"

    print()
    print("COMMAND:")
    print(" ".join(cmd))
    print()

    with open(log_file, "w") as log:

        result = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    summary_path = summary_path_for(
        out_dir,
        instance_name,
    )

    if result.returncode != 0:

        return {
            "termination_reason":
                f"solver_failed_returncode_{result.returncode}",
            "iteration_count": None,
        }

    if not summary_path.exists():

        return {
            "termination_reason": "summary_missing",
            "iteration_count": None,
        }

    return read_summary(summary_path)


def is_optimal(result):

    return (
        result is not None
        and result.get("termination_reason")
        == "TERMINATION_REASON_OPTIMAL"
        and result.get("iteration_count") is not None
    )


def geomean(values):
    """
    Geometric mean of positive values.
    """

    if not values:
        return None

    if any(v <= 0 for v in values):
        raise ValueError(
            "Geometric mean requires positive values."
        )

    return math.exp(
        sum(math.log(v) for v in values)
        / len(values)
    )


def save_raw_results(rows):

    raw_csv = output_root / "raw_results.csv"

    with open(
        raw_csv,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "instance",
                "config",
                "seed",
                "termination_reason",
                "iteration_count",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)


# ===========================================================================
# Storage
# ===========================================================================

rows = []

per_instance = {
    name: {
        "treatment": {},
        "baseline": None,
    }
    for name, _ in INSTANCES
}


# ===========================================================================
# Run benchmark
# ===========================================================================

for index, (name, instance_path) in enumerate(
    INSTANCES,
    start=1,
):

    print()
    print("=" * 80)
    print(
        f"[{index}/{len(INSTANCES)}] "
        f"INSTANCE: {name}"
    )
    print("=" * 80)

    print(f"File: {instance_path}")


    # =======================================================================
    # 1. sPDLP FIRST
    # =======================================================================

    print()
    print("-" * 80)
    print("sPDLP")
    print("-" * 80)


    for seed in SEEDS:

        treat_out = (
            output_root
            / name
            / f"bestdest_div3_cutoff25_seed{seed}"
        )

        treat_result = load_existing_run(
            treat_out,
            name,
        )

        resumed = treat_result is not None


        if treat_result is None:

            print()
            print(
                f"[{name}] Running sPDLP "
                f"with seed={seed}"
            )

            treat_result = run_solve(
                instance_name=name,
                instance_path=instance_path,
                out_dir=treat_out,
                extra_flags=TREATMENT_FLAGS,
                seed=seed,
            )


        per_instance[name]["treatment"][seed] = (
            treat_result
        )


        rows.append({
            "instance": name,
            "config": "bestdest_div3_cutoff25",
            "seed": seed,
            **treat_result,
        })


        tag = " [RESUMED]" if resumed else ""


        print(
            f"[{name}] "
            f"sPDLP seed={seed}"
            f" -> {treat_result}{tag}",
            flush=True,
        )


        # Save after every run.
        save_raw_results(rows)


    # =======================================================================
    # 2. BASELINE SECOND
    # =======================================================================

    print()
    print("-" * 80)
    print("PDLP ADAPTIVE-NORMALIZED BASELINE")
    print("-" * 80)


    baseline_out = (
        output_root
        / name
        / "baseline_adaptive_normalized"
    )


    baseline_result = load_existing_run(
        baseline_out,
        name,
    )


    resumed = baseline_result is not None


    if baseline_result is None:

        print()
        print(
            f"[{name}] "
            "Running adaptive-normalized baseline"
        )

        baseline_result = run_solve(
            instance_name=name,
            instance_path=instance_path,
            out_dir=baseline_out,
            extra_flags=BASELINE_FLAGS,
        )


    per_instance[name]["baseline"] = (
        baseline_result
    )


    rows.append({
        "instance": name,
        "config": "baseline_adaptive_normalized",
        "seed": "",
        **baseline_result,
    })


    tag = " [RESUMED]" if resumed else ""


    print(
        f"[{name}] baseline"
        f" -> {baseline_result}{tag}",
        flush=True,
    )


    save_raw_results(rows)


    # =======================================================================
    # Immediate result for this instance
    # =======================================================================

    if is_optimal(baseline_result):

        baseline_iters = baseline_result[
            "iteration_count"
        ]

        current_ratios = []

        print()
        print(
            f"[{name}] Current comparison:"
        )

        print(
            f"  baseline iterations = "
            f"{baseline_iters}"
        )


        for seed in SEEDS:

            treatment_result = (
                per_instance[name]
                ["treatment"]
                .get(seed)
            )

            if is_optimal(treatment_result):

                treatment_iters = (
                    treatment_result[
                        "iteration_count"
                    ]
                )

                ratio = (
                    treatment_iters
                    / baseline_iters
                )

                current_ratios.append(ratio)

                print(
                    f"  seed {seed}: "
                    f"{treatment_iters} / "
                    f"{baseline_iters} "
                    f"= {ratio:.6f}"
                )

            else:

                print(
                    f"  seed {seed}: "
                    "no valid optimal comparison"
                )


        instance_gm = geomean(
            current_ratios
        )

        if instance_gm is not None:

            print(
                f"\n  ==> GM for {name}"
                f" = {instance_gm:.6f}"
            )


    else:

        print()
        print(
            f"[{name}] Cannot compute ratios: "
            "baseline did not terminate optimally."
        )


# ===========================================================================
# All solver runs completed
# ===========================================================================

print()
print("=" * 80)
print("ALL SOLVER RUNS FINISHED")
print("=" * 80)

print()
print("Raw results saved to:")
print(
    output_root
    / "raw_results.csv"
)


# ===========================================================================
# Calculate geometric means
# ===========================================================================

per_instance_gm = {}

all_ratios = []

comparison_rows = []


print()
print("=" * 80)
print("PER-INSTANCE RESULTS")
print("=" * 80)


for name, _ in INSTANCES:

    baseline_result = (
        per_instance[name]["baseline"]
    )

    ratios = []

    seed_ratios = {}


    # -----------------------------------------------------------------------
    # Baseline must be optimal
    # -----------------------------------------------------------------------

    if is_optimal(baseline_result):

        baseline_iters = (
            baseline_result[
                "iteration_count"
            ]
        )


        for seed in SEEDS:

            treatment_result = (
                per_instance[name]
                ["treatment"]
                .get(seed)
            )


            # ---------------------------------------------------------------
            # Treatment must also be optimal
            # ---------------------------------------------------------------

            if is_optimal(
                treatment_result
            ):

                treatment_iters = (
                    treatment_result[
                        "iteration_count"
                    ]
                )


                ratio = (
                    treatment_iters
                    / baseline_iters
                )


                ratios.append(ratio)

                all_ratios.append(ratio)

                seed_ratios[
                    str(seed)
                ] = ratio


                comparison_rows.append({

                    "instance":
                        name,

                    "seed":
                        seed,

                    "treatment_iterations":
                        treatment_iters,

                    "baseline_iterations":
                        baseline_iters,

                    "ratio_treatment_over_baseline":
                        ratio,

                })


    gm = geomean(
        ratios
    )


    per_instance_gm[name] = {

        "gm_ratio":
            gm,

        "n":
            len(ratios),

        "seed_ratios":
            seed_ratios,

    }


    if gm is None:

        print(
            f"[{name}] "
            f"GM = N/A "
            f"(no valid treatment/baseline pairs)"
        )

    else:

        print(
            f"[{name}] "
            f"GM(our_method / baseline)"
            f" = {gm:.6f} "
            f"(n={len(ratios)})"
        )


# ===========================================================================
# Overall GM
# ===========================================================================

overall_gm = geomean(
    all_ratios
)


print()
print("=" * 80)
print("OVERALL RESULT")
print("=" * 80)


if overall_gm is None:

    print()
    print(
        "No valid treatment/baseline "
        "pairs were available."
    )


else:

    print()
    print(
        "Overall GM("
        "sPDLP / adaptive-normalized baseline"
        f") = {overall_gm:.6f}"
    )

    print(
        f"Valid comparisons: "
        f"n={len(all_ratios)}"
    )


    print()

    if overall_gm < 1.0:

        reduction = (
            1.0 - overall_gm
        ) * 100

        print(
            "sPDLP USES FEWER ITERATIONS"
        )

        print(
            f"GM iteration reduction "
            f"= {reduction:.2f}%"
        )


    elif overall_gm > 1.0:

        increase = (
            overall_gm - 1.0
        ) * 100

        print(
            "sPDLP USES MORE ITERATIONS"
        )

        print(
            f"GM iteration increase "
            f"= {increase:.2f}%"
        )


    else:

        print(
            "Both methods have the same "
            "geometric-mean iteration count."
        )


# ===========================================================================
# Save detailed comparison CSV
# ===========================================================================

comparison_csv = (
    output_root
    / "comparison_results.csv"
)


with open(
    comparison_csv,
    "w",
    newline="",
) as f:

    writer = csv.DictWriter(

        f,

        fieldnames=[
            "instance",
            "seed",
            "treatment_iterations",
            "baseline_iterations",
            "ratio_treatment_over_baseline",
        ],
    )

    writer.writeheader()

    writer.writerows(
        comparison_rows
    )


# ===========================================================================
# Save JSON summary
# ===========================================================================

summary = {

    "configuration": {

        "seeds":
            SEEDS,

        "p_max":
            P_MAX,

        "p_min":
            P_MIN,

        "reff_divisor":
            REFF_DIVISOR,

        "near_convergence_multiple":
            CUTOFF,

        "baseline_restart_scheme":
            "adaptive_normalized",

    },

    "num_instances":
        len(INSTANCES),

    "per_instance_gm":
        per_instance_gm,

    "overall_gm_ratio":
        overall_gm,

    "overall_n":
        len(all_ratios),

}


with open(
    output_root / "gm_summary.json",
    "w",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ===========================================================================
# Final paths
# ===========================================================================

print()
print("=" * 80)
print("OUTPUT FILES")
print("=" * 80)

print()
print(
    "Raw results:"
)
print(
    output_root
    / "raw_results.csv"
)

print()
print(
    "Detailed comparisons:"
)
print(
    comparison_csv
)

print()
print(
    "GM summary:"
)
print(
    output_root
    / "gm_summary.json"
)