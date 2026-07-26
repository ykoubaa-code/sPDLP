import csv
import json
import subprocess
from pathlib import Path
from shutil import move

instances_dir = Path("./benchmarking/mittelmann/")
output_root = Path("./Average_raw/SM_full")
csv_file = output_root / "performance_profiles.csv"

output_root.mkdir(exist_ok=True)

feature_fields = [
    "n",
    "m",
    "nnz",
    "density",
    "max_nonzeros_per_row",
    "max_nonzeros_per_column",
    "avg_nonzeros_per_row",
    "avg_nonzeros_per_column",
    "num_dense_rows",
    "num_dense_columns",
    "num_singleton_rows",
    "num_singleton_columns",
    "num_connected_components",
    "largest_component_size",
]

rows = []

for instance in instances_dir.glob("*.mps.gz"):
    name = instance.name.replace(".mps.gz", "")
    out_dir = output_root / name
    out_dir.mkdir(exist_ok=True)

    cmd = [
        r"C:\Users\ykoubaa\.julia\juliaup\julia-1.6.7+0.x64.w64.mingw32\bin\julia.exe",
        "--project=scripts",
        "scripts/solve_qp.jl",
        "--instance_path", str(instance),
        "--time_sec_limit", "3600",
        "--iteration_limit", "1000000",
        "--method", "pdhg",
        "--output_dir", str(out_dir),
        "--restart_scheme", "stochastic_restart",
        "--stochastic_restart_threshold", "0.003",
        "--stochastic_restart_probability_high", "0.7",
        "--stochastic_restart_probability_low", "0.0003",
        "--stochastic_restart_action", "reset_momentum",
        "--verbosity", "3",
        "--stochastic_restart_use_best_point_gate", "false",
    ]

    print(f"Running {name}...")
    log_file = out_dir / "log.txt"

    with open(log_file, "w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)

    if result.returncode != 0:
        row = {
            "instance": name,
            "target": "",
            "first_iteration_to_target": "",
            "first_time_to_target": "",
            "status": f"solver_failed_returncode_{result.returncode}",
        }
        row.update({field: "" for field in feature_fields})
        rows.append(row)
        continue

    root_json = Path("performance_profile.json")
    json_path = out_dir / "performance_profile.json"

    if root_json.exists():
        move(str(root_json), str(json_path))

    root_score_log = Path("convergence_score_log.txt")
    if root_score_log.exists():
        move(str(root_score_log), str(out_dir / f"{name}_stochastic_scores.txt"))

    if not json_path.exists():
        row = {
            "instance": name,
            "target": "",
            "first_iteration_to_target": "",
            "first_time_to_target": "",
            "status": "no_json_found",
        }
        row.update({field: "" for field in feature_fields})
        rows.append(row)
        continue

    with open(json_path, "r") as f:
        data = json.load(f)

    profile = data.get("performance_profile_stats", {})
    features = data.get("problem_features", {})

    targets = profile.get("gap_targets", [])
    iterations = profile.get("first_iteration_to_target", [])
    times = profile.get("first_time_to_target", [])

    if targets and iterations and times:
        for target, iteration, time_value in zip(targets, iterations, times):
            row = {
                "instance": name,
                "target": target,
                "first_iteration_to_target": iteration,
                "first_time_to_target": time_value,
                "status": "ok",
            }

            for field in feature_fields:
                row[field] = features.get(field, "")

            rows.append(row)
    else:
        row = {
            "instance": name,
            "target": "",
            "first_iteration_to_target": "",
            "first_time_to_target": "",
            "status": "no_profile_found_in_json",
        }
        row.update({field: features.get(field, "") for field in feature_fields})
        rows.append(row)

fieldnames = [
    "instance",
    "target",
    "first_iteration_to_target",
    "first_time_to_target",
    "status",
] + feature_fields

with open(csv_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved CSV to {csv_file}")