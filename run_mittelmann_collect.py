import csv
import subprocess
from pathlib import Path
import re
from shutil import move

instances_dir = Path("./benchmarking/mittelmann")
output_root = Path("./mitt_stoch_rate_output")
csv_file = output_root / "performance_profiles.csv"

output_root.mkdir(exist_ok=True)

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
        "--stochastic_restart_threshold", "0.1",
        "--stochastic_restart_probability_high", "0.03",
        "--stochastic_restart_probability_low", "0.0003", 
        "--stochastic_restart_action", "damped_uniform_primal_bounds",
        "--verbosity", "3",
        "--stochastic_restart_use_best_point_gate", "true",
    ]

    print(f"Running {name}...")
    log_file = out_dir / "log.txt"

    # Run solver
    with open(log_file, "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)

    # Move JSON if it exists in root (optional safety)
    root_json = Path("performance_profile.json")
    if root_json.exists():
        move(str(root_json), str(out_dir / "performance_profile.json"))

    # ----  PARSE LOG (MAIN FIX) ----
    log_text = log_file.read_text(errors="ignore")

    targets_match = re.search(r"gap targets = \[(.*?)\]", log_text)
    iters_match = re.search(r"first iteration to target = \[(.*?)\]", log_text)
    times_match = re.search(r"first time to target = \[(.*?)\]", log_text)

    if targets_match and iters_match and times_match:
        targets = [float(x.strip()) for x in targets_match.group(1).split(",")]
        iterations = [int(x.strip()) for x in iters_match.group(1).split(",")]
        times = [float(x.strip()) for x in times_match.group(1).split(",")]

        for target, iteration, time in zip(targets, iterations, times):
            rows.append({
                "instance": name,
                "target": target,
                "first_iteration_to_target": iteration,
                "first_time_to_target": time,
                "status": "ok",
            })
    else:
        rows.append({
            "instance": name,
            "target": "",
            "first_iteration_to_target": "",
            "first_time_to_target": "",
            "status": "no_profile_found",
        })

# Save CSV
with open(csv_file, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "instance",
            "target",
            "first_iteration_to_target",
            "first_time_to_target",
            "status",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved CSV to {csv_file}")