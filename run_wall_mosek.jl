# Solve the plateau-and-wall instances with MOSEK and HiGHS for comparison
# with run_wall.py.
#
# Needs a Julia environment with JuMP, MosekTools and HiGHS (and a MOSEK
# license); it does not use the FirstOrderLp environment in scripts/.
#
# Usage (from the repository root, as run_wall.py):
#   julia run_wall_mosek.jl

using JuMP
using MosekTools
using HiGHS
using Printf

const MOI = JuMP.MOI

# Wall instances produced by gen_wall_instances.py.
instances_dir = "./gen_wall_instances/scale"


# All experiment results go here.
output_root = "./wall_results"
mkpath(output_root)
output_csv = joinpath(output_root, "wall_commercial.csv")

# Solvers to run: name => (optimizer, attributes).
# Comment out a line to skip that solver.
# MSK_IPAR_PRESOLVE_USE: 0 = presolve off, 1 = presolve on.
const SOLVERS = [
    "mosek_presolve" =>
        (Mosek.Optimizer, Dict{String,Any}("MSK_IPAR_PRESOLVE_USE" => 1)),
    "mosek_nopresolve" =>
        (Mosek.Optimizer, Dict{String,Any}("MSK_IPAR_PRESOLVE_USE" => 0)),
    "highs" => (HiGHS.Optimizer, Dict{String,Any}()),
]

function try_get(model, attr)
    try
        return MOI.get(model, attr)
    catch
        return missing
    end
end

function solve_one(path, optimizer, attributes)
    model = read_from_file(path)
    set_optimizer(model, optimizer)
    set_silent(model)
    for (key, value) in attributes
        set_attribute(model, key, value)
    end
    optimize!(model)
    status = termination_status(model)
    return (
        status = string(status),
        objective = has_values(model) ? objective_value(model) : missing,
        solve_time_sec = solve_time(model),
        barrier_iterations = try_get(model, MOI.BarrierIterations()),
        simplex_iterations = try_get(model, MOI.SimplexIterations()),
    )
end

function parse_name(file)
    name = replace(file, r"\.mps(\.gz)?$" => "")
    m = match(r"^wall([AB])_n(\d+)", name)
    return name, m[1], parse(Int, m[2])
end

files = sort(filter(f -> occursin(r"^wall.*\.mps(\.gz)?$", f),
                    readdir(instances_dir)))
isempty(files) && error("No wall instances in $instances_dir")
# Smallest instances first.
sort!(files, by = f -> (parse_name(f)[3], f))

# Warm-up solve so that compilation time is not charged to the first row.
for (_, (optimizer, attributes)) in SOLVERS
    solve_one(joinpath(instances_dir, files[1]), optimizer, attributes)
end

open(output_csv, "w") do io
    println(io, "instance,family,n,solver,status,objective,solve_time_sec," *
                "barrier_iterations,simplex_iterations")
    for file in files
        name, family, n = parse_name(file)
        for (solver, (optimizer, attributes)) in SOLVERS
            r = solve_one(joinpath(instances_dir, file), optimizer, attributes)
            println(io, join([name, family, n, solver, r.status, r.objective,
                              r.solve_time_sec, r.barrier_iterations,
                              r.simplex_iterations], ","))
            flush(io)
            @printf("%-18s %-17s %-10s obj=%-12s time=%.4fs\n", name, solver,
                    r.status, string(r.objective), r.solve_time_sec)
        end
    end
end
println("\nResults: $output_csv")
