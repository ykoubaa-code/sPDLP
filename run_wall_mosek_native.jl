# Solve large instances (wall family, PageRank with walls) with MOSEK and HiGHS
# through their native MPS readers.  For large n, building a JuMP model takes
# far more memory than the solvers themselves; run_wall_mosek.jl is the JuMP
# version used for the smaller wall instances.
#
# Needs a Julia environment with Mosek.jl (and a MOSEK license) and HiGHS.jl.
#
# Usage (from the repository root):
#   julia run_wall_mosek_native.jl <instance.mps> [solver ...] [tol=<value>]
#
# solvers: mosek_presolve, mosek_nopresolve, highs (simplex), highs_ipm
#          (default: all four).
# tol=<value>: stop at the same accuracy as PDLP (e.g. tol=1e-4).  Sets the
#   relative gap, primal and dual feasibility tolerances of the interior-point
#   methods (and the feasibility tolerances of the simplex method) to <value>,
#   and turns off the final basis identification (MOSEK) and crossover (HiGHS
#   IPM), since PDLP returns an approximate solution without one.  Without
#   tol=, the solvers run with their default settings.
# relax: drop the integrality markers and solve the LP relaxation, as PDLP
#   does (for the MIPLIB instances of the Mittelmann benchmark).
# onethread: run on a single thread, as PDLP does.
#
# Appends one line per solver to wall_results_huge/wall_commercial.csv.

using Mosek
using HiGHS
using Printf

const OUTPUT_CSV = "./wall_results_huge/wall_commercial.csv"

# Time limit of every solve, as for PDLP.
const TIME_LIMIT_SEC = 3600.0

# Set by the command-line token "rc" (see write_wall_reduced_costs).
WRITE_WALL_RC = false

# Set by the command-line token "relax": solve the LP relaxation.
RELAX = false

# Set by the command-line token "onethread": a single thread.
ONE_THREAD = false

function solve_mosek(path, presolve::Bool, tol)
    maketask() do task
        putintparam(task, MSK_IPAR_PRESOLVE_USE,
                    presolve ? MSK_PRESOLVE_MODE_ON : MSK_PRESOLVE_MODE_OFF)
        putintparam(task, MSK_IPAR_LOG, 0)
        if ONE_THREAD
            putintparam(task, MSK_IPAR_NUM_THREADS, 1)
        end
        putdouparam(task, MSK_DPAR_OPTIMIZER_MAX_TIME, TIME_LIMIT_SEC)
        if tol !== nothing
            putdouparam(task, MSK_DPAR_INTPNT_TOL_REL_GAP, tol)
            putdouparam(task, MSK_DPAR_INTPNT_TOL_PFEAS, tol)
            putdouparam(task, MSK_DPAR_INTPNT_TOL_DFEAS, tol)
            putintparam(task, MSK_IPAR_INTPNT_BASIS, MSK_BI_NEVER)
        end
        readdata(task, path)
        if RELAX
            numvar = getnumvar(task)
            putvartypelist(task, collect(Int32, 1:numvar),
                           fill(MSK_VAR_TYPE_CONT, numvar))
        end
        optimize(task)
        status = getsolsta(task, MSK_SOL_ITR) == MSK_SOL_STA_OPTIMAL ?
                 "OPTIMAL" : "NOT_OPTIMAL"
        objective = getprimalobj(task, MSK_SOL_ITR)
        time = getdouinf(task, MSK_DINF_OPTIMIZER_TIME)
        iterations = getintinf(task, MSK_IINF_INTPNT_ITER)
        if WRITE_WALL_RC
            write_wall_reduced_costs(task, path)
        end
        return status, objective, time, iterations
    end
end

# With the option "rc": write the value and reduced cost (s_l - s_u) of every
# variable whose name starts with "w" among the last columns, to
# wall_results_huge/wall_reduced_costs.csv.  The generators write the wall
# variables after all other columns.
function write_wall_reduced_costs(task, path)
    numvar = getnumvar(task)
    xx = getxx(task, MSK_SOL_ITR)
    slx = getslx(task, MSK_SOL_ITR)
    sux = getsux(task, MSK_SOL_ITR)
    rc_csv = joinpath(dirname(OUTPUT_CSV), "wall_reduced_costs.csv")
    new_file = !isfile(rc_csv)
    open(rc_csv, "a") do io
        new_file && println(io, "instance,wall,value,reduced_cost")
        j = numvar
        while j >= 1
            vname = getvarname(task, j)
            startswith(vname, "w") || break
            println(io, join([replace(basename(path), r"\.mps(\.gz)?$" => ""),
                              vname, xx[j], slx[j] - sux[j]], ","))
            j -= 1
        end
    end
end

function solve_highs(path, ipm::Bool, tol)
    h = HiGHS.Highs_create()
    try
        HiGHS.Highs_setBoolOptionValue(h, "output_flag", false)
        HiGHS.Highs_setDoubleOptionValue(h, "time_limit", TIME_LIMIT_SEC)
        HiGHS.Highs_setStringOptionValue(h, "solver", ipm ? "ipm" : "simplex")
        if ONE_THREAD
            HiGHS.Highs_setIntOptionValue(h, "threads", 1)
            HiGHS.Highs_setStringOptionValue(h, "parallel", "off")
        end
        if tol !== nothing
            HiGHS.Highs_setDoubleOptionValue(h, "primal_feasibility_tolerance", tol)
            HiGHS.Highs_setDoubleOptionValue(h, "dual_feasibility_tolerance", tol)
            if ipm
                HiGHS.Highs_setDoubleOptionValue(h, "ipm_optimality_tolerance", tol)
                HiGHS.Highs_setStringOptionValue(h, "run_crossover", "off")
            end
        end
        HiGHS.Highs_readModel(h, path)
        if RELAX
            HiGHS.Highs_clearIntegrality(h)
        end
        HiGHS.Highs_run(h)
        status = HiGHS.Highs_getModelStatus(h) == HiGHS.kHighsModelStatusOptimal ?
                 "OPTIMAL" : "NOT_OPTIMAL"
        objective = HiGHS.Highs_getObjectiveValue(h)
        time = HiGHS.Highs_getRunTime(h)
        iterations = Ref{Cint}(0)
        HiGHS.Highs_getIntInfoValue(
            h, ipm ? "ipm_iteration_count" : "simplex_iteration_count", iterations)
        return status, objective, time, Int(iterations[])
    finally
        HiGHS.Highs_destroy(h)
    end
end

path = ARGS[1]
tol = nothing
solvers = String[]
for a in ARGS[2:end]
    if startswith(a, "tol=")
        global tol = parse(Float64, a[5:end])
    elseif a == "rc"
        global WRITE_WALL_RC = true
    elseif a == "relax"
        global RELAX = true
    elseif a == "onethread"
        global ONE_THREAD = true
    else
        push!(solvers, a)
    end
end
isempty(solvers) &&
    append!(solvers, ["mosek_presolve", "mosek_nopresolve", "highs", "highs_ipm"])

name = replace(basename(path), r"\.mps(\.gz)?$" => "")
# wallA_n1000 -> ("A", "1000"); other names such as pagerank_n10000 or
# pagerank_n10000_w1 -> ("pagerank", "10000").
m = match(r"^wall([AB])_n(\d+)", name)
if m === nothing
    m = match(r"^(.+?)_n(\d+)", name)
end
# Any other name (e.g. the MIPLIB instance 30n20b8): whole name, n = 0.
if m === nothing
    m = (name, "0")
end

mkpath(dirname(OUTPUT_CSV))
if !isfile(OUTPUT_CSV)
    open(OUTPUT_CSV, "w") do io
        println(io, "instance,family,n,solver,tol,status,objective," *
                    "solve_time_sec,iterations")
    end
end

for solver in solvers
    status, objective, time, iterations =
        solver == "highs" ? solve_highs(path, false, tol) :
        solver == "highs_ipm" ? solve_highs(path, true, tol) :
        solve_mosek(path, solver == "mosek_presolve", tol)
    tol_label = tol === nothing ? "default" : string(tol)
    open(OUTPUT_CSV, "a") do io
        println(io, join([name, m[1], m[2], solver, tol_label, status, objective,
                          time, iterations], ","))
    end
    @printf("%-30s %-17s tol=%-8s %-12s obj=%-14.8g time=%.3fs iters=%d\n",
            name, solver, tol_label, status, objective, time, iterations)
end
