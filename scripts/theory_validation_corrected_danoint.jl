using FirstOrderLp
import GZip
import Statistics
import Printf
import Random

# ============================================================================
# CORRECTED theory validation on danoint: N is measured as the first CHECK
# where s_k <= eps_optimal_absolute (the paper's own target set T={s^k<=eps},
# Eq. 3 -- s^k = r_p^k + r_d^k + g^k, EXACTLY restart_score in this codebase),
# NOT via the solver's stricter internal OPTIMAL flag (which ANDs three
# separately max/abs+rel-scaled conditions). This is what the
# fixed_law_validation branch's own "already converged -> NO_RESTART" check
# already uses internally -- so this should also be self-consistent with
# when restarts actually stop firing in a real deployment.
# ============================================================================

const CHECK_CAP = 15000
const BASELINE_DETERMINISTIC = 6840

function build_params(; seed, p, iteration_limit = 700_000)
  restart_params = FirstOrderLp.construct_restart_parameters(
    FirstOrderLp.PURE_STOCHASTIC_STATE, FirstOrderLp.GAP_OVER_DISTANCE_SQUARED,
    100, 0.5, 0.1, 0.9, 0.5, false,
    1.0, 0.7, 0.0, FirstOrderLp.STOCHASTIC_RESET_MOMENTUM,
    1.5, 1e-6, 0.7, 1e-6, 1e-2, false,
    FirstOrderLp.RENEWAL_THRESHOLD, 0.0, 0.85, 2.0, 12, 32, 5, 5, false,
    FirstOrderLp.RENEWAL_MERIT_STAGNATION_RATIO,
    1, false, 0.0, Inf, false,
    true, false, false, 0.5, 0.0, 0.0,
    true, true,
    typemax(Int64), 0.0, false, 0, false, 0.0, false, false,
    true, false, true,
    2, false, 0.5,
    false, 100.0, false, false, true,
    false, 1.0,
    Inf, 2.0,
    false, true,
    true, p,
  )
  step_size_params = FirstOrderLp.AdaptiveStepsizeParams(0.3, 0.6)
  return FirstOrderLp.PdhgParameters(
    10, false, 1.0, 1.0, true, 0, false, 40,
    FirstOrderLp.construct_termination_criteria(iteration_limit = iteration_limit),
    restart_params, step_size_params, seed,
  )
end

function random_primal_start(problem, rng)
  n = length(problem.variable_lower_bound)
  x = zeros(n)
  for i in 1:n
    lb, ub = problem.variable_lower_bound[i], problem.variable_upper_bound[i]
    x[i] = (isfinite(lb) && isfinite(ub) && lb <= ub) ? (lb + rand(rng) * (ub - lb)) : 0.0
  end
  return x
end

const EPS_TARGET = FirstOrderLp.construct_termination_criteria(iteration_limit = 1).eps_optimal_absolute

# Runs one trial, returns the CORRECTED hitting time: first check index where
# s_current <= EPS_TARGET (the paper's target set), or `nothing` if never
# reached within the cap (censored). Also returns the solver's own OPTIMAL-
# flag crossing point for direct side-by-side comparison.
function run_trial_corrected(problem, p, seed, x0, y0)
  events = []
  out = FirstOrderLp.optimize(build_params(seed = seed, p = p), problem;
    initial_primal_solution = x0, initial_dual_solution = y0,
    pure_stochastic_state_event_sink = events)
  solver_flag_n = out.termination_reason == FirstOrderLp.TERMINATION_REASON_OPTIMAL ? length(events) : nothing
  corrected_idx = findfirst(e -> e.s_current <= EPS_TARGET, events)
  return (corrected_n = corrected_idx, solver_flag_n = solver_flag_n, n_events = length(events))
end

problem = FirstOrderLp.qps_reader_to_standard_form("benchmarking/mittelmann/danoint.mps.gz")
zero_dual = zeros(size(problem.constraint_matrix, 1))

println("########## Step 1: N_1..N_15, CORRECTED (s_k<=eps crossing), restart-free (p=0) ##########")
rng = Random.Xoshiro(2024)
N_checks = Int[]
solver_flag_checks = Int[]
n_censored = 0
for i in 1:15
  x0 = random_primal_start(problem, rng)
  r = run_trial_corrected(problem, 0.0, i, x0, zero_dual)
  if r.corrected_n !== nothing
    push!(N_checks, r.corrected_n)
  else
    global n_censored += 1
  end
  if r.solver_flag_n !== nothing
    push!(solver_flag_checks, r.solver_flag_n)
  end
  Printf.@printf("  draw=%d: corrected_N=%s  solver_flag_N=%s\n", i,
    r.corrected_n === nothing ? "CENSORED" : string(r.corrected_n),
    r.solver_flag_n === nothing ? "N/A" : string(r.solver_flag_n))
  flush(stdout)
end
println("Censored (corrected): $n_censored / 15")
println("corrected N: mean=$(round(Statistics.mean(N_checks),digits=1))  (vs solver-flag N: mean=$(round(Statistics.mean(solver_flag_checks),digits=1)))")
println()

if n_censored > 0
  println("INCOMPLETE ESTIMATE. Stopping.")
else
  m = Statistics.mean(N_checks)
  v = Statistics.var(N_checks; corrected = false)
  D = v - m^2 + m
  println("N (checks, corrected): $N_checks")
  println("mean=$(round(m,digits=2))  var=$(round(v,digits=2))  D=Var-E^2+E=$(round(D,sigdigits=6))  sign=$(D>0 ? "POSITIVE" : "NEGATIVE")")
  println()

  println("########## Step 2: predicted phi(p) and T_p(p), corrected N ##########")
  P_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1]
  Tp_vals = Float64[]
  for p in P_GRID
    phi = Statistics.mean((1 .- p).^N_checks)
    Tp = phi <= 0 ? Inf : (1-p)*(1-phi)/(p*phi)
    push!(Tp_vals, Tp)
    Printf.@printf("  p=%.4f: phi=%.6f  T_p=%.1f checks\n", p, phi, Tp)
  end
  p_star = P_GRID[argmin(Tp_vals)]
  println("p* = argmin T_p(p) = $p_star (T_p*=$(round(minimum(Tp_vals),digits=1)), T_0=m=$(round(m,digits=1)))")
  println()

  println("########## Step 3: independent validation, CORRECTED measurement ##########")
  for p in unique([0.001, 0.01, p_star])
    rng2 = Random.Xoshiro(5000 + Int(round(p*100000)))
    totals = Int[]
    n_cens = 0
    for i in 1:10
      x0 = random_primal_start(problem, rng2)
      r = run_trial_corrected(problem, p, i, x0, zero_dual)
      if r.corrected_n !== nothing
        push!(totals, r.corrected_n)
      else
        n_cens += 1
      end
    end
    predicted = p == 0.0 ? m : ((1-p)*(1-Statistics.mean((1 .- p).^N_checks)))/(p*Statistics.mean((1 .- p).^N_checks))
    if !isempty(totals)
      Printf.@printf("  p=%.4f: n_converged=%d/10 (censored=%d) observed_mean=%.1f  predicted=%.1f\n",
        p, length(totals), n_cens, Statistics.mean(totals), predicted)
    else
      Printf.@printf("  p=%.4f: 0/10 converged  predicted=%.1f\n", p, predicted)
    end
    flush(stdout)
  end
end
println()
println("===== DONE =====")
