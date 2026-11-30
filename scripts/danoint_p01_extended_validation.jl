using FirstOrderLp
import GZip
import Statistics
import Printf
import Random

# ============================================================================
# Extended validation at p=0.01 on danoint (n=50, up from 15), to check
# whether the mean/std converge toward the analytical/simulated prediction
# (456.3 / 456.7) as sample size grows -- testing whether the earlier n=15
# gap (observed 362.13) was sampling noise from a heavy-tailed distribution,
# per the priority-2 request.
# ============================================================================

const EPS_TARGET = FirstOrderLp.construct_termination_criteria(iteration_limit = 1).eps_optimal_absolute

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

function corrected_N(problem, p, seed, x0, y0)
  events = []
  FirstOrderLp.optimize(build_params(seed = seed, p = p), problem;
    initial_primal_solution = x0, initial_dual_solution = y0,
    pure_stochastic_state_event_sink = events)
  return findfirst(e -> e.s_current <= EPS_TARGET, events)
end

problem = FirstOrderLp.qps_reader_to_standard_form("benchmarking/mittelmann/danoint.mps.gz")
zero_dual = zeros(size(problem.constraint_matrix, 1))

rng = Random.Xoshiro(77001)
Ns = Int[]
n_cens = 0
for i in 1:50
  x0 = random_primal_start(problem, rng)
  n = corrected_N(problem, 0.01, i, x0, zero_dual)
  if n === nothing
    global n_cens += 1
  else
    push!(Ns, n)
  end
  if i % 10 == 0
    Printf.@printf("  ...%d/50 done (running mean so far: %.1f)\n", i, isempty(Ns) ? NaN : Statistics.mean(Ns))
    flush(stdout)
  end
end

m = Statistics.mean(Ns)
s = Statistics.std(Ns)
se = s / sqrt(length(Ns))
Printf.@printf("FINAL n=%d (censored=%d): mean=%.2f  std=%.2f  SE=%.2f  95%%CI=[%.2f, %.2f]\n",
  length(Ns), n_cens, m, s, se, m - 1.96*se, m + 1.96*se)
println("For comparison: analytical/simulated T_p(0.01) = 456.3-456.7")
println("===== DONE =====")
