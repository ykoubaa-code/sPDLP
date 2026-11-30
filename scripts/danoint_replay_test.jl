using FirstOrderLp
import GZip
import Statistics
import Printf
import Random

# ============================================================================
# THE DECISIVE TEST (per user's detailed specification): save actual
# post-restart solver states from a real p=0.01 danoint run and replay them
# restart-free (p=0), measuring their hitting times. If the restart
# destination law were truly the fixed mu Theorem 1 assumes, replayed N
# should be statistically indistinguishable from the ORIGINAL calibration N
# distribution (mean=171.6, std=2.13, n=15, from theory_validation_corrected_
# danoint.jl). The epoch audit already showed successful epochs run ~15%
# faster than calibration in aggregate; this test checks the SAME thing
# directly at the state level, not inferred from epoch-length statistics.
# ============================================================================

const P = 0.01
const CALIB_MEAN = 171.60
const CALIB_STD = 2.13
const CALIB_N = 15
const EPS_TARGET = FirstOrderLp.construct_termination_criteria(iteration_limit = 1).eps_optimal_absolute

function build_params_capture(; seed, p, iteration_limit = 700_000)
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

problem = FirstOrderLp.qps_reader_to_standard_form("benchmarking/mittelmann/danoint.mps.gz")
zero_dual = zeros(size(problem.constraint_matrix, 1))

# Need scaled_problem's rescaling factors to un-scale captured states
# (captured inside run_restart_scheme, which operates in SCALED space) back
# to the UNSCALED space optimize()'s initial_primal/dual_solution expects.
# MUST exactly match build_params_capture's PdhgParameters rescaling fields
# (l_inf_ruiz_iterations=10, l2_norm_rescaling=false, pock_chambolle_alpha=
# 1.0, verbosity=0) -- rescale_problem is deterministic given these, so
# calling it again here reproduces the identical scaling factors optimize()
# used internally when the states were captured.
scaled_problem = FirstOrderLp.rescale_problem(10, false, 1.0, 0, problem)

# ---- STEP 1: capture real post-restart states from p=0.01 trials ----
println("===== Step 1: capturing post-restart states (p=$P) =====")
captured = []
rng = Random.Xoshiro(77001)
trial = 0
while length(captured) < 15 && trial < 20
  global trial += 1
  x0 = random_primal_start(problem, rng)
  sink = []
  FirstOrderLp.optimize(build_params_capture(seed = trial, p = P), problem;
    initial_primal_solution = x0, initial_dual_solution = zero_dual,
    restart_state_sink = sink)
  Printf.@printf("  trial=%d: captured %d new states (running total will be %d)\n",
    trial, length(sink), length(captured) + length(sink))
  append!(captured, sink)
  flush(stdout)
end
captured = captured[1:min(15, length(captured))]
println("Total captured states: $(length(captured))")
println()

# ---- STEP 2: replay each captured state restart-free (p=0), measure N ----
println("===== Step 2: replaying captured states restart-free =====")
replay_Ns = Int[]
for (i, st) in enumerate(captured)
  unscaled_primal = st.primal ./ scaled_problem.variable_rescaling
  unscaled_dual = st.dual ./ scaled_problem.constraint_rescaling
  events = []
  FirstOrderLp.optimize(build_params_capture(seed = 90_000 + i, p = 0.0), problem;
    initial_primal_solution = unscaled_primal, initial_dual_solution = unscaled_dual,
    pure_stochastic_state_event_sink = events)
  n = findfirst(e -> e.s_current <= EPS_TARGET, events)
  if n === nothing
    println("  replay $i: CENSORED (captured at original iteration $(st.iteration))")
  else
    push!(replay_Ns, n)
    println("  replay $i: N=$n (captured at original iteration $(st.iteration))")
  end
  flush(stdout)
end
println()

# ---- STEP 3: compare replay-N against calibration-N ----
println("===== Step 3: comparison =====")
if length(replay_Ns) >= 2
  rm_mean = Statistics.mean(replay_Ns)
  rm_std = Statistics.std(replay_Ns)
  rm_se = rm_std / sqrt(length(replay_Ns))
  calib_se = CALIB_STD / sqrt(CALIB_N)
  se_diff = sqrt(rm_se^2 + calib_se^2)
  z = (rm_mean - CALIB_MEAN) / se_diff
  Printf.@printf("Replay N:      n=%d mean=%.2f std=%.2f SE=%.2f\n", length(replay_Ns), rm_mean, rm_std, rm_se)
  Printf.@printf("Calibration N: n=%d mean=%.2f std=%.2f SE=%.2f\n", CALIB_N, CALIB_MEAN, CALIB_STD, calib_se)
  Printf.@printf("Difference: %.2f checks, z=%.2f (|z|>1.96 => significant at 5%%)\n", rm_mean - CALIB_MEAN, z)
  if abs(z) > 1.96
    println("=> SIGNIFICANT DIFFERENCE: post-restart states do NOT behave like fresh mu draws.")
    println("   This is direct, state-level evidence of trajectory-dependence (Remark 2's caveat).")
  else
    println("=> NOT statistically significant at this sample size: cannot reject that post-restart")
    println("   states behave like fresh mu draws, based on this replay sample alone.")
  end
else
  println("Too few uncensored replays ($(length(replay_Ns))/$(length(captured))) for a comparison.")
end
println("===== DONE =====")
