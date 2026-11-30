# Copyright 2021 The FirstOrderLp Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This file is for utility code used by both mirror_prox.jl and
# primal_dual_hybrid_gradient.jl .

"""
A solution computed by saddle point mirror prox or primal-dual hybrid
gradient (PDHG).
"""
struct SaddlePointOutput
  """
  The output primal solution vector.
  """
  primal_solution::Vector{Float64}

  """
  The output dual solution vector.
  """
  dual_solution::Vector{Float64}

  """
  One of the possible values from the TerminationReason enum.
  """
  termination_reason::TerminationReason

  """
  Extra information about the termination reason (may be empty).
  """
  termination_string::String

  """
  The total number of algorithmic iterations for the solve.
  """
  iteration_count::Int32

  """
  Detailed statistics about a subset of the iterations. The collection frequency
  is defined by algorithm parameters.
  """
  iteration_stats::Vector{IterationStats}

  performance_profile_stats::PerformanceProfileStats
end

function unscaled_saddle_point_output(
  scaled_problem::ScaledQpProblem,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  termination_reason::TerminationReason,
  iterations_completed::Int64,
  iteration_stats::Vector{IterationStats},
  performance_profile_stats::PerformanceProfileStats,
)

  # Unscale iterates.
  original_primal_solution =
    primal_solution ./ scaled_problem.variable_rescaling
  original_dual_solution = dual_solution ./ scaled_problem.constraint_rescaling

  return SaddlePointOutput(
    original_primal_solution,
    original_dual_solution,
    termination_reason,
    termination_reason_to_string(termination_reason),
    Int32(iterations_completed),
    iteration_stats,
    performance_profile_stats,
  )
end

mutable struct ConvergenceScoreLog
  iterations::Vector{Int64}
  scores::Vector{Float64}
  restarted::Vector{Int64}
end

function initialize_convergence_score_log()
  return ConvergenceScoreLog(Int64[], Float64[], Int64[])
end

function add_convergence_score!(
  log::ConvergenceScoreLog,
  iteration::Int64,
  score::Float64,
)
  push!(log.iterations, iteration)
  push!(log.scores, score)
  push!(log.restarted, 0)
end

function mark_last_iteration_as_restart!(log::ConvergenceScoreLog)
  if !isempty(log.restarted)
    log.restarted[end] = 1
  end
end

function write_convergence_score_log(
  log::ConvergenceScoreLog,
  path::String,
)
  open(path, "w") do io
    println(io, "iteration score restarted")
    for i in eachindex(log.iterations)
      Printf.@printf(
        io,
        "%d %.16e %d\n",
        log.iterations[i],
        log.scores[i],
        log.restarted[i],
      )
    end
  end
end

"""
Projects the given point onto a set of bounds.
"""
function projection!(
  primal::AbstractVector{Float64},
  variable_lower_bound::AbstractVector{Float64},
  variable_upper_bound::AbstractVector{Float64},
)
  for idx in 1:length(primal)
    primal[idx] = min(
      variable_upper_bound[idx],
      max(variable_lower_bound[idx], primal[idx]),
    )
  end
end

"""Projects the given primal solution onto the feasible set. That is, all
negative duals for inequality constraints are set to zero."""
function project_primal!(
  primal::AbstractVector{Float64},
  problem::QuadraticProgrammingProblem,
)
  projection!(
    primal,
    problem.variable_lower_bound,
    problem.variable_upper_bound,
  )
end

""" Projects the given dual solution onto the feasible set. That is, all
negative duals for inequality constraints are set to zero."""
function project_dual!(
  dual::AbstractVector{Float64},
  problem::QuadraticProgrammingProblem,
)
  for idx in inequality_range(problem)
    dual[idx] = max(dual[idx], 0.0)
  end
end

"""The weighted l2 norm"""
function weighted_norm(
  vec::AbstractVector{Float64},
  weights::AbstractVector{Float64},
)
  sum = 0.0
  for i in eachindex(vec)
    sum += weights[i] * vec[i] * vec[i]
  end
  return sqrt(sum)
end

"""
Computes the local duality gap.
"""
function compute_localized_duality_gap(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  distance_to_optimality::Float64,
  norm::LocalizedDualityGapNorm,
  use_approximate_localized_duality_gap::Bool,
)
  local_duality_gap = bound_optimal_objective(
    problem,
    primal_solution,
    dual_solution,
    primal_norm_params,
    dual_norm_params,
    distance_to_optimality,
    norm,
    solve_approximately = use_approximate_localized_duality_gap,
  )

  return local_duality_gap
end

"""
Online, zero-extra-solve calibration state for RENEWAL_STOCHASTIC_THRESHOLD.
Persists across the whole solve (stored on RestartInfo, which is already
threaded through run_restart_scheme). Holds only what the controller needs;
see the RestartScheme docstring for the method this implements.

- `s_at_last_restart`, `iteration_at_last_restart`: the current-iterate KKT
  score and iteration recorded at the most recent restart event (any
  trigger: stochastic, deterministic, or artificial), i.e. the start of the
  epoch currently in progress.
- `N_window`: recent online projected hitting-time samples N_hat (see
  renewal_projected_hitting_time), capped at M = `renewal_N_window_size` --
  the online surrogate for the renewal theorem's restart-free hitting time.
  Explicitly NOT a claim of literal i.i.d. draws from Assumption 1: each
  N_hat is a geometric-rate extrapolation from one epoch's (L, s_start,
  s_cur), not an exact restart-free solve. See the RestartScheme docstring
  and renewal_projected_hitting_time's docstring.
- `R_window`: recent samples of the reduced state R_k, capped at
  H = `renewal_R_window_size`, used only for the online empirical quantile
  that defines tau_k. Deliberately a separate window from `N_window`: p and
  tau are calibrated from different data at different cadences.
- `s_lag_history`: the last `renewal_stagnation_lag_checks` KKT scores
  s_k, used only to compute the lagged stagnation ratio
  R_k = s_k / s_{k-w_c} (see renewal_stagnation_ratio!). Yet another
  separate window from N_window/R_window -- this one just holds raw scores
  long enough to look back w_c checks, capped at w_c.
- `p_renew`: the current renewal-theorem restart-rate estimate, recomputed
  only when a new N_i milestone sample is added (never every iteration).
  Candidate p=0 is included in the grid search, so p_renew=0 can be the
  genuine argmin when the data does not favor restarting -- this replaces
  a separate dispersion-criterion branch.
- `n_checks_total`, `n_checks_above_threshold`: restart-check counts, for
  the "fraction of checks with R_k > tau_k" diagnostic.
- `p_k_min/max/sum/count`, `tau_k_min/max/sum/count`: cheap running
  statistics of the realized p_k, tau_k values, for logging only.
"""
mutable struct RenewalCalibrationState
  s_at_last_restart::Float64
  iteration_at_last_restart::Int64
  N_window::Vector{Float64}
  R_window::Vector{Float64}
  s_lag_history::Vector{Float64}

  """
  The last `renewal_stagnation_lag_checks` raw displacement-merit values
  M_k, mirroring `s_lag_history` but for the Bellman-predictor's
  movement_ratio = M_k / M_{k-w_c} feature (see renewal_movement_ratio!).
  Only populated/consumed when bellman_predictor_restart_enabled is true;
  otherwise stays empty at zero extra cost.
  """
  m_lag_history::Vector{Float64}
  p_renew::Float64
  n_restart_events::Int64
  n_censored_events::Int64
  n_checks_total::Int64
  n_checks_above_threshold::Int64
  p_k_min::Float64
  p_k_max::Float64
  p_k_sum::Float64
  p_k_count::Int64
  tau_k_min::Float64
  tau_k_max::Float64
  tau_k_sum::Float64
  tau_k_count::Int64

  """
  Which p_k branch (see renewal_restart_decision's docstring) produced the
  most recent restart-check decision: :renewal_gate, :near_convergence, or
  :floor. Diagnostic-only (for counting floor-only restarts); not read by
  any decision logic.
  """
  last_decision_branch::Symbol

  """
  Number of restarts triggered by renewal_bootstrap_via_movement_heuristic
  so far this solve. Capped at renewal_bootstrap_max_restarts: once reached,
  the bootstrap branch stops applying even if length(N_window) is still
  below renewal_min_samples, and behavior falls back to the normal
  artificial-safety-net schedule for the remainder of bootstrap. Bounds the
  worst case where the (still imperfectly scale-free, even after
  normalization) movement-heuristic probability keeps re-triggering on a
  small instance, verified to cause a residual ~1.26x regression on glass4
  with normalization alone.
  """
  n_bootstrap_restarts::Int64

  """
  True once Corollary 3's dispersion criterion has been checked against
  N_window (as soon as >=2 samples exist) and found to FAIL: Var(N) <=
  E[N]^2 - E[N]. Once set, permanently disables
  renewal_bootstrap_via_movement_heuristic for the rest of the solve (a
  hard circuit breaker, not a blending weight) -- per Remark 3, a failing
  dispersion criterion is a confident theoretical statement that
  restarting can only hurt from here, not weak evidence to be averaged
  against the movement heuristic's own (dispersion-blind) prior. Motivated
  directly by glass4: a small, fast, low-dispersion instance where the
  raw-merit heuristic saturates and over-restarts regardless of evidence,
  and where the soft alpha-blend alone was not strong enough to fully
  counteract an already-saturated wrong signal.
  """
  bootstrap_movement_disabled::Bool

  """
  Number of checks during bootstrap where the movement heuristic's own
  stochastic draw wanted to fire (rand() < p_k_bootstrap, before the
  s_cur < s_start progress veto is applied). See
  renewal_bootstrap_require_progress_gate's docstring.
  """
  n_movement_proposals::Int64

  """
  Of n_movement_proposals, the number blocked by the s_cur < s_start
  progress veto (renewal_bootstrap_require_progress_gate). The accepted
  count is n_bootstrap_restarts.
  """
  n_movement_vetoes::Int64

  """
  One-time-use flag for renewal_bootstrap_veto_first_restart (ablation): set to
  true the first (and only the first) time that veto actually suppresses a
  would-have-fired bootstrap draw, so later successful draws are not vetoed
  too. Distinct from n_bootstrap_restarts, which does NOT advance on a vetoed
  draw and so cannot be used to detect "already vetoed once" on its own.
  """
  first_movement_restart_vetoed::Bool

  """
  Feedback-guided predictor-only restart tracking (only used when
  bellman_predictor_feedback_controlled is true). s_k recorded at the
  moment a PREDICTOR-ONLY restart fires (i.e. C1's own tau_k gate was NOT
  independently eligible) -- Inf means "no predictor-only restart is
  currently pending feedback". Distinct from RestartInfo's own best_score
  (a whole-solve running best, only active under the unrelated emergency-
  fallback feature) -- this one resets at each predictor-only restart to
  measure progress SINCE that specific intervention.
  """
  predictor_feedback_s_before::Float64

  """
  Best (minimum) s_k observed since predictor_feedback_s_before was set --
  updated every check while feedback is pending, regardless of whether the
  predictor-only path is currently suppressed, so recovery is detected as
  soon as real progress occurs.
  """
  predictor_feedback_best_s_since::Float64

  """
  True once a predictor-only restart has fired without yet showing
  appreciable improvement (see renewal_stagnation_lag_checks and the
  bellman_predictor_feedback_improvement_threshold docstring) -- while
  true, the PREDICTOR-ONLY eligibility path is disabled (C1's own tau_k
  gate remains independently available throughout). Implements "one
  predictor-only restart per stagnation episode, released by measured
  progress rather than elapsed time" per explicit design request.
  """
  predictor_feedback_suppressed::Bool

  """
  Finite-horizon trust pilot (per explicit request): EWMA of predictor-only
  restart outcomes (1.0 = success, 0.0 = deadline failure), resolved at the
  first of (5% improvement) or (H checks elapsed). Starts at 1.0 (predictor
  innocent until proven otherwise). Only read/written when
  bellman_predictor_trust_controller is set; inert otherwise.
  """
  predictor_trust::Float64

  """
  Checks elapsed since the currently-pending predictor-only restart's
  feedback became pending (0 = none pending or just started). Used solely to
  detect the H-check deadline for the trust pilot.
  """
  predictor_feedback_pending_age::Int64

  """
  Trust v2 (per explicit request, decoupling the feedback-evaluation
  deadline from the suppression-release condition): true once this
  episode's trust outcome (success or deadline-failure) has been recorded,
  so it is recorded exactly once per episode. Reset to false only when
  suppression is actually released (by the ORIGINAL 5% improvement
  condition -- a deadline failure alone never releases suppression, only
  records the trust outcome and lets the episode keep waiting).
  """
  predictor_trust_outcome_recorded::Bool

  """
  Adaptive-horizon trust v2 (per explicit request): checks-to-resolution for
  each episode that has ACTUALLY been released by the original 5%
  improvement condition (never by a deadline failure -- those never
  release). Used to set each new episode's feedback-evaluation deadline to
  the median of this instance's OWN observed resolution times so far,
  instead of a fixed global H. Empty at solve start; the very first episode
  (or any episode observed before this history is non-empty) falls back to
  bellman_predictor_trust_horizon.
  """
  predictor_resolution_history::Vector{Int64}

  """
  Trust v3 (per explicit request): true for the whole lifetime of an
  episode that started while fewer than
  bellman_predictor_trust_v3_warmup_episodes episodes had yet completed --
  frozen at episode start, exactly like predictor_trust_current_horizon
  below. Warm-up episodes still record their resolution delay into
  predictor_resolution_history and still log an outcome, but never apply
  that outcome to the trust EWMA (trust stays at 1.0 throughout warm-up).
  """
  predictor_trust_warmup_episode::Bool

  """
  Trust v3 (per explicit request): this episode's feedback-evaluation
  deadline, FROZEN at episode start as max(bellman_predictor_trust_horizon,
  ceil(Q_quantile(last bellman_predictor_trust_v3_window completed
  resolution delays))). Only read/written when bellman_predictor_trust_v3
  is true; the plain v2 fixed/adaptive-horizon paths are untouched by this
  field.
  """
  predictor_trust_current_horizon::Int64

  """
  Restart urgency u_k (per explicit, precise request -- named "urgency" not
  "trust": measures how urgently the CURRENT trajectory needs restarting,
  not whether past restarts worked, so no post-restart feedback/labeling is
  needed). EWMA of q_k=(I_k+J_k)/2 where I_k=1{R_k>=tau_fixed} (progress
  inadequate) and J_k=1{a_k<=0} (not accelerating), updated every check
  regardless of eligibility phase. Drives p_k = p_high*u_k*I_k as a
  standalone override (no predictor, no feedback, no suppression, no
  bootstrap). Starts at 0.5 (neutral prior).
  """
  ambient_trust::Float64

  """
  Lag buffer of v_k = -log(R_k)/5 values (per explicit request), used to
  compute a_k = v_k - v_{k-5} for the ambient-trust mechanism. Same
  fixed-lag push/pop pattern as R_k's own s_lag_history.
  """
  ambient_v_lag_history::Vector{Float64}

  """
  Per explicit request (R_k = s_avg, not a ratio): lag-5 buffer of raw
  s_avg_k values (score at the running average iterate), used to compute
  v_k = log(s_avg_{k-5}/s_avg_k)/5 when
  pure_stochastic_state_ambient_trust_use_avg_score is true. Separate from
  ambient_v_lag_history (which holds v_k itself, for acceleration) and from
  the ratio-based s_lag_history (wrong quantity/scale for this mode).
  """
  ambient_s_avg_lag_history::Vector{Float64}

  """
  Per explicit request: bounded window of raw s_avg_k values, used to
  compute an empirical-quantile tau for the avg-score urgency gate (mirrors
  R_window's role for the ratio-based gate, kept separate since s_avg is a
  different scale/quantity than R_k).
  """
  ambient_s_avg_window::Vector{Float64}

  """
  Per explicit request (adaptive branch-B movement threshold): bounded
  rolling history of movement_ratio values, used to replace branch B's
  fixed movement_ratio <= 1.34338 condition with movement_ratio <=
  median(history). Updated on EVERY valid checkpoint (including while
  predictor suppression is active -- suppression starves this of data on
  instances like 30n20b8 otherwise), trimmed to
  bellman_predictor_adaptive_movement_window entries. The current
  checkpoint's own movement_ratio is never included when computing that
  same checkpoint's threshold (pushed only after the decision is made).
  """
  predictor_movement_ratio_history::Vector{Float64}
end

function create_renewal_calibration_state()
  return RenewalCalibrationState(
    Inf, 0, Float64[], Float64[], Float64[], Float64[], 0.0, 0,
    0, 0, 0,
    Inf, -Inf, 0.0, 0,
    Inf, -Inf, 0.0, 0,
    :renewal_gate,
    0,
    false,
    0,
    0,
    false,
    Inf, Inf, false,
    1.0, 0,
    false,
    Int64[],
    false, 5,
    0.5, Float64[],
    Float64[], Float64[],
    Float64[],
  )
end

mutable struct RestartInfo
  """
  The primal_solution recorded at the last restart point.
  """
  primal_solution::Vector{Float64}

  """
  The dual_solution recorded at the last restart point.
  """
  dual_solution::Vector{Float64}

  """
  Localized duality gap at last restart. This has a value of nothing if no
  restart has occurred.
  """
  last_restart_localized_duality_gap::Union{Nothing,OptimalObjectiveBoundResult}

  """
  The length of the last restart interval.
  """
  last_restart_length::Int64

  """
  Online T_p estimator (per user request): running mean of completed
  restart-epoch lengths (last_restart_length values), updated incrementally
  (Welford's mean) every time update_last_restart_info is called, i.e. on
  every restart, for ANY restart scheme -- generic, not PURE_STOCHASTIC_STATE
  specific. This is the honest, single-solve analogue of T_p discussed
  earlier: within one solve every completed epoch except possibly the last
  is necessarily interrupted (S_i=0), so the ratio-of-sums estimator
  T_hat_p = sum(L_i)/sum(S_i) is degenerate online (denominator is 0 until
  the solve itself finishes) -- this is the practical substitute, "how long
  have restart epochs typically been lasting in this solve so far", using
  zero new PDHG computation.
  """
  mean_completed_epoch_length::Float64
  n_completed_epochs::Int64

  """
  The primal distance moved from the restart point two restarts ago and the
  average of the iterates across the last restart.
  """
  primal_distance_moved_last_restart_period::Float64

  """
  The dual distance moved from the restart point two restarts ago and the
  average of the iterates across the last restart.
  """
  dual_distance_moved_last_restart_period::Float64

  """
  Reduction in the potential function that was achieved last time we tried to do
  a restart.
  """
  gap_reduction_ratio_last_trial::Float64

  """
  Best primal point seen so far.
  """
  best_primal_solution::Vector{Float64}
  
  """
  Best dual point seen so far.
  """
  best_dual_solution::Vector{Float64}

  """
  Best score seen so far. Smaller is better.
  """
  best_score::Float64

  """
  primal_weight and step_size in effect when best_score was recorded. Used
  only by PURE_STOCHASTIC_STATE's opt-in emergency fallback
  (RESTART_CHOICE_EMERGENCY_FALLBACK): restarting to the best point without
  also restoring the weight/step-size that produced it would land the
  solver back at a good (x,y) but under whatever (possibly already-runaway)
  weight caused the divergence in the first place.
  """
  best_primal_weight::Float64
  best_step_size::Float64

  """
  PURE_STOCHASTIC_STATE emergency fallback only. Negative means "unset --
  use restart_params.stochastic_restart_probability_high". Each time the
  emergency fallback fires, this is set to half of whatever the effective
  p_high was at that moment (so repeated emergencies compound: p_high,
  p_high/2, p_high/4, ...), then used in place of the fixed constant for
  all subsequent ordinary eligible-phase restarts. Motivated by the
  confirmed primal_weight compounding mechanism: since the emergency
  destination (best point or random point) was shown NOT to rescue mcsched
  on its own, this tests whether reducing subsequent restart FREQUENCY --
  giving the compounding update fewer chances to run away -- does better.
  """
  emergency_reduced_p_high::Float64

  """
  PURE_STOCHASTIC_STATE ramping-p_high mode only. Negative means "unset --
  use restart_params.pure_stochastic_state_ramping_p_start". Starts at a
  deliberately SMALL value (swept from {0.03,0.05,0.1,0.5,0.7}) and grows
  multiplicatively by pure_stochastic_state_ramping_growth_factor after
  every ORDINARY (non-emergency) eligible-phase restart that actually
  fires, capped at stochastic_restart_probability_high (0.7). An emergency
  trigger (R_k > trigger_ratio) resets this straight back to the starting
  value -- a bounded reset, not the cumulative-division mechanism's
  compounding toward ~0 -- and the emergency destination still falls back
  to the best point as before. Mutually exclusive with
  pure_stochastic_state_emergency_halve_p_high's divisor logic.
  """
  ramping_p_high::Float64

  """
  PURE_STOCHASTIC_STATE cycling-p_high mode only. 0-based index into
  restart_params.pure_stochastic_state_cycle_p_values. Advances by 1 (mod
  length) after every ORDINARY fired restart -- wrapping back to the start
  of the cycle after the last value, forever, not just once -- and resets
  to 0 on an emergency trigger, same as ramping mode's reset.
  """
  cycle_p_index::Int64

  """
  PURE_STOCHASTIC_STATE weight-drift probability only. Negative means
  "unset". Captured as whatever primal_weight was at the FIRST check of the
  solve, and never changed after that -- a fixed reference point (not a
  running/previous value) so drift is measured cumulatively from a stable
  origin, the same design choice as primal_weight_bound_multiple.
  """
  reference_primal_weight::Float64

  """
  PURE_STOCHASTIC_STATE progress gate only. Negative means "unset". Captured
  as s_k at the FIRST check of the solve -- the fixed denominator for
  d_k = s_k / initial_score, a progress-fraction proxy (starts near 1,
  shrinks toward 0 approaching the target) used as a SECOND, independent
  eligibility gate alongside the existing ratio gate: eligible iff
  (R_k > tau_k) AND (d_k > pure_stochastic_state_progress_gate_delta).
  Unlike R_k (a ratio to the recent past with no absolute-convergence
  awareness), d_k directly answers "are we still far enough from done that
  restarting is worth considering" -- this only ever REMOVES eligibility,
  never adds it, so it cannot make C1 restart where it previously wouldn't.
  """
  initial_score::Float64

  """
  Initial stochastic merit value used to normalize M2.
  A value <= 0 means it has not been initialized yet.
  """
  stochastic_initial_merit::Float64
  "How many time a stochastic restart was performed"
  stochastic_restart_count::Int64

  "Online renewal calibration state for RENEWAL_STOCHASTIC_THRESHOLD; see RenewalCalibrationState."
  renewal_state::RenewalCalibrationState

  """
  Number of restarts triggered by the artificial/safety-net mechanism
  (restart_length >= artificial_restart_threshold * iterations_completed),
  as opposed to the active scheme's own decision. Tracked for every scheme,
  not just RENEWAL_STOCHASTIC_THRESHOLD, so that artificial restarts are
  never silently counted as theory-driven ones.
  """
  artificial_restart_count::Int64

  """
  Number of restarts triggered by the active scheme's own decision
  (ADAPTIVE_NORMALIZED's criterion, or the renewal-stochastic-threshold
  controller, etc.) -- i.e. every non-NO_RESTART, non-artificial restart.
  """
  controller_restart_count::Int64
end

function create_last_restart_info(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector,
  dual_solution::AbstractVector,
)
  return RestartInfo(
    copy(primal_solution),
    copy(dual_solution),
    nothing,
    1,
    0.0,
    0,
    0.0,
    0.0,
    1.0,
   copy(primal_solution),
   copy(dual_solution),
   Inf,
   1.0,
   1.0,
   -1.0,
   -1.0,          # ramping_p_high (unset)
   0,             # cycle_p_index
   -1.0,          # reference_primal_weight (unset)
   -1.0,          # initial_score (unset)
   0.0,
   0,
   create_renewal_calibration_state(),
   0,
   0,
  )
end

mutable struct SolutionWeightedAverage
  sum_primal_solutions::Vector{Float64}
  sum_dual_solutions::Vector{Float64}
  sum_primal_solutions_count::Int64
  sum_dual_solutions_count::Int64
  sum_primal_solution_weights::Float64
  sum_dual_solution_weights::Float64
end

function initialize_solution_weighted_average(
  primal_size::Int64,
  dual_size::Int64,
)
  return SolutionWeightedAverage(
    zeros(primal_size),
    zeros(dual_size),
    0,
    0,
    0.0,
    0.0,
  )
end

function reset_solution_weighted_average(
  solution_weighted_avg::SolutionWeightedAverage,
)
  solution_weighted_avg.sum_primal_solutions =
    zeros(length(solution_weighted_avg.sum_primal_solutions))
  solution_weighted_avg.sum_dual_solutions =
    zeros(length(solution_weighted_avg.sum_dual_solutions))
  solution_weighted_avg.sum_primal_solutions_count = 0
  solution_weighted_avg.sum_dual_solutions_count = 0
  solution_weighted_avg.sum_primal_solution_weights = 0.0
  solution_weighted_avg.sum_dual_solution_weights = 0.0
  return
end

function add_to_primal_solution_weighted_average(
  solution_weighted_avg::SolutionWeightedAverage,
  current_primal_solution::AbstractVector{Float64},
  weight::Float64,
)
  @assert solution_weighted_avg.sum_primal_solutions_count >= 0
  solution_weighted_avg.sum_primal_solutions .+=
    current_primal_solution * weight
  solution_weighted_avg.sum_primal_solutions_count += 1
  solution_weighted_avg.sum_primal_solution_weights += weight
  return
end

function add_to_dual_solution_weighted_average(
  solution_weighted_avg::SolutionWeightedAverage,
  current_dual_solution::AbstractVector{Float64},
  weight::Float64,
)
  @assert solution_weighted_avg.sum_dual_solutions_count >= 0
  solution_weighted_avg.sum_dual_solutions .+= current_dual_solution * weight
  solution_weighted_avg.sum_dual_solutions_count += 1
  solution_weighted_avg.sum_dual_solution_weights += weight
  return
end

function add_to_solution_weighted_average(
  solution_weighted_avg::SolutionWeightedAverage,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  weight::Float64,
)
  add_to_primal_solution_weighted_average(
    solution_weighted_avg,
    current_primal_solution,
    weight,
  )
  add_to_dual_solution_weighted_average(
    solution_weighted_avg,
    current_dual_solution,
    weight,
  )
  return
end

function compute_average(solution_weighted_avg::SolutionWeightedAverage)
  return solution_weighted_avg.sum_primal_solutions /
         solution_weighted_avg.sum_primal_solution_weights,
  solution_weighted_avg.sum_dual_solutions /
  solution_weighted_avg.sum_dual_solution_weights
end

"""
RestartScheme enum

# Values:

-  `NO_RESTARTS`: No restarts are performed.
-  `FIXED_FREQUENCY`: does a restart every [restart_frequency]
    iterations where [restart_frequency] is a user-specified number.
-  `ADAPTIVE_NORMALIZED`: a heuristic based on
    the normalized duality gap to decide when to restart. The general idea is
    is to demand some minimum decrease in the normalized duality gap if that is
    achieved and if either (i) a large reduction in the normalized duality gap
    occurs, or (ii) the normalized duality gap increases from one iteration to
    the other then we restart.
-  `ADAPTIVE_LOCALIZED`: This option restarts when the potential
    function defined by the localized duality gap divided by the restart length
    falls by a factor of necessary_reduction_for_restart. See RestartParameters
    for documentation for necessary_reduction_for_restart.
-  `ADAPTIVE_DISTANCE`: This option restarts when the potential
    function defined by the distance traveled divided by the restart length
    falls by a factor of necessary_reduction_for_restart.
- `STOCHASTIC_RESTART` : This option restarts based on different restarting rates:
    -Big restarting rate when far from solution.
    -Small restarting rate when close to solution.
- `RENEWAL_STOCHASTIC_THRESHOLD`: the frozen final method. Standard PDHG,
  unchanged, plus a state-dependent stochastic restart controller, layered
  ADDITIVELY on top of ADAPTIVE_NORMALIZED's own deterministic trigger
  (restart iff EITHER fires) rather than replacing it: r_k = p_k * 1{R_k >
  tau_k}, restart iff (Uniform(0,1) < r_k) OR
  should_do_adaptive_restart_normalized_duality_gap(...). This guarantees
  the method reduces to exactly ADAPTIVE_NORMALIZED whenever the online
  calibration correctly finds low dispersion (p_renew -> 0, Corollary 3),
  and only ever adds restarts beyond that baseline when the calibration has
  evidence to justify it -- see below for the measurement that motivated
  this (an earlier, substitutive version left nothing but the crude
  artificial safety net active on low-dispersion instances, since it had
  no deterministic trigger of its own). Restart
  destination uses the same should_reset_to_average choice as every other
  scheme (current vs. average, whichever has the smaller normalized gap) --
  this was originally forced to always-average; that forcing was removed
  after it was measured to cost real performance against ADAPTIVE_NORMALIZED
  on instances where p_renew correctly calibrates near zero (see below), and
  R_k/s_k do not depend on the destination choice, so decoupling the two
  does not change the renewal-timing decision itself. R_k is the
  lag-w_c stagnation ratio of the current-iterate KKT score,
  R_k = s_k / s_{k-w_c} (see renewal_stagnation_ratio!), oriented so larger
  R_k (closer to or above 1, i.e. no real improvement over the last w_c
  checks) is more restart-worthy; p_k is calibrated online from Theorem 1's
  renewal formula applied to local KKT-score-improvement milestones (zero
  extra PDHG solves); tau_k is a fixed-quantile online estimate of the R_k
  distribution. See RenewalPolicyMode for the exact policy and the two
  ablation-only variants kept alongside it.

  R_k was originally the inverse of ADAPTIVE_NORMALIZED's own
  normalized-gap-reduction quantity (compute_gap_reduction_ratio). That
  definition was replaced after the first three-instance validation run
  showed it degenerates: it compares the candidate's normalized gap against
  a normalization anchored at the (frozen, never-refreshed) last restart
  point, so on a long unrestarted run it marches deterministically to
  Inf/0 as the solve genuinely converges -- not a rare tail event, but the
  generic asymptotic behavior for any well-converging trajectory with no
  intervening restarts. It was also the wrong sign of signal to begin with:
  ADAPTIVE_NORMALIZED's ratio is a sufficient-decrease/"good progress"
  criterion (small = good progress = worth restarting to lock it in), not
  a stalling detector, so inverting it conflated two different rationales.
  The stagnation ratio was already validated (as `q_k`, together with the
  underlying `s_k`/`s_avg_k`) in the Phase-1 fixed-horizon-advantage
  diagnostic as tracking the true measured restart advantage A_w; a
  displacement-magnitude merit analogous to the (pre-theory) heuristic's M
  was tried in that same diagnostic and did not correlate with A_w, so it
  was not used here.
- `MOVEMENT_HEURISTIC`: verification-only wiring of the pre-redesign
  `stochastic_restart_decision` heuristic (otherwise dead code -- zero call
  sites anywhere else), added solely to test whether its reported rail02
  anti-stalling result (an external benchmark PDF, not generated against
  this codebase) reproduces here, before any decision about combining it
  with RENEWAL_STOCHASTIC_THRESHOLD. Self-contained, early-return, no
  artificial-safety-net stacking (mirrors STOCHASTIC_RESTART's own
  structure); only the STOCHASTIC_RESET_MOMENTUM restart action is
  implemented, matching the PDF's own benchmarked configuration. Not
  intended as a permanent scheme; RENEWAL_STOCHASTIC_THRESHOLD is
  unaffected by this addition.
"""
@enum RestartScheme NO_RESTARTS FIXED_FREQUENCY ADAPTIVE_NORMALIZED ADAPTIVE_LOCALIZED ADAPTIVE_DISTANCE STOCHASTIC_RESTART RENEWAL_STOCHASTIC_THRESHOLD MOVEMENT_HEURISTIC PURE_STOCHASTIC_RENEWAL PURE_STOCHASTIC_STATE

"""
RenewalPolicyMode enum -- only used when restart_scheme =
RENEWAL_STOCHASTIC_THRESHOLD.

- `RENEWAL_THRESHOLD`: the frozen final method. p_k = p0 until
  renewal_min_samples local hitting-time samples exist, then p_k = p_renew
  (Theorem 1's argmin, recomputed only when a new sample arrives). tau_k =
  the fixed-quantile-q empirical quantile of the online R_k sample (Theorem
  2's threshold structure, q a global hyperparameter, deliberately NOT
  coupled to p_k). Restart iff R_k > tau_k AND Uniform(0,1) < p_k -- always
  genuinely stochastic (p_k is never forced to 1).
- `RENEWAL_CONSTANT`: ablation only. r_k = p_k unconditionally (same p_k
  calibration as above), ignoring R_k entirely.
- `RENEWAL_DETERMINISTIC_THRESHOLD`: ablation only, kept from an earlier
  iteration. p_high = 1 (bang-bang), tau_k = the empirical (1-p_renew)
  quantile of R_k -- i.e. p and tau coupled through the same p_renew,
  which the frozen method deliberately does not do.
"""
@enum RenewalPolicyMode RENEWAL_THRESHOLD RENEWAL_CONSTANT RENEWAL_DETERMINISTIC_THRESHOLD

"""
RenewalMeritKind -- which scalar feeds R_k in RENEWAL_STOCHASTIC_THRESHOLD.

- `RENEWAL_MERIT_STAGNATION_RATIO`: the default, validated merit -- the
  lag-w_c ratio of the current-iterate KKT score, s_k/s_{k-w_c} (see
  renewal_stagnation_ratio!).
- `RENEWAL_MERIT_RAW_DISPLACEMENT`: the draft paper's own literal R_k
  (Section 4.2, Eq. 5): ||x^{k+1}-x^k|| + ||y^{k+1}-y^k||, the single-step
  primal-dual displacement, computed from the current/previous iterates
  already passed into run_restart_scheme -- genuinely free, no extra
  evaluation, matching the paper's own "no additional cost" claim. Kept as
  an explicit, selectable alternative (not a replacement) so the two can be
  compared directly under otherwise-identical machinery (additive trigger,
  p0=0, deterministic destination) -- the Phase-1 diagnostic tested a
  displacement-style merit under the OLD architecture and found it did not
  correlate with measured restart advantage; this option re-tests the
  paper's exact formula under the current one rather than relying on that
  earlier, differently-configured result.
"""
@enum RenewalMeritKind RENEWAL_MERIT_STAGNATION_RATIO RENEWAL_MERIT_RAW_DISPLACEMENT

"""
RestartToCurrentMetric enum

# Values:

- `NO_RESTART_TO_CURRENT`: Always reset to the average.
- `GAP_OVER_DISTANCE`: Decide between the average
  current based on which has a smaller normalized duality gap.
- `GAP_OVER_DISTANCE_SQUARED`: Decide between the
  average current based on which has the smaller normalized duality gap divided
  by distance travelled.
"""

@enum RestartToCurrentMetric NO_RESTART_TO_CURRENT GAP_OVER_DISTANCE GAP_OVER_DISTANCE_SQUARED

"""
StochasticRestartAction enum

# Values:

- `STOCHASTIC_RESET_MOMENTUM`: Keep the current iterate and reset only
  averaging / momentum-related state.
- `STOCHASTIC_UNIFORM_PRIMAL_BOUNDS`: Sample the primal variables uniformly
  over their box bounds and reset the dual variables to zero.
"""
@enum StochasticRestartAction STOCHASTIC_RESET_MOMENTUM STOCHASTIC_UNIFORM_PRIMAL_BOUNDS STOCHASTIC_DAMPED_UNIFORM_PRIMAL_BOUNDS STOCHASTIC_NEW

mutable struct RestartParameters
  """
  Specifies what type of restart scheme is used.
  """
  restart_scheme::RestartScheme

  """
  Specifies how we decide between restarting to the average or current.
  """
  restart_to_current_metric::RestartToCurrentMetric

  """
  If `restart_scheme` = `FIXED_FREQUENCY` then this number determines the
  frequency that the algorithm is restarted.
  """
  restart_frequency_if_fixed::Int64

  """
  If in the past `artificial_restart_threshold` fraction of iterations no
  restart has occurred then a restart will be artificially triggered. The value
  should be between zero and one. Smaller values will have more frequent
  artificial restarts than larger values.
  """
  artificial_restart_threshold::Float64

  """
  Only applies when `restart_scheme` = `ADAPTIVE`. It is the threshold
  improvement in the quality of the current/average iterate compared with that
  of the last restart that will trigger a restart. The value of this parameter
  should be between zero and one. Smaller values make restarts less frequent,
  larger values make restarts more frequent.
  """
  sufficient_reduction_for_restart::Float64

  """
  Only applies when `restart_scheme` = `ADAPTIVE`. It is the threshold
  improvement in the quality of the current/average iterate compared with that
  of the last restart that is neccessary for a restart to be triggered. If this
  thrshold is met and the quality of the iterates appear to be getting worse
  then a restart is triggered. The value of this parameter should be between
  zero and one, and greater than sufficient_reduction_for_restart. Smaller
  values make restarts less frequent, larger values make restarts more frequent.
  """
  necessary_reduction_for_restart::Float64

  """
  Controls the exponential smoothing of log(primal_weight) when the primal
  weight is updated (i.e., on every restart). Must be between 0.0 and 1.0
  inclusive. At 0.0 the primal weight remains frozen at its initial value.
  """
  primal_weight_update_smoothing::Float64

  """
  Use an approximate localized duality gap for restart computations. The
  approximate gap only enforces bounds on variables that are active at the
  center point and objective.
  """
  use_approximate_localized_duality_gap::Bool

  """
  Threshold for the stochastic restart merit function.
  If the merit is above this threshold, use the high restart probability,
  otherwise use the low restart probability.
  """
  stochastic_restart_threshold::Float64

  """
  Restart probability used when the merit function is above the threshold.
  """
  stochastic_restart_probability_high::Float64

  """
  Restart probability used when the merit function is below or equal to the
  threshold.
  """
  stochastic_restart_probability_low::Float64

  """
  Action to take when a stochastic restart is triggered.
  """
  stochastic_restart_action::StochasticRestartAction


  """
  Relative tolerance allowed for the primal residual norm after a damped
  stochastic restart.
  """
  stochastic_restart_primal_residual_rel_tol::Float64

  """
  Absolute tolerance allowed for the primal residual norm after a damped
  stochastic restart.
  """
  stochastic_restart_primal_residual_abs_tol::Float64
  
  """
  Multiplicative shrinkage factor used in damped stochastic restart line search.
  Must satisfy 0 < gamma < 1.
  """
  stochastic_restart_linesearch_gamma::Float64

  """
  Minimum alpha value allowed in damped stochastic restart line search.
  If alpha falls below this value, the damped random restart is abandoned and
  we fall back to a mild restart.
  """
  stochastic_restart_linesearch_alpha_min::Float64

  """
  If the distance to the best-so-far point is below this threshold, use the
  low restart probability.
  """
  stochastic_restart_best_point_distance_threshold::Float64

  """
  If true, use the average iterate for the best-point score/distance logic.
  If false, use the current iterate.
  """
  stochastic_restart_use_best_point_gate::Bool

  """
  Only used when restart_scheme = RENEWAL_STOCHASTIC_THRESHOLD. Selects the
  frozen final policy or one of the two ablation-only variants; see
  RenewalPolicyMode.
  """
  renewal_policy_mode::RenewalPolicyMode

  """
  The bootstrap restart probability p0, used as p_k until
  renewal_min_samples local hitting-time samples have been collected. A
  single global value -- not tuned per instance. Exposed for debugging;
  intended to be frozen from a small calibration set.
  """
  renewal_p0::Float64

  """
  The fixed quantile level q used to compute tau_k = the empirical q-th
  quantile of the online R_k sample. A single global hyperparameter,
  calibrated only over q in {0.70, 0.85, 0.95} -- never tuned per instance,
  and deliberately not coupled to p_k.
  """
  renewal_q::Float64

  """
  Currently unused: kept only for RestartParameters' positional-argument
  compatibility with existing call sites. N_i sample collection no longer
  uses a milestone-detection factor -- it now uses the restart-event
  projected hitting-time proxy (see record_restart_event!'s docstring),
  which is keyed to actual restart events, not KKT-score milestones.
  """
  renewal_milestone_factor::Float64

  """
  M: maximum number of recent local hitting-time samples N_i kept for the
  online renewal fit (oldest dropped first). Separate from
  renewal_R_window_size -- p and tau are calibrated from different data.
  """
  renewal_N_window_size::Int64

  """
  H: maximum number of recent R_k samples kept for the online empirical
  quantile that defines tau_k (oldest dropped first).
  """
  renewal_R_window_size::Int64

  """
  M_min: minimum number of N_i samples required before p_k switches from
  the bootstrap value p0 to the fitted p_renew.
  """
  renewal_min_samples::Int64

  """
  w_c: number of restart-checks to look back when computing the stagnation
  ratio R_k = s_k / s_{k-w_c} (the current-iterate KKT score now divided by
  the same score w_c checks ago). R_k near or above 1 means no real
  improvement over that lookback window. Checks happen roughly every
  `termination_evaluation_frequency` iterations, so this is a short,
  bounded, always-well-defined replacement for the earlier
  distance-normalized gap ratio (see RestartScheme docstring for why that
  one was replaced).
  """
  renewal_stagnation_lag_checks::Int64

  """
  Which scalar feeds R_k; see RenewalMeritKind. Defaults to the validated
  stagnation ratio; RENEWAL_MERIT_RAW_DISPLACEMENT selects the draft
  paper's own literal R_k for direct comparison.
  """
  renewal_merit_kind::RenewalMeritKind

  """
  L_min: minimum restart-epoch length (iterations) required before its
  projected hitting-time proxy N_hat is trusted; shorter epochs are
  censored (see renewal_projected_hitting_time's docstring). Defaults to 1
  (effectively no guard): tested at 10 and 20 on a real instance where the
  uncensored version (L_min=1) produced a genuine iteration-count win, and
  both guarded values eliminated it by filtering out exactly the
  wide-spread N_hat samples that were driving a nonzero, effective
  p_renew -- i.e. what looked like numerical instability included real
  dispersion signal (the thing Corollary 3 is about), not only noise.
  Exposed for further investigation, not because L_min=1 is known to be
  correct in general.
  """
  renewal_min_epoch_length::Int64

  """
  If true, skips the artificial/safety-net restart trigger
  (restart_length >= artificial_restart_threshold * iterations_completed)
  entirely, for every restart scheme. Used to measure a restart
  controller's own behavior cleanly, without the safety net masking or
  supplying restarts on its behalf. The safety net itself is unchanged and
  still the default (this defaults to false).
  """
  disable_artificial_restart::Bool

  """
  Only used when restart_scheme = RENEWAL_STOCHASTIC_THRESHOLD. If true,
  skips evaluating ADAPTIVE_NORMALIZED's own deterministic trigger
  (should_do_adaptive_restart_normalized_duality_gap) entirely, so
  do_restart is driven by the stochastic renewal decision alone (plus the
  artificial safety net, unless that is also disabled via
  disable_artificial_restart). This isolates the stochastic mechanism's own
  performance from the additive-OR baseline, which by construction can
  never do worse than ADAPTIVE_NORMALIZED and therefore can hide how the
  stochastic layer performs on its own. Defaults to false (the frozen
  final method: additive OR with the deterministic trigger).
  """
  renewal_disable_deterministic_trigger::Bool

  """
  Required fractional improvement in T_hat(p) over T_hat(0) before
  fit_p_renew accepts a nonzero p_renew; see fit_p_renew's docstring.
  Defaults to 0.0 (the original, unregularized argmin -- accepts any p>0
  that is numerically best, however small the margin).
  """
  renewal_min_relative_improvement::Float64

  """
  Winsorizes each new N_hat sample at this multiple of the running median
  of the current N_window before it is stored, once at least 3 samples are
  already present (Inf disables this -- the original behavior). See
  record_restart_event!'s docstring for why: a single early/warmup-phase
  epoch can produce an outlier N_hat that dominates a small sample and
  drives a confidently-wrong nonzero p_renew that renewal_min_relative_
  improvement's margin cannot catch, since the raw estimate is not
  borderline. Defaults to Inf (disabled).
  """
  renewal_outlier_cap_multiple::Float64

  """
  If true, p_renew is fit via fit_p_renew_second_order (Corollary 3's
  local quadratic-in-p approximation, using only mean/variance/third
  moment of the N_hat window) instead of fit_p_renew's exact-formula grid
  search. See fit_p_renew_second_order's docstring for the derivation and
  the tradeoff being tested. Defaults to false (the grid search).
  """
  renewal_use_second_order_fit::Bool

  """
  If true, fit_p_renew additionally requires Corollary 3's exact
  dispersion criterion (Var(N) > E[N]^2 - E[N] on the N_hat window) before
  accepting any nonzero p from the grid search; see fit_p_renew's
  docstring. Defaults to false (the grid search's own argmin is trusted
  unconditionally).
  """
  renewal_require_dispersion_criterion::Bool

  """
  If true, epochs ending in an artificial-safety-net restart are excluded
  from the N_hat calibration window entirely (treated as censored); see
  record_restart_event!'s docstring for why. Defaults to false.
  """
  renewal_exclude_artificial_epochs::Bool

  """
  If true, fit_p_renew additionally rejects a nonzero p* unless it is
  robust to leave-one-out on the current N_hat window -- see fit_p_renew's
  docstring for the diagnosis (eilB101 vs 30n20b8) that motivated this.
  Defaults to false.
  """
  renewal_require_leave_one_out_robust::Bool

  """
  Leave-one-out robustness threshold used when
  renewal_require_leave_one_out_robust is true: the worst-case (smallest)
  leave-one-out p* must retain at least this fraction of the full-data p*
  for the nonzero result to be accepted. Defaults to 0.5.
  """
  renewal_leave_one_out_min_ratio::Float64

  """
  Fallback restart probability used, at any check where s_k (the
  current-iterate KKT score) exceeds renewal_p_floor_distance_multiple *
  epsilon, whenever the renewal gate (R_k > tau_k) is NOT active -- i.e.
  p_k is a three-way mutually-exclusive choice (see
  renewal_restart_decision's docstring), not an independent hazard added
  on top of the renewal decision:
    p_k = 0              if s_k <= renewal_p_floor_distance_multiple*epsilon
          p_renew          if R_k > tau_k (the renewal gate is active)
          renewal_p_floor  otherwise
  An earlier version of this mechanism drew the floor as an independent
  Bernoulli hazard ORed with the renewal decision; that was rejected in
  favor of this mutually-exclusive form specifically so the floor cannot
  interfere with an already-active, calibrated renewal decision -- it
  only ever fills in when the renewal gate has nothing to say. Motivated
  by Corollary 2 (any p>0 makes T_p finite if the p=0 baseline has
  P[N=infinity]>0) as an anti-stalling/exploration mechanism *away* from
  convergence -- NOT a general claim that positive p is beneficial
  everywhere: near the target, Corollary 4's own bang-bang result calls
  for p_low=0, which the s_k <= ...*epsilon case enforces unconditionally
  regardless of this value. Intended as a theory-motivated, randomized-
  timing alternative to the artificial safety net (disable that
  separately via disable_artificial_restart to test this in isolation)
  rather than an atheoretical "hasn't restarted in a while" heuristic;
  also expected to produce cleaner early N_hat samples than the
  artificial safety net's rapid-fire, deterministic restart schedule
  (iterations 1, 2, 4, 8, 40, 80, 160, ...), since floor-triggered
  restarts land at randomized iterations instead. Defaults to 0.0
  (disabled, original behavior: r_k = above ? p_renew : 0.0).
  """
  renewal_p_floor::Float64

  """
  Distance multiple used by renewal_p_floor's convergence guard: the floor
  is only active while s_k > this * epsilon. Defaults to 10.0 (an order of
  magnitude away from the target tolerance); irrelevant when
  renewal_p_floor == 0.0.
  """
  renewal_p_floor_distance_multiple::Float64

  """
  If true, whenever the renewal gate is active (R_k > tau_k), the restart
  probability used is NOT p_renew (Theorem 1's exact fit, but calibrated
  from a handful of noisy, extrapolated hitting-time proxies, and observed
  to land small in practice) but instead the pre-redesign movement
  heuristic's own probability formula (stochastic_restart_decision, Section
  2 of the "Algorithm and Benchmark Comparison" note), evaluated at the
  SAME gated check using the weighted displacement merit, restart length,
  and restart count available there. The idea being tested: our gate is a
  reasonably selective, validated signal for WHEN to consider restarting;
  the weakness diagnosed so far is in the MAGNITUDE of the resulting
  probability once gated, not necessarily the gate itself, so this borrows
  a magnitude function requiring no small-sample statistical fit (a
  deterministic function of instantaneously observable quantities) while
  changing nothing about when the mechanism is even considered. p_max for
  this formula is stochastic_restart_probability_high (reused, not a new
  field, since RENEWAL_STOCHASTIC_THRESHOLD's own decision never otherwise
  reads that field). Defaults to false (p_renew, the original behavior).
  """
  renewal_use_movement_probability_when_gated::Bool

  """
  If true, and restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD, replaces the
  shared artificial-safety-net trigger (restart_length >=
  artificial_restart_threshold * iterations_completed -- a crude,
  deterministic, merit-blind rule, verified to produce an IDENTICAL
  [1,1,2,4,32,40,...]-style epoch-length schedule regardless of instance or
  seed) with a genuinely stochastic, state-dependent draw using the
  movement heuristic's probability formula, but ONLY during the bootstrap
  phase (while length(N_window) < renewal_min_samples, i.e. before
  p_renew has any real data to be fit from). Motivated by a direct,
  verified diagnosis: the artificial net's crude schedule produces epochs
  as short as 1-4 iterations, and the hitting-time extrapolation formula
  applied to such a short epoch is what generates the wild outlier N_hat
  samples (e.g. eilB101's 16946, ~25x the rest of its sample) that later
  guards (leave-one-out, outlier-cap, margin) have to work around after
  the fact. Using a stochastic trigger instead gives genuinely varied,
  randomized epoch lengths during bootstrap -- attacking the source of the
  bad samples rather than filtering them out downstream. The deterministic
  ADAPTIVE_NORMALIZED trigger is untouched and remains active throughout;
  only the crude artificial fallback is replaced, and only during
  bootstrap -- once renewal_min_samples real samples exist, behavior
  reverts to the normal artificial-net-backed mechanism. Defaults to false
  (the original artificial-net behavior, unchanged).
  """
  renewal_bootstrap_via_movement_heuristic::Bool

  """
  Maximum number of restarts renewal_bootstrap_via_movement_heuristic may
  trigger over the whole solve. Once reached, the bootstrap branch stops
  applying (even if length(N_window) is still below renewal_min_samples)
  and the normal artificial-safety-net schedule resumes for the remainder
  of bootstrap. Defaults to 5, matching the default renewal_min_samples --
  there is no reason this mechanism needs to fire more times than the
  number of samples it exists to collect. Irrelevant when
  renewal_bootstrap_via_movement_heuristic is false.
  """
  renewal_bootstrap_max_restarts::Int64

  """
  Weight given to an early, best-available p_renew estimate (fit from
  whatever is currently in N_window, even below renewal_min_samples) when
  blending against the movement heuristic's probability during bootstrap:
    p_k = renewal_bootstrap_blend_alpha * p_renew_estimate +
          (1 - renewal_bootstrap_blend_alpha) * p_heuristic
  Deliberately a FIXED weight, not one that grows to 1 as samples
  accumulate: p_renew is characteristically small even when correct (the
  whole motivation for borrowing the heuristic's magnitude in the first
  place), so a weight that eventually hands full control back to p_renew
  would undo that fix once bootstrap nears completion. A small, fixed
  alpha instead lets p_renew_estimate act as a bounded, real damping
  correction -- pulling the probability down on instances where even a
  few samples already suggest little benefit (e.g. glass4) -- without
  ever reverting to p_renew's own characteristic weakness. Defaults to
  0.0 (pure heuristic, reproducing renewal_bootstrap_via_movement_
  heuristic's originally-tested behavior exactly, for comparability).
  """
  renewal_bootstrap_blend_alpha::Float64

  """
  If true, adds a hard circuit breaker on top of
  renewal_bootstrap_via_movement_heuristic: Corollary 3's dispersion
  criterion is checked against N_window as soon as >=2 samples exist, and
  if it FAILS, the bootstrap branch is permanently disabled for the rest
  of the solve (see renewal_bootstrap_blend_alpha's docstring for the
  motivating diagnosis on glass4). Defaults to false, so that with
  renewal_bootstrap_blend_alpha also at its default (0.0) and
  renewal_bootstrap_max_restarts effectively unlimited, the default
  behavior of renewal_bootstrap_via_movement_heuristic reproduces its
  originally-tested form exactly: raw merit, full heuristic strength, no
  blend, no cap, no dispersion veto -- kept separately opt-in (not yet
  folded into that default) since testing showed the interaction between
  this circuit breaker and restart timing needs more validation before
  being trusted as an improvement.
  """
  renewal_bootstrap_dispersion_killswitch::Bool

  """
  Smooth ramp-up length (in iterations) for renewal_bootstrap_via_movement_
  heuristic's probability: the movement heuristic's own probability is
  multiplied by min(1, restart_length / renewal_bootstrap_ramp_length)
  before being used, so it starts near 0 at the beginning of any epoch
  (restart_length small) and reaches full strength only once restart_length
  has grown to at least this value. Unlike a hard on/off gate, this is
  smooth -- no sudden jump in behavior -- and it applies at the start of
  EVERY epoch during bootstrap, not just the first, so short, uninformative
  epochs (verified to be the source of both bad calibration samples and
  wasted restarts on glass4) are suppressed throughout, not just once.
  Defaults to 0 (no ramp: full strength immediately, reproducing
  renewal_bootstrap_via_movement_heuristic's originally-tested behavior
  exactly, for comparability).
  """
  renewal_bootstrap_ramp_length::Int64

  """
  If true, gates renewal_bootstrap_via_movement_heuristic's probability on
  ADAPTIVE_NORMALIZED's own progress signal: the same gap-reduction-ratio
  test used by should_do_adaptive_restart_normalized_duality_gap (compared
  against necessary_reduction_for_restart) is evaluated as a pure, read-only
  probe (compute_gap_reduction_ratio, not the stateful wrapper -- calling
  the wrapper would corrupt last_restart_info.gap_reduction_ratio_last_trial,
  since the real deterministic trigger may also evaluate it later on the
  same check) and the merit-based probability is forced to 0 whenever the
  probe says a restart would NOT meet the necessary reduction. Motivated by
  a direct, verified diagnosis on glass4: with the killswitch/ramp fixes
  both confirmed inert (bit-identical to unfixed), reading the actual
  restart event log showed the damage comes from a single bootstrap
  restart firing purely on displacement merit while the restart-score
  metric was getting WORSE, not stalling (s_cur=1.29e-2 > s_start=1.15e-2)
  -- i.e. exactly the state this gate is meant to block. Restores the
  gate+magnitude two-level structure (Theorem 2) to the bootstrap phase,
  which previously fired on magnitude (p_heuristic) alone. Defaults to
  false (original ungated behavior, for comparability).
  """
  renewal_bootstrap_require_progress_gate::Bool

  """
  If positive, replaces the movement heuristic's merit-derived p_heuristic
  during the bootstrap phase with this constant probability instead. When
  merit M is small, effective_length = sqrt(M)*base_length*2^(0.6r) shrinks
  toward 0 too, which can push length_factor = L/(L+effective_length) back
  toward 1 even at small restart_length L -- i.e. the formula's own
  "small L means low probability" safety is not independent of merit, it is
  coupled to it, and can misbehave right when merit is smallest (the
  earliest checks of a solve). A small fixed probability sidesteps that
  coupling entirely: e.g. 0.003 means an expected ~1 spurious fire per ~333
  checks, negligible on a fast instance like glass4 (a handful of checks
  total) while still giving slower instances (many more checks) a real
  chance to fire and start real calibration. Applied BEFORE the alpha blend
  with p_renew_estimate and the ramp/gate mechanisms, i.e. p_heuristic
  itself is replaced, not p_k_bootstrap. Defaults to 0.0 (disabled: use the
  merit-derived p_heuristic as before, for comparability).
  """
  renewal_bootstrap_fixed_probability::Float64

  """
  Ablation only. If true, forces the movement-heuristic's bootstrap trigger to
  NOT fire the very first time it would otherwise have fired (n_bootstrap_restarts
  == 0 at the moment of a successful draw), regardless of merit; every later
  bootstrap check behaves completely normally, including the mechanism used to
  make this determination (the merit-based draw still happens, still consumes
  rand(), only its outcome on that one specific occasion is overridden). This is
  a pure causal diagnostic, not a candidate fix: it answers whether suppressing
  the FIRST movement-driven restart event alone is what fixes an instance, without
  introducing any replacement mechanism to fill the gap. Contrast with
  renewal_bootstrap_require_valid_s_start (below), which is a candidate
  implementation safeguard. Defaults to false.
  """
  renewal_bootstrap_veto_first_restart::Bool

  """
  If true, the bootstrap branch does not apply at all while
  last_restart_info.renewal_state.n_restart_events == 0 (i.e. before the solve's
  first-ever restart, when s_start is still undefined/Inf and any progress
  comparison against it would be vacuous) -- control instead falls through to the
  shared artificial-restart elseif, restoring its guaranteed-first-call behavior
  for exactly this one case. Every subsequent bootstrap check (n_restart_events
  >= 1, regardless of what triggered that first restart) is unaffected. Motivated
  by a direct, checkpoint-verified diagnosis on glass4: the bootstrap branch's
  merit-based trigger structurally REPLACES the artificial net's guaranteed first
  restart during bootstrap, and on this instance that guaranteed restart was doing
  real work (AdaptiveNormalized restarts constantly from iteration 1 onward and
  converges in 240 iterations; the hybrid, missing that first restart, does not
  restart at all until iteration 560). This is a candidate implementation
  safeguard, not merely a diagnostic -- but it may also suppress the useful first
  restarts responsible for the wins on other instances; that trade-off must be
  measured, not assumed. Defaults to false.
  """
  renewal_bootstrap_require_valid_s_start::Bool

  """
  Experimental flag for PURE_STOCHASTIC_STATE only (ignored by every other
  scheme): swaps the eligibility signal from normalized movement merit
  (m_k = ||z_k-z_{k-1}||/(1+||z_k||)) to the stagnation ratio R_k =
  s_k/s_{k-w_c}, gated as R_k > tau_k with tau_k the same renewal_q-th
  empirical quantile of the online R_window used by RENEWAL_STOCHASTIC_
  THRESHOLD. Motivated by a direct trace on binkar10_1/glass4/eilB101/
  30n20b8 showing movement merit decays to ~1e-4-1e-5 while the convergence
  score is still 0.25-0.4 from optimal -- i.e. it tracks how early the
  solve is more than whether it is stagnating, making it structurally
  unsuited to threshold gating (any threshold either only fires in the
  first couple of checks, or fires almost everywhere once merit has
  decayed). R_k measures relative progress instead, so it does not have
  this time-decay problem by construction. While the ratio history is
  insufficient (fewer than 2 R_window samples, matching RENEWAL_STOCHASTIC_
  THRESHOLD's own bootstrap-phase gate), falls back to the existing
  stochastic_restart_probability movement-based bootstrap rather than
  leaving p_k=0 -- this preserves early restart activity (the ratio's own
  w_c=5-check lag history is not available until ~iteration 200, but
  baseline's useful restarts on glass4 begin at iterations 1-2). Once
  eligible, the probability used is still the fixed stochastic_restart_
  probability_high (NOT a fitted/decaying quantity), so swapping the gate
  cannot degenerate to zero restart probability the way movement merit did.
  Defaults to false (current default: movement-merit gate, unchanged).
  """
  pure_stochastic_state_use_ratio_gate::Bool

  """
  Experimental flag for PURE_STOCHASTIC_STATE only: when a restart fires,
  select whichever of (current iterate, average iterate) has the LOWER
  restart_score at that moment, instead of always resetting to the average.
  Motivated by a direct trace on glass4 showing both executed restarts
  landed on an average iterate with a strictly WORSE score than the
  current iterate it was leaving -- eligibility is judged on the current
  iterate's stagnation, but the destination was always the average
  regardless. Does not change eligibility or the Bernoulli draw -- only
  which point a restart that has already been decided lands on. The
  averaging accumulator is still cleared and bookkeeping still updated
  either way, so "restart to current" remains a real restart event (a
  fresh averaging window begins), not a silent no-op. Defaults to false
  (current default: always average, unchanged).
  """
  pure_stochastic_state_select_better_destination::Bool

  """
  Experimental flag for PURE_STOCHASTIC_STATE only, mutually exclusive with
  pure_stochastic_state_select_better_destination (this one is checked
  first if both are somehow set): when a restart fires, the destination is
  a random interpolation z_rand = (1-alpha)*z_current + alpha*z_average,
  alpha ~ U(0,1), instead of always resetting to the average or picking
  whichever endpoint scores lower. Motivated by the destination ablation
  showing "pick the lower immediate KKT score" is not a reliable rule (it
  hurt glass4/binkar10_1 but rescued a 30n20b8 seed that otherwise timed
  out) -- immediate score is evidently not a good proxy for a destination's
  future value, so this tests whether exploring the segment between the
  two already-computed endpoints helps, without committing to either
  endpoint or to a score-based selection rule. Does not change restart
  eligibility or the Bernoulli draw, and does not require evaluating any
  additional KKT score to make the decision (alpha is drawn independent of
  score; the resulting point's score may still be logged diagnostically).
  Defaults to false (current default: always average, unchanged).
  """
  pure_stochastic_state_random_interpolation_destination::Bool

  """
  PURE_STOCHASTIC_STATE ratio gate only: number of R_window samples required
  before the ratio gate is trusted (below this, the bootstrap branch below
  is used instead). Deliberately a SEPARATE parameter from
  `renewal_min_samples` above, which belongs to the older hitting-time /
  dispersion-calibration machinery (RENEWAL_STOCHASTIC_THRESHOLD's N_window)
  and is not read anywhere in the PURE_STOCHASTIC_STATE code path -- silently
  repurposing it here would be confusing and could break that machinery's
  own behaviour if ever tuned. Defaults to 2 (current/original behaviour: an
  85th percentile computed from as few as 2 points, matching the empirical
  observation that this bootstrap window closes by iteration ~7 on every
  development-set run logged so far).
  """
  ratio_gate_min_samples::Int64

  """
  PURE_STOCHASTIC_STATE bootstrap only (i.e. only while
  length(R_window) < ratio_gate_min_samples): when true, the bootstrap
  restart probability is the fixed constant
  `pure_stochastic_state_bootstrap_probability` instead of the movement-merit
  formula `stochastic_restart_probability` (the same formula independently
  confirmed, elsewhere this project, to have a real defect -- probability is
  maximal near zero movement and decreases monotonically as movement grows,
  backwards from what a stagnation-triggered restart should want). Does not
  touch the main ratio-gate probability `stochastic_restart_probability_high`
  at all; this only ever affects the transient bootstrap window before the
  ratio gate has enough samples. Defaults to false (current/original
  behaviour: use the movement-merit formula during bootstrap).
  """
  pure_stochastic_state_bootstrap_use_fixed_probability::Bool

  """
  The fixed bootstrap probability used when
  pure_stochastic_state_bootstrap_use_fixed_probability is true. Ignored
  otherwise. Defaults to 0.5.
  """
  pure_stochastic_state_bootstrap_probability::Float64

  """
  PURE_STOCHASTIC_STATE only, opt-in, off by default. When true, every check
  (independent of near_convergence/bootstrap/eligible phase) additionally
  tracks the best point seen so far and its (primal_weight, step_size), and
  triggers an emergency fallback -- restart to that best point AND reset
  primal_weight/step_size to what they were then -- whenever the stagnation
  ratio R_k = s_k / s_{k-lag} exceeds
  pure_stochastic_state_emergency_trigger_ratio. Motivated by a confirmed
  mcsched failure: primal_weight itself was found to compound
  multiplicatively across hundreds of ordinary restarts (31 orders of
  magnitude), so restoring only the (x,y) point without also restoring the
  weight that produced the divergence would not prevent recurrence. This
  is a recovery heuristic, not a consequence of the renewal theory.
  """
  pure_stochastic_state_emergency_fallback::Bool

  """
  Trigger threshold for the emergency fallback above: fires when
  R_k > this value. Ignored when pure_stochastic_state_emergency_fallback is
  false. Defaults to 100.0 (a 100x single-lag KKT-score deterioration).
  """
  pure_stochastic_state_emergency_trigger_ratio::Float64

  """
  PURE_STOCHASTIC_STATE only. When true, the eligible-phase restart
  probability (used whenever R_k > tau_k) is the SAME movement-merit
  formula (stochastic_restart_probability) already used during bootstrap,
  instead of the fixed constant stochastic_restart_probability_high. Tests
  whether an adaptive, state-dependent probability generalizes better to
  the tune-folder instances than a single fixed p_high across all of them.
  Defaults to false (current/original behaviour: fixed p_high=0.7).
  """
  pure_stochastic_state_eligible_use_movement_heuristic::Bool

  """
  PURE_STOCHASTIC_STATE emergency fallback only. When true, the emergency
  destination is a totally random point -- primal sampled uniformly over
  variable bounds (falling back to the current primal for unbounded
  coordinates, via sample_uniform_primal_restart!, then projected), dual
  reset to zero and projected -- exactly the existing
  STOCHASTIC_UNIFORM_PRIMAL_BOUNDS convention reused here for consistency,
  instead of the best point seen so far. Ignored unless
  pure_stochastic_state_emergency_fallback is also true. primal_weight/
  step_size are still restored to the best point's recorded values either
  way (the weight-reset mechanism is independent of the destination choice,
  by design, to isolate exactly one variable at a time).
  """
  pure_stochastic_state_emergency_use_random_destination::Bool

  """
  PURE_STOCHASTIC_STATE emergency fallback only. When true, each time the
  emergency fallback fires, the eligible-phase restart probability is
  halved (compounding on repeated emergencies: p_high, p_high/2, p_high/4,
  ...) and used in place of the fixed stochastic_restart_probability_high
  for all subsequent ordinary restarts for the rest of the solve. Ignored
  unless pure_stochastic_state_emergency_fallback is also true, and ignored
  when pure_stochastic_state_eligible_use_movement_heuristic is true (that
  option already overrides the fixed constant on its own terms). Defaults
  to false.
  """
  pure_stochastic_state_emergency_halve_p_high::Bool

  """
  PURE_STOCHASTIC_STATE only, mutually exclusive with (checked before)
  pure_stochastic_state_eligible_use_movement_heuristic and the emergency
  p_high reduction. When true, the eligible-phase restart probability is
  continuous in R_k rather than a step function:
    p_k = p_high * (1 - (tau_k/R_k)^gamma),  R_k > tau_k
    p_k = 0,                                  R_k <= tau_k
  so p_k rises smoothly from 0 (at R_k=tau_k) toward p_high (as R_k grows),
  instead of jumping straight to p_high the instant the gate opens. Uses
  only quantities C1 already computes (R_k, tau_k) -- no new estimator.
  Defaults to false (current/original behaviour: step function at p_high).
  """
  pure_stochastic_state_eligible_continuous_probability::Bool

  """
  Exponent gamma > 0 in the continuous probability formula above. Larger
  gamma keeps p_k closer to 0 for longer (only rising sharply once R_k is
  well past tau_k); gamma=1 is the simplest, unfitted default. Ignored
  unless pure_stochastic_state_eligible_continuous_probability is true.
  """
  pure_stochastic_state_eligible_continuous_gamma::Float64

  """
  Applies to EVERY restart scheme (compute_new_primal_weight is shared
  code), not just PURE_STOCHASTIC_STATE. When finite, bounds primal_weight
  after each restart-driven update to
  [initial_primal_weight/bound, initial_primal_weight*bound], where
  initial_primal_weight is the value computed once at solve start (before
  any restart). Motivated by a confirmed mechanism: compute_new_primal_weight
  is multiplicative and self-referential (w_new = w_old * (dual_distance/
  primal_distance)^smoothing), so a small, persistent per-restart imbalance
  compounds geometrically across many restarts -- observed directly as a
  31-order-of-magnitude primal_weight swing (4.2e-8 to 2.3e23) on a failing
  mcsched run, alongside dual-iterate/residual blowup to ~1e25-1e27.
  Bounding relative to a FIXED reference (not the previous value) is what
  stops compounding drift, as opposed to a per-step change limit, which
  would not. Defaults to Inf (disabled, current/original behaviour for
  every already-validated result this session).
  """
  primal_weight_bound_multiple::Float64

  """
  Divisor applied to the eligible-phase probability each time the emergency
  fallback fires, when pure_stochastic_state_emergency_halve_p_high is true
  (the field name is historical -- "halve" was the first value tried;
  this divisor generalizes it). p_high, p_high/d, p_high/d^2, ... on
  repeated emergencies. Defaults to 2.0 (halving, the originally tested
  value).
  """
  pure_stochastic_state_emergency_p_high_divisor::Float64

  """
  PURE_STOCHASTIC_STATE only, mutually exclusive with (checked before)
  pure_stochastic_state_eligible_use_movement_heuristic and
  pure_stochastic_state_eligible_continuous_probability. When true, the
  eligible-phase restart probability is linked to the CONFIRMED causal
  variable directly (primal_weight drift), not to R_k (already shown to
  fail as a continuous-probability driver: all three tested gamma shapes
  timed out on glass4):
    p_k = p_high / (1 + |log(primal_weight / reference_primal_weight)|)
  where reference_primal_weight is fixed at the solve's first-observed
  primal_weight. Discourages restarting more as the weight has already
  drifted from its stable starting point, continuously and pre-emptively,
  rather than only reacting after R_k crosses a fixed emergency threshold.
  Defaults to false.
  """
  pure_stochastic_state_eligible_weight_drift_probability::Bool

  """
  PURE_STOCHASTIC_STATE emergency fallback only. Decouples the destination
  reset (always happens on an emergency trigger: restart to the best point)
  from the WEIGHT reset, to isolate which one actually does the work. When
  true (default, original behaviour): primal_weight/step_size are restored
  to their best-point values, bypassing the ordinary compute_new_primal_weight
  update entirely for this restart. When false: the destination still
  resets to the best point, but primal_weight/step_size are left to the
  ordinary compute_new_primal_weight update in the caller, exactly as any
  other restart choice.
  """
  pure_stochastic_state_emergency_reset_weight::Bool

  """
  PURE_STOCHASTIC_STATE only. When true, COMPLETELY bypasses every other
  C1 mechanism (ratio gate, bootstrap, destination, emergency fallback) and
  instead implements the idealised, theory-validation-only policy: restart
  with the fixed constant probability
  pure_stochastic_state_fixed_law_probability at every check, to a fresh
  independent draw from a fixed law mu (uniform-primal-over-bounds, dual
  reset to zero), matching Theorem 1's fixed-law, independent-epoch
  assumptions. Not part of C1 itself -- a separate research-validation mode
  built on the same solve loop for convenience. Defaults to false.
  """
  pure_stochastic_state_fixed_law_validation::Bool

  """
  Fixed restart probability used only when
  pure_stochastic_state_fixed_law_validation is true. Applied at every
  restart-check, independent of state.
  """
  pure_stochastic_state_fixed_law_probability::Float64

  """
  RENEWAL_STOCHASTIC_THRESHOLD only (diagnostic-only experiment, default
  false = original behavior unchanged): when true, a restart triggered
  EXCLUSIVELY by the stochastic layer (stochastic_do_restart true AND
  deterministic_do_restart false, and not the artificial safety net)
  restarts to a random-interpolation point z_new=(1-alpha)*z_current +
  alpha*z_avg, alpha~U(0,1) drawn from an independent RNG stream (matching
  PURE_STOCHASTIC_STATE's own random_interpolation_destination mechanism),
  instead of the scheme's normal reset-to-average/reset-to-current choice.
  Any restart where the deterministic (AdaptiveNormalized) trigger ALSO
  fired, or the artificial safety net fired, is completely unaffected --
  this only ever changes the destination of a restart that would not have
  happened without the stochastic layer, so the deterministic backbone's
  own behavior is never altered by this flag.
  """
  renewal_stochastic_only_random_interpolation::Bool

  """
  RENEWAL_STOCHASTIC_THRESHOLD only (diagnostic-only experiment, default
  false): EVERY restart of this scheme -- including ones the deterministic
  AdaptiveNormalized trigger fired -- uses the random-interpolation
  destination instead of reset-to-average/current. Unlike
  renewal_stochastic_only_random_interpolation, this DOES change the
  deterministic backbone's own destination, by explicit user request, to
  test directly whether that helps or hurts. Mutually exclusive with
  renewal_stochastic_only_random_interpolation (this one takes priority if
  both are set).
  """
  renewal_always_random_interpolation::Bool

  """
  PURE_STOCHASTIC_STATE only (default false = unchanged behavior): replaces
  the fixed p_high / cumulative-division-on-emergency mechanism with a
  ramping one. p starts at pure_stochastic_state_ramping_p_start (small,
  e.g. swept over {0.03,0.05,0.1,0.5,0.7}), multiplies by
  pure_stochastic_state_ramping_growth_factor after every ordinary
  (non-emergency) eligible-phase restart that fires, capped at
  stochastic_restart_probability_high. An emergency trigger resets p
  straight back to the starting value (bounded, not compounding toward
  ~0) and still falls back to the best point as before.
  """
  pure_stochastic_state_ramping_p_high::Bool

  "Starting/reset value for pure_stochastic_state_ramping_p_high mode."
  pure_stochastic_state_ramping_p_start::Float64

  "Multiplicative growth per fired ordinary restart, ramping mode only."
  pure_stochastic_state_ramping_growth_factor::Float64

  """
  PURE_STOCHASTIC_STATE ratio-gate mode only (default 0.0 = disabled,
  unchanged behavior). Second, independent eligibility gate: a check is
  eligible only if R_k > tau_k AND d_k > this delta, where
  d_k = s_k / initial_score (progress fraction, ~1 at solve start, ->0
  approaching the target). Only ever REMOVES eligibility relative to the
  ratio gate alone -- never adds it -- so it cannot introduce new restarts,
  only suppress ones that fire when already close to converged.
  """
  pure_stochastic_state_progress_gate_delta::Float64

  """
  PURE_STOCHASTIC_STATE ratio-gate mode only (default 0.0 = disabled,
  unchanged behavior). Third, independent eligibility gate, using an
  ABSOLUTE (not relative-to-solve-start) threshold: a check is eligible
  only if max(M_k, s_k) > this multiple * termination_criteria.
  eps_optimal_absolute, where M_k is the raw displacement merit and s_k the
  raw convergence score at that check (both already computed regardless).
  Unlike pure_stochastic_state_progress_gate_delta (relative to the
  solve-start score, which fires far too early in practice), this ties
  directly to the actual target tolerance -- still computed from the raw
  iterate, so it can still be fooled by a transient raw-iterate dip near an
  LP vertex while the reported/averaged iterate has not converged, but only
  very close to the real target rather than throughout the whole solve.
  Only ever REMOVES eligibility relative to the ratio gate alone, never
  adds it.
  """
  pure_stochastic_state_absolute_eps_multiple_gate::Float64

  """
  PURE_STOCHASTIC_STATE only (default false = unchanged behavior). When
  true, BYPASSES the ratio-gate (R_k/tau_k quantile) machinery and its
  bootstrap warm-up phase entirely: eligibility becomes purely the absolute
  veto defined by pure_stochastic_state_absolute_eps_multiple_gate (which
  must be > 0 in this mode to have any effect), and the restart probability
  when eligible is the paper's p(M,L) heuristic (if pure_stochastic_state_
  eligible_use_movement_heuristic is set) or the flat p_high constant.
  Checked BEFORE pure_stochastic_state_use_ratio_gate, so it does not
  require that flag to be set -- this is a genuinely independent, simpler
  third policy, not a variant nested inside the ratio-gate branch.
  """
  pure_stochastic_state_absolute_gate_only::Bool

  """
  PURE_STOCHASTIC_STATE only, p(M,L) heuristic mode (default false =
  unchanged behavior). stochastic_restart_probability's restart_count
  argument (r) does not appear in the paper's own p(M,L) notation (a
  function of merit M and epoch length L only) -- in code it makes
  effective_length grow as 2^(0.6r), an ever-tightening cooldown where each
  restart fired so far in the WHOLE solve makes the next one require
  proportionally more elapsed iterations to reach the same activation
  probability. When true, pins r=0 at every eligible-branch call to
  stochastic_restart_probability (both in the ratio-gate eligible branch
  and in pure_stochastic_state_absolute_gate_only mode), removing this
  historical throttling so the probability depends only on current M and L,
  matching the paper's literal two-argument formula.
  """
  pure_stochastic_state_pML_ignore_restart_count::Bool

  """
  Bellman-advantage paired-rollout audit only (default -1 = disabled, no
  effect on normal runs). When >=0, names the ONE iteration at which
  whatever the normal restart mechanism decided is overridden by
  pure_stochastic_state_audit_force_restart; every iteration after it is
  forced to NOT restart (plain restart-free continuation). Running the same
  instance/seed twice with this set to the same checkpoint but opposite
  audit_force_restart values gives an exact paired continue-vs-restart
  comparison from an identical solver state, since both runs consume the
  same RNG draws up to the checkpoint.
  """
  audit_checkpoint::Int64

  """
  See audit_checkpoint. true = force a restart (using the same destination
  action the active restart_scheme would normally use) at the audited
  checkpoint; false = force no restart there. Ignored when audit_checkpoint
  is negative.
  """
  audit_force_restart::Bool

  """
  Default true = original behavior (audit measures A^pi0(s), advantage
  under the FIXED "continue forever, no more restarts" reference policy
  pi0 -- every check after audit_checkpoint is forced to not restart).
  When false: after the ONE forced checkpoint decision, later checks are
  decided normally by whatever restart mechanism is actually configured
  (e.g. predictor-as-tau), so BOTH the continue and restart branches then
  follow the SAME real policy pi -- this measures the policy-consistent
  advantage A^pi(s) instead, capturing the effect of repeated restarting
  under the actual deployed policy (added per explicit request: "deployment
  repeatedly uses the predictor, so the training objective should reflect
  that"). Ignored when audit_checkpoint < 0.
  """
  audit_freeze_after_checkpoint::Bool

  """
  Default false = unchanged behavior. When true, adds a THIRD restart
  trigger on top of C1's existing two (deterministic AdaptiveNormalized +
  stochastic ratio-gate): a fixed decision-tree predictor of the
  restricted-horizon restart advantage A_H(s), fit offline via the
  paired-rollout Bellman-advantage audit (172 checkpoints, 13 instances;
  see scripts/evaluate_restart_regret.jl). Fires ONLY when C1's own
  mechanism did not already decide to restart at this check (a pure
  addition, matching how the stochastic layer is itself layered on top of
  the deterministic trigger -- do_restart = deterministic || stochastic ||
  predictor). Uses only kkt_score (s_k), score_ratio (R_k, already computed
  by the ratio gate) and movement_ratio = M_k/M_{k-w_c} (a new lag-w_c
  ratio of the raw displacement merit, tracked in
  RenewalCalibrationState.m_lag_history exactly like s_lag_history) --
  raw_movement and the other audited features were not needed once the
  fitted tree was collapsed to its restart/no-restart decision boundary.
  Silently a no-op (NaN comparisons are false) unless
  pure_stochastic_state_use_ratio_gate is also true, since R_k is only
  tracked in that branch. This is a fixed, already-validated-offline rule,
  not something tuned online -- see bellman_predictor_restart! for the
  exact thresholds.
  """
  bellman_predictor_restart_enabled::Bool

  """
  Default 0 = disabled (unchanged behavior: every predictor_restart decision
  fires immediately). When > 0, suppresses a predictor addition unless at
  least this many iterations have elapsed since the LAST restart of any
  kind (deterministic, stochastic, or predictor) -- i.e. a minimum epoch
  age, gating REPEATED predictor interventions rather than the decision
  rule itself. Added after the datt256 held-out diagnostic showed the
  predictor firing on ~90% of checks for an entire slow solve (every ~40
  iterations, never letting an epoch accumulate progress); this safeguard
  targets that specific failure mode directly without touching the fitted
  tree. Exempts the solve's very first restart (checked via restart_length
  == iterations_completed, i.e. no restart has fired yet) so an early,
  potentially valuable first intervention is never suppressed -- only
  SUBSEQUENT predictor restarts are throttled. This value must be chosen
  independent of any specific instance's observed failure (not tuned to
  rescue datt256); see bellman_predictor_restart! usage for the value used.
  """
  bellman_predictor_min_epoch_age::Int64

  """
  Default false = unchanged behavior. When true, the predictor REPLACES
  tau_k's role as C1's eligibility gate (above = R_k > tau_k AND d_k > delta
  AND abs_gate_pass) instead of adding a third OR-triggered restart on top
  of C1's decision (bellman_predictor_restart_enabled). Per explicit user
  request: "the predictor is to play the role of tau" / "predictor will
  take the place of tau only to decide when to restart with high
  probability" -- so only the ELIGIBILITY test is substituted; the
  downstream Bernoulli(eligible_p_k) draw is completely unchanged, meaning
  a restart still only fires with probability p_high once the predictor
  marks the state eligible, exactly mirroring tau_k's original structural
  role (a gate that can only enable, never itself decide, a restart).
  Mutually exclusive in intent with bellman_predictor_restart_enabled
  (combining both is not an error but is redundant/confusing -- do not
  enable both at once). Only meaningful when
  pure_stochastic_state_use_ratio_gate is also true (same as the additive
  predictor), since this substitutes code inside that branch specifically.
  """
  bellman_predictor_replaces_tau_gate::Bool

  """
  Default false = unchanged behavior. When true AND restart_scheme ==
  ADAPTIVE_NORMALIZED: adds a predictor-driven stochastic restart trigger
  ON TOP of AdaptiveNormalized's own deterministic duality-gap trigger,
  using the exact same eligibility+Bernoulli(p_high) semantics as
  bellman_predictor_replaces_tau_gate (never overriding a restart
  AdaptiveNormalized already decided on -- pure addition). Tests directly
  whether additional stochastic restarting helps an already-competitive
  deterministic controller, per explicit user request. Has no effect for
  any restart_scheme other than ADAPTIVE_NORMALIZED.
  """
  bellman_predictor_addon_to_adaptive_normalized::Bool

  """
  Default false = unchanged behavior. When true (and
  bellman_predictor_replaces_tau_gate is false -- replacement takes
  priority if both are somehow set): eligibility becomes predictor OR
  C1's original tau_k gate (union), rather than the predictor replacing
  tau_k outright. Still gated by exactly ONE Bernoulli(eligible_p_k) draw
  applied to the UNION -- not two independent draws -- so this can only
  ever EXPAND the eligible set relative to plain C1, never suppress a
  restart C1's own gate would have made. Added to test the hypothesis
  (from the 30n20b8/bab5 failure-mechanism audit) that tau-replacement's
  30n20b8 failure comes from suppressing C1-only restart opportunities,
  without touching bab5-style excess-restarting risk (union structurally
  cannot reduce restart frequency below plain C1's own).
  """
  bellman_predictor_union_with_tau_gate::Bool

  """
  Default false = unchanged behavior. When true: eligibility = C1's
  original tau_k gate (always independently available) OR a PREDICTOR-ONLY
  path that additionally requires (a) sustained stagnation this check
  (R_k > 1.0, i.e. no relative improvement over the lag-w_c window) and
  (b) no unresolved predictor-only restart currently pending feedback.
  After a predictor-only restart fires, the predictor-only path is
  disabled until s_k improves by more than
  bellman_predictor_feedback_improvement_threshold relative to the score
  recorded just before that restart -- released by measured progress, not
  elapsed time. Designed to fix union's structural gap (it can only ADD
  eligibility, never reject a predictor-only restart that isn't working)
  while preserving the fix for missing C1-only restarts. Still gated by
  exactly ONE Bernoulli(eligible_p_k) draw. Mutually exclusive in intent
  with bellman_predictor_replaces_tau_gate and
  bellman_predictor_union_with_tau_gate (this one takes priority if
  multiple are set).
  """
  bellman_predictor_feedback_controlled::Bool

  """
  Threshold on I = (s_before - best_s_since) / max(s_before, 1e-12) (only
  used when bellman_predictor_feedback_controlled is true): a predictor-
  only restart is judged to have shown "appreciable improvement" once I
  exceeds this value, re-enabling the predictor-only path. Default 0.05
  (5% relative reduction in the current-iterate KKT score since the
  restart) -- a fixed, a priori choice, NOT tuned against any specific
  instance's observed failure.
  """
  bellman_predictor_feedback_improvement_threshold::Float64

  """
  Default -1.0 = disabled (unchanged behavior: tau_k is the adaptive
  empirical q-quantile of the recent R_window, as always). When > 0.0,
  REPLACES that adaptive quantile with this fixed constant for the
  eligibility test (R_k > tau_k) -- R_window is still updated as normal
  (available for logging/other consumers), just not read for tau_k itself.
  Added to test the hypothesis (from the 30n20b8 predictor-cascade
  diagnostic) that the ADAPTIVE quantile itself is an instability source:
  a small (renewal_R_window_size-sample) rolling window can be reshaped by
  minor trajectory perturbations, causing C1's own unmodified gate to fire
  far more or less often than its "natural" path would. A fixed threshold
  cannot drift regardless of what path the solver takes.
  """
  pure_stochastic_state_fixed_tau::Float64

  """
  Default false = unchanged behavior. When true, the quantity compared
  against tau_k in C1's gate becomes R_k * (s_k / eps_optimal_absolute)
  instead of plain R_k -- folding proximity-to-the-actual-target directly
  into the eligibility test, so tau_k reflects "are we stagnating AND
  still far from converged" rather than pure local stagnation alone. Does
  NOT affect the plain R_k used by the predictor's own decision rule or
  the R_window it/the adaptive quantile are calibrated from (deliberately
  isolated -- see R_k_for_tau's docstring at its point of use). Only
  coherent when tau_k is also placed on the same scale, typically via
  pure_stochastic_state_fixed_tau; combining this with the ADAPTIVE
  quantile-based tau_k (calibrated from an unweighted R_window) mixes
  scales and is not recommended.
  """
  pure_stochastic_state_proximity_weighted_tau_gate::Bool

  """
  Ablation sub-toggle for bellman_predictor_feedback_controlled (ignored
  otherwise). Default true = original combined design: predictor-only
  eligibility requires R_k > 1.0 (no relative improvement over the lag-w_c
  window) this check. Set false to test "feedback-only union" (isolates
  the restart-feedback suppression mechanism alone, no stagnation filter).
  """
  bellman_predictor_feedback_use_stagnation_filter::Bool

  """
  Ablation sub-toggle for bellman_predictor_feedback_controlled (ignored
  otherwise). Default true = original combined design: a predictor-only
  restart suppresses further predictor-only restarts until s_k improves
  appreciably. Set false to test "stagnation-filtered union" (isolates the
  R_k>1.0 filter alone, no suppression -- union's own C1-availability plus
  just the stagnation requirement on the predictor's own channel).
  """
  bellman_predictor_feedback_use_suppression::Bool

  """
  Default 0 = disabled (unchanged behavior). When > 0, COMPLETELY
  overrides C1's own tau_k gate and any predictor/union/feedback logic
  with a standalone two-level probability rule (per explicit request, "no
  addition"): r^k = p_high if m^k > tau_merit else p_low, restart ~
  Bernoulli(r^k). Selects which quantity m^k is: 1 = s_k (raw KKT score),
  2 = M_k (raw displacement merit), 3 = movement_ratio (M_k/M_{k-w_c}),
  4 = R_k = s_k/s_{k-w_c} (score_ratio, C1's own quantity). Destination is
  whatever pure_stochastic_state_random_interpolation_destination/
  select_better_destination are set to (random interpolation by default,
  unchanged).
  """
  pure_stochastic_state_merit_variant::Int64

  """
  tau_merit used when s_k <= pure_stochastic_state_merit_close_multiple *
  eps_optimal_absolute (i.e. judged close to convergence). Only read when
  pure_stochastic_state_merit_variant > 0.
  """
  pure_stochastic_state_merit_tau_close::Float64

  """
  tau_merit used when judged far from convergence (the complement of
  merit_tau_close's condition). Only read when
  pure_stochastic_state_merit_variant > 0.
  """
  pure_stochastic_state_merit_tau_far::Float64

  """
  p_low in r^k = p_high if m^k>tau_merit else p_low -- default near-zero
  (0.00001) rather than exactly 0.0, per explicit request, so the
  "not restart-worthy" state still has a small residual restart chance
  rather than a hard cutoff. Only read when
  pure_stochastic_state_merit_variant > 0.
  """
  pure_stochastic_state_merit_p_low::Float64

  """
  Multiple of eps_optimal_absolute defining the close/far boundary for
  tau_merit selection: s_k <= multiple*eps_optimal_absolute => "close".
  Only read when pure_stochastic_state_merit_variant > 0.
  """
  pure_stochastic_state_merit_close_multiple::Float64

  """
  Finite-horizon trust pilot (per explicit request, gated audit before
  implementation): when true, replaces the feedback-only suppression's
  success-only resolution with an explicit success-OR-deadline resolution
  (outcome=1 if a 5% improvement occurs within
  bellman_predictor_trust_horizon checks, else outcome=0 at the deadline),
  and uses the resulting trust EWMA to scale ONLY the probability applied to
  predictor-only-eligible restarts (p_used = p_low + trust*(p_high-p_low)).
  C1's own tau-gated restarts are unaffected (always p_high). No hard
  threshold -- trust can never permanently block the predictor, since low
  trust only shrinks (never zeroes) the predictor-only probability, so new
  outcomes can always still be observed. Only read when
  bellman_predictor_feedback_controlled is also true; inert otherwise
  (matches prior feedback-only behavior exactly when false, the default).
  """
  bellman_predictor_trust_controller::Bool

  """
  EWMA smoothing factor for the trust pilot (fixed pilot value, not fit to
  benchmark performance -- see bellman_predictor_trust_controller).
  """
  bellman_predictor_trust_alpha::Float64

  """
  Number of checks after a predictor-only restart before an unresolved
  feedback is treated as a deadline failure (fixed pilot value, aligned with
  the existing 5-check lag window -- see bellman_predictor_trust_controller).
  """
  bellman_predictor_trust_horizon::Int64

  """
  Per explicit request: replaces the ratio-gate/quantile tau_decision with a
  simple absolute test on the score AT THE RUNNING AVERAGE iterate:
  tau_decision = s_avg_k > (pure_stochastic_state_avg_absolute_tau_multiple *
  eps_optimal_absolute). No bootstrap warm-up phase, no empirical quantile,
  no p(M,L) probability heuristic -- active from check 1. Does NOT touch the
  plain R_k / event_movement_ratio used by predictor_decision (kept on its
  originally-calibrated score_ratio definition, per the established
  principle -- see bellman_predictor_replaces_tau_gate's docstring). Only
  read when true; inert otherwise (default false preserves all prior
  behavior exactly).
  """
  pure_stochastic_state_avg_absolute_gate::Bool

  """
  Multiple of eps_optimal_absolute used as the fixed tau in
  pure_stochastic_state_avg_absolute_gate mode. Only read when that flag is
  true.
  """
  pure_stochastic_state_avg_absolute_tau_multiple::Float64

  """
  Adaptive-horizon trust v2 (per explicit request): when true, each new
  episode's feedback-evaluation deadline is the median of THIS run's own
  observed resolution times so far (checks from a predictor-only restart to
  its ACTUAL release by the 5% improvement condition), falling back to
  bellman_predictor_trust_horizon while that history is empty. Changing the
  deadline NEVER changes the release condition -- only the original 5%
  improvement releases suppression, exactly as in the non-adaptive v2
  design. Only read when bellman_predictor_trust_controller is also true;
  inert otherwise (default false preserves fixed-H v2 behavior exactly).
  """
  bellman_predictor_trust_adaptive_horizon::Bool

  """
  Trust v3 (per explicit request): replaces the horizon computation with a
  frozen-per-episode max(bellman_predictor_trust_horizon,
  ceil(Q_{bellman_predictor_trust_v3_quantile} of the last
  bellman_predictor_trust_v3_window completed resolution delays)), and
  skips trust EWMA updates entirely for the first
  bellman_predictor_trust_v3_warmup_episodes completed episodes (trust
  stays at 1.0 during warm-up). Takes precedence over
  bellman_predictor_trust_adaptive_horizon when both are true. The
  suppression-release condition is UNCHANGED from v2 in every case (only
  the original 5% improvement ever releases suppression). Only read when
  bellman_predictor_trust_controller is also true; inert otherwise.
  """
  bellman_predictor_trust_v3::Bool

  """
  Number of completed predictor-only episodes to treat as warm-up under
  Trust v3 (their resolution delays are recorded but never applied to
  trust). Only read when bellman_predictor_trust_v3 is true.
  """
  bellman_predictor_trust_v3_warmup_episodes::Int64

  """
  Quantile (in [0,1]) of recent resolution delays used to set each new
  episode's horizon under Trust v3 (0.75 = 75th percentile, per explicit
  request -- deliberately not the median, which would flag roughly half of
  genuinely-successful episodes as slow). Only read when
  bellman_predictor_trust_v3 is true.
  """
  bellman_predictor_trust_v3_quantile::Float64

  """
  Number of most-recent completed resolution delays used to compute the
  Trust v3 horizon (uses all available delays if fewer than this many exist
  yet). Only read when bellman_predictor_trust_v3 is true.
  """
  bellman_predictor_trust_v3_window::Int64

  """
  Ambient trust (per explicit request): when true, REPLACES the eligible
  restart probability (normally a flat stochastic_restart_probability_high
  on a tau_decision hit) with p_low + trust*(p_high-p_low), where trust is
  a continuously-updated EWMA of whether the trajectory is currently BOTH
  improving and accelerating (see RenewalCalibrationState.ambient_trust).
  No predictor, no feedback, no bootstrap involved -- meant to be used with
  bellman_predictor_feedback_controlled=false and
  bellman_predictor_replaces_tau_gate=false (plain C1 eligibility, with or
  without pure_stochastic_state_fixed_tau). Only read when
  pure_stochastic_state_ambient_trust is true; inert otherwise (default
  false preserves all prior behavior exactly).
  """
  pure_stochastic_state_ambient_trust::Bool

  """
  EWMA smoothing factor for the ambient-trust update. Only read when
  pure_stochastic_state_ambient_trust is true.
  """
  pure_stochastic_state_ambient_trust_alpha::Float64

  """
  Per explicit request: when true, the urgency controller's I_k=1{R_k>=tau}
  gate uses pure_stochastic_state_fixed_tau ONLY during the same bootstrap
  window C1 itself uses (R_window shorter than ratio_gate_min_samples),
  then switches to the empirical quantile of R_window (renewal_q) exactly
  like C1's own adaptive tau_k -- letting the fixed value serve only as a
  cold-start prior, not the tau for the whole solve. See
  ambient_urgency_tau. Only read when pure_stochastic_state_ambient_trust
  is true; default false preserves the pure fixed-tau behavior exactly.
  """
  pure_stochastic_state_ambient_trust_use_quantile_tau::Bool

  """
  Per explicit request (R_k = s_avg, not a ratio): when true, the urgency
  controller's gate quantity is redefined as R_k := s_avg_k (KKT score at
  the running average iterate), compared directly against
  pure_stochastic_state_fixed_tau (an ABSOLUTE threshold in this mode, not
  a ratio threshold -- e.g. 0.01, not ~1). v_k/a_k are computed from
  s_avg's own lag-5 trajectory instead of the ratio R_k. The quantile blend
  (if also enabled) draws from a separate s_avg-scaled window, not the
  ratio-scaled R_window. Only read when pure_stochastic_state_ambient_trust
  is true; default false preserves the ratio-based behavior exactly.
  """
  pure_stochastic_state_ambient_trust_use_avg_score::Bool

  """
  PURE_STOCHASTIC_STATE only, opt-in, off by default. When true, REPLACES
  the binary tau_k gate + fixed-p_high Bernoulli draw with a continuous
  probability of restart, defined for every check (not just R_k > tau_k):
    z_k = R_k / tau_k
    p_k = p_base + (p_max - p_base) * (1 - exp(-gamma * (z_k - 1)))   z_k >= 1
    p_k = (p_max / 10) * (1 - exp(-gamma * (1 - z_k)))                 z_k <  1
  p_max is stochastic_restart_probability_high (no separate field). tau_k is
  the SAME tau_k already computed in the ratio-gate branch (fixed-tau /
  quantile blend, ratio_gate_min_samples warmup) -- no new tau definition.
  do_restart_state = rand() < p_k, unconditionally (no `above` gating).
  Mutually exclusive with pure_stochastic_state_merit_variant and
  pure_stochastic_state_ambient_trust (checked before both; whichever is
  true first wins -- do not enable more than one at once).
  """
  pure_stochastic_state_eligible_exponential_probability::Bool

  """
  gamma in the exponential formula above. No calibrated value was supplied
  with the formula; defaults to 1.0 as an explicit placeholder, not a
  calibrated optimum. Ignored unless
  pure_stochastic_state_eligible_exponential_probability is true.
  """
  pure_stochastic_state_exponential_gamma::Float64

  """
  p_base in the z_k >= 1 branch of the exponential formula above. Default
  0.0 reproduces the unmodified reference formula (p_k = p_max * (1 -
  exp(-gamma*(z_k-1))) for z_k >= 1); this is ablation A (only ever applied
  to the z_k >= 1 branch, per explicit request -- the z_k < 1 branch is
  never touched by this field). Ignored unless
  pure_stochastic_state_eligible_exponential_probability is true.
  """
  pure_stochastic_state_exponential_p_base::Float64

  """
  Ablation B (per explicit request), mutually exclusive with ablation A
  (pure_stochastic_state_exponential_p_base -- never combine both). When
  true, after p_k is computed from the unmodified two-branch formula
  (p_base=0 built in), applies p_k = max(p_k, exponential_deadzone_p_floor)
  ONLY when |z_k - 1| <= exponential_deadzone_z_tol AND
  R_k >= exponential_deadzone_r_min; p_k is left untouched everywhere else.
  Default false (no floor). Ignored unless
  pure_stochastic_state_eligible_exponential_probability is true.
  """
  pure_stochastic_state_exponential_deadzone_floor::Bool

  """
  Floor value for ablation B. Proposed test parameter (0.01), not a
  calibrated optimum. Ignored unless
  pure_stochastic_state_exponential_deadzone_floor is true.
  """
  pure_stochastic_state_exponential_deadzone_p_floor::Float64

  """
  |z_k - 1| tolerance defining the dead zone for ablation B. Proposed test
  parameter (0.1), not a calibrated optimum. Ignored unless
  pure_stochastic_state_exponential_deadzone_floor is true.
  """
  pure_stochastic_state_exponential_deadzone_z_tol::Float64

  """
  R_k lower bound defining the dead zone for ablation B (distinguishes
  actual slow KKT progress near z_k=1 from merely being close to the
  reference). Proposed test parameter (0.98), not a calibrated optimum.
  Ignored unless pure_stochastic_state_exponential_deadzone_floor is true.
  """
  pure_stochastic_state_exponential_deadzone_r_min::Float64

  """
  Adaptive branch-B movement threshold (per explicit request), frozen
  feedback-only controller only. Does NOT touch C1, suppression, the 5%
  release condition, p_high, p_low, restart destination, or branch A.
  When true, branch B's fixed movement_ratio <= 1.34338 condition is
  replaced with movement_ratio <= median(predictor_movement_ratio_history)
  (the R_k <= 3.78971 side of branch B is unchanged). The rolling history
  is updated on every valid checkpoint (including while predictor
  suppression is active) using bellman_predictor_adaptive_movement_window
  as a bounded window; the CURRENT checkpoint's own movement_ratio is
  never included in its own threshold (median computed before the push).
  Until bellman_predictor_adaptive_movement_min_samples observations exist,
  the original fixed threshold (1.34338) is used instead. Default false
  reproduces the frozen reference exactly.
  """
  bellman_predictor_adaptive_movement_threshold::Bool

  """
  Bounded window size for the rolling movement_ratio history above.
  Experimental choice (default 50), not a calibrated optimum. Ignored
  unless bellman_predictor_adaptive_movement_threshold is true.
  """
  bellman_predictor_adaptive_movement_window::Int64

  """
  Minimum history length before the adaptive median threshold replaces the
  fixed 1.34338 threshold; below this, the fixed threshold is used.
  Experimental choice (default 10), not a calibrated optimum. Ignored
  unless bellman_predictor_adaptive_movement_threshold is true.
  """
  bellman_predictor_adaptive_movement_min_samples::Int64
end




function construct_restart_parameters(
  restart_scheme::RestartScheme,
  restart_to_current_metric::RestartToCurrentMetric,
  restart_frequency_if_fixed::Int64,
  artificial_restart_threshold::Float64,
  sufficient_reduction_for_restart::Float64,
  necessary_reduction_for_restart::Float64,
  primal_weight_update_smoothing::Float64,
  use_approximate_localized_duality_gap::Bool,
  stochastic_restart_threshold::Float64,
  stochastic_restart_probability_high::Float64,
  stochastic_restart_probability_low::Float64,
  stochastic_restart_action::StochasticRestartAction,
  stochastic_restart_primal_residual_rel_tol::Float64,
  stochastic_restart_primal_residual_abs_tol::Float64,
  stochastic_restart_linesearch_gamma::Float64,
  stochastic_restart_linesearch_alpha_min::Float64,
  stochastic_restart_best_point_distance_threshold::Float64,
  stochastic_restart_use_best_point_gate::Bool,
  renewal_policy_mode::RenewalPolicyMode,
  renewal_p0::Float64,
  renewal_q::Float64,
  renewal_milestone_factor::Float64,
  renewal_N_window_size::Int64,
  renewal_R_window_size::Int64,
  renewal_min_samples::Int64,
  renewal_stagnation_lag_checks::Int64,
  disable_artificial_restart::Bool,
  renewal_merit_kind::RenewalMeritKind = RENEWAL_MERIT_STAGNATION_RATIO,
  renewal_min_epoch_length::Int64 = 1,
  renewal_disable_deterministic_trigger::Bool = false,
  renewal_min_relative_improvement::Float64 = 0.0,
  renewal_outlier_cap_multiple::Float64 = Inf,
  renewal_use_second_order_fit::Bool = false,
  renewal_require_dispersion_criterion::Bool = false,
  renewal_exclude_artificial_epochs::Bool = false,
  renewal_require_leave_one_out_robust::Bool = false,
  renewal_leave_one_out_min_ratio::Float64 = 0.5,
  renewal_p_floor::Float64 = 0.0,
  renewal_p_floor_distance_multiple::Float64 = 10.0,
  renewal_use_movement_probability_when_gated::Bool = false,
  renewal_bootstrap_via_movement_heuristic::Bool = false,
  renewal_bootstrap_max_restarts::Int64 = typemax(Int64),
  renewal_bootstrap_blend_alpha::Float64 = 0.0,
  renewal_bootstrap_dispersion_killswitch::Bool = false,
  renewal_bootstrap_ramp_length::Int64 = 0,
  renewal_bootstrap_require_progress_gate::Bool = false,
  renewal_bootstrap_fixed_probability::Float64 = 0.0,
  renewal_bootstrap_veto_first_restart::Bool = false,
  renewal_bootstrap_require_valid_s_start::Bool = false,
  pure_stochastic_state_use_ratio_gate::Bool = false,
  pure_stochastic_state_select_better_destination::Bool = false,
  pure_stochastic_state_random_interpolation_destination::Bool = false,
  ratio_gate_min_samples::Int64 = 2,
  pure_stochastic_state_bootstrap_use_fixed_probability::Bool = false,
  pure_stochastic_state_bootstrap_probability::Float64 = 0.5,
  pure_stochastic_state_emergency_fallback::Bool = false,
  pure_stochastic_state_emergency_trigger_ratio::Float64 = 100.0,
  pure_stochastic_state_eligible_use_movement_heuristic::Bool = false,
  pure_stochastic_state_emergency_use_random_destination::Bool = false,
  pure_stochastic_state_emergency_halve_p_high::Bool = false,
  pure_stochastic_state_eligible_continuous_probability::Bool = false,
  pure_stochastic_state_eligible_continuous_gamma::Float64 = 1.0,
  primal_weight_bound_multiple::Float64 = Inf,
  pure_stochastic_state_emergency_p_high_divisor::Float64 = 2.0,
  pure_stochastic_state_eligible_weight_drift_probability::Bool = false,
  pure_stochastic_state_emergency_reset_weight::Bool = true,
  pure_stochastic_state_fixed_law_validation::Bool = false,
  pure_stochastic_state_fixed_law_probability::Float64 = 0.0,
  renewal_stochastic_only_random_interpolation::Bool = false,
  renewal_always_random_interpolation::Bool = false,
  pure_stochastic_state_ramping_p_high::Bool = false,
  pure_stochastic_state_ramping_p_start::Float64 = 0.03,
  pure_stochastic_state_ramping_growth_factor::Float64 = 1.5,
  pure_stochastic_state_progress_gate_delta::Float64 = 0.0,
  pure_stochastic_state_absolute_eps_multiple_gate::Float64 = 0.0,
  pure_stochastic_state_absolute_gate_only::Bool = false,
  pure_stochastic_state_pML_ignore_restart_count::Bool = false,
  audit_checkpoint::Int64 = -1,
  audit_force_restart::Bool = false,
  bellman_predictor_restart_enabled::Bool = false,
  bellman_predictor_min_epoch_age::Int64 = 0,
  bellman_predictor_replaces_tau_gate::Bool = false,
  audit_freeze_after_checkpoint::Bool = true,
  bellman_predictor_addon_to_adaptive_normalized::Bool = false,
  bellman_predictor_union_with_tau_gate::Bool = false,
  bellman_predictor_feedback_controlled::Bool = false,
  bellman_predictor_feedback_improvement_threshold::Float64 = 0.05,
  pure_stochastic_state_fixed_tau::Float64 = -1.0,
  pure_stochastic_state_proximity_weighted_tau_gate::Bool = false,
  bellman_predictor_feedback_use_stagnation_filter::Bool = true,
  bellman_predictor_feedback_use_suppression::Bool = true,
  pure_stochastic_state_merit_variant::Int64 = 0,
  pure_stochastic_state_merit_tau_close::Float64 = Inf,
  pure_stochastic_state_merit_tau_far::Float64 = Inf,
  pure_stochastic_state_merit_p_low::Float64 = 0.00001,
  pure_stochastic_state_merit_close_multiple::Float64 = 10.0,
  bellman_predictor_trust_controller::Bool = false,
  bellman_predictor_trust_alpha::Float64 = 0.3,
  bellman_predictor_trust_horizon::Int64 = 5,
  pure_stochastic_state_avg_absolute_gate::Bool = false,
  pure_stochastic_state_avg_absolute_tau_multiple::Float64 = 10.0,
  bellman_predictor_trust_adaptive_horizon::Bool = false,
  bellman_predictor_trust_v3::Bool = false,
  bellman_predictor_trust_v3_warmup_episodes::Int64 = 3,
  bellman_predictor_trust_v3_quantile::Float64 = 0.75,
  bellman_predictor_trust_v3_window::Int64 = 5,
  pure_stochastic_state_ambient_trust::Bool = false,
  pure_stochastic_state_ambient_trust_alpha::Float64 = 0.3,
  pure_stochastic_state_ambient_trust_use_quantile_tau::Bool = false,
  pure_stochastic_state_ambient_trust_use_avg_score::Bool = false,
  pure_stochastic_state_eligible_exponential_probability::Bool = false,
  pure_stochastic_state_exponential_gamma::Float64 = 1.0,
  pure_stochastic_state_exponential_p_base::Float64 = 0.0,
  pure_stochastic_state_exponential_deadzone_floor::Bool = false,
  pure_stochastic_state_exponential_deadzone_p_floor::Float64 = 0.01,
  pure_stochastic_state_exponential_deadzone_z_tol::Float64 = 0.1,
  pure_stochastic_state_exponential_deadzone_r_min::Float64 = 0.98,
  bellman_predictor_adaptive_movement_threshold::Bool = false,
  bellman_predictor_adaptive_movement_window::Int64 = 50,
  bellman_predictor_adaptive_movement_min_samples::Int64 = 10,
)
  @assert restart_frequency_if_fixed > 1
  @assert 0.0 < artificial_restart_threshold <= 1.0
  @assert 0.0 <
          sufficient_reduction_for_restart <=
          necessary_reduction_for_restart <=
          1.0
  @assert 0.0 <= primal_weight_update_smoothing <= 1.0
  @assert stochastic_restart_threshold >= 0.0
  @assert 0.0 <= stochastic_restart_probability_low <= 1.0
  @assert 0.0 <= stochastic_restart_probability_high <= 1.0
  @assert stochastic_restart_probability_low <= stochastic_restart_probability_high
  @assert stochastic_restart_primal_residual_rel_tol >= 0.0
  @assert stochastic_restart_primal_residual_abs_tol >= 0.0
  @assert 0.0 < stochastic_restart_linesearch_gamma < 1.0
  @assert 0.0 < stochastic_restart_linesearch_alpha_min <= 1.0
  @assert stochastic_restart_best_point_distance_threshold >= 0.0
  @assert 0.0 <= renewal_p0 <= 1.0
  @assert 0.0 < renewal_q < 1.0
  @assert renewal_milestone_factor > 1.0
  @assert renewal_N_window_size >= 2
  @assert renewal_R_window_size >= 2
  @assert renewal_min_samples >= 2
  @assert renewal_stagnation_lag_checks >= 1
  @assert ratio_gate_min_samples >= 2
  @assert 0.0 <= pure_stochastic_state_bootstrap_probability <= 1.0
  @assert pure_stochastic_state_emergency_trigger_ratio > 1.0
  @assert primal_weight_bound_multiple > 1.0

  return RestartParameters(
    restart_scheme,
    restart_to_current_metric,
    restart_frequency_if_fixed,
    artificial_restart_threshold,
    sufficient_reduction_for_restart,
    necessary_reduction_for_restart,
    primal_weight_update_smoothing,
    use_approximate_localized_duality_gap,
    stochastic_restart_threshold,
    stochastic_restart_probability_high,
    stochastic_restart_probability_low,
    stochastic_restart_action,
    stochastic_restart_primal_residual_rel_tol,
    stochastic_restart_primal_residual_abs_tol,
    stochastic_restart_linesearch_gamma,
    stochastic_restart_linesearch_alpha_min,
    stochastic_restart_best_point_distance_threshold,
    stochastic_restart_use_best_point_gate,
    renewal_policy_mode,
    renewal_p0,
    renewal_q,
    renewal_milestone_factor,
    renewal_N_window_size,
    renewal_R_window_size,
    renewal_min_samples,
    renewal_stagnation_lag_checks,
    renewal_merit_kind,
    renewal_min_epoch_length,
    disable_artificial_restart,
    renewal_disable_deterministic_trigger,
    renewal_min_relative_improvement,
    renewal_outlier_cap_multiple,
    renewal_use_second_order_fit,
    renewal_require_dispersion_criterion,
    renewal_exclude_artificial_epochs,
    renewal_require_leave_one_out_robust,
    renewal_leave_one_out_min_ratio,
    renewal_p_floor,
    renewal_p_floor_distance_multiple,
    renewal_use_movement_probability_when_gated,
    renewal_bootstrap_via_movement_heuristic,
    renewal_bootstrap_max_restarts,
    renewal_bootstrap_blend_alpha,
    renewal_bootstrap_dispersion_killswitch,
    renewal_bootstrap_ramp_length,
    renewal_bootstrap_require_progress_gate,
    renewal_bootstrap_fixed_probability,
    renewal_bootstrap_veto_first_restart,
    renewal_bootstrap_require_valid_s_start,
    pure_stochastic_state_use_ratio_gate,
    pure_stochastic_state_select_better_destination,
    pure_stochastic_state_random_interpolation_destination,
    ratio_gate_min_samples,
    pure_stochastic_state_bootstrap_use_fixed_probability,
    pure_stochastic_state_bootstrap_probability,
    pure_stochastic_state_emergency_fallback,
    pure_stochastic_state_emergency_trigger_ratio,
    pure_stochastic_state_eligible_use_movement_heuristic,
    pure_stochastic_state_emergency_use_random_destination,
    pure_stochastic_state_emergency_halve_p_high,
    pure_stochastic_state_eligible_continuous_probability,
    pure_stochastic_state_eligible_continuous_gamma,
    primal_weight_bound_multiple,
    pure_stochastic_state_emergency_p_high_divisor,
    pure_stochastic_state_eligible_weight_drift_probability,
    pure_stochastic_state_emergency_reset_weight,
    pure_stochastic_state_fixed_law_validation,
    pure_stochastic_state_fixed_law_probability,
    renewal_stochastic_only_random_interpolation,
    renewal_always_random_interpolation,
    pure_stochastic_state_ramping_p_high,
    pure_stochastic_state_ramping_p_start,
    pure_stochastic_state_ramping_growth_factor,
    pure_stochastic_state_progress_gate_delta,
    pure_stochastic_state_absolute_eps_multiple_gate,
    pure_stochastic_state_absolute_gate_only,
    pure_stochastic_state_pML_ignore_restart_count,
    audit_checkpoint,
    audit_force_restart,
    audit_freeze_after_checkpoint,
    bellman_predictor_restart_enabled,
    bellman_predictor_min_epoch_age,
    bellman_predictor_replaces_tau_gate,
    bellman_predictor_addon_to_adaptive_normalized,
    bellman_predictor_union_with_tau_gate,
    bellman_predictor_feedback_controlled,
    bellman_predictor_feedback_improvement_threshold,
    pure_stochastic_state_fixed_tau,
    pure_stochastic_state_proximity_weighted_tau_gate,
    bellman_predictor_feedback_use_stagnation_filter,
    bellman_predictor_feedback_use_suppression,
    pure_stochastic_state_merit_variant,
    pure_stochastic_state_merit_tau_close,
    pure_stochastic_state_merit_tau_far,
    pure_stochastic_state_merit_p_low,
    pure_stochastic_state_merit_close_multiple,
    bellman_predictor_trust_controller,
    bellman_predictor_trust_alpha,
    bellman_predictor_trust_horizon,
    pure_stochastic_state_avg_absolute_gate,
    pure_stochastic_state_avg_absolute_tau_multiple,
    bellman_predictor_trust_adaptive_horizon,
    bellman_predictor_trust_v3,
    bellman_predictor_trust_v3_warmup_episodes,
    bellman_predictor_trust_v3_quantile,
    bellman_predictor_trust_v3_window,
    pure_stochastic_state_ambient_trust,
    pure_stochastic_state_ambient_trust_alpha,
    pure_stochastic_state_ambient_trust_use_quantile_tau,
    pure_stochastic_state_ambient_trust_use_avg_score,
    pure_stochastic_state_eligible_exponential_probability,
    pure_stochastic_state_exponential_gamma,
    pure_stochastic_state_exponential_p_base,
    pure_stochastic_state_exponential_deadzone_floor,
    pure_stochastic_state_exponential_deadzone_p_floor,
    pure_stochastic_state_exponential_deadzone_z_tol,
    pure_stochastic_state_exponential_deadzone_r_min,
    bellman_predictor_adaptive_movement_threshold,
    bellman_predictor_adaptive_movement_window,
    bellman_predictor_adaptive_movement_min_samples,
  )
end



function update_performance_profile_stats!(
  perf_stats::PerformanceProfileStats,
  iteration_stats::IterationStats,
)
  if isempty(iteration_stats.convergence_information)
    return
  end
  
  ci = iteration_stats.convergence_information[1]
  gap = ci.relative_optimality_gap
  iter = iteration_stats.iteration_number
  t = iteration_stats.cumulative_time_sec

    if iter == 0
    return
  end

  for i in eachindex(perf_stats.gap_targets)
      target = perf_stats.gap_targets[i]
      if perf_stats.first_iteration_to_target[i] == -1 &&
        ci.relative_l2_primal_residual <= target &&
        ci.relative_l2_dual_residual <= target &&
        ci.relative_optimality_gap <= target
        
        perf_stats.first_iteration_to_target[i] = iter
        perf_stats.first_time_to_target[i] = t
        Printf.@printf("Target %.2e reached at iteration %d and time %.2e \n", 
        target, iter, t)
      end
  end
end


function restart_score(
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  step_size::Float64,
  primal_weight::Float64,
)
  stats = evaluate_unscaled_iteration_stats(
    scaled_problem,
    qp_cache,
    termination_criteria,
    true,
    primal_solution,
    dual_solution,
    1,
    0.0,
    0.0,
    termination_criteria.eps_optimal_absolute,
    termination_criteria.eps_optimal_relative,
    step_size,
    primal_weight,
    POINT_TYPE_CURRENT_ITERATE,
  )

  ci = stats.convergence_information[1]
  return ci.relative_l2_primal_residual +
         ci.relative_l2_dual_residual +
         ci.relative_optimality_gap
end

"""
Diagnostic-only richer companion to restart_score: returns the componentwise
breakdown (raw and relative residuals, objectives, gap) instead of just the
summed score, plus primal/dual iterate norms and finiteness flags. Used only
when an event sink is active (e.g. PURE_STOCHASTIC_STATE's failure-diagnosis
instrumentation) -- never called on the default/production path, so it adds
no cost when unused.
"""
function restart_score_diagnostics(
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  step_size::Float64,
  primal_weight::Float64,
)
  stats = evaluate_unscaled_iteration_stats(
    scaled_problem, qp_cache, termination_criteria, true,
    primal_solution, dual_solution, 1, 0.0, 0.0,
    termination_criteria.eps_optimal_absolute, termination_criteria.eps_optimal_relative,
    step_size, primal_weight, POINT_TYPE_CURRENT_ITERATE,
  )
  ci = stats.convergence_information[1]
  return (
    raw_primal_residual = ci.l2_primal_residual,
    raw_dual_residual = ci.l2_dual_residual,
    rel_primal_residual = ci.relative_l2_primal_residual,
    rel_dual_residual = ci.relative_l2_dual_residual,
    rel_gap = ci.relative_optimality_gap,
    primal_objective = ci.primal_objective,
    dual_objective = ci.dual_objective,
    primal_norm = norm(primal_solution, 2),
    dual_norm = norm(dual_solution, 2),
    primal_finite = all(isfinite, primal_solution),
    dual_finite = all(isfinite, dual_solution),
  )
end


function update_best_restart_point!(
  last_restart_info::RestartInfo,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  current_score::Float64,
  verbosity::Int64;
  step_size::Union{Nothing,Float64} = nothing,
  primal_weight::Union{Nothing,Float64} = nothing,
)

  if isfinite(current_score) && current_score < last_restart_info.best_score
    last_restart_info.best_score = current_score
    last_restart_info.best_primal_solution .= current_primal_solution
    last_restart_info.best_dual_solution .= current_dual_solution
    if step_size !== nothing
      last_restart_info.best_step_size = step_size
    end
    if primal_weight !== nothing
      last_restart_info.best_primal_weight = primal_weight
    end
    if verbosity >= 4
      Printf.@printf(
        "  Best primal and dual solution updated with a score =  %.2e\n",
        current_score,
      )
    end
  end
end

function distance_to_best_restart_point(
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  last_restart_info::RestartInfo,
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
)
  return sqrt(
    weighted_norm(
      current_primal_solution - last_restart_info.best_primal_solution,
      primal_norm_params,
    )^2 +
    weighted_norm(
      current_dual_solution - last_restart_info.best_dual_solution,
      dual_norm_params,
    )^2,
  )
end

"""
Computes a cheap merit function for stochastic restart based on iterate changes.
This quantity is inexpensive to evaluate and does not require knowing the
optimizer or computing the objective value.
"""
function compute_restart_merit(
  current_primal_solution::AbstractVector{Float64},
  previous_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  previous_dual_solution::AbstractVector{Float64},
)
  return norm(current_primal_solution - previous_primal_solution) +
        norm(current_dual_solution - previous_dual_solution)
end


function weighted_restart_merit(
  current_primal_solution::AbstractVector{Float64},
  previous_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  previous_dual_solution::AbstractVector{Float64},
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
)
  delta_primal = current_primal_solution - previous_primal_solution
  delta_dual = current_dual_solution - previous_dual_solution
  primal_size   = length(current_primal_solution)
  dual_size     = length(current_dual_solution)
  return sqrt(
    weighted_norm(delta_primal, primal_norm_params)^2  +
    weighted_norm(delta_dual, dual_norm_params)^2 
  )
end

"""
Normalizes a raw primal-dual displacement merit by the current iterate's own
scale: m_k = displacement / (1 + ||z_k||_omega). This is the reduced progress
state R_k of the paper's renewal/threshold analysis (Section 6), used by
`should_do_stochastic_restart` to implement the two-level policy of Theorem 2 /
Corollary 4.
"""
function normalize_restart_merit(
  displacement_merit::Float64,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
)
  current_norm = sqrt(
    weighted_norm(current_primal_solution, primal_norm_params)^2 +
    weighted_norm(current_dual_solution, dual_norm_params)^2,
  )
  return displacement_merit / (1.0 + current_norm)
end

function normalized_stochastic_merit!(
  last_restart_info::RestartInfo,
  merit_value::Float64,
)
  merit_floor = 1e-12

  # Initialize M_initial only once, using the first positive merit value.
  if last_restart_info.stochastic_initial_merit <= merit_floor &&
     merit_value > merit_floor
    last_restart_info.stochastic_initial_merit = merit_value
  end

  # If not initialized yet, return raw merit.
  if last_restart_info.stochastic_initial_merit <= merit_floor
    return merit_value
  end

  return merit_value / last_restart_info.stochastic_initial_merit
end


function initialize_stochastic_initial_merit!(
  last_restart_info::RestartInfo,
  raw_merit::Float64,
)
  merit_floor = 1e-16

  if last_restart_info.stochastic_initial_merit <= merit_floor &&
     raw_merit > merit_floor
    last_restart_info.stochastic_initial_merit = raw_merit
  end

  return last_restart_info.stochastic_initial_merit
end

function opt_restart_merit(
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  last_restart_info::RestartInfo,
)
  delta_primal  = current_primal_solution - last_restart_info.primal_solution
  delta_dual    = current_dual_solution - last_restart_info.dual_solution
  primal_size   = length(current_primal_solution)
  dual_size     = length(current_dual_solution) 
  return sqrt(
    weighted_norm(delta_primal, primal_norm_params)^2 /primal_size +
    weighted_norm(delta_dual, dual_norm_params)^2 /dual_size 
  )
end


function new_restart_merit(
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  step_size::Float64,
  primal_weight::Float64,
  point_type::PointType,
)
  stats = evaluate_unscaled_iteration_stats(
    scaled_problem,
    qp_cache,
    termination_criteria,
    true,
    primal_solution,
    dual_solution,
    1,
    0.0,
    0.0,
    termination_criteria.eps_optimal_absolute,
    termination_criteria.eps_optimal_relative,
    step_size,
    primal_weight,
    point_type,
  )

  ci = stats.convergence_information[1]

  return max(
    ci.relative_l2_primal_residual,
    ci.relative_l2_dual_residual,
    ci.relative_optimality_gap,
  )
end


"""
Samples a primal restart point uniformly over the variable bounds.
If a variable has non-finite bounds, fall back to the current value.
"""
function sample_uniform_primal_restart!(
  primal_solution::AbstractVector{Float64},
  problem::QuadraticProgrammingProblem,
  fallback_primal_solution::AbstractVector{Float64},
)
  for i in eachindex(primal_solution)
    lb = problem.variable_lower_bound[i]
    ub = problem.variable_upper_bound[i]

    if isfinite(lb) && isfinite(ub) && lb <= ub
      primal_solution[i] = rand() * (ub - lb) + lb
    else
      primal_solution[i] = fallback_primal_solution[i]
    end
  end
end

"""
Computes the l2 norm of the primal residual b - A x.
"""
function primal_residual_norm(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector{Float64},
)
  return norm(compute_dual_gradient(problem, primal_solution))
end

"""
Computes the same unscaled L2 primal residual that is shown in the iteration
statistics table.
"""
function unscaled_l2_primal_residual(
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  step_size::Float64,
  primal_weight::Float64,
)
  stats = evaluate_unscaled_iteration_stats(
    scaled_problem,
    qp_cache,
    termination_criteria,
    true,   # record_iteration_stats
    primal_solution,
    dual_solution,
    1,      # dummy iteration index
    0.0,    # dummy time
    0.0,    # dummy kkt count
    termination_criteria.eps_optimal_absolute,
    termination_criteria.eps_optimal_relative,
    step_size,
    primal_weight,
    POINT_TYPE_CURRENT_ITERATE,
  )

  return stats.convergence_information[1].l2_primal_residual
end

"""
Computes the same unscaled L2 dual residual that is shown in the iteration
statistics table.
"""
function unscaled_l2_dual_residual(
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
  step_size::Float64,
  primal_weight::Float64,
)
  stats = evaluate_unscaled_iteration_stats(
    scaled_problem,
    qp_cache,
    termination_criteria,
    true,   # record_iteration_stats
    primal_solution,
    dual_solution,
    1,      # dummy iteration index
    0.0,    # dummy time
    0.0,    # dummy kkt count
    termination_criteria.eps_optimal_absolute,
    termination_criteria.eps_optimal_relative,
    step_size,
    primal_weight,
    POINT_TYPE_CURRENT_ITERATE,
  )

  return stats.convergence_information[1].l2_dual_residual
end

"""
Forms the convex combination (1 - alpha) * current + alpha * sampled.
"""
function convex_combination!(
  output::AbstractVector{Float64},
  current_point::AbstractVector{Float64},
  sampled_point::AbstractVector{Float64},
  alpha::Float64,
)
  @assert 0.0 <= alpha <= 1.0
  output .= (1-alpha)*current_point + alpha*sampled_point
end



function affine_combination!(
  output::AbstractVector{Float64},
  base_point::AbstractVector{Float64},
  sampled_point::AbstractVector{Float64},
  alpha::Float64,
)
  output .= base_point .+ alpha .* (sampled_point .- base_point)
end

#To test

function new_test_candidate!(
  restart_primal_solution::AbstractVector{Float64},
  base_primal_solution::AbstractVector{Float64},
  base_dual_solution::AbstractVector{Float64},
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  step_size::Float64,
  primal_weight::Float64,
  restart_params::RestartParameters,
)
  problem = scaled_problem.scaled_qp

  sampled_primal = copy(base_primal_solution)
  candidate_primal = similar(base_primal_solution)

  sample_uniform_primal_restart!(
    sampled_primal,
    problem,
    base_primal_solution,
  )

  base_residual_norm = unscaled_l2_primal_residual(
    scaled_problem,
    qp_cache,
    termination_criteria,
    base_primal_solution,
    base_dual_solution,
    step_size,
    primal_weight,
  )
  original_qp = scaled_problem.original_qp

    
  #Unscaled problem: 
  direction = sampled_primal - base_primal_solution
  orig_direc  = direction ./ scaled_problem.variable_rescaling
  x_base_orig = base_primal_solution ./ scaled_problem.variable_rescaling 
  kd_origin   = original_qp.constraint_matrix *  orig_direc
  kd_ori_norm = dot(kd_origin, kd_origin)
  pres_orig   = original_qp.right_hand_side - original_qp.constraint_matrix * x_base_orig
  
  if kd_ori_norm == 0.0
    restart_primal_solution .= base_primal_solution
    return false, 0.0, base_residual_norm, base_residual_norm
  end
  
  alpha = dot(pres_orig, kd_origin) / kd_ori_norm 

  affine_combination!(
    candidate_primal,
    base_primal_solution,
    sampled_primal,
    alpha,
  )
  project_primal!(candidate_primal, problem)

  #candidate_residual = compute_primal_residual(problem, candidate_primal)
  #candidate_residual = compute_dual_gradient(problem, candidate_primal)
  #candidate_residual_norm = norm(candidate_residual)
  candidate_residual_norm = unscaled_l2_primal_residual(
    scaled_problem,
    qp_cache,
    termination_criteria,
    candidate_primal,
    base_dual_solution,
    step_size,
    primal_weight,
  )

  ratio = candidate_residual_norm / max(base_residual_norm, eps())
  if (ratio > 1.05) 
    restart_primal_solution .= base_primal_solution
    return false, 0.0, base_residual_norm, base_residual_norm
  end

  restart_primal_solution .= candidate_primal
  return true, alpha, base_residual_norm, candidate_residual_norm
end


"""
Attempts a damped uniform primal restart using a multiplicative line search
on alpha.

A random primal point is sampled uniformly over the bounds. Starting from
alpha = 1.0, we test convex combinations between the current primal point and
the sampled point. If the primal residual norm stays within tolerance, the
candidate is accepted. Otherwise alpha is shrunk by multiplying by gamma.

Returns a tuple:
- accepted::Bool
- accepted_alpha::Float64

On success, current_primal_solution is overwritten with the accepted point.
On failure, current_primal_solution is left unchanged.
"""

"""
Attempts a damped uniform primal restart using a multiplicative line search
on alpha, but accepts/rejects using the same unscaled L2 primal residual
metric as the iteration statistics table.
"""
function try_damped_uniform_primal_restart!(
  restart_primal_solution::AbstractVector{Float64},
  base_primal_solution::AbstractVector{Float64},
  base_dual_solution::AbstractVector{Float64},
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  step_size::Float64,
  primal_weight::Float64,
  restart_params::RestartParameters,
)
  problem = scaled_problem.scaled_qp

  sampled_primal = copy(base_primal_solution)
  candidate_primal = similar(base_primal_solution)

  sample_uniform_primal_restart!(
    sampled_primal,
    problem,
    base_primal_solution,
  )

  base_residual = unscaled_l2_primal_residual(
    scaled_problem,
    qp_cache,
    termination_criteria,
    base_primal_solution,
    base_dual_solution,
    step_size,
    primal_weight,
  )

  allowed_residual =
    (1.0 + restart_params.stochastic_restart_primal_residual_rel_tol) *
    base_residual +
    restart_params.stochastic_restart_primal_residual_abs_tol

  # Raw scaled residual vector r_base = b - A x_base.
  primal_residual = compute_dual_gradient(problem, base_primal_solution)

  direction = sampled_primal - base_primal_solution
  k_diff = problem.constraint_matrix * direction
  k_diff_norm_sq = dot(k_diff, k_diff)

  if k_diff_norm_sq == 0.0
    restart_primal_solution .= base_primal_solution
    return false, 0.0, base_residual, base_residual
  end

  alpha = dot(primal_residual, k_diff) / k_diff_norm_sq

  # If alpha is negative, the sampled direction is not useful.
  if alpha <= 0.0
    restart_primal_solution .= base_primal_solution
    return false, alpha, base_residual, base_residual
  end

  # Keep the candidate between the base point and the sampled point.
  alpha = min(alpha, 1.0)

  convex_combination!(
    candidate_primal,
    base_primal_solution,
    sampled_primal,
    alpha,
  )
  project_primal!(candidate_primal, problem)
  
  candidate_residual = unscaled_l2_primal_residual(
    scaled_problem,
    qp_cache,
    termination_criteria,
    candidate_primal,
    base_dual_solution,
    step_size,
    primal_weight,
  )
  if candidate_residual <= allowed_residual
    restart_primal_solution .= candidate_primal
    return true, alpha, base_residual, candidate_residual
  end

  restart_primal_solution .= base_primal_solution
  return false, 0.0, base_residual, base_residual
end

function compute_localized_duality_gaps(
  problem::QuadraticProgrammingProblem,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  avg_primal_solution::Vector{Float64},
  avg_dual_solution::Vector{Float64},
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  last_restart_info::RestartInfo,
  use_approximate_localized_duality_gap::Bool,
) 

# Compute bar{r}_i
  distance_traveled_by_average = sqrt(
    weighted_norm(
      avg_primal_solution - last_restart_info.primal_solution,
      primal_norm_params,
    )^2 +
    weighted_norm(
      avg_dual_solution - last_restart_info.dual_solution,
      dual_norm_params,
    )^2,
  )
  # Compute Delta_{bar{r}_i}(bar{w}_{i+1})
  localized_duality_gap_at_average = compute_localized_duality_gap(
    problem,
    avg_primal_solution,
    avg_dual_solution,
    primal_norm_params,
    dual_norm_params,
    distance_traveled_by_average,
    EUCLIDEAN_NORM,
    use_approximate_localized_duality_gap,
  )

  # Compute hat{r}_i
  distance_traveled_by_current = sqrt(
    weighted_norm(
      current_primal_solution - last_restart_info.primal_solution,
      primal_norm_params,
    )^2 +
    weighted_norm(
      current_dual_solution - last_restart_info.dual_solution,
      dual_norm_params,
    )^2,
  )
  # Compute Delta_{hat{r}_i}(hat{w}_{i+1})
  localized_duality_gap_at_current = compute_localized_duality_gap(
    problem,
    current_primal_solution,
    current_dual_solution,
    primal_norm_params,
    dual_norm_params,
    distance_traveled_by_current,
    EUCLIDEAN_NORM,
    use_approximate_localized_duality_gap,
  )

  return (
    gap_at_average = localized_duality_gap_at_average,
    distance_traveled_by_average = distance_traveled_by_average,
    gap_at_current = localized_duality_gap_at_current,
    distance_traveled_by_current = distance_traveled_by_current,
  )
end

# TODO: This should reference the paper when it is done.

"""
Given that a restart was triggered, this function decides if we should restart
to the average or the current iterate.

The general idea is that mirror-prox/pdhg guarrantee:

Delta_{bar{r}_i}(bar{w}_{i+1}) / bar{r}_i^2 <= C / T_i

where i indicates the restart period, bar{r}_i is the distance traveled by the
average iterates across this current restart period, bar{w}_{i+1} is the
iterates averaged across the restart period, T_i is the number of iterations
across the restart period, C is an unknown constant, and Delta_r(w) is the local
duality gap for radius r at the point w. Therefore, we pick the
current iterate hat{w}_{i+1} if

Delta_{hat{r}_i}(hat{w}_{i+1}) / hat{r}_i^2 <
  Delta_{bar{r}_i}(bar{w}_{i+1}) / bar{r}_i^2.

where hat{r}_i is the distance traveled by the current iterate across the
restart period. This choice guarantees that

Delta_{r_i}(w_{i+1}) / r_i^2 <= Delta_{bar{r}_i}(bar{w}_{i+1}) / bar{r}_i^2
                             <= C / T_i

where w_{i+1} = bar{w}_{i+1} and r_i = bar{r}_i if we choose the average
and w_{i+1} = hat{w}_{i+1} and r_i = hat{r}_i if we choose the current
iterate. In other words, this choice guarantees that you do as least as well as
choosing the average in terms of this metric of progress.

"""
function should_reset_to_average(
  current::OptimalObjectiveBoundResult,
  distance_traveled_by_current::Float64,
  average::OptimalObjectiveBoundResult,
  distance_traveled_by_average::Float64,
  restart_to_current_metric::RestartToCurrentMetric,
)
  current_normalized_gap = get_gap(current) / distance_traveled_by_current
  average_normalized_gap = get_gap(average) / distance_traveled_by_average
  if restart_to_current_metric == GAP_OVER_DISTANCE_SQUARED
    return current_normalized_gap / distance_traveled_by_current >=
           average_normalized_gap / distance_traveled_by_average
  elseif restart_to_current_metric == GAP_OVER_DISTANCE
    return current_normalized_gap >= average_normalized_gap
  else
    return true # reset to average
  end
end

"""
Computes the normalized-duality-gap reduction ratio that ADAPTIVE_NORMALIZED
bases its restart decision on: the candidate point's localized duality gap
(normalized by distance traveled since the last restart) divided by the same
quantity evaluated at the last restart point. Values below 1 mean the
candidate's normalized gap has shrunk relative to the last restart point.

No longer reused by RENEWAL_STOCHASTIC_THRESHOLD (Section 6) -- it was
originally, via R_k := 1/compute_gap_reduction_ratio(...), but that
degenerates on a long unrestarted run (see the RestartScheme docstring)
and was replaced by the lag-w_c stagnation ratio in
renewal_stagnation_ratio!. Only ADAPTIVE_NORMALIZED uses this function now.
"""
function compute_gap_reduction_ratio(
  problem::QuadraticProgrammingProblem,
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  candidate_localized_gap::OptimalObjectiveBoundResult,
  candidate_distance_traveled::Float64,
  last_restart_info::RestartInfo,
  use_approximate_localized_duality_gap::Bool,
  primal_weight::Float64,
)
  lri = last_restart_info
  distance_traveled_last_restart = sqrt(
    lri.primal_distance_moved_last_restart_period^2 * primal_weight +
    lri.dual_distance_moved_last_restart_period^2 / primal_weight,
  )
  # TODO: Cache this after primal weight is updated
  last_restart = compute_localized_duality_gap(
    problem,
    lri.primal_solution,
    lri.dual_solution,
    primal_norm_params,
    dual_norm_params,
    distance_traveled_last_restart,
    EUCLIDEAN_NORM,
    use_approximate_localized_duality_gap,
  )
  normalized_candidate_gap =
    get_gap(candidate_localized_gap) / candidate_distance_traveled
  normalized_last_restart_gap =
    get_gap(last_restart) / distance_traveled_last_restart
  return normalized_candidate_gap / normalized_last_restart_gap
end

function should_do_adaptive_restart_normalized_duality_gap(
  problem::QuadraticProgrammingProblem,
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  candidate_localized_gap::OptimalObjectiveBoundResult,
  candidate_distance_traveled::Float64,
  restart_params::RestartParameters,
  last_restart_info::RestartInfo,
  use_approximate_localized_duality_gap::Bool,
  primal_weight::Float64,
)
  lri = last_restart_info
  do_restart = false
  gap_reduction_ratio = compute_gap_reduction_ratio(
    problem,
    primal_norm_params,
    dual_norm_params,
    candidate_localized_gap,
    candidate_distance_traveled,
    last_restart_info,
    use_approximate_localized_duality_gap,
    primal_weight,
  )
  if gap_reduction_ratio < restart_params.necessary_reduction_for_restart
    if gap_reduction_ratio < restart_params.sufficient_reduction_for_restart
      do_restart = true
    elseif gap_reduction_ratio > lri.gap_reduction_ratio_last_trial
      # Last time we evaluated the results were better.
      do_restart = true
    end
  end
  lri.gap_reduction_ratio_last_trial = gap_reduction_ratio

  return do_restart
end

# -----------------------------------------------------------------------
# RENEWAL_STOCHASTIC_THRESHOLD: the frozen final method. Standard PDHG,
# unchanged, plus r_k = p_k * 1{R_k > tau_k}, calibrated online with zero
# additional PDHG solves. See RestartScheme and RenewalPolicyMode
# docstrings for what this implements and why.
# -----------------------------------------------------------------------

"""
phi_hat(p) = mean((1-p)^N_i) over the current local hitting-time window.
"""
function renewal_phi_hat(p::Float64, Ns::AbstractVector{Float64})
  return Statistics.mean((1.0 - p) .^ Ns)
end

"""
The exact renewal-formula estimate T_hat(p) = (1-p)(1-phi_hat(p)) / (p phi_hat(p))
for p > 0; T_hat(0) := mean(N_i) (the p -> 0 limit).
"""
function renewal_T_hat(p::Float64, Ns::AbstractVector{Float64})
  if p <= 0.0
    return Statistics.mean(Ns)
  end
  phi = renewal_phi_hat(p, Ns)
  phi <= 0.0 && return Inf
  return (1.0 - p) * (1.0 - phi) / (p * phi)
end

"""
argmin_p T_hat(p) over `p_grid`. Factored out of fit_p_renew so the same
search can be reused for the leave-one-out robustness check.
"""
function renewal_argmin_T(
  Ns::AbstractVector{Float64},
  p_grid::AbstractVector{Float64},
)
  best_p = p_grid[1]
  best_T = Inf
  for p in p_grid
    T = renewal_T_hat(p, Ns)
    if T < best_T
      best_T = T
      best_p = p
    end
  end
  return best_p, best_T
end

"""
p_renew = argmin_p T_hat(p) over a small, inexpensive 1-D grid that
explicitly includes p=0 as a candidate. Including 0 lets "don't restart"
win outright when the data doesn't favor restarting, in place of a separate
dispersion-criterion branch.

`min_relative_improvement` (default 0.0, i.e. the original unregularized
argmin) requires the best p>0 candidate to beat T_hat(0) by at least this
fraction before it is accepted; otherwise p=0 is kept. This exists because
with the small online samples available in practice (M ~ 10-30 N_hat draws
per solve), the raw plug-in argmin is sensitive to a single unlucky/lucky
sample and can select a spurious nonzero p from noise alone -- exactly the
failure mode observed on binkar10_1/eilB101, where a small nonzero p_renew
triggered premature restarts that did not pay off. Requiring a real margin
trades some sensitivity (fewer instances get nonzero p_renew) for
precision (less chance that a nonzero p_renew is noise-driven).

`require_dispersion_criterion` (default false), when true, additionally
requires Corollary 3's exact dispersion criterion -- Var(N) > E[N]^2 -
E[N], equivalently CV(N)^2 > 1 - 1/E[N] -- to hold on the sample before any
nonzero p is accepted; otherwise p=0 regardless of what the grid search
finds. This is a cheap, closed-form, two-moment (mean/variance) check,
independent of the full nonlinear grid search that made fit_p_renew
sensitive to a single small N_hat sample on eilB101 (see
fit_p_renew_second_order's docstring for why): the criterion itself is not
sensitive to which single sample happens to be smallest the way the
(1-p)^N-weighted argmin is, since mean/variance treat all samples
symmetrically. Unlike fit_p_renew_second_order (which also failed to find
the real signal on 30n20b8, a known false negative of the *local* p=0+
slope test), this only uses the criterion as a gate on top of the exact
grid-search magnitude -- it does not replace the magnitude estimate
itself, so a genuine but non-local improvement the criterion's own local
slope would miss can still be found by the grid search, as long as the
sample also happens to satisfy the (global, not just local) variance
inequality.
"""
function fit_p_renew(
  Ns::AbstractVector{Float64};
  p_grid::AbstractVector{Float64} = vcat(0.0, exp10.(range(-3.0, -0.05, length = 40))),
  min_relative_improvement::Float64 = 0.0,
  require_dispersion_criterion::Bool = false,
  require_leave_one_out_robust::Bool = false,
  leave_one_out_min_ratio::Float64 = 0.5,
)
  if require_dispersion_criterion
    m = Statistics.mean(Ns)
    sigma2 = Statistics.var(Ns; corrected = true)
    if !(sigma2 > m^2 - m)
      return 0.0
    end
  end
  best_p, best_T = renewal_argmin_T(Ns, p_grid)
  if best_p > 0.0 && min_relative_improvement > 0.0
    T0 = renewal_T_hat(0.0, Ns)
    if !(best_T < (1.0 - min_relative_improvement) * T0)
      return 0.0
    end
  end
  if best_p > 0.0 && require_leave_one_out_robust && length(Ns) >= 3
    # Reject a nonzero p* driven by a single sample: recompute the argmin
    # with each sample removed in turn, and require the worst-case
    # (smallest) resulting p* to retain at least leave_one_out_min_ratio
    # of the full-data p*. Diagnosed directly on eilB101 vs 30n20b8: on
    # eilB101, removing the one smallest N_hat collapses p* from 0.078 to
    # 0.001 (1.3% of the original) -- a single-point-driven, fragile
    # minimum; on 30n20b8's actual final sliding window, removing any
    # single sample left p* completely unchanged at 0.001 -- a robust,
    # structural minimum. See record_restart_event!/fit_p_renew_second_
    # order's docstrings for the broader context this fix responds to.
    worst_p_loo = Inf
    for j in eachindex(Ns)
      Ns_minus_j = vcat(Ns[1:j-1], Ns[j+1:end])
      p_loo, _ = renewal_argmin_T(Ns_minus_j, p_grid)
      worst_p_loo = min(worst_p_loo, p_loo)
    end
    if worst_p_loo < leave_one_out_min_ratio * best_p
      return 0.0
    end
  end
  return best_p
end

"""
Second-order (in p) local estimate of the optimal restart probability,
derived by extending Corollary 3's proof one Taylor order further (using
the sample's third central moment in addition to mean and variance):

  T_p ~= m + p*L + p^2*Q + o(p^2), where
  L = (m^2 - m - sigma^2) / 2         (Corollary 3's dT_p/dp|_{p=0} slope)
  Q = (2/3)*m^3 - m^2 + m/3 - sigma^2/2 + mu3/6,  mu3 = E[(N-m)^3]

This quadratic has an interior minimum p* = -L/(2Q) only when L < 0 (the
Corollary 3 criterion favors restarting) AND Q > 0 (the parabola opens
upward, i.e. the quadratic term itself does not already contradict the
local benefit implied by L); returns 0.0 otherwise, and also whenever the
resulting p* falls outside (0, 1] (the quadratic expansion is a *local*
(small-p) approximation -- it is only trustworthy near 0, so anything it
suggests near the boundary should not be trusted, hence the p* <= 1 check
rather than clamping to 1).

This is intentionally NOT combined with fit_p_renew's grid search (see
RestartParameters.renewal_use_second_order_fit) so the two can be compared
directly: this one needs only mean/variance/third-moment (3 summary
statistics), independent of the (1-p)^N-weighted nonlinear argmin that
made fit_p_renew sensitive to a single small N_hat sample on eilB101 --
but it pulls in the third central moment, itself a noisier quantity than
variance on the small samples (~10-30) available in practice, so it is not
obviously more robust; that tradeoff is exactly what this is for testing.
"""
function fit_p_renew_second_order(Ns::AbstractVector{Float64})
  m = Statistics.mean(Ns)
  sigma2 = Statistics.var(Ns; corrected = true)
  mu3 = Statistics.mean((Ns .- m) .^ 3)
  L = 0.5 * (m^2 - m - sigma2)
  # Q = (m^3 - m)/6 + mu3/6 - m*sigma2/2, derived from phi(p) = 1 - m*p +
  # A*p^2 - B*p^3 + o(p^3) with B = (1/6)E[N(N-1)(N-2)], substituted into
  # T_p = (1-p)(1-phi)/(p*phi) and expanded to O(p^2). (Corrected: an
  # earlier version of this coefficient had an algebra error.)
  Q = (m^3 - m) / 6.0 + mu3 / 6.0 - m * sigma2 / 2.0
  if L >= 0.0 || Q <= 0.0
    return 0.0
  end
  p_star = -L / (2.0 * Q)
  if !isfinite(p_star) || p_star <= 0.0 || p_star > 1.0
    return 0.0
  end
  return p_star
end

"""
Empirical quantile at level q (linear-index, no interpolation -- the sample
sizes here are small enough that this is adequate and cheap).
"""
function renewal_empirical_quantile(xs::Vector{Float64}, q::Float64)
  isempty(xs) && return Inf
  q_clamped = clamp(q, 0.0, 1.0)
  sorted_xs = sort(xs)
  n = length(sorted_xs)
  idx = clamp(ceil(Int, q_clamped * n), 1, n)
  return sorted_xs[idx]
end

"""
Ambient-urgency controller (per explicit request): starts with the fixed
tau while R_window has fewer than ratio_gate_min_samples entries (same
bootstrap length C1 itself uses), then switches to the empirical quantile
of R_window (same quantile machinery C1's own tau_k uses) once enough
history exists -- letting the urgency controller self-calibrate per
instance instead of committing to one untuned fixed value for the whole
solve. Only meaningful when pure_stochastic_state_ambient_trust is true.
"""
function ambient_urgency_tau(restart_params::RestartParameters, renewal_state::RenewalCalibrationState)
  if restart_params.pure_stochastic_state_ambient_trust_use_quantile_tau &&
     length(renewal_state.R_window) >= restart_params.ratio_gate_min_samples
    return renewal_empirical_quantile(renewal_state.R_window, restart_params.renewal_q)
  else
    return restart_params.pure_stochastic_state_fixed_tau
  end
end

"""
Per explicit request (R_k = s_avg, not a ratio): analogue of
ambient_urgency_tau for the avg-score urgency mode, drawing its quantile
from ambient_s_avg_window instead of the ratio-scaled R_window.
"""
function ambient_urgency_tau_avg(restart_params::RestartParameters, renewal_state::RenewalCalibrationState)
  if restart_params.pure_stochastic_state_ambient_trust_use_quantile_tau &&
     length(renewal_state.ambient_s_avg_window) >= restart_params.ratio_gate_min_samples
    return renewal_empirical_quantile(renewal_state.ambient_s_avg_window, restart_params.renewal_q)
  else
    return restart_params.pure_stochastic_state_fixed_tau
  end
end

"""
R_k = s_k / s_{k-w_c}: the current-iterate KKT score now, divided by the
same score `lag_checks` restart-checks ago. Bounded, well-defined the
moment `lag_checks` checks have occurred, and cannot blow up the way the
earlier distance-normalized gap ratio did, since both numerator and
denominator are ordinary positive convergence scores (never a quantity
that both the candidate and its normalizer independently drive to 0 at
different rates). R_k near or above 1 means no real improvement over the
lookback window -- the intended "restart-worthy" signal.

Returns `NaN` during the warmup period (fewer than `lag_checks` prior
checks observed), which callers already treat as "not yet informative"
via the existing `isfinite` guard in `update_renewal_calibration!` and the
`R_k > tau_k` comparison in `renewal_restart_decision` (NaN compares false
either way). Mutates `state.s_lag_history` in place.
"""
function renewal_stagnation_ratio!(
  state::RenewalCalibrationState,
  s_k::Float64,
  lag_checks::Int64,
)
  R_k =
    length(state.s_lag_history) >= lag_checks ?
    s_k / (state.s_lag_history[1] + 1e-12) : NaN
  push!(state.s_lag_history, s_k)
  if length(state.s_lag_history) > lag_checks
    popfirst!(state.s_lag_history)
  end
  return R_k
end

"""
movement_ratio = M_k / M_{k-w_c}: the raw displacement-merit now, divided
by the same quantity `lag_checks` restart-checks ago. Mirrors
`renewal_stagnation_ratio!` exactly, but for M_k instead of s_k -- a
separate lag buffer (`state.m_lag_history`) since the two series are
tracked at the same cadence but are otherwise independent signals.
Only used by the Bellman-predictor addition (bellman_predictor_restart_enabled).
Returns NaN during warmup, same convention as renewal_stagnation_ratio!.
"""
function renewal_movement_ratio!(
  state::RenewalCalibrationState,
  m_k::Float64,
  lag_checks::Int64,
)
  movement_ratio =
    length(state.m_lag_history) >= lag_checks ?
    m_k / (state.m_lag_history[1] + 1e-12) : NaN
  push!(state.m_lag_history, m_k)
  if length(state.m_lag_history) > lag_checks
    popfirst!(state.m_lag_history)
  end
  return movement_ratio
end

"""
Pushes R_k into the (H-sized) R_window used only for tau_k's empirical
quantile. Unchanged cadence and semantics from before: called every check,
independent of whether/why a restart fires. A non-finite R_k (e.g. the
stagnation ratio's warmup NaN) is excluded, not clamped -- once enough
non-finite values accumulate the q-th empirical quantile itself becomes
non-finite and R_k > tau_k could never fire again for the rest of the
solve; excluding costs nothing since a non-finite sample carries no
information for the quantile estimate either way.
"""
function update_R_window!(state::RenewalCalibrationState, R_k::Float64, R_window_size::Int64)
  if isfinite(R_k)
    push!(state.R_window, R_k)
    if length(state.R_window) > R_window_size
      popfirst!(state.R_window)
    end
  end
  return
end

"""
Online projected hitting-time proxy for one restart epoch (length L,
current-iterate KKT score s_start at the start and s_cur at the end),
extrapolated to the target tolerance epsilon under a local geometric
(linear) convergence-rate assumption -- the same regime PDLP/PDHG is proven
to converge in under sharpness. If s_cur = s_start * r^L for the epoch's
realized rate r, N_hat solves s_start * r^N_hat = epsilon:

    N_hat = L * log(s_start / epsilon) / log(s_start / s_cur)

This is deliberately a single extrapolated quantity, not L plus a separate
"remaining" term, and is NOT rescaled by epsilon / s_cur -- both would
double-count or misapply the rate already embedded in the log ratio.

Returns `(N_hat, censored)`. An epoch is censored (no finite estimate
returned) whenever s_cur >= s_start (no net improvement, no well-defined
positive rate to extrapolate) OR L < L_min: for a short epoch, a tiny
amount of iteration-to-iteration score noise dominates the observed rate,
and dividing by the resulting near-zero-to-small log(s_start/s_cur)
amplifies that noise into wildly unreliable N_hat values (observed
directly: the same instance producing estimates from 16 to 87,801).
Requiring L >= L_min widens the same "do not fabricate an estimate we do
not trust" principle to cover this second failure mode, rather than
inventing a new heuristic; inventing a finite N_hat from a 2-3-iteration
epoch would silently fabricate data just as surely as inventing one from a
non-improving epoch would.

Called this an "online projected hitting-time proxy" deliberately, not an
exact i.i.d. sample of Theorem 1's N: it is a model-based estimate from a
single (possibly restart-interrupted) epoch, not a genuine restart-free
solve to epsilon. See the RestartScheme docstring for how this differs
from, and improves on, treating raw restart length as if it were N (which
is provably biased low -- exactly the ell = min(N, G) quantity in Theorem
1's own proof, not N itself).
"""
function renewal_projected_hitting_time(
  s_start::Float64,
  s_cur::Float64,
  L::Int64,
  epsilon::Float64,
  L_min::Int64,
)
  if s_cur >= s_start || L < L_min
    return NaN, true
  end
  N_hat = L * log(s_start / epsilon) / log(s_start / s_cur)
  return N_hat, false
end

"""
Records one restart event (any trigger: stochastic, deterministic, or
artificial) into the online renewal calibration state, replacing the
earlier milestone-based N_i collection. Computes the projected hitting-time
proxy N_hat for the epoch that just ended (from `state.s_at_last_restart`/
`iteration_at_last_restart` to `s_cur`/`iteration_now`), pushes it into the
M-sized N_window if not censored, refits p_renew -- ONLY when a new valid
N_hat is added, never every check -- then resets the epoch-start reference
to the current restart point for the next epoch. Mutates `state` in place;
no PDHG solves are performed.

Returns a NamedTuple of the raw per-event quantities (L, s_start, s_cur,
N_hat, censored) for optional external logging/diagnostics.
"""
function record_restart_event!(
  state::RenewalCalibrationState,
  s_cur::Float64,
  iteration_now::Int64,
  epsilon::Float64,
  N_window_size::Int64,
  min_samples::Int64,
  L_min::Int64,
  min_relative_improvement::Float64 = 0.0,
  outlier_cap_multiple::Float64 = Inf,
  is_artificial::Bool = false,
  exclude_artificial_epochs::Bool = false,
  use_second_order_fit::Bool = false,
  require_dispersion_criterion::Bool = false,
  require_leave_one_out_robust::Bool = false,
  leave_one_out_min_ratio::Float64 = 0.5,
)
  if state.n_restart_events == 0
    # First restart of the solve: establish the epoch-start reference,
    # no N_hat yet (there is no prior restart to measure an epoch from).
    s_start = state.s_at_last_restart
    L = iteration_now - state.iteration_at_last_restart
    state.s_at_last_restart = s_cur
    state.iteration_at_last_restart = iteration_now
    state.n_restart_events = 1
    return (L = L, s_start = s_start, s_cur = s_cur, N_hat = NaN, censored = true)
  end

  s_start = state.s_at_last_restart
  L = iteration_now - state.iteration_at_last_restart
  N_hat, censored = renewal_projected_hitting_time(s_start, s_cur, L, epsilon, L_min)
  # An epoch ending in an artificial-safety-net restart is excluded from
  # calibration when requested: such restarts fire on a crude "hasn't
  # restarted in a while" rule, not on genuine convergence-driven timing,
  # so the resulting N_hat does not reflect the renewal-time distribution
  # under the real restart policy -- exactly the source of both eilB101's
  # anomalously tiny (12.234) and anomalously huge (16946) early samples,
  # which came from the same rapid-fire artificial-restart warmup phase
  # (iterations 1-160, before ADAPTIVE_NORMALIZED's own trigger or the
  # stochastic decision ever fires). Treated identically to any other
  # censored epoch (short L, or no improvement).
  if exclude_artificial_epochs && is_artificial
    censored = true
  end

  if censored
    state.n_censored_events += 1
  else
    # Winsorize against the running median before the sample enters the
    # fitting window: a single early/warmup-phase epoch (little progress
    # yet, primal weight and step size not settled) can produce an N_hat
    # extrapolation many times larger than the rest of the sample and, on
    # its own, convince fit_p_renew that this instance has strong
    # dispersion (Corollary 3's CV^2 criterion) when the other samples show
    # nothing of the kind -- observed directly on eilB101, where one
    # early N_hat=16946 (25x the median of the other 9 samples) drove a
    # confidently-wrong nonzero p_renew that a plain confidence margin
    # could not catch, because the raw estimate was not borderline, just
    # outlier-driven. Capping trades a little sensitivity to genuine
    # extreme-tail instances for robustness to this one bad sample. The
    # event log still reports the raw (uncapped) N_hat for diagnostics.
    N_hat_for_fit = N_hat
    if isfinite(outlier_cap_multiple) && length(state.N_window) >= 3
      cap = outlier_cap_multiple * Statistics.median(state.N_window)
      N_hat_for_fit = min(N_hat, cap)
    end
    push!(state.N_window, N_hat_for_fit)
    if length(state.N_window) > N_window_size
      popfirst!(state.N_window)
    end
    if length(state.N_window) >= min_samples
      state.p_renew = if use_second_order_fit
        fit_p_renew_second_order(state.N_window)
      else
        fit_p_renew(
          state.N_window;
          min_relative_improvement = min_relative_improvement,
          require_dispersion_criterion = require_dispersion_criterion,
          require_leave_one_out_robust = require_leave_one_out_robust,
          leave_one_out_min_ratio = leave_one_out_min_ratio,
        )
      end
    end
  end

  state.s_at_last_restart = s_cur
  state.iteration_at_last_restart = iteration_now
  state.n_restart_events += 1
  return (L = L, s_start = s_start, s_cur = s_cur, N_hat = N_hat, censored = censored)
end

"""
p_k: p0 until `min_samples` local hitting-time samples exist, then p_renew.
"""
function current_p_k(state::RenewalCalibrationState, p0::Float64, min_samples::Int64)
  return length(state.N_window) < min_samples ? p0 : state.p_renew
end

"""
tau_k: the fixed-quantile-q empirical quantile of the online R_k sample.
"""
function current_tau_k(state::RenewalCalibrationState, q::Float64)
  return renewal_empirical_quantile(state.R_window, q)
end

"""
Records one restart check's realized p_k, tau_k (tau_k may be `nothing` for
RENEWAL_CONSTANT, which does not use a threshold) into the cheap running
statistics used for end-of-solve logging.
"""
function record_renewal_check!(
  state::RenewalCalibrationState,
  p_k::Float64,
  tau_k::Union{Float64,Nothing},
  above_threshold::Bool,
)
  state.n_checks_total += 1
  if above_threshold
    state.n_checks_above_threshold += 1
  end
  state.p_k_min = min(state.p_k_min, p_k)
  state.p_k_max = max(state.p_k_max, p_k)
  state.p_k_sum += p_k
  state.p_k_count += 1
  if tau_k !== nothing
    state.tau_k_min = min(state.tau_k_min, tau_k)
    state.tau_k_max = max(state.tau_k_max, tau_k)
    state.tau_k_sum += tau_k
    state.tau_k_count += 1
  end
  return
end

"""
Decides whether to restart under the given RenewalPolicyMode, given the
current reduced state R_k and calibration state, and records the realized
p_k/tau_k for logging. See RenewalPolicyMode for the three variants'
definitions. Returns a Bool.
"""
function renewal_restart_decision(
  R_k::Float64,
  state::RenewalCalibrationState,
  restart_params::RestartParameters,
  s_k::Float64 = Inf,
  epsilon::Float64 = 0.0,
  movement_heuristic_merit::Float64 = 0.0,
  restart_length::Int64 = 0,
  restart_count::Int64 = 0,
)
  policy_mode = restart_params.renewal_policy_mode

  if policy_mode == RENEWAL_CONSTANT
    # Ablation only: r_k = p_k unconditionally, ignoring R_k.
    p_k = current_p_k(state, restart_params.renewal_p0, restart_params.renewal_min_samples)
    record_renewal_check!(state, p_k, nothing, false)
    return rand() < p_k
  elseif policy_mode == RENEWAL_DETERMINISTIC_THRESHOLD
    # Ablation only, kept from an earlier iteration: p and tau coupled
    # through p_renew (p_high = 1, tau = the (1-p_renew) quantile).
    if length(state.R_window) < 2
      return false
    end
    tau = renewal_empirical_quantile(state.R_window, 1.0 - state.p_renew)
    above = R_k > tau
    record_renewal_check!(state, state.p_renew, tau, above)
    return above
  else # RENEWAL_THRESHOLD: the frozen final method.
    # Three-way, mutually-exclusive p_k selection (NOT an independent
    # hazard added on top of the renewal decision -- see RestartParameters.
    # renewal_p_floor's docstring for why an additive floor was rejected):
    #   p_k = p_renew           if the renewal gate is active (R_k > tau_k)
    #         0                 else if s_k <= renewal_p_floor_distance_multiple*epsilon
    #         renewal_p_floor   otherwise (fallback exploration hazard)
    # The convergence guard only ever gates the FALLBACK floor -- it never
    # overrides an already-active renewal-gate decision. This is what
    # guarantees renewal_p_floor=0.0 is bit-identical to the pre-floor
    # method (p_k = above ? p_renew : 0.0) regardless of s_k, which matters
    # for renewal_p_floor=0.0 to serve as a clean reference point in an
    # ablation grid -- an earlier version checked the convergence guard
    # first, which could zero out a nonzero p_renew near the target even
    # at renewal_p_floor=0.0.
    p_k_renewal = current_p_k(state, restart_params.renewal_p0, restart_params.renewal_min_samples)
    if length(state.R_window) < 2
      # Matches the pre-floor code's early hard return exactly: no rand()
      # call at all yet (not even for the floor) during this bootstrap
      # phase, before there are even 2 R_window samples to judge
      # eligibility from. This is not just a stylistic match -- consuming
      # an extra rand() here shifts every subsequent draw's position in
      # the global RNG stream for the rest of the solve, which changes
      # which later stochastic-restart checks succeed even when this
      # check itself was always going to be ineligible. An earlier version
      # of this function fell through to the floor/rand() call here
      # instead, and that alone (not the floor firing, which it never
      # did) was enough to flip 30n20b8 seed 1 from a confirmed 0.870 win
      # to a 1.026 loss purely via this stream-alignment shift.
      record_renewal_check!(state, p_k_renewal, nothing, false)
      return false
    end
    tau_k = current_tau_k(state, restart_params.renewal_q)
    above = R_k > tau_k
    record_renewal_check!(state, p_k_renewal, tau_k, above)

    near_convergence = s_k <= restart_params.renewal_p_floor_distance_multiple * epsilon
    p_k = if above
      state.last_decision_branch = :renewal_gate
      if restart_params.renewal_use_movement_probability_when_gated
        # "Filter then amplify": use the guard-filtered p_k_renewal (i.e.
        # whatever renewal_require_leave_one_out_robust / outlier_cap /
        # min_relative_improvement / dispersion_criterion already decided
        # about the CURRENT calibration's trustworthiness) purely as a
        # trust gate -- if it is 0 (guards reject, or bootstrap not yet
        # satisfied), do not act, exactly as without this flag. Only when
        # p_k_renewal is positive (guards currently trust a real signal) do
        # we replace ITS MAGNITUDE with the movement heuristic's
        # deterministic, no-fit-required probability formula, on the
        # hypothesis (tested standalone: amplifies wins AND losses
        # indiscriminately) that a decisive magnitude is only safe to apply
        # once a trust filter has already screened out noise-driven false
        # positives.
        if p_k_renewal > 0.0
          stochastic_restart_decision(
            movement_heuristic_merit,
            restart_length,
            restart_count;
            p_max = restart_params.stochastic_restart_probability_high,
          ).probability
        else
          0.0
        end
      else
        p_k_renewal
      end
    elseif near_convergence
      state.last_decision_branch = :near_convergence
      0.0
    else
      state.last_decision_branch = :floor
      restart_params.renewal_p_floor
    end
    return rand() < p_k
  end
end

# TODO: Consider adding ideas from the heuristic restart strategy
# into the theoretical strategies to make them work better.
function should_do_localized_adaptive_restart(
  candidate_localized_gap::OptimalObjectiveBoundResult,
  candidate_restart_length::Int64,
  restart_params::RestartParameters,
  last_restart_info::RestartInfo,
)
  do_restart = false

  lri = last_restart_info
  if candidate_localized_gap == nothing ||
     lri.last_restart_localized_duality_gap == nothing
    return true
  end

  new_potential = get_gap(candidate_localized_gap) / candidate_restart_length
  old_potential =
    get_gap(lri.last_restart_localized_duality_gap) / lri.last_restart_length
  if new_potential / old_potential <
     restart_params.necessary_reduction_for_restart
    do_restart = true
  end

  return do_restart
end


function should_do_distance_based_adaptive_restart(
  candidate_localized_gap::OptimalObjectiveBoundResult,
  candidate_distance_traveled::Float64,
  candidate_restart_length::Int64,
  restart_params::RestartParameters,
  last_restart_info::RestartInfo,
  primal_weight::Float64,
)
  do_restart = false

  lri = last_restart_info

  distance_traveled = candidate_distance_traveled
  distance_traveled_last_restart = sqrt(
    lri.primal_distance_moved_last_restart_period^2 * primal_weight +
    lri.dual_distance_moved_last_restart_period^2 / primal_weight,
  )
  new_potential = distance_traveled / candidate_restart_length
  old_potential = distance_traveled_last_restart / lri.last_restart_length
  if new_potential / old_potential <
     restart_params.necessary_reduction_for_restart
    do_restart = true
  end

  return do_restart
end

"""
Decides whether to trigger a stochastic restart based on a thresholded merit
function. If the merit is above the threshold, use the high restart
probability; otherwise use the low restart probability.
"""
function should_do_stochastic_restart(
  merit_value::Float64,
  restart_params::RestartParameters,
)
  restart_probability =
    merit_value > restart_params.stochastic_restart_threshold ?
    restart_params.stochastic_restart_probability_high :
    restart_params.stochastic_restart_probability_low

  return rand() <= restart_probability
end

"""
Variant of `should_do_stochastic_restart` that additionally applies the
optional best-point gate: if the current iterate is within
`stochastic_restart_best_point_distance_threshold` of the best point seen so
far, the low restart probability is used regardless of the merit.
"""
function should_do_stochastic_restart(
  merit_value::Float64,
  distance_to_best::Float64,
  restart_params::RestartParameters,
  verbosity::Int64,
)
  restart_probability =
    merit_value > restart_params.stochastic_restart_threshold ?
    restart_params.stochastic_restart_probability_high :
    restart_params.stochastic_restart_probability_low

  if restart_params.stochastic_restart_use_best_point_gate &&
   distance_to_best <= restart_params.stochastic_restart_best_point_distance_threshold
    
    restart_probability = restart_params.stochastic_restart_probability_low
    if verbosity >= 4
      Printf.@printf(
        "  Stochastic restart probability decreased to %.2e\n",
        restart_probability,
      )
    end
  end

  return rand() <= restart_probability, restart_probability
end

function sm_do_stochastic_restart(
  merit_value::Float64,
  initial_merit::Float64,
  restart_length::Int64,
  theta::Float64 = 0.003,
  p_max::Float64 = 0.05,
  tau::Float64 = 2000.0,
)
  M = max(merit_value, 0.0)
  M0 = max(initial_merit, 1e-16)
  L = max(Float64(restart_length), 0.0)

  lambda = 0.6

  merit_factor = M
  phi_M = 1.0 - exp(-merit_factor)

  tau_eff = tau * (1.0 + phi_M)
  length_factor = L / (L + tau_eff)

  restart_probability =
    1.0 - exp(-lambda * phi_M * length_factor)

  do_restart = rand() <= restart_probability

  return do_restart, restart_probability, phi_M, length_factor, tau_eff
end


## This is the main restart decision (it has better results)

"""
Pure probability computation for the movement heuristic (no rand() call --
side-effect-free, safe to call multiple times or discard the result without
disturbing the RNG stream). Factored out of stochastic_restart_decision so
callers that only need the probability (e.g. the bootstrap blend, which
combines it with p_renew_estimate before drawing once) don't pay for or
consume an extra, unused random draw.
"""
function stochastic_restart_probability(
  merit::Real,
  restart_length::Integer,
  restart_count::Integer;
  p_max::Float64 = 0.07,
  base_length::Float64 = 200.0,
)
  M = max(Float64(merit), 0.0)
  L = max(Float64(restart_length), 0.0)
  r = max(Int(restart_count), 0)

  # Ensures the maximum probability is p_max.
  c = -log1p(-p_max)

  # Raw merit mapped into [0, 1].
  # More accurate than 1 - exp(-M) when M is very small.
  merit_factor = -expm1(-M)

  # 1000, 2000, 4000, 8000, ...
  effective_length = (sqrt(M)*base_length) * exp2(Float64(r*0.6))

  # Restart-length safety gate.
  length_factor = L / (L + effective_length)

  activation =
    length_factor *
    (
      merit_factor +
      (1.0 - merit_factor) * length_factor
    )

  restart_probability = max(-expm1(-c * activation), 0.0003)

  return (
    probability = restart_probability,
    merit_factor = merit_factor,
    length_factor = length_factor,
    effective_length = effective_length,
    activation = activation,
  )
end

function stochastic_restart_decision(
  merit::Real,
  restart_length::Integer,
  restart_count::Integer;
  p_max::Float64 = 0.07,
  base_length::Float64 = 200.0,
)
  p = stochastic_restart_probability(merit, restart_length, restart_count; p_max = p_max, base_length = base_length)
  do_restart = rand() < p.probability
  return (
    do_restart = do_restart,
    probability = p.probability,
    merit_factor = p.merit_factor,
    length_factor = p.length_factor,
    effective_length = p.effective_length,
    activation = p.activation,
  )
end


"""
  run_restart_scheme(problem, solution_weighted_avg, current_primal_solution,
    current_dual_solution, last_restart_quality, verbosity, restart_params)

This function decides whether to restart and performs the restart.
If it does restart then it updates the solution_weighted_avg,
current_primal_solution, current_dual_solution, and last_restart_quality
accordingly.

# Inputs
- `problem::QuadraticProgrammingProblem`
- `solution_weighted_avg::SolutionWeightedAverage`: If there is a restart then
   this struct will be reset to the restart point.
- `current_primal_solution::AbstractVector`: If there is a restart then this
   vector might be set to the avg_primal_solution. However, it could remain
   unchanged, if the algorithm thinks the current iterate is better than the
   averaged iterate.
- `current_dual_solution::AbstractVector`: If there is a restart then this
   vector might be set to the avg_dual_solution. However, it could remain
   unchanged, if the algorithm thinks the current iterate is better than the
   averaged iterate.
- `last_restart_info::RestartInfo`: Information stored about the last
   restart point.
- `iterations_completed::Int64`: The number of successful iterations completed
   by the algoirthm (i.e., where the step is accepted).
- `primal_norm_params::AbstractVector{Float64}`: The weights of the weighted l2
   norm used to measure distance in the primal and compute steps.
- `dual_norm_params::AbstractVector{Float64}`: The weights of the weighted l2
   norm used to measure distance in the dual and compute steps.
- `primal_weight::Float64`: The current value of the primal weight.
- `verbosity::Int64`: The output level.
- `restart_params::RestartParameters`: Parameters for making restart decisions.

# Output
A RestartChoice enum which tells us if a restart was performed. See the
the definition of RestartChoice for more details.
"""
function run_restart_scheme(
  scaled_problem::ScaledQpProblem,
  qp_cache,
  termination_criteria,
  solution_weighted_avg::SolutionWeightedAverage,
  current_primal_solution::AbstractVector,
  current_dual_solution::AbstractVector,
  previous_primal_solution::AbstractVector,
  previous_dual_solution::AbstractVector,
  last_restart_info::RestartInfo,
  iterations_completed::Int64,
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  step_size::Float64,
  primal_weight::Float64,
  verbosity::Int64,
  restart_params::RestartParameters,
  renewal_event_sink::Union{Nothing,Vector} = nothing,
  pure_stochastic_state_event_sink::Union{Nothing,Vector} = nothing,
  fixed_law_finite_support::Union{Nothing,Vector} = nothing,
  restart_state_sink::Union{Nothing,Vector} = nothing,
)

  problem = scaled_problem.scaled_qp

  # TODO: Add options for the purposes of benchmarking, e.g., use the
  # last iterate instead of the average, or average across all iterates.
  if solution_weighted_avg.sum_primal_solutions_count > 0 &&
     solution_weighted_avg.sum_dual_solutions_count > 0
    avg_primal_solution, avg_dual_solution =
      compute_average(solution_weighted_avg)
  else
    return RESTART_CHOICE_NO_RESTART
  end

  restart_length = solution_weighted_avg.sum_primal_solutions_count
  artificial_restart = false
  do_restart = false
  movement_restart_fired = false
  # Always defined (not just inside the RENEWAL_STOCHASTIC_THRESHOLD
  # decision branch, which is skipped entirely when the artificial trigger
  # already fired do_restart=true) so the restart-action block below can
  # safely read them for trigger-type logging regardless of which path
  # actually caused this restart.
  stochastic_do_restart = false
  deterministic_do_restart = false

  if restart_params.restart_scheme == STOCHASTIC_RESTART

    
    current_score = restart_score(
      scaled_problem,
      qp_cache,
      termination_criteria,
      current_primal_solution,
      current_dual_solution,
      step_size,
      primal_weight,
    )
    distance_to_best = distance_to_best_restart_point(
      current_primal_solution,
      current_dual_solution,
      last_restart_info,
      primal_norm_params,
      dual_norm_params,
    )
    
    update_best_restart_point!(
      last_restart_info,
      current_primal_solution,
      current_dual_solution,
      current_score,
      verbosity, 
    )

    # Progress merit m_k = ||z_k - z_{k-1}||_omega / (1 + ||z_k||_omega): the
    # normalized primal-dual displacement used as the reduced state in the
    # paper's renewal/threshold analysis (Section 6). This is the only merit
    # computation used by the default stochastic-restart policy; the older
    # merit variants (compute_restart_merit, new_restart_merit,
    # opt_restart_merit, normalized_stochastic_merit!) and the corresponding
    # decision heuristics (stochastic_restart_decision, sm_do_stochastic_restart)
    # are retained above for ablation purposes but are not on this path.
    displacement_merit = weighted_restart_merit(
      current_primal_solution,
      previous_primal_solution,
      current_dual_solution,
      previous_dual_solution,
      primal_norm_params,
      dual_norm_params,
    )

    progress_merit = normalize_restart_merit(
      displacement_merit,
      current_primal_solution,
      current_dual_solution,
      primal_norm_params,
      dual_norm_params,
    )

    restart_count_used = last_restart_info.stochastic_restart_count

    # Two-level threshold policy of Theorem 2 / Corollary 4:
    # p_k = p_high if m_k > tau_merit, else p_low (fixed to 0 by default).
    do_restart = should_do_stochastic_restart(progress_merit, restart_params)

    if !do_restart
      return RESTART_CHOICE_NO_RESTART
    end

    if verbosity >= 2
      Printf.@printf(
        "Stochastic restart triggered | merit=%.2e | tau=%.2e | restart_len=%d | r=%d\n",
        progress_merit,
        restart_params.stochastic_restart_threshold,
        restart_length,
        restart_count_used,
      )
    end

    if restart_params.stochastic_restart_action == STOCHASTIC_RESET_MOMENTUM
      current_primal_solution .= avg_primal_solution
      current_dual_solution   .= avg_dual_solution
      reset_solution_weighted_average(solution_weighted_avg)

      update_last_restart_info(
        last_restart_info,
        current_primal_solution,
        current_dual_solution,
        current_primal_solution,
        current_dual_solution,
        primal_norm_params,
        dual_norm_params,
        primal_weight,
        nothing,
        restart_length,
      )
      last_restart_info.stochastic_restart_count += 1

      return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
    elseif restart_params.stochastic_restart_action ==
           STOCHASTIC_UNIFORM_PRIMAL_BOUNDS
      # Sample primal uniformly over bounds and reset dual to zero.
      old_primal_solution = copy(current_primal_solution)

      sample_uniform_primal_restart!(
        current_primal_solution,
        problem,
        old_primal_solution,
      )
      fill!(current_dual_solution, 0.0)
      project_primal!(current_primal_solution, problem)
      project_dual!(current_dual_solution, problem)

      reset_solution_weighted_average(solution_weighted_avg)

      update_last_restart_info(
        last_restart_info,
        current_primal_solution,
        current_dual_solution,
        current_primal_solution,
        current_dual_solution,
        primal_norm_params,
        dual_norm_params,
        primal_weight,
        nothing,
        restart_length,
      )

      return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
      
    elseif restart_params.stochastic_restart_action == STOCHASTIC_NEW
    
      proposed_primal_solution = copy(avg_primal_solution)
  
      accepted_restart, accepted_alpha, base_residual, new_residual =
      new_test_candidate!(
        proposed_primal_solution,
        avg_primal_solution,
        avg_dual_solution,
        scaled_problem,
        qp_cache,
        termination_criteria,
        step_size,
        primal_weight,
        restart_params,
      )

      old_dual_residual = unscaled_l2_dual_residual(scaled_problem, 
        qp_cache, 
        termination_criteria, 
        avg_primal_solution, 
        avg_dual_solution, 
        step_size, 
        primal_weight
      )


      if (!accepted_restart)
        current_primal_solution .= avg_primal_solution
        current_dual_solution   .= avg_dual_solution
        project_primal!(current_primal_solution, problem)
        project_dual!(current_dual_solution, problem)
        
        if verbosity >= 2
          Printf.@printf(
            " Restart not accepted -> Fallback to average\n"
          )
        end
      else
        current_primal_solution .= proposed_primal_solution
        primal_residual = compute_dual_gradient(
          scaled_problem.scaled_qp, 
          current_primal_solution
        ) 
        
        #rd  = compute_primal_gradient(problem, current_primal_solution, avg_dual_solution)
        
        #gamma = 1.0 - dot(rd, problem.constraint_matrix' * primal_residual)/ 
        #(step_size * primal_weight * 
        #dot(problem.constraint_matrix'* primal_residual,
        #problem.constraint_matrix'* primal_residual))
        #New update for y
        gamma = 0.85
        #y_tilde = copy(avg_dual_solution)

        #y_tilde .= avg_dual_solution .+ step_size * primal_weight .* primal_residual 
        #current_dual_solution .=  gamma * avg_dual_solution .+ (1.0 - gamma) * y_tilde
        
        current_dual_solution   .= avg_dual_solution
        project_dual!(current_dual_solution, problem)

        new_dual_residual= unscaled_l2_dual_residual(
          scaled_problem, 
          qp_cache, 
          termination_criteria, 
          current_primal_solution, 
          current_dual_solution, 
          step_size, 
          primal_weight
        )

        if verbosity >= 2
          Printf.@printf(
            "  New restart accepted with alpha %.2e | primal residual %.2e -> %.2e\n",
            accepted_alpha,
            base_residual,
            new_residual,
          )
          Printf.@printf(
            "  New Dual variable gamma %.2e | dual residual %.2e -> %.2e\n",
            gamma,
            old_dual_residual,
            new_dual_residual,
          )
        end
      end
    
      reset_solution_weighted_average(solution_weighted_avg)
    
      update_last_restart_info(
        last_restart_info,
        current_primal_solution,
        current_dual_solution,
        avg_primal_solution,
        avg_dual_solution,
        primal_norm_params,
        dual_norm_params,
        primal_weight,
        nothing,
        restart_length,
      )
      
      last_restart_info.stochastic_restart_count += 1

      return accepted_restart ? RESTART_CHOICE_WEIGHTED_AVERAGE_RESET :
                                RESTART_CHOICE_RESTART_TO_AVERAGE

    elseif restart_params.stochastic_restart_action ==
      STOCHASTIC_DAMPED_UNIFORM_PRIMAL_BOUNDS
      
      proposed_primal_solution = copy(avg_primal_solution)
      accepted_restart, accepted_alpha, base_residual, accepted_residual =
      try_damped_uniform_primal_restart!(
        proposed_primal_solution,
        avg_primal_solution,
        avg_dual_solution,
        scaled_problem,
        qp_cache,
        termination_criteria,
        step_size,
        primal_weight,
        restart_params,
      )

      if !accepted_restart
        current_primal_solution .= avg_primal_solution
        current_dual_solution .= avg_dual_solution
        
        reset_solution_weighted_average(solution_weighted_avg)
        update_last_restart_info(
          last_restart_info,
          current_primal_solution,
          current_dual_solution,
          avg_primal_solution,
          avg_dual_solution,
          primal_norm_params,
          dual_norm_params,
          primal_weight,
          nothing,
          restart_length,
        )
        if verbosity >= 2
          Printf.@printf(
            "  Damped restart rejected; fallback to average. Base primal residual %.2e\n",
            base_residual,
          )
        end
        return RESTART_CHOICE_RESTART_TO_AVERAGE
      end
      
      current_primal_solution .= proposed_primal_solution
      current_dual_solution .= avg_dual_solution
      #fill!(current_dual_solution, 0.0)
      project_primal!(current_primal_solution, problem)
      project_dual!(current_dual_solution, problem)

      if verbosity >= 2
        Printf.@printf(
          "  Damped uniform restart accepted with alpha %.2e | primal residual %.2e -> %.2e\n",
          accepted_alpha,
          base_residual,
          accepted_residual,
        )
      end

      reset_solution_weighted_average(solution_weighted_avg)

      update_last_restart_info(
        last_restart_info,
        current_primal_solution,
        current_dual_solution,
        current_primal_solution,
        current_dual_solution,
        primal_norm_params,
        dual_norm_params,
        primal_weight,
        nothing,
        restart_length,
      )

      return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET 
    else
      error("Unknown stochastic restart action")
    end
  end

  if restart_params.restart_scheme == MOVEMENT_HEURISTIC
    displacement_merit = weighted_restart_merit(
      current_primal_solution,
      previous_primal_solution,
      current_dual_solution,
      previous_dual_solution,
      primal_norm_params,
      dual_norm_params,
    )
    restart_count_used = last_restart_info.stochastic_restart_count
    decision = stochastic_restart_decision(
      displacement_merit,
      restart_length,
      restart_count_used;
      p_max = restart_params.stochastic_restart_probability_high,
    )
    if verbosity >= 2
      Printf.@printf(
        "Movement-heuristic check | M=%.2e | L=%d | r=%d | p=%.2e | restart=%s\n",
        displacement_merit, restart_length, restart_count_used,
        decision.probability, decision.do_restart,
      )
    end
    if !decision.do_restart
      return RESTART_CHOICE_NO_RESTART
    end
    if restart_params.stochastic_restart_action != STOCHASTIC_RESET_MOMENTUM
      error("MOVEMENT_HEURISTIC verification branch only implements STOCHASTIC_RESET_MOMENTUM")
    end
    current_primal_solution .= avg_primal_solution
    current_dual_solution   .= avg_dual_solution
    reset_solution_weighted_average(solution_weighted_avg)
    update_last_restart_info(
      last_restart_info,
      current_primal_solution,
      current_dual_solution,
      current_primal_solution,
      current_dual_solution,
      primal_norm_params,
      dual_norm_params,
      primal_weight,
      nothing,
      restart_length,
    )
    last_restart_info.stochastic_restart_count += 1
    return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
  end

  if restart_params.restart_scheme == PURE_STOCHASTIC_RENEWAL
    # Design-sketch implementation (per reviewer proposal): every actual
    # restart decision is a single Bernoulli draw. No deterministic
    # AdaptiveNormalized trigger, no artificial forced-restart net, at any
    # point in the solve -- both phases route through the same
    # rand() < p draw at the bottom of this block.
    state = last_restart_info.renewal_state
    s_k = restart_score(
      scaled_problem, qp_cache, termination_criteria,
      current_primal_solution, current_dual_solution,
      step_size, primal_weight,
    )
    # Protect the terminal region (Corollary 4-motivated): zero restart
    # probability once close enough to the actual stopping criteria, same
    # convention already used by renewal_p_floor_distance_multiple elsewhere.
    near_convergence = s_k <=
      restart_params.renewal_p_floor_distance_multiple * termination_criteria.eps_optimal_absolute
    # Epoch too short to trust -- NOT gated on n_restart_events == 0: the
    # movement heuristic's own probability formula does not need s_start at
    # all (only M, L, r), so the bootstrap branch below is well-defined even
    # on the very first check, when s_start is still Inf. Gating on
    # n_restart_events == 0 here would deadlock (that counter only advances
    # via a restart event, which could then never happen).
    epoch_invalid = restart_length < restart_params.renewal_min_epoch_length

    p_pure = 0.0
    if !near_convergence && !epoch_invalid
      bootstrap_merit = weighted_restart_merit(
        current_primal_solution, previous_primal_solution,
        current_dual_solution, previous_dual_solution,
        primal_norm_params, dual_norm_params,
      )
      if length(state.N_window) < restart_params.renewal_min_samples
        # Phase 1: stochastic bootstrap, movement heuristic only.
        p_pure = stochastic_restart_probability(
          bootstrap_merit, restart_length, last_restart_info.stochastic_restart_count;
          p_max = restart_params.stochastic_restart_probability_high,
        ).probability
      else
        # Phase 2: renewal-filtered stochastic restarting. state.p_renew is
        # already LOO-filtered by record_restart_event! below when
        # renewal_require_leave_one_out_robust is set -- reused as-is, not
        # recomputed here.
        R_k = renewal_stagnation_ratio!(state, s_k, restart_params.renewal_stagnation_lag_checks)
        update_R_window!(state, R_k, restart_params.renewal_R_window_size)
        gate = length(state.R_window) >= 2 && R_k > current_tau_k(state, restart_params.renewal_q)
        if gate && state.p_renew > 0.0
          p_pure = stochastic_restart_probability(
            bootstrap_merit, restart_length, last_restart_info.stochastic_restart_count;
            p_max = restart_params.stochastic_restart_probability_high,
          ).probability
        end
      end
    end

    do_restart_pure = rand() < p_pure
    if verbosity >= 2
      Printf.@printf(
        "PureStochasticRenewal check | s_k=%.3e | near_conv=%s | epoch_invalid=%s | N_window=%d | p=%.4f | restart=%s\n",
        s_k, near_convergence, epoch_invalid, length(state.N_window), p_pure, do_restart_pure,
      )
    end
    if !do_restart_pure
      return RESTART_CHOICE_NO_RESTART
    end
    if restart_params.stochastic_restart_action != STOCHASTIC_RESET_MOMENTUM
      error("PURE_STOCHASTIC_RENEWAL branch only implements STOCHASTIC_RESET_MOMENTUM")
    end
    record_restart_event!(
      state, s_k, iterations_completed,
      termination_criteria.eps_optimal_absolute,
      restart_params.renewal_N_window_size, restart_params.renewal_min_samples,
      restart_params.renewal_min_epoch_length, restart_params.renewal_min_relative_improvement,
      restart_params.renewal_outlier_cap_multiple, false, restart_params.renewal_exclude_artificial_epochs,
      restart_params.renewal_use_second_order_fit, restart_params.renewal_require_dispersion_criterion,
      restart_params.renewal_require_leave_one_out_robust, restart_params.renewal_leave_one_out_min_ratio,
    )
    if renewal_event_sink !== nothing
      push!(renewal_event_sink, (iteration = iterations_completed, trigger_type = "pure_stochastic", p = p_pure))
    end
    current_primal_solution .= avg_primal_solution
    current_dual_solution   .= avg_dual_solution
    reset_solution_weighted_average(solution_weighted_avg)
    update_last_restart_info(
      last_restart_info,
      current_primal_solution,
      current_dual_solution,
      current_primal_solution,
      current_dual_solution,
      primal_norm_params,
      dual_norm_params,
      primal_weight,
      nothing,
      restart_length,
    )
    last_restart_info.stochastic_restart_count += 1
    return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
  end

  if restart_params.restart_scheme == PURE_STOCHASTIC_STATE
    if restart_params.pure_stochastic_state_fixed_law_validation
      # Self-contained theory-validation path (Theorem 1's fixed-law,
      # independent-epoch renewal assumptions), built ON TOP of C1's own
      # solve loop but bypassing ALL of C1's adaptive logic entirely
      # (ratio gate, bootstrap, destination, emergency fallback). Restarts
      # with a FIXED, state-independent probability p at every check, to a
      # FRESH independent draw from mu = uniform-primal-over-bounds with
      # dual reset to zero -- the same mu already used by the existing
      # STOCHASTIC_UNIFORM_PRIMAL_BOUNDS action elsewhere in this file.
      # Still stops once the solver's actual termination criteria are met
      # (a pragmatic necessity for a finite solve, not part of the theory
      # being validated -- disclosed here explicitly, not hidden).
      s_k_fixed = restart_score(
        scaled_problem, qp_cache, termination_criteria,
        current_primal_solution, current_dual_solution,
        step_size, primal_weight,
      )
      if s_k_fixed <= termination_criteria.eps_optimal_absolute
        if pure_stochastic_state_event_sink !== nothing
          push!(pure_stochastic_state_event_sink, (iteration = iterations_completed, restart_fired = false, s_current = s_k_fixed, primal_weight = primal_weight))
        end
        return RESTART_CHOICE_NO_RESTART
      end
      fixed_law_restart = rand() < restart_params.pure_stochastic_state_fixed_law_probability
      if pure_stochastic_state_event_sink !== nothing
        # Logged for checkpoint counting (clock-mismatch fix, per user
        # request): each event IS one restart-check, so length(sink) after
        # the solve is the process's duration measured in the SAME units
        # (checks, not raw iterations) that
        # pure_stochastic_state_fixed_law_probability is actually applied
        # at -- this is what makes N and p internally consistent for
        # renewal-formula validation, rather than mixing iteration-count N
        # with a per-check p.
        push!(pure_stochastic_state_event_sink, (iteration = iterations_completed, restart_fired = fixed_law_restart, s_current = s_k_fixed, primal_weight = primal_weight))
      end
      if !fixed_law_restart
        return RESTART_CHOICE_NO_RESTART
      end
      if fixed_law_finite_support !== nothing
        # Exact finite-law mode: mu = uniform over a PRESPECIFIED, FIXED
        # list of (primal, dual) states (the same list every restart draws
        # from independently) -- rather than the continuous
        # sample_uniform_primal_restart! sampler. This is what makes the
        # offline-computed N_i / D / T_p(p) exactly the hitting-time
        # statistics of THIS deployed mu, not an approximation of it.
        idx = rand(1:length(fixed_law_finite_support))
        chosen_primal, chosen_dual = fixed_law_finite_support[idx]
        current_primal_solution .= chosen_primal
        current_dual_solution .= chosen_dual
      else
        old_primal_solution = copy(current_primal_solution)
        sample_uniform_primal_restart!(current_primal_solution, problem, old_primal_solution)
        fill!(current_dual_solution, 0.0)
      end
      project_primal!(current_primal_solution, problem)
      project_dual!(current_dual_solution, problem)
      if restart_state_sink !== nothing
        # Decisive replay-test instrumentation (per user request): captures
        # the ACTUAL post-restart destination state (after projection, the
        # exact point the next epoch starts from) so it can later be
        # replayed restart-free from a FRESH solve and its hitting time
        # compared against the original calibration N distribution. If the
        # destination law were truly mu (as Theorem 1 assumes), replayed
        # hitting times should be statistically indistinguishable from
        # calibration; a real difference is direct, non-aggregate evidence
        # of trajectory-dependence (Remark 2's caveat), not inferred from
        # epoch-length statistics alone.
        push!(restart_state_sink, (
          iteration = iterations_completed,
          primal = copy(current_primal_solution),
          dual = copy(current_dual_solution),
          primal_weight = primal_weight,
          step_size = step_size,
        ))
      end
      reset_solution_weighted_average(solution_weighted_avg)
      update_last_restart_info(
        last_restart_info, current_primal_solution, current_dual_solution,
        current_primal_solution, current_dual_solution,
        primal_norm_params, dual_norm_params, primal_weight, nothing, restart_length,
      )
      last_restart_info.stochastic_restart_count += 1
      return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
    end
    # Minimal theory-motivated two-level pure-stochastic policy (no N_hat,
    # no dispersion, no renewal fitting at all): reuses STOCHASTIC_RESTART's
    # own normalized-merit two-level threshold logic
    # (p_k = m_k > tau ? p_high : p_low, via should_do_stochastic_restart)
    # exactly as-is, adding only the one piece it was missing -- an
    # explicit near-convergence override that forces p_k = 0 using the
    # actual convergence score, not movement. No AdaptiveNormalized
    # trigger, no artificial safety net, at any point: self-contained,
    # same structural pattern as STOCHASTIC_RESTART/MOVEMENT_HEURISTIC/
    # PURE_STOCHASTIC_RENEWAL above. See RestartScheme docstring discussion
    # of Theorem 2 / Corollary 4's two-level structure for the motivation;
    # this does not estimate or rely on Corollary 3's dispersion criterion
    # at all, by design, after the estimator audit found N_hat unreliable
    # on both artificial bootstrap probes and real restart epochs.
    s_k = restart_score(
      scaled_problem, qp_cache, termination_criteria,
      current_primal_solution, current_dual_solution,
      step_size, primal_weight,
    )
    near_convergence = s_k <=
      restart_params.renewal_p_floor_distance_multiple * termination_criteria.eps_optimal_absolute

    if restart_params.pure_stochastic_state_eligible_weight_drift_probability &&
       last_restart_info.reference_primal_weight < 0
      last_restart_info.reference_primal_weight = primal_weight
    end

    # Progress-gate reference point (cheap, always captured regardless of
    # whether the gate is active, so pure_stochastic_state_progress_gate_delta
    # can be toggled without changing which solve-start check sets this).
    if last_restart_info.initial_score < 0
      last_restart_info.initial_score = max(s_k, 1e-16)
    end

    # Emergency-fallback best-point tracking (opt-in, off by default): keeps
    # last_restart_info.best_primal_solution/best_dual_solution/best_score
    # AND the (primal_weight, step_size) in effect when that best score was
    # recorded, so a later emergency restart can land on a genuinely good
    # point under the weight that actually produced it -- not just a good
    # (x,y) under whatever weight caused a subsequent divergence.
    if restart_params.pure_stochastic_state_emergency_fallback
      update_best_restart_point!(
        last_restart_info, current_primal_solution, current_dual_solution, s_k, verbosity;
        step_size = step_size, primal_weight = primal_weight,
      )
    end

    # Failure-diagnosis instrumentation (per user request): componentwise
    # residuals, iterate norms/finiteness, step size and primal weight, at
    # EVERY check (not only restarts), so a diverging run can be traced
    # checkpoint-by-checkpoint. Computed only when the event sink is active.
    diag_components = pure_stochastic_state_event_sink === nothing ? nothing :
      restart_score_diagnostics(
        scaled_problem, qp_cache, termination_criteria,
        current_primal_solution, current_dual_solution,
        step_size, primal_weight,
      )

    # Event-audit locals (per user request): populated below, logged once
    # at the end of this branch regardless of which path was taken.
    emergency_triggered = false
    event_R_k = NaN
    event_tau_k_with = NaN
    event_tau_k_without = NaN
    event_p_k = NaN
    event_phase = near_convergence ? "terminal" : "unset"
    event_eligible = false
    event_M_k = NaN
    event_movement_ratio = NaN
    # Diagnostic-only additions (read-only instrumentation, no control-flow
    # change): expose the feedback-controlled branch's intermediate booleans
    # for post-hoc suppression-episode auditing. Never read by the algorithm
    # itself -- purely logged.
    event_predictor_decision = false
    event_tau_decision = false
    event_predictor_only_allowed = false
    event_suppressed_before = false
    event_suppressed_after = false
    event_trust = NaN
    event_feedback_outcome = NaN
    event_branch_a = false
    event_branch_b = false
    event_ambient_tau = NaN
    event_ambient_urgency = NaN
    event_z_k = NaN
    event_adaptive_movement_threshold = 1.3433767803941825
    event_adaptive_movement_active = false
    event_branch_b_fixed = false

    if near_convergence
      do_restart_state = false
    else
      # Always computed (both signals logged regardless of which gate is
      # active, per the ratio-gate ablation's explicit logging request).
      displacement_merit = weighted_restart_merit(
        current_primal_solution, previous_primal_solution,
        current_dual_solution, previous_dual_solution,
        primal_norm_params, dual_norm_params,
      )
      event_M_k = displacement_merit  # raw movement, recorded BEFORE the Bernoulli draw
      if restart_params.bellman_predictor_restart_enabled || restart_params.bellman_predictor_replaces_tau_gate ||
         restart_params.bellman_predictor_union_with_tau_gate || restart_params.bellman_predictor_feedback_controlled
        # Tracked unconditionally (every check, any branch) so the lag
        # buffer stays consistently populated -- mirrors how s_k/R_k are
        # described as "always computed regardless of which gate is
        # active" just above.
        event_movement_ratio = renewal_movement_ratio!(
          last_restart_info.renewal_state, displacement_merit,
          restart_params.renewal_stagnation_lag_checks,
        )
      end
      progress_merit = normalize_restart_merit(
        displacement_merit,
        current_primal_solution, current_dual_solution,
        primal_norm_params, dual_norm_params,
      )

      if restart_params.pure_stochastic_state_absolute_gate_only
        # User-specified simplified design: no ratio-gate-DRIVEN eligibility
        # (no R_k/tau_k quantile threshold, no bootstrap warm-up phase).
        # Eligibility is purely an ABSOLUTE veto: restart only if NOT
        # already within pure_stochastic_state_absolute_eps_multiple_gate *
        # eps_optimal_absolute of the target on both signals (measured as
        # max(M_k, s_k)). Probability when eligible is the paper's p(M,L)
        # heuristic if pure_stochastic_state_eligible_use_movement_heuristic
        # is set, else the flat stochastic_restart_probability_high
        # constant. Active from check 1 -- no bootstrap needed.
        #
        # R_k/R_window ARE still computed here (cheap bookkeeping) SOLELY to
        # drive the emergency fallback below -- omitting this the first time
        # this branch was written silently disabled the emergency escape
        # valve (it only exists inside the ratio-gate branch), which is
        # exactly the mechanism mcsched's known blowup behavior needs; that
        # is a confound with testing this idea, not evidence against it.
        R_k = renewal_stagnation_ratio!(
          last_restart_info.renewal_state, s_k, restart_params.renewal_stagnation_lag_checks,
        )
        update_R_window!(
          last_restart_info.renewal_state, R_k, restart_params.renewal_R_window_size,
        )
        event_R_k = R_k
        emergency_triggered = restart_params.pure_stochastic_state_emergency_fallback &&
          isfinite(R_k) && R_k > restart_params.pure_stochastic_state_emergency_trigger_ratio

        if emergency_triggered
          event_phase = "emergency"
          event_p_k = 1.0
          do_restart_state = true
          if restart_params.pure_stochastic_state_ramping_p_high
            last_restart_info.ramping_p_high = restart_params.pure_stochastic_state_ramping_p_start
          elseif restart_params.pure_stochastic_state_emergency_halve_p_high
            current_p_high = last_restart_info.emergency_reduced_p_high < 0 ?
              restart_params.stochastic_restart_probability_high :
              last_restart_info.emergency_reduced_p_high
            last_restart_info.emergency_reduced_p_high =
              current_p_high / restart_params.pure_stochastic_state_emergency_p_high_divisor
          end
          if verbosity >= 2
            Printf.@printf(
              "PureStochasticState[EMERGENCY] check | s_k=%.3e | R_k=%.3e (> %.1f) | falling back to best point (score=%.3e)%s\n",
              s_k, R_k, restart_params.pure_stochastic_state_emergency_trigger_ratio, last_restart_info.best_score,
              restart_params.pure_stochastic_state_emergency_halve_p_high ?
                " | p_high reduced to $(last_restart_info.emergency_reduced_p_high)" : "",
            )
          end
        else
          event_phase = "abs_gate_only"
          above = max(displacement_merit, s_k) > restart_params.pure_stochastic_state_absolute_eps_multiple_gate *
            termination_criteria.eps_optimal_absolute
          event_eligible = above
          p_k = if restart_params.pure_stochastic_state_eligible_use_movement_heuristic
            stochastic_restart_probability(
              displacement_merit, restart_length,
              restart_params.pure_stochastic_state_pML_ignore_restart_count ? 0 :
                last_restart_info.stochastic_restart_count;
              p_max = restart_params.stochastic_restart_probability_high,
            ).probability
          else
            restart_params.stochastic_restart_probability_high
          end
          event_p_k = above ? p_k : 0.0
          do_restart_state = above && (rand() < p_k)
          if verbosity >= 2
            Printf.@printf(
              "PureStochasticState[abs_gate_only] check | s_k=%.3e | merit=%.3e | eligible=%s | p_k=%.3e | restart=%s\n",
              s_k, progress_merit, above, p_k, do_restart_state,
            )
          end
        end
      elseif restart_params.pure_stochastic_state_use_ratio_gate
        # Ratio-gate variant (experimental, off by default): reuses the
        # exact same R_k/tau_k machinery as RENEWAL_STOCHASTIC_THRESHOLD's
        # own "frozen final method" gate (renewal_stagnation_ratio!,
        # update_R_window!, renewal_q-th empirical quantile) rather than
        # thresholding movement merit, which was found to decay to ~1e-4
        # -1e-5 while s_k is still 0.25-0.4 from optimal -- i.e. it tracks
        # elapsed time more than stagnation. While R_window has fewer than
        # 2 samples (insufficient ratio history -- happens for roughly the
        # first ~5*40=200 iterations), falls back to the existing movement-
        # based stochastic bootstrap formula rather than forcing p_k=0, so
        # early restart activity (e.g. glass4's useful iteration-1/2
        # restarts) is not silently disabled by this swap.
        R_k = renewal_stagnation_ratio!(
          last_restart_info.renewal_state, s_k, restart_params.renewal_stagnation_lag_checks,
        )
        update_R_window!(
          last_restart_info.renewal_state, R_k, restart_params.renewal_R_window_size,
        )
        event_R_k = R_k
        if restart_params.pure_stochastic_state_ambient_trust
          # Restart urgency u_k (per explicit, precise request -- named
          # "urgency" not "trust": it measures how urgently the CURRENT
          # trajectory needs restarting, not whether past restarts worked,
          # so no post-restart feedback/labeling is needed at all).
          #   v_k = -log(R_k)/5              -- current log-reduction rate
          #   a_k = v_k - v_{k-5}             -- its acceleration
          #   I_k = 1{R_k >= tau_fixed}       -- progress currently inadequate
          #   J_k = 1{a_k <= 0}               -- progress not accelerating
          #   q_k = (I_k + J_k) / 2
          #   u_k = (1-alpha) u_{k-1} + alpha q_k
          # Updated EVERY check (ambient state), independent of eligibility
          # phase. p_k = p_high * u_k * I_k is applied as a standalone
          # override further below (bypasses bootstrap/predictor/feedback
          # entirely, per explicit request).
          rs_amb = last_restart_info.renewal_state
          if restart_params.pure_stochastic_state_ambient_trust_use_avg_score
            # Per explicit request (R_k = s_avg, not a ratio): the gate
            # quantity is the ABSOLUTE score at the running average
            # iterate, not the ratio s_k/s_{k-5}. v_k/a_k are computed from
            # s_avg's OWN lag-5 trajectory using the SAME lag-buffer
            # (ambient_v_lag_history) and window (reused generically) as
            # the ratio mode -- only what feeds them differs.
            s_avg_amb = restart_score(
              scaled_problem, qp_cache, termination_criteria,
              avg_primal_solution, avg_dual_solution, step_size, primal_weight,
            )
            event_ambient_tau = ambient_urgency_tau_avg(restart_params, rs_amb)
            if isfinite(s_avg_amb)
              push!(rs_amb.ambient_s_avg_window, s_avg_amb)
              if length(rs_amb.ambient_s_avg_window) > restart_params.renewal_R_window_size
                popfirst!(rs_amb.ambient_s_avg_window)
              end
            end
            s_avg_lag = length(rs_amb.ambient_s_avg_lag_history) >= restart_params.renewal_stagnation_lag_checks ?
              rs_amb.ambient_s_avg_lag_history[1] : NaN
            push!(rs_amb.ambient_s_avg_lag_history, s_avg_amb)
            if length(rs_amb.ambient_s_avg_lag_history) > restart_params.renewal_stagnation_lag_checks
              popfirst!(rs_amb.ambient_s_avg_lag_history)
            end
            v_k = isfinite(s_avg_lag) && s_avg_lag > 0 && s_avg_amb > 0 ?
              log(s_avg_lag / s_avg_amb) / restart_params.renewal_stagnation_lag_checks : NaN
            v_lag = length(rs_amb.ambient_v_lag_history) >= restart_params.renewal_stagnation_lag_checks ?
              rs_amb.ambient_v_lag_history[1] : NaN
            if isfinite(v_k)
              push!(rs_amb.ambient_v_lag_history, v_k)
              if length(rs_amb.ambient_v_lag_history) > restart_params.renewal_stagnation_lag_checks
                popfirst!(rs_amb.ambient_v_lag_history)
              end
            end
            if isfinite(s_avg_amb) && isfinite(v_k) && isfinite(v_lag)
              a_k = v_k - v_lag
              I_k = s_avg_amb >= event_ambient_tau ? 1.0 : 0.0
              J_k = a_k <= 0 ? 1.0 : 0.0
              q_k = (I_k + J_k) / 2
              rs_amb.ambient_trust = (1 - restart_params.pure_stochastic_state_ambient_trust_alpha) * rs_amb.ambient_trust +
                restart_params.pure_stochastic_state_ambient_trust_alpha * q_k
            end
            event_ambient_urgency = rs_amb.ambient_trust
          else
            event_ambient_tau = ambient_urgency_tau(restart_params, rs_amb)
            v_k = isfinite(R_k) && R_k > 0 ? -log(R_k) / restart_params.renewal_stagnation_lag_checks : NaN
            v_lag = length(rs_amb.ambient_v_lag_history) >= restart_params.renewal_stagnation_lag_checks ?
              rs_amb.ambient_v_lag_history[1] : NaN
            if isfinite(v_k)
              push!(rs_amb.ambient_v_lag_history, v_k)
              if length(rs_amb.ambient_v_lag_history) > restart_params.renewal_stagnation_lag_checks
                popfirst!(rs_amb.ambient_v_lag_history)
              end
            end
            if isfinite(R_k) && isfinite(v_k) && isfinite(v_lag)
              a_k = v_k - v_lag
              I_k = R_k >= event_ambient_tau ? 1.0 : 0.0
              J_k = a_k <= 0 ? 1.0 : 0.0
              q_k = (I_k + J_k) / 2
              rs_amb.ambient_trust = (1 - restart_params.pure_stochastic_state_ambient_trust_alpha) * rs_amb.ambient_trust +
                restart_params.pure_stochastic_state_ambient_trust_alpha * q_k
            end
            event_ambient_urgency = rs_amb.ambient_trust
          end
        end
        s_avg_for_gate = restart_params.pure_stochastic_state_avg_absolute_gate ?
          restart_score(
            scaled_problem, qp_cache, termination_criteria,
            avg_primal_solution, avg_dual_solution,
            step_size, primal_weight,
          ) : NaN

        # Emergency fallback (opt-in, off by default): a large single-lag
        # multiplicative KKT-score deterioration overrides the ordinary
        # bootstrap/eligible logic entirely and forces a restart to the best
        # point seen so far, under ITS weight/step-size (handled at the
        # destination-selection point below, and by the caller in
        # primal_dual_hybrid_gradient.jl, which must not overwrite
        # primal_weight with the ordinary compute_new_primal_weight update
        # for this restart choice).
        emergency_triggered = restart_params.pure_stochastic_state_emergency_fallback &&
          isfinite(R_k) && R_k > restart_params.pure_stochastic_state_emergency_trigger_ratio

        if emergency_triggered
          event_phase = "emergency"
          event_p_k = 1.0
          do_restart_state = true
          if restart_params.pure_stochastic_state_ramping_p_high
            # Bounded reset (per user request): back to the starting value,
            # not a further division of an already-reduced number -- this is
            # what prevents the cumulative-division mechanism's compounding
            # toward ~0 after repeated emergencies (confirmed distinct root
            # cause of mcsched seeds 1-2 staying unsolved).
            last_restart_info.ramping_p_high = restart_params.pure_stochastic_state_ramping_p_start
          elseif restart_params.pure_stochastic_state_emergency_halve_p_high
            current_p_high = last_restart_info.emergency_reduced_p_high < 0 ?
              restart_params.stochastic_restart_probability_high :
              last_restart_info.emergency_reduced_p_high
            last_restart_info.emergency_reduced_p_high =
              current_p_high / restart_params.pure_stochastic_state_emergency_p_high_divisor
          end
          if verbosity >= 2
            Printf.@printf(
              "PureStochasticState[EMERGENCY] check | s_k=%.3e | R_k=%.3e (> %.1f) | falling back to best point (score=%.3e)%s\n",
              s_k, R_k, restart_params.pure_stochastic_state_emergency_trigger_ratio, last_restart_info.best_score,
              restart_params.pure_stochastic_state_emergency_halve_p_high ?
                " | p_high reduced to $(last_restart_info.emergency_reduced_p_high)" : "",
            )
          end
        elseif !restart_params.pure_stochastic_state_avg_absolute_gate &&
               length(last_restart_info.renewal_state.R_window) < restart_params.ratio_gate_min_samples
          event_phase = "bootstrap"
          p_k = if restart_params.pure_stochastic_state_bootstrap_use_fixed_probability
            restart_params.pure_stochastic_state_bootstrap_probability
          else
            stochastic_restart_probability(
              displacement_merit, restart_length, last_restart_info.stochastic_restart_count;
              p_max = restart_params.stochastic_restart_probability_high,
            ).probability
          end
          event_p_k = p_k
          do_restart_state = rand() < p_k
          if verbosity >= 2
            Printf.@printf(
              "PureStochasticState[ratio] check | s_k=%.3e | merit=%.3e | R_k=%.3e | BOOTSTRAP p_k=%.3e | restart=%s\n",
              s_k, progress_merit, R_k, p_k, do_restart_state,
            )
          end
        else
          event_phase = "eligible"
          tau_k = restart_params.pure_stochastic_state_fixed_tau > 0.0 ?
            restart_params.pure_stochastic_state_fixed_tau :
            renewal_empirical_quantile(last_restart_info.renewal_state.R_window, restart_params.renewal_q)
          # Issue A audit: the same quantile computed WITHOUT the current R_k
          # (which update_R_window! already pushed in above) -- reveals
          # whether R_k materially influences its own threshold.
          window_without_current = last_restart_info.renewal_state.R_window[1:end-1]
          tau_k_without = length(window_without_current) >= 1 ?
            renewal_empirical_quantile(window_without_current, restart_params.renewal_q) : NaN
          # Second, independent gate (default delta=0.0 => always passes,
          # unchanged behavior): d_k = s_k / initial_score is a progress
          # fraction (~1 at solve start, ->0 near the target), unlike R_k
          # which has no absolute-convergence awareness. Can only REMOVE
          # eligibility, never add it.
          d_k = s_k / last_restart_info.initial_score
          # Third, independent gate (default multiple=0.0 => always passes,
          # unchanged behavior): forces ineligibility once BOTH the raw
          # displacement merit M_k and the raw score s_k are below an
          # ABSOLUTE multiple of the actual target tolerance -- unlike d_k
          # above (relative to the solve-start score, which triggers far too
          # early in practice), this only engages very close to the real
          # target. Still computed from the raw iterate, so it can in
          # principle be fooled by a transient raw-iterate dip near an LP
          # vertex, but only within a narrow band near the target itself.
          abs_gate_pass = restart_params.pure_stochastic_state_absolute_eps_multiple_gate <= 0.0 ||
            max(displacement_merit, s_k) > restart_params.pure_stochastic_state_absolute_eps_multiple_gate *
              termination_criteria.eps_optimal_absolute
          # Branch-specific diagnostics (read-only, per explicit request):
          # exposes A and B individually so their exclusive/overlapping
          # contributions can be audited. Never read by the algorithm.
          # Adaptive branch-B movement threshold (per explicit request):
          # replaces ONLY the fixed movement_ratio <= 1.34338 side of branch
          # B with movement_ratio <= median(rolling history); R_k <= 3.78971
          # and branch A are untouched. Decision computed BEFORE this
          # checkpoint's own movement_ratio is pushed into the history
          # (below), so it never influences its own threshold. Below
          # bellman_predictor_adaptive_movement_min_samples observations,
          # falls back to the original fixed threshold.
          movement_threshold = 1.3433767803941825
          if restart_params.bellman_predictor_adaptive_movement_threshold
            mov_hist = last_restart_info.renewal_state.predictor_movement_ratio_history
            if length(mov_hist) >= restart_params.bellman_predictor_adaptive_movement_min_samples
              sorted_hist = sort(mov_hist)
              n_hist = length(sorted_hist)
              movement_threshold = isodd(n_hist) ? sorted_hist[(n_hist+1)÷2] :
                (sorted_hist[n_hist÷2] + sorted_hist[n_hist÷2+1]) / 2
              event_adaptive_movement_active = true
            end
          end
          event_adaptive_movement_threshold = movement_threshold
          event_branch_a = isfinite(R_k) && isfinite(event_movement_ratio) && s_k > 0.3408626046024681
          event_branch_b_fixed = isfinite(R_k) && isfinite(event_movement_ratio) &&
            (R_k <= 3.7897117531530005 && event_movement_ratio <= 1.3433767803941825)
          event_branch_b = isfinite(R_k) && isfinite(event_movement_ratio) &&
            (R_k <= 3.7897117531530005 && event_movement_ratio <= movement_threshold)
          predictor_decision = event_branch_a || event_branch_b
          if restart_params.bellman_predictor_adaptive_movement_threshold && isfinite(event_movement_ratio)
            # Updated on EVERY valid checkpoint, including while predictor
            # suppression is active -- otherwise this starves of data on
            # instances (e.g. 30n20b8) where suppression is active ~99% of
            # the time.
            mov_hist = last_restart_info.renewal_state.predictor_movement_ratio_history
            push!(mov_hist, event_movement_ratio)
            if length(mov_hist) > restart_params.bellman_predictor_adaptive_movement_window
              popfirst!(mov_hist)
            end
          end
          # Per explicit user request: R_k as originally defined (s_k/s_{k-w_c})
          # is PURELY a relative/local signal -- it carries no information
          # about how far from the actual target the solver still is, so a
          # single fixed tau_k cannot distinguish "stagnating while still far
          # from convergence" (restart-worthy) from "stagnating because we
          # are already essentially converged" (not restart-worthy). R_k_for_tau
          # folds proximity-to-target directly into the quantity compared
          # against tau_k, using the ALREADY-COMPUTED d_k = s_k/initial_score
          # (bounded in roughly (0,1], shrinking toward 0 near convergence) --
          # deliberately NOT the raw s_k/eps_optimal_absolute distance, which
          # is unbounded and can be enormous early in a solve (e.g. ~10^4),
          # completely swamping R_k's own contribution to the product.
          # Deliberately NOT applied to the plain `R_k` used by the
          # predictor's own decision rule (predictor_decision, above) or fed
          # into R_window -- the predictor was calibrated on the ORIGINAL
          # score_ratio definition, and corrupting that shared variable is
          # exactly the class of bug already caught once this session (the
          # union eligibility fix). Only coherent when tau_k is ALSO put on
          # the same scale (see pure_stochastic_state_fixed_tau) -- comparing
          # a weighted value against a tau_k calibrated from an UNweighted
          # R_window mixes scales.
          R_k_for_tau = restart_params.pure_stochastic_state_proximity_weighted_tau_gate ?
            R_k * d_k : R_k
          tau_decision = if restart_params.pure_stochastic_state_avg_absolute_gate
            # Per explicit request: simple absolute gate on the score at the
            # running average, no ratio/quantile/progress/abs-eps gates
            # stacked on top. Does not touch tau_k (still computed above for
            # logging/other modes) or the plain R_k used by predictor_decision.
            tau_k = restart_params.pure_stochastic_state_avg_absolute_tau_multiple *
              termination_criteria.eps_optimal_absolute
            s_avg_for_gate > tau_k
          else
            (R_k_for_tau > tau_k) && (d_k > restart_params.pure_stochastic_state_progress_gate_delta) && abs_gate_pass
          end
          predictor_only_allowed = false  # set below only in feedback-controlled mode; read after the Bernoulli draw
          if restart_params.bellman_predictor_feedback_controlled
            # Feedback-guided design (per explicit request): C1's tau_k gate
            # remains independently available (fixes the 30n20b8-style
            # missing-restart failure, like union); the PREDICTOR-ONLY path
            # additionally requires sustained stagnation this check (no
            # relative improvement over the lag-w_c window) AND no
            # unresolved predictor-only restart still pending feedback --
            # this is the capability union structurally lacked: the ability
            # to REJECT a predictor-only intervention that isn't working
            # (fixes the bab5-style excess-restarting failure).
            # Ablation sub-toggles (per explicit request, to isolate which of
            # the two protections is doing the work): both default to true,
            # reproducing the original combined design exactly when only
            # bellman_predictor_feedback_controlled is set. Setting either
            # false in isolation gives "stagnation-filtered union" (no
            # suppression) or "feedback-only union" (no stagnation filter).
            rs = last_restart_info.renewal_state
            event_suppressed_before = rs.predictor_feedback_suppressed
            if restart_params.bellman_predictor_feedback_use_suppression && isfinite(rs.predictor_feedback_s_before)
              # A predictor-only restart is pending feedback: update the
              # best score seen since it fired, and release the suppression
              # once that score has improved appreciably relative to the
              # score recorded just before the restart.
              rs.predictor_feedback_best_s_since = min(rs.predictor_feedback_best_s_since, s_k)
              improvement = (rs.predictor_feedback_s_before - rs.predictor_feedback_best_s_since) /
                max(rs.predictor_feedback_s_before, 1e-12)
              improved = improvement > restart_params.bellman_predictor_feedback_improvement_threshold
              if restart_params.bellman_predictor_trust_controller
                # Trust v2 (per explicit request): DECOUPLES feedback
                # evaluation (when trust is updated) from suppression
                # release (when the predictor may fire again). The v1 pilot
                # coupled both to the same H-check deadline, which shortened
                # the refractory period on instances whose natural
                # resolution time exceeds H (confirmed: 30n20b8's median
                # H_j=47 >> H=5, causing 1470 predictor-only restarts and
                # outright non-convergence). Here, a deadline failure
                # records ONE trust outcome (Y_j=0) and otherwise changes
                # NOTHING -- suppression remains active exactly as in the
                # original success-only design, released ONLY by the
                # original 5% improvement condition, regardless of how many
                # checks that takes. Each episode records its trust outcome
                # exactly once (recorded flag prevents double-counting a
                # late success after an already-recorded deadline failure).
                rs.predictor_feedback_pending_age += 1
                in_warmup = restart_params.bellman_predictor_trust_v3 && rs.predictor_trust_warmup_episode
                if improved
                  if !rs.predictor_trust_outcome_recorded
                    if !in_warmup
                      rs.predictor_trust = (1 - restart_params.bellman_predictor_trust_alpha) * rs.predictor_trust +
                        restart_params.bellman_predictor_trust_alpha * 1.0
                    end
                    event_feedback_outcome = 1.0
                  end
                  # Adaptive-horizon bookkeeping (per explicit request): only
                  # a REAL release (this branch) ever contributes to the
                  # resolution-time history -- a deadline failure never
                  # releases, so it can never appear here. This is what lets
                  # later episodes' deadlines reflect THIS instance's own
                  # actual pace instead of a one-size-fits-all fixed H.
                  # Recorded under v3 warm-up too (per explicit request) --
                  # only the TRUST UPDATE is skipped during warm-up, not the
                  # delay recording that future horizons depend on.
                  if restart_params.bellman_predictor_trust_adaptive_horizon || restart_params.bellman_predictor_trust_v3
                    push!(rs.predictor_resolution_history, rs.predictor_feedback_pending_age)
                  end
                  rs.predictor_feedback_suppressed = false
                  rs.predictor_feedback_s_before = Inf  # clear pending feedback
                  rs.predictor_feedback_pending_age = 0
                  rs.predictor_trust_outcome_recorded = false  # reset for the NEXT episode
                else
                  current_H = if restart_params.bellman_predictor_trust_v3
                    rs.predictor_trust_current_horizon  # frozen at this episode's start
                  elseif restart_params.bellman_predictor_trust_adaptive_horizon &&
                                 !isempty(rs.predictor_resolution_history)
                    h = sort(rs.predictor_resolution_history)
                    n = length(h)
                    isodd(n) ? h[(n+1)÷2] : (h[n÷2] + h[n÷2+1]) / 2
                  else
                    restart_params.bellman_predictor_trust_horizon
                  end
                  if !rs.predictor_trust_outcome_recorded && rs.predictor_feedback_pending_age >= current_H
                    if !in_warmup
                      rs.predictor_trust = (1 - restart_params.bellman_predictor_trust_alpha) * rs.predictor_trust +
                        restart_params.bellman_predictor_trust_alpha * 0.0
                    end
                    rs.predictor_trust_outcome_recorded = true
                    event_feedback_outcome = 0.0
                    # Suppression is DELIBERATELY left active here -- this is
                    # the entire point of v2 (and v3). The episode keeps
                    # waiting for real improvement; only that clears
                    # suppression (above).
                  end
                end
              elseif improved
                rs.predictor_feedback_suppressed = false
                rs.predictor_feedback_s_before = Inf  # clear pending feedback
              end
            end
            sustained_stagnation = !restart_params.bellman_predictor_feedback_use_stagnation_filter ||
              (isfinite(R_k) && R_k > 1.0)
            not_suppressed = !restart_params.bellman_predictor_feedback_use_suppression ||
              !rs.predictor_feedback_suppressed
            predictor_only_allowed = predictor_decision && sustained_stagnation && not_suppressed
            event_predictor_decision = predictor_decision
            event_tau_decision = tau_decision
            event_predictor_only_allowed = predictor_only_allowed
            event_suppressed_after = rs.predictor_feedback_suppressed
            event_trust = rs.predictor_trust
            above = tau_decision || predictor_only_allowed
          elseif restart_params.bellman_predictor_replaces_tau_gate
            # Per explicit user request: the predictor REPLACES tau_k's role
            # (the eligibility gate itself), rather than adding an extra
            # restart trigger on top of C1's decision. tau_k/R_k/d_k are
            # still computed above (diagnostics, event log, warm-up-length
            # bookkeeping unchanged) but no longer drive `above`. The
            # downstream Bernoulli(eligible_p_k) draw is UNCHANGED -- only
            # the eligibility test itself is substituted, matching tau_k's
            # original structural role of "can only gate eligibility, never
            # decide the restart outright." Uses the same collapsed
            # decision-tree boundary as the additive predictor (see
            # bellman_predictor_restart_enabled's docstring for derivation);
            # NaN lag features (warmup) mean ineligible, matching tau_k's
            # own warmup-safe default of "not yet informative".
            above = predictor_decision
          elseif restart_params.bellman_predictor_union_with_tau_gate
            # Per explicit user request: eligibility = predictor OR C1's
            # original tau_k gate (union, not replacement) -- preserves
            # every C1-only restart opportunity (addressing the diagnosed
            # 30n20b8 failure mode: predictor-as-tau suppresses C1's own
            # good restarts) while still letting the predictor ADD states
            # C1's gate misses. Critically, this is STILL gated by the SAME
            # single Bernoulli(eligible_p_k) draw below -- one draw, not two
            # independent ones -- so union can only EXPAND the eligible set,
            # never bypass the stochastic acceptance that makes tau-
            # replacement's design robust. It structurally CANNOT suppress
            # bab5-style excess restarting (that failure mode needs a
            # different fix; see bellman_predictor_replaces_tau_gate's
            # sibling flags).
            above = predictor_decision || tau_decision
          else
            above = tau_decision
          end
          event_tau_k_with = tau_k
          event_tau_k_without = tau_k_without
          event_eligible = above
          eligible_p_k = if restart_params.pure_stochastic_state_eligible_use_movement_heuristic
            stochastic_restart_probability(
              displacement_merit, restart_length,
              restart_params.pure_stochastic_state_pML_ignore_restart_count ? 0 :
                last_restart_info.stochastic_restart_count;
              p_max = restart_params.stochastic_restart_probability_high,
            ).probability
          elseif restart_params.pure_stochastic_state_eligible_continuous_probability
            # p_k = p_high * (1 - (tau_k/R_k)^gamma), R_k > tau_k >= 0 here
            # (above == true), so tau_k/R_k in [0,1) and p_k in [0, p_high).
            restart_params.stochastic_restart_probability_high *
              (1 - (tau_k / R_k)^restart_params.pure_stochastic_state_eligible_continuous_gamma)
          elseif restart_params.pure_stochastic_state_eligible_weight_drift_probability
            # p_k = p_high / (1 + |log(primal_weight/reference_primal_weight)|):
            # linked to the CONFIRMED causal variable (weight drift) rather
            # than R_k. reference_primal_weight is fixed at solve start (set
            # above), never updated, so this measures cumulative drift from a
            # stable origin, not a per-step change.
            restart_params.stochastic_restart_probability_high /
              (1 + abs(log(primal_weight / last_restart_info.reference_primal_weight)))
          elseif restart_params.pure_stochastic_state_ramping_p_high
            # Ramping mode: starts low, escalates on every ordinary fired
            # restart (below), resets to the start value on emergency
            # (handled in the emergency_triggered branch above).
            last_restart_info.ramping_p_high < 0 ?
              restart_params.pure_stochastic_state_ramping_p_start :
              last_restart_info.ramping_p_high
          elseif last_restart_info.emergency_reduced_p_high >= 0
            # An emergency fallback has fired at least once and
            # pure_stochastic_state_emergency_halve_p_high is on: use the
            # (possibly repeatedly halved) reduced value instead of the
            # original fixed constant for all subsequent ordinary restarts.
            last_restart_info.emergency_reduced_p_high
          else
            restart_params.stochastic_restart_probability_high
          end
          if restart_params.bellman_predictor_feedback_controlled && restart_params.bellman_predictor_trust_controller &&
             predictor_only_allowed && !tau_decision
            # Trust pilot (per explicit request): scale ONLY the probability
            # applied to restarts that are eligible SOLELY via the predictor
            # (not via C1's own tau-gate, which always keeps p_high
            # unconditionally). trust in [0,1] interpolates between p_low
            # (never trusted) and p_high (fully trusted) -- no hard
            # threshold, so a low-trust predictor is throttled, never fully
            # silenced, and can still supply the outcomes needed to recover.
            eligible_p_k = restart_params.stochastic_restart_probability_low +
              last_restart_info.renewal_state.predictor_trust *
              (restart_params.stochastic_restart_probability_high - restart_params.stochastic_restart_probability_low)
          end
          event_p_k = above ? eligible_p_k : 0.0
          # Reverted to the EXACT original unconditional form (per caution
          # after an unresolved slowdown during diagnostic testing --
          # rather than trust that a refactor is behaviorally identical,
          # this default path is now byte-for-byte the historical code, no
          # branching, no captured draw. restart_source classification
          # (below) only needs do_restart_state/tau_decision/
          # predictor_only_allowed, not the raw draw value, so nothing is
          # lost for the actual invariant checks.
          do_restart_state = above && (rand() < eligible_p_k)
          if restart_params.pure_stochastic_state_merit_variant > 0
            # Standalone two-level merit gate (per explicit request): NO
            # predictor, NO union, NO feedback -- completely overrides
            # whatever the block above computed. r^k = p_high if m^k >
            # tau_merit else p_low, tau_merit itself switching between a
            # "close to convergence" and "far from convergence" fixed value
            # (proximity measured via s_k relative to eps_optimal_absolute).
            # m^k variants (1-indexed): 1=s_k, 2=M_k (raw movement),
            # 3=movement_ratio, 4=s_k/s_{k-5} (score_ratio, C1's own R_k).
            m_k = if restart_params.pure_stochastic_state_merit_variant == 1
              s_k
            elseif restart_params.pure_stochastic_state_merit_variant == 2
              displacement_merit
            elseif restart_params.pure_stochastic_state_merit_variant == 3
              event_movement_ratio
            elseif restart_params.pure_stochastic_state_merit_variant == 5
              # AdaptiveNormalized's OWN gap-reduction-ratio metric (per
              # explicit request), computed independently here since
              # PURE_STOCHASTIC_STATE never goes through the classic-scheme
              # shared computation. avg_primal_solution/avg_dual_solution/
              # problem are computed generically at the top of
              # run_restart_scheme (before any scheme dispatch), so this is
              # directly callable. Uses the "candidate = current iterate"
              # branch (not average) for simplicity -- a single, directly
              # interpretable quantity rather than replicating
              # should_reset_to_average's own destination-choice logic.
              # AdaptiveNormalized's own gate fires on a SMALL ratio (gap
              # decreased); inverted here (1/ratio) so "large m_k = restart-
              # worthy" matches every other variant's convention.
              localized_gaps = compute_localized_duality_gaps(
                problem, current_primal_solution, current_dual_solution,
                avg_primal_solution, avg_dual_solution,
                primal_norm_params, dual_norm_params, last_restart_info,
                restart_params.use_approximate_localized_duality_gap,
              )
              gap_reduction_ratio = compute_gap_reduction_ratio(
                problem, primal_norm_params, dual_norm_params,
                localized_gaps.gap_at_current, localized_gaps.distance_traveled_by_current,
                last_restart_info, restart_params.use_approximate_localized_duality_gap,
                primal_weight,
              )
              isfinite(gap_reduction_ratio) && gap_reduction_ratio > 0 ? 1.0 / gap_reduction_ratio : NaN
            else
              R_k
            end
            close_to_convergence = s_k <= restart_params.pure_stochastic_state_merit_close_multiple *
              termination_criteria.eps_optimal_absolute
            tau_merit = close_to_convergence ?
              restart_params.pure_stochastic_state_merit_tau_close :
              restart_params.pure_stochastic_state_merit_tau_far
            r_k = isfinite(m_k) && m_k > tau_merit ?
              restart_params.stochastic_restart_probability_high :
              restart_params.pure_stochastic_state_merit_p_low
            event_p_k = r_k
            do_restart_state = rand() < r_k
          end
          if restart_params.pure_stochastic_state_ambient_trust
            # Standalone urgency-controlled restart (per explicit request):
            # NO predictor, NO feedback, NO bootstrap -- completely
            # overrides whatever the blocks above computed.
            #   p_k = p_high * u_k * I_k,   I_k = 1{R_k >= tau_fixed}
            # u_k (ambient_trust) was updated unconditionally above,
            # immediately after R_k itself was computed.
            urgency_I_k = if restart_params.pure_stochastic_state_ambient_trust_use_avg_score
              s_avg_urgency = restart_score(
                scaled_problem, qp_cache, termination_criteria,
                avg_primal_solution, avg_dual_solution, step_size, primal_weight,
              )
              isfinite(s_avg_urgency) && s_avg_urgency >= ambient_urgency_tau_avg(restart_params, last_restart_info.renewal_state) ? 1.0 : 0.0
            else
              isfinite(R_k) && R_k >= ambient_urgency_tau(restart_params, last_restart_info.renewal_state) ? 1.0 : 0.0
            end
            r_k = restart_params.stochastic_restart_probability_high *
              last_restart_info.renewal_state.ambient_trust * urgency_I_k
            event_p_k = r_k
            do_restart_state = rand() < r_k
          end
          if restart_params.pure_stochastic_state_eligible_exponential_probability
            # Continuous z_k = R_k/tau_k restart probability (per explicit
            # request): REPLACES the binary tau_k gate for every check, not
            # only when R_k > tau_k -- completely overrides whatever the
            # blocks above computed. tau_k here is the SAME tau_k already
            # computed above (fixed-tau/quantile blend, ratio_gate_min_samples
            # warmup); p_max is stochastic_restart_probability_high (no
            # separate field). See RestartParameters docstring for the
            # two-branch formula and the two mutually-exclusive ablations.
            p_max_exp = restart_params.stochastic_restart_probability_high
            gamma_exp = restart_params.pure_stochastic_state_exponential_gamma
            z_k = (isfinite(R_k) && isfinite(tau_k) && tau_k > 0) ? R_k / tau_k : NaN
            p_k_exp = if !isfinite(z_k)
              0.0
            elseif z_k >= 1.0
              p_base_exp = restart_params.pure_stochastic_state_exponential_p_base
              p_base_exp + (p_max_exp - p_base_exp) * (1 - exp(-gamma_exp * (z_k - 1.0)))
            else
              (p_max_exp / 10.0) * (1 - exp(-gamma_exp * (1.0 - z_k)))
            end
            if restart_params.pure_stochastic_state_exponential_deadzone_floor &&
               isfinite(z_k) && abs(z_k - 1.0) <= restart_params.pure_stochastic_state_exponential_deadzone_z_tol &&
               R_k >= restart_params.pure_stochastic_state_exponential_deadzone_r_min
              p_k_exp = max(p_k_exp, restart_params.pure_stochastic_state_exponential_deadzone_p_floor)
            end
            event_p_k = p_k_exp
            event_z_k = z_k
            do_restart_state = rand() < p_k_exp
          end
          if restart_params.bellman_predictor_feedback_controlled &&
             restart_params.bellman_predictor_feedback_use_suppression &&
             do_restart_state && predictor_only_allowed && !tau_decision
            # This restart fired via the PREDICTOR-ONLY path (C1's own gate
            # was not independently eligible here) -- start tracking
            # feedback: suppress further predictor-only restarts until s_k
            # improves appreciably relative to its value right now.
            rs = last_restart_info.renewal_state
            rs.predictor_feedback_s_before = s_k
            rs.predictor_feedback_best_s_since = s_k
            rs.predictor_feedback_suppressed = true
            rs.predictor_feedback_pending_age = 0
            rs.predictor_trust_outcome_recorded = false
            if restart_params.bellman_predictor_trust_v3
              n_completed = length(rs.predictor_resolution_history)
              rs.predictor_trust_warmup_episode = n_completed < restart_params.bellman_predictor_trust_v3_warmup_episodes
              rs.predictor_trust_current_horizon = if isempty(rs.predictor_resolution_history)
                restart_params.bellman_predictor_trust_horizon
              else
                w = restart_params.bellman_predictor_trust_v3_window
                recent = n_completed <= w ? rs.predictor_resolution_history :
                  rs.predictor_resolution_history[end-w+1:end]
                q = renewal_empirical_quantile(Float64.(recent), restart_params.bellman_predictor_trust_v3_quantile)
                max(restart_params.bellman_predictor_trust_horizon, ceil(Int, q))
              end
            end
          end
          if restart_params.pure_stochastic_state_ramping_p_high && do_restart_state
            # This restart fired via the ordinary (non-emergency) ramping
            # path -- grow p toward the ceiling for next time.
            base = last_restart_info.ramping_p_high < 0 ?
              restart_params.pure_stochastic_state_ramping_p_start :
              last_restart_info.ramping_p_high
            last_restart_info.ramping_p_high = min(
              restart_params.stochastic_restart_probability_high,
              base * restart_params.pure_stochastic_state_ramping_growth_factor,
            )
          end
          if verbosity >= 2
            Printf.@printf(
              "PureStochasticState[ratio] check | s_k=%.3e | merit=%.3e | R_k=%.3e | tau_k=%.3e (w/o current=%.3e) | eligible=%s | restart=%s\n",
              s_k, progress_merit, R_k, tau_k, tau_k_without, above, do_restart_state,
            )
          end
        end
      else
        event_phase = "movement_gate"
        do_restart_state = should_do_stochastic_restart(progress_merit, restart_params)
        if verbosity >= 2
          Printf.@printf(
            "PureStochasticState check | s_k=%.3e | merit=%.3e | tau=%.3e | restart=%s\n",
            s_k, progress_merit, restart_params.stochastic_restart_threshold, do_restart_state,
          )
        end
      end
    end

    if restart_params.bellman_predictor_restart_enabled && !do_restart_state
      # THIRD restart trigger, added on top of C1's own two (deterministic
      # || stochastic), never overriding a restart C1 already decided on --
      # only ever turning a C1 "continue" into a restart. Collapsed,
      # closed-form version of the fitted regression tree in
      # scripts/evaluate_restart_regret.jl (172-row, 13-instance
      # leave-one-instance-out-validated offline fit): every leaf reachable
      # via kkt_score > 0.3408626... predicts positive restart advantage
      # regardless of raw_movement, so that whole subtree collapses to a
      # single condition on kkt_score alone; the kkt_score <= threshold
      # side keeps its two-feature condition. Exact thresholds (not the
      # %.4g-rounded print) below.
      predictor_restart = isfinite(event_R_k) && isfinite(event_movement_ratio) && (
        (s_k > 0.3408626046024681) ||
        (event_R_k <= 3.7897117531530005 && event_movement_ratio <= 1.3433767803941825)
      )
      # Minimum-epoch-age safeguard (default 0 = disabled, no effect): only
      # ever SUPPRESSES a predictor addition, never adds one. restart_length
      # == iterations_completed means no restart has fired yet this solve --
      # that first restart is always exempted, so this only throttles
      # REPEATED predictor interventions, matching the datt256 failure mode
      # (near-continuous restarting) without touching the decision rule.
      if predictor_restart && restart_params.bellman_predictor_min_epoch_age > 0 &&
         restart_length != iterations_completed &&
         restart_length < restart_params.bellman_predictor_min_epoch_age
        predictor_restart = false
      end
      if predictor_restart
        do_restart_state = true
        event_phase = event_phase * "+bellman_predictor"
      end
    end

    if restart_params.audit_checkpoint >= 0
      # Bellman-advantage paired-rollout audit: at the ONE audited iteration,
      # override whatever the normal mechanism decided with a forced choice.
      # Two runs with the SAME seed/instance differing only in
      # audit_force_restart are byte-identical up to this iteration (same
      # RNG draws consumed), so this reproduces an exact paired
      # continue-vs-restart comparison from an identical live solver state
      # (primal, dual, primal_weight, step_size, running averages all
      # naturally preserved -- nothing is serialized/restored manually).
      if iterations_completed == restart_params.audit_checkpoint
        do_restart_state = restart_params.audit_force_restart
      elseif iterations_completed > restart_params.audit_checkpoint &&
             restart_params.audit_freeze_after_checkpoint
        # Original design (default true, unchanged): freezes to plain
        # restart-free continuation after the checkpoint -- measures
        # A^{pi0}(s), advantage under the FIXED "continue forever" reference
        # policy pi0, not under whatever restart_scheme/predictor is
        # actually configured.
        do_restart_state = false
      end
      # When audit_freeze_after_checkpoint is false: after the one forced
      # checkpoint decision, every LATER check is decided NORMALLY by
      # whatever mechanism is active above (e.g. predictor-as-tau) -- both
      # the "continue" and "restart" branches then follow the SAME actual
      # policy pi, so this measures A^pi(s), the policy-CONSISTENT
      # advantage the user requested ("deployment repeatedly uses the
      # predictor, so the training objective should reflect that"), not the
      # pi0-frozen quantity. Only the single checkpoint iteration is ever
      # overridden in this mode.
    end

    if pure_stochastic_state_event_sink !== nothing
      push!(
        pure_stochastic_state_event_sink,
        (
          iteration = iterations_completed,
          phase = event_phase,
          s_current = s_k,
          R_k = event_R_k,
          M_k = event_M_k,
          tau_k_with_current = event_tau_k_with,
          tau_k_without_current = event_tau_k_without,
          eligible = event_eligible,
          p_k = event_p_k,
          restart_fired = do_restart_state,
          predictor_decision = event_predictor_decision,
          tau_decision = event_tau_decision,
          predictor_only_allowed = event_predictor_only_allowed,
          suppressed_before = event_suppressed_before,
          suppressed_after = event_suppressed_after,
          predictor_trust = event_trust,
          feedback_outcome = event_feedback_outcome,
          branch_a = event_branch_a,
          branch_b = event_branch_b,
          branch_b_fixed = event_branch_b_fixed,
          adaptive_movement_threshold = event_adaptive_movement_threshold,
          adaptive_movement_active = event_adaptive_movement_active,
          ambient_tau = event_ambient_tau,
          ambient_urgency = event_ambient_urgency,
          z_k = event_z_k,
          s_average = NaN,       # filled in below if a restart actually fires
          destination = "none",  # filled in below if a restart actually fires
          D_k = NaN,             # destination disagreement, filled in below
          alpha = NaN,           # REAL interpolation coefficient (only when
                                  # pure_stochastic_state_random_interpolation_destination
                                  # is the active variant and a restart fires)
          s_interpolated = NaN,  # s(z_alpha) at the REAL destination, if random-interp fired
          diag_alpha = NaN,      # counterfactual alpha, drawn from a SEPARATE
                                  # deterministic diagnostic RNG (seeded from
                                  # iterations_completed) -- never touches the
                                  # global rand() stream, so it cannot shift
                                  # downstream Bernoulli restart draws. Lets us
                                  # reconstruct D_k / s(z_alpha) diagnostics on
                                  # ANY destination variant, including runs
                                  # where interpolation was never the active
                                  # policy.
          s_interpolated_diag = NaN,  # s at the counterfactual diag_alpha point
          step_size = step_size,
          primal_weight = primal_weight,
          raw_primal_residual = diag_components === nothing ? NaN : diag_components.raw_primal_residual,
          raw_dual_residual = diag_components === nothing ? NaN : diag_components.raw_dual_residual,
          rel_primal_residual = diag_components === nothing ? NaN : diag_components.rel_primal_residual,
          rel_dual_residual = diag_components === nothing ? NaN : diag_components.rel_dual_residual,
          rel_gap = diag_components === nothing ? NaN : diag_components.rel_gap,
          primal_objective = diag_components === nothing ? NaN : diag_components.primal_objective,
          dual_objective = diag_components === nothing ? NaN : diag_components.dual_objective,
          primal_norm = diag_components === nothing ? NaN : diag_components.primal_norm,
          dual_norm = diag_components === nothing ? NaN : diag_components.dual_norm,
          primal_finite = diag_components === nothing ? true : diag_components.primal_finite,
          dual_finite = diag_components === nothing ? true : diag_components.dual_finite,
          estimated_Tp = last_restart_info.mean_completed_epoch_length,
          n_completed_epochs = last_restart_info.n_completed_epochs,
        ),
      )
    end

    if !do_restart_state
      return RESTART_CHOICE_NO_RESTART
    end

    if emergency_triggered
      # Short-circuits the ordinary average/select-better/random-interpolation
      # destination logic entirely: restarts to the best point seen so far,
      # NOT the current or average iterate (both may already be corrupted by
      # the divergence that triggered this). last_restart_info.stochastic_
      # restart_count and the averaging accumulator are still updated so
      # this is bookkept as a real restart. primal_weight/step_size are
      # NOT touched here (Float64s passed by value) -- the caller in
      # primal_dual_hybrid_gradient.jl must special-case
      # RESTART_CHOICE_EMERGENCY_FALLBACK and restore
      # last_restart_info.best_primal_weight/best_step_size itself instead
      # of running the ordinary compute_new_primal_weight update.
      emergency_destination_label = "emergency_best_point"
      if restart_params.pure_stochastic_state_emergency_use_random_destination
        # Same convention as the existing STOCHASTIC_UNIFORM_PRIMAL_BOUNDS
        # action: primal sampled uniformly over bounds (falling back to the
        # current primal for unbounded coordinates), dual reset to zero,
        # both projected. A totally random point, ignoring progress, per
        # the user's original proposal -- as opposed to the best point.
        old_primal_solution = copy(current_primal_solution)
        sample_uniform_primal_restart!(current_primal_solution, problem, old_primal_solution)
        fill!(current_dual_solution, 0.0)
        project_primal!(current_primal_solution, problem)
        project_dual!(current_dual_solution, problem)
        emergency_destination_label = "emergency_random_point"
      else
        current_primal_solution .= last_restart_info.best_primal_solution
        current_dual_solution .= last_restart_info.best_dual_solution
      end
      if pure_stochastic_state_event_sink !== nothing
        pure_stochastic_state_event_sink[end] = merge(
          pure_stochastic_state_event_sink[end],
          (
            s_average = last_restart_info.best_score,
            destination = emergency_destination_label,
          ),
        )
      end
      reset_solution_weighted_average(solution_weighted_avg)
      update_last_restart_info(
        last_restart_info,
        current_primal_solution, current_dual_solution,
        current_primal_solution, current_dual_solution,
        primal_norm_params, dual_norm_params,
        primal_weight, nothing, restart_length,
      )
      last_restart_info.stochastic_restart_count += 1
      return RESTART_CHOICE_EMERGENCY_FALLBACK
    end

    if restart_params.stochastic_restart_action != STOCHASTIC_RESET_MOMENTUM
      error("PURE_STOCHASTIC_STATE branch only implements STOCHASTIC_RESET_MOMENTUM")
    end
    s_avg = restart_score(
      scaled_problem, qp_cache, termination_criteria,
      avg_primal_solution, avg_dual_solution,
      step_size, primal_weight,
    )

    diag_D_k = NaN
    diag_alpha_value = NaN
    diag_s_interp = NaN
    if pure_stochastic_state_event_sink !== nothing
      # Destination disagreement D_k = ||current-average||_w / (1+||current||_w),
      # using the SAME weighted-norm convention as M_k/progress_merit above.
      # Computed regardless of which destination variant is active.
      diag_D_k = normalize_restart_merit(
        weighted_restart_merit(
          current_primal_solution, avg_primal_solution,
          current_dual_solution, avg_dual_solution,
          primal_norm_params, dual_norm_params,
        ),
        current_primal_solution, current_dual_solution,
        primal_norm_params, dual_norm_params,
      )
      # Counterfactual interpolation point, drawn from an INDEPENDENT
      # deterministic RNG (seeded from iterations_completed only) so this
      # diagnostic draw never consumes from the global rand() stream and
      # cannot shift any subsequent Bernoulli restart decision -- this is
      # what makes the diagnostic safe to compute on every run, including
      # ones where random interpolation is not the active policy.
      diag_alpha_value = Random.rand(Random.Xoshiro(hash((iterations_completed, 0xD1A6))))
      diag_primal = (1 - diag_alpha_value) .* current_primal_solution .+ diag_alpha_value .* avg_primal_solution
      diag_dual   = (1 - diag_alpha_value) .* current_dual_solution   .+ diag_alpha_value .* avg_dual_solution
      diag_s_interp = restart_score(
        scaled_problem, qp_cache, termination_criteria,
        diag_primal, diag_dual, step_size, primal_weight,
      )
    end

    destination_chosen = "average"
    alpha_used = NaN
    real_s_interpolated = NaN
    if restart_params.pure_stochastic_state_random_interpolation_destination
      # z_rand = (1-alpha)*current + alpha*average, alpha~U(0,1). Drawn
      # independent of any KKT score -- no extra restart_score evaluation
      # is required for the decision itself (s_avg above is computed
      # regardless, for diagnostic logging only).
      # Drawn from an INDEPENDENT deterministic stream (seeded from
      # iterations_completed only, never touching Random.default_rng()) so
      # this destination draw cannot shift the Bernoulli restart-decision
      # sequence used elsewhere in this function -- confound identified and
      # removed per user request; the eligibility/Bernoulli randomness
      # (`rand() < p_high` above) is unchanged.
      alpha_used = Random.rand(Random.Xoshiro(hash((iterations_completed, 0xA17A))))
      current_primal_solution .= (1 - alpha_used) .* current_primal_solution .+ alpha_used .* avg_primal_solution
      current_dual_solution   .= (1 - alpha_used) .* current_dual_solution   .+ alpha_used .* avg_dual_solution
      destination_chosen = "random"
      if pure_stochastic_state_event_sink !== nothing
        real_s_interpolated = restart_score(
          scaled_problem, qp_cache, termination_criteria,
          current_primal_solution, current_dual_solution,
          step_size, primal_weight,
        )
      end
    elseif restart_params.pure_stochastic_state_select_better_destination && s_avg > s_k
      # Current iterate scores better than the average -- stay put. The
      # averaging accumulator is still cleared and bookkeeping still
      # updated below, so this remains a real restart event (fresh
      # averaging window begins), not a no-op.
      destination_chosen = "current"
    else
      current_primal_solution .= avg_primal_solution
      current_dual_solution   .= avg_dual_solution
    end
    if pure_stochastic_state_event_sink !== nothing
      pure_stochastic_state_event_sink[end] = merge(
        pure_stochastic_state_event_sink[end],
        (
          s_average = s_avg,
          destination = destination_chosen,
          alpha = alpha_used,
          s_interpolated = real_s_interpolated,
          D_k = diag_D_k,
          diag_alpha = diag_alpha_value,
          s_interpolated_diag = diag_s_interp,
        ),
      )
    end
    reset_solution_weighted_average(solution_weighted_avg)
    update_last_restart_info(
      last_restart_info,
      current_primal_solution,
      current_dual_solution,
      current_primal_solution,
      current_dual_solution,
      primal_norm_params,
      dual_norm_params,
      primal_weight,
      nothing,
      restart_length,
    )
    last_restart_info.stochastic_restart_count += 1
    return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
  end

  # If we have not restarted for a very long time (as a fraction of the
  # iterations completed by the algorithm) then force a restart.
  # A restart is always triggered the first time this function is called,
  # because because restart_params.artificial_restart_threshold is less
  # than or equal to one and iterations_completed == restart_length.

  # Hard circuit breaker for renewal_bootstrap_via_movement_heuristic: check
  # Corollary 3's dispersion criterion against whatever N_window has so far
  # (as soon as >=2 samples exist), on every check while bootstrap is still
  # active (N_window keeps changing, so this is re-evaluated, not just
  # checked once). A FAILING criterion is, per Remark 3, a confident
  # theoretical statement that restarting can only hurt from here -- not
  # weak evidence to be averaged against the (dispersion-blind) movement
  # heuristic's own prior via the blend below. Once tripped, permanently
  # disables the bootstrap branch for the rest of the solve.
  if restart_params.restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD &&
     restart_params.renewal_bootstrap_via_movement_heuristic &&
     restart_params.renewal_bootstrap_dispersion_killswitch &&
     !last_restart_info.renewal_state.bootstrap_movement_disabled &&
     length(last_restart_info.renewal_state.N_window) >= 2
    nw = last_restart_info.renewal_state.N_window
    m = Statistics.mean(nw)
    sigma2 = Statistics.var(nw; corrected = true)
    if !(sigma2 > m^2 - m)
      last_restart_info.renewal_state.bootstrap_movement_disabled = true
    end
  end

  if restart_params.restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD &&
     restart_params.renewal_bootstrap_via_movement_heuristic &&
     !last_restart_info.renewal_state.bootstrap_movement_disabled &&
     length(last_restart_info.renewal_state.N_window) < restart_params.renewal_min_samples &&
     last_restart_info.renewal_state.n_bootstrap_restarts < restart_params.renewal_bootstrap_max_restarts &&
     !(restart_params.renewal_bootstrap_require_valid_s_start &&
       last_restart_info.renewal_state.n_restart_events == 0)
    # Bootstrap phase: replace the crude, deterministic, merit-blind
    # artificial safety net with a genuinely stochastic, state-dependent
    # draw (the movement heuristic's probability formula), so the epoch
    # lengths feeding the first hitting-time samples are randomized instead
    # of following a fixed [1,1,2,4,32,40,...]-style schedule -- verified to
    # be the actual source of the wild early N_hat outliers (see
    # RestartParameters.renewal_bootstrap_via_movement_heuristic's
    # docstring). Not marked as an artificial restart: these epochs are
    # meant to be genuinely usable calibration data, not excluded by
    # renewal_exclude_artificial_epochs the way real artificial-net epochs
    # are. Once enough real samples exist, this branch stops applying and
    # normal (artificial-net-backed) behavior resumes below.
    # Raw merit, not normalized: normalizing (dividing by 1+||z_k||) fixed
    # glass4's over-triggering only partially (2.53x -> 1.26x regression,
    # still real) while measurably weakening 30n20b8's real signal (one
    # seed flipped from a strong win to a 1.06x loss) -- raw merit gave
    # 30n20b8 a much larger, cleaner win (GM=0.432). Reverting to raw and
    # relying on the p_renew blend below for safety instead: the hypothesis
    # being tested is that damping via a real, computed p_renew_estimate
    # (near 0 on an instance like glass4 once even a couple of samples
    # exist) is a more targeted fix than blanket-weakening the merit
    # everywhere, including on instances where the heuristic's full
    # strength is exactly what's earning the win.
    bootstrap_merit = weighted_restart_merit(
      current_primal_solution,
      previous_primal_solution,
      current_dual_solution,
      previous_dual_solution,
      primal_norm_params,
      dual_norm_params,
    )
    p_heuristic_raw = stochastic_restart_probability(
      bootstrap_merit,
      restart_length,
      last_restart_info.stochastic_restart_count;
      p_max = restart_params.stochastic_restart_probability_high,
    ).probability
    # Smooth ramp: ramp=0 at the start of any epoch (restart_length small),
    # ramp=1 once restart_length has grown to renewal_bootstrap_ramp_length.
    # A ramp_length of 0 (default) means ramp=1 always -- unmodified,
    # original behavior. See renewal_bootstrap_ramp_length's docstring.
    ramp = restart_params.renewal_bootstrap_ramp_length <= 0 ? 1.0 :
      min(1.0, restart_length / restart_params.renewal_bootstrap_ramp_length)
    # Fixed-probability override: sidesteps the merit/length coupling in
    # stochastic_restart_probability (effective_length shrinks toward 0
    # when M is small, which can push length_factor back toward 1 even at
    # small restart_length -- exactly the earliest, least-informative
    # checks of a solve). See renewal_bootstrap_fixed_probability's
    # docstring. Still passes through the ramp above when both are set.
    p_heuristic = restart_params.renewal_bootstrap_fixed_probability > 0.0 ?
      ramp * restart_params.renewal_bootstrap_fixed_probability :
      ramp * p_heuristic_raw
    # Early, best-available p_renew estimate from whatever N_window has
    # so far (may be as few as 2 samples -- itself unreliable on its own,
    # but only ever enters at a small, fixed weight; see
    # renewal_bootstrap_blend_alpha's docstring for why the weight is
    # fixed rather than growing to 1).
    p_renew_estimate = length(last_restart_info.renewal_state.N_window) >= 2 ?
      fit_p_renew(last_restart_info.renewal_state.N_window) : 0.0
    alpha = restart_params.renewal_bootstrap_blend_alpha
    p_k_bootstrap = alpha * p_renew_estimate + (1.0 - alpha) * p_heuristic
    proposed = rand() < p_k_bootstrap
    # Progress veto: accept a movement-heuristic proposal only if
    # s_cur < s_start, the SAME restart-score quantities (and the same
    # s_at_last_restart epoch-start reference) that record_restart_event!
    # already uses to decide whether an epoch is informative (censored).
    # Verified directly on glass4: the damaging bootstrap restart fired
    # purely on merit while s_cur (1.29e-2) was WORSE than s_start
    # (1.15e-2) -- exactly the state this veto blocks. Only ever applied
    # to movement-heuristic proposals here; ADAPTIVE_NORMALIZED and the
    # main (post-bootstrap) renewal decision branch below are untouched.
    # s_start defaults to Inf before the first restart of the solve, so
    # the always-necessary first restart is never vetoed.
    s_cur_probe = NaN
    s_start_probe = last_restart_info.renewal_state.s_at_last_restart
    vetoed = false
    fired = false
    if proposed
      last_restart_info.renewal_state.n_movement_proposals += 1
      s_cur_probe = restart_params.renewal_bootstrap_require_progress_gate ?
        restart_score(
          scaled_problem, qp_cache, termination_criteria,
          current_primal_solution, current_dual_solution,
          step_size, primal_weight,
        ) : NaN
      gate_pass = !restart_params.renewal_bootstrap_require_progress_gate ||
        s_cur_probe < s_start_probe
      if gate_pass
        # Ablation only: veto exactly this one occasion if it is the FIRST
        # would-have-fired draw of the whole solve, then never again -- see
        # renewal_bootstrap_veto_first_restart's docstring. A dedicated
        # one-time flag is required here rather than checking
        # n_bootstrap_restarts == 0, since that counter does not advance on
        # a vetoed draw and would otherwise cause this to fire every time.
        if restart_params.renewal_bootstrap_veto_first_restart &&
           !last_restart_info.renewal_state.first_movement_restart_vetoed
          vetoed = true
          last_restart_info.renewal_state.first_movement_restart_vetoed = true
        else
          fired = true
        end
      else
        vetoed = true
        last_restart_info.renewal_state.n_movement_vetoes += 1
      end
    end
    if verbosity >= 2
      Printf.@printf(
        "Bootstrap check | N_window_len=%d | disabled=%s | p_heuristic=%.4f | p_renew_est=%.4f | p_k=%.4f | proposed=%s | vetoed=%s | s_cur=%.4e | s_start=%.4e | fired=%s | n_accepted=%d | n_proposals=%d | n_vetoes=%d\n",
        length(last_restart_info.renewal_state.N_window),
        last_restart_info.renewal_state.bootstrap_movement_disabled,
        p_heuristic, p_renew_estimate, p_k_bootstrap, proposed, vetoed,
        s_cur_probe, s_start_probe, fired,
        last_restart_info.renewal_state.n_bootstrap_restarts,
        last_restart_info.renewal_state.n_movement_proposals,
        last_restart_info.renewal_state.n_movement_vetoes,
      )
    end
    if fired
      do_restart = true
      movement_restart_fired = true
      last_restart_info.renewal_state.n_bootstrap_restarts += 1
    end
  elseif !restart_params.disable_artificial_restart &&
     restart_params.restart_scheme != NO_RESTARTS && restart_length >=
     restart_params.artificial_restart_threshold * iterations_completed
    do_restart = true
    artificial_restart = true
  end
  # Decide if we are going to reset to average.
  if restart_params.restart_scheme == NO_RESTARTS
    reset_to_average = false
    candidate_localized_gap = nothing
  else
    localized_duality_gaps = compute_localized_duality_gaps(
      problem,
      current_primal_solution,
      current_dual_solution,
      avg_primal_solution,
      avg_dual_solution,
      primal_norm_params,
      dual_norm_params,
      last_restart_info,
      restart_params.use_approximate_localized_duality_gap,
    )
    reset_to_average = should_reset_to_average(
      localized_duality_gaps.gap_at_current,
      localized_duality_gaps.distance_traveled_by_current,
      localized_duality_gaps.gap_at_average,
      localized_duality_gaps.distance_traveled_by_average,
      restart_params.restart_to_current_metric,
    )

    if reset_to_average
      candidate_localized_gap = localized_duality_gaps.gap_at_average
      candidate_distance_traveled =
        localized_duality_gaps.distance_traveled_by_average
    else
      candidate_localized_gap = localized_duality_gaps.gap_at_current
      candidate_distance_traveled =
        localized_duality_gaps.distance_traveled_by_current
    end
    # RENEWAL_STOCHASTIC_THRESHOLD uses the same current-vs-average
    # destination choice as every other scheme (should_reset_to_average,
    # just above) rather than forcing average unconditionally. R_k/s_k
    # (computed below from current_primal_solution/current_dual_solution)
    # do not depend on this choice, so decoupling destination from the
    # renewal-timing decision does not change WHEN a restart is triggered
    # -- only where it lands once triggered. See the RestartScheme
    # docstring for why this was changed from the originally frozen
    # always-average destination: forcing average was costing real
    # performance against ADAPTIVE_NORMALIZED's smarter destination choice
    # on instances where the calibrated p_renew correctly stays near zero.
  end

  if !do_restart
    # Decide if we are going to do a restart.
    if restart_params.restart_scheme == ADAPTIVE_NORMALIZED
      do_restart = should_do_adaptive_restart_normalized_duality_gap(
        problem,
        primal_norm_params,
        dual_norm_params,
        candidate_localized_gap,
        candidate_distance_traveled,
        restart_params,
        last_restart_info,
        restart_params.use_approximate_localized_duality_gap,
        primal_weight,
      )

      if !do_restart && restart_params.bellman_predictor_addon_to_adaptive_normalized
        # Per explicit user request: does ADDING predictor-driven stochastic
        # restarts on top of AdaptiveNormalized's own deterministic trigger
        # help an already-competitive controller? Mirrors predictor-as-tau's
        # eligibility+Bernoulli(p_high) semantics exactly (same collapsed
        # decision boundary, same lag-5 R_k/movement_ratio machinery,
        # reused here via the SAME renewal_state buffers although this
        # scheme never otherwise touches them) -- but layered as a pure
        # addition on AdaptiveNormalized, never overriding its own restart.
        s_k_addon = restart_score(
          scaled_problem, qp_cache, termination_criteria,
          current_primal_solution, current_dual_solution,
          step_size, primal_weight,
        )
        R_k_addon = renewal_stagnation_ratio!(
          last_restart_info.renewal_state, s_k_addon, restart_params.renewal_stagnation_lag_checks,
        )
        update_R_window!(
          last_restart_info.renewal_state, R_k_addon, restart_params.renewal_R_window_size,
        )
        m_k_addon = weighted_restart_merit(
          current_primal_solution, previous_primal_solution,
          current_dual_solution, previous_dual_solution,
          primal_norm_params, dual_norm_params,
        )
        movement_ratio_addon = renewal_movement_ratio!(
          last_restart_info.renewal_state, m_k_addon, restart_params.renewal_stagnation_lag_checks,
        )
        predictor_fires_addon = isfinite(R_k_addon) && isfinite(movement_ratio_addon) && (
          (s_k_addon > 0.3408626046024681) ||
          (R_k_addon <= 3.7897117531530005 && movement_ratio_addon <= 1.3433767803941825)
        )
        if predictor_fires_addon && rand() < restart_params.stochastic_restart_probability_high
          do_restart = true
        end
      end

    elseif (
      restart_params.restart_scheme == ADAPTIVE_LOCALIZED ||
      restart_params.restart_scheme == ADAPTIVE_DISTANCE
    ) && last_restart_info.last_restart_localized_duality_gap == nothing
      do_restart = true # automatically restart if no restarts have occurred
    elseif restart_params.restart_scheme == ADAPTIVE_LOCALIZED
      do_restart = should_do_localized_adaptive_restart(
        candidate_localized_gap,
        restart_length,
        restart_params,
        last_restart_info,
      )
    elseif restart_params.restart_scheme == ADAPTIVE_DISTANCE
      do_restart = should_do_distance_based_adaptive_restart(
        candidate_localized_gap,
        candidate_distance_traveled,
        restart_length,
        restart_params,
        last_restart_info,
        primal_weight,
      )
    elseif restart_params.restart_scheme == FIXED_FREQUENCY &&
           restart_params.restart_frequency_if_fixed <= restart_length
      do_restart = true
    elseif restart_params.restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD
      s_k = restart_score(
        scaled_problem,
        qp_cache,
        termination_criteria,
        current_primal_solution,
        current_dual_solution,
        step_size,
        primal_weight,
      )

      if restart_params.renewal_merit_kind == RENEWAL_MERIT_RAW_DISPLACEMENT
        # The draft paper's own literal R_k (Eq. 5): single-step
        # primal-dual displacement, computed from iterates already in
        # scope -- no extra evaluation, matching its "no additional cost"
        # claim. See RenewalMeritKind's docstring.
        R_k = norm(current_primal_solution .- previous_primal_solution) +
              norm(current_dual_solution .- previous_dual_solution)
      else
        # R_k = s_k / s_{k-w_c}, the lag-w_c stagnation ratio (see
        # renewal_stagnation_ratio!'s docstring for why this replaced the
        # earlier distance-normalized gap ratio).
        R_k = renewal_stagnation_ratio!(
          last_restart_info.renewal_state,
          s_k,
          restart_params.renewal_stagnation_lag_checks,
        )
      end

      update_R_window!(
        last_restart_info.renewal_state,
        R_k,
        restart_params.renewal_R_window_size,
      )

      movement_heuristic_merit = if restart_params.renewal_use_movement_probability_when_gated
        weighted_restart_merit(
          current_primal_solution,
          previous_primal_solution,
          current_dual_solution,
          previous_dual_solution,
          primal_norm_params,
          dual_norm_params,
        )
      else
        0.0
      end

      stochastic_do_restart = renewal_restart_decision(
        R_k,
        last_restart_info.renewal_state,
        restart_params,
        s_k,
        termination_criteria.eps_optimal_absolute,
        movement_heuristic_merit,
        restart_length,
        last_restart_info.stochastic_restart_count,
      )

      # Additive, not substitutive: also evaluate ADAPTIVE_NORMALIZED's own
      # (deterministic, proven) trigger, and restart if EITHER fires. This
      # guarantees the method cannot do structurally worse than the
      # baseline's own restart timing -- when the renewal calibration
      # correctly finds low dispersion (p_renew stays near 0, per
      # Corollary 3), this reduces to exactly ADAPTIVE_NORMALIZED; the
      # stochastic component only ever ADDS restarts beyond that baseline,
      # and only when the online calibration has evidence to justify it.
      # See the RestartScheme docstring for the measurement that motivated
      # this (removing ADAPTIVE_NORMALIZED's trigger entirely left nothing
      # but the crude artificial safety net on low-dispersion instances).
      # Ablation: renewal_disable_deterministic_trigger skips this entirely,
      # isolating the stochastic mechanism's own performance from the
      # additive-OR safety net (see its docstring). do_restart is then
      # driven by the stochastic decision alone (plus the artificial
      # restart trigger above, unless that is separately disabled too).
      if !restart_params.renewal_disable_deterministic_trigger
        deterministic_do_restart = should_do_adaptive_restart_normalized_duality_gap(
          problem,
          primal_norm_params,
          dual_norm_params,
          candidate_localized_gap,
          candidate_distance_traveled,
          restart_params,
          last_restart_info,
          restart_params.use_approximate_localized_duality_gap,
          primal_weight,
        )
      end
      do_restart = stochastic_do_restart || deterministic_do_restart

      if verbosity >= 4
        Printf.@printf(
          "  RENEWAL_STOCHASTIC_THRESHOLD | R_k=%.3e | s_k=%.3e | p_renew=%.3e | N=%d | do_restart=%s\n",
          R_k,
          s_k,
          last_restart_info.renewal_state.p_renew,
          length(last_restart_info.renewal_state.N_window),
          do_restart,
        )
      end
    end
  end

  if !do_restart
    return RESTART_CHOICE_NO_RESTART
  else
    if restart_params.restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD
      # Restart-event hitting-time proxy: recorded for EVERY restart of
      # this scheme, regardless of which trigger fired (stochastic,
      # deterministic, or artificial) -- see record_restart_event!'s
      # docstring. s_cur is evaluated fresh at the (rare) restart event
      # itself, not reused from the decision section above, so this stays
      # correct even when the artificial trigger fired without the
      # RENEWAL_STOCHASTIC_THRESHOLD decision branch ever running.
      s_cur_for_event = restart_score(
        scaled_problem,
        qp_cache,
        termination_criteria,
        current_primal_solution,
        current_dual_solution,
        step_size,
        primal_weight,
      )
      event = record_restart_event!(
        last_restart_info.renewal_state,
        s_cur_for_event,
        iterations_completed,
        termination_criteria.eps_optimal_absolute,
        restart_params.renewal_N_window_size,
        restart_params.renewal_min_samples,
        restart_params.renewal_min_epoch_length,
        restart_params.renewal_min_relative_improvement,
        restart_params.renewal_outlier_cap_multiple,
        artificial_restart,
        restart_params.renewal_exclude_artificial_epochs,
        restart_params.renewal_use_second_order_fit,
        restart_params.renewal_require_dispersion_criterion,
        restart_params.renewal_require_leave_one_out_robust,
        restart_params.renewal_leave_one_out_min_ratio,
      )
      if renewal_event_sink !== nothing
        trigger_type = artificial_restart ? "artificial" :
          movement_restart_fired ? "movement" :
          (stochastic_do_restart ? "stochastic" : "deterministic")
        push!(
          renewal_event_sink,
          (
            iteration = iterations_completed,
            L = event.L,
            s_start = event.s_start,
            s_cur = event.s_cur,
            N_hat = event.N_hat,
            censored = event.censored,
            trigger_type = trigger_type,
            p_renew = last_restart_info.renewal_state.p_renew,
            stochastic_do_restart = stochastic_do_restart,
            deterministic_do_restart = deterministic_do_restart,
            artificial_restart = artificial_restart,
            stochastic_branch = last_restart_info.renewal_state.last_decision_branch,
          ),
        )
      end
    end

    always_interp_restart = restart_params.restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD &&
      restart_params.renewal_always_random_interpolation &&
      !artificial_restart

    stochastic_only_restart = !always_interp_restart &&
      restart_params.restart_scheme == RENEWAL_STOCHASTIC_THRESHOLD &&
      restart_params.renewal_stochastic_only_random_interpolation &&
      !artificial_restart &&
      (@isdefined stochastic_do_restart) && stochastic_do_restart &&
      !((@isdefined deterministic_do_restart) && deterministic_do_restart)

    if stochastic_only_restart || always_interp_restart
      # C1's random-interpolation destination. If always_interp_restart:
      # applied to EVERY restart of this scheme, including ones the
      # deterministic AdaptiveNormalized trigger fired -- this DOES change
      # the deterministic backbone's own destination, by explicit request,
      # to test directly whether it helps. If stochastic_only_restart
      # instead: applied ONLY to a restart fired exclusively via the
      # stochastic layer, leaving any deterministic-triggered restart's
      # destination untouched. Independent RNG stream (never touches
      # Random.default_rng()), same convention as PURE_STOCHASTIC_STATE's
      # own destination.
      if verbosity >= 4
        print(always_interp_restart ? "  Restarted to random interpolation (always)" :
          "  Restarted to random interpolation (stochastic-only)")
      end
      alpha_used = Random.rand(Random.Xoshiro(hash((iterations_completed, 0xA17A))))
      current_primal_solution .= (1 - alpha_used) .* current_primal_solution .+ alpha_used .* avg_primal_solution
      current_dual_solution .= (1 - alpha_used) .* current_dual_solution .+ alpha_used .* avg_dual_solution
    elseif reset_to_average
      if verbosity >= 4
        print("  Restarted to average")
      end
      current_primal_solution .= avg_primal_solution
      current_dual_solution .= avg_dual_solution
    else
      # Current point is much better than average point.
      if verbosity >= 4
        print("  Restarted to current")
      end
    end

    if verbosity >= 4
      print(" after ", rpad(restart_length, 4), " iterations")
      if artificial_restart
        println("*")
      else
        println("")
      end
    end

    # Track restart provenance so artificial (safety-net) restarts are never
    # silently counted as theory-driven / scheme-driven ones.
    if artificial_restart
      last_restart_info.artificial_restart_count += 1
    else
      last_restart_info.controller_restart_count += 1
    end

    reset_solution_weighted_average(solution_weighted_avg)

    update_last_restart_info(
      last_restart_info,
      current_primal_solution,
      current_dual_solution,
      avg_primal_solution,
      avg_dual_solution,
      primal_norm_params,
      dual_norm_params,
      primal_weight,
      candidate_localized_gap,
      restart_length,
    )

    if reset_to_average
      return RESTART_CHOICE_RESTART_TO_AVERAGE
    else
      return RESTART_CHOICE_WEIGHTED_AVERAGE_RESET
    end
  end
end

"""
Given the current primal weight and restart information, returns a recomputed
primal weight.

# Inputs:
- `last_restart_info::RestartInfo`: Information on the last restart point.
- `primal_weight::Float64`: The primal weight is the ratio of step sizes
  between the dual and primal.
- `primal_weight_update_smoothing::Float64`: Parameter that decides how smoothed
  the primal weight updates should be.
- `verbosity::Int64`: Output level.
# Output:
The new primal weight.
"""
function compute_new_primal_weight(
  last_restart_info::RestartInfo,
  primal_weight::Float64,
  primal_weight_update_smoothing::Float64,
  verbosity::Int64,
)
  primal_distance = last_restart_info.primal_distance_moved_last_restart_period
  dual_distance = last_restart_info.dual_distance_moved_last_restart_period
  # Note that the choice of eps() is arbitrary. It could have been eps()*100 or
  # eps()/100. It is just to avoid the case when dual_distance or
  # primal_distance equals zero.
  if primal_distance > eps() && dual_distance > eps()
    new_primal_weight_estimate = dual_distance / primal_distance
    # Exponential moving average.
    # If primal_weight_update_smoothing = 1.0 then there is no smoothing.
    # If primal_weight_update_smoothing = 0.0 then the primal_weight is frozen.
    log_primal_weight =
      primal_weight_update_smoothing * log(new_primal_weight_estimate) +
      (1 - primal_weight_update_smoothing) * log(primal_weight)

    primal_weight = exp(log_primal_weight)
    if verbosity >= 4
      Printf.@printf "  New computed primal weight is %.2e\n" primal_weight
    end

    return primal_weight
  else
    return primal_weight
  end
end

function update_last_restart_info(
  last_restart_info::RestartInfo,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  avg_primal_solution::Vector{Float64},
  avg_dual_solution::Vector{Float64},
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  primal_weight::Float64,
  candidate_localized_gap::Union{Nothing,OptimalObjectiveBoundResult},
  restart_length::Int64,
)
  # TODO: Define anchor points and only update these anchor points
  # when a nonartifical restart occurs. This should give better primal weight
  # update performance. The reason I add this comment is that I have noticed
  # that it looks like there is sometimes interaction between the primal
  # weights and restart scheme which causes cycling like behaviour.

  last_restart_info.primal_distance_moved_last_restart_period =
    weighted_norm(
      avg_primal_solution - last_restart_info.primal_solution,
      primal_norm_params,
    ) / sqrt(primal_weight)
  last_restart_info.dual_distance_moved_last_restart_period =
    weighted_norm(
      avg_dual_solution - last_restart_info.dual_solution,
      dual_norm_params,
    ) * sqrt(primal_weight)
  last_restart_info.primal_solution .= current_primal_solution
  last_restart_info.dual_solution .= current_dual_solution

  last_restart_info.last_restart_length = restart_length
  last_restart_info.last_restart_localized_duality_gap = candidate_localized_gap

  # Online T_p estimator (per user request): Welford incremental mean of
  # completed restart-epoch lengths, generic across every restart scheme.
  last_restart_info.n_completed_epochs += 1
  last_restart_info.mean_completed_epoch_length +=
    (restart_length - last_restart_info.mean_completed_epoch_length) /
    last_restart_info.n_completed_epochs

end

"""
A simple string name for a PointType.
"""
function point_type_label(point_type::PointType)
  if point_type == POINT_TYPE_CURRENT_ITERATE
    return "current"
  elseif point_type == POINT_TYPE_AVERAGE_ITERATE
    return "average"
  elseif point_type == POINT_TYPE_ITERATE_DIFFERENCE
    return "difference"
  else
    return "unknown PointType"
  end
end

"""
Logging for when the algorithm terminates.
"""
function generic_final_log(
  problem::QuadraticProgrammingProblem,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  last_iteration_stats::IterationStats,
  verbosity::Int64,
  iteration::Int64,
  termination_reason::TerminationReason,
)
  if verbosity >= 1
    print("Terminated after $iteration iterations: ")
    println(termination_reason_to_string(termination_reason))
  end

  method_specific_stats = last_iteration_stats.method_specific_stats
  if verbosity >= 3
    for convergence_information in last_iteration_stats.convergence_information
      Printf.@printf(
        "For %s candidate:\n",
        point_type_label(convergence_information.candidate_type)
      )
      # Print more decimal places for the primal and dual objective.
      Printf.@printf(
        "Primal objective: %f, ",
        convergence_information.primal_objective
      )
      Printf.@printf(
        "dual objective: %f, ",
        convergence_information.dual_objective
      )
      Printf.@printf(
        "corrected dual objective: %f \n",
        convergence_information.corrected_dual_objective
      )
    end
    if haskey(method_specific_stats, "estimated_lower_bound") &&
       haskey(method_specific_stats, "estimated_upper_bound")
      Printf.@printf(
        "Estimated optimal objective range: [%f, %f] \n",
        method_specific_stats["estimated_lower_bound"],
        method_specific_stats["estimated_upper_bound"],
      )
    end
    Printf.@printf(
      "Lagrangian value: %f \n",
      method_specific_stats["lagrangian_value"],
    )
  end
  if verbosity >= 4
    Printf.@printf(
      "Time (seconds):\n - Basic algorithm: %.2e\n - Full algorithm:  %.2e\n",
      method_specific_stats["time_spent_doing_basic_algorithm"],
      last_iteration_stats.cumulative_time_sec,
    )
  end

  if verbosity >= 7
    for convergence_information in last_iteration_stats.convergence_information
      print_infinity_norms(convergence_information)
    end
    print_variable_and_constraint_hardness(
      problem,
      current_primal_solution,
      current_dual_solution,
    )
  end
end

function update_objective_bound_estimates(
  method_specific_stats::Dict{String,Float64},
  problem::QuadraticProgrammingProblem,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  primal_norm_weights::AbstractVector{Float64},
  dual_norm_weights::AbstractVector{Float64},
)
  # TODO: Use better estimates of the distance to optimality.
  # TODO: Once these better estimates are developed do a study.
  estimated_primal_distance_to_optimality =
    max(1e-8, weighted_norm(current_primal_solution, primal_norm_weights))
  estimated_dual_distance_to_optimality =
    max(1e-8, weighted_norm(current_dual_solution, dual_norm_weights))

  estimated_local_duality_gap = compute_localized_duality_gap(
    problem,
    current_primal_solution,
    current_dual_solution,
    primal_norm_weights / estimated_primal_distance_to_optimality^2,
    dual_norm_weights / estimated_dual_distance_to_optimality^2,
    1.0,
    MAX_NORM,
    false, # don't compute this approximately
  )

  method_specific_stats["lagrangian_value"] =
    estimated_local_duality_gap.lagrangian_value
  method_specific_stats["estimated_lower_bound"] =
    estimated_local_duality_gap.lower_bound_value
  method_specific_stats["estimated_upper_bound"] =
    estimated_local_duality_gap.upper_bound_value
end

function select_initial_primal_weight(
  problem::QuadraticProgrammingProblem,
  primal_norm_params::AbstractVector{Float64},
  dual_norm_params::AbstractVector{Float64},
  primal_importance::Float64,
  verbosity::Int64,
)
  rhs_vec_norm = weighted_norm(problem.right_hand_side, dual_norm_params)
  obj_vec_norm = weighted_norm(problem.objective_vector, primal_norm_params)
  if obj_vec_norm > 0.0 && rhs_vec_norm > 0.0
    # Note that the units of the objective vector are
    # (objective units / x units) and the units of the right hand side are
    # (objective units / y units). Therefore the units of
    # obj_vec_norm / rhs_vec_norm are (y units / x units).
    # Note that this arguement is somewhat handwavy because each component of x
    # could have different physical units. For example, one objective
    # coefficient could be cost per widget and another could be cost per
    # factory.
    primal_weight = primal_importance * (obj_vec_norm / rhs_vec_norm)
  else
    primal_weight = primal_importance
  end
  if verbosity >= 6
    println("Initial primal weight = $primal_weight")
  end
  return primal_weight
end

# The gradient of the Lagrangian with respect to primal variables. This is
# objective_matrix * primal_solution + objective_vector -
# constraint_matrix' * dual_solution, i.e., the value of the reduced costs
# if we wanted dual feasibilty to hold exactly.
function compute_primal_gradient(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
)
  return compute_primal_gradient_from_dual_product(
    problem,
    primal_solution,
    problem.constraint_matrix' * dual_solution,
  )
end

function compute_primal_gradient_from_dual_product(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector{Float64},
  dual_product::AbstractVector{Float64},
)
  return problem.objective_matrix * primal_solution .+
         problem.objective_vector .- dual_product
end

function compute_dual_gradient(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector{Float64},
)
  return problem.right_hand_side .- problem.constraint_matrix * primal_solution
end

function compute_lagrangian_value(
  problem::QuadraticProgrammingProblem,
  primal_solution::AbstractVector{Float64},
  dual_solution::AbstractVector{Float64},
)
  return 0.5 *
         dot(primal_solution, problem.objective_matrix * primal_solution) +
         dot(primal_solution, problem.objective_vector) -
         dot(primal_solution, problem.constraint_matrix' * dual_solution) +
         dot(dual_solution, problem.right_hand_side) +
         problem.objective_constant
end
