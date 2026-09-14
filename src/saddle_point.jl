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
  Initial stochastic merit value used to normalize M2.
  A value <= 0 means it has not been initialized yet.
  """
  stochastic_initial_merit::Float64
  "How many time a stochastic restart was performed"
  stochastic_restart_count::Int64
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
    0.0,
    1.0,
   copy(primal_solution),
   copy(dual_solution),
   Inf,
   0.0,
   0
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
"""
@enum RestartScheme NO_RESTARTS FIXED_FREQUENCY ADAPTIVE_NORMALIZED ADAPTIVE_LOCALIZED ADAPTIVE_DISTANCE STOCHASTIC_RESTART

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


function update_best_restart_point!(
  last_restart_info::RestartInfo,
  current_primal_solution::AbstractVector{Float64},
  current_dual_solution::AbstractVector{Float64},
  current_score::Float64,
  verbosity::Int64,
)

  if current_score < last_restart_info.best_score 
    last_restart_info.best_score = current_score
    last_restart_info.best_primal_solution .= current_primal_solution
    last_restart_info.best_dual_solution .= current_dual_solution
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
  do_restart = false
  normalized_candidate_gap =
    get_gap(candidate_localized_gap) / candidate_distance_traveled
  normalized_last_restart_gap =
    get_gap(last_restart) / distance_traveled_last_restart
  gap_reduction_ratio = normalized_candidate_gap / normalized_last_restart_gap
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

function stochastic_restart_decision(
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

  do_restart = rand() < restart_probability

  return (
    do_restart = do_restart,
    probability = restart_probability,
    merit_factor = merit_factor,
    length_factor = length_factor,
    effective_length = effective_length,
    activation = activation,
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

    merit_value = compute_restart_merit(
      current_primal_solution,
      previous_primal_solution,
      current_dual_solution,
      previous_dual_solution,
    )

    #New merit function
    residual_merit_value = new_restart_merit(
      scaled_problem,
      qp_cache,
      termination_criteria,
      avg_primal_solution,
      avg_dual_solution,
      step_size,
      primal_weight,
      POINT_TYPE_AVERAGE_ITERATE,
    )

    weight_merit = weighted_restart_merit(
      current_primal_solution,
      previous_primal_solution,
      current_dual_solution, 
      previous_dual_solution,
      primal_norm_params,
      dual_norm_params,
      )

    initial_merit = initialize_stochastic_initial_merit!(
      last_restart_info,
      weight_merit,
    )
    
    merit_opt = opt_restart_merit(
      current_primal_solution,
      current_dual_solution,
      primal_norm_params,
      dual_norm_params,
      last_restart_info,
    )
    normalized_weight_merit = normalized_stochastic_merit!(
      last_restart_info,
      weight_merit,
    )
    
    #do_restart, probability_rate, phi_M, length_factor, tau_eff =
    #sm_do_stochastic_restart(
    #  weight_merit,
    #  initial_merit,
    #  restart_length,
    #  restart_params.stochastic_restart_threshold,
    #  restart_params.stochastic_restart_probability_high,
    #  2000.0,
    #)
#
    #if verbosity >= 2 && iterations_completed % 500 == 0
    #  Printf.@printf(
    #    "STOCH_CHECK iter=%d | restart_len=%d | M2=%.3e | M0=%.3e | phi=%.3e | len_factor=%.3e | tau_eff=%.3e | p=%.3e\n",
    #    iterations_completed,
    #    restart_length,
    #    weight_merit,
    #    initial_merit,
    #    phi_M,
    #    length_factor,
    #    tau_eff,
    #    probability_rate,
    #  )
    #end
    #do_restart, probability_rate = should_do_stochastic_restart(
    #  weight_merit, 
    #  distance_to_best, 
    #  restart_params,
    #  verbosity,
    #)
    restart_count_used = last_restart_info.stochastic_restart_count

    restart_result = stochastic_restart_decision(
      weight_merit,
      restart_length,
      restart_count_used;
      p_max = restart_params.stochastic_restart_probability_high,
      base_length = 200.0,
    )

    if (!restart_result.do_restart)
      return RESTART_CHOICE_NO_RESTART
    end
    

    if verbosity >= 2
      Printf.@printf(
        "Stochastic restart triggered with merit %.2e after %d iterations\n",
        weight_merit,
        restart_length,
      )

      Printf.@printf(
        "STOCHASTIC RESTART CHECK | M=%.3e | L=%d | r=%d | h=%.3e | tau=%.3e | p=%.3e\n",
        weight_merit,
        restart_length,
        restart_count_used,
        restart_result.length_factor,
        restart_result.effective_length,
        restart_result.probability,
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
  # If we have not restarted for a very long time (as a fraction of the
  # iterations completed by the algorithm) then force a restart.
  # A restart is always triggered the first time this function is called,
  # because because restart_params.artificial_restart_threshold is less
  # than or equal to one and iterations_completed == restart_length.
  
  if restart_params.restart_scheme != NO_RESTARTS && restart_length >=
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
    end
  end

  if !do_restart
    return RESTART_CHOICE_NO_RESTART
  else
    if reset_to_average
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
