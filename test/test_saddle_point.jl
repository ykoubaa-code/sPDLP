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

@testset "test_saddle_point" begin
  # Define problems that we will use for tests
  lp2 = deepcopy(example_lp())
  lp2.objective_vector = [0.0, 0.0, 0.0, 0.0]

  lp3 = deepcopy(example_lp())
  lp3.right_hand_side = [0.0, 0.0, 0.0]

  lp4 = deepcopy(lp3)
  lp4.variable_upper_bound = [Inf, Inf, Inf, Inf]

  lp5 = deepcopy(lp4)
  lp5.variable_lower_bound = [0.0, 0.0, 0.0, 1.0]

  qp = deepcopy(lp2)
  qp.objective_matrix[1, 1] = 1.0

  @testset "test_select_initial_primal_weight" begin
    verbosity = 0
    lp1 = example_lp()
    primal_importance = 1.3
    primal_weight = FirstOrderLp.select_initial_primal_weight(
      lp1,
      [1.0, 1.0, 1.0, 1.0],
      [1.0, 1.0, 1.0],
      primal_importance,
      verbosity,
    )
    @test primal_weight ==
          primal_importance * norm([5.0, 2.0, 1.0, 1.0], 2) /
          norm([12.0, 7.0, 1.0], 2)

    primal_weight = FirstOrderLp.select_initial_primal_weight(
      lp2,
      [1.0, 1.0, 1.0, 1.0],
      [1.0, 1.0, 1.0],
      primal_importance,
      verbosity,
    )
    @test primal_weight == primal_importance

    primal_weight = FirstOrderLp.select_initial_primal_weight(
      lp3,
      [1.0, 1.0, 1.0, 1.0],
      [1.0, 1.0, 1.0],
      primal_importance,
      verbosity,
    )
    @test primal_weight == primal_importance
  end

  @testset "test_compute_langragian_value" begin
    lp = example_lp()
    @test FirstOrderLp.compute_lagrangian_value(lp, zeros(4), zeros(3)) == -14.0
    qp = example_qp()
    @test FirstOrderLp.compute_lagrangian_value(qp, [1.0, 1.0], [0.0]) == 0.5
    @test FirstOrderLp.compute_lagrangian_value(qp, [1.0, 1.0], [1.0]) == 1.5
    @test FirstOrderLp.compute_lagrangian_value(qp, [0.25, 0.0], [0.0]) ==
          -0.125
  end

  @testset "Stochastic restart policy (Theorem 2 / Corollary 4)" begin
    # RestartParameters with only (threshold, p_high, p_low) varying; the
    # remaining fields are fixed to arbitrary valid values since this testset
    # never runs a solve.
    make_params(; threshold, p_high, p_low) = FirstOrderLp.construct_restart_parameters(
      FirstOrderLp.STOCHASTIC_RESTART,
      FirstOrderLp.GAP_OVER_DISTANCE_SQUARED,
      100,    # restart_frequency_if_fixed
      0.5,    # artificial_restart_threshold
      0.1,    # sufficient_reduction_for_restart
      0.8,    # necessary_reduction_for_restart
      0.5,    # primal_weight_update_smoothing
      false,  # use_approximate_localized_duality_gap
      threshold,
      p_high,
      p_low,
      FirstOrderLp.STOCHASTIC_RESET_MOMENTUM,
      1.5,    # stochastic_restart_primal_residual_rel_tol
      1e-6,   # stochastic_restart_primal_residual_abs_tol
      0.7,    # stochastic_restart_linesearch_gamma
      1e-6,   # stochastic_restart_linesearch_alpha_min
      1e-2,   # stochastic_restart_best_point_distance_threshold
      false,  # stochastic_restart_use_best_point_gate
      FirstOrderLp.RENEWAL_THRESHOLD,  # renewal_policy_mode
      0.05,   # renewal_p0
      0.85,   # renewal_q
      2.0,    # renewal_milestone_factor
      12,     # renewal_N_window_size
      32,     # renewal_R_window_size
      5,      # renewal_min_samples
      5,      # renewal_stagnation_lag_checks
      false,  # disable_artificial_restart
    )

    @testset "merit <= tau: restart probability is zero, no restart occurs" begin
      params = make_params(threshold = 1.0, p_high = 1.0, p_low = 0.0)
      # Exactly at the threshold uses the "<=" branch (p_low), per (8): the
      # decision is merit_value > threshold ? p_high : p_low.
      @test !any(
        FirstOrderLp.should_do_stochastic_restart(1.0, params) for _ = 1:500
      )
      @test !any(
        FirstOrderLp.should_do_stochastic_restart(0.2, params) for _ = 1:500
      )
    end

    @testset "merit > tau: the configured p_max (p_high) is used" begin
      # p_high = 1.0 makes the decision deterministic: every draw above
      # threshold must restart.
      params = make_params(threshold = 1.0, p_high = 1.0, p_low = 0.0)
      @test all(
        FirstOrderLp.should_do_stochastic_restart(1.0 + 1e-9, params) for
        _ = 1:500
      )
      @test all(
        FirstOrderLp.should_do_stochastic_restart(5.0, params) for _ = 1:500
      )
    end

    @testset "p_max = 1: a restart definitely occurs above threshold" begin
      params = make_params(threshold = 0.1, p_high = 1.0, p_low = 0.0)
      @test all(
        FirstOrderLp.should_do_stochastic_restart(10.0, params) for _ = 1:1000
      )
    end

    @testset "p_max = 0: no stochastic restart occurs, even above threshold" begin
      params = make_params(threshold = 0.1, p_high = 0.0, p_low = 0.0)
      @test !any(
        FirstOrderLp.should_do_stochastic_restart(10.0, params) for
        _ = 1:1000
      )
    end

    @testset "normalize_restart_merit: m_k = disp / (1 + ||z_k||_omega)" begin
      primal_norm_params = [1.0, 1.0]
      dual_norm_params = [1.0]
      current_primal = [3.0, 4.0]
      current_dual = [0.0]
      displacement = 2.5
      # ||z_k||_omega = sqrt(1*3^2 + 1*4^2 + 1*0^2) = 5.0
      expected = displacement / (1.0 + 5.0)
      computed = FirstOrderLp.normalize_restart_merit(
        displacement,
        current_primal,
        current_dual,
        primal_norm_params,
        dual_norm_params,
      )
      @test computed ≈ expected atol = 1e-12

      # Zero displacement is always exactly zero merit, regardless of scale.
      @test FirstOrderLp.normalize_restart_merit(
        0.0,
        current_primal,
        current_dual,
        primal_norm_params,
        dual_norm_params,
      ) == 0.0
    end

    @testset "SolutionWeightedAverage: restart-to-average semantics" begin
      avg = FirstOrderLp.initialize_solution_weighted_average(2, 1)
      # Weighted average of three distinct points with distinct weights.
      FirstOrderLp.add_to_solution_weighted_average(avg, [1.0, 2.0], [3.0], 1.0)
      FirstOrderLp.add_to_solution_weighted_average(avg, [5.0, 6.0], [7.0], 2.0)
      FirstOrderLp.add_to_solution_weighted_average(avg, [9.0, -2.0], [1.0], 0.5)

      expected_primal =
        ([1.0, 2.0] * 1.0 + [5.0, 6.0] * 2.0 + [9.0, -2.0] * 0.5) /
        (1.0 + 2.0 + 0.5)
      expected_dual =
        ([3.0] * 1.0 + [7.0] * 2.0 + [1.0] * 0.5) / (1.0 + 2.0 + 0.5)

      avg_primal, avg_dual = FirstOrderLp.compute_average(avg)
      @test avg_primal ≈ expected_primal atol = 1e-12
      @test avg_dual ≈ expected_dual atol = 1e-12
      @test avg.sum_primal_solutions_count == 3
      @test avg.sum_dual_solutions_count == 3

      # This is the exact quantity a stochastic restart assigns to
      # (current_primal_solution, current_dual_solution): the
      # STOCHASTIC_RESET_MOMENTUM branch of run_restart_scheme does
      # current_primal_solution .= avg_primal_solution -- an exact array
      # copy, not an approximation -- immediately followed by resetting the
      # accumulator below.
      FirstOrderLp.reset_solution_weighted_average(avg)
      @test avg.sum_primal_solutions == zeros(2)
      @test avg.sum_dual_solutions == zeros(1)
      @test avg.sum_primal_solutions_count == 0
      @test avg.sum_dual_solutions_count == 0
      @test avg.sum_primal_solution_weights == 0.0
      @test avg.sum_dual_solution_weights == 0.0

      # After a reset, accumulating a single new point makes that point its
      # own average: the accumulator retains no pre-restart history, which
      # is Remark 2's precondition for treating restart epochs as i.i.d.
      FirstOrderLp.add_to_solution_weighted_average(avg, [4.0, -4.0], [2.0], 1.0)
      avg_primal2, avg_dual2 = FirstOrderLp.compute_average(avg)
      @test avg_primal2 == [4.0, -4.0]
      @test avg_dual2 == [2.0]
    end
  end

  @testset "RENEWAL_STOCHASTIC_THRESHOLD (frozen final method)" begin
    lp = example_lp()
    renewal_scaled_problem = FirstOrderLp.rescale_problem(0, false, nothing, 0, lp)
    renewal_problem = renewal_scaled_problem.scaled_qp
    renewal_qp_cache = FirstOrderLp.cached_quadratic_program_info(lp)
    renewal_termination_criteria = FirstOrderLp.construct_termination_criteria()
    renewal_primal_size = length(renewal_problem.variable_lower_bound)
    renewal_dual_size = length(renewal_problem.right_hand_side)
    renewal_step_size = 0.1
    renewal_primal_weight = 1.0
    renewal_primal_norm_params, renewal_dual_norm_params = FirstOrderLp.define_norms(
      renewal_primal_size,
      renewal_dual_size,
      renewal_step_size,
      renewal_primal_weight,
    )

    make_renewal_params(;
      scheme = FirstOrderLp.RENEWAL_STOCHASTIC_THRESHOLD,
      policy_mode = FirstOrderLp.RENEWAL_THRESHOLD,
      p0 = 0.05,
      q = 0.85,
      min_samples = 5,
      N_window_size = 12,
      R_window_size = 32,
      stagnation_lag_checks = 5,
      disable_artificial = true,
    ) = FirstOrderLp.construct_restart_parameters(
      scheme,
      FirstOrderLp.GAP_OVER_DISTANCE_SQUARED,
      100,    # restart_frequency_if_fixed
      0.5,    # artificial_restart_threshold
      0.1,    # sufficient_reduction_for_restart
      0.8,    # necessary_reduction_for_restart
      0.5,    # primal_weight_update_smoothing
      false,  # use_approximate_localized_duality_gap
      1.0,    # stochastic_restart_threshold (unused by this scheme)
      1.0,    # stochastic_restart_probability_high (unused)
      0.0,    # stochastic_restart_probability_low (unused)
      FirstOrderLp.STOCHASTIC_RESET_MOMENTUM,
      1.5, 1e-6, 0.7, 1e-6, 1e-2, false,
      policy_mode,
      p0,
      q,
      2.0,    # renewal_milestone_factor
      N_window_size,
      R_window_size,
      min_samples,
      stagnation_lag_checks,
      disable_artificial,
    )

    """Builds a RenewalCalibrationState with a given R_window and p_renew,
    plus enough N_window entries that current_p_k reports p_renew (not the
    p0 bootstrap value)."""
    function state_with_R_window(R_vals::Vector{Float64}, p_renew::Float64)
      state = FirstOrderLp.create_renewal_calibration_state()
      for r in R_vals
        push!(state.R_window, r)
      end
      for _ = 1:5
        push!(state.N_window, 1)
      end
      state.p_renew = p_renew
      return state
    end

    @testset "1. Other schemes are unaffected: NO_RESTARTS untouched, renewal_state stays pristine" begin
      avg = FirstOrderLp.initialize_solution_weighted_average(
        renewal_primal_size,
        renewal_dual_size,
      )
      FirstOrderLp.add_to_solution_weighted_average(
        avg,
        fill(0.5, renewal_primal_size),
        fill(0.5, renewal_dual_size),
        1.0,
      )
      last_restart_info = FirstOrderLp.create_last_restart_info(
        renewal_problem,
        zeros(renewal_primal_size),
        zeros(renewal_dual_size),
      )
      params = make_renewal_params(scheme = FirstOrderLp.NO_RESTARTS)

      result = FirstOrderLp.run_restart_scheme(
        renewal_scaled_problem,
        renewal_qp_cache,
        renewal_termination_criteria,
        avg,
        fill(0.6, renewal_primal_size),
        fill(0.6, renewal_dual_size),
        fill(0.55, renewal_primal_size),
        fill(0.55, renewal_dual_size),
        last_restart_info,
        10,
        renewal_primal_norm_params,
        renewal_dual_norm_params,
        renewal_step_size,
        renewal_primal_weight,
        0,
        params,
      )

      @test result == FirstOrderLp.RESTART_CHOICE_NO_RESTART
      @test last_restart_info.renewal_state.n_restart_events == 0
      @test isempty(last_restart_info.renewal_state.N_window)
      @test isempty(last_restart_info.renewal_state.R_window)
      @test last_restart_info.renewal_state.p_renew == 0.0
      @test last_restart_info.controller_restart_count == 0
      @test last_restart_info.artificial_restart_count == 0
    end

    @testset "2. R_k <= tau_k: restart probability is exactly zero" begin
      state = state_with_R_window(collect(1.0:10.0), 0.7)
      params = make_renewal_params(p0 = 0.0, q = 0.85, min_samples = 5)
      tau = FirstOrderLp.current_tau_k(state, params.renewal_q)
      @test !any(
        FirstOrderLp.renewal_restart_decision(tau, state, params) for _ = 1:1000
      )
      @test !any(
        FirstOrderLp.renewal_restart_decision(tau - 4.0, state, params) for
        _ = 1:1000
      )
    end

    @testset "3. R_k > tau_k: restart probability is exactly p_k" begin
      state = state_with_R_window(collect(1.0:10.0), 0.5)
      params = make_renewal_params(p0 = 0.0, q = 0.85, min_samples = 5)
      tau = FirstOrderLp.current_tau_k(state, params.renewal_q)
      n_trials = 20000
      n_restarts = count(
        _ -> FirstOrderLp.renewal_restart_decision(tau + 100.0, state, params),
        1:n_trials,
      )
      @test isapprox(n_restarts / n_trials, 0.5; atol = 0.02)
    end

    @testset "4. p_k is always in [0,1]" begin
      bootstrap_state = FirstOrderLp.create_renewal_calibration_state()
      @test 0.0 <= FirstOrderLp.current_p_k(bootstrap_state, 0.05, 5) <= 1.0

      fitted_state = FirstOrderLp.create_renewal_calibration_state()
      for _ = 1:5
        push!(fitted_state.N_window, 10)
      end
      fitted_state.p_renew = FirstOrderLp.fit_p_renew(fitted_state.N_window)
      @test 0.0 <= FirstOrderLp.current_p_k(fitted_state, 0.05, 5) <= 1.0
    end

    @testset "5. p_k = 0: stochastic restart never fires" begin
      state = state_with_R_window(collect(1.0:10.0), 0.0)
      params = make_renewal_params(p0 = 0.0, q = 0.5, min_samples = 5)
      @test !any(
        FirstOrderLp.renewal_restart_decision(1000.0, state, params) for
        _ = 1:1000
      )
    end

    @testset "6. p_k = 1 and R_k > tau_k: stochastic restart always fires" begin
      state = state_with_R_window(collect(1.0:10.0), 1.0)
      params = make_renewal_params(p0 = 0.0, q = 0.85, min_samples = 5)
      @test all(
        FirstOrderLp.renewal_restart_decision(1000.0, state, params) for
        _ = 1:1000
      )
    end

    @testset "7 & 8. Restart applies the chosen destination exactly, and resets the averaging epoch" begin
      # RENEWAL_STOCHASTIC_THRESHOLD uses the same current-vs-average
      # destination choice as every other scheme (should_reset_to_average),
      # not a forced always-average destination -- see the RestartScheme
      # docstring. So this test checks both outcomes generically instead of
      # asserting one fixed destination.
      avg = FirstOrderLp.initialize_solution_weighted_average(
        renewal_primal_size,
        renewal_dual_size,
      )
      point1 = fill(0.3, renewal_primal_size)
      dpoint1 = fill(0.2, renewal_dual_size)
      point2 = fill(0.7, renewal_primal_size)
      dpoint2 = fill(0.6, renewal_dual_size)
      FirstOrderLp.add_to_solution_weighted_average(avg, point1, dpoint1, 1.0)
      FirstOrderLp.add_to_solution_weighted_average(avg, point2, dpoint2, 1.0)
      expected_avg_primal, expected_avg_dual = FirstOrderLp.compute_average(avg)

      original_current_primal = fill(0.9, renewal_primal_size)
      original_current_dual = fill(0.9, renewal_dual_size)
      current_primal = copy(original_current_primal)
      current_dual = copy(original_current_dual)
      last_restart_info = FirstOrderLp.create_last_restart_info(
        renewal_problem,
        zeros(renewal_primal_size),
        zeros(renewal_dual_size),
      )
      # p0 = 1.0 with min_samples effectively unreachable forces a
      # deterministic restart via RENEWAL_CONSTANT, without needing to
      # control the internally-computed R_k.
      params = make_renewal_params(
        policy_mode = FirstOrderLp.RENEWAL_CONSTANT,
        p0 = 1.0,
        min_samples = 1_000_000,
        disable_artificial = true,
      )

      result = FirstOrderLp.run_restart_scheme(
        renewal_scaled_problem,
        renewal_qp_cache,
        renewal_termination_criteria,
        avg,
        current_primal,
        current_dual,
        fill(0.85, renewal_primal_size),
        fill(0.85, renewal_dual_size),
        last_restart_info,
        10,
        renewal_primal_norm_params,
        renewal_dual_norm_params,
        renewal_step_size,
        renewal_primal_weight,
        0,
        params,
      )

      @test result in (
        FirstOrderLp.RESTART_CHOICE_RESTART_TO_AVERAGE,
        FirstOrderLp.RESTART_CHOICE_WEIGHTED_AVERAGE_RESET,
      )
      if result == FirstOrderLp.RESTART_CHOICE_RESTART_TO_AVERAGE
        @test current_primal ≈ expected_avg_primal atol = 1e-12
        @test current_dual ≈ expected_avg_dual atol = 1e-12
      else
        @test current_primal ≈ original_current_primal atol = 1e-12
        @test current_dual ≈ original_current_dual atol = 1e-12
      end
      @test avg.sum_primal_solutions_count == 0
      @test avg.sum_dual_solutions_count == 0
      @test avg.sum_primal_solutions == zeros(renewal_primal_size)
      @test avg.sum_dual_solutions == zeros(renewal_dual_size)
      @test last_restart_info.controller_restart_count == 1
      @test last_restart_info.artificial_restart_count == 0
    end

    @testset "9. N_hat updates only when a valid (non-censored) restart event is recorded" begin
      state = FirstOrderLp.create_renewal_calibration_state()
      epsilon = 1e-4

      # L_min = 1 here: this test is about the valid/censored bookkeeping,
      # not the separate L_min guard, which test 12 covers on its own.
      L_min = 1

      # First event: establishes the epoch-start reference only; there is no
      # prior restart to measure an epoch from, so no N_hat yet.
      FirstOrderLp.record_restart_event!(state, 1.0, 100, epsilon, 12, 5, L_min)
      @test isempty(state.N_window)
      p_before = state.p_renew

      # Censored: s_cur (1.2) >= s_start (1.0) -- no net improvement over the
      # epoch, so no well-defined rate to extrapolate; must not fabricate an
      # N_hat, and p_renew must not change.
      FirstOrderLp.record_restart_event!(state, 1.2, 150, epsilon, 12, 5, L_min)
      @test isempty(state.N_window)
      @test state.p_renew == p_before
      @test state.n_censored_events == 1

      # Five genuine improving events (halving s_cur each time), 20
      # iterations apart. Each should add exactly one N_hat, matching the
      # exact projected-hitting-time formula.
      s = 1.2
      iter = 150
      expected_Ns = Float64[]
      for _ = 1:5
        s_start = s
        s = s / 2.0
        iter += 20
        push!(expected_Ns, 20 * log(s_start / epsilon) / log(s_start / s))
        FirstOrderLp.record_restart_event!(state, s, iter, epsilon, 12, 5, L_min)
      end
      @test length(state.N_window) == 5
      @test isapprox(state.N_window, expected_Ns, rtol = 1e-10)
      @test state.p_renew == FirstOrderLp.fit_p_renew(state.N_window)
    end

    @testset "9b. Epochs shorter than L_min are censored regardless of improvement" begin
      state = FirstOrderLp.create_renewal_calibration_state()
      epsilon = 1e-4
      L_min = 20

      FirstOrderLp.record_restart_event!(state, 1.0, 100, epsilon, 12, 5, L_min)
      # Genuine improvement (0.5 < 1.0) but only 5 iterations elapsed: must
      # still be censored -- L_min guards against noise amplification from
      # short epochs, a different failure mode from s_cur >= s_start.
      FirstOrderLp.record_restart_event!(state, 0.5, 105, epsilon, 12, 5, L_min)
      @test isempty(state.N_window)
      @test state.n_censored_events == 1

      # Same improvement, but now 20 iterations elapsed (L == L_min): not censored.
      FirstOrderLp.record_restart_event!(state, 0.25, 125, epsilon, 12, 5, L_min)
      @test length(state.N_window) == 1
    end

    @testset "10. tau_k is computed from the intended recent R history" begin
      state = FirstOrderLp.create_renewal_calibration_state()
      for r in [3.0, 1.0, 4.0, 1.0, 5.0]
        push!(state.R_window, r)
      end
      @test FirstOrderLp.current_tau_k(state, 0.6) ==
            FirstOrderLp.renewal_empirical_quantile(state.R_window, 0.6)

      # R_window respects its own cap (H), independent of N_window/restart events.
      capped_state = FirstOrderLp.create_renewal_calibration_state()
      for r in 1.0:40.0
        FirstOrderLp.update_R_window!(capped_state, r, 5)
      end
      @test length(capped_state.R_window) == 5
      @test capped_state.R_window == collect(36.0:40.0)
    end

    @testset "11. The random seed makes stochastic runs reproducible" begin
      state = state_with_R_window(collect(1.0:10.0), 0.4)
      params = make_renewal_params(p0 = 0.0, q = 0.5, min_samples = 5)

      Random.seed!(42)
      sequence_1 =
        [FirstOrderLp.renewal_restart_decision(20.0, state, params) for _ = 1:200]
      Random.seed!(42)
      sequence_2 =
        [FirstOrderLp.renewal_restart_decision(20.0, state, params) for _ = 1:200]
      @test sequence_1 == sequence_2
    end
  end
end
