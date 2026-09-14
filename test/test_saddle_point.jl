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
end
