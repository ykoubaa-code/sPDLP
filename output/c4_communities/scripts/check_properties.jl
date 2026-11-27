# Checks the properties of LP (pagerank-coupled-walls) on the instances given
# as arguments: ||K||_2 against sqrt(N), x(1) > 0 with sum 1, the conditions
# that make every wall reduced cost exactly -delta at every dual feasible
# point, and the PageRank share of the second community at w = 0 and w = 1.
# Usage: julia --project=scripts check_properties.jl instance.mps ...
import FirstOrderLp
using LinearAlgebra, SparseArrays, Random

function norm2_estimate(K; iterations = 300)
  v = normalize!(randn(MersenneTwister(0), size(K, 2)))
  s = 0.0
  for _ in 1:iterations
    u = K' * (K * v)
    s = sqrt(norm(u))
    v = u / norm(u)
  end
  return s
end

for path in ARGS
  lp = FirstOrderLp.qps_reader_to_standard_form(path)
  K = lp.constraint_matrix
  N = count(isinf, lp.variable_lower_bound)          # free x
  k = size(K, 2) - N
  # Standard form puts the equality row l1 first, then the PageRank rows.
  pr = 2:N+1
  A = K[pr, 1:N]                                     # I - d S
  E = K[pr, N+1:end]                                 # eps * B (signs per row)
  rhs = lp.right_hand_side[pr]
  delta = -lp.objective_vector[N+1]
  # x(w) solves the PageRank rows with equality: A x = rhs - E w.
  x0 = A \ rhs
  x1 = A \ (rhs - E * ones(k))
  half = N ÷ 2
  # Dual feasibility for free x with zero cost: A' y + mu 1 = 0.  With
  # 1' A = (1 - d) 1' (column sums), y = -mu/(1 - d) 1 is the unique solution,
  # and the wall reduced costs are -delta - E' y = -delta when 1' E = 0.
  colsum = vec(sum(A, dims = 1))
  @info "instance" path N k delta
  println("  ||K||_2 = ", round(norm2_estimate(K), digits = 3),
          "   sqrt(N) = ", round(sqrt(N), digits = 3),
          "   ||I - dS||_2 = ", round(norm2_estimate(A), digits = 3))
  println("  column sums of I - dS: min ", minimum(colsum), " max ", maximum(colsum))
  println("  max |1' column of a wall| = ", maximum(abs.(vec(sum(E, dims = 1)))))
  println("  wall reduced costs at y = const: ",
          extrema(lp.objective_vector[N+1:end] - E' * fill(-1.0, N)))
  println("  x(1): min ", minimum(x1), "  sum ", sum(x1))
  println("  share of the second community: w = 0 ", sum(x0[half+1:end]),
          "   w = 1 ", sum(x1[half+1:end]))
end
