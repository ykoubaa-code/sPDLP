Plateau-and-wall instances (Theorem 1 and Appendix C of ICLR2027.tex)
=====================================================================

Files
  wallA_n{1000..5000}.mps   family A: reduced cost delta = 0.01 for every n
  wallB_n{1000..5000}.mps   family B: delta = 0.5/sqrt(n)
  gen_wall_instances.py     generator (--dims, --walls for several wall variables, --delta, --delta0)
  check_wall_pdhg.py        reference PDHG (fixed steps, no preconditioning) for the three schemes
  check_results.txt         output of the reference check

Model:  min -delta*w   s.t.  sum_j x_j >= n/2,  w >= 0 (redundant row),  0 <= x, w <= 1.
Optimum: w = 1, value -delta.  The row "w >= 0" never binds; it only stops the
empty-column presolve of FirstOrderLp.jl from fixing w at its bound before the solve.

Which family to run how
  Family A reproduces the hypotheses of Theorem 1 (fixed step, norm sqrt(n)): run it
  without diagonal preconditioning and with a constant step size, e.g.

    julia --project=scripts scripts/solve_qp.jl --method pdhg \
      --instance_path wallA_n1000.mps --output_dir out \
      --relative_optimality_tol 1e-4 --absolute_optimality_tol 1e-4 \
      --l_inf_ruiz_iterations 0 --pock_chambolle_rescaling false \
      --l2_norm_rescaling false --step_size_policy constant

  With default settings Pock-Chambolle rescaling divides the dense row by sqrt(n),
  which removes the sqrt(n) growth in family A.  Family B keeps a growing plateau
  under the default settings, because delta itself shrinks like 1/sqrt(n).

What to expect (reference PDHG, check_results.txt)
  plain PDHG and restarts to averages need about 1/(tau*delta) iterations
  (about 111*sqrt(n) in family A, about 2.2*n in family B); restarting to a random
  bound of w at rate 1/f needs about 12 iterations for every n.
  The restart action of sPDLP moves to convex combinations of past iterates, so by
  Theorem 1(i) it cannot skip the plateau either; the gain needs a restart that sets
  w to a random bound (schemes G or C of Appendix C).
