Plateau-and-wall instances (Section 1.1, Theorem 1 and Appendix C of the paper)
==============================================================================

Files
  wallA_n{1000..5000}.mps   family A: reduced cost delta = 0.01 for every n
  wallB_n{1000..5000}.mps   family B: delta = 0.5/sqrt(n)
  gen_wall_instances.py     generator (--dims, --walls for several wall variables,
                            --delta, --delta0, --outdir)
  check_wall_pdhg.py        reference PDHG (fixed steps, no preconditioning) for
                            three restart schemes; needs numpy and scipy
  check_results.txt         output of the reference check on the files above

Model:  min -delta*w   s.t.  sum_j x_j >= n/2,  w >= 0 (redundant row),  0 <= x, w <= 1.
Optimum: w = 1, value -delta.  The row "w >= 0" never binds; it only stops the
empty-column presolve of FirstOrderLp.jl from fixing w at its bound before the solve.

Generating other sizes (from the repository root)
    mkdir -p gen_wall_instances/scale
    python gen_wall_instances/gen_wall_instances.py --dims 1000 10000 100000 \
      --outdir gen_wall_instances/scale

Settings of Theorem 1
  The theorem assumes a fixed step size and tau = sigma.  In FirstOrderLp this means
  no diagonal preconditioning, a constant step size, and the primal weight fixed at 1:

    julia --project=scripts scripts/solve_qp.jl --method pdhg \
      --instance_path gen_wall_instances/wallA_n1000.mps --output_dir out \
      --relative_optimality_tol 1e-4 --absolute_optimality_tol 1e-4 \
      --l_inf_ruiz_iterations 0 --pock_chambolle_rescaling false \
      --l2_norm_rescaling false --step_size_policy constant \
      --scale_invariant_initial_primal_weight false --primal_importance 1.0 \
      --primal_weight_update_smoothing 0.0

  All three groups of options are needed.  With PDLP's default initial primal weight
  ||c||/||b||, the primal step tau is so large that w reaches the wall in one step: with
  the default settings, PDLP solves wallA_n1000 in 5 iterations and wallB_n1000 and
  wallB_n10000 in 8 iterations.  Pock-Chambolle rescaling alone would also divide the
  dense row by sqrt(n) and remove the sqrt(n) growth in family A.

  run_wall.py (repository root) runs PDLP, sPDLP, sPDLP with snapping and the
  snap-only ablation with these settings, and compares them with MOSEK and HiGHS;
  see section 6.2 of README.md.

What to expect under these settings
  PDLP and sPDLP without snapping need about 1/(tau*delta) iterations (about
  111*sqrt(n) in family A, about 2.2*n in family B).  Their restarts go to convex
  combinations of past iterates, so by Theorem 1(i) they cannot skip the plateau.
  Snapping moves w to its upper bound with probability 1/2 at each restart; in our
  runs from n = 1000 to 100000 it needed between 9 and 640 iterations, depending on
  the seed and not on n.  In the reference check,
  restarting to a random bound of w at rate 1/f needs about 12 iterations for every n.
