# Appendix C.4 table on the two-community instances (gen_pagerank_wall.py
# --communities 50): sPDLP+snap (seeds 11, 22, 33), sPDLP, PDLP with the
# setting of Theorem 1, MOSEK and HiGHS (dual simplex).  1 h and 1M iteration
# limits.  Same cuts as the first table: at N = 1e5 sPDLP and PDLP only for
# k = 1 and no HiGHS; at N = 3e4 HiGHS for k > 1 only if it solves k = 1.
# Skips every run that already has a result.  Usage:  & .\c4com_table.ps1
$C4 = Split-Path $PSScriptRoot
$REPO = Split-Path (Split-Path $C4)
$DIR = "$C4\runs"
# Julia 1.6.7 (solver) and 1.11 (MOSEK, HiGHS) as installed by juliaup.
$J16 = "$env:USERPROFILE\.julia\juliaup\julia-1.6.7+0.x64.w64.mingw32\bin\julia.exe"
$J11 = "$env:USERPROFILE\.julia\juliaup\julia-1.11.8+0.x64.w64.mingw32\bin\julia.exe"
$TH = "--l_inf_ruiz_iterations 0 --l2_norm_rescaling false --pock_chambolle_rescaling false --step_size_policy constant --scale_invariant_initial_primal_weight false --primal_importance 1.0 --primal_weight_update_smoothing 0.0"
$CF = "--method pdhg --verbosity 1 --relative_optimality_tol 1e-4 --absolute_optimality_tol 1e-4 --iteration_limit 1000000 --time_sec_limit 3600 $TH"

function InstanceName($size, $walls) { "pagerank_n${size}_l1one_free_com50_bal_w$walls" }

function EnsureInstance($size, $walls) {
  if (-not (Test-Path "$DIR\$(InstanceName $size $walls).mps")) {
    python "$REPO\gen_wall_instances\gen_pagerank_wall.py" --nodes $size --l1_scale one --free_x `
      --walls $walls --delta 0.001 --coupling balanced --communities 50 --outdir $DIR | Out-Null
  }
}

function RunPdlp($size, $walls, $label, $extra) {
  $name = InstanceName $size $walls
  $out = "$DIR\o_${name}_$label"
  if (Get-ChildItem "$out\*_summary.json" -ErrorAction SilentlyContinue) { return }
  $a = "--project=`"$REPO\scripts`" `"$REPO\scripts\solve_qp.jl`" --instance_path `"$DIR\$name.mps`" --output_dir `"$out`" $CF $extra"
  # Run inside the output folder, so each run keeps its own convergence_score_log.txt.
  New-Item -ItemType Directory -Force $out | Out-Null
  $mem = & "$PSScriptRoot\peakmem_cap.ps1" -Exe $J16 -ArgLine $a -WorkDir $out -LogFile "$DIR\${name}_$label.log"
  $sum = Get-ChildItem "$out\*_summary.json" -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($sum) {
    $d = Get-Content $sum.FullName -Raw | ConvertFrom-Json
    $wv = Get-Content "$out\${name}_primal.txt" -ErrorAction SilentlyContinue | Select-Object -Last $walls | ForEach-Object { [double]$_ }
    $wmin = if ($wv) { ($wv | Measure-Object -Minimum).Minimum } else { "?" }
    "{0,-42} {1,-10} {2,-10} iters={3,-9} time={4,8:N1}s obj={5,-12} min_w={6:N4} | {7}" -f $name, $label,
      ($d.termination_reason -replace 'TERMINATION_REASON_', ''), $d.iteration_count, $d.solve_time_sec,
      $d.solution_stats.convergence_information[0].primal_objective, $wmin, $mem
  } else { "{0,-42} {1,-10} FAILED | {2}" -f $name, $label, $mem }
}

# Returns $true when the solver reached optimality.
function RunCommercial($size, $walls, $solver, $extra) {
  $name = InstanceName $size $walls
  $log = "$DIR\${name}_$solver.log"
  # Test-Path first: Select-String on a missing file aborts the statement.
  if (-not ((Test-Path $log) -and (Select-String -Path $log -Pattern 'obj=' -Quiet))) {
    $mem = & "$PSScriptRoot\peakmem_cap.ps1" -Exe $J11 -ArgLine "`"$REPO\run_wall_mosek_native.jl`" `"$DIR\$name.mps`" $solver tol=1e-4 $extra" -WorkDir $DIR -LogFile $log
    $line = Get-Content $log -ErrorAction SilentlyContinue | Select-String "obj=" | Select-Object -Last 1
    if ($line) { Write-Host ("{0}  | {1}" -f ($line.Line -replace '\s+', ' '), $mem) }
    else { Write-Host ("{0,-42} {1,-16} FAILED | {2}" -f $name, $solver, $mem) }
  }
  # ' OPTIMAL ' with spaces, so that NOT_OPTIMAL does not match.
  return [bool]((Test-Path $log) -and (Select-String -Path $log -Pattern ' OPTIMAL ' -Quiet))
}

function RunSnap($size, $walls) {
  foreach ($seed in 11, 22, 33) {
    RunPdlp $size $walls "snap_s$seed" "--restart_scheme stochastic_restart_best_destination --with_snapping true --seed $seed"
  }
}

foreach ($size in 10000, 30000) {
  $highsSolved = $true
  foreach ($walls in 1, 8, 32) {
    EnsureInstance $size $walls
    RunSnap $size $walls
    RunPdlp $size $walls "spdlp_s11" "--restart_scheme stochastic_restart_best_destination --seed 11"
    RunPdlp $size $walls "pdlp" "--restart_scheme adaptive_normalized"
    $null = RunCommercial $size $walls "mosek_presolve" "rc"
    if ($highsSolved) { $highsSolved = RunCommercial $size $walls "highs" "" }
  }
}
# N = 1e5: snapping for every k first, then sPDLP and PDLP at k = 1, then MOSEK.
foreach ($walls in 1, 8, 32) { EnsureInstance 100000 $walls; RunSnap 100000 $walls }
RunPdlp 100000 1 "spdlp_s11" "--restart_scheme stochastic_restart_best_destination --seed 11"
RunPdlp 100000 1 "pdlp" "--restart_scheme adaptive_normalized"
foreach ($walls in 1, 8, 32) { $null = RunCommercial 100000 $walls "mosek_presolve" "rc" }
"DONE"
