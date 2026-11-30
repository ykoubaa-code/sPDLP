# Appendix C.4 / Figure 1 panel A beyond N = 1e5 on the two-community
# instances, same settings and limits as c4com_table.ps1, one size after the
# other (default 3e5, 5e5, 7e5, 1e6).  Per size: sPDLP+snap seed 11 and MOSEK
# at k = 1 first (MOSEK under the 13 GB / 32 GB memory cap, to record whether
# it fits), then the other snapping runs, then sPDLP and PDLP at k = 1, then
# MOSEK at k = 8 and 32 only if it solved k = 1.  No HiGHS (it already fails
# at N = 3e4).  Skips every run that already has a result.  Once a run stops
# without optimality (time or iteration limit, out of memory), the same solver
# (same label and k; for MOSEK any k) is not run at the larger sizes: the run
# is recorded as failed in <instance>_<label>.skipped instead.
# Usage:  & .\c4com_large.ps1 [-Sizes 300000, 500000]
param([int[]]$Sizes = @(300000, 500000, 700000, 1000000))
$C4 = Split-Path $PSScriptRoot
$REPO = Split-Path (Split-Path $C4)
$DIR = "$C4\runs"
# Julia 1.6.7 (solver) and 1.11 (MOSEK, HiGHS) as installed by juliaup.
$J16 = "$env:USERPROFILE\.julia\juliaup\julia-1.6.7+0.x64.w64.mingw32\bin\julia.exe"
$J11 = "$env:USERPROFILE\.julia\juliaup\julia-1.11.8+0.x64.w64.mingw32\bin\julia.exe"
$TH = "--l_inf_ruiz_iterations 0 --l2_norm_rescaling false --pock_chambolle_rescaling false --step_size_policy constant --scale_invariant_initial_primal_weight false --primal_importance 1.0 --primal_weight_update_smoothing 0.0"
$CF = "--method pdhg --verbosity 1 --relative_optimality_tol 1e-4 --absolute_optimality_tol 1e-4 --iteration_limit 1000000 --time_sec_limit 3600 $TH"
# The functions below read the current size $N of the loop at the end.

function InstanceName($walls) { "pagerank_n${N}_l1one_free_com50_bal_w$walls" }

function EnsureInstance($walls) {
  if (-not (Test-Path "$DIR\$(InstanceName $walls).mps")) {
    python "$REPO\gen_wall_instances\gen_pagerank_wall.py" --nodes $N --l1_scale one --free_x `
      --walls $walls --delta 0.001 --coupling balanced --communities 50 --outdir $DIR | Out-Null
  }
}

function RunPdlp($walls, $label, $extra) {
  $name = InstanceName $walls
  $out = "$DIR\o_${name}_$label"
  if (Get-ChildItem "$out\*_summary.json" -ErrorAction SilentlyContinue) { return }
  $a = "--project=`"$REPO\scripts`" `"$REPO\scripts\solve_qp.jl`" --instance_path `"$DIR\$name.mps`" --output_dir `"$out`" $CF $extra"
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

# Returns $true when MOSEK reached optimality.
function RunMosek($walls) {
  $name = InstanceName $walls
  $log = "$DIR\${name}_mosek_presolve.log"
  if (-not (Test-Path $log)) {
    $mem = & "$PSScriptRoot\peakmem_cap.ps1" -Exe $J11 -NoSkip -ArgLine "`"$REPO\run_wall_mosek_native.jl`" `"$DIR\$name.mps`" mosek_presolve tol=1e-4 rc" -WorkDir $DIR -LogFile $log
    $line = Get-Content $log -ErrorAction SilentlyContinue | Select-String "obj=" | Select-Object -Last 1
    if ($line) { Write-Host ("{0}  | {1}" -f ($line.Line -replace '\s+', ' '), $mem) }
    else { Write-Host ("{0,-42} mosek_presolve   FAILED | {1}" -f $name, $mem) }
  }
  # ' OPTIMAL ' with spaces, so that NOT_OPTIMAL does not match.
  return [bool]((Test-Path $log) -and (Select-String -Path $log -Pattern ' OPTIMAL ' -Quiet))
}

# Why a solver failed, by "label|k" (PDLP runs) or "mosek", from the smaller sizes.
$failed = @{}

function Skip($walls, $label, $why) {
  $name = InstanceName $walls
  Set-Content "$DIR\${name}_$label.skipped" "not run: $why"
  # Write-Host, so that Mosek still returns only a [bool].
  Write-Host ("{0,-42} {1,-10} SKIPPED ({2})" -f $name, $label, $why)
}

# RunPdlp unless the same run failed at a smaller size; records a failure.
function Pdlp($walls, $label, $extra) {
  $key = "$label|$walls"
  if ($failed[$key]) { Skip $walls $label $failed[$key]; return }
  RunPdlp $walls $label $extra
  $sum = Get-ChildItem "$DIR\o_$(InstanceName $walls)_$label\*_summary.json" -ErrorAction SilentlyContinue | Select-Object -First 1
  $reason = if ($sum) { (Get-Content $sum.FullName -Raw | ConvertFrom-Json).termination_reason -replace 'TERMINATION_REASON_', '' } else { "no result (out of memory?)" }
  if ($reason -ne 'OPTIMAL') { $failed[$key] = "$reason at N = $N" }
}

# RunMosek unless MOSEK failed at a smaller size; returns $true when solved.
function Mosek($walls) {
  if ($failed["mosek"]) { Skip $walls "mosek_presolve" $failed["mosek"]; return $false }
  $ok = RunMosek $walls
  if (-not $ok) { $failed["mosek"] = "not solved (time limit or out of memory) at N = $N" }
  return $ok
}

$snap = "--restart_scheme stochastic_restart_best_destination --with_snapping true --seed"
foreach ($N in $Sizes) {
  EnsureInstance 1
  Pdlp 1 "snap_s11" "$snap 11"
  $mosekSolved = Mosek 1
  Pdlp 1 "snap_s22" "$snap 22"
  Pdlp 1 "snap_s33" "$snap 33"
  foreach ($walls in 8, 32) {
    EnsureInstance $walls
    foreach ($seed in 11, 22, 33) { Pdlp $walls "snap_s$seed" "$snap $seed" }
  }
  Pdlp 1 "spdlp_s11" "--restart_scheme stochastic_restart_best_destination --seed 11"
  Pdlp 1 "pdlp" "--restart_scheme adaptive_normalized"
  if ($mosekSolved) { foreach ($walls in 8, 32) { $null = Mosek $walls } }
  # MOSEK at k = 8 and 32 are not run when it fails k = 1: record them.
  else { foreach ($walls in 8, 32) { if (-not $failed["mosek"]) { break }; Skip $walls "mosek_presolve" $failed["mosek"] } }
}
"DONE"
