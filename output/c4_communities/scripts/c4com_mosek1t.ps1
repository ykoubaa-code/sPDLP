# MOSEK on a single thread (as PDLP) on the two-community instances with
# N <= 1e5, for Figure 1, panel A.  Same settings as c4com_table.ps1 apart
# from the token onethread; results in ..\mosek_1thread (log per run and
# wall_results_huge\wall_commercial.csv).  At N >= 3e5 MOSEK already runs out
# of memory with several threads, so it is not run there.  Skips finished runs.
# Usage:  & .\c4com_mosek1t.ps1
$C4 = Split-Path $PSScriptRoot
$REPO = Split-Path (Split-Path $C4)
$DIR = "$C4\mosek_1thread"
# Julia 1.11 (MOSEK) as installed by juliaup.
$J11 = "$env:USERPROFILE\.julia\juliaup\julia-1.11.8+0.x64.w64.mingw32\bin\julia.exe"
New-Item -ItemType Directory -Force $DIR | Out-Null
foreach ($size in 10000, 30000, 100000) {
  foreach ($walls in 1, 8, 32) {
    $name = "pagerank_n${size}_l1one_free_com50_bal_w$walls"
    $log = "$DIR\${name}_mosek_presolve.log"
    # Test-Path first: Select-String on a missing file aborts the statement.
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'obj=' -Quiet)) { continue }
    $mem = & "$PSScriptRoot\peakmem_cap.ps1" -Exe $J11 -WorkDir $DIR -LogFile $log `
      -ArgLine "`"$REPO\run_wall_mosek_native.jl`" `"$C4\runs\$name.mps`" mosek_presolve tol=1e-4 onethread"
    $line = Get-Content $log -ErrorAction SilentlyContinue | Select-String "obj=" | Select-Object -Last 1
    if ($line) { "{0}  | {1}" -f ($line.Line -replace '\s+', ' '), $mem }
    else { "{0,-42} mosek_presolve   FAILED | {1}" -f $name, $mem }
  }
}
"DONE"
