param(
  [string]$Exe,
  [string]$ArgLine,
  [string]$WorkDir,
  [string]$LogFile,
  [double]$MaxGB = 13,
  [double]$MaxCommitGB = 32,
  # Run even where the rules below skip (MOSEK at N = 1e6 on the community
  # instances, to record whether it fits in memory).
  [switch]$NoSkip
)
# As peakmem.ps1, but stops the process once its working set exceeds $MaxGB
# (the machine has 16 GB of RAM; beyond that it only pages) or its committed
# memory exceeds $MaxCommitGB (the commit limit of the machine is about 40 GB).
# MOSEK needs about 20 GB of committed memory already at N = 1e5; skip it at
# N = 1e6 (the batch c4_snap.ps1 is already running, so the skip goes here).
if (-not $NoSkip -and $ArgLine -match 'run_wall_mosek_native' -and $ArgLine -match '_n1000000_') {
  "exit=skipped wall=0s peak_memory=0 GB SKIPPED_MEMORY"
  return
}
# At N = 1e5, run MOSEK on k = 32 only if it solved k = 8 (k = 1 always runs).
if ($ArgLine -match 'run_wall_mosek_native' -and $ArgLine -match '_n100000_l1one_free_bal_w32\.mps') {
  $w8 = Join-Path $WorkDir 'pagerank_n100000_l1one_free_bal_w8_mosek_presolve.log'
  if (-not (Select-String -Path $w8 -Pattern ' OPTIMAL\s+obj=' -Quiet -ErrorAction SilentlyContinue)) {
    "exit=skipped wall=0s peak_memory=0 GB SKIPPED_K8_UNSOLVED"
    return
  }
}
$p = Start-Process -FilePath $Exe -ArgumentList $ArgLine -WorkingDirectory $WorkDir `
     -RedirectStandardOutput $LogFile -RedirectStandardError "$LogFile.err" `
     -NoNewWindow -PassThru
$peak = 0
$killed = $false
$sw = [Diagnostics.Stopwatch]::StartNew()
while (-not $p.HasExited) {
  try {
    $p.Refresh()
    if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 }
    if ($p.WorkingSet64 -gt $MaxGB * 1GB -or $p.PrivateMemorySize64 -gt $MaxCommitGB * 1GB) { $p.Kill(); $killed = $true }
  } catch {}
  Start-Sleep -Milliseconds 500
}
$sw.Stop()
$tag = if ($killed) { " KILLED_MEMORY>{0}GB" -f $MaxGB } else { "" }
"exit={0} wall={1:N1}s peak_memory={2:N2} GB{3}" -f $p.ExitCode, $sw.Elapsed.TotalSeconds, ($peak/1GB), $tag
