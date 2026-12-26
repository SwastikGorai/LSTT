param(
  [Parameter(Mandatory=$true)][int]$WorkerPid,
  [Parameter(Mandatory=$true)][string]$OutCsv,
  [int]$IntervalMs = 10,
  [int]$TimeoutSec = 240
)

# Samples Windows GPU performance counters for one worker process and the
# adapter(s) that process uses. Adapter LUID is discovered from the worker's
# own "pid_<pid>_luid_..._phys_0" GPU Process Memory instance names.

Add-Type -AssemblyName System.Core
$ErrorActionPreference = 'Stop'

$sw = [System.Diagnostics.Stopwatch]::StartNew()

function New-GpuCounter([string]$category, [string]$counter, [string]$instance) {
  return New-Object System.Diagnostics.PerformanceCounter -ArgumentList $category, $counter, $instance, $true
}

# Wait for the worker's GPU Process Memory instances to appear (model load creates the context).
$procCat = New-Object System.Diagnostics.PerformanceCounterCategory('GPU Process Memory')
$pidInstances = @()
$deadline = $sw.Elapsed.TotalSeconds + [Math]::Min($TimeoutSec, 30)
while ($sw.Elapsed.TotalSeconds -lt $deadline) {
  try {
    $pidInstances = @($procCat.GetInstanceNames() | Where-Object { $_ -like "pid_${WorkerPid}_*" })
  } catch { $pidInstances = @() }
  if ($pidInstances.Count -gt 0) { break }
  if (-not (Get-Process -Id $WorkerPid -ErrorAction SilentlyContinue)) { break }
  Start-Sleep -Milliseconds 15
}

$luids = @()
foreach ($inst in $pidInstances) {
  if ($inst -match '^pid_\d+_(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+$') { $luids += $Matches[1] }
}
$luids = @($luids | Select-Object -Unique)

$workerCounters = @()
foreach ($inst in $pidInstances) {
  try {
    $workerCounters += [pscustomobject]@{
      Inst = $inst
      Ded = New-GpuCounter 'GPU Process Memory' 'Dedicated Usage' $inst
      Shr = New-GpuCounter 'GPU Process Memory' 'Shared Usage' $inst
    }
  } catch {}
}
$adapterCounters = @()
foreach ($luid in $luids) {
  foreach ($suffix in @('phys_0')) {
    $inst = "${luid}_${suffix}"
    try {
      $adapterCounters += [pscustomobject]@{
        Inst = $inst
        Ded = New-GpuCounter 'GPU Adapter Memory' 'Dedicated Usage' $inst
        Shr = New-GpuCounter 'GPU Adapter Memory' 'Shared Usage' $inst
      }
    } catch {}
  }
}

$rows = New-Object System.Collections.Generic.List[string]
$rows.Add('t_ms,pid,inst,worker_dedicated_total,worker_shared_total,adapter_inst,adapter_dedicated,adapter_shared')
$start = $sw.Elapsed.TotalMilliseconds
$lastPidRefresh = 0.0
while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
  $alive = $true
  try { $alive = [bool](Get-Process -Id $WorkerPid -ErrorAction SilentlyContinue) } catch { $alive = $false }
  if (-not $alive) { break }
  # Refresh worker instances occasionally (instance list can change as counters are created lazily).
  if (($sw.Elapsed.TotalSeconds - $lastPidRefresh) -gt 1.0) {
    $lastPidRefresh = $sw.Elapsed.TotalSeconds
    try {
      $now = @($procCat.GetInstanceNames() | Where-Object { $_ -like "pid_${WorkerPid}_*" })
      if ($now.Count -gt $workerCounters.Count) {
        foreach ($inst in $now) {
          if (-not ($workerCounters | Where-Object { $_.Inst -eq $inst })) {
            $workerCounters += [pscustomobject]@{
              Inst = $inst
              Ded = New-GpuCounter 'GPU Process Memory' 'Dedicated Usage' $inst
              Shr = New-GpuCounter 'GPU Process Memory' 'Shared Usage' $inst
            }
          }
        }
      }
    } catch {}
  }
  $wDed = 0.0; $wShr = 0.0
  foreach ($c in $workerCounters) {
    try { $wd = $c.Ded.NextValue(); $ws = $c.Shr.NextValue(); $wDed += $wd; $wShr += $ws } catch {}
  }
  $t = [int]($sw.Elapsed.TotalMilliseconds - $start)
  if ($adapterCounters.Count -eq 0) {
    $rows.Add("$t,$WorkerPid,,$([int64]$wDed),$([int64]$wShr),,,")
  } else {
    foreach ($a in $adapterCounters) {
      try { $ad = $a.Ded.NextValue(); $as = $a.Shr.NextValue() } catch { $ad = 0; $as = 0 }
      $rows.Add("$t,$WorkerPid,$($a.Inst -replace '^.*?(luid_0x[0-9a-fA-F]+_0x[0-9a-fA-F]+).*$','$1'),$([int64]$wDed),$([int64]$wShr),$($a.Inst),$([int64]$ad),$([int64]$as)")
    }
  }
  Start-Sleep -Milliseconds $IntervalMs
}
[System.IO.File]::WriteAllLines($OutCsv, $rows)
