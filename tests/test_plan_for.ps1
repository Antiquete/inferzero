# The plan calculator (serverz --plan-for, docs/plan-for.md) on every model this computer has, at every size:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_plan_for.ps1 [-Models a.gguf,b.gguf]
#       [-Kinds b70,xe-lpg] [-Sizes 8,12,16,24,32,48] [-IgpuSizes 16,32,64] [-TimeoutS 900] [-AllDrives]
# The models: -Models (paths), else every supported model of serverz --list-models on the drive of the user's
# profile (-AllDrives: on every drive; a plan reads a model's header and tensor table, and an external disk can be
# slow or asleep). Per model and GPU kind one run through bench\gpu_guard.ps1 (the plans open the GPU's runtime;
# nothing is allocated, launched or built). Each size must give a plan:
#   FAIL  no plan for a size, a refusal after a smaller size planned or one that is not "does not fit", every size
#         refused, a MoE model without its expert cache's line, a pool with fewer slots than one layer's experts, or
#         a kernel built during the plans (the kernel cache's file count), a plan over the GPU's memory (the load's
#         own count, which the plan repeats)
#   note  a size too small for the model (it does not fit, as a real load would say, below the first size that
#         plans)
# (A plan over the GPU's memory was a note until 2026-12-20: since then no model on the laptop's C: plans past the
#  card at any size, b70 and xe-lpg, so one that does is a step back.)
# An integrated kind's sizes are the RAM (-IgpuSizes). The runs see the defaults: the shell's ARC_* and INFERZERO_*
# variables are cleared for them and put back after. Windows PowerShell 5.1 and 7.
param(
  [string[]]$Models = @(),
  [string]$Kinds = "b70,xe-lpg",
  [string]$Sizes = "8,12,16,24,32,48",
  [string]$IgpuSizes = "16,32,64",
  [int]$TimeoutS = 900,
  [switch]$AllDrives
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$serverz = Join-Path $root "bin\serverz.exe"
$guard = Join-Path $root "bench\gpu_guard.ps1"
if (-not (Test-Path $serverz)) {
  throw "no bin\serverz.exe: build it first (.\build.ps1 zero\runz.cpp zero\serverz.cpp)"
}
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$igpuKinds = @("140t", "140v", "b390", "xe-lpg")
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("plan_for_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force $tmp | Out-Null
$saved = @(Get-ChildItem Env: | Where-Object { $_.Name -like "ARC_*" -or $_.Name -like "INFERZERO_*" })
foreach ($v in $saved) { Remove-Item "Env:$($v.Name)" }
$kdir = Join-Path $env:USERPROFILE ".inferzero\kernels"
function Get-KernelFiles { @(Get-ChildItem $kdir -Recurse -File -ErrorAction SilentlyContinue).Count }
function Invoke-Guarded([string]$log, [string[]]$a) {
  $out = & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $TimeoutS -Log $log -- $serverz @a 2>&1
  $code = $LASTEXITCODE
  if ($code -in 3, 4, 124) { throw "a stall or a lost GPU (exit $code): no further GPU runs; see docs/gpu-failsafe.md" }
  return $code
}
$fail = 0
$checked = 0
try {
  if ($Models.Count -eq 0) {
    $log = Join-Path $tmp "list.txt"
    $code = Invoke-Guarded $log @("--list-models")
    if ($code -ne 0) { throw "serverz --list-models: exit $code" }
    $json = (Get-Content $log -Encoding UTF8 | Where-Object { $_ -match '^\s*\[' }) -join ""
    $drive = [IO.Path]::GetPathRoot($env:USERPROFILE)
    $Models = @(($json | ConvertFrom-Json) | Where-Object { $_.supported } | ForEach-Object { $_.path } |
        Where-Object { $AllDrives -or [IO.Path]::GetPathRoot($_) -eq $drive } | Sort-Object -Unique)
    if ($Models.Count -eq 0) { throw "serverz --list-models found no supported model" }
  }
  foreach ($m in $Models) {
    if (-not (Test-Path $m)) { "missing: $m"; $fail++; continue }
    foreach ($k in ($Kinds -split ",")) {
      $sz = if ($igpuKinds -contains $k) { $IgpuSizes } else { $Sizes }
      $n = @($sz -split ",").Count
      $log = Join-Path $tmp ("plan_" + [IO.Path]::GetFileNameWithoutExtension($m) + "_$k.txt")
      $k0 = Get-KernelFiles
      $code = Invoke-Guarded $log @("-m", $m, "--plan-for", $sz, "--kind", $k)
      $k1 = Get-KernelFiles
      $lines = @(Get-Content $log -Encoding UTF8 -ErrorAction SilentlyContinue)
      $plans = @($lines | Where-Object { $_ -like "planned as *" }).Count
      $bad = @()
      if ($code -ne 0) { $bad += "exit $code" }
      if ($plans -ne $n) { $bad += "$plans plans of $n sizes" }
      if ($k1 -ne $k0) { $bad += "kernels built ($k0 -> $k1 files)" }
      # (a size too small for the model refuses as a real load would: a note while no smaller size planned; a
      #  refusal after a size that planned, or of any other kind, fails)
      $cur = ""
      $moe = $false
      $cache = 0
      $small = 0
      $planned = $false
      foreach ($l in $lines) {
        if ($l -like "planned as *") { $cur = if ($l -match ', (\d+) GiB') { $Matches[1] + " GiB" } else { "?" } }
        if ($l -like "  refused:*") {
          if (-not $planned -and $l -like "*does not fit*") {
            $small++
            "  note: " + [IO.Path]::GetFileName($m) + " $k $cur too small: " + $l.Substring(11)
          } else { $bad += "$cur refused: " + $l.Substring(11) }
        }
        if ($l -like "  context *") { $planned = $true }
        if ($l -like "  warning:*fewer slots*") { $bad += "$cur" + ":" + $l.Substring(10) }
        if ($l -like "  expert cache *") { $moe = $true; $cache++ }
        if ($l -like "  warning:*over the GPU*") { $bad += "$cur" + ":" + $l.Substring(10) }
      }
      if ($small -eq $n) { $bad += "every size refused" }
      if ($moe -and $cache -ne $n - $small) { $bad += "$cache expert cache lines of $($n - $small) sizes planned" }
      $checked++
      $name = [IO.Path]::GetFileName($m)
      if ($bad.Count) {
        "FAIL  $name $k : " + ($bad -join "; ")
        $fail++
      } else {
        "ok    $name $k ($($n - $small) of $n sizes$(if ($moe) { ', experts planned' }))"
      }
    }
  }
} finally {
  foreach ($v in $saved) { Set-Item "Env:$($v.Name)" $v.Value }
}
if ($checked -eq 0) { "NOTHING CHECKED"; exit 1 }
if ($fail) { "test_plan_for: $fail failed (logs in $tmp)"; exit 1 }
Remove-Item -Recurse -Force $tmp
"test_plan_for: $checked runs ok"
exit 0
