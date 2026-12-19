# The launch groups of ARC_ZE_UNORDERED=1 (#125, #135) on one model and one GPU, with ARC_ZE_GROUP_CHECK=1; the
# PowerShell form of tests/test_group_check.sh, the same runs and the same verdicts:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_group_check.ps1 -Model model.gguf [-Mtp] [-Keep DIR]
# 1. Greedy, 64 tokens of tests/draft_prompt_code.txt, as four runs: without the switch, with it, with it and the
#    check, and without it again. The logits (--dump-logits) the same bit for bit in all four, and the check silent.
#    -Mtp: the same with the model's MTP head (--mtp --draft mtp), whose verification passes of 2-8 rows take the
#    groups of 2-8 rows. The expert path is pinned (ARC_XCPU=0): with the CPU taking the expert cache's misses the
#    logits depend on what the cache held, and two runs of the same build differ.
# 2. The H8 case: a prompt chunk's q / k / v grouped on purpose (ARC_ZE_GROUP_H8_TEST=1, with ARC_H8_NORM=0 so the
#    rotation is the lazy one of the first H8 GEMM, h8_act). The check must stop that run and name the rotation
#    (h8_act / h8r_act, or h8r_weights on a weight's first H8 use), or, with weights decoded just in time (W8: the
#    streamed MoE models), the first GEMM's decode (decode_w8_*). A run that stops at none of them and takes no H8
#    GEMM (the two-pass activations, an iGPU without it) is said and skipped.
# Slow, not hung: the run with ARC_ZE_GROUP_CHECK=1 waits for the GPU and copies every group's inputs at its ends. On
# Qwen4 35B-A3B UD-IQ4_XS on a Core Ultra 5 125H iGPU it takes about 14 minutes (the runs without the check, seconds).
# Needs bin\runz.exe (bin/runz elsewhere) and a GPU. The runs see the defaults plus their own switches: the shell's
# ARC_*, INFERZERO_* and ZE_* variables are cleared for them (but ARC_DATA_DIR and ZE_AFFINITY_MASK, the GPU chosen)
# and put back after, as tests\gemm_golden.ps1 does. Windows PowerShell 5.1 and 7. Exit 1 on a failure.
param(
  [string]$Model = "",
  [switch]$Mtp,
  [string]$Keep = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$runz = Join-Path $root "bin\runz.exe"
if (-not (Test-Path -LiteralPath $runz)) { $runz = Join-Path (Join-Path $root "bin") "runz" }
$prompt = Join-Path (Join-Path $root "tests") "draft_prompt_code.txt"
if (-not $Model -or -not (Test-Path -LiteralPath $Model -PathType Leaf)) {
  Write-Host "test_group_check: FAIL: no model file (tests\test_group_check.ps1 -Model model.gguf [-Mtp])"
  exit 1
}
$Model = (Resolve-Path -LiteralPath $Model).Path
if (-not (Test-Path -LiteralPath $runz)) {
  Write-Host "test_group_check: FAIL: no bin\runz.exe (build it first)"
  exit 1
}

$dir = $Keep
if (-not $dir) {
  $id = [Guid]::NewGuid().ToString("N").Substring(0, 8)
  $dir = Join-Path ([IO.Path]::GetTempPath()) ("inferzero-groupcheck-" + $id)
}
New-Item -ItemType Directory -Force -Path $dir | Out-Null

# (the caller's switches saved and cleared for the runs, put back at the end)
$keepVars = @("ARC_DATA_DIR", "ZE_AFFINITY_MASK")
$saved = @{}
foreach ($v in @(Get-ChildItem Env: | Where-Object { $_.Name -match "^(ARC_|INFERZERO_|ZE_)" })) {
  if ($keepVars -contains $v.Name) { continue }
  $saved[$v.Name] = $v.Value
  Remove-Item "Env:$($v.Name)"
}

$script:pass = 0
$script:fail = 0
function Check([bool]$ok, [string]$what) {
  if ($ok) { $script:pass++ } else { $script:fail++; Write-Host "FAIL: $what" }
}
# One runz run with these switches set (NAME=VALUE each) and unset again after; its output into $log. Returns the
# exit code. (Start-Process with stdout and stderr in files of their own, joined after: in 5.1 a native program's
# stderr through 2>&1 turns into error records, wrapped in text of their own, and the verdicts below read its lines)
function Invoke-Runz([string[]]$switches, [string[]]$runArgs, [string]$log) {
  foreach ($kv in $switches) { $p = $kv.IndexOf("="); Set-Item ("Env:" + $kv.Substring(0, $p)) $kv.Substring($p + 1) }
  try {
    $q = @($runArgs | ForEach-Object { '"' + $_ + '"' })
    $proc = Start-Process -FilePath $runz -ArgumentList $q -NoNewWindow -Wait -PassThru `
      -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    $text = @(Get-Content -LiteralPath "$log.out" -Encoding UTF8) +
      @(Get-Content -LiteralPath "$log.err" -Encoding UTF8)
    [IO.File]::WriteAllLines($log, [string[]]$text)
    Remove-Item -LiteralPath "$log.out", "$log.err" -ErrorAction SilentlyContinue
    return $proc.ExitCode
  } finally {
    foreach ($kv in $switches) {
      Remove-Item ("Env:" + $kv.Substring(0, $kv.IndexOf("="))) -ErrorAction SilentlyContinue
    }
  }
}
function Get-Log([string]$log) {
  if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Encoding UTF8 } else { @() }
}
function First-Match([string]$log, [string]$pattern) {
  $m = @(Get-Log $log | Select-String -Pattern $pattern | Select-Object -First 1)
  if ($m.Count) { $m[0].Line } else { "" }
}
function Same-Bytes([string]$a, [string]$b) {
  if (-not (Test-Path -LiteralPath $a) -or -not (Test-Path -LiteralPath $b)) { return $false }
  # (the bytes' SHA-256: a loop over tens of MB of logits in PowerShell takes minutes)
  if ((Get-Item -LiteralPath $a).Length -ne (Get-Item -LiteralPath $b).Length) { return $false }
  return (Get-FileHash -LiteralPath $a -Algorithm SHA256).Hash -eq (Get-FileHash -LiteralPath $b -Algorithm SHA256).Hash
}

try {
  $modes = @(0)
  if ($Mtp) { $modes = @(0, 1) }
  foreach ($m in $modes) {
    if ($m -eq 1) { $tag = "mtp" } else { $tag = "plain" }
    $runs = [ordered]@{
      off   = @()
      on    = @("ARC_ZE_UNORDERED=1")
      check = @("ARC_ZE_UNORDERED=1", "ARC_ZE_GROUP_CHECK=1")
      off2  = @()
    }
    $rc = @{}
    foreach ($name in $runs.Keys) {
      $a = @($Model, "--text-file", $prompt, "--n", "64")
      if ($m -eq 1) { $a += @("--mtp", "--draft", "mtp") }
      $a += @("--dump-logits", (Join-Path $dir "${tag}_$name.bin"))
      $rc[$name] = Invoke-Runz (@("ARC_XCPU=0") + $runs[$name]) $a (Join-Path $dir "${tag}_$name.log")
    }
    Check ($rc["off"] -eq 0) "${tag}: the run without the switch failed (see $(Join-Path $dir "${tag}_off.log"))"
    Check ($rc["on"] -eq 0) "${tag}: the run with ARC_ZE_UNORDERED=1 failed"
    $stop = First-Match (Join-Path $dir "${tag}_check.log") 'ARC_ZE_GROUP_CHECK'
    Check ($rc["check"] -eq 0) "${tag}: ARC_ZE_GROUP_CHECK stopped the run: $stop"
    Check ($rc["off2"] -eq 0) "${tag}: the second run without the switch failed"
    $off = Join-Path $dir "${tag}_off.bin"
    Check (Same-Bytes $off (Join-Path $dir "${tag}_off2.bin")) `
      "${tag}: two runs without the switch differ: the comparison below means nothing"
    foreach ($v in "on", "check") {
      Check (Same-Bytes $off (Join-Path $dir "${tag}_$v.bin")) `
        "${tag}: the logits with $v differ from those without the switch"
    }
    if ($m -eq 1 -and -not (First-Match (Join-Path $dir "${tag}_on.log") '^MTP:')) {
      Check $false "mtp: the model drafted nothing (no MTP head in this file?)"
    }
  }

  # the H8 case
  $h8 = Join-Path $dir "h8.log"
  $rc = Invoke-Runz @("ARC_ZE_GROUP_CHECK=1", "ARC_ZE_GROUP_H8_TEST=1", "ARC_H8_NORM=0") `
    @($Model, "--text-file", $prompt, "--n", "1", "--prof") $h8
  if (First-Match $h8 'ARC_ZE_GROUP_CHECK: .*h8') {
    # (the rotation, h8_act / h8r_act; or, the first time a weight goes through H8, its own rotation, h8r_weights)
    Check $true ""
    $w = [regex]::Match((First-Match $h8 'h8[a-z_]*'), 'h8[a-z_]*').Value
    Write-Host "h8: stopped at $w"
  } elseif (First-Match $h8 'ARC_ZE_GROUP_CHECK: .*decode_w8') {
    # (weights decoded just in time, W8: the first GEMM's decode is the lazy step the check meets first)
    Check $true ""
    Write-Host "h8: stopped at the just-in-time weight decode (decode_w8), which comes before the rotation here"
  } elseif ($rc -ne 0) {
    Check $false "h8: the run stopped, but not at the rotation: $(First-Match $h8 '(?i)error')"
  } elseif (First-Match $h8 'h8_act') {
    Check $false "h8: the prompt's H8 rotation ran inside a group and the check let it through"
  } else {
    Write-Host "h8: no H8 rotation in this model's prompt chunks: skipped"
  }
} finally {
  foreach ($k in $saved.Keys) { Set-Item "Env:$k" $saved[$k] }
  if (-not $Keep) { Remove-Item -Recurse -Force -LiteralPath $dir -ErrorAction SilentlyContinue }
}

Write-Host "test_group_check: $($script:pass) passed, $($script:fail) failed ($(Split-Path $Model -Leaf))"
if ($script:fail -ne 0) { exit 1 }
