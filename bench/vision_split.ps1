# Pictures on a split model against one GPU: the encoder's rows, the times and the answer, in one file to post.
# Close the server and anything else using the GPU. In the release folder with its kit unpacked over it, run:
#   powershell -ExecutionPolicy Bypass -File bench\vision_split.ps1 -Model C:\models\model.gguf `
#     -Mmproj C:\models\mmproj.gguf -Image bench\small-text.png -Gpus 2
# (Linux: bash bench/vision_split.sh --model M --mmproj P --image I --gpus 2)
# Runs in turns: one GPU, then every N of -Gpus as the tensor split and as the layer split (--split layer), then one
# GPU again. Every run reads the same picture and is forced onto the first run's answer (bin\vision_testz,
# ARC_VIS_LM_FORCE), so the log-probs compare step by step (ARC_VIS_LM_REF). One line per run: the rows' hash, the
# encoder's, the prompt's and the generation's times; then a verdict per split:
#   rows SAME / DIFFERENT  the encoder runs once on one GPU, so its rows are the same bits on every split
#   KL mean / max, the top token without the near-ties  the model's answer on the split against one GPU's
#   PASS  the rows the same, KL mean <= 0.015, the top token >= 98 % without near-ties (docs/multi-gpu.md)
# Options:
#   -Model, -Mmproj, -Image   the model, its projector and a picture (png / jpg)
#   -Gpus 2,3,4               the splits to run (default 2); each needs that many GPUs, or -Sim
#   -Tokens N                 the picture's tokens at most (default: the projector's own; 300 with -Sim)
#   -Steps N                  the answer's steps (default 32)
#   -Sim                      every shard on one GPU (ARC_TP_SIM=1): correctness only, the times mean nothing
#   -Out FILE                 the file to write (default inferzero-vision-split-<date>.txt)
#   -StepLimit S              a run still going after S seconds is stopped as a hang (default 600); a hang or a lost GPU
#                             ends the series
param(
  [string]$Model = "",
  [string]$Mmproj = "",
  [string]$Image = "",
  [string[]]$Gpus = @("2"),
  [int]$Tokens = 0,
  [int]$Steps = 32,
  [switch]$Sim,
  [string]$Out = "",
  [int]$StepLimit = 600
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root "bin\vision_testz.exe"
$guard = Join-Path $PSScriptRoot "gpu_guard.ps1"
foreach ($f in @($Model, $Mmproj, $Image)) {
  if (-not $f -or -not (Test-Path -LiteralPath $f)) {
    Write-Host "vision_split: give -Model, -Mmproj and -Image as files that exist (got '$f')" -ForegroundColor Red
    exit 1
  }
}
if (-not (Test-Path $exe)) {
  Write-Host "vision_split: no bin\vision_testz.exe here: unpack the release's kit over this folder" `
    -ForegroundColor Red
  exit 1
}
$splits = @(($Gpus -join ",") -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^[2-9]$' } |
  ForEach-Object { [int]$_ })
if ($splits.Count -eq 0) { Write-Host "vision_split: -Gpus takes 2..9, e.g. 2 or 2,3,4" -ForegroundColor Red; exit 1 }
if ($Sim -and $Tokens -le 0) { $Tokens = 300 }  # (every shard on one GPU: a small picture keeps the memory in bounds)
if (-not $Out) {
  $Out = Join-Path (Get-Location) ("inferzero-vision-split-" + (Get-Date -Format "yyyy-MM-dd-HHmm") + ".txt")
}
$tag = [Guid]::NewGuid().ToString("N").Substring(0, 8)
$work = Join-Path ([IO.Path]::GetTempPath()) "inferzero-vision-split-$tag"
New-Item -ItemType Directory $work | Out-Null
# (a copy of the picture: vision_testz writes its rows and ids next to it, so they stay out of your folder)
$pic = Join-Path $work ("picture" + [IO.Path]::GetExtension($Image))
Copy-Item -LiteralPath $Image $pic
$utf8 = New-Object Text.UTF8Encoding $false
[IO.File]::WriteAllText($Out, "", $utf8)
function Say([string]$s) { Write-Host $s; [IO.File]::AppendAllText($Out, $s + "`n", $utf8) }
# (the first match's first group in the run's lines, or "")
function Get-Field($lines, [string]$re) {
  $m = @($lines | Select-String $re)
  if ($m) { $m[0].Matches[0].Groups[1].Value } else { "" }
}

$pre = Join-Path $root "bin\PREBUILT.txt"
$ver = if (Test-Path $pre) { (Get-Content $pre -Encoding UTF8)[0] } else { "a build from source" }
Say "inferzero vision_split: $ver"
Say ("model {0}, projector {1}, picture {2}; splits {3}; {4} steps{5}{6}" -f (Split-Path $Model -Leaf),
  (Split-Path $Mmproj -Leaf), (Split-Path $Image -Leaf), ($splits -join ","), $Steps,
  $(if ($Tokens -gt 0) { ", at most $Tokens picture tokens" } else { "" }),
  $(if ($Sim) { ", ARC_TP_SIM=1 (times mean nothing)" } else { "" }))

$runs = @(@{ n = 1; layer = $false; name = "1 GPU" })
foreach ($n in $splits) {
  $runs += @{ n = $n; layer = $false; name = "$n GPUs tensor" }
  $runs += @{ n = $n; layer = $true; name = "$n GPUs layer" }
}
$runs += @{ n = 1; layer = $false; name = "1 GPU again" }

$base = Join-Path $work "run0.lm"
$baseHash = ""
$results = @()
$i = 0
foreach ($r in $runs) {
  $lm = Join-Path $work "run$i.lm"
  $log = Join-Path $work "run$i.txt"
  $a = @($exe, $Model, $Mmproj, $pic)
  if ($Tokens -gt 0) { $a += "$Tokens" }
  $a += @("--steps", "$Steps")
  if ($r.n -gt 1) { $a += @("--gpus", "$($r.n)"); if ($r.layer) { $a += @("--split", "layer") } }
  $env:ARC_VIS_LM = $lm
  if ($i -gt 0) { $env:ARC_VIS_LM_FORCE = "$base.tok"; $env:ARC_VIS_LM_REF = $base }
  if ($Sim) { $env:ARC_TP_SIM = "1" }
  & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $StepLimit -Log $log -- @a *> $null
  $code = $LASTEXITCODE
  Remove-Item Env:ARC_VIS_LM, Env:ARC_VIS_LM_FORCE, Env:ARC_VIS_LM_REF, Env:ARC_TP_SIM -ErrorAction SilentlyContinue
  $lines = @(Get-Content $log, "$log.err" -Encoding UTF8 -ErrorAction SilentlyContinue)
  $hash = Get-Field $lines "rows' hash ([0-9a-f]+)"
  $enc = Get-Field $lines "GPU encoder ([0-9.]+) ms"
  $tm = @($lines | Select-String "prompt ([0-9.]+) ms, generation: \d+ steps in ([0-9.]+) ms")
  $pms = if ($tm) { $tm[0].Matches[0].Groups[1].Value } else { "" }
  $gms = if ($tm) { $tm[0].Matches[0].Groups[2].Value } else { "" }
  $vs = @($lines | Select-String "against ARC_VIS_LM_REF: (.*)$" | ForEach-Object { $_.Matches[0].Groups[1].Value })
  if ($i -eq 0) { $baseHash = $hash }
  Say ("{0,-16} exit {1}  rows' hash {2}  encoder {3} ms  prompt {4} ms  generation {5} ms" -f $r.name, $code,
    $hash, $enc, $pms, $gms)
  if ($code -ne 0) {
    Say "  stopped: this run failed (exit $code); its last lines:"
    $lines | Select-Object -Last 6 | ForEach-Object { Say "    $_" }
    if ($code -in 3, 4, 124 -or ($lines -match "device lost|TDR|hang")) { Say "  a stall: no further runs"; break }
    $i++
    continue
  }
  if ($i -gt 0) {
    $v = if ($vs) { $vs[0] } else { "" }
    $kl = if ($v -match "KL mean ([0-9.]+) max ([0-9.]+)") { [double]$Matches[1] } else { 99 }
    $pct = if ($v -match "\(([0-9.]+) %\)") { [double]$Matches[1] } else { 0 }
    $rows = if ($hash -and $hash -eq $baseHash) { "SAME" } else { "DIFFERENT" }
    $pass = $rows -eq "SAME" -and $kl -le 0.015 -and $pct -ge 98
    $results += "{0,-16} rows {1}; {2}; {3}" -f $r.name, $rows, $v, $(if ($pass) { "PASS" } else { "FAIL" })
  }
  $i++
}
Say ""
Say "Against one GPU (the first run):"
$results | ForEach-Object { Say "  $_" }
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
Say ""
Say "Written to $($Out): please post it in your card's thread (#121-#131)."
