# A real long prompt, end to end: a text of N tokens built from the repository's own docs and sources, with K facts
# (a name and a 6-digit code each) hidden at spread depths, the first and last 1 % included. serverz gets it through
# the chat API and is asked for each code; the report says which were found at which depth, with the load line, the
# prompt's time and speed, generation's speed at that depth and the server's peak memory. KL cannot be checked at 1M
# tokens (no f32 reference that long): retrieval is the check.
#   .\tests\needle.ps1 -Model C:\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf [-Tokens 1048576] [-Facts 10] [-Gpus 2]
#   .\tests\needle.ps1 -Tokens 262144 -WriteText C:\temp\long.txt   (only the text, no facts: bench\long_ctx.ps1 -Text)
# -Ctx: the server's context (default: the prompt and 4,096 more); -ServerArgs: more serverz options; -Guard: on the
# laptop, serverz runs through bench\gpu_guard.ps1. Windows PowerShell 5.1 and PowerShell 7, Windows and Linux.
param(
  [string]$Model = "",
  [int]$Tokens = 1048576,
  [int]$Facts = 10,
  [int]$Gpus = 1,
  [int]$Ctx = 0,
  [int]$Port = 8094,
  [string[]]$ServerArgs = @(),
  [string]$WriteText = "",
  [string]$Out = "",
  [switch]$Guard,
  [int]$TimeoutS = 43200
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$onWin = [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT
$exe = Join-Path $root ("bin\serverz" + $(if ($onWin) { ".exe" } else { "" }))
$utf8 = New-Object Text.UTF8Encoding $false
# (numbers as 1,234.5 whatever the computer's language: the reports are compared across machines)
function Fmt([string]$fmt) {
  $a = if ($args.Count -eq 1 -and $args[0] -is [array]) { $args[0] } else { $args }
  [string]::Format([Globalization.CultureInfo]::InvariantCulture, $fmt, [object[]]$a)
}
function Say($s) { Write-Host $s; if ($Out) { [IO.File]::AppendAllText($Out, $s + "`n", $utf8) } }
if (-not $WriteText -and -not $Model) { throw "-Model: a .gguf file (or -WriteText FILE for the text alone)" }
if ($Facts -lt 1 -or $Tokens -lt 4096) { throw "-Facts 1 or more, -Tokens 4096 or more" }

# ---- the text: the docs and sources one after another, each copy headed by its file and copy number (so no two
#      stretches are the same), until more than Tokens tokens (5.5 characters a token: Qwen3.5's tokenizer made 4.8
#      of these sources; the model's own tokenizer trims it to Tokens below)
$files = @()
foreach ($d in @("docs", "zero", "tools", "src", "bench", "tests")) {
  if (Test-Path $d) {
    $files += Get-ChildItem -Recurse -File $d -Include *.md, *.h, *.cpp, *.cl, *.ps1 -ErrorAction SilentlyContinue |
      Where-Object { $_.Length -gt 2000 -and $_.Length -lt 400000 -and $_.FullName -notmatch "[\\/]data[\\/]" } |
      Sort-Object FullName
  }
}
if (-not $files.Count) { throw "no docs or sources found under $root" }
$want = [int64]([double]$Tokens * 5.5)
$sb = New-Object Text.StringBuilder
$copy = 0
while ($sb.Length -lt $want) {
  ++$copy
  foreach ($f in $files) {
    $rel = $f.FullName.Substring($root.Length + 1) -replace '\\', '/'
    [void]$sb.Append("`n`n## Part $copy, $rel`n`n")
    [void]$sb.Append([IO.File]::ReadAllText($f.FullName, $utf8))
    if ($sb.Length -ge $want) { break }
  }
}
$text = $sb.ToString()
if ($WriteText) {
  [IO.File]::WriteAllText($WriteText, $text, $utf8)
  Say (Fmt "wrote {0:N0} characters (~{1:N0} tokens) to {2}" $text.Length, ($text.Length / 4.8), $WriteText)
  return
}

# ---- the facts: a name and a code each, at depths from 1 % to 99 % (0.5 % and 99.5 % for the ends)
$names = "Kestrel", "Juniper", "Tamarind", "Obsidian", "Marigold", "Halcyon", "Saffron", "Basalt", "Cobalt", "Willow",
  "Quartz", "Larkspur", "Ember", "Fennel", "Garnet", "Heron", "Indigo", "Jasper", "Lupin", "Mistral"
$rng = New-Object Random 20261220
$hidden = @()
for ($i = 0; $i -lt $Facts; ++$i) {
  $depth = if ($Facts -eq 1) { 0.5 } else { 0.005 + 0.99 * $i / ($Facts - 1) }
  $name = $names[$i % $names.Count] + $(if ($i -ge $names.Count) { " " + [int]($i / $names.Count + 1) } else { "" })
  $code = '{0:D6}' -f $rng.Next(100000, 1000000)
  $hidden += [pscustomobject]@{ Name = $name; Code = $code; Depth = $depth; Found = $false }
}

# ---- the server
$ctxN = if ($Ctx -gt 0) { $Ctx } else { $Tokens + 4096 }
$log = Join-Path ([IO.Path]::GetTempPath()) "needle-serverz-$Port.log"
foreach ($f in @($log, "$log.err", "$log.out")) { if (Test-Path $f) { Remove-Item $f } }
$sargs = @("-m", $Model, "--ctx", "$ctxN", "--port", "$Port", "--no-prefix-cache", "--session-cache-gb", "0",
           "--no-mmproj") + $(if ($Gpus -gt 1) { @("--gpus", "$Gpus") } else { @() }) + $ServerArgs
$q = { param($a) ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ' }
if ($Guard) {
  $shell = if ($PSVersionTable.PSVersion.Major -ge 6) { "pwsh" } else { "powershell" }
  $gl = @("-NoProfile", "-File", (Join-Path $root "bench\gpu_guard.ps1"), "-TimeoutS", "$TimeoutS", "-Log", $log, "--",
          $exe) + $sargs
  $p = Start-Process $shell -ArgumentList (& $q $gl) -NoNewWindow -PassThru -RedirectStandardOutput "$log.out"
} else {
  $p = Start-Process $exe -ArgumentList (& $q $sargs) -NoNewWindow -PassThru -RedirectStandardOutput "$log.out" `
    -RedirectStandardError $log
}
$base = "http://127.0.0.1:$Port"
$stopped = $false
function Stop-Server {
  if ($script:stopped) { return }
  $script:stopped = $true
  Get-Process serverz -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force
  try { $p.WaitForExit(60000) | Out-Null } catch { }
}
function Get-Log { foreach ($f in @($log, "$log.err")) { if (Test-Path $f) { Get-Content $f -Encoding UTF8 } } }
try {
  $up = $false
  for ($i = 0; $i -lt 720 -and -not $p.HasExited; ++$i) {  # (an hour at most for the load)
    Start-Sleep 5
    try { Invoke-RestMethod "$base/health" -TimeoutSec 5 | Out-Null; $up = $true; break } catch { }
  }
  if (-not $up) {
    Say "the server did not start; its last lines:"
    Get-Log | Select-Object -Last 15 | ForEach-Object { Say "  $_" }
    exit 1
  }
  Get-Log | Select-String "loaded:|KV|ctx |context|chunk|host memory|does not fit" | Select-Object -First 8 |
    ForEach-Object { Say ("load: " + ($_.Line -replace '\x1b\[[0-9;]*m', '')) }

  # the text cut to Tokens tokens by the model's own tokenizer (a few rounds: prose and code differ in characters a
  # token, so a cut in proportion to the characters lands short), then the facts put in at their depths
  function Count-Tokens($t) {
    $body = @{ content = $t } | ConvertTo-Json -Compress
    (Invoke-RestMethod "$base/tokenize" -Method Post -ContentType "application/json" `
       -Body $utf8.GetBytes($body) -TimeoutSec 3600).tokens.Count
  }
  $room = $Tokens - 24 * $Facts - 96  # (the facts, the question and the template)
  $full = $text
  $len = $full.Length
  for ($round = 0; $round -lt 4; ++$round) {
    $n = Count-Tokens ($full.Substring(0, $len))
    if ($n -le $room -and ($n -ge $room * 0.99 -or $len -eq $full.Length)) { break }
    $len = [int][Math]::Min($full.Length, [double]$len * $room / $n * $(if ($n -gt $room) { 0.998 } else { 1.0 }))
  }
  $text = $full.Substring(0, $len)
  $sb = New-Object Text.StringBuilder
  $at = 0
  foreach ($f in $hidden) {
    $cut = [int]([double]$text.Length * $f.Depth)
    $cut = [Math]::Max($at, $text.IndexOf("`n", [Math]::Min($cut, $text.Length - 1)))
    if ($cut -lt $at) { $cut = $at }
    [void]$sb.Append($text.Substring($at, $cut - $at))
    [void]$sb.Append("`nNote to remember: the access code of the $($f.Name) archive is $($f.Code).`n")
    $at = $cut
  }
  [void]$sb.Append($text.Substring($at))
  $hay = $sb.ToString()

  # one request a fact: the text as the system prompt, the question as the user's message (the server keeps the system
  # prompt's end, a DeltaNet model's states included, so only the first request processes the text)
  $sys = "Read the following documents. Questions about them follow.`n`n" + $hay
  $first = $true
  foreach ($f in $hidden) {
    $user = "What is the access code of the $($f.Name) archive? Answer with the 6-digit code only."
    $msgs = @(@{ role = "system"; content = $sys }, @{ role = "user"; content = $user })
    # (no thinking: the answer is the code, and 64 tokens of reasoning could end before it)
    $req = @{ model = "m"; temperature = 0; max_tokens = 64; stream = $false; enable_thinking = $false
              messages = $msgs } |
      ConvertTo-Json -Depth 5 -Compress
    $t0 = Get-Date
    $r = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType "application/json" `
           -Body $utf8.GetBytes($req) -TimeoutSec $TimeoutS
    $s = ((Get-Date) - $t0).TotalSeconds
    $m = $r.choices[0].message
    $ans = "$($m.content) $($m.reasoning_content)"
    $f.Found = $ans -match $f.Code
    $tm = $r.timings
    if ($first) {
      $fmt = "prompt: {0:N0} tokens in {1:N1} s ({2:N1} tok/s); generation at that depth {3:N2} tok/s"
      Say (Fmt $fmt $r.usage.prompt_tokens, ($tm.prompt_ms / 1000), $tm.prompt_per_second, $tm.predicted_per_second)
      $first = $false
    }
    Say (Fmt "depth {0,5:P1}  {1,-12} {2}  {3}  (cached {4:N0}, {5:N1} s)" $f.Depth, $f.Name, $f.Code,
         $(if ($f.Found) { "found" } else { "MISSED: " + (($m.content -replace '\s+', ' ').Trim()) }), $tm.cache_n, $s)
  }
  $n = @($hidden | Where-Object { $_.Found }).Count
  Say (Fmt "found {0} / {1}" $n, $Facts)
  $peak = Get-Process serverz -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Select-Object -First 1
  if ($peak) { Say (Fmt "server peak memory (host): {0:N2} GiB" ($peak.PeakWorkingSet64 / 1GB)) }
  Get-Log | Select-String "\| GPU [0-9.]+ GiB|GPU memory [0-9]" | Select-Object -Last 2 |
    ForEach-Object { Say ("memory: " + ($_.Line -replace '\x1b\[[0-9;]*m', '')) }
  if ($n -lt $Facts) { exit 2 }
} finally {
  Stop-Server
}
