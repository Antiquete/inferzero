# A ready-to-use package of inferzero: dist\inferzero-<version>-win64.zip, and its kit for testers and builders,
# dist\inferzero-<version>-kit-win64.zip (since 2026-12-18; the user: "Yes, separate kit"). Unpacked anywhere,
# setup.cmd (or
# zero-launcher.cmd) runs without Visual Studio or Python: the exes come built (static C++ runtime, the OpenMP
# runtime vcomp140.dll next to them), bin\PREBUILT.txt tells setup to keep them, and models download with
# scripts\hf-get.ps1. What it holds: every file git tracks (sources too, so setup -Rebuild still builds; nothing
# untracked: no recordings, reports or models), plus bin\ with serverz, runz, transcribez, zero_recorder, clinfo,
# mgpu_probe, event_probe, replay_probe, membw_probe, gemv_grid, gpu_bench, xw_peak, ref_forward, gguf_dump,
# convert_gsq, gemm_check, task_gen, task_run, vision_testz, pp_kit, order_probe.
# The kit holds what a user who only runs models never opens: the owners' tools ($kitExes), the sources, the tests
# and bench\ (Test-KitFile). Its folder has the main package's name, so it unpacks over it, and bin\ is then the
# whole of it as before. Every file is in exactly one of the two (checked below), and the kit's files are listed in
# dist\<name>-kit-files.txt.
#   powershell -File scripts\make-package.ps1            build the exes, then the zip
#   powershell -File scripts\make-package.ps1 -NoBuild   the exes as they are in bin\
#   powershell -File scripts\make-package.ps1 -Release 2026.11.13.01   the release's number in the package's name
#     (yyyy.MM.dd.NN, NN two digits: names and tags sort by release, 09 before 13; issue #4, 2026-11-12)
param([switch]$NoBuild, [string]$Release = "")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
Set-Location $root
$exes = @("zero\serverz", "zero\runz", "zero\transcribez", "tools\zero_recorder", "tools\clinfo", "zero\mgpu_probe",
          "zero\event_probe", "bench\replay_probe", "bench\membw_probe", "bench\gemv_grid",
          "bench\gpu_bench",
          "bench\task_gen", "bench\task_run",  # (the task tests contributors run: docs\task-tests.md, 2026-12-14)
          "zero\vision_testz",  # (an image encoder timed on a picture, 2026-12-16)
          "bench\pp_kit",  # (new prompt kernels timed on the owners' cards without a model, 2026-12-15)
          "bench\order_probe",  # (launch order and groups in recorded lists, on the owners' cards, 2026-12-16)
          "bench\xw_peak", "tools\ref_forward", "tools\gguf_dump", "tools\convert_gsq", "tools\gemm_check")  # (gemm_check: the GEMM layer's check on the user's card, which the contributor kit runs, 2026-12-01; ref_forward: the f32 CPU reference of bench\website_bench.ps1's KL, 2026-11-09; gguf_dump: a model's keys and tensors, for reports; xw_peak: the 140T's XMX GEMM in TOPS, 2026-11-12)
# (the owners' tools: in the kit only)
$kitExes = @("vision_testz", "pp_kit", "order_probe", "task_gen", "task_run", "gemm_check", "xw_peak", "replay_probe",
             "membw_probe", "gemv_grid", "event_probe", "mgpu_probe", "ref_forward", "gguf_dump")
# a tracked file the kit takes: the sources (zero\ but its kernels, which the programs compile at run time; src\,
# tools\, third_party\), tests\, bench\ and docker\ (a build from the sources). Nothing in
# them is opened by setup, the launchers, zero-server, zero-pi or the programs of the main package (checked by grep,
# 2026-12-18)
function Test-KitFile([string]$f) {
  if ($f -like "zero/kernels/*") { return $false }
  foreach ($d in "zero/", "src/", "tools/", "third_party/", "tests/", "bench/", "docker/") {
    if ($f.StartsWith($d)) { return $true }
  }
  return $false
}
if (-not $NoBuild) {
  $srcs = @($exes | ForEach-Object { "$_.cpp" })  # (splatted from a variable: @(...) inline is one argument)
  & (Join-Path $root "build.ps1") @srcs
  if (-not $?) { throw "build failed" }
}
$commit = (git rev-parse --short HEAD).Trim()
$dirty = (git status --porcelain --untracked-files=no) -ne $null
if ($Release -and $Release -notmatch '^\d{4}\.\d{2}\.\d{2}\.\d{2}$') { throw "-Release: yyyy.MM.dd.NN with two digits for NN, e.g. 2026.11.13.01 (got $Release)" }
$version = $(if ($Release) { $Release } else { Get-Date -Format "yyyy.MM.dd" }) + "-" + $commit + $(if ($dirty) { "-dirty" } else { "" })
if ($dirty) { Write-Warning "uncommitted changes go into the package (its version says -dirty): commit first for a release" }
$name = "inferzero-$version-win64"
$dist = Join-Path $root "dist"
$stage = Join-Path $dist $name
$kitName = "inferzero-$version-kit-win64"
$kitStage = Join-Path (Join-Path $dist "kit") $name  # (the main package's folder name: unpacked over it)
# (dist\kit\ holds this run's kit folder alone: an older one is not kept)
if (Test-Path (Join-Path $dist "kit")) { Remove-Item (Join-Path $dist "kit") -Recurse -Force }
foreach ($d in $stage, $kitStage) {
  if (Test-Path $d) { Remove-Item $d -Recurse -Force }
  New-Item -ItemType Directory -Force $d | Out-Null
}
# the tracked files, as they are in the working tree, but no .py: nothing a user runs needs Python (and since
# 2026-11-21 the repository holds none; the filter stays so that a stray one never ships)
# (and of the Markdown files only CHANGELOG.md, README.md and USAGE.md, 2026-11-17: the benchmark scripts and the KL
#  commands read USAGE.md as their text, the tests and runs README.md; docs/, QUEUE.md, BUGS.md, AGENTS.md and the
#  other notes stay on GitHub, ~0.85 MB of 1.5 MB of Markdown out of the package)
# (and every file of docs/, 2026-12-18: the help of serverz, zero-server and zero-pi sends users there; ~0.7 MB zipped)
$keepMd = @("CHANGELOG.md", "README.md", "USAGE.md")
# (nor the test PDFs, tests/data/*.pdf (0.55 MB): only tests/test_doc_read.cpp reads them, and skips without them)
$files = @(git ls-files | Where-Object {
  $_ -notlike "*.py" -and ($_ -notlike "*.md" -or $keepMd -contains $_ -or $_ -like "docs/*") -and
  $_ -notlike "tests/data/*.pdf" })
foreach ($f in $files) {
  $src = Join-Path $root $f
  if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { continue }  # (deleted, not yet committed)
  $dst = Join-Path $(if (Test-KitFile $f) { $kitStage } else { $stage }) $f
  New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
  Copy-Item -LiteralPath $src $dst
}
# the built exes and the OpenMP runtime, and the marker setup reads
$bin = Join-Path $stage "bin"
$kitBin = Join-Path $kitStage "bin"
New-Item -ItemType Directory -Force $bin, $kitBin | Out-Null
foreach ($e in $exes) {
  $leaf = Split-Path $e -Leaf
  $exe = Join-Path $root ("bin\" + $leaf + ".exe")
  if (-not (Test-Path $exe)) { throw "$exe is missing: build it (or run without -NoBuild)" }
  Copy-Item $exe $(if ($kitExes -contains $leaf) { $kitBin } else { $bin })
}
$omp = Join-Path $root "bin\vcomp140.dll"
if (-not (Test-Path $omp)) { throw "bin\vcomp140.dll is missing: build.ps1 copies it from Visual Studio's Redist folder" }
Copy-Item $omp $bin
@("inferzero $version (built $(Get-Date -Format 'yyyy-MM-dd HH:mm'), commit $commit)",
  "The exes in this folder are built: setup keeps them (setup -Rebuild builds them from the sources instead).") |
  Set-Content (Join-Path $bin "PREBUILT.txt") -Encoding utf8
@("inferzero $version kit (built $(Get-Date -Format 'yyyy-MM-dd HH:mm'), commit $commit)",
  "Unpack over the inferzero $version folder: the testers' tools in bin\, the sources, the tests and bench\.") |
  Set-Content (Join-Path $kitBin "KIT.txt") -Encoding utf8
# every file in exactly one of the two: the tracked files and the exes, nothing lost, nothing twice
$rel = { param($dir)
  @(Get-ChildItem $dir -Recurse -File | ForEach-Object { $_.FullName.Substring($dir.Length + 1).Replace("\", "/") }) }
$inMain = & $rel $stage
$inKit = & $rel $kitStage
$want = @($files | Where-Object { Test-Path -LiteralPath (Join-Path $root $_) -PathType Leaf }) +
        @($exes | ForEach-Object { "bin/" + (Split-Path $_ -Leaf) + ".exe" }) +
        @("bin/vcomp140.dll", "bin/PREBUILT.txt")
$both = @($inMain | Where-Object { $inKit -contains $_ })
$lost = @($want | Where-Object { $inMain -notcontains $_ -and $inKit -notcontains $_ })
$extra = @(($inMain + $inKit) | Where-Object { $want -notcontains $_ -and $_ -ne "bin/KIT.txt" })
if ($both.Count -or $lost.Count -or $extra.Count) {
  throw ("the main package and the kit do not hold every file once: in both $($both -join ', '); in neither " +
         "$($lost -join ', '); not asked for $($extra -join ', ')")
}
$kitList = Join-Path $dist "$name-kit-files.txt"
[IO.File]::WriteAllText($kitList, (($inKit | Sort-Object) -join "`n") + "`n", (New-Object Text.UTF8Encoding $false))
Write-Host ("{0} files in the main package, {1} in the kit (listed in {2})" -f $inMain.Count, $inKit.Count, $kitList)
# the zips
$zip = Join-Path $dist "$name.zip"
$kitZip = Join-Path $dist "$kitName.zip"
foreach ($z in $zip, $kitZip) { if (Test-Path $z) { Remove-Item $z -Force } }
Compress-Archive -Path $stage -DestinationPath $zip -CompressionLevel Optimal
Compress-Archive -Path $kitStage -DestinationPath $kitZip -CompressionLevel Optimal
# older packages go: dist\ kept every one, a full copy of the sources each (43 folders, audit 2026-11-12 #11). The
# newest ARC_DIST_KEEP (default 3) folders and zips stay; the released zips are on GitHub. Only names of this
# script's own form are touched.
$keep = if ($env:ARC_DIST_KEEP -match '^\d+$') { [Math]::Max(1, [int]$env:ARC_DIST_KEEP) } else { 3 }
# (the main packages and the kits counted apart)
foreach ($pkgRe in '^(arc)?inferzero-\d{4}\.\d{2}\.\d{2}(\.\d{2})?-[0-9a-f]{7}(-dirty)?-win64$',
                  '^inferzero-\d{4}\.\d{2}\.\d{2}(\.\d{2})?-[0-9a-f]{7}(-dirty)?-kit-win64$') {
foreach ($kind in @("dir", "zip")) {
  $items = @(Get-ChildItem $dist | Where-Object {
      if ($kind -eq "dir") { $_.PSIsContainer -and $_.Name -match $pkgRe } else { -not $_.PSIsContainer -and $_.BaseName -match $pkgRe -and $_.Extension -eq ".zip" } } |
    Sort-Object LastWriteTime -Descending)
  foreach ($old in ($items | Select-Object -Skip $keep)) {
    if ($old.FullName -eq $stage -or $old.FullName -eq $zip -or $old.FullName -eq $kitZip) { continue }
    Remove-Item $old.FullName -Recurse -Force -ErrorAction SilentlyContinue
  }
}
}
Write-Host ("{0} ({1:N1} MB): unpack it anywhere, then run setup.cmd (or zero-launcher.cmd once a model is there)" -f $zip, ((Get-Item $zip).Length / 1MB))
Write-Host ("{0} ({1:N1} MB): the testers' tools and the sources, unpacked over that folder" -f $kitZip,
            ((Get-Item $kitZip).Length / 1MB))
