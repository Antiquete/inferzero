# The engine's programs parse under g++ (WSL), as the Linux build compiles them (build.sh's flags, -fsyntax-only):
# g++ refuses what MSVC lets through, e.g. a narrowing in a positional initializer (an int in a bool field of
# gemm::KindEntry's rows: a field put in the middle shifted every value after it, 2026-12-19). Skips where WSL or its
# g++ is missing. -Files: other sources to parse (default: runz and serverz, which include the whole engine).
param([string[]]$Files = @("zero/runz.cpp", "zero/serverz.cpp"))
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command wsl -ErrorAction SilentlyContinue)) {
  Write-Output "test_gxx_syntax: skipped (WSL not found)"
  exit 0
}
$wroot = (& wsl -e wslpath -a ($root -replace '\\', '/') 2>$null | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $wroot) {
  Write-Output "test_gxx_syntax: skipped (WSL not found: no distribution)"
  exit 0
}
$gxx = (& wsl -e bash -c "command -v g++" 2>$null | Out-String).Trim()
if (-not $gxx) { Write-Output "test_gxx_syntax: skipped (g++ not found in WSL: sudo apt install g++)"; exit 0 }
# (build.sh's FLAGS without the code generation: -O2, -rdynamic; the AVX2 / FMA / F16C intrinsics need their -m flags)
$flags = "-std=c++20 -fsyntax-only -mavx2 -mfma -mf16c -fopenmp -include src/cpu_check.h -include src/log.h " +
         "-I third_party -pthread"
$fail = 0
foreach ($f in $Files) {
  $o = (& wsl -e bash -c "cd '$wroot' && g++ $flags '$f' 2>&1" | Out-String)
  $code = $LASTEXITCODE
  if ($code -ne 0) {
    $fail++
    Write-Output "FAIL $f (g++ exit $code):"
    Write-Output (($o -split "`n" | Select-Object -First 30) -join "`n")
  } else {
    Write-Output "ok   $f"
  }
}
if ($fail) { Write-Output "test_gxx_syntax: $fail of $($Files.Count) failed"; exit 1 }
Write-Output "test_gxx_syntax: all passed ($($Files.Count) files)"
exit 0
