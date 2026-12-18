@echo off
rem inferzero benchmarks for testers (bench\run_tests.ps1): double-click, leave it running, then drag the zip
rem that appears on the Desktop into the GitHub issue.
rem   run-tests.cmd          everything (overnight)
rem   run-tests.cmd quick    a shorter round (about an hour)
rem   run-tests.cmd quick 27B   only the models with 27B in their file name
set "PSModulePath="
if not exist "%~dp0bench\run_tests.ps1" (
  echo The benchmarks come in the kit of this release: unpack inferzero-^<version^>-kit-win64.zip over this folder.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bench\run_tests.ps1" %*
pause
