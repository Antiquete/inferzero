#!/usr/bin/env bash
# The Linux package: dist/inferzero-<version>-linux-x64.tar.gz, the Linux side of scripts/make-package.ps1. Unpacked
# anywhere, ./zero-launcher.sh runs without a compiler: bin/ holds the programs of progs below (runz, serverz, the
# probes and the task tests among them) built by ./build.sh, and bin/PREBUILT.txt says so. It holds every file git
# tracks but the .py ones (the sources too, so ./build.sh still builds), nothing
# untracked (no recordings, reports or models). Since 2026-12-18 in two archives, as make-package.ps1: the main one,
# and dist/inferzero-<version>-kit-linux-x64.tar.gz with the testers' tools (kit_progs), the sources, the tests and
# bench/ (kit_file), whose folder has the main archive's name, so it unpacks over it. Every file is in exactly one
# of the two (checked), and the kit's files are listed in dist/<name>-kit-files.txt.
#   scripts/make-package-linux.sh                       build, then the archive
#   scripts/make-package-linux.sh --no-build            the programs as they are in bin/
#   scripts/make-package-linux.sh --release 2026.11.14.13   the release's number in the name (yyyy.MM.dd.NN)
# Built on Ubuntu 24.04 (glibc 2.39), it runs there and on newer systems. It needs the system's libstdc++ and GCC's
# OpenMP runtime (libgomp1: present on desktops, maybe not on a minimal install; ./zero-launcher.sh --check says) and
# curl for the launcher's downloads (no Python). The GPU runtime is the user's: Intel's compute runtime and Level Zero loader.
set -euo pipefail
cd "$(dirname "$0")/.."
build=1; release=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) build=0 ;;
    --release) [ $# -ge 2 ] || { echo "--release needs a number (yyyy.MM.dd.NN)" >&2; exit 2; }; release="$2"; shift ;;
    *) echo "make-package-linux.sh: unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
if [ -n "$release" ] && ! [[ "$release" =~ ^[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{2}$ ]]; then
  echo "--release: yyyy.MM.dd.NN with two digits for NN, e.g. 2026.11.14.13 (got $release)" >&2; exit 2
fi
progs=(runz serverz mgpu_probe ref_forward gpu_bench xw_peak gemm_check membw_probe clinfo gemv_grid task_gen task_run
       pp_kit vision_testz order_probe)
# (xw_peak: gpu_sweep.sh's phase X, 2026-11-21; gemm_check: the contributor kit's check of the GEMM layer,
#  2026-12-01; membw_probe / clinfo: gemv_probe.sh's read rate and header, #121, 2026-12-07; gemv_grid: the GEMV's
#  grid without decode, #121; task_gen / task_run: the task tests contributors run, docs/task-tests.md, 2026-12-14;
#  pp_kit: owners time new prompt kernels with it, 2026-12-15; vision_testz: an image encoder
#  timed on a picture, order_probe: launch order and groups in recorded lists, 2026-12-16)
# (the testers' tools: in the kit only)
kit_progs=" mgpu_probe ref_forward xw_peak gemm_check membw_probe gemv_grid task_gen task_run pp_kit vision_testz"
kit_progs+=" order_probe "
# a tracked file the kit takes: the sources (zero/ but its kernels, compiled at run time; src/, tools/, third_party/),
# tests/, bench/ and docker/; none of them is opened by the launcher or the main programs
kit_file() {
  case "$1" in zero/kernels/*) return 1 ;; zero/*|src/*|tools/*|third_party/*|tests/*|bench/*|docker/*) return 0 ;; esac
  return 1
}
[ $build -eq 1 ] && ./build.sh "${progs[@]}"
commit=$(git rev-parse --short HEAD)
dirty=""; [ -n "$(git status --porcelain --untracked-files=no)" ] && dirty="-dirty"
[ -n "$dirty" ] && echo "warning: uncommitted changes go into the package (its version says -dirty): commit first for a release" >&2
version="${release:-$(date +%Y.%m.%d)}-$commit$dirty"
name="inferzero-$version-linux-x64"
stage="dist/$name"
kit_stage="dist/kit/$name"  # (the main archive's folder name: unpacked over it)
rm -rf "$stage" dist/kit; mkdir -p "$stage/bin" "$kit_stage/bin"
# the tracked files, as they are in the working tree (a deleted, not yet committed one skipped), but no .py:
# nothing a user runs needs Python, and the developers' scripts stay in the repository (2026-11-15)
git ls-files -z | while IFS= read -r -d '' f; do
  [ -f "$f" ] || continue
  case "$f" in *.py) continue ;; esac
  # (Markdown: only CHANGELOG.md, README.md and USAGE.md, as make-package.ps1: the benchmarks read USAGE.md, the
  #  tests README.md; the other notes stay on GitHub, 2026-11-17)
  # (and every file of docs/, 2026-12-18: the help of serverz, the launcher and zero-pi sends users there)
  case "$f" in CHANGELOG.md|README.md|USAGE.md|docs/*) ;; *.md) continue ;; esac
  case "$f" in tests/data/*.pdf) continue ;; esac  # (only tests/test_doc_read.cpp reads them, and skips without them)
  to="$stage"; kit_file "$f" && to="$kit_stage"
  mkdir -p "$to/$(dirname "$f")"
  cp -p "$f" "$to/$f"
done
for p in "${progs[@]}"; do
  [ -x "bin/$p" ] || { echo "bin/$p is missing: build it (or run without --no-build)" >&2; exit 1; }
  to="$stage"; [[ "$kit_progs" == *" $p "* ]] && to="$kit_stage"
  cp -p "bin/$p" "$to/bin/"
done
# (every shell script runnable, bench/gpu_guard.sh and bench/contrib_kit.sh among them: a checkout on /mnt/c has no
#  git file modes for cp -p to keep, 2026-11-28)
find "$stage" "$kit_stage" -name '*.sh' -type f -exec chmod +x {} +
printf 'inferzero %s (built %s, commit %s, %s)\nThe programs in this folder are built: ./zero-launcher.sh runs them (./build.sh builds them from the sources instead).\n' \
  "$version" "$(date '+%Y-%m-%d %H:%M')" "$commit" "$("${CXX:-g++}" --version | head -1)" > "$stage/bin/PREBUILT.txt"
# (owned by root in the archive, not the builder's uid: unpacked by root into /opt, the files must not belong to
#  whichever user has that uid there)
printf 'inferzero %s kit (built %s, commit %s)\nUnpack over the inferzero %s folder: %s\n' \
  "$version" "$(date '+%Y-%m-%d %H:%M')" "$commit" "$version" \
  "the testers' tools in bin/, the sources, the tests and bench/." > "$kit_stage/bin/KIT.txt"
# every file in exactly one of the two: the tracked files and the programs, nothing lost, nothing twice
want=$( { git ls-files | while IFS= read -r f; do
            [ -f "$f" ] || continue
            case "$f" in *.py|tests/data/*.pdf) continue ;; esac
            case "$f" in CHANGELOG.md|README.md|USAGE.md|docs/*) ;; *.md) continue ;; esac
            echo "$f"
          done
          for p in "${progs[@]}"; do echo "bin/$p"; done; echo bin/PREBUILT.txt; echo bin/KIT.txt; } | sort)
(cd "$stage" && find . -type f | sed 's#^\./##' | sort) > "dist/$name-main-files.txt"
(cd "$kit_stage" && find . -type f | sed 's#^\./##' | sort) > "dist/$name-kit-files.txt"
both=$(comm -12 "dist/$name-main-files.txt" "dist/$name-kit-files.txt")
have=$(sort -m "dist/$name-main-files.txt" "dist/$name-kit-files.txt")
if [ -n "$both" ] || [ "$have" != "$want" ]; then
  echo "the main archive and the kit do not hold every file once: in both: $both" >&2
  diff <(echo "$want") <(echo "$have") >&2 || true
  exit 1
fi
rm -f "dist/$name-main-files.txt"
echo "$(find "$stage" -type f | wc -l) files in the main archive, $(wc -l < "dist/$name-kit-files.txt") in the kit" \
  "(listed in dist/$name-kit-files.txt)"
tar -C dist --owner=0 --group=0 --numeric-owner -czf "dist/$name.tar.gz" "$name"
tar -C dist/kit --owner=0 --group=0 --numeric-owner -czf "dist/inferzero-$version-kit-linux-x64.tar.gz" "$name"
# (older packages go, as make-package.ps1 does: the newest ARC_DIST_KEEP (default 3) folders and archives of this
#  script's own name form stay; anything else in dist/ is left alone; a form with nothing in dist/ is no error: the
#  kit has no folder of its own there, and grep finding nothing ends the script under pipefail, as on CI since
#  2026-12-18)
keep="${ARC_DIST_KEEP:-3}"; [[ "$keep" =~ ^[0-9]+$ ]] || keep=3; [ "$keep" -ge 1 ] || keep=1
for own in '^inferzero-[0-9]{4}\.[0-9]{2}\.[0-9]{2}(\.[0-9]{2})?-[0-9a-f]{7,}(-dirty)?-linux-x64' \
           '^inferzero-[0-9]{4}\.[0-9]{2}\.[0-9]{2}(\.[0-9]{2})?-[0-9a-f]{7,}(-dirty)?-kit-linux-x64'; do
  (cd dist && ls -1dt -- */ 2>/dev/null | sed 's#/$##' | { grep -E "$own\$" || true; } |
    tail -n +$((keep + 1)) | xargs -r rm -rf --)
  (cd dist && ls -1t -- *.tar.gz 2>/dev/null | { grep -E "$own\.tar\.gz\$" || true; } |
    tail -n +$((keep + 1)) | xargs -r rm -f --)
done
echo "dist/$name.tar.gz ($(du -h "dist/$name.tar.gz" | cut -f1)): unpack it anywhere, then ./zero-launcher.sh"
kit_tgz="dist/inferzero-$version-kit-linux-x64.tar.gz"
echo "$kit_tgz ($(du -h "$kit_tgz" | cut -f1)): the testers' tools and the sources, unpacked over that folder"
