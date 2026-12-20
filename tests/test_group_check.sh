#!/usr/bin/env bash
# The launch groups of ARC_ZE_UNORDERED=1 (#125, #135) on one model and one GPU, with ARC_ZE_GROUP_CHECK=1:
#   bash tests/test_group_check.sh model.gguf [--mtp] [--keep DIR]
#   (Windows: tests\test_group_check.ps1 -Model model.gguf [-Mtp], the same runs and verdicts)
# 1. Greedy, 64 tokens of tests/draft_prompt_code.txt, as four runs: without the switch, with it, with it and the
#    check, and without it again. The logits (--dump-logits) the same bit for bit in all four, and the check silent.
#    --mtp: the same with the model's MTP head (--mtp --draft mtp), whose verification passes of 2-8 rows take the
#    groups of 2-8 rows. The expert path is pinned (ARC_XCPU=0): with the CPU taking the expert cache's misses the
#    logits depend on what the cache held, and two runs of the same build differ.
# 2. The H8 case: a prompt chunk's q / k / v grouped on purpose (ARC_ZE_GROUP_H8_TEST=1, with ARC_H8_NORM=0 so the
#    rotation is the lazy one of the first H8 GEMM, h8_act). The check must stop that run and name the rotation: an
#    H8Share's rotation has to finish before a group starts. (A weight's first H8 use rotates the weight too,
#    h8r_weights, and may be met first.) With weights decoded just in time (W8: the streamed MoE models) the first
#    GEMM's decode (decode_w8_*) is the lazy step met first, and the stop names it instead. A run that stops at none
#    of them and takes no H8 GEMM (the two-pass activations, an iGPU without it) is said and skipped.
# Needs bin/runz and a GPU; the shell's ARC_* switches are cleared for the runs. Exit 1 on a failure.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNZ="$ROOT/bin/runz"
MODEL=""
MTP=0
KEEP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mtp) MTP=1 ;;
    --keep) KEEP="$2"; shift ;;
    *) MODEL="$1" ;;
  esac
  shift
done
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
  echo "test_group_check: FAIL: no model file (bash tests/test_group_check.sh model.gguf [--mtp])"
  exit 1
fi
if [ ! -x "$RUNZ" ]; then echo "test_group_check: FAIL: no bin/runz (./build.sh runz)"; exit 1; fi
for v in $(env | sed -n 's/^\(ARC_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
T=${KEEP:-$(mktemp -d)}
mkdir -p "$T"
[ -z "$KEEP" ] && trap 'rm -rf "$T"' EXIT
pass=0
fail=0
check() {
  if [ "$1" -eq 0 ]; then pass=$((pass + 1)); else fail=$((fail + 1)); printf 'FAIL: %s\n' "$2"; fi
}
run() {  # name, mtp (0 / 1), then the switches
  local name=$1 mtp=$2
  shift 2
  local extra=()
  [ "$mtp" -eq 1 ] && extra=(--mtp --draft mtp)
  env ARC_XCPU=0 "$@" "$RUNZ" "$MODEL" --text-file "$ROOT/tests/draft_prompt_code.txt" --n 64 "${extra[@]}" \
    --dump-logits "$T/$name.bin" > "$T/$name.log" 2>&1
}
modes=(0)
[ "$MTP" -eq 1 ] && modes=(0 1)
for m in "${modes[@]}"; do
  tag=$([ "$m" -eq 1 ] && echo mtp || echo plain)
  run "${tag}_off" "$m"
  check $? "$tag: the run without the switch failed (see $T/${tag}_off.log)"
  run "${tag}_on" "$m" ARC_ZE_UNORDERED=1
  check $? "$tag: the run with ARC_ZE_UNORDERED=1 failed"
  run "${tag}_check" "$m" ARC_ZE_UNORDERED=1 ARC_ZE_GROUP_CHECK=1
  rc=$?
  check $rc "$tag: ARC_ZE_GROUP_CHECK stopped the run: $(grep -m1 ARC_ZE_GROUP_CHECK "$T/${tag}_check.log")"
  run "${tag}_off2" "$m"
  check $? "$tag: the second run without the switch failed"
  cmp -s "$T/${tag}_off.bin" "$T/${tag}_off2.bin"
  check $? "$tag: two runs without the switch differ: the comparison below means nothing"
  for v in on check; do
    cmp -s "$T/${tag}_off.bin" "$T/${tag}_$v.bin"
    check $? "$tag: the logits with $v differ from those without the switch"
  done
  if [ "$m" -eq 1 ] && ! grep -q "^MTP:" "$T/${tag}_on.log"; then
    check 1 "mtp: the model drafted nothing (no MTP head in this file?)"
  fi
done

# the H8 case
env ARC_ZE_GROUP_CHECK=1 ARC_ZE_GROUP_H8_TEST=1 ARC_H8_NORM=0 "$RUNZ" "$MODEL" \
  --text-file "$ROOT/tests/draft_prompt_code.txt" --n 1 --prof > "$T/h8.log" 2>&1
rc=$?
if grep -q "ARC_ZE_GROUP_CHECK: .*h8" "$T/h8.log"; then
  # (the rotation, h8_act / h8r_act; or, the first time a weight goes through H8, its own rotation, h8r_weights)
  check 0 ""
  echo "h8: stopped at $(grep -o -m1 'h8[a-z_]*' "$T/h8.log" | head -1)"
elif grep -q "ARC_ZE_GROUP_CHECK: .*decode_w8" "$T/h8.log"; then
  # (weights decoded just in time, W8: the decode of the first GEMM's weights is the lazy step the check meets first,
  #  ahead of the rotation; stopped all the same)
  check 0 ""
  echo "h8: stopped at the just-in-time weight decode (decode_w8), which comes before the rotation on this model"
elif [ $rc -ne 0 ]; then
  check 1 "h8: the run stopped, but not at the rotation: $(grep -m1 -i 'error' "$T/h8.log")"
elif grep -q "h8_act" "$T/h8.log"; then
  check 1 "h8: the prompt's H8 rotation ran inside a group and the check let it through"
else
  echo "h8: no H8 rotation in this model's prompt chunks: skipped"
fi

echo "test_group_check: $pass passed, $fail failed ($(basename "$MODEL"))"
[ "$fail" -eq 0 ]
