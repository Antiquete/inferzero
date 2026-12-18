#!/usr/bin/env bash
# Pictures on a split model against one GPU: the encoder's rows, the times and the answer, in one file to post.
# Close the server and anything else using the GPU. In the release folder with its kit unpacked over it, run:
#   bash bench/vision_split.sh --model ~/models/model.gguf --mmproj ~/models/mmproj.gguf \
#     --image bench/small-text.png --gpus 2
# (Windows: bench\vision_split.ps1, the same runs and lines)
# Runs in turns: one GPU, then every N of --gpus as the tensor split and as the layer split (--split layer), then one
# GPU again. Every run reads the same picture and is forced onto the first run's answer (bin/vision_testz,
# ARC_VIS_LM_FORCE), so the log-probs compare step by step (ARC_VIS_LM_REF). One line per run: the rows' hash, the
# encoder's, the prompt's and the generation's times; then a verdict per split:
#   rows SAME / DIFFERENT  the encoder runs once on one GPU, so its rows are the same bits on every split
#   KL mean / max, the top token without the near-ties  the model's answer on the split against one GPU's
#   PASS  the rows the same, KL mean <= 0.015, the top token >= 98 % without near-ties (docs/multi-gpu.md)
# Options:
#   --model, --mmproj, --image   the model, its projector and a picture (png / jpg)
#   --gpus 2,3,4                 the splits to run (default 2); each needs that many GPUs, or --sim
#   --tokens N                   the picture's tokens at most (default: the projector's own; 300 with --sim)
#   --steps N                    the answer's steps (default 32)
#   --sim                        every shard on one GPU (ARC_TP_SIM=1): correctness only, the times mean nothing
#   --out FILE                   the file to write (default inferzero-vision-split-<date>.txt)
#   --step-limit S               a run still going after S seconds is stopped as a hang (default 600); a hang or
#                                a lost GPU ends the series
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EXE="$ROOT/bin/vision_testz"
GUARD="$ROOT/bench/gpu_guard.sh"
MODEL="" MMPROJ="" IMAGE="" GPUS="2" TOKENS=0 STEPS=32 SIM=0 OUT="" STEP_LIMIT=600
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --mmproj) MMPROJ="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --tokens) TOKENS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --sim) SIM=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --step-limit) STEP_LIMIT="$2"; shift 2 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "vision_split: unknown option $1 (--help lists them)" >&2; exit 1 ;;
  esac
done
for f in "$MODEL" "$MMPROJ" "$IMAGE"; do
  if [ -z "$f" ] || [ ! -f "$f" ]; then
    echo "vision_split: give --model, --mmproj and --image as files that exist (got '$f')" >&2; exit 1
  fi
done
if [ ! -x "$EXE" ]; then
  echo "vision_split: no bin/vision_testz here: unpack the release's kit over this folder" >&2; exit 1
fi
SPLITS=()
for n in ${GPUS//,/ }; do case "$n" in [2-9]) SPLITS+=("$n") ;; esac; done
if [ ${#SPLITS[@]} -eq 0 ]; then echo "vision_split: --gpus takes 2..9, e.g. 2 or 2,3,4" >&2; exit 1; fi
# (every shard on one GPU: a small picture keeps the memory in bounds)
if [ "$SIM" = 1 ] && [ "$TOKENS" -le 0 ]; then TOKENS=300; fi
[ -n "$OUT" ] || OUT="$PWD/inferzero-vision-split-$(date +%Y-%m-%d-%H%M).txt"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/inferzero-vision-split-XXXXXX")
trap 'rm -rf "$WORK"' EXIT
# (a copy of the picture: vision_testz writes its rows and ids next to it, so they stay out of your folder)
PIC="$WORK/picture.${IMAGE##*.}"
cp "$IMAGE" "$PIC"
: > "$OUT"
say() { printf '%s\n' "$1"; printf '%s\n' "$1" >> "$OUT"; }

VER="a build from source"
[ -f "$ROOT/bin/PREBUILT.txt" ] && VER=$(head -1 "$ROOT/bin/PREBUILT.txt")
say "inferzero vision_split: $VER"
extra=""
[ "$TOKENS" -gt 0 ] && extra=", at most $TOKENS picture tokens"
[ "$SIM" = 1 ] && extra="$extra, ARC_TP_SIM=1 (times mean nothing)"
say "model $(basename "$MODEL"), projector $(basename "$MMPROJ"), picture $(basename "$IMAGE");\
 splits $(IFS=,; echo "${SPLITS[*]}"); $STEPS steps$extra"

RUN_N=(1) RUN_LAYER=(0) RUN_NAME=("1 GPU")
for n in "${SPLITS[@]}"; do
  RUN_N+=("$n" "$n"); RUN_LAYER+=(0 1); RUN_NAME+=("$n GPUs tensor" "$n GPUs layer")
done
RUN_N+=(1); RUN_LAYER+=(0); RUN_NAME+=("1 GPU again")

BASE="$WORK/run0.lm"
BASE_HASH=""
RESULTS=()
field() { grep -o -E "$1" "$2" | head -1 | sed -E "s/$1/\\1/"; }
for i in "${!RUN_N[@]}"; do
  lm="$WORK/run$i.lm" log="$WORK/run$i.txt"
  a=("$EXE" "$MODEL" "$MMPROJ" "$PIC")
  [ "$TOKENS" -gt 0 ] && a+=("$TOKENS")
  a+=(--steps "$STEPS")
  if [ "${RUN_N[$i]}" -gt 1 ]; then
    a+=(--gpus "${RUN_N[$i]}")
    [ "${RUN_LAYER[$i]}" = 1 ] && a+=(--split layer)
  fi
  envs=(ARC_VIS_LM="$lm")
  [ "$i" -gt 0 ] && envs+=(ARC_VIS_LM_FORCE="$BASE.tok" ARC_VIS_LM_REF="$BASE")
  [ "$SIM" = 1 ] && envs+=(ARC_TP_SIM=1)
  env "${envs[@]}" bash "$GUARD" --timeout "$STEP_LIMIT" -- "${a[@]}" > "$log" 2>&1
  code=$?
  hash=$(field "rows' hash ([0-9a-f]+)" "$log")
  enc=$(field "GPU encoder ([0-9.]+) ms" "$log")
  pms=$(field "prompt ([0-9.]+) ms, generation" "$log")
  gms=$(field "generation: [0-9]+ steps in ([0-9.]+) ms" "$log")
  v=$(field "against ARC_VIS_LM_REF: (.*)$" "$log")
  [ "$i" = 0 ] && BASE_HASH="$hash"
  say "$(printf '%-16s exit %s  rows'"'"' hash %s  encoder %s ms  prompt %s ms  generation %s ms' \
    "${RUN_NAME[$i]}" "$code" "$hash" "$enc" "$pms" "$gms")"
  if [ "$code" != 0 ]; then
    say "  stopped: this run failed (exit $code); its last lines:"
    tail -6 "$log" | while IFS= read -r l; do say "    $l"; done
    if [ "$code" = 3 ] || [ "$code" = 4 ] || [ "$code" = 124 ] || grep -q -i -E "device lost|TDR|hang" "$log"; then
      say "  a stall: no further runs"; break
    fi
    continue
  fi
  if [ "$i" -gt 0 ]; then
    kl=$(printf '%s' "$v" | sed -n -E 's/.*KL mean ([0-9.]+) max.*/\1/p'); kl=${kl:-99}
    pct=$(printf '%s' "$v" | sed -n -E 's/.*\(([0-9.]+) %\).*/\1/p'); pct=${pct:-0}
    rows=DIFFERENT
    [ -n "$hash" ] && [ "$hash" = "$BASE_HASH" ] && rows=SAME
    verdict=FAIL
    if [ "$rows" = SAME ] && awk -v k="$kl" -v p="$pct" 'BEGIN { exit !(k <= 0.015 && p >= 98) }'; then verdict=PASS; fi
    RESULTS+=("$(printf '%-16s rows %s; %s; %s' "${RUN_NAME[$i]}" "$rows" "$v" "$verdict")")
  fi
done
say ""
say "Against one GPU (the first run):"
for r in "${RESULTS[@]}"; do say "  $r"; done
say ""
say "Written to $OUT: please post it in your card's thread (#121-#131)."
