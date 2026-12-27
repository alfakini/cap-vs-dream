#!/usr/bin/env bash
# Camera frames of a task's development layouts, captured on the instance (phd_cap.harness.capture) and copied here,
# to build and check the vision perception, or just to see what the cameras see.
#
#   scripts/capture.sh <task> [--seed S] [--epochs N] [--width W --height H] [--hold N] [--probes] [--looks]
#                      [--surveys] [--overlay]
#
#   scripts/capture.sh T1                       5 layouts of seed 1 at 1280x720, into captures/T1/1280x720/
#   scripts/capture.sh T5 --probes --overlay    also each part put inside each container, and the boxes drawn
#   scripts/capture.sh T1 --width 640 --height 360 --epochs 1
#   scripts/capture.sh T6 --looks --surveys     also each part and each half of the table from a wrist camera
#
# Each layout's folder, seed<S>-e<epoch>/ (probe-<part>-<container>-<spot>/ for a probe), holds top_cam.png,
# left_cam.png and right_cam.png at the render size, and meta.json: each camera's pose and intrinsics, each object's
# exact state, and the seconds each step took. The layouts are those a run with --seed has in its epochs, the parts
# shifted and turned as in that run, with the arms at the ready pose. Seed 0 is refused: its layouts are the evaluated
# ones. --overlay draws each object's exact box on the top camera's image (scripts/overlay.py, <camera>-overlay.png),
# which checks the camera model. Free: the regular instance, no policy. captures/ is ignored by git.
# Settings: BREV_INSTANCE.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

TASK="" SEED=1 EPOCHS=5 WIDTH=1280 HEIGHT=720 HOLD=10 PROBES=() OVERLAY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --seed) SEED=${2:?--seed needs a value}; shift ;;
    --epochs) EPOCHS=${2:?--epochs needs a value}; shift ;;
    --width) WIDTH=${2:?--width needs a value}; shift ;;
    --height) HEIGHT=${2:?--height needs a value}; shift ;;
    --hold) HOLD=${2:?--hold needs a value}; shift ;;
    --probes|--looks|--surveys) PROBES+=("$1") ;;
    --overlay) OVERLAY=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) [ -z "$TASK" ] || die "One task only (try --help)"; TASK=$1 ;;
  esac
  shift
done
[ -f "$ROOT/tasks/$TASK/task.py" ] || die "Give a task with a task file, e.g. scripts/capture.sh T1 (try --help)"
for n in "$SEED" "$EPOCHS" "$WIDTH" "$HEIGHT" "$HOLD"; do [[ "$n" =~ ^[0-9]+$ ]] || die "Not a whole number: $n"; done
[ "$((10#$SEED))" != 0 ] || die "Seed 0 gives the evaluated layouts: capture development seeds only"
[ "$((10#$EPOCHS))" -ge 1 ] && [ "$((10#$WIDTH))" -ge 1 ] && [ "$((10#$HEIGHT))" -ge 1 ] \
  || die "--epochs, --width and --height need at least 1"
need ssh rsync uv gum

SIZE="${WIDTH}x${HEIGHT}"
OUT="$ROOT/captures/$TASK/$SIZE"
JOB="capture-$TASK"
title "Capture $TASK" "seed $SEED, $EPOCHS layouts at $SIZE${PROBES[*]:+, with ${PROBES[*]}}"
ensure_running >/dev/null
"$(dirname "$0")/sync.sh"

RR="$(dirname "$0")/remote-run.sh"
"$RR" "$JOB" --arena --force --cd "\$HOME/$REMOTE_REPO" --sh \
  "$ARENA_PY -m phd_cap.harness.capture tasks/$TASK/task.py --out \$HOME/captures --seed $SEED --epochs $EPOCHS --width $WIDTH --height $HEIGHT --hold $HOLD ${PROBES[*]:-}"
info "Isaac Sim takes about a minute to start, then a layout takes a few seconds (a probe as many)"
"$RR" "$JOB" --wait --timeout 3600 --tail 4 || die "The capture failed: scripts/remote-run.sh $JOB --tail 60"

mkdir -p "$OUT"
rsync -az -e "ssh $SSH_OPTS" "$BREV_INSTANCE:captures/$TASK/$SIZE/" "$OUT/" || die "Couldn't copy ~/captures/$TASK/$SIZE"
ok "Frames in ${OUT#"$ROOT"/}/"
if [ "$OVERLAY" = 1 ]; then
  local_py "$ROOT/scripts/overlay.py" "$OUT"/*/ >/dev/null || die "Couldn't draw the boxes (scripts/overlay.py)"
  ok "Boxes drawn: ${OUT#"$ROOT"/}/*/top_cam-overlay.png"
fi
info "Look: open ${OUT#"$ROOT"/}/seed$SEED-e0/top_cam.png"
