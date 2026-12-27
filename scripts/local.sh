#!/usr/bin/env bash
# Run one (task, condition) of tasks/experiments.toml in MuJoCo on this Mac: free, and no instance.
#
#   scripts/local.sh <task> <condition> [--epochs N] [--seed S] [--tag T] [--cams top,left,right]
#                    [--viewer] [--keep-frames] [--dry-run]
#
#   scripts/local.sh T1 demo              the scripted demo
#   scripts/local.sh T1 demo --viewer     the same, watched live in MuJoCo's viewer, at real time
#   scripts/local.sh T1 demo --dry-run    print the command, run nothing
#
# The command is the instance's, with the embodiment's MuJoCo twin: yam_arena runs as yam_mujoco (phd_cap.harness.mujoco,
# whose local module builds it). Same task file, policy, flags and layouts per seed. MuJoCo's contacts are not PhysX's,
# so a local run checks the code, not the success rate: its trials never go into tasks/<task>/results.csv. Dream-1 is
# refused (it runs on the instance only).
#
# The run goes to tasks/<task>/logs-mujoco/<condition>[-<tag>]/ (not committed), named as pull.sh names a run's files:
#   T1-demo_3cb8c721.json        the log
#   videos/T1-demo-e0-top.mp4    trial e0's top camera (--cams picks the cameras, default all three)
# The raw frames (about 0.5 MB per control step, so 1.2 GB per 2,400-step trial) are deleted once the videos are made,
# unless --keep-frames. A folder holds one run: give a repeat a --tag.
# --viewer opens MuJoCo's window through the top camera (-E viewer=true, [ and ] for the wrist cameras, Esc for a free
# view) and paces the run to real time. It changes nothing the policy sees. On macOS it starts inspect-robots through
# mjpython, which MuJoCo's viewer needs. Closing the window lets the run go on.
# Next: inspect-robots view tasks/<task>/logs-mujoco/<condition>[-<tag>] for the trial reports in the browser.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() OPTS=() TAG=() DRY=0 KEEP=0 VIEWER=0 CAMS=top,left,right
while [ $# -gt 0 ]; do
  case "$1" in
    --epochs|--seed) OPTS+=("$1" "${2:?$1 needs a value}"); shift ;;
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --cams) CAMS=${2:?--cams needs a list like top,right}; shift ;;
    --keep-frames) KEEP=1 ;;
    --viewer) VIEWER=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[ "${#POS[@]}" = 2 ] || die "Give a task and a condition, e.g. scripts/local.sh T1 demo (list them: uv run python -m phd_cap.harness.experiments list)"
need gum jq uv
RUN=("${POS[@]}" ${TAG[@]+"${TAG[@]}"})

plan=$(local_py -m phd_cap.harness.mujoco.local "${RUN[@]}" ${OPTS[@]+"${OPTS[@]}"}) || die "No local run for ${RUN[*]}"
field() { jq -r ".$1" <<< "$plan"; }
if [ "$DRY" = 1 ]; then
  jq -r '"name     \(.name) (MuJoCo, on this Mac)\nin       \(.cwd)\nlogs     \(.logs)\ntrials   \(.trials)\ncommand  \(.command)"' <<< "$plan"
  exit 0
fi
need ffmpeg

NAME=$(field name)
OUT=$(field log_dir)
SHOW=$(field logs)
[ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$SHOW/ already holds a run: give this one a --tag, or move it away"
ARGV=()
while IFS= read -r arg; do ARGV+=("$arg"); done < <(jq -r '.argv[]' <<< "$plan")
if [ "$VIEWER" = 1 ]; then
  ARGV+=(-E viewer=true)
  if [ "$(uname)" = Darwin ]; then
    # MuJoCo's viewer on macOS runs only in a process mjpython started: inspect-robots' CLI module, under mjpython.
    # mjpython looks for libpython beside the venv's python, a link to uv's own build: point it at the build's lib/.
    # It is env's argument, not the environment, because macOS drops DYLD_* variables on the way into /usr/bin/env.
    libdir=$(local_py -c 'import os, sys; print(os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(sys.executable))), "lib"))')
    ARGV=(env "DYLD_FALLBACK_LIBRARY_PATH=$libdir" mjpython -m inspect_robots.cli "${ARGV[@]:1}")
  fi
fi

title "$NAME in MuJoCo" "$(field trials) trial(s) on this Mac, $(field embodiment)"
mkdir -p "$OUT"
rc=0
(cd "$ROOT/$(field cwd)" && env -u VIRTUAL_ENV uv run --project "$ROOT" --quiet "${ARGV[@]}") || rc=$?

# inspect-robots names the log <task>_<id>.json in lower case: name it after the run, as scripts/pull.sh does.
LOG=""
for log in "$OUT"/*.json; do
  [ -e "$log" ] && [[ "$log" != *.live.json ]] || continue
  [ -z "$LOG" ] || die "$SHOW/ holds more than one log"
  id=$(basename "$log" .json)
  LOG="$OUT/${NAME}_${id##*_}.json"
  [ "$log" = "$LOG" ] || mv "$log" "$LOG"
done
[ -n "$LOG" ] || die "The run wrote no log (inspect-robots exit status $rc)"
ok "Log in $SHOW/$(basename "$LOG")"

frames=$(jq -r '.stats.frames_dir // empty' "$LOG")
if [ -n "$frames" ] && [ -d "$frames" ]; then
  rendered=1
  (cd "$ROOT" && env -u VIRTUAL_ENV uv run --quiet inspect-robots video "$LOG" >/dev/null) \
    || { rendered=0; warn "Rendering the videos failed: the frames stay in $frames"; }
  mkdir -p "$OUT/videos"
  n=0
  for mp4 in "$frames"/*_cam.mp4; do
    [[ "$mp4" =~ -e([0-9]+)~(.+)_cam\.mp4$ ]] || continue  # ~f1~<scene>-e<epoch>~<camera>_cam.mp4
    epoch=${BASH_REMATCH[1]} cam=${BASH_REMATCH[2]}
    [[ ",$CAMS," == *",$cam,"* ]] || continue
    mv "$mp4" "$OUT/videos/$(trial_file "$NAME" "$epoch" "$cam" mp4)"
    n=$((n + 1))
  done
  ok "$n video(s) in $SHOW/videos/"
  # A render that failed part way leaves some cameras without a video: their frames are the only copy.
  if [ "$KEEP" = 0 ] && [ "$rendered" = 1 ] && [ "$n" -gt 0 ]; then
    rm -rf "$frames"
    rmdir "$OUT/frames" 2>/dev/null || true
  fi
fi

info "Trial reports: uv run inspect-robots view $SHOW"
exit "$rc"
