#!/usr/bin/env bash
# Copy a run's log, and each trial's top-camera video, from the instance into tasks/<task>/logs/<condition>[-<tag>]/.
#
#   scripts/pull.sh <task> <condition> [--tag T]   the log of ~/yam-eval/<task>-<condition>[-<tag>]/ and every trial's
#                                                  top-camera MP4
#   scripts/pull.sh T1 dream --no-videos           only the log
#   scripts/pull.sh T1 dream --cams top,left,right
#
# The task, condition and tag are the ones given to scripts/run.sh. Files are named after the run on the way:
#   T1-dream_3cb8c721.json       the log, with inspect-robots' id after the "_" (on the instance: t1_3cb8c721.json)
#   videos/T1-dream-e0-top.mp4   trial e0's top camera, e0 being the first trial (on the instance: ~f1~%541-e0~top_cam.mp4)
# A run of scripts/run.sh --trials 2,4,6 names its videos after the trials it replayed: its first is e2, not e0.
# A run's folder holds one run, so it refuses a folder with two logs. Videos missing on the instance are rendered there
# first with `inspect-robots video`, and the raw frames stay there. The logs are not committed:
# scripts/analysis.sh <task> turns them into tasks/<task>/results.csv. Settings: BREV_INSTANCE.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() TAG=() VIDEOS=1 CAMS=top
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --no-videos) VIDEOS=0 ;;
    --cams) CAMS=${2:?--cams needs a list like top,right}; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
need gum jq ssh rsync uv
take_run ${TAG[@]+"${TAG[@]}"}
OUT=$(run_logs "${RUN[@]}")
SRC=$(run_logs "${RUN[@]}" --remote)  # relative to the instance's home directory, where rsync and ssh start
SHOW=${OUT#"$ROOT"/}

ensure_running >/dev/null
RSYNC=(rsync -az -e "ssh $SSH_OPTS")

# The run's log: <task>_<id>.json, not the live view's <task>_<id>.live.json snapshots.
logs=$(remote_retry "cd $SRC 2>/dev/null && ls *.json 2>/dev/null | grep -v '\.live\.json\$'" || true)
[ -n "$logs" ] || die "No log in ~/$SRC yet (or the instance didn't answer)"
[ "$(printf '%s\n' "$logs" | wc -l | tr -d ' ')" = 1 ] || die "The run's folder ~/$SRC holds more than one log: move all but one away"
id=${logs%.json}
id=${id##*_}
LOG="$OUT/${NAME}_$id.json"
# The analysis reads every log in the folder, so another one (an earlier run's) would count its trials twice.
for other in "$OUT"/*.json; do
  [ ! -e "$other" ] || [ "$other" = "$LOG" ] || [[ "$other" == *.live.json ]] \
    || die "$SHOW/ already holds another log, $(basename "$other"): move it away (a folder holds one run)"
done
mkdir -p "$OUT"
"${RSYNC[@]}" "$BREV_INSTANCE:$SRC/$logs" "$LOG" || die "Couldn't copy ~/$SRC/$logs"
ok "Log in $SHOW/$(basename "$LOG")"
[ "$VIDEOS" = 1 ] || exit 0

frames=$(jq -r '.stats.frames_dir // empty' "$LOG")
[ -n "$frames" ] || die "The log has no frames folder (a run without --store-frames?)"
if rendered=$(ensure_videos "\$HOME/$SRC/$logs" "$frames" "$CAMS"); then
  [ -z "$rendered" ] || info "Rendered on the instance: $rendered"
else
  warn "Rendering the videos on the instance stopped (${rendered:-timed out or no answer}): the next pull tries again"
fi
mkdir -p "$OUT/videos"
read -ra REPLAYS <<< "$(replays "$LOG")"  # a run of --trials: its epoch k is trial REPLAYS[k]
n=0
while read -r mp4; do
  [[ "$mp4" =~ -e([0-9]+)~(.+)_cam\.mp4$ ]] || continue  # ~f1~<scene>-e<epoch>~<camera>_cam.mp4
  epoch=${BASH_REMATCH[1]} cam=${BASH_REMATCH[2]}
  if [ "${#REPLAYS[@]}" -gt 0 ]; then
    [ "$epoch" -lt "${#REPLAYS[@]}" ] || { warn "Skipped $mp4: past the ${#REPLAYS[@]} replayed trials"; continue; }
    epoch=${REPLAYS[$epoch]}
  fi
  [[ ",$CAMS," == *",$cam,"* ]] || continue
  if "${RSYNC[@]}" "$BREV_INSTANCE:$frames/$mp4" "$OUT/videos/$(trial_file "$NAME" "$epoch" "$cam" mp4)"; then
    n=$((n + 1))
  else
    warn "Couldn't copy $mp4"
  fi
done < <(remote_retry "cd '$frames' && ls *_cam.mp4 2>/dev/null" || true)
[ "$n" -gt 0 ] || die "No $CAMS videos in $frames on the instance"
ok "$n video(s) in $SHOW/videos/"
