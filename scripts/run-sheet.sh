#!/usr/bin/env bash
# Contact sheets of trials, as PNGs: a few frames of a trial's video side by side, for looking at what happened.
#
#   scripts/run-sheet.sh <task> <condition> [--tag T] --trial 1,2,4
#
# The task, condition and tag are the ones given to scripts/run.sh, and --trial lists the trials' epochs (e0 is the
# first trial). It reads the videos scripts/pull.sh copied, so pull the cameras first:
# scripts/pull.sh T1 dream --cams top,right. The frames are 6 evenly spaced ones (frame 0 is
# the reset frame, step t is frame t+1). The sheets go to the run's sheets/ folder, named like its videos:
# tasks/T1/logs/dream/sheets/T1-dream-e1-top.png. The frame numbers are printed.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() TAG=() TRIALS="" CAMS=top  # the top camera only
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --trial) TRIALS=${2:?--trial needs epochs like 1,2,4}; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[[ "$TRIALS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "Give the trials' epochs, e.g. --trial 1,2,4 (e0 is the first trial)"
need gum ffmpeg ffprobe uv
take_run ${TAG[@]+"${TAG[@]}"}
DIR=$(run_logs "${RUN[@]}")
OUT="$DIR/sheets"

IFS=, read -r -a trials <<< "$TRIALS"
IFS=, read -r -a cams <<< "$CAMS"
for epoch in "${trials[@]}"; do
  epoch=$((10#$epoch))  # 01 is e1, as pull.sh names it
  for cam in "${cams[@]}"; do
    mp4="$DIR/videos/$(trial_file "$NAME" "$epoch" "$cam" mp4)"
    [ -f "$mp4" ] || die "No ${mp4#"$ROOT"/}: scripts/pull.sh ${RUN[*]} --cams $CAMS"
    mkdir -p "$OUT"  # only once a video is found, so a mistyped run leaves no folder for the analysis to trip on
    n=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$mp4")  # the container's count
    [[ "$n" =~ ^[0-9]+$ ]] || n=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$mp4")
    list=$(awk -v n="$n" 'BEGIN { for (i = 0; i < 6; i++) printf "%s%d", (i ? "," : ""), int(i * (n - 1) / 5) }')
    expr=$(printf '%s' "$list" | tr ',' '\n' | sed 's/.*/eq(n\\,&)/' | paste -sd+ -)
    png="$OUT/$(trial_file "$NAME" "$epoch" "$cam" png)"
    ffmpeg -loglevel error -y -i "$mp4" -vf "select='$expr',scale=480:-1,tile=3x2" -frames:v 1 -update 1 "$png"
    ok "${png#"$ROOT"/}: frames $list of $n"
  done
done
