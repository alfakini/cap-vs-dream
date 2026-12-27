#!/usr/bin/env bash
# Free disk space on the instance: raw frames, old job files and caches.
#
#   scripts/clean-up.sh                                        show the disk use, delete nothing
#   scripts/clean-up.sh <task> <condition> [--tag T] [--yes] [--dry-run]   one run's frames and job log
#   scripts/clean-up.sh <task> <condition> [--tag T] --force               the whole run, to start it again
#   scripts/clean-up.sh --all [--yes] [--dry-run]                          everything below, for every run
#   (with --force: the whole of every run, see below)
#
# The task, condition and tag are the ones given to scripts/run.sh. A run's frames (~/yam-eval/<run>/.../*.npy, about
# 1 GB a trial) are the bulk of its size, and only the videos and the log are used afterwards. So it deletes the .npy
# files of the run's frames folder and trims the job log ~/runs/<run>.log to its last 200 lines (the PhysX warnings
# repeat for tens of MB, a traceback sits at the end). The log JSON, the MP4s and the other files stay.
# A run's frames are deleted only when:
#   - no simulation is running on the instance,
#   - the run's log is on this Mac (scripts/pull.sh <task> <condition> --no-videos is enough for the log),
#   - every trial's video of every camera that has frames is on this Mac with the size it has on the instance
#     (scripts/pull.sh <task> <condition> --cams top,left,right),
#   - the frames folder is inside ~/yam-eval/<run>/.
# --force deletes the whole run: its folder ~/yam-eval/<run>/ (log, records, frames, videos) and its job files in
# ~/runs/. Then scripts/run.sh can start the run again under the same name (it refuses a folder that holds files). Nothing
# is checked against this Mac, so the log and any video not pulled are gone for good. With --all it does that to every
# run. It still refuses while a simulation runs.
# --all does that for every run in ~/yam-eval/ that belongs to a task of tasks/ (a run whose videos aren't all on this
# Mac is skipped and named, unless --force). It also deletes what scripts/remote-run.sh leaves in ~/runs/ for each job
# (<job>/, .log, .pid, .run, .start, .exit) of jobs that ended more than 7 days ago, whatever their run (a job without
# an exit code is never touched), and the caches ~/.cache/simready (Arena's SimReady
# downloads, fetched again when a scene needs them) and ~/.cache/uv. It lists everything first and asks once. The Isaac
# Sim caches and the folders of other projects are not touched. Without --force the logs and videos stay too.
# It asks before deleting (--yes skips the question when it was approved in chat: gum needs a terminal). --dry-run
# lists what it would do and deletes nothing. Settings: BREV_INSTANCE.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() TAG=() YES=0 DRY=0 ALL=0 FORCE=0
DAYS=7  # --all deletes the files of jobs that ended more than this many days ago
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --yes) YES=1 ;;
    --dry-run) DRY=1 ;;
    --all) ALL=1 ;;
    --force) FORCE=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
case "${#POS[@]}" in
  0) [ "${#TAG[@]}" = 0 ] || die "--tag goes with a run, e.g. scripts/clean-up.sh T1 dream --tag pilot" ;;
  2) [ "$ALL" = 0 ] || die "--all covers every run: give no task and condition" ;;
  *) die "Give a task and a condition, e.g. scripts/clean-up.sh T1 dream (try --help)" ;;
esac
need gum jq uv
ensure_running >/dev/null

# Free space of the instance's root disk, e.g. "4.8G".
free_space() { remote_retry "df -h --output=avail / | tail -1 | tr -d ' '"; }

# A refusal: say why and return 1 (the caller decides whether that stops the script).
refuse() { gum style --foreground "$ERR" "✘ $*" >&2; return 1; }

# -- old jobs --------------------------------------------------------------------------------------------------------

# Old finished jobs in ~/runs/ (an exit code older than $DAYS days), one name a line.
old_jobs() {
  remote_retry "cd \$HOME/runs 2>/dev/null && find . -maxdepth 1 -name '*.exit' -mtime +$DAYS | sed 's|^\./||; s|\.exit\$||' | grep -E '^[A-Za-z0-9._-]+\$' | sort" || true
}

# Delete the files of the old finished jobs.
clean_jobs() {
  local names count size
  names=$(old_jobs | tr '\n' ' ')
  count=$(printf '%s' "$names" | wc -w | tr -d ' ')
  if [ "$count" = 0 ]; then
    ok "No job ended more than $DAYS days ago"
    return 0
  fi
  size=$(remote_retry "cd \$HOME/runs && for j in $names; do for f in \"\$j\" \"\$j.exit\" \"\$j.log\" \"\$j.pid\" \"\$j.run\" \"\$j.start\"; do [ -e \"\$f\" ] && echo \"\$f\"; done; done | xargs -d '\n' du -ch | tail -1 | cut -f1" || true)
  info "Jobs that ended more than $DAYS days ago: $count, ${size:-?} in ~/runs"
  [ "${#names}" -gt 90 ] || info "$names"
  [ "$DRY" = 0 ] || return 0
  if [ "$YES" = 0 ]; then
    gum confirm "Delete the files of $count old jobs ($size) in ~/runs on the instance?" || die "Not deleted"
  fi
  remote_retry "cd \$HOME/runs && for j in $names; do rm -rf -- \"\$j\" \"\$j.exit\" \"\$j.log\" \"\$j.pid\" \"\$j.run\" \"\$j.start\"; done" || die "Deleting stopped: run it again"
  ok "Deleted $count old jobs. Free on /: $(free_space)"
}

# -- caches ----------------------------------------------------------------------------------------------------------

CACHES=".cache/simready .cache/uv"  # under the instance's home

clean_caches() {
  local size
  size=$(remote_retry "cd \$HOME && du -csh $CACHES 2>/dev/null | tail -1 | cut -f1" || true)
  if [ -z "$size" ] || [ "$size" = 0 ]; then
    ok "No caches to delete"
    return 0
  fi
  info "Caches: $size in ~/${CACHES// / ~/}"
  [ "$DRY" = 0 ] || return 0
  if [ "$YES" = 0 ]; then
    gum confirm "Delete the caches ($size) on the instance? They are downloaded again when needed." || die "Not deleted"
  fi
  remote_retry "cd \$HOME && rm -rf -- $CACHES" || die "Deleting stopped: run it again"
  ok "Deleted the caches. Free on /: $(free_space)"
}

# -- a run's frames and job log --------------------------------------------------------------------------------------

# clean_run [--tag T] with the run's <task> <condition> in POS: delete the run's frames and trim its job log. Returns 1
# when it refuses (the reason is printed), 0 when it deleted, or had nothing to delete.
clean_run() {
  local OUT SHOW LOG f frames dir streams bad total size mp4 local_mp4 count used joblog epoch REPLAYS
  take_run "$@"
  OUT=$(run_logs "${RUN[@]}")
  SHOW=${OUT#"$ROOT"/}
  gum style --bold "$NAME"

  # The run's log on this Mac gives the frames folder on the instance.
  LOG=""
  for f in "$OUT"/*.json; do
    [ -e "$f" ] || continue
    [[ "$f" == *.live.json ]] || LOG=$f
  done
  [ -n "$LOG" ] || { refuse "No log in $SHOW/: scripts/pull.sh ${RUN[*]} --no-videos first"; return 1; }
  frames=$(jq -r '.stats.frames_dir // empty' "$LOG")
  read -ra REPLAYS <<< "$(replays "$LOG")"  # a run of --trials: pull.sh named its videos after the trials replayed
  [ -n "$frames" ] || { info "The log has no frames folder (a run without --store-frames?): nothing to clean"; return 0; }

  # The frames folder, resolved on the instance, must be the run's own.
  dir=$(remote_retry "d=\$(cd '$frames' 2>/dev/null && pwd -P) && case \"\$d\" in \"\$HOME/yam-eval/$NAME\"|\"\$HOME/yam-eval/$NAME\"/*) echo \"\$d\" ;; esac") || true
  [ -n "$dir" ] || { info "No frames folder ~/yam-eval/$NAME on the instance: nothing to clean"; return 0; }

  # Each trial's camera has a first frame, <stream>_000000.npy, and its video <stream>.mp4. List "<bytes> <mp4>" each.
  streams=$(remote_retry "cd '$dir' && for f in *_cam_000000.npy; do [ -e \"\$f\" ] || continue; m=\${f%_000000.npy}.mp4; echo \"\$(stat -c %s \"\$m\" 2>/dev/null || echo 0) \$m\"; done") || true
  [ -n "$streams" ] || { info "No frames left in $dir: nothing to clean"; return 0; }

  bad=0 total=0
  while read -r size mp4; do
    total=$((total + 1))
    if [[ ! "$mp4" =~ -e([0-9]+)~(.+)_cam\.mp4$ ]]; then
      warn "Unexpected frame name: $mp4"
      bad=$((bad + 1))
      continue
    fi
    epoch=${BASH_REMATCH[1]}
    [ "${#REPLAYS[@]}" = 0 ] || [ "$epoch" -ge "${#REPLAYS[@]}" ] || epoch=${REPLAYS[$epoch]}
    local_mp4="$OUT/videos/$(trial_file "$NAME" "$epoch" "${BASH_REMATCH[2]}" mp4)"
    if [ "$size" = 0 ]; then
      warn "Not rendered on the instance: $mp4"
      bad=$((bad + 1))
    elif [ ! -f "$local_mp4" ] || [ "$(wc -c < "$local_mp4" | tr -d ' ')" != "$size" ]; then
      warn "Not on this Mac (or another size): ${local_mp4#"$ROOT"/}"
      bad=$((bad + 1))
    fi
  done <<< "$streams"
  [ "$bad" = 0 ] || { refuse "$bad of $total videos aren't safe on this Mac: scripts/pull.sh ${RUN[*]} --cams top,left,right"; return 1; }
  ok "All $total videos are on this Mac"
  count=$(remote_retry "find \"$dir\" -name '*.npy' | wc -l | tr -d ' '")
  [ "$count" != 0 ] || { info "No frames left in ~/yam-eval/$NAME: nothing to clean"; return 0; }
  used=$(remote_retry "du -sh \"$dir\" | cut -f1")
  joblog=$(remote_retry "f=\$HOME/runs/$NAME.log; if [ ! -f \$f ]; then echo none; elif [ ! -f \$HOME/runs/$NAME.exit ]; then echo running; else du -h \$f | cut -f1; fi")
  info "Frames: $count .npy files, $used in ~/${dir#"$(remote_home)"/}"
  case "$joblog" in
    none) info "No job log in ~/runs/$NAME.log" ;;
    running) info "Job log ~/runs/$NAME.log: the job has no exit code yet, left alone" ;;
    *) info "Job log ~/runs/$NAME.log: $joblog, to be trimmed to its last 200 lines" ;;
  esac
  [ "$DRY" = 0 ] || return 0

  if [ "$YES" = 0 ]; then
    gum confirm "Delete $count frame files ($used) of $NAME on the instance? The videos are on this Mac." || die "Not deleted"
  fi
  # One call, not retried: deleting is quick to repeat, but a retry would hide a half-done one behind a timeout.
  REMOTE_TIMEOUT=900 remote "find \"$dir\" -name '*.npy' -delete" || die "Deleting stopped: run it again"
  case "$joblog" in
    none | running) ;;
    *) remote_retry "f=\$HOME/runs/$NAME.log; tail -n 200 \$f > \$f.tmp && mv \$f.tmp \$f" || warn "Couldn't trim the job log" ;;
  esac
  ok "Deleted. Free on /: $(free_space)"
}

# -- a whole run (--force) -------------------------------------------------------------------------------------------

# remove_run [--tag T] with the run's <task> <condition> in POS: delete ~/yam-eval/<run>/ and the run's job files in
# ~/runs/, whatever this Mac has of it.
remove_run() {
  local used folder='$HOME/yam-eval/'
  take_run "$@"
  folder+=$NAME  # $HOME is the instance's: it is expanded there
  gum style --bold "$NAME"
  remote_test "[ -d \"$folder\" ]" || { info "No ~/yam-eval/$NAME on the instance: nothing to remove"; return 0; }
  used=$(remote_retry "du -sh \"$folder\" | cut -f1")
  warn "--force: the whole run goes, its log and videos too, whether or not they are on this Mac"
  info "Folder yam-eval/$NAME and the job files in runs/: $used"
  [ "$DRY" = 0 ] || return 0
  if [ "$YES" = 0 ]; then
    gum confirm "Delete ~/yam-eval/$NAME ($used) on the instance, with its log? It can't come back." || die "Not deleted"
  fi
  remote_retry "rm -rf -- \"$folder\" && cd \$HOME/runs && rm -rf -- '$NAME' '$NAME.exit' '$NAME.log' '$NAME.pid' '$NAME.run' '$NAME.start'" || die "Deleting stopped: run it again"
  ok "Deleted. $NAME can be run again. Free on /: $(free_space)"
}

# Every run of ~/yam-eval/ that belongs to a task of tasks/ (<task>-<condition>[-<tag>]), one name a line.
all_runs() {
  local name
  while read -r name; do
    [[ "$name" =~ ^[A-Za-z0-9_]+-[A-Za-z0-9_]+(-[A-Za-z0-9._-]+)?$ ]] || continue
    [ -d "$ROOT/tasks/${name%%-*}" ] && printf '%s\n' "$name"
  done < <(remote_retry 'ls "$HOME/yam-eval"' || true)
}

# Everything --all does, in the current DRY and YES state. Returns 1 when a run was skipped.
clean_all() {
  local name rest condition tag skipped=0
  while read -r name; do
    rest=${name#*-}
    condition=${rest%%-*}
    tag=""
    [[ "$rest" != *-* ]] || tag=${rest#*-}
    POS=("${name%%-*}" "$condition")
    if [ "$FORCE" = 1 ]; then
      remove_run ${tag:+--tag "$tag"}
    else
      clean_run ${tag:+--tag "$tag"} || skipped=$((skipped + 1))
    fi
  done < <(all_runs)
  clean_jobs
  clean_caches
  [ "$skipped" = 0 ] || warn "$skipped run(s) skipped: their frames stay on the instance"
  [ "$skipped" = 0 ]
}

# -- what to do ------------------------------------------------------------------------------------------------------

if [ "$ALL" = 1 ]; then
  title "$BREV_INSTANCE" "clean up everything"
  sim_busy && die "A simulation is running on the instance (its frames may still be written): scripts/remote-run.sh --list"
  info "Free on /: $(free_space)"
  # First what would go, then the question once, then the deleting.
  skipped=0
  (DRY=1 clean_all) || skipped=1
  [ "$DRY" = 0 ] || exit 0
  if [ "$YES" = 0 ]; then
    gum confirm "Delete all of the above on the instance? A skipped run keeps its frames." || die "Not deleted"
  fi
  YES=1
  clean_all || true
  ok "Done. Free on /: $(free_space)"
  exit 0
fi

if [ "${#POS[@]}" = 0 ]; then
  title "$BREV_INSTANCE" "disk use"
  info "Free on /: $(free_space)"
  remote_retry 'cd "$HOME" && for d in yam-eval/*/ runs .cache; do [ -e "$d" ] && du -sh "$d" 2>/dev/null; done | sed "s/^/  /"' || true
  info "Finished jobs older than $DAYS days in ~/runs: $(old_jobs | grep -c . || true) (scripts/clean-up.sh --all)"
  info "The .npy frames of a run: scripts/clean-up.sh <task> <condition> [--tag T]"
  info "All of it: scripts/clean-up.sh --all --dry-run"
  exit 0
fi

title "${POS[0]}-${POS[1]}" "clean up the instance"
sim_busy && die "A simulation is running on the instance (its frames may still be written): scripts/remote-run.sh --list"
if [ "$FORCE" = 1 ]; then
  remove_run ${TAG[@]+"${TAG[@]}"}
  exit 0
fi
clean_run ${TAG[@]+"${TAG[@]}"} || exit 1
