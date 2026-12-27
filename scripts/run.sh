#!/usr/bin/env bash
# Run one (task, condition) of tasks/experiments.toml on the instance, wait for it, then pull its logs and summarize.
#
#   scripts/run.sh <task> <condition> [--epochs N | --trials 2,4,6] [--seed S] [--tag T] [--dry-run]
#
#   scripts/run.sh T1 dream --dry-run     print the command, run nothing (no instance needed)
#   scripts/run.sh T1 demo                the scripted demo on the fixed layout, free
#   scripts/run.sh T1 dream               Dream-1 on 10 layouts: asks first, it spends Dream credits
#   scripts/run.sh T5 dream --trials 2,4,6 --tag retry
#                                         trials e2, e4 and e6 of T5-dream again, on their layouts: the report counts
#                                         a retry run's trials in place of the untagged run's that errored
#
# The command comes from phd_cap.harness.experiments, so every condition of a task gets the same flags. The run is a
# detached job (scripts/remote-run.sh <task> <condition> [--tag T] --status), so it keeps going if this script stops.
# Logs and frames go to ~/yam-eval/<task>-<condition>[-<tag>]/ on the instance. It refuses a run whose folder there
# holds anything (give a --tag). When the run ends, its logs come to tasks/<task>/logs/<condition>[-<tag>]/, the
# summary is printed and tasks/<task>/results.csv updated. A Dream-1 run asks for confirmation first (gum, so it needs
# a terminal). While it waits, a line a minute says which trial is running.
# A condition with live_view = true (dream) runs through inspect-robots-live, so Dream-1's frames also stream to the
# Live View of platform.dreamlabs.ai, for the robot DREAM_LIVE_ROBOT_ID in the instance's ~/.env.
# Next: scripts/pull.sh <task> <condition> [--tag T] for the videos. Settings: BREV_INSTANCE, REMOTE_REPO.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() OPTS=() TAG=() DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --epochs|--seed|--trials) OPTS+=("$1" "${2:?$1 needs a value}"); shift ;;
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[ "${#POS[@]}" = 2 ] || die "Give a task and a condition, e.g. scripts/run.sh T1 dream (list them: uv run python -m phd_cap.harness.experiments list)"
need gum jq uv
RUN=("${POS[@]}" ${TAG[@]+"${TAG[@]}"})  # the run, as the other scripts take it

# Paths in the plan start at $HOME, which the instance's shell expands.
plan=$(harness plan "${RUN[@]}" ${OPTS[@]+"${OPTS[@]}"}) || die "No such run"
field() { jq -r ".$1" <<< "$plan"; }
if [ "$DRY" = 1 ]; then
  jq -r '"name     \(.name)\nin       \(.cwd)\nlogs     \(.logs)\ntrials   \(.trials)" + (if (.replays | length) > 0 then " (replaying \(.replays | map("e\(.)") | join(", ")))" else "" end) + (if .requests then "\nrequests up to \(.requests) (Dream-1)" else "" end) + "\ncommand  \(.command)"' <<< "$plan"
  exit 0
fi

need ssh scp rsync
ensure_running >/dev/null
NAME=$(field name)
LOGDIR=$(field log_dir)
title "$NAME" "$(jq -r '"\(.trials) trials" + (if .requests then ", up to \(.requests) Dream-1 requests" else "" end)' <<< "$plan")"
# One run per folder: anything in it (a log, a stopped run's frames or live snapshot) means it is taken.
! remote_test "[ -n \"\$(ls -A $LOGDIR 2>/dev/null)\" ]" \
  || die "$NAME already has files on the instance (~/${LOGDIR#\$HOME/}): give this run a --tag, or move them away"
ROBOT=""
if [ "$(field live_view)" = true ]; then
  # ~/.env is sourced the way the job's --dotenv loads it, so quotes and "export" read the same.
  live=0
  ROBOT=$(remote_retry "$ARENA_ENV; command -v inspect-robots-live >/dev/null && { [ ! -f ~/.env ] || . ~/.env >/dev/null 2>&1; echo \"\${DREAM_LIVE_ROBOT_ID:-}\"; }") || live=$?
  [ "$live" != 255 ] || die "Couldn't reach the instance"
  [ "$live" = 0 ] || die "inspect-robots-live isn't installed on the instance (or set live_view = false in tasks/experiments.toml)"
  [ -n "$ROBOT" ] || warn "No DREAM_LIVE_ROBOT_ID in the instance's ~/.env: the run goes on, but nothing reaches Live View"
fi
if [ "$(field requests)" != null ]; then
  gum confirm "Dream-1: $(field trials) trials, up to $(field requests) requests on your Dream credits. Run it?" || die "Not run"
fi

# CaP with vision asks the SAM 3.1 service on the instance for its masks: it must be up before the run starts.
if grep -q "perception=vision" <<< "$(field command)"; then
  remote_retry "curl -sf --max-time 5 http://127.0.0.1:8310/health && echo" >/dev/null \
    || die "No SAM 3.1 service on $BREV_INSTANCE: scripts/sam3.sh start (once: scripts/sam3.sh setup)"
fi

# While a simulation runs, sync.sh sends nothing, and refuses when the code here differs from the instance's.
"$(dirname "$0")/sync.sh"

RR="$(dirname "$0")/remote-run.sh"
opts=(--arena --cd "\$HOME/$REMOTE_REPO/$(field cwd)" --force)
[ "$(field dotenv)" = false ] || opts+=(--dotenv)
"$RR" "${RUN[@]}" "${opts[@]}" --sh "$(field command)"

[ -z "$ROBOT" ] || info "Live View: https://platform.dreamlabs.ai/, Live view, robot $ROBOT (frames stream while the page is open)"
info "Waiting. Isaac Sim takes about a minute to start, a 2,400-step trial 4 to 7 minutes"
rc=0
progress="$ARENA_PY -I -m phd_cap.harness.progress $LOGDIR $(field trials)"
"$RR" "${RUN[@]}" --wait --timeout "$(field timeout_s)" --tail 0 --progress "$progress" || rc=$?
[ "$rc" != 124 ] || die "Still running. It continues on the instance: scripts/remote-run.sh ${RUN[*]} --status"
[ "$rc" != 255 ] || warn "The run was lost (instance reboot?) or the instance is unreachable"

if "$(dirname "$0")/pull.sh" "${RUN[@]}" --no-videos; then
  "$(dirname "$0")/analysis.sh" "${RUN[@]}"
fi
if remote_retry "grep -q Traceback \$HOME/runs/$NAME.log"; then die "The run crashed. Full log: scripts/remote-run.sh ${RUN[*]} --tail 60"; fi
ok "Done. Videos: scripts/pull.sh ${RUN[*]}"
