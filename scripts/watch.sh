#!/usr/bin/env bash
# Watch a run's trial reports in the browser, also while it runs: `inspect-robots view` serves the run's logs on the
# instance, and its port is forwarded to this Mac.
#
#   scripts/watch.sh <task> <condition> [--tag T] [--port P]
#   scripts/watch.sh <task> <condition> [--tag T] [--port P] --stop     stop the viewer and the port forward
#
# The task, condition and tag are the ones given to scripts/run.sh. The viewer is a detached job on the instance,
# view-<task>-<condition>[-<tag>] (scripts/remote-run.sh). It only reads the run's logs and writes its pages under
# ~/runs/view-<...>/html, so the run's folder is left alone. A running trial's page updates while it runs. Pages show
# frames without MP4s (--no-video), so the viewer takes little CPU from the simulation.
# The port is 8301: the instance's own reports service has 8300, and it reads only ~/yam-eval itself. A second instance
# watched at the same time needs its own port, e.g. --port 8302 (the same number on the instance and on this Mac).
# Settings: BREV_INSTANCE.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() TAG=() PORT=8301 STOP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --port) PORT=${2:?--port needs a number}; shift; [[ "$PORT" =~ ^[0-9]+$ ]] || die "--port needs a number" ;;
    --stop) STOP=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
need gum brev ssh curl lsof uv
take_run ${TAG[@]+"${TAG[@]}"}
logs=$(run_logs "${RUN[@]}" --remote)  # relative to the instance's home
JOB=view-$NAME
RR="$(dirname "$0")/remote-run.sh"

if [ "$STOP" = 1 ]; then
  # The local forward first, so it goes even when the instance doesn't answer.
  unforward "$PORT"
  "$RR" "$JOB" --kill
  ok "Stopped watching $NAME on port $PORT"
  exit 0
fi

ensure_running >/dev/null
remote_test "[ -d \$HOME/$logs ]" || die "No logs in ~/$logs yet. Start the run first: scripts/run.sh ${RUN[*]}"
viewer_up() { remote_retry "curl -s -o /dev/null --max-time 3 http://127.0.0.1:$PORT/"; }
viewer_running() { case "$("$RR" "$JOB" --status 2>/dev/null || true)" in *": running"*) return 0 ;; *) return 1 ;; esac; }

if viewer_running; then
  ok "The viewer of $NAME is already running"
else
  ! viewer_up || die "Port $PORT on the instance is taken by something else"
  "$RR" "$JOB" --arena --sh "inspect-robots view \$HOME/$logs -o html --no-video --serve --port $PORT" >/dev/null
  info "Starting the viewer on the instance: it renders the trials so far first"
  up=0
  for _ in $(seq 1 60); do
    if viewer_up; then up=1; break; fi
    viewer_running || die "The viewer stopped. Its log: scripts/remote-run.sh $JOB --tail 20"
    sleep 3
  done
  [ "$up" = 1 ] || die "The viewer didn't answer on port $PORT in time. Its log: scripts/remote-run.sh $JOB --tail 20"
fi

forward "$PORT" /
url="http://127.0.0.1:$PORT/"
open "$url"
ok "Watching $NAME at $url. Stop it: scripts/watch.sh ${RUN[*]} --stop"
