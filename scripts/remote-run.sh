#!/usr/bin/env bash
# Run a long command on the instance detached from brev, and follow it without a held connection.
# A long command held open by `brev exec` or ssh drops when the connection does, and a reboot kills it.
# Here the job runs under setsid with its own log, pid and exit-code files in ~/runs/, and every poll is a short
# ssh call that is retried when ssh fails (lib.sh's remote_retry).
#
#   scripts/remote-run.sh <job> [options] -- <command...>     start the command, return at once
#   scripts/remote-run.sh <job> [options] --sh '<shell text>'  the same, from one string (pipes, $(...), &&)
#   scripts/remote-run.sh <job> --status                       none | running | exited <code> | lost
#   scripts/remote-run.sh <job> --tail [N]                     last N log lines (default 40)
#   scripts/remote-run.sh <job> --wait [--timeout S] [--tail N]  poll until it ends, print the log tail, exit with its code
#   scripts/remote-run.sh <job> --kill                         stop it (the whole process group)
#   scripts/remote-run.sh --list                               every job in ~/runs/ with its state
#
# <job> is a run, <task> <condition> [--tag T] as scripts/run.sh takes it, or the name of any other job (letters,
# digits, . _ -). A run's job is named after the run: <name> is <task>-<condition>[-<tag>].
#
# Start options:
#   --arena          source /data/IsaacLab-Arena/yam.env first (the Arena venv: inspect-robots, yam_arena, pytest).
#   --dotenv         load ~/.env on the instance first (keys), without printing it
#   --cd DIR         working directory (default ~/runs/<name>/; DIR may use $HOME)
#   --force          start even if a job of this name is still running (it is stopped first)
#   --wait           after starting, behave like --wait below
#
# Wait option:
#   --progress CMD   a shell command run on the instance for each progress line (one a minute): its last line of
#                    output is added to the line. scripts/run.sh uses it to show which trial is running
#
# Files, on the instance: ~/runs/<name>.log (stdout and stderr), .pid, .start, .exit (the exit code, written when the
# job ends), .run (the launcher). "lost" means the pid is gone with no exit code: the instance rebooted or the job
# was killed from outside. Exit codes of --wait: the job's own, 124 on timeout, 255 when lost or unreachable.
# Examples:
#   scripts/remote-run.sh sleeper -- sleep 300 && scripts/remote-run.sh sleeper --wait
# Settings: BREV_INSTANCE, REMOTE_TRIES (retries per call, default 5).
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() TAG=() NAME="" JOB="" MODE=start WANT_WAIT=0 WANT_TAIL=0 ARENA=0 DOTENV=0 WORKDIR="" FORCE=0 AFTER_WAIT=0 TIMEOUT=0 TAIL="" CMD="" PROGRESS=""
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    --status|--kill) MODE=${1#--} ;;
    --list) MODE=list ;;
    --tail) WANT_TAIL=1; if [[ "${2:-}" =~ ^[0-9]+$ ]]; then TAIL=$2; shift; fi ;;
    --wait) WANT_WAIT=1 ;;
    --timeout) TIMEOUT=${2:?--timeout needs seconds}; shift ;;
    --progress) PROGRESS=${2:?--progress needs a shell command}; shift ;;
    --arena) ARENA=1 ;;
    --dotenv) DOTENV=1 ;;
    --cd) WORKDIR=${2:?--cd needs a directory}; shift ;;
    --force) FORCE=1 ;;
    --sh) CMD=${2:?--sh needs a command string}; shift ;;
    --) shift; [ $# -gt 0 ] || die "Give a command after --"; CMD=$(printf '%q ' "$@"); break ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
if [ "$MODE" = start ] && [ -z "$CMD" ]; then
  if [ "$WANT_WAIT" = 1 ]; then MODE="wait"; elif [ "$WANT_TAIL" = 1 ]; then MODE="tail"; fi
elif [ "$MODE" = start ] && [ "$WANT_WAIT" = 1 ]; then
  AFTER_WAIT=1
fi
[ "$MODE" != tail ] || [ -n "$TAIL" ] || TAIL=40
case ${#POS[@]} in
  0) [ "$MODE" = list ] || die "Give a run's task and condition, or a job name (try --help)" ;;
  1)
    [ "${#TAG[@]}" = 0 ] || die "--tag goes with a task and a condition"
    NAME=${POS[0]} JOB=${POS[0]}
    [[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "A job name has only letters, digits, . _ -" ;;
  2)
    need uv
    NAME=$(run_name "${POS[@]}" ${TAG[@]+"${TAG[@]}"}) || die "Not a run: ${POS[*]}"
    JOB="${POS[*]}${TAG[*]+ ${TAG[*]}}" ;;  # as given, for the hints this script prints
  *) die "Unexpected argument: ${POS[2]}" ;;
esac

need gum ssh scp
if [ "$MODE" = start ] && [ -z "$CMD" ]; then die "Nothing to run: give -- <command> or --sh '<text>'"; fi

# One call, one line: "none" | "running <pid> <elapsed s>" | "exited <code> <elapsed s>" | "lost <elapsed s>".
state_cmd() {
  cat <<EOF
d=\$HOME/runs; n='$NAME'; now=\$(date +%s); st=\$(cat \$d/\$n.start 2>/dev/null || echo \$now); el=\$((now - st))
if [ -f \$d/\$n.exit ]; then echo "exited \$(cat \$d/\$n.exit) \$(( \$(date -r \$d/\$n.exit +%s) - st ))"
elif [ -f \$d/\$n.pid ]; then p=\$(cat \$d/\$n.pid)
  if kill -0 \$p 2>/dev/null && ps -p \$p -o args= 2>/dev/null | grep -q "\$n.run"; then echo "running \$p \$el"; else echo "lost \$el"; fi
else echo none; fi
EOF
}
get_state() {
  local out
  out=$(remote_retry "$(state_cmd)") || return 1
  [ -n "$out" ] || return 1
  printf '%s\n' "$out" | tail -1
}
describe() {  # <state line>
  set -- $1
  case "$1" in
    none) echo "$NAME: no such job" ;;
    running) echo "$NAME: running (pid $2, $3 s so far)" ;;
    exited) echo "$NAME: exited with code $2 after $3 s" ;;
    lost) echo "$NAME: lost after $2 s (no exit code: the instance rebooted or the job was killed from outside)" ;;
  esac
}
show_tail() { remote_retry "tail -n $1 \$HOME/runs/$NAME.log 2>/dev/null" || warn "Couldn't read the log"; }

case "$MODE" in
  list)
    remote_retry 'for f in $HOME/runs/*.pid; do [ -f "$f" ] || continue; n=$(basename "$f" .pid); if [ -f $HOME/runs/$n.exit ]; then echo "$n exited $(cat $HOME/runs/$n.exit)"; else p=$(cat "$f"); if kill -0 $p 2>/dev/null; then echo "$n running (pid $p)"; else echo "$n lost"; fi; fi; done' \
      || die "Couldn't reach the instance"
    exit 0 ;;
  status)
    line=$(get_state) || die "Couldn't reach the instance after ${REMOTE_TRIES:-5} tries"
    describe "$line"
    case "$line" in running*) exit 0 ;; exited\ 0*) exit 0 ;; *) exit 1 ;; esac ;;
  tail)
    show_tail "$TAIL"; exit 0 ;;
  kill)
    remote_retry "d=\$HOME/runs; n='$NAME'; p=\$(cat \$d/\$n.pid 2>/dev/null); [ -n \"\$p\" ] && kill -TERM -- -\$p 2>/dev/null; sleep 1; [ -n \"\$p\" ] && kill -KILL -- -\$p 2>/dev/null; [ -f \$d/\$n.exit ] || echo 143 > \$d/\$n.exit; echo stopped" >/dev/null \
      && ok "Stopped $NAME" || die "Couldn't reach the instance"
    exit 0 ;;
esac

wait_for() {
  local start=$SECONDS line="" last="" unreachable=0 rc extra
  while :; do
    if line=$(get_state); then unreachable=0; else unreachable=$((unreachable + 1)); line=unreachable; fi
    case "$line" in
      exited*)
        rc=$(printf '%s' "$line" | awk '{print $2}')
        [ -z "${TAIL:-}" ] || [ "$TAIL" = 0 ] || { echo "--- last $TAIL log lines"; show_tail "$TAIL"; echo "---"; }
        describe "$line"
        return "$rc" ;;
      lost*) [ "${TAIL:-0}" = 0 ] || { echo "--- last $TAIL log lines"; show_tail "$TAIL"; echo "---"; }; describe "$line"; return 255 ;;
      none*) die "No job named $NAME" ;;
      unreachable) warn "Instance unreachable ($unreachable polls in a row). The job keeps running there, still trying" ;;
    esac
    if [ "$TIMEOUT" -gt 0 ] && [ $((SECONDS - start)) -ge "$TIMEOUT" ]; then
      warn "Timeout after ${TIMEOUT}s. The job continues on the instance: scripts/remote-run.sh $JOB --status"
      [ "${TAIL:-0}" = 0 ] || { show_tail "$TAIL"; }
      return 124
    fi
    # One progress line a minute.
    if [ $(( (SECONDS - start) / 60 )) != "${last:-x}" ] && [ "$line" != unreachable ]; then
      last=$(( (SECONDS - start) / 60 ))
      extra=""
      [ -z "$PROGRESS" ] || extra=$(REMOTE_TRIES=1 REMOTE_TIMEOUT=15 remote_retry "$PROGRESS" 2>/dev/null | tail -1) || true
      info "$(describe "$line")${extra:+, $extra}"
    fi
    sleep "${POLL:-10}"
  done
}

if [ "$MODE" = wait ]; then
  rc=0; wait_for || rc=$?
  exit "$rc"
fi

# -- start -----------------------------------------------------------------------------------------------------------
ensure_running
line=$(get_state) || die "Couldn't reach the instance after ${REMOTE_TRIES:-5} tries"
case "$line" in
  running*)
    [ "$FORCE" = 1 ] || die "$NAME is still running ($(describe "$line")). Wait for it, --kill it, or pass --force"
    remote_retry "p=\$(cat \$HOME/runs/$NAME.pid); kill -TERM -- -\$p 2>/dev/null; sleep 1; kill -KILL -- -\$p 2>/dev/null; true" >/dev/null || true ;;
esac

RH=$(remote_home) || die "Couldn't reach the instance"
RUNDIR="$RH/runs/$NAME"
remote_retry "mkdir -p '$RUNDIR' && rm -f '$RH/runs/$NAME.exit' '$RH/runs/$NAME.pid'" >/dev/null || die "Couldn't create $RUNDIR"

# The launcher: records its pid, runs the command in a subshell, writes the exit code when it ends.
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
{
  echo '#!/usr/bin/env bash'
  echo "# written by scripts/remote-run.sh for job $NAME"
  echo 'R=$HOME/runs'
  echo "N='$NAME'"
  echo 'echo $$ > $R/$N.pid; date +%s > $R/$N.start'
  echo '('
  echo "  cd ${WORKDIR:-\$R/$NAME} || exit 1"
  [ "$ARENA" = 0 ] || echo "  $ARENA_ENV"
  [ "$DOTENV" = 0 ] || echo '  [ -f "$HOME/.env" ] && { set -a; . "$HOME/.env"; set +a; }'
  echo "  $CMD"
  echo ') > $R/$N.log 2>&1 < /dev/null'
  echo 'echo $? > $R/$N.exit.tmp && mv $R/$N.exit.tmp $R/$N.exit'
} > "$TMP/$NAME.run"
copy_retry "$TMP/$NAME.run" "$RH/runs/$NAME.run" || die "Couldn't copy the launcher"

# setsid -f detaches at once: no "&", no held stdout, and the job is its own process group (so --kill gets all of it).
remote_retry "[ -s '$RH/runs/$NAME.pid' ] || setsid -f bash '$RH/runs/$NAME.run' > /dev/null 2>&1 < /dev/null; sleep 1; cat '$RH/runs/$NAME.pid' 2>/dev/null || echo nopid" > "$TMP/pid" \
  || die "Couldn't start the job"
pid=$(tail -1 "$TMP/pid")
[ "$pid" != nopid ] && [ -n "$pid" ] || die "The job did not start (no pid file). Look at ~/runs/$NAME.run on the instance"
ok "Started $NAME (pid $pid). Follow it: scripts/remote-run.sh $JOB --wait | --status | --tail 40"
if [ "$AFTER_WAIT" = 1 ]; then
  [ -n "$TAIL" ] || TAIL=30
  rc=0; wait_for || rc=$?
  exit "$rc"
fi
