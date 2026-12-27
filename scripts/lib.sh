# shellcheck shell=bash
# Shared helpers for the scripts in this folder. Source it: . "$(dirname "$0")/lib.sh"
#
# Settings (environment variables):
#   BREV_INSTANCE   the Brev instance or Brev Connect node (default: the one in .env)
#   REMOTE_REPO     where scripts/sync.sh puts this repository on the instance, under its home (default: phd-cap)

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BREV_INSTANCE="${BREV_INSTANCE:-$(sed -nE "s/^(export )?BREV_INSTANCE=[\"']?([^\"' #]*).*/\2/p" "$ROOT/.env" 2>/dev/null | tail -1 || true)}"
REMOTE_REPO="${REMOTE_REPO:-phd-cap}"
# Run on the instance before anything that needs inspect-robots, yam_arena or pytest (the Arena venv). ~/.local/bin goes
# last on the PATH for inspect-robots-live: only a login shell's ~/.profile adds it, and ssh runs commands without one.
ARENA_ENV="${ARENA_ENV:-source /data/IsaacLab-Arena/yam.env >/dev/null 2>&1; PATH=\$PATH:\$HOME/.local/bin}"
# The Arena venv's Python on the instance (run it with -I from a folder with other .py files in it).
ARENA_PY="${ARENA_PY:-/data/IsaacLab-Arena/.venv/bin/python}"

# -- looks -----------------------------------------------------------------------------------------------------------

ACCENT=212   # pink
OK=42        # green
WARN=214     # orange
ERR=196      # red
DIM=245      # grey

title() { gum style --border rounded --border-foreground "$ACCENT" --padding "0 2" --bold "$@"; }
info() { gum style --foreground "$DIM" "  $*"; }
ok() { gum style --foreground "$OK" "✔ $*"; }
warn() { gum style --foreground "$WARN" "! $*"; }
die() { gum style --foreground "$ERR" --bold "✘ $*" >&2; exit 1; }

need() {
  local cmd
  for cmd in "$@"; do
    command -v "$cmd" >/dev/null 2>&1 && continue
    if [ "$cmd" = gum ]; then
      echo "✘ gum is not installed: brew install gum" >&2
    else
      die "$cmd is not installed"
    fi
    exit 1
  done
}

# Print the calling script's header comment (its --help).
usage() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }

# -- the instance ----------------------------------------------------------------------------------------------------

# The instance's status (RUNNING, STOPPED, STARTING, ...), or empty if it isn't listed. brev reads nothing from the
# terminal here (</dev/null): logged out, `brev ls` asks "log in?" and would wait for an answer its caller hides.
instance_status() {
  local status
  # A Brev Connect node (our own machine) is listed by `brev ls nodes` and is Connected or not, never started or stopped.
  # Asked first: it answers without a login, and the instance of this project is a node.
  status=$(brev ls nodes </dev/null 2>/dev/null | awk -v name="$BREV_INSTANCE" '$1 == name {print ($2 == "Connected" ? "RUNNING" : $2); exit}')
  [ -n "$status" ] || status=$(brev ls </dev/null 2>/dev/null | awk -v name="$BREV_INSTANCE" '$1 == name {print $2; exit}')
  printf '%s\n' "$status"
}

# True when the instance is a Brev Connect node, which is reached over plain ssh and port forwards, not by `brev`.
is_node() { brev ls nodes </dev/null 2>/dev/null | awk -v name="$BREV_INSTANCE" '$1 == name {f=1} END {exit !f}'; }

# Run a command on the instance and print only its own output (ssh adds banners and warnings). The command's exit
# status is returned, or 255 when ssh itself failed (no connection, timeout, authentication).
# This uses plain ssh to the alias that brev writes into ~/.brev/ssh_config (included by ~/.ssh/config). `brev exec`
# is not used: it hangs on long jobs and fails authentication. brev is used only for instance state (`brev ls`).
# REMOTE_TIMEOUT (seconds, default none) kills a call that hangs. The options are written out so that
# `bash -c "$(declare -f remote)..."` (gum spin) still works.
remote() {
  local out status
  if [ "${REMOTE_TIMEOUT:-0}" -gt 0 ]; then
    out=$(perl -e 'alarm shift; exec @ARGV' "$REMOTE_TIMEOUT" ssh -T -n -o ConnectTimeout=10 -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o LogLevel=ERROR "$BREV_INSTANCE" "echo __BEGIN__; { $1 ; }; echo __END__\$?" 2>/dev/null) || true
  else
    out=$(ssh -T -n -o ConnectTimeout=10 -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o LogLevel=ERROR "$BREV_INSTANCE" "echo __BEGIN__; { $1 ; }; echo __END__\$?" 2>/dev/null) || true
  fi
  status=$(printf '%s\n' "$out" | sed -n 's/^__END__\([0-9]*\)$/\1/p' | tail -1)
  printf '%s\n' "$out" | sed -n '/^__BEGIN__$/,/^__END__[0-9]*$/p' | sed '1d;$d'
  [ -n "$status" ] || return 255
  return "$status"
}

# Like remote, for short commands: kills a hung call after 60 s and retries when ssh itself fails (a dropped
# connection, a timeout, an instance that is busy). Status 255 means every try failed.
# REMOTE_TRIES (default 5) and REMOTE_TIMEOUT (default 60) change it. Never use it for a command that must run once.
remote_retry() {
  local tries=${REMOTE_TRIES:-5} i=1 out status
  while :; do
    out=$(REMOTE_TIMEOUT=${REMOTE_TIMEOUT:-60} remote "$1") && status=0 || status=$?
    if [ "$status" != 255 ] || [ "$i" -ge "$tries" ]; then
      [ -z "$out" ] || printf '%s\n' "$out"
      return "$status"
    fi
    i=$((i + 1))
    sleep $((i * 3))
  done
}

# copy_to with the same retries.
copy_retry() {
  local i=1
  until copy_to "$1" "$2"; do
    [ "$i" -lt "${REMOTE_TRIES:-5}" ] || return 1
    i=$((i + 1))
    sleep $((i * 3))
  done
}

# Run test $1 on the instance and return its status, but die when the instance doesn't answer (ssh's 255), so a
# dropped connection isn't taken for the test's "no".
remote_test() {
  local rc=0
  remote_retry "$1" || rc=$?
  [ "$rc" != 255 ] || die "Couldn't reach the instance"
  return "$rc"
}

# The instance's home directory (scp needs absolute paths).
remote_home() { remote_retry 'echo $HOME'; }

# Options for scp and rsync (same as remote's ssh).
SSH_OPTS="-o ConnectTimeout=10 -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o LogLevel=ERROR"

# Copy local file $1 to absolute path $2 on the instance, over scp.
# shellcheck disable=SC2086
copy_to() { scp -q $SSH_OPTS "$1" "$BREV_INSTANCE:$2" >/dev/null 2>&1; }

# MD5 of a local file, on macOS or Linux.
md5_of() { if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }

# -- this repository -------------------------------------------------------------------------------------------------

# Python on this Mac (uv, the repository's venv), from the repository root.
local_py() { (cd "$ROOT" && env -u VIRTUAL_ENV uv run --quiet python "$@"); }
harness() { local_py -m phd_cap.harness.experiments "$@"; }
# Scripts take a run as <task> <condition> [--tag T], the way run.sh does. These turn it into its log folder, on this
# Mac or with --remote on the instance (relative to its home), and into its name, <task>-<condition>[-<tag>].
run_logs() { local_py -m phd_cap.harness.runs "$@"; }
run_name() { run_logs "$@" --name; }
# A trial's file on this Mac, from the run's name, the trial's epoch, the camera and the extension:
# trial_file T1-dream 3 top mp4 is T1-dream-e3-top.mp4. The epoch is inspect-robots' (e0 is the first trial).
trial_file() { printf '%s-e%s-%s.%s\n' "$1" "$2" "$3" "$4"; }
# replays <log>: the trials a run of scripts/run.sh --trials replayed (phd_cap.harness.task), space-separated, or
# nothing for any other run. Its epoch k on the instance is the k-th of them, and its files on this Mac carry that one.
replays() { jq -r '[.samples[0].scene_metadata.trials // [] | .[]] | join(" ")' "$1"; }
# take_run [--tag T]: the run a script was given, after its option loop has put <task> <condition> in POS. Sets RUN
# (the arguments as run.sh takes them) and NAME (<task>-<condition>[-<tag>]). Needs uv.
# shellcheck disable=SC2034,SC2154
take_run() {
  [ "${#POS[@]}" = 2 ] || die "Give a task and a condition, e.g. scripts/$(basename "$0") T1 dream (try --help)"
  RUN=("${POS[@]}" "$@")
  NAME=$(run_name "${RUN[@]}") || die "Not a run: ${RUN[*]}"
}

# Make sure the instance is running; offer to start it when it's stopped. ssh first: when the instance answers, brev
# isn't asked (two `brev ls` calls take about 10 s). Once checked, INSTANCE_OK spares the scripts this one calls.
ensure_running() {
  local status
  [ -n "$BREV_INSTANCE" ] || die "No instance named: set BREV_INSTANCE in .env, as 'brev ls' names it"
  if [ "${INSTANCE_OK:-}" = "$BREV_INSTANCE" ]; then return 0; fi
  if [ "$(REMOTE_TRIES=1 remote_retry 'echo up' 2>/dev/null)" = up ]; then
    ok "Instance $BREV_INSTANCE is running"
    export INSTANCE_OK=$BREV_INSTANCE
    return 0
  fi
  if [ -t 1 ]; then
    status=$(gum spin --spinner dot --title "Checking ${BREV_INSTANCE}…" --show-stdout -- bash -c "$(declare -f instance_status); BREV_INSTANCE='$BREV_INSTANCE' instance_status")
  else
    status=$(instance_status)  # no terminal (an agent or a pipe): gum's spinner would only print escape codes
  fi
  case "$status" in
    RUNNING) ok "Instance $BREV_INSTANCE is running" ;;
    "") die "No instance named $BREV_INSTANCE in 'brev ls' (set BREV_INSTANCE)" ;;
    STOPPED)
      warn "Instance $BREV_INSTANCE is stopped"
      gum confirm "Start it? It's billed by the hour while running." || die "Not started"
      gum spin --spinner dot --title "Starting $BREV_INSTANCE (a few minutes)…" -- brev start "$BREV_INSTANCE" >/dev/null 2>&1 \
        || die "brev start failed"
      until [ "$(instance_status)" = RUNNING ]; do sleep 5; done
      ok "Instance $BREV_INSTANCE is running"
      ;;
    *) die "Instance $BREV_INSTANCE is $status; try again when it's RUNNING" ;;
  esac
  ensure_reachable
  export INSTANCE_OK=$BREV_INSTANCE
}

# Make sure ssh reaches the instance (a few tries: right after a start it takes a moment).
ensure_reachable() {
  [ "$(REMOTE_TRIES=4 remote_retry 'echo up')" = up ] \
    || die "ssh $BREV_INSTANCE doesn't answer. Try: ssh -o ConnectTimeout=10 $BREV_INSTANCE true. If the alias is unknown, run: brev refresh"
}

# -- runs on the instance --------------------------------------------------------------------------------------------

# True when an inspect-robots run, or any Python script of the Arena venv (it may hold the GPU through Isaac Sim), is
# going on the instance.
sim_busy() {
  [ "$(remote_retry 'if pgrep -f "^/data/IsaacLab-Arena/.venv/bin/python (-u )?[^ ]*(inspect-robots run|\.py)" >/dev/null; then echo busy; else echo free; fi')" != free ]
}

# Render the videos of log $1 (a path on the instance, $HOME is fine) into its frames folder $2 when a trial lacks one
# for a camera of the comma-separated list $3: each trial's first frame, <stream>_000000.npy, needs its <stream>.mp4. So
# a render cut short is finished by the next call. Prints inspect-robots' summary line when it renders, and returns its
# status (255 on the 900 s timeout). One ssh call, never retried, so a dropped connection can't start a second render on
# top of the first.
ensure_videos() {
  local log=$1 frames=$2 cam check=""
  IFS=, read -r -a _cams <<< "$3"
  for cam in "${_cams[@]}"; do
    check+="for f in '$frames'/*${cam}_cam_000000.npy; do [ ! -e \"\$f\" ] || [ -e \"\${f%_000000.npy}.mp4\" ] || exit 1; done; "
  done
  REMOTE_TIMEOUT=900 remote "( ${check}exit 0 ) || { $ARENA_ENV; set -o pipefail; inspect-robots video \"$log\" 2>&1 | tail -1; }"
}

# -- port forwarding -------------------------------------------------------------------------------------------------

# True when something answers HTTP 200 on localhost:$1$2 (port, path).
local_up() { [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$1$2")" = 200 ]; }

# True when local port $1 is forwarded from this instance by forward: an ssh tunnel to a node, or brev's.
forwarded_here() {
  pgrep -f "L $1:127.0.0.1:$1 $BREV_INSTANCE" >/dev/null 2>&1 || pgrep -f "brev port-forward $BREV_INSTANCE -p $1:$1" >/dev/null 2>&1
}

# Forward instance port $1 to the same local port, unless this instance's forward already answers on path $2. A port
# that answers through another instance's forward is refused, so two instances can't be mixed up. Waits up to 60 s.
forward() {
  local port=$1 path=${2:-/}
  if local_up "$port" "$path"; then
    forwarded_here "$port" || die "Local port $port answers, but not through a forward from $BREV_INSTANCE (another instance's?): pick another port or stop that forward"
    ok "Port $port is already forwarded"
    return 0
  fi
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    die "Local port $port is taken by another program: lsof -nP -iTCP:$port -sTCP:LISTEN"
  fi
  if is_node; then  # `brev port-forward` is for cloud instances: a node gets an ssh tunnel
    ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o LogLevel=ERROR -L "$port:127.0.0.1:$port" "$BREV_INSTANCE" >/dev/null 2>&1 || true
  else
    nohup brev port-forward "$BREV_INSTANCE" -p "$port:$port" >/dev/null 2>&1 &
    disown 2>/dev/null || true
  fi
  gum spin --spinner dot --title "Forwarding port ${port}…" -- bash -c "
    for i in \$(seq 1 60); do
      [ \"\$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 'http://127.0.0.1:$port$path')\" = 200 ] && exit 0
      sleep 1
    done
    exit 1" || die "Port $port didn't come up; try: brev port-forward $BREV_INSTANCE -p $port:$port"
  ok "Port $port forwarded to localhost"
}

# Stop the forward of port $1 that forward started: an ssh tunnel to a node, or brev's for a cloud instance.
unforward() {
  pkill -f "L $1:127.0.0.1:$1 $BREV_INSTANCE" 2>/dev/null || true
  pkill -f "brev port-forward $BREV_INSTANCE -p $1:$1" 2>/dev/null || true
}
