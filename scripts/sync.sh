#!/usr/bin/env bash
# Copy this repository to the instance (~/phd-cap) and make sure the Arena venv imports phd_cap from it.
#
#   scripts/sync.sh             send what changed, then check that the Arena venv imports phd_cap from ~/phd-cap
#   scripts/sync.sh --install   also (re)install phd-cap into the Arena venv: editable, without its dependencies
#
# What goes: what git would track (the .gitignore rules apply: no .venv, logs, .env or caches). The vendored SimReady
# props must be real files (phd_cap.assets.check), not Git LFS pointers. Files on the instance that are gone here are
# deleted, except ignored ones, and tasks/*/results.csv stays here. While a simulation runs it sends nothing: it goes on
# when there is nothing to send (a second run on the same code), and refuses when something would change. The
# install uses --no-deps, so Arena's inspect-robots and yam_arena stay as they are: it runs on the first sync and with
# --install (after pyproject.toml changes).
# Settings: BREV_INSTANCE, REMOTE_REPO. Used by run.sh.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --install) INSTALL=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $arg (try --help)" ;;
  esac
done
need gum ssh rsync uv

local_py -c 'from phd_cap.assets import check; check()' || die "The vendored SimReady props are incomplete (see above)"
ensure_running >/dev/null

# rsync and ssh start in the instance's home directory, so the repository's path is relative to it. The results
# tables stay here: only the analysis on this Mac reads them, and every run rewrites one. __pycache__ is named, since
# macOS's openrsync doesn't keep the instance's own from --delete through the .gitignore rule. The project page and
# the paper stay here too: no run reads them, and the page's videos are large.
opts=(-az --delete --filter=':- .gitignore' --exclude=.git/ --exclude=.DS_Store --exclude=__pycache__/
  --exclude='/tasks/*/results.csv' --exclude=/index.html --exclude=/static/ --exclude=/paper/ --itemize-changes -e "ssh $SSH_OPTS")
send() {  # [rsync options]: what rsync sent, or would send, without directory timestamps and openrsync's blank lines
  local out
  out=$(rsync "$@" "${opts[@]}" "$ROOT/" "$BREV_INSTANCE:$REMOTE_REPO/") || die "rsync to $BREV_INSTANCE:~/$REMOTE_REPO failed"
  printf '%s\n' "$out" | grep -v -E '^(\.d|$)' || true
}
busy=0
if sim_busy; then
  busy=1
  # A second run on the same code may start: nothing is sent, so nothing changes under the running one.
  pending=$(send --dry-run)
  if [ -n "$pending" ]; then
    printf '%s\n' "$pending" | sed 's/^/  /'
    die "A simulation is running on the instance: a sync now would change its code. Wait for it (scripts/remote-run.sh --list)"
  fi
  [ "$INSTALL" = 0 ] || die "A simulation is running on the instance: --install would change its venv. Wait for it"
  changes=""
else
  changes=$(send)
fi
if [ -z "$changes" ]; then
  ok "$BREV_INSTANCE:$REMOTE_REPO is in sync"
else
  printf '%s\n' "$changes" | sed 's/^/  /'
  ok "Synced to $BREV_INSTANCE:~/$REMOTE_REPO"
fi

# Where the Arena venv imports phd_cap from: it must be this repository's copy, with the task plugin inspect-robots
# finds by its entry point (pyproject.toml). Without the plugin it prints "no task plugin", which also reinstalls.
installed_from() {
  remote_retry "$ARENA_ENV; cd /tmp && $ARENA_PY -c 'import phd_cap.assets as a; from importlib.metadata import entry_points as e; print(a.__file__ if e(group=\"inspect_robots.tasks\", name=\"phd_cap\") else \"no task plugin\")' 2>/dev/null" || true
}
EXPECTED="/$REMOTE_REPO/src/phd_cap/assets/__init__.py"
where=$(installed_from)
if [ "$INSTALL" = 1 ] || [[ "$where" != *"$EXPECTED" ]]; then
  [ "$busy" = 0 ] || die "A simulation is running on the instance, and phd-cap needs installing there. Wait for it"
  info "Installing phd-cap into the Arena venv (editable, --no-deps)"
  REMOTE_TIMEOUT=600 remote "$ARENA_ENV; cd \"\$HOME/$REMOTE_REPO\" && UV=\$(command -v uv || ls \$HOME/.local/bin/uv \$HOME/.cargo/bin/uv 2>/dev/null | head -1)
    if [ -n \"\$UV\" ]; then \"\$UV\" pip install --quiet --python $ARENA_PY --no-deps -e .; else $ARENA_PY -m pip install --quiet --no-deps -e .; fi" \
    || die "Installing phd-cap failed"
  where=$(installed_from)
  [[ "$where" == *"$EXPECTED" ]] || die "The Arena venv doesn't load phd-cap and its task plugin from ~/$REMOTE_REPO (got: $where)"
  ok "phd-cap installed in the Arena venv"
fi
