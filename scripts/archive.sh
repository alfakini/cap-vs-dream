#!/usr/bin/env bash
# Set aside every task's runs on this Mac, as a numbered round, so a new round starts from empty folders.
#
#   scripts/archive.sh <version> [--yes] [--dry-run]             tasks/<task>/{logs,logs-mujoco,results.csv}
#                                                                to backup/<version>/tasks/<task>/
#   scripts/archive.sh <version> --restore [--yes] [--dry-run]   back where they were
#
# backup/ is ignored by git, so scripts/sync.sh never sends it to the instance. Next to the runs goes
# backup/<version>/manifest.json: the git commit, each task file's revision, every run folder with its logs and
# videos, and each condition's trials, successes and revisions from results.csv. A restore refuses any path that is
# taken. Nothing on the instance is touched: its runs stay in ~/yam-eval (scripts/clean-up.sh <task> <condition>
# --force frees a run name there). It asks first (--yes skips the question when it was approved in chat).
set -euo pipefail

. "$(dirname "$0")/lib.sh"

VERSION="" YES=0 DRY=0 RESTORE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --restore) RESTORE=1 ;;
    --yes) YES=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) [ -z "$VERSION" ] || die "One version only (try --help)"; VERSION=$1 ;;
  esac
  shift
done
[[ "$VERSION" =~ ^[A-Za-z0-9._-]+$ ]] || die "Give a version, e.g. scripts/archive.sh v1 (try --help)"
need gum uv

BACKUP="$ROOT/backup/$VERSION"
ITEMS=(logs logs-mujoco results.csv)
TASK_NAMES=()
for dir in "$ROOT"/tasks/*/; do
  [ -f "$dir/task.py" ] && TASK_NAMES+=("$(basename "$dir")")
done
[ "${#TASK_NAMES[@]}" -gt 0 ] || die "No tasks in $ROOT/tasks"

confirm() {
  [ "$DRY" = 0 ] || { info "Dry run: nothing moved"; exit 0; }
  [ "$YES" = 1 ] || gum confirm "$1" || die "Nothing moved"
}

if [ "$RESTORE" = 1 ]; then
  title "Restore backup/$VERSION"
  [ -d "$BACKUP/tasks" ] || die "No runs in backup/$VERSION"
  for src in "$BACKUP"/tasks/*/*; do
    dst="$ROOT/tasks/${src#"$BACKUP"/tasks/}"
    [ ! -e "$dst" ] || die "Taken: ${dst#"$ROOT"/} (move it away first)"
    info "${src#"$ROOT"/} -> ${dst#"$ROOT"/}"
  done
  confirm "Move backup/$VERSION back into tasks/?"
  for src in "$BACKUP"/tasks/*/*; do
    mv "$src" "$ROOT/tasks/${src#"$BACKUP"/tasks/}"
  done
  rmdir "$BACKUP"/tasks/* "$BACKUP/tasks"
  ok "Restored (backup/$VERSION/manifest.json stays)"
  exit 0
fi

title "Set the runs aside as backup/$VERSION"
[ ! -e "$BACKUP/tasks" ] || die "backup/$VERSION already holds runs: pick another version"
found=0
for t in "${TASK_NAMES[@]}"; do
  for item in "${ITEMS[@]}"; do
    if [ -e "$ROOT/tasks/$t/$item" ]; then
      info "tasks/$t/$item -> backup/$VERSION/tasks/$t/$item"
      found=1
    fi
  done
done
[ "$found" = 1 ] || die "Nothing to set aside in tasks/"
confirm "Move these into backup/$VERSION?"

# The manifest, written from the files where they are now.
mkdir -p "$BACKUP"
local_py - "$BACKUP/manifest.json" "$VERSION" "${TASK_NAMES[@]}" <<'PY'
import csv, hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

out, version, tasks = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
root = Path.cwd()


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=root).stdout.strip()


def revision(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else None


manifest = {
    "version": version,
    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "commit": git("rev-parse", "HEAD"),
    "dirty": bool(git("status", "--porcelain")),
    "tasks": {},
}
for task in tasks:
    folder = root / "tasks" / task
    entry = {"task_revision": revision(folder / "task.py"), "demo_revision": revision(folder / "demo.py"), "runs": {}}
    for kind in ("logs", "logs-mujoco"):
        for run in sorted(p for p in (folder / kind).glob("*") if p.is_dir()):
            entry["runs"][f"{kind}/{run.name}"] = {
                "logs": sorted(p.name for p in run.glob("*.json") if not p.name.endswith(".live.json")),
                "videos": len(list((run / "videos").glob("*.mp4"))),
            }
    results = folder / "results.csv"
    if results.is_file():
        groups = {}
        for row in csv.DictReader(results.open()):
            key = "-".join(part for part in (row["condition"], row["tag"]) if part)
            group = groups.setdefault(key, {"trials": 0, "successes": 0, "revisions": set()})
            group["trials"] += 1
            group["successes"] += row["success"] == "True"
            group["revisions"].add(row["environment_revision"])
        entry["results"] = {k: {**g, "revisions": sorted(g["revisions"])} for k, g in groups.items()}
    manifest["tasks"][task] = entry
out.write_text(json.dumps(manifest, indent=2) + "\n")
PY
ok "Wrote backup/$VERSION/manifest.json"

for t in "${TASK_NAMES[@]}"; do
  for item in "${ITEMS[@]}"; do
    if [ -e "$ROOT/tasks/$t/$item" ]; then
      mkdir -p "$BACKUP/tasks/$t"
      mv "$ROOT/tasks/$t/$item" "$BACKUP/tasks/$t/$item"
    fi
  done
done
ok "Set aside in backup/$VERSION/tasks/. Restore: scripts/archive.sh $VERSION --restore"
