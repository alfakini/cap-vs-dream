#!/usr/bin/env bash
# Summarize a task's runs and update tasks/<task>/results.csv, from the logs scripts/pull.sh copied. Runs on this Mac.
#
#   scripts/analysis.sh <task>                         every run in tasks/<task>/logs/
#   scripts/analysis.sh <task> <condition> [--tag T]   one run: its rows of results.csv are replaced, the others kept
#
# The task, condition and tag are the ones given to scripts/run.sh. It prints each run's trials and success rate, then
# writes tasks/<task>/results.csv and tasks/report.html, every task's results on one page (phd_cap.analysis), and opens
# the report in the browser when run from a terminal. scripts/run.sh calls it when a run ends.
set -euo pipefail

. "$(dirname "$0")/lib.sh"

POS=() TAG=()
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=(--tag "${2:?--tag needs a value}"); shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "Unknown option: $1 (try --help)" ;;
    *) POS+=("$1") ;;
  esac
  shift
done
case "${#POS[@]}" in
  1) [ "${#TAG[@]}" = 0 ] || die "--tag goes with a condition, e.g. scripts/analysis.sh T1 dream --tag pilot" ;;
  2) ;;
  *) die "Give a task, and optionally a condition, e.g. scripts/analysis.sh T1 (try --help)" ;;
esac
need gum uv

if [ "${#POS[@]}" = 1 ]; then
  local_py -m phd_cap.analysis "${POS[0]}"
else
  folder=$(run_logs "${POS[@]}" ${TAG[@]+"${TAG[@]}"}) || die "Not a run: ${POS[*]}"
  local_py -m phd_cap.analysis "${POS[0]}" "$(basename "$folder")"  # the run's folder: <condition>[-<tag>]
fi

# The report is rewritten from every task's whole results.csv, so it shows every task and condition, not just the run
# read. It opens in the browser when its output goes to a terminal (also when scripts/run.sh calls this), not when it is
# piped.
report="$ROOT/tasks/report.html"
if [ -t 1 ] && [ -f "$report" ] && command -v open >/dev/null 2>&1; then
  open "$report"
fi
