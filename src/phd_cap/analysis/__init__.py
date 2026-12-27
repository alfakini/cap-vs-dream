"""Analysis: inspect-robots logs and harness traces to CSV, statistics and the paper's tables. Runs on the Mac.

Modules:

- ``trials``: logs to one row per trial.
- ``__main__``: ``uv run python -m phd_cap.analysis <task>`` (``scripts/analysis.sh``), the summary and
  ``tasks/<task>/results.csv``.
- ``failures``: how far a CaP trial got and why it failed, from the primitives' calls in its transcript.
  Also, with the cameras, whether perception failed it, from the check ``oracle.audit`` records.
- ``report``: static HTML from the results CSVs. One page for every task, ``tasks/report.html``.
- ``stats``: the Wilson and bootstrap intervals and the exact McNemar test, all from SciPy and NumPy.

The summary adds the time to success, and compares each pair of runs on the same seed by epoch. pandas merges the
results CSV.

Imports: ``phd_cap.harness.runs`` (run names and log folders), ``yam_arena.task_file``, SciPy and pandas. Never
``cap``, ``oracle``, ``vision`` or the simulator.
"""
