"""Analysis: inspect-robots logs and harness traces to CSV, statistics and the paper's tables. Runs on the Mac.

Modules, with the version that adds them:

- ``trials`` (v0.2): logs to one row per trial.
- ``__main__`` (v0.2): ``uv run python -m phd_cap.analysis <task>`` (``scripts/analysis.sh``), the summary and
  ``tasks/<task>/results.csv``.
- ``failures`` (v0.4): how far a CaP trial got and why it failed, from the primitives' calls in its transcript.
  Since v0.10 also, with the cameras, whether perception failed it, from the check ``oracle.audit`` records.
- ``report`` (v0.4): static HTML from the results CSVs. Since v0.10 one page for every task, ``tasks/report.html``.
- ``stats`` (v0.4): the Wilson and bootstrap intervals and the exact McNemar test, all from SciPy and NumPy.

The summary adds the time to success, and compares each pair of runs on the same seed by epoch. pandas merges the
results CSV.

Imports: ``phd_cap.harness.runs`` (run names and log folders), ``yam_arena.task_file``, SciPy and pandas. Never
``cap``, ``oracle``, ``vision`` or the simulator.
"""
