"""phd-cap: Code as Policies (CaP) and Dream-1 on the bimanual I2RT YAM in Isaac Lab-Arena.

The packages, and what each may import (the import-linter contracts in ``pyproject.toml``):

- ``cap``: Code as Policies itself. It sees the world only through ``cap.perception``.
- ``oracle``: a perception that reads exact object poses from the simulator, through ``harness``. Privileged.
- ``vision``: a perception that reads only camera images.
- ``harness``: what every policy shares (Dream-1, CaP, the scripted demo). The only package that touches the simulator.
- ``analysis``: logs and traces to tables and statistics.

Top-level modules wire the packages together and may import any of them: this one, ``plugins``
(the inspect-robots entry points) and ``gen`` (``phd-cap gen``). Keep this module free of imports, so importing one
package never loads another.
"""
