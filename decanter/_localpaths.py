"""Roots for WINERED data and the WARP checkout.

Both resolve from ``$HOME`` (``~/Disk/winered`` and ``~/Disk/codes/WARP``);
override them with the ``WINERED_ROOT`` / ``WARP_ROOT`` environment
variables.

Calibration sets are looked for in two layouts: together with the raw
nights under ``winered/data/``, or under ``winered/calibration_data/``.
Use :data:`CAL_DATA_ROOTS` instead of hardcoding either.
"""
from __future__ import annotations

import os
from pathlib import Path

WINERED_ROOT = Path(
    os.environ.get("WINERED_ROOT", str(Path.home() / "Disk" / "winered"))
)
WARP_ROOT = Path(
    os.environ.get("WARP_ROOT", str(Path.home() / "Disk" / "codes" / "WARP"))
)

# Roots that may hold calibration_* set directories.
CAL_DATA_ROOTS = (
    WINERED_ROOT / "data",
    WINERED_ROOT / "calibration_data",
)
