"""Readers of a WARP calibration set.

Submodules:
    * :mod:`decanter.calib.aperture` — :class:`ApertureSet` mirroring
      WARP's ``apertureSet`` class (order list, traces, masks, slit
      coords).
    * :mod:`decanter.calib.discover` — :class:`Calibration` dataclass
      bundling all WARP calibration paths, plus :meth:`Calibration.from_dir`
      for auto-discovery from a WARP-style ``calibration_data/`` directory.
"""

from decanter.calib.discover import (
    Calibration,
    CalibrationFallbackWarning,
    CalibrationMismatch,
    LockedAperturesWarning,
    InstrumentConfig,
)

__all__ = ["Calibration", "CalibrationFallbackWarning", "CalibrationMismatch", "InstrumentConfig", "LockedAperturesWarning"]
