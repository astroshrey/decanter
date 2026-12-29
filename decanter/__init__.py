"""decanter: WINERED echelle spectra from raw frames, in JAX.

One call takes raw frames to wavelength-calibrated spectra::

    import decanter

    redux = decanter.reduce(files)
    redux.wavelength[163], redux.flux[163]  # one order, [frame, row]: Angstrom, photoelectrons

``files`` is a list of frames, a list file or a single frame. The calibration set
that their headers name is fetched from the site of the WINERED team, calibrated
once and kept in ``decanter.CACHE``. The steps themselves are in :mod:`decanter.v2`.
"""

__version__ = "2.0.0"

from decanter.v2.noise import covariance, error_of_sum
from decanter.v2.pairing import pair_frames
from decanter.v2.pipeline import CACHE, Reduction, calibrate, reduce, reduce_frame

__all__ = [
    "CACHE",
    "Reduction",
    "calibrate",
    "covariance",
    "error_of_sum",
    "pair_frames",
    "reduce",
    "reduce_frame",
]
