"""Read and write step outputs: ``<frame>_s1.fits``, ``<set>_c1.fits``.

The step functions themselves never touch files.

A science step file is named after the object frame of its pair, the first
frame of the listfile line. The pair's sky frame taken through the same step
goes under the label ``sky_<label>``::

    write_step(outdir, "WINA00000001", "s4", ...)      # WINA00000001_s4.fits
    write_step(outdir, "WINA00000001", "sky_s4", ...)  # WINA00000001_sky_s4.fits

so it cannot collide with ``WINA00000002_s4.fits``, the object file of the
swapped pair.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits


def read_image(path, hdu=0):
    """Read a FITS image, the first in the file or that of another ``hdu``, as a native float64 array.

    FITS stores big-endian numbers, which JAX refuses; use this for raw frames
    and for WARP and v1.1.1 reference products.
    """
    return np.asarray(fits.getdata(path, hdu), dtype=np.float64)


def step_path(outdir, name, label):
    """``<outdir>/<name>_<label>.fits``, for example ``WINA00000001_s1.fits``."""
    return Path(outdir) / f"{name}_{label}.fits"


def write_step(outdir, name, label, **arrays):
    """Write one step's output arrays to ``<outdir>/<name>_<label>.fits``.

    Each keyword becomes one image extension named after it
    (``flux=...`` -> ``FLUX``). A dict keyed by echelle order becomes one
    extension per order, the order in ``EXTVER``. Boolean masks are stored as
    0/1 bytes and come back as booleans.

    Args:
        outdir: output directory, created if needed.
        name: the object frame of the pair (science) or the calibration set
            name.
        label: the step label, ``"s1"`` ... ``"s10"`` or ``"c1"`` ... ``"c7"``;
            ``"sky_s4"`` ... for the pair's sky frame through a science step.
        **arrays: the step's output arrays.

    Returns:
        The path written.
    """
    primary = fits.PrimaryHDU()
    primary.header["STEP"] = label
    hdus = [primary]
    for key, value in arrays.items():
        per_order = value.items() if isinstance(value, dict) else [(None, value)]
        for order, array in per_order:
            array = np.asarray(array)
            is_mask = array.dtype == bool
            hdu = fits.ImageHDU(array.astype(np.uint8) if is_mask else array, name=key.upper())
            hdu.header["ISMASK"] = is_mask
            if order is not None:
                hdu.header["EXTVER"] = int(order)
            hdus.append(hdu)
    path = step_path(outdir, name, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path


def read_step(outdir, name, label):
    """Read a step output back as native arrays.

    Returns:
        ``{keyword: array}``, or ``{keyword: {order: array}}`` for per-order
        outputs, with the keywords in lower case.
    """
    out = {}
    with fits.open(step_path(outdir, name, label)) as hdul:
        for hdu in hdul[1:]:
            array = np.asarray(hdu.data, dtype=hdu.data.dtype.newbyteorder("="))
            if hdu.header["ISMASK"]:
                array = array.astype(bool)
            key = hdu.name.lower()
            if "EXTVER" in hdu.header:
                out.setdefault(key, {})[hdu.header["EXTVER"]] = array
            else:
                out[key] = array
    return out
