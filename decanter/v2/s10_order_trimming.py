"""Science step ten: order trimming (``_s10``)."""

import jax.numpy as jnp
import numpy as np


def order_trimming(wavelength, flux, var, mask, free_spectral_range, cut=1.30, reference=None):
    """Step ten (``_s10``): keep the part of each order inside its free spectral range.

    Replaces WARP ``cut_1dspec`` and v1.1.1 ``wavelength.truncate_spectrum``.

    The kept range is the order's free spectral range widened about its centre
    by the factor ``cut``: from ``centre - cut * half`` to ``centre + cut *
    half``, where ``half`` is half the width of the range. The first and last
    kept samples are the ones nearest those two wavelengths, and an order that
    ends before a limit is kept to its end. The wavelength may rise or fall
    along the order and need not be evenly spaced. At the default cut the He I
    triplet at 10833 A is 35 A from the nearer edge of order 163 in HIRES-Y
    and 93 A from that of order 52 in WIDE.

    The step is a plain index slice: every kept value is the input value, bit
    for bit, and the same indices are cut from the wavelength, the flux, the
    variance and the mask. WARP and v1.1.1 resample the kept range onto a new
    linear grid instead, so each of their samples is a mix of its neighbours.

    The slice is set by ``reference`` alone, and it must be the same for every
    frame of a night so that sample ``i`` is the same detector pixel in every
    spectrum: give every call of a night the same ``reference``.

    The number of kept samples has to be known when JAX compiles the step, so
    under ``jax.jit`` ``reference``, ``free_spectral_range`` and ``cut`` must be
    constants and not traced arguments.

    Args:
        wavelength: vacuum Angstrom of every sample (step nine), ``[sample]``.
        flux: 1D spectrum of one order (step eight), the same shape.
        var: its variance.
        mask: True on a sample that is not a measurement.
        free_spectral_range: ``(low, high)``, the vacuum wavelength limits of
            the order's free spectral range in Angstrom.
        cut: factor by which the free spectral range is widened. 1.30 is the
            range the helium analysis reads; WARP also writes 1.05.
        reference: wavelengths that set the slice, ``[sample]``. Default:
            ``wavelength``.

    Returns:
        ``(wavelength, flux, var, mask)``: the kept samples.
    """
    low, high = free_spectral_range
    centre, half = 0.5 * (low + high), 0.5 * cut * (high - low)
    reference = np.asarray(wavelength if reference is None else reference)
    if reference.ndim != 1:
        raise ValueError("order_trimming takes one spectrum, [sample], and a reference [sample]")
    edges = (centre - half, centre + half)
    first, last = sorted(int(np.nanargmin(np.abs(reference - edge))) for edge in edges)
    return tuple(jnp.asarray(a)[..., first : last + 1] for a in (wavelength, flux, var, mask))
