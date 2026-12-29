"""Science step six: rectification (``_s6``)."""

import jax.numpy as jnp
import numpy as np

#: Detector rows the interpolation reads on each side of a pixel.
REACH = 14
#: Rows ahead for which the noise correlation is returned.
LAGS = 8

# The cubic spline through the pixels of a detector column is a weighted sum of those
# pixels. A pixel ``u`` rows away has the weight sqrt(3) * sum_m pole**|m| * B(u - m),
# where B is the cubic B-spline.
_POLE = np.sqrt(3.0) - 2.0
_ROWS = np.arange(1 - REACH, REACH + 1)  # rows read, counted from the row at or below the pixel
_SPLINE = np.sqrt(3.0) * _POLE ** np.abs(_ROWS[:, None] - np.arange(-1, 3))

# The noise correlation of two such sums, against the number of detector rows between
# them: the Fourier transform of the power spectrum of the weights.
_APART = np.linspace(0.0, 8.0, 1025)
_FREQUENCY = np.linspace(-3.0, 3.0, 193)  # cycles per detector row
_POWER = (3 * np.sinc(_FREQUENCY) ** 4 / (2 + np.cos(2 * np.pi * _FREQUENCY))) ** 2
_CORRELATION = (_POWER * np.cos(2 * np.pi * _APART[:, None] * _FREQUENCY)).sum(1) / _POWER.sum()


def _weights(t):
    """Weight of each of the ``_ROWS`` for a pixel a fraction ``t`` of a row above row zero."""
    below, above = 1 - t, t
    nearest = 3 * above**3 - 6 * above**2 + 4, 3 * below**3 - 6 * below**2 + 4
    return jnp.tensordot(_SPLINE, jnp.stack([below**3, *nearest, above**3]) / 6, 1)


def _row_correlation(row, column):
    """Correlation of each row of a strip with the ``LAGS`` rows ahead, at the middle of the slit."""
    here, middle = jnp.arange(row.shape[0]), row.shape[1] // 2
    ahead = here + jnp.arange(1, LAGS + 1)[:, None]
    there = jnp.minimum(ahead, here[-1])
    same_column = middle - (column[there, middle] - column[here, middle])  # on the detector
    apart = jnp.abs(row[there, same_column] - row[here, middle])
    corr = jnp.interp(apart, _APART, _CORRELATION, right=0.0)
    return jnp.where(ahead == there, corr, 0.0)


def rectification(flux, var, mask, x, y, max_filled=0.2):
    """Step six (``_s6``): resample each order onto a grid of wavelength by slit position.

    Replaces WARP ``cutransform`` (IRAF ``transform``) and v1.1.1
    ``rectify.rectify_orders``.

    On the detector a spectral line crosses the slit at an angle. The
    rectification map (calibration step five) says, for every pixel of the
    rectified strip of each order, which detector column it is and at which
    fractional detector row it sits, so that one strip row is one wavelength.
    This step reads the image there, and its wavelengths are as right as that
    map. The map belongs to the calibration set: the object frame, the sky
    frame and both nod positions use the same one.

    A strip column is one detector column. The image is interpolated along the
    dispersion only, never along the slit, so the stellar profile keeps the
    pixels the detector gave it. The interpolation is the cubic spline through
    the pixels of the column, which is also WARP's (IRAF ``spline3``), written
    as a weighted sum of the 14 rows on each side::

        flux = sum(w * flux)          var = sum(w**2 * var)

    so ``var`` is the variance of the rectified pixel itself. The values stay
    in ADU per detector pixel, as in WARP: a strip pixel is an interpolated
    detector pixel, so a strip with rows closer than one detector row holds
    the same light more than once.

    A filled pixel (step five) is a guess. A strip pixel is masked when more
    than ``max_filled`` of its weight, in absolute value, lies on filled
    pixels. At 0.2 those are the strip pixels within 0.8 rows of a bad pixel
    of their column: a bad pixel takes 1.6 rows. Beyond that the guess has
    0.14 of the weight or less, and its variance is part of ``var``. The guess
    shares its noise with the pixels above and below, which ``var`` does not
    know, so the error bar is up to 5 % too wide there. A strip pixel off the
    detector, or within 14 rows of its first or last row, is masked too, with
    flux and variance zero.

    The limit is not lower because the pixels above and below a bad one are
    good. With 0.001 a bad pixel would take 9 rows of its column, and the bad
    pixels and hits of a frame would cost a star four times as much of its
    signal, the squared signal to noise: 1.1 to 2.3 % instead of 0.2 to 0.5 %.

    Neighbouring rows of a strip share detector pixels, so their noise is
    correlated; the columns of one row are independent. The covariance of a
    pixel with the pixel ``k`` rows on, in the same detector column, is
    ``corr[k - 1] * sqrt(var * var_k)``. ``corr`` depends only on the spline
    and on how many detector rows apart the two strip rows are, so it is the
    same for every frame. It is taken at the middle column of the strip. Rows
    share other noise as well, which is added to the error bars of the final
    spectra (:func:`~decanter.v2.shared_noise`).

    Read at the coordinates WARP uses, a strip is WARP's to the rounding of
    its 32-bit numbers.

    Args:
        flux: image with its bad pixels filled, ``[y, x]`` (step five).
        var: its variance.
        mask: True on every filled pixel (step five).
        x: ``{order: array}``, the detector column of each strip pixel, a whole
            number, ``[wavelength, slit]``; one strip column on is one detector
            column on (calibration step five).
        y: ``{order: array}``, its detector row, a fractional index,
            ``[wavelength, slit]``: the image is read at ``flux[y, x]``.
        max_filled: largest share of the weight that may lie on filled pixels.

    Returns:
        ``(flux, var, mask, corr)``, each ``{order: array}``. ``flux``, ``var``
        and ``mask`` are ``[wavelength, slit]``; ``corr`` is ``[8, wavelength]``,
        the correlation of a pixel with the pixel one to eight rows on.
    """
    flux, var, mask = jnp.asarray(flux, float), jnp.asarray(var, float), jnp.asarray(mask, bool)
    ny, nx = flux.shape
    out_flux, out_var, out_mask, out_corr = {}, {}, {}, {}
    for order in y:
        row = jnp.asarray(y[order], float)
        column = jnp.asarray(x[order])
        below = jnp.floor(row)
        inside = (below >= REACH - 1) & (below <= ny - 1 - REACH) & (column >= 0) & (column < nx)

        # the detector pixels behind each strip pixel, and their weights: [read, wavelength, slit]
        w = _weights(jnp.where(inside, row - below, 0.0))
        read = jnp.where(inside, below, REACH).astype(int) + _ROWS[:, None, None]
        pixel = read, jnp.where(inside, column, 0)
        out_flux[order] = jnp.where(inside, (w * flux[pixel]).sum(0), 0.0)
        out_var[order] = jnp.where(inside, (w**2 * var[pixel]).sum(0), 0.0)
        out_mask[order] = ~inside | ((jnp.abs(w) * mask[pixel]).sum(0) > max_filled)
        out_corr[order] = _row_correlation(row, column)
    return out_flux, out_var, out_mask, out_corr
