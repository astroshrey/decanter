"""The noise that neighbouring rows of a spectrum share, the error of a sum of rows, and their covariance."""

import jax
import jax.numpy as jnp
import numpy as np

from decanter.v2.s1_sky_subtraction import READ_TIME
from decanter.v2.s6_rectification import _APART, _CORRELATION, _FREQUENCY, _POWER

#: An offset that neighbouring rows share, in ADU per row of the flat-fielded spectrum: read-out noise.
OFFSET = 6.5
#: A change of the light that neighbouring rows share, as a part of the light.
PATTERN = 8.1e-4
#: A change of the light in single rows, as a part of the light.
SINGLE = 9.1e-4
#: The offset and the pattern of two rows are as different as those of any two when the rows are this
#: far apart. On the way there they lose their likeness evenly.
REACH = 22
#: Noise from the coupling of neighbouring pixels, as a part of the variance of a faint star: what
#: it adds to a row, and what a row shares through it with the next row and the one after that.
COUPLING = (0.0075, 0.0244, 0.011)
#: The coupling is twice as strong for a row with this square of the signal to noise.
BRIGHT = 1.9e5

# Variance of a value read from the cubic spline through independent rows over that of a row, on average
# over where between two rows it is read.
_BETWEEN = _POWER.sum() * (_FREQUENCY[1] - _FREQUENCY[0])


def error_of_sum(var, corr, trap_error, weight):
    """The error of ``sum(weight * flux)`` over the rows of a spectrum.

    Rows share a part of their errors, so the error of a sum is not the root of
    the summed variances. It is the root of ``weight @ C @ weight``, where ``C`` is
    the :func:`covariance` of the rows, worked out here without the matrix. Two
    things are shared:

    * **Noise**, by rows up to 21 apart. ``corr`` says how much.
    * **The error of the correction for the charge traps**, by all rows. It is
      ``trap_error``, with its sign, and zero with ``persistence=False``. As a share
      of the flux it changes slowly along an order. So it adds up in a sum, and
      nearly drops out where the sum compares a band with the continuum around it.

    The mean flux of a band and its error in every frame of a night::

        redux = decanter.reduce(files)
        order = 163
        band = (redux.wavelength[order] > 10832.9) & (redux.wavelength[order] < 10833.7)
        band = band & ~redux.mask[order]
        weight = band / band.sum(axis=1, keepdims=True)
        mean = (weight * redux.flux[order]).sum(axis=1)
        errors = redux.var[order], redux.corr[order], redux.trap_error[order]
        error = decanter.error_of_sum(*errors, weight)

    Leave the masked rows out with a weight of zero. The weights can be those of
    any linear measurement, a line profile for example. For the spectrum
    corrected for the blaze, ``redux.flux[order] / redux.blaze[order]``, divide
    the weights by the blaze.

    **Several frames.** Their noise is their own, and the trap error is the same
    in all of them. So the two add up differently, and have to be taken apart::

        var, corr, trap_error = errors
        noise = decanter.error_of_sum(var - trap_error**2, corr, 0, weight)
        traps = (weight * trap_error).sum(axis=1)
        error_of_the_mean_frame = np.hypot(np.sqrt((noise**2).sum()) / len(noise), traps.mean())

    ``noise`` alone is what frames scatter by. When frames are divided by the mean
    spectrum of others, as in a transit, the noise of that mean is the same in all
    of them and does not average down either.

    A final spectrum written by :func:`~decanter.reduce` for the helium analysis
    works the same way: ``var`` is the square of its ``ERROR``, ``corr`` its
    ``CORR`` and ``trap_error`` its ``TRAP_ERROR``, or 0 if it has none.

    Args:
        var: variance of the rows, ``[..., row]``, with the trap error in it.
        corr: correlation of the noise of a row with the rows one, two, three ...
            further on, ``[..., lag]``. Rows further apart than that share none.
        trap_error: the error of the correction for the charge traps, ``[...,
            row]``, or 0.
        weight: one number, or one for each row. 1 for a plain sum.

    Returns:
        The error, ``[...]``: one number for each spectrum.
    """
    var, corr, trap_error, weight = map(_array, (var, corr, trap_error, weight))
    noise = weight * _noise(var, trap_error)
    traps = jnp.sum(weight * trap_error * jnp.ones_like(var), axis=-1)
    total = jnp.sum(noise**2, axis=-1) + traps**2
    for lag in range(1, corr.shape[-1] + 1):
        total += 2 * corr[..., lag - 1] * jnp.sum(noise[..., :-lag] * noise[..., lag:], axis=-1)
    return jnp.sqrt(total)


def covariance(var, corr, trap_error):
    """The covariance matrix of the rows of one spectrum: one order of one frame.

    Its diagonal is ``var``. Beside it stands what rows share::

        C[i, j] = corr(|i - j|) * noise[i] * noise[j] + trap_error[i] * trap_error[j]
        noise = sqrt(var - trap_error**2)

    The first part is a band along the diagonal, 21 rows to each side, and the
    second goes through the whole matrix. It is not kept with the spectra, because
    these three arrays say all that is in it: they take 0.5 MB for the orders of a
    frame, and the matrices 300 MB. It is for fits::

        good = ~redux.mask[163][0]  # frame 0
        errors = redux.var[163][0], redux.corr[163][0], redux.trap_error[163][0]
        C = decanter.covariance(*errors)[np.ix_(good, good)]
        chi2 = left[good] @ np.linalg.solve(C, left[good])  # left = flux - model

    For the error of a single number :func:`error_of_sum` does without it:
    ``weight @ C @ weight`` is its square. For the spectrum corrected for the
    blaze divide by ``np.outer(blaze, blaze)``.

    **How good it is.** Two exposures at one nod, after a smooth ratio and a shift
    of the lines are taken out, differ by a chi squared of 0.97 to 1.05 per row on
    three nights in HIRES-Y and one in WIDE, and of 1.08 to 1.10 on one in HIRES-J.
    What changes slowly along an order and what changes from one row to the next
    are both as large as the matrix says, to 5 % in the noise in most cases and 11 %
    in all.

    **What it does not say.** The trap error is also the same in all frames of a
    star, and much the same in the orders beside this one, and a matrix for one
    spectrum cannot show that. When frames are fitted together, give each the
    matrix of its noise, ``covariance(var - trap_error**2, corr, 0)``, and the trap
    error one free number for all of them, ``model + amount * trap_error``, with
    ``amount`` held to 0 +- 1.

    Args:
        var: variance of the rows, ``[row]``, with the trap error in it.
        corr: correlation of the noise of a row with the rows one, two, three ...
            further on, ``[lag]``.
        trap_error: the error of the correction for the charge traps, ``[row]``,
            or 0.

    Returns:
        The matrix, ``[row, row]``. A masked row, whose variance is zero, has zeros
        in its row and its column: take it out before you invert the matrix, as
        above. The rest is positive definite.
    """
    var, corr, trap_error = map(_array, (var, corr, trap_error))
    row, noise = jnp.arange(var.size), _noise(var, trap_error)
    apart = jnp.abs(row[:, None] - row)
    linked = jnp.concatenate([jnp.ones(1), corr, jnp.zeros(1)])[jnp.minimum(apart, corr.size + 1)]
    trap_error = trap_error * jnp.ones_like(var)
    matrix = linked * (noise[:, None] * noise) + trap_error[:, None] * trap_error
    return matrix.at[row, row].set(var)  # to the bit


def _array(a):
    """``a`` for JAX, which does not take the order of bytes that arrays from a FITS file have."""
    return a if isinstance(a, jax.Array) else jnp.asarray(np.asarray(a, float))


def _noise(var, trap_error):
    """The error of every row without the error of the trap correction."""
    variance = var - trap_error**2
    some = variance > 0
    return jnp.where(some, jnp.sqrt(jnp.where(some, variance, 1.0)), 0.0)


def shared_noise(flux, var, mask, corr, sampling=1.0, blaze=1.0):
    """Put into the error bars of one order what its rows share of their noise.

    Step eight's variance holds the noise of the photons and of the read-out,
    pixel by pixel, and step six's ``corr`` what two rows share because both
    were interpolated from the same pixels. Planted noise shows that the two
    are right. The spectra of real stars scatter more, and the more so the more
    rows are added up: between two exposures at one nod, the scatter of sums of
    1, 4 and 16 rows is 1.02, 1.06 and 1.14 times that error bar in the median of
    13 nights in HIRES-Y, and 1.04, 1.16 and 1.35 times on the worst of them.
    Shifts of the lines and changes of their depth are not in these numbers.
    What is missing, and is added here:

    * **Coupled pixels.** A pixel shares 1.6 % of its noise with the next one
      along the slit and 1.2 % with the next one along the dispersion, twice as
      much where it is bright (lamp frames, which have no other shared noise).
      Lines are tilted, so both fall on the next row. Because of this sharing step
      one gives a single pixel only 0.9 of the photon noise of its photoelectrons,
      in variance. With what is shared added here, a sum of many rows has 0.96 of
      it on a faint star and 1.01 on a bright one: nothing is counted twice.
    * **Read-out noise that whole detector rows share.** Step three measures it
      between the orders on about 100 pixels, to 0.6 ADU. What it misses is in
      all pixels of a detector row, and because of the tilt in some 20 rows of
      the spectrum: ``OFFSET``. Dark frames taken through the steps have it too.
    * **A pattern of the detector.** The response to starlight is not quite that
      to the flat lamp. The star does not land on the same pixels every time, so
      part of the pattern changes from frame to frame: by 0.08 % of the light in
      rows that lie together (``PATTERN``) and by 0.09 % from row to row
      (``SINGLE``). It changes more right after the star arrives at a nod, and
      when the star's width or brightness changes.

    A frame read several times at its start and end has a little less photon
    noise than its counts say (``sampling``): 1.3 % in 300 s, 6.5 % in 60 s and
    12 % in 15 s.

    With this, row by row, the scatter of sums of 1, 4 and 16 rows is 0.99, 1.00
    and 0.99 times the error bar in the median, and 1.01, 1.02 and 1.03 times on
    the worst night. In HIRES-J and WIDE, one night each, sums of 16 rows go from
    1.16 and 1.12 to 1.04 and 1.00. The four numbers were fitted to 47 nights, to
    each half of them with the same result, when step three did not yet take off
    the drift of the read-out channels. A fit to the 13 nights as they are now
    agrees with them within 1.5 times its errors.

    ``corr``, which comes out, is one mean for all rows of an order. With it the
    scatter of those sums is 1.00 to 1.04, 1.02 to 1.07 and 1.02 to 1.11 times
    what :func:`error_of_sum` says, on five nights in the three modes. Some of
    that is the star's and the air's.

    After :func:`~decanter.v2.persistence` the same numbers serve. The scatter is
    then 1 to 3 % larger than the error bar, for a reason that is given there.

    This is how much two frames at one nod differ because of the detector. What
    the star and the air do is not in it: near telluric lines, and in the lines
    of a star that changes, spectra differ by more.

    Args:
        flux: spectrum of one order, ``[row]`` in ADU (step eight).
        var: its variance.
        mask: True on a row that is not a measurement.
        corr: ``[lag, row]``, the correlation of the rows of a strip (step six).
        sampling: photon noise of the frame over that of its counts, in
            variance (:func:`sampling_factor`).
        blaze: of the order, ``[row]``
            (:func:`~decanter.v2.photoelectrons.blaze`). With it the mean of the
            correlation goes by photoelectrons. After the flat the ends of an
            order, which step ten cuts off, are the noisiest rows. A mean that goes
            by them is theirs, and makes the error of 16 rows 3 to 8 % smaller.

    Returns:
        ``(var, corr)``: the variance of every row, ``[row]``, and the correlation
        of a row with the rows one to 21 further on, ``[lag]``, the mean over the
        order. :func:`error_of_sum` and :func:`covariance` take both.
    """
    good = ~jnp.asarray(mask, bool) & (var > 0)
    light, var = jnp.where(good, flux, 0.0) ** 2, jnp.where(good, var, 1.0)
    # three kinds of noise, each with its variance in every row and its correlation with a row further on
    pixels = sampling * var + SINGLE**2 * light
    coupled = var * (1 + light / var / BRIGHT)
    shared = OFFSET**2 + PATTERN**2 * light
    total = pixels + COUPLING[0] * coupled + shared
    blaze = blaze * jnp.ones_like(var)

    def correlation(lag):
        def together(a):  # sqrt(a_i * a_j) of every two good rows that lie this far apart
            a = jnp.sqrt(a) * blaze
            return jnp.where(good[:-lag] & good[lag:], a[:-lag] * a[lag:], 0.0)

        covariance = (1 - lag / REACH) * together(shared)
        if lag <= len(corr):
            covariance += corr[lag - 1, :-lag] * together(pixels)
        if lag < len(COUPLING):
            covariance += COUPLING[lag] * together(coupled)
        return jnp.sum(covariance) / jnp.maximum(jnp.sum(together(total)), 1e-300)

    return jnp.where(good, total, 0.0), jnp.array([correlation(lag) for lag in range(1, REACH)])


def sampling_factor(header):
    """Photon noise of a frame over that of its counts, in variance, from its header.

    A frame is the mean of its last ``NDR`` reads minus the mean of its first
    ones. Light that comes in during either group of reads is counted in some of
    them only, so the counts are those of ``CXPTIME``, but their noise is lower.
    Steady lamps read 2, 4 and 8 times agree with this to 1 %.
    """
    reads, time = header["NDR"], header["CXPTIME"]
    return 1 - (reads**2 - 1) * READ_TIME / (3 * reads * time)


def interpolated(corr):
    """What a spectrum's ``corr`` becomes when it is read between its rows with a cubic spline.

    For samples as far apart as the rows, on average over where between two rows
    they fall. Returns the variance of a sample over that of a row, and ``corr``
    of the samples.
    """
    lags = np.arange(-len(corr), len(corr) + 1)
    rows = np.concatenate([corr[::-1], [1.0], corr])
    apart = np.abs(np.arange(len(corr) + 1)[:, None] - lags)
    samples = _BETWEEN * np.interp(apart, _APART, _CORRELATION, right=0.0) @ rows
    return samples[0], samples[1:] / samples[0]
