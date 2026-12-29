"""Science step eight: optimal extraction (``_s8``)."""

import jax.numpy as jnp
from jax import lax

#: The window: pixels along the slit on each side of the star.
HALF_WIDTH = 12
#: Spacing of the table that holds the profile, in pixels.
STEP = 0.125
#: The profile of a row is measured on one ``SPAN``-th of the order's rows, centred on the row.
SPAN = 12
#: A pixel this many sigma from the model of the star keeps a quarter of its weight.
FAR = 20.0
#: Rounds of measuring the profile, then the spectrum.
PASSES = 4
#: A row whose good pixels hold less than this share of the star's light is not a measurement.
LEAST = 0.05
#: How firmly an entry of the profile table is tied to the next, against the best measured entry.
TIE = 1e-3
#: An entry with less weight than this share of the best measured entry is one that no pixel sees.
UNSEEN = 1e-9
#: Where no pixel sees the star, its profile goes over to that of the star's other side. After
#: this many pixels a third of the difference is left.
FADE = 0.5
#: With no sky frame, the background is the mean of the slit further than this from the star ...
GAP = 14
#: ... and nearer than this to the trace, where the slit is evenly lit. Both in pixels.
SLIT = 27


def optimal_extraction(flux, var, mask, trace, center, background=False, sky=None, sky_var=None):
    """Step eight (``_s8``): turn a rectified order into a spectrum, one flux per wavelength row.

    Replaces WARP ``pyapall`` (IRAF ``apall``, a plain sum) with ``truncate``,
    and v1.1.1 ``extract.box_extract`` and ``extract.optimal_extract``.

    On one row of a rectified order the star has a single flux, spread along
    the slit by the seeing. The profile is the share of it that falls on each
    pixel, so every pixel is a measurement of the flux: ``flux / profile``,
    good in the middle of the star and poor in its wings. The spectrum is the
    average of these, with the weights that make its noise smallest::

        spectrum = sum(w * flux)          w = (profile / var) / sum(profile**2 / var)
        variance = sum(w**2 * var)

    The window reaches 12 pixels to each side of the star, and the profile sums
    to one over it. So the flux is that of a plain sum over the window (to
    0.1 % in the He I order of the test frames), and what is gained is noise:
    1 % for a star of 70,000 ADU per row, 4 % at 10,000, 17 % at 2,000. WARP's
    plain sum reaches one FWHM to each side and misses 4 to 10 % of the star, a
    share that changes with the seeing, from one nod to the other and along
    the order.

    **The profile** is measured on the frame itself, and for each row on its
    own: from the rows around it, a twelfth of the order. Along an order the
    star moves by up to 5 pixels against the trace (step seven) and its width
    changes by 13 to 30 %, and one profile for all of it would leave a ripple
    of 0.2 to 0.7 % in the spectrum as the star crosses the pixels. The profile
    is a table with eight entries per pixel, which works because the trace is
    tilted: over those rows the star falls on the pixels in every possible way.

    **Past the end of the slit** no pixel sees the star. Its profile there is
    taken from the star's other side, as the mirror image, which it joins half
    a pixel on. So the flux is that of the whole star, as if the slit went on.
    With the slit hidden from 5 pixels above the star on, 2 to 12 % of the
    light, the flux of nine test frames in the three modes comes back to
    1.5 %. The error is the difference between the two sides of the star: for
    a made-up image with a tenth of its light in a shoulder on one side, and
    the slit ending 6 pixels from it, 1.3 %. A profile cut off at the last
    pixel would leave the hidden light out, and make the spectrum ripple by up
    to 2 % as the star crosses the pixels.

    **The weights** use a variance smoothed along the order in the same way. A
    pixel's own variance is larger when noise made it brighter, and weights
    made from it would pull faint spectra down. Weights that followed the
    flux of each row would differ between a deep line and the continuum next
    to it, and turn any error of the profile into a wrong line depth.

    **Masked pixels** get no weight and are never read, filled or not. The rest
    of the row still gives the full flux, because the profile knows the share
    that is missing: hiding half of the star or more changes the flux by less
    than 0.5 % on average, and the error bar grows as it should. A row whose
    good pixels hold less than 5 % of the star's light is masked instead. Its
    flux would hang on a pixel or two in the far wings, where the profile is
    close to zero, and could be anything. Nor does it count in the profile,
    where it would spoil whole rows beside it. Most of them are at the ends of
    the detector, 10 to 40 in an order; of the rows that step ten keeps it is
    one in 9,000. A cosmic ray that step two missed is caught here, because it
    does not look like the star: a pixel 20 sigma from the spectrum times the
    profile keeps a quarter of its weight, and one further away soon none. That
    is why the first model of the star comes from a median, and why profile and
    spectrum are measured four times over. Without this, one hit as bright as
    the star would enter the profile that a twelfth of the rows share, and
    change rows it never touched by up to 17 %.

    Nothing is resampled: one value per row of the strip, in the order of the
    rows. The noise of neighbouring rows is as correlated as the rows of the
    strip are. The covariance of a value with the one ``k`` rows on is
    ``corr[k - 1] * sqrt(var * var_k)``, with step six's ``corr``; without it the
    error of a sum of several rows comes out 1.1 times too small. That is the
    noise of the single pixels. What rows share besides comes in after step
    nine (:func:`~decanter.v2.shared_noise`).

    **The sky that was subtracted** comes out as a spectrum of its own when the
    strips of the sky frame are given as ``sky``. It is summed with the weights of
    the star::

        sky = sum(w * sky)          sky variance = sum(w**2 * sky variance)

    so ``flux + sky`` is what the star's spectrum would be if nothing had been
    subtracted, and it says how much of its noise the sky brought. The weights
    add up to 11 to 19 pixels, so this is the sky on so many pixels of the slit.

    The sky frame can also go through this function by itself, as ``flux``, with
    the trace and the centre of the object frame. Its profile then comes out
    nearly flat, and the result is the sky in the whole window of the star, 25
    pixels.

    **A frame reduced without a sky frame** needs ``background=True``. The sky and
    thermal light that came through the slit is then still under the star. It
    is measured on each row as the mean of the slit more than 14 pixels from
    the star, and subtracted before anything else. What a sky line adds to the
    spectrum goes down by a factor of ten or more, and around He I the spectrum
    has the shape of the same frame with its sky frame subtracted, to 0.1 to
    0.8 % (3 % on an OH line three times as bright as the star). In a series
    that nods along the slit, the mean also holds the afterglow of the star at
    its last position, which makes the flux up to 5 % too low, with hardly an
    effect on the shape. What is returned as ``sky`` is then this mean, summed
    with the weights of the star.

    No background is subtracted from an object minus sky frame. What its sky
    subtraction leaves behind stays in the spectrum: 1 ADU per pixel that
    changes from row to row adds 11 to 19 ADU, where a plain sum over the
    window adds 24.

    Args:
        flux: one rectified order, ``[wavelength, slit]`` (step six).
        var: its variance.
        mask: True on a pixel that is not a measurement.
        trace: column of the reference path on each row, a fractional index
            (calibration step five).
        center: where the star is along the slit on each row, in pixels from the
            trace (step seven). An error of 0.3 pixel changes nothing that
            matters, because the profile is measured about this position.
        background: subtract the level of the slit beside the star, a Python
            bool. Only for a frame reduced without a sky frame; ``flux`` must
            then hold the whole slit.
        sky: what was subtracted from the image before it came here, on the same
            strip: the scaled sky frame. None if nothing was.
        sky_var: its variance.

    Returns:
        ``(flux, var, mask, sky, sky_var)``, each ``[wavelength]``: the spectrum in
        ADU, its variance, True on a row that saw less than 5 % of the star, and
        the sky that was subtracted under the star with its variance. On a masked
        row all but the mask are zero. ``sky`` is zero when neither ``sky`` nor
        ``background`` is given.
    """
    flux, var, mask = jnp.asarray(flux, float), jnp.asarray(var, float), jnp.asarray(mask, bool)
    columns = flux.shape[1]
    star = trace + center  # column of the star on each row
    level = level_var = jnp.zeros(flux.shape[0])
    if background:
        level, level_var = _background(flux, var, mask, trace, star)
        flux = flux - level[:, None]

    # the pixels of each row around the star, and the part of each that lies in the window
    column = jnp.round(star).astype(int)[:, None] + jnp.arange(-HALF_WIDTH, HALF_WIDTH + 1)
    offset = column - star[:, None]
    window = jnp.clip(HALF_WIDTH + 0.5 - jnp.abs(offset), 0.0, 1.0)
    on = (column >= 0) & (column < columns)

    def around_star(image):
        return jnp.take_along_axis(image, jnp.clip(column, 0, columns - 1), axis=1)

    good = on & ~around_star(mask)
    flux, var = (jnp.where(good, around_star(image), 0.0) for image in (flux, var))

    # a smooth variance, so that the weights follow neither the noise nor the spectral lines;
    # it stays above a quarter of the pixel's own, which only a bright sky line exceeds
    smooth = jnp.maximum(_slit_model(var, 1.0 * good, offset), var / 4)
    inverse = _divide(1.0 * good, smooth)

    # first model of the star: flat, 6 pixels wide, as high as the median of its 5 middle pixels
    spectrum = jnp.median(flux[:, HALF_WIDTH - 2 : HALF_WIDTH + 3], axis=1, keepdims=True)
    model = jnp.where(jnp.abs(offset) < 3, spectrum, 0.0)
    for _ in range(PASSES):
        trust = inverse / (1 + (flux - model) ** 2 * inverse / FAR**2) ** 2
        profile = _slit_model(trust * spectrum * flux, trust * spectrum**2, offset)
        profile = _divide(profile, jnp.sum(window * profile, axis=1, keepdims=True))
        weight = trust * window * profile
        weight = _divide(weight, jnp.sum(weight * profile, axis=1, keepdims=True))
        seen = jnp.sum(good * window * profile, axis=1, keepdims=True)  # share of the star's light
        weight = jnp.where(seen < LEAST, 0.0, weight)
        spectrum = jnp.sum(weight * flux, axis=1, keepdims=True)
        model = spectrum * profile

    pixels = jnp.sum(weight, axis=1)
    noise = jnp.sum(weight**2 * var, axis=1) + pixels**2 * level_var
    if sky is None:
        sky, sky_noise = pixels * level, pixels**2 * level_var
    else:
        sky, sky_var = (jnp.where(good, around_star(image), 0.0) for image in (sky, sky_var))
        sky, sky_noise = jnp.sum(weight * sky, axis=1), jnp.sum(weight**2 * sky_var, axis=1)
    return spectrum[:, 0], noise, ~jnp.any(weight != 0, axis=1), sky, sky_noise


def _background(flux, var, mask, trace, star):
    """The mean of the slit away from the star, row by row, and its variance."""
    x = jnp.arange(flux.shape[1])
    away = (jnp.abs(x - star[:, None]) > GAP) & (jnp.abs(x - trace[:, None]) < SLIT) & ~mask
    count = jnp.sum(away, axis=1)
    level, level_var = (jnp.sum(jnp.where(away, image, 0.0), axis=1) for image in (flux, var))
    return _divide(level, count), _divide(level_var, count**2)


def _slit_model(value, weight, offset):
    """``value / weight`` as a smooth function of the offset from the star, one for each row.

    The function is a table of values ``STEP`` pixels apart, read by linear
    interpolation: the table that fits the pixels of the rows around the row
    best, by least squares with ``weight``. Across a gap between pixels that
    is narrower than ``FADE`` it is a straight line. Further from the pixels
    it goes over to its own mirror image about the star, and to zero where
    that has no pixel either. Returns the function at every pixel.
    """
    rows, nodes = offset.shape[0], int((2 * HALF_WIDTH + 1) / STEP) + 1
    row, half = jnp.arange(rows), rows // (2 * SPAN)
    place = (offset + HALF_WIDTH + 0.5) / STEP
    node = jnp.clip(jnp.floor(place).astype(int), 0, nodes - 2)
    after = jnp.clip(place - node, 0.0, 1.0)  # share a pixel reads from the node after it
    before = 1 - after  # and from the node before it

    def gather(here, there):  # sum over the rows around each row, at the two nodes a pixel reads
        table = jnp.zeros((rows, nodes))
        table = table.at[row[:, None], node].add(here).at[row[:, None], node + 1].add(there)
        table = jnp.concatenate([jnp.zeros((1, nodes)), jnp.cumsum(table, axis=0)])
        return table[jnp.minimum(row + half + 1, rows)] - table[jnp.maximum(row - half, 0)]

    # the normal equations are tridiagonal, because a pixel reads two neighbouring nodes
    diagonal = gather(weight * before**2, weight * after**2)
    beside = gather(weight * before * after, 0.0)
    right = gather(value * before, value * after)
    # each node is loosely tied to the next, so that one that no pixel reads follows its neighbours,
    # and such a node more loosely still to a guess, which a run of them joins FADE pixels on
    best = jnp.max(diagonal, axis=1, keepdims=True)
    tie = TIE * best + 1e-300
    # "no pixel" is a sum of less than UNSEEN: compared with zero, its rounding would decide
    pull = jnp.where(diagonal > UNSEEN * best, 0.0, (STEP / FADE) ** 2 * tie)
    diagonal, beside = diagonal + 2 * tie + pull, (beside - tie).at[:, -1].set(0.0)
    under = jnp.roll(beside, 1, axis=1)

    def solve(guess):
        with_guess = (right + pull * guess)[..., None]
        return lax.linalg.tridiagonal_solve(under, diagonal, beside, with_guess)[..., 0]

    # the guess is the star's other side: the mirror image of the table that a guess of zero gives
    table = solve(solve(0.0)[:, ::-1])
    here, there = (jnp.take_along_axis(table, k, axis=1) for k in (node, node + 1))
    return before * here + after * there


def _divide(a, b):
    """``a / b``, and zero where ``b`` is zero."""
    return jnp.where(b != 0, a / jnp.where(b != 0, b, 1.0), 0.0)
