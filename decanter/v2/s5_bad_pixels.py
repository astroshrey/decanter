"""Science step five: bad pixels (``_s5``)."""

import jax.numpy as jnp
from jax import lax

from decanter.v2.s2_cosmic_ray_mask import _neighbours

#: A pixel and the two beside it on the slit, as (dy, dx): on the image diagonal, as in step two.
BESIDE = ((0, 0), (-1, -1), (1, 1))
#: Where the star is this many times higher than beside, what a pixel there shows is mostly noise.
STEEPEST = 3.0


def bad_pixels(flux, var, mask):
    """Step five (``_s5``): fill bad pixels along the dispersion and keep them flagged.

    Replaces WARP ``pyfixpix`` (IRAF ``fixpix``) and v1.1.1
    ``image2d.fix_bad_pixels``.

    A bad pixel is any pixel of the mask it is given (the cosmic rays and
    static bad pixels of step two, the low flat of step four), or one whose
    flux or variance is not finite. Each is replaced by the straight line
    between the nearest good pixels above and below it in the same column.
    That is along the dispersion, where the image changes slowly; along a row
    the stellar profile rises and falls within a few pixels.

    A straight line cuts off a spectral line that is as narrow as the pixels
    are apart. The two pixels beside the bad one on the slit see the same
    wavelength, so what they have more or less than straight lines of their
    own, between the same two rows, is added, as a share of the star::

        line = (1 - t) * below + t * above          # t: how far from below to above
        fill = line + mean of (beside - its line) * line / (its line)

    A pixel beside it counts only when it and the two ends of its line are
    good. When neither does, the fill is the straight line. A run of bad
    pixels that touches the top or bottom of the image takes the value and
    variance of its one good neighbour, and a column with no good pixel is set
    to zero. Good pixels come out unchanged, bit for bit, and the value of a
    bad pixel is never read.

    A filled pixel is a guess, not a measurement. It is there so that
    rectification has a finite, plausible number to resample, and the returned
    ``mask`` says which pixels were filled: step six masks every strip pixel
    that takes more than a fifth of its weight from them. A filled pixel does
    not get a small error bar either. Its variance is the noise carried over
    from the pixels it was drawn from, plus the squared difference between
    above and below, which stands for how far the true value can be from a
    straight line::

        var = noise of the fill + t * (1 - t) * (above - below)**2

    WARP and v1.1.1 fill along whichever direction the bad run is shorter,
    across the stellar profile for a single pixel, and keep no record of what
    was filled. Measured by hiding good pixels on the star and filling them:
    the median error is 0.0 to 0.5 % of the pixel here and 1.4 to 9.5 % with
    their fill. In the cores of deep lines the error is twice the noise of a
    pixel, where the straight line alone is off by 6 times (WIDE) or 10 times
    (HIRES-Y). The error bar given here covers the error made: the error is 0.5
    to 1 of the bar for a single pixel, 0.2 to 0.9 for a run of five.

    Args:
        flux: flat-fielded image ``[y, x]`` (step four), the sky-subtracted
            object frame or the sky frame.
        var: its variance.
        mask: True on a bad pixel (step four).

    Returns:
        ``(flux, var, mask)``: the image and its variance with every bad pixel
        filled, and the mask, True on every filled pixel: the input mask plus
        any pixel that was not finite.
    """
    flux, var = jnp.asarray(flux, float), jnp.asarray(var, float)
    mask = jnp.asarray(mask, bool) | ~jnp.isfinite(flux) | ~jnp.isfinite(var)
    flux, var = jnp.where(mask, 0.0, flux), jnp.where(mask, 0.0, var)

    # rows of the nearest good pixel below and above, in the same column
    ny = flux.shape[0]
    y = jnp.arange(ny)[:, None]
    below = lax.cummax(jnp.where(mask, -1, y), axis=0)
    above = lax.cummin(jnp.where(mask, ny, y), axis=0, reverse=True)
    lo = jnp.clip(jnp.where(below < 0, above, below), 0, ny - 1)
    hi = jnp.clip(jnp.where(above >= ny, below, above), 0, ny - 1)
    t = jnp.where(hi > lo, (y - lo) / jnp.maximum(hi - lo, 1), 0.0)[..., None]

    # the pixel and the two beside it, and straight lines between these rows, [y, x, 3]
    values, noise, good = (_neighbours(image, BESIDE) for image in (flux, var, ~mask))
    (flux_lo, flux_hi), (var_lo, var_hi), (good_lo, good_hi) = (
        [jnp.take_along_axis(image, i[..., None], axis=0) for i in (lo, hi)]
        for image in (values, noise, good)
    )
    line = (1 - t) * flux_lo + t * flux_hi
    line_var = (1 - t) ** 2 * var_lo + t**2 * var_hi

    # what the two have beyond their lines, as a share of the star
    use = (good * good_lo * good_hi * (hi > lo)[..., None]).at[..., 0].set(0.0)
    use = use / jnp.maximum(use.sum(axis=-1, keepdims=True), 1.0)
    share = use * jnp.clip(line[..., :1] / jnp.where(line == 0, 1.0, line), 0.0, STEEPEST)
    fill = line[..., 0] + (share * (values - line)).sum(axis=-1)
    fill_var = line_var[..., 0] + (share**2 * (noise + line_var)).sum(axis=-1)
    fill_var += (t * (1 - t) * (flux_hi - flux_lo) ** 2)[..., 0]
    return jnp.where(mask, fill, flux), jnp.where(mask, fill_var, var), mask
