"""The blaze under a star, which turns its flat-fielded spectrum into the photoelectrons that were detected."""

import jax
import jax.numpy as jnp

from decanter.v2.s4_flat_field import MIN_FLAT

#: Pixels along the slit on each side of the star's centre in which the flat is read.
HALF_WIDTH = 3
#: Rows through which a straight line is laid, so that the response of single pixels is not in it.
ROWS = 65


def blaze(flat, x, y, star):
    """How much of a star's light is detected in each row of a spectrum: the smooth part of the flat.

    A flat-fielded spectrum, times the gain, is not the number of
    photoelectrons. This function gives what is missing::

        flux = GAIN * blaze * flat-fielded flux          # GAIN in decanter.v2.s1_sky_subtraction

    It is the product of two numbers:

    * **The level of the flat** under the star. Step four divides the image by the
      flat. That takes out what a pixel differs by from its neighbours, and with
      it the blaze: the end of an order comes out as bright as its middle,
      although four to six times fewer photoelectrons were detected there. The
      blaze goes back, as the flat in the seven pixels in the middle of the star,
      from a straight line through 65 rows. Weighted with the star's own profile,
      the flat gives the same to 0.3 %. The response of single pixels, 0.6 to 1.3 %
      of a row, stays out: the spectrum follows the star and not the detector.
    * **The part of a detector row** that a row of the spectrum covers. Rows are
      one detector row apart along the trace. Down a detector column they are
      closer, by 4 to 14 %, because the trace leans and the lines are tilted
      against it. A strip pixel has the light of a whole detector pixel all the
      same (step six), so without this factor the rows together would hold more
      photoelectrons than the detector.

    ``flux / blaze`` is the flat-fielded spectrum again, times ``GAIN``. The two
    nods have different blazes, because a wavelength falls 40 rows apart on the
    detector, and with every pixel that the star moves along the slit the blaze
    moves by a row.

    A star of known brightness, planted on the detector through the flats of the
    three modes, comes out with its photoelectrons: to 0.3 % on average, and to
    0.5 % (rms) in any 64 rows. The gain itself is known to 4 %.

    Args:
        flat: the flat that step four divides by, ``[y, x]`` (calibration step
            seven). 1 is 10,000 ADU of lamp light.
        x: detector column of every pixel of the strip of one order, ``[row,
            slit]`` (calibration step five).
        y: its detector row.
        star: strip column of the star on every row, ``[row]``: ``trace +
            center``.

    Returns:
        The blaze, one value per row, in the units of the flat. It is never zero:
        the flat counts for no less than the level at which step four stops
        dividing (``MIN_FLAT``).
    """
    along, across = jnp.gradient(jnp.asarray(y))
    part = along - across * jnp.gradient(1.0 * jnp.asarray(x), axis=0)  # down a detector column
    centre = jnp.round(star).astype(int)[:, None]
    part = jnp.take_along_axis(part, centre, axis=1, mode="clip")[:, 0]

    seen, row = under_star(flat, x, y, star, HALF_WIDTH), jnp.arange(1.0 * len(star))
    # bad pixels are zero in the flat, and not counted
    light, lit = seen.sum(axis=1), 1.0 * (seen > 0).sum(axis=1)
    # the straight line through the pixels of the rows around each row: their means, and the slope
    count = jnp.maximum(_around(lit), 1.0)
    level, middle = _around(light) / count, _around(lit * row) / count
    spread = _around(lit * row**2) / count - middle**2
    slope = (_around(light * row) / count - level * middle) / jnp.maximum(spread, 1.0)
    return part * jnp.maximum(level + slope * (row - middle), MIN_FLAT)


def _around(values):
    """The sum of ``values`` over ``ROWS`` rows, around each row."""
    return jax.lax.reduce_window(values, 0.0, jax.lax.add, (ROWS,), (1,), "SAME")


def under_star(image, x, y, star, reach):
    """The pixels of a detector image up to ``reach`` pixels from the star's centre, ``[row, pixel]``,
    and zeros off the detector.

    ``x``, ``y`` and ``star`` are those of :func:`blaze`.
    """
    pixels = jnp.round(star).astype(int)[:, None] + jnp.arange(-reach, reach + 1)
    at = (jnp.take_along_axis(jnp.asarray(k), pixels, axis=1, mode="clip") for k in (y, x))
    row, column = (jnp.round(k).astype(int) for k in at)
    on = (row >= 0) & (row < image.shape[0]) & (column >= 0) & (column < image.shape[1])
    return jnp.where(on, jnp.asarray(image)[row, column], jnp.zeros((), image.dtype))
