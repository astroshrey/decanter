"""Calibration step five: rectification map (``_c5``)."""

import jax
import jax.numpy as jnp
import numpy as np

#: How a spectral line crosses the detector, by instrument mode. For the line that
#: crosses the trace at the pixel ``(x, y)``, with ``X = x / 1024 - 1`` and
#: ``Y = y / 1024 - 1``, the first table gives ``1 / tilt``, the columns the line moves
#: over per row: entry ``[i][j]`` is the coefficient of ``X**i * Y**j``. The second
#: gives its ``bend`` in rows per column squared: the coefficients of 1 and ``Y``.
#: Fitted to about 2,900 lamp lines on 13 nights (HIRES-Y), 187 lines (HIRES-J) and
#: 250 lines (WIDE) on one night each.
SHAPE = {
    "HIRES-Y": (
        ((0.92099, 0.28201, -0.01342, -0.00412), (-0.02261, -0.00587, -0.00625), (0.01341, 0.0023)),
        (-5.062e-4, 2.289e-4),
    ),
    "HIRES-J": (
        ((0.90434, 0.27458, -0.01215, -0.00395), (-0.0217, -0.00462, -0.00639), (0.01303, 0.00381)),
        (-5.268e-4, 2.044e-4),
    ),
    "WIDE": (
        ((1.54599, 0.18778, -0.02233, -0.00413), (-0.0148, -0.01973, -0.00741), (0.02121, 0.00113)),
        (-1.753e-4, 3.485e-5),
    ),
}

#: Lines used in each order, the brightest ones.
LINES = 30
#: Columns on each side of the trace over which a line is followed.
REACH = 25
#: Width of the Gaussian that smooths a column before its peak is taken, in rows.
WIDTH = 1.0
#: Error of a peak that is not noise, in rows.
FLOOR = 0.03
#: A column this many times its error away from its line counts a quarter.
CLIP = 3.0
#: A line whose columns scatter by more than this is noise and is left out, in rows.
NOISE = 0.5
#: Times the lines are measured and the factor fitted. The lamp needs five.
PASSES = 8


def rectification_map(arc, trace, shape, slit=(-36, 35)):
    """Step five (``_c5``): where on the detector each pixel of a rectified order lies.

    On the detector a spectral line runs across the slit at an angle and a
    little curved. The line that crosses the trace of its order at row ``v``
    passes the column ``u`` pixels from there at the row::

        y = v + tilt * u + bend * u**2

    A rectified strip has one row for each detector row ``v``, the line that
    crosses the trace there, so that every line comes out level. Its columns
    are detector columns. The map gives, for every pixel of the strip, the
    detector column ``x``, a whole number, and the detector row ``y``, a
    fraction: science step six reads the image there, along the dispersion
    only. It is one map for a calibration set, the same for every frame and
    for both nod positions.

    **One strip row for each detector row** is as fine as the light was
    sampled. In HIRES a detector row is 1 / 150,000 of the wavelength in the
    middle of an order (1 / 190,000 to 1 / 120,000 from its red end to its blue
    one), in WIDE 1 / 60,000 (1 / 72,000 to 1 / 53,000), and a spectral line is
    2.3 rows wide in HIRES and 1.8 in WIDE. These rows hold 99.99 % of what the
    pixels say about the depth of such a line in HIRES and 99.9 % in WIDE. Rows
    half as far apart, as in WARP's HIRES spectra, hold the same light twice:
    an error bar made from them as if they were independent is 1.6 times too
    small, one from whole rows 1.1 times (``corr`` of science step six says by
    how much).

    Across the detector the tilt runs from 1.6 to 0.8 rows per column in HIRES
    and from 0.75 to 0.57 in WIDE. How it runs is a property of the
    spectrograph: on 13 HIRES-Y lamp nights from 2023 to 2026 it kept one shape
    to about 25 m/s, given as the wavelength difference it makes between the
    two nod positions. That shape is in ``SHAPE``. What does change is the
    angle at which the slit sits in the beam, between 0.995 and 1.003 times the
    mean tilt, worth up to 350 m/s. So the step fits a single number, ``scale``,
    the factor on the tilt:

    1. **Find the lines**: the 30 brightest peaks of the light along each trace.
    2. **Follow each across the slit.** In every column within 25 pixels of
       the trace, take the distance from where the line should be to where the
       light peaks. This is done on the detector pixels themselves. The lines
       are too narrow (1.7 to 2.1 pixels) to be interpolated without error.
    3. **Fit the factor** that makes these distances the same all along each
       line, by least squares over all lines together, and go back to the
       second move until it stands still. A line counts by how well its
       columns agree, so a faint one, or a peak of noise, counts little.

    ``arc`` is the master arc-lamp frame. A set without one can give the step
    another image with narrow lines all across the slit:

    * For a set from the WINERED archive, the image that
      :func:`decanter.v2.archive.read_archive` paints along WARP's own
      surfaces. The factor is within 60 m/s of the lamp's in the eight sets
      where both are known.
    * For a faint star, the night sky: the smaller of the median A and the
      median B frame at every pixel, which takes most of the star out. The
      factor was within 50 m/s of the one from WARP's surfaces on five HIRES-Y
      nights and 100 on a HIRES-J night. A bright star gets into the sky lines:
      it was 150 m/s off on one in HIRES-Y and 320 on one in WIDE.

    WARP (``auto_angle_measurement`` and ``AP_to_FC``) and decanter v1.1.1,
    which reads WARP's surfaces, fit the tilt of each set with a quadratic
    along the dispersion, one degree too few, and give the lines only part of
    their curvature. That leaves a wave between nod A and nod B along every
    order: about 200 m/s each way in HIRES-Y, 500 in HIRES-J and 400 in WIDE,
    and more at the ends of an order. This map leaves no wave on the lamp
    frames of the three modes. Their lines scatter by 50 to 65 m/s about zero,
    where a single line is known to about 30 m/s in HIRES and 60 in WIDE.

    Known limits, all as nod A minus nod B:

    * In LCO26b setting 1 the spectrum lies 35 pixels along the dispersion from
      all other sets. There a slow trend is left, about 35 m/s each way from
      one end of an order to the other.
    * The factor from WARP's surfaces can leave a constant offset: 70 m/s on
      the one HIRES-J science night looked at. In WIDE the night sky confirms
      it only to about 0.0015, which is 160 m/s.
    * The shape for HIRES-J and for WIDE comes from one lamp night each, and
      each was checked on one science night.
    * In order 159, at the left edge of the detector, the lines near row 700
      are 200 m/s off on every HIRES-Y night.

    Args:
        arc: image with spectral lines all across the slit, ``[y, x]`` in ADU:
            the master arc-lamp frame (step one). A pixel that is NaN is left
            out; bad pixels need not be, because the fit gives them no weight.
        trace: ``{order: x(y)}``, the centre of each order at every detector
            row, counted from zero (step two).
        shape: how the lines cross the detector, ``SHAPE[mode]`` in this module.
        slit: first and last column of the strip, counted from the trace. The
            light of the slit falls to half 29 pixels before the trace and 27
            after it, and to 3 % at 33 and 31. Two Python integers.

    Returns:
        ``(x, y, trace, row, scale)``. The first four are ``{order: array}``:

        * ``x`` and ``y``, ``[row, column]``: the detector column (an integer)
          and the detector row (a fraction) of each strip pixel, from zero, as
          in ``image[y, x]``. Either can lie off the detector.
        * ``trace``, ``[row]``: the strip column of the order's trace.
        * ``row``, ``[row]``: the detector row at which each strip row crosses
          the trace: 0, 1, 2 ... 2047 in every order.

        ``scale`` is the fitted factor on the tilt.
    """
    arc = jnp.asarray(arc, float)
    orders = sorted(trace)
    centre = jnp.stack([jnp.asarray(trace[m], float) for m in orders])
    scale = _fit_scale(arc, centre, shape)

    rows = jnp.arange(centre.shape[1], dtype=float)
    x, y, strip_trace = {}, {}, {}
    for order, path in zip(orders, centre, strict=True):
        first = jnp.round(path).astype(int) + slit[0]
        x[order] = first[:, None] + np.arange(slit[1] - slit[0] + 1)
        y[order] = _line(shape, scale, path, rows, x[order])
        strip_trace[order] = path - first
    return x, y, strip_trace, dict.fromkeys(orders, rows), scale


def _line(shape, scale, middle, row, x):
    """Rows at which the lines that cross the trace at ``(middle, row)`` pass the columns ``x``."""
    lean, bend = shape
    across, along = middle / 1024 - 1, row / 1024 - 1
    columns_per_row = sum(
        c * across**i * along**j for i, powers in enumerate(lean) for j, c in enumerate(powers)
    )
    tilt, bend = scale / columns_per_row, bend[0] + bend[1] * along
    u = x - middle[..., None]
    return row[..., None] + tilt[..., None] * u + bend[..., None] * u**2


def _fit_scale(arc, centre, shape):
    """The factor on the tilt with which the lines of ``arc`` lie where ``shape`` puts them."""

    def again(state, _):
        scale, row = state
        middle = jax.vmap(jnp.interp, (0, None, 0))(row, jnp.arange(centre.shape[1]), centre)
        x = jnp.round(middle)[..., None].astype(int) + jnp.arange(-REACH, REACH + 1)
        level = _line(shape, 0.0, middle, row, x)
        rise = _line(shape, 1.0, middle, row, x) - level
        off, weight = _follow(arc, x, level + scale * rise)

        def mean(values):  # over the columns of each line
            return (weight * values).sum(axis=-1) / (weight.sum(axis=-1) + 1e-12)

        mean_rise, mean_off = mean(rise), mean(off)
        rise = rise - mean_rise[..., None]
        change = (weight * rise * off).sum() / (weight * rise**2).sum()
        moved = jnp.clip(mean_off - change * mean_rise, -1, 1)
        return (scale + change, row + moved), None

    start = (jnp.ones(()), _find(arc, centre, shape))
    return jax.lax.scan(again, start, length=PASSES)[0][0]


def _find(arc, centre, shape):
    """Rows where the brightest lines of each order cross its trace, ``[order, LINES]``."""
    row = jnp.broadcast_to(jnp.arange(centre.shape[1], dtype=float), centre.shape)
    x = jnp.round(centre)[..., None].astype(int) + jnp.arange(-3, 4)
    light = jnp.median(_read(arc, x, _line(shape, 1.0, centre, row, x))[0], axis=-1)
    near = jnp.stack([jnp.roll(light, k, axis=1) for k in range(-10, 11)])
    height = jnp.where(light >= near[4:17].max(axis=0), light - jnp.median(near, axis=0), 0.0)
    return jax.lax.top_k(height, LINES)[1].astype(float)


def _follow(arc, x, y):
    """How far from the rows ``y`` a line peaks in its columns ``x``, and the weight of each.

    The light peaks where the column, smoothed with a Gaussian, is most
    strongly curved. A background that is level or slopes along the column,
    such as the wing of a star, does not move that. The distance comes from one
    step of Newton's method, with the same sharpness for all columns of a line:
    taken column by column, noise would draw a faint line towards ``y``.
    """
    k = jnp.round(y)[..., None] + jnp.arange(-5, 6)
    light, there = _read(arc, x[..., None], k)
    there = there.all(axis=-1)

    def median(values):  # over the columns that are there
        values = jnp.where(there, values, jnp.nan)
        return jnp.nan_to_num(jnp.nanmedian(values, axis=-1, keepdims=True))

    d = (k - y[..., None]) / WIDTH
    light = light * jnp.exp(-(d**2) / 2)
    sharp = median(((3 - 6 * d**2 + d**4) * light).sum(axis=-1))
    off = WIDTH * ((3 * d - d**3) * light).sum(axis=-1) / jnp.where(sharp > 0, sharp, jnp.inf)

    from_line = off - median(off)
    error2 = (1.48 * median(jnp.abs(from_line))) ** 2 + FLOOR**2
    line = there * (sharp > 0) * (error2 < NOISE**2)
    return off, line / error2 / (1 + from_line**2 / (CLIP**2 * error2)) ** 2


def _read(arc, x, y):
    """The pixels of ``arc`` nearest to ``(x, y)``, and which are on the detector and not NaN."""
    ny, nx = arc.shape
    y = jnp.round(y).astype(int)
    light = arc[jnp.clip(y, 0, ny - 1), jnp.clip(x, 0, nx - 1)]
    there = (y >= 0) & (y < ny) & (x >= 0) & (x < nx) & jnp.isfinite(light)
    return jnp.where(there, light, 0.0), there
