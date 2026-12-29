"""Calibration step two: order trace (``_c2``)."""

import jax
import jax.numpy as jnp
import numpy as np

#: Where the centre of each order falls in the middle row of the detector, in
#: pixels counted from zero, by instrument mode: ``GUESS[mode][order]``. These are
#: the orders WARP traces. In the 20 calibration sets of 2023 to 2026 the pattern
#: only slides along the row, by -20 to +3 pixels from here.
GUESS = {
    "HIRES-Y": {
        159: 151, 160: 235, 161: 317, 162: 398, 163: 478, 164: 557, 165: 634,
        166: 710, 167: 785, 168: 859, 169: 932, 170: 1004, 171: 1075, 172: 1145,
        173: 1214, 174: 1282, 175: 1349, 176: 1416, 177: 1481, 178: 1546, 179: 1610,
        180: 1674, 181: 1737, 182: 1799, 183: 1860, 184: 1921,
    },
    "HIRES-J": {
        131: 209, 132: 300, 133: 389, 134: 477, 135: 563, 136: 648, 137: 731,
        138: 812, 139: 892, 140: 971, 141: 1049, 142: 1125, 143: 1200, 144: 1274,
        145: 1347, 146: 1419, 147: 1490, 148: 1559, 149: 1628, 150: 1696, 151: 1763,
        152: 1829, 153: 1894, 154: 1959,
    },
    "WIDE": {
        42: 237, 43: 365, 44: 486, 45: 602, 46: 712, 47: 818, 48: 919,
        49: 1015, 50: 1108, 51: 1197, 52: 1282, 53: 1365, 54: 1444, 55: 1520,
        56: 1594, 57: 1665, 58: 1734, 59: 1801, 60: 1865, 61: 1927,
    },
}

#: Offsets of the seven pinholes of an order from its centre hole, in pixels.
HOLES = 8.85 * np.arange(-3, 4)
#: Flux of a hole on one row, in ADU summed over nine pixels, at which its
#: centroid counts half. The noise of a centroid is 75 pixels over the flux, so
#: a fainter hole counts less, as its flux squared.
BRIGHT = 1000.0
#: Polynomial degree of the surface ``x(order, y)``, in ``1 / order`` and in ``y``.
DEGREE = (8, 6)
#: Distance from the surface, in pixels, at which a bright hole counts half. A
#: faint hole is given more room, in proportion to its noise.
OUTLIER = 0.25
#: Pixels that an order lights on each side of its trace. The flat has fallen to
#: 3 % there, in every mode and with either slit.
HALF_WIDTH = 32


def order_trace(multihole, guess):
    """Step two (``_c2``): trace the centre of every echelle order across the detector.

    The multihole frame is the flat lamp seen through seven pinholes along the
    slit, so each order shows as seven thin tracks about 9 pixels apart. The
    middle track is the centre of the slit, and its path ``x(y)`` is the trace
    of the order. The step has three moves:

    1. **Find the orders in the middle row.** The expected pattern, seven
       holes at each centre of ``guess``, is slid along the row to where it
       covers the most light. All orders move together, so no order can settle
       on a neighbouring hole.
    2. **Follow them up and down.** From the middle row to both ends, row by
       row, the seven holes of each order are measured where the row before
       left them: the flux-weighted centroid of nine pixels, above the lowest
       of them. The seven hold each other in place across a bad pixel or a
       dead patch. Only the centre hole is kept.
    3. **Fit one surface.** The centres of all orders lie on one smooth
       surface ``x(order, y)``: a polynomial in ``1 / order``, to which the
       wavelength on a row is proportional, and in ``y``. It is fitted to all
       the centre holes at once. A faint hole counts less than a bright one,
       and a hole far from the surface for its noise hardly counts at all.

    The trace follows the holes to 0.04 pixels (rms) or better in every order
    of the three modes, typically to 0.01. Only in the darkest corner of
    HIRES-J, orders 131 to 133 below row 200, where a hole gives less than a
    hundredth of its light at the centre of the order, is it up to 0.8 pixels
    off. One table of starting points (``GUESS``) finds the right holes on all
    15 nights of 2023 to 2026 with pinhole frames.

    WARP (``auto_aptrace``) and decanter v1.1.1 (``calib.trace.trace_apertures``)
    match the middle row to a pattern file, follow the holes in steps of ten
    rows and fit five Chebyshev terms to each order alone. The offset of an
    order from WARP's trace of the same frames is below 0.03 pixels. The two
    differ on purpose in two places:

    * Below row 600 in HIRES the image of a pinhole splits into two peaks.
      WARP centres its window on the brighter peak and ends up left of the
      centre of the light, by 0.1 pixels at row 450 and 0.5 pixels at row 100.
    * WARP's HIRES-J pattern file is 0.9 % too short. On the frames of
      2025-08-09 one shift therefore leaves 12 of the 24 orders on a
      neighbouring hole, 9 pixels from the centre of the slit.

    Args:
        multihole: master multihole frame (step one), ``[y, x]`` in ADU.
        guess: ``{order: x}``, where the centre of each order falls in the
            middle row, to within 40 pixels: ``GUESS[mode]`` in this module.
            The orders it names are the orders traced. The surface needs nine
            of them or more.

    Returns:
        ``(trace, order_mask)``: ``trace`` is ``{order: x(y)}``, the centre of
        each order at every row, with ``x`` counted from zero as the image is
        indexed (WARP and IRAF count from one). ``order_mask`` is an image,
        True on every pixel that an order lights: the 65 pixels about each
        trace, and everything beyond the first and the last traced order,
        where orders that are only partly on the detector fall.
    """
    multihole = jnp.asarray(multihole, dtype=jnp.float64)
    orders = sorted(guess)
    order = jnp.asarray(orders, dtype=jnp.float64)
    start = jnp.asarray([guess[m] for m in orders], dtype=jnp.float64)
    x, weight = _follow(multihole, start)
    trace = dict(zip(orders, _surface(order, x, weight), strict=True))
    return trace, _order_mask(trace, multihole.shape[1])


def _order_mask(trace, columns=2048):
    """The pixels that the orders light, from the traces alone. A WARP set has those and no mask."""
    column = jnp.arange(columns)
    first, last = trace[min(trace)], trace[max(trace)]
    mask = (column < first[:, None]) | (column > last[:, None])
    for centre in trace.values():
        mask |= jnp.abs(column - jnp.round(centre)[:, None]) <= HALF_WIDTH
    return mask


def _follow(image, start):
    """Centre hole of each order at every row, ``[order, y]``, and the weight of each."""
    middle = image.shape[0] // 2

    def step(centre, y):
        expected = centre[:, None] + HOLES
        x, flux = _centroid(image[y], expected)
        weight = flux**2 / (flux**2 + BRIGHT**2)
        moved = jnp.sum(weight * (x - expected), axis=1) / (weight.sum(axis=1) + 1e-12)
        return centre + moved, (x[:, 3], weight[:, 3])

    start = _match(image[middle], start)
    _, up = jax.lax.scan(step, start, jnp.arange(middle, image.shape[0]))
    _, down = jax.lax.scan(step, start, jnp.arange(middle - 1, -1, -1))
    x, weight = (jnp.concatenate([d[::-1], u]).T for d, u in zip(down, up, strict=True))
    return x, weight


def _surface(order, x, weight):
    """The polynomial surface through the centres ``x[order, y]``, at every order and row."""
    rows = x.shape[1]
    basis = jnp.einsum(
        "im,jy->myij",
        _polynomials(1 / order, 1 / order[-1], 1 / order[0], DEGREE[0]),
        _polynomials(jnp.arange(rows), 0, rows - 1, DEGREE[1]),
    ).reshape(*x.shape, -1)
    used = weight
    for _ in range(8):
        normal = jnp.einsum("myi,my,myj->ij", basis, used, basis)
        surface = basis @ jnp.linalg.solve(normal, jnp.einsum("myi,my,my->i", basis, used, x))
        used = weight / (1 + weight * ((x - surface) / OUTLIER) ** 2)
    return surface


def _centroid(row, x):
    """Flux-weighted centroid of the nine pixels of ``row`` about each ``x``, and their flux.

    The nine pixels are moved onto the centroid three times. Their flux is
    counted above the lowest of them.
    """
    for _ in range(3):
        pixel = jnp.round(x)[..., None] + jnp.arange(-4, 5)
        inside = (pixel >= 0) & (pixel < row.size)
        value = row[jnp.clip(pixel, 0, row.size - 1).astype(int)]
        floor = jnp.min(jnp.where(inside, value, jnp.inf), axis=-1, keepdims=True)
        light = jnp.where(inside, value - floor, 0.0)
        flux = light.sum(axis=-1)
        seen = flux > 0
        x = jnp.where(seen, jnp.sum(light * pixel, axis=-1) / jnp.where(seen, flux, 1.0), x)
    return x, flux


def _match(row, guess):
    """``guess`` slid along ``row`` to where its hole pattern covers the most light."""
    centre = guess + jnp.arange(-40.0, 41.0)[:, None]
    light = jnp.interp(centre[..., None] + HOLES, jnp.arange(row.size), row, left=0.0, right=0.0)
    return centre[jnp.argmax(light.sum(axis=(1, 2)))]


def _polynomials(t, low, high, degree):
    """Chebyshev polynomials of degree 0 to ``degree`` at ``t``, as ``[degree + 1, t]``."""
    angle = jnp.arccos(jnp.clip((2.0 * t - low - high) / (high - low), -1, 1))
    return jnp.cos(jnp.arange(degree + 1.0)[:, None] * angle)
