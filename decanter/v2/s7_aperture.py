"""Science step seven: aperture (``_s7``)."""

import jax
import jax.numpy as jnp

#: Half-length of the slit: pixels read on each side of the trace.
SLIT = 30
#: Pieces the order is cut into, each with its own slit profile and star centre.
PIECES = 16
#: Degree of the polynomial drawn through the centres.
DEGREE = 4
#: Pixels on each side of the star that the Gaussian fit reads.
HALF_WINDOW = 12
#: How far the star may drift from its mean place along the order, in pixels.
REACH = 6
#: A piece whose centre is farther than this from the curve, in pixels, loses its weight.
TOLERANCE = 0.1
#: Gauss-Newton steps of the fit.
ITERATIONS = 20


def aperture(flux, mask, trace):
    """Step seven (``_s7``): find where the star sits along the slit, on every row of one order.

    Replaces WARP ``centersearch_fortrans`` with its frame aperture, and v1.1.1
    ``extract.aperture_solve``.

    The trace is the path of the slit centre through the rectified order. The
    star sits beside it, about 19 pixels to the left at nod position A and 15
    pixels to the right at B, and does not run parallel to it: along an order
    the distance changes by 1 to 5 pixels in HIRES and by up to 2 in WIDE. This
    step measures the distance on every row, and step eight centres its window
    and its stellar profile there.

    1. The order is cut into 16 pieces along the dispersion. In each piece
       every row is read along the slit at whole pixels from the trace, and
       the median of the rows is the slit profile of the piece.
    2. The star is the highest peak in the profile of the whole order. In each
       piece a Gaussian on a flat background is fitted to it, over 12 pixels
       on each side.
    3. A polynomial of degree 4 along the order goes through the fitted
       centres, and its value on each row is the result. Pieces that saw
       little of the star are left out: ends of the order that lie off the
       detector, and deep telluric bands. A piece that disagrees with the
       curve through the others loses its weight, so that a ghost or a
       cluster of bad pixels in one place does not move the rest. Beyond the
       pieces used the centre stays constant.

    The star is the brightest positive image in the slit. In an object minus
    sky image the star of the sky frame is negative, so the step does not need
    ``NODPOS``. It finds a star up to 30 pixels from the trace, with or without
    a sky frame.

    WARP gives one centre per order, from a fit to all its rows stacked along
    the trace, and one window per frame: the median centre of the orders plus
    and minus the median FWHM. Its own search, run along the path found here
    instead of the trace, finds the star at zero: to 0.04 pixels in every
    order of the test frames, and to 0.08 in the He I order on 538 frames of
    four nights. On made-up orders with a known star the centre is right to
    0.01 pixels rms, and to 0.04 for a star of only 300 ADU per row.

    **An image without a star** still gives a finite centre: the place of the
    highest bump left in the slit, a number between -36 and 36 that means
    nothing. This happens when the star was lost, and when the sky frame was
    taken at the same nod position as the object, because the star is then
    subtracted from itself. The centre does not show it. The spectrum of step
    eight does: in every order it is close to zero or negative, at most a
    fifth of the light of a normal frame. Pairs of the second kind can be told
    beforehand by the same ``NODPOS`` letter in both headers. An order without
    a single good pixel gives -30 on every row.

    Args:
        flux: rectified order, ``[wavelength, slit]`` in ADU (step six).
        mask: True on a pixel that is not a measurement. Masked pixels are not
            read.
        trace: column of the slit centre on every row, fractional and counted
            from zero (calibration step five).

    Returns:
        ``center``: the position of the star along the slit relative to the
        trace, in pixels, one value per row. The star is at column ``trace +
        center``. It is smooth along the order and finite on every row,
        including rows off the detector.
    """
    rows, columns = flux.shape
    offset = jnp.arange(-SLIT, SLIT + 1.0)  # pixels along the slit from the trace

    # the median slit profile of each piece of the order
    at = jnp.asarray(trace)[:, None] + offset
    read = jax.vmap(lambda row, x: jnp.interp(x, jnp.arange(columns), row, left=0.0, right=0.0))
    good = ~jnp.asarray(mask, bool) & jnp.isfinite(flux)
    seen = read(1.0 * good, at) == 1
    slit = jnp.where(seen, read(jnp.where(good, flux, 0.0), at), jnp.nan)
    size = rows // PIECES
    slit, seen = (a[: PIECES * size].reshape(PIECES, size, offset.size) for a in (slit, seen))
    profile = jnp.nanmedian(slit, axis=1)

    # the star, to the pixel: the peak of the slit profile of the whole order
    order = jnp.nan_to_num(jnp.nanmedian(profile, axis=0))
    star = offset[jnp.argmax(jnp.convolve(order, jnp.ones(5) / 5, mode="same"))]

    # a Gaussian on a flat background, fitted to the star in each piece
    weight = seen.mean(axis=1) * (jnp.abs(offset - star) <= HALF_WINDOW)
    center, precision = _fit_pieces(jnp.nan_to_num(profile), weight, offset, star)

    # a polynomial along the order through the centres of the pieces that saw the star well
    along = jnp.linspace(-1, 1, rows)
    place = along[: PIECES * size].reshape(PIECES, size)
    place = jnp.average(place, axis=1, weights=seen.mean(axis=2) + 1e-30)  # middle of the rows seen
    used = precision > 0.1 * jnp.quantile(precision, 0.75)
    miss = 0.0  # distance of the centres from the curve
    for _ in range(10):  # the weights are never zero, so there is a curve for any input
        weight = jnp.where(used, 1 / jnp.hypot(1.0, miss / TOLERANCE), 1e-9)
        curve = jnp.polyfit(place, center - star, DEGREE, w=weight)
        miss = center - star - jnp.polyval(curve, place)
    first = jnp.min(place, where=used, initial=1.0) - 1 / PIECES
    last = jnp.max(place, where=used, initial=-1.0) + 1 / PIECES
    drift = jnp.polyval(curve, jnp.clip(along, first, last))
    return star + jnp.clip(drift, -REACH, REACH)


def _fit(profile, weight, offset, star):
    """Centre of the star in one slit profile by least squares, and the precision of that centre."""

    def residual(theta):
        center, sigma, peak, background = theta
        gaussian = jnp.exp(-0.5 * ((offset - center) / sigma) ** 2)
        return jnp.sqrt(weight) * (peak * gaussian + background - profile)

    def normal(theta):  # the tiny diagonal is for a piece that saw nothing
        jacobian = jax.jacfwd(residual)(theta)
        return jacobian.T @ jacobian + 1e-12 * jnp.eye(4), jacobian.T @ residual(theta)

    def step(_, theta):
        change = jnp.linalg.solve(*normal(theta))
        return jnp.clip(theta - jnp.clip(change, -largest, largest), low, high)

    low = jnp.array([star - REACH, 0.6, -jnp.inf, -jnp.inf])
    high = jnp.array([star + REACH, 9.0, jnp.inf, jnp.inf])
    largest = jnp.array([1.0, 1.0, jnp.inf, jnp.inf])  # one pixel a step, to stay on this star
    theta = jax.lax.fori_loop(0, ITERATIONS, step, jnp.array([star, 2.5, 0.0, 0.0]))
    return theta[0], weight.any() / jnp.linalg.inv(normal(theta)[0])[0, 0]


_fit_pieces = jax.jit(jax.vmap(_fit, in_axes=(0, 0, None, None)))
