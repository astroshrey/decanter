"""Science step three: scattered light (``_s3``)."""

import jax
import jax.numpy as jnp
import numpy as np

#: The detector is read through 32 channels at once, each with an amplifier of its own for its 64
#: columns.
CHANNELS = 32
#: The offset of a channel is estimated in blocks of this many rows.
BLOCK = 8
#: Power of the slow noise of a channel, times its frequency along the rows, for a read noise of
#: 1 per pixel. Dark frames give 0.9e-3 with 8 reads, on each of 13 nights, and 1.1e-3 with 1 and 2.
SLOW_NOISE = 1e-3
#: The part of a star's light that lands on a pixel 17 columns away in its row. It falls with the
#: distance to the power -1.6. Measured between the orders of a star in WIDE; two in HIRES-Y have
#: 1.0 and 1.3 times this.
HALO = 1e-4


def scattered_light(flux, var, mask, order_mask, margin=2, degree=None, channels=CHANNELS):
    """Step three (``_s3``): subtract the level found between the orders, row by row and channel by channel.

    Hardly any starlight falls between the orders. What is found there is
    light scattered inside the instrument and the offset of the detector, and
    the same amount lies under the orders. In an object minus sky image it has
    three parts:

    * a pedestal of a few ADU (up to 13 on eight nights), the change
      of the background between the two exposures;
    * an offset of each detector row, about 1 ADU from row to row and the same
      along the whole row, inside the orders as well as between them. It is
      read-out noise, and along an order it would look like structure in the
      spectrum;
    * an offset of each read-out channel, 64 columns wide, that wanders by
      about 0.6 ADU along the rows. Every channel has its own. It is noise of
      the amplifiers with a power of 1 / frequency, so it is worst for sums of
      many rows.

    The first two go in one move: the level of a row is the median of its good
    pixels between the orders, and it is subtracted from every pixel of the
    row. No pixel inside an order is read, so it does not matter where on the
    slit the star sits, or whether the image has a negative star at all.

    Then the offset of each channel is estimated from its pixels between the
    orders (``_channel_offsets``) and subtracted, and what is left in a row on
    average. A little of the star's light lands there: 5e-4 of its peak at the
    edge of the order, on one side of a gap from the star and on the other from
    its negative. A channel often sees one side only, so this light is taken
    off first (``_halo``), and the level of each row once more. Nothing here
    takes a side: swapping the pair gives exactly the negative.

    Only pixels with a traced order on both sides are read. The edges of the
    detector are left out, because orders that are not traced put starlight
    there. ``margin`` keeps the wings of the star out. On the apertures WARP
    traces on the flat (65 pixels wide), the default leaves at most 4e-4 of the
    peak of the star in the level: 0.3 ADU in the HIRES-Y test frame (seeing of
    10 pixels), 0.1 ADU in HIRES-J and none in WIDE.

    Nothing smooth is fitted along a row. Once the row levels are removed, a
    polynomial surface fitted to half of the gaps predicts the other half no
    better: over 19 frames of eight nights in HIRES-Y, HIRES-J and WIDE the
    hidden gaps scatter by 0.73 ADU with or without it. Where HIRES-Y has no
    room between the orders a surface would also be extrapolated over half of
    the detector. There, right of column 1300, the channels have no pixels to
    be measured on and keep their own offsets.

    WARP (``pyapscatter``, IRAF ``apscatter``) and decanter v1.1.1
    (``image2d.subtract_apscatter``) fit a smooth surface instead: three
    Legendre terms along each row, then five along each column. Their surface
    is 0.5 ADU too low in every frame, because the row fit rejects high pixels
    at 2 sigma and low pixels at 3; with the same limit on both sides it ends
    at zero. It also cannot follow the rows.

    **What the channels are worth.** Where the star falls, on pixels this step
    never reads, means of 64 rows of dark frames scatter by 0.49 ADU with the
    row levels alone and by 0.42 to 0.44 with the channels. Between two spectra
    at one nod the scatter goes down by 1 % in sums of 10 rows, 1 to 3 % in 30
    and 2 to 6 % in 100: means over all orders of four nights, from 9,200 to
    1,800 ADU per row, in the three modes. No single order gets worse by more
    than 2 sigma. Single rows and narrow lines hardly gain, because their noise
    is that of the photons. Of what is taken off, 0.8 (HIRES) to 0.95 (WIDE)
    was there; the rest is noise of the estimate. The star's own light stays: a
    star without noise comes out as it went in, and four stars in the three
    modes lose or gain less than 1e-4 of their light (means of 64 rows). Without ``_halo`` it would be 0.6e-4 in HIRES-Y, 1.1e-4 in
    HIRES-J and 2.6e-4 in WIDE.

    The variance is passed on as it is. The level of a row is known to
    0.6 ADU in HIRES-Y, 0.5 in HIRES-J and 0.3 in WIDE, and that error is
    shared by the whole row. It comes into the error bars of the final spectra
    as noise that neighbouring rows share (:func:`~decanter.v2.shared_noise`).

    **A frame reduced without a sky frame** needs ``degree=2``. Nothing has
    cancelled the light its star scatters, so after the row levels the pixels
    between the orders still change along the rows: by 2 to 5 ADU from one side
    of the detector to the other for faint stars and by 13 to 19 ADU for a
    bright one. With ``degree`` set, a polynomial surface of that degree in x and in y
    is fitted to the pixels between the orders and removed as well, and the row
    levels are taken again. Gaps hidden from the fit then scatter by 0.4 to
    0.7 ADU for faint stars, no more than in the object minus sky frame of the
    same pair, and by 1.3 to 1.8 ADU for the bright one, a quarter more. In each row
    the surface is held constant beyond the first and the last gap.

    What no setting removes from such a frame is the background that comes
    through the slit, sky and thermal light: 2 to 12 ADU on dark nights and 30
    to 180 ADU under a bright sky or beside a bright star. It is not seen
    between the orders. Step eight measures it inside the slit, away from the
    star, with ``background=True``.

    Args:
        flux: sky-subtracted image, ``[y, x]`` in ADU (step one).
        var: its variance, ADU squared.
        mask: True on a bad pixel (step two). Bad pixels are not read.
        order_mask: True on every pixel inside a traced order (calibration
            step two), over the whole width the flat lights.
        margin: pixels left out on each side of an order, a Python integer.
        degree: None for an object minus sky frame. For a frame reduced
            without a sky frame, the degree of the surface, a Python integer;
            2 is the tested value.
        channels: number of read-out channels, side by side along a row, a
            Python integer. None leaves their offsets in. That is for the lamps
            and for a frame without a sky frame, where a bright star scatters
            more light between the orders than the channels drift.

    Returns:
        ``(flux, var, mask)``: the image with the level of each row and
        channel removed, and the variance and the mask as they came in. A row
        with no good pixel between two orders keeps its level.
    """
    # the orders, grown by ``margin`` pixels to the left and to the right
    grow = (1, 2 * margin + 1)
    orders = jax.lax.reduce_window(order_mask, False, jax.lax.bitwise_or, grow, (1, 1), "SAME")
    order_to_the_left = jnp.cumsum(orders, axis=1) > 0
    order_to_the_right = jnp.cumsum(orders[:, ::-1], axis=1)[:, ::-1] > 0
    between = order_to_the_left & order_to_the_right & ~orders & ~mask
    flux = _minus_row_levels(flux, between)
    if degree is not None:
        fitted = between & (flux**2 < 25.0 * var)  # not the pixels 5 sigma from the row level
        flux = _minus_row_levels(flux - _surface(flux, fitted, degree), between)
    if channels is not None:
        # the light of the orders that lands between them would pass for an offset
        halo = _halo(jnp.where(order_mask & ~mask, flux, 0.0))
        flux = _minus_row_levels(jnp.where(orders, flux, flux - halo), between)
        clean = between & (flux**2 < 25.0 * var)
        flux = flux - _channel_offsets(flux, var, clean, channels)
        flux = _minus_row_levels(flux, clean, jnp.nanmean)  # with less noise than the median
    return flux, var, mask


def _minus_row_levels(flux, between, average=jnp.nanmedian):
    """``flux`` minus, in each row, the ``average`` of its pixels ``between`` the orders."""
    measured = between.any(axis=1, keepdims=True)
    # a row with nothing to read takes the average of all its pixels, which is then not used
    level = average(jnp.where(between | ~measured, flux, jnp.nan), axis=1, keepdims=True)
    return flux - jnp.where(measured, level, 0.0)


def _halo(light):
    """What the ``light`` of each pixel sends to the others in its row, 10 columns away or more."""
    column = jnp.arange(light.shape[1])
    distance = abs(column[:, None] - column)
    return light @ jnp.where(distance < 10, 0.0, HALO * (jnp.maximum(distance, 10) / 17.0) ** -1.6)


def _channel_offsets(flux, var, clean, channels):
    """The slow offset of each read-out channel, as an image: the best linear estimate from ``clean``.

    The pixels of a channel are averaged over blocks of ``BLOCK`` rows. How far a block may differ
    from the next is known, because the noise of the channels is: 1 / frequency along the rows,
    in proportion to the read noise. The estimate weighs this against the noise of the averages
    (Wiener's filter, or kriging). So a channel with many pixels between the orders is followed
    closely, one with few of them is smoothed over hundreds of rows, and one with none stays as it is.
    """
    rows, columns = flux.shape
    blocks = (rows // BLOCK, BLOCK, channels, columns // channels)

    def add(image):  # over the clean pixels: [block, channel]
        return jnp.where(clean, image, 0.0).reshape(blocks).sum(axis=(1, 3))

    count = add(1.0)
    average, noise = add(flux) / jnp.maximum(count, 1), add(var) / jnp.maximum(count, 1) ** 2
    noise = jnp.where(count > 0, noise, 1e12)
    # the smallest variance is that of a pixel without light: the read noise of both frames
    slow = SLOW_NOISE * jnp.min(var, where=clean, initial=1e12) * _covariance(rows // BLOCK)

    def estimate(average, noise):  # of one channel
        return slow @ jnp.linalg.solve(slow + jnp.diag(noise), average)

    offset = jax.vmap(estimate, in_axes=1, out_axes=1)(average, noise)
    return jnp.repeat(jnp.repeat(offset, BLOCK, axis=0), columns // channels, axis=1)


def _covariance(blocks):
    """Covariance of the averages over ``BLOCK`` rows of noise with the power 1 / frequency, ``[block, block]``."""
    rows = blocks * BLOCK
    frequency = (np.arange(rows) + 0.5) / (2 * rows)  # cycles per row
    power = np.sinc(BLOCK * frequency) ** 2 / frequency
    block = np.arange(blocks)
    by_distance = (np.cos(2 * np.pi * BLOCK * block[:, None] * frequency) * power).sum(1) / rows
    return by_distance[abs(block[:, None] - block)]


def _surface(flux, fitted, degree):
    """Least-squares polynomial of ``degree`` in x and in y through ``flux`` on ``fitted``.

    In each row it is held constant beyond the first and the last fitted pixel.
    """
    rows, columns = flux.shape
    x = jnp.linspace(-1.0, 1.0, columns)
    powers_x = jnp.vander(x, degree + 1, increasing=True)  # [x, i]
    powers_y = jnp.vander(jnp.linspace(-1.0, 1.0, rows), degree + 1, increasing=True)  # [y, j]
    in_rows = jnp.einsum("yx,xi,xk->yik", fitted, powers_x, powers_x)
    normal = jnp.einsum("yik,yj,yl->ijkl", in_rows, powers_y, powers_y)
    right = jnp.einsum("yx,xi,yj->ij", jnp.where(fitted, flux, 0.0), powers_x, powers_y)
    size = (degree + 1) ** 2
    terms = jnp.linalg.solve(normal.reshape(size, size), right.ravel())
    in_x = powers_y @ terms.reshape(degree + 1, degree + 1).T  # [y, i]: each row's terms in x
    first = x[jnp.argmax(fitted, axis=1)]
    last = x[columns - 1 - jnp.argmax(fitted[:, ::-1], axis=1)]
    held = jnp.clip(x[None, :], first[:, None], last[:, None])
    return sum(in_x[:, i, None] * held**i for i in range(degree + 1))
