"""Calibration step three: bad pixel map (``_c3``)."""

import jax.numpy as jnp

from decanter.v2.s2_cosmic_ray_mask import _neighbours
from decanter.v2.s4_flat_field import MIN_FLAT

#: Width of the frame of reference pixels around the detector, which see no light.
BORDER = 4
#: A pixel's neighbours along the dispersion, as (dy, dx): 8 rows either side.
NEAR = tuple((d, 0) for d in range(-8, 9))
#: Neighbours along the dispersion 6 rows apart, out to 48 rows either side:
#: more rows than any dead patch of the detector is tall.
FAR = tuple((6 * d, 0) for d in range(-8, 9))
#: Neighbours along the slit, as (dy, dx): 4 pixels either side. The slit, and
#: so every line in the lamp's spectrum, rises by 1.1 rows per pixel in HIRES-Y
#: and HIRES-J and by 0.65 in WIDE. A slope of 0.8 is close enough to both.
ALONG_SLIT = tuple((round(0.8 * d), d) for d in range(-4, 5))
#: The eight pixels around a pixel, as (dy, dx).
AROUND = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
#: Rows and columns of a patch of scratches, where many pixels side by side respond oddly.
SCRATCHES = slice(530, 830), slice(80, 420)


def bad_pixel_map(flat_on, flat_off, scatter, threshold=8.0, tolerance=0.15, dead=0.1, noisy=6.0):
    """Step three (``_c3``): flag the pixels of the detector that cannot be trusted.

    A pixel is compared with its neighbours along the dispersion, the 17
    pixels of its own column around it, because that is the direction in
    which the flat lamp lights the detector evenly. There are four tests, and
    a pixel that fails any one of them is bad::

        dark = flat_off - median of flat_off over its neighbours
        sigma = robust scatter of dark over the detector
        hot:      |dark| > threshold * sigma

        lamp = flat_on - flat_off
        dead:     lamp < dead * (median of lamp out to 48 rows) - threshold * sigma

        noisy:    scatter > noisy * (median of scatter over the detector)

        near = median of lamp over its neighbours, plus the median along the
               slit of what that leaves (a line in the lamp's spectrum)
        around = how many of the eight pixels around it are bad
        deviant:  |lamp - near| > tolerance * |near| / (1 + around) + threshold * sigma

    * **Hot.** With the lamp off the pixel reads above or below its
      neighbours. In a nod pair this cancels. In a frame reduced without a sky
      frame it does not.
    * **Dead.** The pixel sees less than a tenth of the light around it. This
      test covers the inside of a dead patch, where the near neighbours are
      dead as well. The patches on this detector are up to 25 rows tall. With
      a higher limit the bottom of a narrow gap between two orders is dead too.
    * **Noisy.** The pixel changes from one lamp-off frame to the next. It
      looks ordinary in the master frames, and neither a nod pair nor the flat
      removes the change. The pixels flagged scatter by 16 ADU in a 300 s
      science frame, where 4 ADU is normal.
    * **Deviant.** The response of the pixel is more than ``tolerance`` away
      from that of its neighbours, which is too far for the flat to correct.
      On a bright star, with flats of the same night, the typical error left by
      the flat is 1 % for an ordinary pixel and 6 % for one beyond this limit.
      On a fainter one it is 2 % and 12 %. The limit is half as high
      beside one bad pixel and a third as high beside two, because damage
      spreads. Under five stars a pixel whose response is 5 to 15 % off is
      wrong by 1.4 to 4 times its noise with two bad pixels beside it, and by
      0.5 to 1.4 times on its own.

    The limits are close to where a flag begins to pay. It costs a star 1.6
    rows of one column in rectification, so it pays when the pixel is wrong by
    more than about 1.3 times its noise. Under four stars of 400 to 8,000 ADU
    that is so from a response 12 % off. Hot and noisy pixels near their
    limits make no difference either way.

    One patch is different. Scratches run through rows 530 to 830 of columns
    80 to 420, and a star that crosses them has up to half of its light on
    pixels of odd response. A row that loses them all is worse off than one
    that keeps them: the spectra of five stars, in all three modes, then scatter
    3 to 8 % more from frame to frame, and A over B is no better. So the limit
    is three times as high there, 45 %, whatever is around.

    The four outermost rows and columns on every side are reference pixels,
    which see no light, and are always bad. Nothing is known here about where
    the orders are: the rest of the detector is treated alike, lit or not.

    Two kinds of bad pixel do not show in the flats. Science step two flags
    them in the frames where they stand out:

    * pixels that jump by a few tens of ADU. The 8.5 ADU of noise in a single
      lamp-off read hide that, and a science frame of 8 reads shows it;
    * pairs of neighbours that are shorted together, a few dozen of them. Each
      reads the mean of the two. Under the even lamp that looks right, and on
      the side of a star's profile it is 20 to 60 % wrong.

    WARP makes two maps and adds them (``badpixmask_flatoff`` and
    ``badpixmask_flaton``), and decanter v1.1.1 reads the result from the
    calibration set. WARP flags a pixel 8 to 11 ``sigma`` off in the lamp-off
    frame, or outside 0.5 to 1.5 of a polynomial fitted along its order in the
    lamp-on frame. It has no test for noisy pixels, and where the lamp is faint
    its fit fails and it flags whole stretches of an order.

    A published calibration set has WARP's map and no lamp frames. Its flat
    shows the deviant pixels that WARP lets through, nine in ten of those that
    the lamp frames show. :func:`~decanter.v2.calibrate` adds them to WARP's
    map.

    Args:
        flat_on: master frame with the flat lamp on (step one), ``[y, x]`` in
            ADU.
        flat_off: master frame with the flat lamp off (step one), at the same
            exposure time.
        scatter: how much each pixel changes between the lamp-off frames (the
            ``scatter`` of step one for ``flat_off``), ``[y, x]``.
        threshold: how far a pixel stands out, in units of ``sigma``.
        tolerance: largest departure from the neighbours' response that is
            still trusted in a pixel with no bad ones around it, as a fraction.
        dead: fraction of the light around it below which a pixel is dead.
        noisy: scatter, in units of the usual one, above which a pixel is
            noisy.

    Returns:
        ``mask``: True on a bad pixel, ``[y, x]``.
    """
    seen = slice(BORDER, -BORDER)
    flat_on = jnp.asarray(flat_on, dtype=jnp.float64)[seen, seen]
    flat_off = jnp.asarray(flat_off, dtype=jnp.float64)[seen, seen]
    mask = ~(jnp.isfinite(flat_on) & jnp.isfinite(flat_off))
    flat_on, flat_off = jnp.where(mask, 0.0, flat_on), jnp.where(mask, 0.0, flat_off)

    dark = flat_off - _median(flat_off, NEAR)
    sigma = 1.4826 * jnp.median(jnp.abs(dark))
    mask |= jnp.abs(dark) > threshold * sigma

    lamp = flat_on - flat_off
    mask |= lamp < dead * _median(lamp, FAR) - threshold * sigma

    scatter = jnp.asarray(scatter, dtype=jnp.float64)[seen, seen]
    mask |= scatter > noisy * jnp.median(scatter)

    mask = _with_deviant(mask, lamp, tolerance, threshold * sigma)
    return jnp.pad(mask, BORDER, constant_values=True)


def _completed(warp_map, flat, tolerance=0.15):
    """WARP's map of a published calibration set, with the deviant pixels that the lit part of its ``flat`` shows."""
    seen = slice(BORDER, -BORDER)
    noise = jnp.where(flat < MIN_FLAT, jnp.inf, 0.0)
    mask = _with_deviant(warp_map[seen, seen], flat[seen, seen], tolerance, noise[seen, seen])
    return jnp.pad(mask, BORDER, constant_values=True)


def _with_deviant(mask, lamp, tolerance, noise):
    """The bad pixels of ``mask`` and the deviant ones, in an evenly lit image without the border of the detector."""
    near = _median(lamp, NEAR)
    near = near + _median(lamp - near, ALONG_SLIT)
    off, limit = jnp.abs(lamp - near) - noise, tolerance * jnp.abs(near)

    rows, columns = (slice(part.start - BORDER, part.stop - BORDER) for part in SCRATCHES)
    limit = limit.at[rows, columns].multiply(3)
    mask = mask | (off > limit)
    around = _neighbours(mask, AROUND, mode="constant").sum(axis=-1).at[rows, columns].set(0)
    return mask | (off > limit / (1 + around))


def _median(image, neighbours):
    """Median of each pixel's neighbours, given as (dy, dx) offsets.

    The image is continued past its edges with the slope it has there, so
    that the tilted edge of an order is no step at the edge of the detector.
    """
    return jnp.median(_neighbours(image, neighbours, mode="reflect", reflect_type="odd"), axis=-1)
