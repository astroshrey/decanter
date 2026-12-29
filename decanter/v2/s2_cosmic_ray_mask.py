"""Science step two: cosmic ray mask (``_s2``)."""

import jax.numpy as jnp

from decanter.v2.s4_flat_field import MIN_FLAT

#: Neighbours of a pixel along the dispersion, as (dy, dx): 4 rows either side.
ALONG_DISPERSION = tuple((d, 0) for d in (-4, -3, -2, -1, 1, 2, 3, 4))
#: Neighbours along the slit, as (dy, dx): 2 pixels either side on the image
#: diagonal. A spectral line climbs 0.8 to 1.6 rows per column in HIRES and 0.57
#: to 0.75 in WIDE, and the diagonal is close enough to both.
ALONG_SLIT = tuple((d, d) for d in (-2, -1, 1, 2))
#: The pixel itself and the ones in the rows below and above.
NEXT_ROWS = ((-1, 0), (0, 0), (1, 0))


def cosmic_ray_mask(flux, var, mask, bad_pixel_map, flat, threshold=6.0, flux_error=0.03):
    """Step two (``_s2``): flag cosmic-ray hits and add them and the static bad pixels to the mask.

    A hit is a pixel that stands out from its neighbours. Two things make
    neighbours differ without a hit: the star, which varies slowly along the
    dispersion, and spectral lines, which run along the slit. So each pixel is
    compared with the median of its neighbours in one direction, and what is
    left with the median of its neighbours in the other::

        star  = median of the 8 neighbours along the dispersion
        left  = (image - star) / sigma
        lines = median of left over the 4 neighbours along the slit
        hit   = |left - lines| > threshold + margin

    ``margin`` is half of the largest ``|lines|`` of the pixel and of the
    pixels directly above and below it. ``image`` is the flux divided by the
    response of each pixel relative to its neighbours, which the flat gives,
    and ``sigma`` is the noise of a pixel::

        response = flat / (median of flat along the dispersion)
        sigma**2 = (median of var) / response**2 + (flux_error * star)**2

    with the larger of the medians of ``var`` along the dispersion and along
    the slit. All of this is done twice. The second time the medians are taken
    with each hit of the first replaced by ``star + sigma * lines``, so that a
    hit several pixels across is flagged whole and does not spoil the medians
    of the pixels around it.

    What each part is for:

    * ``left`` is in units of the noise because a sky line has the same height
      all along the slit and a stellar line the same depth as a fraction of the
      star. In units of the noise both are nearly constant along the slit.
    * ``margin`` is there for the cores and edges of deep lines on a narrow
      star, where ``lines`` is least exact. Without it they are flagged when
      the star is narrower than about 3.5 pixels.
    * The image is not flat-fielded yet. Without the response, pixels that
      differ from their neighbours are flagged on a bright star in every frame.
      Where the flat is below 0.05 (step four masks those pixels) the response
      is not known and is set to 1.
    * ``flux_error`` adds a fraction of the star to the noise, because on a
      bright star ``star`` is not exact: the flat has noise and the trace is
      tilted. On the ridge of a star of 10,000 ADU a hit of a quarter of the
      flux is found and one of a tenth is not. On a faint star only the photon
      and read noise count.

    Nothing is known here about where the orders are or which nod the star is
    at. A hit in the sky frame (negative) is found like one in the object frame
    (positive), and a swapped pair gives the same mask. A bright hit is not
    grown: the pixels around it are flagged only when they stand out
    themselves. Defects of the detector that the static map does not have are
    flagged too, in the frames in which they stand out. On a bright star they
    are half of the flags.

    Limits: a track is flagged whole when it is up to 4 pixels long in one
    column (5 when it is bright, with a pixel or two too many at its ends) and
    up to 2 pixels long exactly along the slit. A longer one looks like the
    star or like a spectral line. Of 9,500 hits in 16 frames, 5 were longer
    than 4 pixels in one column. A bright star is flagged in the first and
    last two rows that have light, where the detector's unlit edge begins.

    WARP (``cosmicRayMask``) and decanter v1.1.1 (``image2d.cr_mask``) use the
    same two directions, with medians of 5 pixels, on the two raw frames, and
    a threshold of 10. They flag nothing above row 1900 and about half of each
    track along the dispersion.

    Args:
        flux: sky-subtracted image (step one), ``[y, x]`` in ADU.
        var: its variance, ADU squared.
        mask: True on a bad pixel (step one).
        bad_pixel_map: static bad pixels of the calibration set (calibration
            step three), True or non-zero on a bad pixel.
        flat: master flat (calibration step four), zero between the orders.
        threshold: how far a hit stands out, in units of the noise.
        flux_error: error of ``star`` as a fraction of the flux.

    Returns:
        ``(flux, var, mask)``: the image and its variance unchanged, and the
        input mask with the static bad pixels and the hits added.
    """
    flux = jnp.asarray(flux, dtype=jnp.float64)
    response = _response(flat)
    image = flux / response
    noise = jnp.maximum(_median(var, ALONG_DISPERSION), _median(var, ALONG_SLIT)) / response**2
    clean = image
    for _ in range(2):
        star = _median(clean, ALONG_DISPERSION)
        sigma = jnp.sqrt(noise + (flux_error * star) ** 2)
        lines = _median((clean - star) / sigma, ALONG_SLIT)
        margin = 0.5 * _neighbours(jnp.abs(lines), NEXT_ROWS).max(axis=-1)
        hit = jnp.abs((image - star) / sigma - lines) > threshold + margin
        clean = jnp.where(hit, star + sigma * lines, image)
    return flux, var, mask | (jnp.asarray(bad_pixel_map) != 0) | hit


def _response(flat):
    """Response of each pixel relative to its neighbours along the dispersion; 1 where the flat is dark."""
    flat = jnp.asarray(flat, dtype=jnp.float64)
    # with the pixel itself: at the edge of an order half of its neighbours are dark
    smooth = _median(flat, (*ALONG_DISPERSION, (0, 0)))
    lit = (flat >= MIN_FLAT) & (smooth > 0)
    return jnp.where(lit, flat / jnp.where(lit, smooth, 1.0), 1.0)


def _median(image, offsets):
    """Median of the pixels at the ``(dy, dx)`` offsets from each pixel."""
    return jnp.median(_neighbours(image, offsets), axis=-1)


def _neighbours(image, offsets, mode="edge", **padding):
    """The pixels at the ``(dy, dx)`` offsets from each pixel, on a new last axis.

    Past its edges the image goes on as ``jnp.pad`` makes it with ``mode`` and
    ``padding``. By default the edge pixels are repeated outwards.
    """
    image = jnp.asarray(image, dtype=jnp.float64)
    reach = max(abs(d) for offset in offsets for d in offset)
    padded = jnp.pad(image, reach, mode=mode, **padding)
    ny, nx = image.shape
    return jnp.stack([padded[reach + dy : reach + dy + ny, reach + dx : reach + dx + nx] for dy, dx in offsets], axis=-1)
