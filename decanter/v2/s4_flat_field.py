"""Science step four: flat field (``_s4``)."""

import jax.numpy as jnp

#: Flat value below which a pixel is not divided: the flat there is mostly noise.
MIN_FLAT = 0.05


def flat_field(flux, var, mask, flat, min_flat=MIN_FLAT):
    """Step four (``_s4``): divide by the master flat.

    Replaces WARP ``flatfielding`` and v1.1.1 ``image2d.flatfield_divide``.

    Each pixel is divided by the flat and its variance by the flat squared, so
    a pixel's signal to noise does not change. Where the flat is below
    ``min_flat`` (or zero, negative or not a number) nothing is divided: the
    pixel is masked and its flux and variance are set to zero. WARP and v1.1.1
    divide every pixel with a non-zero flat and carry no variance or mask, so
    a pixel with a flat of 1e-6 comes out a million times too large and
    unmarked. This is the only difference from them: where the flat is at
    least ``min_flat`` the flux is theirs.

    At the default ``min_flat`` of 0.05 the noise of the WARP flat itself is
    1.2 to 1.8 % per pixel, about as large as the pixel-to-pixel response it
    corrects (1.7 to 1.8 %). Lower down the flat adds more noise than it
    removes, and the division multiplies any defect by more than 20. The WARP
    flat carries the blaze, so its pixels below 0.05 are the ends of the orders
    and the faint edge orders: of the star pixels in the widest range step ten
    keeps (FSR 1.30), none in HIRES-Y, 2.9 % in HIRES-J and 1.5 % in WIDE.

    Args:
        flux: image to correct, ``[y, x]`` in ADU (step three, or the raw sky
            frame).
        var: its variance, ADU squared.
        mask: True on a bad pixel (step two).
        flat: master flat (calibration step four), zero between the orders.
        min_flat: smallest flat value that is divided by.

    Returns:
        ``(flux, var, mask)``: the flat-fielded image, its variance and the
        input mask with the pixels of low flat added.
    """
    low = ~(flat >= min_flat)
    safe = jnp.where(low, 1.0, flat)
    return jnp.where(low, 0.0, flux / safe), jnp.where(low, 0.0, var / safe**2), mask | low
