"""Calibration step seven: dry flat (``_c7``)."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from jax import lax

from decanter.v2.s6_rectification import rectification

#: A line is told from the smooth spectrum of the lamp by the mean over this many rows.
ROWS = 51
#: Rows where 1 mm of water absorbs more than this (optical depth) are not used to weigh the water.
DEEPEST = 5.0
#: An amount of water smaller than this many of its errors is taken for none.
MIN_SNR = 3.0


def _read_water():
    """The table that comes with decanter: ``{mode: (ln wavelength, absorption of 1 mm)}``."""
    with fits.open(Path(__file__).parents[1] / "data" / "c7_water.fits.gz") as hdus:
        return {
            hdu.name: (
                hdu.header["CRVAL1"] + hdu.header["CDELT1"] * np.arange(hdu.data.size),
                hdu.data.astype(float),
            )
            for hdu in hdus[1:]
        }


#: What 1 mm of water vapour in the air of the dome absorbs (optical depth), by instrument mode,
#: against the logarithm of the vacuum wavelength in Angstrom. Made from the HITRAN lines of H2O.
WATER = _read_water()


def dry_flat(flat, x, y, solution, water):
    """Step seven (``_c7``): take the water lines of the dome's air out of the master flat.

    The flat lamp shines through the air of the dome, and the water vapour in
    it leaves its lines in the flat: those of 0.011 to 0.14 mm of water in 22
    calibration sets, where the air above the telescope holds 0.6 to 10 mm. A
    spectrum divided by such a flat gets a faint inverted copy of every water
    line. The copy stays on its detector rows while the spectrum drifts, and
    pushes the telluric line away from it, all lines by the same share. So it
    moves the zero point of science step nine, and the telluric lines cannot
    tell.

    One number is measured, the amount of water. The spectrum of the lamp along
    each order (the median along the slit) and the absorption of water are both
    taken less their mean over the 51 rows around, which removes the blaze,
    and the amount is the least-squares factor between them over all orders.
    The flat is then divided by what this much water lets through. Nothing else
    in it changes. When the amount is less than three of its errors the flat
    comes back as it is.

    The amount is good to 0.001 mm, and the red and the blue orders agree on it
    to 6 %. On the driest night (0.6 mm) the copies were 5 % of the
    lines and moved the wavelengths by 0.12 km/s through the night against the
    star's own lines. With the dry flat the two stay together to 0.01 km/s. The
    telluric lines alone do not show it: the star pulls some of them on so dry
    a night, the two errors had partly cancelled, and what is left of their
    trend grows from 0.03 to 0.06 km/s.

    In the He I order the deepest line of the lamp is 0.1 to 1 % deep (10835.08
    A), and the depth of He I in 47 transits changes by 0.006 % at most. WARP
    and v1.1.1 divide by the flat with the water lines in it.

    The table of the absorption is exact for 0.03 mm. For the other amounts a
    line comes out right to 6 % in HIRES-Y and to 11 % in HIRES-J and WIDE, but
    for the lines that are black in starlight.

    Args:
        flat: master flat (step four), ``[y, x]``.
        x: ``{order: array}``, the detector column of each strip pixel
            (step five), ``[wavelength, slit]``.
        y: ``{order: array}``, its detector row.
        solution: vacuum wavelength of every strip row in Angstrom,
            ``{order: [row]}`` (step six).
        water: absorption of 1 mm of water, ``WATER[mode]`` in this module:
            logarithm of the wavelength, optical depth.

    Returns:
        ``(flat, amount, error)``: the flat without water lines, for science
        step four, and the water in front of the lamp with its error, in mm.
    """
    strips, _, mask, _ = rectification(flat, flat, flat <= 0, x, y)
    depth = {m: jnp.interp(jnp.log(solution[m]), *water) for m in solution}
    lamp, line = [], []
    for m in solution:
        light = jnp.nanmedian(jnp.where(mask[m], jnp.nan, strips[m]), axis=1)
        good = (light > 0.1 * jnp.nanmax(light)) & (depth[m] < DEEPEST)
        lamp.append(_detail(jnp.log(jnp.where(good, light, 1.0)), good))
        line.append(_detail(depth[m], good))
    lamp, line = jnp.concatenate(lamp), jnp.concatenate(line)
    amount = -jnp.sum(lamp * line) / jnp.sum(line**2)
    # neighbouring rows share detector pixels, so the scatter counts 1.1 times
    scatter = jnp.sqrt(jnp.sum((lamp + amount * line) ** 2) / jnp.sum(line != 0))
    error = 1.1 * scatter / jnp.sqrt(jnp.sum(line**2))
    amount = jnp.where(amount > MIN_SNR * error, amount, 0.0)

    # what the water lets through on the two detector rows that each strip pixel lies between, read
    # at their own wavelengths: down a detector column a strip row is a little less than a pixel
    total, weight = jnp.zeros((2, *flat.shape))
    for m in solution:
        wave, (along, across) = jnp.log(solution[m]), jnp.gradient(y[m])
        apart = along - across * jnp.gradient(1.0 * x[m], axis=0)  # the strip moves with the trace
        pace = jnp.gradient(wave)[:, None] / apart
        below = jnp.floor(y[m])
        for row, share in ((below, below + 1 - y[m]), (below + 1, y[m] - below)):
            through = jnp.exp(-amount * jnp.interp(wave[:, None] + (row - y[m]) * pace, *water))
            on = (row >= 0) & (x[m] >= 0)
            row = jnp.where(on, row, flat.shape[0]).astype(int)  # off the image, where JAX drops it
            total = total.at[row, x[m]].add(share * through)
            weight = weight.at[row, x[m]].add(share)
    lit = weight > 0
    lost = jnp.where(lit, weight, 1.0) / jnp.where(lit, total, 1.0)
    return flat * lost, amount, error


def _detail(values, good):
    """``values`` less their mean over the ``ROWS`` rows around, zero where one of those is not good."""

    def mean(v):
        return lax.reduce_window(v, 0.0, lax.add, (ROWS,), (1,), "SAME") / ROWS

    return jnp.where(mean(1.0 * good) > 1 - 0.5 / ROWS, values - mean(values), 0.0)
