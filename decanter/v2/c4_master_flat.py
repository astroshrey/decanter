"""Calibration step four: master flat (``_c4``)."""

import jax
import jax.numpy as jnp

from decanter.v2.s3_scattered_light import scattered_light


def master_flat(flat_on, flat_off, mask, order_mask):
    """Step four (``_c4``): measure what each pixel records when the slit is evenly lit.

    The flat lamp fills the slit with a smooth spectrum. What a pixel records
    of it depends on three things. A science image has to be divided by all
    three, so the flat keeps them together:

    * **the pixel's own response**, which differs by 1.8 % from pixel to pixel;
    * **the blaze**, which makes the middle of an order 15 times brighter than
      its ends. A wavelength falls 40 rows apart at the two nod positions, so
      without the blaze in the flat the two would not agree;
    * **the slit**, which passes 0.6 % (rms) more or less light from place to
      place, in the same pattern in every order, mode and year.

    Four things are taken out:

    1. **Dark current and thermal light**, with the lamp-off frame.
    2. **Scattered light**, which science step three (``scattered_light``)
       finds between the orders: 1 to 4 % of the light in the middle of an
       order, up to a quarter near its ends. It is taken out as a share of the
       light, over 17 rows, and not as counts, because it goes through the
       pixel response like the rest: the pixels between the orders show 0.8 of
       theirs in it.
    3. **Pixels that the slit does not light.** A pixel with less than half
       the light of the brightest pixel within 6 pixels on its row is beyond
       the edge of the slit, or dead, and is set to zero. So are the bad
       pixels of step three and the gaps between the orders. Science step four
       flags every zero.
    4. **Half of the fall at the ends of the slit.** The camera blurs the sharp
       ends of the slit, and the lamp fades out over the last 3 to 4 pixels.
       Starlight fades less there: a star falls off so fast to its sides that
       most of its light near the end is blurred in from nearer its centre,
       from inside the slit. On seven stars in the three modes it fades as the
       square root of the lamp's light, to about 10 %, so that is what the flat
       keeps. Divided by the whole fall, a star 6 pixels from the end
       came out up to 1.8 times too bright in the last pixels, and 1 % too
       bright in all.

    WARP (``Warp_calib.py``) builds its flat from the same four inputs. On the
    same master frames the pixel responses of the two flats agree to 0.03 to
    0.11 % per pixel. Three differences are on purpose:

    * WARP subtracts the scattered light as counts. That leaves too much pixel
      response in its flat, by 4 % of the response in the middle of a HIRES-Y
      order and by a third where the flat is 0.06.
    * WARP keeps the whole fall at the ends of the slit. ``decanter.calibrate``
      takes half of it out of a published WARP flat too.
    * WARP fills bad pixels in from their neighbours, and ends the slit 28
      pixels from the trace whatever light falls there.

    decanter v1.1.1 makes no flat, it reads WARP's.

    What the flat does not correct:

    * **The detector changes.** The response of a pixel moves by 0.1 % from
      one night to the next, by 0.2 to 0.4 % within a run and by 0.6 to 0.7 %
      from run to run. Every run needs its own flat.
    * **Starlight shows less of the pixel response than the lamp**: half of it
      at 150 ADU, 0.7 to 0.8 at 1,000 and 0.95 at 5,000. The lamp does the
      same in its first frames after dark, and stops within about ten, as
      traps in the detector fill up. A faint star is corrected too much, by up
      to 0.9 % per pixel. This is a known limit and is left as it is: on the
      three nights tried it moves the He I depth by at most 0.02 %, against
      errors of 0.1 to 0.2 %. The share also changes through a night, on one
      star from 0.5 to 0.8, so a factor that goes by the signal level would
      remove only part of it.
    * **The pattern of the slit** is right for the sky, which fills the slit as
      the lamp does. A star stays at one place on the slit, so its spectrum is
      divided by nearly the same factor all along an order.
    * **The sky at the ends of the slit** falls like the lamp and comes out too
      faint there. Only the spectrum of the sky under a star near the end shows
      it: 6 % too faint for a star 6 pixels from the end, 0.3 % for one further in.
      Its wavelengths do not move.

    Args:
        flat_on: master frame with the flat lamp on (step one), ``[y, x]`` in
            ADU.
        flat_off: master frame with the flat lamp off (step one), same exposure
            time.
        mask: True on a bad pixel (step three). Bad pixels are not read.
        order_mask: True on every pixel that an order lights (step two).

    Returns:
        ``flat``: the master flat, ``[y, x]``. It is 1 where the lamp gives
        10,000 ADU, as in WARP, so that a flat-fielded image has WARP's level,
        and zero on every pixel that cannot be used.
    """
    lamp = jnp.where(mask, 0.0, jnp.maximum(flat_on - flat_off, 0.0))
    # with an infinite variance every pixel between the orders is fitted
    direct, _, _ = scattered_light(lamp, jnp.inf, mask, order_mask, degree=4, channels=None)
    brightest = _near(direct, jax.lax.max, -jnp.inf, (1, 13))
    lit = order_mask & ~mask & (direct > 0.5 * brightest)
    lamp, direct = jnp.where(lit, lamp, 0.0), jnp.where(lit, direct, 0.0)
    # the share of the light that came straight from the slit
    total = _near(lamp, jax.lax.add, 0.0, (17, 1))
    share = _near(direct, jax.lax.add, 0.0, (17, 1)) / jnp.where(total > 0, total, 1.0)
    return _for_starlight(lamp * share / 10000.0)


def _for_starlight(flat):
    """``flat`` with the square root of its fall over the last pixels at either end of the slit."""
    lit = 1.0 * (flat > 0)
    rows = _near(lit, jax.lax.add, 0.0, (9, 1))
    level = _near(lit * flat, jax.lax.add, 0.0, (9, 1)) / jnp.maximum(rows, 1.0)
    further_in = _near(level, jax.lax.max, -jnp.inf, (1, 13))
    # inside the slit the brightest place within 6 pixels is up to 5 % brighter: that is no fall
    fall = level / jnp.where(further_in > 0, 0.95 * further_in, 1.0)
    # beyond the end of the slit all 9 rows are dark, beside a bad pixel they are not
    at_end = _near(rows, jax.lax.min, jnp.inf, (1, 11)) == 0
    return lit * flat / jnp.sqrt(jnp.where((lit > 0) & at_end & (fall < 1), fall, 1.0))


def _near(image, operation, start, window):
    """The sum, maximum or minimum of ``image`` in a ``window`` (rows, columns) about each pixel."""
    return jax.lax.reduce_window(image, start, operation, window, (1, 1), "SAME")
