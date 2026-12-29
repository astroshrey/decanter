"""Raw-frame step one: nonlinearity (``_r1``)."""

import jax.numpy as jnp

from decanter.v2.s1_sky_subtraction import READ_TIME

#: The share of its charge that a pixel loses in a read, per count of charge, along the columns of
#: the detector: the coefficients of a polynomial in ``(column - 1023.5) / 1024``, the constant first.
LOSS = (1.35501e-6, 1.62118e-7, 7.08575e-7, -2.10094e-7, -4.34854e-7)
#: Charge up to which a pixel follows the curve, in counts since its last reset.
FULL = 60_000.0


def nonlinearity(frame, reads, time):
    """Step one (``_r1``): turn the counts of a raw frame into the charge that its pixels collected.

    The more charge a pixel holds, the less of it a read sees. Of ``q`` counts
    of charge it gives::

        q * (1 - loss * q)

    ``loss`` is 1.5e-6 per count on average: 1.35e-6 in the middle columns of
    the detector, 1.7e-6 at the left edge and 1.6e-6 at the right. It is the
    same in all rows and in the three modes.

    A frame is the mean of the last ``reads`` reads minus the mean of the first
    ``reads``, and the pixel has already seen light when it is read for the
    first time. Under steady light, a pixel that collects ``charge`` in the
    exposure records::

        frame = charge * (1 - c * loss * charge)
        c = 1 + (reads + 1) * READ_TIME / time

    ``c`` is 1.04 in 300 s with 8 reads, 1.25 in 30 s with 4 and 2.5 in 2 s with
    one. The step solves this for ``charge``. In 300 s it adds 0.16 % at 1,000
    counts, 1.6 % at 10,000 and 5 % at 30,000. It comes before everything else,
    on every raw frame, because the loss goes by all the light in the pixel,
    the sky and the dark current with it.

    **How well it is known.** The curve comes from a steady lamp in HIRES-Y,
    exposed for two different times on each of two nights. The ratio of the two
    rates should not depend on the light. Before the step it runs over 4.8 %
    between 2,500 and 43,000 counts on the one night, and over 2.6 % up to
    26,000 counts on the other. After it, it stays within 0.1 and 0.2 %, also
    when the curve is fitted on the other night alone. Other nights, and the
    other modes, can only be checked with photon noise: 15 lamp nights that had
    no part in the curve, one of them in HIRES-J and one in WIDE. The gain from
    the noise should not depend on the light either. It rises by 5.2 % per
    10,000 counts before the step and falls by 1.1 % after it. So the noise asks
    for a sixth less than the lamp does. Which of them is right is open, and
    worth 0.3 % of the flux at 10,000 counts.

    **The variance needs no change.** Step one of the science frames takes the
    photon noise from the counts, and it is the noise of the charge. On lamp
    frames of the three modes that variance is 8 % too large at 13,000 counts,
    and after this step it is right to 3 % up to 16,000. The read noise grows by the
    slope of the curve, 3 % at 10,000 counts. There it is 0.2 % of the variance,
    and this is left out.

    **Saturated pixels.** The curve holds to 0.1 % up to 60,000 counts of charge
    at the last read. In 300 s that is a pixel with 53,000 recorded counts. In
    2 s it is one with 30,500, because the first read already sees much of the
    light. A pixel beyond gets the largest charge that the curve covers, which
    keeps the image smooth, and ``saturated`` names it. The rows of a spectrum
    in which the star is saturated are flagged (:func:`~decanter.reduce_frame`).
    A pixel that fills up long before the last read records less again. It is
    not found, but it has such pixels beside it.

    Known limits:

    * One curve serves all levels. The lamp asks for a ``loss`` of 1.65e-6 at
      6,000 to 15,000 counts and for 1.2 to 1.4e-6 above, which is worth up to
      0.2 % of the flux.
    * Single pixels scatter by 8 % about the curve, 0.1 % of the flux at 10,000
      counts.
    * Charge that the traps in the detector hold back and release is another
      effect, persistence, and is not touched here. It goes by the light too,
      and is larger than this one on a faint star. So on stars the step is only
      a part of the correction. In the frames of a star with 13,000 counts in
      its brightest pixels it takes 12 % off the scatter over a night. On
      stars below 5,000 counts the scatter changes by about 1 % or less.
      Between one frame and the next it grows by 1 to 2 % on stars above 4,000
      counts.

    WARP and decanter v1.1.1 have no such step.

    Args:
        frame: raw frame, ``[y, x]`` in ADU, all 2048 columns.
        reads: number of reads at either end of the exposure (header keyword
            ``NDR``).
        time: exposure time in seconds: ``CXPTIME``, or less if the exposure
            was cut short.

    Returns:
        ``(frame, saturated)``: the charge collected during the exposure, in
        ADU, and True on a saturated pixel. A pixel that is NaN stays NaN.
    """
    frame = jnp.asarray(frame, dtype=jnp.float64)
    column = (jnp.arange(frame.shape[-1]) - 1023.5) / 1024
    loss = jnp.polyval(jnp.array(LOSS[::-1]), column) * (1 + (reads + 1) * READ_TIME / time)
    # what an exposure collects, and what it records of it, when its last read sees FULL
    most = FULL / (1 + reads * READ_TIME / time)
    limit = most * (1 - loss * most)
    counts = jnp.minimum(frame, limit)
    return 2 * counts / (1 + jnp.sqrt(1 - 4 * loss * counts)), frame >= limit
