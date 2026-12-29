"""Science step one: sky subtraction (``_s1``)."""

import warnings

import jax.numpy as jnp

#: Photoelectrons in one count (ADU). WARP has 2.27.
GAIN = 1.73
#: Photon noise of a single pixel, in variance, over the number of its photoelectrons.
ONE_PIXEL = 0.9
#: Read noise of one frame in electrons, by its number of non-destructive
#: reads (header keyword ``NDR``): WARP's numbers times 1.73 / 2.27, so that the
#: read noise in ADU is WARP's.
READ_NOISE = {1: 14.6, 2: 10.7, 4: 7.6, 8: 6.1, 16: 4.6, 32: 4.0}

#: Seconds for one read of the detector. A frame takes 4 resets, ``NDR`` reads,
#: a wait, ``NDR`` reads again and about ``OVERHEAD`` seconds more.
READ_TIME = 1.47528
OVERHEAD = 3.3
#: The same for the frames of 2022, whose clock started about 4 seconds later: three complete
#: frames of 2022-09-15 leave -0.4 to -1.4.
OVERHEAD_2022 = -1.0
#: A frame was cut short when its clock is this many seconds short of ``CXPTIME``.
CUT_SHORT = 4.0


def sky_subtraction(
    obj, sky=None, *, read_noise, sky_read_noise=None, scale=None, gain=GAIN, var=None, sky_var=None
):
    """Step one (``_s1``): subtract the scaled sky frame from the object frame.

    The sky frame is any exposure in which the star is somewhere else: at the
    other nod position on the slit (an A and B pair), or off the slit (an
    object and sky pair). The difference removes the sky lines, the dark
    current and the detector pattern and leaves the star as a positive trace.
    With an A and B pair the star of the sky frame is also there, as a
    negative trace at the other nod position; with a sky frame off the slit
    there is none. The step does not read the nod position.

    The sky frame is first multiplied by ``scale``, the ratio of the exposure
    times of the two frames, which :func:`sky_scale` reads from their headers::

        flux = obj - scale * sky

    For two exposures of equal length ``scale`` is 1, and swapping the frames
    gives exactly the negative image and the same variance. The scale also
    multiplies what does not grow with exposure time, such as the persistence
    of an earlier exposure, so an unequal pair is never as clean as an equal
    one. WARP and v1.1.1 do not scale: they leave the sky and the dark current
    of the extra time in the difference.

    This step also starts the variance and the mask that every later step
    carries. The variance is the photon noise of the counts in both frames
    plus the read noise of both, the sky frame's share scaled like its counts::

        var = 0.9 * max(obj + scale**2 * sky, 0) / gain
            + (read_noise**2 + scale**2 * sky_read_noise**2) / gain**2

    **The gain**, 1.73 photoelectrons per ADU, comes from the noise of steady
    lamp frames, because N photoelectrons scatter by the root of N. A single
    pixel shows less than that. Neighbouring pixels share a few per cent of their
    signal, which evens out some of the noise, so the variance of a pixel is 0.9
    of the number of its photoelectrons (``ONE_PIXEL``), and the rest is in the
    covariances with the pixels around it. With those counted in, 12 nights in the
    three modes give 1.73 between 1,000 and 9,000 ADU, after the correction for
    nonlinearity, and 1.79 in the frames as they are. 1.73 is good to 4 %, for both.
    The nights agree better, but the number goes from 1.82 at 1,000 ADU to 1.70 at
    9,000, and it is lower by up to 0.06 when the covariances are followed further
    out or the compared frames are further apart. The noise of a single pixel is
    known to 1.5 %: its counts over its variance are 1.95 per ADU in the frames as
    they are and 1.90 after the correction for nonlinearity, and 0.9 stands
    between the two. What neighbours share comes into the error bars after step
    nine (:func:`~decanter.v2.shared_noise`). WARP divides the counts of a pixel
    by 2.27 for its variance.

    Averaging several reads lowers the photon noise a little more, which is not
    included: by 1 % in 300 s, 7 % in 60 s (8 reads) and 12 % in 15 s (4 reads).

    With ``sky=None`` a single frame is passed through: ``flux`` is the object
    frame and the variance is that of one frame. The sky lines, the dark
    current and the detector pattern then stay in the image.

    With ``scale`` 1 the difference image is the one WARP (``imarith obj -
    sky``) and decanter v1.1.1 (``image2d.sky_subtract``) make; they have no
    variance and no mask.

    Args:
        obj: raw object frame, ``[y, x]``, ADU.
        sky: raw sky frame, ADU: the star at the other nod position or off
            the slit. ``None`` for a single image.
        read_noise: read noise of the object frame, electrons
            (``READ_NOISE[NDR]`` in this module).
        sky_read_noise: read noise of the sky frame, electrons
            (``READ_NOISE[NDR]`` of its own header). Needed whenever there is
            a sky frame.
        scale: exposure time of the object frame over that of the sky frame,
            from :func:`sky_scale`. Needed whenever there is a sky frame.
        gain: photoelectrons per ADU.
        var: variance of the object frame, if raw-frame step two has given it
            one. It then takes the place of its photon and read noise.
        sky_var: the same of the sky frame.

    Returns:
        ``(flux, var, mask)``: the difference image in ADU, its variance in
        ADU squared, and the bad-pixel mask, which is True where either frame
        is not finite. A masked pixel has zero flux.
    """
    obj = jnp.asarray(obj, dtype=jnp.float64)
    if sky is None:
        flux, counts, read_var = obj, obj, read_noise**2
    elif scale is None or sky_read_noise is None:
        raise TypeError(
            "a sky frame needs scale=sky_scale(obj_header, sky_header) and sky_read_noise"
        )
    else:
        sky = jnp.asarray(sky, dtype=jnp.float64)
        flux, counts = obj - scale * sky, obj + scale**2 * sky
        read_var = read_noise**2 + (scale * sky_read_noise) ** 2
    mask = ~jnp.isfinite(flux)
    flux = jnp.where(mask, 0.0, flux)
    counts = jnp.maximum(jnp.where(mask, 0.0, counts), 0.0)
    if var is None:
        var = _pixel_noise(counts, read_var, gain)
    elif sky is not None:
        var = var + scale**2 * sky_var
    return flux, var, mask


def _pixel_noise(counts, read_var, gain):
    """Variance of single pixels in ADU squared, from their counts in ADU and the variance of their read
    noise in electrons squared."""
    return ONE_PIXEL * counts / gain + read_var / gain**2


def _seconds(stamp):
    """Seconds into the day of a header time: ``01:01:58.42`` or ``2026-01-31-01:01:56.543``."""
    hours, minutes, seconds = stamp.split("-")[-1].split(":")
    return 3600 * int(hours) + 60 * int(minutes) + float(seconds)


def _exposure_time(header):
    """Seconds of light in a raw frame: ``CXPTIME``, or what its clock leaves if it was cut short."""
    start = _seconds(header["UT-STR"])
    ended = (_seconds(header["UT-END"]) - start) % 86400
    # in 2023 UT-END of a cut-short frame was written 50 s late; ACQTIME1 was not
    ended = min(ended, (_seconds(header["ACQTIME1"]) - start) % 86400 + 8)
    overhead = OVERHEAD_2022 if header["DATE-OBS"] < "2023" else OVERHEAD
    light = ended - (4 + header["NDR"]) * READ_TIME - overhead
    # UT-STR can be 5 s late too, which leaves nothing of a whole exposure of 4 s
    return light if 0 < light < header["CXPTIME"] - CUT_SHORT else header["CXPTIME"]


def _describe(header, time):
    """The name and the exposure time of a frame, for the Warning."""
    asked = header["CXPTIME"]
    cut_short = "" if time == asked else f" (cut short: {asked:.3g} s were asked for)"
    return f"{header['FRAMEID']} {time:.3g} s{cut_short}"


def sky_scale(obj_header, sky_header):
    """Exposure time of the object frame over that of its sky frame, from their headers.

    Call this for every pair and give the result to :func:`sky_subtraction`,
    which does not take a sky frame without it::

        scale = sky_scale(obj_header, sky_header)
        flux, var, mask = sky_subtraction(
            obj, sky, scale=scale, read_noise=..., sky_read_noise=...
        )

    It is plain Python, for use outside ``jax.jit``. The time is ``CXPTIME``, the
    commanded one, which is the time the counts follow (steady lamps exposed for
    two different times agree with it to 1 %). ``EXPTIME`` is not used: the
    camera writes a wrong number there on 3 % of the frames, while the exposure
    was as commanded. ``HXPTIME`` is the gap between the two groups of reads only.

    An exposure that was cut short keeps the commanded time in all of those
    keywords, and only its clock shows it. When ``UT-END`` comes more than
    ``CUT_SHORT`` seconds early for a complete exposure, the time is what the
    clock leaves after the resets, the reads and the overhead. That is good to
    about 7 %, or 2 s in 25 s, and 6 to 8 s too long where ``UT-END`` was
    written late, as on some frames of 2023. In 2022 the clock started about
    4 s later, which is allowed for; that rests on three frames of one night.

    Returns:
        The ratio as a float, exactly 1 for a pair of equal times. For any other
        value a Warning names both frames, their times and the scale, and says
        whether to drop the pair. Dropping an unequal pair is often better,
        because the sky lines also change by a few per cent between two
        exposures. A pair with a cut-short frame should be dropped: the frame
        has little light, and scaled up as a sky frame it adds noise.
    """
    obj_time, sky_time = _exposure_time(obj_header), _exposure_time(sky_header)
    scale = obj_time / sky_time
    if scale != 1:
        cut_short = obj_time != obj_header["CXPTIME"] or sky_time != sky_header["CXPTIME"]
        warnings.warn(
            f"unequal exposure times: object frame {_describe(obj_header, obj_time)}, "
            f"sky frame {_describe(sky_header, sky_time)}. "
            f"The sky frame, with its read noise, is multiplied by {scale:.3g}. "
            + (
                "This pair should be dropped."
                if cut_short
                else "The sky lines also change by a few per cent between two exposures, so some "
                "sky is left: dropping this pair is often better."
            ),
            stacklevel=2,
        )
    return scale
