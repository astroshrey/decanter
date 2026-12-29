"""Calibration step one: frame combination (``_c1``)."""

import jax.numpy as jnp

from decanter.v2.s1_sky_subtraction import GAIN, _pixel_noise

#: The pixels that tell whether the detector has settled, by their level in ADU: those
#: between the first two against those above the third.
FAINT_AND_BRIGHT = (2000.0, 4000.0, 8000.0)
#: A lamp-on frame counts as settled when its faint pixels miss no more than this share of their
#: light and have no more than this too much. ``decanter.v2.calibrate`` gives it to step one as
#: ``max_missing``, for these frames only.
SETTLED = 0.01


def frame_combination(frames, *, read_noise, gain=GAIN, clip=3.0, max_misfit=1.5, max_missing=None):
    """Step one (``_c1``): combine repeated calibration exposures into one master frame.

    The exposures of one kind (flat lamp on, flat lamp off, arc lamp or
    multihole) show the same image, each at its own brightness and with its
    own noise. The master is the sum of the frames that agree, divided by the
    sum of their brightnesses:

    1. **Brightness.** The lamp drifts, and an exposure can be longer or cut
       short. Each frame is fitted to the mean of all frames by least squares,
       and ``scale`` is the result against that of the typical (median) frame.
       The master has the brightness of the typical frame.
    2. **Frames that do not agree are left out.** The misfit of a frame is how
       far its pixels are from the median of the frames, on average and in
       units of their noise. A frame with more than ``max_misfit`` times the
       misfit of the typical frame is not used. That catches the first of three
       multihole frames, up to two arc frames, and a frame taken with another
       slit or in another mode. At least half of the frames are always used.
    3. **Flats from before the detector has settled are left out**, with
       ``max_missing``. The lamp-on frames are the first light after a hundred
       minutes of dark, and the charge traps of the detector keep a part of it
       until they are full. The first frame misses 13 to 22 % everywhere. A
       bright pixel fills its traps in three frames, a faint one takes ten and
       more: in the fifth frame 0.3 % are missing at 11,000 ADU, 4 % at 3,000
       and 7 % at 1,400. So the first flats have too little light at the ends
       of the orders and at the edges of the slit. The step takes the light of
       the pixels at 2,000 to 4,000 ADU over that of the pixels above 8,000,
       which a lamp that wanders does not change, and leaves out a frame where
       this ratio is more than ``max_missing`` below or above that of the later
       half of the frames together. The later half itself is not tested. With
       1 % the first seven to nine of 20 frames go, on 12 nights in the three
       modes with a frame every 1.9 to 5.2 minutes: it is the light that
       settles the detector, not the time. With ``persistence=True`` the frames
       come with that light given back. The faint pixels of some of the first
       five then have 1 to 2 % too much (4 % in the very first one of WIDE), and
       none to five of the 20 are left out.
    4. **Cosmic rays are cut back.** A pixel further from the median than
       ``clip`` times its noise is brought back to that distance. A cosmic
       ray in one of 20 frames then moves the master by less than the noise
       of the master. The pixel is not thrown out, because the brightest arc
       lines are saturated: they keep their counts while the lamp drifts, no
       two frames agree on them, and the middle of the line would be left
       empty.

    In formulas, for every pixel, the sums running over the frames used::

        expected = scale * median(frame / scale)
        noise = sqrt(0.9 * max(expected, 0) / gain + (read_noise / gain)**2)
        frame = expected + (frame - expected, cut back to +-clip * noise)

        flux = sum(frame) / sum(scale)
        var = sum(noise**2) / sum(scale)**2

    On the lamp-on frames of four nights in HIRES-Y, HIRES-J and WIDE the
    master has 0.26 to 0.31 % noise per pixel, against 0.29 to 0.39 % for a
    median of all frames. Over blocks of 64 pixels its shape is within 0.08 to
    0.10 % (rms) of that of the last ten frames, the median's within 0.4 to
    0.5 % and that of a plain mean within 1.0 to 1.1 %. What is left at the
    faint pixels is 0.2 % at 3,000 ADU and 1.5 % at 1,400. With frames that are
    corrected for persistence it is 0.3 and 0.4 % at most, on 12 nights.

    WARP has no such step. ``Warp_calib.py`` is given four frames already
    combined with IRAF ``imcombine``; the published sets are averages with
    outliers rejected. decanter v1.1.1 takes the mean of the frames as they
    are (``calib.trace.average_frames``). Neither has a variance.

    Args:
        frames: ``[n, y, x]`` raw frames of one kind, ADU, all read out the
            same way. With ``max_missing`` in the order they were taken.
        read_noise: read noise of one frame, electrons
            (``decanter.v2.s1_sky_subtraction.READ_NOISE[NDR]``).
        gain: photoelectrons per ADU.
        clip: how far from the median a pixel may be, in units of its noise.
        max_misfit: how much further from the median than the typical frame a
            frame may be.
        max_missing: how much of their light the faint pixels of a lamp-on
            frame may miss, or have too much (``SETTLED`` in this module).
            None: not tested, as for the other kinds of frames.

    Returns:
        ``(flux, var, mask, scale, used, scatter)``. The first three are the
        master frame ``[y, x]`` in ADU, its variance in ADU squared, and the
        bad-pixel mask, True where no frame that is used has a finite value;
        flux and variance are zero there. ``scale`` and ``used`` record what
        was done with each frame, ``[n]``: its brightness against the typical
        frame, and whether it is in the master. ``scatter`` is how much each
        pixel changes from frame to frame, ``[y, x]`` in ADU: half the range
        that holds the middle 68 % of all frames. That of the lamp-off frames
        shows step three which pixels are noisy.
    """
    frames = jnp.asarray(frames, dtype=jnp.float64)
    good = jnp.isfinite(frames)
    frames = jnp.where(good, frames, 0.0)

    mean = frames.mean(axis=0)
    scale = (frames * mean).sum(axis=(1, 2)) / (mean**2).sum()
    scale = (scale / jnp.median(scale))[:, None, None]

    scaled = jnp.where(good, frames / scale, jnp.nan)
    low, median, high = jnp.nan_to_num(
        jnp.nanquantile(scaled, jnp.array([0.16, 0.5, 0.84]), axis=0)
    )
    noise = jnp.sqrt(_pixel_noise(jnp.maximum(scale * median, 0.0), read_noise**2, gain))
    excess = good * (frames - scale * median)
    misfit = (jnp.abs(excess) / noise).mean(axis=(1, 2), keepdims=True)
    used = misfit <= max_misfit * jnp.median(misfit)

    if max_missing is not None:
        first, last, above = FAINT_AND_BRIGHT
        faint, bright = (median > first) & (median < last), median > above
        light, reference = ((frames * where).sum(axis=(1, 2)) for where in (faint, bright))
        late = jnp.arange(len(frames)) >= len(frames) // 2
        # a frame of another slit is no yardstick, and one cut short counts by its light
        agree = late * used[:, 0, 0]
        # light / reference in a frame and in the later half, compared without dividing
        seen, expected = light * (agree * reference).sum(), reference * (agree * light).sum()
        settled = jnp.abs(seen - expected) <= max_missing * expected
        used &= (settled | late)[:, None, None]

    good = good & used
    total = (good * scale).sum(axis=0)
    mask = ~(total > 0)
    total = jnp.where(mask, 1.0, total)
    excess = jnp.clip(excess, -clip * noise, clip * noise)
    flux = jnp.where(mask, 0.0, median + (good * excess).sum(axis=0) / total)
    var = (good * noise**2).sum(axis=0) / total**2
    return flux, var, mask, scale[:, 0, 0], used[:, 0, 0], (high - low) / 2
