"""The traps of the pixels under a star, from the star's own afterglow, for step ``_r2``."""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter

#: Pixels about the place that the star has left in which its afterglow is measured, and how far from
#: there, and from the star, its light reaches.
REACH, OLD_REACH, STAR_REACH = 9, 11, 12
#: Middle of the slit in the strips of an order, and from there to the last pixel with full light.
MIDDLE, SLIT = 36, 25
#: Rows and columns over which the strength is smoothed before single pixels are looked at.
SMOOTH = 25, 3
#: What the smoothed strength can be, and the light that is there without an afterglow, in ADU.
STRENGTH, LIGHT = 0.3, 100
#: How well the smoothed light is known in one frame, in ADU: the wing of the star and the sky are off
#: by a few counts, however many pixels are averaged.
KNOWN = 3
#: What single pixels can differ by from that.
PIXEL_STRENGTH, PIXEL_LIGHT = 0.06, 5
#: A line of the sky is bright when it stands out by more than so many times the noise of a pixel.
BRIGHT = 5
#: Frames with an afterglow after which half of what they say goes into the correction.
HALF = 4


def slit_pixels(calibration):
    """Where the light of the slit falls, from step ``_c5``: rows and columns of the detector,
    ``[order, row, place across the slit]``, to index an image with."""
    strips, last = calibration["c5"], np.array(calibration["c7"]["flat"].shape) - 1
    y, x = (np.array([np.asarray(strips[key][m]) for m in strips["x"]]) for key in "yx")
    return tuple(np.rint(np.clip(at, 0, end)).astype(int) for at, end in zip((y, x), last, strict=True))


def look(light, var, change, flat, slit, star=True):
    """What a corrected frame says about the traps where the star stood before.

    A star that is nodded leaves an afterglow at the place that it has left, and the step takes it off.
    What is still there above the sky, or missing, says by how much the traps of these pixels are
    stronger or weaker than in the trap map. The sky is the median of the pixels on the same line of
    the slit that see neither the star nor its old place. A bright line of the sky is not the same in
    all pixels, by a few per cent of it, so its rows are left out.

    Args:
        light: the corrected frame, ``[y, x]`` in ADU.
        var: its variance.
        change: what the correction added to it, below zero where it took an afterglow off.
        flat: the flat, ``[y, x]``.
        slit: from :func:`slit_pixels`.
        star: False for a frame of the sky beside the star, with no star in the slit.

    Returns:
        Six sums for :func:`strength`, ``[sum, order, row, place]``, to be added up over the frames of
        a star. Zeros without an afterglow: in the first frame of a star, and when it has not moved.
    """
    seen, var, glow, flat = light[slit], var[slit], -change[slit], flat[slit]
    place, five = np.arange(seen.shape[-1]), np.ones(5) / 5
    inside = abs(place - MIDDLE) <= SLIT

    def highest(strips, where):
        """The place with the most light, in the median over all orders and rows, and that light."""
        along = np.convolve(np.nanmedian(strips, axis=(0, 1)), five, "same")
        at = np.argmax(np.where(where, along, -np.inf))
        return at, along[at]

    now = highest(seen, inside)[0] if star else -np.inf
    old, size = highest(glow, inside & (abs(place - now) > STAR_REACH))
    free = inside & (abs(place - now) > STAR_REACH) & (abs(place - old) > OLD_REACH)
    if size < 1 or free.sum() < 5:  # ADU
        return np.zeros((6, *seen.shape))
    with np.errstate(all="ignore"):
        sky = np.nan_to_num(np.nanmedian((seen / flat)[..., free], axis=-1))
        line = maximum_filter(abs(sky - median_filter(sky, (1, 101))), (1, 5))
        left = seen - sky[..., None] * flat
        near = (abs(place - old) <= REACH) & (abs(place - now) > STAR_REACH)
        good = near & (line[..., None] < BRIGHT * np.sqrt(var))
        good &= abs(left) < 6 * np.sqrt(var) + abs(glow) / 2  # a cosmic ray hit is no afterglow
    left, glow, weight = np.where(good, (left, glow, 1 / np.where(good, var, 1)), 0)
    near = np.broadcast_to(near, glow.shape)
    return np.stack([weight * a for a in (left * glow, glow**2, glow, 1, left)] + [near])


def strength(sums, slit, shape):
    """By how much the correction of a star's frames has to change, a factor for every pixel.

    In every pixel the light that is left is a share of the afterglow that was taken off, and a
    constant that is there in every frame, such as the wing of the star at its other place::

        left = share * afterglow + constant

    Both are fitted to all frames of the star, first smoothed over 25 rows and 3 columns, then what
    single pixels differ by, held to 0 the more the noisier they are. The factor is ``1 + share``, and
    closer to 1 when only a few frames speak for it: after 4 of them half of the share counts, after 20
    five sixths.

    A pixel that lets go more than the trap map says has also caught more. So the factor holds for the
    star's light as well as for its afterglow (:func:`~decanter.v2.replay.replayed` puts it on both).

    **How many frames it takes.** The first frames of seven stars were reduced with what those frames
    alone say, and compared with the star's spectrum at the other nod later in the night. Of what the
    whole night gains over the trap map, the two bright stars (20,000 counts a row and more) have a
    quarter after four frames, three fifths after eight and nine tenths after 16. The five fainter ones
    have a twelfth after four, a quarter after eight and two thirds after 16. No star came out worse than
    with the trap map alone. ``KNOWN`` is for the faint ones, whose afterglow is a few counts in the
    first frames, as small as the error of the star's wing: without it they have half of the gain after
    16 frames, and on a whole night three stars below 5,000 counts a row have 13 to 18 % less of it. A
    single frame keeps the trap map, and so does a star that has not moved.

    **How well it works.** The final spectra tell, because the factor does not know them. What the
    pixels under nod A and those under nod B do to the star's light makes a pattern of one nod against
    the other. On six nights in the three modes 0.29 to 0.54 % of it were left per sample, and with the
    factor it is 0.20 to 0.46 %, less on every night. Where the star stood before, an afterglow of 0.4 to
    0.8 % of its light (rms of places of 128 rows, three nights) goes to 0.3 to 0.4 %.

    It also makes up for what the traps of a whole night differ by from the trap map, most of all on
    the right half of the detector. On medians over 128 rows, and on nods that it has not seen, it
    brings what is left there from 0.6 % of the star's light to 0.2 % (rms of 71 sequences of stars),
    and in WIDE from 1.2 % too much taken off to 0.1 %.

    The star's light knows nothing of the afterglow and says the same. Of what the factor changes in the
    star's colour over the night 0.94 +- 0.14 is there (73 sequences in HIRES), and in the depth of its
    lines 0.9 +- 0.2 (four nights in HIRES-Y; one in WIDE: 0.3 +- 0.4). One factor for the night on
    all release times, on top of this one, was tried as well. The afterglow asks for it, but only 0.2 +-
    0.2 of what it changes is there in the star's colour, so it is not used.

    Known limits:

    * In the first eight frames of a star, while its traps fill, bands of 0.75 A scatter by 2 % more on
      three of the six nights. After that they scatter less on the four brighter stars, by 1 to 16 %, and
      by 1 to 2 % more on the two faint ones.
    * The lines of the one star in WIDE are 0.3 % of their depth shallower in transit than out of it
      with the factor, and 0.1 % without. On the four nights in HIRES-Y that stays as it was.

    Args:
        sums: what :func:`look` returned, added up over the frames of a star.
        slit: from :func:`slit_pixels`.
        shape: of the image.

    Returns:
        The factor, ``[y, x]``. 1 where the star has left no afterglow.
    """

    def fit(sums, strength, light):
        left_glow, glow_glow, glow, one, left = sums
        glow_glow, one = glow_glow + 1 / strength**2, one + 1 / light**2
        scale = glow_glow * one - glow**2
        return (left_glow * one - left * glow) / scale, (left * glow_glow - left_glow * glow) / scale

    *sums, frames = sums
    pixels = 4 * np.pi * SMOOTH[0] * SMOOTH[1]  # that a smoothed value rests on
    around = pixels * gaussian_filter(sums, (0, 0, *SMOOTH), mode="constant")
    around /= 1 + KNOWN**2 * around[3] / np.maximum(frames, 1)
    share, constant = fit(around, STRENGTH, LIGHT)
    left_glow, glow_glow, glow, one, left = sums
    left_glow = left_glow - share * glow_glow - constant * glow
    left = left - share * glow - constant * one
    share = share + fit((left_glow, glow_glow, glow, one, left), PIXEL_STRENGTH, PIXEL_LIGHT)[0]
    share = np.clip(share, -0.5, 0.5) * frames / (frames + HALF)
    factor, known = np.ones(shape), frames > 0
    y, x = (at[known] for at in slit)
    for step in (1, 0):  # the lines are tilted, so here and there a pixel is on none: like the one below
        factor[np.minimum(y + step, shape[0] - 1), x] = 1 + share[known]
    return factor
