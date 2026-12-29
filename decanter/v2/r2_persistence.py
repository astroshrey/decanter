"""Raw-frame step two: persistence (``_r2``)."""

from datetime import date
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits

from decanter.v2.s1_sky_subtraction import READ_TIME, _exposure_time, _seconds

#: What the traps are like in every block of 12 by 12 pixels, see :func:`trap_map`.
TRAPS = Path(__file__).parents[1] / "data" / "r2_traps.fits.gz"
#: What each pixel differs by from its block, a factor.
PIXELS = Path(__file__).parents[1] / "data" / "r2_pixels.fits.gz"
#: Pieces an exposure, and the light before it, is cut into while its traps are followed, and rounds
#: until its light and the charge that they took from it agree.
PIECES = 3
ROUNDS = 4
#: Between two frames of one star or lamp the light goes on, unless they are further apart than this,
#: in seconds. A lamp is on for so many seconds before its first frame.
SAME_LIGHT, NEW_LAMP = 60, 90
#: A pixel fills its traps with no more than this many times the light of its neighbours.
SHARPEST = 1.5
#: What a single pixel can be off by on top of the error that it has in common with those around it, as
#: a share of the correction. The error in the file of the traps has it in it.
PIXEL_ERROR = 0.085


def persistence(flux, var, times, traps, state=None):
    """Step two (``_r2``): undo what the detector's charge traps did to a raw frame.

    Traps catch part of the charge that light frees in a pixel, and let it go
    later, over minutes to hours. So a frame records less light than fell on it,
    and the frames after it show an afterglow. When a star is nodded between two
    places, the first frame after a nod still has 11 % of its light at the place
    that it has left. The step knows how much charge the traps of every pixel
    hold, what they catch during an exposure and what they release, and from that::

        light = frame + held at the end - held at the start

    What they hold depends on all the light of the last hours. So the step goes
    through a night one frame after the other, those of other stars and of the
    lamps too, and what it returns as ``state`` is an argument for the next
    frame. ``decanter.reduce`` does that (:func:`~decanter.v2.replay.replayed`).

    **The traps** catch a fixed share of the light while they have room, 25 % in the
    middle of the detector. There are three kinds, with room for 1,200, 2,700 and 2,300
    counts. The light meets the kind first that keeps its charge the longest. While that
    one is empty it catches two thirds of what it meets, and what it does not catch goes on
    to the next kind. When all are full the light passes. A kind lets go faster the fuller
    it is. When it is full it keeps its charge for 1.7 hours, 7 minutes or half a minute,
    and the last of it fourteen times as long::

        meets = share * light per second
        for each kind, the slowest first:
            full = held / room
            caught = (1 - leak) * meets * (1 - full)
            d held / dt = caught - held * (1 + haste * full) / release
            meets = meets - caught

    So a faint star loses a larger share of its light than a bright one.

    The light is what the step is after, but how much is caught depends on it. It is
    found in rounds: from the frame as it is, then from the frame with the charge that
    the traps would have caught of that, and so on.

    **Cosmic ray hits** fill hardly any traps. After hits of 600 to 12,000 counts
    the next frame has 8 to 23 counts, where as much light would leave 17 to 345.
    So a pixel fills its traps with no more than 1.5 times the light of its
    neighbours: of the fainter of two opposite ones, in the direction in which it
    is the brightest.

    **The variance.** A frame that lost a fifth of its light measures it with
    fewer counts, so ``var`` grows by the square of ``d light / d frame``. The
    noise of the charge that the traps let go is in the counts already. A little
    of a frame's noise comes back in the next one with the opposite sign, because
    what a pixel shows too much of seems to have filled its traps. So a star frame
    minus a sky frame taken right after it has 6 to 12 % more variance than the
    two say, and 1 to 3 % when the sky frame came first (planted noise). That is
    not in ``var``: with this step error bars are 1 to 3 % too small.

    **The error of the correction** is not in ``var``, because it is no noise: it is
    much the same in all frames of a star at one place, and in all pixels around
    one. It is ``traps["error"]``, 8 % of the correction in the middle of the
    detector, and comes for itself, as ``error``. ``flux + error`` is the frame with
    a correction that is larger by its error. The final spectra have it twice, by
    itself and squared in their variance (:class:`~decanter.v2.pipeline.Reduction`).

    A single pixel can be off by 8.5 % of the correction more (``PIXEL_ERROR``). That
    is neither in ``error`` nor in ``var``. In a row of the spectrum the pixels even it
    out to 0.5 % of the star's light, and the star's own afterglow takes off a part of
    that.

    **How well it works.** The numbers of the traps were fitted to every second
    night in HIRES-Y. On the 23 others, when a star has been nodded nine times and
    more, the first frame after a nod has 10.9 % of its light at the place that it
    has left, and after the step -0.2 %, in the median over all orders. Two thirds
    of the places are within 0.8 % of that, and 95 % within 2 % of zero. In HIRES-J,
    which the fit has not seen, 10.8 % become -0.2 %, and in WIDE 8.4 % become -0.5 %.

    The traps also change the depth of the star's lines from frame to frame, because
    a faint pixel loses a larger share of its light than a bright one. On 22 of
    those nights the lines are 0.7 % deeper in the second frame after a nod than in
    the first, and from frame to frame their depth scatters by 0.8 %. After the step
    0.0 % and 0.4 % are left, where photon noise is 0.2 %.

    The lamp-on frames of a flat follow a hundred minutes of dark. In the second one
    pixels with 1,000 to 2,000 counts lack 13 % of their light against bright ones,
    and in the tenth still 2 %. After the step all levels agree within 1.9 % in the
    first frame and within 1.1 % after that (rms of twelve sequences in the three
    modes).

    Known limits:

    * Single pixels have a factor of their own (:func:`trap_map`). About it their
      afterglow still scatters by 7 to 8 % of the correction, and what they took from
      the star does too. Under a star that is nodded, its own afterglow then makes up
      for much of it, see :func:`~decanter.v2.afterglow.strength`.
    * The traps are not the same on every night, least of all the slow ones on the right
      half of the detector. The afterglow of 62 sequences of stars in HIRES-Y scatters
      about that of the trap map by 4 to 5 % up to column 1,100, by 7 % at 1,400, 10 % at
      1,600 and 16 % at the edge. Two stars of one night agree within 4 %. It goes by the
      column and not by the wavelength: the one night in WIDE, where the step takes off
      12 % too much beyond column 1,300, is like many in HIRES-Y. Why the traps change is
      not known. ``error`` covers it, and under a nodded star its own afterglow makes up
      for it.
    * The star's lines change by 4 % less than the step has it, in the mean of 48 stars in
      HIRES-Y, and by 10 to 13 % less beyond column 1,350. Single stars differ from that
      by 11 to 15 % up to there and by 20 to 25 % beyond. The one star in WIDE, with 16 %
      and 25 % less at columns 1,300 and 1,500, is one of them.
    * The afterglow of a cosmic ray hit stays in the next frame.
    * Light that is in no frame is not known: that of a star during a pause of more
      than a minute or before its first frame. For a frame that is missing among those
      of a star another one stands in (:func:`~decanter.v2.replay.replayed`). In the
      seconds between two exposures the light is taken to be that of the next one.
      Behind clouds it is not. With jumps of 30 % from one exposure of 45 s to the next
      the lines change by 12 to 18 % less than the step has it (made-up light).
    * A lamp frame that is cut short within a block of long ones records 3 counts
      per second more than the lamp gives, in bright pixels. The step does not
      explain that.

    WARP and decanter v1.1.1 have no such step.

    Args:
        flux: the frame, ``[y, x]`` in ADU: the charge that the pixels
            collected, from step one (:func:`~decanter.v2.nonlinearity`).
        var: its variance in ADU squared.
        times: four times in seconds, from :func:`light_times`: how long the
            light of the frame before went on after its exposure, how long it was
            dark then, how long the light of this frame was there before its
            exposure, and the exposure.
        traps: from :func:`trap_map`.
        state: the last thing this function returned for the frame before. None
            for a detector that has rested, with empty traps.

    Returns:
        ``(flux, var, error, state)``: the light that fell on each pixel during the
        exposure, in ADU, the variance of its noise in ADU squared, the error of
        the correction in ADU, and what the next frame needs: the charge that each
        kind of trap holds, ``[kind, y, x]``, and the light per second.
    """
    flux, var = jnp.asarray(flux, dtype=jnp.float64), jnp.asarray(var, dtype=jnp.float64)
    held, before = state or (jnp.zeros_like(traps["room"]), jnp.zeros_like(flux))
    after, dark, ahead, exposure = times
    held = _fill(held, before, after, traps)
    keep = jnp.exp(-dark / traps["release"])
    held = held * keep / (1 + traps["haste"] * held / traps["room"] * (1 - keep))

    def follow(light):
        """What the light of a frame does: the frame's light again, now with the charge that the traps
        took from it, what they hold at the end, and the light per second."""
        rate = _without_hits(light) / exposure
        start = _fill(held, rate, ahead, traps, PIECES)
        end = _fill(start, rate, exposure, traps, PIECES)
        return flux + (end - start).sum(axis=0), end, rate

    first = flux, held, before
    (light, end, rate), _ = jax.lax.scan(lambda now, _: (follow(now[0]), None), first, length=ROUNDS)
    # one more round, and what it adds to the light for every count that the light had more before
    light, slope = jax.jvp(lambda light: follow(light)[0], (light,), (jnp.ones_like(light),))
    return light, var / (1 - slope) ** 2, traps["error"] * (light - flux), (end, rate)


def _fill(held, rate, seconds, traps, pieces=1):
    """The charge that the traps hold after some seconds of steady light."""
    seconds = seconds / pieces

    def course(now):
        """Where the charge of each kind of trap is heading, and how fast, while they hold ``now``."""
        meets, goal, speed = traps["share"] * rate, [], []
        for charge, room, release in zip(now, traps["room"], traps["release"], strict=True):
            full = jnp.clip(charge / room, 0.0, 1.0)
            catches = (1 - traps["leak"]) * meets  # with all of its traps empty
            speed.append(catches / room + (1 + traps["haste"] * full) / release)
            goal.append(catches / speed[-1])
            meets = meets - catches * (1 - full)  # the next kind
        return jnp.stack(goal), jnp.stack(speed)

    def piece(held, _):
        """Exact, if the course stayed as it is in the middle of the piece."""
        goal, speed = course(held)
        goal, speed = course(goal + (held - goal) * jnp.exp(-speed * seconds / 2))
        return goal + (held - goal) * jnp.exp(-speed * seconds), None

    return jax.lax.scan(piece, held, length=pieces)[0]


def _without_hits(light):
    """The light that fills traps: a pixel counts for no more than its surroundings allow.

    Those are the fainter of two opposite neighbours, in the direction in which it is the brightest.
    A spectral line and the image of a star go on in at least one direction, a cosmic ray hit in none.
    """
    along = [
        jnp.minimum(jnp.roll(light, (y, x), (0, 1)), jnp.roll(light, (-y, -x), (0, 1)))
        for y, x in ((0, 1), (1, 0), (1, 1), (1, -1))
    ]
    return jnp.clip(light, 0.0, SHARPEST * jnp.maximum(jnp.stack(along).max(axis=0), 0.0))


def trap_map(kelvin=78.0):
    """The traps of every pixel, for :func:`persistence`, at a temperature of the detector.

    The numbers come from a fit to 23 nights of stars and to the lamp frames of six
    of them, 2023 to 2026, all in HIRES-Y. It followed whole nights through the
    traps and asked for three things: nothing is left where a star has been, lamp
    frames do not change with time, and the lines of a star are as deep as measured
    in every frame, but for one level per nod.

    ``share``, ``room`` and ``release`` change smoothly over the detector: ``share``
    falls from 29 % on the left to 16 % on the right, and there the traps keep their
    charge ten to a hundred times longer. On top of that ``share`` and ``room`` differ
    from block to block, 12 by 12 pixels, and from pixel to pixel.

    **Blocks** differ by the strength of the afterglow that the lamp left in them on
    15 afternoons. It goes into ``room`` with the power 0.7 and into ``share`` with
    0.3. The powers were fitted to the spectra of stars on 27 nights: nod A against
    nod B, and the second frame after a nod against the first. On 26 other nights
    the spectra ask for 0.97 of what these powers give. In HIRES-Y the lamp does not
    reach a third of the blocks, between the orders and at the edges. They have the
    numbers of their surroundings, and an error that is larger by 25 % of the
    correction: that is how much worse the step does there on stars.

    **Single pixels** differ from their block by 5.5 % (rms), and that matters: the
    traps' share in a star's light is up to a fifth, so a pixel that traps 5 % more
    reads 1 % too faint. Without a number for each pixel the flat seems to correct
    a faint star too much, and nod A and nod B keep a pattern of 0.5 to 0.8 % per
    sample against each other. The factor of a pixel is measured on the lamp: on 14
    afternoons its first frame after the dark lost more in some pixels than in their
    neighbours, in the same ones every time. A pixel that catches 1 % more light
    than its neighbours also traps a share of it that is larger by 1.6 to 1.8 %.
    The lamp shows 0.9 to 1.5 % of that, the A and B spectra of seven stars in the
    three modes the rest. Where no lamp shone the factor is 1.

    The share changes with the temperature, by up to 6 % per kelvin at the sides of
    the detector. It was at 78 K on 33 of the 48 nights, at 80 K on twelve and at
    77 K on three. Outside of that range the numbers of the nearer end are used.

    Args:
        kelvin: temperature of the detector (header keyword ``T_ARRAY``).

    Returns:
        A dict. ``share``: part of the light that the traps catch, ``[y, x]``. For
        each of the three kinds, the slowest first, ``room`` in ADU and ``release``,
        the time in seconds that it keeps its last charge, ``[kind, y, x]``. ``haste``:
        when full it lets go 1 + ``haste`` times as fast. ``leak``: part of the light
        that passes a kind although it is empty. ``error``: what the correction may
        be off by in a pixel and those around it alike, as a share of it, ``[y, x]``.
    """
    with fits.open(TRAPS) as hdul:
        blocks = {hdu.name.lower(): np.asarray(hdu.data, dtype=np.float64) for hdu in hdul[1:]}
        header = hdul[0].header
    warmer = np.clip(kelvin, 77.0, 80.0) - 78.0
    blocks["share"] = blocks["share"] * np.exp(blocks.pop("share_warm") * warmer)
    release = [header[f"RELEASE{kind}"] for kind in (1, 2, 3)]
    blocks["release"] = np.multiply.outer(release, blocks.pop("slow"))
    traps = {
        name: np.pad(
            values.repeat(12, axis=-2).repeat(12, axis=-1),
            [(0, 0)] * (values.ndim - 2) + [(4, 4)] * 2,
            mode="edge",
        )
        for name, values in blocks.items()
    }
    with fits.open(PIXELS) as hdul:
        factor = 1 + hdul[0].header["STEP"] * hdul[0].data.astype(np.float64)
    traps |= {name: traps[name] * factor for name in ("share", "room")}
    traps["error"] = np.sqrt(traps["error"] ** 2 - PIXEL_ERROR**2)
    return traps | {"leak": header["LEAK"], "haste": header["HASTE"]}


def light_times(header, last=None):
    """The four times of :func:`persistence`, from the headers of a frame and of the one before it.

    The light of a frame lasts until its ``UT-END``. If a frame of the same star or lamp begins within
    a minute, its light is there from then on: after a nod the star is on its new place during the
    whole pause of 15 to 40 seconds, and fills the traps there before the exposure begins. The depth
    of the star's lines in the first and in the second frame after a nod shows it. In a longer pause,
    and before another star, it is taken to be dark, because no header tells where the star was. A
    lamp is switched on 90 seconds before its first frame, or as soon as the frame before has ended.

    Args:
        header: header of the frame.
        last: that of the frame before. None for the first of a night.

    Returns:
        Four times in seconds: how long the light of the frame before went on after its exposure,
        how long it was dark then, how long the light of this frame was there before its exposure,
        and the exposure.
    """
    exposure, ahead = _exposure_time(header), _until_exposure(header)
    if last is None:
        return 0.0, 0.0, ahead, exposure
    start, end = _clock(last)
    after = max(end - start - _until_exposure(last) - _exposure_time(last), 0.0)
    pause = max(_clock(header)[0] - end, 0.0)
    if _light_of(header) == _light_of(last):
        lit = pause if pause < SAME_LIGHT else 0.0
    else:
        lamp = header["DATA-TYP"] in ("DOMEFLAT", "INSTFLAT", "COMPARISON")
        lit = min(pause, NEW_LAMP) if lamp else 0.0
    return after, pause - lit, lit + ahead, exposure


def _light_of(header):
    """What the light of a frame is: the star or the lamp."""
    keys = "OBJECT", "DATA-TYP", "CMPLAMP", "INSFLAT", "SLIT", "INSTMODE"
    return [header.get(key) for key in keys]


def _until_exposure(header):
    """Seconds from ``UT-STR`` to the middle of the first reads: 4 resets and half of the reads."""
    return 0.3 + READ_TIME * (4 + (header["NDR"] - 1) / 2)


def _clock(header):
    """Start and end of a frame in seconds."""
    start = 86400 * date.fromisoformat(header["DATE-OBS"]).toordinal() + _seconds(header["UT-STR"])
    return start, start + (_seconds(header["UT-END"]) - _seconds(header["UT-STR"])) % 86400
