"""The raw frames of a night one after the other, for step ``_r2``: :func:`replayed`."""

import logging
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
from astropy.io import fits
from jax import jit

from decanter.v2.afterglow import look, slit_pixels, strength
from decanter.v2.io import read_image
from decanter.v2.r1_nonlinearity import nonlinearity
from decanter.v2.r2_persistence import (
    SAME_LIGHT,
    _clock,
    _light_of,
    light_times,
    persistence,
    trap_map,
)
from decanter.v2.s1_sky_subtraction import READ_NOISE, _exposure_time, _seconds, sky_subtraction

log = logging.getLogger(__name__)

#: After so long in the dark, in seconds, the traps are taken to be empty.
RESTED = 10 * 3600
#: Light that is not on record is reported when it can have fallen on the detector no longer than
#: this before a frame, in seconds.
MATTERS = 2 * 3600
#: The order in which a star is exposed at its two nod positions.
NODS = "A1", "B1", "B2", "A2"


@contextmanager
def replayed(lines, calibration=None):
    """Raw-frame steps one and two on the frames of ``lines``, a list of tuples of paths.

    The traps are followed through the night: through all raw frames in the folders of the given
    ones, in the order of time. Where a frame of a star is missing, the last one at its nod position
    stands in for it (:func:`_stand_ins`). The given frames are written to a temporary folder, each a
    FITS file with the name and the header of its raw file (and the card ``PERSIST``) that holds the
    light, its variance, the error of the correction, the saturated pixels, and the correction itself.
    The folder is there as long as the context lasts.

    With a ``calibration`` a star's own afterglow says how strong the traps are in the pixels under it,
    and the correction of its frames is adjusted (:func:`~decanter.v2.afterglow.strength`). All frames of
    the star in the folder take part in that, given or not, up to its last one. So a frame comes out the
    same whichever others are given. While the traps are empty the light limits how much they catch, and
    not their number. So the first frame of a star takes a third of the adjustment, the eighth four
    fifths.

    Gives ``(lines, messages)``: the lines with the paths of these files, and what is not on record. A
    frame that cannot be read keeps its own path, so that only its own line fails.
    """
    given = {path for line in lines for path in line}
    messages, written = [], {}
    if calibration is not None:
        slit, flat = slit_pixels(calibration), calibration["c7"]["flat"]
    with tempfile.TemporaryDirectory() as folder:
        for night in _nights(given):
            followed = _followed(night, given, stars=calibration is not None)
            if not followed:
                continue
            frames = _whole(followed)
            messages += _not_on_record(frames, given)
            # for stars the temperature of the whole night, which is the same whatever is given
            headers = (followed if calibration is None else night).values()
            traps = trap_map(np.median([header["T_ARRAY"] for header in headers]))
            state, last = (np.zeros(traps["room"].shape), np.zeros(traps["share"].shape)), None
            # of every star: what its frames say about the traps, how many they are, and their files
            stars = {str(_light_of(night[path])): [0, 0, {}] for path in given.intersection(night)}
            for path, header, stands_in in frames:
                try:
                    image = read_image(path)
                except (OSError, TypeError):  # a file that was cut off
                    messages.append(f"{path} cannot be read. The light it had is not counted.")
                    continue
                read_noise, time = READ_NOISE[header["NDR"]], _exposure_time(header)
                image, saturated = jit(nonlinearity)(image, header["NDR"], time)
                flux, var, _ = jit(sky_subtraction)(image, read_noise=read_noise)
                times = light_times(header, last)
                light, var, error, state = jit(persistence)(flux, var, times, traps, state)
                last, star = header, str(_light_of(header))
                if stands_in:
                    continue
                if calibration is not None and star in stars:
                    beside = str(header.get("NODPOS")).startswith("S")
                    images = map(np.asarray, (light, var, light - flux, flat))
                    stars[star][0] += look(*images, slit, star=not beside)
                    stars[star][1] += 1
                log.info("traps followed through %s", path.stem)
                if path in given:
                    header = header.copy()
                    header["PERSIST"] = True, "persistence corrected (_r2)"
                    images = *map(np.float32, (light, var, error)), np.uint8(saturated)
                    images = *images, np.float32(light - flux)
                    hdus = [fits.PrimaryHDU(images[0], header), *map(fits.ImageHDU, images[1:])]
                    written[path] = Path(folder) / path.name
                    fits.HDUList(hdus).writeto(written[path])
                    stars[star][2][written[path]] = stars[star][1]
            for sums, _, files in stars.values() if calibration is not None else ():
                more = np.float32(strength(sums, slit, light.shape) - 1) if files else 0
                for file, frame in files.items():
                    with fits.open(file, mode="update", memmap=False) as hdus:
                        hdus[0].data = hdus[0].data + frame / (frame + 2) * more * hdus[4].data
        yield [tuple(written.get(path, path) for path in line) for line in lines], messages


def night_of(paths):
    """The raw frames that step ``_r2`` reads for ``paths``: those and all before them in the night."""
    given = set(paths)
    return [path for night in _nights(given) for path in _followed(night, given)]


def _nights(given):
    """``[{path: header}, ...]``, for each night the raw frames in the folders of the ``given`` ones in
    the order of time. A night begins with the first frame after a long time in the dark. Files that are
    not there, or have no header, are left out."""
    headers = {}
    for path in given.union(*(folder.glob("WINA*.fits") for folder in {path.parent for path in given})):
        with suppress(OSError):
            headers[path] = fits.getheader(path)
    nights, end = [], -np.inf
    for path in sorted(headers, key=lambda path: _clock(headers[path])[0]):
        start = _clock(headers[path])[0]
        if start - end > RESTED:
            nights.append({})
        nights[-1][path] = headers[path]
        end = _clock(headers[path])[1]
    return nights


def _followed(night, given, stars=False):
    """The frames of a night up to the last of the ``given`` ones, or with ``stars`` to the last frame of
    their stars. None if none is given."""
    last = given.intersection(night)
    if stars:
        lights = [_light_of(night[path]) for path in last]
        last = {path for path, header in night.items() if _light_of(header) in lights}
    night = dict(night)
    while night and next(reversed(night)) not in last:
        night.popitem()
    return night


def _whole(night):
    """``[(path, header, stands_in), ...]``, the frames of a night, and where one of a star is missing the
    frame that stands in for it."""
    frames, last = [], {}
    for path, header in night.items():
        if frames:
            frames += _stand_ins(frames[-1][1], header, last)
        frames.append((path, header, False))
        last[str(_light_of(header)), str(header.get("NODPOS"))[0]] = path, header
    return frames


def _stand_ins(before, after, last):
    """What takes the place of the frames that are missing between two frames of a star: for each of them
    the last one at the nod where it was, with a header that has its name and its time.

    The nods are known when the two frames are as far apart in the order A1, B1, B2, A2 as in their
    numbers, and when the time between them leaves room for that many exposures and no more. On five
    nights the frame after the next nod kept 1.2 to 2.6 % of the star's light at the place that it had
    left, because a missing frame was not counted. With one that stands in it is within 0.4 % of zero.

    Args:
        before, after: headers of the frames on both sides.
        last: ``{(star, letter of the nod): (path, header)}``, the last frame at each nod.
    """
    number, star = int(before["FRAMEID"][4:]), str(_light_of(after))
    lost = int(after["FRAMEID"][4:]) - number - 1
    if lost < 1 or before.get("NODPOS") not in NODS or str(_light_of(before)) != star:
        return []
    nods = [NODS[(NODS.index(before["NODPOS"]) + step) % 4] for step in range(1, lost + 2)]
    frames = [last.get((star, nod[0])) for nod in nods[:-1]]
    if nods[-1] != after.get("NODPOS") or None in frames:
        return []
    now, lengths = _clock(before)[1], [np.ptp(_clock(header)) for _, header in frames]
    pause = (_clock(after)[0] - now - sum(lengths)) / (lost + 1)
    if not 0 <= pause < SAME_LIGHT:
        return []
    stand_ins = []
    for (path, header), length, nod in zip(frames, lengths, nods, strict=False):
        header, number, later = header.copy(), number + 1, now + pause - _clock(header)[0]
        for key in ("UT-STR", "UT-END", "ACQTIME1"):  # in seconds, on the day of the frame that it is
            header[key] = f"0:0:{_seconds(header[key]) + later:.2f}"
        header["FRAMEID"], header["NODPOS"] = f"WINA{number:08d}", nod
        stand_ins.append((path, header, True))
        now += pause + length
    return stand_ins


def _not_on_record(frames, given):
    """What the folder does not say about the light that the detector saw shortly before a given frame."""
    messages = []
    paths, headers, _ = zip(*frames, strict=True)
    starts = np.array([_clock(header)[0] for path, header, not_it in frames if path in given and not not_it])

    def matters(moment):
        return ((starts >= moment) & (starts < moment + MATTERS)).any()

    first = headers[0]
    if first.get("NODPOS", "NA") != "NA" and matters(_clock(first)[0]):  # a star, not a test or a lamp
        messages.append(
            f"{paths[0].stem}, a star, is the first frame of the night in {paths[0].parent}. The traps "
            "are taken to be empty then. If the detector saw light before, the next frames keep some "
            "of its afterglow and come out up to a few per cent too bright."
        )
    for path, header, stands_in in frames:
        if stands_in and matters(_clock(header)[0]):
            messages.append(
                f"{header['FRAMEID']} is missing. {path.stem}, the last frame at its nod position, stands "
                "in for it when the traps are followed."
            )
    for path, before, after in zip(paths[1:], headers[:-1], headers[1:], strict=True):
        missing = int(after["FRAMEID"][4:]) - int(before["FRAMEID"][4:]) - 1
        idle = _clock(after)[0] - _clock(before)[1]
        if missing > 0 and idle > 60 and matters(_clock(after)[0]):
            messages.append(
                f"{missing} frame{'s are' * (missing > 1) or ' is'} missing before {path.stem}, in "
                f"{idle / 60:.0f} minutes. The light of that time is not counted, and the next frames "
                "may keep an afterglow of a per cent or two of the star."
            )
    return messages
