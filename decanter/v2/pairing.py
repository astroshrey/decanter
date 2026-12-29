"""The sky frame of every frame, found by the headers: :func:`pair_frames`."""

import warnings
from datetime import date

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from decanter.v2.s1_sky_subtraction import _exposure_time, _seconds

#: Where the star is for each letter of ``NODPOS``, in units of ``NODAMP`` from ``NODOFS1``.
NOD = {"A": -0.5, "B": 0.5, "O": 0.0}
#: The place of a star that is not on the slit, arcsec: far from any other.
OFF = 99.0
#: In its sky frame the star is at least this far along the slit from where a frame has it, arcsec.
#: Observers nod by 5, and by no less than 4.
APART = 3.5
#: Two frames are of one star when they have the same ``OBJECT`` and point this close, arcsec. When
#: a star is acquired again, the pointing in the header moves by up to 30.
SAME_STAR = 60
#: No more than this lies between a frame and its sky frame, seconds from the end of one exposure to
#: the start of the other.
REACH = 900


def pair_frames(files):
    """Find the sky frame of every frame in a list, by the headers.

    :func:`~decanter.reduce` does this with every plain list of frames. Called
    by hand it shows the pairs before anything is reduced, and they can be
    changed::

        pairs = decanter.pair_frames(files)  # [(frame, sky frame), ...]
        redux = decanter.reduce(pairs, calibration)

    A sky frame is an exposure in which the star is somewhere else. Which ones
    are is read from the header of each frame, never from the order of the
    list, so the pairs stay in step when an A or a B is missing.

    **Where the star is.** In ``NODPOS``, A and B are ``NODAMP`` arcsec apart
    along the slit, half of it on either side of ``NODOFS1``, and O is at
    ``NODOFS1``. For S, the sky frame of an object-sky-object sequence, the
    telescope moves across the slit, and there is no star on it.

    **What can be the sky frame of a frame.** An exposure of the same star, by
    ``OBJECT`` and by where the telescope points, that has it at least 3.5
    arcsec away or off the slit, and that is at least half as long. No more
    than a quarter of an hour may lie between the two. After that the sky
    lines have changed by some 5 to 10 %, and a frame reduced on its own keeps
    1 to 5 % of them.

    **Which one it gets.** The nearest in time. One that is ``r`` times as long
    or as short counts as ``r**2`` times as far away. An A and a B that are the
    nearest to each other are partners, each the other's sky frame, and so are
    two in a row that are left over. That takes ABBA and ABAB two by two. An O
    gets the S next to it, and an S serves the O on either side.

    **When its partner is missing**, or was cut short, a frame gets the nearest
    sky frame all the same and shares it with another. A Warning names both.
    Warnings also name the frames for which there is no sky frame, and those
    whose ``NODPOS`` does not say where the star is.

    Args:
        files: the paths of raw frames, in any order.

    Returns:
        ``[(frame, sky frame), ...]`` in the order of ``files``, for
        :func:`~decanter.reduce`. A frame without a sky frame stands alone,
        ``(frame,)``. The S frames are not reduced themselves and have no
        entry. A single frame is returned as it is.
    """
    pairs, messages = _pair(files)
    for message in messages:
        warnings.warn(message, stacklevel=2)
    return pairs


def _pair(files):
    """:func:`pair_frames`, with its Warnings as a list of messages."""
    files = list(files)
    if len(files) < 2:
        return [(file,) for file in files], []
    header = {file: fits.getheader(file) for file in files}
    in_time = sorted(header, key=lambda file: _middle(header[file]))
    headers = [header[file] for file in in_time]
    star = np.array([str(h.get("OBJECT")) for h in headers])
    at = SkyCoord(
        [h["RA"] for h in headers], [h["DEC"] for h in headers], unit=("hourangle", "deg")
    )
    place = np.array([_place(h) for h in headers])
    exposure = np.array([_exposure_time(h) for h in headers])
    middle = np.array([_middle(h) for h in headers])

    # [frame, sky frame]: whether the one can have the other, and how far it is
    apart = np.abs(middle[:, None] - middle)
    usable = (
        (place[:, None] != OFF)
        & (np.abs(place[:, None] - place) >= APART)
        & (star[:, None] == star)
        & (at[:, None].separation(at).arcsec < SAME_STAR)
        & (exposure >= exposure[:, None] / 2)
        & (apart - (exposure[:, None] + exposure) / 2 <= REACH)
    )
    ratio = np.maximum(exposure[:, None] / exposure, exposure / exposure[:, None])
    far = np.where(usable, apart * ratio**2, np.inf)

    def name(a):
        cut_short = ", cut short" if exposure[a] < headers[a]["CXPTIME"] else ""
        return f"{headers[a]['FRAMEID']} ({headers[a].get('NODPOS')}{cut_short})"

    sky = _partners(far)
    found, shared, without, unknown = {}, [], [], []
    for a, file in enumerate(in_time):
        if place[a] == OFF:  # a sky frame is not reduced itself
            continue
        b = sky.get(a)
        if b is None and usable[a].any():
            b = far[a].argmin()
            if place[b] != OFF or abs(a - b) > 1:
                shared.append(f"{name(a)} takes {name(b)}")
        elif b is None:
            (unknown if np.isnan(place[a]) else without).append(name(a))
        found[file] = (file,) if b is None else (file, in_time[b])

    messages = []
    if shared:
        messages.append(
            "These frames have no partner, which may be missing or cut short. They get the nearest sky "
            f"frame, which another frame may have too: {'; '.join(shared)}."
        )
    if without:
        messages.append(
            f"These frames have no sky frame, because no other within {REACH // 60} minutes has the "
            f"star elsewhere on the slit and at least half their exposure: {', '.join(without)}."
        )
    if unknown:
        messages.append(
            "These frames have no sky frame, because their NODPOS does not say where the star is: "
            f"{', '.join(unknown)}."
        )
    return [found[file] for file in files if file in found], messages


def _partners(far):
    """The frames that are each other's sky frame, ``{frame: sky frame}``, from the distances of all.

    They are the nearest to each other, or about as near: in ABAB the frames before and after a frame
    both are, and the pairs are taken in the order of time. Those of two frames in a row come first,
    and last those of two in a row that were left over because the second was late.
    """
    both = np.triu(np.isfinite(far) & np.isfinite(far.T))
    in_a_row = np.eye(len(far), k=1, dtype=bool)

    def near(times):
        """No further apart than so many times the distance of the nearest frame, for both."""
        limit = times * far.min(axis=1)
        return both & (far <= limit) & (far <= limit[:, None])

    sky = {}
    for pairs in (near(1.25) & in_a_row, near(1.25), near(2) & in_a_row):
        for a, b in np.argwhere(pairs):
            if a not in sky and b not in sky:
                sky[a], sky[b] = b, a
    return sky


def _middle(header):
    """The middle of the exposure, in seconds."""
    day = date.fromisoformat(header["DATE-OBS"]).toordinal()
    return 86400 * day + _seconds(header["UT-STR"]) + _exposure_time(header) / 2


def _place(header):
    """Where the star is along the slit, arcsec from the middle, or NaN if the header does not say."""
    letter = str(header.get("NODPOS"))[:1]
    if letter == "S":
        return OFF
    # a NODPOS that was typed by hand comes without the other two, and has the star at the usual place
    amplitude, offset = (
        usual if isinstance(header.get(key, ""), str) else header[key]
        for key, usual in (("NODAMP", 5.0), ("NODOFS1", 0.0))
    )
    return offset + NOD.get(letter, np.nan) * amplitude
