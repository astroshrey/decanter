"""``pair_frames``: which frame is the sky frame of which, by the headers.

* **Made-up nights** of raw frames that are a header only: complete sequences, every way in which
  up to three frames of a sequence can be missing, offsets, exposures that differ or were cut short,
  pauses, two stars, headers that do not say where the star is.
* **reduce** takes the pairs of a plain list from here, and leaves alone what is given as pairs.
* **Real nights**: the pairs of the eight test nights, a night in which two exposures are missing,
  two object-sky-object sequences, and raw images in which the star has to be where the header puts it.
"""

import itertools
import random
import re
import warnings
from datetime import datetime, timedelta

import numpy as np
import pytest
from astropy.io import fits

import decanter
from decanter.v2 import pipeline
from decanter.v2.archive import read_archive
from decanter.v2.io import read_image
from decanter.v2.pairing import OFF, _place
from decanter.v2.s1_sky_subtraction import _exposure_time
from tests.v2 import cases

GAP = 40  # seconds between two exposures of a made-up night


def _night(folder, pattern, **cards):
    """Raw frames that are a header only, one for each word of ``pattern``: its ``NODPOS``.

    They are exposed for 300 s, ``A:60`` for 60 s, and ``A!25`` was cut short after 25 s. In the
    place of ``x`` there is no frame, and ``/20`` is a pause of 20 minutes.
    """
    time = datetime.fromisoformat(cards.pop("start", "2025-08-07T23:40:00"))
    first, paths = cards.pop("first", 1), []
    for word in pattern.split():
        if word[0] == "/":
            time += timedelta(minutes=float(word[1:]))
            continue
        nod, exposure, light = re.fullmatch(r"(\w+):?(\d*)!?(\d*)", word).groups()
        exposure = float(exposure or 300)
        if nod != "x":
            end = time + timedelta(seconds=float(light or exposure) + 12 * 1.47528 + 3.3)
            header = fits.Header({
                "FRAMEID": f"F{first + len(paths)}", "OBJECT": "star", "RA": "10:00:00.0",
                "DEC": "-20:00:00", "NODPOS": nod, "NODAMP": 5.0, "NODOFS1": 0.0, "NDR": 8,
                "CXPTIME": exposure, "DATE-OBS": str(time.date()), "UT-STR": str(time.time()),
                "UT-END": str(end.time()), "ACQTIME1": f"{end.date()}-{end.time()}",
                "PERIOD": "LCO25a", "SETTING": 1, "INSTMODE": "WIDE", "SLIT": 100, **cards,
            })  # fmt: skip
            paths.append(folder / f"{header['FRAMEID']}.fits")
            fits.PrimaryHDU(header=header).writeto(paths[-1], overwrite=True)
        time += timedelta(seconds=float(light or exposure) + GAP)
    return paths


def _paired(files):
    """The pairs, as ``1-2`` for frame F1 with sky frame F2, and the Warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pairs = decanter.pair_frames(files)
    assert all(w.filename == __file__ for w in caught)  # they point at the caller
    text = " ".join("-".join(path.stem[1:] for path in pair) for pair in pairs)
    return text, [str(w.message) for w in caught]


def _named(messages):
    """The numbers of the frames that have no partner or no sky frame, by the Warnings."""
    shared = [m for m in messages if " takes " in m]
    frames = re.findall(r"F(\d+) \([^)]*\) takes", " ".join(shared))
    return {*frames, *re.findall(r"F(\d+) ", " ".join(m for m in messages if m not in shared))}


# --- made-up nights ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern, pairs",
    [
        ("A1 B1 B2 A2 A1 B1 B2 A2", "1-2 2-1 3-4 4-3 5-6 6-5 7-8 8-7"),
        ("A B A B A B", "1-2 2-1 3-4 4-3 5-6 6-5"),
        ("A:15 B:15 B:15 A:15 A:15 B:15", "1-2 2-1 3-4 4-3 5-6 6-5"),
        ("B A A B", "1-2 2-1 3-4 4-3"),
        # an S serves the O on either side, and has no entry
        ("O1 S O2 O1 S O2", "1-2 3-2 4-5 6-5"),
        ("O S", "1-2"),
        ("A1 B1 B2 A2 O1 S O2", "1-2 2-1 3-4 4-3 5-6 7-6"),
        # nor is it a partner: A1 and B1 have each other
        ("S A1 B1 B2 A2", "2-3 3-2 4-5 5-4"),
    ],
)
def test_a_complete_sequence(pattern, pairs, tmp_path):
    assert _paired(_night(tmp_path, pattern)) == (pairs, [])


def test_the_times_need_not_be_even(tmp_path):
    # the second frame of ABAB started 20 s late, and is nearer to the third than to the first
    files = _night(tmp_path, "A /0.33 B A /0.33 B A B")
    assert _paired(files) == ("1-2 2-1 3-4 4-3 5-6 6-5", [])
    # a pause of 10 minutes inside a pair: both frames have a nearer one, which has a partner
    files = _night(tmp_path, "A1 B1 B2 /10 A2 A1 B1 B2 A2")
    assert _paired(files) == ("1-2 2-1 3-4 4-3 5-6 6-5 7-8 8-7", [])


def test_the_order_of_the_list_does_not_count(tmp_path):
    files = _night(tmp_path, "A B B A x B B A O S O")
    _, messages = _paired(files)
    sky = dict(decanter.pair_frames(files))
    shuffled = random.Random(1).sample(files, len(files))
    assert _paired(shuffled)[1] == messages and len(messages) == 1
    assert decanter.pair_frames(shuffled) == [(file, sky[file]) for file in shuffled if file in sky]


def test_missing_frames_move_nobody_else(tmp_path):
    """Up to three of sixteen frames are missing, in every way there is.

    Whoever has a partner keeps it. Two others can become partners. The rest get the nearest frame at
    the other position, or none if that is more than a quarter of an hour away, and are named.
    """
    files = _night(tmp_path, "A1 B1 B2 A2 " * 4)
    at_a = np.array([i % 4 in (0, 3) for i in range(16)])
    partner = [i ^ 1 for i in range(16)]
    checked = 0
    for number in (1, 2, 3):
        for missing in itertools.combinations(range(16), number):
            here = [i for i in range(16) if i not in missing]
            text, messages = _paired([files[i] for i in here])
            named = _named(messages)
            sky = {}
            for pair in text.split():
                frame, *its_sky = (int(k) - 1 for k in pair.split("-"))
                sky[frame] = its_sky[0] if its_sky else None
            assert list(sky) == here
            for i in here:
                nearest = min(abs(i - j) for j in here if at_a[i] != at_a[j])
                partners = sky[i] is not None and sky[sky[i]] == i
                assert (str(i + 1) in named) != partners, (missing, i)
                if partner[i] in here:
                    assert sky[i] == partner[i], (missing, i)
                elif sky[i] is None:
                    assert (nearest - 1) * (300 + GAP) + GAP > 900, (missing, i)
                else:
                    assert at_a[i] != at_a[sky[i]], (missing, i)
                    assert abs(i - sky[i]) <= (2 if partners else 1) * nearest, (missing, i)
                checked += partner[i] not in here
    assert checked > 1500


def test_a_shared_sky_frame_is_reported(tmp_path):
    text, (message,) = _paired(_night(tmp_path, "A1 B1 B2 x A1 B1 x A2"))
    assert text == "1-2 2-1 3-1 4-5 5-4 6-5"
    assert "no partner" in message and "F3 (B2) takes F1 (A1); F6 (A2) takes F5 (B1)." in message
    # an O without an S next to it
    text, (message,) = _paired(_night(tmp_path, "O1 S O2 O1 x O2 O1 S O2"))
    assert text == "1-2 3-2 4-2 5-7 6-7 8-7"
    assert "F4 (O1) takes F2 (S); F5 (O2) takes F7 (S)." in message


def test_partners_are_the_nearest_to_each_other(tmp_path):
    """The third frame is the nearest to the fourth, but nearer itself to the second. After 4 minutes
    they are still partners, after 9 not."""
    assert _paired(_night(tmp_path, "B A B /4 A")) == ("1-2 2-1 3-4 4-3", [])
    text, (message,) = _paired(_night(tmp_path, "B A B /9 A"))
    assert text == "1-2 2-1 3-2 4-3" and _named([message]) == {"3", "4"}


def test_no_sky_frame_within_reach(tmp_path):
    reason = "because no other within 15 minutes has the star elsewhere on the slit"
    # 14 and 16 minutes between the two exposures
    assert _paired(_night(tmp_path, "A /13.33 B")) == ("1-2 2-1", [])
    text, (message,) = _paired(_night(tmp_path, "A /15.34 B"))
    assert text == "1 2" and reason in message and message.endswith(": F1 (A), F2 (B).")
    # that counts from the end of an exposure, however long it is
    assert _paired(_night(tmp_path, "A:1500 B:1500")) == ("1-2 2-1", [])
    # a series at one position
    text, (message,) = _paired(_night(tmp_path, "A1 A2 A1"))
    assert text == "1 2 3" and message.endswith(": F1 (A1), F2 (A2), F3 (A1).")
    # a sky frame that nobody needs
    assert _paired(_night(tmp_path, "S S")) == ("", [])


def test_a_single_frame_is_taken_as_it_is(tmp_path):
    for nod in ("A", "S", "NA"):
        assert _paired(_night(tmp_path, nod)) == ("1", [])
    assert _paired([]) == ("", [])


def test_the_offset_counts(tmp_path):
    """Between two frames of a sequence the observer moves the star along the slit."""

    def two(pattern, *offsets, amplitude=5.0):
        words = zip(pattern.split(), offsets, strict=True)
        frames = [
            _night(tmp_path, f"{'x ' * i}{word}", first=i + 1, NODOFS1=offset, NODAMP=amplitude)[0]
            for i, (word, offset) in enumerate(words)
        ]
        return _paired(frames)[0]

    assert two("A B", 1.0, 1.0) == two("A B", 1.5, 1.5, amplitude=4.0) == "1-2 2-1"
    assert two("A B", -1.0, 1.0) == "1-2 2-1"  # 7 arcsec apart
    assert two("A B", 1.0, -1.0) == "1 2"  # 3
    assert two("A B", 2.5, -2.5) == "1 2"  # both in the middle of the slit
    assert two("A A", -2.5, 2.5) == "1-2 2-1"  # 5
    assert two("O B", -3.0, -1.0) == "1-2 2-1"  # 4.5
    assert two("O A", 0.0, 0.0) == "1 2"  # 2.5
    # the frame at the other position is passed over for one that has the star further away
    assert two("B A A B", -1.0, 1.0, 1.0, 1.0) == "1 2-4 3-4 4-3"


def test_the_exposure_counts(tmp_path):
    # the pairs of a new exposure time do not mix with those of the old one
    assert _paired(_night(tmp_path, "A B B x A:240 B:240"))[0] == "1-2 2-1 3-1 4-5 5-4"
    # a frame that was cut short is no sky frame for its partner, which takes a whole one
    text, (message,) = _paired(_night(tmp_path, "A1 B1!25 B2 A2 A1 B1"))
    assert text == "1-3 2-1 3-4 4-3 5-6 6-5"
    assert "F1 (A1) takes F3 (B2); F2 (B1, cut short) takes F1 (A1)." in message
    # unless hardly anything is missing
    assert _paired(_night(tmp_path, "A1 B1!275 B2 A2")) == ("1-2 2-1 3-4 4-3", [])
    # when the exposure was repeated, the second one is the partner
    text, messages = _paired(_night(tmp_path, "A1 B1!25 B1 B2 A2"))
    assert text == "1-3 2-1 3-1 4-5 5-4" and _named(messages) == {"2"}
    # the time between two exposures is that between their middles: 350 and 290 s here
    assert _paired(_night(tmp_path, "S:200 /1 O S:200"))[0] == "2-3"
    # a longer sky frame can be scaled down, a much shorter one not up
    text, (shared, none) = _paired(_night(tmp_path, "A:20 B"))
    assert text == "1-2 2" and "F1 (A) takes F2 (B)." in shared
    assert none.endswith("at least half their exposure: F2 (B).")
    assert _paired(_night(tmp_path, "A:200 B")) == ("1-2 2-1", [])


def test_only_frames_of_the_same_star(tmp_path):
    def then(pattern, **cards):
        return _night(tmp_path, pattern, first=4, start="2025-08-07T23:57:00", **cards)

    star = _night(tmp_path, "A B B")
    assert _paired(star + then("A"))[0] == "1-2 2-1 3-4 4-3"
    alone = "1-2 2-1 3-1 4"
    assert _paired(star + then("A", OBJECT="other"))[0] == alone
    # observers leave the name as it was, or do not type one
    assert _paired(star + then("A", DEC="-20:02:00"))[0] == alone
    # acquired again, the star is where it was, but the pointing in the header has moved
    assert _paired(star + then("A", DEC="-20:00:30"))[0] == "1-2 2-1 3-4 4-3"


def test_headers_that_do_not_say_where_the_star_is(tmp_path):
    text, (message,) = _paired(_night(tmp_path, "A B NA NA"))
    assert text == "1-2 2-1 3 4"
    assert "NODPOS does not say" in message and message.endswith(": F3 (NA), F4 (NA).")
    # NODPOS typed by hand, as on two nights: the star is where A and B usually are
    assert _paired(_night(tmp_path, "A1 B1", NODAMP="NA", NODOFS1="NA")) == ("1-2 2-1", [])


# --- reduce -------------------------------------------------------------------------------------


def test_reduce_pairs_a_plain_list(tmp_path, monkeypatch):
    seen = []

    def reduce_frame(frame, calibration, sky=None, outdir=None, steps=()):
        seen.append(frame.stem[1:] + (f"-{sky.stem[1:]}" if sky else ""))
        row = {163: np.zeros(3)}
        return (row,) * len(pipeline.RETURNS["s10"])

    def reduced(files, **how):
        seen.clear()
        calibration = {"name": "calibration_LCO25a_setting1_WIDE100", "c7": None}
        redux = decanter.reduce(files, calibration, **how)
        assert [f"F{pair.split('-')[0]}" for pair in seen] == [h["FRAMEID"] for h in redux.headers]
        return " ".join(seen)

    monkeypatch.setattr(pipeline, "reduce_frame", reduce_frame)
    files = _night(tmp_path, "A B B O S O")
    with pytest.warns(UserWarning, match="F3 .B. takes F1 .A.") as caught:
        assert reduced(files, outdir=tmp_path / "out") == "1-2 2-1 3-1 4-5 6-5"
    (warned,) = caught
    assert warned.filename.endswith("test_pairing.py")
    assert (tmp_path / "out" / "warnings.txt").read_text() == f"{warned.message}\n"
    # what is given stays as it is: pairs, a list file, a single frame, and all with pair=False
    a, b, c, _, sky, _ = files
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert reduced(["F1", "F2.fits"], raw=tmp_path) == reduced((a, b)) == "1-2 2-1"
        assert reduced([(a, c), b]) == "1-3 2"
        (tmp_path / "list.txt").write_text("F1 F3\nF2\n")
        assert reduced(tmp_path / "list.txt") == "1-3 2"
        assert reduced(sky) == reduced([sky]) == "5"
        assert reduced(files, pair=False) == "1 2 3 4 5 6"


# --- real nights --------------------------------------------------------------------------------

#: The frames of the test nights whose partner was cut short, and is not used as a sky frame.
CUT_SHORT = {"Y4": 3, "Y3": 2}


@pytest.mark.parametrize("name", cases.DEVELOPMENT)
def test_the_pairs_of_the_test_nights(name):
    """892 frames in the three modes, against the pairs in their list files."""
    case = cases.DEVELOPMENT[name]
    cases.need(case.tree())  # with the list file
    listed = [tuple(cases.need(case.raw(frame)) for frame in pair) for pair in case.pairs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        found = decanter.pair_frames([frame for frame, _ in listed])
    other = [(new, old) for new, old in zip(found, listed, strict=True) if new != old]
    assert len(other) == CUT_SHORT.get(name, 0)
    for (frame, sky), (same_frame, short) in other:
        header, sky_header, short_header = (fits.getheader(path) for path in (frame, sky, short))
        assert frame == same_frame and sky_header["NODPOS"][0] != header["NODPOS"][0]
        assert _exposure_time(short_header) < short_header["CXPTIME"] / 2
        assert _exposure_time(sky_header) == sky_header["CXPTIME"] == header["CXPTIME"]


def test_a_night_with_missing_exposures():
    """An A1 and a B2 are missing. Two by two, everything after them pairs a position with itself,
    which is how 176 frames of this night lost their star."""
    files = cases.star_frames("two_missing")
    after = [new.stem[4:] for old, new in itertools.pairwise(files) if int(new.stem[4:]) > int(old.stem[4:]) + 1]
    with pytest.warns(UserWarning, match="no partner") as caught:
        pairs = decanter.pair_frames(files)
    letters = [[fits.getheader(path)["NODPOS"][0] for path in pair] for pair in pairs]
    assert len(pairs) == len(files) and all(sorted(pair) == ["A", "B"] for pair in letters)
    (message,) = (str(w.message) for w in caught)
    assert len(after) == 2 and re.findall(r"WINA(\d+) \(\w+\) takes", message) == after


@pytest.mark.parametrize("frames", ["object_sky_object_1", "object_sky_object_2"])
def test_an_object_sky_object_night(frames):
    """Every O gets the S that was taken right before or after it, and no S is reduced."""
    files = cases.star_frames(frames)
    nod = {file: fits.getheader(file)["NODPOS"][0] for file in files}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pairs = decanter.pair_frames(files)
    assert [frame for frame, _ in pairs] == [file for file in files if nod[file] == "O"]
    for frame, sky in pairs:
        assert nod[sky] == "S" and abs(int(frame.stem[4:]) - int(sky.stem[4:])) == 1


def test_the_star_is_where_the_header_puts_it():
    """Read from raw images of a star for which the observers changed the offset three times."""
    case, (*files, empty) = cases.OTHER["Y8"], cases.star_frames("changed_offsets")
    trace, _ = read_archive(cases.need(case.calibration_dir))
    rows, x = np.arange(700, 1350), np.arange(-40, 41)

    def slit(path):
        """The slit profile, a median over rows and orders, above the light between the orders."""
        image = read_image(path)
        columns = {m: np.rint(np.asarray(trace[m])[rows]).astype(int) for m in range(161, 175)}
        strips = [np.median(image[rows[:, None], c[:, None] + x], axis=0) for c in columns.values()]
        profile = np.mean(strips, axis=0)
        return _place(fits.getheader(path)), profile - np.median(np.r_[profile[:5], profile[-5:]])

    # A with the offsets 3, 1 and -1, B with 1 and -1, and O with -3
    places, pixels = [], []
    for path in files:
        place, profile = slit(path)
        places.append(place)
        pixels.append(x[np.argmax(profile)])
        assert profile.max() > 1000
    assert places == [0.5, -1.5, -3.5, 3.5, 1.5, -3.0]
    scale, middle = np.polyfit(places, pixels, 1)
    assert abs(scale - 6.3) < 0.5 and abs(middle) < 4  # pixels per arcsec; the middle of the slit
    assert np.abs(np.polyval([scale, middle], places) - pixels).max() < 3
    # the sky frame before that O has no star, only the afterglow of the exposure before it
    sky_place, sky = slit(empty)
    assert sky_place == OFF and sky.max() < 0.1 * profile.max()
