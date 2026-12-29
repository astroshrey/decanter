"""A night followed through the detector's traps, frame after frame (:mod:`decanter.v2.replay`)."""

import numpy as np
import pytest
from astropy.io import fits

from decanter.v2 import replay
from decanter.v2.r1_nonlinearity import nonlinearity
from decanter.v2.r2_persistence import _light_of, light_times, persistence
from decanter.v2.s1_sky_subtraction import READ_NOISE, sky_subtraction

ROWS = 6  # made-up frames have all columns, because the response of a pixel goes by its column
SHAPE = (ROWS, 2048)


def _small_traps(kelvin=78.0):
    flat = np.ones(SHAPE)
    room = np.array([1200.0, 2400.0, 2400.0])[:, None, None] * flat
    release = np.array([76000.0, 5300.0, 370.0])[:, None, None] * flat
    share = 0.25 * np.exp(0.01 * (kelvin - 78.0)) * flat
    return dict(share=share, room=room, release=release, leak=0.3, haste=10.0, error=0.1 * flat)


def _write(folder, number, minute, level=1000.0, star="STAR-1", nod="A1", kind="OBJECT", kelvin=78.0):
    """A made-up raw frame of 300 s that starts so many minutes into the night, as the camera names it."""
    clock = lambda m: f"{int(m // 60) % 24:02d}:{int(m % 60):02d}:{60 * (m % 1):05.2f}"  # noqa: E731
    day = "2025-01-02" if minute < 24 * 60 else "2025-01-03"
    rng = np.random.default_rng(number)
    header = fits.Header(
        {
            "FRAMEID": f"WINA{number:08d}", "DATE-OBS": day, "UT-STR": clock(minute),
            "UT-END": clock(minute + 5.36), "ACQTIME1": f"{day}-{clock(minute + 5.36)}",
            "CXPTIME": 300.0, "NDR": 8, "OBJECT": star, "NODPOS": nod, "DATA-TYP": kind,
            "SLIT": 100, "INSTMODE": "HIRES-Y", "CMPLAMP": "off", "INSFLAT": "off", "T_ARRAY": kelvin,
        }
    )  # fmt: skip
    path = folder / f"WINA{number:08d}.fits"
    image = rng.normal(level, 10, SHAPE).astype(np.float32)
    fits.PrimaryHDU(image, header).writeto(path, overwrite=True)
    return path


def _headers(paths):
    return {path: fits.getheader(path) for path in paths}


@pytest.fixture
def night(tmp_path, monkeypatch):
    """Two blank frames in the afternoon, and after a pause of eight hours a star at A, B, B, A."""
    monkeypatch.setattr(replay, "trap_map", _small_traps)
    monkeypatch.chdir(tmp_path)
    blank = [_write(tmp_path, k, 10 + 6 * k, 5.0, "OBJECT", "NA", "TEST") for k in (1, 2)]
    star = [_write(tmp_path, 3 + k, 520 + 6 * k, nod=n) for k, n in enumerate(("A1", "B1", "B2", "A2"))]
    return blank + star


def test_a_night_is_followed_in_the_order_of_time(night):
    """The frames that were asked for come out as the steps make them when all frames before them, asked
    for or not, go through one after the other."""
    asked = [(night[3], night[2]), (night[4],)]
    traps, last = _small_traps(), None
    state = np.zeros((3, *SHAPE)), np.zeros(SHAPE)
    expected = {}
    for path in night[:5]:
        image, header = fits.getdata(path).astype(float), fits.getheader(path)
        charge, saturated = nonlinearity(image, 8, 300.0)
        flux, var, _ = sky_subtraction(charge, read_noise=READ_NOISE[8])
        light, var, error, state = persistence(flux, var, light_times(header, last), traps, state)
        expected[path.name], last = (light, var, error, saturated, light - flux), header
    with replay.replayed(asked) as (lines, messages):
        assert messages == []
        assert [[p.name for p in line] for line in lines] == [[p.name for p in line] for line in asked]
        for path in {path for line in lines for path in line}:
            with fits.open(path) as hdus:
                assert hdus[0].header["PERSIST"] and hdus[0].header["FRAMEID"] == path.stem
                got = [hdu.data for hdu in hdus]
            for ours, theirs in zip(got, expected[path.name], strict=True):
                assert np.allclose(ours, theirs, rtol=1e-6)
    assert not lines[0][0].exists()  # nothing is left behind


def test_a_star_says_how_strong_its_traps_are(night, monkeypatch):
    """All frames of the star are looked at, and in those that were asked for the correction is as much
    stronger as the star says, in its first frames less than that. Without a calibration nothing is
    looked at."""
    looked, flat = [], np.ones(SHAPE)

    def look(light, var, change, flat, slit, star):
        looked.append((light.mean(), star))
        return np.ones(3)

    monkeypatch.setattr(replay, "slit_pixels", lambda calibration: "the slit")
    monkeypatch.setattr(replay, "look", look)
    monkeypatch.setattr(replay, "strength", lambda sums, slit, shape: np.full(shape, 1 + sums[0] / 10))
    asked, light = [(night[4], night[5])], []
    for calibration in (None, {"c7": {"flat": flat}}):
        with replay.replayed(asked, calibration) as (lines, _):
            light.append([[fits.getdata(path, k) for k in (0, 4)] for path in lines[0]])
        assert len(looked) == (0 if calibration is None else 4)  # A, B, B and A, not the blank frames
    assert all(star for _, star in looked)
    for frame, (before, change), (after, _) in zip((3, 4), *light, strict=True):  # the third and the last
        assert np.abs(change).max() > 5
        assert np.allclose(after, before + 0.4 * frame / (frame + 2) * change, rtol=1e-6)


def test_a_frame_comes_out_the_same_whichever_others_are_given(night, tmp_path, monkeypatch):
    """What a star says about its traps comes from all its frames, also those after the last given one. A
    later star does not matter either, although the detector is warmer then."""
    later = [_write(tmp_path, 7 + k, 544 + 6 * k, star="STAR-2", kelvin=80.0) for k in range(8)]
    monkeypatch.setattr(replay, "slit_pixels", lambda calibration: "the slit")
    monkeypatch.setattr(replay, "look", lambda light, *rest, star: np.full(3, light.std()))
    monkeypatch.setattr(replay, "strength", lambda sums, slit, shape: np.full(shape, 1 + sums[0] / 100))
    got = []
    for asked in ([(night[2],)], [(path,) for path in night[2:]], [(night[2],), (later[-1],)]):
        with replay.replayed(asked, {"c7": {"flat": np.ones(SHAPE)}}) as (lines, messages):
            assert messages == []
            got.append([fits.getdata(lines[0][0], k) for k in range(5)])
    alone, *among_others = got
    for images in among_others:
        assert all(np.array_equal(a, b) for a, b in zip(alone, images, strict=True))


def test_a_missing_frame_has_a_stand_in(night, tmp_path):
    """The last one at the nod where the star was, as if it had been exposed again."""
    nods = "A1", "B1", "B2", "A2"
    more = [_write(tmp_path, 7 + k, 544 + 6 * k, 1500.0, nod=nod) for k, nod in enumerate(nods)]
    fits.writeto(more[1], fits.getdata(night[4]), fits.getheader(more[1]), overwrite=True)  # as the last B2

    def after_it():
        with replay.replayed([(more[2], more[3])]) as (lines, messages):
            return [fits.getdata(path) for path in lines[0]], messages

    there, messages = after_it()
    assert messages == []
    more[1].unlink()
    missing, (message,) = after_it()
    assert "WINA00000008 is missing. WINA00000005, the last frame at its nod position" in message
    assert np.allclose(there, missing, rtol=1e-6)


def test_when_nothing_stands_in(night, tmp_path):
    """The numbers, the nods and the clock have to agree that a whole exposure of the star is missing."""

    def between(minute, number=6, before=night[3], **how):
        path = _write(tmp_path, number, minute, **how)
        last = {(str(_light_of(h)), h["NODPOS"][0]): (p, h) for p, h in _headers(night[2:5]).items()}
        return replay._stand_ins(fits.getheader(before), fits.getheader(path), last)

    # B1 at 526 minutes is number 4. The next one that is there is A2 at 538, and B2 is missing
    ((path, header, _),) = between(538, nod="A2")
    assert path == night[4] and (header["FRAMEID"], header["NODPOS"]) == ("WINA00000005", "B2")
    assert between(538, nod="B2") == []  # the exposure that has this number was aborted
    assert between(538, nod="A2", star="STAR-2") == []
    assert between(545, nod="A2") == [] and between(534, nod="A2") == []  # too much time, and too little
    assert between(532, number=5, nod="B2") == []  # nothing is missing


def test_which_frames_count(night, tmp_path):
    """All frames of the night up to the last one asked for, or for a star that calibrates its traps up to
    its own last one, and none from before a night's rest."""
    assert replay.night_of([night[4]]) == night[:5]
    assert replay.night_of([night[1]]) == night[:2]
    _write(tmp_path, 8, 560, star="STAR-2")
    for asked, frames in ((night[2], night), (night[0], night[:2])):
        (whole,) = replay._nights({asked})
        assert list(replay._followed(whole, {asked}, stars=True)) == frames
    evening = _write(tmp_path, 9, 520 + 24 * 60)  # a day later
    assert replay.night_of([evening]) == [evening]
    assert replay.night_of([evening, night[2]]) == [*night[:3], evening]
    (tmp_path / "WSVA00000001.fits").write_bytes(b"an image of the slit viewer")
    assert replay.night_of([night[4]]) == night[:5]


def test_what_is_not_on_record(night, tmp_path):
    """A missing exposure is named, and so is a night that begins with a star. An aborted exposure that
    left no gap is not, nor is one long before the frames that were asked for."""
    night[3].unlink()
    with replay.replayed([(night[4],)]) as (_, messages):
        (message,) = messages
        assert "1 frame is missing before WINA00000005, in 7 minutes" in message
    for path in night[:2]:
        path.unlink()
    with replay.replayed([(night[2],)]) as (_, messages):
        (message,) = messages
        assert "WINA00000003, a star, is the first frame of the night" in message
    late = _write(tmp_path, 8, 900, 5.0, kind="TEST")
    with replay.replayed([(late,)]) as (_, messages):
        assert [m.split(",")[0] for m in messages] == ["1 frame is missing before WINA00000008"]


def test_a_file_that_was_cut_off(night):
    """It is named and left out, and the frames after it still come out."""
    night[3].write_bytes(night[3].read_bytes()[:20_000])
    with pytest.warns(match="truncated"), replay.replayed([(night[4],)]) as (lines, messages):
        assert lines[0][0].exists()
        assert len(messages) == 1 and f"{night[3]} cannot be read" in messages[0]


def test_a_frame_that_is_not_there(night, tmp_path):
    """It is handed on as it was given, so that its own line fails, and the others come out. A file
    without a header, as a download leaves it that was broken off, is not followed."""
    gone, empty = tmp_path / "WINA00000077.fits", tmp_path / "WINA00000007.fits"
    empty.write_bytes(b"")
    with replay.replayed([(night[2],), (gone, night[3]), (empty,)]) as (lines, messages):
        assert messages == [] and lines[0][0] != night[2] and lines[0][0].exists()
        assert lines[1] == (gone, lines[1][1]) and lines[1][1].exists() and lines[2] == (empty,)


def test_the_traps_are_those_at_the_temperature_of_the_night(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(replay, "trap_map", lambda kelvin: asked.append(kelvin) or _small_traps(kelvin))
    paths = [_write(tmp_path, k, 10 + 6 * k, kind="TEST", kelvin=79.9 + 0.01 * k) for k in (1, 2, 3)]
    with replay.replayed([(paths[2],)]):
        assert asked == [pytest.approx(79.92)]
