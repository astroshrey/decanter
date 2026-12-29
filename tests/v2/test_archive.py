"""``read_archive`` and ``read_archive_lamp``: a WARP calibration set for steps five and six.

The factor on the tilt that comes out of a set is held against the lamp frame WARP made
the set from, in the eight sets where that frame is known: six in the archive, whose raw
frames are on this machine, and the rebuilt HIRES-J and WIDE sets. The trace is held
against WARP's own and against real stars. What step six makes of the lamp spectra is
tested in ``test_c6_wavelength_solution.py``.
"""

import numpy as np
import pytest

from decanter.calib import Calibration
from decanter.v2 import archive
from decanter.v2.archive import read_archive, read_archive_lamp
from decanter.v2.io import read_image
from tests.v2 import cases, v111
from tests.v2.test_c2_order_trace import _straight
from tests.v2.test_c5_rectification_map import PER_SCALE, _map, _night, _run, _warp_trace

# decanter v1.1.1, the reference these tests compare with
gsurfit = v111.module("utils.gsurfit_exact")
GsSurface, gs_vector = gsurfit.GsSurface, gsurfit.gs_vector

#: Sets of the archive that WARP made from the raw frames of a night on this machine.
SAME_FRAMES = {
    "calibration_LCO23a_setting2_HIRES-Y100": "2023_06_04",
    "calibration_LCO23a_setting7_HIRES-Y100": "2023_06_11",
    "calibration_LCO25a_setting4_HIRES-Y100": "2025_02_13",
    "calibration_LCO25b_setting2_HIRES-Y100": "2025_08_06",
    "calibration_LCO25c_setting4_HIRES-Y100": "2025_10_02",
    "calibration_LCO26a_setting1_HIRES-Y100": "2026_06_21",
}


#: Sets with orders where the tied trace leaves WARP's by up to a pixel (161, 177, 181 in the first,
#: 132 and 133 in the second), and how much closer a star has to be to the tied one.
STARS = {
    "calibration_LCO26a_setting4_HIRES-Y100": 0.5,
    "calibration_LCO26a_setting3_HIRES-J100": 0.85,
}


def _mode(name):
    return name.split("_")[-1].rstrip("0123456789")


@pytest.mark.parametrize("name", cases.ARCHIVE)
def test_every_archive_set_gives_a_map(name):
    """All 20 sets, in the three modes: the trace is WARP's in the middle of the orders, and the
    factor is one the lamp could have."""
    mode, directory = _mode(name), cases.archive_set(name)
    trace, arc = read_archive(directory)
    assert list(trace) == list(cases.ORDERS[mode])
    warp = _warp_trace(Calibration.from_dir(directory))
    off = np.array([trace[m] - warp[m] for m in trace])[:, 700:1500]
    assert np.abs(off).max() < (0.4 if mode == "HIRES-J" else 0.1)  # order 132 is WARP's worst
    assert np.median(np.abs(off)) < 0.02
    assert (
        arc.shape == (2048, 2048) and arc.min() == 0 and arc.max() == pytest.approx(1000, rel=0.01)
    )
    m = _run(arc, trace, mode)
    assert 0.995 < m.scale < 1.002
    assert all(np.isfinite(y).all() for y in m.y.values())


@pytest.mark.parametrize("name", SAME_FRAMES)
def test_factor_is_the_lamps(name):
    """Within 60 m/s between the nods."""
    trace, arc = read_archive(cases.archive_set(name))
    difference = _run(arc, trace, "HIRES-Y").scale - _night(SAME_FRAMES[name])[2]
    assert abs(difference) * PER_SCALE["HIRES-Y"] < 60


@pytest.mark.parametrize("case", list(cases.CALIBRATION.values())[1:], ids=["HIRES-J", "WIDE"])
def test_factor_is_the_lamps_in_the_other_modes(case):
    # in HIRES-J WARP followed a neighbouring pinhole in the orders left out here
    orders = range(132, 144) if case.mode == "HIRES-J" else None
    trace, arc = read_archive(cases.need(case.root / "set"), orders)
    assert abs(_run(arc, trace, case.mode).scale - _map(case).scale) * PER_SCALE[case.mode] < 60


@pytest.mark.parametrize(
    "name", ["LCO25b_setting2_HIRES-Y100", "LCO26a_setting3_HIRES-J100", "LCO24b_setting4_WIDE100"]
)
def test_lines_are_painted_along_warps_surfaces(name):
    """The brightest pixels of the image lie where WARP's surface says, by v1.1.1's exact evaluator."""
    directory = cases.archive_set(f"calibration_{name}")
    trace, arc = read_archive(directory)
    calibration = Calibration.from_dir(directory)
    warp = _warp_trace(calibration)
    for order in list(trace)[1::6]:
        surface = GsSurface.from_fc_file(calibration.fc_dir / f"fc{calibration.fc_refname}_{order}")
        y, x = np.nonzero((arc > 990) & (np.abs(np.arange(2048) - trace[order][:, None]) < 25))
        cut = max(int(warp[order][0] + 1 - 100), 1)
        row = gs_vector(surface, x + 1.0 - cut + 1, y + 1.0) - 1
        from_line = (row - archive.FIRST) % archive.SPACING - archive.SPACING / 2
        assert len(y) > 50 and np.abs(from_line).max() < 0.15
        assert archive.FIRST < row.min() and row.max() < archive.LAST


@pytest.mark.parametrize("name", cases.ARCHIVE)
def test_lamp_spectra_come_with_their_detector_rows(name):
    """Read back through WARP's surface, by v1.1.1's exact evaluator, each row is WARP's again."""
    directory = cases.archive_set(name)
    flux, mask, row = read_archive_lamp(directory)
    calibration = Calibration.from_dir(directory)
    warp = _warp_trace(calibration)
    trace = read_archive(directory)[0]
    spectra = read_image(calibration.comp)
    step = 1.0 if _mode(name) == "WIDE" else 0.5
    for i, m in enumerate(cases.ORDERS[_mode(name)]):
        assert np.array_equal(flux[m][:, 0], spectra[i]) and flux[m].shape == mask[m].shape
        assert not mask[m].any() and (np.diff(row[m]) > 0).all()
        on = (row[m] > 0) & (row[m] < 2047)
        assert on.mean() > 0.99
        surface = GsSurface.from_fc_file(calibration.fc_dir / f"fc{calibration.fc_refname}_{m}")
        cut = max(int(warp[m][0] + 1 - 100), 1)
        x = np.interp(row[m][on], np.arange(2048), trace[m])
        rectified = gs_vector(surface, x + 1 - cut + 1, row[m][on] + 1) - 1
        assert np.abs(rectified - step * np.arange(len(on))[on]).max() < 0.01


@pytest.mark.parametrize("name", STARS)
def test_tied_trace_follows_real_stars(name):
    """Midway between the A and the B image of a star is one place on the slit, in every order.

    Row by row, each order is compared with a straight line through the five orders on either
    side of it. Where the tied trace leaves WARP's by more than 0.15 pixels, the stars are on
    the tied one.
    """
    directory = cases.archive_set(name)
    trace, warp = read_archive(directory)[0], _warp_trace(Calibration.from_dir(directory))
    orders, rows = np.array(list(trace), float), np.arange(125, 1950, 50)
    tied, own = (np.stack([t[m] for m in trace]) for t in (trace, warp))
    middle = np.mean([_star(_mode(name), nod, own, rows) for nod in "AB"], axis=0)
    apart = (own - tied)[:, rows]
    changed = (np.abs(apart) > 0.15) & np.isfinite(middle)
    left = {}
    for kind, place in (("tied", middle + apart), ("warp", middle)):
        off = []
        for i, j in np.argwhere(changed):
            near = [
                k
                for k in range(max(i - 5, 0), min(i + 6, len(orders)))
                if k != i and np.isfinite(place[k, j])
            ]
            line = np.polyfit(orders[near], place[near, j], 1)
            off.append(place[i, j] - np.polyval(line, orders[i]))
        left[kind] = np.sqrt(np.mean(np.square(off)))
    assert changed.sum() >= 5 and left["tied"] < 0.2 and left["tied"] < STARS[name] * left["warp"], left


def _star(mode, nod, trace, rows):
    """Where the star of one nod position is, from the trace, ``[order, row]``; NaN where it is faint."""
    raw = [[read_image(path) for path in cases.star_frames(f"tied_{mode}_{n}")] for n in "AB"]
    assert list(map(len, raw)) == [8, 8]
    a, b = (np.median(frames, axis=0) for frames in raw)
    image, start = (a - b, -17.0) if nod == "A" else (b - a, 15.0)
    u = np.arange(-32, 33)
    place = np.full((len(trace), len(rows)), np.nan)
    for i, centre in enumerate(trace):
        light = _straight(image, centre, u)
        for j, row in enumerate(rows):
            profile = np.median(light[row - 25 : row + 25], axis=0)
            at = start
            for _ in range(12):  # centroid under a Gaussian window that moves with it
                window = np.clip(profile, 0, None) * np.exp(-(((u - at) / 4) ** 2) / 2)
                at += 1.6 * (np.sum(window * u) / max(window.sum(), 1e-9) - at)
            if np.interp(at, u, profile) > 10 * 1.48 * np.median(np.abs(np.diff(profile))):
                place[i, j] = at
    return place
