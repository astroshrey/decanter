"""Calibration step five, ``rectification_map``, against the lamp, the night sky, WARP and v1.1.1.

The map says where on the detector each spectral line runs. The judge is the lines
themselves: a Gaussian is fitted to every line in every detector column (``_lines``),
which shares nothing with the step's own way of measuring them and resamples nothing.
A line is where the map puts it when its distance from there is the same in all columns.

What is left is given as the wavelength at nod A minus that at nod B (``A - B``), in
m/s, because that is what it does to a spectrum: the star sits 18.7 pixels to one side
of the trace at nod A and 15.3 pixels to the other side at nod B.

* **On the lamp frames**, in every mode, the lines come out level, along the whole order
  and not just on average. On the same lines WARP's map leaves a wave.
* **On 13 lamp nights from 2023 to 2026** one shape and one number per night are enough.
* **On the night sky**, through sets that have no lamp frame, the same holds.
* **Read through step six**, the rectified lamp frame shows level lines, and WARP's and
  v1.1.1's rectified frame of the same lamp shows the wave.
* **Known answers:** lamps made by hand give back the number they were made with.

v1.1.1 reads WARP's fitted surfaces, so the surfaces stand for both. "The plan" is
``qa/decanter_v2_validation/ALL_CHECKS.md``.
"""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d, median_filter

from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.io import iraf_fc
from decanter.v2 import (
    bad_pixels,
    c5_rectification_map,
    order_trace,
    rectification,
    rectification_map,
)
from decanter.v2.archive import read_archive
from decanter.v2.c2_order_trace import GUESS
from decanter.v2.c5_rectification_map import SHAPE
from decanter.v2.io import read_image, write_step
from tests.v2 import cases

CASES = list(cases.CALIBRATION.values())
IDS = [case.mode for case in CASES]
ALL_CASES = pytest.mark.parametrize("case", CASES, ids=IDS)
HIRES_Y, HIRES_J, WIDE = CASES
NOD_A, NOD_B = -18.7, 15.3  # where the star sits, in columns from the trace
SPEED = {"HIRES-Y": 1970.0, "HIRES-J": 1970.0, "WIDE": 5000.0}  # m/s per detector row
#: How much ``A - B`` changes when the factor on the tilt changes by one, m/s: tilt times 34 columns.
PER_SCALE = {"HIRES-Y": 72e3, "HIRES-J": 74e3, "WIDE": 110e3}

_jitted = jax.jit(rectification_map)


@dataclass(frozen=True)
class Map:
    """The step's output for one set."""

    x: dict
    y: dict
    trace: dict
    row: dict
    scale: float


def _run(arc, trace, mode):
    x, y, strip_trace, row, scale = _jitted(arc, trace, SHAPE[mode])
    return Map(*(jax.tree.map(np.asarray, part) for part in (x, y, strip_trace, row)), float(scale))


@cache
def _trace(case):
    """Step two's trace of the case."""
    trace, _ = order_trace(read_image(cases.need(case.product("c1_multihole"))), GUESS[case.mode])
    return {m: np.asarray(path) for m, path in trace.items()}


@cache
def _arc(case):
    """The master arc frame, with its bad pixels set to NaN for the tests' own measurements."""
    arc = read_image(cases.need(case.product("c1_arc")))
    return arc, np.where(read_image(case.product("c3")) > 0, np.nan, arc)


@cache
def _map(case):
    return _run(_arc(case)[0], _trace(case), case.mode)


# --- the judge: every line in every column -------------------------------------------


@dataclass(frozen=True)
class Lines:
    """What a map leaves of each line, one entry per line."""

    order: np.ndarray
    row: np.ndarray  # where the line crosses the trace
    ab: np.ndarray  # A - B, m/s
    error: np.ndarray


def _gaussian(k, flux, start):
    """Centre of a Gaussian on a level background in each window ``flux[n, k]``, and its error."""
    level = np.nanpercentile(flux, 20, axis=1)
    p = np.stack([np.nanmax(flux, axis=1) - level, start, np.full(len(flux), 0.95), level])
    good = np.isfinite(flux)
    for _ in range(25):
        height, centre, width, level = p[..., None]
        u = (k - centre) / width
        bump = np.exp(-(u**2) / 2)
        slope = np.stack([bump, height * bump * u / width, height * bump * u**2 / width, np.ones_like(u)])
        left = np.where(good, flux - level - height * bump, 0)
        normal = np.einsum("ink,nk,jnk->nij", slope, good, slope) + 1e-9 * np.eye(4)
        change = np.linalg.solve(normal, np.einsum("ink,nk->ni", slope, left)[..., None])[..., 0].T
        p = p + np.clip(change, -0.5 * np.abs(p) - 0.5, 0.5 * np.abs(p) + 0.5)
        p[2] = np.clip(p[2], 0.4, 3.0)
    noise2 = (left**2).sum(axis=1) / np.maximum(good.sum(axis=1) - 4, 1)
    error = np.sqrt(noise2 * np.linalg.inv(normal)[:, 1, 1])
    fine = (good.sum(axis=1) >= 9) & (p[0] > 0) & (np.abs(p[1] - start) < 2.5) & (p[2] < 2.9)
    return np.where(fine, p[1], np.nan), error


def _lines(image, trace, y, mode, sigma=8.0):
    """Fit every isolated line of ``image`` in every column within 25 pixels of the trace.

    ``y(order, middle, row, x)`` is the map under test: the detector row at which the
    line that crosses the trace at ``(middle, row)`` passes the columns ``x``.
    """
    found = []
    v = np.arange(2048.0)
    for order, path in trace.items():
        # the light along the trace, from seven columns; its peaks are the lines
        near = np.round(path).astype(int)[:, None] + np.arange(-3, 4)
        light = np.nanmedian(_pixels(image, near, y(order, path, v, near)), axis=1)
        light = np.nan_to_num(light - median_filter(np.nan_to_num(light), 101))
        noise = 1.48 * np.median(np.abs(light[100:1950]))
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(light, 10), 21)
        beside = np.where(np.abs(np.arange(-10, 11)) > 4, windows, 0).max(axis=1)
        peak = (light > sigma * noise) & (light == windows[:, 2:19].max(axis=1)) & (beside < 0.3 * light)
        for row in np.flatnonzero(peak & (v > 40) & (v < 2007)).astype(float):
            middle = np.interp(row, v, path)
            x = np.round(middle).astype(int) + np.arange(-25, 26)
            expected = y(order, np.array([middle]), np.array([row]), x[None])[0]
            k = np.round(expected)[:, None] + np.arange(-5, 6)
            centre, error = _gaussian(k, _pixels(image, x[:, None], k), expected)
            # how far the line is from its place, against the columns from the trace: a straight line
            off, u, weight = centre - expected, x - middle, 1 / (error**2 + 0.02**2)
            use = np.isfinite(off)
            for _ in range(5):
                if use.sum() < 30:
                    break
                terms = np.stack([np.ones(use.sum()), u[use]], axis=1) * np.sqrt(weight[use, None])
                fit, *_ = np.linalg.lstsq(terms, off[use] * np.sqrt(weight[use]), rcond=None)
                left = off - fit[0] - fit[1] * u
                spread = 1.48 * np.median(np.abs(left[use]))
                use = np.isfinite(off) & (np.abs(left) < 4 * max(spread, 0.02))
            else:
                chi2 = np.mean(left[use] ** 2 * weight[use])
                error = np.sqrt(np.linalg.inv(terms.T @ terms)[1, 1] * max(chi2, 1))
                found.append((order, row, fit[1], error))
    order, row, slope, error = np.array(found).T
    # the wavelength falls with the row
    between = -(NOD_A - NOD_B) * SPEED[mode]
    keep = error * between < (200 if mode == "WIDE" else 100)
    return Lines(*(a[keep] for a in (order.astype(int), row, slope * between, error * between)))


def _pixels(image, x, y):
    """The pixels nearest to ``(x, y)``, NaN off the detector."""
    x, y = np.broadcast_arrays(x, np.round(y).astype(int))
    on = (x >= 0) & (x < 2048) & (y >= 0) & (y < 2048)
    return np.where(on, image[np.clip(y, 0, 2047), np.clip(x, 0, 2047)], np.nan)


def _v2(mode, scale):
    """The step's map as the judge wants it."""

    def y(order, middle, row, x):
        return np.asarray(c5_rectification_map._line(SHAPE[mode], scale, middle, row, x))

    return y


def _warp(surfaces, first):
    """WARP's map: the row where column ``x`` has the value the surface has on the trace."""

    def y(order, middle, row, x):
        def value(x, y):
            return iraf_fc.evaluate(surfaces[order], x + 1 - first[order] + 1, y + 1)

        target = value(middle, row)[..., None]
        at = row[..., None] + 1.0 * (x - middle[..., None])
        for _ in range(8):
            at = at - (value(x, at) - target) / (value(x, at + 0.5) - value(x, at - 0.5))
        return at

    return y


def _warp_trace(calibration):
    """WARP's own trace of each order, from zero: its surfaces are counted from there."""
    apertures = ApertureSet.load(calibration.apdb_multihole).apertures
    return {m: aperture.trace_x - 1.0 for m, aperture in apertures.items()}


@cache
def _warp_surfaces(directory):
    """WARP's fitted surface of each order of a set, and the first column of the cut it is counted in.

    WARP cuts an order out from 100 columns before its own trace, and counts from one.
    """
    files = Calibration.from_dir(cases.need(directory))
    first = {m: max(int(path[0] + 1 - 100), 1) for m, path in _warp_trace(files).items()}
    return {m: iraf_fc.parse(files.fc_dir / f"fc{files.fc_refname}_{m}") for m in first}, first


@cache
def _judged(case, source="v2"):
    """The lamp lines of the case through the map of v2 or of WARP."""
    y = _v2(case.mode, _map(case).scale) if source == "v2" else _warp(*_warp_surfaces(case.root / "set"))
    return _lines(_arc(case)[1], _trace(case), y, case.mode)


def _mean(lines, keep=slice(None), floor=25.0):
    """Weighted mean of ``A - B`` over some lines, and its error, m/s. Lines five errors off are left out."""
    ab, variance = lines.ab[keep], lines.error[keep] ** 2 + floor**2
    weight = ((ab - np.median(ab)) ** 2 < 25 * variance) / variance
    return np.sum(weight * ab) / weight.sum(), 1 / np.sqrt(weight.sum())


def _stretches(lines, number=5):
    """Median ``A - B`` of every ``number`` neighbouring lines of an order."""
    out = []
    for order in np.unique(lines.order):
        ab = lines.ab[lines.order == order][np.argsort(lines.row[lines.order == order])]
        out += [np.median(ab[i : i + number]) for i in range(len(ab) - number + 1)]
    return np.array(out)


# --- the lamp ------------------------------------------------------------------------


@ALL_CASES
def test_lamp_lines_come_out_level(case):
    """The lines lean neither way: over the detector, and in each ninth of it."""
    lines = _judged(case)
    assert len(lines.ab) > 150 and len(np.unique(lines.order)) == len(case.orders)
    tilt = 1 / (-(NOD_A - NOD_B) * SPEED[case.mode])  # detector rows per column that 1 m/s stands for
    # m/s: what the Gaussians would still change in the factor. The plan's line is 0.0006 rows per column
    assert abs(_mean(lines)[0]) < (15 if case.mode == "WIDE" else 13)
    orders = np.array_split(np.array(case.orders), 3)
    rows = np.linspace(40, 2008, 4)
    for some in orders:
        for first, last in pairwise(rows):
            keep = np.isin(lines.order, some) & (lines.row >= first) & (lines.row < last)
            if keep.sum() >= 8:
                mean, error = _mean(lines, keep)
                assert abs(mean * tilt) < 0.0015 or abs(mean) < 3 * error


@ALL_CASES
def test_no_wave_is_left_between_the_nods(case):
    """Five neighbouring lines anywhere in any order agree between the nods. WARP's do not.

    The plan passes 100 m/s and fails 200. One line is measured to about 45 m/s in HIRES
    and 60 in WIDE, blends included, so that a few stretches out of a hundred pass 100.
    """
    stretches = np.abs(_stretches(_judged(case)))
    assert stretches.max() < 200
    assert np.mean(stretches > 100) < 0.05

    warp = np.abs(_stretches(_judged(case, "warp")))
    assert warp.max() > 200 and np.mean(warp > 100) > 0.25


@ALL_CASES
def test_a_line_is_as_level_as_it_can_be_measured(case):
    """The scatter from line to line is little more than the error of one line."""
    lines = _judged(case)
    scatter = 1.48 * np.median(np.abs(lines.ab - np.median(lines.ab)))
    assert scatter < (75 if case.mode == "WIDE" else 55)
    warp = _judged(case, "warp")
    assert 1.48 * np.median(np.abs(warp.ab - np.median(warp.ab))) > 1.8 * scatter


@pytest.mark.parametrize("error", [-0.003, 0.003])
def test_judge_sees_a_wrong_factor(error):
    """A tilt that is wrong by 0.3 % is seen in full, and fails."""
    trace = {m: _trace(HIRES_Y)[m] for m in (163, 167, 171, 175)}
    right = _lines(_arc(HIRES_Y)[1], trace, _v2("HIRES-Y", _map(HIRES_Y).scale), "HIRES-Y")
    wrong = _lines(_arc(HIRES_Y)[1], trace, _v2("HIRES-Y", _map(HIRES_Y).scale + error), "HIRES-Y")
    change = _mean(wrong)[0] - _mean(right)[0]
    assert change == pytest.approx(-error * PER_SCALE["HIRES-Y"], rel=0.1)
    assert np.abs(_stretches(wrong)).max() > 200


# --- read through step six -----------------------------------------------------------


@ALL_CASES
def test_step_six_makes_the_lamp_lines_level(case):
    """The map as it is used: rows, columns and signs are step six's, and the light is resampled.

    WARP's rectified lamp frame is v1.1.1's too.
    """
    arc, seen = _arc(case)
    mask = np.isnan(seen)
    rows = np.arange(2048)
    filled = bad_pixels(arc, np.ones(arc.shape), mask)[0]
    orders = case.orders[3::5]
    m = _map(case)
    strips, _, bad, _ = rectification(
        filled, np.ones(arc.shape), mask, {k: m.x[k] for k in orders}, {k: m.y[k] for k in orders}
    )
    v2, warp = [], []
    surfaces, first = _warp_surfaces(case.root / "set")
    for order in orders:
        strip = np.where(np.asarray(bad[order]), np.nan, np.asarray(strips[order]))
        v2 += _strip_ab(strip, m.trace[order], SPEED[case.mode])
        # WARP's strip has its own rows, and columns counted from where it cuts the order out
        surface, step = surfaces[order], 1.0 if case.mode == "WIDE" else 0.5
        strip = read_image(cases.need(case.product("c5_arc", order=order)))
        centre = _trace(case)[order] - first[order] + 1
        corners = np.meshgrid([surface.xmin, surface.xmax], [surface.ymin, surface.ymax])
        row = iraf_fc.evaluate(surface, *corners).min() + step * np.arange(len(strip))
        centre = np.interp(row, iraf_fc.evaluate(surface, centre + 1, rows + 1.0), centre)
        warp += _strip_ab(strip, centre, step * SPEED[case.mode])
    v2, warp = np.array(v2), np.array(warp)
    assert len(v2) >= 20
    assert abs(np.median(v2)) < 40
    spread = [1.48 * np.median(np.abs(a - np.median(a))) for a in (v2, warp)]
    assert spread[0] < (110 if case.mode == "WIDE" else 75) and spread[1] > 2 * spread[0]


def _strip_ab(strip, trace, speed):
    """``A - B`` of the brightest lines of a rectified order, from the rows they peak at, m/s."""
    column = np.arange(strip.shape[1]) - trace[:, None]
    light = [np.nanmean(np.where(np.abs(column - nod) < 6, strip, np.nan), axis=1) for nod in (NOD_A, NOD_B)]
    light = [np.nan_to_num(a - median_filter(np.nan_to_num(a), 101)) for a in light]
    both = np.minimum(*light)
    noise = 1.48 * np.median(np.abs(both))
    out = []
    for i in np.flatnonzero(both > 25 * noise):
        if 100 < i < len(both) - 100 and both[i] == both[i - 12 : i + 13].max():
            k = np.arange(i - 8, i + 9.0)
            fit = [_gaussian(k, a[None, i - 8 : i + 9], np.array([float(i)]))[0][0] for a in light]
            out.append(-(fit[0] - fit[1]) * speed)
    return [a for a in out if np.isfinite(a)]


# --- 13 lamp nights ------------------------------------------------------------------


@cache
def _night(night):
    """A lamp night: the median of nine arc frames, the trace, and the step's factor."""
    first, holes, *_ = cases.LAMP_NIGHTS[night]
    arc, multihole = (
        np.median([read_image(path) for path in cases.raw_frames(night, numbers)], axis=0)
        for numbers in (range(first, first + 9), holes)
    )
    trace, _ = order_trace(multihole, GUESS["HIRES-Y"])
    return arc, {m: np.asarray(path) for m, path in trace.items()}, _run(arc, trace, "HIRES-Y").scale


@pytest.mark.parametrize("night", cases.LAMP_NIGHTS)
def test_one_number_is_enough_on_every_lamp_night(night):
    """The shape in the module holds from 2023 to 2026, with slits of 100 and 140 microns."""
    arc, trace, scale = _night(night)
    assert 0.994 < scale < 1.004
    lines = _lines(arc, {m: trace[m] for m in list(trace)[::2]}, _v2("HIRES-Y", scale), "HIRES-Y")
    assert abs(_mean(lines)[0]) < 20
    rows = np.linspace(300, 1800, 6)
    for first, last in pairwise(rows):
        mean, error = _mean(lines, (lines.row >= first) & (lines.row < last))
        assert abs(mean) < 60 or abs(mean) < 3 * error


# --- the night sky, through sets without a lamp frame ----------------------------------


@cache
def _sky(name, frames=20):
    """The sky of a development night with the star taken out: the smaller of the A and the B median."""
    case = cases.DEVELOPMENT[name]
    seen = sorted({frame for pair in case.pairs for frame in pair})
    nod = {f: str(fits.getheader(cases.need(case.raw(f)))["NODPOS"])[0] for f in seen}
    groups = [seen[i : i + 4] for i in range(0, len(seen) - 3, 4)]
    groups = [g for g in groups if "".join(nod[f] for f in g) in ("ABBA", "BAAB")]  # a drift cancels
    picked = [groups[i] for i in np.unique(np.linspace(0, len(groups) - 1, frames // 2).astype(int))]
    images = [np.median([read_image(case.raw(f)) for g in picked for f in g if nod[f] == n], axis=0) for n in "AB"]
    bad = read_image(next(case.calibration_dir.glob("mask_flat_*.fits"))) > 0
    return np.where(bad, np.nan, np.minimum(*images))


SKY_NIGHTS = ["Y5", "Y1", "J1"]


@cache
def _sky_judged(name, source="v2"):
    """The map of a night whose set has no lamp frame, and the sky lines through it or WARP's map."""
    case = cases.DEVELOPMENT[name]
    trace, arc = read_archive(cases.need(case.calibration_dir))
    m = _run(arc, trace, case.mode)
    y = _v2(case.mode, m.scale) if source == "v2" else _warp(*_warp_surfaces(case.calibration_dir))
    return m, _lines(_sky(name), trace, y, case.mode, sigma=6.0)


@pytest.mark.parametrize("name", SKY_NIGHTS)
def test_sky_lines_are_level_through_an_archive_set(name):
    """These sets have no lamp frame. The lines of the night sky are level all the same.

    The plan passes 100 m/s in any stretch of 300 rows and fails 200, where the value is
    more than three errors from zero, and allows 60 m/s at the line next to He I.
    """
    mode, lines = cases.DEVELOPMENT[name].mode, _sky_judged(name)[1]
    assert len(lines.ab) > 25
    warp = _sky_judged(name, "warp")[1]
    checked = 0
    for first in range(200, 1800, 150):
        keep = (lines.row >= first) & (lines.row < first + 300)
        if keep.sum() >= 5:
            value, error = _mean(lines, keep)
            assert abs(value) < 100 or abs(value) < 3 * error
            checked += 1
    assert checked >= 6
    if mode == "HIRES-Y":  # the OH line at 10834.3 A, one angstrom from He I
        near = (lines.order == 163) & (np.abs(lines.row - 1060) < 30)
        assert near.sum() == 1 and abs(lines.ab[near][0]) < max(60, 3 * lines.error[near][0])
    else:  # WARP's wave in HIRES-J runs from one end of an order to the other
        slope = [np.polyfit(a.row / 1000, a.ab, 1, w=1 / np.hypot(a.error, 25))[0] for a in (lines, warp)]
        assert abs(slope[0]) < 60 and slope[1] > 300


# --- the star --------------------------------------------------------------------------


def _star_ab(name, source, orders, frames=16):
    """``A - B`` of a star's own lines, from neighbouring frames, ``[order, piece of the order]``, m/s.

    Step-five images read through step six, the star summed over 21 columns, and each A
    spectrum compared with the B spectrum next to it in pieces of 200 rows.
    """
    case = cases.DEVELOPMENT[name]
    trace, arc = read_archive(cases.need(case.calibration_dir))
    m = _run(arc, trace, case.mode)
    ys = {k: m.y[k] for k in orders}
    if source == "warp":
        warp = _warp(*_warp_surfaces(case.calibration_dir))
        ys = {k: warp(k, m.x[k][:, 0] + m.trace[k], m.row[k], m.x[k]) for k in orders}
    read = jax.jit(lambda image: rectification(image, image, image < -1e9, {k: m.x[k] for k in orders}, ys)[0])
    nods, spectra = [], []
    for i in range(1, frames + 1):
        nods.append(str(fits.getheader(cases.need(case.raw(case.pairs[i - 1][0])))["NODPOS"])[0])
        strips = read(np.nan_to_num(read_image(cases.need(case.product("s5", frame=i)))))
        spectrum = []
        for order in orders:
            column = np.arange(72) - m.trace[order][:, None] - {"A": NOD_A, "B": NOD_B}[nods[-1]]
            flux = np.where(np.abs(column) < 10.5, np.asarray(strips[order]), 0).sum(axis=1)
            spectrum.append(flux / gaussian_filter1d(median_filter(flux, 151), 20))
        spectra.append(spectrum)
    out = []
    for i in range(frames - 1):
        if nods[i] != nods[i + 1]:
            a, b = (spectra[i], spectra[i + 1]) if nods[i] == "A" else (spectra[i + 1], spectra[i])
            out.append([[_shift(p, q, slice(s, s + 200)) for s in range(250, 1650, 100)] for p, q in zip(a, b, strict=True)])
    # the wavelength falls with the row
    return -np.median(out, axis=0) * SPEED[case.mode]


def _shift(a, b, rows):
    """Rows by which the lines of ``a`` lie after those of ``b``."""
    along = np.linspace(-1, 1, rows.stop - rows.start)
    slope = (np.gradient(a) + np.gradient(b))[rows] / 2
    terms = np.stack([-slope, np.ones_like(along), along, along**2], axis=1)
    left = (a - b)[rows]
    good = np.abs(left - np.median(left)) < 6 * 1.48 * np.median(np.abs(left - np.median(left)))
    return np.linalg.lstsq(terms[good], left[good], rcond=None)[0][0]


def test_star_lines_agree_between_the_nods():
    """On a real star the wave is gone too: its lines and those of the air in 16 frames of ``Y5``.

    One piece of one order is good to about 60 m/s here, because the two nod positions
    fall on pixels that respond differently, so the orders are taken together. The plan
    passes a mean of 80 m/s.
    """
    orders = tuple(range(161, 183, 2))
    v2, warp = (_star_ab("Y5", source, orders) for source in ("v2", "warp"))
    assert abs(np.median(v2)) < 80
    wave = np.median(v2, axis=0), np.median(warp, axis=0)
    assert np.std(wave[0]) < 45 and np.std(wave[1]) > 80
    assert np.std(v2) < 0.7 * np.std(warp)


# --- against WARP's surfaces ---------------------------------------------------------


@ALL_CASES
def test_slope_against_warps_surfaces(case):
    """Along each trace the slope is WARP's to within the wave, and the lamp says which is right.

    Over rows 400 to 1750 the mean difference is within 0.003. The largest difference is
    WARP's wave, and ``test_no_wave_is_left_between_the_nods`` holds both maps against the
    lamp there.
    """
    surfaces, first = _warp_surfaces(case.root / "set")
    rows = np.arange(400.0, 1750.0, 25.0)
    orders = [m for m in case.orders if case is not HIRES_J or m not in cases.WARP_WRONG_HOLE]
    difference = []
    for order in orders:  # in HIRES-J, only those WARP traced on the centre hole
        middle = np.interp(rows, np.arange(2048), _trace(case)[order])
        warp = [iraf_fc.evaluate(surfaces[order], middle + side + 1 - first[order] + 1, rows + 1) for side in (-8, 8)]
        tilt = np.diff(_v2(case.mode, _map(case).scale)(order, middle, rows, middle[:, None] + [-0.5, 0.5]))[:, 0]
        v2 = -tilt / (1 - tilt * np.gradient(middle, rows))  # dV/dx at a fixed row, as WARP counts it
        difference.append(v2 - (warp[1] - warp[0]) / 16)
        assert ((v2 > -2.0) & (v2 < -0.55)).all()
    difference = np.array(difference)
    assert abs(difference.mean()) < 0.003
    assert np.abs(difference).max() < 0.02
    # the difference is one wave, the same in every order, not scatter
    wave = np.median(difference, axis=0)
    assert np.ptp(wave) > 0.0015 and np.std(difference - wave) < 0.8 * np.std(difference)


# --- the map itself ------------------------------------------------------------------


@ALL_CASES
def test_format_of_the_map(case):
    m = _map(case)
    assert list(m.x) == list(m.y) == list(m.trace) == list(m.row) == list(case.orders)
    for order in case.orders:
        x, y, trace, row = m.x[order], m.y[order], m.trace[order], m.row[order]
        assert x.shape == y.shape == (2048, 72) and trace.shape == row.shape == (2048,)
        assert np.issubdtype(x.dtype, np.integer) and y.dtype == trace.dtype == row.dtype == np.float64
        assert np.array_equal(row, np.arange(2048))  # one row for each row of the detector
        assert (np.diff(x, axis=1) == 1).all() and (np.abs(np.diff(x[:, 0])) <= 1).all()
        assert np.abs(trace - 36).max() <= 0.5
        # the trace of the strip is the trace of the detector, and each line crosses it at its own row
        path = _trace(case)[order]
        assert np.allclose(x[:, 0] + trace, path, rtol=0, atol=1e-9)
        crossing = np.array([np.interp(t, np.arange(72), line) for t, line in zip(trace, y, strict=True)])
        assert np.abs(crossing - row).max() < 1e-3
        # down a detector column the next line lies nearly a pixel on, so no pixel is left out
        inside = (x[1:] == x[:-1]).all(axis=1)
        apart = np.diff(y, axis=0)[inside]
        assert apart.min() > 0.75 and apart.max() < 1.0


@ALL_CASES
def test_strip_holds_the_whole_lit_slit(case):
    """Somewhere in the four outermost columns on each side the flat falls below 12 % of its level."""
    flat = read_image(cases.need(case.product("c1_flat_on"))) - read_image(case.product("c1_flat_off"))
    m = _map(case)
    for order in case.orders[1:-2]:  # the last orders run into each other
        light = _pixels(flat, m.x[order], m.y[order])[500:1500:5]
        profile = np.median(light / np.median(light[:, 20:52], axis=1)[:, None], axis=0)
        # the light of the next order comes back in between crowded orders
        assert profile[:4].min() < 0.12 and profile[-4:].min() < 0.12
        assert profile[6:64].min() > 0.4


def test_moving_the_trace_moves_the_map():
    """A trace 0.1 pixel to the right lowers the map by 0.1 times the tilt, and leaves the factor."""
    trace = _trace(HIRES_Y)
    moved = _run(_arc(HIRES_Y)[0], {m: path + 0.1 for m, path in trace.items()}, "HIRES-Y")
    m = _map(HIRES_Y)
    # the lines are curved, so that 0.1 pixel along them their slope is another 0.01 % off
    assert moved.scale == pytest.approx(m.scale, abs=1.5e-4)
    same = (moved.x[163] == m.x[163]).all(axis=1)
    change = (moved.y[163] - m.y[163])[same][:, 36]
    tilt = np.gradient(m.y[163], axis=1)[same][:, 36]
    assert np.allclose(change, -0.1 * tilt, atol=3e-3)


def test_columns_can_be_chosen():
    x, y, *_, scale = rectification_map(_arc(WIDE)[0], _trace(WIDE), SHAPE["WIDE"], slit=(-20, 19))
    m = _map(WIDE)
    assert x[52].shape == (2048, 40)
    assert np.allclose(y[52], m.y[52][:, 16:56]) and np.array_equal(x[52], m.x[52][:, 16:56])
    assert float(scale) == pytest.approx(m.scale, abs=1e-12)


# --- known answers -------------------------------------------------------------------


def _made_lamp(mode, scale, seed=0, height=(30, 3000), noise=3.0):
    """A lamp frame made by hand: lines at random rows, with the given factor on their tilt."""
    random = np.random.default_rng(seed)
    case = {c.mode: c for c in CASES}[mode]
    trace = _trace(case)
    image = random.normal(20, noise, (2048, 2048))
    line = _v2(mode, scale)
    for order, path in trace.items():
        for row in random.uniform(30, 2017, 14):
            middle = np.interp(row, np.arange(2048), path)
            x = np.round(middle).astype(int) + np.arange(-31, 31)
            x = x[(x >= 0) & (x < 2048)]
            y = line(order, np.array([middle]), np.array([row]), x[None])[0]
            k = np.round(y).astype(int)[:, None] + np.arange(-6, 7)
            on = (k >= 0) & (k < 2048)
            light = np.exp(random.uniform(*np.log(height))) * np.exp(-(((k - y[:, None]) / 0.9) ** 2) / 2)
            image[np.where(on, k, 0), x[:, None]] += np.where(on, light, 0)
    return image, trace, random


@pytest.mark.parametrize("mode", IDS)
@pytest.mark.parametrize("scale", [0.994, 1.005])
def test_made_lamp_gives_back_its_factor(mode, scale):
    image, trace, _ = _made_lamp(mode, scale)
    assert abs(_run(image, trace, mode).scale - scale) * PER_SCALE[mode] < 8  # m/s


def test_bad_pixels_and_a_star_do_not_move_the_factor():
    """Hot and dead pixels, detector rows that are off, and the wing of a star along the slit."""
    image, trace, random = _made_lamp("HIRES-Y", 0.998, seed=3, height=(100, 3000))
    clean = _run(image, trace, "HIRES-Y").scale
    hot = random.random(image.shape) < 0.005
    image[hot] = random.choice([-3000.0, 0.0, 5000.0, 50000.0], hot.sum())
    image += random.normal(0, 3, (2048, 1))
    for path in trace.values():
        u = np.arange(2048) - path[:, None]
        image += 400 / (1 + ((u - NOD_B) / 4) ** 2)
    assert abs(_run(image, trace, "HIRES-Y").scale - clean) * PER_SCALE["HIRES-Y"] < 15
    # or marked as NaN
    assert abs(_run(np.where(hot, np.nan, image), trace, "HIRES-Y").scale - clean) * PER_SCALE["HIRES-Y"] < 15


def test_faint_lines_are_not_drawn_to_the_starting_guess():
    """Lines at the noise, and a lamp half of whose brightest peaks are noise, still show the factor."""
    found = [
        _run(*_made_lamp("HIRES-Y", 0.994, seed=s, height=(8, 25), noise=5.0)[:2], "HIRES-Y").scale
        for s in range(3)
    ]
    assert abs(np.mean(found) - 0.994) < 0.15 * 0.006


def test_step_is_differentiable():
    """The gradient of the factor says what a small change of the image does to it."""
    image, trace, _ = _made_lamp("HIRES-Y", 0.998)
    trace = {m: trace[m] for m in (160, 163, 166)}
    shape = SHAPE["HIRES-Y"]
    gradient = jax.jit(jax.grad(lambda arc: rectification_map(arc, trace, shape)[-1]))(jnp.asarray(image))
    assert np.isfinite(gradient).all()
    leaned = _made_lamp("HIRES-Y", 0.9981)[0]  # the same lines, with a little more tilt
    assert float((gradient * (leaned - image)).sum()) == pytest.approx(0.0001, rel=0.15)


# --- the step's file and its one plot --------------------------------------------------


def _plot(name, image, m, order, first, judged, **header):
    """Before, after, and what v2's and WARP's map leave of each line."""
    vp = cases.vplot()
    rows, columns = slice(first, first + 220), 90
    left = int(np.median(m.x[order][rows, 36])) - columns // 2
    before = image[first : first + 220, left : left + columns]
    good = np.isfinite(image)
    strip = rectification(
        np.where(good, image, 0), np.ones(image.shape), ~good, {0: m.x[order][rows]}, {0: m.y[order][rows]}
    )
    strip = np.where(np.asarray(strip[2][0]), np.nan, np.asarray(strip[0][0]))
    after = np.full((220, columns), np.nan)
    at = m.x[order][rows] - left
    i, j = np.nonzero((at >= 0) & (at < columns))
    after[i, at[i, j]] = strip[i, j]

    fig, (a, b, c) = vp.figure(ncols=3)
    level = np.nanpercentile(before, 5)
    shown = dict(vmin=0, vmax=float(np.nanpercentile(before - level, 98.7)))
    shown["extent"] = (left - 0.5, left + columns - 0.5, first - 0.5, first + 219.5)
    vp.image(a, before - level, title="before: on the detector", colorbar=False, **shown)
    vp.image(b, after - level, title="after: every line level", label="counts [ADU]", ylabel="row at the trace [pixel]", **shown)
    c.axhspan(-100, 100, color=vp.V2, alpha=0.12, lw=0)
    c.axhline(0, color=vp.INK2, lw=0.6)
    edges = np.linspace(40, 2008, 9)
    for lines, colour, label in zip(judged, (vp.V2, vp.WARP), ("v2", "WARP"), strict=True):
        c.plot(lines.row, np.clip(lines.ab, -890, 890), ".", color=colour, ms=3, alpha=0.45)
        bins = [(lines.row >= lo) & (lines.row < lo + 246) for lo in edges[:-1]]
        middle = [(lo + 123, _mean(lines, k)[0]) for lo, k in zip(edges[:-1], bins, strict=True) if k.sum() > 4]
        c.plot(*np.transpose(middle), "o-", color=colour, ms=4, lw=1.6, label=label)
    c.legend(loc="upper center", ncols=2)
    c.set(xlabel="detector row", ylabel="nod A minus nod B [m/s]", ylim=(-900, 900), xticks=[0, 500, 1000, 1500, 2000])
    c.set_title("left, line by line", loc="left")
    scatter = [1.48 * np.median(np.abs(lines.ab - np.median(lines.ab))) for lines in judged]
    stat = f"scatter {scatter[0]:.0f} m/s, WARP {scatter[1]:.0f}"
    vp.header(fig, test=name, step="c5", name="rectification_map", stat=stat, **header)
    vp.save(fig, cases.PLOTS, test=name, step="c5")


@ALL_CASES
def test_write_step_file_and_plot(case):
    m = _map(case)
    x = {order: columns.astype(np.int16) for order, columns in m.x.items()}  # the columns fit in two bytes
    write_step(case.outdir, case.name, "c5", x=x, y=m.y, trace=m.trace, row=m.row, scale=np.array([m.scale]))
    order, first = {"HIRES-Y": (163, 1000), "HIRES-J": (138, 1035), "WIDE": (52, 1000)}[case.mode]
    judged = _judged(case), _judged(case, "warp")
    what = f"lamp frame before and after (order m{order}), and what the maps leave"
    _plot(case.name, _arc(case)[1], m, order, first, judged, frame=f"raw {case.night}", what=what)


@pytest.mark.parametrize("name", SKY_NIGHTS)
def test_plot_of_the_sky_through_an_archive_set(name):
    order, first = {"J1": (138, 1180)}.get(name, (163, 980))
    judged = _sky_judged(name)[1], _sky_judged(name, "warp")[1]
    what = f"night sky before and after (order m{order}), through a set with no lamp frame"
    case = cases.DEVELOPMENT[name]
    _plot(case.name, _sky(name), _sky_judged(name)[0], order, first, judged, frame="night sky", what=what)
