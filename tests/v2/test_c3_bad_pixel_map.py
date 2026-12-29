"""Calibration step three, ``bad_pixel_map``, against WARP and decanter v1.1.1.

The step gets what step one makes of a night's flat lamp exposures, the two
master frames and the scatter of the lamp-off exposures, and its map is
compared with the WARP map of the same exposures. There are five sets: the
three calibration cases (HIRES-Y, HIRES-J, WIDE), whose WARP map was rebuilt
from the raw frames, and two published HIRES-Y sets, LCO26a setting 1 and
LCO25c setting 4, which have flagged pixels under He I in order 163.

decanter v1.1.1 has no bad pixel step: it reads the WARP map of the
calibration set. So the comparison with v1.1.1 is a chained one: v1.1.1
reduces a science pair with the v2 map in place of WARP's, and the spectra are
compared with the WARP and v1.1.1 products in all three modes.

v2 differs from WARP on purpose (a tighter limit on the response, a test for
noisy pixels, no flags where WARP's fit fails), so the comparison of the maps
is one-sided: v2 must hold the severe pixels of the WARP map and add few of
its own. The checks are those of
``qa/decanter_v2_validation/ALL_CHECKS.md``; the limits asserted here for the
overlap are tighter than its 98 % and 1.5 %.

Pixel positions are (y, x), counted from 0.
"""

import dataclasses
from functools import cache
from itertools import product
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from astropy.io import fits
from matplotlib.colors import ListedColormap
from scipy.ndimage import binary_opening, maximum_filter, median_filter

from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.v2 import bad_pixel_map, frame_combination
from decanter.v2.c1_frame_combination import SETTLED
from decanter.v2.c3_bad_pixel_map import BORDER, SCRATCHES, _completed, _with_deviant
from decanter.v2.c4_master_flat import _for_starlight
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import READ_NOISE
from tests.v2 import cases, v111

# decanter v1.1.1, the reference these tests compare with
decanter_v111 = v111.module()
v111_api = v111.module("api")
iraf_id = v111.module("io.iraf_id")

NOD = {"A": -18.7, "B": 15.3}  # usual place of the star on the slit, pixels from the trace
HE_SLOPE = 1.176  # rows the He I line rises per pixel along the slit, in HIRES-Y

REBUILT = list(cases.CALIBRATION)
Y, J, WIDE = REBUILT
PUBLISHED = ["calibration_LCO26a_setting1_HIRES-Y100", "calibration_LCO25c_setting4_HIRES-Y100"]
SETS = [*REBUILT, *PUBLISHED]
IDS = ["HIRES-Y", "HIRES-J", "WIDE", "LCO26a-s1", "LCO25c-s4"]
LIGHT = np.zeros((2048, 2048), bool)
LIGHT[4:-4, 4:-4] = True  # the rest are reference pixels


def _run(*args):
    return np.asarray(bad_pixel_map(*args))


def _stack(paths):
    return np.stack([read_image(cases.need(p)).astype(np.float32) for p in paths])


def _masters(on_paths, off_paths):
    """Lamp-on and lamp-off master and the lamp-off scatter, made by step one from the raw frames."""
    on = frame_combination(_stack(on_paths), read_noise=READ_NOISE[1], max_missing=SETTLED)
    off = frame_combination(_stack(off_paths), read_noise=READ_NOISE[1])
    return tuple(np.asarray(a) for a in (on[0], off[0], off[-1]))


@cache
def _set(name):
    """One night's flats: step one's output, the v2 map, the WARP map, and where the orders are."""
    if name in cases.CALIBRATION:
        case = cases.CALIBRATION[name]
        night, mode, on_paths, off_paths = case.night, case.mode, case.raw("flat_on"), case.raw("flat_off")
        warp, traces, arc = case.product("c3"), case.product("c2"), case.product("c6_arc")
        solution = case.product("c6", order=163)
    else:
        night, mode = cases.PUBLISHED_FLATS[name][0], "HIRES-Y"
        on_paths, off_paths = cases.published_flat_frames(name)
        files = Calibration.from_dir(cases.archive_set(name))
        warp, traces, arc = files.static_bp_mask, files.apdb_multihole, files.comp
        solution = files.id_dir / f"id{files.id_refname}.0163"
    on, off, scatter = _masters(on_paths, off_paths)
    apertures = ApertureSet.load(cases.need(traces))
    order = cases.HE_ORDER[mode]
    trace = np.asarray(apertures.apertures[order].trace_x, float) - 1
    he_row = None
    if order == 163:
        spectra, header = fits.getdata(arc, header=True)
        pixel = np.arange(1, spectra.shape[1] + 1, dtype=float)
        with np.errstate(all="ignore"):
            wave = iraf_id.wavelength_at_pixels(iraf_id.parse(solution), pixel)
        he_row = (pixel[np.nanargmin(np.abs(wave - cases.HE))] - 1) * float(header["CDELT1"])
    return SimpleNamespace(
        name=name, night=night, on=on, off=off, lamp=on - off, scatter=scatter, off_paths=off_paths,
        v2=_run(on, off, scatter), warp=read_image(warp) > 0, warp_path=warp,
        inside=(apertures.apmask_array(low_lim=-26.0, upp_lim=26.0) > 0) & LIGHT,
        order=order, trace=trace, he_row=he_row, slit=np.arange(2048)[None, :] - trace[:, None],
    )


@cache
def _yardstick(name):
    """Two measures that are neither code's: response against 101 rows, lamp-off excess over 15 by 15 pixels in sigma."""
    s = _set(name)
    level = median_filter(s.lamp, size=(101, 1), mode="reflect")
    response = np.divide(s.lamp, level, out=np.ones_like(s.lamp), where=level > 50)
    excess = s.off - median_filter(s.off, size=(15, 15), mode="reflect")
    return response, excess / (1.4826 * np.median(np.abs(excess))), level


# --- what each test flags, on a made-up detector --------------------------------


def _detector(n=400):
    """Lamp on, lamp off and scatter: tilted orders 58 px wide, dark gaps, 1.5 % pixel response, no light in the border."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:n, :n]
    across = (x - 0.08 * y) % 78.0
    lit = np.clip(np.minimum(across - 6, 72 - across) / 4, 0.03, 1.0)
    lit[:4], lit[-4:], lit[:, :4], lit[:, -4:] = 0, 0, 0, 0
    lamp = 8000.0 * lit * (0.6 + 0.4 * y / n) * (1 + 0.015 * rng.standard_normal((n, n)))
    off = 10.0 + 2.5 * rng.standard_normal((n, n))
    scatter = 9.0 * (1 + 0.2 * rng.standard_normal((n, n)))
    return off + lamp + 3.0 * rng.standard_normal((n, n)), off, scatter, lit


def _flags(mask):
    """Positions flagged inside the border."""
    return {tuple(int(i) for i in p) for p in np.argwhere(mask[4:-4, 4:-4]) + 4}


def test_a_clean_detector_has_only_its_border_flagged():
    mask = _run(*_detector()[:3])
    assert mask[:4].all() and mask[-4:].all() and mask[:, :4].all() and mask[:, -4:].all()
    assert len(_flags(mask)) <= 2  # of 153,664 pixels: orders, their tilted edges and the gaps


def test_each_kind_of_bad_pixel_is_found_at_its_own_pixel():
    on, off, scatter, lit = _detector()
    lamp = on - off
    hot, cold, dead, low, high, noisy, nan = (50, 60), (70, 200), (120, 40), (200, 130), (220, 210), (300, 300), (350, 50)
    assert all(lit[p] == 1.0 for p in (dead, low, high, nan))
    for p, add in ((hot, 30.0), (cold, -30.0)):  # 12 sigma, in both master frames
        on[p] += add
        off[p] += add
    on[dead] = off[dead] + 0.02 * lamp[dead]
    on[low] = off[low] + 0.75 * lamp[low]
    on[high] = off[high] + 1.25 * lamp[high]
    scatter[noisy] *= 10
    on[nan] = np.nan
    planted = {hot, cold, dead, low, high, noisy, nan}
    clean = _flags(_run(*_detector()[:3]))
    assert _flags(_run(on, off, scatter)) - clean == planted
    assert _flags(_run(on, off, np.zeros_like(scatter))) - clean == planted - {noisy}


def test_a_dead_patch_is_flagged_whole_and_the_gaps_are_not():
    on, off, scatter, lit = _detector()
    clean = _run(on, off, scatter)
    patch = np.zeros(on.shape, bool)
    patch[180:205, 110:135] = True  # 25 by 25 pixels, the size of the largest one on the detector
    assert lit[patch].min() == 1.0
    on[patch] = off[patch]
    mask = _run(on, off, scatter)
    assert (mask & ~clean & ~patch).sum() <= 10  # of the 100 beside it, where the limit on the response is 4 %


def _planted_beside_bad_ones(rows, column, n):
    """Which of the pixels 6, 10, 25 and 50 % off are flagged with no, one and two bad pixels beside them."""
    on, off, scatter, lit = _detector(n)
    around = slice(column - 2, column + 3)
    even = 8000.0 * (0.6 + 0.4 * np.arange(n) / n)[:, None] * lit[:, around]  # no odd response here but the planted
    on[:, around] = off[:, around] + even
    clean = _flags(_run(on, off, scatter))
    planted = {}
    for y, (bad, off_by) in zip(rows, product((0, 1, 2), (0.06, 0.10, 0.25, 0.50)), strict=True):
        assert lit[y, around].min() == 1.0
        planted[y, column] = bad, off_by
        on[y, column] = off[y, column] + (1 - off_by) * even[y, 2]
        for x in (column - 1, column + 1)[:bad]:
            on[y, x] = off[y, x]  # dead
    flags = _flags(_run(on, off, scatter)) - clean
    return {bad: [off_by for at, (b, off_by) in planted.items() if b == bad and at in flags] for bad in (0, 1, 2)}


def test_the_limit_on_the_response_falls_beside_bad_pixels():
    # 15 % for a pixel on its own, 7.5 % beside one bad pixel and 5 % between two
    found = _planted_beside_bad_ones(range(100, 244, 12), 130, n=400)
    assert found == {0: [0.25, 0.50], 1: [0.10, 0.25, 0.50], 2: [0.06, 0.10, 0.25, 0.50]}


def test_among_the_scratches_the_limit_is_45_percent():
    rows, columns = SCRATCHES
    assert rows.start < 660 < 804 < rows.stop and columns.start < 180 < columns.stop < 490
    assert _planted_beside_bad_ones(range(660, 804, 12), 180, n=900) == {0: [0.50], 1: [0.50], 2: [0.50]}
    assert _planted_beside_bad_ones(range(660, 804, 12), 490, n=900)[2] == [0.06, 0.10, 0.25, 0.50]  # beside them


@pytest.mark.parametrize("slope", [1.1, 0.65], ids=["HIRES", "WIDE"])
def test_a_line_in_the_lamp_spectrum_is_not_a_bad_pixel(slope):
    on, off, scatter, lit = _detector()
    clean = _flags(_run(on, off, scatter))
    y, x = np.mgrid[:400, :400]
    on = off + (on - off) * (1 - 0.3 * np.exp(-0.5 * ((y - slope * x - 40) / 0.7) ** 2))  # 30 % deep, along the slit
    assert len(_flags(_run(on, off, scatter)) - clean) <= 50  # 131 in WIDE if the neighbours lie on the image diagonal
    pixel = (round(slope * 130 + 40), 130)
    assert lit[pixel] == 1.0
    on = off + (on - off) * np.where((y == pixel[0]) & (x == pixel[1]), 0.7, 1.0)  # and a real bad pixel in it
    assert pixel in _flags(_run(on, off, scatter))


def test_runs_under_jit_and_returns_a_boolean_image():
    on, off, scatter, _ = _detector(n=120)
    mask = jax.jit(bad_pixel_map)(on, off, scatter)
    assert mask.shape == on.shape and mask.dtype == bool
    assert np.array_equal(np.asarray(mask), _run(on, off, scatter))


# --- against the WARP map of the same exposures ---------------------------------


def _severe(name):
    """Pixels inside the orders that WARP flags and that are bad by either yardstick."""
    response, excess, _ = _yardstick(name)
    s = _set(name)
    return s.warp & s.inside & ((response < 0.5) | (response > 1.5) | (np.abs(excess) > 10))


@pytest.mark.parametrize("name", SETS, ids=IDS)
def test_holds_the_severe_pixels_of_the_warp_map(name):
    # c3-overlap (a): at least 98 % of them inside 26 px of a trace
    severe = _severe(name)
    assert severe.sum() > 1500
    assert (_set(name).v2 & severe).sum() / severe.sum() >= 0.99  # measured: 0.992 to 0.999


@pytest.mark.parametrize("name", SETS, ids=IDS)
def test_adds_few_flags_of_its_own(name):
    # c3-overlap (b): at most 1.5 % of the pixels inside the orders
    s = _set(name)
    assert (s.v2 & ~s.warp & s.inside).sum() / s.inside.sum() <= 0.002  # measured: 0.11 to 0.13 %
    assert 0.0015 <= (s.v2 & s.inside).sum() / s.inside.sum() <= 0.0035  # measured: 0.20 to 0.25 %
    between = LIGHT & ~maximum_filter(s.inside, size=(1, 21))
    assert (s.v2 & between).sum() / between.sum() <= 0.0025  # and fewer between the orders


@pytest.mark.parametrize("name", REBUILT, ids=IDS[:3])
def test_every_hot_pixel_of_warp_is_flagged(name):
    s = _set(name)
    hot = (read_image(cases.CALIBRATION[name].product("c3_flat_off")) > 0) & s.inside
    assert (hot & s.v2).sum() >= 0.995 * hot.sum()  # measured: 1, 0.996 and 1


def test_no_streaks_where_the_lamp_has_lines():
    """Water lines of the lamp cross the left edge of the detector in HIRES-J and WIDE, not in HIRES-Y."""
    region = (slice(900, 1600), slice(4, 220))
    lines, none = [_set(name).v2[region].sum() for name in (J, WIDE)], _set(Y).v2[region].sum()
    assert max(lines) <= 1.5 * none


@pytest.mark.parametrize("wrong", ["one column off", "one row off", "transposed"])
def test_a_misplaced_map_fails_the_comparison(wrong):
    """The recall test above notices a map that is one pixel off."""
    good, severe = _set(Y).v2, _severe(Y)
    bad = {"one column off": np.roll(good, 1, axis=1), "one row off": np.roll(good, 1, axis=0), "transposed": good.T}[wrong]
    assert (bad & severe).sum() / severe.sum() < 0.6


@pytest.mark.parametrize("a, b", [(Y, J), (Y, WIDE), (J, WIDE), (Y, SETS[3]), (SETS[3], SETS[4])],
                         ids=["Y-J", "Y-WIDE", "J-WIDE", "Y-Y", "Y-Y-again"])
def test_bad_pixels_belong_to_the_detector(a, b):
    """Two sets, days to a year apart and in different modes, flag the same pixels where both are lit."""
    one, two = _set(a), _set(b)
    lit = LIGHT & (_yardstick(a)[2] > 1000) & (_yardstick(b)[2] > 1000)
    both = (one.v2 & two.v2 & lit).sum()
    smaller = min((one.v2 & lit).sum(), (two.v2 & lit).sum())
    assert both / smaller >= 0.7  # measured: 0.86 to 0.90


# --- the map of a published set, completed from its flat -------------------------


@pytest.mark.parametrize("name", PUBLISHED, ids=IDS[3:])
def test_the_flat_of_a_published_set_shows_the_odd_pixels(name):
    """The lamp frames of these two sets are here, so what the flat shows can be checked against them."""
    s = _set(name)
    flat = np.asarray(_for_starlight(read_image(Calibration.from_dir(cases.archive_set(name)).flat)))
    full = np.asarray(_completed(s.warp, flat))
    assert full[s.warp].all()
    seen = slice(BORDER, -BORDER)

    def deviant(image, limit):
        return np.pad(np.asarray(_with_deviant(np.zeros((2040, 2040), bool), image[seen, seen], limit, 0.0)), BORDER)

    lit = s.inside & ~s.warp & (s.lamp > 500)
    lamp = deviant(s.lamp, 0.15) & lit
    assert (full & lamp).sum() >= 0.85 * lamp.sum()  # measured: 0.89 in both
    # and what the flat shows is odd in the lamp frames too
    shown = deviant(flat, 0.15) & lit
    assert shown.sum() > 500 and (deviant(s.lamp, 0.10) & shown).sum() >= 0.75 * shown.sum()  # measured: 0.80, 0.88
    assert 1000 < (full & lit).sum() < 5000


# --- defects planted on the real frames -----------------------------------------

#: Hot pixels in sigma, response factors, and scatter in units of the usual one.
PLANTED = [
    *(("hot", v) for v in (3, 4, 16, 30, 100)),
    *(("response", v) for v in (0.05, 0.3, 0.6, 0.7, 0.8, 0.925, 0.95, 1.3)),
    *(("scatter", v) for v in (3, 5, 12, 40)),
]


@pytest.mark.parametrize("name", REBUILT, ids=IDS[:3])
def test_planted_defects(name):
    """c3-inject: at least 99 % found at twice the limit and beyond, at most 5 % at half of it, at their own pixels."""
    s = _set(name)
    dark = s.off - median_filter(s.off, size=(17, 1), mode="reflect")
    sigma = 1.4826 * np.median(np.abs(dark[LIGHT]))
    usual = np.median(s.scatter[LIGHT])

    # well-lit pixels inside the orders, 17 px or more apart and 9 px or more from a flagged one
    free = ~maximum_filter(s.v2 | s.warp, size=19) & s.inside & (_yardstick(name)[2] > 1000)
    free[SCRATCHES] = False  # where the limit on the response is higher
    grid = np.zeros_like(free)
    grid[60:-60:17, 60:-60:17] = True
    sites = np.random.default_rng(0).permutation(np.argwhere(free & grid))
    sites = {defect: tuple(p.T) for defect, p in zip(PLANTED, np.array_split(sites, len(PLANTED)), strict=True)}
    assert min(len(y) for y, _ in sites.values()) >= 80

    on, off, scatter = s.on.copy(), s.off.copy(), s.scatter.copy()
    for (kind, value), at in sites.items():
        if kind == "hot":
            on[at] += value * sigma
            off[at] += value * sigma
        elif kind == "response":
            on[at] = off[at] + value * s.lamp[at]
        else:
            scatter[at] = value * usual
    mask = _run(on, off, scatter)
    found = {defect: mask[at].mean() for defect, at in sites.items()}

    must = [("hot", 16), ("hot", 30), ("hot", 100), ("scatter", 12), ("scatter", 40)]
    must += [("response", v) for v in (0.05, 0.3, 0.6, 0.7, 1.3)]
    must_not = [("hot", 3), ("hot", 4), ("response", 0.925), ("response", 0.95), ("scatter", 3), ("scatter", 5)]
    assert min(found[d] for d in must) >= 0.99, found
    assert max(found[d] for d in must_not) <= 0.05, found
    assert found["response", 0.8] >= 0.9, found  # 20 % low is over v2's limit
    planted = np.zeros_like(mask)
    for at in sites.values():
        planted[at] = True
    # next to a planted pixel only what is 7.5 % off is flagged, and nothing further away
    others = mask & ~s.v2 & ~planted
    assert others.sum() <= 0.02 * maximum_filter(planted, size=3).sum()
    assert not (others & ~maximum_filter(planted, size=3)).any()


# --- noisy pixels are noisy in science frames -----------------------------------


def test_noisy_pixels_are_noisy_in_science_frames():
    """The 42 frames of the night after the flats, at pixels the lamp and so the star do not reach."""
    s = _set(Y)
    night = cases.DEVELOPMENT["Y6"]
    noisy = s.v2 & ~_run(s.on, s.off, np.zeros_like(s.scatter))
    dark = LIGHT & (s.lamp < 300) & (noisy | ~s.v2)
    frames = np.stack([read_image(cases.need(night.raw(f)))[dark] for f in sorted({f for pair in night.pairs for f in pair})])
    frames -= np.median(frames, axis=1, keepdims=True)
    departure = np.sort(np.abs(frames - np.median(frames, axis=0)), axis=0)[:-2]  # two cosmic rays allowed
    scatter = np.sqrt(np.mean(departure**2, axis=0))
    scatter /= np.median(scatter)
    noisy = noisy[dark]
    assert noisy.sum() > 30
    assert np.median(scatter[noisy]) > 4 and np.mean(scatter[noisy] > 2) > 0.85
    assert np.mean(scatter[~noisy] > 2) < 0.02


# --- the pixels under He I ------------------------------------------------------


def _footprint(s):
    """Order 163 within 28 px of the trace and 70 rows of He I, along the tilted line."""
    return (np.abs(s.slit) <= 28) & (np.abs(np.arange(2048)[:, None] - (s.he_row + HE_SLOPE * s.slit)) <= 70)


def _warp_hot(off):
    """WARP's rule for the lamp-off frame: 5 standard deviations from a 15 by 15 median."""
    return np.abs(off - median_filter(off, size=(15, 15))) > 5 * off[np.abs(off) < 100].std()


@pytest.mark.parametrize("name", PUBLISHED, ids=IDS[3:])
def test_he_i_footprint_pixel_by_pixel(name):
    """c3-overlap (c): under He I the v2 map holds every flag of the published map, or the difference is explained."""
    s = _set(name)
    footprint = _footprint(s)
    cluster = [(1044, 449), (1044, 450), (1044, 451), (1045, 449), (1045, 450), (1045, 451), (1046, 450)]
    assert all(s.v2[p] and s.warp[p] and footprint[p] for p in cluster)  # the hot cluster at nod A
    assert s.v2[1086, 482] and footprint[1086, 482]  # at He I, jumps by 200 ADU from frame to frame

    # LCO26a s1 was made from the mean of the lamp-off frames, so a cosmic ray in one frame became a bad pixel
    left_out = s.warp & ~s.v2 & footprint
    if left_out.any():
        frames = _stack(s.off_paths)
        mean, median = _warp_hot(frames.mean(axis=0)), _warp_hot(np.median(frames, axis=0))
        assert (mean & ~median & left_out).sum() == left_out.sum()

    # what v2 adds is hot, off in response (beside bad pixels a little is enough), or noisy
    response, excess, _ = _yardstick(name)
    added = s.v2 & ~s.warp & footprint
    beside = maximum_filter(s.v2 & s.warp, size=3)
    bad = (np.abs(excess) > 4) | (np.abs(response - 1) > np.where(beside, 0.04, 0.12)) | (s.scatter > 5.8 * np.median(s.scatter))
    assert (added & bad).sum() == added.sum()
    assert added.sum() <= 0.003 * footprint.sum()


# --- spectra made with the map, through decanter v1.1.1 --------------------------


def _with_map(calibration, mask, folder):
    """A v1.1.1 calibration set with its bad pixel map replaced."""
    path = folder / "map.fits"
    fits.writeto(path, mask.astype(np.float32), overwrite=True)
    return dataclasses.replace(calibration, static_bp_mask=path)


def _changes(case, mask, folder):
    """Step-eight spectra of a science pair made with this map, against those of the references, order by order.

    Returns the share of samples that are unchanged to the bit, the share changed by less than 0.1 %, the share changed
    by more than 1 %, and the mean change.
    """
    obj, sky = (cases.need(case.raw(frame)) for frame in case.pairs[0])
    calibration = _with_map(cases.warp_set(case), mask, folder)
    reduced = decanter_v111.reduce(obj, calibration, sky=sky, mode="warp-clone", save_intermediates=True)
    rows = []
    for order in case.orders:
        warp, v111 = (read_image(cases.need(case.product("s8", source=q, order=order))).ravel() for q in ("warp", "v111"))
        assert np.array_equal(warp, v111)
        spectrum = np.asarray(v111_api._truncated_c(reduced.intermediates, order), float).ravel()
        n = warp.size
        inner = slice(n // 10, n - n // 10)
        level = np.maximum(median_filter(warp, size=101), 0.05 * np.median(warp[inner]))
        change = ((spectrum - warp) / level)[inner]
        size = np.abs(change)
        rows.append((np.mean(size == 0), np.mean(size < 0.001), np.mean(size > 0.01), abs(change.mean())))
    return np.array(rows)


@pytest.mark.filterwarnings("ignore:fixpix")
@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_spectra_against_warp_and_v111(case, tmp_path):
    """The v2 map in place of WARP's changes only the samples that see a pixel on which the two differ.

    With WARP's map v1.1.1 gives the spectra of both references to the bit, so every change is the map's. The others
    can move by a part in ten thousand, when the maps differ between the orders, where the scattered light is
    measured. HIRES-Y has its map from the flats of its own set. The HIRES-J and WIDE sets of these frames have no
    raw flats on disk: their map comes from another run, 10 and 21 months away.
    """
    mask = next(_set(c.name).v2 for c in cases.CALIBRATION.values() if c.mode == case.mode)
    _, kept, above, mean = _changes(case, mask, tmp_path).T
    assert kept.min() > 0.6 and np.median(kept) > 0.9  # measured, worst order: 0.62 in HIRES-J
    assert np.median(above) < 0.02  # measured: 0.012 in HIRES-J
    assert np.median(mean) < 5e-4 and mean.max() < 8e-3
    if 163 in case.orders:
        he_i = case.orders.index(163)
        assert above[he_i] < 0.003 and mean[he_i] < 5e-5
        # one column off, the map leaves real bad pixels in, and they reach every sample through the scattered light
        assert _changes(case, np.roll(mask, 1, axis=1), tmp_path)[:, 0].max() < 0.05


@pytest.mark.filterwarnings("ignore:fixpix")
def test_no_spikes_at_he_i(tmp_path):
    """A pair of a star with the published map and with the v2 map, and nod A with no sky frame: count the spikes."""
    s = _set(SETS[3])
    obj, sky = cases.star_frames("beside_flagged_pixels")  # nod A, nod B
    config = dataclasses.replace(decanter_v111.Config(), flag_skyemission=False)
    published = Calibration.from_dir(s.warp_path.parent)
    spectra = {}
    for key, calibration in (("published", published), ("v2", _with_map(published, s.v2, tmp_path))):
        for nod, pair in (("A", (obj, sky)), ("B", (sky, obj)), ("A alone", (obj, None))):
            result = decanter_v111.reduce(pair[0], calibration, sky=pair[1], mode="warp-clone", save_intermediates=False, config=config)
            spectra[key, nod] = {m: result.obj[(1.30, m)] for m in (163, 170, 184)}
    for nod in ("A", "B", "A alone"):
        for order in (163, 170, 184):
            old, new = spectra["published", nod][order], spectra["v2", nod][order]
            ratio = (np.asarray(new.flux, float) / np.asarray(old.flux, float))[200:-200]
            change = np.abs(ratio / median_filter(ratio, size=101, mode="nearest") - 1)
            wave = (old.crval1 + (np.arange(1, len(old.flux) + 1) - old.crpix1) * old.cdelt1)[200:-200]
            if order == 163:
                assert (change > 0.01).sum() <= 2  # measured: 0, 1 and 0, at 10805.6 A
                assert (change > 0.005).sum() <= 15  # measured: 10, 10 and 7 of 2,090
                assert change[(wave > 10828) & (wave < 10838)].max() < 0.005  # He I; measured: 0.0026
            assert (change > 0.01).sum() <= 25  # measured: 17 in order 170, where a dead patch is, and 0


# --- step file and plot ---------------------------------------------------------


@pytest.mark.parametrize("name", SETS, ids=IDS)
def test_step_file_and_plot(name):
    s = _set(name)
    write_step(cases.OUT / name, name, "c3", mask=s.v2)
    _plot(s)


def _plot(s):
    """The map over the whole detector, and a close look at one order over the flat lamp."""
    vp = cases.vplot()
    rows = np.arange(2048)
    middle = round(s.he_row) if s.he_row else 1024
    y0, y1 = middle - 70, middle + 70
    centre = round(s.trace[middle])
    x0, x1, ya, yb = centre - 46, centre + 46, y0 - 12, y1 + 12
    fig, (a, b) = vp.figure(ncols=2, gridspec_kw=dict(width_ratios=[1.2, 1]))
    vp.mask(a, maximum_filter(s.v2, size=5), extent=(-0.5, 2047.5, -0.5, 2047.5), aspect="equal")
    a.plot([x0, x1, x1, x0, x0], [ya, ya, yb, yb, ya], color=vp.INK, lw=1.0)
    a.annotate("zoom", (x1, yb), xytext=(6, 4), textcoords="offset points", fontsize=9, color=vp.INK)
    a.grid(False)
    a.set_xlabel("x [pixel]")
    a.set_ylabel("y [pixel]")
    a.set_title("whole detector, flagged pixels drawn 5 px wide", loc="left")
    extent = (x0 - 0.5, x1 - 0.5, ya - 0.5, yb - 0.5)
    vp.image(b, s.lamp[ya:yb, x0:x1], kind="seq", label="flat on minus off [ADU]", extent=extent, vmin=0)
    v2, warp = s.v2[ya:yb, x0:x1], s.warp[ya:yb, x0:x1]
    whole = binary_opening(warp, np.ones((9, 1)))  # WARP flags whole stretches of an order in HIRES-J
    b.imshow(np.where(whole, 1.0, np.nan), cmap=ListedColormap([vp.WARP]), alpha=0.7, extent=extent, aspect="auto")
    wy, wx = np.nonzero(warp & ~whole)
    b.plot(wx + x0, wy + ya, ls="none", marker="o", ms=8.5, mfc="none", mec=vp.WARP, mew=1.4)
    fy, fx = np.nonzero(v2)
    b.plot(fx + x0, fy + ya, ls="none", marker="s", ms=4, mfc=vp.FLAG, mec="white", mew=0.4)
    r, t = rows[y0 : y1 + 1], s.trace[y0 : y1 + 1]
    b.plot(np.r_[t - 28, (t + 28)[::-1], t[0] - 28], np.r_[r, r[::-1], r[0]], color=vp.INK, lw=1.0, ls="--")
    for nod, offset in NOD.items():
        b.plot(np.r_[t + offset - 5, (t + offset + 5)[::-1], t[0] + offset - 5], np.r_[r, r[::-1], r[0]], color=vp.INK, lw=1.3)
        b.text(t[-1] + offset, y1 - 4, nod, ha="center", va="top", fontsize=11, fontweight="bold", color=vp.INK)
    if s.he_row:
        ends = np.array([-28.0, 28.0])
        yh = s.he_row + HE_SLOPE * ends
        xh = np.interp(yh, rows, s.trace) + ends
        b.plot(xh, yh, color=vp.INK, lw=1.2, ls=":")
        b.text(xh[1] + 2.5, yh[1] + 7, "He I", ha="left", va="center", fontsize=10, color=vp.INK)
    b.set_xlim(extent[:2])
    b.set_ylim(extent[2:])
    b.set_title(f"order {s.order}: v2 flags red, WARP flags orange; star at A and B", loc="left")
    window = (np.abs(s.slit) <= 28) & (rows[:, None] >= y0) & (rows[:, None] <= y1)
    v2, warp = s.v2 & LIGHT, s.warp & LIGHT
    vp.header(fig, test=s.name, frame=f"raw {s.night}", step="c3", name="bad_pixel_map",
              what=f"flagged pixels in red: {v2.sum():,} ({100 * v2.sum() / LIGHT.sum():.2f} % of the detector), WARP {warp.sum():,}",
              stat=f"in the dashed window: v2 {(v2 & window).sum()}, WARP {(warp & window).sum()}")
    vp.save(fig, cases.PLOTS, test=s.name, step="c3")
