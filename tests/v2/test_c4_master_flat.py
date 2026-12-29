"""Calibration step four, ``master_flat``, against WARP's flats and inside v1.1.1's reduction.

The step is tested alone: the lamp-on and lamp-off master frames and the bad
pixels are the reference products of steps one and three, and the order mask is
step two's. Its flat is held against

* the flat ``Warp_calib.py`` makes of the same master frames, in HIRES-Y,
  HIRES-J and WIDE, and the four published WARP flats whose raw frames are on
  disk, combined by step one (decanter v1.1.1 has no flat of its own, it reads
  WARP's);
* lamp frames with a planted pattern, an added pedestal and an added ramp;
* a synthetic lamp frame with a known answer;
* a star near the end of the slit;
* science spectra: the reference frames taken through v1.1.1 with the v2 flat
  in place of WARP's.

v2 differs from WARP on purpose; the docstring of ``master_flat`` says where and
why. At either end of the slit v2's flat falls as the square root of WARP's,
because starlight does, and it is zero below half light. Bad pixels are zero and
not interpolated.
"""

import dataclasses
import warnings
from functools import cache
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import median_filter, uniform_filter1d

from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.v2 import calibrate, frame_combination, master_flat, order_trace
from decanter.v2.archive import read_archive
from decanter.v2.c2_order_trace import GUESS, _order_mask
from decanter.v2.c4_master_flat import _for_starlight
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import READ_NOISE
from tests.v2 import cases, v111

# decanter v1.1.1, the reference these tests compare with
decanter_v111 = v111.module()

CASES = list(cases.CALIBRATION.values())
IDS = [case.mode for case in CASES]
HIRES_Y, HIRES_J, WIDE = CASES
X = np.arange(2048)
ROWS = X[:, None]
MIN_FLAT = 0.05  # science step four uses no flat below this

_step = jax.jit(master_flat)


def _run(*args):
    return np.asarray(_step(*args))


@cache
def _traced(case):
    """Step two's trace of each order, and its order mask."""
    multihole = read_image(cases.need(case.product("c1_multihole")))
    trace, order_mask = jax.jit(order_trace)(multihole, GUESS[case.mode])
    return {m: np.asarray(centre) for m, centre in trace.items()}, np.asarray(order_mask)


def _bad(warp_mask):
    """WARP's bad pixels, and the four reference rows and columns that step three adds."""
    bad = warp_mask > 0
    bad[:4] = bad[-4:] = bad[:, :4] = bad[:, -4:] = True
    return bad


@cache
def _inputs(case):
    """Lamp on, lamp off and bad pixels, as WARP was given or made them, and the order mask."""
    lamp_on, lamp_off, bad = (
        read_image(cases.need(case.product(key))) for key in ("c1_flat_on", "c1_flat_off", "c3")
    )
    return lamp_on, lamp_off, _bad(bad), _traced(case)[1]


@cache
def _flat(case):
    return _run(*_inputs(case))


@cache
def _warp_flat(case):
    """The flat WARP makes of them, with the last move of step four made on it too."""
    return np.asarray(_for_starlight(read_image(cases.need(case.product("c4")))))


@cache
def _slit(case):
    """Each pixel's order and its distance from the trace of that order [pixels]."""
    return _nearest(_traced(case)[0])


def _nearest(trace):
    distance, order = np.full((2048, 2048), 1e9), np.zeros((2048, 2048), int)
    for m, centre in trace.items():
        offset = X - centre[:, None]
        nearer = np.abs(offset) < np.abs(distance)
        distance[nearer], order[nearer] = offset[nearer], m
    return order, distance


@cache
def _inside(case):
    """Good pixels within 26 of a trace, where neither flat is too low to be used."""
    _, distance = _slit(case)
    usable = (_flat(case) >= MIN_FLAT) & (_warp_flat(case) >= MIN_FLAT)
    return usable & (np.abs(distance) <= 26) & ~_inputs(case)[2] & (ROWS >= 40) & (ROWS < 2000)


def _mean_along(image, where, rows=31):
    """Mean over ``rows`` pixels along the column, of the pixels ``where`` only."""
    total = uniform_filter1d(np.where(where, image, 0.0), rows, axis=0, mode="constant")
    share = uniform_filter1d(where.astype(float), rows, axis=0, mode="constant")
    return total / np.maximum(share, 0.2 / rows)


def _response(image, where):
    """The pixel response in a lamp image: the image over its own mean along the column, minus one."""
    return np.where(where, image / np.where(where, _mean_along(image, where), 1.0) - 1, 0.0)


def _width(values):
    """Robust standard deviation."""
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def _slope(y, x):
    """Least-squares slope of ``y`` on ``x`` through the origin, without the 1 % largest misfits."""
    keep = np.abs(y - x) < np.quantile(np.abs(y - x), 0.99)
    return np.sum(y[keep] * x[keep]) / np.sum(x[keep] ** 2)


def _regions(case, where):
    """``where`` in all orders, and in the He I (or middle) order."""
    return where, where & (_slit(case)[0] == cases.HE_ORDER[case.mode])


# --- the pixel response is WARP's ----------------------------------------------------


def _compare(flat, warp, lamp, direct, where):
    """Scatter of the ratio of two flats [%], and the response of each.

    WARP subtracts the scattered light in counts. That leaves the response of
    all the light, ``lamp``, on the part that remains, ``direct``: too large by
    the factor ``lamp / direct``, which is divided out here.
    """
    ratio = 100 * _response(flat / np.where(where, warp, 1.0), where)
    deflate = _mean_along(direct, where) / np.where(where, _mean_along(lamp, where), 1.0)
    return ratio, _response(flat, where), _response(warp, where) * deflate


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_pixel_response_is_warps(case):
    """Check c4-archive on the flat WARP makes of the same master frames, in all three modes."""
    where = _inside(case)
    lamp_on, lamp_off, _, _ = _inputs(case)
    warp = _warp_flat(case)
    ratio, ours, warps = _compare(_flat(case), warp, lamp_on - lamp_off, 1e4 * warp, where)
    as_written = _response(warp, where)
    for region in _regions(case, where):
        assert 1.4 < 100 * _width(ours[region]) < 2.0  # the response itself, 1.8 %
        # the plan's pass line for order 163 (0.22 over all orders); measured 0.03 to 0.11
        assert _width(ratio[region]) <= 0.15
        assert abs(_slope(ours[region], warps[region]) - 1) < 0.02  # measured 1.001 to 1.008
        # against WARP's response as it stands: smaller by the light WARP subtracts
        assert 0.90 < _slope(ours[region], as_written[region]) < 0.99


WRONG = {
    "one pixel off": lambda flat, where: np.roll(flat, 1, axis=0),
    "smoothed": lambda flat, where: _mean_along(flat, where, rows=3),
    "no response": _mean_along,
}


@pytest.mark.parametrize("wrong", WRONG)
def test_a_wrong_response_fails_the_comparison(wrong):
    where = _inside(HIRES_Y)
    lamp_on, lamp_off, _, _ = _inputs(HIRES_Y)
    warp = _warp_flat(HIRES_Y)
    flat = WRONG[wrong](_flat(HIRES_Y), where)
    ratio, ours, warps = _compare(flat, warp, lamp_on - lamp_off, 1e4 * warp, where)
    assert _width(ratio[where]) > 0.4 and _slope(ours[where], warps[where]) < 0.9  # fail lines


@cache
def _published(name):
    """A published WARP flat, the v2 flat of the same raw frames, and where to compare them.

    The published flat is taken as ``decanter.calibrate`` uses it: with the last move of step four.
    """
    calibration = Calibration.from_dir(cases.archive_set(name))
    flat = np.asarray(_for_starlight(read_image(calibration.flat)))
    bad = _bad(read_image(calibration.static_bp_mask))
    apertures = ApertureSet.load(calibration.apdb_multihole).apertures
    trace = {m: np.asarray(apertures[m].trace_x) - 1 for m in HIRES_Y.orders}

    def master(paths):
        """Step one's master of a run of frames, which are single reads. The rule on frames from
        before the detector has settled is left off: the published flats hold them too."""
        frames = np.stack([read_image(path) for path in paths])
        return np.asarray(frame_combination(frames, read_noise=READ_NOISE[1])[0])

    lamp_on, lamp_off = map(master, cases.published_flat_frames(name))
    order, distance = _nearest(trace)
    ours = _run(lamp_on, lamp_off, bad, _order_mask(trace))
    where = (ours >= MIN_FLAT) & (flat >= MIN_FLAT) & ~bad & (np.abs(distance) <= 26)
    return ours, flat, lamp_on - lamp_off, where & (ROWS >= 40) & (ROWS < 2000), order, distance


@pytest.mark.parametrize("name", cases.PUBLISHED_FLATS)
def test_pixel_response_is_that_of_the_published_flats(name):
    """Check c4-archive on the four sets with their raw frames on disk.

    The plan passes at 0.15 % in order 163 and 0.22 % over all orders, and fails
    order 163 at 0.30 %. The published flats are averages. Those of 2025-08-06
    and 2025-10-02 are the mean of all lamp frames but the lowest, frames of the
    settling lamp included, which leaves the response of the second 3 % weaker
    than that of the settled lamp.
    """
    flat, warp, lamp, where, order, _ = _published(name)
    ratio, ours, warps = _compare(flat, warp, lamp, 1e4 * flat, where)
    for region in (where, where & (order == 163)):
        # the plan's pass line over all orders; measured 0.17 to 0.20, in order 163 0.15 to 0.21
        assert _width(ratio[region]) <= 0.22
        assert abs(_slope(ours[region], warps[region]) - 1) < 0.03  # the plan's; 0.980 to 1.029


# --- the scattered light -------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_planted_pattern_comes_back_at_full_strength(case):
    """Check c4-response: a 1 % checkerboard and a column 2 % brighter, in the lamp-on frame."""
    lamp_on, lamp_off, bad, order_mask = _inputs(case)
    column = round(_traced(case)[0][cases.HE_ORDER[case.mode]][1024])
    pattern = 1 + 0.01 * ((X + ROWS) % 2) + 0.02 * (column == X)
    where = _inside(case)
    planted = _response(np.broadcast_to(pattern, lamp_on.shape), where)
    found = _response(_run(lamp_on * pattern, lamp_off, bad, order_mask), where)
    found -= _response(_flat(case), where)
    for region in _regions(case, where):
        strength = np.sum(found[region] * planted[region]) / np.sum(planted[region] ** 2)
        assert abs(strength - 1) < 0.01  # the plan's line is 0.05; subtraction gives 1.02 to 1.09


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("shape", ["pedestal", "ramp"])
def test_light_added_everywhere_is_taken_out(case, shape):
    """Check c4-response: 300 ADU more in the lamp-on frame, or 0 to 300 across the detector.

    The last orders on the right have no room between them. The light there is
    taken to be that of the last gap, so the flat follows the ramp by up to 2 %.
    """
    lamp_on, lamp_off, bad, order_mask = _inputs(case)
    added = 300.0 if shape == "pedestal" else 300.0 * X / 2047
    where = _inside(case)
    after = _run(lamp_on + added, lamp_off, bad, order_mask)
    change = 100 * (after / np.where(where, _flat(case), 1.0) - 1)
    everywhere, middle = _regions(case, where)
    assert abs(np.median(change[middle])) < 0.05 and _width(change[middle]) < 0.1
    assert np.quantile(np.abs(change[middle]), 0.68) < 0.3  # the plan's line
    bright = np.abs(change[everywhere & (_flat(case) > 0.5)])
    assert np.median(bright) < 0.1 and np.quantile(bright, 0.99) < 2.5


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_gaps_hidden_from_the_step_change_little(case):
    """Every second gap between the orders is flagged bad: the surface has to bridge it."""
    lamp_on, lamp_off, bad, order_mask = _inputs(case)
    trace = list(_traced(case)[0].values())
    hidden = np.zeros_like(bad)
    for left, right in list(pairwise(trace))[::2]:
        hidden |= (left[:, None] + 32.5 < X) & (right[:, None] - 32.5 > X)
    where = _inside(case)
    after = _run(lamp_on, lamp_off, bad | (hidden & ~order_mask), order_mask)
    change = 100 * np.abs(after / np.where(where, _flat(case), 1.0) - 1)
    assert np.median(change[where]) < 0.1 and np.quantile(change[where], 0.99) < 1.5


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_smooth_shape_against_warps(case):
    """The blaze in the flat: published flat in HIRES-Y, the rebuilt ones in the other modes.

    On the HIRES-Y master frames the scattered-light surface of an unattended
    ``Warp_calib.py`` runs from -3,000 to +4,300 ADU. The light between the
    orders is 150 to 600. The four published flats that could be checked do not
    have this fault.
    """
    if case is HIRES_Y:
        flat, warp, _, where, _, _ = _published(case.name)
    else:
        flat, warp, where = _flat(case), _warp_flat(case), _inside(case)
    ratio = _mean_along(flat, where)[where] / _mean_along(warp, where)[where]
    ratio /= np.median(ratio)
    low, high = np.quantile(ratio, [0.01, 0.99])
    assert low > 0.95 and high < 1.05  # measured 0.972 to 1.040, the ends at the faint ends
    low, high = np.quantile(ratio[warp[where] > 0.2], [0.01, 0.99])
    assert low > 0.99 and high < 1.03  # 0.992 to 1.023


# --- edges, gaps and bad pixels ------------------------------------------------------


def test_slit_profile_is_that_of_the_published_flat():
    """The plan's edge gap: median ratio of the two flats at each position along the slit."""
    flat, warp, _, _, _, distance = _published(HIRES_Y.name)
    lit = (flat > 0) & (warp > 0.2) & (ROWS >= 200) & (ROWS < 1850)
    ratio = np.where(lit, flat / np.where(lit, warp, 1.0), np.nan)
    profile = {s: np.median(ratio[lit & (np.abs(distance - s) < 0.5)]) for s in range(-28, 28)}
    middle = np.median(list(profile.values()))
    for s, value in profile.items():  # measured: 0.08 % to 24 pixels, 0.4 % at 28
        assert abs(value / middle - 1) < (0.001 if abs(s) <= 24 else 0.01)
    # and the slit ends where it does in WARP's flat: at 27 to 28 pixels on either side
    for s, share in {-28: 0.9, -26: 0.99, 25: 0.99, 27: 0.5}.items():
        assert np.mean(flat[(np.abs(distance - s) < 0.5) & (warp > 0.2)] > 0) > share


def _archive(case):
    """The flat, bad pixels and trace that ``decanter.calibrate`` starts from in a published set."""
    bad = read_image(cases.warp_set(case).static_bp_mask) > 0
    return cases.flat(case), bad, read_archive(case.calibration_dir)[0]


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=lambda case: case.mode)
def test_the_ends_fall_as_the_square_root_of_the_lamps(case):
    """The last move of the step, on the published flat of each mode."""
    flat, bad, trace = _archive(case)
    new = np.asarray(jax.jit(_for_starlight)(flat))
    centre = np.stack(list(trace.values())[1:-1])[:, 600:1500]

    def fall(image, offset):
        """The light ``offset`` pixels from the trace over that at 20, median along each order."""
        image = np.where(bad | (image == 0), np.nan, image)
        columns = (np.round(centre + s).astype(int) for s in (offset, np.sign(offset) * 20))
        at_end, further_in = (image[X[600:1500], x] for x in columns)
        return np.nanmedian(at_end / further_in, axis=1)

    for offset in (-27, -26, -25, 25, 26, 27):
        share = fall(new, offset) / np.sqrt(fall(flat, offset))
        assert np.all((share > 0.96) & (share < 1.005))  # measured 0.971 to 0.998
    assert 0.4 < np.median(fall(flat, 27)) < 0.7  # it is a fall to a half that is taken out

    _, distance = _nearest(trace)
    inner = (np.abs(distance) < 22) & (flat >= MIN_FLAT) & ~bad
    assert np.array_equal(new[inner], flat[inner]) and np.array_equal(new > 0, flat > 0)
    # a bad pixel, zero in v2's own flat, is not taken for the end of the slit
    hole = bad | (np.random.default_rng(1).random(flat.shape) < 0.02)
    new = np.asarray(_for_starlight(np.where(hole, 0.0, flat)))
    assert (new != flat)[inner & ~hole].sum() < 50  # measured 6 to 31, beside dead patches


def test_a_star_near_the_end_of_the_slit_keeps_its_brightness(tmp_path):
    """The night ``Y9``: at nod B the star is 6.5 pixels from the upper end of the slit.

    At nod A that end is 38 pixels away. The light on the star's upper side is compared at the two
    nods, at the same distances from its centre. Divided by the published flat, with the whole fall
    of the lamp, it grows by 40 % toward the end. The flat of ``decanter.calibrate`` is the right one.
    """
    case = cases.OTHER["Y9"]
    flat, bad, trace = _archive(case)
    rows = slice(600, 1500)
    pairs = [[cases.need(case.raw(frame)) for frame in pair] for pair in case.pairs]
    pairs = [pair for pair in pairs if fits.getheader(pair[0])["NODPOS"][0] == "A"]
    star = np.median([read_image(a)[rows] - read_image(b)[rows] for a, b in pairs], axis=0)

    def upper_side(flat, order, sign, centre):
        """The star's light 3.5 to 6.5 pixels above its centre, over its light within 4 pixels."""
        good = (flat[rows] >= MIN_FLAT) & ~bad[rows]
        light = sign * star / np.where(good, flat[rows], 1.0)
        distance = X - trace[order][rows, None]
        for _ in range(6):
            near = good & (np.abs(distance - centre) < 4)
            centre = np.average(distance[near], weights=light[near])
        above = [good & (np.abs(distance - centre - d) < 0.25) for d in np.arange(3.5, 6.6, 0.5)]
        return np.array([light[part].mean() for part in above]) / light[near].mean()

    def growth(flat):
        """How much too bright the star is at each of the distances, and in all."""
        at_a = np.array([upper_side(flat, m, 1, -10.5) for m in range(162, 183)])
        at_b = np.array([upper_side(flat, m, -1, 20.8) for m in range(162, 183)])
        ratio = np.median(at_b / at_a, axis=0)
        growth = ratio / ratio[:3].mean() - 1
        return growth, np.sum(growth * np.median(at_a, axis=0)) * 0.5 / 8

    along, in_all = growth(flat)
    assert along[-1] > 0.3 and in_all > 0.004  # measured 0.40 and 0.0049
    along, in_all = growth(calibrate(case.calibration_dir, tmp_path, **cases.OFF)["c4"]["flat"])
    assert np.abs(along).max() < 0.03 and abs(in_all) < 0.001  # measured 0.012 and 0.0002


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_zero_where_nothing_can_be_divided(case):
    lamp_on, lamp_off, bad, order_mask = _inputs(case)
    flat, (_, distance) = _flat(case), _slit(case)
    assert np.isfinite(flat).all() and flat.min() == 0
    assert not flat[bad].any() and not flat[~order_mask].any()
    # inside the slit only a pixel with less than half the response of its neighbours is zero
    good = (np.abs(distance) <= 26) & ~bad & (lamp_on - lamp_off > 1000)
    assert good.sum() > 1_800_000 and (flat[good] == 0).sum() < 50  # measured 22 to 34
    # and no pixel that step four would use lies outside the image of the slit
    x_first, x_last = (_traced(case)[0][m][:, None] for m in (case.orders[0], case.orders[-1]))
    between = (X > x_first) & (X < x_last) & (np.abs(distance) > 30)
    # (measured: one, beside the dead patch at (970, 1200))
    assert between.sum() > 50_000 and (flat[between] >= MIN_FLAT).sum() <= 1


def test_a_lamp_frame_with_a_known_answer():
    """Three orders, scattered light that changes along the row, pixel response, warm and bad pixels."""
    rng = np.random.default_rng(4)
    rows, columns = 400, 130
    x, y = np.arange(columns), np.arange(rows)[:, None]
    response = 1 + rng.normal(0, 0.02, (rows, columns))
    blaze = 9000 * np.exp(-(((y - 200) / 150.0) ** 2))
    order_mask, slit = np.zeros((2, rows, columns), bool)
    for centre in (15 + y / 40, 55 + y / 40, 95 + y / 40):
        order_mask |= np.abs(x - np.round(centre)) <= 12
        slit |= np.abs(x - np.round(centre)) <= 8
    light = np.where(slit, blaze, 0.0) + 400 + 1.5 * x
    lamp_off = rng.exponential(50, (rows, columns))  # warm pixels
    mask = rng.random((rows, columns)) < 0.02
    lamp_on = lamp_off + light * response
    lamp_on[mask] = rng.choice([np.nan, -1e5, 6e4], mask.sum())  # never read
    flat = _run(lamp_on, lamp_off, mask, order_mask)
    truth = np.where(slit & ~mask, response * blaze / 1e4, 0.0)
    lit = truth > 0
    assert np.array_equal(flat > 0, lit)  # the slit, the whole slit and nothing but the slit
    off = np.abs(flat[lit] / truth[lit] - 1)
    assert np.median(off) < 0.005 and off.max() < 0.05  # worst in the ten faintest rows


def test_twice_the_light_is_twice_the_flat():
    lamp_on, lamp_off, bad, order_mask = _inputs(WIDE)
    doubled = _run(2 * lamp_on, 2 * lamp_off, bad, order_mask)
    assert np.allclose(doubled, 2 * _flat(WIDE), rtol=1e-9, atol=1e-12)
    swapped = _run(lamp_off, lamp_on, bad, order_mask)
    assert swapped.max() < MIN_FLAT  # step four then flags the whole image


def test_from_the_raw_frames_with_steps_one_to_three(tmp_path):
    """All four steps as ``calibrate`` runs them, against the flat published for the same frames."""
    roles = {"flat_on": "flat_on", "flat_off": "flat_off", "arc": "comp", "multihole": "multihole"}
    source = {kind: [cases.need(p) for p in HIRES_Y.raw(role)] for kind, role in roles.items()}
    calibration = calibrate(source, cache=tmp_path, **cases.OFF)
    flat, bad = calibration["c4"]["flat"], calibration["c3"]["mask"]
    _, warp, lamp, where, _, _ = _published(HIRES_Y.name)
    where = where & ~bad & (flat >= MIN_FLAT)
    ratio, ours, warps = _compare(flat, warp, lamp, 1e4 * flat, where)
    # measured 0.27: the published flat is the mean of 19 of these lamp-on frames, seven of which
    # step one leaves out here
    assert _width(ratio[where]) < 0.30
    assert abs(_slope(ours[where], warps[where]) - 1) < 0.02


# --- science spectra -----------------------------------------------------------------


def _spectra(case, flat, bad, pair, tmp_path):
    """A pair through v1.1.1's own steps with ``flat`` as its master flat: spectra of FSR 1.30.

    ``bad`` is added to the static mask, as science step four masks the zeros of the v2 flat.
    """
    calibration = cases.warp_set(case)
    bad = bad | (read_image(calibration.static_bp_mask) > 0)
    paths = {"flat": tmp_path / "flat.fits", "static_bp_mask": tmp_path / "mask.fits"}
    header = fits.getheader(calibration.flat)
    for path, image in zip(paths.values(), (flat, bad), strict=True):
        fits.writeto(path, image.astype(np.float32), header, overwrite=True)
    calibration = dataclasses.replace(calibration, **paths)
    obj, sky = (cases.need(case.raw(frame)) for frame in pair)
    config = dataclasses.replace(decanter_v111.Config(), flag_skyemission=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reduced = decanter_v111.reduce(obj, calibration, sky=sky, mode="warp-clone", config=config)
    return {m: np.asarray(reduced.obj[(1.30, m)].flux, float) for m in case.orders}


def _pixel_ratio(spectrum, reference):
    """Ratio of two spectra without its smooth part, minus one [%], ends and deep lines left out."""
    ratio = spectrum / reference
    continuum = reference / median_filter(reference, 201, mode="nearest")
    ratio = 100 * (ratio / median_filter(ratio, 101, mode="nearest") - 1)
    return ratio[200:-200][continuum[200:-200] > 0.5]


def _zero_inside(flat, lamp):
    return (flat == 0) & (np.abs(_slit(lamp)[1]) <= 26)


@pytest.mark.parametrize("nod", ["A", "B"])
def test_he_spectrum_with_the_v2_flat(nod, tmp_path):
    """Check c4-science: a star with the v2 flat, against WARP's product and v1.1.1's own run."""
    case = cases.SCIENCE["quick_Y"]
    pair = case.pairs[0] if nod == "A" else case.pairs[0][::-1]
    flat, zero = _flat(HIRES_Y), _zero_inside(_flat(HIRES_Y), HIRES_Y)
    published = np.asarray(_for_starlight(_archive(case)[0]))
    ours = _spectra(case, flat, zero, pair, tmp_path)
    references = [_spectra(case, published, np.zeros_like(zero), pair, tmp_path)]
    if nod == "A":
        paths = {m: case.product("s10", order=m) for m in case.orders}
        references.append({m: read_image(cases.need(path)) for m, path in paths.items()})
    for reference in references:
        ratio = {m: np.abs(_pixel_ratio(ours[m], reference[m])) for m in case.orders}
        # He I order: the plan passes 0.08 % and five pixels above 0.5 %
        assert _width(_pixel_ratio(ours[163], reference[163])) < 0.05  # measured 0.040
        assert ratio[163].max() < 0.5
        assert max(_width(_pixel_ratio(ours[m], reference[m])) for m in case.orders) < 0.08
        # elsewhere one spot differs: the dead patch at (970, 1200), under nod B of order 169
        above = {m: np.sum(r > 1) for m, r in ratio.items()}
        assert above[169] == sum(above.values()) <= (0 if nod == "A" else 40)
        level = [np.median(ours[m] / reference[m]) for m in case.orders]
        assert 0.98 < min(level) and max(level) < 1.01  # measured 0.991 to 1.000


@pytest.mark.parametrize(
    "name, lamp, moved",
    [("quick_J", HIRES_J, -4), ("quick_W", WIDE, -20)],
    ids=["J", "WIDE"],
)
def test_spectra_with_the_flats_of_another_run(name, lamp, moved, tmp_path):
    """HIRES-J and WIDE have no raw flats of the run of their science frames.

    So the v2 flat and WARP's, both of the same lamp frames of another run, are
    moved along the rows onto the orders of the science frames, and the two
    spectra they give of the same pair are compared.
    """
    case = cases.SCIENCE[name]
    ours, warps = _flat(lamp), _warp_flat(lamp)
    zero = _zero_inside(ours, lamp) | _zero_inside(warps, lamp)
    ours, warps, zero = (np.roll(image, moved, axis=1) for image in (ours, warps, zero))
    ours, warps = (_spectra(case, flat, zero, case.pairs[0], tmp_path) for flat in (ours, warps))
    for m in case.orders[1:]:  # the first order has hardly any light
        ratio = _pixel_ratio(ours[m], warps[m])
        assert _width(ratio) < 0.05  # measured 0.004 to 0.036
        assert np.sum(np.abs(ratio) > 0.5) <= 5 and np.abs(ratio).max() < 1
        assert abs(np.median(ours[m] / warps[m]) - 1) < 0.005


# --- JAX -----------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    rng = np.random.default_rng(3)
    order_mask = np.zeros((40, 90), bool)
    light = np.full(order_mask.shape, 300.0)
    for centre in (15, 45, 75):
        order_mask[:, centre - 9 : centre + 10] = True
        light[:, centre - 6 : centre + 7] += 8000.0
    lamp_on, lamp_off = light * rng.normal(1, 0.02, light.shape), rng.normal(5, 1, light.shape)
    mask = rng.random(light.shape) < 0.03
    plain = master_flat(lamp_on, lamp_off, mask, order_mask)
    assert plain.dtype == jnp.float64
    assert np.allclose(plain, _step(lamp_on, lamp_off, mask, order_mask), rtol=1e-12, atol=1e-14)

    def total(lamp_on):
        return (master_flat(lamp_on, lamp_off, mask, order_mask) ** 2).sum()

    gradient = np.asarray(jax.grad(total)(jnp.asarray(lamp_on)))
    assert np.isfinite(gradient).all() and not gradient[mask].any()
    step = rng.normal(0, 1, light.shape)
    slope = (total(lamp_on + 1e-4 * step) - total(lamp_on - 1e-4 * step)) / 2e-4
    assert np.isclose(np.sum(gradient * step), slope, rtol=1e-5)


# --- step file and plot ----------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_step_file_and_plot(case):
    write_step(case.outdir, case.name, "c4", flat=_flat(case))
    _plot(case)


def _plot(case):
    """Two orders before and after: the lamp, the pixel response in the flat, and a cut across both."""
    vp = cases.vplot()
    lamp_on, lamp_off, _, _ = _inputs(case)
    lamp, flat, trace = lamp_on - lamp_off, _flat(case), _traced(case)[0]
    order = cases.HE_ORDER[case.mode]
    left, right = trace[order][1024], trace[order + 1][1024]
    y0, y1, x0, x1 = 900, 1150, round(left) - 58, round(right) + 58
    extent = (x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5)
    where = _inside(case)
    response = np.where(where, 100 * _response(flat, where), np.nan)
    ratio = 100 * _response(flat / np.where(where, _warp_flat(case), 1.0), where)

    fig, (first, second, third) = vp.figure(ncols=3)
    title = "before: lamp on − lamp off"  # noqa: RUF001
    vp.image(first, lamp[y0:y1, x0:x1], extent=extent, vmin=0, label="counts [ADU]", title=title)
    title, label = "after: pixel response in the flat", "flat / its smooth part − 1 [%]"  # noqa: RUF001
    look = dict(kind="div", vmin=-5, vmax=5, label=label, title=title, ylabel="")
    vp.image(second, response[y0:y1, x0:x1], extent=extent, **look)
    before, after = (image[1019:1030].mean(axis=0) for image in (lamp / 1e4, flat))
    third.plot(X[x0:x1], before[x0:x1], color=vp.BEFORE, label="before")
    third.plot(X[x0:x1], after[x0:x1], color=vp.V2, label="after: the flat")
    for m, x in ((order, left), (order + 1, right)):
        third.text(x, 0.45 * before[x0:x1].max(), f"m{m}", ha="center", color=vp.INK2)
    third.set(xlabel="x [pixel]", ylabel="value on row 1024 [1 = 10,000 ADU]")
    third.set_title(" ", loc="left")
    third.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncols=2, handlelength=1.4)
    what = "Lamp-off and scattered light taken out, zero outside the slit and on bad pixels"
    stat = f"pixel response differs from WARP's by {_width(ratio[where]):.2f} % per pixel"
    frame = f"raw {case.night}"
    vp.header(fig, test=case.name, frame=frame, step="c4", name="master_flat", what=what, stat=stat)
    vp.save(fig, cases.PLOTS, test=case.name, step="c4")
