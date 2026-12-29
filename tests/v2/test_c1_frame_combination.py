"""Calibration step one, ``frame_combination``, against WARP and decanter v1.1.1.

The WARP reference is the median of the raw frames as they are. The checks are
c1-noise and c1-level of the reviewed plan
(``qa/decanter_v2_validation/ALL_CHECKS.md``): the noise of the master, a frame
of another brightness, a spike in one frame, and a record of what was done with
every frame. The last test writes the ``_c1`` step files and the one
verification plot of each case.
"""

from collections import namedtuple
from functools import cache, lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import median_filter

from decanter.calib.aperture import ApertureSet
from decanter.v2 import frame_combination
from decanter.v2.c1_frame_combination import FAINT_AND_BRIGHT, SETTLED
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import GAIN, READ_NOISE
from tests.v2 import cases, v111
from tests.v2.cases import HE_ORDER, PIXEL_GAIN

# decanter v1.1.1, the reference these tests compare with
average_frames = v111.module("calib.trace").average_frames

Master = namedtuple("Master", "flux var mask scale used scatter")
CASES = list(cases.CALIBRATION.values())
MODES = [case.mode for case in CASES]
KINDS = ("flat_on", "flat_off", "arc", "multihole")
STACKS = [(case, kind) for case in CASES for kind in KINDS]
STACK_IDS = [f"{case.mode}-{kind}" for case, kind in STACKS]
#: Two HIRES-Y nights of lamp-on frames: a steady lamp, and one that drifts by 5 %.
FLAT_NIGHTS = ("2025_08_06", "2025_02_13")

#: Lamp-on frames are left out until the detector has settled, as in the pipeline.
LAMP_ON = dict(max_missing=SETTLED)
_step = jax.jit(frame_combination)


def _combine(frames, read_noise, **options):
    return Master(*(np.asarray(a) for a in _step(frames, read_noise=read_noise, **options)))


def _options(kind):
    return LAMP_ON if kind == "flat_on" else {}


def _read(paths):
    return np.stack([read_image(cases.need(path)) for path in paths])


def _paths(case, kind):
    cases.need(case.root)
    return case.raw("comp" if kind == "arc" else kind)


@lru_cache(maxsize=2)  # a stack takes up to 1 GB
def _frames(case, kind):
    """The raw frames of one kind, ``[n, y, x]``, and their read noise."""
    paths = _paths(case, kind)
    return _read(paths), READ_NOISE[fits.getheader(paths[0])["NDR"]]


@cache
def _master(case, kind):
    return _combine(*_frames(case, kind), **_options(kind))


def _master_of_all(case, kind):
    """The master without the settling rule: WARP's flats hold the unsettled lamp-on frames too."""
    return _combine(*_frames(case, kind)) if kind == "flat_on" else _master(case, kind)


@cache
def _halves(case, kind):
    """Masters of the odd and of the even frames, which share no noise."""
    frames, read_noise = _frames(case, kind)
    return tuple(_combine(frames[k::2], read_noise, **_options(kind)) for k in (0, 1))


@lru_cache(maxsize=1)
def _flats(night):
    """The 20 lamp-on frames of a HIRES-Y night, their read noise and their master."""
    if night == "2025_08_06":
        frames, read_noise = _frames(CASES[0], "flat_on")
    else:
        frames = _read(cases.published_flat_frames("calibration_LCO25a_setting4_HIRES-Y100")[0])
        read_noise = READ_NOISE[1]
    return frames, read_noise, _combine(frames, read_noise, **LAMP_ON)


@cache
def _lit(case):
    """True inside the orders, 28 pixels either side of a trace."""
    return fits.getdata(cases.need(case.product("c2_order_mask"))) > 0


@cache
def _slit_position(case):
    """Distance of every pixel from the trace of the He I or middle order, in pixels."""
    apertures = ApertureSet.load(cases.need(case.product("c2"))).apertures
    trace = np.asarray(apertures[HE_ORDER[case.mode]].trace_x)
    return np.arange(1, 2049)[None, :] - trace[:, None]


def _core(case):
    """The middle of that order: within 20 pixels of the trace, rows 40 to 2000."""
    core = np.abs(_slit_position(case)) <= 20
    core[:40] = core[2000:] = False
    return core


def _robust_width(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def _pixel_noise(ratio):
    """Robust pixel-to-pixel width of ``ratio``: rows differenced, so a gradient does not count."""
    return _robust_width((ratio[1:] - ratio[:-1]) / np.sqrt(2))


def _blocks(image, where, size=64):
    """Median of ``image`` in blocks of 64 by 64 pixels, where at least 500 pixels are ``where``."""
    n = image.shape[0] // size
    cut = np.where(where, image, np.nan).reshape(n, size, n, size).swapaxes(1, 2)
    cut = cut.reshape(n * n, -1)
    return np.nanmedian(cut[np.isfinite(cut).sum(axis=1) >= 500], axis=1)


# --- against the WARP and v1.1.1 products -----------------------------------


@pytest.mark.parametrize("case, kind", STACKS, ids=STACK_IDS)
def test_master_is_the_warp_master(case, kind):
    # to 3 % of the light, the drift of the lamp within a sequence, and to the noise
    flux, var, mask, *_ = _master_of_all(case, kind)
    warp = read_image(cases.need(case.product(f"c1_{kind}")))
    assert not mask.any()
    room = 0.03 * np.maximum(warp, 0) + 5 * np.sqrt(var)
    assert np.mean(np.abs(flux - warp) < room) > 0.9999
    lit = _lit(case) & (warp > 100)
    if kind != "flat_off":
        assert np.median(flux[lit] / warp[lit]) == pytest.approx(1.0, abs=0.007)


@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_lamp_off_master_is_the_v111_mean_without_the_spikes(case):
    # the lamp-off frames are alike, so the two differ only where one frame has a cosmic ray
    flux, var, *_ = _master(case, "flat_off")
    frames, _ = _frames(case, "flat_off")
    v111 = average_frames(_paths(case, "flat_off"))
    difference = (v111 - flux) / np.sqrt(var)
    assert abs(np.median(difference)) < 0.1 and _robust_width(difference) < 0.1
    spiked = difference > 5
    assert 5e-4 < spiked.mean() < 5e-3
    without = (frames[:, spiked].sum(axis=0) - frames[:, spiked].max(axis=0)) / (len(frames) - 1)
    assert np.mean(np.abs((flux[spiked] - without) / np.sqrt(var[spiked])) < 5) > 0.95


def test_lamp_on_minus_off_is_the_published_flat():
    # WARP's authors made the published set of this night from the same 40 raw frames
    case = CASES[0]
    folder = cases.archive_set(case.name)
    published = read_image(cases.need(folder / f"flat_{case.tag}_mscmn.fits"))
    bad = fits.getdata(cases.need(folder / f"mask_flat_{case.tag}.fits")) > 0
    good = (published > 0.05) & ~bad & (np.abs(_slit_position(case)) <= 26)
    good[:40] = good[2000:] = False

    def difference(flat):
        ratio = flat / np.maximum(published, 0.05)
        return _robust_width((ratio / median_filter(ratio, size=(31, 1)))[good])

    flat = _master_of_all(case, "flat_on").flux - _master(case, "flat_off").flux
    medians = read_image(case.product("c1_flat_on")) - read_image(case.product("c1_flat_off"))
    assert difference(flat) < 0.0020  # c4-archive passes at 0.15 % in order 163 and fails at 0.30 %
    assert difference(flat) < 0.8 * difference(medians)
    assert difference(np.roll(flat, 1, axis=0)) > 0.015  # one pixel off would show


def _line_centres(image, y, x):
    """Flux-weighted row of a line in the 9 rows about ``y``, counted from ``y``."""
    rows = np.arange(-4, 5)
    light = image[y[:, None] + rows, x[:, None]]
    light = light - light.min(axis=1, keepdims=True)
    return (light * rows).sum(axis=1) / light.sum(axis=1)


@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_arc_lines_stay_in_place(case):
    # Line brightnesses drift by 10 % and more within the 30 frames, and the
    # brightest lines are saturated. No line may move or lose its middle.
    flux = _master(case, "arc").flux
    warp = read_image(cases.need(case.product("c1_arc")))
    v111 = average_frames(_paths(case, "arc"))
    dark = _master(case, "flat_off").flux < 60  # not a hot pixel
    peak = (warp > 1000) & dark & _lit(case)
    for shift in (1, 2, 3, 4):
        peak &= (warp >= np.roll(warp, shift, axis=0)) & (warp >= np.roll(warp, -shift, axis=0))
    peak[:8] = peak[-8:] = False
    y, x = np.nonzero(peak)
    assert len(y) > 1000
    for reference in (warp, v111):
        moved = _line_centres(flux, y, x) - _line_centres(reference, y, x)
        assert abs(np.median(moved)) < 0.005 and _robust_width(moved) < 0.005
        assert np.abs(moved).max() < 0.06  # 0.01 px is 20 m/s in HIRES, 50 m/s in WIDE
    assert np.all(flux[y, x] > 0.95 * warp[y, x])


# --- c1-noise ---------------------------------------------------------------


@cache
def _noise(case):
    """Noise per pixel of the flat in that order, from its two halves: v2's master, and the median."""
    frames, _ = _frames(case, "flat_on")
    core = _core(case)
    level = _master(case, "flat_on").flux
    ours = [half.flux for half in _halves(case, "flat_on")]
    warp = [np.median(frames[k::2], axis=0) for k in (0, 1)]
    return tuple(_robust_width(((a - b) / level)[core]) / 2 for a, b in (ours, warp))


@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_noise_of_the_flat_is_below_that_of_a_median(case):
    noise, warp_noise = _noise(case)
    if case.mode == "HIRES-Y":
        assert noise < 0.0030  # the pass line, order m163
    frames, _ = _frames(case, "flat_on")
    halves = _halves(case, "flat_on")
    same = [np.median(frames[k::2][half.used], axis=0) for k, half in enumerate(halves)]
    level = _master(case, "flat_on").flux
    assert noise < 0.9 * _robust_width(((same[0] - same[1]) / level)[_core(case)]) / 2
    # WARP's median has the eight or nine unsettled frames in it as well, and no less noise
    assert noise < warp_noise


@pytest.mark.parametrize("kind", ["flat_on", "flat_off", "arc"])
@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_variance_is_the_scatter_between_two_halves(case, kind):
    a, b = _halves(case, kind)
    difference = (a.flux - b.flux) / np.sqrt(a.var + b.var)
    assert _pixel_noise(difference) == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize("bright", [(1.0,), (0.9, 1.0, 1.1), (0.8, 0.95) + (1.0,) * 18])
def test_variance_of_simulated_frames(bright):
    # frames drawn from the noise model: photon noise as a single pixel shows it, plus read noise
    rng = np.random.default_rng(1)
    truth = 20 + 9000 * np.sin(np.linspace(0, 20, 300))[:, None] ** 2 * np.ones(300)
    photons = rng.poisson(np.array(bright)[:, None, None] * truth * PIXEL_GAIN) / PIXEL_GAIN
    frames = photons + rng.normal(0.0, READ_NOISE[1] / GAIN, photons.shape)
    flux, var, mask, scale, used, _ = _combine(frames, READ_NOISE[1])
    assert np.allclose(scale, np.array(bright) / np.median(bright), rtol=5e-4)
    assert used.all() and not mask.any()
    chi = (flux - truth * np.median(bright)) / np.sqrt(var)
    assert np.std(chi) == pytest.approx(1.0, abs=0.02) and abs(np.mean(chi)) < 0.02


def test_master_is_the_sum_of_the_frames_on_record():
    # c1-noise (a): the same master from numpy, with the frames and brightnesses the step returns
    frames, read_noise = _frames(CASES[0], "flat_on")
    flux, var, _, scale, used, _ = _master(CASES[0], "flat_on")
    bright = scale[:, None, None]
    expected = bright * np.median(frames / bright, axis=0)
    noise = np.sqrt(np.maximum(expected, 0) / PIXEL_GAIN + (read_noise / GAIN) ** 2)
    kept = np.clip(frames, expected - 3 * noise, expected + 3 * noise)[used]
    assert np.allclose(flux, kept.sum(axis=0) / scale[used].sum(), rtol=1e-10, atol=1e-9)
    assert np.allclose(var, (noise[used] ** 2).sum(axis=0) / scale[used].sum() ** 2, rtol=1e-10)
    assert np.mean(kept != frames[used]) < 0.05  # little is cut back


# --- c1-level ---------------------------------------------------------------


@pytest.mark.parametrize("night", FLAT_NIGHTS)
def test_frame_at_another_brightness_changes_nothing(night):
    frames, read_noise, master = _flats(night)
    lit = _lit(CASES[0]) & (master.flux > 2000)
    for k in (0, 9, 19):
        dimmed = frames.copy()
        dimmed[k] *= 0.8
        other = _combine(dimmed, read_noise, **LAMP_ON)
        ratio = other.flux[lit] / master.flux[lit]
        level = np.median(ratio)
        assert np.median(np.abs(ratio / level - 1)) < 0.0005  # the pass line
        # the level is that of the median frame, which can be the next one in rank
        rest = np.arange(20) != k
        moved = np.median(master.scale[rest] / other.scale[rest])
        assert level == pytest.approx(moved, abs=2e-4)
        assert abs(level - 1) < (0.0005 if night == "2025_08_06" else 0.004)
        assert abs(np.median(dimmed.mean(axis=0)[lit] / frames.mean(axis=0)[lit]) - 1) > 0.007


@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_spike_in_one_frame_is_cut_back(case):
    frames, read_noise = _frames(case, "flat_on")
    master = _master(case, "flat_on")
    rng = np.random.default_rng(1)
    y, x = (a[rng.choice(len(a), 2000, replace=False)] for a in np.nonzero(_core(case)))
    spiked = frames.copy()
    spiked[10, y, x] += 5000
    change = (_combine(spiked, read_noise, **LAMP_ON).flux - master.flux) / np.sqrt(master.var)
    # a pixel cut back to 3 sigma of its frame moves the master of n frames by 3 / sqrt(n) of its own
    assert np.median(change[y, x]) < 3.6 / np.sqrt(master.used.sum())
    assert np.percentile(change[y, x], 99.5) < 3  # the fail line
    change[y, x] = 0
    assert np.abs(change).max() < 0.5
    assert np.median(5000 / 20 / np.sqrt(master.var[y, x])) > 10  # what a plain mean keeps


@pytest.mark.parametrize("night", FLAT_NIGHTS)
def test_unsettled_frames_do_not_bend_the_flat(night):
    # what the first ten flats change in blocks of 64 pixels, against the last ten alone
    frames, read_noise, master = _flats(night)
    lit = _lit(CASES[0]) & (master.flux > 2000)
    settled = _combine(frames[10:], read_noise).flux

    def bend(image, reference=settled):
        blocks = _blocks(image / np.where(lit, reference, 1.0), lit)
        return np.std(blocks / np.median(blocks))

    ours, without_the_rule = bend(master.flux), bend(_combine(frames, read_noise).flux)
    warp = bend(np.median(frames, axis=0), np.median(frames[10:], axis=0))
    v111 = bend(frames.mean(axis=0), frames[10:].mean(axis=0))
    assert ours < 0.0010 and without_the_rule > 0.0025
    assert ours < 0.25 * warp and ours < 0.1 * v111


def _settling(pace, frames=20):
    """Lamp-on frames of a detector whose traps fill, and what the light would be without them.

    The left half has 3,000 ADU and settles with ``pace`` frames, the right half has 12,000 and
    settles in one. The lamp wanders by 3 %.
    """
    number = np.arange(frames)
    lamp = 1 + 0.03 * np.sin(number)
    light = np.repeat([[3000.0, 12000.0]], 40, axis=0).repeat(40, axis=1)
    kept = 1 - np.stack([0.18 * np.exp(-number / pace), 0.13 * np.exp(-number)], axis=1)
    noise = np.random.default_rng(1).normal(0.0, 1.0, (frames, *light.shape))
    seen = light * lamp[:, None, None] * np.repeat(kept, 40, axis=1)[:, None, :]
    return seen + noise * np.sqrt(light / PIXEL_GAIN + 72), light


@pytest.mark.parametrize("pace, first", [(1.5, 6), (2.4, 8), (3.0, 10)])
def test_flats_count_from_the_frame_the_detector_has_settled(pace, first):
    # 1 % is missing at 3,000 ADU when 0.18 exp(-n / pace) has fallen to 0.01
    frames, light = _settling(pace)

    def faint_against_bright(master):
        seen = master.flux / light
        return np.median(seen[:, :40]) / np.median(seen[:, 40:])

    out, without_the_rule = (_combine(frames, READ_NOISE[1], **o) for o in (LAMP_ON, {}))
    assert np.flatnonzero(out.used)[0] + 1 == pytest.approx(first, abs=1)
    assert out.used[10:].all()  # the later half is the yardstick
    assert faint_against_bright(out) == pytest.approx(1.0, abs=0.004)
    assert faint_against_bright(without_the_rule) < faint_against_bright(out) - 0.001


def _settled_frames():
    """Twenty frames of the same lamp and the same detector, long after its traps are full."""
    return _settling(pace=1.0, frames=30)[0][10:]


@pytest.mark.parametrize("off", [-0.015, -0.006, 0.006, 0.015])
def test_faint_pixels_may_be_off_by_one_percent_either_way(off):
    # too little light: the traps still fill. Too much: the correction for persistence, which gives
    # the light back, went too far (by up to 2 % in frames 2 to 5)
    frames = _settled_frames()
    frames[1:5, :, :40] *= 1 + off
    used = _combine(frames, READ_NOISE[1], **LAMP_ON).used
    assert (np.flatnonzero(~used) + 1).tolist() == ([2, 3, 4, 5] if abs(off) > SETTLED else [])
    assert _combine(frames, READ_NOISE[1]).used.all()  # the misfit alone does not show it


def test_lamp_too_weak_for_the_test_of_settling_loses_no_frame():
    # nothing above 8,000 ADU to compare the pixels at 3,000 with
    frames = _settled_frames()
    frames[:, :, 40:] /= 2
    assert _combine(frames, READ_NOISE[1], **LAMP_ON).used.all()


def test_lamp_that_wanders_is_not_taken_for_an_unsettled_detector():
    frames = _settling(pace=1.0)[0][6:]
    wander = np.linspace(0.8, 1.2, len(frames))[:, None, None]
    for stack in (frames, frames * wander):
        assert _combine(stack, READ_NOISE[1], **LAMP_ON).used.all()


def test_every_frame_is_on_record():
    left_out = {
        ("HIRES-Y", "flat_on"): [1, 2, 3, 4, 5, 6, 7, 8],
        ("HIRES-J", "flat_on"): [1, 2, 3, 4, 5, 6, 7, 8],
        ("WIDE", "flat_on"): [1, 2, 3, 4, 5, 6, 7, 8],
        ("HIRES-Y", "arc"): [1],
        ("HIRES-J", "arc"): [1, 2],
        ("HIRES-Y", "multihole"): [1],
        ("HIRES-J", "multihole"): [1],
        ("WIDE", "multihole"): [1],
    }  # the detector settles, and the first arc frames still see the glow of the flats
    for case, kind in STACKS:
        used = _master(case, kind).used
        assert list(np.nonzero(~used)[0] + 1) == left_out.get((case.mode, kind), [])
    # the brightness is that of the light in the orders
    for case in CASES:
        frames, _ = _frames(case, "flat_on")
        master = _master(case, "flat_on")
        lit = _lit(case) & (master.flux > 2000)
        level = np.array([np.median(frame[lit] / master.flux[lit]) for frame in frames])
        assert np.allclose(master.scale[master.used], level[master.used], atol=0.005)
    # frames cut short: a flat of the WIDE night, an arc and a lamp-off frame of HIRES-J
    assert _master(CASES[2], "flat_on").scale[16] == pytest.approx(0.067, abs=0.005)
    assert _master(CASES[1], "arc").scale[23] == pytest.approx(0.22, abs=0.02)
    assert _master(CASES[1], "flat_off").scale[19] == pytest.approx(0.46, abs=0.02)


def test_frame_of_another_kind_does_no_harm():
    case = CASES[0]
    frames, read_noise = _frames(case, "flat_on")
    master = _master(case, "flat_on")
    lit = _lit(case) & (master.flux > 2000)
    (wide_slit,) = cases.raw_frames("2025_08_07", [53520])
    for path, bright, used in (
        (_paths(case, "flat_off")[0], (0, 0.01), True),  # no light, so no weight
        (wide_slit, (1.05, 1.2), False),
        (_paths(CASES[1], "flat_on")[10], (0.5, 1.0), False),  # the other mode
    ):
        other = _combine(np.concatenate([frames, _read([path])]), read_noise, **LAMP_ON)
        assert bright[0] < other.scale[-1] < bright[1] and other.used[-1] == used
        assert np.array_equal(other.used[:-1], master.used)
        ratio = other.flux[lit] / master.flux[lit]
        assert np.median(np.abs(ratio - 1)) < 0.0005


# --- the scatter between frames ---------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_scatter_shows_the_noisy_pixels(case):
    # step three calls a pixel noisy from its scatter between the lamp-off frames
    frames, read_noise = _frames(case, "flat_off")
    scatter = _master(case, "flat_off").scatter
    assert np.median(scatter) == pytest.approx(read_noise / GAIN, rel=0.08)
    by_deviation = 1.4826 * np.median(np.abs(frames - np.median(frames, axis=0)), axis=0)
    noisy = by_deviation > 5 * np.median(by_deviation)
    assert noisy.sum() > 1000
    assert np.mean(scatter[noisy] > 3 * np.median(scatter)) > 0.95
    assert np.mean(scatter > 3 * np.median(scatter)) < 0.005


def test_scatter_ignores_a_spike():
    rng = np.random.default_rng(1)
    frames = rng.normal(0.0, 8.5, (20, 50, 50)) + 100
    frames[3, 10, 10] += 1e4
    frames[:, 20, 20] = 100 + rng.normal(0.0, 85.0, 20)
    scatter = _combine(frames, READ_NOISE[1]).scatter
    assert scatter[10, 10] < 2 * np.median(scatter) and scatter[20, 20] > 4 * np.median(scatter)


# --- single frames, bad values, and JAX -------------------------------------


def test_one_frame_or_equal_frames_come_back():
    rng = np.random.default_rng(1)
    frame = rng.normal(500.0, 100.0, (30, 40))
    single = _combine(frame[None], READ_NOISE[1])
    assert np.allclose(single.flux, frame, rtol=1e-14) and not single.mask.any()
    assert np.allclose(single.var, np.maximum(frame, 0) / PIXEL_GAIN + (READ_NOISE[1] / GAIN) ** 2)
    assert single.scale == 1 and single.used.all() and not single.scatter.any()
    four = _combine(np.repeat(frame[None], 4, axis=0), READ_NOISE[1])
    assert np.allclose(four.flux, frame, rtol=1e-14) and np.allclose(four.var, single.var / 4)


def test_value_that_is_not_finite_is_left_out():
    rng = np.random.default_rng(1)
    frames = rng.normal(500.0, 15.0, (5, 30, 40))
    frames[1, 3, 4], frames[2, 5, 6], frames[:, 7, 8] = np.nan, np.inf, np.nan
    out = _combine(frames, READ_NOISE[1])
    assert np.argwhere(out.mask).tolist() == [[7, 8]]
    assert out.flux[7, 8] == out.var[7, 8] == out.scatter[7, 8] == 0
    assert all(np.isfinite(a).all() for a in out)
    rest = np.delete(frames[:, 3, 4], 1)
    assert out.flux[3, 4] == pytest.approx(rest.mean(), abs=2)
    assert out.var[3, 4] == pytest.approx(out.var[0, 0] * 5 / 4, rel=0.05)
    out = _combine(np.where(np.arange(5)[:, None, None] == 2, np.nan, frames), READ_NOISE[1])
    assert np.isfinite(out.flux).all()  # a whole frame of them


def test_types_and_shapes():
    frames = np.full((3, 4, 5), 100.0, dtype=np.float32)
    out = frame_combination(frames, read_noise=READ_NOISE[1])
    assert [a.dtype for a in out] == [float, float, bool, float, bool, float]
    assert [a.shape for a in out] == [(4, 5)] * 3 + [(3,)] * 2 + [(4, 5)]


def test_runs_under_jit_and_differentiates():
    rng = np.random.default_rng(2)
    light = 200.0 + 3000.0 * np.sin(np.linspace(0, 9, 30))[:, None] ** 2 * np.ones(20)
    frames = light + rng.normal(0.0, 1.0, (7, 30, 20)) * np.sqrt(light / PIXEL_GAIN + 72)
    for options in ({}, LAMP_ON):
        plain = frame_combination(frames, read_noise=READ_NOISE[1], **options)
        for a, b in zip(plain, _combine(frames, READ_NOISE[1], **options), strict=True):
            assert np.allclose(a, b, rtol=1e-12)

    def total(dim, gain, read_noise, output):
        stack = jnp.asarray(frames).at[3].multiply(dim)
        out = frame_combination(stack, read_noise=read_noise, gain=gain, **LAMP_ON)
        return out[output].sum()

    at = (0.9, GAIN, READ_NOISE[1])
    for output in (0, 1, 3, 5):  # flux, var, scale, scatter
        slopes = jax.grad(total, argnums=(0, 1, 2))(*at, output)
        for i, slope in enumerate(slopes):
            up, down = ([v + s * (j == i) for j, v in enumerate(at)] for s in (1e-6, -1e-6))
            measured = (total(*up, output) - total(*down, output)) / 2e-6
            assert slope == pytest.approx(float(measured), rel=1e-3, abs=1e-3)


# --- the step files and the one plot per case -------------------------------


def _plot(case):
    """One frame against the master, half against half, and what became of each frame."""
    vp = cases.vplot()
    frames, _ = _frames(case, "flat_on")
    flux, _, _, scale, used, _ = _master(case, "flat_on")
    a, b = _halves(case, "flat_on")
    core, position = _core(case), _slit_position(case)
    k = 12  # a settled frame
    pair = (frames[k] / scale[k] - frames[k + 1] / scale[k + 1]) / flux
    one = _robust_width(pair[core]) / np.sqrt(2)
    noise, warp_noise = _noise(case)

    rows = slice(1000, 1080)
    column = int(np.argmin(np.abs(position[1040])))
    columns = slice(column - 31, column + 31)
    extent = (columns.start + 0.5, columns.stop + 0.5, rows.start + 0.5, rows.stop + 0.5)

    def percent(ratio):
        cut = np.where(np.abs(position) <= 26, 100 * (ratio - 1), np.nan)[rows, columns]
        return cut - np.nanmedian(cut)

    fig, (left, middle, right) = vp.figure(ncols=3)
    show = dict(kind="div", extent=extent, vmin=-3, vmax=3)
    vp.image(
        left,
        percent(frames[k] / scale[k] / flux),
        colorbar=False,
        title="before: one frame / master - 1",
        **show,
    )
    vp.image(
        middle,
        percent(a.flux / b.flux),
        label="ratio - 1 [%]   (both images)",
        title="after: half the frames / other half - 1",
        **show,
    )

    # what the step decides on: light of the faint pixels over that of the bright ones
    first, last, above = FAINT_AND_BRIGHT
    typical = np.median(frames / scale[:, None, None], axis=0)
    faint, bright = (typical > first) & (typical < last), typical > above
    light = np.array([[frame[where].sum() for where in (faint, bright)] for frame in frames])
    late = light[len(light) // 2 :][used[len(light) // 2 :]].sum(axis=0)
    missing = 100 * (light[:, 0] / light[:, 1] * late[1] / late[0] - 1)
    number, whole = np.arange(1, len(scale) + 1), scale > 0.5
    right.plot(number[whole], missing[whole], "-", color=vp.BEFORE, lw=0.8, zorder=1)
    for chosen, colour, label in (
        (used & whole, vp.BEFORE, "in the master"),
        (~used & whole, vp.FLAG, "left out: not settled"),
    ):
        right.plot(number[chosen], missing[chosen], "o", color=colour, ms=5, label=label, zorder=2)
    for i in np.nonzero(~whole)[0]:
        note = f"frame {i + 1} cut short,\n{100 * scale[i]:.0f} % of the light"
        right.annotate(
            note, (number[i], -0.3), xytext=(0, -34), textcoords="offset points",
            ha="center", va="top", fontsize=8, color=vp.INK2,
            arrowprops=dict(arrowstyle="-", color=vp.INK2, lw=0.6),
        )  # fmt: skip
    right.axhline(0, color=vp.INK2, lw=0.6)
    for limit in (-100 * SETTLED, 100 * SETTLED):
        right.axhline(limit, color=vp.FLAG, lw=0.9, ls="--")
    right.text(0.8, -0.9, "within 1 %", color=vp.FLAG, va="bottom", fontsize=9)
    levels = f"faint: {first:,.0f} to {last:,.0f} ADU\nbright: above {above:,.0f} ADU"
    right.text(0.98, 0.42, levels, transform=right.transAxes, ha="right", color=vp.INK2)
    right.set_xticks([1, 5, 10, 15, 20])
    right.set_xlabel("lamp-on frame number")
    right.set_ylabel("light of the faint against the bright pixels [%]")
    right.set_title("every input frame", loc="left")
    right.legend(loc="lower right", handletextpad=0.2)
    vp.header(
        fig,
        test=case.name,
        step="c1",
        name="frame_combination",
        frame=f"raw {case.night}",
        what=f"{len(scale)} lamp-on frames into one master; images: order m{HE_ORDER[case.mode]}"
        + ("" if case.mode == "HIRES-J" else " (He I)"),
        stat=f"pixel noise {100 * one:.2f} % (one frame) -> {100 * noise:.2f} % (master); "
        f"WARP median {100 * warp_noise:.2f} %",
    )
    vp.save(fig, cases.PLOTS, test=case.name, step="c1")


@pytest.mark.parametrize("case", CASES, ids=MODES)
def test_step_files_and_plot(case):
    # one file per set, <set>_c1.fits: flat_on, flat_on_var, ... multihole_scatter
    arrays = {}
    for kind in KINDS:
        master = _master(case, kind)
        arrays[kind] = master.flux
        arrays |= {f"{kind}_{name}": a for name, a in master._asdict().items() if name != "flux"}
    write_step(case.outdir, case.name, "c1", **arrays)
    _plot(case)
