"""Step ``_r1``, ``nonlinearity``: raw counts back to the charge that was collected.

WARP and v1.1.1 have no such step, so there is no reference image. The checks:

* **The formula.** Frames are simulated read by read, as the detector takes them, in every read mode.
  The step has to give the charge back, and name the pixels that are saturated at the last read.
* **The curve**, against numbers of the analysis that measured it.
* **A steady lamp exposed for two different times** has collected charge in proportion to the time, at
  every light level and in every column. Two nights have such frames.
* **Noise.** Step one takes the variance from the corrected counts, and has to be right at all levels.

What the pipeline does with the step is in ``test_pipeline.py``. The last tests make the plots.
"""

from functools import cache
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import median_filter

from decanter.v2 import nonlinearity, sky_subtraction
from decanter.v2.io import read_image
from decanter.v2.r1_nonlinearity import FULL
from decanter.v2.s1_sky_subtraction import GAIN, READ_NOISE, READ_TIME
from tests.v2 import cases

#: Reads and seconds: the common read modes, and a frame of 300 s with 8 reads cut short after 25 s.
MODES = [(1, 2.0), (1, 10.0), (1, 300.0), (2, 10.0), (4, 30.0), (8, 45.0), (8, 300.0), (32, 840.0), (8, 25.4)]
#: Loss per count in every column, with the coefficients as the analysis wrote them
#: (qa/nonlinearity_persistence/v2_inputs/nonlinearity.json).
B = (1.3550059561125264e-6, 1.6211846482082039e-7, 7.085749205737826e-7, -2.100941267245048e-7, -4.348538795195724e-7)
LOSS = np.polynomial.Polynomial(B)((np.arange(2048) - 1023.5) / 1024)
#: Settled frames of a steady lamp at two exposure times: the first of four in each block, and the
#: zero level of the shorter exposure, from two frames with the slit closed.
LADDERS = {"2025_10_06": (57530, 57565, 0.0), "2026_06_27": (61376, 61410, -2.0)}


def _expose(charge, reads, time, rng=None):
    """A frame of steady light that makes ``charge`` in ``time``, read by read, with photon noise from ``rng``."""
    first = READ_TIME * np.arange(1, reads + 1)  # seconds from the reset to the reads of the first group
    seconds = np.diff(np.concatenate([[0], first, first + time]))
    arrived = charge[..., None] * seconds / time
    if rng is not None:
        arrived = rng.poisson(arrived * cases.PIXEL_GAIN) / cases.PIXEL_GAIN
    held = np.cumsum(arrived, axis=-1)
    counts = held * (1 - LOSS[:, None] * held)
    return counts[..., reads:].mean(axis=-1) - counts[..., :reads].mean(axis=-1)


# --- the formula and the curve --------------------------------------------------------------------


@pytest.mark.parametrize("reads, time", MODES)
def test_the_charge_comes_back(reads, time):
    most = FULL / (1 + reads * READ_TIME / time)  # in the exposure, when the last read sees FULL
    charge = np.linspace(0, 0.9999 * most, 40)[:, None] * np.ones(2048)
    frame = _expose(charge, reads, time)
    back, saturated = nonlinearity(frame, reads, time)
    assert np.allclose(back, charge, rtol=1e-6, atol=1e-9) and not saturated.any()
    # and it matters: at 30,000 counts 4 to 11 % are missing
    assert 0.04 < 1 - frame[-1].max() / charge[-1, 0] < 0.16


@pytest.mark.parametrize(
    "column, reads, time, recorded, collected",
    [
        (0, 8, 300.0, 30000.0, 31766.824),
        (483, 4, 30.0, 10000.0, 10189.370),
        (900, 8, 300.0, 1000.0, 1001.4096),
        (2047, 4, 30.0, 30000.0, 32019.670),
    ],
)
def test_the_curve_is_the_measured_one(column, reads, time, recorded, collected):
    frame = np.zeros((3, 2048))
    frame[1, column] = recorded
    back = np.asarray(nonlinearity(frame, reads, time)[0])
    assert back[1, column] == pytest.approx(collected, rel=1e-6)
    assert np.count_nonzero(back) == 1


@pytest.mark.parametrize("reads, time", MODES)
def test_a_saturated_pixel_is_named_and_keeps_the_most_that_can_be_told(reads, time):
    """The limit is on the charge at the last read, so it is 30,000 recorded counts in 2 s and 53,000 in 300."""
    at_last_read = np.array([0.99, 0.9999, 1.0001, 1.01])[:, None] * FULL * np.ones(2048)
    before_it = 1 + reads * READ_TIME / time
    back, saturated = nonlinearity(_expose(at_last_read / before_it, reads, time), reads, time)
    assert np.array_equal(saturated, at_last_read > FULL)
    assert np.allclose(back, np.minimum(at_last_read, FULL) / before_it, rtol=1e-6)


def test_values_that_are_no_counts():
    frame = np.zeros((1, 2048))
    frame[0, :4] = -100.0, np.nan, np.inf, 1e9
    (back,), (saturated,) = map(np.asarray, nonlinearity(frame, 8, 300.0))
    assert -100.0 < back[0] < -99.98 and np.isnan(back[1]) and back[2] == pytest.approx(back[3], rel=2e-3)
    assert np.array_equal(np.flatnonzero(saturated), [2, 3]) and np.all(back[4:] == 0)


def test_runs_under_jit_and_differentiates():
    """The slope is that of the curve, and a saturated pixel has none."""
    rng = np.random.default_rng(3)
    frame, by = rng.uniform(0, 45_000, (4, 2048)), rng.normal(size=(4, 2048))
    frame[1, 8] = 60_000.0
    (back, saturated), compiled = nonlinearity(frame, 8, 60.0), jax.jit(nonlinearity)(frame, 8, 60.0)
    assert back.dtype == jnp.float64 and np.allclose(back, compiled[0], rtol=1e-14)
    assert np.array_equal(saturated, compiled[1]) and np.argwhere(saturated).tolist() == [[1, 8]]

    def total(frame, time):
        return (nonlinearity(frame, 8, time)[0] * by).sum()

    by_frame, by_time = jax.grad(total, argnums=(0, 1))(jnp.asarray(frame), 60.0)
    ahead, behind = (nonlinearity(frame + d, 8, 60.0)[0] for d in (0.5, -0.5))
    assert np.allclose(by_frame / by, ahead - behind, rtol=1e-7) and by_frame[1, 8] == 0
    slope = (total(frame, 60.01) - total(frame, 59.99)) / 0.02
    assert by_time == pytest.approx(float(slope), rel=1e-5)


# --- a steady lamp at two exposure times ----------------------------------------------------------


@cache
def _ladder(night):
    """ln(short rate / long rate) in per cent, before and after the step, and the counts of the long exposure."""

    def mean(first, zero):
        frames, corrected = [], []
        for path in cases.raw_frames(night, range(first, first + 4)):
            header, frame = fits.getheader(path), read_image(path) - zero
            time = header["CXPTIME"]
            frames.append(frame / time)
            corrected.append(nonlinearity(frame, header["NDR"], time)[0] / time)
        return np.mean(frames, axis=0), np.mean(corrected, axis=0), time

    short, long, zero = LADDERS[night]
    (raw_short, short, _), (raw_long, long, time) = mean(short, zero), mean(long, 0.0)
    seen = np.s_[200:2036, 12:2036]  # the lowest rows have a zero level of their own
    lit = raw_short[seen] * time > 1000
    ratios = (np.log(np.where(lit, (a / b)[seen], np.nan)) for a, b in ((raw_short, raw_long), (short, long)))
    return *(100 * ratio for ratio in ratios), raw_long[seen] * time


def _by(values, where, edges):
    """Medians of ``values`` by ``where``, about the mean of all but the first and the last."""
    bins = [(where > low) & (where < high) for low, high in pairwise(edges)]
    medians = np.array([np.nanmedian(values[here]) for here in bins])
    return medians - medians[1:-1].mean()


@pytest.mark.parametrize("night", LADDERS)
def test_charge_grows_with_the_exposure_time(night):
    before, after, level = _ladder(night)
    edges = [4000, 8000, 12000, 16000, 20000, 25000] + [32000, 38000, 44000] * (night == "2025_10_06")
    ratio, corrected = _by(before, level, edges), _by(after, level, edges)
    assert np.ptp(ratio) > 1.8 and np.all(np.diff(ratio) > 0.3)
    assert np.abs(corrected).max() < 0.15
    # and along the detector: the edges bend more than the middle, by 0.4 % here
    columns = np.broadcast_to(np.arange(level.shape[1]), level.shape)
    middle = (level > 8000) & (level < 26000)
    strips = [_by(r[middle], columns[middle], np.linspace(0, 2024, 9)) for r in (before, after)]
    assert np.std(strips[1]) < 0.09
    assert np.std(strips[0]) > (0.15 if night == "2026_06_27" else 0.08)


# --- noise ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("charge, raw", [(1000, 0.995), (10_000, 0.955), (40_000, 0.83)])
def test_step_one_gives_the_variance_of_simulated_frames(charge, raw):
    """The photon noise is that of the charge. On raw counts step one's variance is too large by up to a fifth."""
    rng, read_noise = np.random.default_rng(4), READ_NOISE[1]
    frame = _expose(np.full((200, 2048), float(charge)), 1, 300.0, rng)
    frame += rng.normal(0, read_noise / GAIN, frame.shape)

    def measured_over_claimed(frame):
        flux, var, _ = sky_subtraction(frame, read_noise=read_noise)
        return np.var(flux - np.mean(flux, axis=0)) / np.mean(var)

    assert measured_over_claimed(nonlinearity(frame, 1, 300.0)[0]) == pytest.approx(1, abs=0.01)
    assert measured_over_claimed(frame) == pytest.approx(raw, abs=0.02)


@pytest.mark.parametrize("case", cases.CALIBRATION.values(), ids=lambda case: case.mode)
def test_step_one_gives_the_variance_of_lamp_frames_at_every_level(case):
    """Lamp nights that had no part in the measurement of the curve, in the three modes.

    As in step one's own test: the difference of two frames of a steady lamp, pixels three rows apart.
    """
    (a, header), (b, _) = ((read_image(p), fits.getheader(p)) for p in case.raw("flat_on")[12:14])
    reads, time, level = header["NDR"], header["CXPTIME"], median_filter((a + b) / 2, size=(9, 1))

    def measured_over_claimed(a, b, low, high):
        noise = dict(read_noise=READ_NOISE[reads], sky_read_noise=READ_NOISE[reads])
        lit = level > 3000
        scale = float(np.median(a[lit] / b[lit]))
        flux, var, _ = (np.asarray(x) for x in sky_subtraction(a, b, scale=scale, **noise))
        use = (level > low) & (level < high)
        use = (use[:-3] & use[3:])[8:-8, 8:-8]
        difference, expected = (flux[:-3] - flux[3:])[8:-8, 8:-8], (var[:-3] + var[3:])[8:-8, 8:-8]
        ratio = (difference / np.sqrt(expected))[use]
        return (1.4826 * np.median(np.abs(ratio - np.median(ratio)))) ** 2

    faint, bright = (measured_over_claimed(a, b, *levels) for levels in ((1000, 4000), (11_000, 16_000)))
    assert bright / faint < 0.95
    a, b = (np.asarray(nonlinearity(frame, reads, time)[0]) for frame in (a, b))
    faint, bright = (measured_over_claimed(a, b, *levels) for levels in ((1000, 4000), (11_000, 16_000)))
    assert 0.95 < bright / faint < 1.02 and 0.96 < bright and faint < 1.06


# --- the plots ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("night", LADDERS)
def test_plot_of_a_steady_lamp(night):
    before, after, level = _ladder(night)
    vp = cases.vplot()
    fig, ax = vp.figure()
    edges = np.geomspace(3500, 45_000 if night == "2025_10_06" else 28_000, 16)
    centre = np.sqrt(edges[1:] * edges[:-1])
    for values, color, label in ((before, vp.BEFORE, "before: raw frames"), (after, vp.V2, "after the step")):
        ax.plot(centre, _by(values, level, edges), "o-", color=color, ms=5, label=label)
    ax.axhline(0, color=vp.INK2, lw=0.8)
    ax.set_xscale("log")
    ticks = [t for t in (4000, 6000, 10_000, 20_000, 40_000) if t < edges[-1]]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("counts per pixel in the long exposure")
    ax.set_ylabel("short exposure over long, per second [%]")
    ax.legend(loc="upper left")
    paths = (cases.raw_frames(night, [n])[0] for n in LADDERS[night][:2])
    times = " and ".join(f"{fits.getheader(path)['CXPTIME']:.0f}" for path in paths)
    vp.header(fig, test=f"lamp_{night}", step="r1", name="nonlinearity",
              what=f"A steady lamp exposed for {times} s: the ratio should not depend on the light",
              stat=f"left between 4,000 and 25,000 counts: {np.abs(_by(after, level, edges)[1:-1]).max():.2f} %")  # fmt: skip
    vp.save(fig, cases.PLOTS, test=f"lamp_{night}", step="r1")


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_plot_of_a_raw_frame(case):
    """Before and what the step adds: the object frame about the middle of an order."""
    name = case.pairs[0][0]
    frame, header = read_image(cases.need(case.raw(name))), fits.getheader(case.raw(name))
    added = np.asarray(nonlinearity(frame, header["NDR"], header["CXPTIME"])[0]) - frame
    order = cases.HE_ORDER[case.mode]
    slit = np.where(cases.slit_map(case)[0] == order, cases.slit_map(case)[1], np.nan)
    column = int(np.nanargmin(np.abs(slit[1024])))
    cut = np.s_[924:1124, max(column - 42, 0) : column + 42]
    extent = (cut[1].start - 0.5, cut[1].stop - 0.5, 923.5, 1123.5)
    vp = cases.vplot()
    fig, (a, b) = vp.figure(ncols=2)
    vp.image(a, frame[cut], extent=extent, label="counts [ADU]", title="before: raw object frame")
    vp.image(b, added[cut], extent=extent, ylabel="", label="counts [ADU]", title="what the step adds")
    star = np.median(np.max(frame[cut], axis=1))
    share = 100 * np.median(np.max(added[cut], axis=1)) / star
    vp.header(fig, test=case.name, frame=f"NO1 ({name})", step="r1", name="nonlinearity",
              what=f"Order m{order}, 200 rows at the detector centre",
              stat=f"{share:.2g} % in the middle of the star, where it has {star:,.0f} counts")  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="r1")
