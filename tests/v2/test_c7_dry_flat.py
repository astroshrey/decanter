"""Calibration step seven, ``dry_flat``: on a made-up flat, on real ones, and on what it is for.

Neither WARP nor decanter v1.1.1 has this step: they divide by a flat with the
water lines of the dome in it. So the step is held against

* a made-up flat with a known amount of water in it, and one with none;
* the flats of v2 (three modes, from the raw lamp frames) and WARP's published
  ones: the wet orders have to agree on the amount, v2's flat and WARP's of the
  same lamp frames as well, and nothing but the water lines may change;
* starlight: through a night the star's own lines have to follow the motion of
  the Earth in the wavelengths of step nine, which come from telluric lines.
  They do so with the dry flat, and with the wet one they do not.
"""

import warnings
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import maximum_filter1d, median_filter

from decanter import v2
from decanter.v2 import dry_flat, pipeline
from decanter.v2.c7_dry_flat import WATER
from decanter.v2.io import read_image, read_step, step_path, write_step
from decanter.v2.s6_rectification import rectification
from decanter.v2.s9_wavelength_calibration import _line_shifts
from tests.v2 import cases

C = 299792.458  # km/s
RAW = list(cases.CALIBRATION.values())
#: Published WARP sets: the one of the driest night, the one with most water, and those of HIRES-J and WIDE.
PUBLISHED = [
    "calibration_LCO26a_setting1_HIRES-Y100", "calibration_LCO25a_setting4_HIRES-Y100",
    "calibration_LCO26a_setting3_HIRES-J100", "calibration_LCO24b_setting4_WIDE100",
]
SETS = [case.name for case in RAW] + [f"WARP {name}" for name in PUBLISHED]
EVERY_SET = pytest.mark.parametrize("name", SETS)

_step = jax.jit(dry_flat)


def _run(flat, x, y, solution, water):
    dry, amount, error = _step(flat, x, y, solution, water)
    return np.asarray(dry), float(amount), float(error)


def _mode(name):
    return name.split("_")[-1].removesuffix("100")


@cache
def _set(name):
    """Flat, rectification map, wavelengths and water table of one calibration set."""
    if name.startswith("WARP "):
        steps = pipeline._from_archive(cases.archive_set(name.removeprefix("WARP ")), **cases.OFF)
    else:  # what the tests of steps four to six wrote
        outdir = cases.CALIBRATION[name].outdir
        steps = {c: read_step(cases.need(step_path(outdir, name, c)).parent, name, c) for c in ("c4", "c5", "c6")}
    flat, solution = np.asarray(steps["c4"]["flat"]), steps["c6"]["wavelength"]
    return flat, steps["c5"]["x"], steps["c5"]["y"], solution, WATER[_mode(name)]


@cache
def _dry(name):
    return _run(*_set(name))


def _strips(image, name):
    """The image along the strips of every order, NaN where it is zero."""
    _, x, y, _, _ = _set(name)
    flux, _, mask, _ = jax.jit(rectification)(image, image, image <= 0, x, y)
    return {m: np.where(mask[m], np.nan, flux[m]) for m in flux}


def _depth(name):
    """Optical depth of 1 mm of water on every strip row."""
    *_, solution, water = _set(name)
    return {m: np.interp(np.log(lam), *water) for m, lam in solution.items()}


# --- a made-up flat ---------------------------------------------------------------------


def _made_up(amount, seed=0):
    """Two short orders on a small detector, their lines tilted: the wet flat, and the dry truth."""
    rng = np.random.default_rng(seed)
    x, y, solution = {}, {}, {}
    truth, wet = np.zeros((2, 1080, 160))
    row, column = np.indices(truth.shape)
    for i, (m, first) in enumerate(((184, 9600.0), (159, 11160.0))):
        middle, slit = 40 + 80 * i, np.arange(-22, 23)
        x[m] = np.broadcast_to(middle + slit, (1000, slit.size))
        y[m] = 20 + np.arange(1000)[:, None] + 0.15 * slit
        solution[m] = first * np.exp(-1.24 * np.arange(1000) / C)
        lam = first * np.exp(-1.24 * (row - 20 - 0.15 * (column - middle)) / C)
        lit = np.abs(column - middle) <= 18
        blaze = np.exp(-(((row - 540) / 400) ** 2))
        truth[lit] = (blaze * rng.normal(1, 0.018, truth.shape))[lit]
        wet[lit] = (truth * np.exp(-amount * np.interp(np.log(lam), *WATER["HIRES-Y"])))[lit]
    return wet, truth, (x, y, solution, WATER["HIRES-Y"])


@pytest.mark.parametrize("amount", [0.02, 0.13])
def test_planted_water_comes_out(amount):
    wet, truth, where = _made_up(amount)
    dry, found, error = _run(wet, *where)
    assert abs(found - amount) < 3 * error and error < 0.004
    reached = np.zeros(truth.shape, bool)  # up to the rows that lie next to one strip row only
    for m, rows in where[1].items():
        for j, line in zip(where[0][m][0], rows.T, strict=True):
            reached[int(np.floor(line[0])) : int(np.ceil(line[-1])) + 1, j] = True
    lit = reached & (truth > 0)
    before, after = (np.abs(image[lit] / truth[lit] - 1) for image in (wet, dry))
    # 1 mm absorbs 2.2 at most here, and nothing is left but the error of the amount
    assert before.max() > 0.9 * (1 - np.exp(-2.2 * amount))
    assert after.max() < 2.2 * abs(found - amount) + 0.003 * before.max()
    assert np.array_equal(dry == 0, truth == 0)
    assert np.array_equal(dry[~reached], wet[~reached])


def test_the_error_is_right():
    """The amounts found in forty flats with other pixels scatter by what the step says."""
    found = np.array([_run(_made_up(0.05, seed)[0], *_made_up(0.05)[2])[1:] for seed in range(40)])
    off = (found[:, 0] - 0.05) / found[:, 1]
    assert 0.6 < off.std() < 1.4 and abs(off.mean()) < 0.5


def test_a_flat_without_water_stays_as_it_is():
    flat, _, where = _made_up(0.0)
    dry, amount, error = _run(flat, *where)
    assert amount == 0 and error > 0
    assert np.array_equal(dry, flat)


# --- real flats ---------------------------------------------------------------------------


@EVERY_SET
def test_every_order_finds_the_same_water(name):
    flat, x, y, solution, water = _set(name)
    _, amount, error = _dry(name)
    assert 0.010 < amount < 0.150 and amount > 15 * error  # 15 to 200 errors
    # the red orders alone, and the blue ones alone
    middle = sorted(solution)[len(solution) // 2]
    for side in (lambda m: m < middle, lambda m: m >= middle):
        some = {m: lam for m, lam in solution.items() if side(m)}
        _, part, part_error = _run(flat, x, y, some, water)
        assert abs(part - amount) < 3 * part_error + 0.05 * amount


@EVERY_SET
def test_only_the_water_lines_change(name, monkeypatch):
    flat = _set(name)[0]
    dry, amount, _ = _dry(name)
    lit = flat > 0  # WARP's flats have a few negative pixels
    assert np.all(dry[lit] >= flat[lit] * (1 - 1e-12)) and np.array_equal(dry == 0, flat == 0)
    before, after = _strips(flat, name), _strips(dry, name)
    rows = slice(100, -100)  # at its ends a strip leaves the detector
    for m, depth in _depth(name).items():
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows without a good pixel
            ratio = np.nanmedian(after[m] / before[m], axis=1)[rows]
        line = np.exp(amount * depth[rows]) - 1
        seen = np.isfinite(ratio) & (maximum_filter1d(depth, 31)[rows] < 5)  # not beside a black line
        assert np.all(np.abs(ratio - 1 - line)[seen] < 1e-3 + 0.2 * line[seen]), m
        assert np.abs(ratio - 1)[seen & (line < 1e-6)].max(initial=0) < 1e-3
    # and a second look finds nothing, where the step itself calls less than three errors nothing
    monkeypatch.setattr("decanter.v2.c7_dry_flat.MIN_SNR", -np.inf)
    _, left, _ = jax.jit(lambda *where: dry_flat(dry, *where))(*_set(name)[1:])
    assert abs(left) < 0.01 * amount  # 0.001 to 0.003


def test_the_flats_of_v2_and_of_warp_hold_the_same_water():
    """The same lamp frames, made into a flat by step four and by ``Warp_calib.py``."""
    case = RAW[0]
    warp = read_image(cases.need(case.product("c4")))
    _, ours, error = _dry(case.name)
    _, theirs, their_error = _run(warp, *_set(case.name)[1:])
    assert abs(ours - theirs) < 3 * np.hypot(error, their_error)  # 2.0


# --- starlight ----------------------------------------------------------------------------

#: Frames of a star from the start and from the end of the driest night. In between the spectrum
#: drifted by 3.3 km/s on the detector, and the Earth's motion towards the star changed by 0.44.
START, END = "dry_night_start", "dry_night_end"
#: Orders with telluric lines, and orders where the star's lines stand alone.
WET, STAR = (159, 160, 161, 181, 182, 183, 184), (164, 166, 168, 170)


@pytest.fixture(scope="module")
def frames():
    paths = [*cases.star_frames(START), *cases.star_frames(END)]
    return [(paths[i], paths[i ^ 1]) for i in range(len(paths))]  # two by two an A and a B


def _star_against_earth(frames, calibration):
    """How far the star's lines moved from the start to the end, less the Earth's motion, km/s: one
    number per line, for the lines of the star deeper than 8 %."""
    spectra = [v2.reduce_frame(obj, calibration, sky, steps=()) for obj, sky in frames]
    toward = cases.barycentric([fits.getheader(obj) for obj, _ in frames])
    lines, corr = {}, {}
    for m in STAR:
        lam, flux, *_ = (np.asarray(a[m]) for a in spectra[0])
        level = flux / median_filter(flux, 75)
        low = np.array([i for i in range(30, lam.size - 30) if level[i] == level[i - 12 : i + 13].min()])
        deep = low[level[low] < 0.92]
        zero = np.zeros(deep.size)
        lines[m] = np.stack([lam[deep], lam[deep], zero + 4.0, -1 + level[deep]], axis=1)
        corr[m] = np.zeros((8, lam.size))
    shift = []
    for (lam, flux, var, mask, *_), v in zip(spectra, toward, strict=True):
        some = ({m: jnp.asarray(a[m]) for m in STAR} for a in (flux, var, mask))
        # the wavelengths of a star that the Earth's motion leaves where it was in the first frame
        still = {m: lam[m] * np.exp((v - toward[0]) / C) for m in STAR}
        _, _, moved, weight = _line_shifts(*some, corr, still, lines)
        shift.append(np.where(weight > 0, moved, np.nan))
    start, end = np.split(np.array(shift), 2)
    return np.nanmedian(end, axis=0) - np.nanmedian(start, axis=0)


def test_the_star_follows_the_earth(frames):
    name = PUBLISHED[0]
    steps = pipeline._from_archive(cases.archive_set(name), **cases.OFF)
    pick = lambda a: {m: a[m] for m in WET + STAR} if isinstance(a, dict) else a  # noqa: E731
    dry = {**steps, **{c: {k: pick(a) for k, a in steps[c].items()} for c in ("c5", "c6")}}
    wet = {**dry, "c7": steps["c4"]}
    off = {}
    for flat, calibration in (("wet", wet), ("dry", dry)):
        lines = _star_against_earth(frames, calibration)
        lines = lines[np.isfinite(lines)]
        assert lines.size > 12
        off[flat] = np.median(lines), 1.25 * np.std(lines) / np.sqrt(lines.size)
    assert off["wet"][0] > 0.07 and off["wet"][0] > 4 * off["wet"][1]
    assert abs(off["dry"][0]) < 0.04


# --- JAX ------------------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    wet, _, where = _made_up(0.1)
    dry, amount, error = dry_flat(wet, *where)
    assert dry.dtype == amount.dtype == error.dtype == jnp.float64
    for alone, compiled in zip((dry, amount, error), _step(wet, *where), strict=True):
        assert np.allclose(alone, compiled, rtol=1e-10)

    def total(flat):
        dry, amount, _ = dry_flat(flat, *where)
        return (dry**2).sum() + 1e4 * amount

    gradient = np.asarray(jax.grad(total)(jnp.asarray(wet)))
    assert np.isfinite(gradient).all()
    step = np.random.default_rng(1).normal(0, 1, wet.shape) * wet
    slope = (total(wet + 1e-8 * step) - total(wet - 1e-8 * step)) / 2e-8  # no median changes its pixel
    assert np.isclose(np.sum(gradient * step), slope, rtol=1e-3)


# --- step file and plot ---------------------------------------------------------------------


@pytest.mark.parametrize("case", RAW, ids=[case.mode for case in RAW])
def test_step_file_and_plot(case):
    dry, amount, error = _dry(case.name)
    write_step(case.outdir, case.name, "c7", flat=dry, water=np.array([amount, error]))
    _plot(case)


#: The stretch of spectrum in the plot: order, and wavelengths in Angstrom.
SHOWN = {"HIRES-Y": (159, 11130, 11160), "HIRES-J": (154, 11400, 11440), "WIDE": (49, 11240, 11310)}


def _plot(case):
    """The spectrum of the lamp along a wet order, over its smooth part, before and after."""
    vp = cases.vplot()
    dry, amount, error = _dry(case.name)
    order, first, last = SHOWN[case.mode]
    lam, depth = np.asarray(_set(case.name)[3][order]), _depth(case.name)[order]
    wet, after = (
        np.nan_to_num(np.nanmedian(_strips(image, case.name)[order], axis=1))
        for image in (_set(case.name)[0], dry)
    )
    smooth = np.maximum(median_filter(after, 51), 1e-3)
    fig, (top, bottom) = vp.figure(nrows=2, sharex=True)
    top.plot(lam, 100 * (wet / smooth - 1), color=vp.BEFORE)
    label = f"{1e3 * amount:.0f} \N{MICRO SIGN}m of water"
    top.plot(lam, 100 * (np.exp(-amount * depth) - 1), color=vp.INK, lw=0.9, label=label)
    top.legend(loc="lower right")
    bottom.plot(lam, 100 * (after / smooth - 1), color=vp.V2)
    top.set_title("before: the lamp through the air of the dome", loc="left")
    bottom.set_title("after", loc="left")
    shown = (lam > first) & (lam < last)
    low = 100 * (np.exp(-amount * depth[shown].max()) - 1)
    for ax in (top, bottom):
        ax.set(xlim=(first, last), ylim=(1.25 * low - 1, 2.5), ylabel="light, over its smooth part [%]")
    bottom.set_xlabel(f"vacuum wavelength in order m{order} [\N{ANGSTROM SIGN}]")
    what = "Water lines of the dome's air taken out of the master flat; one number is fitted, the amount"
    stat = f"{1e3 * amount:.1f} \N{PLUS-MINUS SIGN} {1e3 * error:.1f} \N{MICRO SIGN}m of water"
    vp.header(fig, test=case.name, frame=f"raw {case.night}", step="c7", name="dry_flat", what=what, stat=stat)
    vp.save(fig, cases.PLOTS, test=case.name, step="c7")
