"""Step five, ``bad_pixels``, against WARP and decanter v1.1.1.

v2 fills every bad pixel along the dispersion, with a correction from the two
pixels beside it on the slit, and keeps it flagged. WARP and v1.1.1 (the same
to the bit) fill along the shorter side of a bad run, across the stellar
profile for a single pixel, and keep no flag. So the tests are of three kinds:

* **Same input, same output where the method is the same.** Given the
  reference step-four image and step-two mask, good pixels must be the
  references' exactly. Where the references also fill along the dispersion and
  nothing beside a bad pixel can help, both fill it with the same straight
  line, to float32 rounding.
* **Deliberately different, measured.** Good pixels on the star are hidden and
  filled: v2 must recover them with less bias and scatter than v1.1.1, and the
  error bar it gives a filled pixel must cover the error actually made. The v2
  fill is then passed through v1.1.1's steps six to eight, and the 1D spectra
  must be WARP's and v1.1.1's apart from a few pixels.
* **Invariants.** The value of a masked pixel is never read, the mask comes
  out as it went in, and the step runs under ``jit`` and ``grad``.

The files of WARP and v1.1.1 are equal (the tests of step three hold them equal), so
the tests read WARP's.

The last tests take the real v2 input (step four run on the reference
step-three image, which also masks the low flat) and write the step files and
the one plot per case.
"""

import warnings
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from astropy.stats import mad_std
from scipy import ndimage

from decanter.calib import Calibration
from decanter.v2 import bad_pixels, flat_field, sky_subtraction
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import READ_NOISE
from tests.v2 import cases, v111
from tests.v2.cases import FRAME_IDS, FRAMES, HE_ORDER

# decanter v1.1.1, the reference these tests compare with
decanter_v111 = v111.module()
v111_api = v111.module("api")
v111_fill = v111.module("image2d").fix_bad_pixels

HIRES_Y = cases.SCIENCE["quick_Y"]
BRIGHT = cases.DEVELOPMENT["Y4"]  # per-pixel signal to noise of 130 on the star
BRIGHT_FRAMES = [(BRIGHT, i) for i in (1, 100, 200)]


def _noise_variance(case, frame):
    """Variance of a flat-fielded image from WARP's noise image; zero where the flat is zero."""
    noise = read_image(cases.need(case.product("s2_noise", frame=frame)))
    flat = cases.flat(case)
    return np.where(flat != 0, (noise / np.where(flat != 0, flat, 1.0)) ** 2, 0.0)


@lru_cache(maxsize=4)
def _reference_inputs(case, frame):
    """The reference step-four image and step-two mask, with WARP's noise as the variance."""
    # the bright night's tree keeps no step-four file: WARP's step-five image is its step-four
    # image on good pixels, and the bad ones, which hold WARP's fill, are never read
    key = "s5" if case is BRIGHT else "s4"
    flux = read_image(cases.need(case.product(key, frame=frame)))
    mask = read_image(cases.need(case.product("s2", frame=frame))) > 0
    return flux, _noise_variance(case, frame), mask


@lru_cache(maxsize=4)
def _inputs(case, frame):
    """What v2 hands to step five: step four run on the reference step-three image."""
    flux, var, mask = cases.reference(case, frame, "s3")
    return tuple(np.asarray(a) for a in flat_field(flux, var, mask, cases.flat(case)))


_jitted = jax.jit(bad_pixels)


def _run(flux, var, mask):
    return tuple(np.asarray(a) for a in _jitted(flux, var, mask))


def _interp(flux, mask):
    """The fill written another way: ``numpy.interp`` down each column."""
    out = flux.copy()
    y = np.arange(flux.shape[0])
    for x in np.nonzero(mask.any(axis=0) & ~mask.all(axis=0))[0]:
        bad = mask[:, x]
        out[bad, x] = np.interp(y[bad], y[~bad], flux[~bad, x])
    out[:, mask.all(axis=0)] = 0.0
    return out


def _run_length(mask, axis):
    """Length of the run of bad pixels each bad pixel is in, along ``axis``."""
    mask = np.moveaxis(mask, axis, 0)
    n = mask.shape[0]
    i = np.arange(n)[:, None]
    before = np.maximum.accumulate(np.where(mask, -1, i), axis=0)
    after = np.minimum.accumulate(np.where(mask, n, i)[::-1], axis=0)[::-1]
    return np.moveaxis(np.where(mask, after - before - 1, 0), 0, axis)


def _fill_one(flux, mask, y, x):
    """The fill of one bad pixel, worked out in plain Python as the docstring of the step has it."""
    rows = np.flatnonzero(~mask[:, x])
    if rows.size == 0:
        return 0.0
    lo, hi = rows[rows < y], rows[rows > y]
    if lo.size == 0 or hi.size == 0:
        return flux[rows[np.argmin(np.abs(rows - y))], x]
    lo, hi = lo[-1], hi[0]
    t = (y - lo) / (hi - lo)
    line = (1 - t) * flux[lo, x] + t * flux[hi, x]
    ny, nx = flux.shape
    extra = []
    for d in (-1, 1):  # the pixels beside it on the image diagonal; past the edge the edge pixel
        at = [(min(max(row + d, 0), ny - 1), min(max(x + d, 0), nx - 1)) for row in (lo, y, hi)]
        if not any(mask[p] for p in at):
            below, value, above = (flux[p] for p in at)
            its_line = (1 - t) * below + t * above
            share = np.clip(line / its_line if its_line != 0 else line, 0, 3)
            extra.append(share * (value - its_line))
    return line + (np.mean(extra) if extra else 0.0)


def _nothing_beside(mask):
    """Bad pixels for which neither pixel beside them has a value and a straight line of its own."""
    n = mask.shape[0]
    y, x = np.nonzero(mask)
    row = np.arange(n)[:, None]
    lo = np.maximum.accumulate(np.where(mask, -1, row), axis=0)[y, x]
    hi = np.minimum.accumulate(np.where(mask, n, row)[::-1], axis=0)[::-1][y, x]
    at_edge = (lo < 0) | (hi >= n)
    helped = np.zeros(y.size, bool)
    for d in (-1, 1):
        column = np.clip(x + d, 0, mask.shape[1] - 1)
        helped |= ~np.any([mask[np.clip(r + d, 0, n - 1), column] for r in (lo, y, hi)], axis=0)
    out = np.zeros_like(mask)
    out[y, x] = at_edge | ~helped
    return out


def _reference_fills_along_dispersion(mask):
    """Bad pixels that WARP's fixpix also fills along y: the run is longer along x than y."""
    return mask & (_run_length(mask, 1) > _run_length(mask, 0))


def _close_to_float32(a, b, flux, mask, where):
    """``a`` and ``b`` agree on ``where`` to the rounding of a float32 fill."""
    scale = _interp(np.abs(flux), mask)  # size of the two pixels the fill is drawn from
    return bool(np.all(np.abs(a - b)[where] <= 1e-6 * scale[where] + 1e-12))


def _star(case, mask):
    """Good pixels on the star at either nod position, away from every bad pixel."""
    _, slit = cases.slit_map(case)
    rows = np.arange(2048)[:, None]
    near_bad = ndimage.binary_dilation(mask, structure=np.ones((25, 3), bool))
    on_star = np.abs(np.abs(slit) - 18) < 2
    return on_star & (cases.flat(case) > 0.3) & (rows > 300) & (rows < 1750) & ~near_bad


def _hide(case, mask, run=1, n=4000, seed=5):
    """``n`` runs of ``run`` star pixels along y to hide, as a mask."""
    star = _star(case, mask)
    y, x = np.nonzero(star)
    pick = np.random.default_rng(seed).choice(y.size, n, replace=False)
    hidden = np.zeros_like(mask)
    for step in range(run):
        hidden[y[pick] + step, x[pick]] = True
    return hidden & star


# --- same input: good pixels, the mask, and the fills made the same way --------------


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_good_pixels_and_mask_are_the_reference(case, frame):
    flux, var, mask = _reference_inputs(case, frame)
    reference = read_image(cases.need(case.product("s5", frame=frame)))
    out_flux, out_var, out_mask = _run(flux, var, mask)
    good = ~mask
    assert np.array_equal(out_flux[good], flux[good])  # no good pixel changed, to the bit
    assert np.array_equal(out_var[good], var[good])
    assert np.array_equal(out_flux[good], reference[good])  # nor do the references change one
    assert np.array_equal(out_mask, mask)
    assert np.isfinite(out_flux).all() and np.isfinite(out_var).all()


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_fill_is_the_reference_where_it_is_the_same_straight_line(case, frame):
    """The references fill along the dispersion in runs of bad pixels that are longer along a row.

    Inside such a run no pixel beside a bad one can help, and v2's fill is the straight line too.
    """
    flux, var, mask = _reference_inputs(case, frame)
    reference = read_image(cases.need(case.product("s5", frame=frame)))
    out_flux, _, _ = _run(flux, var, mask)
    same_way = _reference_fills_along_dispersion(mask) & _nothing_beside(mask)
    assert same_way.sum() > 0.5 * mask.sum()  # measured: 56 to 71 %
    assert _close_to_float32(out_flux, reference, flux, mask, same_way)


@pytest.mark.parametrize("wrong", ["shifted in x", "shifted in y", "transposed", "inverted"])
def test_a_wrong_mask_fails_the_comparison(wrong):
    flux, var, mask = _reference_inputs(HIRES_Y, 1)
    reference = read_image(cases.need(HIRES_Y.product("s5")))
    wrong_mask = {
        "shifted in x": np.roll(mask, 1, axis=1),
        "shifted in y": np.roll(mask, 1, axis=0),
        "transposed": mask.T,
        "inverted": ~mask,
    }[wrong]
    out_flux, _, _ = _run(flux, var, wrong_mask)
    assert (out_flux != reference)[~mask].sum() > 1000  # good pixels changed


# --- deliberately different: hidden pixels, error bars, the 1D spectrum --------------

ALL_FRAMES = FRAMES + BRIGHT_FRAMES
ALL_IDS = FRAME_IDS + [f"{BRIGHT.label}-NO{i}" for _, i in BRIGHT_FRAMES]


@pytest.mark.parametrize("case, frame", ALL_FRAMES, ids=ALL_IDS)
def test_hidden_star_pixels_are_recovered_better_than_by_v111(case, frame):
    """Hide 4000 good pixels on the star, one at a time, and fill them.

    Measured: the median error as a fraction of the pixel's value, and the
    scatter of the error in units of the pixel's noise. v1.1.1 fills a single
    pixel across the stellar profile, as WARP does.

    ===========  ==========  ==========  ============  ============
    case         v2 median   v2 scatter  v1.1.1        v1.1.1
                                         median        scatter
    ===========  ==========  ==========  ============  ============
    HIRES-Y      +0.3 %      1.8         -1.5 %        1.5
    HIRES-J      -0.5 %      1.7         +1.6 %        2.0
    WIDE         -0.1 %      1.8         +6.9 %        3.3
    Y4           0.0 %       1.8 to 2.0  +5.5 to 9.5 %  7 to 14
    ===========  ==========  ==========  ============  ============

    A scatter of 1.22 is the least the mean of two noisy pixels can have
    against a noisy truth. The two pixels beside the hidden one add noise of
    their own: the straight line alone scatters by 1.3 to 1.6. What they are
    there for is in the next test.
    """
    flux, var, mask = _reference_inputs(case, frame)
    hidden = _hide(case, mask)
    both = mask | hidden
    out_flux, _, _ = _run(np.where(both, 1e9, flux), var, both)
    old_flux = np.asarray(v111_fill(np.where(both, 0.0, flux).astype(np.float32), both), float)
    truth, sigma = flux[hidden], np.sqrt(var[hidden])
    error, old_error = out_flux[hidden] - truth, old_flux[hidden] - truth
    bias, old_bias = np.median(error / truth), np.median(old_error / truth)
    assert abs(bias) < 0.01
    assert abs(bias) < 0.5 * abs(old_bias)
    assert mad_std(error / sigma) < 2.0
    assert mad_std(error / sigma) < 1.25 * mad_std(old_error / sigma)


@pytest.mark.parametrize(
    "case, frame", BRIGHT_FRAMES + FRAMES[-1:], ids=ALL_IDS[len(FRAMES) :] + FRAME_IDS[-1:]
)
def test_lines_of_a_bright_star_are_not_cut_off(case, frame):
    """Hidden pixels in the lines of a star in HIRES-Y and of one in WIDE, more than 15 % below or
    above the straight line between the pixels above and below them.

    Median error in units of the pixel's noise: 1.3 to 1.4 in HIRES-Y, where the straight line
    alone makes 13 to 15, and 2.4 against 9 in WIDE.
    """
    flux, var, mask = _reference_inputs(case, frame)
    straight = _interp(flux, mask)
    straight = 0.5 * (np.roll(straight, 1, axis=0) + np.roll(straight, -1, axis=0))
    off = np.abs(flux - straight)
    line = _star(case, mask) & (off > 0.15 * np.abs(straight)) & (off > 8 * np.sqrt(var))
    y, x = np.nonzero(line)
    keep = np.random.default_rng(2).permutation(y.size)
    keep = keep[np.unique(y[keep] // 4 * 10_000 + x[keep] // 4, return_index=True)[1]]
    hidden = np.zeros_like(mask)
    hidden[y[keep], x[keep]] = True
    out_flux, _, _ = _run(flux, var, mask | hidden)
    sigma = np.sqrt(var[hidden])
    error, cut_off = ((image - flux)[hidden] / sigma for image in (out_flux, straight))
    assert hidden.sum() > 100
    assert np.median(np.abs(error)) < 0.35 * np.median(np.abs(cut_off))


@pytest.mark.parametrize("run", [1, 5])
@pytest.mark.parametrize("case, frame", ALL_FRAMES, ids=ALL_IDS)
def test_filled_pixel_error_bar_covers_the_error(case, frame, run):
    """A filled pixel never claims to be better than it is.

    ``z`` is the error of the fill over the error bar v2 gives it (with the
    noise of the hidden truth added), so a width of one is an exact error bar
    and below one a cautious one. Measured: 0.75 to 0.98 for single pixels and
    0.51 to 0.89 for runs of five on the three cases; 0.48 to 0.55 and 0.22 to
    0.26 on Y4, where most of the difference between the two neighbours is
    a slope that a straight line follows. With the propagated noise of the two
    neighbours alone the width is 1.08 to 1.32: an error bar smaller than that
    of a measured pixel, for a pixel that was not measured.
    """
    flux, var, mask = _reference_inputs(case, frame)
    hidden = _hide(case, mask, run=run)
    both = mask | hidden
    out_flux, out_var, out_mask = _run(np.where(both, 1e9, flux), var, both)
    assert out_mask[hidden].all()
    z = (out_flux - flux)[hidden] / np.sqrt(out_var[hidden] + var[hidden])
    assert 0.15 < mad_std(z) < 1.1


def _v2_in_v111(data, mask, **_):
    """Stand-in for v1.1.1's ``fix_bad_pixels``: the v2 fill, as the float32 image it expects."""
    flux, _, _ = bad_pixels(np.asarray(data, float), np.ones(data.shape), np.asarray(mask) > 0)
    return np.asarray(flux).astype(data.dtype)


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_spectrum_after_v111_steps_six_to_eight(case, monkeypatch):
    """The v2 fill through v1.1.1's rectification and extraction, against the references.

    Only the fill differs, so the 1D spectra (step eight) must be the
    references' apart from the rows that hold a refilled pixel. Measured over
    the central half of each order, as a fraction of the order's median flux:
    0.8 to 3 % of the pixels change by more than 0.1 % in the median order (7.5 %
    in the worst), the mean changes by 3e-5 in the He I order (1.7e-3 in the
    worst order, set by one group of bad pixels).
    """
    monkeypatch.setattr(v111_api, "fix_bad_pixels", _v2_in_v111)
    obj, sky = (cases.need(case.raw(frame)) for frame in case.pairs[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calibration = Calibration.from_dir(case.tree("warp"))  # WARP's own apertures
        reduced = decanter_v111.reduce(
            obj, calibration, sky=sky, mode="warp-clone", save_intermediates=True
        )
    changed = {}
    for order in case.orders:
        reference = read_image(cases.need(case.product("s8", order=order)))
        spectrum = np.asarray(v111_api._truncated_c(reduced.intermediates, order), float)
        n = reference.size
        middle = slice(n // 4, 3 * n // 4)
        change = (spectrum.ravel() - reference.ravel())[middle]
        change = change / np.median(reference.ravel()[middle])
        changed[order] = (np.mean(np.abs(change) > 1e-3), abs(change.mean()))
    fraction, mean = (np.array(column) for column in zip(*changed.values(), strict=True))
    assert 0 < np.median(fraction) < 0.05 and fraction.max() < 0.12
    assert mean.max() < 3e-3
    assert changed[HE_ORDER[case.mode]][0] < 0.04 and changed[HE_ORDER[case.mode]][1] < 1e-4


# --- invariants ------------------------------------------------------------------


@pytest.mark.parametrize("junk", [1e9, np.nan])
def test_value_of_a_masked_pixel_is_never_read(junk):
    flux, var, mask = _inputs(*FRAMES[0])
    expected = _run(flux, var, mask)
    got = _run(np.where(mask, junk, flux), np.where(mask, junk, var), mask)
    assert all(np.array_equal(a, b) for a, b in zip(got, expected, strict=True))


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_step_four_output_goes_through(case, frame):
    """The real v2 input: the mask also holds the low flat, a third of the detector or more."""
    flux, var, mask = _inputs(case, frame)
    out_flux, out_var, out_mask = _run(flux, var, mask)
    assert mask.mean() > 0.25
    assert np.array_equal(out_mask, mask)
    assert np.array_equal(out_flux[~mask], flux[~mask]) and np.array_equal(
        out_var[~mask], var[~mask]
    )
    assert np.isfinite(out_flux).all() and np.isfinite(out_var).all() and (out_var >= 0).all()
    y, x = np.nonzero(mask)
    some = np.random.default_rng(1).choice(y.size, 4000, replace=False)
    by_hand = [_fill_one(flux, mask, *at) for at in zip(y[some], x[some], strict=True)]
    assert np.allclose(out_flux[y[some], x[some]], by_hand, rtol=1e-10, atol=1e-8)


def test_straight_line_by_hand():
    """Four columns with nothing good beside them."""
    flux = np.array([[10.0, 1.0, 99.0, 0.0], [99.0, 99.0, 8.0, 99.0], [14.0, 99.0, 99.0, 99.0],
                     [5.0, 4.0, 99.0, 99.0], [6.0, 99.0, 2.0, 99.0]])  # fmt: skip
    var = np.array([[1.0, 1.0, 9.0, 0.0], [9.0, 9.0, 3.0, 9.0], [3.0, 9.0, 9.0, 9.0],
                    [1.0, 1.0, 9.0, 9.0], [1.0, 9.0, 4.0, 9.0]])  # fmt: skip
    mask = flux == 99.0
    mask[0, 3] = True  # the last column has no good pixel
    wide = [np.full((5, 9), fill) for fill in (99.0, 9.0, True)]
    for image, column in zip(wide, (flux, var, mask), strict=True):
        image[:, 1::2] = column
    out = _run(*wide[:2], wide[2].astype(bool))
    assert np.array_equal(out[2], wide[2])
    out_flux, out_var = (image[:, 1::2] for image in out[:2])
    # column 0: one pixel between 10 and 14
    assert out_flux[1, 0] == 12.0 and out_var[1, 0] == 0.25 * 1 + 0.25 * 3 + 0.25 * 4.0**2
    # column 1: two pixels between 1 and 4, then a run that touches the bottom edge
    assert np.allclose(out_flux[1:3, 1], [2.0, 3.0])
    assert np.allclose(out_var[1:3, 1], [4 / 9 + 1 / 9 + 2 / 9 * 9, 1 / 9 + 4 / 9 + 2 / 9 * 9])
    assert out_flux[4, 1] == 4.0 and out_var[4, 1] == 1.0
    # column 2: a pixel at the top edge, then two pixels between 8 and 2
    assert out_flux[0, 2] == 8.0 and out_var[0, 2] == 3.0
    assert np.allclose(out_flux[2:4, 2], [6.0, 4.0])
    # column 3: nothing to draw from
    assert not out_flux[:, 3].any() and not out_var[:, 3].any()
    assert np.array_equal(out_flux[~mask], flux[~mask])


def test_spectral_line_is_not_cut_off():
    """The middle pixel is in the core of a line that takes 60 % and runs along the image diagonal.

    The straight line between the pixels above and below it gives the star without the line. The
    pixels beside it, where the star is a half and two fifths as high, know what the line takes.
    """
    y, x = np.mgrid[:7, :7]
    star = np.array([0.0, 20.0, 50.0, 100.0, 40.0, 10.0, 0.0])[x]
    flux, var = star * np.where(y == x, 0.4, 1.0), np.ones((7, 7))
    mask = (y == 3) & (x == 3)
    out_flux, out_var, _ = _run(np.where(mask, 1e9, flux), var, mask)
    assert np.isclose(out_flux[3, 3], 40.0)
    assert np.isclose(out_var[3, 3], 0.5 + (2.0 / 2) ** 2 * 1.5 + (2.5 / 2) ** 2 * 1.5)
    # one of the two, or an end of its own line, is bad: the other one is enough
    for bad in ((2, 2), (1, 2), (3, 2)):
        one = mask.copy()
        one[bad] = True
        assert np.isclose(_run(flux, var, one)[0][3, 3], 40.0)
    # both are: the straight line
    one[4, 4] = True
    assert np.isclose(_run(flux, var, one)[0][3, 3], 100.0)


def test_non_finite_pixels_are_filled_and_flagged():
    flux, var = np.full((5, 3), 7.0), np.full((5, 3), 2.0)
    flux[2, 0], var[2, 1], flux[0, 2] = np.nan, np.inf, -np.inf
    out_flux, out_var, out_mask = _run(flux, var, np.zeros((5, 3), bool))
    assert np.array_equal(out_mask, ~np.isfinite(flux) | ~np.isfinite(var)) and out_mask.sum() == 3
    assert np.array_equal(out_flux, np.full((5, 3), 7.0))
    # half the noise of two pixels, and that of the one good pixel beside it with its own line
    assert np.isfinite(out_var).all() and out_var[2, 1] == 1.0 + (2.0 + 1.0)


# --- JAX -------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    rng = np.random.default_rng(5)
    flux, var = rng.normal(100, 10, (12, 7)), rng.uniform(1, 2, (12, 7))
    mask = rng.random((12, 7)) < 0.3
    mask[:, 6] = True
    flux[mask], var[3, 0] = np.nan, np.inf  # nothing bad may reach a gradient
    plain = bad_pixels(flux, var, mask)
    jitted = jax.jit(bad_pixels)(flux, var, mask)
    assert all(np.allclose(a, b, rtol=1e-13) for a, b in zip(plain, jitted, strict=True))
    assert all(np.array_equal(a[~mask], b[~mask]) for a, b in zip(plain, jitted, strict=True))
    assert [a.dtype for a in plain] == [jnp.float64, jnp.float64, jnp.bool_]
    out_mask = np.asarray(plain[2])

    d_flux, d_var = jax.grad(lambda f, v: bad_pixels(f, v, mask)[0].sum(), argnums=(0, 1))(
        jnp.asarray(flux), jnp.asarray(var)
    )
    assert np.isfinite(d_flux).all() and np.array_equal(d_var, np.zeros_like(var))
    assert np.array_equal(np.asarray(d_flux)[out_mask], np.zeros(out_mask.sum()))
    # an image twice as bright is filled with values twice as high, so the fill is the sum of
    # every pixel times its derivative
    assert np.isclose(np.nansum(np.asarray(d_flux) * flux), np.asarray(plain[0]).sum(), rtol=1e-12)
    d_flux, d_var = jax.grad(lambda f, v: bad_pixels(f, v, mask)[1].sum(), argnums=(0, 1))(
        jnp.asarray(flux), jnp.asarray(var)
    )
    assert np.isfinite(d_flux).all() and np.isfinite(d_var).all()
    assert np.array_equal(np.asarray(d_var)[out_mask], np.zeros(out_mask.sum()))

    stack = jax.vmap(bad_pixels)(
        jnp.stack([flux, 2 * flux]), jnp.stack([var, var]), jnp.stack([mask, mask])
    )
    assert np.array_equal(stack[0][0], plain[0]) and np.allclose(stack[0][1], 2 * plain[0])


# --- step files and plot ---------------------------------------------------------


def _sky_inputs(case, frame, mask):
    """The pair's sky frame as v2 hands it to step five: steps one and four on the raw frame."""
    path = cases.need(case.raw(case.pairs[frame - 1][1]))
    flux, var, not_finite = sky_subtraction(
        read_image(path), read_noise=READ_NOISE[fits.getheader(path)["NDR"]]
    )
    return flat_field(flux, var, mask | np.asarray(not_finite), cases.flat(case))


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_file_and_plot(case):
    low = ~(cases.flat(case) >= 0.05)  # masked by step four
    changed = 0
    for frame, (obj, sky) in enumerate(case.pairs, start=1):
        flux, var, mask = _inputs(case, frame)
        out = _run(flux, var, mask)
        write_step(case.outdir, obj, "s5", flux=out[0], var=out[1], mask=out[2])
        changed += int((out[0] != flux)[~mask].sum())
        sky_out = _run(*_sky_inputs(case, frame, mask & ~low))
        path = write_step(
            case.outdir, obj, "sky_s5", flux=sky_out[0], var=sky_out[1], mask=sky_out[2]
        )
        assert path.name == f"{obj}_sky_s5.fits" and np.array_equal(sky_out[2], mask)
        if frame == 1:
            shown = flux, mask, out[0], f"NO1 ({obj} − {sky})"  # noqa: RUF001
    step_two = _reference_inputs(case, 1)[2]
    _plot(case, low, step_two, *shown, changed)


def _window(case, flagged, low, before, after, half=10):
    """Centre of a 21 by 21 window on the star: the flagged pixel that the fill changes most."""
    order_of, slit = cases.slit_map(case)
    size = 2 * half + 1
    count = ndimage.uniform_filter(flagged.astype(float), size, mode="constant") * size**2
    clear = ndimage.uniform_filter(low.astype(float), size, mode="constant") * size**2 < 0.5
    rows = np.arange(2048)[:, None]
    on_star = flagged & (np.abs(np.abs(slit) - 18) < 1.5) & (count < 8.5) & clear
    on_star &= (rows > 500) & (rows < 1548)
    y, x = np.nonzero(on_star & (order_of == HE_ORDER[case.mode]))
    star = np.abs(after[y, x])
    most = np.argmax(np.abs(before - after)[y, x] / (star + np.median(star)))
    return int(y[most]), int(x[most]), int(order_of[y[most], x[most]])


def _plot(case, low, step_two, before, mask, after, frame, changed):
    """The map of bad pixels, and one window on the star before and after the fill."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    vp = cases.vplot()
    yc, xc, order = _window(case, step_two & ~low, low, before, after)
    y0, y1, x0, x1 = yc - 10, yc + 11, xc - 10, xc + 11

    fig, (left, middle, right) = vp.figure(ncols=3, gridspec_kw={"width_ratios": [1.45, 1, 1]})

    # the map, in blocks of 8 by 8 pixels so that a single bad pixel can be seen
    blocks = lambda a: a.reshape(256, 8, 256, 8).any(axis=(1, 3))  # noqa: E731
    shown = np.where(blocks(step_two), 2, np.where(blocks(~low), 1, 0))
    colours = ListedColormap([vp.SURFACE, "#dddcd6", vp.FLAG])
    left.imshow(
        shown, cmap=colours, vmin=0, vmax=2, extent=(-0.5, 2047.5, -0.5, 2047.5), aspect="equal"
    )
    left.add_patch(Rectangle((xc - 40, yc - 40), 80, 80, fill=False, ec=vp.INK, lw=1.2))
    left.grid(False)
    left.set_xlabel("x [pixel]")
    left.set_ylabel("y [pixel]")
    share = 100 * step_two.mean()
    left.set_title(
        f"the map: {step_two.sum():,} bad pixels, {share:.2f} % of the detector", loc="left"
    )

    extent = (x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5)
    lo, hi = vp.limits(after[y0:y1, x0:x1], "div", 100.0)
    look = dict(kind="div", extent=extent, vmin=lo, vmax=hi, aspect="equal", colorbar=False)
    vp.image(middle, before[y0:y1, x0:x1], title=f"before (m{order}), bad pixels boxed", **look)
    image = vp.image(
        right, after[y0:y1, x0:x1], title="after: filled, still flagged", ylabel="", **look
    )
    bar = fig.colorbar(image, ax=[middle, right], pad=0.02, shrink=0.75)
    bar.outline.set_visible(False)
    bar.set_label("counts / flat [ADU]")
    for axis in (middle, right):
        axis.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        for y, x in zip(*np.nonzero(mask[y0:y1, x0:x1]), strict=True):
            axis.add_patch(
                Rectangle((x0 + x - 0.5, y0 + y - 0.5), 1, 1, fill=False, ec=vp.INK, lw=1.0)
            )

    what = "Cosmic rays and static bad pixels (red) are filled along the dispersion (y) and stay flagged"
    vp.header(fig, test=case.name, frame=frame, step="s5", name="bad_pixels", what=what,
              stat=f"good pixels changed: {changed}")  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="s5")
