"""Step one, ``sky_subtraction``, against WARP and decanter v1.1.1.

The checks: the difference image is the same as both references to float32
rounding, a swapped pair gives exactly the negative, and the variance describes
the scatter that is measured. A pair of unequal exposure times has its sky
frame scaled, with a Warning; WARP and v1.1.1 do not scale, so those pairs are
checked against the algebra, simulated frames and the sky lines. The last tests
write the ``_s1`` step files and one verification plot per case.
"""

import warnings
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import binary_dilation, median_filter

from decanter._localpaths import WARP_ROOT
from decanter.calib.aperture import ApertureSet
from decanter.v2 import sky_subtraction
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import GAIN, ONE_PIXEL, READ_NOISE, _exposure_time, sky_scale
from tests.v2 import cases
from tests.v2.cases import FRAME_IDS, FRAMES, PIXEL_GAIN, SOURCES

#: WARP's gain and read noise, electrons per ADU and electrons by number of reads.
WARP_GAIN, WARP_READ_NOISE = 2.27, {1: 19.2, 2: 14.0, 4: 10.0, 8: 8.0, 16: 6.0, 32: 5.3}
#: A pair commanded to 450 s and 300 s, both ways round.
UNEQUAL = cases.science("unequal", "HIRES-Y", "calibration_LCO24b_setting5_HIRES-Y100", frames=2)
#: The second frame was cut short: 37 s of light, though all its exposure times say 300 s.
CUT_SHORT = cases.science("cut_short", "HIRES-Y", "calibration_LCO24b_setting6_HIRES-Y100", frames=2)
#: Both frames are 300 s; the header EXPTIME says 2976 s and 300 s.
WRONG_EXPTIME = cases.science("wrong_exptime", "HIRES-Y", "calibration_LCO26b_setting1_HIRES-Y100", frames=1)


@cache
def _raw(case, name):
    """One raw frame: the image, its read noise in electrons and its nod position."""
    header = _header(case, name)
    return read_image(case.raw(name)), READ_NOISE[header["NDR"]], header["NODPOS"][0]


@cache
def _header(case, name):
    return fits.getheader(cases.need(case.raw(name)))


@cache
def _step(case, i, scale=1.0):
    """Step one on frame ``i`` of a case, as numpy arrays."""
    (obj, read_noise, _), (sky, sky_read_noise, _) = (
        _raw(case, name) for name in case.pairs[i - 1]
    )
    out = sky_subtraction(
        obj, sky, read_noise=read_noise, sky_read_noise=sky_read_noise, scale=scale
    )
    return tuple(np.asarray(a) for a in out)


@cache
def _geometry(case):
    """Where the orders are, from the case's calibration set (v1.1.1 reader).

    Returns the slit position of each pixel in pixels, the mask of the gap
    pixels between traced orders (3 to 10 pixels from the lit part of the
    flat), the order the plots show and the column of its centre.
    """
    calibration = cases.warp_set(case)
    slits = ApertureSet.load(calibration.apdb_multihole)
    slit = cases.slit_map(case)[1]
    lit = fits.getdata(calibration.flat) != 0
    # HIRES-Y has stellar orders at the detector edges that are not traced, so
    # "between the orders" stops 10 pixels from a traced one
    between = binary_dilation(lit, iterations=10) & ~binary_dilation(lit, iterations=3)
    between[:10], between[2000:], between[:, :10], between[:, 2000:] = False, False, False, False
    order = cases.HE_ORDER[case.mode]
    column = round(float(slits.apertures[order].trace_x[1023]))
    return slit, between, order, column


def _robust_width(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def _checkerboard_width(flux, var, where):
    """White-noise level of ``flux / sigma`` on the pixels ``where``.

    The 2 by 2 checkerboard difference cancels gradients, row stripes and
    column stripes, so only the pixel-to-pixel noise is left
    (``qa/decanter_v2_validation/yardsticks/interorder_noise.py``).
    """

    def corners(a):
        return a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]

    f00, f01, f10, f11 = corners(flux)
    ratio = (f00 - f01 - f10 + f11) / np.sqrt(sum(corners(var)))
    return _robust_width(ratio[np.logical_and.reduce(corners(where))])


# --- against the WARP and v1.1.1 products -----------------------------------


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, i", FRAMES, ids=FRAME_IDS)
def test_difference_is_the_reference_image(case, i, source):
    flux, _, mask = _step(case, i)
    reference = fits.getdata(cases.need(case.product("s1", source=source, frame=i)))
    assert not mask.any()
    assert np.array_equal(flux.astype(np.float32), reference)  # identical at float32


@pytest.mark.parametrize(
    "wrong",
    [
        lambda obj, sky: (sky, obj),  # sign flip
        lambda obj, sky: (obj, 1.001 * sky),  # scaled sky
        lambda obj, sky: (obj, obj),  # frame paired with itself
        lambda obj, sky: (obj, sky.T),  # transposed frame
    ],
    ids=["sign-flip", "scaled-sky", "self-pair", "transposed"],
)
def test_reference_check_catches_a_wrong_pairing(wrong):
    case = cases.SCIENCE["quick_Y"]
    obj, sky = (_raw(case, name)[0] for name in case.pairs[0])
    flux, _, _ = sky_subtraction(*wrong(obj, sky), read_noise=8.0, sky_read_noise=8.0, scale=1.0)
    reference = read_image(cases.need(case.product("s1")))
    assert np.abs(np.asarray(flux) - reference).max() > 0.01


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, i", FRAMES, ids=FRAME_IDS)
def test_sigma_is_the_reference_noise_image_with_warps_constants(case, i, source):
    # WARP's noise image is the same model on the median-filtered |obj + sky|.
    # The absolute value lifts it where the counts are near zero: v2 is 0.4 %
    # lower in the 45 s WIDE frames and the same to 0.1 % in the 300 s ones.
    obj, sky = (_raw(case, name)[0] for name in case.pairs[i - 1])
    reads = [WARP_READ_NOISE[_header(case, name)["NDR"]] for name in case.pairs[i - 1]]
    # WARP gives a pixel the noise of all its electrons, step one 0.9 of it: with 0.9 times WARP's gain
    # and read noise its variance is WARP's
    gain, reads = ONE_PIXEL * WARP_GAIN, [ONE_PIXEL * noise for noise in reads]
    _, var, _ = sky_subtraction(
        obj, sky, read_noise=reads[0], sky_read_noise=reads[1], scale=1.0, gain=gain
    )
    noise = read_image(cases.need(case.product("s2_noise", source=source, frame=i)))
    ratio = np.sqrt(np.asarray(var)) / noise
    assert abs(np.median(ratio) - 1.0) < 0.006
    low, high = np.percentile(ratio, [1, 99])
    assert 0.8 < low and high < 1.2


def test_read_noise_in_adu_is_warps():
    for reads, electrons in WARP_READ_NOISE.items():
        assert READ_NOISE[reads] / GAIN == pytest.approx(electrons / WARP_GAIN, rel=0.011)


# --- what must hold whatever the references say -----------------------------


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_swapped_pair_is_exactly_the_negative(case):
    (obj, rn_obj, _), (sky, rn_sky, _) = (_raw(case, name) for name in case.pairs[0])
    flux, var, _ = sky_subtraction(obj, sky, read_noise=rn_obj, sky_read_noise=rn_sky, scale=1.0)
    back, var_back, _ = sky_subtraction(
        sky, obj, read_noise=rn_sky, sky_read_noise=rn_obj, scale=1.0
    )
    assert np.all(np.asarray(flux) + np.asarray(back) == 0.0)
    assert np.array_equal(var, var_back)


@pytest.mark.parametrize("case, i", FRAMES, ids=FRAME_IDS)
def test_variance_is_the_noise_between_the_orders(case, i):
    # no star in the gaps between the orders, so flux / sigma there is the noise
    flux, var, _ = _step(case, i)
    between = _geometry(case)[1]
    assert 0.93 < _checkerboard_width(flux, var, between) < 1.10
    # the variance of one frame only, which is what a single image carries, is too small
    obj, read_noise, _ = _raw(case, case.pairs[i - 1][0])
    _, var_one, _ = sky_subtraction(obj, read_noise=read_noise)
    assert _checkerboard_width(flux, np.asarray(var_one), between) > 1.20


@pytest.mark.parametrize("case", cases.CALIBRATION.values(), ids=lambda case: case.mode)
def test_variance_is_the_noise_of_a_steady_lamp(case):
    # Two consecutive lamp frames of the same exposure (the lamp is steady from
    # the fifth frame on) differ only by their noise, where the photon noise
    # is most of it. Pixels 3 rows apart are compared, not neighbours, which the
    # detector couples a little. WARP's 2.27 gives 1.15.
    names = case.raw("flat_on")[8:10]
    read_noise = READ_NOISE[fits.getheader(cases.need(names[0]))["NDR"]]
    a, b = (read_image(name) for name in names)
    flux, var, _ = (np.asarray(x) for x in sky_subtraction(a, b, read_noise=read_noise, sky_read_noise=read_noise, scale=1.0))
    level = median_filter((a + b) / 2, size=(9, 1))
    use = (level > 300) & (level < 8000)
    use = (use[:-3] & use[3:])[8:-8, 8:-8]
    difference = (flux[:-3] - flux[3:])[8:-8, 8:-8][use]
    expected = (var[:-3] + var[3:])[8:-8, 8:-8][use]
    assert use.sum() > 500_000
    assert 0.92 < _robust_width(difference / np.sqrt(expected)) ** 2 < 1.08


@pytest.mark.parametrize("level", [0.0, 20.0, 5000.0], ids=["dark", "faint", "bright"])
def test_variance_of_simulated_frames(level):
    # frames drawn from the noise model: photon noise as a single pixel shows it, plus read noise
    rng = np.random.default_rng(1)
    read_noise, sky_read_noise, shape = 8.0, 14.0, (400, 400)

    def frame(sigma):
        photons = rng.poisson(level * PIXEL_GAIN, shape) / PIXEL_GAIN
        return photons + rng.normal(0.0, sigma, shape) / GAIN

    obj, sky = frame(read_noise), frame(sky_read_noise)
    flux, var, _ = sky_subtraction(
        obj, sky, read_noise=read_noise, sky_read_noise=sky_read_noise, scale=1.0
    )
    truth = 2 * level / PIXEL_GAIN + (read_noise**2 + sky_read_noise**2) / GAIN**2
    assert np.var(flux) == pytest.approx(truth, rel=0.02)
    # with no counts at all, the floor at zero counts lifts the mean variance:
    # by 2.5 % for this pair and 5 % for the single frame (0.4 / read noise)
    loose = 0.06 if level == 0 else 0.02
    assert np.mean(var) == pytest.approx(truth, rel=loose)

    single, var_single, _ = sky_subtraction(obj, read_noise=read_noise)
    truth = level / PIXEL_GAIN + read_noise**2 / GAIN**2
    assert np.var(single) == pytest.approx(truth, rel=0.02)
    assert np.mean(var_single) == pytest.approx(truth, rel=loose)


# --- pairs of unequal exposure time -----------------------------------------


@pytest.mark.parametrize("case", [*cases.SCIENCE.values(), WRONG_EXPTIME], ids=lambda c: c.label)
def test_equal_exposures_are_not_scaled(case):
    names = case.pairs[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scale = sky_scale(*(_header(case, name) for name in names))
    assert scale == 1.0 and isinstance(scale, float)
    # bit for bit the difference without a scale, and the variance to 1e-15, compiled or not
    (obj, read_noise, _), (sky, sky_read_noise, _) = (_raw(case, name) for name in names)
    var = np.maximum(obj + sky, 0) / PIXEL_GAIN + (read_noise**2 + sky_read_noise**2) / GAIN**2
    for step in (sky_subtraction, jax.jit(sky_subtraction)):
        out = step(obj, sky, read_noise=read_noise, sky_read_noise=sky_read_noise, scale=scale)
        assert np.array_equal(out[0], obj - sky)
        assert np.allclose(out[1], var, rtol=1e-15, atol=0)


def test_a_sky_frame_needs_its_scale_and_its_read_noise():
    # forgetting one must not give an unscaled sky frame, or a wrong variance, without a word
    frames = np.ones((2, 2)), np.ones((2, 2))
    with pytest.raises(TypeError, match="sky_scale"):
        sky_subtraction(*frames, read_noise=8.0, sky_read_noise=8.0)
    with pytest.raises(TypeError, match="sky_read_noise"):
        sky_subtraction(*frames, read_noise=8.0, scale=1.0)


def test_unequal_pair_is_scaled_with_a_warning():
    names = UNEQUAL.pairs[0]
    with pytest.warns(UserWarning) as record:
        scale = sky_scale(*(_header(UNEQUAL, name) for name in names))
        back = sky_scale(*(_header(UNEQUAL, name) for name in names[::-1]))
    assert scale == 1.5 and back == 1 / 1.5
    text, text_back = (str(warning.message) for warning in record)
    for word in (*names, "450 s", "300 s", "multiplied by 1.5", "dropping this pair"):
        assert word in text
    assert "multiplied by 0.667" in text_back
    assert record[0].filename == __file__  # it points at the caller, not at step one


def test_cut_short_frame_is_scaled_by_its_clock_with_a_warning_to_drop_it():
    headers = [_header(CUT_SHORT, name) for name in CUT_SHORT.pairs[0]]
    assert {header[key] for header in headers for key in ("CXPTIME", "EXPTIME")} == {300.0}
    with pytest.warns(UserWarning) as record:
        scale, back = sky_scale(*headers), sky_scale(*headers[::-1])
    assert 300 / 42 < scale < 300 / 36  # its sky lines say 36 to 42 s, against four neighbours
    assert back == pytest.approx(1 / scale)
    for warning in record:
        text = str(warning.message)
        whole, short = CUT_SHORT.pairs[0]
        for word in (f"{whole} 300 s", f"{short} 37", "cut short", "should be dropped"):
            assert word in text


@pytest.mark.parametrize(
    "end, saved, seconds",
    [
        ("00:03:21.7", "2025-01-02-00:03:18.2", 300.0),  # complete, over midnight
        ("00:03:18.0", "2025-01-02-00:03:17.0", 300.0),  # 3.0 s early: still complete
        ("23:58:46.0", "2025-01-01-23:58:43.5", 25.0),  # cut short after 25 s
        ("23:59:36.0", "2025-01-01-23:58:43.5", 30.5),  # the same with UT-END written 50 s late
    ],
    ids=["complete", "a-little-early", "cut-short", "late-ut-end"],
)
def test_exposure_time_from_the_clock(end, saved, seconds):
    header = {"CXPTIME": 300.0, "NDR": 8, "DATE-OBS": "2025-01-01", "ACQTIME1": saved}
    header |= {"UT-STR": "23:58:00.0", "UT-END": end}
    assert _exposure_time(header) == pytest.approx(seconds, abs=0.1)


def test_the_clock_of_2022():
    """Three frames of 10 s from 2022, WARP's own test data (star, sky, star), are complete: the sky
    and the warm pixels are as bright in all of them. Their clocks run 4 s less than later ones."""
    paths = [WARP_ROOT / f"TEST/WIDE/WINA000{n}.fits" for n in (36701, 36702, 36703)]
    star, sky, again = (read_image(cases.need(path)) for path in paths)
    headers = [fits.getheader(path) for path in paths]
    lit = (sky > 300) & (np.abs(star - sky) < 0.5 * sky)  # and not under the star
    assert lit.sum() > 300
    for image in (star, again):
        assert np.median(image[lit] / sky[lit]) == pytest.approx(1, abs=0.005)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sky_scale(headers[0], headers[1]) == sky_scale(headers[2], headers[1]) == 1
    # had the second star frame ended 5 s earlier, it would be found
    headers[2]["UT-END"] = "06:48:29.91"
    with pytest.warns(UserWarning, match="cut short"):
        assert 0.4 < sky_scale(headers[2], headers[1]) < 0.6


@pytest.mark.parametrize("which, seconds", [(0, 3.0), (1, 4.0)])
def test_a_short_exposure_whose_clock_started_late(which, seconds):
    """The clocks of these two frames leave -1.3 s and -0.6 s, but the second has as much light of
    its star as the next one, exposed for the same time."""
    assert _exposure_time(fits.getheader(cases.star_frames("late_clock")[which])) == seconds


def test_no_complete_frame_is_called_cut_short():
    # every raw frame of the eight development nights
    for case in cases.DEVELOPMENT.values():
        cases.need(case.tree())
    found = {
        name
        for case in cases.DEVELOPMENT.values()
        for name in {name for pair in case.pairs for name in pair}
        if _exposure_time(_header(case, name)) != _header(case, name)["CXPTIME"]
    }
    known = [name for case in cases.DEVELOPMENT.values() for name in case.cut_short]
    assert len(known) == 6 and found == set(known)


def test_scaled_difference_and_variance():
    (obj, read_noise, _), (sky, sky_read_noise, _) = (_raw(UNEQUAL, n) for n in UNEQUAL.pairs[0])
    assert read_noise != sky_read_noise  # 16 reads against 8
    flux, var, mask = _step(UNEQUAL, 1, 1.5)
    assert not mask.any()
    assert np.abs(flux - (obj - 1.5 * sky)).max() <= 0.004
    truth = np.maximum(obj + 1.5**2 * sky, 0) / PIXEL_GAIN
    truth += (read_noise**2 + 1.5**2 * sky_read_noise**2) / GAIN**2
    assert np.allclose(var, truth, rtol=1e-14)
    # the swapped pair is the negative divided by the scale, and its variance by the scale squared
    back, var_back, _ = _step(UNEQUAL, 2, 1 / 1.5)
    assert np.abs(flux + 1.5 * back).max() < 1e-9
    assert np.allclose(var, 1.5**2 * var_back, rtol=1e-12)


def test_simulated_unequal_exposures():
    # one sky, two exposure times and two read noises: the scaled difference is
    # zero and its scatter is the variance, whichever frame is the longer
    rng = np.random.default_rng(3)
    shape, rate = (500, 500), 4.0  # ADU per second, times PIXEL_GAIN
    for obj_time, sky_time in ((450.0, 300.0), (300.0, 450.0), (30.0, 300.0)):
        obj, sky = (
            rng.poisson(rate * time, shape) / PIXEL_GAIN + rng.normal(0.0, sigma, shape) / GAIN
            for time, sigma in ((obj_time, 6.0), (sky_time, 8.0))
        )
        flux, var, _ = sky_subtraction(
            obj, sky, read_noise=6.0, sky_read_noise=8.0, scale=obj_time / sky_time
        )
        assert abs(np.mean(flux)) < 4 * np.sqrt(np.mean(var) / flux.size)
        assert np.var(flux) == pytest.approx(float(np.mean(var)), rel=0.02)
        unscaled = np.asarray(
            sky_subtraction(obj, sky, read_noise=6.0, sky_read_noise=8.0, scale=1.0)[0]
        )
        left = rate * (obj_time - sky_time) / PIXEL_GAIN
        assert np.mean(unscaled) == pytest.approx(left, rel=0.02)


def _sky_lines_left(case, i, image):
    """Sky lines in ``image`` over those in the object frame ``i``, median over the brightest pixels.

    Read on the middle of the slit, between the two star positions, as counts
    above the median of the 31 rows around each pixel.
    """
    obj, sky = (_raw(case, name)[0] for name in case.pairs[i - 1])
    static = fits.getdata(next(case.calibration_dir.glob("mask_flat*.fits"))) != 0
    middle = (np.abs(_geometry(case)[0]) < 4) & ~static
    rows, columns = np.nonzero(middle[16:-16])
    rows += 16
    around = rows[:, None] + np.arange(-15, 16)

    def lines(a):
        return a[rows, columns] - np.median(a[around, columns[:, None]], axis=1)

    both = lines(obj) + lines(sky)
    bright = (both > np.percentile(both, 99.5)) & (lines(obj) > 0)
    return np.median(lines(image)[bright] / lines(obj)[bright])


@pytest.mark.parametrize(
    "case, i, unscaled, left",
    [(UNEQUAL, 1, 1 / 3, 0.06), (UNEQUAL, 2, -0.5, 0.06), (CUT_SHORT, 1, 0.876, 0.12)],
    ids=["450s-minus-300s", "300s-minus-450s", "300s-minus-cut-short"],
)
def test_scaling_takes_out_the_sky_lines(case, i, unscaled, left):
    obj, sky = case.pairs[i - 1]
    with pytest.warns(UserWarning):
        scale = sky_scale(_header(case, obj), _header(case, sky))
    # the airglow itself changes by about 4 % between two frames
    assert _sky_lines_left(case, i, _step(case, i)[0]) == pytest.approx(unscaled, abs=0.06)
    assert abs(_sky_lines_left(case, i, _step(case, i, scale)[0])) < left


# --- a single image, bad values, and JAX ------------------------------------


def test_single_image_passes_through():
    case = cases.SCIENCE["quick_Y"]
    obj, read_noise, _ = _raw(case, case.pairs[0][0])
    flux, var, mask = sky_subtraction(obj, read_noise=read_noise)
    assert np.array_equal(flux, obj) and not mask.any()
    truth = np.maximum(obj, 0.0) / PIXEL_GAIN + (read_noise / GAIN) ** 2
    assert np.allclose(var, truth, rtol=1e-14)


def test_pixel_that_is_not_finite_is_masked():
    obj = np.array([[10.0, np.nan, 30.0], [np.inf, 50.0, 60.0]])
    sky = np.array([[1.0, 2.0, np.nan], [np.inf, 5.0, 6.0]])
    flux, var, mask = sky_subtraction(obj, sky, read_noise=8.0, sky_read_noise=8.0, scale=1.0)
    assert np.array_equal(mask, [[False, True, True], [True, False, False]])
    assert np.array_equal(flux, [[9.0, 0.0, 0.0], [0.0, 45.0, 54.0]])
    assert np.all(np.isfinite(var)) and np.all(var > 0)
    _, _, mask = sky_subtraction(obj, read_noise=8.0)
    assert np.array_equal(mask, ~np.isfinite(obj))


def test_arrays_are_float64():
    obj = np.full((4, 5), 100.0, dtype=np.float32)
    sky = np.full((4, 5), 40.0, dtype=np.float32)
    flux, var, mask = sky_subtraction(obj, sky, read_noise=8.0, sky_read_noise=8.0, scale=1.0)
    assert flux.dtype == var.dtype == jnp.float64 and mask.dtype == bool
    assert flux.shape == var.shape == mask.shape == (4, 5)


def test_runs_under_jit_and_differentiates():
    rng = np.random.default_rng(2)
    obj, sky = rng.normal(200.0, 20.0, (2, 6, 7))
    plain = sky_subtraction(obj, sky, read_noise=8.0, sky_read_noise=6.0, scale=1.0)
    jitted = jax.jit(sky_subtraction)(obj, sky, read_noise=8.0, sky_read_noise=6.0, scale=1.0)
    assert np.array_equal(plain[0], jitted[0]) and np.array_equal(plain[2], jitted[2])
    assert np.allclose(plain[1], jitted[1], rtol=1e-14)  # compiled code may round differently
    single = jax.jit(sky_subtraction)(obj, read_noise=8.0)
    assert np.array_equal(single[0], obj)

    def total(obj, sky, gain, plane):
        noise = dict(read_noise=8.0, sky_read_noise=8.0)
        return sky_subtraction(obj, sky, **noise, scale=1.0, gain=gain)[plane].sum()

    d_obj, d_sky = jax.grad(total, argnums=(0, 1))(obj, sky, GAIN, 0)
    assert np.all(d_obj == 1.0) and np.all(d_sky == -1.0)
    d_obj, d_sky, d_gain = jax.grad(total, argnums=(0, 1, 2))(obj, sky, GAIN, 1)
    assert np.allclose(d_obj, 1.0 / PIXEL_GAIN) and np.allclose(d_sky, 1.0 / PIXEL_GAIN)
    assert np.isfinite(d_gain) and d_gain < 0


# --- the step files and the one plot per case -------------------------------


def _plot(case):
    """Before and after: the object frame, the sky frame and their difference."""
    vp = cases.vplot()
    obj_name, sky_name = case.pairs[0]
    obj, _, nod = _raw(case, obj_name)
    sky = _raw(case, sky_name)[0]
    flux = _step(case, 1)[0]
    _, _, order, column = _geometry(case)
    rows, columns = slice(924, 1124), slice(max(column - 42, 0), min(column + 42, 2048))
    extent = (columns.start - 0.5, columns.stop - 0.5, rows.start - 0.5, rows.stop - 0.5)
    before = np.stack([obj[rows, columns], sky[rows, columns]])
    low, high = vp.limits(before, "seq", 99.0)
    look = dict(kind="seq", extent=extent, vmin=low, vmax=high)

    fig, (a, b, c) = vp.figure(ncols=3)
    vp.image(a, before[0], colorbar=False, title="before: object frame", **look)
    vp.image(
        b, before[1], ylabel="", label="counts [ADU]", title="before: sky frame (other nod)", **look
    )
    vp.image(
        c,
        flux[rows, columns],
        kind="div",
        extent=extent,
        ylabel="",
        label="counts [ADU]",
        title="after: object - sky",
    )
    worst = max(
        np.abs(flux - read_image(case.product("s1", source=source, frame=1))).max()
        for source in SOURCES
    )
    vp.header(
        fig,
        test=case.name,
        step="s1",
        name="sky_subtraction",
        frame=f"NO1 ({obj_name} - {sky_name}, nod {nod})",
        what=f"Order m{order}, 200 rows at the detector centre: "
        "the two nods become a positive and a negative trace",
        stat=f"max |v2 - WARP|, |v2 - v1.1.1| = {worst:.1g} ADU",
    )
    vp.save(fig, cases.PLOTS, test=case.name, step="s1")


def _plot_unequal(case):
    """Before and after of the scaling: the plain and the scaled difference."""
    vp = cases.vplot()
    headers = [_header(case, name) for name in case.pairs[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scale = sky_scale(*headers)
    before, after = _step(case, 1)[0], _step(case, 1, scale)[0]
    _, _, order, column = _geometry(case)
    rows, columns = slice(924, 1124), slice(max(column - 42, 0), min(column + 42, 2048))
    look = dict(
        extent=(columns.start - 0.5, columns.stop - 0.5, rows.start - 0.5, rows.stop - 0.5),
        kind="div",
        vmin=-150,
        vmax=150,
    )
    fig, (a, b) = vp.figure(ncols=2)
    vp.image(a, before[rows, columns], colorbar=False, title="before: object - sky", **look)
    title = f"after: object - {scale:.3g} x sky"
    vp.image(b, after[rows, columns], ylabel="", label="counts [ADU]", title=title, **look)
    left = [100 * abs(_sky_lines_left(case, 1, image)) for image in (before, after)]
    names = [f"{h['FRAMEID']} ({_exposure_time(h):.0f} s)" for h in headers]
    vp.header(
        fig,
        test=case.name,
        step="s1",
        name="sky_subtraction",
        frame=" - ".join(names),
        what=f"Order m{order} at the detector centre; the thin slanted lines are sky lines",
        stat=f"median of all sky lines left: {left[0]:.2g} % before, {left[1]:.2g} % after",
    )
    vp.save(fig, cases.PLOTS, test=case.name, step="s1")


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_files_and_plot(case):
    for i, (obj_name, _) in enumerate(case.pairs, start=1):
        flux, var, mask = _step(case, i)
        write_step(case.outdir, obj_name, "s1", flux=flux, var=var, mask=mask)
    _plot(case)


@pytest.mark.parametrize("case", [UNEQUAL, CUT_SHORT], ids=lambda case: case.label)
def test_step_files_and_plot_of_an_unequal_pair(case):
    for i, (obj, sky) in enumerate(case.pairs, start=1):
        with pytest.warns(UserWarning):
            scale = sky_scale(_header(case, obj), _header(case, sky))
        flux, var, mask = _step(case, i, scale)
        write_step(case.outdir, obj, "s1", flux=flux, var=var, mask=mask)
    _plot_unequal(case)
