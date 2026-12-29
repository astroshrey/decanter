"""Step eight, ``optimal_extraction``, against a plain sum, WARP and decanter v1.1.1.

v2 weights the pixels of the star by its profile. WARP and v1.1.1 (the same to
the bit) sum them plainly in a window about one FWHM on each side of the star,
which leaves out 4 to 10 % of the light. So the yardstick for the flux is the
plain sum over v2's own window, 12 pixels on each side: it misses nothing and
favours no pixel. The names s8.1 to s8.11, here and in the docstrings of the
tests, are the checks of ``qa/decanter_v2_validation/ALL_CHECKS.md``.

* **Same input.** Every order of the HIRES-Y, HIRES-J and WIDE cases: the flux
  must be the plain sum's of the same strip to 0.3 %, 3 to 13 % above WARP's,
  without a slope along the order and without a ripple as the star crosses the
  pixels (s8.2, s8.4, s8.5). Two frames with the star elsewhere on the slit,
  one of them without a negative star.
* **Known answer.** A synthetic strip whose spectrum is known: flux, line
  depths, noise and error bars, and no bias from the noise (s8.1, s8.7, s8.9).
* **No sky frame.** The background read in the slit beside the star, on a
  synthetic frame and on real ones against their object minus sky versions.
* **Planted faults.** Masked pixels on the star, the slit ending inside the
  window, hits that step two missed, lines laid over a real strip (s8.8, s8.9).
* **One night**, ``Y1``: noise, error bars and nod pattern against WARP
  (s8.3, s8.6, s8.7, s8.11).
* **Invariants.** Sign, scale, masked values never read, ``jit``, ``grad``.

The strips are v2's: WARP's step-five image, with the variance and the mask of
v2's steps one, four and five, through step six on the map of step six's tests
(WARP's calibration on WARP's rows), and the centre of the star is step seven's.
"""

import warnings
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from math import lgamma

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from decanter.v2 import (
    aperture,
    bad_pixels,
    flat_field,
    optimal_extraction,
    rectification,
    scattered_light,
    sky_subtraction,
)
from decanter.v2.io import read_image, write_step
from decanter.v2.pipeline import FREE_SPECTRAL_RANGE
from decanter.v2.s1_sky_subtraction import READ_NOISE
from decanter.v2.s8_optimal_extraction import HALF_WIDTH
from tests.v2 import cases, v111
from tests.v2.cases import FRAME_IDS, FRAMES, HE, HE_ORDER, PIXEL_GAIN
from tests.v2.test_s3_scattered_light import _order_mask
from tests.v2.test_s6_rectification import _map

# decanter v1.1.1, the reference these tests compare with
decanter_v111 = v111.module()
Config = decanter_v111.Config
ThArTemplate = v111.module("wavecal.model").ThArTemplate

NIGHT = cases.DEVELOPMENT["Y1"]
BRIGHT = cases.DEVELOPMENT["Y4"]  # 65,000 ADU per row
_extract = jax.jit(optimal_extraction, static_argnames="background")
_rectify = jax.jit(rectification)
_aperture = jax.jit(aperture)


def _mad(x):
    """Standard deviation from the median absolute deviation."""
    x = np.asarray(x)[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def _plain_sum(image, low, high):
    """Sum of each row from column ``low`` to column ``high``, a fraction of the pixel at each end."""
    x = np.arange(image.shape[1])
    part = np.minimum(x + 0.5, high[:, None]) - np.maximum(x - 0.5, low[:, None])
    return (np.clip(part, 0, 1) * image).sum(axis=1)


# --- real strips -----------------------------------------------------------------


@dataclass
class Strip:
    """One rectified order as step eight takes it, and what to compare the result with."""

    flux: np.ndarray
    var: np.ndarray
    mask: np.ndarray
    trace: np.ndarray
    center: np.ndarray
    y: np.ndarray  # detector pixel along the dispersion of every row
    wavelength: np.ndarray
    order: int
    warp: np.ndarray  # WARP's box sum on the same rows
    corr: np.ndarray  # correlation of the rows, from step six
    touched: np.ndarray = None  # True where more than 0.001 of the weight is on a bad pixel

    def __post_init__(self):
        """Without bad pixels in the image it is the mask."""
        self.touched = self.mask if self.touched is None else self.touched

    def extract(self, background=False, **changes):
        s = replace(self, **changes)
        given = (s.flux, s.var, s.mask, s.trace, s.center)
        return [np.asarray(a) for a in _extract(*given, background=background)[:3]]

    @property
    def star(self):
        return self.trace + self.center

    @property
    def sum(self):
        """The plain sum of the pixels that no bad one has touched, 12 on each side of the star."""
        return self.sum_within(np.inf)

    def sum_within(self, reach):
        """The same, but only of pixels up to ``reach`` from the trace.

        From 28 pixels on the slit ends. Whether the last pixel there is masked depends on
        how the star falls on the pixels, and so does what the sum misses.
        """
        low = np.maximum(self.star - HALF_WIDTH, self.trace - reach)
        high = np.minimum(self.star + HALF_WIDTH, self.trace + reach)
        return _plain_sum(np.where(self.touched, 0.0, self.flux), low, high)

    @property
    def kept(self):
        """Rows that step ten keeps."""
        low, high = FREE_SPECTRAL_RANGE[self.order]
        inside = np.abs(self.wavelength - 0.5 * (low + high)) <= 0.65 * (high - low)
        return inside & (self.y > 40) & (self.y < 2008)

    @property
    def clean(self):
        """Kept rows that no bad pixel has touched in the window, those beyond the slit end aside.

        Step six masks fewer rows, but the rows beside them are not fit for a comparison: WARP reads
        its own fill of the bad pixel there, and the plain sum the one of step five.
        """
        x = np.arange(self.flux.shape[1])
        window = np.abs(x - self.star[:, None]) <= HALF_WIDTH + 0.5
        slit = np.abs(x - self.trace[:, None]) < 28
        return self.kept & ~(self.touched & window & slit).any(axis=1)

    def rows(self, detector_pixels):
        """That many detector pixels along the dispersion, as an odd number of rows."""
        return round(detector_pixels / (self.y[1] - self.y[0])) | 1


@lru_cache(maxsize=4)
def _alone(case, frame):
    """The object frame reduced without a sky frame, through steps one, three, four and five."""
    path = cases.need(case.raw(case.pairs[frame - 1][0]))
    image = sky_subtraction(read_image(path), read_noise=READ_NOISE[fits.getheader(path)["NDR"]])
    flux, var, mask = (np.asarray(a) for a in image)
    mask = mask | (read_image(cases.need(case.product("s2", frame=frame))) > 0)
    image = scattered_light(flux, var, mask, _order_mask(case), degree=2, channels=None)
    image = bad_pixels(*flat_field(*image, cases.flat(case)))
    return (*(np.asarray(a) for a in image), {})


@lru_cache(maxsize=4)
def _detector(case, frame, sky_frame=False):
    """WARP's step-five image and box sums, and the variance and mask v2 has at that point.

    Of the pair's object frame, or of its sky frame. A night whose WARP tree
    keeps no step-five image is run through v1.1.1. Its bad pixels are filled
    as v2 fills them, because step six reads the fill for up to a fifth of a
    strip pixel, and WARP's is off by several per cent of the star.
    """
    obj, sky, known = cases.raw_pair(case, frame)
    if sky_frame:
        _, var, mask = sky_subtraction(sky, read_noise=known["sky_read_noise"])
    else:
        _, var, mask = sky_subtraction(obj, sky, **known)
    box = {}
    if case.product("s5", frame=frame).exists():
        flux = read_image(case.product("sky_s5" if sky_frame else "s5", frame=frame))
        bad = read_image(case.product("s2", frame=frame)) > 0
    else:
        obj, sky = (case.raw(name) for name in case.pairs[frame - 1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kept = decanter_v111.reduce(
                obj, cases.warp_set(case), sky=sky, mode="warp-clone",
                save_intermediates=True, config=Config(reduce_full_data=False),
            ).intermediates  # fmt: skip
        flux, box = np.asarray(kept.obj_sscfm, float), kept.spectra_1d
        bad = (np.asarray(kept.cr_mask) > 0) | (
            read_image(cases.warp_set(case).static_bp_mask) > 0
        )
    _, var, mask = flat_field(flux, var, mask | bad, cases.flat(case))
    flux, var, mask = (np.asarray(part) for part in bad_pixels(flux, var, mask))
    return flux, var, mask, box


def _strip(case, frame, order, sky_frame=False, alone=False, change=None):
    """One order of one frame through step six: object minus sky, the sky frame, or the object alone.

    ``change`` alters the detector image and its mask first: a planted fault.
    """
    *image, box = _alone(case, frame) if alone else _detector(case, frame, sky_frame)
    if change is not None:
        image[0], image[2] = change(image[0].copy(), image[2].copy())
    # rows off the detector give every strip of a mode one shape, so that JAX compiles once
    m = _map(case.calibration_dir, order)
    rows = m.v.size
    more = (5760 if rows > 3000 else 2560) - rows
    y = np.pad(m.y, ((0, more), (0, 0)), constant_values=-100.0)
    x, trace = np.pad(m.x, ((0, more), (0, 0)), mode="edge"), np.pad(m.trace, (0, more), mode="edge")
    flux, var, mask, corr = (np.asarray(a[0]) for a in _rectify(*image, {0: x}, {0: y}))
    touched = np.asarray(_rectify(*image, {0: x}, {0: y}, 1e-3)[2][0])
    v = m.v[0] + (m.v[1] - m.v[0]) * np.arange(rows + more)

    if order not in box and not sky_frame:
        box = {order: read_image(cases.need(case.product("s8_full", frame=frame, order=order)))}
    warp = np.pad(np.asarray(box.get(order, np.full(rows, np.nan)), float), (0, more), constant_values=np.nan)
    return Strip(flux, var, mask, trace, np.asarray(_aperture(flux, mask, trace)), v,
                 _wavelength(case, order, v), order, warp, corr, touched)  # fmt: skip


def _wavelength(case, order, y):
    """Vacuum wavelength of detector pixel ``y`` from WARP's arc solution."""
    solution = ThArTemplate.from_calibration(cases.warp_set(case), orders=(order,))
    pixel = 1 + (y - 1) / (y[1] - y[0])  # of WARP's spectrum, from y = 1
    return solution.lam(order, np.clip(pixel, *solution.p_range(order)))


@cache
def _he_strip(case, frame):
    return _strip(case, frame, HE_ORDER[case.mode])


# --- statistics ------------------------------------------------------------------


def _smooth(x, rows, use):
    """Running median over ``rows`` rows, counting only the rows in ``use``."""
    padded = np.pad(np.where(use, x, np.nan), rows // 2, constant_values=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NaN where there is no row to count
        return np.nanmedian(np.lib.stride_tricks.sliding_window_view(padded, rows), axis=1)


def _ripple(ratio, star, rows, use):
    """Peak to peak of ``ratio`` against the position of the star within a pixel, and its floor.

    The floor is the same number with the positions taken from other rows, in
    unbroken runs because the noise of neighbouring rows is not independent.
    """
    high = (ratio / _smooth(ratio, rows, use))[use]
    phase = (star % 1.0)[use]

    def peak_to_peak(phase):
        level = [np.median(high[(phase >= k / 10) & (phase < (k + 1) / 10)]) for k in range(10)]
        return max(level) - min(level)

    shifts = np.linspace(0.1, 0.9, 17) * phase.size
    floor = np.median([peak_to_peak(np.roll(phase[::-1], int(s))) for s in shifts])
    return peak_to_peak(phase), floor


# --- same input: the plain sum, WARP and v1.1.1 ----------------------------------


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_flux_is_that_of_the_plain_sum_in_every_order(case, frame):
    """s8.2: v2 over the plain sum 0.997 to 1.003, over WARP's box 1.03 to 1.13, in every order.

    The plain sum is no better than the background left under the star, and where that changes
    along the order it counts up to twice as much there as in v2. Between the nods in HIRES-J
    1 to 8 ADU per pixel are left, so 24 ADU per row are allowed for it, 1 % of that star.
    """
    for order in case.orders:
        strip = _strip(case, frame, order)
        flux, var, mask = strip.extract()
        assert np.isfinite(flux).all() and np.isfinite(var).all() and (var >= 0).all()
        assert np.array_equal(mask, strip.mask.all(axis=1) | (var == 0))
        clean = strip.clean
        # a row that saw hardly any of the star is masked: such rows gave up to 3,000 times the star
        assert np.abs(flux).max() < 10 * np.median(flux[clean]), order
        assert clean.sum() > 0.4 * strip.kept.sum()
        ratio = np.median(flux[clean] / strip.sum[clean])
        assert abs(ratio - 1) < 0.003 + 24 / np.median(strip.sum[clean]), order
        assert 1.03 < np.median(flux[clean] / strip.warp[clean]) < 1.13, order


SAME_INPUT = [*FRAMES, (BRIGHT, 1), (BRIGHT, 2), (NIGHT, 5), (NIGHT, 6)]
WITH_HE = [f for f in SAME_INPUT if f[0].mode != "HIRES-J"]  # He I is not in HIRES-J
same_input, with_he = (
    pytest.mark.parametrize("case, frame", frames, ids=[f"{c.label}-NO{i}" for c, i in frames])
    for frames in (SAME_INPUT, WITH_HE)
)


def _over(flux, reference):
    return flux / np.where(reference != 0, reference, np.nan)


@same_input
def test_no_slope_and_no_ripple_along_the_order(case, frame):
    """s8.4 and the bow line: v2 over the plain sum, along the order that holds He I.

    The plain sum itself is no better than the background under it: 30 ADU,
    1.3 on every pixel, are 0.04 % of the brightest star and 1.3 % of the one in HIRES-J.
    """
    strip = _he_strip(case, frame)
    clean, ratio = strip.clean, _over(strip.extract()[0], strip.sum)
    noise = _mad((ratio / _smooth(ratio, 51, clean))[clean])
    slow = _smooth(ratio, 2 * strip.rows(50) - 1, clean)[clean]
    bow = np.ptp(np.percentile(slow, [5, 95]))
    assert bow < 0.003 + 30 / np.median(strip.sum[clean]) + noise  # HIRES-J: 0.025 of 0.029
    ratio = _over(strip.extract()[0], strip.sum_within(28))
    ripple, floor = _ripple(ratio, strip.star, strip.rows(50), clean)
    assert ripple < max(0.0003, 2 * floor)  # a window of whole pixels gives Y4 0.04 %


@with_he
def test_lines_around_he_i_have_the_shape_warp_gives_them(case, frame):
    """s8.5: v2 over WARP's box within 4 A of He I, slow changes divided out: rms below 0.3 %."""
    strip = _he_strip(case, frame)
    clean = strip.clean & ~_sky_line(strip.wavelength)
    ratio = _over(strip.extract()[0], strip.warp)
    shape = ratio / _smooth(ratio, 2 * strip.rows(50) - 1, clean) - 1
    near = clean & (np.abs(strip.wavelength - 10833) < 4)
    assert near.sum() > 40 and np.std(shape[near]) < 0.003


def _sky_line(wavelength):
    """10834.2 to 10834.45 A: a pair of OH lines next to He I, never quite gone with the sky."""
    return (wavelength > 10834.2) & (wavelength < 10834.45)


@same_input
def test_warp_and_v111_give_the_same_spectrum(case, frame):
    """To the bit, so what holds against WARP's box, one FWHM on each side, holds against v1.1.1's."""
    strip = _he_strip(case, frame)
    path = cases.need(case.product("s8_full", source="v111", frame=frame, order=strip.order))
    assert np.array_equal(read_image(path), strip.warp[: read_image(path).size])


@pytest.mark.parametrize("name, above", [("Y7", 0.003), ("Y8", 0.027)])
def test_star_elsewhere_on_the_slit(name, above):
    """The first has a sky frame without the star, so no negative star.

    The second sits 23 pixels from the trace. The slit ends 6 pixels beyond it, inside the
    window, and the light lost there is 2 % of the star by the profile's reckoning: that of
    the star's other side. A straight line from the last pixels to zero made it 3.2 %. The
    spectrum must not ripple as the pixels cross that edge.
    """
    strip = _strip(cases.OTHER[name], 2, 163)
    flux, _, mask = strip.extract()
    clean = strip.clean
    assert clean.sum() > 1000 and not mask[clean].any() and (flux[clean] > 0).all()
    assert -0.003 < np.median(_over(flux, strip.sum)[clean]) - 1 < above
    assert 1.03 < np.median(_over(flux, strip.warp)[clean]) < 1.17
    inner = _over(flux, strip.sum_within(28))
    ripple, floor = _ripple(inner, strip.star, strip.rows(50), clean)
    assert ripple < max(0.001, 2 * floor)


# --- known answer ----------------------------------------------------------------

ROWS = 4000
READ = 13.0 / np.sqrt(2)  # read noise of one frame, ADU
SKY = 40.0  # sky and dark in each frame, ADU per pixel


def _synthetic(level, nod="A", *, noise=None, sign=1, seeing=1.0, depth=0.01, deep=0.0):
    """An object minus sky strip with a known spectrum.

    The trace is tilted and curved, the star drifts 1.5 pixels against it and
    its FWHM goes from 5.7 to 4.5 and back to 5.3 pixels, as on real strips.
    The spectrum has 40 lines up to 90 % deep, one of ``depth`` at row 2000 and one of
    ``deep`` at row 1400. ``noise`` is a seed (None: no noise) and ``sign`` flips the noise.
    Returns the strip and its true spectrum.
    """
    y = np.arange(ROWS)
    z = y / (ROWS - 1.0)
    trace = 40.0 + 0.03 * y + 0.5e-5 * y**2
    here, there = (-18.8, 15.3) if nod == "A" else (15.3, -18.8)
    drift = (z - 0.5) * (1.5 if nod == "A" else -1.7)
    fwhm = (4.5 + 1.2 * ((z - 0.55) / 0.55) ** 2) * seeing

    lines = np.random.default_rng(3)
    spectrum = level * (0.6 + 0.4 * np.sin(np.pi * z))
    for middle, dip in zip(lines.uniform(200, 3800, 40), lines.uniform(0.05, 0.9, 40), strict=True):
        spectrum *= 1 - dip * np.exp(-0.5 * ((y - middle) / 4.0) ** 2)
    spectrum *= 1 - depth * _gauss(y - 2000) - deep * _gauss(y - 1400)

    x = np.arange(300) - trace[:, None]
    star = spectrum[:, None] * _moffat(x - (here + drift)[:, None], fwhm[:, None])
    ghost = 0.9 * spectrum[:, None] * _moffat(x - there, fwhm[:, None])
    counts = np.stack([star + SKY, ghost + SKY])
    if noise is not None:
        random = np.random.default_rng(noise)
        counts = counts + sign * random.normal(size=counts.shape) * np.sqrt(counts / PIXEL_GAIN + READ**2)
    var = np.maximum(counts, 0).sum(axis=0) / PIXEL_GAIN + 2 * READ**2  # as step one makes it
    strip = Strip(counts[0] - counts[1], var, np.zeros(star.shape, bool), trace, here + drift,
                  y / 2, np.zeros(ROWS), 163, np.zeros(ROWS), np.zeros((8, ROWS)))  # fmt: skip
    return strip, spectrum


def _gauss(x):
    return np.exp(-0.5 * (x / 10.0) ** 2)


def _moffat(offset, fwhm, beta=3.0):
    """Light of a unit star on each pixel."""
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    inside = (np.arange(11) - 5) / 11.0
    value = (1 + ((offset[..., None] + inside) / alpha[..., None]) ** 2) ** (-beta)
    area = alpha * np.sqrt(np.pi) * np.exp(lgamma(beta - 0.5) - lgamma(beta))
    return value.mean(axis=-1) / area


def _parts():
    """Rows of the synthetic strip away from its ends: continuum, and cores of deep lines."""
    _, spectrum = _synthetic(1.0, depth=0.0)
    y = np.arange(ROWS)
    line = spectrum / (0.6 + 0.4 * np.sin(np.pi * y / (ROWS - 1.0)))
    inside = (y > 150) & (y < ROWS - 150)
    return inside & (line > 0.97), inside & (line < 0.5)


LEVELS = {60000: 1.0, 9000: 0.90, 900: 0.75}  # ADU per row: noise allowed, of the plain sum's


@pytest.mark.parametrize("nod", ["A", "B"])
@pytest.mark.parametrize("level", LEVELS)
def test_known_spectrum(level, nod):
    """s8.1, s8.9: flux 0.02 %, ripple 0.02 %, cores 0.05 %, a 1 % line, noise and error bars."""
    continuum, cores = _parts()
    strip, spectrum = _synthetic(level, nod)
    flux = strip.extract()[0]
    ratio = flux / strip.sum
    inside = continuum | cores
    assert abs(np.median(ratio[inside]) - 1) < 2e-4
    assert _ripple(ratio, strip.star, 101, inside)[0] < 2e-4
    assert abs(np.median(ratio[cores]) / np.median(ratio[continuum]) - 1) < 5e-4
    # what the window misses is the true wing beyond 12 pixels, the same share in line and continuum
    share = flux / spectrum
    assert 0.99 < share[inside].min() and share[inside].max() < 1.0
    without = _synthetic(level, nod, depth=0.0)[0].extract()[0]
    row = np.arange(ROWS) - 2000
    near = np.abs(row) < 30
    recovered = ((1 - flux / without) * _gauss(row))[near].sum() / (_gauss(row)[near] ** 2).sum()
    assert abs(recovered / 0.01 - 1) < 0.005

    noisy = _synthetic(level, nod, noise=1)[0]
    seen, var, _ = noisy.extract()
    error = (seen - flux)[continuum]
    assert _mad(error) < LEVELS[level] * _mad((noisy.sum - strip.sum)[continuum])
    assert 0.9 < np.mean(error**2 / var[continuum]) < 1.1
    # the error bar follows the light of the row: it holds in the cores of deep lines too
    assert 0.7 < np.mean(((seen - flux) ** 2 / var)[cores]) < 1.4


@pytest.mark.parametrize("level, limit", [(60000, 1e-5), (9000, 5e-5), (900, 5e-4)])
def test_noise_does_not_bias_the_flux(level, limit):
    """Weights taken from noisy counts would make faint spectra too low (0.39 % at 900 ADU per row).

    The same noise with both signs: what is left of the mean is the bias.
    """
    continuum, _ = _parts()
    clean = _synthetic(level)[0].extract()[0]
    bias = []
    for seed in (1, 2, 3):
        both = [_synthetic(level, noise=seed, sign=s)[0].extract()[0] for s in (1, -1)]
        bias.append((sum(both) / 2 - clean)[continuum].sum() / clean[continuum].sum())
    assert abs(np.mean(bias)) < limit


@pytest.mark.parametrize("level", [60000, 9000])
def test_line_depths_hold_when_the_seeing_changes(level):
    """Two frames whose seeing differs by 4 %: deep lines and a 20 % line keep their depth.

    A profile kept from one frame to the next would move the deep lines by 0.32 %.
    """
    continuum, cores = _parts()
    one, two = (_synthetic(level, seeing=s, deep=0.2)[0].extract()[0] for s in (1.0, 1.04))
    ratio = (two / one) / np.median((two / one)[continuum])
    assert abs(np.median(ratio[cores]) - 1) < 5e-5
    assert abs(np.median(ratio[1394:1407]) - 1) < 5e-5
    depth = 1 - one / _synthetic(level)[0].extract()[0]
    assert abs(depth[1400] - 0.2) < 5e-4


# --- a frame without a sky frame -------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_background_from_the_slit_with_a_known_answer(level):
    """A star on 40 ADU of sky per pixel, with sky lines of 300 and 2,000 ADU, in a slit that ends."""
    strip, _ = _synthetic(level, "B")
    y = np.arange(ROWS)
    sky = SKY + 300 * np.exp(-0.5 * ((y - 900) / 5) ** 2) + 2000 * np.exp(-0.5 * ((y - 1700) / 5) ** 2)
    x = np.arange(300)
    star = np.where(np.abs(x - strip.star[:, None]) < 20, strip.flux, 0)  # no negative star
    slit = np.abs(x - strip.trace[:, None]) < 31  # beyond its ends there is no sky either
    counts = star + sky[:, None] * slit
    random = np.random.default_rng(2)
    noisy = counts + random.normal(size=counts.shape) * np.sqrt(counts / PIXEL_GAIN + READ**2)
    var = np.maximum(noisy, 0) / PIXEL_GAIN + READ**2
    truth = strip.extract(flux=star, var=counts / PIXEL_GAIN + READ**2)[0]
    flux, noise, _ = strip.extract(flux=noisy, var=var, background=True)
    inside = (y > 150) & (y < ROWS - 150) & (strip.trace > 28)  # the whole slit is on the strip
    line = np.abs(y - 1700) < 10
    error = np.median(np.sqrt(noise)[inside] / truth[inside]) / np.sqrt(inside.sum())
    assert abs(np.median(flux[inside] / truth[inside]) - 1) < 0.001 + 4 * error
    assert 0.9 < np.mean(((flux - truth) ** 2 / noise)[inside & ~line]) < 1.15
    # the bright line holds 48,000 ADU in the window: nothing of it is left
    assert abs(np.mean((flux - truth)[line])) < 3 * np.sqrt(np.mean(noise[line]) / 8)
    # and without the option it is all there
    assert np.median(strip.extract(flux=noisy, var=var)[0][line] / truth[line]) > 1.1


@with_he
def test_background_from_the_slit_of_a_real_frame(case, frame):
    """The object frame alone, against the same frame with its sky frame subtracted.

    Around He I, OH lines included, the two spectra have the same shape to 0.1 to 0.8 %, and to
    3 % where an OH line is three times as bright as the star (``quick_Y``). What a sky line adds
    to the spectrum is gone but for less than a tenth. The level of the flux is not the same:
    the sky frame holds an afterglow of the star, up to 9 %, and the slit of the frame alone
    holds one at the other nod position, which lowers the flux by up to 5 %.
    """
    pair, alone = _he_strip(case, frame), _strip(case, frame, HE_ORDER[case.mode], alone=True)
    truth = pair.extract()[0]
    clean = pair.clean & alone.clean

    def shape(background):
        flux = alone.extract(background=background)[0]
        ratio = _over(flux, truth)
        assert 0.9 < np.median(ratio[clean]) < 1.15
        return ratio / _smooth(ratio, 2 * pair.rows(50) - 1, clean) - 1

    # step seven finds the star in the frame alone too, to a tenth of a pixel
    assert np.median(np.abs(alone.center - pair.center)[clean]) < 0.1
    before, after = shape(False), shape(True)
    near = clean & (np.abs(pair.wavelength - 10833) < 4)
    assert np.std(after[near]) < max(0.008, 0.2 * np.std(before[near]))
    x = np.arange(alone.flux.shape[1])
    away = (np.abs(x - pair.star[:, None]) > 14) & (np.abs(x - pair.trace[:, None]) < 27) & ~alone.mask
    sky = np.where(away, alone.flux, 0).sum(axis=1) / np.maximum(away.sum(axis=1), 1)
    lines = clean & (12 * (sky - _smooth(sky, 2 * pair.rows(50) - 1, clean)) > 0.1 * truth)
    # 28 and 16 rows with a sky line brighter than a tenth of the star; the other frames have 3 at most
    if (case.label, frame) in (("quick_Y", 1), ("Y1", 5)):
        assert lines.sum() > 3
        assert abs(np.mean(after[lines])) < 0.15 * abs(np.mean(before[lines]))


# --- the sky under the star ------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_the_sky_is_summed_with_the_weights_of_the_star(level):
    strip, _ = _synthetic(level, noise=1)
    given = strip.flux, strip.var, strip.mask, strip.trace, strip.center
    alone = _extract(*given)
    assert not alone[3].any() and not alone[4].any()  # nothing was subtracted
    # a sky changes nothing for the star, and the star itself, given as the sky, is its spectrum
    star = _extract(*given, sky=strip.flux, sky_var=strip.var)
    assert all(np.array_equal(a, b) for a, b in zip(star[:3], alone[:3], strict=True))
    assert all(np.allclose(a, b, rtol=1e-12) for a, b in zip(star[3:], alone[:2], strict=True))
    # a sky with lines, the same all along the slit, is there on as many pixels as the weights add up to
    sky = SKY * (1 + 5 * np.exp(-0.5 * ((np.arange(ROWS) % 200 - 100) / 3) ** 2))
    even = np.repeat(sky[:, None], strip.flux.shape[1], axis=1)
    _, _, _, under, noise = _extract(*given, sky=even, sky_var=even / PIXEL_GAIN)
    inside = _parts()[0]
    pixels, squares = np.asarray(under / sky)[inside], np.asarray(noise / sky)[inside] * PIXEL_GAIN
    assert pixels.min() > 0.85 * np.median(pixels) and pixels.max() < 1.25 * np.median(pixels)
    # the fainter the star, the more its middle counts
    assert np.median(pixels) == pytest.approx({60000: 14.2, 9000: 10.5, 900: 8.7}[level], abs=0.3)
    assert 0.8 < np.median(squares / pixels) < 1


def test_the_sky_of_a_frame_alone_is_the_light_beside_the_star():
    """What ``background`` subtracts, for a frame without a sky frame: with it, flux and sky add up to
    the spectrum without the subtraction."""
    strip, _ = _synthetic(9000)
    x = np.arange(strip.flux.shape[1])
    star = np.where(np.abs(x - strip.star[:, None]) < 14, strip.flux, 0.0)  # not the one at the other nod
    given = (star + SKY) / PIXEL_GAIN + READ**2, strip.mask, strip.trace, strip.center
    flux, _, _, sky, noise = _extract(star + SKY, *given, background=True)
    inside = _parts()[0]
    assert np.median((flux / _extract(star, *given)[0])[inside]) == pytest.approx(1, abs=1e-3)
    pixels = np.median((sky / SKY)[inside])
    assert 10 < pixels < 12
    # the noise of a mean of 32 pixels, on so many pixels under the star
    expected = pixels**2 / 32 * (SKY / PIXEL_GAIN + READ**2)
    assert np.median(noise[inside]) == pytest.approx(expected, rel=0.05)


# --- planted faults --------------------------------------------------------------


@same_input
def test_rows_whose_star_is_partly_masked(case, frame):
    """s8.8: the rest of the row still gives the flux, without bias and with an honest error bar.

    One to six detector columns next to the middle of the star are masked, over 10 rows in
    every 60 of the clean rows. The masked pixels hold half the row's flux too much, which
    must never be read.
    """
    strip = _he_strip(case, frame)
    clean, (flux, var, _) = strip.clean, strip.extract()
    random = np.random.default_rng(8)
    rows, columns = strip.flux.shape
    planted, touched = np.zeros((rows, columns), bool), np.zeros(rows, bool)
    for start in range(np.where(clean)[0][0], np.where(clean)[0][-1] - 10, 60):
        left = round(strip.star[start] + random.uniform(-3, 3))
        planted[start : start + 10, left : left + random.integers(1, 7)] = True
        touched[start : start + 10] = True
    bad = strip.flux + np.where(planted, 0.5 * flux[:, None], 0.0)
    after, wider, _ = strip.extract(flux=bad, mask=strip.mask | planted)
    use = touched & clean
    change = after[use] / flux[use] - 1
    lost = np.sqrt(np.maximum(wider - var, 0))[use] / flux[use]  # noise of the light that is gone
    assert use.sum() > 100 and np.median(lost) > 0.0005
    assert abs(np.median(change)) < 0.003 and abs(np.mean(change / lost)) < 0.4
    assert _mad(change / lost) < 2.0
    # rows that hold none of the planted pixels hardly notice
    noise = np.median(np.sqrt(var)[clean] / flux[clean])
    assert np.abs(_over(after, flux) - 1)[clean & ~touched].max() < 0.001 + 0.3 * noise


@same_input
def test_the_slit_ends_five_pixels_from_the_star(case, frame):
    """Every pixel from 5 above the star on is masked, as past the end of the slit.

    That hides 1.7 to 4.4 % of the light, and 12 % of the broad image in ``quick_Y``. The profile
    there is the mirror image of the star's other side, so the flux of the whole star must
    come back to 2 %: it does to 0.1 to 1.5 %. It may change along the order by 2.5 % (it
    does by 0.2 to 1.6 %), and must not ripple as the star crosses the pixels. A straight
    line from the last pixels to zero gave 1.7 to 5.0 % too much, changing by up to 6 %
    along the order. A profile cut off at the last pixel loses what is hidden, and the
    spectrum ripples by 0.4 to 2 % on eight of the nine frames. Step seven finds the star
    on the strip as step eight gets it.
    """
    strip = _he_strip(case, frame)
    clean, (whole, _, _) = strip.clean, strip.extract()
    end = np.median(strip.center[clean]) + 5  # of the slit, in pixels from the trace
    mask = strip.mask | (np.arange(strip.flux.shape[1]) - strip.trace[:, None] > end)
    center = np.asarray(_aperture(strip.flux, mask, strip.trace))
    flux, _, masked = strip.extract(mask=mask, center=center)
    left = np.where(mask, 0.0, strip.flux)  # the pixels that are not hidden
    seen = _plain_sum(left, strip.star - HALF_WIDTH, strip.star + HALF_WIDTH)
    hidden = 1 - np.median(_over(seen, strip.sum)[clean])
    assert 0.015 < hidden < 0.13 and not masked[clean].any()
    ratio = _over(flux, whole)
    assert abs(np.median(ratio[clean]) - 1) < 0.02
    slow = _smooth(ratio, 2 * strip.rows(50) - 1, clean)[clean]
    assert np.ptp(np.percentile(slow, [5, 95])) < 0.025
    assert _ripple(ratio, strip.star, strip.rows(50), clean)[0] < 0.003


def test_noise_at_the_end_of_the_slit_stays_there():
    """As in ``Y9``: the slit ends 6.5 pixels from the star, and its last pixels are noisy.

    The flat field falls to a half over the last 2.5 pixels of the slit, which doubles
    their noise. The first version continued the profile from those pixels in a straight
    line to the end of the window, and every row that shares a profile shared the noise of
    that guess. What the noise does to the spectrum in bins of 100 rows was 12 to 15 times
    what it does with the whole slit. Now it is 2.3 to 2.8 times: the profile still starts
    from the last pixels where it goes over to the star's other side.
    """
    rows = slice(400, 3600)
    for seed in range(3):
        strip, truth = _synthetic(3000, "B", noise=seed)
        calm = _synthetic(3000, "B")[0]  # the same strip without noise
        end = strip.trace + np.median(strip.center) + 6.5  # of the slit: it runs along the trace
        beyond = np.arange(300) - end[:, None]
        flat = np.clip(0.5 - 0.2 * beyond, 0.5, 1.0)
        ends = dict(var=strip.var / flat**2, mask=beyond > 0)
        noisy = calm.flux + (strip.flux - calm.flux) / flat
        whole = strip.extract()[0] / calm.extract()[0]
        cut = strip.extract(flux=noisy, **ends)[0] / calm.extract(**ends)[0]
        bins = [np.std(ratio[rows].reshape(-1, 100).mean(axis=1)) for ratio in (whole, cut)]
        assert bins[1] < 4 * bins[0], seed
        assert abs(np.median(calm.extract(**ends)[0][rows] / truth[rows]) - 1) < 0.005


def test_rounding_decides_nothing():
    """The strip multiplied by one plus 1e-13 of noise gives the same spectrum to 1e-10.

    Where the path of the star turns, it falls on the pixels in the same way for hundreds of
    rows, and no pixel sees some entries of the profile table. That used to be the question if
    a running sum was zero, and its rounding answered it. On two stars it moved 2 and 5 % of
    the rows by up to 0.04 of their errors, and no gradient could be checked with a
    finite step.
    """
    y, x, random = np.arange(ROWS), np.arange(80), np.random.default_rng(0)
    star = 30.3 + 0.8e-5 * (y - 2000.0) ** 2
    light = 3000 * _moffat(x - star[:, None], np.full((ROWS, 1), 5.0))
    var = light / PIXEL_GAIN + 2 * READ**2
    flux = light + random.normal(size=light.shape) * np.sqrt(var)
    shaken = flux * (1 + 1e-13 * random.normal(size=flux.shape))
    given = var, np.zeros(flux.shape, bool), star, np.zeros(ROWS)
    (before, noise, *_), (after, *_) = _extract(flux, *given), _extract(shaken, *given)
    assert np.abs((after - before) / np.sqrt(noise)).max() < 1e-10


def test_a_row_that_saw_less_than_five_percent_of_the_star_is_masked():
    """On ten rows the pixels less than 2, 3, ... 11 from the star are masked.

    What is left holds 43, 23, 12, 6, 3 % of its light, and so on down to 0.1 %.
    """
    strip, _ = _synthetic(9000, noise=4)
    light = _synthetic(9000)[0].flux  # the same star without noise
    offset = np.abs(np.arange(300) - strip.star[:, None])
    mask, rows = strip.mask.copy(), np.arange(500, 3500, 300)
    for row, reach in zip(rows, range(2, 12), strict=True):
        mask[row] = offset[row] < reach
    seen = np.array([light[r][(offset[r] < 12) & ~mask[r]].sum() / strip.sum[r] for r in rows])
    assert 0.05 < seen[3] < 0.06 and 0.02 < seen[4] < 0.03
    flux, var, masked = strip.extract(mask=mask)
    assert np.array_equal(masked[rows], seen < 0.05) and masked.sum() == masked[rows].sum()
    assert not flux[masked].any() and not var[masked].any()


def test_rows_at_the_end_of_the_detector_do_not_spoil_the_next_ones():
    """Where a tilted order runs off the detector, the first rows see only a wing of the star.

    Their flux could be anything, and a row counts in the shared profile by the square of its
    flux. With the second of these three noise patterns the 160 whole rows that follow came
    out 9 % too bright, by 3 sigma.
    """
    for seed in range(3):
        strip, _ = _synthetic(2250, noise=seed)
        offset = np.arange(300) - strip.star[:, None]
        mask = strip.mask.copy()
        mask[:100] = True
        mask[100:160] = offset[100:160] < 11.8 - 0.05 * np.arange(60)[:, None]
        whole, var, _ = strip.extract()
        flux, _, masked = strip.extract(mask=mask)
        assert masked[:160].all() and not masked[160:].any()
        moved = ((flux - whole) / np.sqrt(var))[160:320]
        assert np.sqrt(np.mean(moved**2)) < 0.3, seed


@pytest.mark.parametrize("shape", ["one pixel", "along the slit", "along the dispersion"])
@same_input
def test_a_hit_that_step_two_missed_stays_where_it_is(case, frame, shape):
    """Unflagged light on the star, 0.3 to 10 times the flux of its row, put on the detector.

    The profile of 470 rows is measured together. Without protection one hit as bright as
    the star changed rows it does not touch by 9 to 17 %.
    """
    order = HE_ORDER[case.mode]
    strip = _he_strip(case, frame)
    clean, flux = strip.clean, strip.extract()[0]
    m = _map(case.calibration_dir, order)
    step = {"one pixel": [(0, 0)], "along the slit": [(0, 0), (-1, 1), (-2, 2)],
            "along the dispersion": [(0, 0), (1, 0), (2, 0)]}[shape]  # fmt: skip
    noise = np.median(np.sqrt(strip.extract()[1])[clean] / flux[clean])
    middle = np.where(clean)[0][clean.sum() // 2]
    for size, start in ((0.3, middle - 300), (1.0, middle), (10.0, middle + 300)):
        row = start + np.argmax(clean[start:])
        column = round(strip.star[row])
        x, y = int(m.x[row, column]), round(m.y[row, column])

        def hit(image, mask, x=x, y=y, light=size * flux[row]):
            for dy, dx in step:
                image[y + dy, x + dx] += light
            return image, mask

        after = _strip(case, frame, order, change=hit).extract(center=strip.center)[0]
        change = np.abs(_over(after, flux) - 1)
        away = np.abs(np.arange(flux.size) - row) > 30
        assert change[clean & away].max() < 0.003 + 0.3 * noise, size
        # and the rows it falls on are mostly cleaned of it
        light = size * (3 if shape == "along the slit" else 1)
        assert change[clean & ~away].max() < 0.1 * max(1, light), size


@same_input
def test_a_planted_line_comes_back(case, frame):
    """s8.9: a line 1 % deep, and one 20 % deep, laid over every column of the real strip."""
    strip = _he_strip(case, frame)
    flux, clean = strip.extract()[0], strip.clean
    row = np.arange(flux.size)
    middle = np.where(clean)[0][clean.sum() // 2]
    for depth in (0.01, 0.2):
        line = depth * np.exp(-0.5 * ((row - middle) / strip.rows(5)) ** 2)
        through = strip.extract(flux=strip.flux * (1 - line[:, None]),
                                var=strip.var * (1 - line[:, None]))[0]  # fmt: skip
        near = clean & (np.abs(row - middle) < 3 * strip.rows(5))
        assert np.abs(1 - _over(through, flux) - line)[near].max() < 0.005 * depth


# --- invariants ------------------------------------------------------------------


@same_input
def test_what_a_masked_pixel_holds_is_never_read(case, frame):
    strip = _he_strip(case, frame)
    whole = strip.extract()
    for value in (np.nan, np.inf, 1e9):
        flux, var = (np.where(strip.mask, value, a) for a in (strip.flux, strip.var))
        again = strip.extract(flux=flux, var=var)
        assert all(np.array_equal(a, b) for a, b in zip(whole, again, strict=True))
    # one pixel further, a good pixel is read
    beside = np.roll(strip.mask, 1, axis=1) & ~strip.mask
    assert not np.array_equal(strip.extract(flux=np.where(beside, 1e9, strip.flux))[0], whole[0])


@same_input
def test_sign_and_scale(case, frame):
    """s8.10: minus the strip gives minus the spectrum, exactly; k times the strip, k times."""
    strip = _he_strip(case, frame)
    flux, var, _ = strip.extract()
    minus = strip.extract(flux=-strip.flux)
    assert np.array_equal(minus[0], -flux) and np.array_equal(minus[1], var)
    scaled = strip.extract(flux=8 * strip.flux, var=64 * strip.var)
    np.testing.assert_allclose(scaled[0], 8 * flux, rtol=1e-9)
    np.testing.assert_allclose(scaled[1], 64 * var, rtol=1e-9)
    # a star three times brighter, with the photon noise that goes with it
    brighter = strip.var + 2 * np.clip(strip.flux, 0, None) / PIXEL_GAIN
    again = strip.extract(flux=3 * strip.flux, var=brighter)[0]
    clean = strip.clean
    ratio = again[clean] / (3 * flux[clean])
    assert abs(np.median(ratio) - 1) < 5e-4 + 3 / np.median(flux[clean])


@same_input
def test_small_errors_of_the_centre_do_not_matter(case, frame):
    """The profile is measured about the centre it is given, so 0.3 pixel changes next to nothing."""
    strip = _he_strip(case, frame)
    clean, flux = strip.clean, strip.extract()[0]
    row = np.linspace(-1, 1, flux.size)
    for error in (0.3, -0.3, 0.3 * row):
        moved = strip.extract(center=strip.center + error)[0]
        ratio = moved[clean] / flux[clean]
        assert abs(np.median(ratio) - 1) < 0.001 and _mad(ratio) < 0.003


def test_rows_and_strips_with_nothing_to_use():
    strip, _ = _synthetic(9000, noise=5)
    mask = strip.mask.copy()
    mask[1000:1003] = True  # rows with no good pixel
    mask[:60] = True  # rows off the detector
    flux, var, bad = strip.extract(mask=mask)
    expected = np.zeros(ROWS, bool)
    expected[:60] = expected[1000:1003] = True
    assert np.array_equal(bad, expected)
    assert (flux[bad] == 0).all() and (var[bad] == 0).all() and (var[~bad] > 0).all()
    # an order without a good pixel, one without any light, and a window that leaves the strip
    flux, var, bad = strip.extract(mask=np.ones_like(mask))
    assert bad.all() and not flux.any() and not var.any()
    flux, var, bad = strip.extract(flux=np.zeros_like(strip.flux))
    assert not flux.any() and np.isfinite(var).all()
    for edge in (-37.0, 60.0, 400.0):
        assert all(np.isfinite(a).all() for a in strip.extract(center=strip.center + edge))


def test_a_narrow_strip_gives_the_same_spectrum():
    """Steps six and seven may cut the strip as they like, as long as the window is inside."""
    strip, _ = _synthetic(9000, noise=5)
    whole = strip.extract()
    left = np.round(strip.star).astype(int)[:, None] + np.arange(-16, 17)
    inside = (left >= 0) & (left < strip.flux.shape[1])
    cut = [np.take_along_axis(a, np.clip(left, 0, strip.flux.shape[1] - 1), axis=1)
           for a in (strip.flux, strip.var, strip.mask)]  # fmt: skip
    narrow = strip.extract(flux=cut[0], var=cut[1], mask=cut[2] | ~inside,
                           trace=strip.trace - left[:, 0])  # fmt: skip
    for a, b in zip(whole, narrow, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9)


def test_runs_under_jit_vmap_and_grad():
    strip, _ = _synthetic(9000, noise=5)
    mask = strip.mask.copy()
    mask[1000:1003] = True
    given = (strip.flux, strip.var, mask, strip.trace, strip.center)
    plain = optimal_extraction(*given)
    assert [a.dtype for a in plain] == [jnp.float64, jnp.float64, jnp.bool_, *[jnp.float64] * 2]
    assert [a.shape for a in plain] == [(ROWS,)] * 5
    for a, b in zip(plain, _extract(*given), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9)
    both = jax.vmap(optimal_extraction)(*(jnp.stack([a, a]) for a in given))
    for a, b in zip(plain, both, strict=True):
        np.testing.assert_allclose(b[1], a, rtol=1e-9)

    # the gradient of the total flux of a piece of the order: finite everywhere, zero on masked
    # pixels, and more light in the shape of the star raises the total by that much
    flux, var, mask, trace, center = (a[800:1400] for a in given)
    total = lambda f, v, c: optimal_extraction(f, v, mask, trace, c)[0].sum()  # noqa: E731
    parts = jax.grad(total, argnums=(0, 1, 2))(*(jnp.asarray(a) for a in (flux, var, center)))
    assert all(np.isfinite(p).all() for p in parts)
    assert not np.asarray(parts[0])[mask].any()
    more = 0.001 * _synthetic(9000)[0].flux[800:1400]
    raised = total(flux + more, var, center) - total(flux, var, center)
    assert abs((np.asarray(parts[0]) * more).sum() / raised - 1) < 0.01


# --- one night -------------------------------------------------------------------


@cache
def _night():
    """The He I order of all 66 frames of ``Y1``, frame by row."""
    cases.need(NIGHT.tree())
    strips = [_strip(NIGHT, i, 163) for i in range(1, len(NIGHT.pairs) + 1)]
    first = strips[0]
    x = np.arange(first.flux.shape[1])
    flux, var, mask = (np.array(a) for a in zip(*(s.extract() for s in strips), strict=True))
    nods = [fits.getheader(NIGHT.raw(obj))["NODPOS"].strip()[0] for obj, _ in NIGHT.pairs]
    return {
        "flux": flux, "var": var, "mask": mask, "warp": np.array([s.warp for s in strips]),
        "sum": np.array([s.sum for s in strips]), "clean": np.array([s.clean for s in strips]),
        "core": np.array([(s.touched & (np.abs(x - s.star[:, None]) < 4)).any(axis=1) for s in strips]),
        "nod": np.array(nods), "strip": first,
    }  # fmt: skip


def _pairs(nods):
    """Consecutive frames: at the same nod, and at different nods."""
    after = list(zip(range(len(nods) - 1), range(1, len(nods)), strict=True))
    return ([p for p in after if nods[p[0]] == nods[p[1]]],
            [p for p in after if nods[p[0]] != nods[p[1]]])  # fmt: skip


def _bands(night, values):
    """Sums of ``values`` in bands of 0.75 A along the kept part of the order."""
    strip = night["strip"]
    kept = np.where(strip.kept)[0]
    step = np.abs(np.diff(strip.wavelength[kept])).mean()
    n = round(0.75 / step)
    return values[..., kept[: kept.size // n * n]].reshape(*values.shape[:-1], -1, n).sum(axis=-1)


def _band_scatter(night, flux, pairs):
    """Scatter of the ratio of two frames from band to band, slow changes out, median over pairs."""
    bands = _bands(night, flux)
    ratios = [bands[a] / bands[b] for a, b in pairs]
    every = np.ones(bands.shape[1], bool)
    return np.median([_mad(r / _smooth(r, 9, every)) for r in ratios])


def test_night_every_frame_is_the_star_itself():
    """s8.3: positive flux in every frame, and no frame a copy of the one before."""
    night = _night()
    kept = night["strip"].kept
    assert (np.median(night["flux"][:, kept], axis=1) > 2000).all()
    high = np.array([f / _smooth(f, 201, kept) for f in night["flux"]])[:, kept]
    steps = [_mad(high[i + 1] - high[i]) for i in range(len(high) - 1)]
    assert min(steps) > 0.5 * np.median(steps)


def test_night_is_no_noisier_than_warp():
    """s8.6: scatter between frames, row by row at most 1.05 of WARP's, in 0.75 A bands 1.1."""
    night = _night()
    same, cross = _pairs(night["nod"])
    assert len(same) >= 30 and len(cross) >= 30
    kept = night["strip"].kept

    def by_row(flux):
        ratios = [_over(flux[a], flux[b]) for a, b in same]
        return np.median([_mad((r / _smooth(r, 51, kept))[kept]) for r in ratios])

    assert by_row(night["flux"]) < 1.05 * by_row(night["warp"])
    for pairs in (same, cross):
        ours, theirs = (_band_scatter(night, night[k], pairs) for k in ("flux", "warp"))
        assert ours < 1.1 * theirs


def test_night_error_bars_hold_row_by_row_and_in_bins():
    """s8.7: the difference of two frames at the same nod against its variance, chi-square 0.7 to 1.4.

    In bins of 8 rows the rows are not independent: their covariance is step six's
    correlation times the errors of the two rows. Left out, the bins would give about 2.4.
    """
    night, by_row, by_bin, naive = _night(), [], [], []
    kept, corr = night["strip"].kept, night["strip"].corr
    bins = np.where(kept)[0][: kept.sum() // 8 * 8].reshape(-1, 8)
    for a, b in _pairs(night["nod"])[0]:
        bad = night["mask"][a] | night["mask"][b] | ~kept
        scale = _smooth(_over(night["flux"][a], night["flux"][b]), 201, ~bad)
        change = night["flux"][a] - scale * night["flux"][b]
        sigma = np.sqrt([night["var"][a], scale**2 * night["var"][b]])
        by_row.append(_mad(change[~bad] / np.hypot(*sigma)[~bad]) ** 2)
        var = (sigma**2).sum(axis=0)[bins].sum(axis=1)
        whole = ~bad[bins].any(axis=1)
        naive.append(_mad((change[bins].sum(axis=1) / np.sqrt(var))[whole]) ** 2)
        for lag in range(1, 8):
            here, ahead = bins[:, :-lag], bins[:, lag:]
            var = var + 2 * (corr[lag - 1][here] * (sigma[:, here] * sigma[:, ahead]).sum(0)).sum(1)
        by_bin.append(_mad((change[bins].sum(axis=1) / np.sqrt(var))[whole]) ** 2)
    assert 0.7 < np.median(by_row) < 1.4 and 0.7 < np.median(by_bin) < 1.4
    assert np.median(naive) > 1.8


def _nod_pattern(night, flux, use):
    """Mean of the B frames over mean of the A frames, slow changes out, row by row."""
    level = np.array([f / _smooth(f, 201, u) for f, u in zip(flux, use, strict=True)])
    level[~use] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # rows masked in every frame of a nod
        means = [np.nanmean(level[night["nod"] == nod], axis=0) for nod in "BA"]
    return means[0] / means[1] - 1


def test_night_adds_no_difference_between_the_nods():
    """s8.11, s8.5: the B/A pattern of the night is the plain sum's, and smaller than WARP's."""
    night, kept = _night(), _night()["strip"].kept
    wavelength = night["strip"].wavelength
    use = night["clean"]
    often = kept & (use[night["nod"] == "A"].mean(0) > 0.8) & (use[night["nod"] == "B"].mean(0) > 0.8)
    ours, plain = (_nod_pattern(night, night[k], use) for k in ("flux", "sum"))
    extra = np.where(often, ours - plain, np.nan)
    n = round(0.75 / np.abs(np.diff(wavelength[kept])).mean())
    rows = np.where(kept)[0][: kept.sum() // n * n].reshape(-1, n)
    bands = np.array([np.nanmean(extra[r]) for r in rows if np.isfinite(extra[r]).sum() > n / 2])
    assert bands.size > 40 and _mad(bands) < 8e-4

    everywhere = np.broadcast_to(kept, use.shape)
    good = kept & ~_sky_line(wavelength)
    ours, warp = (_nod_pattern(night, night[k], everywhere)[good] for k in ("flux", "warp"))
    assert _mad(ours) < _mad(warp) and (np.abs(ours) > 0.05).sum() < (np.abs(warp) > 0.05).sum()

    # the mean shape of the lines around He I is WARP's, once a night has averaged the noise
    shape = _over(night["flux"], night["warp"])
    shape = np.array([r / _smooth(r, 201, u) for r, u in zip(shape, use, strict=True)])
    near = often & (np.abs(wavelength - 10833) < 4)
    mean = np.nanmean(np.where(use, shape, np.nan)[:, near], axis=0)
    assert near.sum() > 40 and np.std(mean) < 8e-4


def test_night_rows_with_a_bad_pixel_on_the_star():
    """s8.8 on real bad pixels: a row that they touch at one nod agrees with the other nod.

    At 10845.1 A a bad cluster takes half the star at nod B; WARP's fill leaves 7 % there.
    """
    night, strip = _night(), _night()["strip"]
    everywhere = np.broadcast_to(strip.kept, night["clean"].shape)
    ours, warp = (_nod_pattern(night, night[k], everywhere) for k in ("flux", "warp"))
    hurt = [night["core"][night["nod"] == nod].mean(axis=0) > 0.8 for nod in "AB"]
    one_nod = strip.kept & (hurt[0] ^ hurt[1])
    neither = strip.kept & (night["core"].mean(axis=0) < 0.1)
    assert one_nod.sum() > 100 and neither.sum() > 1000
    assert _mad(ours[one_nod]) < 1.3 * _mad(ours[neither])
    assert abs(np.median(ours[one_nod & hurt[0]])) < 0.003
    assert abs(np.median(ours[one_nod & hurt[1]])) < 0.003
    cluster = np.abs(strip.wavelength - 10845.08) < 0.1
    assert np.abs(warp[cluster]).max() > 0.05 and np.abs(ours[cluster]).max() < 0.02


# --- step files and plot ---------------------------------------------------------


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_files_and_plot(case):
    """Every order of the object frame, and of the sky frame at the star's position."""
    for frame, (obj, _) in enumerate(case.pairs, start=1):
        spectra = {"s8": {}, "sky_s8": {}}
        for order in case.orders:
            strip = _strip(case, frame, order)
            sky = replace(_strip(case, frame, order, sky_frame=True), center=strip.center)
            star, light, clean = strip.extract(), sky.extract(), sky.clean
            # the sky in the window of the star: 0.3 % less than its plain sum to 2.5 % more
            assert abs(np.median(light[0][clean] / sky.sum[clean]) - 1) < 0.03, order
            rows = _map(case.calibration_dir, order).v.size
            spectra["s8"][order], spectra["sky_s8"][order] = ([a[:rows] for a in s] for s in (star, light))
        for label, orders in spectra.items():
            arrays = {k: {m: s[i] for m, s in orders.items()} for i, k in enumerate(("flux", "var", "mask"))}
            write_step(case.outdir, obj, label, **arrays)
    _plot(case, 1)


def _plot(case, frame):
    """The plain sum before, the optimal extraction after, and their ratio."""
    vp = cases.vplot()
    strip = _he_strip(case, frame)
    kept, clean = strip.kept, strip.clean
    wavelength = strip.wavelength[kept]
    x = np.arange(strip.flux.shape[1])
    # the plain sum takes the filled pixels as they are: that is what the step no longer does
    before = _plain_sum(strip.flux, strip.star - HALF_WIDTH, strip.star + HALF_WIDTH)
    after = strip.extract()[0]
    ratio = _over(after, before)
    masked = (strip.mask & (np.abs(x - strip.star[:, None]) < 4)).any(axis=1)[kept]
    sky = replace(_strip(case, frame, strip.order, sky_frame=True), center=strip.center).sum
    line = (sky - _smooth(sky, 2 * strip.rows(50) - 1, kept) > 0.2 * np.median(after[clean]))[kept]

    fig, (top, bottom) = vp.figure(nrows=2, sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    top.plot(wavelength, before[kept] / 1e3, color=vp.BEFORE, lw=2.6, solid_capstyle="round",
             label="before: plain sum of the strip, ±12 px")  # fmt: skip
    top.plot(wavelength, after[kept] / 1e3, color=vp.V2, lw=0.8, label="after: v2 optimal extraction")
    low, high = np.percentile(np.concatenate([before[clean], after[clean]]) / 1e3, [0.1, 99.9])
    top.set_ylim(low - 0.08 * (high - low), high + 0.16 * (high - low))
    top.set_ylabel("flux [1000 ADU]")
    top.set_title(f"extracted spectrum, order m{strip.order}", loc="left")
    top.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, borderaxespad=0.2)

    # row by row for a bright star, in bands of 0.75 A where the noise of a row hides the rest
    n, title = 1, "after / before"
    if _mad((ratio / _smooth(ratio, 51, clean))[clean]) > 0.002:
        n, title = round(0.75 / np.abs(np.diff(wavelength)).mean()), "after / before, in 0.75 Å bands"
    rows = np.arange(wavelength.size // n * n).reshape(-1, n)
    bands = _over(after[kept][rows].sum(axis=1), before[kept][rows].sum(axis=1))
    bands = 100 * (bands / np.median(bands) - 1)
    limit = max(1.0, np.ceil(4 * _mad(bands)))
    bottom.plot(wavelength[rows].mean(axis=1), bands, color=vp.V2, lw=1.0, marker="o", ms=2.6 if n > 1 else 0)
    for rug, height, colour, label in ((masked, -0.93, vp.FLAG, "masked pixel on the star"),
                                       (line, -0.80, vp.INK2, "bright sky line")):  # fmt: skip
        bottom.plot(wavelength[rug], np.full(rug.sum(), height * limit), ls="none", marker="|",
                    ms=5, mew=0.8, color=colour, label=label)  # fmt: skip
    bottom.set_title(title, loc="left")
    bottom.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, borderaxespad=0.1)
    bottom.axhline(0, color=vp.INK2, lw=0.6)
    bottom.set_ylim(-limit, limit)
    bottom.set_ylabel("about its median [%]")
    bottom.set_xlabel("vacuum wavelength [Å]")
    top.set_xlim(wavelength.min(), wavelength.max())
    if case.mode != "HIRES-J":
        for ax in (top, bottom):
            ax.axvline(HE, color=vp.INK2, lw=0.8, ls=":")
        top.annotate("He I 10833.3", (HE, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -3),
                     textcoords="offset points", fontsize=8, color=vp.INK2, ha="left", va="top")  # fmt: skip
    obj, sky = case.pairs[frame - 1]
    label = f"NO{frame} ({obj} − {sky})"  # noqa: RUF001
    what = f"Order m{strip.order}: the same strip summed plainly (before) and optimally extracted (after)"
    stat = f"median v2 / WARP box = {np.median(_over(after, strip.warp)[clean]):.3f}"
    vp.header(fig, test=case.name, frame=label, step="s8", name="optimal_extraction", what=what, stat=stat)
    vp.save(fig, cases.PLOTS, test=case.name, step="s8")
