"""Step six, ``rectification``, against WARP and decanter v1.1.1.

The step reads an image through a map. Calibration step five makes that map. These
tests take one from the WARP calibration instead, so that the strips can be compared
with the references: its fitcoords surface, inverted exactly, on WARP's own rows, in the
80 detector columns around the trace of the order. WARP and v1.1.1 (the same to the bit)
use that surface and the same cubic spline, so the tests are of four kinds:

* **Same coordinates, same strip.** Read at the coordinates IRAF works out for itself,
  the v2 strip is the reference strip to 1e-6 of the star.
* **Exact coordinates, known difference.** IRAF inverts its surface on a coarse grid
  and reads the image 0.008 rows off on average. Without that error the spectra move by
  0.02 strip rows and change by a few parts in ten thousand in bins of 1 A.
* **Known answers.** Blobs, noise and bad pixels put in by hand come out where the
  surface says, with the error bar and the mask they should have; a star keeps its flux.
* **Planted faults.** A map that is off by a fiftieth of a pixel, or whose tilt is wrong
  by a twentieth of a percent, fails the same checks.

Passing says that the image is read where the map says. It does not say that the map is
right: this one is WARP's, and with it comes WARP's wavelength difference between the
two nod positions, a wave of 200 to 340 m/s along the He I order that v2 changes by
less than 10 m/s. Taking it out is the work of calibration step five.
"""

from functools import cache, cached_property, lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from numpy.polynomial import chebyshev, legendre
from scipy import ndimage
from scipy.interpolate import CubicSpline

from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.v2 import bad_pixels, rectification
from decanter.v2.io import read_image, write_step
from decanter.v2.s6_rectification import LAGS, REACH
from tests.v2 import cases, v111
from tests.v2.cases import FRAME_IDS, FRAMES, SOURCES
from tests.v2.test_c5_rectification_map import _gaussian
from tests.v2.test_s5_bad_pixels import _hide
from tests.v2.test_s5_bad_pixels import _inputs as _step_four
from tests.v2.test_s5_bad_pixels import _sky_inputs as _sky_step_four

# decanter v1.1.1, the reference these tests compare with
_comp_dy = v111.module("api")._comp_dy
iraf_transform = v111.module("rectify.iraf_transform")
_cut_limits = v111.module("rectify.transform")._cut_limits
gsurfit = v111.module("utils.gsurfit_exact")
GsSurface, gs_vector = gsurfit.GsSurface, gsurfit.gs_vector

SCIENCE = [pytest.param(case, id=name) for name, case in cases.SCIENCE.items()]
BRIGHT = cases.DEVELOPMENT["Y4"]  # 40,000 to 80,000 counts per row on the star
BRIGHT_FRAMES = (1, 2, 135, 136, 137, 138, 271, 272)  # both nods, start to end of the night
#: The He I order, where the mode has it. HIRES-J is not at the 143 of ``cases.HE_ORDER``: there one
#: filled pixel under star A holds a third of the variance of its rows, too much for ``corr``.
MIDDLE = {"HIRES-Y": 163, "HIRES-J": 142, "WIDE": 52}
SKY_LINE = {"HIRES-Y": 1073.4, "HIRES-J": 1238.0, "WIDE": 707.0}  # v of a sky line in that order
HALF = 40  # detector columns kept on each side of the trace
NODS = {"A": -19, "B": 15}  # where the star sits along the slit, in pixels from the trace


# --- the map: WARP's calibration, inverted exactly -----------------------------------


class Map:
    """One order of a WARP calibration as a rectification map, worked out when it is asked for."""

    def __init__(self, v, path, cut, surface):
        self.v = v  # wavelength coordinate of each strip row: its detector row on the trace
        self.path = path  # detector column of the trace on each strip row
        self.cut = cut  # detector column where WARP's strip begins
        self.surface = surface  # WARP's fitcoords surface v(x, y); v, x and y count from 1

    def rows(self, first, last):
        """The part of the map with ``first < v < last``."""
        keep = (self.v > first) & (self.v < last)
        return Map(self.v[keep], self.path[keep], self.cut, self.surface)

    @cached_property
    def x(self):
        """Detector column of each strip pixel, ``[row, column]``."""
        return np.round(self.path).astype(int)[:, None] + np.arange(-HALF, HALF)

    @cached_property
    def y(self):
        """Its detector row."""
        return _invert(self.surface, self.x + 1.0 - self.cut, self.v[:, None]) - 1

    @cached_property
    def trace(self):
        """Strip column of the trace on each row."""
        return self.path - self.x[:, 0]

    @cached_property
    def height(self):
        """Detector rows from one strip row to the next, at each pixel."""
        x, y = self.x + 1.0 - self.cut, np.clip(self.y + 1, 1, 2048)
        return (self.v[1] - self.v[0]) / _surface(self.surface)[1](x, y)


def _surface(surface):
    """``v(x, y)`` of a fitcoords surface, with ``x`` in WARP's cut, and its slope along ``y``."""
    value, derivative = {
        1: (chebyshev.chebval, chebyshev.chebder),
        2: (legendre.legval, legendre.legder),
    }[surface.stype]
    level, tilt = np.reshape(surface.coeff, (surface.yorder, 2)).T

    def evaluate(x, y, level=level, tilt=tilt):
        x = (2 * x - surface.xmax - surface.xmin) / (surface.xmax - surface.xmin)
        y = (2 * y - surface.ymax - surface.ymin) / (surface.ymax - surface.ymin)
        return value(y, level) + x * value(y, tilt)

    per_row = 2 / (surface.ymax - surface.ymin)
    return evaluate, lambda x, y: per_row * evaluate(x, y, derivative(level), derivative(tilt))


def _invert(surface, x, v):
    """The detector row where column ``x`` meets wavelength coordinate ``v``, by Newton's method.

    Past the edge of the detector the surface goes on as a straight line.
    """
    value, slope = _surface(surface)
    y = v + 0.0 * x
    for _ in range(6):
        on = np.clip(y, 1, 2048)
        y = on + (v - value(x, on)) / slope(x, on)
    return y


@cache
def _calibration(path):
    """The calibration set, its orders and the row spacing of its strips."""
    calibration = Calibration.from_dir(cases.need(path))
    return calibration, ApertureSet.load(calibration.apdb_multihole), _comp_dy(calibration.comp)


def _surface_file(path, order):
    calibration = _calibration(path)[0]
    return calibration.fc_dir / f"fc{calibration.fc_refname}_{order}"


@lru_cache(maxsize=80)
def _map(path, order):
    calibration, orders, spacing = _calibration(path)
    surface = GsSurface.from_fc_file(_surface_file(path, order))
    grid = iraf_transform._setup_head(surface, spacing)
    v = float(grid.v1) + float(grid.dv) * np.arange(grid.nv)
    aperture = ApertureSet.load(calibration.ref_trans_apdbs[order], array_length=grid.nv)
    trace = np.interp(np.clip(v, 1, 2048), v, aperture.apertures[order].trace_x)
    cut = _cut_limits(orders.apertures[order], 2048)[0] - 1
    return Map(v, trace - 1 + cut, cut, surface)


def _middle(case):
    return _map(case.calibration_dir, MIDDLE[case.mode])


# --- images, strips and spectra ------------------------------------------------------

_jitted = jax.jit(rectification)


def _run(flux, m, var=None, mask=None, y=None, max_filled=0.2):
    """One order through the step: flux, var, mask and corr as numpy arrays."""
    var = np.ones(flux.shape) if var is None else var
    mask = np.zeros(flux.shape, bool) if mask is None else mask
    out = _jitted(flux, var, mask, {0: m.x}, {0: m.y if y is None else y}, max_filled)
    return tuple(np.asarray(part[0]) for part in out)


@lru_cache(maxsize=12)
def _image(case, frame, source="warp", sky=False):
    """The reference step-five image."""
    key = "sky_s5" if sky else "s5"
    return read_image(cases.need(case.product(key, source=source, frame=frame)))


@cache
def _low_flat(case):
    """The pixels step four masks. The reference strips hold values of up to 1e8 ADU there."""
    return ~(read_image(_calibration(case.calibration_dir)[0].flat) >= 0.05)


def _in_columns_of(m, strip):
    """A WARP strip in the columns of the map; NaN beyond WARP's cut."""
    column = m.x - m.cut
    inside = (column >= 0) & (column < strip.shape[1])
    column = np.clip(column, 0, strip.shape[1] - 1)
    return np.where(inside, np.take_along_axis(strip, column, 1), np.nan)


def _reference(case, frame, order, source="warp", sky=False):
    """The reference strip. The bright night keeps none: v1.1.1 makes it from WARP's own image."""
    m = _map(case.calibration_dir, order)
    if case is BRIGHT:
        plan = _iraf_plan(case, order)
        cut = np.ascontiguousarray(_image(case, frame)[:, m.cut : m.cut + plan.nu], np.float32)
        return _in_columns_of(m, iraf_transform.tr_transform(cut, plan).astype(float))
    key = "sky_s6" if sky else "s6"
    path = case.product(key, source=source, frame=frame, order=order)
    return _in_columns_of(m, read_image(cases.need(path)))


def _iraf_plan(case, order):
    path = case.calibration_dir
    return iraf_transform.get_plan(_surface_file(path, order), _calibration(path)[2])


def _star(strip, m):
    """Whole pixels from the trace to the star: the peak of the median slit profile."""
    rows = (m.v > 500) & (m.v < 1500)
    return int(np.argmax(np.nanmedian(strip[rows, HALF - 27 : HALF + 28], axis=0))) - 27


def _across(strip, m, offset):
    """The 8 pixels on each side of the star, on every row."""
    centre = np.round(m.trace + offset).astype(int)[:, None]
    return np.take_along_axis(strip, centre + np.arange(-8, 9), 1)


def _shift(new, old, use):
    """Rows by which the features of ``new`` lie above those of ``old``, by least squares."""
    row = np.arange(old.size)
    slope = CubicSpline(row, old)(row, 1)
    return -np.sum((slope * (new - old))[use]) / np.sum(slope[use] ** 2)


def _bins(new, old, use, m):
    """``new / old - 1`` in bins of 16 detector rows along the trace (1.1 A at He I).

    Where a telluric band leaves no light, the change is given against the median level.
    """
    level = np.median(old[use])
    n = round(16 / (m.v[1] - m.v[0]))
    new, old, use = (a[: a.size // n * n].reshape(-1, n) for a in (new, old, use))
    whole = use.all(1)
    return ((new - old).mean(1) / np.maximum(old.mean(1), level))[whole]


def _compare(case, frame, order, fault=None):
    """Star spectra of the v2 strip and the reference strip of one frame.

    Returns the counts per row, the difference in bins, and the shift in rows. Both
    strips are read from the same image, filled pixels included; only the rows where the
    spline could see the low flat within 8 px of the star are left out.
    """
    m = _map(case.calibration_dir, order)
    y = m.y if fault is None else m.y + fault(m)
    image = _image(case, frame)
    strip, _, mask, _ = _run(image, m, mask=_low_flat(case), y=y, max_filled=1e-7)
    reference = _reference(case, frame, order)
    star = _star(reference, m)
    use = (m.v > 60) & (m.v < 1990) & ~_across(mask, m, star).any(1)
    new, old = (np.nan_to_num(_across(s, m, star).sum(1)) for s in (strip, reference))
    return np.median(old[use]), _bins(new, old, use, m), _shift(new, old, use)


def _inputs(case, frame, sky=False):
    """What v2 hands to step six: steps four and five run on the reference step-three image.

    The pair's sky frame is taken from the raw frame through steps one, four and five.
    """
    if sky:
        mask = read_image(cases.need(case.product("s2", frame=frame))) > 0
        image = _sky_step_four(case, frame, mask)
    else:
        image = _step_four(case, frame)
    return tuple(np.asarray(a) for a in bad_pixels(*image))


# --- same coordinates, same strip ----------------------------------------------------


def _bspline(u):
    """The cubic B-spline."""
    u = np.abs(u)
    return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.maximum(2 - u, 0) ** 3 / 6)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_at_the_references_own_coordinates_the_strip_is_theirs(case, frame, source):
    """Object and sky frame, first, middle and last order, over the whole slit.

    IRAF's coarse inversion also drifts along the slit, by up to 0.0028 px, which v2
    never does. That drift is put in by hand here: the image is turned into spline
    coefficients along the slit, v2 reads three neighbouring columns, and the B-spline
    joins them. Measured: 1e-8 of the star's peak in the median pixel, and everywhere
    within 7e-7 of the largest value the spline can see, the rounding of IRAF's 32-bit
    numbers (the end orders hold pixels of 1e8 ADU, where the flat is nearly zero).
    """
    for order in (case.orders[0], MIDDLE[case.mode], case.orders[-1]):
        m, plan = _map(case.calibration_dir, order), _iraf_plan(case, order)
        x, y = (
            _in_columns_of(
                m, iraf_transform._bilinear_lines(grid, plan.uout, plan.vout).astype(float)
            )
            for grid in (plan.xcoeff, plan.ycoeff)
        )  # counted from one, as IRAF does
        drift = x - 1 + m.cut - m.x
        assert np.nanmax(np.abs(drift)) < 0.003
        for sky in (False, True):
            image = _image(case, frame, source, sky)
            coefficients = ndimage.spline_filter1d(image, axis=1, mode="mirror")
            columns = {step: m.x + step for step in (-1, 0, 1)}
            rows = dict.fromkeys(columns, y - 1)
            no = np.zeros(image.shape, bool)
            flux, _, mask, _ = _jitted(coefficients, image, no, columns, rows)
            strip = sum(_bspline(drift - step) * np.asarray(flux[step]) for step in columns)
            reference = _reference(case, frame, order, source, sky)
            slit = np.abs(np.arange(2 * HALF) - m.trace[:, None]) < 30
            good = slit & ~np.asarray(mask[0]) & np.isfinite(reference)
            assert good.sum() > 90_000
            peak = np.median(reference[(m.v > 500) & (m.v < 1500), HALF + _star(reference, m)])
            largest = ndimage.maximum_filter(np.abs(np.nan_to_num(reference)), (61, 13))
            error = np.abs(strip - reference)[good]
            assert np.median(error) < 1e-7 * peak
            assert (error / np.maximum(peak, largest)[good]).max() < 1e-6


# --- exact coordinates, known difference ---------------------------------------------


def _limits(bins, counts):
    """Limits in bins of 1 A for 70,000 counts per row; a fainter star is allowed more."""
    faint = max(1.0, np.sqrt(7e4 / counts))
    return np.std(bins) < 2e-4 * faint and np.abs(bins).max() < 8e-4 * faint


def _shift_limits(shift, mode):
    """The limits on the shift, in strip rows."""
    return abs(shift) < 0.002 if mode == "WIDE" else -0.045 < shift < 0


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_every_order_gives_the_reference_spectrum(case, frame):
    """The star summed over +-8 px, v2 strip against reference strip.

    Measured in the worst order, scaled to 70,000 counts per row: 6e-5 rms and 3e-4 at most
    in bins of 1 A. The shift is -0.02 rows in the median HIRES order and -0.0008 in WIDE.
    """
    for order in case.orders:
        counts, bins, shift = _compare(case, frame, order)
        assert bins.size > 75 and _limits(bins, counts), order
        assert _shift_limits(shift, case.mode), order


def test_helium_region_is_the_same_in_every_frame():
    """v2 over reference in six bins of 1 A around He I, from frame to frame and nod to nod.

    A constant ratio divides out of a transit, a changing one does not. Measured: the bins
    change by 7e-5 within a nod and 1.4e-4 between them, their mean by 1e-5 and 3e-5.
    """
    m = _middle(BRIGHT)
    near = np.nonzero(m.v > 1040)[0][:192]
    ratio, mean, star = [], [], []
    for frame in BRIGHT_FRAMES:
        reference = _reference(BRIGHT, frame, 163)
        star.append(_star(reference, m))
        strips = _run(_image(BRIGHT, frame), m)[0], reference
        new, old = (_across(s, m, star[-1]).sum(1)[near].reshape(6, 32).sum(1) for s in strips)
        ratio.append(new / old)
        mean.append(new.sum() / old.sum())
    a = np.array(star) < 0
    for values, limit in ((np.array(ratio), 2.5e-4), (np.array(mean), 1e-4)):
        assert np.ptp(values[a], axis=0).max() < limit and np.ptp(values[~a], axis=0).max() < limit
        assert np.abs(values[a].mean(0) - values[~a].mean(0)).max() < limit


# --- known answers: position and flux ------------------------------------------------

CALIBRATIONS = [case.root / "set" for case in cases.CALIBRATION.values()]


def _blobs(m, rng):
    """Places for round blobs on the slit of one order: detector column and row of each."""
    y0 = np.arange(120, 1930, 70) + rng.uniform(-0.5, 0.5, 26)
    x0 = np.interp(y0 + 1, m.v, m.path) + np.resize([-15, 0, 15], 26)
    x0 += rng.uniform(-0.5, 0.5, 26)
    on = (x0 > 13) & (x0 < 2034)
    return x0[on], y0[on]


@pytest.mark.parametrize("path", CALIBRATIONS, ids=[case.mode for case in cases.CALIBRATION.values()])
def test_blobs_land_where_the_surface_says(path):
    """Round blobs at known detector pixels, in every order of one calibration set per mode.

    v1.1.1's own evaluator of the surface says at which wavelength coordinate each blob
    belongs, and checks the map itself. Measured in the worst of 23 sets, these three among
    them: 0.00014 px off on average and 0.00008 px from blob to blob (0.002 px is 4 m/s).
    """
    orders = [order for order in range(20, 200) if _surface_file(path, order).exists()]
    rng = np.random.default_rng(9)
    image, planted, xs, ys = np.zeros((2048, 2048)), [], [], []
    around = np.arange(-12, 13)
    for order in orders:
        m = _map(path, order)
        for x0, y0 in zip(*_blobs(m, rng), strict=True):
            column, row = round(x0) + around, round(y0) + around
            blob = np.exp(-((row[:, None] - y0) ** 2 + (column - x0) ** 2) / (2 * 1.6**2))
            image[np.ix_(row, column)] += blob
            v0 = gs_vector(m.surface, np.array([x0 + 1.0 - m.cut]), np.array([y0 + 1.0]))[0]
            v = v0 + 0.5 * np.arange(-36, 37)[:, None]
            x = column + 1.0 - m.cut + 0 * v
            y = _invert(m.surface, x, v)
            back = gs_vector(m.surface, x.ravel(), y.ravel()).reshape(x.shape)
            assert np.abs(back - v).max() < 1e-6
            planted.append((x0, v0, v, column, _surface(m.surface)[1](x, y)))
            xs.append(column + 0 * v)
            ys.append(y - 1)
    every = {0: np.concatenate(xs).astype(int)}, {0: np.concatenate(ys)}
    strips = np.asarray(_jitted(image, image, np.zeros(image.shape, bool), *every)[0][0])
    along, across = [], []
    strips = np.split(strips, len(planted))
    for strip, (x0, v0, v, column, slope) in zip(strips, planted, strict=True):
        light = strip / slope / (strip / slope).sum()  # the slope makes it light per unit of v
        along.append(((light * v).sum() - v0) / slope.mean())
        across.append((light * column).sum() - x0)
    assert len(orders) >= 20 and len(planted) > 24 * len(orders)
    assert abs(np.mean(along)) < 0.0005 and np.std(along) < 0.0005
    assert np.abs(across).max() < 0.0001


def _flux_ratio(strip, m, image, offset):
    """Light of the star in the strip over its light on the detector, along the order.

    In windows: whole within 8 px of the star along the slit, falling to nothing at
    14 px, and a Gaussian of 4 px in detector row. A strip pixel holds the light of
    ``height`` detector pixels.
    """
    row = np.arange(2048.0)
    star = np.interp(row + 1, m.v, m.path) + offset

    def window(distance):
        return 0.5 + 0.5 * np.cos(np.pi * np.clip((np.abs(distance) - 8) / 6, 0, 1))

    on_detector = (image * window(row - star[:, None])).sum(1)
    in_strip = (strip * m.height * window(m.x - np.interp(m.y, row, star))).ravel()
    y, ratio = m.y.ravel(), []
    for centre in np.arange(100.0, 1948, 8):
        near = np.abs(y - centre) < 24
        there = np.sum(in_strip[near] * np.exp(-((y[near] - centre) ** 2) / 32))
        ratio.append(there / np.sum(on_detector * np.exp(-((row - centre) ** 2) / 32)))
    return np.array(ratio)


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_flux_is_conserved_at_both_nods(case, frame):
    """The star and its negative image: the light in the strip is the light on the detector.

    Measured: to 1.4e-6 on average at either nod and 1.1e-5 rms along the order at worst.
    """
    m, image = _middle(case), _image(case, frame)
    strip = _run(image, m)[0]
    ratio = [_flux_ratio(strip, m, image, offset) - 1 for offset in NODS.values()]
    for r in ratio:
        assert abs(r.mean()) < 1e-4 and r.std() < 3e-4
        wave = np.abs(np.fft.rfft((r - r.mean()) * np.hanning(r.size))) / (r.size / 4)
        assert wave[3:].max() < 2e-4  # no ripple along the order
    assert abs(ratio[0].mean() - ratio[1].mean()) < 5e-5


# --- known answers: noise ------------------------------------------------------------


def _noise_response(m, sigma, lit=40):
    """What the noise of the image does to the strip, exactly: ``[lit, row, column]``.

    One detector row in ``lit`` is lit at a time, with the noise level of its pixels. A
    strip pixel never sees two of them, so the products of these strips add up to the
    variance and covariance of the strip.
    """
    row = np.arange(sigma.shape[0])[:, None]
    return np.stack([_run(np.where(row % lit == k, sigma, 0.0), m)[0] for k in range(lit)])


@pytest.mark.parametrize("case", SCIENCE)
def test_variance_and_row_correlation_are_exact(case):
    """On the real variance of the object frame, in 350 detector rows around the middle.

    ``var`` is the variance of each pixel to rounding. ``corr`` stands for all pixels of a
    row, so it is judged where it is used, in the error bar of a sum over the star and over
    eight rows: right to 0.3 % on average and 2 % at worst. Without ``corr`` that error bar
    would be 35 % too small in HIRES and 8 % in WIDE.
    """
    m = _middle(case).rows(900, 1250)
    _, var, _ = _inputs(case, 1)
    _, out_var, _, corr = _run(var, m, var)
    response = _noise_response(m, np.sqrt(var))
    assert np.allclose(out_var, (response**2).sum(0), rtol=1e-9)

    # the noise of a sum over the star and over eight rows, detector column by detector column
    rows, star = out_var.shape[0] // 8 * 8, np.abs(np.arange(2 * HALF) - HALF - NODS["A"]) <= 12
    column = (m.x - m.x.min())[:rows, star]
    total = np.zeros((response.shape[0], rows // 8, column.max() + 1))
    np.add.at(total, (slice(None), np.arange(rows)[:, None] // 8, column), response[:, :rows, star])
    exact = (total**2).sum((0, 2))
    one = out_var[:rows, star].sum(1)
    given = one.copy()
    for k in range(1, LAGS):
        pairs = np.nonzero(np.arange(rows) % 8 < 8 - k)[0]
        given[pairs] += 2 * corr[k - 1, pairs] * np.sqrt(one[pairs] * one[pairs + k])
    given, alone = given.reshape(-1, 8).sum(1), one.reshape(-1, 8).sum(1)
    assert np.abs(given / exact - 1).max() < 0.05 and abs(np.mean(given / exact) - 1) < 0.01
    assert np.mean(alone / exact) < (0.5 if case.mode != "WIDE" else 0.9)


# --- known answers: masks, edges and the slit axis -----------------------------------


@pytest.mark.parametrize("case", SCIENCE)
def test_a_filled_pixel_masks_the_strip_pixels_it_makes_up(case):
    """One filled pixel of 10,000 ADU in every detector column.

    Every strip pixel that takes more than a fifth of it is masked, and no other: those within
    0.8 detector rows. The others take 0.14 of it or less, and beyond 5 rows a thousandth.
    """
    m = _middle(case).rows(900, 1250)
    column = np.arange(m.x.min() + 2, m.x.max() - 2)
    at = np.interp(column, [m.x.min(), m.x.max()], [np.median(m.y[:, 0]), np.median(m.y[:, -1])])
    row = np.round(at + np.random.default_rng(4).uniform(-40, 40, column.size)).astype(int)
    image, mask = np.zeros((2048, 2048)), np.zeros((2048, 2048), bool)
    image[row, column], mask[row, column] = 1e4, True
    strip, _, out_mask, _ = _run(image, m, mask=mask)
    taken = np.abs(strip) / 1e4
    assert np.array_equal(out_mask, taken > 0.2) and out_mask.sum() > 100
    away = np.abs(m.y - row[np.clip(m.x - column[0], 0, column.size - 1)])
    away[(m.x < column[0]) | (m.x > column[-1])] = np.inf
    assert 0.75 < away[out_mask].max() < 0.82 and away[~out_mask].min() > 0.78
    assert taken[~out_mask & (away > 1)].max() < 0.14 and taken[away > 5].max() < 1e-3


@pytest.mark.parametrize("run", [1, 5])
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_beside_a_filled_pixel_the_strip_is_a_measurement(case, frame, run):
    """Good pixels of the star are hidden, alone or five in a row, and filled by step five.

    The strip pixels beside them that stay unmasked take 3 to 20 % of their weight from the fill.
    They change by a fraction of their noise and without a preferred sign. Measured, in units of
    the noise: rms 0.18 to 0.19 beside a single pixel and 0.22 to 0.24 beside five, 1.9 at most,
    mean 0.003 or less.
    """
    flux, var, mask = _step_four(case, frame)
    hidden = _hide(case, mask, run=run, n=6000)
    images = [
        tuple(np.asarray(a) for a in bad_pixels(flux, var, bad)) for bad in (mask, mask | hidden)
    ]
    changes = []
    for order in case.orders[2:-2:3]:
        m = _map(case.calibration_dir, order)
        (old, old_var, _, _), (new, _, new_mask, _) = (_run(f, m, v, bad) for f, v, bad in images)
        beside = ~new_mask & (np.abs(_run(1.0 * hidden, m)[0]) > 0.03)
        changes.append((new - old)[beside] / np.sqrt(old_var[beside]))
    change = np.concatenate(changes)
    assert change.size > 2000
    assert np.sqrt(np.mean(change**2)) < 0.3
    assert abs(change.mean()) < 0.01 and np.abs(change).max() < 3


def test_the_error_bar_counts_the_filled_part():
    """An even image with known noise and one bad pixel in a hundred, filled by step five.

    The variance of a strip pixel that takes 5 to 20 % of its weight from a filled pixel covers
    its error. The fill shares its noise with the pixels above and below, which the variance does
    not know, so the error bar is 5 % too wide there (chi-square 0.90 to 0.97) and not too narrow.
    """
    rng = np.random.default_rng(8)
    y = {1: np.arange(40.0, 980.0)[:, None] + rng.random(300)}
    x = {1: np.tile(np.arange(300), (940, 1))}
    even, reads = [], []
    for _ in range(4):
        image, bad = 1000 + 20 * rng.standard_normal((1024, 300)), rng.random((1024, 300)) < 0.01
        filled = bad_pixels(image, np.full(image.shape, 400.0), bad)
        strip, var, mask, _ = (np.asarray(part[1]) for part in rectification(*filled, x, y))
        share = np.abs(rectification(1.0 * bad, 0.0 * image, 0 * bad, x, y)[0][1])
        chi2 = (strip - 1000) ** 2 / np.where(mask, np.inf, var)
        even.append(chi2[~mask & (share < 1e-3)])
        reads.append(chi2[~mask & (share > 0.05)])
    even, reads = np.concatenate(even), np.concatenate(reads)
    assert reads.size > 10_000
    assert 0.98 < even.mean() < 1.02
    assert 0.88 < reads.mean() < 1.0


@pytest.mark.parametrize("case", SCIENCE)
def test_nothing_unmasked_has_seen_the_edge_of_the_detector(case):
    """First and last two detector rows set to a million, in the first, middle and last order."""
    for order in (case.orders[0], MIDDLE[case.mode], case.orders[-1]):
        m, image = _map(case.calibration_dir, order), _image(case, 1)
        strip, var, mask, _ = _run(image, m)
        loud = image.copy()
        loud[[0, 1, -2, -1]] = 1e6
        assert np.abs(_run(loud, m)[0] - strip)[~mask].max() < 1e-7 * 1e6
        # v1.1.1's evaluator says which strip pixels are off the detector
        column = (m.x + 1.0 - m.cut).ravel()
        first, last = (gs_vector(m.surface, column, np.full(column.size, y)) for y in (1.0, 2048.0))
        v = np.repeat(m.v, 2 * HALF)
        off = ((v < first) | (v > last)).reshape(m.x.shape) | (m.x < 0) | (m.x > 2047)
        assert off.sum() > 5000
        assert not strip[mask].any() and not var[mask].any()
        # and nothing is lost beyond the 14 rows the spline reads on each side
        assert np.array_equal(~mask, ~off & (m.y >= 13) & (m.y < 2034))


@pytest.mark.parametrize("case", SCIENCE)
def test_a_strip_column_is_one_detector_column(case):
    """Nothing is resampled along the slit, so a star keeps its profile and a wave of the
    sub-pixel phase cannot appear in the profile-weighted flux."""
    m = _middle(case)
    column = np.random.default_rng(2).uniform(1, 2, 2048)
    image = np.tile(column, (2048, 1))
    strip, _, mask, _ = _run(image, m)
    assert np.allclose(strip[~mask], column[m.x][~mask], rtol=1e-6)
    here = int(np.median(m.x))
    image[:, here] += np.random.default_rng(3).normal(size=2048)
    assert np.array_equal(_run(image, m)[0] != strip, (m.x == here) & ~mask)


# --- planted faults ------------------------------------------------------------------

FAULTS = {
    "0.02 px along the dispersion": lambda m: 0.02,
    "tilt off by 0.05 %": lambda m: 5e-4 * np.gradient(m.y, axis=1) * (m.x - m.path[:, None]),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_wrong_map_fails(fault):
    """The limits on the shift have teeth: 0.02 px is 38 m/s."""
    shifts = [_compare(BRIGHT, frame, 163, fault=FAULTS[fault])[2] for frame in (136, 135)]
    assert not all(_shift_limits(shift, BRIGHT.mode) for shift in shifts)


# --- JAX -----------------------------------------------------------------------------


def _small():
    rng = np.random.default_rng(6)
    flux, var = rng.normal(100, 10, (90, 14)), rng.uniform(1, 2, (90, 14))
    mask = rng.random((90, 14)) < 0.02
    x = np.arange(3, 11)
    long, short = np.linspace(-4, 95, 70)[:, None], np.linspace(20, 60, 50)[:, None]
    y = {5: long + 0.6 * (x - 7), 6: short + 0.4 * x}
    return flux, var, mask, {5: np.tile(x, (70, 1)), 6: np.tile(x + 2, (50, 1))}, y


def test_runs_under_jit_grad_and_vmap():
    flux, var, mask, x, y = _small()
    plain = rectification(flux, var, mask, x, y)
    jitted = jax.jit(rectification)(flux, var, mask, x, y)
    for a, b in zip(plain, jitted, strict=True):
        assert sorted(a) == [5, 6]
        assert all(np.allclose(a[order], b[order], rtol=1e-12, atol=1e-12) for order in a)
    assert [part[5].dtype for part in plain] == [jnp.float64, jnp.float64, jnp.bool_, jnp.float64]
    assert [part[5].shape for part in plain] == [(70, 8), (70, 8), (70, 8), (LAGS, 70)]

    # the weights of every pixel on the detector add up to one, and to nothing off it
    slope = jax.grad(lambda f: rectification(f, var, mask, x, y)[0][5].sum())(jnp.asarray(flux))
    inside = (y[5] >= REACH - 1) & (y[5] < 90 - REACH)
    assert np.isfinite(slope).all() and np.isclose(slope.sum(), inside.sum(), rtol=1e-7)

    # the strip follows a small move of the map
    def pixel(move):
        return rectification(flux, var, mask, x, {5: y[5] + move})[0][5][30, 3]

    assert np.isclose(jax.grad(pixel)(0.0), (pixel(1e-5) - pixel(-1e-5)) / 2e-5, rtol=1e-6)

    pair = jax.vmap(rectification, in_axes=(0, 0, 0, None, None))(
        np.stack([flux, 2 * flux]), np.stack([var, 4 * var]), np.stack([mask, mask]), x, y
    )
    assert np.allclose(pair[0][6][1], 2 * plain[0][6]) and np.allclose(
        pair[1][6][1], 4 * plain[1][6]
    )
    assert np.array_equal(pair[2][6][0], plain[2][6]) and np.array_equal(pair[3][6][0], plain[3][6])


def test_rows_the_map_leaves_out_are_masked():
    flux, var, mask, x, y = _small()
    y[6][7] = np.nan
    strip, strip_var, strip_mask = (a[6] for a in rectification(flux, var, mask, x, y)[:3])
    assert strip_mask[7].all() and not strip[7].any() and not strip_var[7].any()
    assert np.isfinite(strip).all() and np.isfinite(strip_var).all()
    slope = jax.grad(lambda f: rectification(f, var, mask, x, y)[0][6].sum())(jnp.asarray(flux))
    assert np.isfinite(slope).all()


# --- step files and plot ---------------------------------------------------------


@pytest.mark.parametrize("case", SCIENCE)
def test_step_files_and_plot(case):
    """Object and sky frame of every pair, all orders, as v2 hands them to step six.

    The files also hold the strip column of the trace on each row and the wavelength
    coordinate ``v`` of the row, which the step-seven test reads. The rows are those of
    WARP's strips and of its ``s8_full`` spectra.
    """
    maps = {order: _map(case.calibration_dir, order) for order in case.orders}
    for frame, (obj, _) in enumerate(case.pairs, start=1):
        for label, sky in (("s6", False), ("sky_s6", True)):
            image = _inputs(case, frame, sky)
            strips = {order: _run(image[0], m, *image[1:]) for order, m in maps.items()}
            parts = {
                name: {order: strip[i] for order, strip in strips.items()}
                for i, name in enumerate(("flux", "var", "mask", "corr"))
            }
            parts["trace"] = {order: m.trace for order, m in maps.items()}
            parts["v"] = {order: m.v for order, m in maps.items()}
            write_step(case.outdir, obj, label, **parts)
            middle = MIDDLE[case.mode]
            good = ~strips[middle][2]
            slit = np.abs(np.arange(2 * HALF) - maps[middle].trace[:, None]) < 25
            on = (maps[middle].v > 60) & (maps[middle].v < 1990)
            assert good[on[:, None] & slit].mean() > 0.85  # the grown mask leaves the slit usable
            assert np.all(strips[middle][1][good] > 0) and np.isfinite(strips[middle][0]).all()
            if frame == 1 and sky:
                _plot(case, image, *strips[middle][:3])


def _line_centres(strip, mask, m, line, star):
    """Where a sky line sits in each slit column, in detector rows from ``line``: a Gaussian fit."""
    near = np.abs(m.v - line) < 5
    columns = np.arange(HALF - 26, HALF + 26)
    columns = columns[(np.abs(columns - HALF - star) >= 9) & ~mask[near][:, columns].any(0)]
    centre = _gaussian(m.v[near] - line, strip[near][:, columns].T, np.zeros(columns.size))[0]
    fitted = np.isfinite(centre)
    return (columns - np.median(m.trace[near]))[fitted], centre[fitted]


def _plot(case, image, strip, _, mask):
    """One order before and after, and where a sky line sits along the slit in v2 and WARP."""
    vp = cases.vplot()
    order, line = MIDDLE[case.mode], SKY_LINE[case.mode]
    helium = case.mode == "HIRES-Y"
    m, middle = _middle(case), 1088.0 if helium else line
    on = np.abs(m.v - middle) <= 150
    star = _star(strip, m)

    fig, (before, after, left_over) = vp.figure(
        ncols=3, gridspec_kw={"width_ratios": [1, 0.8, 1.25]}
    )
    first, last = round(m.path[on].min()) - 32, round(m.path[on].max()) + 32
    y0, y1 = int(middle - 151), int(middle + 150)
    detector = np.where(image[2], np.nan, image[0])[y0 : y1 + 1, first : last + 1]
    rectified = np.where(mask, np.nan, strip)[on][:, HALF - 32 : HALF + 33]
    faint = detector[detector < np.nanpercentile(detector, 80)]
    level, spread = np.nanmedian(faint), 1.4826 * np.nanmedian(np.abs(faint - np.nanmedian(faint)))
    look = dict(vmin=level - 2 * spread, vmax=level + 14 * spread, colorbar=False)
    vp.image(before, detector, extent=(first - 0.5, last + 0.5, y0 + 0.5, y1 + 1.5),
             title="before: the order on the detector", ylabel="detector row [pixel]", **look)  # fmt: skip
    shown = vp.image(after, rectified, extent=(-32.5, 32.5, m.v[on][0], m.v[on][-1]),
                     title="after: rectified", xlabel="position along slit [pixel]",
                     ylabel="wavelength, as the row on the trace [pixel]", **look)  # fmt: skip
    bar = fig.colorbar(shown, ax=[before, after], pad=0.02, shrink=0.9)
    bar.outline.set_visible(False)
    bar.set_label("counts / flat [ADU], same scale")

    # where one sky line sits after the step, in every slit column
    ends = np.array([-28, 28])
    centres = {"WARP": _line_centres(_reference(case, 1, order, sky=True), mask, m, line, star),
               "v2": _line_centres(strip, mask, m, line, star)}  # fmt: skip
    line_fit = {name: np.polyfit(*points, 1) for name, points in centres.items()}
    zero = line_fit["v2"][1]
    for name, colour, size in (("WARP", vp.WARP, 6.5), ("v2", vp.V2, 3.5)):
        slit, centre = centres[name]
        left_over.plot(slit, centre - zero, "o", ms=size, color=colour, label=name)
        left_over.plot(ends, np.polyval(line_fit[name], ends) - zero, color=colour, lw=1.2)
    row = np.argmin(np.abs(m.v - line))
    tilt = (m.y[row, -1] - m.y[row, 0]) / (2 * HALF - 1)  # detector rows per slit pixel, before
    left_over.plot(ends, 0.01 * tilt * ends, ":", color=vp.INK2, lw=1.1, label="a 1 % tilt error")
    left_over.set(xlim=(-30, 30), ylim=(-0.5, 0.5), xlabel="position along slit [pixel]",
                  ylabel="line centre after the step [detector pixel]")  # fmt: skip
    name = "OH 10834.3 Å sky line" if helium else f"sky line at row {line:.0f}"
    left_over.set_title(f"after: {name}", loc="left")
    left_over.legend(loc="lower right")

    header = fits.getheader(case.product("s9", order=order))
    metres = 299792458 * header["CDELT1"] / header["CRVAL1"] / (m.v[1] - m.v[0])  # per row, per s
    offset = (line_fit["v2"][0] - line_fit["WARP"][0]) * (NODS["B"] - NODS["A"]) * metres
    what = f"Sky frame, order m{order}" + (" around He I" if helium else "")
    vp.header(fig, test=case.name, frame=f"NO1 (sky frame {case.pairs[0][1]})", step="s6", name="rectification",
              what=what + ": the tilted lines become level; blank = masked",
              stat=f"tilt v2 − WARP: {offset:+.0f} m/s between nods".replace("-", "−"))  # noqa: RUF001  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="s6")
