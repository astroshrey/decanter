"""The error bars of sums of rows: ``error_of_sum`` and the noise that rows share, ``shared_noise``.

* On made-up noise with a known correlation the error is the scatter.
* The numbers in ``decanter/v2/noise.py`` are the detector's: noise in which neighbouring pixels are
  coupled as the lamp shows it, and an offset of whole detector rows, go through steps six and
  eight, and the spectrum's rows share what the numbers say.
* On real nights in the three modes the scatter between exposures is the error bar, for single
  rows and for sums. Taken as independent, sums of 16 rows have error bars that are too small.
  With the covariance matrix the difference of two exposures has a chi squared of one per row.
"""

import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.ndimage import convolve

from decanter import v2
from decanter.v2 import noise
from tests.v2 import cases

#: What the spline of step six makes two rows share, one, two, three ... rows apart (HIRES).
SPLINE = np.array([0.206, -0.111, 0.043, -0.013, 0.005, -0.001, 0.0, 0.0])
NIGHTS = {
    # orders without strong telluric lines, and eight exposures one after the other
    "Y3": (range(163, 178), slice(10, 18)),
    "J1": ((136, 137, 138, 139, 140, 141, 142, 143, 150, 151), slice(20, 28)),
    "W1": ((46, 47, 48, 49, 50, 51, 52, 56, 57), slice(80, 88)),
}


def _draws(var, corr, count, seed=0):
    """Noise with these variances and this correlation of neighbours, ``[count, row]``."""
    rows = np.arange(var.size)
    apart = np.abs(rows[:, None] - rows)
    covariance = np.concatenate([[1.0], corr, [0.0]])[np.minimum(apart, len(corr) + 1)]
    values, vectors = np.linalg.eigh(covariance * np.sqrt(var[:, None] * var))
    assert values.min() > -1e-9 * values.max()
    white = np.random.default_rng(seed).normal(size=(count, var.size))
    with np.errstate(all="ignore"):  # false warnings of Apple's Accelerate library
        return (white * np.sqrt(np.maximum(values, 0))) @ vectors.T


def _model(level, count=400, sampling=1.0):
    """``shared_noise`` for a spectrum of this level, ADU per row, with the noise of a real one."""
    flux = level * (1 + 0.2 * np.sin(np.arange(count) / 60))
    var = flux / 1.5 + 400
    corr = np.repeat(SPLINE[:, None], count, axis=1)
    return flux, var, *v2.shared_noise(flux, var, np.zeros(count, bool), corr, sampling)


# --- the error of a sum -------------------------------------------------------------------


def test_the_error_of_a_sum_is_the_scatter_of_the_sum():
    _, _, var, corr = _model(5000.0)
    var, corr, rows = np.asarray(var), np.asarray(corr), np.arange(400)
    draws = _draws(var, corr, 20_000)
    band = (rows > 150) & (rows < 171)
    for weight in (
        rows == 7,
        1.0,
        band / band.sum(),
        np.exp(-(((rows - 200) / 4.0) ** 2) / 2),
        rows - 200.0,
    ):
        scatter = np.std((weight * draws).sum(axis=1))
        assert scatter == pytest.approx(float(v2.error_of_sum(var, corr, 0, weight)), rel=0.02)


def test_a_night_at_once():
    """One error for each frame, and rows without weight do not count."""
    var = np.random.default_rng(0).uniform(1, 2, size=(3, 50))
    corr = np.array([[0.3, 0.1], [0.0, 0.0], [0.2, 0.0]])
    weight = np.random.default_rng(1).integers(0, 2, size=(3, 50))
    together = v2.error_of_sum(var, corr, 0, weight)
    assert together.shape == (3,)
    for one, v, c, w in zip(together, var, corr, weight, strict=True):
        assert one == pytest.approx(float(v2.error_of_sum(v, c, 0, w)))
    assert together[1] == pytest.approx(np.sqrt(var[1][weight[1] == 1].sum()))
    assert v2.error_of_sum(var[0, :1], corr[0], 0, 1) == pytest.approx(np.sqrt(var[0, 0]))
    as_in_a_file = v2.error_of_sum(var.astype(">f4"), corr.astype(">f4"), 0, weight.astype(">i2"))
    assert np.allclose(as_in_a_file, together, rtol=1e-5)
    slope = jax.grad(lambda v: v2.error_of_sum(v, corr[0], 0, 1))(jnp.asarray(var[0]))
    assert np.isfinite(slope).all() and (slope > 0).all()


# --- the covariance of the rows ------------------------------------------------------------


def _with_traps():
    """The whole variance, the correlation and the trap error of a spectrum, and its noise alone."""
    flux, _, noise, corr = _model(5000.0)
    trap_error = 0.015 * np.asarray(flux) * (1 + 0.3 * np.sin(np.arange(400) / 15))
    return np.asarray(noise) + trap_error**2, np.asarray(corr), trap_error, np.asarray(noise)


def test_the_covariance_matrix():
    """The variance on its diagonal, the noise in a band beside it, the trap error everywhere."""
    var, corr, trap_error, noise = _with_traps()
    matrix = np.asarray(v2.covariance(var, corr, trap_error))
    assert matrix.shape == (400, 400) and np.array_equal(matrix, matrix.T)
    assert np.array_equal(np.diag(matrix), var)  # to the bit
    row = np.arange(400)
    apart = np.abs(row[:, None] - row)
    traps = np.outer(trap_error, trap_error)
    assert np.allclose(matrix[apart > 21], traps[apart > 21], rtol=1e-12)
    assert (np.abs(matrix - traps)[apart == 21] > 0).all()
    assert matrix[100, 103] == pytest.approx(corr[2] * np.sqrt(noise[100] * noise[103]) + traps[100, 103])
    # it is what the rows do: many frames, each with noise of its own and a trap error of its own size
    size = np.random.default_rng(1).normal(size=(20_000, 1))
    seen = np.cov(_draws(noise, corr, 20_000).T + (size * trap_error).T)
    assert np.abs(seen - matrix).max() < 0.05 * var.max()
    # it can be inverted, with room to spare
    assert np.linalg.eigvalsh(matrix).min() > 0.05 * noise.min()


@pytest.mark.parametrize("frame", ["noise and traps", "noise alone"])
def test_the_error_of_a_sum_comes_from_the_matrix(frame):
    var, corr, trap_error, noise = _with_traps()
    if frame == "noise alone":
        var, trap_error = noise, 0
    matrix, row = np.asarray(v2.covariance(var, corr, trap_error)), np.arange(400)
    line = np.exp(-(((row - 200) / 4.0) ** 2) / 2)
    for weight in (np.ones(400), row == 7, line, line - 0.1 * (np.abs(row - 200) < 60), np.sin(row)):
        with np.errstate(all="ignore"):  # false warnings of Apple's Accelerate library
            expected = np.sqrt(weight @ matrix @ weight)
        assert float(v2.error_of_sum(var, corr, trap_error, weight)) == pytest.approx(expected)


def test_a_trap_error_adds_up_in_a_sum_and_drops_out_of_a_ratio():
    flux, _, noise, corr = map(np.asarray, _model(5000.0))
    even = 0.015 * flux  # the same share of the flux in all rows
    whole = v2.error_of_sum(noise + even**2, corr, even, 1)
    assert whole == pytest.approx(np.hypot(v2.error_of_sum(noise, corr, 0, 1), even.sum()))
    # a band against the continuum around it: the share of the light that is missing in it
    row = np.arange(400)
    band = 1.0 * (np.abs(row - 200) < 5)
    around = (np.abs(row - 200) < 60) - band
    weight = (band / band.sum() - around / around.sum()) / flux
    left = v2.error_of_sum(noise + even**2, corr, even, weight)
    assert left == pytest.approx(float(v2.error_of_sum(noise, corr, 0, weight)), rel=1e-6)
    # taken for noise, it would be most of the error
    assert v2.error_of_sum(noise + even**2, corr, 0, weight) > 1.2 * left


def test_masked_rows_in_the_matrix():
    """Their variance is zero: they have zeros, and the rest of the matrix can be inverted."""
    var, corr, trap_error, _ = _with_traps()
    good = np.ones(400, bool)
    good[[0, 57, 58, 59, 300]] = False
    matrix = np.asarray(v2.covariance(var * good, corr, trap_error * good))
    assert not matrix[~good].any() and not matrix[:, ~good].any()
    rest = matrix[np.ix_(good, good)]
    assert np.array_equal(rest, np.asarray(v2.covariance(var, corr, trap_error))[np.ix_(good, good)])
    assert np.isfinite(np.linalg.cholesky(rest)).all()


def test_the_matrix_under_jit_and_from_a_file():
    var, corr, trap_error, _ = _with_traps()
    matrix = v2.covariance(var, corr, trap_error)
    assert np.allclose(jax.jit(v2.covariance)(var, corr, trap_error), matrix, rtol=1e-14)
    read = v2.covariance(*(a.astype(">f4") for a in (var, corr, trap_error)))
    assert np.allclose(read, matrix, rtol=1e-5)
    slope = jax.grad(lambda v: v2.covariance(v, corr, trap_error).sum())(jnp.asarray(var))
    assert np.isfinite(slope).all()


# --- the noise that rows share -------------------------------------------------------------


def test_nothing_is_added_where_there_is_nothing():
    """A masked row stays without a variance and is not in the mean, and an order without a single
    good row gives zeros."""
    flux, var, total, corr = _model(5000.0)
    mask = np.zeros(400, bool)
    mask[100:120] = True
    spoilt = (
        np.where(mask, np.nan, flux),
        np.where(mask, 0.0, var),
        mask,
        np.repeat(SPLINE[:, None], 400, axis=1),
    )
    again, shared = v2.shared_noise(*spoilt)
    assert not again[mask].any() and np.allclose(again[~mask], total[~mask])
    assert np.isfinite(shared).all() and np.allclose(shared, corr, atol=2e-3)
    nothing, none = v2.shared_noise(flux, var, np.ones(400, bool), spoilt[3])
    assert not nothing.any() and not none.any()


def test_rows_share_more_when_the_star_is_very_faint_or_very_bright():
    """The offset counts on a faint star, the pattern of the detector on a bright one."""
    sums = []
    for level in (1500.0, 9000.0, 90_000.0):
        _, var, total, corr = _model(level)
        assert corr.shape == (21,) and (total > var).all()
        planted = float(v2.error_of_sum(var[:16], SPLINE, 0, 1))  # what steps six and eight know
        sums.append(float(v2.error_of_sum(total[:16], corr, 0, 1)) / planted)
    assert 1.05 < sums[1] < 1.15 and sums[0] > sums[1] and sums[2] > sums[1] + 0.1


def test_a_frame_read_several_times_has_less_photon_noise():
    """Lamps read 2, 4 and 8 times have 0.926, 0.939 and 0.944 of the noise of their counts."""
    for reads, time, factor in (
        (1, 5.0, 1.0),
        (2, 10.0, 0.926),
        (4, 30.0, 0.939),
        (8, 70.0, 0.944),
    ):
        assert noise.sampling_factor({"NDR": reads, "CXPTIME": time}) == pytest.approx(
            factor, abs=2e-3
        )
    (_, var, whole, _), (_, _, less, _) = _model(90_000.0), _model(90_000.0, sampling=0.9)
    assert np.allclose(whole - less, 0.1 * var)


def _star_on_the_detector(case, order):
    """A star without lines on the pixels where the map puts it, and steps six and eight for it."""
    calibration = v2.calibrate(cases.need(case.calibration_dir), **cases.OFF)
    x, y, trace = (calibration["c5"][key][order] for key in ("x", "y", "trace"))
    rows, path, star = np.arange(2048.0), x[:, 0] + trace - 18, np.zeros((2048, 2048))
    for column in range(max(int(path.min()) - 14, 0), int(path.max()) + 15):
        on = np.flatnonzero((x[:, 0] <= column) & (column <= x[:, -1]))
        row = np.interp(rows, y[on, column - x[on, 0]], rows[on], left=np.nan, right=np.nan)
        offset = column - np.interp(row, rows, path)
        star[:, column] = np.nan_to_num(3000 * np.exp(-((offset / 2.3) ** 2) / 2))
    var, good = star / 2 + 150, np.zeros(star.shape, bool)

    @jax.jit
    def spectrum(image):
        strip, strip_var, mask, corr = v2.rectification(image, var, good, {0: x}, {0: y})
        flux, flux_var, *_ = v2.optimal_extraction(
            strip[0], strip_var[0], mask[0], trace, jnp.full(2048, -18.0)
        )
        return flux, flux_var, corr[0]

    return star, var, spectrum


def _lagged(a, lags):
    """Mean product of rows ``lag`` apart, for each lag."""
    return np.array([np.mean(a[:, : a.shape[1] - lag] * a[:, lag:]) for lag in lags])


@pytest.fixture(scope="module", autouse=True)
def cache(tmp_path_factory):
    """The calibrations of these tests are kept in a directory of their own, not in the user's."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("decanter.v2.pipeline.CACHE", tmp_path_factory.mktemp("cache"))
        yield


@pytest.mark.parametrize("mode, order", [("HIRES-Y", 170), ("WIDE", 50)])
def test_the_numbers_are_those_of_the_detector(mode, order):
    """Noise as the detector has it, on the image, against what the rows then share.

    The lamp frames: at 1,300 ADU a pixel shares 1.75 % of its noise with the next one along the slit,
    1.35 % with the next one along the dispersion and 0.17 % with the one on the diagonal.
    """
    case = next(c for c in cases.SCIENCE.values() if c.mode == mode)
    star, var, spectrum = _star_on_the_detector(case, order)
    slit, dispersion, diagonal = (share / 2 for share in (0.0175, 0.0135, 0.0017))
    kernel = np.array(
        [[diagonal, dispersion, diagonal], [slit, 1, slit], [diagonal, dispersion, diagonal]]
    )
    kernel /= np.sqrt((kernel**2).sum())
    rng, parts = np.random.default_rng(0), []
    for _ in range(16):
        white = rng.normal(size=star.shape)
        alone = spectrum(star + white * np.sqrt(var))
        coupled = spectrum(star + convolve(white, kernel) * np.sqrt(var))
        offset = spectrum(
            star + (white + 1.8 / np.sqrt(var) * rng.normal(size=(2048, 1))) * np.sqrt(var)
        )
        error = np.sqrt(alone[1])
        parts.append([alone[0] / error, coupled[0] / error, offset[0] - alone[0]])
    alone, coupled, offset = (np.array(part)[:, 200:1800] for part in zip(*parts, strict=True))
    alone, coupled = alone - alone.mean(axis=0), coupled - coupled.mean(axis=0)

    # what the coupling adds to the products of rows 0, 1, 2 and 3 apart; the same random numbers without it
    # are taken off, so their own scatter does not matter
    more = (_lagged(coupled, range(4)) - _lagged(alone, range(4))) * 16 / 15
    light, light_var = (np.asarray(part)[200:1800] for part in spectrum(star)[:2])
    snr2 = np.median(light**2 / light_var)
    expected = np.array([*noise.COUPLING, 0.0]) * (1 + snr2 / noise.BRIGHT)
    assert np.abs(more - expected).max() < (0.006 if mode != "WIDE" else 0.02)

    # an offset of 1.8 ADU on every detector row: the rows of the spectrum share it, the less the further
    # they are apart, and no more than REACH rows away. How far exactly goes with the width of the star
    if mode != "WIDE":
        size, near, far, none = _lagged(offset, (0, 5, 10, noise.REACH + 5))
        assert np.sqrt(size) == pytest.approx(noise.OFFSET, rel=0.15)
        assert 0.6 < near / size < 0.9 and 0.2 < far / size < 0.7 and abs(none / size) < 0.3


def test_the_correlation_is_that_of_the_photoelectrons():
    """An order with a blaze: after the flat its ends have the most noise, and little light. The mean of
    the correlation has to be right for sums of rows in photoelectrons, and the ends hardly count."""
    row = np.arange(2048)
    blaze = 1.4 * np.exp(-(((row - 1024) / 500) ** 2)) + 0.02
    flux = np.full(row.size, 9000.0)
    var, good = flux / 1.9 / blaze + 330 / blaze**2, np.ones(row.size, bool)
    corr = np.repeat(SPLINE[:, None], row.size, axis=1)
    total, by_electrons = v2.shared_noise(flux, var, ~good, corr, 1.0, blaze)
    same, after_the_flat = v2.shared_noise(flux, var, ~good, corr)
    assert np.array_equal(total, same)
    off = []
    for start in range(500, 1548, 32):  # the order as it is around 32 rows, where nothing changes
        part = np.s_[start : start + 32]
        here = v2.shared_noise(flux[part], var[part], ~good[part], corr[:, part])[1]
        weight = blaze[start : start + 16]
        errors = (v2.error_of_sum(total[part][:16], c, 0, weight) for c in (here, by_electrons, after_the_flat))
        truth, ours, before = (float(error) for error in errors)
        off.append((ours / truth, before / truth))
    ours, before = np.median(off, axis=0)
    assert ours == pytest.approx(1, abs=0.01) and before < 0.96


# --- spectra read once more ------------------------------------------------------------------


def test_samples_between_the_rows():
    """The files for the helium analysis hold the rows read with a cubic spline, on another grid."""
    _, _, var, corr = _model(5000.0, count=600)
    var, corr = np.asarray(var), np.asarray(corr)
    lower, shared = noise.interpolated(corr)
    draws, rows = _draws(var, corr, 3000), np.arange(600)
    grid = np.linspace(20, 580, 550)  # samples a little further apart than the rows, in every phase
    samples = CubicSpline(rows, draws, axis=1)(grid)
    error = np.sqrt(lower * np.interp(grid, rows, var))
    assert np.mean((samples / error) ** 2) == pytest.approx(1, abs=0.02)
    for count in (4, 10, 25):
        sums = (samples / error)[:, : 550 // count * count].reshape(3000, -1, count).sum(axis=2)
        expected = float(v2.error_of_sum(np.ones(count), shared, 0, 1))
        assert np.std(sums) == pytest.approx(expected, rel=0.03)


# --- real nights --------------------------------------------------------------------------------


def _difference(first, second):
    """The difference of two spectra, the ratio of the two, a smooth curve, and the rows that count.

    Taken out before: that ratio, a shift of the lines and a change of their depth."""
    (f, v, bad), (g, u, worse) = first, second
    good = ~bad & ~worse & (f > 0) & (g > 0)
    rows = np.linspace(-1, 1, f.size)
    smooth = np.polynomial.legendre.legvander(rows, 6)
    logs = np.log(np.where(good, f + g, np.median(f + g)))
    logs = logs - np.einsum("ij,j", smooth, np.linalg.lstsq(smooth, logs, rcond=None)[0])
    basis = np.column_stack([smooth, np.gradient(logs), logs]) * g[:, None]
    ratio, use = np.median(f[good] / g[good]), good
    for _ in range(3):
        var = v + ratio**2 * u
        weight = np.where(use, 1 / np.sqrt(np.where(good, var, 1)), 0)
        terms = np.linalg.lstsq(basis * weight[:, None], f * weight, rcond=None)[0]
        left = np.where(good, f - np.einsum("ij,j", basis, terms), 0)
        ratio = np.einsum("ij,j", smooth, terms[:7])
        use = good & (np.abs(left) < 5 * np.sqrt(var))
    return left, ratio, use


def _left(first, second, corr):
    """The difference of two spectra over its error bar, squared, for sums of 1, 4 and 16 rows."""
    left, ratio, use = _difference(first, second)
    var = first[1] + ratio**2 * second[1]
    chi2 = []
    for count in (1, 4, 16):
        cut = left.size // count * count
        whole = use[:cut].reshape(-1, count).all(axis=1)
        sums = left[:cut].reshape(-1, count).sum(axis=1)[whole]
        errors = np.asarray(v2.error_of_sum(var[:cut].reshape(-1, count)[whole], corr, 0, 1))
        alone = np.sqrt(var[:cut].reshape(-1, count)[whole].sum(axis=1))
        free = whole.sum() / (whole.sum() - 7)  # the smooth ratio takes seven numbers
        chi2.append([free * np.mean((sums / error) ** 2) for error in (errors, alone)])
    return np.array(chi2)


def _chi2(first, second, corr):
    """Chi squared per row of the difference of two spectra, with the covariance matrices of both."""
    left, ratio, use = _difference(first, second)
    matrices = (np.asarray(v2.covariance(var, corr, 0)) for _, var, _ in (first, second))
    matrix = next(matrices) + ratio[:, None] * ratio * next(matrices)
    left = left[use]
    with np.errstate(all="ignore"):  # false warnings of Apple's Accelerate library
        return left @ np.linalg.solve(matrix[np.ix_(use, use)], left) / (left.size - 9)


@pytest.mark.parametrize("night", NIGHTS)
def test_the_scatter_between_exposures_is_the_error_bar(night):
    """Eight exposures: six pairs of neighbours at one nod, in the orders without strong water lines."""
    case, (orders, lines) = cases.DEVELOPMENT[night], NIGHTS[night]
    pairs = [tuple(cases.need(case.raw(name)) for name in pair) for pair in case.pairs[lines]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        redux = v2.reduce(pairs, cases.need(case.calibration_dir), **cases.OFF)
    nod = np.array([header["NODPOS"][0] for header in redux.headers])
    chi2, with_matrix = [], []
    for letter in "AB":
        same = np.flatnonzero(nod == letter)
        for i, j in itertools.pairwise(same):
            for m in orders:
                two = [(redux.flux[m][k], redux.var[m][k], redux.mask[m][k]) for k in (i, j)]
                chi2.append(_left(*two, redux.corr[m][i]))
                with_matrix.append(_chi2(*two, redux.corr[m][i]))
    chi2 = np.array(chi2)
    assert len(chi2) >= 6 * len(orders)
    with_corr, alone = np.sqrt(np.mean(chi2, axis=0)).T  # scatter over the error bar
    # measured 1.00 to 1.01, 1.00 to 1.03 and 1.00 to 1.08 with it, 1.25 to 1.37 for 16 rows taken as
    # independent, and 0.99 to 1.01 with the matrix
    assert 0.95 < with_corr[0] < 1.05 and 0.95 < with_corr[1] < 1.07 and 0.95 < with_corr[2] < 1.12
    assert alone[2] > 1.2 and alone[2] > with_corr[2] + 0.18
    assert 0.95 < np.mean(with_matrix) < 1.05
