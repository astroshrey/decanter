"""The final spectra are in photoelectrons: the blaze that goes back into them, and the count.

* A blaze with a response of every pixel on top and with bad pixels comes back smooth.
* A star of a known number of photoelectrons is planted on the detector, through the flats and the maps
  of the three modes, and reduced from the raw frames on. What comes out is that number, everywhere
  along the orders. With the noise of those photoelectrons it scatters by their root, and the error
  bars say so. The same for the sky under it.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import convolve

from decanter import v2
from decanter.v2 import noise, pipeline
from decanter.v2.photoelectrons import blaze, under_star
from decanter.v2.pipeline import FREE_SPECTRAL_RANGE
from decanter.v2.s1_sky_subtraction import GAIN, ONE_PIXEL, READ_NOISE
from decanter.v2.s4_flat_field import MIN_FLAT
from tests.v2 import cases

MODES = pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=lambda case: case.mode)
#: Three orders of each mode, one of them at the edge of the detector.
ORDERS = {"HIRES-Y": (159, 163, 172), "HIRES-J": (132, 143, 150), "WIDE": (44, 52, 59)}
#: Where the star stands at the two nods, in pixels from the trace, and how wide it is.
NODS, SIGMA = (-18.7, 15.3), 2.3
#: What a pixel shares with its neighbours, as the lamp frames have it, and with those further out put
#: into the nearest: a single pixel then shows ``ONE_PIXEL`` of the noise of its photoelectrons.
SHARED = np.array([[0.0013, 0.0101, 0.0013], [0.0132, 0.9482, 0.0132], [0.0013, 0.0101, 0.0013]])


@pytest.fixture(scope="module", autouse=True)
def cache(tmp_path_factory):
    """The calibrations of these tests are kept in a directory of their own, not in the user's."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("decanter.v2.pipeline.CACHE", tmp_path_factory.mktemp("cache"))
        yield


# --- the blaze ------------------------------------------------------------------------------


def _made_up(rows=1200, columns=400):
    """An order that leans by 0.08 columns per row, with lines that climb 1.2 rows per column: its map,
    the star, and a smooth blaze, on the detector and at the star."""
    row, slit = np.mgrid[:rows, :72].astype(float)
    trace = 136.6 + 0.08 * np.arange(rows)
    first = np.floor(trace) - 36
    x, trace = (first[:, None] + slit).astype(int), trace - first
    y = row + 1.2 * (slit - trace[:, None])
    star = trace - 11.3
    smooth = lambda row: 1.4 * np.exp(-(((row - 600) / 450) ** 2))  # noqa: E731
    image = np.repeat(smooth(np.arange(float(rows)))[:, None], columns, axis=1)
    return image, x, y, star, smooth(np.arange(rows) - 1.2 * 11.3)


def test_the_blaze_comes_back_without_the_response_of_the_pixels():
    image, x, y, star, truth = _made_up()
    rng = np.random.default_rng(0)
    flat = image * (1 + 0.018 * rng.normal(size=image.shape)) * (rng.random(image.shape) > 0.02)
    flat[700:706, 160:200] = 0  # a scratch across the star
    found = np.asarray(blaze(flat, x, y, star))
    # down a detector column the lines are not 1 row apart, but 1 - 0.08 * 1.2
    inside = truth > 0.3  # the part of an order that step ten keeps goes down to a quarter of its middle
    inside[:40] = inside[-40:] = False
    left = found[inside] / (0.904 * truth[inside]) - 1
    assert abs(left.mean()) < 3e-3 and left.std() < 4e-3
    # smooth: from one row to the next it changes as the blaze does, where the pixels differ by 1.8 %
    # and the scratch takes whole rows out
    assert np.abs(np.diff(left)).max() < 2.5e-3 and np.std(np.diff(left)) < 5e-4
    # where nothing is left of the flat it stays at the level at which step four stops dividing
    assert np.allclose(blaze(np.zeros_like(flat), x, y, star), 0.904 * MIN_FLAT)


def test_the_blaze_where_the_detector_ends():
    """There the rows around a row lie on one side of it. The first 14 rows are off the detector, and in
    those after them the flat rises by 0.6 % from row to row. The mean of the rows is 9 % too high."""
    image, x, y, star, truth = _made_up()
    ends = np.r_[16:60, 1140:1200]
    assert np.abs(blaze(image, x, y, star) / (0.904 * truth) - 1)[ends].max() < 0.01


def test_the_pixels_under_the_star():
    """They are read where the map says, and there are zeros off the detector."""
    image, x, y, star, _ = _made_up()
    image = np.arange(image.size, dtype=float).reshape(image.shape)
    seen = np.asarray(under_star(image, x, y, star, 2))
    assert seen.shape == (1200, 5)
    for row, pixel in ((600, 0), (601, 4), (20, 2)):
        column = round(star[row]) + pixel - 2
        assert seen[row, pixel] == image[int(np.rint(y[row, column])), x[row, column]]
    assert not seen[:10].any() and (seen[20:] > 0).all()


def test_runs_under_jit_and_differentiates():
    flat, x, y, star, _ = _made_up()
    alone, compiled = blaze(flat, x, y, star), jax.jit(blaze)(flat, x, y, star)
    assert np.allclose(alone, compiled, rtol=1e-14) and alone.dtype == jnp.float64
    slope = jax.grad(lambda flat: blaze(flat, x, y, star)[600])(jnp.asarray(flat))
    # the mean of 7 pixels in 65 rows of the strip, which are 59 of the detector
    assert slope.sum() == pytest.approx(0.904) and (slope > 0).sum() == pytest.approx(59 * 7, abs=7)


# --- the count -------------------------------------------------------------------------------


def _planted(calibration, orders, nod, level):
    """Photoelectrons of a star in every pixel, and the strip row of every pixel, ``{order: image}``.

    The star has no lines, ``level`` ADU per row after the flat. Its light goes through the flat, with
    the blaze and the response of every pixel, and lies on the detector where the map says. A bad pixel,
    zero in the flat, gets what its neighbours in the column say.
    """
    flat, rows = np.array(calibration["c7"]["flat"]), np.arange(2048.0)
    for column in flat.T:
        if (column > 0).any():
            column[:] = np.interp(rows, rows[column > 0], column[column > 0])
    electrons, strip_row = np.zeros((2048, 2048)), {}
    for m in orders:
        x, y, trace = (np.asarray(calibration["c5"][key][m]) for key in ("x", "y", "trace"))
        path, its_row = x[:, 0] + trace + nod, np.full((2048, 2048), np.nan)
        for column in range(max(int(path.min()) - 14, 0), min(int(path.max()) + 15, 2048)):
            on = np.flatnonzero((x[:, 0] <= column) & (column <= x[:, -1]))
            row = np.interp(rows, y[on, column - x[on, 0]], rows[on], left=np.nan, right=np.nan)
            offset = column - np.interp(row, rows, path)
            light = np.exp(-0.5 * (offset / SIGMA) ** 2) / (SIGMA * np.sqrt(2 * np.pi))
            electrons[:, column] += np.nan_to_num(GAIN * level * light * flat[:, column])
            its_row[:, column] = np.where(np.abs(offset) < 12.5, row, np.nan)
        strip_row[m] = its_row
    return electrons, strip_row


def _reduced(case, nod, level, count=None, also=0.0):
    """Raw frames of the planted star, reduced: ``{order: (flux, var, mask, corr, sky, sky_var, planted)}``.

    ``planted`` are the photoelectrons of the star in 64 rows on from each row. Without ``count`` it is
    one pair of frames without noise, else that many with the noise of the photoelectrons, those of the
    sky too, and of the read-out. The sky frame has ``also`` of the star's light, at the same place.
    """
    calibration = v2.calibrate(cases.need(case.calibration_dir), **cases.OFF)
    orders = ORDERS[case.mode]
    some = lambda a: {m: a[m] for m in orders} if isinstance(a, dict) else a  # noqa: E731
    calibration |= {c: {key: some(a) for key, a in calibration[c].items()} for c in ("c5", "c6")}
    header, its_sky = (fits.getheader(cases.need(case.raw(name))) for name in case.pairs[0])
    star, strip_row = _planted(calibration, orders, nod, level)
    light = 50 * GAIN * np.asarray(calibration["c7"]["flat"])  # of the sky, through the same slit
    rng, spectra = np.random.default_rng(1), []

    def exposed(electrons):
        if count:
            electrons = convolve(1.0 * rng.poisson(electrons), SHARED, mode="nearest")
            electrons = electrons + rng.normal(0, READ_NOISE[header["NDR"]], electrons.shape)
        return electrons / GAIN

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a star without lines of the air
        for _ in range(count or 1):
            sky = exposed(also * star + light), its_sky
            spectra.append(v2.reduce_frame((exposed(star + light), header), calibration, sky))
    out = {}
    for m in orders:
        solution = calibration["c6"]["wavelength"][m]
        rows, *_ = v2.order_trimming(
            *[np.arange(2048.0)] * 4, FREE_SPECTRAL_RANGE[m], reference=solution
        )
        row = strip_row[m]
        seen = np.histogram(row[row == row], np.arange(2049) - 0.5, weights=star[row == row])[0]
        planted = np.convolve(np.r_[seen, np.zeros(63)], np.ones(64), "valid")
        kept = (1, 2, 3, 4, 7, 8)
        flux, var, mask, corr, *its_sky = (np.array([s[k][m] for s in spectra]) for k in kept)
        edge = (rows < 20) | (rows > 2027)
        out[m] = flux, var, mask | edge, corr, *its_sky, planted[np.asarray(rows).astype(int)]
    return out


def _sums(flux, mask, count):
    """Sums of ``count`` rows, ``[frame, sum]``, and which of them have no masked row."""
    whole = flux.shape[1] // count * count
    good = ~mask[:, :whole].reshape(len(flux), -1, count).any(axis=(0, 2))
    return flux[:, :whole].reshape(len(flux), -1, count).sum(axis=2), good


@MODES
@pytest.mark.parametrize("nod", NODS, ids=("A", "B"))
def test_what_comes_out_are_the_photoelectrons_that_went_in(case, nod):
    counted = []
    for flux, _, mask, *_, planted in _reduced(case, nod, 6000.0).values():
        sums, good = _sums(flux, mask, 64)
        counted.append(sums[0, good] / planted[::64][: sums.shape[1]][good])
    counted = np.concatenate(counted)
    assert counted.size > 40
    assert np.median(counted) == pytest.approx(1, abs=3e-3)
    # the response of the pixels, which stays out, is not quite the same on average in every band
    assert np.std(counted) < 5e-3 and np.abs(counted - 1).max() < 0.02


@MODES
def test_the_sky_that_was_subtracted_is_counted_like_the_star(case):
    """A sky frame with a third of the star at the star's place: a third of its photoelectrons come out
    as sky, on top of the even light, and the rest as flux."""
    alone, both = (_reduced(case, NODS[1], 6000.0, also=share) for share in (0.0, 1 / 3))
    for m, (flux, _, mask, _, sky, _, planted) in both.items():
        sums, good = _sums(sky - alone[m][4], mask | alone[m][2], 64)
        assert sums[0, good] / planted[::64][: sums.shape[1]][good] == pytest.approx(1 / 3, abs=0.01)
        whole, good = _sums(flux + sky - alone[m][4], mask | alone[m][2], 64)
        assert whole[0, good] / planted[::64][: whole.shape[1]][good] == pytest.approx(1, abs=0.02)


@pytest.fixture
def only_these_frames_noise(monkeypatch):
    """The error bars without the noise of the detector that made-up frames do not have."""
    for what in ("OFFSET", "PATTERN", "SINGLE"):
        monkeypatch.setattr(noise, what, 0.0)
    monkeypatch.setattr(pipeline, "sampling_factor", lambda header: 1.0)
    jax.clear_caches()  # compiled steps hold the numbers
    yield
    jax.clear_caches()


@MODES
def test_photoelectrons_scatter_by_the_root_of_their_number(case, only_these_frames_noise):
    """Eight frames of a bright star, in sums of 1, 16 and 64 rows: the scatter is the error bar, and the
    scatter of a sum is the root of the photoelectrons in it, a little more with those of the sky. The
    sky scatters by its error bar too."""
    scatter, said, star, of_sky = np.zeros(3), np.zeros(3), 0.0, []
    spectra = _reduced(case, NODS[0], 20_000.0, count=8)
    for flux, var, mask, corr, sky, sky_var, planted in spectra.values():
        good = ~mask.any(axis=0)
        of_sky.append(np.var(sky[:, good], axis=0, ddof=1) / np.mean(sky_var[:, good], axis=0))
        for k, count in enumerate((1, 16, 64)):
            sums, good = _sums(flux, mask, count)
            whole = sums.shape[1] * count
            error = v2.error_of_sum(var[:, :whole].reshape(8, -1, count), corr[:, None], 0, 1)
            scatter[k] += np.var(sums, axis=0, ddof=1)[good].sum()
            said[k] += np.mean(np.asarray(error) ** 2, axis=0)[good].sum()
        star += planted[::64][: sums.shape[1]][good].sum()
    assert np.sqrt(scatter / said) == pytest.approx(1, abs=0.06)
    assert 1 < scatter[2] / star < 1.3
    assert np.sqrt(np.mean(np.concatenate(of_sky))) == pytest.approx(1, abs=0.03)


def test_what_the_neighbours_of_these_frames_share():
    """All of the signal stays, and a single pixel shows what step one says of the noise."""
    assert SHARED.sum() == pytest.approx(1) and (SHARED**2).sum() == pytest.approx(ONE_PIXEL, abs=2e-3)
