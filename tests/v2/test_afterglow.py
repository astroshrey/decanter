"""The traps of the pixels under a star, from its own afterglow (:mod:`decanter.v2.afterglow`)."""

import jax
import numpy as np
import pytest
from astropy.io import fits

from decanter import v2
from decanter._localpaths import WINERED_ROOT
from decanter.v2 import afterglow
from decanter.v2.afterglow import MIDDLE, look, slit_pixels, strength
from decanter.v2.io import read_image
from decanter.v2.r1_nonlinearity import nonlinearity
from decanter.v2.r2_persistence import light_times, persistence, trap_map
from decanter.v2.s1_sky_subtraction import READ_NOISE, sky_subtraction
from tests.v2 import cases

SHAPE = (600, 170)
PLACES = {"A": -17, "B": 14}  # of a nodded star, pixels from the middle of the slit


@pytest.fixture(scope="module")
def calibration():
    """Two orders whose spectral lines cross the detector at a tilt, and a flat with some structure."""
    rows, across = np.mgrid[: SHAPE[0], :72]
    strips = {m: (rows + 0.6 * (across - MIDDLE), across + first) for m, first in ((1, 4), (2, 90))}
    flat = 1 + 0.02 * np.random.default_rng(0).normal(size=SHAPE)
    y, x = ({m: strip[i] for m, strip in strips.items()} for i in (0, 1))
    return {"c5": {"y": y, "x": x}, "c7": {"flat": flat}}


def _strengths(seed=1):
    """How much more than usual every pixel traps: a slow wave of a tenth, and 6 % from pixel to pixel."""
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    single = 0.06 * np.random.default_rng(seed).normal(size=SHAPE)
    return 0.1 * np.sin(2 * np.pi * y / 150 + x / 40) + single


def _star(nod, light=6000.0):
    """The light of a star at a nod position, with lines, in both orders."""
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]]
    star = np.zeros(SHAPE)
    for first in (4, 90):
        along = y - 0.6 * (x - first - MIDDLE)  # the row at which the line of a pixel crosses the trace
        across = x - first - MIDDLE - PLACES[nod]
        star += light * np.exp(-0.5 * (across / 3.4) ** 2) * (1 - 0.4 * np.exp(-((along % 90 - 45) ** 2) / 8))
    return star


def _night(calibration, nods, true, noise=True, beside=0.0, star=6000.0):
    """The sums of :func:`look` over a night: in every frame the correction took a tenth of the star's
    light off where it stood before, or 6 % in the second frame after a nod, and ``true`` more was there.
    ``beside`` is light that is always there, or a list with that of every frame."""
    rng = np.random.default_rng(2)
    flat, slit = calibration["c7"]["flat"], slit_pixels(calibration)
    sums, last, share = 0, None, 0.1
    for k, nod in enumerate(nods):
        old = {"A": "B", "B": "A"}[nod]
        share = 0.06 if nod == last else 0.1
        glow = share * _star(old, star) if old in nods[:k] else np.zeros(SHAPE)
        other = beside[k] if isinstance(beside, list) else beside
        light = _star(nod, star) + (40 + other) * flat + true * glow
        var = (light + glow) / 1.95 + 30
        light = light + rng.normal(size=SHAPE) * np.sqrt(var) * noise
        sums = sums + look(light, var, 0.05 * _star(nod, star) - glow, flat, slit)
        last = nod
    return sums, slit


def _under(calibration, nod, reach):
    """The pixels no farther than ``reach`` from the star, for rows away from the ends of the orders."""
    y, x = slit_pixels(calibration)
    where = np.zeros(SHAPE, bool)
    near = np.s_[:, 60:-60, MIDDLE + PLACES[nod] - reach : MIDDLE + PLACES[nod] + reach + 1]
    where[y[near], x[near]] = True
    return where


def test_the_strength_of_every_pixel_comes_back(calibration):
    """From twelve times A, B, B, A, to the noise of the frames and all but a tenth of it."""
    true = _strengths()
    sums, slit = _night(calibration, "ABBA" * 12, true)
    found = strength(sums, slit, SHAPE) - 1
    for nod in PLACES:
        star = _under(calibration, nod, 3)
        slope, _ = np.polyfit(true[star], found[star], 1)
        assert np.corrcoef(true[star], found[star])[0, 1] > 0.93 and 0.7 < slope < 0.9
        assert np.std(found[star] - true[star]) < 0.45 * np.std(true[star])


def test_the_correction_is_better_for_it(calibration):
    """What the frames of other nights have too much or too little of shrinks to less than half."""
    true = _strengths()
    sums, slit = _night(calibration, "ABBA" * 12, true)
    factor = strength(sums, slit, SHAPE)
    star = _under(calibration, "A", 4) | _under(calibration, "B", 4)
    before, after = true[star], (1 + true - factor)[star]
    assert np.std(after) < 0.5 * np.std(before)


def test_light_that_stays_is_not_taken_for_an_afterglow(calibration):
    """The wing of the star at its other place, and pixels that are always a little too bright, are the
    same in every frame. The afterglow is not."""
    y, x = slit_pixels(calibration)
    wing = np.zeros(SHAPE)
    wing[y, x] = 30 * abs(np.arange(72) - MIDDLE) / 20
    wing += 5 * np.random.default_rng(3).normal(size=SHAPE)
    sums, slit = _night(calibration, "ABBA" * 12, 0.0, noise=False, beside=wing)
    factor = strength(sums, slit, SHAPE)
    for nod in PLACES:
        assert np.abs(factor[_under(calibration, nod, 3)] - 1).mean() < 0.02


@pytest.mark.parametrize("nods", ["A" * 8, "A"])
def test_a_star_that_has_not_moved_says_nothing(calibration, nods):
    sums, slit = _night(calibration, nods, _strengths())
    assert not sums.any() and np.array_equal(strength(sums, slit, SHAPE), np.ones(SHAPE))


def test_few_frames_change_little(calibration):
    """After one nod the noise is larger than what there is to find, and the factor stays close to 1."""
    sums, slit = _night(calibration, "ABB", np.zeros(SHAPE))
    assert np.abs(strength(sums, slit, SHAPE) - 1).max() < 0.1


def test_a_faint_star_is_not_led_astray_by_its_wing(calibration, monkeypatch):
    """The afterglow of a faint star is a few counts, and its wing changes by as much from frame to frame.
    In a sequence of four frames that must not become a strength of the traps."""
    y, x = slit_pixels(calibration)
    wing = np.zeros(SHAPE)
    wing[y, x] = (np.arange(72) - MIDDLE) / 20
    changes = [size * wing for size in (0, 3, -3, 3)]
    sums, slit = _night(calibration, "ABBA", 0.0, noise=False, beside=changes, star=60.0)
    star = _under(calibration, "A", 3) | _under(calibration, "B", 3)
    off = np.abs(strength(sums, slit, SHAPE) - 1)[star].max()
    monkeypatch.setattr(afterglow, "KNOWN", 0)
    assert off < 0.05 < 0.1 < np.abs(strength(sums, slit, SHAPE) - 1)[star].max()


def test_the_sky_beside_the_star(calibration):
    """In a frame off the star its afterglow is all there is in the slit, and it is not taken for a star."""
    flat, slit = calibration["c7"]["flat"], slit_pixels(calibration)
    glow = 0.05 * _star("A")
    light = 40 * flat + 0.2 * glow
    beside, on = (look(light, light + 30, -glow, flat, slit, star=star) for star in (False, True))
    left_glow, glow_glow = beside[:2].sum(axis=(1, 2, 3))
    assert left_glow / glow_glow == pytest.approx(0.2, abs=0.01)
    assert not on.any()


def test_a_real_star_says_the_same_twice():
    """A star in HIRES-Y, seven times A, B, B, A: what the odd and the even ones say about the traps of
    a pixel has nothing in common but the traps. Between the two halves it agrees."""
    source = WINERED_ROOT / "calibration_data" / "calibration_LCO25c_setting4_HIRES-Y100"
    calibration = v2.calibrate(cases.need(source), **cases.OFF)
    slit, flat = slit_pixels(calibration), np.asarray(calibration["c7"]["flat"])
    halves, state, last, step = [0, 0], None, None, jax.jit(persistence)
    for k, path in enumerate(cases.star_frames("seven_ABBA")):
        header = fits.getheader(path)
        flux = nonlinearity(read_image(path), header["NDR"], header["CXPTIME"])[0]
        flux, var, _ = sky_subtraction(flux, read_noise=READ_NOISE[header["NDR"]])
        light, new_var, _, state = step(flux, var, light_times(header, last), trap_map(), state)
        light, var, change = map(np.asarray, (light, new_var, light - flux))
        halves[k // 4 % 2] = halves[k // 4 % 2] + look(light, var, change, flat, slit)
        last = header
    odd, even = (strength(sums, slit, flat.shape) - 1 for sums in halves)
    known = (odd != 0) & (even != 0)
    assert known.sum() > 5e5 and 0.05 < odd[known].std() < 0.15
    assert np.corrcoef(odd[known], even[known])[0, 1] > 0.6
