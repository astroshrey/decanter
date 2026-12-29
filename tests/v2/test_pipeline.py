"""``reduce``, ``calibrate`` and ``reduce_frame``: the steps connected, against the steps alone, WARP
and v1.1.1.

What a step does is tested in its own file. Here the questions are whether the steps are
connected rightly and what comes out at the end.

* **The chain is its steps.** Each step is called by hand on the file that the step before
  it wrote. The result must be the file the chain wrote for it, in all three modes.
* **Against WARP and v1.1.1.** The final spectra of the five quick frames, in every order:
  the same wavelengths as v1.1.1, WARP's flux scale, and no difference larger than the noise
  of the frame. With WARP's image put in at step four, the rest of the chain has to give
  WARP's spectrum to within half of that noise.
* **Every kind of input**: a set made from raw lamp frames, archive sets without them, frames
  without a sky frame, pairs of unequal exposures, pairs at one nod position.
* **Gradients** from a raw frame and from the flat to the final spectrum.
* **The files**: what the helium analysis reads.
* **Many frames**: a list, a list file and a single image through ``reduce``, the calibration that
  is kept between runs, a frame that fails, a process that dies, and the command line.

The last tests make the one plot per case, for the quick cases and for the eight nights of the
development tier that have been reduced (``python -m decanter.v2.night``).
"""

import logging
import os
import shutil
import signal
import subprocess
import sys
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import cache as once
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.interpolate import CubicSpline

from decanter import v2
from decanter.v2 import night, pipeline, replay
from decanter.v2 import r2_persistence as r2
from decanter.v2.io import read_image, read_step, step_path
from decanter.v2.noise import interpolated, sampling_factor
from decanter.v2.photoelectrons import blaze
from decanter.v2.pipeline import FREE_SPECTRAL_RANGE, RETURNS, set_name
from decanter.v2.r1_nonlinearity import LOSS
from decanter.v2.s1_sky_subtraction import GAIN, READ_NOISE, READ_TIME
from decanter.v2.s9_wavelength_calibration import OH_LINES, TELLURIC_LINES
from tests.v2 import cases
from tests.v2.cases import HE, HE_ORDER
from tests.v2.vcheck import core, e2e, io

C = 299792.458  # km/s
MINUS = "\N{MINUS SIGN}"
CASES = list(cases.SCIENCE.values())
ALL_CASES = pytest.mark.parametrize("case", CASES, ids=[c.mode for c in CASES])
ALL_FRAMES = pytest.mark.parametrize("case, frame", cases.FRAMES, ids=cases.FRAME_IDS)
STEPS = tuple(label for label in RETURNS if label[0] != "r")  # those have to be asked for
SKY_STEPS = ("sky_s4", "sky_s5", "sky_s6", "sky_s8", "sky_s9", "sky_s10")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return tmp_path_factory.mktemp("v2")


@pytest.fixture(scope="module", autouse=True)
def cache(tmp_path_factory):
    """The calibrations of these tests are kept in a directory of their own, not in the user's."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "CACHE", tmp_path_factory.mktemp("cache"))
        yield pipeline.CACHE


@once
def _calibration(case):
    """The calibration for frames as they are, like WARP's: a frame can be reduced by hand with it."""
    return v2.calibrate(cases.need(case.calibration_dir), **cases.OFF)


@once
def _reduced(case, frame, tree):
    """One frame of a quick case with the file of every step; its spectra and its directory."""
    obj, sky = (cases.need(case.raw(name)) for name in case.pairs[frame - 1])
    outdir = tree / case.name / f"{case.target}_NO{frame}"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # nothing is wrong with these pairs
        spectra = v2.reduce_frame(obj, _calibration(case), sky, outdir=outdir, steps=STEPS + SKY_STEPS)
    return spectra, outdir


def _flat_fielded(spectra):
    """Final spectra in WARP's unit, ADU after the flat: without the blaze and the gain."""
    wavelength, flux, var, mask, corr, _, level, *_ = spectra
    counts = {m: 1 / (GAIN * level[m]) for m in level}
    flux, var = {m: flux[m] * n for m, n in counts.items()}, {m: var[m] * n**2 for m, n in counts.items()}
    return wavelength, flux, var, mask, corr


def _raw(case, frame):
    obj, sky = (cases.need(case.raw(name)) for name in case.pairs[frame - 1])
    return tuple((read_image(path), fits.getheader(path)) for path in (obj, sky))


# --- the chain is its steps --------------------------------------------------------


@ALL_CASES
def test_the_chain_is_its_steps(case, tree):
    """Every step called by hand, with what the step before it wrote: the same numbers, to the bit."""
    calibration, outdir = _calibration(case), _reduced(case, 1, tree)[1]
    (image, header), (sky, sky_header) = _raw(case, 1)
    flat, bad = calibration["c7"]["flat"], calibration["c3"]["mask"]
    x, y, trace = (calibration["c5"][key] for key in ("x", "y", "trace"))
    solution = calibration["c6"]["wavelength"]
    noise, sky_noise = (READ_NOISE[h["NDR"]] for h in (header, sky_header))
    jit = jax.jit  # as the chain runs them; that this changes nothing is for the steps' own tests

    def wrote(label):
        return tuple(read_step(outdir, case.pairs[0][0], label).values())

    def same(label, *expected):
        ours, theirs = jax.tree.leaves(wrote(label)), jax.tree.leaves(expected)
        assert all(np.array_equal(a, b) for a, b in zip(ours, theirs, strict=True)), label

    both = dict(read_noise=noise, sky_read_noise=sky_noise, scale=1.0)
    same("s1", *jit(v2.sky_subtraction)(image, sky, **both))
    same("s2", *jit(v2.cosmic_ray_mask)(*wrote("s1"), bad, flat))
    same("s3", *jit(v2.scattered_light)(*wrote("s2"), calibration["c2"]["order_mask"]))
    same("s4", *jit(v2.flat_field)(*wrote("s3"), flat))
    # the sky frame as it came from the detector, with the hits found in the pair
    sky_flux, sky_var, _ = jit(v2.sky_subtraction)(sky, read_noise=sky_noise)
    hits = wrote("s2")[2]
    same("sky_s4", *jit(v2.flat_field)(sky_flux, sky_var, hits, flat))
    # and what was subtracted: its light, on the strips of the star
    level = jit(v2.scattered_light, static_argnames=("degree", "channels"))
    under = level(sky_flux, sky_var, hits, calibration["c2"]["order_mask"], degree=2, channels=None)
    under = jit(v2.rectification)(*jit(v2.bad_pixels)(*jit(v2.flat_field)(*under, flat)), x, y)
    center = wrote("s7")[0]  # the star's, for the sky frame too
    for of, lines in (("", TELLURIC_LINES), ("sky_", OH_LINES)):
        same(of + "s5", *jit(v2.bad_pixels)(*wrote(of + "s4")))
        same(of + "s6", *jit(v2.rectification)(*wrote(of + "s5"), x, y))
        flux, var, mask, corr = wrote(of + "s6")
        if not of:
            same("s7", {m: jit(v2.aperture)(flux[m], mask[m], trace[m]) for m in case.orders})
        extract = jit(v2.optimal_extraction)
        spectra = wrote(of + "s8")
        for m in case.orders:
            strips = {} if of else {"sky": under[0][m], "sky_var": under[1][m]}
            alone = extract(flux[m], var[m], mask[m], trace[m], center[m], **strips)
            alone = alone[:3] if of else alone  # nothing was subtracted from the sky frame
            assert all(np.array_equal(a[m], b) for a, b in zip(spectra, alone, strict=True)), of
        same(of + "s9", *jit(v2.wavelength_calibration)(*spectra[:3], corr, solution, lines))
        final, wavelength = wrote(of + "s10"), wrote(of + "s9")[0]
        sampling = sampling_factor(sky_header if of else header)
        for m in case.orders:
            flux, var, bad, *its_sky = (part[m] for part in spectra)
            level = jit(blaze)(flat, x[m], y[m], trace[m] + center[m])
            var, shared = jit(v2.shared_noise)(flux, var, bad, corr[m], sampling, level)
            kept = dict(free_spectral_range=FREE_SPECTRAL_RANGE[m], reference=solution[m])
            electrons, others = GAIN * level, [level]
            if its_sky:
                light, light_var = its_sky
                noise = light, light_var, bad, corr[m], sampling_factor(sky_header)
                others += [electrons * light, electrons**2 * jit(v2.shared_noise)(*noise)[0]]
            row = wavelength[m], electrons * flux, electrons**2 * var, bad
            others = [v2.order_trimming(*[a] * 4, **kept)[0] for a in others]
            alone = *v2.order_trimming(*row, **kept), shared, *others
            assert all(np.array_equal(a[m], b) for a, b in zip(final, alone, strict=True)), of


def test_reduce_frame_returns_step_ten(tree):
    spectra, outdir = _reduced(CASES[0], 1, tree)
    file = read_step(outdir, CASES[0].pairs[0][0], "s10")
    spectra = dict(zip(RETURNS["s10"], spectra, strict=True))
    trap_error = spectra.pop("trap_error")  # which is not in the file, because it is zero
    assert file.keys() == spectra.keys()
    for name, theirs in file.items():
        assert all(np.array_equal(spectra[name][m], theirs[m]) for m in CASES[0].orders), name
    assert not any(error.any() for error in trap_error.values())
    assert trap_error[163].shape == file["flux"][163].shape
    assert not file["mask"][163].any()


@ALL_CASES
def test_the_covariance_matrix_of_every_order_can_be_inverted(case, tree):
    """For a fit. Of the correlation of the noise the smallest eigenvalues are 0.08 to 0.25."""
    _, _, var, mask, corr, trap_error, *_ = _reduced(case, 1, tree)[0]
    for m in case.orders:
        good = ~mask[m]
        matrix = np.asarray(v2.covariance(var[m], corr[m], trap_error[m]))[np.ix_(good, good)]
        assert good.sum() > 1000 and np.array_equal(np.diag(matrix), var[m][good])
        error = np.sqrt(var[m][good])
        assert np.linalg.eigvalsh(matrix / error / error[:, None]).min() > 0.05


@ALL_CASES
def test_one_sample_for_each_detector_pixel(case):
    """The spectra have a row for each row of the detector. With rows half as far apart the same
    light is written twice, and sums of rows taken as independent have error bars 1.6 times too
    small. Here it is 1.1, which is what the spline of step six shares between neighbours."""
    calibration, order = _calibration(case), HE_ORDER[case.mode]
    lam = calibration["c6"]["wavelength"][order]
    assert lam.shape == (2048,)
    assert lam[1024] / (lam[1024] - lam[1025]) == pytest.approx(60e3 if case.mode == "WIDE" else 150e3, rel=0.05)

    # a star without lines, 18 pixels to the left of the trace, on the pixels where the map puts it
    x, y, trace = (calibration["c5"][key][order] for key in ("x", "y", "trace"))
    rows, path, star = np.arange(2048.0), x[:, 0] + trace - 18, np.zeros((2048, 2048))
    for column in range(max(int(path.min()) - 14, 0), int(path.max()) + 15):
        on = np.flatnonzero((x[:, 0] <= column) & (column <= x[:, -1]))
        row = np.interp(rows, y[on, column - x[on, 0]], rows[on], left=np.nan, right=np.nan)  # whose line it is on
        star[:, column] = np.nan_to_num(3000 * np.exp(-(((column - np.interp(row, rows, path)) / 2.3) ** 2) / 2))
    var, good = star / 2 + 150, np.zeros(star.shape, bool)

    @jax.jit
    def spectrum(image):
        strip, strip_var, mask, corr = v2.rectification(image, var, good, {0: x}, {0: y})
        flux, flux_var, *_ = v2.optimal_extraction(strip[0], strip_var[0], mask[0], trace, jnp.full(2048, -18.0))
        return flux, flux_var, corr[0]

    rng = np.random.default_rng(0)
    frames = [spectrum(star + rng.normal(size=star.shape) * np.sqrt(var)) for _ in range(30)]
    flux, flux_var = (np.array([frame[k] for frame in frames])[:, 200:1800] for k in (0, 1))
    noise = (flux - flux.mean(axis=0)) / np.sqrt(flux_var * 29 / 30)
    assert np.std(noise) == pytest.approx(1, abs=0.02)
    sums = noise.reshape(30, -1, 16).sum(axis=2) / 4
    corr = np.median(np.asarray(frames[0][2])[:, 200:1800], axis=1)
    shared = np.sqrt(1 + 2 * np.sum((1 - np.arange(1, 9) / 16) * corr))
    assert 1.05 < shared < 1.16 and np.std(sums) == pytest.approx(shared, rel=0.05)


# --- against WARP and v1.1.1 -------------------------------------------------------


def _reference(case, source, frame, order):
    """A final spectrum of WARP or v1.1.1: its even grid and its flux."""
    path = cases.need(case.product("s10", source=source, frame=frame, order=order))
    return io.read_spectrum(path)[:2]


def _spline(wavelength, flux):
    """A v2 spectrum as a function of wavelength."""
    rising = np.argsort(wavelength)
    return CubicSpline(np.asarray(wavelength)[rising], np.asarray(flux)[rising])


@dataclass(frozen=True)
class Comparison:
    """One order of v2 against a reference, after the shift between the two is taken out."""

    shift: float  # km/s, v2 minus the reference
    ratio: float  # flux, v2 over the reference
    wave: np.ndarray  # middle of each band of 0.75 A
    left: np.ndarray  # v2 over the reference in the bands, about a cubic, in per cent


def _compare(spectrum, wave, flux):
    step = wave[1] - wave[0]
    inside = np.clip(wave, spectrum.x[0], spectrum.x[-1])
    shift = e2e.frame_shift(flux, spectrum(inside)) * step
    moved = spectrum(np.clip(wave + shift, spectrum.x[0], spectrum.x[-1]))
    good = e2e.good_pixels(wave, flux[None])
    left = e2e.flatten(e2e.scaled(wave), moved / flux, good)
    n = e2e.samples_per_bin(wave, 0.75)
    ratio = np.median(moved[good] / flux[good])
    return Comparison(
        shift / wave.mean() * C, ratio, e2e.in_bins(wave, good, n), 100 * e2e.in_bins(left, good, n)
    )


@once
def _compared(case, frame, tree, source):
    """Every order of a quick frame against a reference: ``{order: Comparison}``."""
    wavelength, flux, *_ = _flat_fielded(_reduced(case, frame, tree)[0])
    return {
        m: _compare(_spline(wavelength[m], flux[m]), *_reference(case, source, frame, m))
        for m in case.orders
    }


def _band_noise(wavelength, flux, var, corr):
    """The noise in a mean over 0.75 A of one order, per cent, with the correlation of its rows."""
    rows = round(0.75 / np.median(np.abs(np.diff(wavelength))))
    good = flux > 0.3 * np.median(flux)
    one = np.median(np.sqrt(var[good]) / flux[good])
    return 100 * v2.error_of_sum(np.full(rows, one**2), corr, 0, 1 / rows)


@ALL_FRAMES
@pytest.mark.parametrize("source", ["warp", "v111"])
def test_the_final_spectra_agree_with_warp_and_v111(case, frame, source, tree):
    compared = _compared(case, frame, tree, source)
    shift = np.array([c.shift for c in compared.values()])
    if source == "v111":  # WARP is on arc-lamp wavelengths, and off by a different amount every night
        assert abs(np.median(shift)) < 0.3
    assert core.robust_sd(shift) < (0.2 if case.mode != "WIDE" else 0.8)
    # v2 sums 12 pixels on each side of the star, WARP one FWHM, about 8
    ratio = np.array([c.ratio for c in compared.values()])
    assert 1.04 < ratio.min() and ratio.max() < 1.10
    # what is left in bands of 0.75 A is less than the noise of the frame
    wavelength, flux, var, _, corr = _flat_fielded(_reduced(case, frame, tree)[0])
    against_noise = {
        m: core.robust_sd(c.left)
        / _band_noise(*(np.asarray(a[m]) for a in (wavelength, flux, var, corr)))
        for m, c in compared.items()
    }
    assert against_noise[HE_ORDER[case.mode]] < 1.1
    assert np.median(list(against_noise.values())) < 1.1


@ALL_FRAMES
def test_from_warps_image_on_the_chain_gives_warps_spectrum(case, frame, tree):
    """Steps four to ten on the image WARP made in its steps one to three, summed as WARP sums.

    What separates the final spectra beyond this is on purpose: step three takes out the offset
    of every detector row, which WARP leaves in, and step eight weights the pixels.
    """
    outdir = _reduced(case, frame, tree)[1]
    var = read_step(outdir, case.pairs[frame - 1][0], "s1")["var"]
    image = read_image(cases.need(case.product("s3", frame=frame)))
    mask = read_image(cases.need(case.product("s2", frame=frame))) != 0
    calibration = _calibration(case)
    out = pipeline._to_spectra((image, var, mask), calibration, TELLURIC_LINES)
    log = np.load(cases.need(case.product("s7_apertures")), allow_pickle=True)
    order = HE_ORDER[case.mode]
    this = frame - 1, list(log["echelleOrder"]).index(order)
    low, high = (float(log[key][this]) for key in ("apertureLow", "apertureUpp"))
    strip = np.asarray(out["s6"][0][order])
    x = np.arange(strip.shape[1]) - np.asarray(calibration["c5"]["trace"][order])[:, None]
    part = np.clip(np.minimum(x + 0.5, high) - np.maximum(x - 0.5, low), 0, 1)
    wavelength = np.asarray(out["s9"][0][order])
    summed = _spline(wavelength, (part * strip).sum(axis=1))
    c = _compare(summed, *_reference(case, "warp", frame, order))
    flux, spectrum_var = np.asarray(out["s8"][0][order]), np.asarray(out["noise"][0][order])
    assert abs(c.ratio - 1) < 0.005
    noise = _band_noise(wavelength, flux, spectrum_var, np.asarray(out["noise"][1][order]))
    assert core.robust_sd(c.left) < 0.5 * noise


# --- every kind of input -------------------------------------------------------------


def _against(ours, theirs, orders):
    """One v2 result against another, by order, after the flat."""
    out, ours, theirs = {}, _flat_fielded(ours), _flat_fielded(theirs)
    for m in orders:
        spectrum = _spline(theirs[0][m], theirs[1][m])
        wave = np.linspace(spectrum.x[5], spectrum.x[-6], spectrum.x.size - 10)
        out[m] = _compare(_spline(ours[0][m], ours[1][m]), wave, spectrum(wave))
    return out


@ALL_FRAMES
def test_a_frame_without_a_sky_frame(case, frame, tree):
    """The same star on its own: no pair in time or place is needed, in any mode."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        alone = v2.reduce_frame(cases.need(case.raw(case.pairs[frame - 1][0])), _calibration(case))
    compared = _against(alone, _reduced(case, frame, tree)[0], case.orders)
    assert abs(np.median([c.shift for c in compared.values()])) < 0.1
    he = compared[HE_ORDER[case.mode]]
    assert 0.9 < he.ratio < 1.1 and core.robust_sd(he.left) < 1.0


def test_a_frame_without_a_sky_frame_has_settings_of_its_own(tmp_path):
    """Step three then fits a surface as well, and step eight takes the background off."""
    case = CASES[0]
    calibration, ((image, header), _) = _calibration(case), _raw(case, 1)
    steps = ("s1", "s2", "s3", "s6", "s7", "s8")
    final = v2.reduce_frame((image, header), calibration, outdir=tmp_path, steps=steps)
    wrote = {label: tuple(read_step(tmp_path, header["FRAMEID"], label).values()) for label in steps}
    alone = jax.jit(v2.sky_subtraction)(image, read_noise=READ_NOISE[header["NDR"]])
    assert all(np.array_equal(a, b) for a, b in zip(wrote["s1"], alone, strict=True))
    level = jax.jit(v2.scattered_light, static_argnames=("degree", "channels"))
    alone = level(*wrote["s2"], calibration["c2"]["order_mask"], degree=2, channels=None)
    assert all(np.array_equal(a, b) for a, b in zip(wrote["s3"], alone, strict=True))
    extract = jax.jit(v2.optimal_extraction, static_argnames="background")
    strip = (part[163] for part in wrote["s6"][:3])
    star = calibration["c5"]["trace"][163], wrote["s7"][0][163]
    alone = extract(*strip, *star, background=True)
    assert all(np.array_equal(a[163], b) for a, b in zip(wrote["s8"], alone, strict=True))
    # the sky was read as often as the star, because it is from the same frame
    _, _, bad, *sky = (part[163] for part in wrote["s8"])
    _, sky_var = sky
    noise = v2.shared_noise(*sky, bad, wrote["s6"][3][163], sampling_factor(header))[0]
    kept = dict(free_spectral_range=FREE_SPECTRAL_RANGE[163], reference=calibration["c6"]["wavelength"][163])
    noise, *_ = v2.order_trimming(*[noise] * 4, **kept)
    assert sky_var.any() and np.allclose(final[8][163], (GAIN * final[6][163]) ** 2 * noise)


def test_the_sky_of_an_unequal_pair_is_scaled():
    """The sky frame counts one and a half times, and so does what comes out as the sky."""
    case = CASES[0]
    calibration, (star, (sky, sky_header)) = _some_orders(_calibration(case)), _raw(case, 1)
    short = sky_header.copy()
    short["CXPTIME"] = 200.0
    once = v2.reduce_frame(star, calibration, (sky, sky_header))
    with pytest.warns(UserWarning, match="multiplied by 1.5"):
        more = v2.reduce_frame(star, calibration, (sky, short))
    for m in (162, 163, 164):
        (flux, light, light_var), (less, longer, longer_var) = ([s[k][m] for k in (1, 7, 8)] for s in (once, more))
        # a little less, because with more noise beside the star the weights stay closer to its middle
        assert longer.sum() / light.sum() == pytest.approx(1.5, rel=0.05)
        assert np.median(longer_var / light_var) == pytest.approx(2.25, rel=0.12)
        # with it, the spectrum is that of the star's frame, whatever was subtracted
        assert np.median((less + longer) / (flux + light)) == pytest.approx(1, abs=0.01)


def _lamp_frames():
    """The raw lamp frames of the HIRES-Y set."""
    case = cases.CALIBRATION[CASES[0].calibration]
    roles = {"flat_on": "flat_on", "flat_off": "flat_off", "arc": "comp", "multihole": "multihole"}
    return {kind: [cases.need(path) for path in case.raw(role)] for kind, role in roles.items()}


@pytest.fixture(scope="module")
def own_set(tree):
    """The HIRES-Y set made from its raw lamp frames, by v2 alone. They are given last frame first:
    ``calibrate`` puts them in the order they were taken."""
    source = {kind: paths[::-1] for kind, paths in _lamp_frames().items()}
    return v2.calibrate(source, cache=tree / "own_set", **cases.OFF)


def test_a_set_made_from_raw_frames(own_set, tree):
    case = CASES[0]
    archive, raw = _calibration(case), cases.CALIBRATION[case.calibration]
    assert own_set["name"] == archive["name"] == case.calibration
    assert own_set.keys() == archive.keys()
    for label, arrays in archive.items():
        if label not in ("name", "nonlinearity", "persistence"):
            assert arrays.keys() == own_set[label].keys()
    # the tests of steps one and three wrote these files from the same raw frames
    (kept,) = (tree / "own_set").iterdir()
    assert kept.name.startswith(case.calibration + "_")
    for label in ("c1", "c3"):
        cases.need(step_path(raw.outdir, raw.name, label))
        ours = read_step(kept, case.calibration, label)
        for key, alone in read_step(raw.outdir, raw.name, label).items():
            assert np.array_equal(ours[key], alone), (label, key)
    # the archive's lamp spectra are on WARP's rows, which wander by 0.7 rows (1.4 km/s) along an order;
    # brought to the rows of the map, both lamps give the same wavelengths
    ours, theirs = (part["c6"]["wavelength"] for part in (own_set, archive))
    middle = slice(400, 1650)
    off = [np.std(C * (np.asarray(ours[m]) / np.asarray(theirs[m]) - 1)[middle]) for m in case.orders]
    assert np.median(off) < 0.15
    # the same star through both sets
    obj, sky = (case.raw(name) for name in case.pairs[0])
    spectra = v2.reduce_frame(obj, own_set, sky)
    compared = _against(spectra, _reduced(case, 1, tree)[0], case.orders)
    assert max(abs(c.shift) for c in compared.values()) < 0.3
    assert core.robust_sd(compared[163].left) < 0.25


@ALL_CASES
def test_the_map_of_a_published_set_is_completed_from_its_flat(case):
    """WARP's bad pixels are all there, and a few thousand of odd response that its wide limits let through."""
    bad, warp = np.asarray(_calibration(case)["c3"]["mask"]), read_image(cases.warp_set(case).static_bp_mask) != 0
    assert bad[warp].all()
    assert 1000 < (bad & ~warp)[4:-4, 4:-4].sum() < 5000  # without the border of reference pixels


def test_what_is_kept_is_what_was_made():
    """A calibration comes from its files on the first run too: they hold it to the bit."""
    case = CASES[1]
    made = pipeline._from_archive(cases.need(case.calibration_dir), False, False)
    kept = _calibration(case)
    assert {"nonlinearity", "persistence", *made} == kept.keys() and made["name"] == kept["name"]
    for label in ("c2", "c3", "c4", "c5", "c6", "c7"):
        ours, theirs = jax.tree.leaves(made[label]), jax.tree.leaves(kept[label])
        assert all(np.array_equal(a, b) for a, b in zip(ours, theirs, strict=True))


def test_a_calibration_is_made_once_and_kept(tmp_path, monkeypatch):
    """Made again only when an input file or the package has changed, or when asked to."""
    source, kept, made = tmp_path / "calibration_X", tmp_path / "kept", []
    source.mkdir()
    (source / "flat.fits").write_bytes(b"flat")

    def build(directory, nonlinearity, persistence):
        made.append(directory)
        arrays = {"values": np.full(3, float(len(made)))}
        return {"name": "the_set", **dict.fromkeys(("c2", "c3", "c4", "c5", "c6", "c7"), arrays)}

    def calibrate(**how):
        calibration = v2.calibrate(source, cache=kept, **how)
        settings = "nonlinearity", "persistence"
        assert calibration.keys() == {"name", *settings, "c2", "c3", "c4", "c5", "c6", "c7"}
        assert [calibration[key] for key in settings] == [how.get(key, True) for key in settings]
        return len(made), int(calibration["c6"]["values"][0]), len(list(kept.iterdir()))

    monkeypatch.setattr(pipeline, "_from_archive", build)
    assert calibrate() == (1, 1, 1)
    assert calibrate() == (1, 1, 1)
    (folder,) = kept.iterdir()
    assert folder.name.startswith("calibration_X_") and step_path(folder, "the_set", "c6").exists()
    # a hidden file is not an input
    (source / ".DS_Store").write_bytes(b"finder")
    assert calibrate() == (1, 1, 1)
    # asked to
    assert calibrate(rebuild=True) == (2, 2, 1)
    # files that this function did not write, as the test of a single step leaves them
    fits.delval(step_path(folder, "the_set", "c6"), "MADEFROM")
    assert calibrate() == (3, 3, 1)
    # a change of the package: the directory is replaced
    files = pipeline._files
    package = Path(pipeline.__file__).parents[1]
    changed = lambda d: files(d) + [("new.py", source / "flat.fits")] * (Path(d) == package)  # noqa: E731
    monkeypatch.setattr(pipeline, "_files", changed)
    assert calibrate() == (4, 4, 1)
    assert calibrate() == (4, 4, 1)
    # with the lamp frames corrected for nonlinearity only it is another set, beside the first
    assert calibrate(persistence=False) == (5, 5, 2)
    assert calibrate(persistence=False) == (5, 5, 2)
    assert calibrate() == (5, 4, 2)
    # and so it is with the lamp frames as they are
    assert calibrate(**cases.OFF) == (6, 6, 3)
    assert calibrate(**cases.OFF) == (6, 6, 3)
    assert calibrate(persistence=False) == (6, 5, 3)
    # the traps go by the light, so their correction needs the other one
    with pytest.raises(ValueError, match="switch both off"):
        calibrate(nonlinearity=False)
    # one byte of an input file: another set again
    (source / "flat.fits").write_bytes(b"flaT")
    assert calibrate() == (7, 7, 4)


# --- the raw frames corrected for nonlinearity --------------------------------------------------


def _recorded(charge, header):
    """What the detector records of steady light, from the formula that step ``_r1`` solves."""
    loss = np.polynomial.Polynomial(LOSS)((np.arange(2048) - 1023.5) / 1024)
    return charge * (1 - loss * (1 + (header["NDR"] + 1) * READ_TIME / header["CXPTIME"]) * charge)


@ALL_CASES
def test_nonlinearity_is_undone_in_every_frame(case, tmp_path):
    """The frames are taken for the charge that was collected. Recorded by a detector that is not
    linear, all of them, and the published flat with them, they have to give the same spectra."""
    raw, truth = _raw(case, 1), _calibration(case)
    published = cases.warp_set(case)
    folder = tmp_path / "set"
    shutil.copytree(cases.need(case.calibration_dir), folder)
    lamp = fits.getheader(published.flat)
    flat = _recorded(1e4 * cases.flat(case), lamp) / 1e4  # 1 is 10,000 ADU
    fits.writeto(folder / published.flat.name, flat, lamp, overwrite=True)
    calibration = v2.calibrate(folder, persistence=False)

    frames = [(_recorded(image, header), header) for image, header in raw]
    steps = ("r1", "sky_r1", "sky_s10")
    ours = v2.reduce_frame(frames[0], calibration, frames[1], outdir=tmp_path / "on", steps=steps)
    theirs = v2.reduce_frame(raw[0], truth, raw[1], outdir=tmp_path / "off", steps=steps[2:])
    name = case.pairs[0][0]
    for label, (image, _) in zip(steps, raw, strict=False):
        back, saturated = read_step(tmp_path / "on", name, label).values()
        assert np.allclose(back, image, rtol=1e-9, atol=1e-6) and saturated.sum() < 10
    sky, sky_theirs = (read_step(tmp_path / d, name, "sky_s10").values() for d in ("on", "off"))
    for a, b in (*zip(ours, theirs, strict=True), *zip(sky, sky_theirs, strict=True)):
        assert all(np.allclose(a[m], b[m], rtol=1e-6, atol=1e-4) for m in case.orders)
    # the files say so, and a detector that is not linear matters
    assert all(fits.getheader(path)["NONLIN"] is True for path in _final_files(tmp_path / "on"))
    assert not any("NONLIN" in fits.getheader(path) for path in _final_files(tmp_path / "off"))
    left = v2.reduce_frame(frames[0], v2.calibrate(folder, **cases.OFF), frames[1])
    left, truth = _flat_fielded(left)[1], _flat_fielded(theirs)[1]
    middle = [left[m].size // 2 for m in case.orders]
    change = [left[m][k] / truth[m][k] - 1 for m, k in zip(case.orders, middle, strict=True)]
    assert 0.008 < np.median(change) < 0.03


def test_nonlinearity_of_a_set_made_from_raw_frames(own_set, tree):
    """Every lamp frame is corrected. A published flat, corrected as an average, comes out the same to 0.2 %."""
    case, source = CASES[0], _lamp_frames()
    corrected = v2.calibrate(source, cache=tree / "own_set", persistence=False)
    assert corrected["nonlinearity"] and len(list((tree / "own_set").iterdir())) == 2
    (folder,) = (tree / "own_set").glob("*_r1")
    masters = read_step(folder, case.calibration, "c1")
    step = jax.jit(v2.nonlinearity)
    frames = [step(read_image(path), 1, 300.0)[0] for path in source["multihole"]]
    alone = jax.jit(v2.frame_combination)(np.stack(frames), read_noise=READ_NOISE[1])
    assert np.array_equal(masters["multihole"], alone[0])
    archive = v2.calibrate(case.calibration_dir, persistence=False), _calibration(case)
    ours, theirs = ([part["c4"]["flat"] for part in pair] for pair in ((corrected, own_set), archive))
    for low, high, least in ((0.1, 0.3, 0.002), (0.6, 0.8, 0.009), (1.2, 1.6, 0.018)):
        use = np.all([(flat > low) & (flat < high) for flat in (*ours, *theirs)], axis=0)
        gained = [np.median(after[use] / before[use]) - 1 for after, before in (ours, theirs)]
        assert min(gained) > least and abs(gained[0] - gained[1]) < 0.002


def test_a_calibration_and_its_frames_are_corrected_alike(monkeypatch):
    """What ``calibrate`` returned says whether, and ``reduce`` refuses to be told otherwise. A set that
    is not calibrated yet is made as asked: with both corrections, unless one or both are switched off."""
    frame, off = cases.need(CASES[0].raw(CASES[0].pairs[0][0])), _calibration(CASES[0])
    on = {**off, "nonlinearity": True, "persistence": True}
    for step in ("nonlinearity", "persistence"):
        for calibration, asked in ((off, True), (on, False)):
            with pytest.raises(ValueError, match=f"was made with {step}={not asked}"):
                v2.reduce(frame, calibration, **{step: asked})
    with pytest.raises(ValueError, match="without the other frames of the night"):
        v2.reduce_frame(frame, on)
    made = []

    def calibrate(source, nonlinearity=True, persistence=True):
        made.append((nonlinearity, persistence))
        return {**off, "nonlinearity": nonlinearity, "persistence": persistence}

    monkeypatch.setattr(pipeline, "calibrate", calibrate)
    monkeypatch.setattr(pipeline, "replayed", lambda lines, calibration: nullcontext((lines, [])))
    for how in ({}, {"persistence": True}, {"persistence": False}, cases.OFF):
        v2.reduce([], CASES[0].calibration_dir, **how)
    assert made == [(True, True), (True, True), (True, False), (False, False)]


def test_a_saturated_star():
    """A bright star is saturated in the middle of its orders in 100 s, and in 25 s it is not. The rows
    are flagged in which it is, with a Warning. In the others the two exposures agree."""
    calibration = v2.calibrate(cases.need(CASES[0].calibration_dir), persistence=False)
    paths = cases.star_frames("saturated")
    with pytest.warns(UserWarning) as seen:
        long = v2.reduce_frame(paths[0], calibration, paths[1])
    (message,) = (str(w.message) for w in seen if w.category is UserWarning)
    assert message.startswith(f"{paths[0].stem}: 2") and "pixels are saturated" in message
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        short = v2.reduce_frame(paths[2], calibration, paths[3])
    for m, flagged in ((163, 291), (173, 429)):
        assert not short[3][m].any() and long[3][m].sum() == pytest.approx(flagged, rel=0.1)
        assert np.all(long[1][m][long[3][m]] == 0)
        ratio, row = np.where(long[3][m], np.nan, long[1][m] / short[1][m]), np.arange(long[1][m].size)
        good = np.isfinite(ratio)
        left = ratio / np.polyval(np.polyfit(row[good], ratio[good], 3), row) - 1
        beside = np.convolve(long[3][m], np.ones(101), "same") > 0
        assert abs(np.nanmean(left[beside])) < 0.005 and np.nanstd(left[beside]) < 0.015


# --- the raw frames with what the traps did to them undone ---------------------------------------


def test_the_lamp_frames_too(tmp_path, monkeypatch):
    """Step one of a set from raw frames combines what comes out of the replay of the night, and the
    set is made again when any other frame of that night has changed."""
    source = {kind: paths[:2] for kind, paths in _lamp_frames().items()}

    class Enough(Exception):
        pass

    @contextmanager
    def followed(lines):
        light = tmp_path / "light.fits"
        header = fits.getheader(lines[0][0])
        header["PERSIST"] = True
        image = np.full((2048, 2048), 7.0, np.float32)
        hdus = [fits.PrimaryHDU(image, header), *(fits.ImageHDU(image) for _ in range(2))]
        fits.HDUList([*hdus, fits.ImageHDU(np.uint8(0 * image))]).writeto(light)
        assert sorted(map(sorted, lines)) == sorted(map(sorted, source.values()))
        yield [(light,) * len(line) for line in lines], ["a frame is missing"]

    def combined(frames, **_):
        assert (frames == 7.0).all()
        raise Enough

    monkeypatch.setattr(pipeline, "replayed", followed)
    monkeypatch.setattr(pipeline, "frame_combination", combined)
    monkeypatch.setattr(pipeline, "jit", lambda function, **_: function)
    with pytest.raises(Enough), pytest.warns(match="a frame is missing"):
        v2.calibrate(source, cache=tmp_path / "kept")

    star, made = tmp_path / "star.fits", []
    star.write_bytes(b"a star")
    arrays = {label: {"values": np.zeros(3)} for label in ("c2", "c3", "c4", "c5", "c6", "c7")}
    build = lambda *_: made.append(1) or {"name": "the_set", **arrays}  # noqa: E731
    monkeypatch.setattr(pipeline, "_from_raw_frames", build)
    monkeypatch.setattr(pipeline, "night_of", lambda paths: [*paths, star])
    for changed, times in ((False, 1), (False, 1), (True, 2)):
        if changed:
            star.write_bytes(b"another star")
        v2.calibrate(source, cache=tmp_path / "kept")
        assert len(made) == times


def test_the_switches_of_the_command_line(monkeypatch):
    log, asked = logging.getLogger("decanter"), []
    monkeypatch.setattr(log, "handlers", [])
    monkeypatch.setattr(log, "level", log.level)
    monkeypatch.setattr(night, "reduce", lambda *_, **how: asked.append(how))
    off = "--no-persistence", "--no-nonlinearity"
    for switches in ([], ["--persistence"], off[:1], off):
        monkeypatch.setattr(sys, "argv", ["night", "list", "raw", "set", "out", *switches])
        with warnings.catch_warnings():
            night.main()
    settings = [(how["nonlinearity"], how["persistence"]) for how in asked]
    assert settings == [(None, None), (None, True), (None, False), (False, False)]


def _caught(frames, traps):
    """What the detector records of frames whose light is known, one after the other on empty traps."""
    held, before, last, out = np.zeros(traps["room"].shape), np.zeros(traps["share"].shape), None, []
    fill = jax.jit(r2._fill, static_argnames="pieces")
    for light, header in frames:
        after, dark, ahead, exposure = r2.light_times(header, last)
        held, keep = fill(held, before, after, traps), np.exp(-dark / traps["release"])
        held = held * keep / (1 + traps["haste"] * held / traps["room"] * (1 - keep))
        before = np.asarray(r2._without_hits(jnp.asarray(light))) / exposure
        start = fill(held, before, ahead, traps, pieces=r2.PIECES)
        held, last = fill(start, before, exposure, traps, pieces=r2.PIECES), header
        out.append(np.asarray(light - (held - start).sum(axis=0)))
    return out


@pytest.fixture(scope="module")
def with_traps(tmp_path_factory):
    """A star at A, B, B, A, the first of its night. The frames are taken for its light, and recorded by
    a detector with traps, and that is not linear: the light with its headers, a calibration, and the
    paths of the recorded frames, each with its sky frame."""
    paths = cases.star_frames("seven_ABBA")[:4]
    names = [path.stem for path in paths]
    frames = [(read_image(path), fits.getheader(path)) for path in paths]
    kelvin = np.median([header["T_ARRAY"] for _, header in frames])
    night = tmp_path_factory.mktemp("night")
    for charge, (_, header) in zip(_caught(frames, r2.trap_map(kelvin)), frames, strict=True):
        image = np.float32(_recorded(charge, header))
        fits.writeto(night / f"{header['FRAMEID']}.fits", image, header)
    source = cases.warp_set(CASES[0]).flat.parent.parent / "calibration_LCO25c_setting4_HIRES-Y100"
    truth = v2.calibrate(cases.need(source), **cases.OFF)
    lines = [(night / f"{a}.fits", night / f"{b}.fits") for a, b in (names[:2], names[2:], names[:1:-1])]
    return frames, truth, lines


@pytest.fixture
def silent_star(monkeypatch):
    """The frames that ``with_traps`` takes for light hold an afterglow of their own, because a real
    detector made them. It says nothing about the traps, so the star is not asked for their strength."""
    monkeypatch.setattr(replay, "strength", lambda sums, slit, shape: np.ones(shape))


def test_persistence_is_undone_in_every_frame(tmp_path, with_traps, silent_star):
    """The recorded frames have to give the spectra of the light."""
    frames, truth, lines = with_traps
    names = [header["FRAMEID"] for _, header in frames]
    settings = {"nonlinearity": True, "persistence": True}
    with pytest.warns(match=f"{names[0]}, a star, is the first frame of the night"):
        steps = "r2", "sky_r2", "s1", "sky_s10"
        ours = v2.reduce(lines, truth | settings, outdir=tmp_path / "out", steps=steps)
    for line, (a, b) in enumerate(((0, 1), (2, 3), (3, 2))):
        theirs = v2.reduce_frame(frames[a], truth, frames[b])
        for m in (160, 163, 175, 184):
            good = ~(ours.mask[m][line] | theirs[3][m])
            left = ((ours.flux[m][line] - theirs[1][m]) / np.median(theirs[1][m]))[good]
            assert good.mean() > 0.95 and abs(np.median(left)) < 1e-3 and left.std() < 5e-3
            noise = ours.var[m][line] - ours.trap_error[m][line] ** 2
            assert 1.05 < np.median((noise / theirs[2][m])[good]) < 1.6  # fewer counts were read
        (tree,) = (tmp_path / "out").glob(f"*_NO{line + 1}")
        light, sky = (read_step(tree, names[a], label) for label in ("r2", "sky_r2"))
        off = abs(light["flux"] - frames[a][0]) > 5e-3 * abs(frames[a][0]) + 2
        assert off.mean() < 1e-5  # up to 20 pixels that trap half more than their block, by 7 ADU
        first = read_step(tree, names[a], "s1")
        assert np.allclose(first["var"], light["var"] + sky["var"])
        # what the correction may be off by has its sign: the star lost light in this frame, and left an
        # afterglow in the other one. Where it is faint, that frame lost more of its own light than that
        star = light["flux"] > 3000
        assert np.median(light["error"][star]) > 50 and np.median(sky["error"][star]) < -2
        assert np.median(read_step(tree, names[a], "sky_s10")["trap_error"][163]) < -10
        assert all(fits.getheader(path)["PERSIST"] is True for path in _final_files(tree))
    # and it matters: the star lost a fifth of its light in the first frame, and less in the third
    left = [v2.reduce_frame(line[0], truth, line[1])[1][163] for line in lines[:2]]
    lost = [1 - np.median(f / np.where(t == 0, np.nan, t)) for f, t in zip(left, ours.flux[163], strict=False)]
    assert 0.15 < lost[0] < 0.35 and lost[1] < lost[0]


def test_both_corrections_are_made_by_default(tmp_path, with_traps):
    """With nothing but a frame and the directory of the set, as in the README."""
    _, truth, lines = with_traps
    with pytest.warns(match="is the first frame of the night"):
        redux = v2.reduce(lines[0][0], cases.archive_set(truth["name"]), outdir=tmp_path)
    files = _final_files(next(tmp_path.glob("*_NO1")))
    assert all(fits.getheader(path)[card] is True for path in files for card in ("NONLIN", "PERSIST"))
    assert redux.trap_error[163].any()
    # the error bar of a row holds what the correction for the traps may be off by, and is mostly that
    whole, traps = redux.var[163][0], redux.trap_error[163][0] ** 2
    assert (whole >= traps).all() and np.median(traps / whole) > 0.5


def test_a_star_is_asked_how_strong_its_traps_are(tmp_path, with_traps, monkeypatch):
    """``reduce`` gives the calibration to the replay, and the star's answer goes into its frames. The
    first one takes a third of it, so with a factor of -2 it loses all of its correction again."""
    ((_, header), *_), truth, lines = with_traps
    asked = []

    def strength(sums, slit, shape):
        asked.append(sums)
        return np.full(shape, -2.0)

    monkeypatch.setattr(replay, "strength", strength)
    settings = {"nonlinearity": True, "persistence": True}
    with pytest.warns(match="is the first frame of the night"):
        v2.reduce(lines[:1], truth | settings, outdir=tmp_path, steps=("r2",))
    charge, _ = v2.nonlinearity(read_image(lines[0][0]), header["NDR"], header["CXPTIME"])
    (tree,) = tmp_path.glob("*_NO1")
    assert np.allclose(read_step(tree, header["FRAMEID"], "r2")["flux"], charge, rtol=1e-6, atol=0.02)
    # what it was asked with: the afterglow in the second frame, in every order of the calibration
    (sums,) = asked
    assert sums.shape == (6, len(truth["c5"]["x"]), 2048, 72) and sums[1].any(axis=(1, 2)).all()


def test_the_error_of_the_trap_correction(tmp_path, with_traps, silent_star, monkeypatch):
    """With traps that are a tenth too weak every correction is a tenth too small, and that is
    ``trap_error``: in every frame and along all rows, so in the mean of them as well."""
    frames, truth, lines = with_traps

    def weak(kelvin):
        traps = r2.trap_map(kelvin)
        less = {name: traps[name] / 1.1 for name in ("share", "room")}
        return traps | less | {"error": np.full_like(traps["error"], 0.1)}

    monkeypatch.setattr(replay, "trap_map", weak)
    settings = {"nonlinearity": True, "persistence": True}
    with pytest.warns(match="is the first frame of the night"):
        ours = v2.reduce(lines, truth | settings, outdir=tmp_path)
    theirs = [v2.reduce_frame(frames[a], truth, frames[b]) for a, b in ((0, 1), (2, 3), (3, 2))]
    for m in (160, 163, 175, 184):
        light = np.stack([frame[1][m] for frame in theirs])
        good = ~(ours.mask[m] | np.stack([frame[3][m] for frame in theirs])).any(axis=0)
        off, known = ((light - ours.flux[m])[:, good], ours.trap_error[m][:, good])
        level = np.median(light, axis=1)
        assert (np.median(off, axis=1) > 0.008 * level).all()  # up to 2 % of the star are missing
        # a little more is missing, because that light fills traps as well: a quarter of it is caught in
        # the first frame, when they are empty, and less in the others
        limit = np.array([0.3, 0.25, 0.25]) * np.median(off, axis=1)
        assert (abs(np.median(off - known, axis=1)) < limit).all()
        assert abs((off - known).mean()) < 0.25 * off.mean()
        # the noise is not to blame for it, and does not know of it
        var = ours.var[m] - ours.trap_error[m] ** 2
        noise = v2.error_of_sum(var[:, good], ours.corr[m], 0, 1 / good.sum())
        assert (off.mean(axis=1) > 10 * noise).all()
        # it is in the whole variance, and the error of the mean of all rows is little else
        whole = v2.error_of_sum(ours.var[m][:, good], ours.corr[m], known, 1 / good.sum())
        assert np.allclose(whole, np.hypot(noise, known.mean(axis=1)))
        # the sky is off by what the correction of its own frame lacks, and its variance knows that too
        sky, sky_var = (np.stack([frame[k][m] for frame in theirs])[:, good] for k in (7, 8))
        off = np.median(ours.sky[m][:, good] - sky, axis=1)
        error = np.median(np.sqrt(ours.sky_var[m][:, good]), axis=1)
        assert (off > 0).all() and (off < 2 * error).all()
        assert (error > 1.5 * np.median(np.sqrt(sky_var), axis=1))[off > 100].all()
    path = next(tmp_path.glob("*_NO2/onedspec/**/*_m163_*.fits"))
    with fits.open(path) as hdus:
        kept, written = ours.trap_error[163][1], hdus["TRAP_ERROR"].data
        assert np.median(written) == pytest.approx(np.median(kept), rel=1e-2)


def test_a_frame_after_both_corrections_is_not_written_as_r1(tmp_path):
    """The replay of a night hands on what comes out of ``_r2``. There is no ``_r1`` of it to write."""
    case = CASES[0]
    calibration = _calibration(case) | {"nonlinearity": True, "persistence": True}
    frames = [
        (image, header, abs(image) + 9, 0.01 * image, image > 5e4) for image, header in _raw(case, 1)
    ]
    how = dict(sky=frames[1], outdir=tmp_path)
    pair = v2.reduce_frame(frames[0], calibration, **how, steps=("r2", "sky_r2"))
    alone = v2.reduce_frame(frames[0], calibration)  # its sky is the light beside the star
    for _, flux, var, bad, _, trap_error, _, sky, sky_var in (pair, alone):
        ratio = (trap_error[163] / flux[163])[~bad[163]]
        assert np.median(ratio) == pytest.approx(0.01, rel=0.02)
        assert (var[163] > trap_error[163] ** 2)[~bad[163]].all()
        assert (sky_var[163] > (0.0099 * sky[163]) ** 2)[~bad[163]].all()
    for (image, _, *errors, _), label in zip(frames, ("r2", "sky_r2"), strict=True):
        wrote = read_step(tmp_path, case.pairs[0][0], label)
        assert all(map(np.array_equal, wrote.values(), (image, *errors)))
    for label in ("r1", "sky_r1"):
        with pytest.raises(KeyError, match=label):
            v2.reduce_frame(frames[0], calibration, **how, steps=(label,))


def _some_orders(calibration, orders=(162, 163, 164)):
    """A calibration with a few orders, for a chain that is ten times faster."""

    def pick(arrays):
        return {
            key: {m: a[m] for m in orders} if isinstance(a, dict) else a for key, a in arrays.items()
        }

    return {**calibration, "c5": pick(calibration["c5"]), "c6": pick(calibration["c6"])}


def test_warnings():
    """Each trap is reported once, by name, and the frame is reduced all the same."""
    case = CASES[0]
    calibration, ((image, header), (sky, sky_header)) = _some_orders(_calibration(case)), _raw(case, 1)
    obj_name, sky_name = case.pairs[0]

    def caught(header, sky_header):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            flux = v2.reduce_frame((image, header), calibration, (sky, sky_header))[1][163]
        assert np.isfinite(flux).all()
        found = [w for w in seen if w.category is UserWarning]
        # each points at the line that called reduce_frame; that of step one points into the pipeline
        assert all(w.filename == __file__ for w in found if "multiplied by" not in str(w.message))
        return [str(w.message) for w in found]

    def changed(header, **cards):
        header = header.copy()
        header.update(cards)
        return header

    assert caught(header, sky_header) == []
    (same_nod,) = caught(header, changed(sky_header, NODPOS="A2"))
    assert obj_name in same_nod and sky_name in same_nod and "subtracted from itself" in same_nod
    assert caught(changed(header, NODPOS="NA"), changed(sky_header, NODPOS="NA")) == []
    (unequal,) = caught(header, changed(sky_header, CXPTIME=200.0))
    assert sky_name in unequal and "multiplied by 1.5" in unequal
    (other_set,) = caught(changed(header, SETTING=4), sky_header)
    assert "setting4" in other_set and "setting2" in other_set


@pytest.mark.parametrize("error, warned", [(0.2, False), (0.5, True)])
def test_wavelengths_too_poor_for_a_frame_with_a_star(error, warned, monkeypatch):
    """On 61 nights step nine's error is below 0.18 km/s in every frame with a star, 4,479 of them,
    and 0.5 and 0.6 km/s in two without one."""
    case, step_nine = CASES[0], pipeline.wavelength_calibration
    frames = _some_orders(_calibration(case)), _raw(case, 1)
    poor = lambda *spectra: (*step_nine(*spectra)[:2], jnp.full(3, error))  # noqa: E731
    monkeypatch.setattr(pipeline, "wavelength_calibration", poor)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v2.reduce_frame(frames[1][0], frames[0], frames[1][1])
    messages = [str(w.message) for w in caught if w.category is UserWarning]
    asked = f"to {error:.1f} km/s only. Is there a star in this frame?"
    assert [message.endswith(asked) for message in messages] == [True] * warned


def test_a_pair_without_a_star(tmp_path):
    """Two frames at the same nod position: a Warning for that, one when no line is left, and one
    for the orders in which nothing was measured. Their files hold zeros, all flagged."""
    case = CASES[0]
    calibration, ((image, header), _) = _calibration(case), _raw(case, 1)
    with pytest.warns(UserWarning) as seen:
        frames = (image, header), calibration, (image, header)
        _, flux, _, mask, *_ = v2.reduce_frame(*frames, outdir=tmp_path)
    messages = [str(w.message) for w in seen if w.category is UserWarning]
    assert len(messages) == 3 and "itself" in messages[0] and "Is there a star" in messages[1]
    assert "no row of orders 159, 160" in messages[2] and "184 is a measurement" in messages[2]
    assert np.abs(flux[163]).max() == 0 and mask[163].all()
    files = _final_files(tmp_path)
    assert len(files) == len(case.orders)
    for path in files:
        with fits.open(path) as hdus:
            assert not hdus[0].data.any() and not hdus["ERROR"].data.any() and hdus["MASK"].data.all()


# --- gradients --------------------------------------------------------------------------


@pytest.mark.parametrize("nonlinearity", [False, True])
def test_a_gradient_goes_from_the_raw_pixels_to_the_final_spectrum(nonlinearity):
    """The pipeline is JAX from end to end: how one value near He I changes with every raw pixel.

    What has no slope is a decision: which pixels are hits or bad, which pixel is the median of
    several, which telluric line is too weak. They stay as they are for a small enough step.
    """
    case = CASES[0]
    settings = {"nonlinearity": nonlinearity, "persistence": False}
    calibration = v2.calibrate(cases.need(case.calibration_dir), **settings)
    calibration, ((image, header), (sky, sky_header)) = _some_orders(calibration), _raw(case, 1)
    # many raw pixels hold the same number, and where two of them are the median its slope is not
    # defined (it makes 0.3 % here), so no two may be equal
    image = image + 0.01 * np.random.default_rng(1).random(image.shape)
    final = v2.reduce_frame((image, header), calibration, (sky, sky_header))
    row = int(np.argmin(np.abs(final[0][163] - HE)))

    def value(image, flat):
        """Flux of the sample nearest to He I, and the mean shift of all wavelengths in km/s."""
        used = {**calibration, "c7": {"flat": flat}}
        wavelength, flux, *_ = v2.reduce_frame((image, header), used, (sky, sky_header))
        shift = jnp.concatenate([wavelength[m] / final[0][m] - 1 for m in wavelength]).mean()
        return flux[163][row], C * shift

    flat = jnp.asarray(calibration["c7"]["flat"])
    (flux, shift), pull = jax.vjp(value, jnp.asarray(image), flat)
    assert np.isclose(flux, final[1][163][row], rtol=1e-9) and abs(shift) < 1e-9
    by_image, by_flat = pull((1.0, 0.0))
    of_shift, _ = pull((0.0, 1.0))
    assert all(np.isfinite(g).all() for g in (by_image, by_flat, of_shift))
    # a brighter star gives as much more light. How bright the flat lamp was does not matter: what
    # the flat takes off, the blaze gives back
    star = image - sky
    assert np.isclose((by_image * star).sum(), flux, rtol=0.02)
    assert abs((by_flat * flat).sum()) < 0.01 * flux < abs(by_flat * flat).sum()
    # and against a small step, in which every pixel moves by its own amount. Step seven takes a
    # thousand medians in each order, and the smaller the step, the fewer of them move on to another
    # pixel on the way. A single wavelength is rounded too coarsely for that, their mean is not.
    towards = np.random.default_rng(0).normal(size=image.shape) * star
    ahead, behind = (value(image + t * towards, flat) for t in (3e-8, -3e-8))
    for k, (gradient, limit) in enumerate(((by_image, 1e-5), (of_shift, 1e-4))):
        slope = float(ahead[k] - behind[k]) / 6e-8
        assert slope != 0 and np.isclose((gradient * towards).sum(), slope, rtol=limit), k


# --- the files ------------------------------------------------------------------------------


def _final_files(outdir):
    return sorted((outdir / "onedspec" / "VAC_flux" / "fsr1.30").glob("*.fits"))


@ALL_FRAMES
def test_the_files_the_helium_analysis_reads(case, frame, tree):
    outdir = _reduced(case, frame, tree)[1]
    flux, var, bad, sky, sky_var = read_step(outdir, case.pairs[frame - 1][0], "s8").values()
    sky_header = _raw(case, frame)[1][1]
    wavelength = read_step(outdir, case.pairs[frame - 1][0], "s9")["wavelength"]
    strips = read_step(outdir, case.pairs[frame - 1][0], "s6")["corr"]
    center = read_step(outdir, case.pairs[frame - 1][0], "s7")["center"]
    calibration = _calibration(case)
    flat, strip = calibration["c7"]["flat"], calibration["c5"]
    names = [f"{case.target}_NO{frame}_m{m}_fsr1.30_VAC.fits" for m in case.orders]
    assert [path.name for path in _final_files(outdir)] == names  # WARP's own names
    for m, path in zip(case.orders, _final_files(outdir), strict=True):
        with fits.open(path) as hdus:
            header, data = hdus[0].header, hdus[0].data
            names = ["ERROR", "MASK", "CORR", "BLAZE", "SKY", "SKY_ERROR"]
            assert [hdu.name for hdu in hdus[1:]] == names
            error, mask, shared, level, light, light_error = (hdu.data for hdu in hdus[1:])
        assert data.shape == error.shape == mask.shape == level.shape == (header["NAXIS1"],)
        assert (header["BUNIT"], header["UNITS"], header["GAIN"]) == ("electron", "electrons", GAIN)
        assert np.isfinite(data).all() and np.isfinite(error).all() and (error > 0).all()
        # everything the analysis takes from WARP's header is here, and the same
        warp = fits.getheader(cases.need(case.product("s10", frame=frame, order=m)))
        for key in ("DATE-OBS", "UT-STR", "CXPTIME", "NODPOS", "NODOFS1", "RA", "DEC", "FRAMEID", "OBJECT"):
            assert header[key] == warp[key], key
        # the grid ends where WARP's does
        grid = header["CRVAL1"] + (np.arange(data.size) + 1 - header["CRPIX1"]) * header["CDELT1"]
        ends = _reference(case, "warp", frame, m)[0][[0, -1]]
        if m not in (case.orders[0], case.orders[-1]):
            assert np.abs(grid[[0, -1]] - ends).max() < 2 * max(warp["CDELT1"], header["CDELT1"])
        # every sample is the spectrum at its wavelength, away from the rows that had to be filled
        if not bad[m][(wavelength[m] > grid[0]) & (wavelength[m] < grid[-1])].any():
            assert not mask.any()
            expected = blaze(flat, strip["x"][m], strip["y"][m], strip["trace"][m] + center[m])
            electrons = GAIN * np.asarray(expected)
            assert np.allclose(level, np.interp(grid, wavelength[m][::-1], expected[::-1]), rtol=1e-6)
            assert np.allclose(data, _spline(wavelength[m], electrons * flux[m])(grid), rtol=1e-4, atol=0.05)
            noise = flux[m], var[m], bad[m], strips[m], sampling_factor(header)
            total, corr = v2.shared_noise(*noise, expected)
            lower, expected = interpolated(np.asarray(corr))
            assert np.allclose(shared, expected, atol=1e-6)
            total = np.interp(grid, wavelength[m][::-1], (electrons**2 * total)[::-1])
            assert np.allclose(error, np.sqrt(lower * total), rtol=1e-4)
            assert np.allclose(light, _spline(wavelength[m], electrons * sky[m])(grid), rtol=1e-4, atol=0.05)
            noise = sky[m], sky_var[m], bad[m], strips[m], sampling_factor(sky_header)
            total = electrons**2 * v2.shared_noise(*noise)[0]
            total = np.interp(grid, wavelength[m][::-1], total[::-1])
            assert np.allclose(light_error, np.sqrt(lower * total), rtol=1e-4)


@ALL_FRAMES
def test_the_header_gives_the_true_wavelength_of_each_sample(case, frame, tree):
    """Read by the FITS standard, where the first sample is pixel one, by a reader of its own.

    The lines of the air must then be at rest. One sample is 2 km/s in HIRES and 5 in WIDE.
    """
    wavelength, flux, var, mask = {}, {}, {}, {}
    for m, path in zip(case.orders, _final_files(_reduced(case, frame, tree)[1]), strict=True):
        with fits.open(path) as hdus:
            pixel = np.arange(1.0, hdus[0].data.size + 1)
            wavelength[m] = WCS(hdus[0].header).all_pix2world(pixel, 1)[0] * 1e10  # from metres
            flux[m] = hdus[0].data.astype(float)
            var[m], mask[m] = hdus["ERROR"].data.astype(float) ** 2, hdus["MASK"].data != 0
    corr = {m: np.zeros((1, f.size)) for m, f in flux.items()}
    _, plane, _ = v2.wavelength_calibration(flux, var, mask, corr, wavelength, TELLURIC_LINES)
    assert abs(plane[0]) < (0.3 if case.mode == "WIDE" else 0.1)


def test_every_frame_of_a_set_has_the_same_grid(tree):
    """The analysis takes the wavelengths of a night from its first frame."""
    case = CASES[1]
    paths = [_final_files(_reduced(case, i, tree)[1]) for i in (1, 2)]
    keys = ("NAXIS1", "CRVAL1", "CRPIX1", "CDELT1")
    for pair in zip(*paths, strict=True):
        first, second = (fits.getheader(path) for path in pair)
        assert all(first[key] == second[key] for key in keys)
        assert first["VELSHIFT"] != second["VELSHIFT"]


def test_a_masked_row_is_filled_and_flagged(tmp_path):
    row = np.arange(4095)
    wavelength = 10870 - 0.035 * row  # falls along the rows, as in every order
    truth = lambda lam: 1000 + 50 * np.sin(lam / 3)  # noqa: E731
    mask = np.zeros(row.size, bool)
    mask[1000:1010] = True
    flux = np.where(mask, 0.0, truth(wavelength))
    level = 1.2 - (row / 4000 - 0.5) ** 2
    nothing = np.zeros(row.size)  # an order in which no row is a measurement
    out = {
        "s8": (
            {163: flux, 164: nothing},
            None,
            {163: mask, 164: nothing == 0},
            {163: 0.1 * flux, 164: nothing},
            None,
        ),
        "s9": ({163: wavelength, 164: wavelength / 164 * 163}, None, None),
        "noise": (
            {163: np.where(mask, 0.0, 4.0), 164: nothing},
            dict.fromkeys((163, 164), np.zeros(21)),
            {163: np.where(mask, 0.0, 1.0), 164: nothing},
        ),
        "trap_error": ({163: 0.01 * flux, 164: nothing}, {163: 0.02 * flux, 164: nothing}),
        "blaze": (dict.fromkeys((163, 164), level), dict.fromkeys((163, 164), 1.7 * level)),
    }
    outdir = tmp_path / "STAR_NO1"
    lamp = {m: w * (1 + 1e-5) for m, w in out["s9"][0].items()}
    pipeline._write_spectra(outdir, fits.Header({"PERSIST": True}), out, lamp)
    path, empty = _final_files(outdir)
    with fits.open(path) as hdus:
        h, data, error, flagged = hdus[0].header, *(hdu.data for hdu in hdus[:3])
        traps, light, light_error = (hdus[name].data for name in ("TRAP_ERROR", "SKY", "SKY_ERROR"))
        assert np.allclose(traps, 0.01 * data, rtol=1e-5) and np.allclose(light, 0.1 * data, rtol=1e-5)
        electrons = 1.7 * hdus["BLAZE"].data
    grid = h["CRVAL1"] + np.arange(data.size) * h["CDELT1"]
    assert np.allclose(electrons, 1.7 * np.interp(grid, wavelength[::-1], level[::-1]))
    assert np.abs(data / electrons - truth(grid)).max() < 0.1
    # the trap error is in the error, and is not smaller between two rows
    lower = interpolated(np.zeros(21))[0]
    assert np.allclose(np.sqrt(error**2 - traps**2) / electrons, 2 * np.sqrt(lower), rtol=1e-4)
    assert np.allclose(np.sqrt(light_error**2 - (0.02 * data) ** 2) / electrons, np.sqrt(lower), rtol=1e-4)
    in_gap = np.abs(grid - wavelength[1004:1006].mean()) < 0.035 * 4.9
    assert flagged[in_gap].all() and flagged.sum() in range(10, 14)
    with fits.open(empty) as hdus:
        assert hdus[0].data.size > 2000 and not hdus[0].data.any()
        assert not hdus["ERROR"].data.any() and hdus["MASK"].data.all()


# --- many frames ------------------------------------------------------------------------------


def test_reduce_takes_frames_in_every_form(tree):
    """A list of pairs in processes of their own, a plain list, a list file, and a single image:
    each frame is the one reduced by hand, to the bit."""
    case = CASES[1]
    calibration, raw = _calibration(case), cases.need(case.raw(case.pairs[0][0])).parent
    by_hand = [_reduced(case, frame, tree)[0] for frame in (1, 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pairs = [tuple(case.raw(name) for name in pair) for pair in case.pairs]
        redux = v2.reduce(pairs, calibration, workers=2)
        plain = v2.reduce([frame for frame, _ in pairs], calibration)
        (tree / "list.txt").write_text(f"{' '.join(case.pairs[0])}\n\n{case.pairs[1][0]}\n")
        listed = v2.reduce(tree / "list.txt", case.calibration_dir, raw=raw, **cases.OFF)
        single = v2.reduce(case.raw(case.pairs[1][0]), calibration)
    assert isinstance(redux, v2.Reduction)
    assert redux._fields == (*RETURNS["s10"], "headers")
    assert [header["FRAMEID"] for header in redux.headers] == [pair[0] for pair in case.pairs]
    assert redux.headers[0]["NODPOS"] != redux.headers[1]["NODPOS"]
    for k, name in enumerate(redux._fields[:-1]):
        assert list(redux[k]) == list(case.orders), name
        for m in case.orders:
            assert isinstance(redux[k][m], np.ndarray) and redux[k][m].shape[0] == 2
            for frame in (0, 1):
                assert np.array_equal(redux[k][m][frame], by_hand[frame][k][m]), (name, m, frame)
            assert np.array_equal(plain[k][m], redux[k][m]), (name, m)
            assert np.array_equal(listed[k][m][0], by_hand[0][k][m]), (name, m)
            # the second line of the list file has no sky frame, as the single image
            assert single[k][m].shape[0] == 1 and np.array_equal(listed[k][m][1], single[k][m][0])
    assert not np.array_equal(single.flux[143][0], by_hand[1][1][143])


def test_reduce_finishes_the_other_frames_when_one_fails(tmp_path, monkeypatch):
    """Three frames of which the second fails half way and the third warns."""
    case = CASES[0]
    obj, sky = (cases.need(case.raw(name)) for name in case.pairs[0])
    row = {163: np.arange(3.0)}

    def reduce_frame(frame, calibration, its_sky=None, outdir=None, steps=()):
        (outdir / "onedspec").mkdir(parents=True)
        if its_sky is None:
            raise ValueError("array of sample points is empty")
        if frame == sky:
            warnings.warn("something about this frame", stacklevel=2)
        spectra = dict.fromkeys(RETURNS["s10"], row) | {"mask": {163: row[163] > 5}}
        return tuple(spectra.values())

    monkeypatch.setattr(pipeline, "reduce_frame", reduce_frame)
    frames, calibration = [(obj, sky), obj, (sky, obj)], {"name": set_name(fits.getheader(obj)), "c7": None}
    with pytest.raises(RuntimeError) as failure, pytest.warns(UserWarning) as seen:
        v2.reduce(frames, calibration, outdir=tmp_path)
    failed = f"{case.target}_NO2: FAILED, ValueError: array of sample points is empty"
    assert str(failure.value) == f"1 of 3 frames could not be reduced\n{failed}"
    # the others are there, the failed one left nothing, and the Warning has the name of its frame
    assert sorted(path.name for path in tmp_path.glob("*_NO*")) == [f"{case.target}_NO{i}" for i in (1, 3)]
    warned = f"{case.target}_NO3: something about this frame"
    assert [str(w.message) for w in seen] == [warned] and seen[0].filename == __file__
    assert (tmp_path / "warnings.txt").read_text().splitlines() == [warned, failed]
    # without a failure the spectra come back, a row for each frame
    for folder in tmp_path.glob("*_NO*"):
        (folder / "onedspec").rmdir()
        folder.rmdir()
    with pytest.warns(UserWarning, match=f"{case.target}_NO2: something about this frame"):
        redux = v2.reduce([frames[0], frames[2]], calibration, outdir=tmp_path)
    assert redux.flux[163].shape == (2, 3) and not redux.mask[163].any() and len(redux.headers) == 2
    with pytest.raises(FileExistsError, match="already holds frames"):
        v2.reduce([frames[0]], calibration, outdir=tmp_path)


def test_a_night_from_the_command_line(tree, cache):
    """A pair, a frame alone, a pair at one nod position and a frame that is not there, reduced in
    processes of their own."""
    case = CASES[0]
    (obj, sky), later = case.pairs[0], case.following[0]
    raw = cases.need(case.raw(later)).parent
    listfile, outdir = tree / "night.txt", tree / "night"
    listfile.write_text(f"{obj} {sky}\n{obj}\n\n{obj} {later}\nWINA00000000 {sky}\n")
    command = [sys.executable, "-m", "decanter.v2.night", listfile, raw, case.calibration_dir, outdir]
    command += ["--no-persistence", "--no-nonlinearity"]
    kept = {**os.environ, "DECANTER_CACHE": str(cache)}
    run = subprocess.run([*command, "--workers", "2"], capture_output=True, text=True, env=kept)
    # one directory per line, in the order of the list
    printed = run.stdout.splitlines()
    assert printed[0].startswith(f"calibration in {cache}") and printed[1] == f"{case.target}_NO1 {obj} {sky}"
    assert sorted(path.name for path in outdir.glob("*_NO*")) == [f"{case.target}_NO{i}" for i in (1, 2, 3)]
    # the Warning is printed with its frame, and it is in a file
    message, failure = (outdir / "warnings.txt").read_text().splitlines()
    assert message.startswith(f"{case.target}_NO3: ") and "subtracted from itself" in message
    assert printed[printed.index(f"{case.target}_NO3 {obj} {later}") + 1] == f"  WARNING: {message}"
    # the frame that could not be reduced did not stop the others, and is named
    assert failure.startswith("line 4: FAILED, FileNotFoundError") and "WINA00000000" in failure
    assert run.returncode == 1 and "1 of 4 frames could not be reduced" in run.stderr
    assert failure in run.stderr and "Traceback" in run.stdout
    # frames of two runs do not end up in one directory
    again = subprocess.run(command, capture_output=True, text=True, env=kept)
    assert again.returncode != 0 and "already holds frames" in again.stderr
    # a frame does not depend on the others: it is the one reduced alone, to the bit
    here, alone = (_final_files(d) for d in (outdir / f"{case.target}_NO1", _reduced(case, 1, tree)[1]))
    for a, b in zip(here, alone, strict=True):
        assert np.array_equal(fits.getdata(a), fits.getdata(b))


def test_the_command_prints_only_decanters_own_messages(tmp_path):
    """Other libraries log at INFO too, JAX for one when it looks for a TPU. With the root logger
    at INFO their lines came before the first frame."""
    script = tmp_path / "script.py"
    script.write_text(
        "import logging, sys\n"
        f"sys.path.insert(0, {str(Path(pipeline.__file__).parents[2])!r})\n"
        "from decanter.v2 import night\n"
        "def reduce(*args, **more):\n"
        "    logging.getLogger('jax').info('not ours')\n"
        "    logging.getLogger('decanter.v2.pipeline').info('ours')\n"
        "    assert (more['persistence'] is False) == ('--no-persistence' in sys.argv)\n"
        "night.reduce = reduce\n"
        "sys.argv = ['night', 'list.txt', 'raw', 'set', 'out', *sys.argv[1:]]\n"
        "night.main()\n"
    )
    for switch in ([], ["--no-persistence"]):
        run = subprocess.run([sys.executable, script, *switch], capture_output=True, text=True)
        assert run.returncode == 0 and run.stdout == "ours\n", run.stdout + run.stderr


#: A script that reduces two frames that are not there, in two processes. The calibration is too
#: large for the pipe of a process, as every real one is.
SCRIPT = """
import os
import signal
import sys
import time

sys.path.insert(0, {root!r})
import numpy as np

from decanter.v2 import pipeline


def die(numbered):
    os._exit(1)


def kill(numbered):
    if numbered[0] == 2:  # the other process is at work on the first line
        os.kill(os.getppid(), signal.SIGKILL)
    time.sleep(300)
    os._exit(1)


def reduce():
    calibration = {{"name": "any", "c7": np.zeros(125_000)}}
    pipeline.reduce([("a.fits", "b.fits"), ("b.fits", "a.fits")], calibration, workers=2)


"""
ENDINGS = {
    # the call as it should be: it gets to the frames
    'if __name__ == "__main__":\n    reduce()': ["2 of 2 frames could not be reduced"],
    # without that line every new process runs the script again, and dies of it
    "reduce()": ["BrokenProcessPool", "if __name__ == '__main__':"],
    # a process that dies at work, as one does that runs out of memory
    'if __name__ == "__main__":\n    pipeline._reduce_line = die\n    reduce()': ["BrokenProcessPool"],
}


@pytest.mark.parametrize("call", ENDINGS, ids=["as it should be", "no main guard", "a process dies"])
def test_a_process_that_dies_is_an_error_and_not_a_wait(call, tmp_path):
    """A script of its own with a time limit, so that one that waits for ever fails here."""
    script = tmp_path / "script.py"
    script.write_text(SCRIPT.format(root=str(Path(pipeline.__file__).parents[2])) + call + "\n")
    run = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=180)
    assert run.returncode == 1
    assert all(words in run.stderr for words in ENDINGS[call]), run.stderr[-2000:]
    assert ("if __name__ == '__main__':" in run.stderr) == (call == "reduce()")  # Python's advice


def test_no_process_is_left_of_a_run_that_is_killed(tmp_path):
    """The output of the script ends with the last of its processes, so this comes to its time limit
    when one stays."""
    script = tmp_path / "script.py"
    call = 'if __name__ == "__main__":\n    pipeline._reduce_line = kill\n    reduce()\n'
    script.write_text(SCRIPT.format(root=str(Path(pipeline.__file__).parents[2])) + call)
    run = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=180)
    assert run.returncode == -signal.SIGKILL, run.stderr[-2000:]


# --- the one plot per case -----------------------------------------------------------------------


#: Part of the order that is drawn, vacuum Angstrom.
SHOWN = {"HIRES-Y": (10820, 10846), "HIRES-J": (12319, 12345), "WIDE": (10805, 10861)}


def _plot(case, frames, title, trees):
    """The final v2 spectrum on those of WARP and v1.1.1, and its ratio to each in bands of 0.75 A."""
    vp, order, (low, high) = cases.vplot(), HE_ORDER[case.mode], SHOWN[case.mode]
    nights = {name: io.load_order(cases.need(tree), order) for name, tree in trees.items()}

    def median(night):
        """The median frame, each at a level of one over the part that is drawn."""
        seen, flux = (night["wave"] > low) & (night["wave"] < high), night["flux"][:frames]
        return np.median(flux / np.median(flux[:, seen], axis=1, keepdims=True), axis=0)

    wave, ours = nights["v2"]["wave"], median(nights["v2"])
    first = next(trees["v2"].glob(f"*_NO1/onedspec/VAC_flux/fsr1.30/*_m{order}_*.fits"))
    with fits.open(first) as hdus:
        error = hdus["ERROR"].data.astype(float)
        # a tree from before the files held them: the rows share nothing but what their spline does,
        # and the flux is after the flat, as WARP's is and as the check library reads all of them
        corr = hdus["CORR"].data if "CORR" in hdus else np.zeros(21)
        if "BLAZE" in hdus:
            error = error / hdus["BLAZE"].data / hdus[0].header["GAIN"]
    noise = _band_noise(wave, nights["v2"]["flux"][0], error**2, corr)
    noise *= 1.25 / np.sqrt(frames) if frames > 1 else 1  # of a median of the frames

    fig, (a, b) = vp.figure(nrows=2, sharex=True, gridspec_kw=dict(height_ratios=[1.7, 1]))
    b.axhspan(-noise, noise, color=vp.GRID, label="noise of v2")
    b.axhline(0, color=vp.INK2, lw=0.8)
    left = {}
    for name, color, width in (("WARP", vp.WARP, 5), ("v1.1.1", vp.V111, 2.6)):
        reference = median(nights[name])
        c = _compare(CubicSpline(wave, ours), nights[name]["wave"], reference)
        moved = f", moved by {c.shift:+.1f} km/s".replace("-", MINUS) if abs(c.shift) > 0.5 else ""
        onto_v2 = 1 + c.shift / C
        a.plot(nights[name]["wave"] * onto_v2, reference, color=color, lw=width, alpha=0.75, label=name + moved)
        b.plot(c.wave * onto_v2, c.left, "o-", color=color, ms=4, lw=1.2, label=f"v2 / {name}")
        left[name] = f"{core.robust_sd(c.left):.2f} %"
    a.plot(wave, ours, color=vp.V2, lw=1.0, label="v2")
    bottom, top = np.percentile(ours[(wave > low) & (wave < high)], [0.2, 99.5])
    a.set_ylim(bottom - 0.12 * (top - bottom), top + 0.35 * (top - bottom))
    a.set_ylabel("flux / median")
    a.legend(loc="upper left", ncols=3, columnspacing=1.6)
    b.set_xlim(low, high)
    b.set_ylim(-max(4 * noise, 0.5), max(4 * noise, 0.5))
    b.set_xlabel("vacuum wavelength [Å]")
    b.set_ylabel(f"ratio {MINUS} 1 [%]")
    b.set_title("ratio in bands of 0.75 Å", loc="left")
    b.legend(loc="upper right", ncols=3, columnspacing=1.6, bbox_to_anchor=(1.0, 1.28))
    where = "(this mode has no He I)"
    if low < HE < high:
        where = "around He I"
        for ax in (a, b):
            ax.axvline(HE, color=vp.INK, lw=0.9, ls=":")
        a.annotate("He I 10833.3", (HE, 0.03), (-5, 0), xycoords=("data", "axes fraction"), ha="right",
                   textcoords="offset points", color=vp.INK2, fontsize=9)  # fmt: skip
    vp.header(fig, test=case.name, frame=title, step="pipeline", name="final spectrum",
              what=f"Order m{order} {where} after all ten steps",
              stat=f"in 0.75 Å bands {left['WARP']} from WARP, {left['v1.1.1']} from v1.1.1, noise {noise:.2f} %")  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="pipeline")


@ALL_CASES
def test_plot_of_a_single_frame(case, tree):
    ours = _reduced(case, 1, tree)[1].parent
    title = f"NO1 ({case.pairs[0][0]} {MINUS} {case.pairs[0][1]})"
    _plot(case, 1, title, {"v2": ours, "WARP": case.tree(), "v1.1.1": case.tree("v111")})


@pytest.mark.parametrize("name", cases.DEVELOPMENT)
def test_plot_of_a_night(name):
    """The nights of the development tier, once ``decanter.reduce`` has put them in their place."""
    case = cases.DEVELOPMENT[name]
    frames = len(case.pairs)
    cases.need(case.outdir / f"{case.target}_NO{frames}")
    trees = {"v2": case.outdir, "WARP": case.tree(), "v1.1.1": case.tree("v111")}
    _plot(case, frames, f"median of {frames} frames", trees)
