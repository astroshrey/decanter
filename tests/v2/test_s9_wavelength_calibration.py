"""Step nine, ``wavelength_calibration``, against the laboratory, the star, WARP and v1.1.1.

Neither reference is a safe target here. WARP's shift between frames stops at
the end of its search range on 7 of 59 nights, and v1.1.1 drifts by 0.1 km/s
through the night this step was developed on. So the tests ask where lines of
known wavelength end up, and report the difference from the references beside
the answer. The names in brackets are the checks of
``qa/decanter_v2_validation/ALL_CHECKS.md``; the measurements and the verdicts
come from the shared check library ``tests/v2/vcheck/s9.py``,
which has its own line fit and its own line positions.

* **Lines the step never saw.** The step is given its line list without 79
  isolated water lines (129 in HIRES-J, 128 of its own lines in WIDE) and
  without everything within 10 km/s of one (20 in WIDE). Those lines are then measured in the calibrated spectra, frame by frame,
  through eight nights: at the laboratory wavelength (s9-abs), in the He I order
  too (s9-he), and still there when the night, the nod or the drift changes
  (s9-ts).
* **The star.** Its own lines, which no part of the step reads, must move through
  the night as the Earth's motion says (s9-star), alike at both nods (s9-nod-order).
* **Planted shifts** of 0.1 row to 25 km/s (s9-inj, s9-peg).
* **One frame.** The step sees one spectrum at a time, so a single image, an RV
  epoch and a frame of a time series are the same case. Frames reduced with no
  sky frame, and with one taken an hour away, must give the same answer (s9-one).
* **Synthetic spectra** with a known answer, for the error bars, bad rows,
  outlying lines, ``jit`` and ``grad``.

The input is the reference step-eight spectrum, so that the step is tested
alone. It carries no variance, no mask and no row correlation; the tests supply
them (``_inputs``). It does carry the A minus B wave that WARP's rectification
map leaves along every order; the tests of calibration step five look for it.

The last tests write the step files and the one plot per case.
"""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.interpolate import CubicSpline

from decanter.v2 import s9_wavelength_calibration as s9_module
from decanter.v2 import wavelength_calibration
from decanter.v2.io import read_step, write_step
from decanter.v2.pipeline import FREE_SPECTRAL_RANGE as FSR
from decanter.v2.s1_sky_subtraction import GAIN, READ_NOISE
from decanter.v2.s9_wavelength_calibration import (
    BEND_PRIOR,
    LINE_SCATTER,
    OH_LINES,
    TELLURIC_LINES,
    _line_shifts,
)
from tests.v2 import cases, v111
from tests.v2.vcheck import core, s9

# decanter v1.1.1, the reference these tests compare with
model = v111.module("wavecal.model")
LineTable, ThArTemplate = model.LineTable, model.ThArTemplate

C = 299792.458  # km/s
GRATING = 163 * 10825.8  # order times wavelength at the middle of the detector
MINUS = "\N{MINUS SIGN}"
#: Correlation of a row with the next 1 to 8 rows, measured by step six on its own strips.
CORR = {
    "HIRES-Y": (0.737, 0.212, -0.116, -0.114, 0.004, 0.044, 0.011, -0.013),
    "HIRES-J": (0.731, 0.201, -0.120, -0.109, 0.009, 0.043, 0.0, 0.0),
    "WIDE": (0.170, -0.094, 0.039, -0.014, 0.0, 0.0, 0.0, 0.0),
}
ORDERS = cases.ORDERS
NIGHTS = list(cases.DEVELOPMENT)
WITH_STELLAR_LINES = ["Y1", "Y2", "Y3", "Y5"]
KEY = "Y1"  # the key night: 4.3 km/s of drift, WARP pinned on 20 of 66 frames

step = jax.jit(wavelength_calibration)
line_shifts = jax.jit(_line_shifts)


# --- the input ---------------------------------------------------------------------


@cache
def _arc(name):
    """Arc-lamp vacuum wavelength of every row of a reference spectrum, ``[order, row]``."""
    case = {**cases.SCIENCE, **cases.DEVELOPMENT}[name]
    template = ThArTemplate.from_calibration(cases.warp_set(case))
    rows = fits.getheader(cases.need(case.product("s8", source="v111", order=case.orders[0])))[
        "NAXIS1"
    ]
    return np.array([template.lam(m, np.arange(1.0, rows + 1)) for m in case.orders])


def _spectra(case, key, source, frame):
    """The spectra of one frame, ``[order, row]``, and the header of the last one."""
    paths = [
        cases.need(case.product(key, source=source, frame=frame, order=m)) for m in case.orders
    ]
    read = [fits.getdata(path, header=True) for path in paths]
    return np.array([np.asarray(flux, float) for flux, _ in read]), read[-1][1]


def _grid(case, key):
    """Wavelengths of a reference spectrum that is on its own linear grid, ``[order, row]``."""
    headers = [
        fits.getheader(cases.need(case.product(key, source="v111", order=m))) for m in case.orders
    ]
    return np.array(
        [h["CRVAL1"] + (np.arange(h["NAXIS1"]) + 1 - h["CRPIX1"]) * h["CDELT1"] for h in headers]
    )


def _inputs(case, flux, wavelength):
    """``(flux, var, mask, corr, solution)`` of one frame as v2 carries them.

    The references hold only the flux. The variance is the photon noise plus the
    read noise of the 24 pixels that were summed in both frames of the pair, and
    the row correlation is step six's.
    """
    var = 0.87 * np.maximum(flux, 0) / cases.PIXEL_GAIN + 48 * (READ_NOISE[8] / GAIN) ** 2
    corr = np.tile(np.array(CORR[case.mode])[:, None], (1, flux.shape[1]))
    good = np.isfinite(flux) & (flux != 0)
    return tuple(
        {m: array[k] for k, m in enumerate(case.orders)}
        for array in (
            np.where(good, flux, 0.0),
            var,
            ~good,
            np.broadcast_to(corr, (len(flux), *corr.shape)),
            wavelength,
        )
    )


def _solve(case, flux, wavelength, lines=TELLURIC_LINES):
    """Wavelength ``[order, row]``, plane and error (m/s) of one frame."""
    found, plane, error = step(*_inputs(case, flux, wavelength), lines)
    return (
        np.array([found[m] for m in case.orders]),
        1e3 * np.asarray(plane),
        1e3 * np.asarray(error),
    )


# --- lines the step never sees -------------------------------------------------------


@cache
def _check_lines(mode):
    """Isolated telluric lines at their laboratory wavelength, ``{order: [line]}``, for the checks.

    HIRES-Y: the frozen list of the check library. HIRES-J: the lines of
    v1.1.1's HITRAN table that are deeper than 0.2 and have no neighbour within
    16 km/s. WIDE does not resolve single lines: every other line of the step's
    own list that is deeper than 0.2.
    """
    if mode == "HIRES-Y":
        return {m: np.array(v) for m, v in s9.MASTER_H2O.items()}
    if mode == "WIDE":
        lines = {
            m: TELLURIC_LINES[m][TELLURIC_LINES[m][:, 3] < -0.2, 0]
            for m in ORDERS[mode]
            if m in TELLURIC_LINES
        }
        every = np.unique(np.concatenate(list(lines.values())))[::2]
        return {m: v[np.isin(v, every)] for m, v in lines.items() if np.isin(v, every).any()}
    out = {}
    for m in ORDERS[mode]:
        low, high = FSR[m]
        near = LineTable.load().absorber_lines(low - 1, high + 1)
        lam, depth = near["lam"], near["depth"]
        close = np.abs(C * (lam[:, None] / lam - 1)) < 16
        alone = ~(close & (depth > 0.2 * depth[:, None]) & ~np.eye(lam.size, dtype=bool)).any(
            axis=1
        )
        good = (
            alone
            & (depth > 0.2)
            & (depth < 0.85)
            & (near["blend"] < 0.03)
            & (lam > low)
            & (lam < high)
        )
        if good.any():
            out[m] = lam[good]
    return out


@cache
def _unseen(mode):
    """The step's telluric list without the check lines and everything within 10 km/s of one (WIDE: 20)."""
    lines = np.concatenate(list(_check_lines(mode).values()))
    return {
        m: v[[np.min(np.abs(lines / w - 1)) * C > (20 if mode == "WIDE" else 10) for w in v[:, 0]]]
        for m, v in TELLURIC_LINES.items()
        if m in ORDERS[mode]
    }


def _velocities(case, wavelength, flux):
    """Where the check lines sit in one calibrated frame, m/s from the laboratory, ``[line]``."""
    lines = _check_lines(case.mode)
    if (
        case.mode == "WIDE"
    ):  # the library's fit needs 12 samples per line, so the step's own is used
        lines = {
            m: TELLURIC_LINES[m][np.isin(TELLURIC_LINES[m][:, 0], v)] for m, v in lines.items()
        }
        _, _, shift, weight = line_shifts(*_inputs(case, flux, wavelength), lines)
        return np.where(np.asarray(weight) > 0, 1e3 * np.asarray(shift), np.nan)
    fit = s9.line_velocities
    return np.concatenate([
        fit(wavelength[case.orders.index(m)], flux[case.orders.index(m)], v)[0] for m, v in lines.items()
    ])  # fmt: skip


# --- a night -----------------------------------------------------------------------


@cache
def _night(name):
    """Every frame of a night solved twice, with and without the check lines, and what the checks need.

    Velocities are in m/s, ``[line, frame]`` or ``[order, frame]``.
    """
    case, arc = cases.DEVELOPMENT[name], _arc(name)
    stellar = name in WITH_STELLAR_LINES
    rows, headers = [], []
    for i in range(1, len(case.pairs) + 1):
        flux, header = _spectra(case, "s8", "v111", i)
        blind, blind_plane, error = _solve(case, flux, arc, _unseen(case.mode))
        after = _velocities(case, blind, flux)
        before = after + _step_at_lines(case, arc, blind)  # on the arc-lamp wavelengths
        wave, plane, _ = _solve(case, flux, arc)
        headers.append(header)
        kept = (wave, flux) if stellar else ((), ())
        rows.append((plane, blind_plane, error, before, after, *kept))
        if i == 1:
            first = flux, wave
    plane, blind_plane, error, before, after, wave, flux = map(np.array, zip(*rows, strict=True))
    nod = np.array([str(h["NODPOS"])[0] for h in headers])
    night = dict(
        nod=nod, plane=plane, blind=blind_plane, error=error, before=before.T, after=after.T
    )
    night["first"] = first
    if stellar:
        night["berv"] = 1e3 * cases.barycentric(headers)
        night["star"] = _stellar(case, wave, flux)
        night["lines"] = _star_lines(wave, flux, night["berv"])
    return night


STELLAR_ORDERS = (162, 163, 164, 166, 168, 170, 172, 174, 176, 178)


def _only_the_star(lam):
    """True where neither the air in front of the star nor the airglow has a line, nor the star its
    He I (``lam [n]`` in Angstrom, rising)."""
    absorbers = LineTable.load().absorber_lines(lam[0], lam[-1])["lam"]
    airglow = LineTable.load().oh_lines(lam[0], lam[-1])
    use = s9.away_from(lam, absorbers)
    use &= s9.away_from(lam, airglow["lam"][airglow["I"] > 2e-3], 12.0)
    return use & s9.away_from(lam, (10832.06, 10833.26), 25.0)


def _star_lines(wavelength, flux, berv):
    """The star's lines one by one in all orders: shift, m/s ``[line, frame]``, and depth ``[line]``."""
    flux = np.where(flux != 0, flux, np.nan)
    orders = [(wavelength[:, k], flux[:, k], _only_the_star) for k in range(flux.shape[1])]
    return s9.star_line_shifts(orders, berv)


def _stellar(case, wavelength, flux):
    """Shift of the star's lines in every frame against the night's median, m/s ``[order, frame]``."""
    shifts = []
    for m in STELLAR_ORDERS:
        k = case.orders.index(m)
        low, high = FSR[m]
        centre, half = (low + high) / 2, 0.6 * (high - low)
        grid = np.exp(np.arange(np.log(centre - half), np.log(centre + half), 0.96 / C))
        on_grid = np.array(
            [s9.to_grid(grid, w[k], f[k]) for w, f in zip(wavelength, flux, strict=True)]
        )
        use = _only_the_star(grid)
        use[:12] = use[-12:] = False
        shifts.append(s9.stellar_shifts(grid, on_grid, use))
    return np.array(shifts)


@pytest.mark.parametrize("name", NIGHTS)
def test_lines_the_step_never_saw_stay_put_through_the_night(name):
    """s9-ts: scatter, trend, A minus B and slope against the drift of the unseen lines."""
    night = _night(name)
    zero, drift = s9.frame_zero_points(night["after"])[1], night["blind"][:, 0]
    result = s9.zero_point_series(zero, s9.zero_point_error(night["after"]), night["nod"], drift)
    print(f"\n{name}: {result}")
    assert np.isfinite(zero).all()
    if cases.DEVELOPMENT[name].mode == "WIDE":  # provisional: 0.05 of a sample
        assert result.value["sd"] < 250
    else:
        assert result, result
        assert result.value["sd"] < 45


@pytest.mark.parametrize("name", NIGHTS)
def test_lines_the_step_never_saw_are_at_their_laboratory_wavelength(name):
    """s9-abs, s9-he and s9-ord, and that no order quietly loses its lines.

    WIDE is held for all orders together, and only reported order by order.
    """
    case, velocity = cases.DEVELOPMENT[name], _night(name)["after"]
    wide, table = case.mode == "WIDE", _check_lines(case.mode)
    order = np.concatenate([[m] * len(v) for m, v in table.items()])
    lines = np.concatenate(list(table.values()))
    seen = np.isfinite(velocity).mean(axis=1) >= 0.8  # on a dry night the weak lines are not there
    velocity, order, lines = velocity[seen], order[seen], lines[seen]
    result = s9.zero_point(velocity, order, near=2000.0 if wide else 1200.0)
    value = result.value
    # a line that two orders share has to come out the same in both
    offset = s9.frame_zero_points(velocity)[0]
    twice = [w for w in np.unique(lines) if (lines == w).sum() == 2]
    apart = np.array([np.ptp(offset[lines == w]) for w in twice])
    text = f", {np.median(apart):.0f} m/s apart, at most {apart.max():.0f}" if twice else ""
    print(f"\n{name}: {result}\n   {len(twice)} lines in two orders{text}")
    assert value["found"] >= 30 and value["found"] / value["rows"] >= (0.85 if wide else 0.9)
    assert abs(value["zero"]) <= 150
    if wide:
        return
    shape = s9.order_shape(velocity, lines, order)
    print(f"   {shape}")
    assert result, result  # also the scatter and the trend of the He I order
    assert value["lowest_fraction"] >= 0.5, value["lowest_order"]
    assert abs(shape.value["farthest"]) <= 500, shape.value["farthest_order"]
    assert abs(shape.value["tilt"]) <= 300 and (apart < 1000).all()
    if case.mode == "HIRES-Y":
        assert value["he_found"] >= 4 and abs(value["he_zero"]) <= 400


@pytest.mark.parametrize("name", WITH_STELLAR_LINES)
def test_star_moves_as_the_earth_does(name):
    """s9-star, on the star's lines in all orders, and s9-nod-order."""
    night = _night(name)
    (shift, depth), nod, berv = night["lines"], night["nod"], night["berv"]
    result = s9.stellar_vs_barycentric(shift, berv, depth=depth)
    print(f"\n{name}: {result}")
    # a frame without starlight makes it a "warn"; the numbers have to be inside the pass lines
    assert result and abs(result.value["trend"]) <= 45 and result.value["sd"] <= 45, result
    result = s9.nod_per_order(night["star"], STELLAR_ORDERS, nod)
    print(result)
    assert result, result


def test_light_that_bends_over_the_detector():
    """The HIRES-J night, on lines the step never saw: in its first hour the light of the star bends.

    On a surface without bends the middle orders move 0.16 km/s against the outermost ones, from the
    first sixth of the night to its second half. The bends take out half of that.
    """
    velocity = _night("J1")["after"]
    order = np.concatenate([[m] * len(v) for m, v in _check_lines("HIRES-J").items()])
    seen = np.isfinite(velocity).mean(axis=1) >= 0.8
    velocity, order, frames = velocity[seen], order[seen], velocity.shape[1]
    change = np.nanmedian(velocity[:, : frames // 6], axis=1)
    change -= np.nanmedian(velocity[:, frames // 2 :], axis=1)
    middle, outer = np.abs(order - 143) <= 7, np.abs(order - 142.5) >= 9
    bend = np.median(change[middle]) - np.median(change[outer])
    print(f"\nmiddle orders against the outermost ones: {bend:+.0f} m/s")
    assert middle.sum() >= 10 and outer.sum() >= 20
    assert abs(bend) < 120


@pytest.mark.parametrize("name", NIGHTS)
def test_no_solution_sits_at_a_bound(name):
    """s9-peg: no frame at the edge of the search, exactly zero, or equal to its neighbours."""
    night = _night(name)
    assert s9.peg(night["plane"][:, 0], -60e3, 60e3).verdict == "pass"
    assert (night["error"][:, 0] < 100).all() and (night["error"] > 0).all()


# --- planted shifts ------------------------------------------------------------------


def _moved(flux, rows):
    """Spectra moved by any number of rows without smoothing them (mirrored at the ends)."""
    double = np.concatenate([flux, flux[..., ::-1]], axis=-1)
    ramp = np.exp(-2j * np.pi * np.fft.rfftfreq(double.shape[-1]) * rows)
    return np.fft.irfft(np.fft.rfft(double) * ramp, double.shape[-1])[..., : flux.shape[-1]]


def _change(case, still, moved, to):
    """m/s by which every line changes wavelength when the light of each row moves to the row ``to``."""
    row, change = np.arange(still.shape[1]), []
    for k, m in enumerate(case.orders):
        inside = (still[k] > FSR[m][0]) & (still[k] < FSR[m][1]) & (to[k] > 0) & (to[k] < row[-1])
        change.append(1e3 * C * np.log(np.interp(to[k][inside], row, moved[k]) / still[k][inside]))
    return np.concatenate(change)


@pytest.mark.parametrize("name, rows", [(KEY, 0.1), (KEY, 1.0), ("J1", 1.0), ("W1", 0.1)])
def test_planted_shift_does_not_move_the_calibrated_lines(name, rows):
    """s9-inj: 0.1 and 1 row (1 km/s per row in HIRES, 5 in WIDE). A frame is solved alone, so the object only or one nod only is the same test."""
    case, arc = cases.DEVELOPMENT[name], _arc(name)
    to = np.arange(arc.shape[1]) + rows * np.ones((len(arc), 1))
    for frame in (1, 2, len(case.pairs) // 2, len(case.pairs)):
        flux, _ = _spectra(case, "s8", "v111", frame)
        still, moved = _solve(case, flux, arc), _solve(case, _moved(flux, rows), arc)
        change = np.median(_change(case, still[0], moved[0], to))
        assert abs(change) <= 20, (frame, change)
        # the rows run to the blue
        planted = -1e3 * np.median(C * np.abs(np.diff(np.log(arc)))) * rows
        assert moved[1][0] - still[1][0] == pytest.approx(planted, rel=0.08, abs=20)


@pytest.mark.parametrize("name, velocity, limit", [(KEY, 9.0, 50), (KEY, -9.0, 50), ("J1", 9.0, 50),
                                                   ("W1", 25.0, 250), ("W1", -25.0, 250)])  # fmt: skip
def test_large_shift_is_inside_the_search(name, velocity, limit):
    """s9-peg: more than any night has shown, planted on top of the frame's own shift."""
    case, arc = cases.DEVELOPMENT[name], _arc(name)
    x, row = C * np.log(arc), np.arange(arc.shape[1])
    # the row to which the light of each row goes
    to = np.array([np.interp(v + velocity, v[::-1], row[::-1]) for v in x])
    for frame in (1, len(case.pairs)):
        flux, _ = _spectra(case, "s8", "v111", frame)
        there = np.array(
            [CubicSpline(v[::-1], f[::-1])(v - velocity) for v, f in zip(x, flux, strict=True)]
        )
        still, moved = _solve(case, flux, arc), _solve(case, there, arc)
        assert abs(np.median(_change(case, still[0], moved[0], to))) <= limit, frame
        assert abs(moved[1][0] - still[1][0] - 1e3 * velocity) <= limit


def test_planted_shift_of_the_sky_is_followed():
    case = cases.DEVELOPMENT[KEY]
    grid, (flux, _) = _grid(case, "sky_s9"), _spectra(case, "sky_s9", "v111", 1)
    still = _solve(case, flux, grid, OH_LINES)
    for samples in (0.1, 1.0, 9.0):
        moved = _solve(case, _moved(flux, samples), grid, OH_LINES)
        to = np.arange(grid.shape[1]) + samples * np.ones((len(grid), 1))
        assert abs(np.median(_change(case, still[0], moved[0], to))) <= 20, samples


# --- one frame, with and without a sky frame -------------------------------------------


@pytest.mark.parametrize("sky, inside, limit", [("nosky", 8, 60), ("farsky", 5, 150)])
def test_a_frame_without_its_own_sky_frame(sky, inside, limit):
    """s9-one: eight frames of the key night reduced with no sky frame, or with one from an hour away.

    Without a sky frame every frame is inside the plan's pass line of 60 m/s. A
    sky frame from an hour away is a poorer subtraction, not a poorer
    calibration: it holds starlight whose lines sit elsewhere by then. There
    five of the eight are inside 60 m/s, the others at 62, 67 and 101, and none
    is beyond the plan's fail line at He I. On a surface without bends seven
    were inside, with these three at 43, 55 and 89: a surface that may bend is
    a little easier to pull.
    """
    case, arc = cases.DEVELOPMENT[KEY], _arc(KEY)
    folder = cases.need(cases.REFS / f"{case.name}_{sky}")
    paths, he, changes = sorted(folder.glob("*_s8.fits")), case.orders.index(163), []
    for path in paths:
        name = path.name.removesuffix("_s8.fits")
        frame = [obj for obj, _ in case.pairs].index(name) + 1
        spectra = read_step(folder, name, "s8")["flux"]
        alone, _, error = _solve(case, np.array([spectra[m] for m in case.orders]), arc)
        usual = _solve(case, _spectra(case, "s8", "v111", frame)[0], arc)[0]
        change = 1e3 * C * np.log(alone / usual)
        assert 0 < error[0] < 100
        changes.append([np.median(change), np.mean(change[he][np.abs(usual[he] - 10833.3) < 1])])
    everywhere, helium = np.array(changes).T
    print(f"\n{sky}: all orders {everywhere.round()} m/s, at He I {helium.round()} m/s")
    assert len(paths) == 8 and (np.abs(helium) <= limit).all()
    assert (np.abs(everywhere) <= 60).sum() >= inside and (np.abs(everywhere) <= 110).all()


# --- the sky frame -----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Y1", "Y6", "Y5"])
def test_sky_frame_on_oh_lines_it_never_saw(name):
    """s9-he: the two OH doublets of the He I order, kept from the step, in the calibrated sky spectra."""
    case = cases.DEVELOPMENT[name]
    grid, he = _grid(case, "sky_s9"), case.orders.index(163)
    doublets = [np.mean(pair) for pair in s9.HE_ORDER_OH]
    away = [
        np.min(np.abs(np.array(doublets) / w - 1)) * C > 10
        for w in OH_LINES[163][:, :2].mean(axis=1)
    ]
    lines = {**OH_LINES, 163: OH_LINES[163][away]}
    assert 2 <= len(away) - sum(away) <= 4
    found = []
    for frame in range(1, len(case.pairs) + 1, 3):
        flux, _ = _spectra(case, "sky_s9", "v111", frame)
        wavelength = _solve(case, flux, grid, lines)[0]
        found.append(s9.line_velocities(wavelength[he], flux[he], s9.HE_ORDER_OH, emission=True)[0])
    middle, scatter = (
        np.nanmedian(found, axis=0),
        np.array([core.robust_sd(v) for v in np.array(found).T]),
    )
    print(
        f"\n{name}: OH doublets of order 163 at {middle.round()} m/s, frame to frame {scatter.round()} m/s"
    )
    assert (
        np.isfinite(found).mean() >= 0.8
        and (np.abs(middle) <= 400).all()
        and (scatter <= 150).all()
    )


def test_sky_frame_with_more_starlight_than_airglow():
    """Short exposures of a bright star, whose absorption lines must not be taken for the airglow."""
    case = cases.DEVELOPMENT["Y4"]
    for frame in (95, 101, 133, 157):
        star = _solve(case, _spectra(case, "s8", "v111", frame)[0], _arc("Y4"))[1]
        sky, error = _solve(
            case, _spectra(case, "sky_s9", "v111", frame)[0], _grid(case, "sky_s9"), OH_LINES
        )[1:]
        # in frame 95 the other sign puts them 13 km/s apart
        assert abs(sky[0] - star[0]) < 2000, frame
        assert error[0] > 50


# --- the references -----------------------------------------------------------------------


@pytest.mark.parametrize("source", ("v111", "warp"))
def test_difference_from_the_references(source):
    """s9-rel, on the key night: reported, with the lines beyond which something is broken.

    WARP has only the one for the frame-to-frame scatter, before its shift is pinned.
    """
    case, arc = cases.DEVELOPMENT[KEY], _arc(KEY)
    orders = (160, 163, 166, 169, 172, 175, 178, 181, 184)
    grids = {m: _grid_of(case, "s10", source, m) for m in orders}
    shift = np.zeros((len(orders), len(case.pairs)))
    for i in range(len(case.pairs)):
        flux, _ = _spectra(case, "s8", "v111", i + 1)
        wavelength = _solve(case, flux, arc)[0]
        for j, m in enumerate(orders):
            grid, k = grids[m][100:-100], case.orders.index(m)
            theirs = fits.getdata(case.product("s10", source=source, frame=i + 1, order=m))[
                100:-100
            ]
            ours = s9.to_grid(grid, wavelength[k], flux[k])
            sample = 1e3 * C * (grid[1] - grid[0]) / grid[grid.size // 2]
            shift[j, i] = sample * core.subpixel_shift(np.asarray(theirs, float), ours)
    frame = np.median(shift, axis=0)
    order = np.median(shift - frame, axis=1)
    rest = shift - frame - order[:, None]
    print(
        f"\n{KEY}, v2 minus {source}: median {np.median(shift):+.0f} m/s, frame to frame {np.std(frame):.0f}, "
        f"order to order {np.std(order):.0f}, rest {core.robust_sd(rest):.0f} (largest {np.abs(rest).max():.0f})"
    )
    if source == "v111":
        assert abs(np.median(shift)) < 1000 and np.std(frame) < 300 and np.abs(rest).max() < 500
    else:  # WARP's shift is pinned from frame 47 on
        assert np.std(frame[:46]) < 300


def _grid_of(case, key, source, order):
    header = fits.getheader(cases.need(case.product(key, source=source, order=order)))
    return (
        header["CRVAL1"] + (np.arange(header["NAXIS1"]) + 1 - header["CRPIX1"]) * header["CDELT1"]
    )


# --- the line list ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ORDERS)
def test_line_list(mode):
    for kind, lines in (("telluric", TELLURIC_LINES), ("OH", OH_LINES)):
        inside = {m: v for m, v in lines.items() if m in ORDERS[mode]}
        assert len(inside) >= (len(ORDERS[mode]) // 2 if kind == "telluric" else len(ORDERS[mode]))
        for m, v in inside.items():
            low, high = FSR[m]
            centre, half = (low + high) / 2, 0.65 * (high - low)
            assert (np.abs(v[:, :2] - centre) <= half).all()  # what step ten keeps
            assert (np.diff(v[:, 0]) > 0).all() and (v[:, 1] >= v[:, 0]).all()
            assert (v[:, 2] == (4.6 if mode == "WIDE" else 2.2)).all()
            assert (np.sign(v[:, 3]) == (1 if kind == "OH" else -1)).all()
            if kind == "telluric":
                assert (v[:, 0] == v[:, 1]).all()


@pytest.mark.parametrize("mode", ("HIRES-Y", "HIRES-J"))
def test_line_list_agrees_with_the_laboratory(mode):
    """Isolated lines sit at their pressure-shifted HITRAN wavelength; crowded ones need not."""
    distance = []
    for m, lines in _check_lines(mode).items():
        mine = TELLURIC_LINES[m][:, 0]
        distance += [1e3 * C * (mine[np.argmin(np.abs(mine - w))] / w - 1) for w in lines]
    distance = np.array(distance)
    listed = np.abs(distance) < 1500
    # the others lie beside an airglow line, or move with the water column
    assert listed.mean() > 0.7
    assert abs(np.median(distance[listed])) < 15 and np.median(np.abs(distance[listed])) < 40


# --- synthetic spectra ---------------------------------------------------------------------------


def _synthetic(
    plane=(0.0, 0.0, 0.0), orders=range(160, 171), rows=4095, sign=-1, split=0.0, width=2.2, seed=9,
    bend=(0.0, 0.0, 0.0),
):  # fmt: skip
    """Arc-lamp wavelengths, flux, true wavelengths and lines of a made-up spectrum.

    Twelve lines per order, at least 40 km/s apart, on the shape of a real arc
    solution. ``plane`` is the shift in km/s: middle, per free spectral range,
    across the orders. ``bend`` goes with the squares: along the orders, along
    times across, across.
    """
    rng, orders = np.random.default_rng(seed), list(orders)
    p = np.linspace(-1, 1, rows)
    solution = {m: GRATING / m * (1 - 0.0065 * p - 0.0012 * p**2) for m in orders}
    grating = np.mean([m * solution[m][rows // 2] for m in orders])
    middle, half = (orders[0] + orders[-1]) / 2, max(orders[-1] - orders[0], 1) / 2
    true, flux, lines = {}, {}, {}
    for m in orders:
        along, across = m * (m * solution[m] / grating - 1), (m - middle) / half
        shift = plane[0] + plane[1] * along + plane[2] * across
        shift = shift + bend[0] * along**2 + bend[1] * along * across + bend[2] * across**2
        true[m] = solution[m] * np.exp(-shift / C)
        # km/s from the middle of the order
        place = np.linspace(-1500, 1500, 12) + rng.uniform(-60, 60, 12)
        centre = GRATING / m * np.exp(place / C)
        pair = centre[:, None] * np.exp(np.array([-0.5, 0.5]) * split / C)
        lines[m] = np.column_stack([pair, np.full(12, width), np.full(12, 0.4 * sign)])
        x = (C * np.log(true[m][:, None, None] / pair) / width) ** 2
        flux[m] = (
            1e4 * (1 + 0.4 * sign * np.exp(-x / 2).mean(axis=2).sum(axis=1)) * (1 - 0.3 * p**2)
        )
    return solution, flux, true, lines


def _plain(flux, noise=30.0, corr=0.0):
    """Variance, mask and row correlation for a made-up spectrum."""
    lags = np.broadcast_to(np.asarray(corr), (8,))
    var = {m: np.full(f.size, noise**2) for m, f in flux.items()}
    return (
        var,
        {m: np.zeros(f.size, bool) for m, f in flux.items()},
        {m: np.tile(lags[:, None], (1, f.size)) for m, f in flux.items()},
    )


def _miss(found, true):
    """Largest error of the wavelengths, m/s."""
    return max(np.abs(1e3 * C * np.log(np.asarray(found[m]) / true[m])).max() for m in true)


@pytest.mark.parametrize(
    "plane", [(0, 0, 0), (1.8, -0.2, -0.1), (17.3, -0.9, -0.4), (-42.0, 0.8, 0.5)]
)
@pytest.mark.parametrize("kind", [
    dict(), dict(sign=1, split=6.0), dict(rows=800, width=4.6)  # 800 rows: the 5 km/s per row of WIDE
], ids=["absorption", "doublets", "wide"])  # fmt: skip
def test_planted_plane_is_found(plane, kind):
    solution, flux, true, lines = _synthetic(plane, **kind)
    found, fitted, error = step(flux, *_plain(flux), solution, lines)
    assert _miss(found, true) < (5 if "width" not in kind else 25)  # 0.005 of a row
    assert np.allclose(fitted, [*plane, 0, 0, 0], atol=0.02)
    assert (0 < error).all() and (error < 0.1).all()


def test_a_strong_bend_is_followed_in_part(monkeypatch):
    """The light of a star low in the sky, as was seen at airmass 2.5: it bends over the detector,
    and the air has no lines between orders 164 and 178 to show it.

    The bends are held close to zero, so only part of a strong one is taken out. The wavelengths of
    the orders without lines have to come out well better than with a surface that cannot bend, and
    no bend larger than it is.
    """
    solution, flux, true, lines = _synthetic(
        (0.0, -0.7, -0.2), range(159, 185), bend=(0.0, 0.25, 0.2)
    )
    lines = {m: v for m, v in lines.items() if not 164 <= m <= 178}
    middle = {m: true[m] for m in range(165, 178)}
    plain = _plain(flux)
    found, fitted, _ = wavelength_calibration(flux, *plain, solution, lines)
    monkeypatch.setattr(s9_module, "BEND_PRIOR", 1e-6)
    straight = wavelength_calibration(flux, *plain, solution, lines)[0]
    print(
        f"\nmiddle orders: {_miss(found, middle):.0f} m/s off, {_miss(straight, middle):.0f} without bends"
    )
    assert _miss(found, middle) < 0.6 * _miss(straight, middle)
    assert 0.1 < fitted[4] < 0.25 and 0.03 < fitted[5] < 0.2 and abs(fitted[3]) < 0.03


def test_wavelength_may_rise_or_fall_and_orders_may_differ_in_length():
    solution, flux, true, lines = _synthetic((2.5, 0.3, -0.2))
    cut = {m: slice(5 * k, 4095 - 11 * k) for k, m in enumerate(solution)}
    for turn in (slice(None), slice(None, None, -1)):
        part = [{m: d[m][cut[m]][turn] for m in d} for d in (flux, solution, true)]
        found, _, _ = step(part[0], *_plain(part[0]), part[1], lines)
        assert _miss(found, part[2]) < 5
        assert all(
            found[m].shape == part[1][m].shape and found[m].dtype == jnp.float64 for m in found
        )


def test_one_order_is_enough():
    solution, flux, true, lines = _synthetic((2.5, 0.3, 0.0), orders=[163])
    found, plane, error = step(flux, *_plain(flux), solution, lines)
    assert _miss(found, true) < 20
    # nothing to measure what lies across the orders with
    assert plane[2] == plane[4] == plane[5] == 0
    assert np.allclose(error[jnp.array([2, 4, 5])], [1.0, BEND_PRIOR, BEND_PRIOR])


def test_bad_rows_are_not_read():
    solution, flux, true, lines = _synthetic((1.2, 0.1, 0.1))
    var, mask, corr = _plain(flux)
    rng = np.random.default_rng(3)
    mask = {m: rng.random(f.size) < 0.05 for m, f in flux.items()}
    junk = {m: np.where(mask[m], 1e9, f) for m, f in flux.items()}
    zero = {m: np.where(mask[m], 0.0, f) for m, f in flux.items()}
    no_var = {m: np.where(mask[m], 0.0, v) for m, v in var.items()}
    first, second = (
        step(junk, var, mask, corr, solution, lines),
        step(zero, no_var, mask, corr, solution, lines),
    )
    assert all(np.array_equal(first[0][m], second[0][m]) for m in solution)
    assert _miss(first[0], true) < 5


def test_spectrum_without_lines_keeps_the_arc_lamp_wavelengths():
    solution, flux, _, lines = _synthetic()
    flat = {m: np.full(f.size, 1e4) for m, f in flux.items()}
    var, mask, corr = _plain(flat)
    lost = {m: np.ones(f.size, bool) for m, f in flux.items()}
    for spectrum, bad, table in ((flat, mask, lines), (flux, lost, lines), (flux, mask, {})):
        found, plane, error = step(spectrum, var, bad, corr, solution, table)
        assert _miss(found, solution) < 1e-3 and np.allclose(plane, 0)
        assert error[0] > 999  # km/s: it says that nothing was measured


def test_lines_in_the_wrong_place_hardly_count():
    solution, flux, true, lines = _synthetic((1.0, 0.0, 0.0))
    rng = np.random.default_rng(5)
    wrong = {m: v.copy() for m, v in lines.items()}
    for v in wrong.values():
        # one line in six, all 2 km/s the same way
        v[rng.permutation(12)[:2], :2] *= np.exp(2.0 / C)
    found, _, _ = step(flux, *_plain(flux), solution, wrong)
    assert _miss(found, true) < 60


def _noise(shape, corr, rng):
    """Gaussian noise whose neighbouring rows are correlated as step six says."""
    n = shape[-1]
    power = 1 + 2 * sum(
        c * np.cos(2 * np.pi * np.fft.rfftfreq(n) * (k + 1)) for k, c in enumerate(corr)
    )
    return np.fft.irfft(np.fft.rfft(rng.normal(size=shape)) * np.sqrt(np.maximum(power, 0)), n)


@pytest.mark.parametrize("off", [LINE_SCATTER, 3 * LINE_SCATTER])
def test_errors_are_the_scatter(off):
    """The errors under correlated noise, with lines ``off`` km/s from their listed wavelength.

    The error of a line is the scatter of its shift, and the error of the zero
    point follows the scatter of the lines when that is larger than expected.
    """
    solution, flux, _, lines = _synthetic((1.0, 0.0, 0.0))
    corr, rng = CORR["HIRES-Y"], np.random.default_rng(11)
    pulls, naive, middle, claimed = [], [], [], []
    for _ in range(60):
        noisy = {m: f + 300 * _noise(f.shape, corr, rng) for m, f in flux.items()}
        var, mask, rows = _plain(flux, 300.0, corr)
        for store, given in (
            (pulls, rows),
            (naive, _plain(flux)[2]),
        ):  # with and without the correlation
            _, _, shift, weight = line_shifts(noisy, var, mask, given, solution, lines)
            photon = np.sqrt(1 / np.asarray(weight) - LINE_SCATTER**2)
            store.append((np.asarray(shift) - 1.0) / photon)
        moved = {m: v.copy() for m, v in lines.items()}
        for v in moved.values():
            v[:, :2] *= np.exp(rng.normal(0, off, len(v)) / C)[:, None]
        _, plane, error = step(noisy, var, mask, rows, solution, moved)
        middle.append(float(plane[0]))
        claimed.append(float(error[0]))
    assert 0.95 < np.std(pulls) < 1.05
    assert np.std(naive) > 1.4  # rows taken as independent: errors 1.6 times too small
    assert 0.8 < np.median(claimed) / np.std(middle) < 1.4


def test_runs_under_jit_and_grad():
    solution, flux, _, lines = _synthetic((1.0, 0.2, 0.1), orders=range(162, 165))
    var, mask, corr = _plain(flux)
    plain, jitted = (
        f(flux, var, mask, corr, solution, lines) for f in (wavelength_calibration, step)
    )
    assert all(np.allclose(plain[0][m], jitted[0][m], rtol=1e-13) for m in solution)

    @jax.jit
    def velocity(flux):
        """Mean shift of order 163 from its arc-lamp wavelengths, km/s."""
        found = wavelength_calibration(flux, var, mask, corr, solution, lines)[0][163]
        return jnp.mean(C * jnp.log(found / solution[163]))

    gradient = jax.grad(velocity)(flux)
    assert all(np.isfinite(g).all() for g in gradient.values())
    # against a small step, in which every row changes by its own amount
    rng = np.random.default_rng(0)
    towards = {m: rng.normal(size=f.size) * f for m, f in flux.items()}
    slope = sum(float(np.sum(gradient[m] * towards[m])) for m in flux)
    ahead, behind = (velocity({m: flux[m] + t * towards[m] for m in flux}) for t in (1e-5, -1e-5))
    assert slope != 0 and np.isclose(slope, float(ahead - behind) / 2e-5, rtol=1e-5)


# --- one or two frames per mode ----------------------------------------------------------------


@cache
def _single(name, frame):
    """One frame of the quick tier: the solution, and the check lines before and after it."""
    case, arc = cases.SCIENCE[name], _arc(name)
    flux, _ = _spectra(case, "s8", "v111", frame)
    blind, _, _ = _solve(case, flux, arc, _unseen(case.mode))
    after = _velocities(case, blind, flux)
    wavelength, plane, error = _solve(case, flux, arc)
    return dict(
        flux=flux,
        wave=wavelength,
        plane=plane,
        error=error,
        after=after,
        before=after + _step_at_lines(case, arc, blind),
    )


def _step_at_lines(case, arc, wavelength):
    """How far the solution moves each check line, m/s: arc-lamp minus calibrated wavelength."""
    return np.concatenate([
        np.interp(v, arc[k][::-1], 1e3 * C * np.log(arc[k] / wavelength[k])[::-1])
        for m, v in _check_lines(case.mode).items() for k in [case.orders.index(m)]
    ])  # fmt: skip


@pytest.mark.parametrize("case, frame", cases.FRAMES, ids=cases.FRAME_IDS)
def test_single_frame(case, frame):
    """s9-abs on one frame, object and sky, from v1.1.1's step-eight spectra. WARP's are the same to the bit."""
    found = _single(case.label, frame)
    offset = found["after"][np.isfinite(found["after"])]
    print(
        f"\n{case.label} NO{frame}: shift {found['plane'][0]:+.0f} +- {found['error'][0]:.0f} m/s; "
        f"unseen lines {np.nanmedian(found['before']):+.0f} before, {np.median(offset):+.0f} m/s after ({offset.size})"
    )
    assert offset.size >= 30 and 0 < found["error"][0] < 100
    assert abs(np.median(offset)) <= 150
    # the sky frame goes through the same function with the OH lines
    sky, _ = _spectra(case, "sky_s8", "v111", frame)
    wavelength, plane, error = _solve(case, sky, _arc(case.label), OH_LINES)
    # the star need not be centred in the slit
    assert 0 < error[0] < 250 and abs(plane[0] - found["plane"][0]) < 1500
    write_step(
        case.outdir, case.pairs[frame - 1][0], "s9",
        wavelength=dict(zip(case.orders, found["wave"], strict=True)),
        plane=found["plane"] / 1e3, error=found["error"] / 1e3,
    )  # fmt: skip
    write_step(
        case.outdir, case.pairs[frame - 1][0], "sky_s9",
        wavelength=dict(zip(case.orders, wavelength, strict=True)), plane=plane / 1e3, error=error / 1e3,
    )  # fmt: skip


# --- the plots -----------------------------------------------------------------------------------


def _one_line(ax, vp, case, arc, wavelength, flux):
    """One telluric line on the arc-lamp and on the calibrated wavelengths; beside He I where there is one."""
    order, line = {"HIRES-Y": (163, 10835.08), "WIDE": (52, 10860.29)}.get(case.mode, (None, None))
    near_he = order is not None
    if not near_he:  # HIRES-J: the deepest line of the middle order
        order = min(_check_lines(case.mode), key=lambda m: abs(m - np.mean(case.orders)))
        line = TELLURIC_LINES[order][np.argmin(TELLURIC_LINES[order][:, 3]), 0]
    k = case.orders.index(order)
    reach = 60 if case.mode == "WIDE" else 15
    for label, scale, color in (("before", arc[k], vp.BEFORE), ("after", wavelength[k], vp.V2)):
        v = C * (scale / line - 1)
        seen = np.abs(v) < 1.6 * reach
        level = np.percentile(flux[k][seen], 90)
        ax.plot(v[seen], flux[k][seen] / level, color=color, label=label, drawstyle="steps-mid")
    ax.axvline(0, color=vp.INK, lw=0.9, ls="--", label="true wavelength")
    ax.set_xlim(-reach, reach)
    ax.set_xlabel(f"velocity from {line:.2f} Å [km/s]")
    ax.set_ylabel("normalised flux")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, columnspacing=1.2, handlelength=1.6
    )
    return f"telluric line {'beside He I ' if near_he else ''}(m{order})"


@pytest.mark.parametrize("name", NIGHTS)
def test_plot_of_a_night(name):
    case, night, vp = cases.DEVELOPMENT[name], _night(name), cases.vplot()
    before, after = (_night_zero(night, key) for key in ("before", "after"))
    fig, (a, b) = vp.figure(ncols=2, gridspec_kw=dict(width_ratios=[1.45, 1]))
    number = np.arange(1, before.size + 1)
    a.axhline(0, color=vp.INK2, lw=0.8)
    a.plot(number, before / 1e3, "-o", ms=3, color=vp.BEFORE, label="before (arc-lamp wavelengths)")
    a.plot(number, after / 1e3, "-o", ms=3, color=vp.V2, label="after (calibrated)")
    a.set_xlim(0, before.size + 1)
    a.set_xlabel("frame number")
    a.set_ylabel(f"telluric zero point {MINUS} laboratory [km/s]")
    a.set_title("lines the step never saw, through the night", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, columnspacing=1.6)
    title = _one_line(b, vp, case, _arc(name), night["first"][1], night["first"][0])
    b.set_title(f"frame NO1: {title}", loc="left")
    vp.header(fig, test=case.name, frame=f"{before.size} frames", step="s9", name="wavelength_calibration",
              what="Telluric lines against their true wavelengths, before and after",
              stat=f"night scatter of the zero point {np.std(before):.0f} → {np.std(after):.0f} m/s")  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="s9")


def _night_zero(night, key):
    """Zero point of every frame, m/s, from the check lines seen in most frames."""
    velocity = night[key]
    return s9.frame_zero_points(velocity[np.isfinite(velocity).mean(axis=1) >= 0.8])[1]


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_plot_of_a_single_frame(case):
    found, vp = _single(case.label, 1), cases.vplot()
    ok = np.isfinite(found["after"])
    lines = np.concatenate(list(_check_lines(case.mode).values()))[ok]
    before, after = found["before"][ok] / 1e3, found["after"][ok] / 1e3
    # HIRES-Y has no telluric line in the middle half of its range: leave that stretch out
    ends = np.sort(lines)
    gap = np.argmax(np.diff(ends))
    groups = (
        [lines > 0]
        if np.diff(ends)[gap] < 0.5 * np.ptp(ends)
        else [lines <= ends[gap], lines > ends[gap]]
    )
    span = np.array([np.ptp(lines[g]) for g in groups]) + 60
    fig, axes = vp.figure(
        ncols=len(groups) + 1, gridspec_kw=dict(width_ratios=[*(1.45 * span / span.sum()), 1])
    )
    a, b = axes[0], axes[-1]
    for ax, group in zip(axes[:-1], groups, strict=True):
        ax.axhline(0, color=vp.INK2, lw=0.8)
        for v, color, label in (
            (before, vp.BEFORE, "before (arc-lamp wavelengths)"),
            (after, vp.V2, "after (calibrated)"),
        ):
            ax.plot(lines[group], v[group], "o", ms=3.5, color=color, label=label)
            ax.axhline(np.median(v), color=color, lw=1.2, ls="--")
        ax.set_xlim(lines[group].min() - 30, lines[group].max() + 30)
        ax.set_ylim(min(before.min(), after.min()) - 0.3, max(before.max(), after.max()) + 0.3)
        ax.locator_params(axis="x", nbins=8 // len(groups))
        if ax is not a:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False, labelleft=False)
    middle = span.sum() / span[0] / 2  # of the left-hand axes, in units of the first
    a.set_xlabel("vacuum wavelength [Å]", x=middle, ha="center")
    a.set_ylabel(f"telluric line position {MINUS} true position [km/s]")
    a.set_title("lines the step never saw; dashes = median", loc="left")
    a.legend(
        loc="upper center", bbox_to_anchor=(middle, -0.13), ncol=2, columnspacing=1.6
    ).set_in_layout(False)
    b.set_title(_one_line(b, vp, case, _arc(case.label), found["wave"], found["flux"]), loc="left")
    vp.header(fig, test=case.name, frame="NO1", step="s9", name="wavelength_calibration",
              what="Telluric lines against their true wavelengths, before and after (one frame)",
              stat=f"telluric zero point {1e3 * np.median(before):+.0f} → {1e3 * np.median(after):+.0f} m/s".replace("-", MINUS))  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="s9")
