"""Calibration step six, ``wavelength_solution``, against WARP and decanter v1.1.1.

WARP finds the lamp lines by script. Then a person centres them in IRAF
``ecidentify``, chooses the size of the fit and deletes the bad lines. Every
archive calibration set holds the arc spectra that went into that fit and the
solution that came out. decanter v1.1.1 has no arc fit of its own: it reads
WARP's. So the tests are of four kinds:

* **Same spectra, same answer.** On the arc spectra of all 20 archive sets, in
  HIRES-Y, HIRES-J and WIDE, the step must give the solution a person made.
* **Independent judges.** The OH lines of the night sky and the water lines of
  the atmosphere, in spectra v1.1.1 extracted and measured with v1.1.1's own
  line fit, must lie on the v2 solution at least as well as on WARP's.
* **Raw frames and no person.** On the three rebuilt sets the lamp lines must
  fit better than WARP's script manages alone (209, 4659 and 1238 m/s). The
  strips come from WARP's map and from v2's own.
* **Invariants.** Moved patterns, wrong labels, wrong lines, a known solution,
  ``jit`` and ``grad``.
"""

from dataclasses import dataclass
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from decanter import v2
from decanter.calib import Calibration
from decanter.v2 import archive
from decanter.v2.archive import read_archive_lamp
from decanter.v2.c6_wavelength_solution import ARC_LINES, _slit_mean
from decanter.v2.io import read_image, read_step, step_path, write_step
from tests.v2 import cases, v111
from tests.v2.test_c5_rectification_map import _warp_trace

# decanter v1.1.1, the reference these tests compare with
model = v111.module("wavecal.model")
AnchorConfig, LineTable, fit_line_centroids = model.AnchorConfig, model.LineTable, model.fit_line_centroids
build_absorber_features, build_oh_features = model.build_absorber_features, model.build_oh_features

# numpy on Apple's Accelerate library warns about matrix products that are fine
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")

C = 299792458.0  # m/s
HIRES_Y = [name for name in cases.ARCHIVE if "HIRES-Y" in name]
#: One archive set per mode: those of the quick-tier science cases.
ONE_PER_MODE = [case.calibration for case in cases.SCIENCE.values()]
CASES = list(cases.CALIBRATION.values())

solve = jax.jit(v2.wavelength_solution)


# --- inputs --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Arc:
    """What the step is given for one calibration set."""

    mode: str
    flux: dict
    mask: dict
    row: dict

    @property
    def inputs(self):
        return self.flux, self.mask, self.row, ARC_LINES[self.mode]


@cache
def _archive(name):
    """The arc spectra of an archive set, the very ones WARP's fit was made on (``comp_*_ecall``)."""
    flux, mask, row = read_archive_lamp(cases.archive_set(name))
    return Arc(next(m for m in cases.ORDERS if m in name), flux, mask, row)


@cache
def _warp_solution(name):
    """The wavelengths WARP's fit gives to the samples of ``_archive(name)``."""
    template = model.ThArTemplate.from_calibration(Calibration.from_dir(cases.archive_set(name)))
    return {m: template.lam(m, np.arange(1, len(row) + 1)) for m, row in _archive(name).row.items()}


@cache
def _step(case, label):
    """What an earlier calibration step wrote for a rebuilt set."""
    cases.need(step_path(case.outdir, case.name, label))
    return read_step(case.outdir, case.name, label)


def _rows_on(trace, rectified_row, order, rectified):
    """Detector row at which WARP's rectified rows cross ``trace``, all counted from zero."""
    y = np.arange(2048)
    return np.interp(rectified, rectified_row(order, trace, y), y)


@cache
def _warp_strips(case):
    """The arc of a rebuilt set rectified with WARP's map, 18 pixels each side of step two's trace.

    The strips are WARP's, and to the bit those of decanter's own calibration
    builder. In HIRES-J WARP traced 12 of the 24 orders on the pinhole next to
    the centre; 18 pixels is what its flat then still covers on both sides.
    Rows counted on that trace are ten off in those orders, and the lines then
    fit no smooth surface.
    """
    calibration, _, rectified_row = archive._open(cases.need(case.root) / "set", None)
    warp = _warp_trace(calibration)
    step, rows = (1.0, 2048) if case.mode == "WIDE" else (0.5, 4095)
    flux, mask, row = {}, {}, {}
    for m, trace in _step(case, "c2")["trace"].items():
        strip = read_image(case.product("c5_arc", order=m))
        first = max(int(warp[m][0] + 1 - 100), 1) - 1  # of the columns WARP cut out
        # the strip starts at the lowest rectified row of the corners of the cut
        x, y = np.meshgrid([first, first + strip.shape[1] - 1], [0, 2047])
        rectified = rectified_row(m, x, y).min() + step * np.arange(len(strip))
        inside = np.flatnonzero(rectified >= 0)[:rows]
        row[m] = _rows_on(trace, rectified_row, m, rectified[inside])
        column = np.round(np.interp(row[m], np.arange(2048), trace) - first).astype(int)
        column = column[:, None] + np.arange(-18, 19)
        mask[m] = np.zeros(column.shape, bool)
        flux[m] = np.take_along_axis(strip[inside], column, axis=1)
    return Arc(case.mode, flux, mask, row)


@cache
def _v2_strips(case):
    """The arc of a rebuilt set through v2's own steps, from the raw frames to the strips."""
    frame, flat, bad = _step(case, "c1"), _step(case, "c4")["flat"], _step(case, "c3")["mask"]
    here = _step(case, "c5")
    image = v2.flat_field(frame["arc"], frame["arc_var"], frame["arc_mask"] | bad, flat)
    flux, _, mask, _ = v2.rectification(*v2.bad_pixels(*image), here["x"], here["y"])
    return Arc(case.mode, *jax.tree.map(np.asarray, (flux, mask)), here["row"])


STRIPS = {"warp-map": _warp_strips, "v2-map": _v2_strips}


# --- what comes out --------------------------------------------------------------------------------


@cache
def _solved(arc):
    return jax.tree.map(np.asarray, solve(*arc.inputs))


@dataclass(frozen=True)
class Lines:
    """Every listed line after the fit, as flat arrays."""

    order: np.ndarray
    wave: np.ndarray  # laboratory
    row: np.ndarray  # where it was found
    weight: np.ndarray
    off: np.ndarray  # fitted minus laboratory, m/s


def _lines(arc, wavelength=None):
    """The lamp lines found in ``arc``, on its own solution or on another ``wavelength``."""
    own, found, weight = _solved(arc)
    wavelength = own if wavelength is None else wavelength
    listed = ARC_LINES[arc.mode]
    orders = sorted(own)
    flat = lambda values: np.concatenate(list(values))  # noqa: E731
    wave = flat(listed[m][:, 1] for m in orders)
    fitted = flat(np.interp(found[m], arc.row[m], wavelength[m]) for m in orders)
    order = np.repeat(orders, [len(listed[m]) for m in orders])
    return Lines(order, wave, flat(found[m] for m in orders), flat(weight[m] for m in orders),
                 C * (fitted / wave - 1))  # fmt: skip


def _robust(values):
    return 1.4826 * np.median(np.abs(values))


def _refit(lines, weight, order, row):
    """Wavelength at ``(order, row)`` from a separate fit to the lines the step found."""

    def terms(order, row):
        first, last = 1 / lines.order.min(), 1 / lines.order.max()
        across = (2 / order - first - last) / (first - last)
        along = row / 1024 - 1
        return np.einsum("li,lj->lij", np.vander(across, 6), np.vander(along, 5)).reshape(-1, 30)

    root = np.sqrt(weight)
    left = terms(lines.order, lines.row) * root[:, None]
    coef = np.linalg.lstsq(left, lines.order * lines.wave * root, rcond=None)[0]
    order, row = np.atleast_1d(order), np.atleast_1d(row)
    return terms(order, row) @ coef / order


# --- the same spectra as WARP ------------------------------------------------------------------------


@pytest.mark.parametrize("name", cases.ARCHIVE)
def test_the_archive_arcs_give_the_solution_a_person_made_with_warp(name):
    arc, warp = _archive(name), _warp_solution(name)
    wavelength, found, weight = _solved(arc)
    # in WIDE a tenth of a pixel, which is 500 m/s there
    mean_limit, shape_limit = (500, 500) if arc.mode == "WIDE" else (200, 300)
    for m in arc.row:
        assert np.isfinite(wavelength[m]).all() and wavelength[m].shape == arc.row[m].shape
        # over the rows its own well-measured lines span; the first and last 200 rows, where the
        # published solutions stray, are for the water lines to judge (see below)
        good = found[m][(weight[m] > 0.2) & (found[m] > 200) & (found[m] < 1850)]
        span = (arc.row[m] >= good.min()) & (arc.row[m] <= good.max())
        assert (np.diff(wavelength[m][span]) < 0).all()
        off = C * (wavelength[m][span] / warp[m][span] - 1)
        assert abs(off.mean()) < mean_limit and off.std() < shape_limit, (m, off.mean(), off.std())
    if arc.mode == "HIRES-Y":
        sample = np.argmin(np.abs(wavelength[163] - cases.HE))
        assert abs(C * (wavelength[163][sample] / warp[163][sample] - 1)) < 100


@pytest.mark.parametrize("name", HIRES_Y)
def test_a_lamp_line_near_he_i_that_no_list_has(name):
    # WARP's list has nothing between 10816.4 and 10847.4 A, but the lamp does
    arc = _archive(name)
    wavelength, row, light = _solved(arc)[0][163], arc.row[163], arc.flux[163][:, 0]

    def seen_at(near):
        at = np.interp(-near, -wavelength, row)
        for _ in range(20):
            window = np.abs(row - at) < 3.5
            u = (row[window] - at) / 0.9
            bump = np.exp(-(u**2) / 2)
            terms = np.stack([np.ones_like(u), u, bump, bump * u], axis=1)
            coef = np.linalg.lstsq(terms, light[window], rcond=None)[0]
            at += 0.9 * np.clip(coef[3] / coef[2], -1, 1)
        return np.interp(at, row, wavelength)

    on_v2 = seen_at(10837.1405)  # thorium, at its published wavelength (Redman et al. 2014)
    assert abs(C * (on_v2 / 10837.1405 - 1)) < 300


# --- the lines themselves ------------------------------------------------------------------------------


def _every_arc():
    archive = [pytest.param(_archive, name, id=name) for name in cases.ARCHIVE]
    return archive + [
        pytest.param(load, case, id=f"{case.name}-{kind}")
        for kind, load in STRIPS.items() for case in CASES
    ]  # fmt: skip


@pytest.mark.parametrize("load, which", _every_arc())
def test_the_lines_fit(load, which):
    arc = load(which)
    lines = _lines(arc)
    wide = arc.mode == "WIDE"
    matched = lines.weight > 0.01
    assert matched.mean() > 0.92
    assert min(np.sum(matched & (lines.order == m)) for m in arc.row) >= 4
    good = lines.weight > 0.05  # centred to better than about 0.13 rows
    assert good.sum() >= {"HIRES-Y": 300, "HIRES-J": 200, "WIDE": 400}[arc.mode]
    limit = 300 if wide else 150  # m/s: 0.06 and 0.08 of a detector row
    assert np.std(lines.off[good]) < limit


def _without(line_list, gone, rng):
    """``line_list`` without the lines ``gone``, ``{order: [index]}``.

    A line that goes is overwritten by a copy of a line of its order that stays,
    which then counts once more. So the list keeps its shape, and the step is
    not compiled again.
    """
    shorter = dict(line_list)
    for m, index in gone.items():
        stays = np.setdiff1d(np.arange(len(line_list[m])), index)
        shorter[m] = line_list[m].copy()
        shorter[m][index] = line_list[m][rng.choice(stays, len(index))]
    return shorter


@pytest.mark.parametrize("name", HIRES_Y)
def test_he_i_does_not_hang_on_the_lines_around_it(name):
    arc = _archive(name)
    flux, mask, row, line_list = arc.inputs
    whole, found, _ = _solved(arc)
    rng = np.random.default_rng(163)
    around = np.flatnonzero(np.abs(line_list[163][:, 1] - 10831.865) < 15.6)
    assert around.size == 2  # 10816.36 and 10847.37 A, the nearest on either side
    # the step, given a list without the two, still puts them where they belong
    alone = np.asarray(solve(flux, mask, row, _without(line_list, {163: around}, rng))[0][163])
    predicted = np.interp(found[163][around], row[163], alone)
    assert np.abs(C * (predicted / line_list[163][around, 1] - 1)).max() < 150
    # He I stays put then, and also when a random fifth of the lines of every order is dropped
    sample = np.argmin(np.abs(whole[163] - cases.HE))
    assert abs(C * (alone[sample] / whole[163][sample] - 1)) < 100
    for _ in range(3):
        fifth = {
            m: rng.choice(len(lines), len(lines) // 5, replace=False)
            for m, lines in line_list.items()
        }
        some = np.asarray(solve(flux, mask, row, _without(line_list, fifth, rng))[0][163])
        assert abs(C * (some[sample] / whole[163][sample] - 1)) < 100


@pytest.mark.parametrize("kind", STRIPS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_better_than_warps_script_when_nobody_helps(case, kind):
    lines = _lines(STRIPS[kind](case))
    block = case.product("c6_fit").read_text().split("begin")[-1]  # WARP's last ``ecidentify`` fit
    table = [line.split() for line in block.splitlines() if len(line.split()) == 8]
    fitted, wave = np.array([(entry[3], entry[4]) for entry in table], float).T
    matched = lines.weight > 0.01
    share = {"HIRES-Y": 0.85, "HIRES-J": 0.05, "WIDE": 0.35}[case.mode]  # of WARP's scatter
    assert np.std(lines.off[matched]) < share * np.std(C * (fitted / wave - 1))


@pytest.mark.parametrize("kind", STRIPS)
def test_the_raw_night_of_the_published_set(kind):
    # From the raw frames of 2025-08-06 WARP's script alone strays from the solution published for
    # that night by 1.9 km/s (rms over rows 200 to 1850) in order 184, whose lamp lines stop at
    # row 1564. Between its lines v2 agrees with the published solution. Beyond them it agrees
    # with itself on the published arcs, and the published solution is the one that strays
    # (``test_water_lines_side_with_v2_at_the_ends_of_the_orders``).
    case = cases.CALIBRATION["calibration_LCO25b_setting2_HIRES-Y100"]
    raw, same_night = STRIPS[kind](case), _archive(case.name)

    def at(rows, arc, wavelength):
        return np.interp(rows, arc.row[184], wavelength[184])

    lines, rows = np.arange(383, 1565), np.arange(200, 1851)
    published = at(lines, same_night, _warp_solution(case.name))
    assert np.std(C * (at(lines, raw, _solved(raw)[0]) / published - 1)) < 200
    again = at(rows, same_night, _solved(same_night)[0])
    assert np.std(C * (at(rows, raw, _solved(raw)[0]) / again - 1)) < 300


# --- one map for the strips and the solution --------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_the_solution_belongs_to_the_map_of_its_strips(case):
    """A solution is a list of wavelengths, one per strip row, so it is only good for its own map."""
    own, other = _v2_strips(case), _warp_strips(case)
    good = _lines(own).weight > 0.05
    limit = 300 if case.mode == "WIDE" else 150
    if case.mode == "HIRES-Y":  # WARP's rectified rows wander from the detector rows by 0.65 rows
        moved = {m: lam[::2] for m, lam in _solved(other)[0].items()}  # WARP's lie half as far apart
        assert np.std(_lines(own, wavelength=moved).off[good]) > 2 * limit
    # read at the same detector row on the trace, the two solutions are one and the same
    for m in case.orders:
        found, weight = (part[m] for part in _solved(own)[1:])
        rows = np.linspace(*found[weight > 0.1][[0, -1]], 50)
        a, b = (np.interp(rows, arc.row[m], _solved(arc)[0][m]) for arc in (own, other))
        assert np.sqrt(np.mean((C * (a / b - 1)) ** 2)) < limit


def test_an_archive_set_stands_in_for_its_raw_frames(tmp_path):
    """From the finished WARP set and from the raw frames, a detector pixel gets the same wavelength.

    The first way is that of ``decanter.v2.calibrate``: WARP's trace and
    surfaces for step five, its arc spectra for step six, and the solution
    moved onto step five's rows. The pixels are those of the two nod positions.
    """
    case = cases.CALIBRATION["calibration_LCO25b_setting2_HIRES-Y100"]
    calibration = v2.calibrate(cases.archive_set(case.name), cache=tmp_path, **cases.OFF)
    x, y, row = (calibration["c5"][key] for key in ("x", "y", "row"))
    wavelength = calibration["c6"]["wavelength"]
    # as smooth as the solution itself, up to both ends of the detector
    for wave in wavelength.values():
        smooth = np.polynomial.Polynomial.fit(row[163], wave, 4)(row[163])
        assert np.abs(C * (wave / smooth - 1)).max() < 20
    raw, here = _solved(_v2_strips(case))[0], _step(case, "c5")

    def at(x, y, wavelength, column, rows):
        # the strip rows that reach the column
        inside = np.flatnonzero(np.abs(column - x[:, 36]) < 36)
        return np.interp(rows, y[inside, column - x[inside, 0]], wavelength[inside])

    off = []
    for m in case.orders:
        for nod in (-17, 15):
            for middle in range(400, 1800, 100):
                column = round(here["trace"][m][middle] + here["x"][m][middle, 0]) + nod
                one = at(x[m], y[m], wavelength[m], column, middle)
                two = at(here["x"][m].astype(int), here["y"][m], raw[m], column, middle)
                off.append((m, C * (one / two - 1)))
    order, off = np.array(off).T
    # WARP's map leaves the lamp lines bowed, so that its spectra put them 0.03 rows, 70 m/s, early;
    # step nine takes that out with the offset of the frame
    assert abs(off.mean()) < 100 and np.std(off) < 150 and np.std(off[order == 163]) < 50


# --- the atmosphere, measured by v1.1.1 -------------------------------------------------------------------------


def _atmosphere(spectra, wavelength, mode, kind):
    """Lines of the atmosphere in one frame: ``(order, laboratory wavelength, sample, error)``.

    ``kind`` is ``"OH"`` (emission, sky spectra) or ``"H2O"`` (absorption, star
    spectra). The line table, the line shapes and the centroid fit are v1.1.1's
    (``decanter.wavecal``); ``wavelength`` only tells where to look.
    """
    config = AnchorConfig.for_mode(mode)
    table, width = LineTable.load(), config.fwhm  # km/s
    lines = []
    for m, lam in wavelength.items():
        if kind == "OH":
            found = build_oh_features(table, lam.min() + 3, lam.max() - 3, config.R, imin=1e-3)
            lines += [(m, line) for line in found if line["clean"]]
        else:
            lines += [
                (m, q) for q in build_absorber_features(table, lam.min(), lam.max(), config.R)
            ]
    size = max(len(line["cu"]) for _, line in lines)
    parts = [
        np.stack([np.pad(q[k], (0, size - len(q[k]))) for _, q in lines]) for k in ("cu", "cr")
    ]

    def fit(shift, reach):
        cut = []
        for (m, line), s in zip(lines, shift, strict=True):
            u = C / 1e3 * (wavelength[m] / line["lref"] - 1)
            inside = (u > line["umin"] + s) & (u < line["umax"] + s)
            cut.append((u[inside], spectra[m][inside], np.ones(inside.sum())))
        longest = max(len(u) for u, *_ in cut)
        windows = [
            np.stack([np.pad(c[i], (0, longest - len(c[i]))) for c in cut]) for i in range(3)
        ]
        sigma = np.full(len(lines), width / 2.3548)
        r = fit_line_centroids(*windows, *parts, sigma, shift, np.full(len(lines), reach))
        r["snr"] = np.where(r["amp"] * (1 if kind == "OH" else -1) > 0, r["snr"], 0)
        return r

    # the frame sits a few km/s off the lamp: look for the one shift that shows the lines best
    trials = np.arange(-20, 20.1, width / 4)
    shown = [
        np.nansum(np.clip(fit(np.full(len(lines), t), width / 2)["snr"], 0, 30)) for t in trials
    ]
    start = np.full(len(lines), trials[np.argmax(shown)])
    r = fit(start, 2 * width)
    r = fit(np.where(np.isfinite(r["d"]), r["d"], start), 2 * width)
    clear = r["snr"] > (20 if kind == "OH" else 8)
    good = clear & (abs(r["d"] - start) < 1.5 * width)
    out = [
        (m, line["lref"], np.interp(-line["lref"] * (1 + 1e3 * d / C), -wavelength[m],
                                    np.arange(wavelength[m].size)), 1e3 * e)
        for (m, line), d, e, keep in zip(lines, r["d"], r["e_d"], good, strict=True) if keep
    ]  # fmt: skip
    return np.array(out)


def _left_over(lines, wavelength, row, floor, fitted=lambda row: row > 0):
    """What lines of the atmosphere are off by on a solution, m/s, and the weight of each.

    An offset and two slopes are taken out first, as step nine will. They are
    fitted to the lines on the rows ``fitted`` picks.
    """
    order, wave, sample, error = lines.T
    at = lambda values: np.array(  # noqa: E731
        [
            np.interp(x, np.arange(values[int(m)].size), values[int(m)])
            for m, x in zip(order, sample, strict=True)
        ]
    )
    off, row = C * (at(wavelength) / wave - 1), at(row)
    across = (2 * order - order.min() - order.max()) / np.ptp(order)
    terms = np.stack([np.ones_like(off), row / 1024 - 1, across], axis=1)
    base = 1 / (error**2 + floor**2)
    weight = base * fitted(row)
    for _ in range(30):
        plane = np.linalg.solve((terms.T * weight) @ terms, (terms.T * weight) @ off)
        left = off - terms @ plane
        weight = base * fitted(row) * np.clip(1 - left**2 * base / 25, 0, None) ** 2
    return left, weight, row


def _spectra(case, key, frame):
    return {
        m: read_image(cases.need(case.product(key, source="v111", frame=frame, order=m))).ravel()
        for m in case.orders
    }


@pytest.mark.parametrize("case, frame", cases.FRAMES, ids=cases.FRAME_IDS)
def test_the_night_sky_agrees_with_v2_as_well_as_with_warp(case, frame):
    arc, warp = _archive(case.calibration), _warp_solution(case.calibration)
    wavelength = _solved(arc)[0]
    lines = _atmosphere(_spectra(case, "sky_s8", frame), wavelength, case.mode, "OH")
    assert len(lines) >= (25 if case.mode == "WIDE" else 80)
    scatter = {}
    for name, solution in (("v2", wavelength), ("warp", warp)):
        left, weight, _ = _left_over(lines, solution, arc.row, 250 if case.mode == "WIDE" else 100)
        scatter[name] = np.sqrt(np.sum(weight * left**2) / weight.sum())
    assert scatter["v2"] < (500 if case.mode == "WIDE" else 200)
    assert scatter["v2"] < 1.03 * scatter["warp"], scatter


@pytest.mark.parametrize("night", ["Y4", "J1"])
def test_water_lines_side_with_v2_at_the_ends_of_the_orders(night):
    # Where an order has no lamp lines WARP's fit, with its 49 to 81 coefficients, runs off by
    # kilometres per second. The water lines in the light of a star are there too, and they tell.
    case = cases.DEVELOPMENT[night]
    arc, warp = _archive(case.calibration), _warp_solution(case.calibration)
    wavelength = _solved(arc)[0]
    # nods A, B, B, A; WARP's map sets the two nods 0.5 km/s apart, so a line is taken at their mean
    frames = [
        _atmosphere(_spectra(case, "s8", i), wavelength, case.mode, "H2O") for i in (1, 2, 3, 4)
    ]
    seen = [{(m, wave): (sample, error) for m, wave, sample, error in lines} for lines in frames]
    every = [line for line in seen[0] if all(line in frame for frame in seen)]
    lines = np.array([(*line, *np.mean([frame[line] for frame in seen], axis=0)) for line in every])

    def middle(row):
        return (row > 350) & (row < 1650)

    in_the_middle, at_the_ends = {}, {}
    for name, solution in (("v2", wavelength), ("warp", warp)):
        left, _, row = _left_over(lines, solution, arc.row, 100, fitted=middle)
        in_the_middle[name] = _robust(left[middle(row)])
        at_the_ends[name] = np.sqrt(np.mean(np.clip(left[~middle(row)], -3000, 3000) ** 2))
    assert middle(row).sum() > 200 and (~middle(row)).sum() > 50
    assert in_the_middle["v2"] < 1.05 * in_the_middle["warp"], in_the_middle
    assert at_the_ends["v2"] < 0.9 * at_the_ends["warp"], at_the_ends


# --- what must not change the answer, and what must ------------------------------------------------------------


@pytest.mark.parametrize("name", ONE_PER_MODE)
@pytest.mark.parametrize("rows", [-70, 70])
def test_the_pattern_is_found_wherever_it_moved(name, rows):
    # when the echelle turns, the lines move by a velocity that is 16 % larger at the last row
    arc = _archive(name)
    flux, mask, row, line_list = arc.inputs
    wavelength = _solved(arc)[0]
    per_row = np.mean([np.log(w[0] / w[-1]) / 2047 for w in wavelength.values()])
    moved = {}
    for m, lines in line_list.items():
        place = lambda wave, m=m: np.interp(-wave, -wavelength[m], row[m])  # noqa: E731
        shift = rows * per_row * (1 + 0.16 * (place(lines[:, 1]) / 1024 - 1))
        moved[m] = np.stack([place(lines[:, 1] * (1 + shift)), lines[:, 1]], axis=1)
    again = solve(flux, mask, row, moved)[0]
    assert max(np.abs(C * (again[m] / wavelength[m] - 1))[200:-200].max() for m in row) < 5


@pytest.mark.parametrize("name", [ONE_PER_MODE[0], ONE_PER_MODE[2]])
@pytest.mark.parametrize("wrong", [-1, 1])
def test_order_labels_off_by_one_are_plain_to_see(name, wrong):
    # WARP searches for the order numbers, and in WIDE its search settled one off: the fit cannot
    # tell. Here they are given, and under a wrong number next to no line is in place.
    arc = _archive(name)
    flux, mask, row, line_list = arc.inputs
    dark = {m: 0 * f for m, f in flux.items()}
    weight = solve({m: flux.get(m + wrong, dark[m]) for m in flux}, mask,
                   {m: row.get(m + wrong, row[m]) for m in row}, line_list)[2]  # fmt: skip
    share = lambda weight: np.mean(np.concatenate(list(weight.values())) > 0.1)  # noqa: E731
    assert share(_solved(arc)[2]) > 0.6 and share(weight) < 0.12


def _made_up(step=0.5, bad=0.05):
    """An arc with a known solution: listed lines, as many unlisted ones, lamp glow and noise."""
    lines = _lines(_archive(ONE_PER_MODE[0]))
    rng = np.random.default_rng(0)
    row = np.arange(0, 2048, step)
    flux, truth = {}, {}
    for m, listed in ARC_LINES["HIRES-Y"].items():
        truth[m] = _refit(lines, lines.weight, np.full(row.size, m), row)
        at = np.interp(-listed[:, 1], -truth[m], row)
        at = np.concatenate([at, rng.uniform(0, 2047, at.size)])
        height = 10 ** rng.uniform(1.3, 4, at.size)
        light = np.exp(-0.5 * ((row[:, None] - at) / 0.9) ** 2) @ height
        light += 500 + 300 * np.cos(row / 700)
        flux[m] = light[:, None] + rng.normal(0, 3, (row.size, 9))
    mask = {m: rng.random(f.shape) < bad for m, f in flux.items()}
    flux = {m: np.where(mask[m], 1e6, f) for m, f in flux.items()}  # a masked pixel is never read
    return (flux, mask, dict.fromkeys(flux, row), ARC_LINES["HIRES-Y"]), truth


@pytest.mark.parametrize("step", [0.5, 1.0])
def test_a_known_solution_comes_back(step):
    inputs, truth = _made_up(step)
    wavelength, _, weight = solve(*inputs)
    inside = slice(int(100 / step), int(1950 / step))
    off = np.stack([C * (np.asarray(wavelength[m]) / truth[m] - 1)[inside] for m in truth])
    assert np.sqrt(np.mean(off**2)) < 15 and np.median(np.abs(off)) < 5
    assert np.mean(np.concatenate(list(weight.values())) > 0.5) > 0.7


def test_wrong_lines_in_the_list_are_left_out():
    (flux, mask, row, line_list), truth = _made_up()
    rng = np.random.default_rng(1)
    broken, wrong = {}, {}
    for m, lines in line_list.items():
        wrong[m] = rng.random(len(lines)) < 0.08
        error = rng.choice([-1, 1], len(lines)) * rng.uniform(0.03, 0.3, len(lines))  # Angstrom
        broken[m] = lines + np.stack([0 * error, error * wrong[m]], axis=1)
    wavelength, _, weight = solve(flux, mask, row, broken)
    wrong, weight = (np.concatenate([np.asarray(a[m]) for m in truth]) for a in (wrong, weight))
    assert wrong.sum() > 20 and np.mean(weight[wrong] < 0.01) > 0.9
    off = np.stack([C * (np.asarray(wavelength[m]) / truth[m] - 1)[200:3900] for m in truth])
    assert np.sqrt(np.mean(off**2)) < 20


def test_runs_under_jit_and_grad():
    (flux, mask, row, line_list), _ = _made_up(bad=0)
    plain = v2.wavelength_solution(flux, mask, row, line_list)
    jitted = solve(flux, mask, row, line_list)
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(jitted), strict=True):
        assert a.dtype == jnp.float64 and np.allclose(a, b, rtol=1e-9, atol=1e-6)

    # sliding the light of one order along the rows moves He I as the gradient says
    slide = {m: np.gradient(f, axis=0) * (m == 163) for m, f in flux.items()}
    he_i = jax.jit(lambda flux: v2.wavelength_solution(flux, mask, row, line_list)[0][163][2180])
    gradient = jax.jit(jax.grad(he_i))(flux)
    assert all(np.isfinite(g).all() for g in gradient.values())
    slope = sum(float(np.sum(gradient[m] * slide[m])) for m in flux)
    ahead, behind = (he_i({m: flux[m] + t * slide[m] for m in flux}) for t in (1e-3, -1e-3))
    assert slope != 0 and np.isclose(slope, float(ahead - behind) / 2e-3, rtol=1e-2)


# --- step files and the one plot -----------------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_step_file_and_plot(case):
    arc = _v2_strips(case)
    wavelength, line_row, line_weight = _solved(arc)
    write_step(case.outdir, case.name, "c6", wavelength=wavelength,
               line_row=line_row, line_weight=line_weight)  # fmt: skip
    _plot(case, arc)


def _plot(case, arc):
    """One order of the arc with the lines used, and how far each line of every order is off."""
    vp = cases.vplot()
    lines = _lines(arc)
    order = cases.HE_ORDER[case.mode]
    here, used = lines.order == order, lines.weight > 0.05
    light = np.asarray(_slit_mean(arc.flux[order], arc.mask[order]))
    lit = np.flatnonzero(light > 0)[[0, -1]]
    wavelength, light = (a[lit[0] : lit[1] + 1] for a in (_solved(arc)[0][order], light))

    fig, (top, bottom) = vp.figure(nrows=2)
    high = light.max()
    top.plot(
        wavelength, np.maximum(light, 1), color=vp.BEFORE, lw=0.8, label=f"ThAr arc, order m{order}"
    )
    marks = dict(ymin=high * 1.6, ymax=high * 6, lw=1.4)
    top.vlines(
        lines.wave[here & used], color=vp.V2, label=f"{(here & used).sum()} lines used", **marks
    )
    if (here & ~used).any():
        left_out = lines.wave[here & ~used]
        top.vlines(left_out, color=vp.FLAG, label=f"{left_out.size} listed, left out", **marks)
    if wavelength.min() < cases.HE < wavelength.max():
        top.axvline(cases.HE, color=vp.INK, lw=0.9, ls=":", label="He I 10833.3 Å")
    top.set_yscale("log")
    top.set_ylim(np.percentile(light, 2) / 2, high * 60)
    top.set_xlim(wavelength.min(), wavelength.max())
    top.set_xlabel("vacuum wavelength [Å]")
    top.set_ylabel("lamp counts / flat [ADU]")
    top.legend(loc="upper left", ncols=4, columnspacing=1.4, handlelength=1.4)

    limit = 1300 if case.mode == "WIDE" else 520
    others = used & ~here
    bottom.plot(
        lines.wave[others], lines.off[others], ".", color=vp.BEFORE, ms=4, label="all other orders"
    )
    bottom.plot(
        lines.wave[here & used],
        lines.off[here & used],
        "o",
        color=vp.V2,
        ms=5,
        label=f"order m{order}",
    )
    bottom.axhline(0, color=vp.INK2, lw=0.6)
    bottom.set_ylim(-limit, limit * 1.35)
    bottom.set_xlabel("vacuum wavelength [Å]")
    bottom.set_ylabel("fitted minus laboratory [m/s]")
    bottom.legend(loc="upper right", ncols=2)
    vp.header(
        fig, test=case.name, frame=f"raw {case.night}", step="c6", name="wavelength_solution",
        what="Lamp lines used, and how far the fitted wavelengths are from the laboratory ones",
        stat=f"rms {np.std(lines.off[used]):.0f} m/s over {used.sum()} lines",
    )  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="c6")
