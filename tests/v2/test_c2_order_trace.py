"""Calibration step two, ``order_trace``, against the pinholes, WARP and decanter v1.1.1.

The step is tested alone: it is given the master multihole frame of each
calibration case, and its trace is held against

* the pinholes themselves, measured here a second way (stacks of 60 rows
  straightened along the trace, so that the faint corners can be judged too);
* WARP's trace of the same frame and v1.1.1's (``trace_apertures``);
* frames with a known answer: real ones that are shifted, and synthetic ones;
* the raw pinhole frames of 13 nights and the WARP sets published for them;
* the lit slit in the flat, which the order mask has to cover.

v2 differs from WARP on purpose where WARP is not on the centre hole. The
tests and the plots show which of the two is on it. The checks of the plan
(``qa/decanter_v2_validation/ALL_CHECKS.md``) are c2-archive, c2-centroid and
c2-labels.
"""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from decanter.calib import Calibration
from decanter.calib.aperture import ApertureSet
from decanter.v2 import c2_order_trace, order_trace
from decanter.v2.c2_order_trace import GUESS, HOLES
from decanter.v2.io import read_image, write_step
from tests.v2 import cases, v111
from tests.v2.cases import LAMP_NIGHTS, WARP_WRONG_HOLE

# decanter v1.1.1, the reference these tests compare with
trace_apertures = v111.module("calib.trace").trace_apertures
scatter_aperture_mask = v111.module("image2d.apscatter").scatter_aperture_mask

CASES = list(cases.CALIBRATION.values())
IDS = [case.mode for case in CASES]
HIRES_Y, HIRES_J, WIDE = CASES
ROWS = np.arange(2048)
#: Rows compared with WARP: the pinhole images are single-peaked there.
UPPER = slice(600, 2000)

_step = jax.jit(order_trace)


def _run(image, mode):
    """The trace as ``[order, y]``, in order of the echelle order, and the order mask."""
    trace, order_mask = _step(image, GUESS[mode])
    return np.array(list(trace.values())), np.asarray(order_mask)


@cache
def _multihole(case):
    return read_image(cases.need(case.product("c1_multihole")))


@cache
def _traced(case):
    return _run(_multihole(case), case.mode)


@cache
def _flat(case):
    lamp_on, lamp_off = (cases.need(case.product(key)) for key in ("c1_flat_on", "c1_flat_off"))
    return read_image(lamp_on) - read_image(lamp_off)


@cache
def _reference(case, source):
    """WARP's or v1.1.1's trace of the same frame, ``[order, y]``, counted from zero."""
    if source == "warp":
        apertures = ApertureSet.load(cases.need(case.product("c2"))).apertures
        return np.array([apertures[order].trace_x for order in case.orders]) - 1
    traces = trace_apertures(_multihole(case), case.mode).traces
    return np.array([traces[order] for order in case.orders]) - 1


def _straight(image, trace, offset):
    """``image`` at ``trace + offset`` on every row, ``[y, offset]``, linear along the row."""
    at = np.broadcast_arrays(ROWS[:, None], trace[:, None] + offset)
    return map_coordinates(image, at, order=1, mode="nearest")


def _hole(image, trace):
    """Centre hole minus ``trace`` [pixels] and its flux on one row [ADU], in 34 stacks of 60 rows.

    Median of the straightened rows, then the centroid within 4 pixels above
    the lowest value. It shares no code with the step and needs no weights,
    because a stack measures a hole too faint to see on one row.
    """
    offset = np.arange(-8, 8.01, 0.25)
    stacks = np.median(_straight(image, trace, offset)[4:2044].reshape(34, 60, -1), axis=1)
    centre = np.zeros(34)
    for _ in range(6):
        near = np.abs(offset - centre[:, None]) <= 4
        floor = np.where(near, stacks, np.inf).min(axis=1, keepdims=True)
        light = np.where(near, stacks - floor, 0.0)
        centre = (light * offset).sum(axis=1) / light.sum(axis=1)
    return centre, 0.25 * light.sum(axis=1)


@cache
def _holes(case, source="v2"):
    """``_hole`` for every order of a trace: offsets and fluxes, ``[order, stack]``."""
    traces = _traced(case)[0] if source == "v2" else _reference(case, source)
    centre, flux = zip(*(_hole(_multihole(case), trace) for trace in traces), strict=True)
    return np.array(centre), np.array(flux)


def _rms(values, where):
    return np.sqrt(np.mean(np.where(where, values, 0) ** 2, axis=1) / np.mean(where, axis=1))


# --- the trace is on the pinholes ----------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_trace_follows_the_centre_hole(case):
    offset, flux = _holes(case)
    lit = flux > 250  # one row of a hole; the centre of an order has 40,000 and more
    assert lit.mean() > 0.98
    assert _rms(offset, lit).max() <= 0.05  # worst order: 0.023 Y, 0.034 J, 0.026 WIDE
    assert np.median(_rms(offset, lit)) <= 0.012
    thirds = np.array_split(np.where(lit, offset, np.nan), 3, axis=1)
    assert np.abs([np.nanmedian(third, axis=1) for third in thirds]).max() <= 0.03  # 0.018 at most
    assert np.abs(offset[lit]).max() <= 0.15  # any stack of any order
    assert np.abs(offset[~lit]).max(initial=0) <= 0.9  # the dark corner of HIRES-J


def test_trace_follows_the_holes_into_the_faint_corner():
    """WIDE order 42 below row 350, the faintest corner of the mode.

    The lamp is 30 to 1,000 times fainter there than in the middle of the order.
    The slit in the flat moves with the holes, so that is where the light goes.
    """
    offset, flux = _holes(WIDE)
    corner = slice(0, 6)
    assert flux[0].max() > 80_000 and flux[0, corner].max() < 4000 and flux[0, 0] < 200
    assert np.abs(offset[0, corner]).max() <= 0.2
    # a surface through the bright rows alone misses the corner by more than a pixel
    order = jnp.asarray(WIDE.orders, dtype=float)
    guess = jnp.asarray([GUESS["WIDE"][m] for m in WIDE.orders], dtype=float)
    x, weight = c2_order_trace._follow(jnp.asarray(_multihole(WIDE)), guess)
    bright_only = np.asarray(c2_order_trace._surface(order, x, weight * (weight > 0.95)))
    assert np.abs(bright_only[0] - _traced(WIDE)[0][0])[:100].max() > 1


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_trace_is_on_the_centre_hole_and_not_on_a_neighbour(case):
    """The lit slit lies the same way about the trace in every order.

    Its edges (half the light) are 29 pixels to the left and 28 to the right. A
    trace on a neighbouring hole would shift them by 9 pixels.
    """
    offset = np.arange(-42, 42.01, 0.25)
    middle = []
    for trace in _traced(case)[0]:
        profile = np.median(_straight(_flat(case), trace, offset)[700:1500], axis=0)
        inside = profile > 0.5 * np.median(profile[np.abs(offset) < 20])
        left = offset[(offset < 0) & ~inside].max()
        right = offset[(offset > 0) & ~inside].min()
        assert -30.5 < left < -28 and 26.5 < right < 29
        middle.append((left + right) / 2)
    assert np.ptp(middle) < 0.8


# --- the same frame through WARP and v1.1.1 --------------------------------------


@pytest.mark.parametrize("source", ("warp", "v111"))
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_trace_agrees_with_the_reference(case, source):
    """Offset and shape of every order, rows 600 to 2000."""
    right_hole = np.array([case is not HIRES_J or m not in WARP_WRONG_HOLE for m in case.orders])
    difference = (_reference(case, source) - _traced(case)[0])[right_hole]
    offset = np.median(difference[:, UPPER], axis=1)
    assert np.abs(offset).max() <= (0.03 if source == "warp" else 0.12) and offset.std() <= 0.02
    shape = (difference[:, UPPER] - offset[:, None]).std(axis=1)
    assert shape.max() <= 0.15
    # where the shapes differ by more than 0.05 pixels, v2 is the one on the holes
    ours, flux = (a[right_hole, 10:33] for a in _holes(case))
    theirs = _holes(case, source)[0][right_hole, 10:33]
    differs = shape > 0.05
    ours, theirs = (
        _rms(offsets - np.median(offsets, axis=1, keepdims=True), flux > 250)
        for offsets in (ours, theirs)
    )
    assert np.all(ours[differs] <= 0.03) and np.all(theirs[differs] > 1.5 * ours[differs])


def test_warp_is_on_a_neighbouring_hole_in_hires_j():
    """12 of the 24 orders on 2025-08-09; WARP's pattern file is 0.9 % too short."""
    for source in ("warp", "v111"):
        difference = _reference(HIRES_J, source) - _traced(HIRES_J)[0]
        holes = np.round(np.median(difference[:, UPPER], axis=1) / 8.85).astype(int)
        assert {m: h for m, h in zip(HIRES_J.orders, holes, strict=True) if h} == WARP_WRONG_HOLE


# --- orders and labels -------------------------------------------------------------


@pytest.mark.parametrize(
    "case, order, window, spacing",
    [
        (HIRES_Y, 163, (455, 491), (78.3, 78.8)),  # the plan's ``c2-labels``
        (HIRES_J, 142, (1110, 1135), (75.0, 75.6)),
        (WIDE, 52, (1250, 1295), (82.0, 82.8)),
    ],
    ids=IDS,
)
def test_orders_and_labels(case, order, window, spacing):
    trace, _ = _traced(case)
    assert tuple(sorted(GUESS[case.mode])) == case.orders
    assert trace.shape == (len(case.orders), 2048)
    middle = trace[:, 1024]
    i = case.orders.index(order)
    assert window[0] < middle[i] < window[1]
    assert spacing[0] < middle[i + 1] - middle[i] < spacing[1]
    assert np.all(np.diff(trace, axis=0) > 50)  # orders never cross or swap
    assert np.abs(np.diff(middle, 3)).max() < 0.5  # no order skipped or doubled


# --- frames with a known answer ----------------------------------------------------


@pytest.mark.parametrize("shift", (9.0, -25.0, 0.25))
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_shifted_frame_shifts_the_trace(case, shift):
    """9 pixels is one pinhole and 25 more than the pattern has ever moved."""
    image = _multihole(case)
    if shift == int(shift):
        shifted = np.roll(image, int(shift), axis=1)
    else:
        shifted = (1 - shift) * image + shift * np.roll(image, 1, axis=1)
    trace, _ = _run(shifted, case.mode)
    inside = slice(1, -1)  # the outer orders lose or gain holes at the edge of the detector
    moved = (trace - _traced(case)[0])[inside]
    assert np.abs(np.median(moved, axis=1) - shift).max() <= 0.02
    lit = np.repeat(_holes(case)[1][inside] > 1000, 60, axis=1)
    assert np.abs(moved[:, 4:2044][lit] - shift).max() <= 0.1


def _synthetic(mode, shift, rng):
    """A pinhole frame whose trace is known, with a bend that no polynomial holds exactly."""
    y = (ROWS - 1024) / 1024
    order = np.array(sorted(GUESS[mode]), dtype=float)
    # a smooth curve through the starting points, which are rounded to whole pixels
    middle = np.polynomial.Polynomial.fit(1 / order, [GUESS[mode][m] for m in order], 5)(1 / order)
    across = (middle[:, None] - 1024) / 1024
    bend = 105 * y - 12 * y**2 + 4 * across * y + 1.5 * np.sin(2 * y + 3 * across)
    truth = middle[:, None] + shift + bend
    image = np.full((2048, 2048), 300.0)
    column = np.arange(2048)
    blaze = 25_000 * np.exp(-1.5 * y**2)
    for centre in truth:
        for hole, light in zip(HOLES * 1.01, (0.5, 0.9, 1, 0.9, 0.74, 0.6, 0.47), strict=True):
            x = centre[:, None] + hole
            image += light * blaze[:, None] * np.exp(-0.5 * ((column - x) / 1.1) ** 2)
    return truth, rng.normal(image, np.sqrt(image / cases.PIXEL_GAIN + 9))


@pytest.mark.parametrize("shift", (0.0, -20.3, 3.7))
@pytest.mark.parametrize("mode", list(GUESS))
def test_recovers_a_known_trace(mode, shift):
    truth, image = _synthetic(mode, shift, np.random.default_rng(2))
    trace, _ = _run(image, mode)
    on_detector = (truth > 32) & (truth < 2015)
    assert np.abs(trace - truth)[on_detector].max() <= 0.05
    assert np.sqrt(np.mean((trace - truth)[on_detector] ** 2)) <= 0.01


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_bad_pixels_do_not_move_the_trace(case):
    """2 % more bad pixels, and a dead patch of 30 by 30 pixels on the centre hole of an order."""
    rng = np.random.default_rng(3)
    image = _multihole(case).copy()
    image[rng.random(image.shape) < 0.01] = 0
    image[rng.random(image.shape) < 0.01] = 60_000
    middle = len(case.orders) // 2
    x = int(_traced(case)[0][middle, 1500])
    image[1485:1515, x - 15 : x + 15] = 0
    moved = _run(image, case.mode)[0] - _traced(case)[0]
    lit = np.repeat(_holes(case)[1] > 1000, 60, axis=1)
    assert np.sqrt(np.mean(moved[:, 4:2044][lit] ** 2)) <= 0.03
    assert np.abs(moved[middle, 1450:1550]).max() <= 0.05


# --- every night with raw pinhole frames ---------------------------------------------


def _raw(night, numbers):
    return [read_image(path) for path in cases.raw_frames(night, numbers)]


@pytest.mark.parametrize("night", LAMP_NIGHTS)
def test_every_night_of_raw_pinhole_frames(night):
    """HIRES-Y from 2023 to 2026; the two other nights are the HIRES-J and WIDE cases."""
    _, holes, name, same_night = LAMP_NIGHTS[night]
    image = np.median(_raw(night, holes), axis=0)
    trace, _ = _run(image, "HIRES-Y")
    for order in trace[::5]:
        offset, flux = _hole(image, order)
        assert np.sqrt(np.mean(offset[flux > 250] ** 2)) <= 0.04

    published = Calibration.from_dir(cases.archive_set(name))
    apertures = ApertureSet.load(published.apdb_multihole).apertures
    warp = np.array([apertures[m].trace_x for m in sorted(GUESS["HIRES-Y"])]) - 1
    offset = np.median((warp - trace)[:, UPPER], axis=1)
    assert np.ptp(offset) <= 0.06  # every order moves together
    assert np.abs(offset).max() <= (0.03 if same_night else 0.9)  # the spectrograph drifts


# --- the order mask --------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_order_mask_is_warps_apertures(case):
    """65 pixels about each trace, as WARP's scattered-light apertures, and all beyond the last."""
    trace, mask = _traced(case)
    assert mask.dtype == bool and mask.shape == (2048, 2048)
    column = np.arange(2048)
    for centre in np.round(trace):
        assert mask[np.abs(column - centre[:, None]) <= 32].all()
    assert mask[column < trace[0][:, None]].all() and mask[column > trace[-1][:, None]].all()

    apertures = ApertureSet.load(cases.need(case.product("c2_scatter_apertures")))
    warp = scatter_aperture_mask(apertures, 2048, 2048, buffer=-0.5)
    between = (column > trace[0][:, None]) & (column < trace[-1][:, None])
    if case is not HIRES_J:  # WARP's apertures are off by a hole there
        assert abs(mask[between].mean() - warp[between].mean()) < 0.001
        near_edge = np.abs(mask[between].astype(int) - warp[between]).mean()
        assert near_edge < 0.015  # rounding of the edges, and WARP's drift below row 600


FLATS = {
    "HIRES-Y": lambda: (_flat(HIRES_Y), _traced(HIRES_Y)),
    "HIRES-J": lambda: (_flat(HIRES_J), _traced(HIRES_J)),
    "WIDE": lambda: (_flat(WIDE), _traced(WIDE)),
    # the slit sits 1.7 pixels further right about the pinholes in the 2023 sets
    "2023": lambda: _night_flat("2023_06_04", 37546, 37517),
    # the wider slit, 140 micron
    "slit 140": lambda: _night_flat("2025_08_07", 53530, 53500),
}


def _night_flat(night, lamp_on, lamp_off):
    """Difference of a lamp-on and a lamp-off frame, and the trace of the night's pinhole frames."""
    on, off = _raw(night, (lamp_on, lamp_off))
    return on - off, _run(np.median(_raw(night, LAMP_NIGHTS[night][1]), axis=0), "HIRES-Y")


@pytest.mark.parametrize("name", FLATS)
def test_order_mask_covers_the_lit_slit(name):
    """Step three reads the pixels outside the mask as dark: they hold under 4 % of the flat."""
    flat, (trace, mask) = FLATS[name]()
    offset, rows = np.arange(-45, 46), np.arange(700, 1500)
    checked = 0
    for i in range(1, len(trace) - 1):
        left, right = trace[i] - trace[i - 1], trace[i + 1] - trace[i]
        if min(left[1024], right[1024]) < 78:
            continue  # no dark pixels between the orders
        profile = np.median(_straight(flat, trace[i], offset)[rows], axis=0)
        level = np.median(profile[np.abs(offset) < 20])
        dark = min(profile[:12].min(), profile[-12:].min())
        covered = mask[rows[:, None], np.round(trace[i][rows, None]).astype(int) + offset]
        outside = offset[~covered.all(axis=0)]
        # the first pixel outside the mask on each side of the trace
        for edge in (outside[outside < 0].max(), outside[outside > 0].min()):
            assert (profile[offset == edge][0] - dark) / (level - dark) < 0.04
        assert not mask[1100][int(trace[i][1100]) + 38]  # and the gap itself stays readable
        checked += 1
    assert checked >= 4


# --- JAX ---------------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    image = jnp.asarray(_multihole(WIDE))
    plain, plain_mask = order_trace(np.asarray(image, dtype=np.float32), GUESS["WIDE"])
    jitted, jitted_mask = jax.jit(order_trace)(image, GUESS["WIDE"])
    assert list(plain) == list(jitted) == list(WIDE.orders)
    assert all(np.allclose(plain[m], jitted[m], rtol=0, atol=1e-6) for m in plain)
    assert np.mean(np.asarray(plain_mask) != np.asarray(jitted_mask)) < 1e-6
    assert plain[52].dtype == jnp.float64 and plain_mask.dtype == jnp.bool_

    # light added to the right of the centre hole pulls the trace to the right, by what grad says
    y, x = 1000, int(plain[52][1000]) + 2

    def centre(added):
        rows = jnp.arange(y - 5, y + 5)
        return order_trace(image.at[rows, x].add(added), GUESS["WIDE"])[0][52][y]

    slope = jax.grad(centre)(0.0)
    assert slope > 0 and np.isclose(slope, (centre(20.0) - centre(-20.0)) / 40, rtol=0.05)
    gradient = jax.grad(lambda image: order_trace(image, GUESS["WIDE"])[0][52][y])(image)
    assert np.isfinite(gradient).all() and np.any(np.asarray(gradient)[y])


def test_a_subset_of_the_orders_gives_the_same_trace():
    """``guess`` names the orders, in any order of its keys."""
    some = {m: GUESS["HIRES-Y"][m] for m in range(180, 160, -1)}
    trace, _ = order_trace(_multihole(HIRES_Y), some)
    assert list(trace) == list(range(161, 181))
    ours = _traced(HIRES_Y)[0][2:22]
    assert np.abs(np.array(list(trace.values())) - ours)[:, 40:2000].max() <= 0.1


# --- step file and plot --------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_step_file_and_plot(case):
    traces, mask = _traced(case)
    trace = dict(zip(case.orders, traces, strict=True))
    write_step(case.outdir, case.name, "c2", trace=trace, order_mask=mask)
    _plot(case)


def _plot(case):
    """The traces, a zoom of the pinhole frame, and how far the holes are from the trace."""
    vp = cases.vplot()
    image, (traces, _) = _multihole(case), _traced(case)
    warp = _reference(case, "warp")
    # the He I order; in HIRES-J, which has no He I, an order that WARP put on the wrong hole
    order = {"HIRES-Y": 163, "HIRES-J": 146, "WIDE": 52}[case.mode]
    i = case.orders.index(order)

    fig, (left, middle, right) = vp.figure(ncols=3)
    for m, trace in zip(case.orders, traces, strict=True):
        left.plot(trace, ROWS, color=vp.V2, lw=2.4 if m == order else 0.8)
    for m in {case.orders[0], order, case.orders[-1]}:
        x = traces[case.orders.index(m), -1]
        left.text(x, 2075, str(m), ha="center", va="bottom", fontsize=8, color=vp.INK2)
    left.set(xlim=(0, 2048), ylim=(0, 2048), xlabel="x [pixel]", ylabel="y [pixel]")
    left.set_title(f"the {len(traces)} traces (m{order} bold)", loc="left", pad=16)

    y0, y1, x0 = 984, 1064, round(traces[i, 1024]) - 36
    cut = image[y0:y1, x0 : x0 + 73]
    extent = (x0 - 0.5, x0 + 72.5, y0 - 0.5, y1 - 0.5)
    top = float(np.percentile(cut, 99.9))
    vp.image(middle, cut, extent=extent, vmin=0, vmax=top, label="counts [ADU]", ylabel="")
    y = np.arange(y0 + 5, y1, 10)
    middle.plot(warp[i, y], y, "s", color=vp.WARP, ms=8, mec="white", mew=1.0, label="WARP")
    middle.plot(traces[i, y], y, "o", color=vp.V2, ms=5.5, mec="white", mew=1.2, label="v2")
    middle.set(xlim=extent[:2], ylim=extent[2:])
    middle.set_title(f"pinholes of m{order} (WARP: squares)", loc="left", pad=16)

    y = 4 + 60 * np.arange(34) + 30
    ours, flux = _holes(case)
    theirs = _holes(case, "warp")[0]  # from the hole that WARP is on
    wrong = np.count_nonzero(np.abs(np.median(warp - traces, axis=1)) > 4)
    for offsets, color, name in ((theirs, vp.WARP, "WARP"), (ours, vp.V2, "v2")):
        shown = np.where(flux > 250, offsets, np.nan)
        right.plot(y, shown.T, color=color, lw=0.5, alpha=0.6)
        right.plot([], [], color=color, lw=2, label=name)
    right.axhline(0, color=vp.INK2, lw=0.6)
    right.set(xlim=(0, 2048), ylim=(-0.45, 0.85), xlabel="y [pixel]")
    right.set_ylabel("centre hole minus trace [pixel]")
    title = "offset from the hole each is on" if wrong else f"all {len(traces)} orders"
    right.set_title(title, loc="left", pad=16)
    right.legend(loc="upper right")

    lit = flux > 250
    what = "centre of the slit (middle pinhole) followed over the detector in every order"
    stat = f"hole minus trace, rms: v2 {np.std(ours[lit]):.3f} px, WARP "
    if wrong:
        stat += f"on the wrong pinhole in {wrong} orders"
    else:
        stat += f"{np.std(theirs[lit]):.3f} px"
    frame = f"raw {case.night}"
    vp.header(fig, test=case.name, frame=frame, step="c2", name="order_trace", what=what, stat=stat)
    vp.save(fig, cases.PLOTS, test=case.name, step="c2")
