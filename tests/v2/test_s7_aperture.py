"""Step seven, ``aperture``, against WARP and decanter v1.1.1.

The step is tested alone, on rectified orders of the references, brought into
the layout v2 uses: the rows that lie on the detector and the columns near the
trace. Whether the centre is right is judged in three ways:

* WARP's own centre search, run along ``trace + center`` instead of along the
  trace, must find the star at zero. (WARP logs one centre per order, for a
  star that drifts by several pixels along the order, so its number cannot be
  compared row by row.)
* The centroid of the light in twelve pieces along the order must lie on
  ``trace + center``.
* On strips made here, the centre is known.
"""

from functools import cache, lru_cache
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from decanter.calib.aperture import ApertureSet
from decanter.io.apdb import parse
from decanter.v2 import aperture
from decanter.v2.io import read_image, read_step, step_path, write_step
from decanter.v2.s8_optimal_extraction import HALF_WIDTH as WINDOW
from tests.v2 import cases, v111
from tests.v2.cases import FRAME_IDS, FRAMES, HE_ORDER, OTHER, SOURCES

# decanter v1.1.1, the reference these tests compare with
decanter_v111 = v111.module()
Config, _comp_dy = decanter_v111.Config, decanter_v111.api._comp_dy
warp_abbaflag = v111.module("extract.aperture_solve").warp_abbaflag
rectify_orders_multi = v111.module("fast.rectify").rectify_orders_multi
psf = v111.module("utils.psf")

HELIUM = {"HIRES-Y": 1088, "WIDE": 718}  # detector row of He I in its order

NIGHT = cases.DEVELOPMENT["Y1"]


# --- rectified orders ------------------------------------------------------------

KEPT = cases.REFS / "s7_strips"  # strips made here once, about 5 s each
HALF = 45  # columns kept on each side of the trace


@cache
def _reference_trace(case, order, rows):
    """Column of the slit centre in the reference strip, and the reference aperture."""
    entry = parse(cases.warp_set(case).ref_trans_apdbs[order])[order]
    return psf.warp_trace_x(entry, rows) - 1.0, entry


@cache
def _reference_mask(case, order):
    """True where a strip pixel is off the detector or comes from a flat below 0.05 (step four)."""
    path = KEPT / "masks" / f"{case.calibration}_m{order}.npz"
    if not path.exists():
        calibration = cases.warp_set(case)
        flat = read_image(calibration.flat)
        row = np.broadcast_to(np.arange(2048.0)[:, None], flat.shape)
        row, low = (
            np.asarray(strip[order].data, float)
            for strip in rectify_orders_multi(
                [row, ~(flat >= 0.05) * 1.0], ApertureSet.load(calibration.apdb_multihole),
                fc_dir=calibration.fc_dir, fc_refname=calibration.fc_refname,
                dy=_comp_dy(calibration.comp), orders=(order,), full=True, backend="numpy",
            )
        )  # fmt: skip
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mask=(row < 3) | (row > 2044) | (np.abs(low) > 1e-3))
    return np.load(path)["mask"]


def _near_trace(image, trace):
    """The columns within ``HALF`` of the trace, and the first of them on every row."""
    first = np.clip(np.round(trace).astype(int) - HALF, 0, image.shape[1] - 2 * HALF - 1)
    return np.take_along_axis(image, first[:, None] + np.arange(2 * HALF + 1), axis=1), first


def _made_with_v111(case, frame, order, sky):
    """The rectified order of a frame that is not on disk: v1.1.1's, which is WARP's to the bit."""
    obj, sky_frame = case.pairs[frame - 1]
    path = KEPT / case.name / f"{obj}_m{order}{'' if sky else '_nosky'}.npz"
    if not path.exists():
        kept = decanter_v111.reduce(
            cases.need(case.raw(obj)), cases.warp_set(case),
            sky=cases.need(case.raw(sky_frame)) if sky else None,
            mode="warp-clone", save_intermediates=True,
            config=Config(reduce_full_data=False, selected_orders=(order,)),
        ).intermediates  # fmt: skip
        flux = np.asarray(kept.strips_obj[order], np.float32)
        band, _ = _near_trace(flux, _reference_trace(case, order, len(flux))[0])
        crval2, cdelt2 = kept.strip_wcs[order]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, band=band, crval2=crval2, cdelt2=cdelt2)
    kept = np.load(path)
    return kept["band"].astype(float), float(kept["crval2"]), float(kept["cdelt2"])


@lru_cache(maxsize=64)
def _strip(case, frame, order, source="warp", sky=True):
    """One rectified order: ``(flux, mask, trace, y)``, ``y`` the detector row of each strip row."""
    flux, mask, trace, y = _whole_strip(case, frame, order, source, sky)
    if flux.shape[1] > 2 * HALF + 1:
        (flux, first), (mask, _) = _near_trace(flux, trace), _near_trace(mask, trace)
        trace = trace - first
    start = int(np.argmax(y >= 0))
    on = slice(start, start + round(2048 / (y[1] - y[0])))
    return flux[on], mask[on], trace[on], y[on]


def _whole_strip(case, frame, order, source="warp", sky=True):
    """The same with the rows off the detector, and with all of WARP's 380 columns where we have them."""
    mask = _reference_mask(case, order)
    trace, _ = _reference_trace(case, order, len(mask))
    path = case.product("s6", source=source, frame=frame, order=order)
    if sky and path.exists():
        flux, header = read_image(path), fits.getheader(path)
        crval2, cdelt2 = header["CRVAL2"], header["CDELT2"]
    else:
        flux, crval2, cdelt2 = _made_with_v111(case, frame, order, sky)
        mask, first = _near_trace(mask, trace)
        trace = trace - first
    return flux, mask | (flux == 0), trace, crval2 + cdelt2 * np.arange(len(flux))


@cache
def _center(case, frame, order, source="warp", sky=True):
    flux, mask, trace, _ = _strip(case, frame, order, source, sky)
    return np.asarray(aperture(flux, mask, trace))


@cache
def _nodpos(case, frame):
    return fits.getheader(cases.need(case.raw(case.pairs[frame - 1][0])))["NODPOS"]


@cache
def _log(case, source="warp"):
    """The centre and the FWHM WARP logged, ``{order: (centre[frame], fwhm[frame])}``."""
    log = np.load(cases.need(case.product("s7_centers", source=source)))
    columns = zip(log["echelleOrder"], log["psfCenter"].T, log["psfWidth"].T, strict=True)
    return {int(order): (centre, fwhm) for order, centre, fwhm in columns}


# --- what the centre is judged with ----------------------------------------------


def _warp_search(flux, path, y, low=-WINDOW, high=WINDOW, abba=False):
    """WARP's centre search along any path: ``(offset of the star from the path, its FWHM)``."""
    with mock.patch.object(psf, "warp_trace_x", lambda entry, rows: path + 1.0):
        return psf.warp_centersearch(
            flux, SimpleNamespace(low=low, high=high),
            crval2=y[0], cdelt2=y[1] - y[0], crpix2=1.0, abba=abba,
        )  # fmt: skip


def _read(flux, mask, path, offset):
    """The strip read at ``path + offset``; NaN on masked pixels and beyond the strip."""
    column = path[:, None] + offset
    left = np.clip(np.floor(column).astype(int), 0, flux.shape[1] - 2)
    part = np.where((column >= 0) & (column <= flux.shape[1] - 1), column - left, np.nan)
    flux = np.where(mask, np.nan, flux)
    return (1 - part) * np.take_along_axis(flux, left, 1) + part * np.take_along_axis(
        flux, left + 1, 1
    )


def _centroids(flux, mask, path, pieces=12):
    """Centroid of the light within 8 pixels of the path, in each piece of the order.

    A piece counts when a fifth of its rows are free of masked pixels. Returns
    the centroids and the middle rows of the pieces.
    """
    offset = np.arange(-8.0, 8.5, 0.5)
    light = _read(flux, mask, path, offset)
    whole = np.isfinite(light).all(axis=1)
    found = []
    for rows in np.array_split(np.arange(len(flux)), pieces):
        if whole[rows].mean() > 0.2:
            profile = np.median(light[rows][whole[rows]], axis=0)
            found.append(((offset * profile).sum() / profile.sum(), rows[whole[rows]].mean()))
    return np.array(found).T


def _star_is_seen(case, frame, order, source="warp"):
    """Rows whose pixel at the centre of the star is not masked."""
    _, mask, trace, _ = _strip(case, frame, order, source)
    star = np.round(trace + _center(case, frame, order, source)).astype(int)
    return ~np.take_along_axis(mask, star[:, None], axis=1)[:, 0]


def _light(flux, mask, path):
    """Median over the rows of the light within the window step eight sums."""
    inside = _read(flux, mask, path, np.arange(-WINDOW, WINDOW + 1.0))
    rows = np.isfinite(inside).any(axis=1)
    return float(np.median(np.nansum(inside[rows], axis=1)))


# --- against WARP and v1.1.1 -----------------------------------------------------


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_warps_own_search_finds_the_star_at_zero_along_our_path(case, frame, source):
    """Largest offset measured: 0.03 px in HIRES-Y and HIRES-J, 0.01 px in WIDE."""
    log, offsets = _log(case, source), []
    for order in case.orders:
        flux, _, trace, y = _strip(case, frame, order, source)
        _, limits = _reference_trace(case, order, len(_reference_mask(case, order)))
        # the tool is WARP's search: along the trace it returns the centre WARP logged
        abba = warp_abbaflag(_nodpos(case, frame))
        logged = _warp_search(flux, trace, y, limits.low, limits.high, abba)
        assert np.allclose(logged, [column[frame - 1] for column in log[order]], atol=1e-3)
        offsets.append(_warp_search(flux, trace + _center(case, frame, order, source), y)[0])
    assert np.abs(np.median(offsets)) <= 0.03 and np.abs(offsets).max() <= 0.1


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_center_is_near_the_logged_one(case, frame, source):
    """The mean centre over the rows WARP stacks, against the one centre it logs per order.

    Largest measured: 0.17 px in HIRES-Y, 0.12 in WIDE, and 0.30 in HIRES-J for order 131,
    of which the flat leaves a half.
    """
    difference = []
    for order in case.orders:
        y = _strip(case, frame, order, source)[3]
        stacked = (y >= 500) & (y <= 1548) & _star_is_seen(case, frame, order, source)
        center = _center(case, frame, order, source)[stacked].mean()
        difference.append(center - _log(case, source)[order][0][frame - 1])
    assert np.abs(np.median(difference)) <= 0.15 and np.abs(difference).max() <= 0.35


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_center_follows_the_star_along_the_order(case, frame):
    """One centre per order would miss the star by far more than the curve does."""
    ours, constant = [], []
    for order in case.orders:
        flux, mask, trace, _ = _strip(case, frame, order)
        center = _center(case, frame, order)
        centroids, row = _centroids(flux, mask, trace + center)
        ours.append(np.std(centroids))
        constant.append(np.std(centroids + np.interp(row, np.arange(len(center)), center)))
    assert np.median(ours) <= 0.1 and np.max(ours) <= 0.3
    assert np.median(constant) > 3 * np.median(ours)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # WARP's search finds no star at the last
@pytest.mark.parametrize("wrong", ["one pixel off", "one centre for the order", "the sky's star"])
def test_a_wrong_center_fails_the_comparison(wrong):
    case, frame, order = cases.SCIENCE["quick_Y"], 1, 163
    flux, mask, trace, y = _strip(case, frame, order)
    center = _center(case, frame, order)
    center = {
        "one pixel off": center + 1,
        "one centre for the order": np.full_like(center, center[-1]),
        "the sky's star": np.asarray(aperture(-flux, mask, trace)),
    }[wrong]
    offset, _ = _warp_search(flux, trace + center, y)
    assert not abs(offset) <= 0.3  # it can be NaN


def test_every_frame_of_a_night():
    """The He I order on the 66 frames of ``Y1``: WARP's search finds the star on our path."""
    frames = range(1, len(NIGHT.pairs) + 1)
    offset, light, start = [], [], []
    for frame in frames:
        flux, mask, trace, y = _strip(NIGHT, frame, 163)
        path = _center(NIGHT, frame, 163)
        assert np.isfinite(path).all()
        offset.append(_warp_search(flux, trace + path, y)[0])
        light.append(_light(flux, mask, trace + path))
        centroids, _ = _centroids(flux, mask, trace + path, pieces=32)
        start.append(centroids[0] - np.median(centroids))
    offset, light, start = map(np.array, (offset, light, start))
    _, seeing = _log(NIGHT)[163]
    nod = np.array([_nodpos(NIGHT, frame)[0] for frame in frames])
    assert np.abs(offset).max() <= 0.1  # 0.03 measured
    assert (light > 0).all()
    for letter in "AB":
        here = nod == letter
        assert abs(np.median(start[here])) <= 0.1  # right where the order begins, too
        # the centre follows neither the seeing nor the flux: 0.03 px over the night's range
        for cause in (seeing[here], light[here]):
            assert abs(np.polyfit(cause, offset[here], 1)[0]) * np.ptp(cause) <= 0.1


# --- stars elsewhere in the slit, and single frames -------------------------------

ELSEWHERE = [  # night, frame, sky frame subtracted
    (OTHER["Y7"], 1, True),  # NODPOS O1, its sky frame without a star
    (OTHER["Y7"], 2, True),  # O2
    (OTHER["Y8"], 1, True),  # A, 8 px from the usual place
    (OTHER["Y8"], 2, True),  # B, 9 px from the usual place
    (OTHER["Y9"], 1, True),
    (OTHER["Y9"], 2, True),
    (OTHER["Y7"], 1, False),
    (NIGHT, 5, False),
    (NIGHT, 6, False),
]


@pytest.mark.parametrize(
    "case, frame, sky",
    ELSEWHERE,
    ids=[f"{c.label}-NO{i}{'' if sky else '-no-sky-frame'}" for c, i, sky in ELSEWHERE],
)
def test_star_is_found_anywhere_and_without_a_sky_frame(case, frame, sky):
    for order in (160, 163, 172, 183):
        flux, _, trace, y = _strip(case, frame, order, sky=sky)
        center = _center(case, frame, order, sky=sky)
        assert abs(_warp_search(flux, trace + center, y)[0]) <= 0.1
        middle = center[(y >= 500) & (y <= 1548)].mean()
        assert abs(middle - _log(case)[order][0][frame - 1]) <= 0.3


# --- images without a star ---------------------------------------------------------

STARLESS = [  # night, frame
    (OTHER["Y7"], 29),  # no star in either frame
    (OTHER["Y13"], 42),  # the object frame is a sky frame
    (OTHER["Y12"], 11),  # star lost
    (OTHER["Y10"], 184),  # sky frame at the same nod position
    (OTHER["Y10"], 218),  # sky frame at the same nod position
    (OTHER["Y11"], 16),  # sky frame at the same nod position
    (OTHER["Y11"], 36),  # sky frame at the same nod position
]


@pytest.mark.parametrize("case, frame", STARLESS, ids=[f"{c.label}-NO{i}" for c, i in STARLESS])
def test_without_a_star_the_center_is_finite_and_the_light_is_missing(case, frame):
    """The centre says nothing then. What shows it is the light in the window step eight sums."""
    cases.need(case.tree())  # its listfile says which frames are a pair
    for order in (160, 163, 172, 183):
        flux, mask, trace, _ = _strip(case, frame, order)
        center = _center(case, frame, order)
        assert np.isfinite(center).all() and np.abs(center).max() <= 36
        assert _light(flux, mask, trace + center) < 0.2 * _night_light(case, order)


@cache
def _night_light(case, order):
    """Light of a normal frame of the night in the same window, from WARP's final spectra."""
    level = []
    for frame in range(1, 9):
        spectrum = read_image(cases.need(case.product("s10", frame=frame, order=order)))
        level.append(np.median(spectrum))
    return float(np.median(level))


# --- a known star --------------------------------------------------------------------


def _star(offset, fwhm):
    """Share of the star in pixels ``offset`` from it: a Moffat profile (exponent 3)."""
    scale = fwhm / (2 * np.sqrt(2 ** (1 / 3) - 1))

    def below(u):  # its integral
        return (u / (4 * (1 + u**2) ** 2) + 3 * u / (8 * (1 + u**2)) + 3 / 8 * np.arctan(u)) / (
            3 * np.pi / 8
        )

    return below((offset + 0.5) / scale) - below((offset - 0.5) / scale)


def _synthetic(nod, level, seed=None):
    """An order with a known star: it drifts, its width changes, and the sky's star is negative.

    ``level`` is the continuum in ADU per row. The drift is 1.5 px at A and
    -1.7 px at B, curved, and the FWHM runs between 4.5 and 5.7 px.
    """
    rows = 4000
    along = np.linspace(-1, 1, rows)
    trace = 40.0 + 0.05 * np.arange(rows)
    here, there, drift = (-18.8, 15.3, 1.5) if nod == "A" else (15.3, -18.8, -1.7)
    center = here + drift * (0.5 * along + 0.2 * (along**2 - 1))
    fwhm = (5.1 + (0.6 if nod == "A" else -0.6) * along)[:, None]
    rng = np.random.default_rng(3)
    spectrum = 0.6 + 0.4 * np.cos(np.pi / 2 * along)
    for middle, depth in zip(
        rng.uniform(200, rows - 200, 40), rng.uniform(0.05, 0.9, 40), strict=True
    ):
        spectrum = spectrum * (1 - depth * np.exp(-0.5 * ((np.arange(rows) - middle) / 4) ** 2))
    slit = np.arange(300) - trace[:, None]
    light = level * spectrum[:, None] * _star(slit - center[:, None], fwhm)
    sky = (
        0.9 * level * spectrum[:, None] * _star(slit - (there - 0.5 * drift * along)[:, None], fwhm)
    )
    flux = light - sky
    if seed is not None:
        noise = np.sqrt((light + sky) / 1.95 + 13.0**2)
        flux = flux + np.random.default_rng(seed).normal(size=flux.shape) * noise
    return flux, np.abs(slit) > 30.5, trace, center


@pytest.mark.parametrize("nod", ["A", "B"])
@pytest.mark.parametrize("level, limit", [(9_000, 0.02), (900, 0.05)])
def test_known_star(nod, level, limit):
    for seed in (None, 1, 2, 3):
        flux, mask, trace, truth = _synthetic(nod, level, seed)
        error = np.asarray(aperture(flux, mask, trace)) - truth
        assert np.sqrt(np.mean(error**2)) <= limit and np.abs(error).max() <= 5 * limit


@pytest.mark.parametrize("shift", [1.0, 0.3, -2.5])
def test_center_moves_with_the_star(shift):
    """A strip resampled along the slit, so that the star moves by ``shift`` pixels."""
    case = cases.SCIENCE["quick_Y"]
    flux, mask, trace, _ = _strip(case, 1, 163)
    columns = np.arange(flux.shape[1])
    moved = np.array([np.interp(columns - shift, columns, row) for row in flux])
    change = np.asarray(aperture(moved, mask, trace)) - _center(case, 1, 163)
    assert abs(change.mean() - shift) <= 0.02 and np.abs(change - shift).max() <= 0.1
    # the same shift given to the trace changes the centre the other way
    change = np.asarray(aperture(flux, mask, trace + shift)) - _center(case, 1, 163)
    assert abs(change.mean() + shift) <= 0.02 and np.abs(change + shift).max() <= 0.1


def test_what_must_not_move_the_center():
    flux, mask, trace, y = _whole_strip(cases.SCIENCE["quick_Y"], 1, 163)
    center = np.asarray(aperture(flux, mask, trace))
    slit = np.arange(flux.shape[1]) - trace[:, None]
    peak = np.nanpercentile(np.where(mask, np.nan, flux), 99.9)

    def change(flux, mask=mask):
        return np.abs(np.asarray(aperture(flux, mask, trace)) - center).max()

    # a sky star three times as bright, and one ten times fainter
    negative = np.minimum(flux, 0) * (slit > 0)
    assert change(flux + 2 * negative) <= 0.05 and change(flux - 0.9 * negative) <= 0.05
    # 200 pixels of a detector column 5 px from the star, ten times as bright as it
    rows = np.abs(y - 1024) < 100
    column = np.zeros(flux.shape, bool)
    column[rows, round(float((trace + center)[rows].mean()) + 5)] = True
    assert change(np.where(column, 10 * peak, flux)) <= 0.05  # nobody flagged it
    assert change(np.where(column, 10 * peak, flux), mask | column) <= 0.05
    # the same along the star, always 5 px from it, so that those pixels are never seen
    band = rows[:, None] & (np.abs(slit - center[:, None] - 5) < 1)
    assert change(np.where(band, 10 * peak, flux), mask | band) <= 0.05
    # a line one pixel wide at the end of the slit, brighter than the star
    assert change(np.where(np.abs(slit - 28) <= 0.5, 2 * peak, flux)) <= 0.05
    # the unit of the flux, a level added to it, and whatever a masked pixel holds
    assert change(1e-3 * flux) <= 1e-6 and change(flux + 1000) <= 1e-6
    assert change(np.where(mask, np.nan, flux)) == 0 and change(np.where(mask, 1e9, flux)) == 0


def test_one_bad_piece_does_not_move_the_rest():
    """A ghost beside the star over 160 detector rows, up to six times as bright as the star."""
    case = cases.SCIENCE["quick_Y"]
    flux, mask, trace, y = _strip(case, 1, 163)
    center = _center(case, 1, 163)
    slit = np.arange(flux.shape[1]) - (trace + center)[:, None]
    ghost = np.exp(-0.5 * ((slit - 6) / 3) ** 2) * (np.abs(y - 800) < 80)[:, None]
    peak = np.nanpercentile(np.where(mask, np.nan, flux), 99)
    for bright in (0.5, 2, 6):
        change = np.asarray(aperture(flux + bright * peak * ghost, mask, trace)) - center
        assert np.abs(change).max() <= 0.05


def test_the_slit_read_backwards_gives_the_opposite_center():
    for case, frame in FRAMES:
        order = HE_ORDER[case.mode]
        flux, mask, trace, _ = _strip(case, frame, order)
        mirrored = aperture(flux[:, ::-1], mask[:, ::-1], flux.shape[1] - 1 - trace)
        assert np.allclose(mirrored, -_center(case, frame, order), atol=1e-6)


# --- shapes and odd input --------------------------------------------------------------


LAYOUT = [(c, i, HE_ORDER[c.mode]) for c, i in FRAMES] + [(OTHER["Y9"], 2, 160)]


@pytest.mark.parametrize(
    "case, frame, order", LAYOUT, ids=[f"{c.label}-NO{i}" for c, i, _ in LAYOUT]
)
def test_the_layout_of_the_strip_does_not_matter(case, frame, order):
    """WARP's strip is five orders wide with rows off the detector. v2's is 72 columns wide and is
    cut to 64 here, just more than the 30 pixels on each side that the step reads."""
    flux, mask, trace, y = _strip(case, frame, order)
    center = _center(case, frame, order)
    narrow = slice(HALF - 32, HALF + 32)
    assert np.array_equal(aperture(flux[:, narrow], mask[:, narrow], trace - HALF + 32), center)

    flux, mask, trace, row = _whole_strip(case, frame, order)
    whole = np.asarray(aperture(flux, mask, trace))
    difference = np.interp(y, row, whole) - center
    assert np.abs(difference[_star_is_seen(case, frame, order)]).max() <= 0.2
    assert np.isfinite(whole).all() and np.ptp(whole[row < -200]) == 0  # constant off the detector


def test_odd_input():
    case = cases.SCIENCE["quick_W"]
    flux, mask, trace, _ = _strip(case, 1, 52)
    center = _center(case, 1, 52)
    nothing = np.asarray(aperture(flux, np.ones_like(mask), trace))
    assert np.all(nothing == -30)  # no good pixel in the order
    assert np.isfinite(aperture(np.zeros_like(flux), mask, trace)).all()
    # one eighth of the order is enough, and the rest of the rows stay finite
    few = np.ones_like(mask)
    few[900:1156] = mask[900:1156]
    alone = np.asarray(aperture(flux, few, trace))
    assert np.isfinite(alone).all() and np.abs(alone - center)[900:1156].max() <= 0.1
    # numbers of another type
    single = aperture(flux.astype(np.float32), mask.astype(np.uint8), trace.astype(np.float32))
    assert single.dtype == jnp.float64 and np.abs(single - center).max() <= 1e-4


# --- JAX ----------------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    flux, mask, trace, _ = _strip(cases.SCIENCE["quick_W"], 1, 52)
    center = aperture(flux, mask, trace)
    assert center.shape == (len(flux),) and center.dtype == jnp.float64
    assert np.allclose(jax.jit(aperture)(flux, mask, trace), center, atol=1e-9)

    def on_one_row(flux, trace):
        return aperture(flux, mask, trace)[900]

    d_flux, d_trace = jax.jit(jax.grad(on_one_row, argnums=(0, 1)))(jnp.asarray(flux), trace)
    assert np.any(d_flux != 0) and not np.any(np.asarray(d_flux)[mask])
    toward = np.random.default_rng(7).normal(size=flux.shape)
    for change_flux, change_trace in ((toward, 0.0), (0.0, np.linspace(0, 1, len(trace)))):
        step = 1e-4
        up = on_one_row(flux + step * change_flux, trace + step * change_trace)
        down = on_one_row(flux - step * change_flux, trace - step * change_trace)
        slope = (d_flux * change_flux).sum() + (d_trace * change_trace).sum()
        assert np.isclose(slope, (up - down) / (2 * step), rtol=1e-3)


# --- step file and plot ---------------------------------------------------------------------


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_file_and_plot(case):
    """Made from step six's own files, so ``_s6`` and ``_s7`` have the same rows."""
    worst = 0.0
    for frame, (obj, _) in enumerate(case.pairs, start=1):
        cases.need(step_path(case.outdir, obj, "s6"))
        strips, center, change = read_step(case.outdir, obj, "s6"), {}, []
        for order in case.orders:
            flux, mask, trace, v = (strips[name][order] for name in ("flux", "mask", "trace", "v"))
            center[order] = np.asarray(aperture(flux, mask, trace))
            worst = max(worst, abs(_warp_search(flux, trace + center[order], v)[0]))
            # the strip WARP makes of the same order gives the same centre
            on_warp = _center(case, frame, order), _strip(case, frame, order)[3]
            difference = np.interp(on_warp[1], v, center[order]) - on_warp[0]
            change.append(np.sqrt(np.mean(difference[_star_is_seen(case, frame, order)] ** 2)))
        assert np.median(change) <= 0.02 and np.max(change) <= 0.12
        write_step(case.outdir, obj, "s7", center=center)
        if frame == 1:
            order = HE_ORDER[case.mode]
            shown = *(strips[name][order] for name in ("flux", "mask", "trace", "v")), center[order]
    assert worst <= 0.1
    _plot(case, *shown, worst)


def _plot(case, flux, mask, trace, v, center, worst):
    """The rectified order with the centre and the window, and the slit profile, first frame."""
    vp = cases.vplot()
    order, helium = HE_ORDER[case.mode], HELIUM.get(case.mode)
    flux, mask, trace, v, center = (
        a[(v >= 0) & (v < 2048)] for a in (flux, mask, trace, v, center)
    )
    log = np.load(case.product("s7_apertures"))
    column = list(log["echelleOrder"]).index(order)
    box = [log[side][0, column] for side in ("apertureLow", "apertureUpp")]
    offset = np.arange(-36.0, 36.5, 0.5)
    slit = _read(flux, mask, trace, offset)
    centroids, row = _centroids(flux, mask, trace + center)
    row = np.round(row).astype(int)

    fig, (left, right) = vp.figure(ncols=2, gridspec_kw={"width_ratios": [1.0, 1.15]})
    look = dict(kind="div", label="counts [ADU]", title="rectified order (white: masked)")
    axes = dict(
        xlabel="offset from the trace [pixel]", ylabel="position along dispersion [detector pixel]"
    )
    extent = (offset[0], offset[-1], v[0], v[-1])
    vp.image(left, slit[:: round(3 / (v[1] - v[0]))], extent=extent, **look, **axes)
    for shift in (-WINDOW, 0, WINDOW):
        left.plot(center + shift, v, color=vp.V2, lw=1.2)
    dots = dict(ls="none", marker="o", ms=3.4, mfc=vp.SURFACE, mec=vp.V2, mew=1.0)
    left.plot(centroids + center[row], v[row], **dots)
    for edge in box:
        left.axvline(edge, color=vp.WARP, ls="--", lw=1.2)
    if helium:
        left.axhline(helium, xmin=0.955, color=vp.INK, lw=1.2)
        at = dict(xytext=(-2, 3), textcoords="offset points", fontsize=8, ha="right", va="bottom")
        left.annotate("He I", (offset[-1], helium), **at)
    left.set_xlim(offset[0], offset[-1])

    lit = np.abs(offset) <= 30
    profile, middle = np.nanmedian(slit[:, lit], axis=0), np.median(center)
    label = "slit profile (median of the rows)"
    right.plot(offset[lit], profile / profile.max(), color=vp.BEFORE, label=label)
    right.axvspan(middle - WINDOW, middle + WINDOW, color=vp.V2, alpha=0.13, lw=0)
    right.axvline(middle, color=vp.V2, label=f"v2 centre and window (centre ±{WINDOW} px)")
    right.axvline(box[0], color=vp.WARP, ls="--", label="WARP box edges")
    right.axvline(box[1], color=vp.WARP, ls="--")
    right.axhline(0, color=vp.INK2, lw=0.6)
    right.set_xlim(offset[0], offset[-1])
    right.set(xlabel=axes["xlabel"], ylabel="profile [fraction of peak]")
    right.set_title("slit profile and the window", loc="left")
    fig.legend(*right.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    what = f"Order m{order}: where the star is on every row (dots: its centroid in 12 pieces)"
    stat = f"WARP's search along this path finds it within {worst:.2f} px in all {len(case.orders)} orders"
    vp.header(fig, test=case.name, frame="NO1", step="s7", name="aperture", what=what, stat=stat)
    vp.save(fig, cases.PLOTS, test=case.name, step="s7")
