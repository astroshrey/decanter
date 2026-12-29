"""Step ten, ``order_trimming``, against WARP and decanter v1.1.1.

v2 keeps a plain index slice of each order, the same for every frame of a
night. WARP and v1.1.1 (the same to the bit) resample the kept range onto a new
linear grid, so their step-ten flux is not v2's sample for sample. The tests
are of three kinds; the names in brackets are the checks of
``qa/decanter_v2_validation/wavelength/REPORT.md``.

* **Same input.** Given a reference step-nine spectrum (object and sky, both
  cuts, every order of the HIRES-Y, HIRES-J and WIDE cases, from both trees),
  every kept value must be the input value at the same index (s10-cut), the
  two edges must be the samples nearest the limits (s10-lim), and the number
  of kept samples must be the references' in every order.
* **Deliberately different, measured.** The references' own resampler, given
  only v2's kept samples, must return the references' step-ten flux bit for
  bit, and must fail to when the flux is moved by one sample against its
  wavelength. A slice moved as a whole is caught by the test of the edges.
* **Invariants.** He I far from the edges (s10-he), adjacent orders that still
  overlap (s10-ovl), one slice for every frame of the eight development
  nights (s10-ts), ``jit`` and ``grad``.

The input is a reference step-nine spectrum on its linear grid. It carries no
variance and no mask, so the tests give it the photon noise of the summed flux
and flag the samples that are not positive. For the nights, v2's per-frame
wavelengths are stood in for by the night's grid moved by the drift v1.1.1
measured in each frame.

The last tests write the step files and the one plot per case.
"""

import json
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from decanter.v2 import order_trimming
from decanter.v2.io import write_step
from decanter.v2.pipeline import FREE_SPECTRAL_RANGE as FSR
from tests.v2 import cases, v111
from tests.v2.cases import FRAME_IDS, FRAMES, HE, HE_ORDER, SOURCES

# decanter v1.1.1, the reference these tests compare with
fsr = v111.module("wavelength.fsr")
fsr_bounds, truncate_spectrum_iraf = fsr.fsr_bounds, fsr.truncate_spectrum_iraf

C = 299792.458  # km/s
CUTS = ("1.05", "1.30")
NIGHTS = list(cases.DEVELOPMENT.values())
EVERY_CASE = [*cases.SCIENCE.values(), *NIGHTS]

# the pass lines of the reviewed plan, in Angstrom
EDGE = {"HIRES-Y": 0.05, "HIRES-J": 0.05, "WIDE": 0.2}  # kept edge from the limit
HE_MARGIN = {"HIRES-Y": {"1.05": 25.0, "1.30": 33.0}, "WIDE": {"1.05": 60.0, "1.30": 60.0}}
OVERLAP = {  # 1.05: the plan's lines; 1.30: just under the smallest overlap WARP has
    "HIRES-Y": {"1.05": 2.5, "1.30": 15.0},
    "HIRES-J": {"1.05": 3.5, "1.30": 22.0},
    "WIDE": {"1.05": 7.0, "1.30": 45.0},
}


def _read(path):
    """Wavelength (FITS convention), flux and header of a reference 1D spectrum."""
    data, header = fits.getdata(cases.need(path), header=True)
    pixel = np.arange(data.size) + 1 - header["CRPIX1"]
    return header["CRVAL1"] + pixel * header["CDELT1"], np.asarray(data, np.float64), header


@cache
def _reference(case, key, source, frame, order, cut="1.30"):
    return _read(case.product(key, source=source, frame=frame, order=order, cut=cut))


def _with_noise(wavelength, flux):
    """A spectrum as v2 carries it: photon noise of the summed flux, bad where not positive."""
    return wavelength, flux, np.abs(flux) / cases.PIXEL_GAIN, ~(flux > 0)


def _inputs(case, source, frame, order, key="s9"):
    """A reference step-nine spectrum (``"sky_s9"``: the sky's) as the input of step ten."""
    return _with_noise(*_reference(case, key, source, frame, order)[:2])


def _trim(*args, **kwargs):
    return tuple(np.asarray(a) for a in order_trimming(*args, **kwargs))


def _start(given, kept):
    """Index of the first kept sample in the input, found from the kept wavelength itself."""
    return int(np.searchsorted(given[0], kept[0][0]))


# --- same input: the slice (s10-cut, s10-lim) --------------------------------------


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_kept_samples_are_the_input_samples(case, frame, source):
    """s10-cut: wavelength, flux, variance and mask equal the input at the same indices."""
    for key in ("s9", "sky_s9"):
        for order in case.orders:
            given = _inputs(case, source, frame, order, key)
            for cut in CUTS:
                kept = _trim(*given, FSR[order], cut=float(cut))
                keep = slice(_start(given, kept), _start(given, kept) + kept[0].size)
                for after, before in zip(kept, given, strict=True):
                    assert after.dtype == before.dtype and np.array_equal(after, before[keep])


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_edges_and_sample_count_are_the_references(case, frame, source):
    """s10-lim: the edges are the samples nearest WARP's limits, and the count is WARP's."""
    for order in case.orders:
        given = _inputs(case, source, frame, order)
        step = given[0][1] - given[0][0]
        for cut in CUTS:
            wavelength = _trim(*given, FSR[order], cut=float(cut))[0]
            low, high = fsr_bounds(*FSR[order], float(cut))  # WARP's own arithmetic
            for edge, limit in ((wavelength[0], low), (wavelength[-1], high)):
                assert abs(edge - limit) <= 0.5001 * step, (order, cut)
            theirs, _, header = _reference(case, "s10", source, frame, order, cut)
            assert wavelength.size == header["NAXIS1"], (order, cut)
            # their grid starts on the limit itself, held as a float32
            assert abs(wavelength[0] - theirs[0]) <= 0.5 * step + 2e-3, (order, cut)


def test_slice_by_hand():
    wavelength = np.arange(100.0, 120.0)  # 20 samples, 1 A apart
    flux, var, mask = 10 * wavelength, 0.5 * wavelength, wavelength % 4 == 0

    def kept(fsr, **kwargs):
        return _trim(wavelength, flux, var, mask, fsr, **kwargs)

    # free spectral range 106 to 112: centre 109, half width 3
    assert np.array_equal(kept((106, 112), cut=1.0)[0], np.arange(106.0, 113.0))
    assert np.array_equal(kept((106, 112), cut=1.4)[0], np.arange(105.0, 114.0))  # 104.8, 113.2
    assert np.array_equal(kept((106, 112))[0], np.arange(105.0, 114.0))  # 1.30: 105.1 to 112.9
    assert np.array_equal(kept((105.6, 112.4), cut=1.0)[0], np.arange(106.0, 113.0))
    assert np.array_equal(kept((105.4, 112.6), cut=1.0)[0], np.arange(105.0, 114.0))
    # an order that ends before a limit is kept to its end
    assert np.array_equal(kept((106, 112), cut=10.0)[0], wavelength)
    assert np.array_equal(kept((90, 104), cut=1.0)[0], np.arange(100.0, 105.0))
    # the four arrays are cut alike
    w, f, v, m = kept((106, 112), cut=1.0)
    assert np.array_equal(f, 10 * w) and np.array_equal(v, 0.5 * w)
    assert np.array_equal(m, w % 4 == 0) and m.dtype == bool
    # wavelength falling with the index: the same samples
    w, f, _, _ = _trim(wavelength[::-1], flux[::-1], var, mask, (106, 112), cut=1.0)
    assert np.array_equal(w, np.arange(112.0, 105.0, -1.0)) and np.array_equal(f, 10 * w)


def test_rows_of_step_eight_with_falling_uneven_wavelengths():
    """Step eight gives one value per rectified row, red end first, with uneven steps."""
    row = np.arange(5600.0)
    wavelength = 10900.0 - 0.030 * row + 1.2e-6 * row**2  # the step shrinks by 45 %
    w, f, v, _ = _trim(wavelength, row, 2 * row, row % 5 == 0, FSR[163])
    kept = f.astype(int)
    assert np.array_equal(kept, np.arange(kept[0], kept[-1] + 1))
    assert np.array_equal(w, wavelength[kept]) and np.array_equal(v, 2 * f)
    low, high = fsr_bounds(*FSR[163], 1.30)
    assert kept[0] == np.argmin(np.abs(wavelength - high))
    assert kept[-1] == np.argmin(np.abs(wavelength - low))
    assert abs(w[0] - high) < 0.015 and abs(w[-1] - low) < 0.015  # half a sample


# --- deliberately different: WARP and v1.1.1 resample -------------------------------


def _resampled_as_the_references(given, kept, header, order, cut, shift=0):
    """WARP's ``scopy`` resample (v1.1.1's copy of it), fed only the kept samples of v2.

    The kept samples sit where they were in the order, moved by ``shift``
    samples, and every other sample is zero.
    """
    start = _start(given, kept) + shift
    order_long = np.zeros(given[1].size, np.float32)
    order_long[start : start + kept[1].size] = kept[1]
    limits = fsr_bounds(*FSR[order], float(cut))
    crval, step = repr(header["CRVAL1"]), repr(header["CDELT1"])
    return np.asarray(truncate_spectrum_iraf(order_long, crval, step, *limits)[0], np.float64)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_references_are_a_resample_of_the_kept_samples(case, frame, source):
    """WARP's resampler on v2's kept samples gives WARP's and v1.1.1's step-ten flux exactly.

    The four samples at each end are left out: there the resampler reaches past
    the slice, into samples that WARP had and the slice does not. Compared
    directly, their object flux is 0.04 to 1.5 % (robust rms of an order) off
    the nearest kept sample.
    """
    for key in ("s9", "sky_s9"):
        for order in case.orders:
            given = _inputs(case, source, frame, order, key)
            header = _reference(case, key, source, frame, order)[2]
            for cut in CUTS:
                kept = _trim(*given, FSR[order], cut=float(cut))
                theirs = _reference(case, key.replace("s9", "s10"), source, frame, order, cut)[1]
                inner = slice(4, kept[1].size - 4)
                mine = _resampled_as_the_references(given, kept, header, order, cut)
                assert np.array_equal(mine[inner], theirs[inner]), (key, order, cut)
                # flux one sample off its wavelength is seen in nearly every sample
                off = _resampled_as_the_references(given, kept, header, order, cut, shift=1)
                assert np.mean(off[inner] != theirs[inner]) > 0.99, (key, order, cut)


# --- invariants: He I and the overlaps (s10-he, s10-ovl) ---------------------------


@pytest.mark.parametrize(
    "case", [c for c in EVERY_CASE if c.mode in HE_MARGIN], ids=lambda c: c.label
)
def test_he_line_is_far_from_the_edges(case):
    """s10-he: He I at least 25 A (cut 1.05) or 33 A (1.30) from an edge, and in one order only."""
    order = HE_ORDER[case.mode]
    sources = SOURCES if case.product("s9", order=order).exists() else ("v111",)
    for source in sources:
        for frame in (1, len(case.pairs)):
            for cut in CUTS:
                for m in (order - 1, order, order + 1):
                    wavelength = _trim(*_inputs(case, source, frame, m), FSR[m], cut=float(cut))[0]
                    margin = min(HE - wavelength[0], wavelength[-1] - HE)
                    if m == order:
                        assert margin >= HE_MARGIN[case.mode][cut], (source, frame, cut, margin)
                    else:
                        assert margin < 0, (source, frame, cut, m)  # not in an overlap


@pytest.mark.parametrize("case", EVERY_CASE, ids=lambda c: c.label)
def test_adjacent_orders_overlap(case):
    """s10-ovl: every pair of adjacent kept orders shares wavelengths."""
    for cut in CUTS:
        edges = {}
        for order in case.orders:
            wavelength = _trim(*_inputs(case, "v111", 1, order), FSR[order], cut=float(cut))[0]
            edges[order] = wavelength[0], wavelength[-1]
        overlaps = [edges[m + 1][1] - edges[m][0] for m in case.orders[:-1]]  # m + 1 is bluer
        assert min(overlaps) >= OVERLAP[case.mode][cut], (cut, min(overlaps))


# --- a night: one slice for every frame (s10-ts) ------------------------------------


def _night(case, order):
    """Every frame of a night as step nine would hand it to step ten, ``[frame, sample]``.

    The flux is v1.1.1's step nine. Its grid is one for the night, so the
    wavelengths of each frame are that grid moved by the frame's drift, as
    v1.1.1 measured it on the telluric lines.
    """
    log = json.loads(cases.need(case.product("s9_wavecal", source="v111")).read_text())
    drift = np.asarray(log["z_star_kms"], dtype=float)
    frames = range(1, len(case.pairs) + 1)
    assert log["frames"] == [f"{case.target}_NO{i}" for i in frames]
    spectra = [_read(case.product("s9", source="v111", frame=i, order=order)) for i in frames]
    grid = spectra[0][0]
    assert all(np.array_equal(s[0], grid) for s in spectra)
    wavelength = grid * (1 + drift[:, None] / C)
    return _with_noise(wavelength, np.stack([s[1] for s in spectra])), drift


def _own_starts(night, order):
    """First kept index of every frame when each is trimmed on its own wavelengths."""
    frames = [tuple(a[i] for a in night) for i in range(night[0].shape[0])]
    return [_start(frame, _trim(*frame, FSR[order])) for frame in frames]


@pytest.mark.parametrize("case", NIGHTS, ids=lambda c: c.label)
def test_one_slice_for_every_frame_of_a_night(case):
    """s10-ts, and s10-lim and s10-he on wavelengths that differ from frame to frame."""
    order = HE_ORDER[case.mode]
    night, _ = _night(case, order)
    frames = range(len(case.pairs))
    reference = np.median(night[0], axis=0)  # one grid for the night, as the arc-lamp solution is
    for cut in CUTS:
        # frame by frame, every frame with the same reference
        alone = [
            _trim(*(a[frame] for a in night), FSR[order], cut=float(cut), reference=reference)
            for frame in frames
        ]
        kept = tuple(np.stack(a) for a in zip(*alone, strict=True))
        start, length = int(np.searchsorted(night[0][0], kept[0][0, 0])), kept[0].shape[1]
        keep = slice(start, start + length)
        for after, before in zip(kept, night, strict=True):
            assert np.array_equal(after, before[:, keep])  # the same indices in every frame
        # the night's median edges are the samples nearest the limits
        low, high = fsr_bounds(*FSR[order], float(cut))
        median = np.median(kept[0], axis=0)
        assert abs(median[0] - low) <= EDGE[case.mode]
        assert abs(median[-1] - high) <= EDGE[case.mode]
        # He I stays far from the edges of the range that every frame has
        if case.mode in HE_MARGIN:
            common = min(HE - kept[0][:, 0].max(), kept[0][:, -1].min() - HE)
            assert common >= HE_MARGIN[case.mode][cut], (cut, common)

    _plot(case, f"NO1 of {len(case.pairs)}")


def test_a_night_in_one_array_is_refused():
    """A reference ``[frame, sample]`` would give a slice that belongs to no frame."""
    night = np.tile(10754.8 + 0.03446 * np.arange(4095), (3, 1))
    for reference in (None, night):
        with pytest.raises(ValueError, match="one spectrum"):
            order_trimming(night, night, night, night < 0, FSR[163], reference=reference)


def test_control_a_frame_trimmed_alone_follows_the_drift():
    """The control of the night test, on ``Y1``, which drifts by more than four samples.

    Trimmed on its own wavelengths, a frame's slice follows the drift.
    """
    case = cases.DEVELOPMENT["Y1"]
    night, drift = _night(case, 163)
    assert np.ptp(drift) > 4.0 and np.ptp(_own_starts(night, 163)) >= 4


# --- JAX -------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    rng = np.random.default_rng(10)
    wavelength = 10754.8 + 0.03446 * np.arange(4095)
    flux, var = rng.normal(1000, 30, 4095), rng.uniform(400, 500, 4095)
    mask = rng.random(4095) < 0.01
    fsr = FSR[163]
    plain = order_trimming(wavelength, flux, var, mask, fsr)
    assert [a.dtype for a in plain] == [jnp.float64, jnp.float64, jnp.float64, jnp.bool_]

    # the length of the output is fixed at compile time by a constant reference
    jitted = jax.jit(lambda w, f, v, m: order_trimming(w, f, v, m, fsr, reference=wavelength))
    assert all(
        np.array_equal(a, b)
        for a, b in zip(plain, jitted(wavelength, flux, var, mask), strict=True)
    )
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(lambda w: order_trimming(w, flux, var, mask, fsr))(wavelength)

    start = int(np.searchsorted(wavelength, plain[0][0]))
    inside = np.zeros(4095)
    inside[start : start + plain[0].size] = 1.0
    total = lambda f, v: order_trimming(wavelength, f, v, mask, fsr)[1].sum()  # noqa: E731
    d_flux, d_var = jax.grad(total, argnums=(0, 1))(jnp.asarray(flux), jnp.asarray(var))
    assert np.array_equal(d_flux, inside) and np.array_equal(d_var, np.zeros(4095))

    trim = lambda w, f, v, m: order_trimming(w, f, v, m, fsr, reference=wavelength)  # noqa: E731
    stack = jax.vmap(trim)(
        jnp.stack([wavelength, wavelength]), jnp.stack([flux, 2 * flux]),
        jnp.stack([var, var]), jnp.stack([mask, mask]),
    )  # fmt: skip
    assert np.array_equal(stack[1][0], plain[1]) and np.array_equal(stack[1][1], 2 * plain[1])


# --- step files and plot ---------------------------------------------------------


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_file_and_plot(case):
    for frame, (obj, _) in enumerate(case.pairs, start=1):
        for key, label in (("s9", "s10"), ("sky_s9", "sky_s10")):
            kept = {
                order: _trim(*_inputs(case, "v111", frame, order, key), FSR[order])
                for order in case.orders
            }
            names = ("wavelength", "flux", "var", "mask")
            arrays = {n: {m: kept[m][i] for m in kept} for i, n in enumerate(names)}
            write_step(case.outdir, obj, label, **arrays)
    obj, sky = case.pairs[0]
    _plot(case, f"NO1 ({obj} − {sky})")  # noqa: RUF001


def _plot(case, label):
    """The order before and after, and the overlap of every pair of adjacent kept orders."""
    from matplotlib.ticker import MultipleLocator

    vp = cases.vplot()
    order = HE_ORDER[case.mode]
    before = _reference(case, "s9", "v111", 1, order)[:2]
    after = _trim(*_with_noise(*before), FSR[order])[:2]
    has_he = case.mode in HE_MARGIN
    name = f"the He I order, m{order}" if has_he else f"order m{order}"

    fig, (left, right) = vp.figure(ncols=2, gridspec_kw={"width_ratios": [1.5, 1]})
    scale = np.percentile(after[1], 99)
    left.axvspan(after[0][0], after[0][-1], color=vp.V2, alpha=0.10, lw=0)
    left.plot(before[0], before[1] / scale, color=vp.BEFORE, lw=1.0, label="before: whole order")
    left.plot(after[0], after[1] / scale, color=vp.V2, lw=1.0, label="after: kept (1.30 × FSR)")  # noqa: RUF001
    if has_he:
        left.axvline(HE, color=vp.INK, lw=1.0, ls="--", label="He I 10833.3 Å")
    # nothing kept is clipped; of the whole order only single wild samples are
    low, high = np.percentile(before[1] / scale, [0.5, 99.5])
    kept = after[1] / scale
    left.set_ylim(
        min(0.3, low - 0.05, kept.min() - 0.05), max(1.25, 1.03 * high, 1.03 * kept.max())
    )
    left.set_xlim(before[0][0], before[0][-1])
    left.set_xlabel("vacuum wavelength [Å]")
    left.set_ylabel("flux / 99th percentile")
    left.set_title(name, loc="left")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, columnspacing=1.6)

    edges = {}
    for m in case.orders:
        wavelength = _trim(*_inputs(case, "v111", 1, m), FSR[m])[0]
        edges[m] = wavelength[0], wavelength[-1]
    pairs = np.array(case.orders[:-1])
    overlap = np.array([edges[m + 1][1] - edges[m][0] for m in pairs])  # m + 1 is bluer
    right.set_axisbelow(True)
    right.bar(pairs + 0.5, overlap, width=0.7, color=vp.V2,
              label="overlap of kept orders m and m+1")  # fmt: skip
    right.axvline(order, color=vp.INK, lw=1.0, ls="--", label=name)
    right.xaxis.set_major_locator(MultipleLocator(3))
    right.grid(axis="x", visible=False)
    right.set_xlim(pairs[0] - 0.2, pairs[-1] + 1.2)
    right.set_ylim(0, None)
    right.set_xlabel("echelle order m")
    right.set_ylabel("overlap with the next order [Å]")
    right.set_title("adjacent kept orders still overlap", loc="left")
    handles, labels = right.get_legend_handles_labels()
    right.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(0.5, -0.13))

    if has_he:
        stat = f"He I {min(HE - after[0][0], after[0][-1] - HE):.0f} Å from the nearest kept edge"
    else:
        stat = f"smallest overlap {overlap.min():.0f} Å"
    what = "Each order cut to its useful range by index; adjacent kept orders still overlap"
    vp.header(fig, test=case.name, frame=label, step="s10", name="order_trimming", what=what,
              stat=stat)  # fmt: skip
    vp.save(fig, cases.PLOTS, test=case.name, step="s10")
