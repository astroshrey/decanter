"""End-to-end checks: the final He-order spectra of a night and the He I science product.

Every check compares v2 with a reference pipeline (decanter v1.1.1 default, else WARP) on
arrays the caller has already put on one grid, frame for frame in time order. v2 has one sample per
detector pixel; read them on the grid of the reference with a cubic spline.

    from vcheck import e2e, io
    v2, ref = io.load_order(v2_tree, 163), io.load_order(warp_tree, 163)
    print(e2e.contract(v2, ref))
    print(e2e.ratio_variable(ref["wave"], v2["flux"], ref["flux"], ref["nod"]))

    contract        what the analysis reads from the tree: frames, headers, grid, flux, wavelengths
    ratio_variable  v2 / reference from frame to frame, as a share of the noise, and A minus B
    nod_shift       wavelength shift of the A frames against the B frames, and of the night
    pair_floor      scatter between consecutive frames, v2 over the reference
    he_band         depth, velocity and noise of the He I band of the in-transit spectrum
    sharpness       width of the spectral lines (takes the two trees, each on its own grid)

NaN is a missing sample. A "sample" is one of the reference: half a detector pixel
(0.96 km/s) in HIRES, one detector pixel (5.0 km/s) in WIDE. Frames in which the reference has
no star (clouds, cut short, off target) are left out: see star_frames.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

from .core import (
    C_KMS,
    HE_LINE,
    ORDER,
    Result,
    bin_mean,
    fill,
    grade,
    nod_pairs,
    quiet,
    robust_sd,
    shift_spectrum,
    subpixel_shift,
    worst,
)

CONTROL_WINDOW = (10818.0, 10848.0)  # A: where the control bands of the He I noise sit
DIFFERENCE_WINDOW = (10823.0, 10843.0)  # A: where the two transmission spectra are differenced
PIXEL_WIDTH = 0.07  # A: one detector pixel of the He order (two samples in HIRES)
MIN_FRAMES = 4  # with fewer frames there is no time series to judge
GRID_KEYWORDS = ("CRVAL1", "CRPIX1", "CDELT1")  # v2 writes them
RAW_KEYWORDS = (
    "DATE-OBS",
    "UT-STR",
    "CXPTIME",
    "NODPOS",
    "NODOFS1",
    "RA",
    "DEC",
)  # copied from the raw frame


# ---------------------------------------------------------------- shared pieces


def judge(sentence, parts):
    """The worst verdict of the named parts, and `sentence` with the parts that did not pass."""
    left = ", ".join(f"{name} ({verdict})" for name, verdict in parts.items() if verdict != "pass")
    return worst(*parts.values()), sentence + (f"; not passed: {left}" if left else "")


def best(*verdicts):
    """The best of several verdicts: for a number that is a fault only when it crosses two lines."""
    return min(verdicts, key=lambda v: ORDER[v])


def star_frames(flux_v2, flux_ref, nod, *, faintest=0.2):
    """The frames in which the reference has the star: median flux above `faintest` of the median of
    the night. The others say nothing about v2, and one of them would spoil the numbers of the night.
    Returns float64 arrays, and "A" or "B" for every frame."""
    flux_v2, flux_ref = np.asarray(flux_v2, float), np.asarray(flux_ref, float)
    level = np.nanmedian(flux_ref, axis=1)
    keep = level > faintest * np.nanmedian(level)
    assert keep.any(), "the reference has no star in any frame"
    return flux_v2[keep], flux_ref[keep], np.array([str(letter)[:1] for letter in nod])[keep]


def dead_frames(flux_v2):
    """Number of frames without a usable star: median flux not above zero, or more than a third of
    the samples missing. A sign error on one nod shows only here, because every other number is
    normalised frame by frame."""
    missing = np.mean(~np.isfinite(flux_v2), axis=1)
    return int(np.sum(~(np.nanmedian(flux_v2, axis=1) > 0) | (missing > 1 / 3)))


def good_pixels(wave, flux_ref, *, edge=3.0, floor=0.3):
    """Samples the spectrum checks use: more than `edge` A from both ends, above `floor` of the
    median level in the night-median reference spectrum (so the cores of deep lines are left out),
    and positive in at least nine of ten reference frames. Returns bool [n_pix]."""
    level = np.nanmedian(flux_ref / np.nanmedian(flux_ref, axis=1, keepdims=True), axis=0)
    inside = (wave > wave[0] + edge) & (wave < wave[-1] - edge)
    return inside & (level > floor) & (np.mean(flux_ref > 0, axis=0) >= 0.9)


def scaled(x):
    """Position along the order from -0.5 to 0.5, for the cubic fits."""
    return (x - x.mean()) / np.ptp(x)


def flatten(x, y, good):
    """y divided by its cubic fit in x over the finite `good` samples, minus one.
    All NaN when fewer than 10 samples can be fitted."""
    ok = good & np.isfinite(y)
    if ok.sum() < 10:
        return np.full(y.shape, np.nan)
    return y / np.polyval(np.polyfit(x[ok], y[ok], 3), x) - 1.0


def samples_per_bin(wave, width):
    """Number of samples in a bin `width` A wide (at least one)."""
    return max(1, round(width / np.median(np.diff(wave))))


def in_bins(y, good, n):
    """Means of y over consecutive groups of n samples, for the groups that are good throughout."""
    return bin_mean(y, n)[..., bin_mean(good, n) == 1]


def lines_only(y):
    """One spectrum over its running mean, ready to measure a shift: missing samples, and samples
    above 1.5 (cosmic rays) or below zero, are interpolated."""
    level = y / uniform_filter1d(fill(y), 201)
    return fill(np.where((level > 0) & (level < 1.5), level, np.nan))


def whole_shift(ref, spec, reach):
    """Shift of the lines of `spec` against `ref` to the nearest sample, searched over +-`reach`
    samples: the lag with the largest cross product of the two. Positive when the lines of `spec`
    sit at larger wavelength."""
    a, b = (np.nan_to_num(lines_only(y) - 1.0) for y in (ref, spec))
    lags = np.arange(-reach, reach + 1)
    return int(lags[np.argmax(np.correlate(b, a, "full")[a.size - 1 + lags])])


def frame_shift(ref, spec, *, reach=100):
    """Shift of one frame against its reference frame in samples, signed as in whole_shift. The
    whole samples are taken out first, because core.subpixel_shift alone goes astray beyond
    about 10 samples. NaN when more than half of either spectrum is missing."""
    a, b = lines_only(ref), lines_only(spec)
    if min(np.isfinite(ref).mean(), np.isfinite(spec).mean()) < 0.5 or np.isnan(a + b).any():
        return float("nan")
    whole = whole_shift(ref, spec, reach)
    return whole + subpixel_shift(a, shift_spectrum(b, -whole))


def align(ref, spec):
    """`spec` moved onto the lines of `ref` by its frame_shift; missing samples stay missing."""
    d = frame_shift(ref, spec)
    if not np.isfinite(d):
        return np.full(spec.shape, np.nan)
    x = np.arange(spec.size)
    gap = np.interp(x + d, x, ~np.isfinite(spec)) > 0
    return np.where(gap, np.nan, shift_spectrum(spec, -d))


# ---------------------------------------------------------------- 1. e2e_ratio_variable


@quiet()
def ratio_variable(
    wave,
    flux_v2,
    flux_ref,
    nod,
    *,
    share_pass=0.65,
    share_fail=0.90,
    ab_pass=0.2,
    ab_fail=0.4,
    ab_sigma=2.0,
    bin_width=0.75,
):
    """The part of v2 / reference that changes from frame to frame, against the noise of a frame.

    Each v2 frame is moved onto its reference frame (frame_shift), divided by it and by a cubic,
    then by the night median of these ratios (the static part, which the analysis divides out).
    What is left is averaged in bins `bin_width` A wide.

    wave      [n_pix] A, the grid of both pipelines
    flux_v2   [n_frames, n_pix] final spectra of v2, any flux unit
    flux_ref  [n_frames, n_pix] the same frames from the reference pipeline
    nod       [n_frames] "A" or "B" (frames with other letters are left out of A minus B)

    share_pass, share_fail  no unit, on rms_over_noise: the rms over the bins of one frame, median
                            over frames, as a share of the noise of one reference frame in the
                            same bins. v2 weights the pixels in its own way, so a part of the
                            photon noise stays in the ratio: 0.3 to 0.6 for v2, 0.08 at most for
                            v1.1.1 against WARP, which sum the same pixels.
    ab_pass, ab_fail        percent: rms over the bins of (mean of A frames - mean of B frames).
                            These are the lines for final spectra; for prepared spectra
                            (clean_s.npy), in which the analysis has divided out the A/B
                            response, they are ab_pass=0.05, ab_fail=0.10.
    ab_sigma                A minus B passes when it is below ab_sigma times its own scatter
                            over the frames, whatever its size
    A warn on a night of fewer than MIN_FRAMES frames, without same-nod pairs or without both nods.

    Not seen: a fault in single frames (worst_pair of pair_floor is the number for that) and one
    that fills a few bins only (he_band is the check for the He I line).

    A failure means v2 differs from the reference in a way that follows time or nod, which the
    analysis cannot divide out and which can look like a transit signal."""
    wave = np.asarray(wave, float)
    flux_v2, flux_ref, nod = star_frames(flux_v2, flux_ref, nod)
    dead = dead_frames(flux_v2)
    good, x, n = good_pixels(wave, flux_ref), scaled(wave), samples_per_bin(wave, bin_width)
    present = np.where(flux_ref > 0, flux_ref, np.nan)  # no ratio to an empty sample
    ratio = np.array(
        [flatten(x, align(r, v) / r, good) for v, r in zip(flux_v2, present, strict=True)]
    )
    resid = (1.0 + ratio) / (1.0 + np.nanmedian(ratio, axis=0)) - 1.0
    binned = 100.0 * in_bins(resid, good, n)
    rms = np.nanmedian(np.nanstd(binned, axis=1))
    noise = np.nanmedian(pair_rms(wave, flux_ref, nod, good, bin_width)["same_bin"]) / np.sqrt(2.0)
    a, b = binned[nod == "A"], binned[nod == "B"]
    ab = np.nanstd(np.nanmean(a, axis=0) - np.nanmean(b, axis=0))
    scatter = np.sqrt(
        np.nanmean(np.nanvar(a, axis=0, ddof=1) / len(a) + np.nanvar(b, axis=0, ddof=1) / len(b))
    )
    verdict, note = judge(
        f"frame-to-frame part of v2 / reference in {bin_width} A bins, after shift, cubic and static ratio are removed",
        {
            "frames without a star": "fail" if dead else "pass",
            "number of frames": "pass" if len(flux_ref) >= MIN_FRAMES else "warn",
            "share of the noise": grade(rms / noise, share_pass, share_fail)
            if np.isfinite(noise)
            else "warn",
            "A minus B": best(grade(ab, ab_pass, ab_fail), grade(ab / scatter, ab_sigma, ab_sigma))
            if np.isfinite(scatter)
            else "warn",
        },
    )
    return Result(
        "e2e_ratio_variable",
        verdict,
        {
            "rms_over_noise": rms / noise,
            "rms_pct": rms,
            "a_minus_b_pct": ab,
            "a_minus_b_over_scatter": ab / scatter,
            "dead_frames": dead,
            "n_frames": len(ratio),
            "n_bins": binned.shape[1],
        },
        {
            "share_pass": share_pass,
            "share_fail": share_fail,
            "ab_pass": ab_pass,
            "ab_fail": ab_fail,
            "ab_sigma": ab_sigma,
        },
        note,
    )


# ---------------------------------------------------------------- 2. e2e_nod_shift


@quiet()
def nod_shift(
    flux_v2,
    flux_ref,
    nod,
    *,
    ab_pass=0.1,
    ab_fail=0.22,
    n_sigma=3.0,
    median_pass=0.3,
    median_fail=1.0,
):
    """Wavelength shift of v2 against the reference, A frames against B frames.

    The shift of every v2 frame against its reference frame is measured with frame_shift
    (positive: the lines of v2 sit at larger wavelength). A minus B is the median over the pairs
    of consecutive frames of opposite nod, so that a drift through the night cancels and single
    frames that jump do not decide (WARP leaves the shift of a frame at zero when its orders
    disagree: 27 of the 272 frames of one night, 28 of the 42 of another).

    flux_v2, flux_ref  [n_frames, n_pix] final spectra of the same frames on one grid
    nod                [n_frames] "A" or "B", in time order

    ab_pass, ab_fail          samples (0.1 is 96 m/s in HIRES, 500 m/s in WIDE), on |A - B|. The
                              references alternate between the nods by up to 0.2 sample
                              themselves, so a smaller fail line cannot be used against them.
    n_sigma                   a fail must also be beyond n_sigma standard errors; a warn when
                              n_sigma standard errors are more than ab_fail, or with fewer than
                              MIN_FRAMES pairs: the night cannot decide
    median_pass, median_fail  samples, on |night median shift|. These are the lines against
                              v1.1.1 default. Against WARP pass np.inf for both: WARP's own
                              shift is offset and drifts by pixels (2.3 samples on one night).

    Not seen: a shift in fewer than half of the pairs (look at farthest_frame_px) and one that
    changes along the order without a mean (a stretch or a wave).

    A failure means v2 puts the two nod positions on different wavelength scales (trace,
    rectification or slit-tilt error on one nod), or sits off the reference as a whole."""
    flux_v2, flux_ref, nod = star_frames(flux_v2, flux_ref, nod)
    dead = dead_frames(flux_v2)
    shift = np.array([frame_shift(r, v) for v, r in zip(flux_v2, flux_ref, strict=True)])
    pairs = nod_pairs(shift, nod)
    pairs = pairs[np.isfinite(pairs)]
    ab, median = float(np.median(pairs)), float(np.nanmedian(shift))
    error = (
        n_sigma * 1.253 * robust_sd(pairs) / np.sqrt(pairs.size)
    )  # n_sigma standard errors of a median
    if pairs.size >= MIN_FRAMES and abs(ab) > max(ab_fail, error):
        v_ab = "fail"
    elif pairs.size >= MIN_FRAMES and abs(ab) <= ab_pass and error <= ab_fail:
        v_ab = "pass"
    else:
        v_ab = "warn"
    verdict, note = judge(
        "shift of v2 against the reference: A minus B over consecutive pairs, and the night median",
        {
            "frames without a star": "fail" if dead else "pass",
            "A minus B": v_ab,
            "night median": grade(median, median_pass, median_fail),
        },
    )
    return Result(
        "e2e_nod_shift",
        verdict,
        {
            "a_minus_b_px": ab,
            "se_px": float(error / n_sigma),
            "median_px": median,
            "dead_frames": dead,
            "n_frames": len(nod),
            "n_pairs": pairs.size,
            "farthest_frame_px": float(np.nanmax(np.abs(shift - median))),
        },
        {
            "ab_pass": ab_pass,
            "ab_fail": ab_fail,
            "n_sigma": n_sigma,
            "median_pass": median_pass,
            "median_fail": median_fail,
        },
        note,
    )


# ---------------------------------------------------------------- 3. e2e_contract


@quiet()
def contract(
    v2,
    ref,
    *,
    ratio_pass=(0.90, 1.10),
    ratio_fail=(0.80, 1.25),
    wave_pass=0.5,
    wave_fail=1.0,
    snr_thresh=20.0,
    gain=2.27,
):
    """Does the v2 tree give the analysis what the reference tree gives it?

    v2, ref   the dicts returned by vcheck.io.load_order for the same night and order
              (keys wave [n_pix] A, flux [n_frames, n_pix] ADU, frameid, nod, headers).

    Compared, and a failure when it is not so:
      the raw frame ids are the same, in the same order;
      every v2 header has the GRID_KEYWORDS and the RAW_KEYWORDS, and the latter hold the values
      they have in the reference (time, exposure, nod: a wrong value gives a wrong orbital phase);
      one grid for the whole night, with rising wavelengths;
      every frame has the star (dead_frames);
      the flux ratio v2 / reference, median over the A frames and over the B frames;
      the wavelength offset of the night-median spectrum, to the nearest sample over +-5 A.
    A warn: another number of frames passes the analysis' cut median(sqrt(flux * gain)) >= snr_thresh.

    ratio_pass, ratio_fail  (low, high) ranges of the flux ratio, no unit. Single frames are only
                            reported (ratio_min, ratio_max): in an exposure that the camera cut
                            short WARP subtracts too much sky, and v2 is rightly 1.3 times brighter.
    wave_pass, wave_fail    A, on |wavelength offset|: air wavelengths (2.97 A) fail, the offsets
                            between accepted pipelines (0.07 A in HIRES, 0.54 A in WIDE) do not
    snr_thresh, gain        the analysis' own cut and gain (e-/ADU), not lines

    A failure means the analysis would cut or weight the wrong frames (prep.drop_idx is
    applied by position), crash on a header, or work with wrong errors, times or wavelengths."""
    _, i, j = np.intersect1d(v2["frameid"], ref["frameid"], return_indices=True)
    same = list(v2["frameid"]) == list(ref["frameid"])
    if i.size == 0:
        return Result(
            "e2e_contract",
            "fail",
            {"same_frames": same, "n_matched": 0},
            note="the two trees have no raw frame in common",
        )
    missing = sorted({k for h in v2["headers"] for k in GRID_KEYWORDS + RAW_KEYWORDS if k not in h})
    changed = sorted(
        {
            k
            for a, b in zip(i, j, strict=True)
            for k in RAW_KEYWORDS
            if v2["headers"][a].get(k) != ref["headers"][b].get(k)
        }
    )
    grids = {
        tuple(round(h.get(k, 0), 9) for k in ("NAXIS1", *GRID_KEYWORDS)) for h in v2["headers"]
    }
    flux_v2, flux_ref, nod = star_frames(v2["flux"][i], ref["flux"][j], ref["nod"][j])
    dead, ratio = (
        dead_frames(flux_v2),
        np.nanmedian(flux_v2, axis=1) / np.nanmedian(flux_ref, axis=1),
    )
    by_nod = {str(letter): float(np.nanmedian(ratio[nod == letter])) for letter in np.unique(nod)}
    on_ref_grid = np.interp(ref["wave"], v2["wave"], fill(np.nanmedian(v2["flux"], axis=0)))
    step = float(np.median(np.diff(ref["wave"])))
    offset = whole_shift(np.nanmedian(ref["flux"], axis=0), on_ref_grid, int(5.0 / step)) * step
    kept_v2, kept_ref = (
        int(np.sum(np.nanmedian(np.sqrt(d["flux"] * gain), axis=1) >= snr_thresh))
        for d in (v2, ref)
    )
    verdict, note = judge(
        "what the analysis reads from the v2 tree, against the reference tree",
        {
            "frame ids": "pass" if same else "fail",
            "keywords": "fail" if missing or changed else "pass",
            "one rising grid per night": "pass"
            if len(grids) == 1 and v2["wave"][1] > v2["wave"][0]
            else "fail",
            "frames without a star": "fail" if dead else "pass",
            **{
                f"flux ratio, nod {letter}": grade(r, ratio_pass, ratio_fail)
                for letter, r in by_nod.items()
            },
            "wavelength offset": grade(offset, wave_pass, wave_fail),
            "frames above the SNR cut": "pass" if kept_v2 == kept_ref else "warn",
        },
    )
    return Result(
        "e2e_contract",
        verdict,
        {
            "same_frames": same,
            "n_v2": len(v2["frameid"]),
            "n_ref": len(ref["frameid"]),
            "n_matched": int(i.size),
            "missing_keywords": missing,
            "changed_keywords": changed,
            "n_grids": len(grids),
            "dead_frames": dead,
            **{f"flux_ratio_{letter}": r for letter, r in by_nod.items()},
            "ratio_min": float(np.nanmin(ratio)),
            "ratio_max": float(np.nanmax(ratio)),
            "wave_offset_A": offset,
            "kept_v2": kept_v2,
            "kept_ref": kept_ref,
        },
        {
            "ratio_pass": ratio_pass,
            "ratio_fail": ratio_fail,
            "wave_pass": wave_pass,
            "wave_fail": wave_fail,
        },
        note,
    )


# ---------------------------------------------------------------- 4. e2e_pair_floor


def pair_rms(wave, flux, nod, good, bin_width):
    """Frame-to-frame scatter inside one pipeline, in percent.

    Every frame is divided by the night-median spectrum and by a cubic, and the A frames also by the
    night's A/B response (median A frame / median B frame). Then the difference of each two
    consecutive frames is taken. Returned are its rms for every pair, as arrays [n_frames - 1] with
    NaN where the pair is of the other kind:
    same_pix, same_bin          same nod, in bins of one detector pixel (PIXEL_WIDTH) and of `bin_width` A
    same_fine                   same nod, each sample against the mean of its two neighbours
    opposite_pix, opposite_bin  opposite nod, in the same bins
    and response, one number: the rms per sample of the A/B response."""
    x, n_pix, n_bin = (
        scaled(wave),
        samples_per_bin(wave, PIXEL_WIDTH),
        samples_per_bin(wave, bin_width),
    )
    night = np.nanmedian(flux / np.nanmedian(flux[:, good], axis=1, keepdims=True), axis=0)
    norm = np.array([1.0 + flatten(x, y / night, good) for y in flux])
    norm[:, ~good] = np.nan
    response = np.nanmedian(norm[nod == "A"], axis=0) / np.nanmedian(norm[nod == "B"], axis=0)
    norm[nod == "A"] /= response
    rms = {
        name: np.full(len(norm) - 1, np.nan)
        for name in ("same_pix", "same_bin", "same_fine", "opposite_pix", "opposite_bin")
    }
    for i in range(len(norm) - 1):
        pair, change = nod[i] + nod[i + 1], norm[i] - norm[i + 1]
        if pair in ("AA", "BB"):
            rms["same_pix"][i], rms["same_bin"][i] = (
                np.nanstd(in_bins(change, good, n)) for n in (n_pix, n_bin)
            )
            rms["same_fine"][i] = np.nanstd(np.diff(change, 2)) / 2
        elif pair in ("AB", "BA"):
            rms["opposite_pix"][i], rms["opposite_bin"][i] = (
                np.nanstd(in_bins(change, good, n)) for n in (n_pix, n_bin)
            )
    return {name: 100.0 * value for name, value in {**rms, "response": np.nanstd(response)}.items()}


@quiet()
def pair_floor(
    wave,
    flux_v2,
    flux_ref,
    nod,
    *,
    same_pass=(0.80, 1.05),
    same_fail=(0.60, 1.15),
    opposite_pass=(0.90, 1.05),
    opposite_fail=(0.80, 1.15),
    response_pass=1.1,
    response_fail=1.5,
    fine_pass=0.90,
    fine_fail=0.85,
    worst_pass=1.3,
    worst_fail=1.6,
    bin_width=0.75,
):
    """Frame-to-frame scatter of v2 against the same number for the reference.

    wave               [n_pix] A
    flux_v2, flux_ref  [n_frames, n_pix] final spectra of the same frames, in time order
    nod                [n_frames] "A" or "B"

    Lines, all on v2 / reference (no unit) of the numbers from pair_rms, medians over the pairs:
    same_pass, same_fail          (low, high) ranges of the rms of same-nod pairs in `bin_width` A
                                  bins. Below: no extraction is that much better, but frames
                                  that were mixed with their neighbours look so (0.35 to 0.5),
                                  and mixing smears a transit.
    opposite_pass, opposite_fail  (low, high) ranges of the opposite-nod over the same-nod rms.
                                  That number runs from 0.99 to 1.09 with the night in WARP, so
                                  v2 is judged against the reference. Far below 1 the two frames
                                  of a pair hold the same data.
    response_pass, response_fail  rms of the A/B response
    fine_pass, fine_fail          share of the same-nod noise that is left from sample to sample
                                  (same_fine / same_pix): pass at or above fine_pass, fail below
                                  fine_fail. It falls when spectra are smoothed. In WIDE v2 has
                                  1.8 to begin with, so smoothing v2 there is not seen here:
                                  e2e_sharpness is the check for it.
    worst_pass, worst_fail        the pair of frames in which v2 is worst against the reference, in
                                  `bin_width` A bins: the medians do not see a fault in fewer than
                                  half of the frames (a wrong sky frame, cosmic rays left in).
                                  worst_pair_at is the first frame of that pair, from 0.

    Reported, not graded: same_pix, the same-nod rms per detector pixel. 1.0 to 1.2 is right for
    v2, because it resamples once where WARP resamples twice and so smooths its noise.

    A failure means v2 is noisier than the reference from one frame to the next, treats the two
    nods differently, has smoothed or mixed its spectra, or has spoiled single frames."""
    wave = np.asarray(wave, float)
    flux_v2, flux_ref, nod = star_frames(flux_v2, flux_ref, nod)
    dead, good = dead_frames(flux_v2), good_pixels(wave, flux_ref)
    pairs_v2, pairs_ref = (
        pair_rms(wave, flux, nod, good, bin_width) for flux in (flux_v2, flux_ref)
    )
    v2, ref = (
        {name: float(np.nanmedian(rms)) for name, rms in pairs.items()}
        for pairs in (pairs_v2, pairs_ref)
    )
    if not np.isfinite(list(ref.values())).all():
        return Result(
            "e2e_pair_floor",
            "fail" if dead else "warn",
            {"dead_frames": dead, "n_frames": len(nod)},
            note="the reference has no same-nod or no opposite-nod pair of consecutive frames",
        )
    same_pix, same_bin, response = (
        v2[name] / ref[name] for name in ("same_pix", "same_bin", "response")
    )
    opposite_v2, opposite_ref = (d["opposite_pix"] / d["same_pix"] for d in (v2, ref))
    fine = (v2["same_fine"] / v2["same_pix"]) / (ref["same_fine"] / ref["same_pix"])
    by_pair = np.fmax(
        pairs_v2["same_bin"] / pairs_ref["same_bin"],
        pairs_v2["opposite_bin"] / pairs_ref["opposite_bin"],
    )
    worst_pair = float(np.nanmax(by_pair))
    verdict, note = judge(
        "rms of consecutive frame pairs of the normalised spectrum, v2 over the reference",
        {
            "frames without a star": "fail" if dead else "pass",
            "same nod": grade(same_bin, same_pass, same_fail),
            "opposite nod": grade(opposite_v2 / opposite_ref, opposite_pass, opposite_fail),
            "A/B response": grade(response, response_pass, response_fail),
            "smoothing": grade(fine, (fine_pass, np.inf), (fine_fail, np.inf)),
            "worst pair": grade(worst_pair, worst_pass, worst_fail),
        },
    )
    return Result(
        "e2e_pair_floor",
        verdict,
        {
            "same_pix": same_pix,
            "same_bin": same_bin,
            "opposite": opposite_v2 / opposite_ref,
            "response": response,
            "fine": fine,
            "worst_pair": worst_pair,
            "worst_pair_at": int(np.argmax(np.nan_to_num(by_pair))),
            "dead_frames": dead,
            "n_frames": len(nod),
            "opposite_over_same_v2": opposite_v2,
            "opposite_over_same_ref": opposite_ref,
            "same_pix_ref_pct": ref["same_pix"],
            "same_bin_ref_pct": ref["same_bin"],
            "response_ref_pct": ref["response"],
        },
        {
            "same_pass": same_pass,
            "same_fail": same_fail,
            "opposite_pass": opposite_pass,
            "opposite_fail": opposite_fail,
            "response_pass": response_pass,
            "response_fail": response_fail,
            "fine_pass": fine_pass,
            "fine_fail": fine_fail,
            "worst_pass": worst_pass,
            "worst_fail": worst_fail,
        },
        note,
    )


# ---------------------------------------------------------------- 5. e2e_he_positive / e2e_he_negative


def band_numbers(wave, excess, *, width=0.75):
    """He I numbers of one in-transit excess spectrum (percent, planet frame, NaN = no data).

    depth     mean excess in a band `width` A wide centred on HE_LINE (negative = absorption)
    noise     robust scatter of the same mean in bands side by side over CONTROL_WINDOW,
              more than 2.5 A from the line, so it holds the red noise
    centroid  absorption-weighted mean velocity within +-30 km/s of the line, km/s
    A band counts only when at least 60 % of its samples are finite; NaN when it does not, or
    when fewer than 5 control bands count. Returns [depth, noise, centroid]."""

    def band(centre):
        inside = np.abs(wave - centre) < width / 2
        ok = inside & np.isfinite(excess)
        return np.mean(excess[ok]) if ok.sum() >= max(1, 0.6 * inside.sum()) else np.nan

    centres = np.arange(CONTROL_WINDOW[0] + width / 2, CONTROL_WINDOW[1], width)
    control = np.array([band(c) for c in centres if abs(c - HE_LINE) > 2.5])
    velocity = (wave - HE_LINE) / HE_LINE * C_KMS
    near = (np.abs(velocity) < 30) & np.isfinite(excess)
    weight = np.clip(np.nanmedian(control) - excess[near], 0, None)
    noise = robust_sd(control) if np.isfinite(control).sum() >= 5 else np.nan
    return np.array([band(HE_LINE), noise, np.sum(velocity[near] * weight) / np.sum(weight)])


def line_shift(wave, excess, excess_ref, *, window=45.0, reach=20.0):
    """How far the line of `excess` sits to the red of the line of `excess_ref`, km/s: the shift
    (searched over +-`reach` in steps of 0.25) at which the two spectra correlate best within
    +-`window` km/s of HE_LINE. A line that has only lost depth has not moved."""
    velocity = (wave - HE_LINE) / HE_LINE * C_KMS
    near = np.abs(velocity) < window

    def likeness(d):
        moved = np.interp(velocity[near] - d, velocity, excess_ref)
        ok = np.isfinite(moved) & np.isfinite(excess[near])
        return np.corrcoef(moved[ok], excess[near][ok])[0, 1] if ok.sum() > 10 else np.nan

    trial = np.arange(-reach, reach + 0.1, 0.25)
    found = np.array([likeness(d) for d in trial])
    return float(trial[np.nanargmax(found)]) if np.isfinite(found).any() else float("nan")


@quiet()
def he_band(
    wave,
    excess_v2,
    excess_ref,
    *,
    control="positive",
    width=0.75,
    depth_pass=0.2,
    depth_fail=0.3,
    centroid_pass=3.0,
    centroid_fail=5.0,
    shift_pass=1.0,
    shift_fail=3.0,
    snr_pass=0.7,
    snr_fail=0.5,
    null_sigma_pass=2.0,
    null_sigma_fail=3.0,
    null_depth_pass=0.05,
    null_depth_fail=0.1,
    move_pass=2.0,
    move_fail=4.0,
    noise_pass=1.4,
    noise_fail=1.8,
    difference_pass=1.0,
):
    """The He I result of v2 against the reference, on a positive control or on a null.

    wave        [n] A, vacuum, planet frame; the grid of both spectra
    excess_v2   [n] percent: mean in-transit excess absorption spectrum from v2's spectra (the
                analysis makes it; in_transit_spectrum in prove/prove_e2e.py does so in memory)
    excess_ref  [n] the same from the reference's spectra, same analysis and frame cuts
    control     "positive" (a night with a known line; check e2e_he_positive) or "null"
                (a night without one; check e2e_he_negative)

    Lines for control="positive":
    depth_pass, depth_fail        percent, on |depth_v2 - depth_ref|
    centroid_pass, centroid_fail  km/s, on |centroid_v2 - centroid_ref|
    shift_pass, shift_fail        km/s, on |line_shift_kms|, the shift between the two lines. The
                                  centroid follows a real shift only in part (0.1 to 0.7 of it),
                                  because its window is fixed.
    snr_pass, snr_fail            |depth| / noise of v2 over the reference's: pass at or above
                                  snr_pass, fail below snr_fail

    Lines for control="null":
    null_sigma_pass, _fail        |depth_v2| / noise_v2: pass below null_sigma_pass; fail above
                                  null_sigma_fail when the reference is below null_sigma_pass
    null_depth_pass, _fail        percent, on |depth_v2 - depth_ref|
    move_pass, move_fail          the same over the scatter of the difference of the two spectra in
                                  the control bands (move_over_scatter). Both lines must be
                                  crossed: two extractions of the same light differ by a part of
                                  the noise, 0.03 to 0.07 percent rms in depth by chance.
    noise_pass, noise_fail        noise_v2 / noise_ref. By chance it lies between 0.6 and 1.4, so
                                  only a v2 two to three times as noisy fails: pair_floor is the
                                  check for the noise.
    difference_pass               rms of (excess_v2 - excess_ref) in `width` A bins over
                                  DIFFERENCE_WINDOW, as a share of noise_ref (no fail line: above
                                  it is a warn). v2 has 0.54 to 0.82 on the three null nights.

    A failure means v2 changes the science result: a known line lost, moved or made noisier,
    or a line made where there is none. The numbers are defined in band_numbers."""
    assert control in ("positive", "null"), control
    wave, excess_v2, excess_ref = (np.asarray(a, float) for a in (wave, excess_v2, excess_ref))
    positive = control == "positive"
    check = "e2e_he_positive" if positive else "e2e_he_negative"
    depth, noise, centroid = band_numbers(wave, excess_v2, width=width)
    depth_ref, noise_ref, centroid_ref = band_numbers(wave, excess_ref, width=width)
    sigma, sigma_ref = abs(depth) / noise, abs(depth_ref) / noise_ref
    move = abs(depth - depth_ref) / band_numbers(wave, excess_v2 - excess_ref, width=width)[1]
    value = {
        "depth_v2_pct": depth,
        "depth_ref_pct": depth_ref,
        "noise_v2_pct": noise,
        "noise_ref_pct": noise_ref,
        "sigma_v2": sigma,
        "sigma_ref": sigma_ref,
        "move_over_scatter": move,
    }
    if not np.isfinite(sigma_ref):
        return Result(
            check,
            "warn",
            value,
            note="the reference has no usable data at He I: nothing to compare with",
        )
    if positive:
        shift = line_shift(wave, excess_v2, excess_ref)
        value.update(
            centroid_v2_kms=centroid,
            centroid_ref_kms=centroid_ref,
            line_shift_kms=shift,
            snr_ratio=sigma / sigma_ref,
        )
        lines = {
            "depth_pass": depth_pass,
            "depth_fail": depth_fail,
            "centroid_pass": centroid_pass,
            "centroid_fail": centroid_fail,
            "shift_pass": shift_pass,
            "shift_fail": shift_fail,
            "snr_pass": snr_pass,
            "snr_fail": snr_fail,
        }
        parts = {
            "depth": grade(depth - depth_ref, depth_pass, depth_fail),
            "centroid": grade(centroid - centroid_ref, centroid_pass, centroid_fail),
            "line shift": grade(shift, shift_pass, shift_fail),
            "S/N": grade(sigma / sigma_ref, (snr_pass, np.inf), (snr_fail, np.inf)),
        }
    else:
        window = (wave > DIFFERENCE_WINDOW[0]) & (wave < DIFFERENCE_WINDOW[1])
        rms = float(
            np.nanstd(bin_mean((excess_v2 - excess_ref)[window], samples_per_bin(wave, width)))
        )
        value.update(
            noise_ratio=noise / noise_ref,
            difference_rms_pct=rms,
            difference_over_noise=rms / noise_ref,
        )
        lines = {
            "null_sigma_pass": null_sigma_pass,
            "null_sigma_fail": null_sigma_fail,
            "null_depth_pass": null_depth_pass,
            "null_depth_fail": null_depth_fail,
            "move_pass": move_pass,
            "move_fail": move_fail,
            "noise_pass": noise_pass,
            "noise_fail": noise_fail,
            "difference_pass": difference_pass,
        }
        parts = {
            "significance": grade(
                sigma, null_sigma_pass, null_sigma_fail if sigma_ref < null_sigma_pass else np.inf
            ),
            "depth": best(
                grade(depth - depth_ref, null_depth_pass, null_depth_fail),
                grade(move, move_pass, move_fail),
            ),
            "noise": grade(noise / noise_ref, noise_pass, noise_fail),
            "difference spectrum": grade(rms / noise_ref, difference_pass, np.inf),
        }
    verdict, note = judge("He I band of the in-transit spectrum, v2 against the reference", parts)
    return Result(check, verdict, value, lines, note)


# ---------------------------------------------------------------- 6. e2e_sharpness


@quiet()
def sharpness(v2, ref, *, row_kms=1.97, sharper_pass=0.5, sharper_fail=-0.25):
    """Are the lines of v2 sharper than those of v1.1.1, as they should be?

    The night-median spectrum of one is blurred with a Gaussian until it looks like that of the
    other. The shift between them, a stretch and a quadratic continuum are free.

    v2, ref        the dicts returned by vcheck.io.load_order for one night and order, each on its
                   own grid. Take v1.1.1 default as the reference: WARP's wavelengths jump from
                   frame to frame, which blurs its median spectrum.
    row_kms        km/s in one detector row: 1.97 in HIRES, 5.02 in WIDE
    sharper_pass   detector rows, on the FWHM of the Gaussian that v2 needs to look like the
                   reference; negative when it is the reference that needs one. v1.1.1 interpolates
                   twice, which gives 0.6 to 0.9 row in HIRES and 1.5 in WIDE: use 1.3 in WIDE.
    sharper_fail   the same: v2 is the broader one, by a quarter of a row

    A failure means v2 smooths its spectra: it interpolates twice, or with a broad kernel."""
    low, high = max(v2["wave"][0], ref["wave"][0]) + 1, min(v2["wave"][-1], ref["wave"][-1]) - 1
    fine = np.arange(low, high, 0.01)  # A
    x, offset = np.linspace(-1, 1, fine.size), np.arange(-60, 61) * 0.01

    def median_spectrum(d):
        level = np.nanmedian(d["flux"], axis=1)
        flux = (d["flux"] / level[:, None])[level > 0.3 * np.nanmedian(level)]
        return CubicSpline(d["wave"], fill(np.nanmedian(flux, axis=0)))(fine)

    def blurred(y, rows):
        fwhm = max(rows * row_kms / C_KMS * fine.mean(), 1e-9)
        kernel = np.exp(-4 * np.log(2) * (offset / fwhm) ** 2)
        return np.convolve(np.pad(y, 60, mode="edge"), kernel / kernel.sum(), "valid")

    def misfit(rows):
        p, q = (blurred(a, rows), b) if rows >= 0 else (a, blurred(b, -rows))
        slope = np.gradient(p, fine)
        terms = np.array([p, p * x, p * x**2, slope, slope * x]).T[300:-300]
        return np.std(q[300:-300] - terms @ np.linalg.lstsq(terms, q[300:-300], rcond=None)[0])

    a, b = median_spectrum(v2), median_spectrum(ref)
    coarse = min(np.arange(-2.0, 2.51, 0.1), key=misfit)
    rows = float(min(np.arange(-5, 6) * 0.02 + coarse, key=misfit))
    return Result(
        "e2e_sharpness",
        grade(rows, (sharper_pass, np.inf), (sharper_fail, np.inf)),
        {
            "ref_broader_rows": rows,
            "ref_broader_kms": rows * row_kms,
            "left_over_pct": 100 * float(misfit(rows)),
        },
        {"sharper_pass": sharper_pass, "sharper_fail": sharper_fail},
        "Gaussian that turns the median spectrum of v2 into that of the reference",
    )
