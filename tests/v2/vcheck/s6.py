"""Checks for step six, rectification (s6).

Rectification reads the tilted slit image of one echelle order off the detector into a strip whose
rows are one wavelength each. v2 also says where on the detector every strip pixel sits (its map).
The checks trust neither: they plant light, noise or bad pixels on the detector and look at what
comes out, or compare the strip with the detector image and with a reference strip.

    blobs       planted blobs land where the map says
    shift1d     spectral lines sit where the reference strip has them, in both nods
    flux        the star keeps its flux, equally in both nods
    variance    the variance map and the row correlation describe the noise
    hei_frames  nothing changes from frame to frame at the He I line
    impulse     every pixel a bad pixel reaches is flagged
    edges       every pixel the detector edge reaches is flagged

One order at a time, with the arrays v2's `rectification` takes and returns
    strip   [n_rows, n_cols]  the rectified order, rows along the dispersion, columns along the slit, in
                              ADU per detector pixel (never per strip pixel: `pixel_area` converts)
    x, y    [n_rows, n_cols]  the map: detector column and row of every strip pixel, 0-based; x may be
                              [n_cols] when it is the same on every row
    star    [n_rows]          strip column of the star on every row, 0-based, any fraction
NaN is a missing sample, and so is the 0 that v2 writes off the detector. Keep the values v2 filled in
over bad pixels.

An output row is one row of the strip. On WARP's rows that is 0.45 detector rows in HIRES and 0.95 in
WIDE; v2's own map has 0.85 to 0.95 in every mode, one row for each detector row along the trace. Lines
and sizes given in output rows are for rows of 0.45 to 0.5; `WIDE` holds the halved ones, for a WIDE
strip on WARP's rows and for every strip of v2: s6.shift1d(..., **s6.WIDE["shift1d"]).

    from vcheck import s6
    r = s6.blobs(strip, x, y, x0, y0)
    print(r); assert r
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .core import Result, bin_mean, grade, highpass, subpixel_shift, worst

SLIT_FLAT, SLIT_EDGE = 4.0, 8.0  # slit window of `flux`: 1 within 4 px of the star, 0 beyond 8 px
SIGMA = 4.0  # width of its Gaussian windows along the order, detector rows

# what is given in output rows, halved for a WIDE strip on WARP's rows
WIDE = {
    "shift1d": dict(
        shift_pass=(-0.02, 0.005), shift_fail=(-0.03, 0.03), ab_pass=0.0075, ab_fail=0.015
    ),
    "variance": dict(cell_rows=8),
    "impulse": dict(reach_pass=17, reach_fail=17),
}


# ---------------------------------------------------------------- shared pieces


def pixel_area(x, y):
    """Area of every strip pixel in detector pixels, [n_rows, n_cols], from the map alone: about 0.45
    in HIRES and 0.95 in WIDE on WARP's rows, 0.85 to 0.95 on v2's. strip * pixel_area(x, y) is flux per strip
    pixel. It is the area that one step along the rows and one step along the columns span on the
    detector, so it also holds for a strip that follows the trace."""
    y = np.asarray(y, float)
    x = np.broadcast_to(np.asarray(x, float), y.shape)
    return np.abs(
        np.gradient(x, axis=1) * np.gradient(y, axis=0)
        - np.gradient(x, axis=0) * np.gradient(y, axis=1)
    )


def box_spectrum(strip, star):
    """Box spectrum [n_rows]: the sum of the strip over the 17 columns within 8 px of the star. NaN on
    a row where one of them is missing: NaN, exactly 0 (what v2 writes off the detector) or outside
    the strip."""
    strip = np.asarray(strip, float)
    columns = np.round(np.nan_to_num(star, nan=-99)).astype(int)[:, None] + np.arange(-8, 9)
    inside = (columns >= 0) & (columns < strip.shape[1])
    pixels = np.take_along_axis(strip, np.clip(columns, 0, strip.shape[1] - 1), axis=1)
    return np.where(inside & (pixels != 0), pixels, np.nan).sum(axis=1)


# ---------------------------------------------------------------- 1. s6-blobs


def blobs(
    strip,
    x,
    y,
    x0,
    y0,
    *,
    mean_pass=0.003,
    mean_fail=0.02,
    rms_pass=0.006,
    rms_fail=0.01,
    x_pass=0.002,
    x_fail=0.01,
) -> Result:
    """s6-blobs: do planted blobs land where v2's map says they are?

    A zero frame holding Gaussian blobs (sigma about 1.6 px) at known detector positions goes through
    v2's rectification. The centroid of each blob in the strip, read off with the map and weighted by
    flux, is compared with the planted position. This tests the map as it is applied to the image, not
    only as it is reported.

    strip   [n_rows, n_cols] the rectified blob frame; x, y its map
    x0, y0  [n_blobs] planted detector column and row of the blobs, 0-based like the map, 40 rows or more apart

    A wrong map that is applied as reported passes that. To test the geometry as well, call it again in the
    wavelength coordinate V of the strip rows: blobs(strip * pixel_area(x, y), x, v, x0, v0), with v
    [n_rows, n_cols] V of every strip pixel and v0 [n_blobs] V of the fitted surface at the planted places.

    Lines, detector pixels. Along the dispersion (y or V): mean offset 0.003 / 0.02 (pass / fail; the pass
    line is 0.012 when IRAF's coarse inverse grid is copied on purpose), scatter between blobs 0.006 /
    0.01. Along the slit (x): mean offset 0.002 / 0.01.
    A failure means the image is read at other places than the map says: a row off by one, x and y
    swapped, an offset applied to the map but not to the image; against V, also a wrong tilt, stretch or
    offset of the map. A blob that is not found is a failure."""
    weight = np.nan_to_num(np.asarray(strip, float) * pixel_area(x, y))
    y = np.asarray(y, float)
    x = np.broadcast_to(np.asarray(x, float), y.shape)
    dx, dy = [], []
    with np.errstate(invalid="ignore", divide="ignore"):
        for xb, yb in zip(x0, y0, strict=True):
            near = (np.abs(x - xb) <= 8) & (np.abs(y - yb) <= 14)
            total = np.sum(weight[near])
            dx.append(np.sum(weight[near] * (x[near] - xb)) / total)
            dy.append(np.sum(weight[near] * (y[near] - yb)) / total)
    value = {
        "mean_y": np.mean(dy),
        "rms_y": np.std(dy),
        "mean_x": np.mean(dx),
        "n_blobs": len(dy),
        "n_lost": int(np.sum(~np.isfinite(dy))),
    }
    verdict = worst(
        grade(value["mean_y"], mean_pass, mean_fail),
        grade(value["rms_y"], rms_pass, rms_fail),
        grade(value["mean_x"], x_pass, x_fail),
    )
    lines = {
        "mean_pass": mean_pass,
        "mean_fail": mean_fail,
        "rms_pass": rms_pass,
        "rms_fail": rms_fail,
        "x_pass": x_pass,
        "x_fail": x_fail,
    }
    return Result(
        "s6-blobs", verdict, value, lines, "landed minus planted position, detector pixels"
    )


# ---------------------------------------------------------------- 2. s6-shift1d


def row_shift(ref, spec):
    """core.subpixel_shift over the rows that hold starlight. Missing rows, dark rows (under 20 % of the
    usual level: order ends, saturated water bands) and spikes (over twice the level around them) are
    bridged by a straight line in both spectra, because any of them can move the answer by 0.1 row.
    NaN when fewer than 400 rows are left: there is nothing to compare. Infinite when the two spectra
    do not look alike (correlation under 0.5, as for a map several rows off): a shift fitted to them
    would be a chance number, and the error is larger than any shift the fit could return."""
    ref, spec = np.asarray(ref, float), np.asarray(spec, float)
    have = np.flatnonzero(np.isfinite(ref) & np.isfinite(spec))
    if have.size < 400:
        return float("nan")
    level = median_filter(
        np.interp(np.arange(ref.size), have, ref[have]), size=201, mode="nearest"
    )[have]
    star = have[(level > 0.2 * np.median(level)) & (ref[have] > 0) & (ref[have] < 2 * level)]
    if star.size < 400:
        return float("nan")
    rows = np.arange(star[0], star[-1] + 1)
    ref, spec = np.interp(rows, star, ref[star]), np.interp(rows, star, spec[star])
    alike = np.corrcoef(highpass(ref, 201), highpass(spec, 201))[0, 1] > 0.5
    return subpixel_shift(ref, spec) if alike else float("inf")


def order_shift(ref, spec):
    """`row_shift` over the middle 80 % of the rows that hold data, and over each third of that. At the ends of an
    order the flat is nearly zero, and the noise there would decide the answer for any kernel but the reference's."""
    ref, spec = np.asarray(ref, float), np.asarray(spec, float)
    rows = np.flatnonzero(np.isfinite(ref + spec))
    if rows.size:
        rows = np.arange(rows[0], rows[-1] + 1)  # with the missing rows in between
    rows = rows[rows.size // 10 : rows.size - rows.size // 10]
    thirds = [row_shift(ref[part], spec[part]) for part in np.array_split(rows, 3)]
    return row_shift(ref[rows], spec[rows]), np.array(thirds)


def shift1d(
    v2_a,
    ref_a,
    v2_b,
    ref_b,
    *,
    shift_pass=(-0.04, 0.01),
    shift_fail=(-0.06, 0.06),
    ab_pass=0.015,
    ab_fail=0.03,
) -> Result:
    """s6-shift1d: are the lines of the v2 strip displaced along the dispersion?

    The box spectrum of the v2 strip is compared with that of the reference strip of the same detector
    image, for one A frame and one B frame. Their sub-row shift is positive when the v2 lines sit at
    larger row numbers. The first and last tenth of the order are left out (`order_shift`).
    Give v2 the map of WARP's fitted surface for this: a map of v2's own with a better tilt moves A
    against B by 0.1 row on purpose, fails here, and is for the lamp-line checks to judge.

    v2_a, ref_a  [n_rows] `box_spectrum` of the A frame, v2 and reference, on the same rows of a whole order
    v2_b, ref_b  [n_rows] the same for the B frame

    Lines, output rows (WIDE["shift1d"] for WIDE): each shift within (-0.04, +0.01), fail outside
    (-0.06, +0.06); A minus B within 0.015, fail beyond 0.03. The pass window is one-sided because an exact
    inverse of WARP's surface sits 0.01 to 0.04 rows below WARP's coarse one in HIRES (0.001 in WIDE).
    A failure means a geometry error, since another kernel moves the shift by less than 0.01 rows: a
    displaced map, or (A minus B) a tilt or trace error that gives the two nods different wavelengths.
    A map so far off that the spectra no longer look alike gives an infinite shift, also a failure.

    An error that changes sign along the order averages out of these numbers. So every third of the order is
    judged as well: its A minus B by the same lines, its shift by the fail lines. A right cubic spline stays
    below 0.010 and 0.042 rows in any third in HIRES, below 0.001 and 0.002 in WIDE. A third without
    starlight (a water band, fewer than 400 rows) cannot be compared and is left out. A third that has
    starlight and does not look like the reference is infinitely far off, and fails."""
    (a, thirds_a), (b, thirds_b) = order_shift(ref_a, v2_a), order_shift(ref_b, v2_b)
    with np.errstate(invalid="ignore"):  # a third unlike the reference in both nods: inf - inf
        thirds_ab = thirds_a - thirds_b
    value = {
        "shift_a": a,
        "shift_b": b,
        "a_minus_b": a - b,
        "third": np.nanmax(np.abs([thirds_a, thirds_b, [0, 0, 0]])),
        "third_a_minus_b": np.nanmax(np.abs([thirds_ab, [0, 0, 0]])),
    }
    verdict = worst(
        grade(a, shift_pass, shift_fail),
        grade(b, shift_pass, shift_fail),
        grade(a - b, ab_pass, ab_fail),
        grade(value["third"], shift_fail[1], shift_fail[1]),
        grade(value["third_a_minus_b"], ab_pass, ab_fail),
    )
    lines = {
        "shift_pass": shift_pass,
        "shift_fail": shift_fail,
        "ab_pass": ab_pass,
        "ab_fail": ab_fail,
    }
    return Result(
        "s6-shift1d",
        verdict,
        value,
        lines,
        "v2 minus reference, output rows; third: the largest in a third",
    )


# ---------------------------------------------------------------- 3. s6-flux


def flux_ratio(strip, frame, star, x, y):
    """Flux in the strip over flux on the detector, seen through the same windows, along the order.

    A window is 1 within SLIT_FLAT px of the star, falling to 0 at SLIT_EDGE px, times a Gaussian of
    SIGMA rows along the order; one every 4 rows, 100 rows and more from the detector ends. On the
    detector it weights the pixels of `frame`; in the strip it is evaluated where the map puts each
    pixel and weights strip * pixel_area. The star's path on the detector is a polynomial through its
    strip positions. Returns [n_windows], 1 where flux is conserved."""
    y, frame, star = np.asarray(y, float), np.asarray(frame, float), np.asarray(star, float)
    x = np.broadcast_to(np.asarray(x, float), y.shape)
    row, column = (
        np.arange(len(star)),
        np.clip(np.round(np.nan_to_num(star)), 0, y.shape[1] - 1).astype(int),
    )
    on = np.isfinite(y[row, column] + star)
    path = np.polynomial.Polynomial.fit(y[row, column][on], (x[row, column] + star - column)[on], 5)
    detector_row = np.arange(frame.shape[0], dtype=float)

    def slit_window(distance):
        a = np.clip((np.abs(distance) - SLIT_FLAT) / (SLIT_EDGE - SLIT_FLAT), 0, 1)
        return 0.5 * (1 + np.cos(np.pi * a))

    per_row = np.nansum(
        frame * slit_window(np.arange(frame.shape[1]) - path(detector_row)[:, None]), axis=1
    )
    light = np.asarray(strip, float) * pixel_area(x, y) * slit_window(x - path(y))
    use = np.isfinite(light) & (light != 0)
    order = np.argsort(y[use])
    at, light = y[use][order], light[use][order]
    ratio = []
    for centre in np.arange(100.0, frame.shape[0] - 100.0, 4.0):
        near = slice(*np.searchsorted(at, [centre - 6 * SIGMA, centre + 6 * SIGMA]))
        in_strip = np.sum(light[near] * np.exp(-0.5 * ((at[near] - centre) / SIGMA) ** 2))
        ratio.append(
            in_strip / np.sum(per_row * np.exp(-0.5 * ((detector_row - centre) / SIGMA) ** 2))
        )
    return np.array(ratio)


def periodic_term(ratio):
    """Amplitude of the largest sinusoid in `ratio` after a cubic trend is taken out (Hann window; the
    three lowest frequencies are left out)."""
    n = np.arange(ratio.size)
    rest = ratio - np.polyval(np.polyfit(n, ratio, 3), n)
    return float(np.max(np.abs(np.fft.rfft(rest * np.hanning(n.size)))[3:]) / (n.size / 4))


def flux(
    strip_a,
    frame_a,
    star_a,
    strip_b,
    frame_b,
    star_b,
    x,
    y,
    *,
    mean_pass=1e-4,
    mean_fail=1e-3,
    rms_pass=3e-4,
    rms_fail=1e-3,
    periodic_pass=2e-4,
    periodic_fail=5e-4,
    ab_pass=5e-5,
    ab_fail=1e-4,
) -> Result:
    """s6-flux: does rectification keep the flux of the star, equally in both nods?

    R is the flux of the stellar image in the v2 strip (strip times pixel area) over the flux in the
    same windows of the detector image that went into the step. R = 1 everywhere is a perfect step.

    strip_a, frame_a, star_a  the A frame: [n_rows, n_cols] v2 strip, [n_det_rows, n_det_cols] detector
                              image that went in, bad pixels filled, [n_rows] strip column of the star
    strip_b, frame_b, star_b  the same for the B frame
    x, y                      the map, one for both frames

    Lines, fractions: mean R off 1 by 1e-4 / 1e-3 (pass / fail; the pass line is 3e-4 for a declared
    linear kernel); rms of R along the order 3e-4 / 1e-3 (np.inf to fail for a linear kernel, which reaches
    1.8e-3 in water bands); largest periodic term 2e-4 / 5e-4; mean R of A minus B 5e-5 / 1e-4.
    A failure means a strip that already carries the pixel area or misses it (R = 0.45 or 2.2 in
    HIRES), kernel weights that do not sum to one, a wrong sign on one nod, a flux scale that differs
    between the nods, or a strip that ends within 8 px of the star."""
    r_a, r_b = (
        flux_ratio(strip_a, frame_a, star_a, x, y),
        flux_ratio(strip_b, frame_b, star_b, x, y),
    )
    value = {
        "mean_a_minus_1": np.mean(r_a) - 1,
        "mean_b_minus_1": np.mean(r_b) - 1,
        "a_minus_b": np.mean(r_a) - np.mean(r_b),
        "rms": max(np.std(r_a), np.std(r_b)),
        "periodic": max(periodic_term(r_a), periodic_term(r_b)),
    }
    verdict = worst(
        grade(value["mean_a_minus_1"], mean_pass, mean_fail),
        grade(value["mean_b_minus_1"], mean_pass, mean_fail),
        grade(value["rms"], rms_pass, rms_fail),
        grade(value["periodic"], periodic_pass, periodic_fail),
        grade(value["a_minus_b"], ab_pass, ab_fail),
    )
    lines = {
        "mean_pass": mean_pass,
        "mean_fail": mean_fail,
        "rms_pass": rms_pass,
        "rms_fail": rms_fail,
        "periodic_pass": periodic_pass,
        "periodic_fail": periodic_fail,
        "ab_pass": ab_pass,
        "ab_fail": ab_fail,
    }
    return Result(
        "s6-flux", verdict, value, lines, "R = flux in the strip over flux on the detector"
    )


# ---------------------------------------------------------------- 4. s6-variance


def block_sum(a, rows, cols):
    """Sums of `a` over blocks of rows x cols pixels of its last two axes (ragged ends dropped)."""
    n, m = a.shape[-2] // rows, a.shape[-1] // cols
    return (
        a[..., : n * rows, : m * cols].reshape((*a.shape[:-2], n, rows, m, cols)).sum(axis=(-3, -1))
    )


def cells(a, rows):
    """Sums of `a` over cells of `rows` rows by 8 columns (last two axes), one every half cell, so that
    every sky line and every star has the edge of a cell close by."""
    half = block_sum(a, rows // 2, 4)
    return half[..., :-1, :-1] + half[..., 1:, :-1] + half[..., :-1, 1:] + half[..., 1:, 1:]


def judge(measured, passes, fails):
    """Verdict on measured / expected, [n_real] or [n_real, n_cells], from how far its mean over the realisations
    is from 1 in the worst cell. The fail line is never less than 5 times the scatter of that mean (in the cell
    that scatters most), so that chance cannot fail a right map."""
    off = np.max(np.abs(measured.mean(axis=0) - 1))
    scatter = np.max(measured.std(axis=0, ddof=1)) / np.sqrt(len(measured))
    return grade(off, passes, np.maximum(fails, 5 * scatter))


def variance(
    noise,
    var,
    lag1,
    *,
    cell_rows=16,
    ratio_pass=0.02,
    ratio_fail=0.05,
    cell_pass=0.03,
    cell_fail=0.10,
    sum_pass=0.03,
    sum_fail=0.05,
) -> Result:
    """s6-variance: does v2's variance map describe the noise that comes out of the step?

    Random frames with a known input variance go through v2's rectification. The mean square of what
    comes out is divided by v2's variance map: over the whole region; in cells of about 8 by 8 detector
    pixels; for sums of 13 neighbouring columns (the columns of a strip must be independent); and for
    sums of two neighbouring rows, where v2's lag-1 correlation enters. Use it twice: with white input,
    and with the variance of a real undifferenced frame (|frame| / gain + read noise squared) in a region
    that holds the star and a bright sky line, the only case that sees a displaced variance map.

    noise   [n_real, n_rows, n_cols] strips of the noise alone, region of interest only
    var     [n_rows, n_cols] v2's variance map for that input
    lag1    correlation of a pixel with the one a row further on, a number or [n_rows] (v2's corr[0]);
            NaN on a row leaves it out (where a strip that follows the trace steps by a column).
            For lag 2 give every second row: variance(noise[:, ::2], var[::2], corr[1][::2])
    cell_rows  height of a cell in output rows: 16, or 8 for a WIDE strip on WARP's rows

    Lines, fractions off 1: whole region 0.02 / 0.05 (pass / fail); worst cell 0.03 / 0.10; sums of
    columns and of rows 0.03 / 0.05. Use 1000 realisations or more: one cell scatters by 0.2 to 0.35 / sqrt(n_real),
    and the worst cell of a right map is then off by 0.02 to 0.03. With few realisations any map, right or
    displaced, ends in "warn" (`judge`): not decidable. If the worst cell lands between the lines, take four
    times as many: chance halves, an error stays.
    A failure means variance carried with the kernel weights instead of their squares, a displaced map,
    or rows or columns wrongly taken as independent."""
    noise, var = np.asarray(noise, float), np.asarray(var, float)
    use = (
        np.isfinite(noise).all(axis=0) & np.isfinite(var) & (noise.any(axis=0) | (var != 0))
    )  # 0 +- 0: masked
    noise, var = np.where(use, noise, 0.0), np.where(use, var, 0.0)
    lag1 = np.broadcast_to(np.asarray(lag1, float), len(var))[:-1, None]
    pair_var = var[1:] + var[:-1] + 2 * lag1 * np.sqrt(np.maximum(var[1:] * var[:-1], 0))
    pair = np.where(np.isfinite(pair_var), noise[:, 1:] + noise[:, :-1], 0.0)
    full = (
        cells(use.astype(float), cell_rows) >= 4 * cell_rows
    )  # at least half of the cell is there
    # measured over expected, one number per realisation (and cell), 1 on average
    ratio = np.sum(noise**2, axis=(1, 2)) / np.sum(var)
    cell = np.full((len(noise), 1), np.nan)
    if full.any():
        cell = cells(noise**2, cell_rows)[:, full] / cells(var, cell_rows)[full]
    column_sum = np.sum(block_sum(noise, 1, 13) ** 2, axis=(1, 2)) / np.sum(block_sum(var, 1, 13))
    row_sum = np.sum(pair**2, axis=(1, 2)) / np.nansum(pair_var)
    verdict = worst(
        judge(ratio, ratio_pass, ratio_fail),
        judge(cell, cell_pass, cell_fail),
        judge(column_sum, sum_pass, sum_fail),
        judge(row_sum, sum_pass, sum_fail),
    )
    here, next_row = noise[:, :-1], noise[:, 1:]
    value = {
        "ratio": np.mean(ratio),
        "cell_off": np.max(np.abs(cell.mean(axis=0) - 1)),
        "column_sum": np.mean(column_sum),
        "row_sum": np.mean(row_sum),
        "lag1": np.sum(here * next_row) / np.sqrt(np.sum(here**2) * np.sum(next_row**2)),
        "n_real": len(noise),
    }
    lines = {
        "ratio_pass": ratio_pass,
        "ratio_fail": ratio_fail,
        "cell_pass": cell_pass,
        "cell_fail": cell_fail,
        "sum_pass": sum_pass,
        "sum_fail": sum_fail,
    }
    return Result(
        "s6-variance",
        verdict,
        value,
        lines,
        "measured variance over v2's; cell_off is the worst cell",
    )


# ---------------------------------------------------------------- 5. s6-heI


def hei_frames(
    v2, ref, nod, *, bin_pass=2.5e-4, bin_fail=5e-4, mean_pass=1e-4, mean_fail=2e-4
) -> Result:
    """s6-heI: does v2 over the reference change from frame to frame at the He I line?

    The box spectrum of every v2 strip is divided by that of the reference strip of the same detector
    image, in bins of 32 rows (1.1 A) and over the whole window. A constant ratio divides out of a
    transit and is divided out here; one that changes between frames, or with the nod, does not. Given
    for A frames and for B frames: the largest minus the smallest ratio of any bin; and the A mean against
    the B mean. As in `shift1d`, v2 must use the map of WARP's fitted surface.

    v2, ref  [n_frames, n_rows] `box_spectrum` in ADU, cut by the caller to the He I window (HIRES-Y
             order 163: rows whose trace crosses detector rows 1045 to 1130, moved by the star's velocity).
             Set the rows where a cosmic ray crosses the star to NaN: a kernel smears them into the next bin
    nod      [n_frames] "A" or "B"; both are needed

    Lines, fractions: any bin 2.5e-4 / 5e-4 (pass / fail), whole window 1e-4 / 2e-4. They hold for 3e4 counts
    per row and more; the change of a fainter frame is first divided by sqrt(7e4 / counts), except in A against B
    when each nod has 10 frames or more, where the noise averages out. Frames under 1000 counts are left out.
    With one nod only the answer is "warn": not decidable. Not for a linear kernel, which smears a line on a
    bin edge across it (5e-4 on a bright star).
    A failure means an error that is not the same in every frame: a map, trace or flux factor that
    depends on the nod, or a kernel that turns guiding jitter into changes of a line core."""
    v2, ref, nod = np.asarray(v2, float), np.asarray(ref, float), np.asarray(nod)
    v2, ref = np.where(np.isfinite(ref), v2, np.nan), np.where(np.isfinite(v2), ref, np.nan)
    counts = np.nanmedian(ref, axis=1)
    keep = counts >= 1e3
    v2, ref, nod, counts = v2[keep], ref[keep], nod[keep], counts[keep]
    lines = {
        "bin_pass": bin_pass,
        "bin_fail": bin_fail,
        "mean_pass": mean_pass,
        "mean_fail": mean_fail,
    }
    if not {"A", "B"} <= set(nod.tolist()):
        note = "not decidable: needs both nods with 1000 counts per row"
        return Result("s6-heI", "warn", {"n_frames": len(nod)}, lines, note)
    allowed = np.where(counts < 3e4, np.sqrt(7e4 / counts), 1.0)[
        :, None
    ]  # how much more a faint frame may change
    enough = min(np.sum(nod == "A"), np.sum(nod == "B")) >= 10
    value, verdicts = {}, []
    for name, ratio in (
        ("bin", bin_mean(v2, 32) / bin_mean(ref, 32)),
        ("mean", (np.nanmean(v2, axis=1) / np.nanmean(ref, axis=1))[:, None]),
    ):
        full = ratio / np.nanmean(ratio, axis=0) - 1  # [n_frames, n_bins]
        change = full / allowed
        a, b = change[nod == "A"], change[nod == "B"]
        mean_a, mean_b = (np.nanmean((full if enough else change)[nod == k], axis=0) for k in "AB")
        found = {
            f"{name}_a": np.max(np.nanmax(a, axis=0) - np.nanmin(a, axis=0)),
            f"{name}_b": np.max(np.nanmax(b, axis=0) - np.nanmin(b, axis=0)),
            f"{name}_ab": np.max(np.abs(mean_a - mean_b)),
        }
        verdicts += [grade(v, lines[f"{name}_pass"], lines[f"{name}_fail"]) for v in found.values()]
        value.update(found)
    value.update(faintest=np.min(counts), n_frames=len(nod))
    return Result(
        "s6-heI",
        worst(*verdicts),
        value,
        lines,
        "change of v2 / reference within A, within B, A against B",
    )


# ---------------------------------------------------------------- 6. s6-impulse and s6-edges


def impulse(
    change, flagged, *, leak_pass=1e-3, leak_fail=1e-3, reach_pass=34, reach_fail=34
) -> Result:
    """s6-impulse: is every strip pixel that a flagged detector pixel moves flagged as well?

    One detector pixel on the star's path, at the He I row, is flagged and given a large value; the
    frame goes through v2 with and without it.

    change   [n_rows, n_cols] (strip with the value - strip without it) / planted value
    flagged  [n_rows, n_cols] True where v2 flags the strip pixel

    Lines: the largest |change| in an unflagged pixel 1e-3 (pass and fail); the number of output rows
    that move by more than 1e-4: 34 (pass and fail; WIDE["impulse"] for WIDE). A correct cubic spline
    moves 25 to 30 rows around He I and up to 33 elsewhere in the order.
    A failure means the mask goes through the step without growing by the reach of the kernel, so a bad
    pixel rings into rows that look good; or an unflagged pixel holds no number (leak = NaN); or the kernel
    reaches too far. If nothing moves by more than 1e-3 the answer is "warn": the planted pixel missed the
    strip, or the step leaves flagged pixels out. Flags on pixels that do not move cost data but
    do not fail; n_idle_flags counts them in the rows that move."""
    change, flagged = np.abs(np.asarray(change, float)), np.asarray(flagged, bool)
    moved = change > 1e-4
    rows = moved.any(axis=1)
    value = {
        "leak": float(np.max(change, where=~flagged, initial=0.0)),
        "n_unflagged": int(np.sum(~flagged & ~(change <= leak_fail))),
        "reach_rows": int(rows.sum()),
        "largest": float(np.max(np.nan_to_num(change))),
        "n_idle_flags": int(np.sum((flagged & ~moved)[rows])),
    }
    verdict = worst(
        grade(value["leak"], leak_pass, leak_fail),
        grade(value["reach_rows"], reach_pass, reach_fail),
        "pass" if value["largest"] > 1e-3 else "warn",
    )
    lines = {
        "leak_pass": leak_pass,
        "leak_fail": leak_fail,
        "reach_pass": reach_pass,
        "reach_fail": reach_fail,
    }
    return Result(
        "s6-impulse",
        verdict,
        value,
        lines,
        "leak: largest change in an unflagged pixel, per unit planted value",
    )


def edges(change, flagged, y, *, leak_pass=1e-7, leak_fail=1e-5) -> Result:
    """s6-edges: are the strip pixels that lie off the detector, or feel its edge, all flagged?

    Detector rows 1-2 and 2047-2048 are flagged and given a large value; the frame goes through v2 with
    and without it.

    change   [n_rows, n_cols] (strip with the value - strip without it) / planted value
    flagged  [n_rows, n_cols] True where v2 flags the strip pixel
    y        [n_rows, n_cols] detector row of every strip pixel, 0-based (NaN counts as off the detector)

    Lines: the largest |change| in an unflagged pixel 1e-7 / 1e-5 (pass / fail); no unflagged pixel off
    the detector. A failure means the last detector row is copied outward as if it were data, the flag is
    not grown by the reach of the kernel (12 rows from the nearest planted row for a cubic spline, 2 for
    Keys, 1 for linear), or an unflagged pixel holds no number (leak = NaN)."""
    change, flagged, y = (
        np.abs(np.asarray(change, float)),
        np.asarray(flagged, bool),
        np.asarray(y, float),
    )
    off_detector = ~((y >= 0) & (y <= 2047))
    value = {
        "leak": float(np.max(change, where=~flagged, initial=0.0)),
        "n_off_detector_unflagged": int(np.sum(off_detector & ~flagged)),
    }
    verdict = worst(
        grade(value["leak"], leak_pass, leak_fail),
        "fail" if value["n_off_detector_unflagged"] else "pass",
    )
    return Result(
        "s6-edges",
        verdict,
        value,
        {"leak_pass": leak_pass, "leak_fail": leak_fail},
        "leak: largest change in an unflagged pixel, per unit planted value",
    )
