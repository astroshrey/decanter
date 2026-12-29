"""Checks for step nine, wavelength calibration (s9), and step ten, order trimming (s10).

Step nine gives every frame its wavelengths. The checks look at where lines of known position end
up: telluric H2O lines in the star, OH lines in the sky, and the star's own lines.

Shared conventions
    velocity, shift   m/s, (measured wavelength / true wavelength - 1) * c: positive means the
                      line sits redder than it should
    zero point        the velocity common to all lines of one frame
    nod               [n_frames] "A" or "B"
    Frames are in time order everywhere, and NaN is a missing sample: v2 writes 0 where its mask
    is set, so turn those samples into NaN first.
    Leave out the frames that lost the star. A frame without a value could also be one whose
    wavelengths are so wrong that no line was found, so it turns a "pass" into a "warn".

From spectra to the numbers the checks take, `frames` being (wave, flux) of one order per frame:
    v = np.array([s9.line_velocities(w, f, s9.MASTER_H2O[163])[0] for w, f in frames]).T
    v = np.concatenate([...])                    # stack the rows of all orders of MASTER_H2O
    offset, zero = s9.frame_zero_points(v)
    print(s9.zero_point_series(zero, s9.zero_point_error(v), nod))
The star's own lines (star_line_shifts, for stellar_vs_barycentric) are read from the rows as they are.
The checks that compare spectra (nod_wave, and stellar_shifts behind nod_per_order) need one even
grid of about 1 km/s per sample:
    grid = np.arange(10786, 10866, 0.0346)
    flux = np.array([s9.to_grid(grid, w, f) for w, f in frames])
    print(s9.nod_wave(grid, flux, nod))
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit
from scipy.stats import theilslopes

from .core import (
    C_KMS,
    HE_LINE,
    Result,
    fill,
    grade,
    highpass,
    nod_pairs,
    quiet,
    robust_sd,
    subpixel_shift,
    worst,
)

GRATING = 1.7648e6  # A, order number times the middle wavelength of the order, HIRES-Y and HIRES-J

# The frozen master list: 79 telluric H2O lines of HIRES-Y, order -> vacuum wavelength in A at an
# effective pressure of 0.60 atm (HITRAN position plus pressure shift). Made once by applying the
# selection of wavelength/m3_summary.py to the v1.1.1 spectra of two nights: lines usable on both
# nights, plus every line of order 163 usable on one of them.
MASTER_H2O = {
    159: (
        11057.7750,
        11059.4122,
        11062.3340,
        11065.3803,
        11073.8409,
        11077.6507,
        11091.5194,
        11093.7092,
        11095.3600,
        11097.7667,
        11098.7123,
        11100.5629,
        11101.9892,
        11123.7309,
        11126.3367,
    ),
    160: (
        10987.3217,
        10991.2968,
        10999.4731,
        11021.2636,
        11025.8178,
        11035.4448,
        11057.7750,
        11059.4122,
        11062.3340,
    ),
    161: (10928.3921, 10938.1551, 10949.3396, 10957.5797, 10959.0951, 10977.2281, 10991.2968),
    162: (10860.2870, 10871.0675, 10872.1792, 10906.6836),
    163: (10806.6332, 10813.7477, 10835.0770, 10836.9526, 10841.0065, 10846.1669, 10860.2870),
    179: (9827.4763, 9828.2156, 9829.1015, 9845.2967, 9846.6806, 9872.9833),
    180: (
        9771.3195,
        9779.4991,
        9797.9747,
        9802.1609,
        9804.3863,
        9805.9331,
        9814.9361,
        9827.4763,
        9828.2156,
        9829.1015,
    ),
    181: (9737.6760, 9740.5381, 9768.1751, 9771.3195, 9779.4991),
    182: (9672.6273, 9684.3834, 9689.0436),
    183: (
        9616.6827,
        9627.1419,
        9630.7531,
        9652.1358,
        9652.8858,
        9654.5801,
        9655.4883,
        9657.3114,
        9662.3819,
        9672.6273,
    ),
    184: (9584.4244, 9586.2192, 9600.6120),
}
HE_ORDER_OH = (
    (10834.23686, 10834.33384),
    (10844.51051, 10844.86811),
)  # the two OH doublets of order 163 in the sky


# ---------------------------------------------------------------- helpers: from spectra to velocities


def line_velocities(wave, flux, lines, *, emission=False, half_width=14.0):
    """Velocity of each line in ONE spectrum, and its error, in m/s [n_lines] each.

    A straight continuum with one Gaussian (one per component for a doublet) is fitted within
    +-`half_width` km/s of every line: the fit of wavelength/m3_lines.py.

    wave   [n_pix] A, vacuum; any monotonic array: uneven steps and falling order are fine
    flux   [n_pix] any unit
    lines  true wavelengths in A, one number per line, or a tuple of components of equal strength
    emission  False for absorption lines in the star, True for sky lines

    NaN where there is no trustworthy fit: fewer than 12 samples in the window, or fewer than 8
    where they lie more than 2.1 km/s apart, as in the blue half of v2's HIRES orders; an error above
    400 m/s with samples 1 km/s apart (WARP's), and above 400 m/s times the root of the spacing with
    wider ones, because the fit takes WARP's two samples of a pixel for two measurements and states
    an error that is too small; a width outside 1.0 to 3.8 km/s (sigma), or a line more than 6 km/s from its start,
    the strongest sample within 5 km/s of the true position. In WIDE every line comes back NaN:
    its sigma of about 4.6 km/s is above 3.8, and the window holds only 6 samples. A line blended
    with the star's own can be off by 50 m/s or more, so use medians over many lines."""
    wave, flux = np.asarray(wave, float), np.asarray(flux, float)
    out = np.full((2, len(lines)), np.nan)
    for k, line in enumerate(lines):
        parts = np.atleast_1d(line)
        split = (parts / parts.mean() - 1) * C_KMS
        x = (wave / parts.mean() - 1) * C_KMS
        use = (np.abs(x) < half_width + np.ptp(split) / 2) & np.isfinite(flux)
        x, y = x[use], flux[use]
        near = np.abs(x - split[0]) < 5
        apart = np.median(np.abs(np.diff(x))) if x.size > 1 else 0.0
        if x.size < (8 if apart > 2.1 else 12) or not near.any() or not y.any():
            continue
        y = y / np.abs(y).max()  # so that the unit of the flux does not matter

        def shape(x, level, slope, height, v, width, split=split):
            profile = sum(np.exp(-0.5 * ((x - v - s) / width) ** 2) for s in split)
            return (
                level + slope * x + height * profile
                if emission
                else (level + slope * x) * (1 - height * profile)
            )

        v0 = x[near][np.argmax(y[near] if emission else -y[near])] - split[0]
        level = np.percentile(y, 10 if emission else 90)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                height = np.ptp(y) if emission else 1 - y.min() / level
                p, cov = curve_fit(shape, x, y, [level, 0.0, height, v0, 2.3], maxfev=400)
        except (RuntimeError, ValueError):  # no convergence, or a spectrum without light
            continue
        error = np.sqrt(cov[3, 3])
        limit = 0.4 * np.sqrt(max(apart, 1.0))
        if error < limit and 1.0 < abs(p[4]) < 3.8 and p[2] > 0 and abs(p[3] - v0) < 6:
            out[:, k] = 1e3 * p[3], 1e3 * error
    return out


def frame_zero_points(velocity):
    """Split velocity [n_lines, n_frames] into offset [n_lines] + zero [n_frames] by alternating
    medians. The median offset is 0, so `zero` holds the zero point of every frame. A frame with
    fewer than half the usual number of lines (star lost) gets no zero point (NaN)."""
    velocity = np.asarray(velocity, float)
    n = np.isfinite(velocity).sum(axis=0)
    velocity = np.where(n < 0.5 * np.median(n), np.nan, velocity)
    with quiet():  # lines or frames without any value
        zero = np.nanmedian(velocity, axis=0)
        for _ in range(5):
            offset = np.nanmedian(velocity - zero, axis=1)
            zero = np.nanmedian(velocity - offset[:, None], axis=0)
        level = np.nanmedian(offset)
    return offset - level, zero + level


def night_zero_point(velocity):
    """(median, scatter) over the frames of their zero points in m/s; NaN when no line is given."""
    zero = frame_zero_points(velocity)[1]
    zero = zero[np.isfinite(zero)]
    return (
        (float(np.median(zero)), float(np.std(zero))) if zero.size else (float("nan"), float("nan"))
    )


def zero_point_error(velocity):
    """Error of one frame's zero point in m/s, from the zero points of every second line against
    those of the other lines (sort the lines by wavelength first)."""
    velocity = np.asarray(velocity, float)
    return robust_sd(frame_zero_points(velocity[::2])[1] - frame_zero_points(velocity[1::2])[1]) / 2


def to_grid(grid, wave, flux):
    """One spectrum on another wavelength grid (cubic spline, NaN outside). `wave` may be uneven
    and may fall with the index."""
    wave, flux = np.asarray(wave, float), np.asarray(flux, float)
    good = np.isfinite(wave) & np.isfinite(flux)
    if good.sum() < 4:
        return np.full(np.shape(grid), np.nan)
    rising = np.argsort(wave[good])
    return CubicSpline(wave[good][rising], flux[good][rising], extrapolate=False)(grid)


def flat(flux):
    """Each spectrum [n_frames, n_pix] divided by its running median over 201 samples. Missing
    samples are bridged first. A frame comes back NaN when more than half of it is missing, or
    when its flux is below 0.3 of the night's median (star lost)."""
    flux = np.asarray(flux, float)
    out = np.full(flux.shape, np.nan)
    with quiet():  # a frame without any value
        level = np.nanmedian(flux, axis=1)
        bright = level > 0.3 * np.nanmedian(level)
    for i in np.where(bright & (np.isfinite(flux).mean(axis=1) > 0.5))[0]:
        out[i] = highpass(fill(flux[i]), 201)
    return out


def away_from(wave, lines, width=15.0):
    """True for every sample more than `width` km/s from all `lines` (A)."""
    keep = np.ones(np.shape(wave), bool)
    for line in lines:
        keep &= np.abs(np.asarray(wave) / line - 1) * C_KMS > width
    return keep


def stellar_shifts(wave, flux, use):
    """Shift of the star's lines in every frame against the night's own median spectrum, in m/s
    [n_frames]: the cross-correlation behind check 5. Each frame is fitted with
    a * template(moved by v) + b, and the template is rebuilt from the moved frames.

    Good for differences between frames next to each other, not for a drift through the night: the
    pattern that stays on the detector rows is in the median spectrum too and holds the frames back.
    For a drift use star_line_shifts.

    wave  [n_pix] A, one rising grid for all frames (use to_grid), about 1 km/s per sample
    flux  [n_frames, n_pix] any unit
    use   [n_pix] True where only the star has lines: tellurics, sky lines, He I and about 150
          samples at each end left out (use away_from). Take the tellurics from a full model of the
          atmosphere: a line left in, such as H2O 10802.55 A, which v1.1.1's table does not hold,
          pulls the shift of its order by hundreds of m/s as the airmass changes

    NaN for a frame that lost the star, and for a star without sharp lines, whose median spectrum
    varies by less than 1 % rms: there the fit follows the detector pattern, which moves with the
    applied drift."""
    x = C_KMS * np.log(np.asarray(wave, float))
    y = flat(flux)
    frames = np.where(np.isfinite(y).all(axis=1))[0]
    shift = np.full(len(y), np.nan)
    if frames.size:
        use = use & (
            np.isfinite(flux)[frames].mean(axis=0) > 0.5
        )  # the grid may reach beyond the data
    if frames.size == 0 or not use.any() or np.std(np.median(y[frames], axis=0)[use]) < 0.01:
        return shift
    shift[frames] = 0
    splines = {i: CubicSpline(x, y[i]) for i in frames}
    for _ in range(4):
        template = CubicSpline(x, np.median([splines[i](x + shift[i]) for i in frames], axis=0))
        for i in frames:
            at = x[use] - shift[i]
            columns = np.stack([template(at), np.ones(at.size), -template(at, 1)], axis=1)
            a, _, step = np.linalg.lstsq(columns, y[i][use], rcond=None)[0]
            shift[i] += step / a
    return 1e3 * shift


def star_line_shifts(orders, berv, *, least=0.03):
    """The star's lines one by one: shift [n_lines, n_frames] in m/s, NaN where a frame does not show
    the line, and depth [n_lines].

    orders  one (wave, flux, use) per order, every order in which the star has lines:
            wave [n_frames, n_pix] A, uneven or falling is fine, and one sample for each detector
            row is enough; flux [n_frames, n_pix] any unit, NaN on bad samples; use, a function of
            wavelength that is True where only the star has lines: no air line deeper than 0.5 %
            within 15 km/s (20 in WIDE) in a model of the atmosphere, no airglow, no He I
    berv    [n_frames] m/s, barycentric correction at mid exposure
    least   shallowest line that is used

    The night's median spectrum in the star's frame tells where the lines are and how wide, and is
    used for nothing else. The shift of a line is a fit of level, slope and a Gaussian of that width.
    The pattern on the detector rows pushes one line one way and the next one the other way."""
    berv = np.asarray(berv, float)
    follow = -(berv - np.median(berv)) / 1e3  # where a star that keeps still would show, km/s
    shifts, depths = [], []
    for wave, flux, use in orders:
        x, flux = C_KMS * np.log(np.asarray(wave, float)), np.asarray(flux, float)
        with quiet():
            level = np.nanmedian(flux, axis=1)
            seen = (level > 0.3 * np.nanmedian(level)) & (np.isfinite(flux).mean(axis=1) > 0.5)
        if seen.sum() < 3:
            continue
        flux = flux / np.where(level > 0, level, np.nan)[:, None]
        for centre, width, depth in _find_lines(x, flux, seen, follow, use, least):
            v, found = _fit_line(x - centre, flux, width, follow)
            v[~(found > 0.3 * depth) | ~(np.abs(v - follow) < 3)] = np.nan
            shifts.append(1e3 * v)
            depths.append(depth)
    return np.array(shifts).reshape(-1, berv.size), np.array(depths)


def _find_lines(x, flux, seen, follow, use, least):
    """(centre, width, depth) of the dips in the median spectrum: C ln(A) and sigma in km/s."""
    grid = np.arange(x[seen].min() + 60, x[seen].max() - 60, 0.5)
    with quiet():  # where no frame has a sample
        y = np.nanmedian(
            [to_grid(grid, x[i] - follow[i], flux[i]) for i in np.where(seen)[0]], axis=0
        )
    free, half = use(np.exp(grid / C_KMS)), 24  # 12 km/s
    lines = []
    for i in np.where((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:]) & free[1:-1])[0] + 1:
        if not half <= i < y.size - half:
            continue
        near = y[i - half : i + half + 1]
        side = min(near[:half].max(), near[half + 1 :].max())
        depth = 1 - y[i] / side
        above = near >= side * (1 - depth / 2)  # the ends of the dip at half its depth
        left, right = np.where(above[:half])[0], np.where(above[half + 1 :])[0]
        samples = half + min(right, default=half) - max(left, default=0)
        width = 0.5 * samples / 2.355
        if depth >= least and 1.5 < width < 12:
            lines.append((grid[i], width, depth))
    return lines


def _fit_line(x, y, width, start):
    """Place [n_frames] km/s and depth of one dip in every frame, NaN and 0 where there is no fit.

    The fit takes the samples within 2 widths of the line, and at least 2.5 samples to either side:
    where a sample is a detector row, 2 widths hold only 4 to 5, few for a fit of 4 numbers. Of these
    samples 5 have to be good."""
    near = np.where((np.abs(x - start[:, None]) < 2 * width + 20).any(axis=0))[0]
    x, y = x[:, near[0] : near[-1] + 1], y[:, near[0] : near[-1] + 1]
    step = np.median(np.abs(np.diff(x, axis=1)))
    half = max(2 * width, 2.5 * step)
    good, v = np.isfinite(y), start.copy()
    y = np.where(good, y, 0.0)
    for _ in range(12):
        u = (x - v[:, None]) / width
        dip = np.exp(-(u**2) / 2)
        # a sample at the edge of the window counts by its part inside
        part = good * np.clip((half - width * np.abs(u)) / step + 0.5, 0, 1)
        basis = np.stack([np.ones(x.shape), u, -dip, -dip * u / width], axis=-1)
        normal = np.einsum("fri,fr,frj->fij", basis, part, basis)
        few = (part > 0).sum(axis=1) < 5
        normal[few] = np.eye(4)
        normal += 1e-12 * np.trace(normal, axis1=1, axis2=2)[:, None, None] * np.eye(4)
        c = np.linalg.solve(normal, np.einsum("fri,fr,fr->fi", basis, part, y)[..., None])[..., 0]
        dark = np.where(c[:, 2] > 0, c[:, 2], np.nan)
        move = np.clip(c[:, 3] / dark, -width, width)
        v = np.where(np.isfinite(move), v + move, start)
    return np.where(few, np.nan, v), np.where(few | np.isnan(dark), 0.0, dark / c[:, 0])


def together(rows, floor=40.0):
    """One number per frame from many lines [n_lines, n_frames] that should move alike: each line
    against its own median, weighted by its scatter (at least `floor`), without what lies 4 scatters
    off. Lines missing in 30 % of the frames are left out. -> (series, weight [n_lines, n_frames])"""
    with quiet():
        rows = rows - np.nanmedian(rows, axis=1, keepdims=True)
        sd = 1.4826 * np.nanmedian(np.abs(rows), axis=1, keepdims=True)
    use = np.isfinite(rows) & (np.abs(rows) < 4 * sd)
    use &= np.isfinite(rows).mean(axis=1, keepdims=True) > 0.7
    weight = np.where(use, 1 / (np.where(np.isfinite(sd), sd, 0.0) ** 2 + floor**2), 0.0)
    total = weight.sum(axis=0)
    series = np.sum(weight * np.nan_to_num(rows), axis=0) / np.maximum(total, 1e-30)
    return np.where(total > 0.3 * total.max(initial=1e-30), series, np.nan), weight


# ---------------------------------------------------------------- helpers: statistics of a series


def first_minus_last(series):
    """(scatter about a straight line, mean of the first third minus mean of the last third, its
    standard error) of a series in time order, NaN left out. NaN for fewer than 9 values."""
    y = np.asarray(series, float)
    t = np.arange(y.size, dtype=float)
    t, y = t[np.isfinite(y)], y[np.isfinite(y)]
    if y.size < 9:
        return float("nan"), float("nan"), float("nan")
    scatter = float(np.std(y - np.polyval(np.polyfit(t, y, 1), t)))
    third = y.size // 3
    return (
        scatter,
        float(np.mean(y[:third]) - np.mean(y[-third:])),
        float(scatter * np.sqrt(2 / third)),
    )


def common_trend(rows):
    """(first third minus last third, its error) of several series [n_series, n_frames] that should
    drift alike, such as the lines of one order: the mean over them, and its error from their scatter."""
    trends = [first_minus_last(row)[1] for row in rows]
    if len(trends) < 2:
        return float("nan"), float("nan")
    return float(np.mean(trends)), float(np.std(trends, ddof=1) / np.sqrt(len(trends)))


def a_minus_b(series, nod):
    """A minus B from neighbouring frames of opposite nod, and its standard error. A drift through
    the night cancels, because an ABBA sequence has as many AB as BA neighbours. With fewer than 5
    pairs the error is NaN: their scatter does not tell it.
    series [..., n_frames]"""
    pairs = nod_pairs(series, nod)
    with quiet():  # no pair at all: NaN
        n = np.isfinite(pairs).sum(axis=-1)
        return np.nanmean(pairs, axis=-1), np.nanstd(pairs, axis=-1) / np.sqrt(
            np.where(n < 5, np.nan, n - 1)
        )


def grade_noisy(x, error, passes, fails):
    """core.grade, but a number that is not 3 of its own errors away from zero, or whose error is not
    known (NaN), cannot fail: the data do not decide, so it is a "warn"."""
    verdict = grade(x, passes, fails)
    return "warn" if verdict == "fail" and not abs(x) > 3 * error else verdict


def grade_measured(x, error, passes, fails):
    """core.grade for a number whose error can be as large as its lines are apart: a "pass" also has
    to be 2 errors short of failing, and a "fail" 2 errors beyond passing. Otherwise, or when the
    error is not known (NaN), the data do not decide, and it is a "warn"."""
    verdict = grade(x, passes, fails)
    sure = abs(x) + 2 * error <= fails if verdict == "pass" else abs(x) - 2 * error > passes
    return verdict if sure else "warn"


# ---------------------------------------------------------------- 1. s9-ts


def zero_point_series(
    zero,
    error,
    nod,
    drift=None,
    *,
    sd_pass=45.0,
    sd_fail=100.0,
    noise_factor=2.5,
    trend_pass=45.0,
    trend_fail=90.0,
    ab_pass=30.0,
    ab_fail=60.0,
    slope_pass=0.01,
    slope_fail=0.02,
    frame_pass=150.0,
    frame_fail=300.0,
) -> Result:
    """s9-ts: do the telluric lines stay put through the night?

    The Earth's own lines do not move, so under correct wavelengths the zero point of every
    frame is the same number.

    zero    [n_frames] m/s, telluric zero point of each frame (frame_zero_points), from ONE set of
            lines that v2's solver did not use (two halves solved on each other and then merged
            cancel their errors and look too good). A frame without one (NaN) makes the best
            verdict a "warn"
    error   m/s, error of one zero point, one number (zero_point_error)
    nod     [n_frames] "A" or "B"
    drift   [n_frames] m/s, optional: how far v2 moved the wavelengths of each frame

    Lines, in m/s: scatter about a straight line `sd_pass` 45, `sd_fail` 100 (each raised to
    `noise_factor` 2.5 times `error` if that is larger); the frame farthest from the line
    `frame_pass` 150 (or 4 times `error`), `frame_fail` 300 (or 8 times); first third minus last
    third of the night, and `middle`, the middle third minus the rest: `trend_pass` 45,
    `trend_fail` 90; A minus B of neighbouring frames `ab_pass` 30, `ab_fail` 60. Slope of `zero`
    against `drift`, no unit: `slope_pass` 0.01, `slope_fail` 0.02; what it does is slope times the
    range of the drift, so it passes when that is below `trend_pass` and fails only when it is above
    `trend_fail`. Trend, middle, A minus B and slope fail only when they are also 3 of their own
    errors away from zero.

    A failure means the wavelength scale moves with time, nod or drift: a shift applied with
    the wrong sign or not at all, a solution stuck at a bound, an offset on one nod, a frame that
    was not solved, or an error in the middle of the night, where a transit is."""
    zero, nod = np.asarray(zero, float), np.asarray(nod)
    ok = np.isfinite(zero)
    if ok.sum() < 9:
        return Result(
            "s9-ts",
            "warn" if ok.size < 9 else "fail",
            {"n_frames": int(ok.sum())},
            {},
            "fewer than 9 frames with a zero point",
        )
    error = float(error)
    noise = noise_factor * error
    sd, trend, trend_error = first_minus_last(zero)
    ab, ab_error = (float(v) for v in a_minus_b(zero, nod))
    frame, seen, third = np.where(ok)[0], zero[ok], ok.sum() // 3
    middle = float(seen[third:-third].mean() - np.concatenate([seen[:third], seen[-third:]]).mean())
    middle_error = sd * np.sqrt(1 / (seen.size - 2 * third) + 1 / (2 * third))
    off = np.abs(
        seen - np.polyval(np.polyfit(frame, seen, 1), frame)
    )  # distance of every frame from the straight line
    value = {
        "sd": sd,
        "trend": trend,
        "trend_error": trend_error,
        "a_minus_b": ab,
        "ab_error": ab_error,
        "error": error,
        "middle": middle,
        "largest": float(off.max()),
        "largest_frame": int(frame[off.argmax()]),
        "n_frames": int(ok.sum()),
        "n_missing": int((~ok).sum()),
    }
    verdict = worst(
        "pass" if ok.all() else "warn",
        grade(sd, max(sd_pass, noise), max(sd_fail, noise)),
        grade_noisy(trend, trend_error, trend_pass, trend_fail),
        grade_noisy(ab, ab_error, ab_pass, ab_fail),
        grade_noisy(middle, middle_error, trend_pass, trend_fail),
        grade(value["largest"], max(frame_pass, 4 * error), max(frame_fail, 8 * error)),
    )
    moved = np.full(zero.size, np.nan) if drift is None else np.asarray(drift, float)
    both = ok & np.isfinite(moved)
    if both.sum() > 3 and np.ptp(moved[both]) > 0:
        fit, cov = np.polyfit(moved[both], zero[both], 1, cov=True)
        value.update(
            slope=float(fit[0]),
            slope_error=float(np.sqrt(cov[0, 0])),
            drift_range=float(np.ptp(moved[both])),
        )
        harm = abs(fit[0]) * value["drift_range"]  # m/s
        if abs(fit[0]) > 3 * value["slope_error"] and harm > trend_pass:
            by_slope = grade(fit[0], slope_pass, slope_fail)
            verdict = worst(
                verdict, "warn" if by_slope == "fail" and harm <= trend_fail else by_slope
            )
    lines = {
        "sd_pass": max(sd_pass, noise),
        "sd_fail": max(sd_fail, noise),
        "trend_pass": trend_pass,
        "trend_fail": trend_fail,
        "ab_pass": ab_pass,
        "ab_fail": ab_fail,
        "slope_pass": slope_pass,
        "slope_fail": slope_fail,
        "frame_pass": max(frame_pass, 4 * error),
        "frame_fail": max(frame_fail, 8 * error),
    }
    return Result("s9-ts", verdict, value, lines, "telluric zero point through the night, m/s")


# ---------------------------------------------------------------- 2. s9-abs and s9-he


def zero_point(
    velocity,
    order,
    doublets=None,
    *,
    he_order=163,
    zero_pass=150.0,
    zero_fail=300.0,
    he_pass=400.0,
    he_fail=800.0,
    he_sd_pass=100.0,
    he_sd_fail=150.0,
    count_fail=30,
    found_pass=0.9,
    order_fail=0.5,
    he_count_pass=5,
    he_count_fail=4,
    near=1200.0,
    he_trend_pass=60.0,
    he_trend_fail=120.0,
) -> Result:
    """s9-abs and s9-he: do lines of known wavelength sit where the laboratory says?

    velocity  [n_lines, n_frames] m/s from line_velocities, one row per line of the master list
              (MASTER_H2O), NaN where a line was not found. Measure every row under a solution
              that did not use that line: leave lines out of the solver in turn
    order     [n_lines] echelle order of each row
    doublets  [2, n_frames] m/s, optional: the OH doublets of the He I order (HE_ORDER_OH) in the
              sky spectra, on v2's wavelengths of the sky frames. Leave out sky frames that were cut
              short: with 3 OH lines in place of 90 a solution can be 1 km/s off

    A line is found when it has a value in at least 80 % of the frames and sits within `near`
    1200 m/s of the other lines. Lines, in m/s: night zero point `zero_pass` 150, `zero_fail`
    300; the same for the He I order alone `he_pass` 400, `he_fail` 800; its scatter from frame to
    frame `he_sd_pass` 100, `he_sd_fail` 150, for its H2O lines and for the doublets (for the H2O
    lines each is raised to 2.5 times the error of one frame, which is most of it on a faint
    star); its first third minus last third `he_trend_pass` 60, `he_trend_fail` 120, failing only
    when also 3 errors from zero.
    Counts: fails with fewer than `count_fail` 30 lines found, or fewer than `order_fail` 0.5 of
    the rows of any order, or fewer than `he_count_fail` 4 in the He I order; passes with at least
    `found_pass` 0.9 of all rows, `he_count_pass` 5 in the He I order, and both doublets (faint
    ones, found in fewer than 80 % of the frames, are not graded).

    A failure means the scale is wrong as a whole (vacuum and air swapped, wrong sign of the
    shift), in one order (order number off by one), in many frames, or for the sky. HIRES only:
    WIDE gives no line fits, and HIRES-J needs a list of its own (the He I order is judged only
    when it is among the rows). On a dry night weak lines vanish for every pipeline: pass only the
    rows that the reference spectra of the night show in 80 % of the frames. The error of `he_trend`
    is the scatter between the lines, whose blends with the moving star drift by up to 200 m/s."""
    velocity, order = np.asarray(velocity, float), np.asarray(order)
    offset = frame_zero_points(velocity)[0]
    found = (np.isfinite(velocity).mean(axis=1) >= 0.8) & (np.abs(offset) < near)
    night = night_zero_point(velocity[found])[0]
    per_order = {int(m): float(found[order == m].mean()) for m in np.unique(order)}
    value = {
        "zero": night,
        "found": int(found.sum()),
        "rows": len(order),
        "lowest_order": min(per_order, key=per_order.get),
        "lowest_fraction": min(per_order.values()),
    }
    verdict = worst(
        grade(night, zero_pass, zero_fail),
        "pass" if found.sum() >= count_fail else "fail",
        "pass" if found.mean() >= found_pass else "warn",
        "pass" if value["lowest_fraction"] >= order_fail else "fail",
    )
    if he_order in order:  # HIRES-J has no He I order
        he = velocity[found & (order == he_order)]
        he_zero, he_sd = night_zero_point(he)
        he_trend, he_trend_error = common_trend(he)
        value.update(
            he_found=len(he),
            he_zero=he_zero,
            he_sd=he_sd,
            he_error=zero_point_error(he),
            he_trend=he_trend,
            he_trend_error=he_trend_error,
        )
        noise = 2.5 * np.nan_to_num(value["he_error"])
        verdict = worst(
            verdict,
            grade(len(he), (he_count_pass, np.inf), (he_count_fail, np.inf)),
            grade(he_zero, he_pass, he_fail),
            grade(he_sd, max(he_sd_pass, noise), max(he_sd_fail, noise)),
            grade_noisy(he_trend, he_trend_error, he_trend_pass, he_trend_fail),
        )
    if doublets is not None:
        seen = np.isfinite(doublets).mean(axis=1) >= 0.8
        sky_zero, sky_sd = night_zero_point(doublets)
        value.update(doublets_found=int(seen.sum()), sky_zero=sky_zero, sky_sd=sky_sd)
        sky = (
            worst(grade(sky_zero, he_pass, he_fail), grade(sky_sd, he_sd_pass, he_sd_fail))
            if seen.all()
            else "warn"
        )
        verdict = worst(verdict, sky)
    lines = {
        "zero_pass": zero_pass,
        "zero_fail": zero_fail,
        "he_pass": he_pass,
        "he_fail": he_fail,
        "he_sd_pass": he_sd_pass,
        "he_sd_fail": he_sd_fail,
        "count_fail": count_fail,
        "found_pass": found_pass,
        "order_fail": order_fail,
        "he_count_pass": he_count_pass,
        "he_count_fail": he_count_fail,
        "near": near,
        "he_trend_pass": he_trend_pass,
        "he_trend_fail": he_trend_fail,
    }
    return Result(
        "s9-abs, s9-he", verdict, value, lines, "telluric lines against the laboratory, m/s"
    )


# ---------------------------------------------------------------- 3. s9-nod-wave


def chunk_shifts(wave, a, b, centres, chunk):
    """Velocity of spectrum a minus spectrum b in m/s, in chunks of `chunk` samples about `centres`."""
    kms = C_KMS * np.gradient(np.log(wave))
    cuts = [slice(c - chunk // 2, c + chunk // 2) for c in centres]
    return np.array(
        [
            -1e3 * kms[c] * subpixel_shift(a[s], b[s], smooth=101, edge=12)
            for c, s in zip(centres, cuts, strict=True)
        ]
    )


def sky_nod_wave(
    row,
    a_minus_b,
    error,
    *,
    near_he=None,
    he_pass=60.0,
    he_fail=120.0,
    stretch=300,
    stretch_pass=100.0,
    stretch_fail=200.0,
) -> Result:
    """s9-nod-wave, the judge: do the night's own sky lines give nod A and nod B the same wavelength?

    The sky at the A position is measured in frames whose star is at B, and the other way round
    (calibration/c5_review/sky_lines_ab.py does it line by line on the detector). Lamp lines after the
    rectification map can be graded the same way.

    row        [n_lines] detector row of each line, all orders together
    a_minus_b  [n_lines] m/s, wavelength of the line at slit -18.7 px minus that at +15.3 px
    error      [n_lines] m/s
    near_he    [n_lines] True for the lines to take as "at He I" (order 163, the OH doublet at 10834.3 A);
               None leaves that number out

    Lines, in m/s: the weighted mean of all lines, and that of the lines at He I, `he_pass` 60, `he_fail`
    120; the weighted mean of every stretch of `stretch` 300 detector rows (at least 3 lines; one starts
    every 150 rows) `stretch_pass` 100, `stretch_fail` 200. Each fails only when it is also 3 of its errors
    away from zero.

    A failure means the slit tilt or the line curvature of the rectification map is wrong along the
    order. WARP's map gives a mean of +128 to +229 m/s and up to 660 m/s in a stretch (HIRES-J)."""
    row, x, error = (np.asarray(v, float) for v in (row, a_minus_b, error))
    ok = np.isfinite(x) & np.isfinite(error)
    row, x, weight = row[ok], x[ok], 1 / (error[ok] ** 2 + 25.0**2)  # 25 m/s: line lists, pixels
    if x.size < 5:
        return Result(
            "s9-nod-wave",
            "warn",
            {"n_lines": int(x.size)},
            {},
            "fewer than 5 sky lines: not decided",
        )

    def mean(which):
        return float(np.sum((weight * x)[which]) / np.sum(weight[which])), float(
            np.sum(weight[which]) ** -0.5
        )

    everything = mean(np.ones(x.size, bool))
    value = {"mean": everything[0], "mean_error": everything[1], "n_lines": int(x.size)}
    verdicts = [grade_noisy(*everything, he_pass, he_fail)]
    parts = {
        int(low + stretch / 2): mean(inside)
        for low in np.arange(row.min(), row.max(), stretch / 2)
        for inside in [(row >= low) & (row < low + stretch)]
        if inside.sum() >= 3
    }
    if parts:
        far = max(
            parts, key=lambda k: abs(parts[k][0]) - 3 * parts[k][1]
        )  # the largest beyond its noise
        value.update(farthest=parts[far][0], farthest_error=parts[far][1], farthest_row=far)
        verdicts += [grade_noisy(v, e, stretch_pass, stretch_fail) for v, e in parts.values()]
    else:
        verdicts.append("warn")
    if near_he is not None and np.any(np.asarray(near_he)[ok]):
        value["at_he"], value["at_he_error"] = mean(np.asarray(near_he, bool)[ok])
        verdicts.append(grade_noisy(value["at_he"], value["at_he_error"], he_pass, he_fail))
    lines = {
        "he_pass": he_pass,
        "he_fail": he_fail,
        "stretch_pass": stretch_pass,
        "stretch_fail": stretch_fail,
    }
    return Result("s9-nod-wave", worst(*verdicts), value, lines, "sky lines, A minus B, m/s")


def nod_wave(
    wave,
    flux,
    nod,
    *,
    chunk=240,
    sd_pass=80.0,
    noise_factor=1.5,
    he_pass=80.0,
    sd_fail=110.0,
    he_fail=120.0,
) -> Result:
    """s9-nod-wave, beside the sky: the same on the star. Do the calibrated spectra of nod A and nod B
    agree everywhere along one order?

    The mean A spectrum is compared with the mean B spectrum in chunks along the order; each
    chunk gives one shift (core.subpixel_shift). The same is done for the two halves of the
    night, which tells the noise of one position.

    wave   [n_pix] A, one grid for all frames (use to_grid), about 1 km/s per sample
    flux   [n_frames, n_pix] calibrated spectra of one order, any unit
    nod    [n_frames] "A" or "B"
    chunk  samples per position; positions are half a chunk (4 A in HIRES) apart

    Lines, in m/s: scatter along the order of the smooth part, a polynomial of degree 6 through the
    positions, `sd_pass` 80 (or `noise_factor` 1.5 times its own noise), `sd_fail` 110; the value at He I
    `he_pass` 80, `he_fail` 120, failing only when also 3 times the noise of one position. A star without
    sharp lines (noise above the fail line) cannot fail on the scatter but may pass, so its pass
    says little.

    A failure means the slit tilt is wrong along the order, so A and B frames disagree by a
    smooth wave that every per-order mean misses. WARP's map gives 119 to 180, v2's 14 to 80. The star
    cannot judge a map more finely than that: the pixels under the two nods differ in response by about
    0.5 % per row, which moves single positions by 60 m/s and repeats in both halves of the night
    (wavelength/s9_review/pattern_or_wave.py). `sky_nod_wave` decides."""
    wave, nod, spectra = np.asarray(wave, float), np.asarray(nod), flat(flux)
    good = np.isfinite(spectra).all(axis=1)  # flat leaves out frames that lost the star
    first = np.arange(nod.size) < nod.size // 2
    covered = np.where(np.isfinite(flux)[good].sum(axis=0) > good.sum() / 2)[
        0
    ]  # the grid may reach beyond the data
    centres = (
        np.arange(covered[0] + 60 + chunk // 2, covered[-1] - 59 - chunk // 2, chunk // 2)
        if covered.size
        else covered
    )
    if (
        min(np.sum(good & half & (nod == letter)) for half in (first, ~first) for letter in "AB")
        < 2
        or centres.size < 12
    ):
        given = min(
            np.sum(nod == letter) for letter in "AB"
        )  # a short night or one nod only: not decided
        return Result(
            "s9-nod-wave",
            "warn" if given < 4 else "fail",
            {"n_frames": int(good.sum()), "n_positions": centres.size},
            {},
            "needs 2 usable frames of each nod in each half of the night, and 12 positions",
        )

    def along(frames, centres):
        return chunk_shifts(
            wave,
            *(spectra[frames & (nod == letter)].mean(axis=0) for letter in "AB"),
            centres,
            chunk,
        )

    ab, half1, half2 = (
        along(good, centres),
        along(good & first, centres),
        along(good & ~first, centres),
    )
    x = np.linspace(-1, 1, ab.size)
    smooth_sd, smooth_noise = (
        float(np.std(np.polyval(np.polyfit(x, y, 6), x))) for y in (ab, (half1 - half2) / 2)
    )
    noise = float(np.std(half1 - half2) / 2)
    value = {
        "smooth_sd": smooth_sd,
        "smooth_noise": smooth_noise,
        "sd": float(np.std(ab)),
        "noise": noise,
        "correlation": float(np.corrcoef(half1, half2)[0, 1]),
        "half_range": float(np.ptp(ab) / 2),
        "mean": float(ab.mean()),
        "n_positions": ab.size,
        "n_frames": int(good.sum()),
    }
    at_he = int(np.argmin(np.abs(wave - HE_LINE)))
    if centres[0] <= at_he <= centres[-1]:
        value["at_he"] = float(along(good, [at_he])[0])
    value.update(wave=wave[centres].round(1), a_minus_b=ab.round(0))
    verdict = grade(smooth_sd, max(sd_pass, noise_factor * smooth_noise), sd_fail)
    if verdict == "fail" and smooth_noise > sd_fail:
        verdict = "warn"
    if "at_he" in value:
        verdict = worst(verdict, grade_noisy(value["at_he"], noise, he_pass, he_fail))
    lines = {
        "sd_pass": max(sd_pass, noise_factor * smooth_noise),
        "sd_fail": sd_fail,
        "he_pass": he_pass,
        "he_fail": he_fail,
    }
    return Result("s9-nod-wave", verdict, value, lines, "star, A minus B along the order, m/s")


# ---------------------------------------------------------------- 4. s9-peg


def peg(shift, low, high, *, reference=None, near=0.01, continuous=True) -> Result:
    """s9-peg: is any solved shift a value the solver was forced to, instead of a measurement?

    shift      [n_frames] or [n_orders, n_frames] the shifts the solver returned, any unit
    low, high  the solver's search bounds in the same unit (-np.inf, np.inf when it has none)
    reference  index of the frame the others are measured against, whose shift is 0 by definition
    continuous False for a solver that searches a grid of shifts, as WARP's does

    Flagged: a value within `near` 1 % (of half the search range) of a bound or beyond it, an exact
    zero in any frame but `reference`, and a value that comes back in one order: twice anywhere in the
    night for a continuous solver, in three consecutive frames for a grid. Any flagged value fails; a
    missing one (NaN) warns. A failure means the search range is narrower than the night's drift, or a
    frame that could not be solved was given a stand-in value: a bound, zero, its neighbour's solution,
    or one solution for all frames of a nod."""
    shift = np.atleast_2d(np.asarray(shift, float))
    margin = near * (high - low) / 2 if np.isfinite(high - low) else 0.0
    bound = (shift <= low + margin) | (shift >= high - margin)
    zero = shift == 0
    if reference is not None:
        zero[:, reference] = False
    repeated = np.zeros(shift.shape, bool)
    for order, row in enumerate(shift):
        if continuous:
            values, counts = np.unique(row[np.isfinite(row)], return_counts=True)
            repeated[order] = np.isin(row, values[counts > 1])
        else:
            third = np.where((row[2:] == row[1:-1]) & (row[1:-1] == row[:-2]))[0]
            repeated[order, (third[:, None] + np.arange(3)).ravel()] = True
    flagged, missing = (bound | zero | repeated).any(axis=0), np.isnan(shift).any(axis=0)
    value = {
        "at_bound": int(bound.any(axis=0).sum()),
        "zero": int(zero.any(axis=0).sum()),
        "repeated": int(repeated.any(axis=0).sum()),
        "frames_flagged": int(flagged.sum()),
        "n_missing": int(missing.sum()),
        "n_frames": shift.shape[1],
        "flagged": np.where(flagged)[0],
    }
    return Result(
        "s9-peg",
        "fail" if flagged.any() else "warn" if missing.any() else "pass",
        value,
        {"low": low, "high": high, "near": near},
        "frames whose shift sits at a bound, is exactly zero, or repeats",
    )


# ---------------------------------------------------------------- 5. A minus B per order


def nod_per_order(
    shift,
    order,
    nod,
    *,
    he_order=163,
    he_pass=60.0,
    he_fail=100.0,
    spread_pass=75.0,
    any_fail=250.0,
) -> Result:
    """s9-nod-order: do nod A and nod B give the same wavelengths in every order?

    A minus B is measured order by order from neighbouring frames of opposite nod (a_minus_b).
    An average over all orders hides a fault in one of them.

    shift  [n_orders, n_frames] m/s, shift of each frame in each order: stellar_shifts, or
           frame_zero_points of the lines of that order
    order  [n_orders] echelle orders
    nod    [n_frames] "A" or "B"

    Lines, in m/s: the He I order `he_pass` 60, `he_fail` 100 (`he_order` None for HIRES-J, which
    has none); scatter from order to order `spread_pass` 75 (no fail line is documented, so above
    it is a warning); any order `any_fail` 250. A failure counts only when it is also 3 errors away
    from zero. It means the slit tilt or the trace of one nod is wrong in that order."""
    first = np.argsort(
        np.asarray(order) != he_order, kind="stable"
    )  # the He I order leads the table
    order, (ab, error) = np.asarray(order)[first], (v[first] for v in a_minus_b(shift, nod))
    seen = np.isfinite(ab)
    if not seen.any():
        return Result(
            "s9-nod-order", "warn", {"n_orders": 0}, {}, "no A minus B measured: not decided"
        )
    value, verdicts = {}, []
    if he_order is not None:
        he, he_error = (
            (ab[0], error[0]) if order[0] == he_order else (np.nan, np.nan)
        )  # NaN: a "warn"
        value.update(he_order=float(he), he_error=float(he_error))
        verdicts.append(grade_noisy(he, he_error, he_pass, he_fail))
    top = int(np.nanargmax(np.abs(ab) - 3 * np.nan_to_num(error)))  # the largest beyond its noise
    value.update(
        spread=float(np.nanstd(ab)),
        largest=float(ab[top]),
        largest_error=float(error[top]),
        largest_order=int(order[top]),
        order=order,
        a_minus_b=ab.round(0),
        error=error.round(0),
    )
    verdicts.append(grade(value["spread"], spread_pass, np.inf))
    verdicts += [
        grade_noisy(x, e, any_fail, any_fail) for x, e in zip(ab[seen], error[seen], strict=True)
    ]
    lines = {
        "he_pass": he_pass,
        "he_fail": he_fail,
        "spread_pass": spread_pass,
        "any_fail": any_fail,
    }
    return Result(
        "s9-nod-order",
        worst(*verdicts),
        value,
        lines,
        "A minus B of neighbouring frames per order, m/s",
    )


# ---------------------------------------------------------------- 6. s9-star


def stellar_vs_barycentric(
    star,
    berv,
    telluric=None,
    *,
    depth=None,
    sd_pass=45.0,
    sd_fail=90.0,
    trend_pass=45.0,
    trend_fail=90.0,
    fewest=20,
    night=15.0,
) -> Result:
    """s9-star: do the star's lines move through the night as the Earth's motion says?

    Seen from the Earth the star's lines move by minus the change in barycentric velocity. So
    S = shift of the stellar lines + change in barycentric velocity is constant when the
    wavelengths are right. No telluric line enters S: it tests v2 on lines v2 did not fit.

    star      [n_lines, n_frames] m/s from star_line_shifts: the lines of all orders. One order, or
              four, do not do: on 44 quiet nights of HIRES-Y the drift of S has an rms of 17 m/s with
              all lines and was 45 with a cross-correlation in orders 166, 168, 170 and 172
    berv      [n_frames] m/s, barycentric correction at mid exposure, to be added to a measured
              velocity (astropy's radial_velocity_correction). Subtract from it what is known to move
              the star's lines: the pull of a close massive planet, up to about 1 km/s in a night,
              and a large planet in transit (the Rossiter-McLaughlin effect), some 20 m/s of `trend`
    telluric  [n_frames] m/s, optional, zero points of the same frames (frame_zero_points)
    depth     [n_lines], optional, from star_line_shifts: tells a star that moves by itself (below)
    A frame without a value (NaN) makes the best verdict a "warn".

    Lines, in m/s. `trend`, first third minus last third of the night: `trend_pass` 45, `trend_fail`
    90, three and six times the 15 by which nights that are in order differ from zero. Its error is
    that of the mean over the lines and, beside it, those 15 (`night`). `sd`, scatter of S from frame
    to frame beyond the noise of the lines: `sd_pass` 45, `sd_fail` 90. The noise comes from S of
    every second line against S of the others.

    What is a "warn", because the data do not decide:
    * a number whose error reaches from one line to the other (grade_measured). Below 22 m/s, as on
      every quiet night, the error of a drift changes nothing. With an error of 30 to 40, a drift of
      130 passes once in 500 trials with real lines, not once in 70, and one of 65 fails in 9 % of
      them, not in 15 %;
    * any number from fewer than `fewest` 20 lines. A star that turns fast has few sharp lines, and
      with 5 the error comes out 1.6 times too small, with 10 1.2 times;
    * a star that moves by itself. A wavelength error moves all lines alike, activity mostly the
      strong ones. When the strongest fifth of the lines drifts by more than 3 errors against the
      others, and the others stay within `trend_fail`, it is the star: 170 +- 32 m/s on one,
      where the others drift by 32. On 44 quiet nights the difference has an rms of 18 and none is
      beyond 2.3 errors.

    On a faint star part of a drift is lost, in shallow lines that the noise of a frame hides. On
    made-up nights of such a star (100 lines, 1 km/s of noise per line and frame) a star at rest comes
    out at rest, but only 0.75 of a drift comes back, and 130 m/s fails in 21 of 48 trials and passes
    in one. On two bright stars 0.87 to 0.97 comes back.

    A failure means the wavelengths drift or scatter through the night. S minus the telluric zero
    point is graded with the same lines: an error of the wavelengths cancels in it, so a failure
    there alone means that the star and the telluric lines disagree. Two things do that:
    * water lines in the flat push all telluric lines alike, most on a dry night. A star seen through
      0.6 mm of water drifts by -105 m/s, and by -6 with the dry flat of calibration step c7;
    * the star's own lines pull the telluric lines beside them, some one way and some the other.

    An offset between the nods that changes sign along an order cancels in S: it is for
    s9-nod-order and s9-nod-wave."""
    star, berv = np.atleast_2d(np.asarray(star, float)), np.asarray(berv, float)
    known = np.zeros(berv.size) if telluric is None else np.asarray(telluric, float)
    rows = star + berv if star.size else np.full((1, berv.size), np.nan)
    series, weight = together(rows)
    frames = np.isfinite(series) & np.isfinite(berv) & np.isfinite(known)
    used = weight.sum(axis=1) > 0
    value = {
        "n_lines": int(used.sum()),
        "n_frames": int(frames.sum()),
        "n_missing": int((~frames).sum()),
    }
    if used.sum() < 2 or frames.sum() < 9:
        why = "needs 2 lines of the star and 9 frames: not decided"
        return Result("s9-star", "warn", value, {}, why)
    verdicts = ["pass" if frames.all() and used.sum() >= fewest else "warn"]
    for name, back in {"": 0.0, "_minus_telluric": known}.items():
        if name and telluric is None:
            continue
        shift = np.where(frames, rows - back, np.nan)[used]
        trend, error = _drift(shift)
        noise = 0.5 * np.nanstd(together(shift[::2])[0] - together(shift[1::2])[0])
        sd = np.nanstd(together(shift)[0])
        own = max(sd**2 - noise**2, 0.0)  # the variance that is not the lines' noise, and its error
        own_error = np.sqrt(2 * (sd**4 + noise**4) / (frames.sum() - 1))
        value[f"sd{name}"], value[f"noise{name}"] = float(np.sqrt(own)), float(noise)
        value[f"trend{name}"], value[f"trend_error{name}"] = trend, float(np.hypot(error, night))
        verdicts += [
            grade_measured(own, own_error, sd_pass**2, sd_fail**2),
            grade_measured(trend, value[f"trend_error{name}"], trend_pass, trend_fail),
        ]
    itself = False
    if depth is not None and used.sum() >= fewest:
        strongest = np.argsort(np.asarray(depth)[used])
        seen, cut = np.where(frames, rows, np.nan)[used], used.sum() - max(used.sum() // 5, 8)
        others, strong = _drift(seen[strongest[:cut]]), _drift(seen[strongest[cut:]])
        # beside the errors of the two, 10 m/s: quiet nights differ by that much
        value["strong_minus_others"] = strong[0] - others[0]
        value["strong_minus_others_error"] = float(np.linalg.norm([strong[1], others[1], 10.0]))
        itself = abs(value["strong_minus_others"]) > 3 * value["strong_minus_others_error"]
        # wavelengths that drift by a lot move the others as well
        itself &= abs(others[0]) <= trend_fail
    verdict = worst(*verdicts)
    if verdict == "fail" and (used.sum() < fewest or itself):
        verdict = "warn"
    lines = {
        "sd_pass": sd_pass,
        "sd_fail": sd_fail,
        "trend_pass": trend_pass,
        "trend_fail": trend_fail,
        "fewest": fewest,
    }
    note = "shift of the star's lines + change in barycentric velocity, m/s"
    return Result(
        "s9-star", verdict, value, lines, note + (": the star itself moves" if itself else "")
    )


def _drift(rows):
    """First third minus last third of the night of many lines together, and its error from the
    scatter of the lines' own drifts. rows [n_lines, n_frames]"""
    series, weight = together(rows)
    at = np.where(np.isfinite(series))[0]
    first, last = at[: at.size // 3], at[-(at.size // 3) :]
    each, w = np.where(weight > 0, rows, np.nan), weight.sum(axis=1)
    with quiet():
        own = np.nanmean(each[:, first], axis=1) - np.nanmean(each[:, last], axis=1)
    good = np.isfinite(own) & (w > 0)
    w, off = w[good], own[good] - np.sum(w[good] * own[good]) / w[good].sum()
    error = np.sqrt(np.sum((w * off) ** 2) * w.size / max(w.size - 1, 1)) / w.sum()
    return float(series[first].mean() - series[last].mean()), float(error)


# ---------------------------------------------------------------- 7. the analysis reader


def reader_grid(crval1, cdelt1, crpix1, wave, *, offset_pass=0.01, offset_fail=0.05) -> Result:
    """s9-reader: does the analysis read the wavelengths that v2 means?

    The analysis (construct_wavelength_grid in winered_pipeline/science/prepare_spectra.py) never
    sees v2's wavelength array. It builds CRVAL1 + CDELT1 * (i - CRPIX1) from the header, with i
    counted from 1, as FITS does.

    crval1, cdelt1, crpix1  [n_frames] header values of every frame, or one number for all
    wave                    [n_frames, n_pix] A, v2's own wavelengths of the same samples

    Lines, in samples, on the largest difference in any frame: `offset_pass` 0.01, `offset_fail`
    0.05. A failure means the science runs on other wavelengths than v2 calibrated: a header written
    for a count from 0 (`median` is then 1), an uneven wavelength array forced into a straight one (`along_order`),
    or one header for all frames (`frame_to_frame`)."""
    wave = np.atleast_2d(np.asarray(wave, float))
    start, step, zero = (
        np.broadcast_to(np.asarray(v, float), len(wave))[:, None] for v in (crval1, cdelt1, crpix1)
    )
    miss = (start + step * (np.arange(1, wave.shape[1] + 1) - zero) - wave) / np.gradient(
        wave, axis=1
    )
    with quiet():  # a frame without wavelengths: NaN, a fail
        low, high, middle = (
            np.nanmin(miss, axis=1),
            np.nanmax(miss, axis=1),
            np.nanmedian(miss, axis=1),
        )
    largest = np.maximum(np.abs(low), np.abs(high))
    value = {
        "largest": float(largest.max()),
        "worst_frame": int(largest.argmax()),
        "median": float(np.median(middle)),
        "along_order": float((high - low).max()),
        "frame_to_frame": float(np.ptp(middle)),
    }
    return Result(
        "s9-reader",
        grade(value["largest"], offset_pass, offset_fail),
        value,
        {"offset_pass": offset_pass, "offset_fail": offset_fail},
        "reader's grid minus v2's wavelengths, samples",
    )


# ---------------------------------------------------------------- 8. s10-lim, s10-he, s10-ovl


def trimming(
    first,
    last,
    order,
    fsr_low,
    fsr_high,
    *,
    cut=1.05,
    he=10833.3,
    edge_pass=0.05,
    edge_fail=0.5,
    he_pass=25.0,
    he_fail=10.0,
    overlap_pass=2.5,
    overlap_fail=0.0,
) -> Result:
    """s10-lim, s10-he, s10-ovl: is the right piece of every order kept?

    first, last        [n_frames, n_orders] A, smallest and largest kept wavelength of each order
                       (or [n_orders] for one frame)
    order              [n_orders] echelle orders
    fsr_low, fsr_high  [n_orders] A, vacuum, free spectral range of each order (WARP's table)
    cut                the range is widened by this factor about its centre
    he                 A, None for HIRES-J, which does not reach He I

    Lines, in A. Night-median edges against centre -+ half range * cut: `edge_pass` 0.05 (0.2 in
    WIDE; a cut that keeps whole samples can miss by one sample, so give one sample there when that
    is more), plus half of what the edges move through the night (one slice of samples on
    wavelengths that drift); `edge_fail` 0.5. The same lines for `stray`, how far
    one edge of one frame moves more than the other edges of that frame do (a drift moves them all
    alike). He I to the nearest kept edge, in the worst frame: `he_pass` 25 (33 for cut 1.30; 60 in WIDE), `he_fail` 10; it also
    fails when no order or two orders hold He I. Overlap of each kept order with the next one:
    `overlap_pass` 2.5 (HIRES-J 3.5, WIDE 7), `overlap_fail` 0.

    A failure means the limits of another order, air limits on vacuum wavelengths, an order that
    was dropped, limits that follow the noise of a frame, or a cut that leaves gaps or comes close
    to He I."""
    red_to_blue = np.argsort(order)
    first, last = (np.atleast_2d(np.asarray(v, float))[:, red_to_blue] for v in (first, last))
    low, high = (np.asarray(v, float)[red_to_blue] for v in (fsr_low, fsr_high))
    centre, half = (low + high) / 2, (high - low) / 2 * cut
    edges = np.concatenate([first, last], axis=1)
    night = np.median(edges, axis=0)
    moved = edges / night - 1  # as a fraction: a drift moves all edges of a frame alike
    stray = (moved - np.median(moved, axis=1, keepdims=True)) * night
    drift = float(np.ptp(np.median(moved, axis=1)) * night.mean())
    value = {
        "edge": float(np.abs(night - np.concatenate([centre - half, centre + half])).max()),
        "stray": float(np.abs(stray).max()),
        "drift": drift,
    }
    verdict = worst(
        grade(value["edge"], edge_pass + drift / 2, edge_fail),
        grade(value["stray"], edge_pass, edge_fail),
    )
    if low.size > 1:
        value["overlap"] = overlap = float((last[:, 1:] - first[:, :-1]).min())
        verdict = worst(
            verdict,
            "pass" if overlap >= overlap_pass else "warn" if overlap > overlap_fail else "fail",
        )
    if he is not None:
        margin = np.minimum(he - first, last - he)  # negative outside the kept range
        value.update(
            he_margin=float(margin.max(axis=1).min()), he_orders=int((margin > 0).sum(axis=1).max())
        )
        verdict = worst(
            verdict,
            grade(value["he_margin"], (he_pass, np.inf), (he_fail, np.inf)),
            "pass" if value["he_orders"] == 1 else "fail",
        )
    lines = {
        "edge_pass": edge_pass,
        "edge_fail": edge_fail,
        "he_pass": he_pass,
        "he_fail": he_fail,
        "overlap_pass": overlap_pass,
        "overlap_fail": overlap_fail,
    }
    return Result("s10-lim, s10-he, s10-ovl", verdict, value, lines, "kept wavelength range, A")


# ---------------------------------------------------------------- 9. s9-ord


def order_shape(
    velocity,
    line,
    order,
    *,
    tilt_pass=300.0,
    tilt_fail=600.0,
    offset_pass=500.0,
    offset_fail=1000.0,
) -> Result:
    """s9-ord: is the scale right inside every order, and from order to order?

    An order that is stretched about its middle keeps its mean, so the zero points do not see it.
    Here the velocity of the lines is compared with their place along the order.

    velocity  [n_lines, n_frames] m/s from line_velocities, one row per line of the master list
    line      [n_lines] A, the wavelength of each row
    order     [n_lines] echelle order of each row

    Lines: tilt, the median slope between all pairs of lines, in m/s per free spectral range,
    `tilt_pass` 300, `tilt_fail` 600 (it fails only when it is also 3 errors away from zero); the
    order whose lines (3 or more) sit farthest from those of all orders, in m/s, `offset_pass` 500,
    `offset_fail` 1000. The two other lines of s9-ord, on the overlap of two orders and on the
    stellar lines, are not here.

    A failure means a wrong slope of the solution along the order, or one order solved wrongly.
    Yardstick: v1.1.1 moves an order by a constant number of pixels, which tilts it by up to
    about 300 m/s."""
    velocity = np.asarray(velocity, float)
    found = np.isfinite(velocity).mean(axis=1) >= 0.8
    line, order = np.asarray(line, float)[found], np.asarray(order)[found]
    offset = frame_zero_points(velocity[found])[0]
    per_order = {
        int(m): float(np.median(offset[order == m]))
        for m in np.unique(order)
        if np.sum(order == m) >= 3
    }
    if found.sum() < 30 or not per_order:
        return Result(
            "s9-ord",
            "warn",
            {"n_lines": int(found.sum())},
            {},
            "fewer than 30 lines found, or no order with 3: not decided",
        )
    along = order * (
        order * line / GRATING - 1
    )  # free spectral ranges from the middle of the order
    tilt, _, low, high = (float(v) for v in theilslopes(offset, along, 0.68))
    error = (high - low) / 2  # the 68 % range of the slope
    far = max(per_order, key=lambda m: abs(per_order[m]))
    value = {
        "tilt": tilt,
        "tilt_error": error,
        "farthest": per_order[far],
        "farthest_order": far,
        "n_lines": int(found.sum()),
    }
    lines = {
        "tilt_pass": tilt_pass,
        "tilt_fail": tilt_fail,
        "offset_pass": offset_pass,
        "offset_fail": offset_fail,
    }
    verdict = worst(
        grade_noisy(tilt, error, tilt_pass, tilt_fail),
        grade(per_order[far], offset_pass, offset_fail),
    )
    return Result(
        "s9-ord", verdict, value, lines, "telluric lines against their place in the order, m/s"
    )
