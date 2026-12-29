"""Checks for step seven (aperture) and step eight (optimal extraction).

Step seven finds the star on the slit: `center`, its position relative to the reference trace,
one value per row of the strip. Step eight turns the strip of one order into a spectrum, one
value per row.

    nod_side                s7.2        the star is on the side of the slit that NODPOS says
    centre_vs_warp          s7.1, s7.3  v2's centre against the centre WARP logged, over a night
    centre_along_order      s7.1        center(row) follows the star along the order
    versus_box              s8.2, s8.4  the spectrum against the plain +-12 px sum of the strip
    sign_and_independence   s8.3        every spectrum is positive and its own exposure
    noisy_bias              s8.1        noise alone does not change the mean flux
    seeing_mismatch         s8.1        a change of seeing does not change the line depths
    nod_ratio               s8.11       no difference between the nods beyond the plain sum's
    errors                  s8.7        the formal errors describe the real scatter

Shared conventions
    strip    [n_rows, n_cols]  rectified image of one order (ADU) as step six left it; a row is
                               one wavelength, a column one pixel along the slit
    mask     [n_rows, n_cols]  True on a pixel that is not a measurement
    trace    [n_rows]          column of the reference trace on each row (0-based)
    center   [n_rows]          star position relative to the trace (px): the star's column is
                               trace + center
    y        [n_rows]          detector pixel along the dispersion of each row
    nod      [n_frames]        NODPOS of each frame; only the first letter counts: "A", "B",
                               another letter for a frame that is at neither nod position, or
                               "-" for a frame to leave out (mark_same_nod)
    row_px                     detector pixels per row along the trace: 1.0 in every mode of v2 and
                               in WARP's WIDE strips, 0.5 in WARP's HIRES strips
    Frames are in time order. NaN is a missing sample, and so is a flux of exactly 0, which v2
    writes on a row without a usable pixel.

One order of one frame (`first` and `last`: the free spectral range):
    from vcheck import io, s7s8
    print(s7s8.centre_along_order(strip, mask, trace, center, y))
    star, rows = trace + center, (wave > first) & (wave < last)
    print(s7s8.versus_box(flux, s7s8.box_sum(strip, star, mask), star, rows))
The extraction function itself, without data:
    print(s7s8.noisy_bias(optimal_extraction), s7s8.seeing_mismatch(optimal_extraction))
A night, one row per frame:
    nod = s7s8.mark_same_nod(nodpos_of_the_object_frames, nodpos_of_their_sky_frames)
    position = np.array([[s7s8.order_centre(c, y, m, t) for c, y, m, t in orders] for orders in frames])
    print(s7s8.nod_side(np.median(position, axis=1), nod))
    log = io.warp_centre_log(tree)
    print(s7s8.centre_vs_warp(position, s7s8.usable_warp(log["psfCenter"], log["psfWidth"], nod), nod, he))
and for the spectra of one order, flux, var and box being [n_frames, n_rows]:
    print(s7s8.sign_and_independence(flux[nod != "-"]))
    print(s7s8.nod_ratio(flux, box, nod, wave), s7s8.errors(flux, var, nod, corr))
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy.ndimage import median_filter

from .core import Result, grade, quiet, robust_sd, worst

GAIN = 1.95  # counts over the variance of their noise, of a pixel of the synthetic strip (measured: yardsticks/detector_noise.txt)
BACKGROUND = 13.0  # noise of an empty pixel of the synthetic strip (ADU)


# ---------------------------------------------------------------- shared pieces


def letters(nod):
    """First letter of each NODPOS (text or bytes), as an array."""
    return np.asarray(nod).astype("U1")


def measured(flux):
    """flux with NaN where it is exactly 0: v2 writes 0 on a row without a usable pixel."""
    flux = np.asarray(flux, float)
    return np.where(flux == 0, np.nan, flux)


def mark_same_nod(nod, nod_sky):
    """First letters of the NODPOS of the object frames, with "-" where the sky frame was taken
    at the same nod position. There the star is subtracted from itself and no pipeline can find
    it. (Five of the WARP trees hold 234 such frames;
    all of WARP's centres on the wrong side of the slit come from them.)"""
    nod, nod_sky = letters(nod), letters(nod_sky)
    return np.where((nod == nod_sky) & np.isin(nod, ["A", "B"]), "-", nod)


def running_median(y, width):
    """Running median over `width` samples; missing samples are filled with the overall median."""
    y = np.where(np.isfinite(y), y, np.nanmedian(y))
    return median_filter(y, size=int(width) | 1, mode="nearest")


def box_sum(strip, star, mask=None, *, half=12.0, core=6.0):
    """Plain sum of each row over +-`half` px around the star: the flux reference of step eight.

    strip [n_rows, n_cols] as step six left it, filled bad pixels included; star [n_rows]
    column of the star (trace + center). A pixel at the edge of the window counts by the part
    that lies inside. NaN where the window leaves the strip or holds a NaN, and, when `mask` is
    given, where a masked pixel lies within `core` px of the star or more than 3 lie in the
    window (the end of the slit): there the sum holds filled values and is no reference."""
    strip, star = np.asarray(strip, float), np.asarray(star, float)
    distance = np.abs(np.arange(strip.shape[1]) - star[:, None])
    part = np.clip(half + 0.5 - distance, 0.0, 1.0)
    total = np.sum(np.where(part > 0, part * strip, 0.0), axis=1)
    usable = (star - half >= -0.5) & (star + half <= strip.shape[1] - 0.5)
    if mask is not None:
        masked = np.asarray(mask, bool) & (part > 0)
        usable &= ~np.any(masked & (distance <= core), axis=1) & (masked.sum(axis=1) <= 3)
    return np.where(usable, total, np.nan)


# ---------------------------------------------------------------- step seven


def from_neighbours(x):
    """Each value minus the median of the (up to) four values nearest to it in the list x."""
    i = np.arange(x.size)
    near = [np.argsort(np.abs(i - k), kind="stable")[1:5] for k in i]
    return np.array([x[k] - np.median(x[n]) for k, n in zip(i, near, strict=True) if n.size])


@quiet()
def nod_side(
    center,
    nod,
    *,
    separation=34.09,
    separation_pass=1.0,
    separation_fail=2.0,
    jump_pass=3.0,
    jump_fail=25.0,
    min_frames=8,
) -> Result:
    """s7.2: is the star of every frame on the side of the slit that its nod letter says?

    center   [n_frames] star position of each frame relative to the trace (px): the median of
             order_centre over all orders. (In the He I order m163 alone the nods are 34.8 px
             apart, not 34.09: give that as `separation` then.)
    nod      [n_frames] see the module docstring

    A frames must sit at negative, B frames at positive positions. Each A or B frame is also
    compared with the median of its four nearest frames of the same nod. The separation, the
    median step from an A frame to the B frame nearest in time, is compared with `separation`:
    34.09 px in HIRES-Y (give 33.56 for HIRES-J, 33.10 for WIDE). A frame with another letter
    only needs a finite centre, and one marked "-" nothing at all.

    Lines, in px: the separation within `separation_pass` 1.0 of the expected value, fail
    beyond `separation_fail` 2.0, graded only with `min_frames` 8 or more frames per nod; each
    frame within `jump_pass` 3.0 of its neighbours, fail beyond `jump_fail` 25 (real nights hold
    jumps of up to 9 px, from guiding and in exposures that were cut short: these warn). Any
    frame on the wrong side, or without a centre, fails. A failure means the negative image of
    the other nod was taken, A and B were swapped, or the centre of one frame was used for all.
    """
    center, nod = np.asarray(center, float), letters(nod)
    if not np.any(nod != "-"):
        return Result("s7.2 nod_side", "warn", {}, {}, "no frame to look at")
    found = np.isfinite(center)
    in_a, in_b = np.where(found & (nod == "A"))[0], np.where(found & (nod == "B"))[0]
    a, b = center[in_a], center[in_b]
    jumps = np.abs(np.concatenate([from_neighbours(a), from_neighbours(b)]))
    steps = [b[np.argmin(np.abs(in_b - i))] - center[i] for i in in_a] if b.size else []
    value = {
        "n_wrong_side": int(np.sum(a >= 0) + np.sum(b <= 0)),
        "n_lost": int(np.sum(~found & (nod != "-"))),
        "separation": float(np.median(steps)) if len(steps) else float("nan"),
        "largest_jump": float(np.max(jumps, initial=0.0)),
        "n_jumps": int(np.sum(jumps > jump_pass)),
        "n_a": a.size,
        "n_b": b.size,
        "n_other": int(np.sum(~np.isin(nod, ["A", "B"]))),
    }
    verdict = worst(
        "fail" if value["n_wrong_side"] or value["n_lost"] else "pass",
        grade(value["largest_jump"], jump_pass, jump_fail),
    )
    if min(a.size, b.size) >= min_frames:
        verdict = worst(
            verdict, grade(value["separation"] - separation, separation_pass, separation_fail)
        )
    lines = {
        "separation": separation,
        "separation_pass": separation_pass,
        "separation_fail": separation_fail,
        "jump_pass": jump_pass,
        "jump_fail": jump_fail,
        "min_frames": min_frames,
    }
    return Result(
        "s7.2 nod_side", verdict, value, lines, "star position against the nod letter, px"
    )


def order_centre(center, y, mask=None, trace=None):
    """One number per order out of center(row), to set against WARP's logged centre: the median
    over detector rows 500 to 1548, the rows WARP stacks. y [n_rows] is the detector pixel along
    the dispersion of each strip row. (The mean of a correct center over all rows is up to 0.6 px
    from WARP's number, because the star drifts by up to 4 px along an order.)

    With `mask` and `trace` the rows whose pixel at the star is masked are left out: there
    center is carried on from the rows beside, while WARP's number is made of light. Leave
    HIRES-J m131 out of the comparison: the flat hides a seventh of the rows WARP stacks, and a
    correct center is 0.6 px from WARP's number (0.9 with all rows)."""
    center, y = np.asarray(center, float), np.asarray(y, float)
    use = (y > 500) & (y < 1548)
    if mask is not None:
        star = np.clip(
            np.nan_to_num(np.round(np.asarray(trace, float) + center)), 0, np.shape(mask)[1] - 1
        ).astype(int)
        seen = use & ~np.asarray(mask, bool)[np.arange(y.size), star]
        use = seen if seen.any() else use
    return float(np.nanmedian(center[use]))


@quiet()
def usable_warp(center, width, nod, *, widest=15.0, end=28.0):
    """WARP's logged centres (psfCenter, [n_frames, n_orders]) with NaN where they are no reference.
    Give it all orders of the log and pick orders afterwards. A centre is left out when

    - the frame is marked "-", or the centre is on the wrong side for the nod
    - the fitted FWHM (psfWidth, same shape) is above `widest` px
    - the star's half width reaches the `end` of the slit profile that WARP fits (+-28 px),
      where two estimators differ by up to 1.3 px
    - the orders of the frame scatter by more than 0.4 px about their median (0.08 is normal):
      WARP lost the star, as it does in exposures that were cut short
    - the order lies more than 1.5 px from that median (up to 1.2 is normal): a failed fit, or
      WARP's displaced trace of m159, which 18 of the 60 reductions have (9 px)"""
    center, width, nod = np.asarray(center, float), np.asarray(width, float), letters(nod)[:, None]
    usable = (nod != "-") & (width < widest) & (np.abs(center) + width / 2 < end)
    usable &= ~((nod == "A") & (center >= 0)) & ~((nod == "B") & (center <= 0))
    center = np.where(usable, center, np.nan)
    away = np.abs(center - np.nanmedian(center, axis=1, keepdims=True))
    return np.where(
        (away <= 1.5) & (np.nanmedian(away, axis=1, keepdims=True) <= 0.4), center, np.nan
    )


@quiet()
def centre_vs_warp(
    center,
    center_warp,
    nod,
    he,
    *,
    order_pass=0.3,
    order_fail=0.6,
    median_pass=0.15,
    scatter_pass=0.1,
    scatter_fail=0.25,
    jump_fail=1.0,
    ab_pass=0.35,
) -> Result:
    """s7.1 and s7.3: v2's star centre against the centre WARP logged for the same frame and order.

    center        [n_frames, n_orders] v2: order_centre of each order (px from the trace)
    center_warp   [n_frames, n_orders] WARP's psfCenter, passed through usable_warp first
    nod           [n_frames] see the module docstring
    he            column of the He I order (m163, m52 in WIDE; any bright order in HIRES-J)

    Lines, in px, on v2 minus WARP:
    - every order of every frame within `order_pass` 0.3, fail beyond `order_fail` 0.6
    - the median over the orders of each frame within `median_pass` 0.15, or `order_pass` when
      there are fewer than five orders; mean of A minus mean of B within `ab_pass` 0.35. These
      two have no documented fail line and only warn
    - in the He I order the robust scatter over the frames of one nod within `scatter_pass` 0.1,
      fail above `scatter_fail` 0.25 or for a change above `jump_fail` 1.0 between two
      consecutive frames of that nod
    No v2 centre (NaN) where WARP has a usable one fails. A failure means an index error of a
    pixel, a wrong reference trace, a centre that is not the frame's own, or a lost star. (Half
    a pixel off everywhere only warns here: centre_along_order fails it.)
    """
    center, center_warp, nod = (
        np.asarray(center, float),
        np.asarray(center_warp, float),
        letters(nod),
    )
    n_lost = int(np.sum(np.isfinite(center_warp) & ~np.isfinite(center)))
    diff = center - center_warp
    seen = np.isfinite(diff[:, he])
    if not seen.any():
        return Result(
            "s7.1 centre_vs_warp",
            "fail" if n_lost else "warn",
            {"n_lost": n_lost, "n_frames": 0},
            {},
            "no frame with both centres in the He I order",
        )
    diff, nod = diff[seen], nod[seen]
    a, b = diff[nod == "A", he], diff[nod == "B", he]
    by_nod = [diff[nod == letter, he] for letter in np.unique(nod)]  # the He I order
    value = {
        "largest": float(np.nanmax(np.abs(diff))),
        "n_beyond_pass": int(np.sum(np.abs(diff) > order_pass)),
        "frame_median": float(np.max(np.abs(np.nanmedian(diff, axis=1)))),
        "scatter": max(robust_sd(d) for d in by_nod),
        "jump": float(max(np.max(np.abs(np.diff(d)), initial=0.0) for d in by_nod)),
        "a_minus_b": float(a.mean() - b.mean()) if a.size and b.size else 0.0,
        "n_lost": n_lost,
        "n_frames": len(diff),
    }
    verdict = worst(
        "fail" if n_lost else "pass",
        grade(value["largest"], order_pass, order_fail),
        grade(value["frame_median"], median_pass if diff.shape[1] >= 5 else order_pass, np.inf),
        grade(value["scatter"], scatter_pass, scatter_fail),
        grade(value["jump"], jump_fail, jump_fail),
        grade(value["a_minus_b"], ab_pass, np.inf),
    )
    lines = {
        "order_pass": order_pass,
        "order_fail": order_fail,
        "median_pass": median_pass,
        "scatter_pass": scatter_pass,
        "scatter_fail": scatter_fail,
        "jump_fail": jump_fail,
        "ab_pass": ab_pass,
    }
    return Result("s7.1 centre_vs_warp", verdict, value, lines, "v2 minus WARP centre, px")


@quiet()
def centre_along_order(
    strip, mask, trace, center, y, *, pieces=12, rms_pass=0.1, rms_fail=0.3
) -> Result:
    """s7.1, second half: does center(row) follow the star along the order?

    strip, mask, trace, center, y   see the module docstring

    The rows on the detector are cut into `pieces` 12 equal pieces. In each one the strip is
    read every half pixel from trace + center, and the flux-weighted centroid of the median
    profile within +-8 px is taken: it is zero when center is right. Only rows without a masked
    pixel in that window count (a profile that is masked on one side has its centroid on the
    other), and a piece needs 20 of them. It shows a star when the light within 1 px of the
    centre is positive and more than twice that beyond 7 px.

    Lines, in px, on the rms of the centroids: `rms_pass` 0.1, `rms_fail` 0.3. A row on the
    detector without a centre fails, and so does a star in fewer than half of the pieces that
    can be read; with fewer than 3 of those the check warns. A failure means one centre was used for the whole order (the star moves by 1 to 4 px against
    the trace), the centre is displaced, or it follows the negative star or an empty place in
    the slit. (A star within 10 px of the slit end is cut there, and centres that are both
    right can differ by the fail line.)
    """
    strip, center, y = (
        np.where(mask, np.nan, np.asarray(strip, float)),
        np.asarray(center, float),
        np.asarray(y, float),
    )
    seen = np.where((y > 40) & (y < 2008))[0]  # the rows on the detector
    n_lost = int(np.sum(~np.isfinite(center[seen])))
    offset = np.arange(-8.0, 8.5, 0.5)
    column = (np.asarray(trace, float) + center)[:, None] + offset
    left = np.clip(np.floor(column).astype(int), 0, strip.shape[1] - 2)
    part = column - left
    profile = (1 - part) * np.take_along_axis(strip, left, 1) + part * np.take_along_axis(
        strip, left + 1, 1
    )
    whole = np.isfinite(profile).all(axis=1)
    centroid, n_read = [], 0
    for rows in np.array_split(seen, pieces):
        rows = rows[whole[rows]]
        if rows.size < 20:
            continue
        n_read += 1
        light = np.median(profile[rows], axis=0)
        middle, edge = light[np.abs(offset) <= 1].mean(), light[np.abs(offset) >= 7].mean()
        if middle > 0 and middle > 2 * edge:
            centroid.append(np.sum(offset * light) / np.sum(light))
    lines = {"rms_pass": rms_pass, "rms_fail": rms_fail}
    if n_read < 3 and not n_lost:
        return Result(
            "s7.1 centre_along_order",
            "warn",
            {"n_read": n_read},
            lines,
            "masked pixels nearly everywhere: not decided",
        )
    if not centroid or len(centroid) < n_read / 2:
        return Result(
            "s7.1 centre_along_order",
            "fail",
            {"n_pieces": len(centroid), "n_read": n_read, "n_lost": n_lost},
            lines,
            "no star at trace + center in more than half of the order",
        )
    value = {
        "rms": float(np.sqrt(np.mean(np.square(centroid)))),
        "mean": float(np.mean(centroid)),
        "drift": float(np.ptp(centroid)),
        "n_pieces": len(centroid),
        "n_read": n_read,
        "n_lost": n_lost,
    }
    verdict = worst("fail" if n_lost else "pass", grade(value["rms"], rms_pass, rms_fail))
    return Result(
        "s7.1 centre_along_order",
        verdict,
        value,
        lines,
        "star minus center in the pieces of the order, px",
    )


# ---------------------------------------------------------------- step eight, against the plain sum


def fold(y, phase, bins=10):
    """Peak to peak of the medians of y in `bins` bins of phase (0 to 1); NaN when a bin is empty."""
    which = np.minimum((phase * bins).astype(int), bins - 1)
    if np.unique(which).size < bins:
        return float("nan")
    medians = [np.median(y[which == k]) for k in range(bins)]
    return float(max(medians) - min(medians))


def shuffled(statistic, y, block=8, times=20):
    """What `statistic` gives for noise alone: its median over `times` shuffles of the rows y.
    Blocks of 8 rows stay together, because neighbouring rows of a strip share their noise."""
    rng = np.random.default_rng(0)
    n = y.size // block
    blocks = y[: n * block].reshape(n, block)
    return float(np.median([statistic(blocks[rng.permutation(n)].ravel()) for _ in range(times)]))


@quiet()
def versus_box(
    flux,
    box,
    star,
    rows,
    *,
    row_px=1.0,
    median_pass=0.003,
    median_fail=0.01,
    bow_pass=(2.0, 0.6, 0.3),
    bow_fail=(5.0, 1.5, 1.5),
    ripple_pass=0.1,
    ripple_fail=0.3,
) -> Result:
    """s8.2, s8.4 and the bow line: v2's spectrum over the plain +-12 px sum of the same strip.

    flux    [n_rows] v2's spectrum of one order (ADU per row)
    box     [n_rows] box_sum of the strip that went in
    star    [n_rows] column of the star (trace + center); its sub-pixel part is the phase
    rows    [n_rows] True for the rows on the detector and inside the free spectral range
    row_px  see the module docstring

    Three numbers of the ratio. Median: both hold all the light, so it is 1. Bow: 5th to 95th
    percentile of its running median over 100 detector pixels. Ripple: the ratio over its
    running median over 50 detector pixels, folded on the phase of the star, peak to peak (a
    star that does not cross pixels along the order has no phases to fold on, and warns).

    Lines:
    - |median - 1| `median_pass` 0.003, `median_fail` 0.01
    - bow in percent, at 2,000, 9,000 and 60,000 ADU per row (in between by log flux): `bow_pass`
      2, 0.6 and 0.3; `bow_fail` 5, 1.5 and 1.5, or five times its noise where that is more
    - ripple in percent: `ripple_pass` 0.1 or twice its noise, `ripple_fail` 0.3 or three times
      its noise. The noise of both is what the same rows give when shuffled, so on faint stars
      the check warns where it cannot decide
    - no v2 flux on 1 % of the rows that have a plain sum warns, on 25 % fails

    A failure means one profile or one centre for an order along which the star moves and
    changes width, a truncated or displaced profile, a star position rounded to whole pixels, or
    the wrong nod. With too few rows left, as for a star near the slit end, the check warns. It
    does not see a wrong mask (rows with a masked pixel near the star have no plain sum) or a
    spectrum that is a row off (seeing_mismatch does).
    """
    flux, box, star = measured(flux), np.asarray(box, float), np.asarray(star, float)
    rows = np.asarray(rows, bool)
    if np.isfinite(box[rows]).sum() * row_px < 200:
        return Result(
            "s8.2 versus_box", "warn", {}, {}, "fewer than 200 detector pixels have a plain sum"
        )
    level = float(np.nanmedian(box[rows]))
    reference = rows & (box > 0.02 * level)  # False where box is NaN
    use = reference & np.isfinite(flux)
    lost = 100 * (1 - use.sum() / max(reference.sum(), 1))
    if level <= 0 or lost > 25:
        return Result(
            "s8.2 versus_box",
            "fail",
            {"adu_per_row": level, "lost_pct": lost},
            {},
            "the plain sum is negative, or v2 has no flux on a quarter of its rows",
        )
    ratio, phase = flux[use] / box[use], star[use] % 1
    median = float(np.median(ratio))
    flat = ratio / running_median(ratio, 100 / row_px)  # the bow taken out
    fast = ratio / running_median(ratio, 50 / row_px)

    def bow(y):
        return (
            100
            * float(np.ptp(np.percentile(running_median(y, 100 / row_px), [5, 95])))
            / abs(median)
        )

    def ripple(y):
        return 100 * fold(y, phase[: y.size])

    bow_noise, ripple_noise = shuffled(bow, flat), shuffled(ripple, fast)
    value = {
        "median": median,
        "bow_pct": bow(ratio),
        "bow_noise_pct": bow_noise,
        "ripple_pct": ripple(fast),
        "ripple_noise_pct": ripple_noise,
        "adu_per_row": level,
        "n_rows": int(use.sum()),
        "lost_pct": lost,
    }
    bow_line, bow_limit = (
        float(np.interp(np.log10(level), np.log10([2e3, 9e3, 6e4]), v))
        for v in (bow_pass, bow_fail)
    )
    verdict = worst(
        "warn" if lost > 1 or np.isnan(ripple_noise) else "pass",
        grade(median - 1, median_pass, median_fail),
        grade(value["bow_pct"], bow_line, max(bow_limit, 5 * bow_noise)),
        "pass"
        if np.isnan(ripple_noise)
        else grade(
            value["ripple_pct"],
            max(ripple_pass, 2 * ripple_noise),
            max(ripple_fail, 3 * ripple_noise),
        ),
    )
    lines = {
        "median_pass": median_pass,
        "median_fail": median_fail,
        "bow_pass": bow_line,
        "bow_fail": bow_limit,
        "ripple_pass": ripple_pass,
        "ripple_fail": ripple_fail,
    }
    return Result("s8.2 versus_box", verdict, value, lines, "v2 over the plain +-12 px sum")


# ---------------------------------------------------------------- step eight, a night of spectra


@quiet()
def sign_and_independence(flux, *, same_pass=0.5, same_fail=0.1, smooth=31) -> Result:
    """s8.3: is every spectrum of a night positive, and is each one its own exposure?

    flux  [n_frames, n_samples] spectra of one order (any flux unit), all frames of the night
          whatever their nod letter, without those that mark_same_nod marks

    Level: the median flux of each frame, which must be positive. Difference of two frames:
    robust scatter of |flux| / its running median over `smooth` samples, one minus the other,
    so a sign flip or a scale factor does not matter. It is taken for all pairs of frames up to
    four apart; the smallest is divided by the median, which is the noise of the night. (Up to
    four, because in A B B A the frame before at the same nod can be three back. With two frames
    there is one pair and nothing to compare it with: the check warns.)

    Lines, as fractions of the noise: `same_pass` 0.5, `same_fail` 0.1. A failure means the
    star of the sky frame was extracted, one aperture was used for both nods, or a frame was
    stored twice. An object frame that the listfile names twice warns.
    """
    flux = measured(flux)
    shape = [np.abs(f) / running_median(np.abs(f), smooth) for f in flux]
    n = len(flux)
    pairs = np.array(
        [robust_sd(shape[i] - shape[j]) for i in range(n) for j in range(i + 1, min(i + 5, n))]
    )
    noise = float(np.nanmedian(pairs)) if pairs.size else 0.0
    value = {
        "n_not_positive": int(np.sum(~(np.nanmedian(flux, axis=1) > 0))),
        "closest_pair": float(np.nanmin(pairs) / noise) if noise > 0 else 0.0,
        "n_same": int(np.sum(pairs <= same_fail * noise)),
        "noise_pct": 100 * noise,
        "n_frames": n,
    }
    alike = (
        grade(value["closest_pair"], (same_pass, np.inf), (same_fail, np.inf)) if n > 2 else "warn"
    )
    verdict = worst("fail" if value["n_not_positive"] else "pass", alike)
    return Result(
        "s8.3 sign_and_independence",
        verdict,
        value,
        {"same_pass": same_pass, "same_fail": same_fail},
        "frames that are not positive, and the most alike pair of frames over the noise",
    )


# ---------------------------------------------------------------- step eight, on a synthetic strip


def star_profile(offset, fwhm):
    """Share of the star's light in pixels `offset` px from it: a Moffat profile (exponent 3)
    integrated over each pixel. offset [n_rows, n_cols], fwhm [n_rows]."""
    scale = (fwhm / (2 * np.sqrt(2 ** (1 / 3) - 1)))[:, None]

    def light_below(u):
        return u / (4 * (1 + u**2) ** 2) + 3 * u / (8 * (1 + u**2)) + 3 / 8 * np.arctan(u)

    return (light_below((offset + 0.5) / scale) - light_below((offset - 0.5) / scale)) / (
        3 * np.pi / 8
    )


def synthetic_strip(nod="A", seeing=1.0):
    """A strip without noise whose spectrum is known, about one count per row.

    It has what real strips of the He I order have: the trace crosses 200 columns in 4000 rows;
    the star drifts against it by 1.5 px (A) or -1.7 px (B); its FWHM is 4.5 px in the middle
    and 5.7 px at the ends, times `seeing`; the star of the sky frame is there as a negative
    image at the other nod position. The spectrum is a blaze with 40 absorption lines.
    Returns strip [4000, 300], trace, center, spectrum and depth = spectrum / blaze per row."""
    row = np.arange(4000)
    z = row / row[-1]
    here, there, drift = (-18.8, 15.3, 1.5) if nod == "A" else (15.3, -18.8, -1.7)
    trace = 40.0 + 0.05 * row
    center = here + drift * (z - 0.5)
    fwhm = seeing * (4.5 + 1.2 * (2 * z - 1) ** 2)
    rng = np.random.default_rng(3)
    depth = np.ones(row.size)
    for at, strength in zip(rng.uniform(200, 3800, 40), rng.uniform(0.05, 0.9, 40), strict=True):
        depth *= 1 - strength * np.exp(-0.5 * ((row - at) / 4.0) ** 2)
    spectrum = (0.6 + 0.4 * np.sin(np.pi * z)) * depth
    offset = np.arange(300) - trace[:, None]
    star = star_profile(offset - center[:, None], fwhm) - 0.9 * star_profile(offset - there, fwhm)
    return spectrum[:, None] * star, trace, center, spectrum, depth


def run_extractor(extract, strip, trace, center):
    """The spectrum that extract(strip, var, mask, trace, center) returns (its first entry when
    it returns a tuple). The variance is made as a pipeline makes it, from the counts of this
    same strip; no pixel is masked."""
    var = BACKGROUND**2 + np.abs(strip) / GAIN
    out = extract(strip, var, np.zeros(strip.shape, bool), trace, center)
    return np.asarray(out[0] if isinstance(out, (tuple, list)) else out, float)


@quiet()
def noisy_bias(
    extract, *, seeds=3, faint_pass=0.10, faint_fail=0.25, bright_pass=0.02, bright_fail=0.035
) -> Result:
    """Does noise alone change the mean flux that the extractor returns?

    extract   a function extract(strip, var, mask, trace, center) that returns the spectrum, or
              a tuple whose first entry is the spectrum (see run_extractor)

    The synthetic strip is extracted without noise and with noise, at 900 ADU per row (faint)
    and 9,000 (bright). Each of the `seeds` noise images is used twice, added and subtracted,
    so that only the part that does not average out is left. The number is the mean of noisy
    over noise-free flux on continuum rows, minus one, in percent.

    Lines, in percent: faint `faint_pass` 0.10, `faint_fail` 0.25; bright `bright_pass` 0.02,
    `bright_fail` 0.035. A failure means the weights follow the noise, as when the variance is
    taken from the noisy pixels themselves: faint spectra come out too low, by an amount that
    changes with clouds and airmass.
    """
    strip, trace, center, _, depth = synthetic_strip()
    value = {}
    for name, level in (("faint_pct", 900.0), ("bright_pct", 9000.0)):
        clean = level * strip
        sigma = np.sqrt(BACKGROUND**2 + np.abs(clean) / GAIN)
        truth = run_extractor(extract, clean, trace, center)
        ratios = []
        for seed in range(seeds):
            noise = sigma * np.random.default_rng(seed).normal(size=clean.shape)
            ratios += [
                run_extractor(extract, clean + n, trace, center) / truth for n in (noise, -noise)
            ]
        value[name] = 100 * float(np.nanmean(np.array(ratios)[:, depth > 0.97]) - 1)
    verdict = worst(
        grade(value["faint_pct"], faint_pass, faint_fail),
        grade(value["bright_pct"], bright_pass, bright_fail),
    )
    lines = {
        "faint_pass": faint_pass,
        "faint_fail": faint_fail,
        "bright_pass": bright_pass,
        "bright_fail": bright_fail,
    }
    return Result(
        "s8.1 noisy_bias",
        verdict,
        value,
        lines,
        "mean flux with noise over flux without, minus one",
    )


@quiet()
def seeing_mismatch(extract, *, change=1.04, core_pass=0.05, core_fail=0.15) -> Result:
    """Do line depths survive a change of seeing between two frames of one night?

    extract   as for noisy_bias. It is called on two noise-free strips of nod A, the second one
              `change` times wider in seeing, and then on two of nod B, like consecutive
              frames of a night. An extractor that builds the slit profile from the frame
              itself, as v2 does, needs nothing more. To test a profile that is kept, averaged
              or smoothed over frames, pass a function that remembers it from call to call.

    Each spectrum (9,000 ADU per row) is divided by the true one and by the running median of
    that ratio over 201 rows. Core: what is left in deep line cores (truth below half the
    continuum), median minus one, in percent. Graded: the worst core of any frame, and the
    largest change of it between the two frames of a nod.

    Lines, in percent: `core_pass` 0.05, `core_fail` 0.15. A failure means the profile does
    not fit the frame, so the depth of deep lines moves with the seeing. Light left under the
    star, or a spectrum that is a row off or smoothed along the rows, fails here too.
    """
    value = {}
    for nod in "AB":
        for name, seeing in ((f"core_{nod}1_pct", 1.0), (f"core_{nod}2_pct", change)):
            strip, trace, center, spectrum, depth = synthetic_strip(nod, seeing)
            ratio = run_extractor(extract, 9000.0 * strip, trace, center) / spectrum
            value[name] = 100 * float(
                np.nanmedian((ratio / running_median(ratio, 201))[depth < 0.5]) - 1
            )
    a1, a2, b1, b2 = value.values()
    value["worst_core_pct"] = max(abs(a1), abs(a2), abs(b1), abs(b2))
    value["change_pct"] = max(abs(a2 - a1), abs(b2 - b1))
    verdict = worst(
        grade(value["worst_core_pct"], core_pass, core_fail),
        grade(value["change_pct"], core_pass, core_fail),
    )
    lines = {"core_pass": core_pass, "core_fail": core_fail, "change": change}
    return Result(
        "s8.1 seeing_mismatch",
        verdict,
        value,
        lines,
        "deep line cores against the continuum, two frames per nod",
    )


# ---------------------------------------------------------------- step eight, nods and errors


@quiet()
def nod_ratio(
    flux, box, nod, wave, *, row_px=1.0, window=(10829.0, 10837.0), rms_pass=0.05, rms_fail=0.15
) -> Result:
    """s8.11, same-input control: does v2 add a difference between the nods to the plain sum's own?

    flux, box   [n_frames, n_rows] v2's spectra and the box_sum of the same strips (made with
                the mask), one order, rows inside the free spectral range
    nod         [n_frames] see the module docstring
    wave        [n_rows] wavelength of each row (A)
    row_px      see the module docstring

    Every spectrum is divided by its median. (Mean of B over mean of A) for v2 is divided by
    the same for the plain sum and by its running median over 100 detector pixels. What is left
    is measured over the whole order and in `window` (A), as an rms. Its noise, the same number
    for half the difference between two halves of the frames, is taken out in quadrature. Rows
    where that difference is beyond five times its robust scatter are left out: there one frame
    has a cosmic ray. A narrow feature that is there in both halves stays in.

    Lines, in percent: `rms_pass` 0.05, `rms_fail` 0.15. Where the noise is above the fail line
    and hides the result, the check warns: too few or too faint frames. A failure means a
    profile, centre or row offset that is not the same in the two nods. (A ripple that moves
    with the star averages out here; versus_box finds it in single frames.)
    """
    flux, box, wave, nod = (
        measured(flux),
        np.asarray(box, float),
        np.asarray(wave, float),
        letters(nod),
    )
    in_a, in_b = np.where(nod == "A")[0], np.where(nod == "B")[0]
    if min(in_a.size, in_b.size) < 2:
        return Result("s8.11 nod_ratio", "warn", {}, {}, "needs two A and two B frames")
    both = np.isfinite(flux) & np.isfinite(box)

    def normalised(y):
        return np.where(
            both, y / np.nanmedian(np.where(both, y, np.nan), axis=1, keepdims=True), 0.0
        )

    flux, box = normalised(flux), normalised(box)

    def b_over_a(part):
        a, b = in_a[part], in_b[part]
        ratio = (flux[b].sum(axis=0) / box[b].sum(axis=0)) / (
            flux[a].sum(axis=0) / box[a].sum(axis=0)
        )
        return 100 * (
            ratio / running_median(ratio, 100 / row_px) - 1
        )  # NaN on rows that no frame has

    night = b_over_a(slice(None))
    half = (b_over_a(slice(0, None, 2)) - b_over_a(slice(1, None, 2))) / 2  # same noise, no signal
    steady = np.abs(half) <= 5 * robust_sd(half)
    if not steady.any():
        return Result(
            "s8.11 nod_ratio", "warn", {}, {}, "no row has a plain sum in every part of the night"
        )
    value, verdicts = {}, []
    for name, use in (("order", steady), ("hei", steady & (wave > window[0]) & (wave < window[1]))):
        if use.any():  # He I may lie in another order
            rms, noise = (float(np.sqrt(np.mean(x[use] ** 2))) for x in (night, half))
            extra = float(np.sqrt(max(rms**2 - noise**2, 0.0)))
            value.update(
                {
                    f"{name}_pct": extra,
                    f"{name}_rms_pct": rms,
                    f"{name}_noise_pct": noise,
                    f"{name}_rows": int(use.sum()),
                }
            )
            verdicts.append(
                "warn"
                if noise > rms_fail and rms <= 1.5 * noise
                else grade(extra, rms_pass, rms_fail)
            )
    return Result(
        "s8.11 nod_ratio",
        worst(*verdicts),
        value,
        {"rms_pass": rms_pass, "rms_fail": rms_fail},
        "B over A of v2, over the same of the plain sum; noise taken out",
    )


def binned_variance(var, corr, n):
    """Variance of the sum of n neighbouring rows, from the variance of each row and the
    correlation corr[k - 1] of rows k apart (a number, or one value per row)."""
    sigma = np.sqrt(var)
    m = (var.size // n) * n
    total = var[:m].reshape(-1, n).sum(axis=1)
    for k, c in enumerate(corr[: n - 1], start=1):
        pair = np.zeros(var.size)
        pair[:-k] = np.broadcast_to(c, var.shape)[:-k] * sigma[:-k] * sigma[k:]
        total += 2 * pair[:m].reshape(-1, n)[:, : n - k].sum(axis=1)
    return total


@quiet()
def errors(
    flux,
    var,
    nod,
    corr,
    *,
    n_bin=8,
    row_px=1.0,
    chi2_pass=(0.7, 1.4),
    row_fail=(0.65, 1.6),
    bin_fail=(0.5, 2.0),
    ratio_pass=(0.8, 1.25),
    ratio_fail=(0.67, 1.5),
) -> Result:
    """s8.7: do v2's formal errors describe the scatter between consecutive frames?

    flux, var   [n_frames, n_rows] v2's spectra of one order and their variance (ADU per row,
                squared), rows inside the free spectral range, frames in time order
    nod         [n_frames] see the module docstring
    corr        [n_lags] or [n_lags, n_rows] correlation of a row with the row 1, 2, ... on, as
                step six delivers it, on the same rows (about 0.2, -0.1, 0.04)

    Each frame is compared with the next one of the same nod: their difference, after the
    second is scaled by the running median of their ratio (over 150 detector pixels), over the
    formal error. The reduced chi-square is its robust scatter squared, per row and for sums of
    `n_bin` 8 rows, where the error includes the correlation. Reported: the median over the
    pairs, and per row the brightest third of the pairs over the faintest (9 pairs or more).

    Lines: both medians inside `chi2_pass` 0.7 to 1.4; per row fail outside `row_fail` 0.65 to
    1.6, for the sums outside `bin_fail` 0.5 to 2.0 (they also hold what the star and the
    telluric lines really change); bright over faint inside `ratio_pass` 0.8 to 1.25, fail
    outside `ratio_fail` 0.67 to 1.5. A failure means errors that are wrong by more than about 25 % (a missing part of the variance,
    electrons for ADU, a gain of 1), rows treated as independent, or a variance that does not
    follow the flux of the frame. The noise of the sky frame shows only on a faint star: on a
    bright one it is 3 to 4 % of the variance, and the check of step one's variance tests it.
    """
    flux, var, corr, nod = (
        measured(flux),
        np.asarray(var, float),
        np.asarray(corr, float),
        letters(nod),
    )
    m = (flux.shape[1] // n_bin) * n_bin
    per_row, per_bin, light = [], [], []
    for letter in np.unique(nod[nod != "-"]):
        same = np.where(nod == letter)[0]
        for i, j in itertools.pairwise(same):
            scale = running_median(flux[i] / flux[j], 150 / row_px)
            diff, v = flux[i] - scale * flux[j], var[i] + scale**2 * var[j]
            binned = diff[:m].reshape(-1, n_bin).sum(axis=1)
            per_row.append(robust_sd(diff / np.sqrt(v)) ** 2)
            per_bin.append(robust_sd(binned / np.sqrt(binned_variance(v, corr, n_bin))) ** 2)
            light.append(np.nanmedian(flux[i]) + np.nanmedian(flux[j]))
    if not per_row:
        return Result("s8.7 errors", "warn", {"n_pairs": 0}, {}, "needs two frames of one nod")
    chi2_row, chi2_bin = float(np.nanmedian(per_row)), float(np.nanmedian(per_bin))
    value = {"chi2_row": chi2_row, "chi2_bin": chi2_bin, "n_pairs": len(per_row)}
    verdict = worst(grade(chi2_row, chi2_pass, row_fail), grade(chi2_bin, chi2_pass, bin_fail))
    if len(per_row) >= 9:
        by_light, third = np.array(per_row)[np.argsort(light)], len(light) // 3
        value["bright_over_faint"] = float(
            np.nanmedian(by_light[-third:]) / np.nanmedian(by_light[:third])
        )
        verdict = worst(verdict, grade(value["bright_over_faint"], ratio_pass, ratio_fail))
    return Result(
        "s8.7 errors",
        verdict,
        value,
        {
            "chi2_pass": chi2_pass,
            "row_fail": row_fail,
            "bin_fail": bin_fail,
            "ratio_pass": ratio_pass,
            "ratio_fail": ratio_fail,
        },
        f"reduced chi-square of consecutive same-nod frames, per row and per {n_bin} rows",
    )
