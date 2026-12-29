"""Step three, ``scattered_light``, against WARP and decanter v1.1.1.

The step is tested alone: it is given the reference output of step one, the
square of WARP's noise image as variance and WARP's step-two mask, on every
frame of the HIRES-Y, HIRES-J and WIDE cases. The order mask is the set of
apertures WARP traces on the flat, the one its own scattered-light fit masks.

v2 differs from the references on purpose: it subtracts one level per row,
the median of the row's pixels between the orders, and the slow offset of each
read-out channel, where WARP and v1.1.1 fit a smooth surface. So the tests are
not "same output". They are

* the two hard gates of the validation plan: the pixels between the orders
  end at zero (0.15 ADU) and swapping the pair flips the level, exactly;
* the same two on pixels the step was not allowed to read: gaps hidden from
  it, and the centre of the slit inside the orders;
* the size of the difference from WARP and v1.1.1;
* a frame reduced without a sky frame, which needs the surface of ``degree``;
* the offsets of the read-out channels: made-up ones, those of dark frames, and
  gaps hidden from the step.

The tests of the row levels and of the surface leave the channels out.
"""

from functools import cache, partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import binary_dilation
from scipy.stats import sigmaclip

from decanter.calib.aperture import ApertureSet
from decanter.v2 import scattered_light, sky_subtraction
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import GAIN, READ_NOISE
from decanter.v2.s3_scattered_light import (
    BLOCK,
    CHANNELS,
    HALO,
    SLOW_NOISE,
    _channel_offsets,
    _covariance,
    _halo,
    _minus_row_levels,
)
from tests.v2 import cases, v111
from tests.v2.cases import FRAME_IDS, FRAMES, SOURCES

# decanter v1.1.1, the reference these tests compare with
scatter_aperture_mask = v111.module("image2d.apscatter").scatter_aperture_mask

MARGIN = 2  # the default of scattered_light
GATE_ZERO = 0.15  # ADU left between the orders, validation plan check s3-zero
FIRST = [(c, 1) for c in cases.SCIENCE.values()]
HIRES_Y = cases.SCIENCE["quick_Y"]

_step = jax.jit(scattered_light, static_argnames=("margin", "degree", "channels"))
_rows = partial(_step, channels=None)  # the row levels alone


@cache
def _order_mask(case):
    """True inside the apertures WARP traces on the flat (no buffer added)."""
    apertures = ApertureSet.load(cases.warp_set(case).apdb_apsc)
    return scatter_aperture_mask(apertures, 2048, 2048, buffer=-0.5)


def _inputs(case, frame):
    """Step-one flux, with WARP's variance and step-two mask."""
    return cases.reference(case, frame, "s1")


def _level(flux, mask, order_mask, margin=MARGIN):
    """The level taken off each row, ``[y]``, without the channels; it must not vary along the row."""
    out = np.asarray(_rows(flux, flux * 0 + 1, mask, order_mask, margin=margin)[0])
    removed = flux - out
    assert np.array_equal(removed, np.broadcast_to(removed[:, :1], removed.shape))
    return removed[:, 0]


def _widen(order_mask, margin):
    return binary_dilation(order_mask, np.ones((1, 2 * margin + 1)))


def _span(where):
    """In each row, the pixels from the first to the last True."""
    return (np.cumsum(where, axis=1) > 0) & (np.cumsum(where[:, ::-1], axis=1)[:, ::-1] > 0)


def _between(order_mask, margin=MARGIN):
    """Pixels with a traced order on both sides, ``margin`` pixels clear of the orders."""
    orders = _widen(order_mask, margin)
    return _span(orders) & ~orders


def _gap_number(order_mask, margin=MARGIN):
    """For each pixel, how many orders lie to its left: the number of its gap."""
    orders = _widen(order_mask, margin).astype(int)
    starts = np.diff(orders, axis=1, prepend=0) == 1
    return np.cumsum(starts, axis=1)


def _clipped_mean(values):
    """Mean after symmetric 3-sigma clipping, the estimator of the validation plan."""
    return float(sigmaclip(values, 3, 3).clipped.mean())


def _zero_sample(case):
    """The pixels of check s3-zero: between the traced orders, 2 px clear, 10 to 2000."""
    sample = _between(_order_mask(case), 2)
    sample[:10] = sample[2001:] = False
    sample[:, :10] = sample[:, 2001:] = False
    return sample


def _blocks(image, sample, size=512, least=2000):
    """Clipped mean of ``image`` on ``sample`` in each ``size`` by ``size`` block."""
    means = []
    for y in range(0, 2048, size):
        for x in range(0, 2048, size):
            here = sample[y : y + size, x : x + size]
            if here.sum() >= least:
                means.append(_clipped_mean(image[y : y + size, x : x + size][here]))
    return np.array(means)


def _gap_scatter(image, judged, gap):
    """Rms of the clipped means of ``image`` on ``judged``, gap by gap in bands of 256 rows."""
    means = [
        _clipped_mean(image[y : y + 256][here])
        for number in np.unique(gap[judged])
        for y in range(0, 2048, 256)
        if (here := judged[y : y + 256] & (gap[y : y + 256] == number)).sum() > 400
    ]
    return np.sqrt(np.mean(np.square(means)))


def _binned(image, where, rows=16, columns=64, least=30):
    """Mean of ``image`` on ``where`` in bins of ``rows`` by ``columns``; NaN where too few."""
    values = np.where(where, image, np.nan)
    spread = 1.4826 * np.nanmedian(np.abs(values - np.nanmedian(values)))
    values = np.where(np.abs(values - np.nanmedian(values)) < 3 * spread, values, np.nan)
    values = values.reshape(2048 // rows, rows, 2048 // columns, columns)
    count = np.isfinite(values).sum(axis=(1, 3))
    return np.where(count >= least, np.nansum(values, axis=(1, 3)) / np.maximum(count, 1), np.nan)


def _row_profile(image, where, rows=16):
    """Mean of ``image`` on ``where`` in bins of ``rows`` rows, slow trend removed."""
    profile = _binned(image, where, rows, columns=2048, least=1)[:, 0]
    y = np.arange(profile.size)
    return profile - np.polyval(np.polyfit(y, profile, 4), y)


# --- hard gate: zero between the orders ----------------------------------------


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_between_the_orders_ends_at_zero(case, frame):
    """Check s3-zero. The references end 0.4 to 0.6 ADU high: their surface is too low."""
    flux, var, mask = _inputs(case, frame)
    after = np.asarray(_step(flux, var, mask, _order_mask(case))[0])
    reference = read_image(cases.need(case.product("s3", frame=frame)))
    sample = _zero_sample(case)
    assert abs(_clipped_mean(flux[sample])) > 1.0  # before: 1.1 to 3.3 ADU
    # the plan's gate is 0.15 ADU; measured: 0.007 at most
    assert abs(_clipped_mean(after[sample])) <= 0.01
    # 512 x 512 blocks: the plan fails a block above 1 ADU and does not grade smaller values
    worst = np.abs(_blocks(after, sample)).max()
    assert worst <= 0.15  # measured 0.09 (HIRES-Y), 0.03 (HIRES-J), 0.04 (WIDE)
    assert worst <= np.abs(_blocks(reference, sample)).max()
    # single read-out channels are off by 0.3 to 0.6 ADU, which no level per row removes
    rows = np.asarray(_rows(flux, var, mask, _order_mask(case))[0])
    assert worst < 0.3 * np.abs(_blocks(rows, sample)).max()  # 0.69, 0.21 and 0.78 ADU


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_gaps_the_step_never_saw_end_at_zero(case, frame):
    """Every second gap is hidden from the step, and judged afterwards."""
    flux, var, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    gap = _gap_number(order_mask)
    hidden = _between(order_mask) & (gap % 2 == 0)
    after = np.asarray(_step(flux, var, mask | hidden, order_mask)[0])
    judged = hidden & ~mask
    judged[:10] = judged[2001:] = False
    assert abs(_clipped_mean(flux[judged])) > 1.0
    assert abs(_clipped_mean(after[judged])) <= GATE_ZERO  # measured 0.02 to 0.05
    # gap by gap, in bands of 256 rows, against WARP on the same pixels
    reference = read_image(cases.need(case.product("s3", frame=frame)))
    assert _gap_scatter(after, judged, gap) <= _gap_scatter(reference, judged, gap)


# --- hard gate: swapping the pair -----------------------------------------------


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_swapping_the_pair_flips_the_level(case, frame):
    """Check s3-antisymmetry, exactly."""
    flux, var, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    after = np.asarray(_step(flux, var, mask, order_mask)[0])
    swapped = np.asarray(_step(-flux, var, mask, order_mask)[0])
    assert np.array_equal(swapped, -after)


# --- pixels the step may not read -----------------------------------------------


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_only_good_pixels_between_traced_orders_are_read(case, frame):
    """Check s3-wings (a): the star, bad pixels and the detector edges change nothing."""
    flux, var, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    read = _between(order_mask) & ~mask
    changed = np.where(read, flux, 2 * flux + 1e6)
    assert (~read).mean() > 0.7
    assert np.array_equal(_level(changed, mask, order_mask), _level(flux, mask, order_mask))
    # WARP's first and last flat aperture are stretched over the detector edges. A mask
    # of the traced slits alone leaves the edges outside every order, where untraced
    # orders put starlight (+-500 ADU in HIRES-Y). The step does not read them either.
    slits = cases.slit_map(case)[0] > 0
    edges = ~_span(slits)
    assert edges.mean() > 0.03
    assert np.array_equal(
        _level(np.where(edges, 1e6, flux), mask, slits), _level(flux, mask, slits)
    )
    # the surface of ``degree`` does not read them either: zeros, which its 5 sigma cut lets pass
    for orders, unread in ((order_mask, ~read), (slits, edges)):
        surface, again = (
            np.asarray(_rows(image, var, mask, orders, degree=2)[0])
            for image in (flux, np.where(unread, 0.0, flux))
        )
        assert np.array_equal(again[~unread], surface[~unread])
    # the channels look at the light inside the orders, for its halo, but at no bad pixel and no edge
    for orders, unread in ((order_mask, mask), (slits, edges)):
        ours, again = (
            np.asarray(_step(image, noise, mask, orders)[0])
            for image, noise in (
                (flux, var),
                (np.where(unread, 0.0, flux), np.where(mask, 0.0, var)),
            )
        )
        assert np.array_equal(again[~unread], ours[~unread])


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_row_levels_are_the_same_inside_the_orders(case, frame):
    """The centre of the slit, between the two nod positions, is never read.

    Its level along an order wanders by 0.8 to 1.1 ADU (bins of 16 rows) before
    the step and after WARP's surface. After the step 0.3 ADU is left in good
    seeing. In the HIRES-Y frame the wings of the star fill the slit (seeing of
    10 px), so the spectrum itself stays in the profile.
    """
    flux, var, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    after = np.asarray(_step(flux, var, mask, order_mask)[0])
    order_of, slit = cases.slit_map(case)
    along_slit = [
        np.median(flux[(order_of > 0) & (np.abs(slit - s) < 0.5)]) for s in range(-29, 30)
    ]
    middle = 0.5 * (np.argmin(along_slit) + np.argmax(along_slit)) - 29
    centre = (order_of > 0) & (np.abs(slit - middle) <= 4) & ~mask
    assert not (centre & _between(order_mask)).any()

    before, ours = (_row_profile(a, centre).std() for a in (flux, after))
    removed = np.sqrt(before**2 - ours**2)
    assert 0.7 < removed < 1.0  # the same 0.8 to 0.9 ADU in all three modes
    assert ours <= (0.75 if case is HIRES_Y else 0.35)

    # the row offset inside the orders is the level found between them
    level = _level(flux, mask, order_mask).reshape(-1, 16).mean(axis=1)
    level -= np.polyval(np.polyfit(np.arange(level.size), level, 4), np.arange(level.size))
    profile = _row_profile(flux, centre)
    assert 0.8 <= np.sum(profile * level) / np.sum(level * level) <= 1.1

    # also in the third of the orders furthest from any gap (HIRES-Y: no gap past x = 1250)
    numbers = np.unique(order_of[order_of > 0])
    far = centre & np.isin(order_of, numbers[2 * numbers.size // 3 :])
    before, ours = (_row_profile(a, far).std() for a in (flux, after))
    assert ours < 0.6 * before


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_the_wings_of_the_star_stay_out(case, frame):
    """A wider margin lowers the level by less than 4e-4 of the star's peak.

    Measured against a margin of 8 px: 0.28 ADU in HIRES-Y (seeing of 10 px,
    3.7e-4 of the peak), 0.13 ADU in HIRES-J and 0.00 in WIDE.
    """
    flux, _, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    peak = np.percentile(np.abs(flux[order_mask & ~mask]), 99.5)
    wide = _level(flux, mask, order_mask, margin=8)
    assert abs(np.mean(_level(flux, mask, order_mask) - wide)) < 4e-4 * peak


def _hidden_gap_scatter(flux, var, mask, order_mask, degree=None, channels=None, first=0):
    """Hide every second gap from the step; rms of what is left in them, gap by gap in bands of 256 rows."""
    gap = _gap_number(order_mask)
    hidden = _between(order_mask) & (gap % 2 == first)
    options = dict(degree=degree, channels=channels)
    after = np.asarray(_step(flux, var, mask | hidden, order_mask, **options)[0])
    judged = hidden & ~mask
    judged[:10] = judged[2001:] = False
    return _gap_scatter(after, judged, gap)


def _alone_and_paired(case, frame):
    """The object frame through step one without its sky frame, and with it (8 reads)."""
    cases.need(case.tree())  # its listfile says which frames are a pair
    obj, sky = (read_image(cases.need(case.raw(name))) for name in case.pairs[frame - 1])
    noise = READ_NOISE[8]
    alone = tuple(np.asarray(a) for a in sky_subtraction(obj, read_noise=noise)[:2])
    paired = sky_subtraction(obj, sky, read_noise=noise, sky_read_noise=noise, scale=1.0)
    paired = tuple(np.asarray(a) for a in paired[:2])
    mask = read_image(cases.need(case.product("s2", frame=frame))) > 0
    return alone, paired, mask


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_a_frame_without_a_sky_frame(case, frame):
    """The object frame alone: one positive star, and nothing has cancelled its scattered light.

    The step reads no pixel inside an order, so it needs no pair of nod
    positions, and the 3 to 13 ADU between the orders end at zero. But with
    the row levels alone the gaps still differ along the rows, by up to 2 ADU
    in a 512-pixel block. With ``degree=2`` they end where the object minus
    sky frame of the same pair ends with the row levels alone: gaps hidden
    from the step scatter by 0.72 against 1.03 ADU (HIRES-Y), 0.53 against
    0.57 (HIRES-J) and 0.42 against 0.46 (WIDE).
    """
    (raw, var), (pair, pair_var), mask = _alone_and_paired(case, frame)
    order_mask = _order_mask(case)
    sample = _zero_sample(case) & ~mask
    assert _clipped_mean(raw[sample]) > 3.0

    levels = np.asarray(_rows(raw, var, mask, order_mask)[0])
    assert abs(_clipped_mean(levels[sample])) <= GATE_ZERO  # measured 0.01
    assert np.abs(_blocks(levels, sample)).max() < 2.5  # measured 0.7, 2.1 and 1.4 ADU

    surface, var_out, mask_out = (
        np.asarray(a) for a in _rows(raw, var, mask, order_mask, degree=2)
    )
    assert np.array_equal(var_out, var) and np.array_equal(mask_out, mask)
    assert abs(_clipped_mean(surface[sample])) <= GATE_ZERO  # measured 0.01
    assert np.abs(_blocks(surface, sample)).max() < 0.8  # measured 0.7, 0.2 and 0.7 ADU
    assert np.array_equal(np.asarray(_rows(-raw, var, mask, order_mask, degree=2)[0]), -surface)

    with_levels = _hidden_gap_scatter(raw, var, mask, order_mask)
    with_surface = _hidden_gap_scatter(raw, var, mask, order_mask, degree=2)
    paired = _hidden_gap_scatter(pair, pair_var, mask, order_mask)
    assert with_surface < 1.1 * paired
    if case is not HIRES_Y:  # 1.55 and 0.94 ADU with the row levels alone; HIRES-Y 0.79
        assert with_surface < 0.5 * with_levels


def test_a_bright_star_without_a_sky_frame():
    """15,000 ADU at the peak: the scattered light of the star spans 13 ADU along the rows.

    Gaps hidden from the step scatter by 3.6 ADU with the row levels alone and
    by 1.3 ADU with ``degree=2``; in the object minus sky frame, 1.0 ADU.
    """
    case = cases.DEVELOPMENT["Y4"]
    (raw, var), (pair, pair_var), mask = _alone_and_paired(case, 1)
    order_mask = _order_mask(case)
    with_levels = _hidden_gap_scatter(raw, var, mask, order_mask)
    with_surface = _hidden_gap_scatter(raw, var, mask, order_mask, degree=2)
    assert with_levels > 3.0 and with_surface < 0.5 * with_levels
    assert with_surface < 1.4 * _hidden_gap_scatter(pair, pair_var, mask, order_mask)
    sample = _zero_sample(case) & ~mask
    after = np.asarray(_rows(raw, var, mask, order_mask, degree=2)[0])
    assert abs(_clipped_mean(after[sample])) <= GATE_ZERO  # measured 0.07


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_an_object_minus_sky_frame_does_not_need_the_surface(case, frame):
    """With ``degree=2`` hidden gaps end 4 % better (HIRES-Y) and 19 and 24 % worse."""
    flux, var, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    with_levels = _hidden_gap_scatter(flux, var, mask, order_mask)
    with_surface = _hidden_gap_scatter(flux, var, mask, order_mask, degree=2)
    assert with_surface > 0.9 * with_levels


def test_hits_between_the_orders_do_not_carry_the_level():
    flux, _, mask = _inputs(HIRES_Y, 1)
    order_mask = _order_mask(HIRES_Y)
    read = _between(order_mask) & ~mask
    level = _level(flux, mask, order_mask)
    # five hits of 10,000 ADU among the 110 pixels of every row
    rng = np.random.default_rng(3)
    hit = np.zeros_like(read)
    for y in range(2048):
        hit[y, rng.choice(np.flatnonzero(read[y]), 5, replace=False)] = True
    struck = np.where(hit, flux + 1e4, flux)
    shift = _level(struck, mask, order_mask) - level
    assert 0 < shift.mean() < 0.5 and shift.max() < 3.0  # a mean would move by 450 ADU


# --- what is and is not removed -------------------------------------------------


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_a_known_level_is_removed(case, frame):
    """Check s3-wings (b), as far as the step goes.

    Anything added that is the same along a row comes off in full: a pedestal,
    a slope along ``y``, a bump, a pattern from row to row. With ``degree``
    set a slope along ``x`` comes off as well, where there are gaps on both
    sides.
    """
    flux, var, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    after = np.asarray(_step(flux, var, mask, order_mask)[0])
    y = np.arange(2048.0)[:, None]
    rows = np.random.default_rng(5).normal(0, 1.2, (2048, 1))
    added = 5.0 + 5.0 * (y / 2047 - 0.5) + 3.0 * np.exp(-0.5 * ((y - 900) / 255) ** 2) + rows
    again = np.asarray(_step(flux + added, var, mask, order_mask)[0])
    assert np.abs(again - after).max() < 1e-9

    slope = 2.0 * (np.arange(2048.0)[None, :] / 2047 - 0.5)  # 2 ADU across the detector
    read = _between(order_mask) & ~mask
    plane = slope + 5.0 * (y / 2047 - 0.5) * (1 + slope)  # tilted and twisted
    after = np.asarray(_rows(flux, var, mask, order_mask, degree=1)[0])
    again = np.asarray(_rows(flux + plane, var, mask, order_mask, degree=1)[0])
    x = np.arange(2048)[None, :]
    inside = _span(read)
    left_in = (again - after)[inside]  # of a plane spanning 10 ADU; measured 0.01 ADU rms
    assert left_in.std() < 0.02 and np.abs(left_in).max() < 0.3

    # the plan's own case: a plane of 5 ADU and a bump of 3 ADU, 600 px wide. Its lines are
    # 0.3 ADU rms (pass) and 1 (fail); degree 2 leaves 0.23 (HIRES-Y), 0.38 and 0.40 ADU.
    bump = 3.0 * np.exp(-0.5 * (((x - 600) / 255) ** 2 + ((y - 1000) / 255) ** 2))
    after = np.asarray(_rows(flux, var, mask, order_mask, degree=2)[0])
    again = np.asarray(_rows(flux + 2.5 * slope + bump, var, mask, order_mask, degree=2)[0])
    assert (again - after)[inside].std() < 0.5


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_level_against_the_reference_surface(case, frame):
    """Check s3-vs-warp, inside the slits, where the reference fit had pixels on both sides.

    v2 is 0.4 to 0.6 ADU above the reference, which is low by that much. The
    scatter of the difference, 1.2 to 1.5 ADU, is the row offsets the surface
    cannot follow: averaged over 129 rows it falls to 0.5 to 0.8 ADU.
    """
    flux, _, mask = _inputs(case, frame)
    order_mask = _order_mask(case)
    surface = read_image(cases.need(case.product("s3_scatter", frame=frame)))
    level = _level(flux, mask, order_mask)

    read = _between(order_mask) & ~mask
    order_of, _ = cases.slit_map(case)
    compared = (order_of > 0) & _span(read)
    difference = (level[:, None] - surface)[compared]
    assert 0.2 <= np.median(difference) <= 0.8
    assert 1.0 < difference.std() < 2.0 and np.abs(difference).max() < 7.0

    smooth = np.convolve(np.pad(level, 64, mode="edge"), np.ones(129) / 129, mode="valid")
    difference = (smooth[:, None] - surface)[compared]
    assert 0.2 <= np.median(difference) <= 0.8 and difference.std() < 1.0


def test_warp_and_v111_are_the_same_reference():
    """So a comparison with WARP's files of these steps, here or in the tests of step five, is one
    with v1.1.1's too."""
    for case, frame in FRAMES:
        files = [(key, None) for key in ("s2", "s3", "s3_scatter", "s4", "s5")]
        for key, order in files + [("s8", order) for order in case.orders]:
            paths = (case.product(key, source=s, frame=frame, order=order) for s in SOURCES)
            warp, v111 = (read_image(cases.need(path)) for path in paths)
            assert np.array_equal(warp, v111), (case.name, frame, key, order)


# --- a night ---------------------------------------------------------------------


def test_level_follows_the_pedestal_through_a_night():
    """Check s3-night on the first 16 frames of ``Y4`` (8 raw pairs, both ways).

    The pedestal runs from -10 to +10 ADU and flips with the order of the
    pair; the star peaks at 15,000 ADU.
    """
    case = cases.DEVELOPMENT["Y4"]
    order_mask = _order_mask(case)
    sample = _zero_sample(case)
    pedestal, level, left = [], [], []
    for frame in range(1, 17):
        obj, sky = (read_image(cases.need(case.raw(name))) for name in case.pairs[frame - 1])
        mask = read_image(cases.need(case.product("s2", frame=frame))) > 0
        flux = obj - sky
        rows = _level(flux, mask, order_mask)
        pedestal.append(_clipped_mean(flux[sample]))
        level.append(np.median(rows))
        left.append(_clipped_mean((flux - rows[:, None])[sample]))
    pedestal, level, left = np.array(pedestal), np.array(level), np.array(left)
    assert np.ptp(pedestal) > 10
    slope = np.polyfit(pedestal, level, 1)[0]
    assert 0.9 <= slope <= 1.1
    assert np.abs(left).max() <= GATE_ZERO  # zero in every frame
    assert abs(left[0::2].mean() - left[1::2].mean()) <= 0.3  # nothing that flips with the pair


# --- the offsets of the read-out channels ----------------------------------------

#: The variance of a pixel without light in the difference of two frames of 8 reads.
DARK = 2 * (READ_NOISE[8] / GAIN) ** 2


def _star_places(case):
    """Where the star falls at both nods, 11 pixels wide, order by order: in channels with gaps."""
    order_of, slit = cases.slit_map(case)
    read = _between(_order_mask(case)).reshape(2048, CHANNELS, 64).sum(axis=(0, 2)) > 2000
    read = np.repeat(read, 64)[None, :]
    numbers = np.unique(order_of[order_of > 0])
    return [
        place
        for number in numbers
        for nod in (-18, 15)
        if (place := (order_of == number) & (np.abs(slit - nod) <= 5) & read).any(axis=1).sum()
        > 1500
    ]


def _slow_scatter(image, places):
    """What is left at the star's place, in means of 64 rows, less a cubic along each order."""
    left = []
    for place in places:
        count = place.sum(axis=1)
        means = np.where(place, image, 0).sum(axis=1).reshape(-1, 64).sum(axis=1)
        full = count.reshape(-1, 64).min(axis=1) > 5
        block = np.flatnonzero(full)
        means = means[full] / count.reshape(-1, 64).sum(axis=1)[full]
        left.append(means - np.polyval(np.polyfit(block, means, 3), block))
    return np.concatenate(left)


def _channel_noise(rng):
    """Offsets of 32 channels with the power ``SLOW_NOISE * DARK / frequency``, as an image."""
    white = np.fft.rfft(rng.normal(size=(CHANNELS, 8192)))
    frequency = np.fft.rfftfreq(8192)
    white[:, 1:] *= np.sqrt(SLOW_NOISE * DARK / frequency[1:])
    white[:, 0] = 0
    return np.repeat(np.fft.irfft(white)[:, :2048].T, 64, axis=1)


def test_covariance_is_that_of_the_noise():
    """The covariance the estimate rests on, against made-up noise with a power of 1 / frequency."""
    rng = np.random.default_rng(2)
    noise = np.concatenate([_channel_noise(rng)[:, ::64] for _ in range(40)], axis=1)
    blocks = noise.reshape(-1, BLOCK, noise.shape[1]).mean(axis=1)
    apart = lambda k: np.mean((blocks[k:] - blocks[: blocks.shape[0] - k]) ** 2)  # noqa: E731
    expected = SLOW_NOISE * DARK * _covariance(2048 // BLOCK)[0]
    for k in (1, 4, 16, 64):  # as the mean square of a difference: 0.14 to 0.42 ADU squared
        assert apart(k) == pytest.approx(2 * (expected[0] - expected[k]), rel=0.05)


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_made_up_channel_noise_is_found(case):
    """Channel noise as dark frames have it, with row offsets and read noise on top, judged where
    the star falls: pixels the step never reads.

    Means of 64 rows there scatter by 0.39 ADU with the row levels alone and by 0.27 with the
    channels; read noise by itself leaves 0.20. The estimate is of the right size: what it takes
    off is there, 1.01 to 1.03 times. (In spectra of stars 0.8 to 0.95 of it is.)
    """
    rng = np.random.default_rng(1)
    order_mask, places = _order_mask(case), _star_places(case)
    var, mask = np.full((2048, 2048), DARK), np.zeros((2048, 2048), bool)
    before, after = [], []
    for _ in range(3):
        image = rng.normal(scale=np.sqrt(DARK), size=mask.shape) + rng.normal(size=(2048, 1))
        image += _channel_noise(rng)
        before.append(_slow_scatter(np.asarray(_rows(image, var, mask, order_mask)[0]), places))
        after.append(_slow_scatter(np.asarray(_step(image, var, mask, order_mask)[0]), places))
    before, after = np.concatenate(before), np.concatenate(after)
    assert after.std() < 0.78 * before.std()  # measured 0.71, 0.71 and 0.67
    taken = before - after
    assert np.sum(taken * before) / np.sum(taken**2) == pytest.approx(1, abs=0.08)


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_dark_frames_have_less_slow_noise(case):
    """The real noise: four pairs of dark frames (8 reads, 200 s), read as if they held a star.

    Means of 64 rows at its place go from 0.48 to 0.35 ADU in HIRES-Y, 0.47 to 0.36 in HIRES-J and
    0.47 to 0.33 in WIDE.
    """
    frames = [read_image(path) for path in cases.raw_frames("2025_08_07", range(53482, 53490))]
    order_mask, places = _order_mask(case), _star_places(case)
    before, after = [], []
    for first, second in zip(frames[::2], frames[1::2], strict=True):
        flux, var, _ = (
            np.asarray(a)
            for a in sky_subtraction(
                first, second, read_noise=READ_NOISE[8], sky_read_noise=READ_NOISE[8], scale=1.0
            )
        )
        mask = np.abs(flux - np.median(flux)) > 6 * np.sqrt(var)
        for step, left in ((_rows, before), (_step, after)):
            image = np.asarray(step(flux, var, mask, order_mask)[0])
            left.append(_slow_scatter(np.where(mask, 0, image), places))
    assert np.concatenate(after).std() < 0.82 * np.concatenate(before).std()


@pytest.mark.parametrize("case, frame", FIRST, ids=list(cases.SCIENCE))
def test_channels_make_hidden_gaps_flatter(case, frame):
    """Every second gap is hidden. The channels, measured on the other gaps, are right there too:
    the hidden ones scatter 0.82 to 0.88 times as much as with the row levels alone."""
    flux, var, mask = _inputs(case, frame)
    for first in (0, 1):
        given = flux, var, mask, _order_mask(case)
        rows = _hidden_gap_scatter(*given, first=first)
        assert _hidden_gap_scatter(*given, first=first, channels=CHANNELS) < 0.93 * rows


def test_channels_without_a_gap_are_left_alone():
    """In HIRES-Y there is no room between the orders right of column 1300."""
    flux, var, mask = _inputs(HIRES_Y, 1)
    order_mask = _order_mask(HIRES_Y)
    empty = ~(_between(order_mask) & ~mask).reshape(2048, CHANNELS, 64).any(axis=(0, 2))
    assert empty[20:].sum() >= 10
    taken = np.asarray(
        _rows(flux, var, mask, order_mask)[0] - _step(flux, var, mask, order_mask)[0]
    )
    taken = taken[:, 32::64][:, empty]
    assert np.abs(taken - taken[:, :1]).max() < 1e-9  # only the mean of the row, the same in all
    assert taken[:, 0].std() < 1.0


def _raw_pairs(case, frames):
    """The pairs of these frames through step one, nod A positive: the image and its variance."""
    for frame in frames:
        obj, sky = (cases.need(case.raw(name)) for name in case.pairs[frame - 1])
        if fits.getheader(obj)["NODPOS"][0] == "B":
            obj, sky = sky, obj
        noise = READ_NOISE[8]
        yield sky_subtraction(
            read_image(obj), read_image(sky), read_noise=noise, sky_read_noise=noise, scale=1.0
        )[:2]


@pytest.mark.parametrize("name, pairs, limit", (("W1", 16, 3e-4), ("Y4", 8, 4.5e-4)))
def test_what_the_channels_take_off_a_star(name, pairs, limit):
    """Stars of 2,000 and 12,000 ADU at the peak. The offsets are new in every pair; what repeats is
    light of the star that lands between the orders and passes for an offset.

    In means of 64 rows it is 1.8e-4 of the star's light at its place on ``W1``, 4.2e-4 if the
    star's halo is not taken off first, and 3.6e-4 on ``Y4``. The fixed pattern that the spectra
    have there in any case is ten times larger.
    """
    case = cases.DEVELOPMENT[name]
    order_mask, places = _order_mask(case), _star_places(case)[::2]  # nod A
    mask, taken, star = np.zeros((2048, 2048), bool), [], []
    for flux, var in _raw_pairs(case, range(1, 2 * pairs, 2)):
        rows, full = (np.asarray(step(flux, var, mask, order_mask)[0]) for step in (_rows, _step))
        taken.append(_slow_scatter(rows - full, places))
        star.append(np.median(np.concatenate([rows[place] for place in places])))
    taken, star = np.array(taken), np.mean(star)
    assert star > 300 and np.abs(taken).max() < 3  # ADU
    by_chance = taken.var(axis=0, ddof=1).mean() / len(taken)
    repeats = np.sqrt(max(np.mean(taken.mean(axis=0) ** 2) - by_chance, 0))
    assert repeats < limit * star


@pytest.mark.parametrize("name", ("W1", "Y4"))
def test_the_halo_is_what_lies_between_the_orders(name):
    """The light found there goes with ``_halo``: 1.02 and 1.01 times, fitted pair by pair."""
    case = cases.DEVELOPMENT[name]
    order_mask = _order_mask(case)
    read, mask, found = _between(order_mask), np.zeros((2048, 2048), bool), []
    for flux, var in _raw_pairs(case, range(1, 9, 2)):
        rows = _rows(flux, var, mask, order_mask)[0]
        clean = read & np.asarray(rows**2 < 25 * var)
        halo = _minus_row_levels(_halo(jnp.where(order_mask, rows, 0.0)), clean, jnp.nanmean)
        rows, halo, var = (np.asarray(a)[clean] for a in (rows, halo, var))
        found.append(np.sum(rows * halo / var) / np.sum(halo**2 / var))
    assert np.mean(found) == pytest.approx(1, abs=0.25)
    # a source of light 1 at one pixel
    light = np.zeros((1, 200))
    light[0, 100] = 1
    halo = np.asarray(_halo(light))[0]
    assert halo[117] == halo[83] == pytest.approx(HALO) and not halo[91:110].any()
    assert halo[134] / HALO == pytest.approx(2**-1.6)


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_a_star_without_noise_is_left_as_it_is(case):
    """With its halo between the orders, and nothing else there. As in a pair, with the star at both
    nods, and as in an object minus an empty sky frame. The row levels alone take 1.2e-4 to 1.1e-3
    of the star's peak for a level."""
    flux, _, mask = _inputs(case, 1)
    order_mask = _order_mask(case)
    pair = np.where(order_mask & ~mask, flux, 0.0)
    for star in (pair, np.maximum(pair, 0)):
        image = np.where(order_mask, star, np.asarray(_halo(star)))
        var = np.abs(image) / cases.PIXEL_GAIN + DARK
        after = np.asarray(_step(image, var, mask, order_mask)[0])
        peak = np.percentile(star, 99.5)
        assert np.abs(after - star)[order_mask].max() < 1e-5 * peak  # measured 0.8e-6 to 7.7e-6


def test_offsets_lie_on_their_own_rows():
    """A wave of 512 rows in every channel comes back weaker but in phase."""
    read = _between(_order_mask(HIRES_Y))
    all_along = read.reshape(-1, BLOCK, CHANNELS, 64).any(axis=(1, 3)).mean(axis=0) > 0.9
    wave = np.exp(2j * np.pi * (np.arange(2048) + 0.5) / 512)
    image = np.broadcast_to(wave.imag[:, None], read.shape)
    offsets = _channel_offsets(image, np.full(read.shape, DARK), read, CHANNELS)
    offsets = np.asarray(offsets)[:, ::64][:, all_along]
    along = (offsets * wave.conj()[:, None]).mean(axis=0)
    assert np.abs(along.imag).min() > 0.1  # of 0.5
    assert abs(np.mean(along.real / along.imag)) < 0.03  # measured 0.005; one block off is 0.1


def test_the_channels_run_under_jit_and_grad():
    order_mask = np.zeros((64, 128), bool)
    order_mask[:, :2] = order_mask[:, 60:70] = order_mask[:, -2:] = True
    rng = np.random.default_rng(4)
    flux, mask = rng.normal(size=order_mask.shape) + 0.5 * (np.arange(128) > 63), order_mask * False
    var = np.ones(flux.shape)
    options = dict(margin=1, channels=2)
    plain = scattered_light(flux, var, mask, order_mask, **options)
    jitted = _step(flux, var, mask, order_mask, **options)
    assert np.allclose(plain[0], jitted[0], atol=1e-12) and plain[0].dtype == jnp.float64

    def total(flux):
        return (scattered_light(flux, var, mask, order_mask, **options)[0] ** 2).sum()

    direction = rng.normal(size=flux.shape)
    along = np.sum(np.asarray(jax.grad(total)(jnp.asarray(flux))) * direction)
    central = (total(flux + 1e-5 * direction) - total(flux - 1e-5 * direction)) / 2e-5
    assert np.isclose(along, central, rtol=1e-6, atol=0.0)


# --- small images, by hand -------------------------------------------------------


def _small():
    order_mask = np.zeros((6, 12), bool)
    # two orders; with a margin of 1, columns 4 to 6 lie between them
    order_mask[:, 1:3] = order_mask[:, 8:10] = True
    order_mask[4] = True  # a row that is all order
    order_mask[5, 8:10] = False  # a row with one order only: nothing lies between two
    flux = np.arange(72.0).reshape(6, 12)
    mask = np.zeros((6, 12), bool)
    mask[1, 4] = True
    mask[3, 4:7] = True  # every pixel between the orders is bad
    return flux, mask, order_mask


def test_a_small_image_by_hand():
    flux, mask, order_mask = _small()
    var = np.full(flux.shape, 4.0)
    out, var_out, mask_out = (
        np.asarray(a) for a in scattered_light(flux, var, mask, order_mask, margin=1, channels=None)
    )
    level = flux[:, 0] - out[:, 0]
    assert np.array_equal(out, flux - level[:, None])
    # rows 0 and 2: the median of columns 4, 5 and 6; row 1: of 5 and 6;
    # rows 3 to 5: nothing to read
    assert np.array_equal(level, [5.0, 17.5, 29.0, 0.0, 0.0, 0.0])
    assert np.array_equal(var_out, var) and np.array_equal(mask_out, mask)
    wider = (
        flux[:, 0]
        - np.asarray(scattered_light(flux, var, mask, order_mask, margin=0, channels=None)[0])[:, 0]
    )
    # columns 3 to 7: row 1 has 15, 17, 18, 19 left and row 3 has 39 and 43
    assert np.array_equal(wider, [5.0, 17.5, 29.0, 41.0, 0.0, 0.0])


def test_runs_under_jit_and_grad():
    flux, mask, order_mask = _small()
    var = np.full(flux.shape, 4.0)
    plain = scattered_light(flux, var, mask, order_mask, margin=1, channels=None)
    jitted = _step(flux, var, mask, order_mask, margin=1, channels=None)
    assert all(np.array_equal(a, b) for a, b in zip(plain, jitted, strict=True))
    assert [a.dtype for a in plain] == [jnp.float64, jnp.float64, jnp.bool_]

    def total(flux):
        return scattered_light(flux, var, mask, order_mask, margin=1, channels=None)[0].sum()

    gradient = np.asarray(jax.grad(total)(jnp.asarray(flux)))
    expected = np.ones((6, 12))
    expected[0, 5] -= 12  # the median pixel carries the level of all 12 pixels of its row
    expected[1, 5:7] -= 6  # two pixels share it
    expected[2, 5] -= 12
    assert np.array_equal(gradient, expected)  # and 1, not NaN, in the rows with nothing to read


def _small_surface():
    order_mask = np.zeros((30, 40), bool)
    order_mask[:, :2] = order_mask[:, 18:22] = order_mask[:, -2:] = True  # three orders, two gaps
    y, x = np.mgrid[0:30, 0:40].astype(float)
    rows = np.random.default_rng(7).normal(0, 3, (30, 1))
    flux = rows + 0.3 * x - 0.2 * y + 0.01 * x * y - 0.004 * x**2
    return flux, np.ones_like(flux), np.zeros(flux.shape, bool), order_mask


def test_a_small_surface_by_hand():
    flux, var, mask, order_mask = _small_surface()
    out = np.asarray(
        scattered_light(flux, 1e6 * var, mask, order_mask, margin=1, degree=2, channels=None)[0]
    )
    assert np.abs(out[:, 3:37]).max() < 1e-9  # row levels and a polynomial of degree 2: all of it
    # beyond the first and last pixel between the orders (columns 3 and 36) the surface is held
    assert np.allclose(out[:, 37:], (flux - flux[:, 36:37])[:, 37:], atol=1e-9)
    assert np.allclose(out[:, :3], (flux - flux[:, 3:4])[:, :3], atol=1e-9)
    # with the row levels alone the surface stays in
    assert (
        np.abs(
            np.asarray(scattered_light(flux, var, mask, order_mask, margin=1, channels=None)[0])
        ).max()
        > 2
    )


@pytest.mark.parametrize("degree", (None, 2))
def test_a_nan_that_is_not_read_does_not_spread(degree):
    """With and without ``jax.jit``, whose compiler drops a NaN of zero weight by itself."""
    flux, var, mask, order_mask = _small_surface()
    mask[4, 10] = True
    holes = flux.copy()
    holes[4, 10] = holes[7, 19] = np.nan  # a bad pixel, and a pixel inside an order
    for step in (scattered_light, _step):
        clean, out = (
            np.asarray(
                step(image, 1e6 * var, mask, order_mask, margin=1, degree=degree, channels=None)[0]
            )
            for image in (flux, holes)
        )
        assert np.array_equal(out, np.where(np.isnan(holes), np.nan, clean), equal_nan=True)


def test_the_surface_runs_under_jit_and_grad():
    flux, var, mask, order_mask = _small_surface()
    var = 1e6 * var
    plain = scattered_light(flux, var, mask, order_mask, margin=1, degree=2, channels=None)
    jitted = _step(flux, var, mask, order_mask, margin=1, degree=2, channels=None)
    assert np.allclose(plain[0], jitted[0], atol=1e-9) and plain[0].dtype == jnp.float64

    def total(flux):
        return (
            scattered_light(flux, var, mask, order_mask, margin=1, degree=2, channels=None)[0] ** 2
        ).sum()

    # off the exact polynomial, the gradient along one direction is that of a central
    # difference (measured: to 3e-10)
    at = jnp.asarray(flux + 0.1 * np.sin(flux))
    direction = np.random.default_rng(0).normal(size=flux.shape)
    along = np.sum(np.asarray(jax.grad(total)(at)) * direction)
    central = (total(at + 1e-5 * direction) - total(at - 1e-5 * direction)) / 2e-5
    assert np.isclose(along, central, rtol=1e-6, atol=0.0)


# --- step file and plot ----------------------------------------------------------


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_file_and_plot(case):
    order_mask = _order_mask(case)
    sample = _zero_sample(case)
    for frame, (obj, sky) in enumerate(case.pairs, start=1):
        flux, var, mask = _inputs(case, frame)
        after, var_out, mask_out = (np.asarray(a) for a in _step(flux, var, mask, order_mask))
        scatter = _level(flux, mask, order_mask)
        write_step(case.outdir, obj, "s3", flux=after, var=var_out, mask=mask_out)
        if frame == 1:
            surface = read_image(cases.need(case.product("s3_scatter")))
            reference = read_image(cases.need(case.product("s3")))
            numbers = tuple(_clipped_mean(a[sample]) for a in (flux, after, reference))
            shown = flux, after, scatter, surface, mask, f"NO1 ({obj} − {sky})"  # noqa: RUF001
    _plot(case, *shown, numbers)


def _plot(case, before, after, scatter, surface, mask, frame, numbers):
    """Before and after between the orders, and the level taken off each row."""
    vp = cases.vplot()
    order_mask = _order_mask(case)
    read = _between(order_mask) & ~mask
    maps = [_binned(image, read) for image in (before, after)]
    reach = float(np.nanpercentile(np.abs(maps[0]), 99))
    look = dict(kind="div", extent=(0, 2048, 0, 2048), vmin=-reach, vmax=reach)

    widths = dict(width_ratios=[1, 1.22, 0.8])
    fig, (left, middle, right) = vp.figure(ncols=3, sharey=True, gridspec_kw=widths)
    vp.image(left, maps[0], title="before, between the orders", colorbar=False, **look)
    vp.image(middle, maps[1], title="after", label="counts [ADU]", ylabel="", **look)

    y = np.arange(2048)
    theirs = np.array([surface[row][order_mask[row]].mean() for row in y])
    right.plot(scatter, y, color=vp.V2, lw=0.6, label="v2")
    right.plot(theirs, y, color=vp.WARP, lw=2.2, label="WARP")
    right.plot(theirs, y, color=vp.V111, lw=1.0, ls=(0, (4, 3)), label="v1.1.1")
    right.axvline(0, color=vp.INK2, lw=0.8)
    right.set_xlabel("level removed [ADU]")
    right.set_title("what is taken off each row", loc="left")
    frame_look = dict(frameon=True, facecolor=vp.SURFACE, edgecolor="none", framealpha=0.85)
    right.legend(loc="lower right", handlelength=1.4, **frame_look)
    right.set_ylim(0, 2048)

    what = "Between the orders, 16 rows by 64 columns per bin (blank: no such pixels): each row and channel loses its level"
    was, now, reference = (round(n, 2) + 0.0 for n in numbers)  # no "-0.00"
    stat = f"mean {was:+.2f} → {now:+.2f} ADU (WARP, v1.1.1: {reference:+.2f})"
    vp.header(
        fig, test=case.name, frame=frame, step="s3", name="scattered_light", what=what, stat=stat
    )
    vp.save(fig, cases.PLOTS, test=case.name, step="s3")
