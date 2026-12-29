"""Step two, ``cosmic_ray_mask``, against WARP and decanter v1.1.1.

Step two is deliberately not WARP's detector, so the masks are not compared
pixel for pixel. The checks are those of the image-step validation notes
(``qa/decanter_v2_validation/image_steps/REPORT.md``), and more that were
added here.

The last test writes the ``_s2`` step files and the one plot of each case.
"""

from functools import cache, lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import ndimage

from decanter.v2 import cosmic_ray_mask, sky_subtraction
from decanter.v2.io import read_image, write_step
from decanter.v2.s1_sky_subtraction import GAIN
from decanter.v2.s2_cosmic_ray_mask import ALONG_DISPERSION, ALONG_SLIT, _median
from tests.v2 import cases
from tests.v2.cases import FRAME_IDS, FRAMES, PIXEL_GAIN, SOURCES

CASES = list(cases.SCIENCE.values())
CASE_IDS = list(cases.SCIENCE)
#: Where the star is on the slit in a HIRES-Y frame (both nods), and the 2
#: pixels at each centre, as the validation notes define them.
STAR_WINDOWS = ((-23.5, -14.0), (10.5, 20.0))
STAR_CENTRES = ((-19.7, -17.7), (14.3, 16.3))

_cosmic_ray_mask = jax.jit(cosmic_ray_mask)


@lru_cache(maxsize=4)
def _raw(case, name):
    return read_image(cases.need(case.raw(name)))


_pair = lru_cache(maxsize=5)(cases.raw_pair)  # the quick tier has five frames


@cache
def _calibration(case):
    """The static bad-pixel map, the flat, the order of each pixel (0 outside
    the slits) and its slit position, from the case's calibration set."""
    static = read_image(cases.warp_set(case).static_bp_mask) != 0
    return static, cases.flat(case), *cases.slit_map(case)


def _steps(case, obj, sky, keywords):
    """Steps one and two on a pair of raw images: flux, variance and the hits
    (the mask of step two without the static bad pixels)."""
    static, flat, _, _ = _calibration(case)
    flux, var, mask = sky_subtraction(obj, sky, **keywords)
    mask = np.asarray(_cosmic_ray_mask(flux, var, mask, static, flat)[2])
    assert mask[static].all()
    return np.asarray(flux), np.asarray(var), mask & ~static


@lru_cache(maxsize=5)
def _frame(case, i):
    """Steps one and two on frame ``i`` of a case."""
    return _steps(case, *_pair(case, i))


def _reference(case, i, source):
    """The reference hits of a frame, and those of 20 sigma or more."""
    hits = read_image(cases.need(case.product("s2_cosmic_rays", source=source, frame=i))) > 0
    noise_path = case.product("s2_noise", source=source, frame=i)
    noise = read_image(noise_path)
    residual = read_image(noise_path.with_name(noise_path.name.replace("noise_", "mf2_")))
    return hits, hits & (np.abs(residual) >= 20 * noise)


def _in_windows(slit, windows):
    return np.logical_or.reduce([(slit > low) & (slit < high) for low, high in windows])


@cache
def _star(case, i):
    """Where the star is in a frame, from the frame itself: the pixels of the
    slits where the median profile along the slit is above a tenth of its peak
    (both nods), and the 2 pixels at each peak."""
    flux, _, _ = _frame(case, i)
    static, _, order_map, slit = _calibration(case)
    in_slit = (order_map > 0) & ~static
    edges = np.arange(-30.0, 30.5, 0.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    bins = np.digitize(slit[in_slit], edges) - 1
    profile = np.array([np.median(flux[in_slit][bins == b]) for b in range(len(centres))])
    windows, peaks = [], []
    for sign in (+1, -1):
        trace = sign * profile
        low = high = peak = int(trace.argmax())
        while low > 0 and trace[low - 1] > 0.1 * trace[peak]:
            low -= 1
        while high < len(trace) - 1 and trace[high + 1] > 0.1 * trace[peak]:
            high += 1
        windows.append((centres[low] - 0.25, centres[high] + 0.25))
        peaks.append((centres[peak] - 1.0, centres[peak] + 1.0))
    return in_slit & _in_windows(slit, windows), in_slit & _in_windows(slit, peaks)


@cache
def _only_in_this_exposure(case):
    """True where what a pixel of frame 1 has above its column neighbours is
    not there again in the next exposure at the same nod position.

    A cosmic ray is in one exposure only. A pixel whose response differs from
    its neighbours', a hot pixel and the core of a spectral line are there
    again in the next exposure. "There again" is half of it or more, with the
    same sign, in whichever of the two raw frames (object or sky) has more of
    it; the next exposure is scaled to the flux of this one.
    """
    most, again = 0.0, False
    for name, next_name in zip(case.pairs[0], case.following, strict=True):
        this, following = _raw(case, name), _raw(case, next_name)
        smooth, smooth_next = (ndimage.median_filter(a, size=(17, 1), mode="nearest") for a in (this, following))
        scale = np.clip(smooth / np.where(smooth_next > 1.0, smooth_next, 1.0), 0.5, 2.0)
        excess, excess_next = this - smooth, scale * (following - smooth_next)
        larger = np.abs(excess) > most
        again = np.where(larger, (excess * excess_next > 0) & (np.abs(excess_next) >= 0.5 * np.abs(excess)), again)
        most = np.maximum(most, np.abs(excess))
    return ~again


# --- against the WARP and v1.1.1 products -----------------------------------


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, i", FRAMES, ids=FRAME_IDS)
def test_strong_reference_hits_are_flagged(case, i, source):
    static = _calibration(case)[0]
    mask = _frame(case, i)[2] | static
    reference, strong = _reference(case, i, source)
    # WIDE: a brighter star, where the reference flags pixels that are not hits
    # (test_reference_flags_left_out_are_not_hits)
    assert mask[strong].mean() >= (0.95 if case.mode == "WIDE" else 0.99)
    assert mask[reference].mean() >= (0.94 if case.mode == "WIDE" else 0.99)


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_reference_check_catches_a_wrong_mask(case):
    mask = _frame(case, 1)[2] | _calibration(case)[0]
    strong = _reference(case, 1, "warp")[1]
    assert np.roll(mask, 1, axis=1)[strong].mean() < 0.5  # one pixel off
    assert mask.T[strong].mean() < 0.05  # transposed


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_reference_flags_left_out_are_not_hits(case):
    # v2 leaves out 2 to 12 reference flags per frame. Most of them are there
    # again in the next exposure at the same nod, so they are not cosmic rays:
    # pixels of odd response on the star, and the star's own structure.
    hits = _frame(case, 1)[2]
    static = _calibration(case)[0]
    reference = _reference(case, 1, "warp")[0] & ~static
    left_out = reference & ~hits
    real = left_out & _only_in_this_exposure(case)
    assert real.sum() <= 5
    assert real.sum() <= 0.01 * reference.sum()


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_extra_flags_are_hits(case):
    # v2 flags 1.6 to 3 times as many pixels as the reference. The extra ones
    # are in this exposure only, almost as often as the reference's own flags
    # are, although they are weaker and noise hides more of the comparison.
    hits = _frame(case, 1)[2]
    static, _, order_map, _ = _calibration(case)
    in_slit = (order_map > 0) & ~static
    reference = _reference(case, 1, "warp")[0] & in_slit
    extra = hits & in_slit & ~reference
    only = _only_in_this_exposure(case)
    assert extra.sum() > 0.5 * reference.sum()
    assert only[extra].mean() > max(0.80, only[reference].mean() - 0.10)
    assert only[extra & ~_star(case, 1)[0]].mean() > 0.87


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, i", FRAMES, ids=FRAME_IDS)
def test_count_is_within_a_few_times_the_reference(case, i, source):
    hits = _frame(case, i)[2]
    in_slit = _calibration(case)[2] > 0
    logged = np.load(cases.need(case.product("s2_log", source=source)))["cosmicRayNum"][i - 1]
    assert 0.5 * logged < (hits & in_slit).sum() < 4 * logged


@pytest.mark.parametrize("case, i", FRAMES, ids=FRAME_IDS)
def test_rows_above_1900_are_covered(case, i):
    # the references flag nothing in the top 148 rows of the detector
    hits = _frame(case, i)[2]
    in_slit = _calibration(case)[2] > 0
    top, rest = (hits & in_slit)[1900:].sum() / in_slit[1900:].sum(), (hits & in_slit)[:1900].sum() / in_slit[:1900].sum()
    assert 0.5 * rest < top < 2.0 * rest


# --- what must hold whatever the references say -----------------------------


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_swapped_pair_gives_the_same_mask(case):
    obj, sky, keywords = _pair(case, 1)
    swapped = dict(read_noise=keywords["sky_read_noise"], sky_read_noise=keywords["read_noise"], scale=1 / keywords["scale"])
    assert np.array_equal(_steps(case, sky, obj, swapped)[2], _frame(case, 1)[2])


def test_swapped_pair_of_unequal_exposures_gives_the_same_mask():
    # Lines 125 and 126 of the listfile of Y4 are one raw pair whose exposure
    # times differ. Step one scales the sky frame, so the two images differ by
    # more than the sign, but flux and noise by the same factor.
    case = cases.DEVELOPMENT["Y4"]
    cases.need(case.tree())
    assert case.pairs[124] == case.pairs[125][::-1]
    assert abs(_pair(case, 125)[2]["scale"] - 1) > 0.1
    assert np.array_equal(_frame(case, 125)[2], _frame(case, 126)[2])


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_flags_do_not_pile_up_on_the_star(case):
    hits = _frame(case, 1)[2]
    static, _, order_map, _ = _calibration(case)
    in_slit = (order_map > 0) & ~static
    star, centre = _star(case, 1)
    on_star = (hits & star).sum() / (hits & in_slit).sum()
    on_centre = (hits & centre).sum() / (hits & in_slit).sum()
    # a hit is harder to see on the star, so its share is below that of the area
    assert on_star < star.sum() / in_slit.sum()
    assert on_centre < centre.sum() / in_slit.sum()


#: Y4 has the brightest star of the HIRES-Y nights (12,000 ADU per pixel in
#: frame 1, 22,000 in frame 157). Frames 157 of Y4 and 87 of Y5 have the
#: narrowest star of their nights (3.2 and 3.1 pixels), and frame 33 of Y4 the
#: widest (8.6 pixels): its light reaches the edges of the slit.
BRIGHT = [("Y4", 1), ("Y4", 33), ("Y4", 157), ("Y5", 87), ("Y1", 1)]


@pytest.mark.parametrize("night, i", BRIGHT, ids=[f"{night}-NO{i}" for night, i in BRIGHT])
def test_flags_do_not_pile_up_on_a_bright_star(night, i):
    # Pass lines of the validation notes: 12 % of the flags in the 2 pixels at
    # the centre of the star (uniform: 7 %) and 4 times the reference count. A
    # hit is harder to see on the star than off it, so flags must not be more
    # frequent there than off it, however bright, narrow or wide the star is.
    case = cases.DEVELOPMENT[night]
    hits = _frame(case, i)[2]
    static, _, order_map, slit = _calibration(case)
    in_slit = (order_map > 0) & ~static
    star, centre = in_slit & _in_windows(slit, STAR_WINDOWS), in_slit & _in_windows(slit, STAR_CENTRES)
    assert (hits & centre).sum() <= 0.12 * (hits & in_slit).sum()
    assert hits[star].mean() < 1.05 * hits[in_slit & ~star].mean()
    logged = np.load(cases.need(case.product("s2_log")))["cosmicRayNum"][i - 1]
    assert 0.5 * logged < (hits & in_slit).sum() < 4 * logged


def _plant(case, shapes, amplitudes, seed, spacing=7, where=None):
    """Pixels to plant hits on in frame 1 of a case: inside the slits, off the
    static bad pixels, 4 pixels or more from the flags of the frame, and spaced
    so that no two planted shapes touch.

    Returns the anchor pixels ``(y, x)``, the index into ``shapes`` and the
    amplitude of each, cycling through ``shapes`` and ``amplitudes``.
    """
    _, _, hits = _frame(case, 1)
    static, _, order_map, _ = _calibration(case)
    free = (order_map > 0) & ~ndimage.binary_dilation(hits | static, iterations=4)
    if where is not None:
        free &= where
    free[:16], free[-16:], free[:, :16], free[:, -16:] = False, False, False, False
    rng = np.random.default_rng(seed)
    y, x = np.unravel_index(rng.permutation(np.flatnonzero(free)), free.shape)
    _, first = np.unique((y // spacing) * 10_000 + x // spacing, return_index=True)
    first = rng.permutation(first)  # all rows of the detector, not the bottom ones first
    count = len(first) - len(first) % (len(shapes) * len(amplitudes))
    y, x = y[first][:count], x[first][:count]
    return y, x, np.arange(count) % len(shapes), np.asarray(amplitudes)[np.arange(count) // len(shapes) % len(amplitudes)]


LEVELS = (5, 8, 10, 12, 15, 20, 40)


def _planted_spikes(case):
    """Recovery of single-pixel hits of 5 to 40 sigma planted in the raw object
    frame, and then in the raw sky frame, as the validation notes do it.

    Returns per raw frame the planted pixels found, with their level, whether
    they are on the star and their row, and the flags gained and lost away
    from the planted pixels.
    """
    obj, sky, keywords = _pair(case, 1)
    _, var, hits = _frame(case, 1)
    y, x, _, level = _plant(case, [None], LEVELS, seed=7)
    y, x, level = y[:2800], x[:2800], level[:2800]
    amplitude = level * np.sqrt(var[y, x])
    planted = np.zeros(hits.shape, dtype=bool)
    planted[y, x] = True
    out = {"level": level, "on_star": _star(case, 1)[0][y, x], "row": y}
    for frame in ("object", "sky"):
        images = [obj.copy(), sky.copy()]
        images[frame == "sky"][y, x] += amplitude
        found = _steps(case, *images, keywords)[2]
        out[frame] = found[y, x], int((found & ~hits & ~planted).sum()), int((hits & ~found).sum())
    return out


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_planted_hits_are_recovered(case):
    # The pass lines of the check "s2-injection" of the validation notes, on and
    # off the star, in the object frame and in the sky frame. On the same hits
    # the references find 74 to 91 % of 15 sigma on the star.
    spikes = _planted_spikes(case)
    level, on_star = spikes["level"], spikes["on_star"]
    for frame in ("object", "sky"):
        found, gained, lost = spikes[frame]
        for sigma, least in ((15, 0.95), (20, 0.98), (40, 0.98)):
            on, off = (found[(level == sigma) & where].mean() for where in (on_star, ~on_star))
            assert on >= least and off >= least
        assert found[level == 5].mean() < 0.25  # a 5 sigma pixel is not a hit
        assert gained <= 5 and lost <= 5  # planting 2800 hits changes no other flag
        top = (level >= 15) & (spikes["row"] >= 1900)
        assert top.sum() > 50 and found[top].mean() >= 0.95


def test_hit_on_a_bright_star_is_found_by_its_share_of_the_flux():
    # On the ridge of this star (10,000 to 18,000 ADU) the photon noise is 0.7 % of
    # the flux, and the flux term of the noise decides: a hit of a quarter of
    # the flux is found, one of a tenth is not.
    case = cases.DEVELOPMENT["Y4"]
    obj, sky, keywords = _pair(case, 1)
    flux, _, _ = _frame(case, 1)
    smooth = np.abs(ndimage.median_filter(flux, size=(17, 1), mode="mirror"))
    ridge = _in_windows(_calibration(case)[3], STAR_CENTRES) & (smooth > 8000)
    shares = (0.10, 0.18, 0.25, 0.35)
    y, x, _, share = _plant(case, [None], shares, seed=3, spacing=9, where=ridge)
    planted = obj.copy()
    planted[y, x] += share * smooth[y, x]
    found = _steps(case, planted, sky, keywords)[2][y, x]
    assert len(y) > 1000
    assert found[share == 0.35].mean() >= 0.97 and found[share == 0.25].mean() >= 0.90
    assert found[share == 0.10].mean() <= 0.10


SHAPES = {
    "along the dispersion, 3": [(d, 0) for d in range(3)],
    "along the dispersion, 5": [(d, 0) for d in range(5)],
    "steep, 8": [(d, d // 4) for d in range(8)],
    "across the dispersion, 5": [(0, d) for d in range(5)],
    "against the slit, 5": [(d, -d) for d in range(5)],
    "pair": [(0, 0), (1, 0)],
    "2 by 2": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "along the slit, 4": [(d, d) for d in range(4)],
    "along the dispersion, 7": [(d, 0) for d in range(7)],
}
#: The shapes the detector is not made for, because they look like a spectral
#: line and like a star, and the most of their pixels that is flagged.
LIMITS = {"along the slit, 4": 0.6, "along the dispersion, 7": 0.1}


def _planted_shapes(case):
    """Recovery of tracks and small groups of 30 sigma per pixel, planted in
    the object frame: the fraction of the pixels of each shape that is flagged,
    on and off the star."""
    obj, sky, keywords = _pair(case, 1)
    _, var, _ = _frame(case, 1)
    names = list(SHAPES)
    y, x, shape, _ = _plant(case, names, [30], seed=11, spacing=20)
    y, x, shape = y[:2700], x[:2700], shape[:2700]
    planted = obj.copy()
    pixels = [[], [], []]
    for y0, x0, k in zip(y, x, shape, strict=True):
        for dy, dx in SHAPES[names[k]]:
            planted[y0 + dy, x0 + dx] += 30 * np.sqrt(var[y0, x0])
            for column, value in zip(pixels, (y0 + dy, x0 + dx, k), strict=True):
                column.append(value)
    py, px, pk = (np.array(column) for column in pixels)
    found = _steps(case, planted, sky, keywords)[2][py, px]
    on_star = _star(case, 1)[0][py, px]
    return {
        (name, on): found[(pk == k) & (on_star == on)].mean()
        for k, name in enumerate(names)
        for on in (True, False)
    }


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_planted_tracks_are_flagged_whole(case):
    recall = _planted_shapes(case)
    for name in SHAPES:
        if name not in LIMITS:
            assert recall[name, False] >= 0.97 and recall[name, True] >= 0.95, name
        else:
            assert recall[name, False] < LIMITS[name], name


def _real_tracks(case):
    """Real hits of 3 pixels or more along the dispersion in frame 1, found
    without either detector: groups of pixels 8 sigma above a 7 by 7 median,
    one or two pixels wide, off the star."""
    flux, var, _ = _frame(case, 1)
    static, _, order_map, _ = _calibration(case)
    above = np.abs(flux - ndimage.median_filter(flux, size=7)) > 8 * np.sqrt(ndimage.median_filter(var, size=7))
    groups, _ = ndimage.label(above & (order_map > 0) & ~static & ~_star(case, 1)[0], structure=np.ones((3, 3)))
    tracks = np.zeros(flux.shape, dtype=bool)
    for label, box in enumerate(ndimage.find_objects(groups), start=1):
        height, width = (s.stop - s.start for s in box)
        if (width == 1 and height >= 3) or (width == 2 and height >= 4):
            tracks[box] |= groups[box] == label
    return tracks


def test_real_tracks_along_the_dispersion_are_flagged():
    # the two 300 s frames have 3 such tracks each, 3 to 6 rows long
    found, pixels = 0, 0
    for case in CASES[:2]:
        tracks = _real_tracks(case)
        found += (_frame(case, 1)[2] & tracks).sum()
        pixels += tracks.sum()
    assert pixels >= 30
    assert found >= 0.85 * pixels


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_real_bright_hit_is_not_grown(case):
    # Around the real hits above 300 sigma, off the star: v2 flags no more
    # pixels than are 5 sigma above their surroundings, and next to none below
    # that (2 of 164 in HIRES-J, at the ends of a track of 5 rows).
    flux, var, hits = _frame(case, 1)
    static, _, order_map, _ = _calibration(case)
    excess = np.abs(flux - ndimage.median_filter(flux, size=7))
    sigma = np.sqrt(ndimage.median_filter(var, size=7))
    peaks = (excess > 300 * sigma) & (excess == ndimage.maximum_filter(excess, size=7))
    peaks &= (order_map > 0) & ~_star(case, 1)[0] & ~ndimage.binary_dilation(static, iterations=4)
    peaks[:4], peaks[-4:], peaks[:, :4], peaks[:, -4:] = False, False, False, False
    flagged, above, below = [], [], 0
    for y, x in np.argwhere(peaks):
        box = np.s_[y - 3 : y + 4, x - 3 : x + 4]
        flagged.append(hits[box].sum())
        above.append((excess[box] > 5 * sigma[box]).sum())
        below += (hits[box] & (excess[box] < 4 * sigma[box])).sum()
    assert len(flagged) >= 5
    assert np.mean(flagged) <= np.mean(above) and np.mean(flagged) < 4.0
    assert below <= max(1, 0.03 * np.sum(flagged))


def test_bright_hit_is_not_grown():
    # A hit of 20,000 ADU on a flat background, with the 0.8 % it leaves in
    # each of its four nearest neighbours (measured on the real hits): those
    # five pixels are flagged and nothing else.
    rng = np.random.default_rng(5)
    shape, sigma = (120, 100), 7.0
    flux = rng.normal(0.0, sigma, shape)
    var = np.full(shape, sigma**2)
    plus = [(60, 50), (59, 50), (61, 50), (60, 49), (60, 51)]
    for k, (y, x) in enumerate(plus):
        flux[y, x] += 20_000.0 if k == 0 else 160.0
        var[y, x] += (20_000.0 if k == 0 else 160.0) / PIXEL_GAIN
    nothing = np.zeros(shape, dtype=bool)
    mask = np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, np.ones(shape))[2])
    assert sorted(map(tuple, np.argwhere(mask))) == sorted(plus)
    # without the crosstalk, the one pixel
    flux[59, 50], flux[61, 50], flux[60, 49], flux[60, 51] = 0.0, 0.0, 0.0, 0.0
    mask = np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, np.ones(shape))[2])
    assert np.argwhere(mask).tolist() == [[60, 50]]


def _synthetic_star(seed, fwhm, line_width=2.0, peak=10_000.0, shape=(400, 160)):
    """A frame as the spectrograph makes it, with no cosmic ray in it.

    Two traces of opposite sign (the two nods), tilted by 0.077 pixels per row
    and ``fwhm`` pixels wide, with absorption lines 30 to 95 % deep and
    ``line_width`` pixels wide that run along the slit (the image diagonal),
    residuals of sky lines across the whole slit, a pixel response that
    scatters by 1.6 %, a flat that knows it to 0.5 %, and photon and read noise.

    Returns ``flux, var, flat`` and the noise-free ``star``.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[: shape[0], : shape[1]].astype(float)
    sigma_slit, sigma_line, sigma_sky = fwhm / 2.355, line_width / 2.355, 2.0 / 2.355
    wavelength = y - x  # constant along the slit
    spectrum = np.ones(shape)
    for centre in np.arange(-140.0, 400.0, 14.0):
        depth = rng.uniform(0.3, 0.95)
        spectrum -= depth * np.exp(-0.5 * ((wavelength - centre - rng.uniform(-3, 3)) / sigma_line) ** 2)
    star = np.zeros(shape)
    for centre, sign in ((50.0, +1.0), (95.0, -1.0)):
        star += sign * peak * np.exp(-0.5 * ((x - centre - 0.077 * y) / sigma_slit) ** 2)
    star *= np.clip(spectrum, 0.02, None)
    sky = np.zeros(shape)
    for centre in (-60.0, 90.0, 250.0):
        sky += rng.uniform(-200.0, 200.0) * np.exp(-0.5 * ((wavelength - centre) / sigma_sky) ** 2)
    response = 1.0 + 0.016 * rng.standard_normal(shape)
    flat = (0.4 + 0.6 * y / shape[0]) * response * (1.0 + 0.005 * rng.standard_normal(shape))
    var = (np.abs(star) + 200.0) / PIXEL_GAIN + 2 * 8.0**2 / GAIN**2
    flux = response * (star + sky) + np.sqrt(var) * rng.standard_normal(shape)
    return flux, var, flat, star


#: Widths of the star and of its lines, in pixels.
WIDTHS = [(2.6, 2.0), (3.0, 2.0), (2.6, 5.0), (8.0, 2.0)]


@pytest.mark.parametrize("fwhm, line_width", WIDTHS, ids=[f"star-{fwhm}-px-lines-{width:.0f}-px" for fwhm, width in WIDTHS])
def test_narrow_star_with_deep_lines_is_not_flagged(fwhm, line_width):
    # The check "s2-line" of the validation notes: nothing in these frames is a
    # hit, and nothing is flagged down to a star of 3 pixels. It is 2.8 pixels
    # wide or more in 99 % of the archive (WARP's logs of 60 reductions).
    nothing = np.zeros((400, 160), dtype=bool)
    inside = np.s_[8:-8]  # the first and last rows have neighbours on one side only
    flagged = 0
    for seed in range(3):
        flux, var, flat, _ = _synthetic_star(seed, fwhm, line_width)
        flagged += int(np.asarray(_cosmic_ray_mask(flux, var, nothing, nothing, flat)[2])[inside].sum())
    assert flagged <= (10 if fwhm < 3 else 0)  # of 184,000 pixels
    # and a hit of half the flux on the ridge of that star is found
    flux, var, flat, star = _synthetic_star(0, fwhm, line_width)
    before = np.asarray(_cosmic_ray_mask(flux, var, nothing, nothing, flat)[2])
    ridge = np.argwhere((np.abs(star) > 6000.0) & ~before)
    ridge = ridge[(ridge[:, 0] > 20) & (ridge[:, 0] < 380)]
    ridge = ridge[:: max(1, len(ridge) // 60)][:50]
    flux[ridge[:, 0], ridge[:, 1]] += 0.5 * np.abs(star[ridge[:, 0], ridge[:, 1]])
    after = np.asarray(_cosmic_ray_mask(flux, var, nothing, nothing, flat)[2])
    assert after[ridge[:, 0], ridge[:, 1]].mean() >= 0.85


def test_bright_sky_line_is_not_flagged():
    # Three sky lines of 5000 ADU across the slit in both exposures, 3 % brighter
    # in one: what is left of them is 150 ADU, with the photon noise of 10,000.
    # Without the noise of the line itself dozens of its pixels are flagged.
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:200, :160].astype(float)
    line = sum(np.exp(-0.5 * ((y - x - centre) / (2.0 / 2.355)) ** 2) for centre in (-60.0, 20.0, 100.0))
    frames = [rng.poisson(PIXEL_GAIN * (20.0 + peak * line)) / PIXEL_GAIN + rng.normal(0.0, 8.0 / GAIN, line.shape) for peak in (5150.0, 5000.0)]
    flux, var, mask = sky_subtraction(*frames, read_noise=8.0, sky_read_noise=8.0, scale=1.0)
    hits = np.asarray(cosmic_ray_mask(flux, var, mask, mask, np.ones(line.shape))[2])
    assert (line > 0.1).sum() > 800 and hits.sum() <= 1
    # a hit on the line is found when it is larger than the line's noise
    y0, x0 = np.argwhere(line > 0.95)[40]
    frames[0][y0, x0] += 1500.0
    flux, var, mask = sky_subtraction(*frames, read_noise=8.0, sky_read_noise=8.0, scale=1.0)
    assert np.asarray(cosmic_ray_mask(flux, var, mask, mask, np.ones(line.shape))[2])[y0, x0]


def test_flat_takes_out_a_pixel_of_odd_response():
    # one pixel on the ridge of a bright star has 70 % of its neighbours'
    # response: with the flat it is not a hit, without the flat it is
    flux, var, flat, star = _synthetic_star(1, 4.5)
    y, x = (int(v) for v in np.argwhere(star == star.max())[0])
    flux[y, x] *= 0.7
    flat[y, x] *= 0.7
    nothing = np.zeros(flux.shape, dtype=bool)
    assert not np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, flat)[2])[y, x]
    assert np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, np.ones(flux.shape))[2])[y, x]


def test_edge_of_an_order_is_not_flagged():
    # The flat is zero outside the orders, whose edges are tilted like the
    # trace. In bad seeing the light of a bright star reaches them: here 150 ADU
    # on both sides, 25 times the noise, and nothing is a hit.
    rng = np.random.default_rng(6)
    y, x = np.mgrid[:300, :120].astype(float)
    flat = np.where((x > 30 + 0.077 * y) & (x < 80 + 0.077 * y), 0.6, 0.0) * (1.0 + 0.01 * rng.standard_normal(y.shape))
    flux, var, nothing = 150.0 + rng.normal(0.0, 6.0, y.shape), np.full(y.shape, 36.0), np.zeros(y.shape, dtype=bool)
    assert not np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, flat)[2]).any()


def test_noise_of_a_pixel_of_low_response():
    # Where read noise counts, dividing by a response of 0.4 makes the noise
    # 2.5 times larger: one pixel in 20 of this flat is like that, and none of
    # them is a hit.
    rng = np.random.default_rng(4)
    shape, nothing = (200, 160), np.zeros((200, 160), dtype=bool)
    flat = np.where(rng.random(shape) < 0.05, 0.4, 1.0)
    flux = rng.normal(0.0, 5.0, shape)
    assert not np.asarray(cosmic_ray_mask(flux, np.full(shape, 25.0), nothing, nothing, flat)[2]).any()


# --- the function itself ----------------------------------------------------


def _small(seed=0, shape=(60, 50)):
    """A small noise image with one hit, and a flat with a dark band."""
    rng = np.random.default_rng(seed)
    flux = rng.normal(0.0, 5.0, shape)
    flux[30, 20] += 400.0
    flat = np.ones(shape)
    flat[:, 40:] = 0.0
    return flux, np.full(shape, 25.0), flat


def test_mask_is_the_input_mask_plus_bad_pixels_plus_hits():
    flux, var, flat = _small()
    before = np.zeros(flux.shape, dtype=bool)
    before[5, 5] = True
    bad_pixel_map = np.zeros(flux.shape, dtype=np.int16)  # WARP's map holds 0, 1 and 2
    bad_pixel_map[10, 10], bad_pixel_map[11, 11] = 1, 2
    flux_out, var_out, mask = cosmic_ray_mask(flux, var, before, bad_pixel_map, flat)
    assert np.array_equal(flux_out, flux) and np.array_equal(var_out, var)
    assert flux_out.dtype == jnp.float64 and mask.dtype == bool and mask.shape == flux.shape
    assert sorted(map(tuple, np.argwhere(mask))) == [(5, 5), (10, 10), (11, 11), (30, 20)]
    assert not before[30, 20] and bad_pixel_map.sum() == 3 and flux[30, 20] > 300  # inputs left alone


def test_hit_of_either_sign_and_threshold():
    flux, var, flat = _small()
    nothing = np.zeros(flux.shape, dtype=bool)
    assert np.array_equal(
        cosmic_ray_mask(-flux, var, nothing, nothing, flat)[2], cosmic_ray_mask(flux, var, nothing, nothing, flat)[2]
    )
    # 400 ADU is 80 sigma: a threshold of 100 leaves it, and so does a flux
    # error that says the image is only good to a multiple of itself
    assert not np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, flat, threshold=100.0)[2]).any()
    flux = flux + 1000.0
    assert np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, flat)[2])[30, 20]
    assert not np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, flat, flux_error=0.1)[2]).any()


def test_dark_flat_is_a_response_of_one():
    # between the orders the flat is zero: the pixel is used as it is
    flux, var, flat = _small()
    flux[30, 45] += 400.0
    flat[20, 10] = -0.3  # WARP's flats have negative pixels
    # below 0.05 the flat is mostly noise: a quarter of the light of its
    # neighbours there does not make a pixel of 40 ADU one of 160
    flux[:, 5] += 40.0
    flat[:, 5], flat[25, 5] = 0.04, 0.01
    nothing = np.zeros(flux.shape, dtype=bool)
    mask = np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, flat)[2])
    assert np.argwhere(mask).tolist() == [[30, 20], [30, 45]]
    mask = np.asarray(cosmic_ray_mask(flux, var, nothing, nothing, 10 * flat)[2])  # a flat of 0.1 is used
    assert np.argwhere(mask).tolist() == [[25, 5], [30, 20], [30, 45]]


def test_runs_under_jit():
    flux, var, flat = _small(seed=1)
    nothing = np.zeros(flux.shape, dtype=bool)
    plain = cosmic_ray_mask(flux, var, nothing, nothing, flat)
    jitted = jax.jit(cosmic_ray_mask)(flux, var, nothing, nothing, flat)
    for a, b in zip(plain, jitted, strict=True):
        assert np.array_equal(a, b)
    lower = jax.jit(cosmic_ray_mask)(flux, var, nothing, nothing, flat, threshold=3.0)[2]
    assert lower.sum() > plain[2].sum()


@pytest.mark.parametrize("neighbours", [ALONG_DISPERSION, ALONG_SLIT], ids=["dispersion", "slit"])
def test_median_is_that_of_the_neighbours(neighbours):
    image = np.random.default_rng(2).normal(size=(40, 33))
    y, x = np.mgrid[:40, :33]
    values = [image[np.clip(y + dy, 0, 39), np.clip(x + dx, 0, 32)] for dy, dx in neighbours]
    assert np.array_equal(_median(image, neighbours), np.median(values, axis=0))


# --- the step files and the one plot per case -------------------------------


def _example(flux, hits):
    """The centre of one hit to show: the longest one in a single column of up
    to 4 rows, and the brightest of those."""
    groups, _ = ndimage.label(hits, structure=np.ones((3, 3)))
    best = (0, 0.0, None)
    for label, box in enumerate(ndimage.find_objects(groups), start=1):
        rows, columns = (s.stop - s.start for s in box)
        if columns == 1 and rows <= 4:
            size = np.abs(flux[box][groups[box] == label]).max()
            best = max(best, (rows, size, ((box[0].start + box[0].stop) // 2, box[1].start)))
    return best[2]


def _plot(case):
    """What the step does: where the flags are, one hit, and whether the flags
    pile up on the star."""
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    vp = cases.vplot()
    flux, _, hits = _frame(case, 1)
    static, _, order_map, slit = _calibration(case)
    in_slit = (order_map > 0) & ~static
    reference = _reference(case, 1, "warp")[0] & ~static
    star, _ = _star(case, 1)
    obj_name, sky_name = case.pairs[0]
    fig, (a, b, c) = vp.figure(ncols=3, gridspec_kw={"width_ratios": [1.3, 1.25, 1.0]})
    below = dict(loc="upper center", fontsize=8, ncols=2, columnspacing=1.2, handlelength=1.4)

    # 1. the map
    a.imshow(np.where(order_map > 0, 0.25, 0.0), cmap="Greys", vmin=0, vmax=1, aspect="equal")
    ys, xs = np.nonzero(hits)
    a.plot(xs, ys, ".", color=vp.FLAG, markersize=2.0)
    a.set(xlim=(0, 2047), ylim=(0, 2047), xlabel="x [pixel]", ylabel="y [pixel]")
    a.set_title(f"{hits.sum():,} flagged pixels (gray: slits)", loc="left")
    a.grid(False)

    # 2. one real hit off the star
    inside = np.zeros_like(hits)
    inside[12:-12, 12:-12] = True
    y0, x0 = _example(flux, hits & in_slit & inside & ~ndimage.binary_dilation(star, iterations=2))
    window = np.s_[y0 - 10 : y0 + 11, x0 - 10 : x0 + 11]
    limit = np.abs(flux[window][hits[window]]).max()
    vp.image(b, flux[window], kind="div", extent=(x0 - 10.5, x0 + 10.5, y0 - 10.5, y0 + 10.5), vmin=-limit,
             vmax=limit, aspect="equal", colorbar=False, title=f"one hit, order m{order_map[y0, x0]}")  # fmt: skip
    bar = fig.colorbar(b.images[0], ax=b, pad=0.02, shrink=0.55)
    bar.outline.set_visible(False)
    bar.set_label("object \u2212 sky [ADU]")
    for k, (yy, xx) in enumerate(np.argwhere(hits[window])):
        b.add_patch(Rectangle((x0 - 10.5 + xx, y0 - 10.5 + yy), 1, 1, fill=False, ec=vp.INK, lw=1.2,
                              label=None if k else "flagged"))  # fmt: skip
    yy, xx = np.nonzero(reference[window])
    b.plot(x0 - 10 + xx, y0 - 10 + yy, "o", color=vp.WARP, markeredgecolor=vp.SURFACE, markersize=4.5, label="by WARP")
    b.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    b.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    b.legend(bbox_to_anchor=(0.5, -0.17), **below)

    # 3. along the slit
    edges = np.arange(-30.0, 30.1, 2.0)
    on_star = [star[in_slit & (slit >= low) & (slit < low + 2.0)].mean() > 0.5 for low in edges[:-1]]
    for k, low in enumerate(edges[:-1]):
        if on_star[k]:
            c.axvspan(low, low + 2.0, color=vp.BEFORE, alpha=0.22, linewidth=0,
                      label=None if any(on_star[:k]) else "the star, A and B")  # fmt: skip
    c.hist(slit[hits & in_slit], bins=edges, color=vp.FLAG, alpha=0.9, label="flagged")
    c.hist(slit[reference & in_slit], bins=edges, histtype="step", color=vp.WARP, linewidth=1.4, label="by WARP")
    c.axhline((hits & in_slit).sum() / (len(edges) - 1), color=vp.INK2, linewidth=1.0, linestyle="--", label="even spread")
    c.set(xlabel="slit position [pixel]", ylabel="flagged pixels per 2 px", xlim=(-30, 30))
    c.set_title("flags along the slit", loc="left")
    c.legend(bbox_to_anchor=(0.5, -0.13), **below)

    share = (hits & star).sum() / (hits & in_slit).sum()
    vp.header(
        fig,
        test=case.name,
        step="s2",
        name="cosmic_ray_mask",
        frame=f"NO1 ({obj_name} \u2212 {sky_name})",
        what="Flagged pixels: where they are, one example, and whether they pile up on the star",
        stat=f"{100 * share:.0f}% of flags on the star ({100 * star.sum() / in_slit.sum():.0f}% if even)",
    )
    vp.save(fig, cases.PLOTS, test=case.name, step="s2")


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_step_files_and_plot(case):
    static = _calibration(case)[0]
    for i, (obj_name, _) in enumerate(case.pairs, start=1):
        flux, var, hits = _frame(case, i)
        write_step(case.outdir, obj_name, "s2", flux=flux, var=var, mask=hits | static)
    _plot(case)
