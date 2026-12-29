"""Raw-frame step two, persistence (``_r2``)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from scipy.integrate import solve_ivp

from decanter.calib import Calibration
from decanter.v2 import r2_persistence as r2
from decanter.v2.io import read_image
from decanter.v2.r1_nonlinearity import nonlinearity
from decanter.v2.r2_persistence import light_times, persistence, trap_map
from tests.v2 import cases

SIZE = 9  # pixels on a side of the made-up frames
#: Traps like those in the middle of the detector, the slowest kind first.
SHARE, LEAK, HASTE = 0.25, 0.3, 10.0
ROOM, RELEASE = np.array([1200.0, 2400.0, 2400.0]), np.array([76000.0, 5300.0, 370.0])


def _traps(error=0.0, size=SIZE):
    """The same traps in every pixel of a small frame."""
    flat = np.ones((size, size))
    room, release = (values[:, None, None] * flat for values in (ROOM, RELEASE))
    share, error = SHARE * flat, error * flat
    return dict(share=share, room=room, release=release, leak=LEAK, haste=HASTE, error=error)


def _detector(rates, times, factor=1.0):
    """What a pixel records of steady light in frames one after the other, by a general solver of the
    equations. ``rates[i]`` counts per second in frame ``i``, ``times[i]`` as the step takes them.
    ``factor`` times as much trapping as usual: more light meets the traps, and they have more room."""

    def change(_, held, rate):
        """Of the charge that each kind holds."""
        caught, meets, full = np.zeros(3), SHARE * factor * rate, held / (ROOM * factor)
        for kind in range(3):
            caught[kind] = (1 - LEAK) * meets * (1 - full[kind])
            meets -= caught[kind]
        return caught - held * (1 + HASTE * full) / RELEASE

    held, last, recorded = np.zeros(3), 0.0, []
    for rate, (after, dark, ahead, exposure) in zip(rates, times, strict=True):
        for light, seconds in ((last, after), (0.0, dark), (rate, ahead), (rate, exposure)):
            before = held
            if seconds > 0:
                how = dict(args=(light,), method="LSODA", rtol=1e-9, atol=1e-9)
                held = solve_ivp(change, (0, seconds), held, **how).y[:, -1]
        recorded.append(rate * exposure - (held - before).sum())
        last = rate
    return np.array(recorded)


def _through(frames, times, traps, var=1.0):
    """The step on frames one after the other. A number stands for a frame of that light everywhere."""
    step, state, out = jax.jit(persistence), None, []
    shape = traps["share"].shape
    for flux, t in zip(frames, times, strict=True):
        flux = np.broadcast_to(np.asarray(flux, float), shape)
        *frame, state = step(flux, np.broadcast_to(var, shape), t, traps, state)
        out.append([np.asarray(part) for part in frame])
    return [np.array(a) for a in zip(*out, strict=True)], state


#: Seconds of light and darkness as in the headers of such frames, and which frames are lit.
SEQUENCES = {
    "a star at A, B, B, A, 300 s": ([(0, 0, 11, 300)] + [(8, 0, 31, 300)] * 23, [1, 0, 0, 1] * 6),
    "a star at A, B, B, A, 45 s": ([(0, 0, 11, 45)] + [(8, 0, 29, 45)] * 39, [1, 0, 0, 1] * 10),
    "a lamp, 100 s": ([(0, 0, 90, 100)] + [(3, 0, 15, 100)] * 14, [1] * 15),
    "a star, half an hour of dark, a star": ([(0, 0, 11, 300), (8, 1800, 11, 300)] * 3, [1] * 6),
}


@pytest.mark.parametrize("counts", [100, 1_000, 5_000, 25_000])
@pytest.mark.parametrize("name", SEQUENCES)
def test_the_light_comes_back(name, counts):
    """Frames that a general solver makes from known light give that light back, to 0.2 %."""
    times, lit = SEQUENCES[name]
    exposure = np.array([t[3] for t in times])
    rates = counts / exposure * np.array(lit)
    recorded = _detector(rates, times)
    (light, *_), _ = _through(recorded, times, _traps())
    off = np.abs(light[:, 4, 4] - rates * exposure) / counts
    assert counts > 5000 or recorded[0] < 0.87 * counts  # there is something to correct
    assert off.max() < 2e-3


def test_a_pixel_that_traps_more():
    """With the factor of a pixel on ``share`` and ``room`` its light comes back. With the numbers of
    its block a pixel that traps a tenth more reads a tenth of the correction too low, where the star
    is and, by its afterglow, too high where it was."""
    times, lit = SEQUENCES["a star at A, B, B, A, 300 s"]
    light = 1000.0 * np.array(lit)
    frames = _detector(light / 300, times, factor=1.1)
    traps = _traps()
    own = traps | {name: 1.1 * traps[name] for name in ("share", "room")}
    with_factor, without = (_through(frames, times, t)[0][0][:, 4, 4] for t in (own, traps))
    assert np.allclose(with_factor, light, atol=2.0)
    left = (without - light) / (frames - light)
    late = np.arange(len(light)) >= 12
    assert ((left[late] > 0.08) & (left[late] < 0.14)).all()


def test_what_the_traps_hold_comes_out():
    """All that they hold after a frame is in the frames of the dark after it, and then they are empty."""
    times = [(0, 0, 0, 300)] + [(0, 0, 0, 3000)] * 60 + [(0, 0, 0, 30_000)] * 30
    recorded = _detector([3000 / 300] + [0] * 90, times)
    assert 0.75 < recorded[0] / 3000 < 0.9
    (light, *_), (held, _) = _through(recorded, times, _traps())
    assert np.isclose(light[0, 4, 4], 3000, rtol=2e-3) and np.abs(light[1:, 4, 4]).max() < 6
    assert np.asarray(held).max() < 1
    _, (held, _) = _through(recorded[:1], times[:1], _traps())
    assert np.isclose(np.asarray(held).sum(axis=0)[4, 4], recorded[1:].sum(), rtol=5e-3)


def test_a_lamp_that_has_been_on_for_long_is_left_alone():
    """The traps are full, and what they let go again is little against the light."""
    times = [(0, 0, 11, 30)] + [(4, 0, 11, 30)] * 200
    (light, *_), _ = _through([10_000.0] * 201, times, _traps())
    assert light[0, 4, 4] > 11_000 and np.abs(light[-1] / 10_000 - 1).max() < 0.01


def test_a_cosmic_ray_hit_fills_no_traps():
    """Hits leave hardly any afterglow (15 counts after one of 3,000, measured on 2,000 of them), so
    nothing is taken off the pixel in the next frame. A spectral line one pixel wide does fill them."""
    frame, line = np.full((SIZE, SIZE), 50.0), np.full((SIZE, SIZE), 50.0)
    frame[4, 4] = frame[4, 5] = 5000.0
    line[np.arange(SIZE), np.arange(SIZE)] = 5000.0  # tilted as in WINERED's orders
    times = [(0, 0, 11, 300), (8, 20, 11, 300)]
    (after_hit, *_), _ = _through([frame, 50.0], times, _traps())
    (after_line, *_), _ = _through([line, 50.0], times, _traps())
    (without, *_), _ = _through([50.0, 50.0], times, _traps())
    assert abs(after_hit[0, 4, 4] - 5000) < 30  # the hit itself stays, for step two of the science steps
    assert np.abs(after_hit[1] - without[1]).max() < 3
    assert after_line[1, 4, 4] < without[1, 4, 4] - 100


def test_noise():
    """The variance is that of the light: made-up noise comes out as it says. What the correction is
    not known to is no part of it, and has the sign of the correction."""
    rng = np.random.default_rng(1)
    size, counts = 200, 2000.0
    noise = rng.normal(0, np.sqrt(counts / 1.95), (size, size))
    times = [(0, 0, 11, 300)]
    traps = _traps(error=0.1, size=size)
    (light, var, error), _ = _through([counts + noise], times, traps, counts / 1.95)
    inner = light[0, 5:-5, 5:-5]
    assert np.isclose(inner.std(), np.sqrt(np.median(var)), rtol=0.02)
    assert np.median(var) > 1.4 * counts / 1.95  # each of 82 counts that were read stands for 100
    assert np.allclose(error, 0.1 * (light - counts - noise)) and error.min() > 0
    (light, _, error), _ = _through([counts, 0.0], [*times, (8, 0, 31, 300)], traps)
    assert light[1].max() < 0 and np.allclose(error[1], 0.1 * light[1])  # an afterglow is taken off


def test_gradients():
    """``jax.grad`` goes from a frame through the traps to the next one."""
    traps, times = _traps(), [(0.0, 0.0, 11.0, 300.0), (8.0, 20.0, 11.0, 300.0)]

    def later(first):
        flux = jnp.full((SIZE, SIZE), first)
        *_, state = persistence(flux, flux, times[0], traps)
        return persistence(jnp.full_like(flux, 150.0), flux, times[1], traps, state)[0][4, 4]

    slope = jax.grad(later)(2000.0)
    assert np.isclose(slope, (later(2001.0) - later(1999.0)) / 2, rtol=1e-5) and slope < -0.01


def test_the_first_frame_needs_no_state():
    """Without a state the traps are empty."""
    times, traps = (0.0, 0.0, 11.0, 300.0), _traps()
    flux = np.full((SIZE, SIZE), 700.0)
    empty = (np.zeros((3, SIZE, SIZE)), np.zeros((SIZE, SIZE)))
    ours, theirs = (persistence(flux, flux, times, traps, s) for s in (None, empty))
    assert all(map(np.array_equal, jax.tree.leaves(ours), jax.tree.leaves(theirs)))


def test_trap_map():
    """Blocks of 12 by 12 pixels from pixel 4 on, times the factor of each pixel. The share changes
    with the temperature of the detector, within the range that was measured."""
    cold, usual, warm = (trap_map(kelvin) for kelvin in (77.0, 78.0, 80.0))
    assert usual["share"].shape == usual["error"].shape == (2048, 2048)
    assert usual["room"].shape == usual["release"].shape == (3, 2048, 2048)
    assert (np.diff(usual["release"], axis=0) < 0).all()  # the slowest first, which fills first
    assert (usual["room"] < 20_000).all() and usual["share"].max() < 0.5
    assert all((usual[key] > 0).all() for key in ("share", "room", "release", "error"))
    assert 0 < usual["leak"] < 0.5 and 0 < usual["haste"] < 20
    factor = _factors()
    with fits.open(r2.TRAPS) as hdul:
        blocks, rooms, slow, error = (hdul[k].data for k in ("SHARE", "ROOM", "SLOW", "ERROR"))
        release = hdul[0].header["RELEASE2"]
    assert blocks.shape == (170, 170)
    for row, column in ((0, 0), (3, 100), (169, 169)):
        where = np.s_[4 + 12 * row : 16 + 12 * row, 4 + 12 * column : 16 + 12 * column]
        assert np.allclose(usual["share"][where], blocks[row, column] * factor[where], rtol=1e-12)
        assert np.allclose(usual["room"][1][where], rooms[1, row, column] * factor[where], rtol=1e-12)
        assert np.allclose(usual["release"][1][where], release * slow[row, column])
        # the error in the file is that of a pixel, and here that of a place on the detector
        assert np.allclose(usual["error"][where] ** 2 + 0.085**2, error[row, column] ** 2)
    assert 0.07 < np.median(usual["error"][:, 500:1100]) < 0.09
    assert np.allclose(np.log(warm["share"] / usual["share"]), 2 * np.log(usual["share"] / cold["share"]))
    assert not np.allclose(warm["share"], usual["share"], rtol=0.01)
    assert np.array_equal(trap_map(60.0)["share"], cold["share"])
    assert np.array_equal(trap_map(99.0)["share"], warm["share"])


def _factors():
    """The factor of every pixel, as :func:`trap_map` puts it on ``share`` and ``room``."""
    with fits.open(r2.PIXELS) as hdul:
        return 1 + hdul[0].header["STEP"] * hdul[0].data.astype(float)


def test_the_factors_of_single_pixels():
    """They say how a pixel differs from its surroundings, so they do not change the numbers of a
    block, nor those of all pixels together, and no pixel is without traps."""
    factor = _factors()
    assert factor.shape == (2048, 2048) and 0.4 < factor.min() and factor.max() < 1.7
    inside = factor[4:2044, 4:2044]
    blocks = inside.reshape(170, 12, 170, 12).mean(axis=(1, 3))
    assert abs(inside.mean() - 1) < 0.002 and np.std(blocks) < 0.012
    assert 0.045 < np.std(inside) < 0.065
    border = np.ones(factor.shape, bool)
    border[4:2044, 4:2044] = False
    assert (factor[border] == 1).all()


#: Rows of the detector for the test on stars, in the middle of the orders.
ROWS = slice(900, 1156)


@pytest.mark.parametrize("name", ["Y6", "J1"])
def test_single_pixels_of_a_star(name):
    """In nod A minus nod B, divided by the flat, the pixels under a star scatter less about the two
    beside them on the same spectral line when each has its own factor. Which pixels trap more was
    measured on lamp frames alone. How much more was then set on stars, these two among them."""
    case = cases.DEVELOPMENT[name]
    calibration = Calibration.from_dir(cases.need(case.calibration_dir))
    flat = read_image(calibration.flat)[ROWS]
    usable = (flat > 0.2) & (read_image(calibration.static_bp_mask)[ROWS] == 0)
    scatter = {}
    for kind in ("pixels", "blocks"):
        traps = trap_map()
        if kind == "blocks":
            traps |= {key: traps[key] / _factors() for key in ("share", "room")}
        traps = {k: v[..., ROWS, :] if np.ndim(v) else v for k, v in traps.items()}
        nods = {"A": [], "B": []}
        state = last = None
        for frame in sorted({frame for pair in case.pairs for frame in pair}):
            header = fits.getheader(cases.need(case.raw(frame)))
            image = nonlinearity(read_image(case.raw(frame)), header["NDR"], header["CXPTIME"])[0]
            times = light_times(header, last)
            light, *_, state = jax.jit(persistence)(image[ROWS], image[ROWS], times, traps, state)
            nods[header["NODPOS"][0]].append(light)
            last = header
        star = np.mean(nods["A"], axis=0) - np.mean(nods["B"], axis=0)
        star = np.where(usable, star / np.where(usable, flat, 1.0), np.nan)
        apart = [_apart(nod) for nod in (star, -star)]
        scatter[kind] = np.concatenate(apart)
    spread = {kind: np.median(np.abs(a - np.median(a))) for kind, a in scatter.items()}
    assert min(map(len, scatter.values())) > 40_000
    # what is left of each is photon noise, the star's own lines and what the lamp does not know
    assert spread["pixels"] < {"Y6": 0.86, "J1": 0.95}[name] * spread["blocks"]


def _apart(star):
    """How far each pixel in the light of a star is from the two next to it on its spectral line, in
    the logarithm. The lines cross the detector at 45 degrees in HIRES."""
    star = np.log(np.where(star > 0.35 * np.nanpercentile(star, 97), star, np.nan))
    apart = star[1:-1, 1:-1] - 0.5 * (star[:-2, :-2] + star[2:, 2:])
    return apart[np.isfinite(apart)]


def _header(start, end, exposure=300.0, reads=8, day="2025-01-02", star="STAR-1", nod="A1"):
    return {
        "DATE-OBS": day, "UT-STR": start, "UT-END": end, "ACQTIME1": f"{day}-{end}",
        "CXPTIME": exposure, "NDR": reads, "OBJECT": star, "NODPOS": nod, "DATA-TYP": "OBJECT",
    }  # fmt: skip


def test_light_times():
    """The clock of frames of one star at one place, over midnight, after a nod, of another star, of a
    lamp, and of a frame that was cut short."""
    first = _header("23:57:00.00", "00:02:21.50", day="2025-01-01")
    begin = 0.3 + 1.47528 * 7.5  # four resets and the middle of eight reads
    assert light_times(first) == (0.0, 0.0, begin, 300)
    clock = "00:03:10.00", "00:08:31.50"
    for nod in ("A2", "B1"):  # the star is there while the detector is idle, after a nod on its new place
        after, dark, ahead, exposure = light_times(_header(*clock, nod=nod), first)
        assert exposure == 300 and dark == 0 and np.isclose(after, 321.5 - begin - 300)
        assert np.isclose(ahead, 48.5 + begin)
    other = _header(*clock, star="STAR-2")  # where that was before, no header tells
    assert np.allclose(light_times(other, first), (after, 48.5, begin, 300))
    lamp = {**_header(*clock, star="on"), "DATA-TYP": "DOMEFLAT"}
    assert np.allclose(light_times(lamp, first), (after, 0, 48.5 + begin, 300))
    late = dict(zip(("UT-STR", "UT-END"), ("00:20:00.00", "00:25:21.50"), strict=True))
    for frame, before in ((_header(*clock) | late, 0), (lamp | late, 90)):
        times = light_times(frame, _header(*clock))
        assert np.allclose(times, (after, 688.5 - before, before + begin, 300))
    cut = _header("00:08:50.00", "00:09:50.00")
    assert 35 < light_times(cut, _header(*clock))[3] < 45
    assert light_times(_header("00:10:10.00", "00:15:31.50"), cut)[0] < 12
