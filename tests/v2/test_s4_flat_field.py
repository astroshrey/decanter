"""Step four, ``flat_field``, against WARP and decanter v1.1.1.

The step is tested alone: it is given the reference output of step three and
compared with the reference output of step four, from both trees, on every
frame of the HIRES-Y, HIRES-J and WIDE cases. The variance it is given is the
square of WARP's noise image and the mask is WARP's step-two mask.

Where the flat is at least ``MIN_FLAT`` the flux must be the references' to
1e-6. Below it v2 differs on purpose (masked and zero, where WARP and v1.1.1
divide by flats down to 6e-9), and the tests hold that behaviour in place.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from decanter.calib.aperture import ApertureSet
from decanter.v2 import flat_field
from decanter.v2.io import read_image, write_step
from tests.v2 import cases
from tests.v2.cases import FRAME_IDS, FRAMES, SOURCES

MIN_FLAT = 0.05  # the default of flat_field
HIRES_Y = cases.SCIENCE["quick_Y"]


def _inputs(case, frame, source="warp"):
    """Step-three flux of ``source``, with WARP's variance and step-two mask."""
    return cases.reference(case, frame, "s3", source)


def _run(*args, **kwargs):
    return tuple(np.asarray(a) for a in flat_field(*args, **kwargs))


def _worst(a, b, where):
    """Largest relative difference of ``a`` from ``b`` on the pixels ``where``."""
    return float(np.max(np.abs(a - b)[where] / np.maximum(np.abs(b)[where], 1e-300)))


# --- same input, same output ---------------------------------------------------


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_flux_is_the_reference_where_the_flat_is_usable(case, frame, source):
    before, var, mask = _inputs(case, frame, source)
    flat = cases.flat(case)
    reference = read_image(cases.need(case.product("s4", source=source, frame=frame)))
    flux, _, mask_out = _run(before, var, mask, flat)
    usable = flat >= MIN_FLAT
    assert _worst(flux, reference, usable) <= 1e-6  # the references are float32
    assert np.array_equal(mask_out, mask | ~usable)
    assert np.array_equal(flux[flat == 0], reference[flat == 0])  # zero between the orders


@pytest.mark.parametrize("wrong", ["shifted in x", "shifted in y", "transposed", "other set"])
def test_a_wrong_flat_fails_the_comparison(wrong):
    before, var, mask = _inputs(HIRES_Y, 1)
    flat = cases.flat(HIRES_Y)
    reference = read_image(cases.need(HIRES_Y.product("s4")))
    wrong_flat = {
        "shifted in x": np.roll(flat, 1, axis=1),
        "shifted in y": np.roll(flat, 1, axis=0),
        "transposed": flat.T,
        "other set": cases.flat(cases.SCIENCE["quick_J"]),
    }[wrong]
    flux, _, mask_out = _run(before, var, mask, wrong_flat)
    compared = (flat >= MIN_FLAT) & ~mask_out
    off = np.abs(flux - reference)[compared] > 1e-6 * np.abs(reference)[compared]
    assert off.mean() > 0.9


# --- variance and low flats ----------------------------------------------------


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_variance_follows_the_flux(case, frame):
    before, var, mask = _inputs(case, frame)
    flat = cases.flat(case)
    flux, var_out, _ = _run(before, var, mask, flat)
    usable = flat >= MIN_FLAT
    assert _worst(var_out, var / np.where(usable, flat, 1) ** 2, usable) <= 1e-12
    # the signal to noise of a pixel is not changed by the step
    signal_to_noise = flux[usable] / np.sqrt(var_out[usable])
    assert np.allclose(signal_to_noise, before[usable] / np.sqrt(var[usable]), rtol=1e-12, atol=0)


@pytest.mark.parametrize("case, frame", FRAMES, ids=FRAME_IDS)
def test_nothing_unusable_gets_through(case, frame):
    before, var, mask = _inputs(case, frame)
    flat = cases.flat(case)
    flux, var_out, mask_out = _run(before, var, mask, flat)
    low = ~(flat >= MIN_FLAT)
    assert mask_out[low].all() and not flux[low].any() and not var_out[low].any()


def test_each_kind_of_flat_value():
    # 0.036 is the flat under the cosmic ray of 8392 ADU that corrupted order m175 in October 2026
    # (sky exposure of the HIRES-Y case, pixel [169, 1264]): -233,755 ADU in WARP and v1.1.1
    flat = np.array([0.0, -0.2, 1e-9, 0.036, 0.05, 0.5, 2.0, np.nan])
    mask = np.array([False, False, False, False, False, True, False, False])
    flux, var, mask_out = _run(np.full(8, 10.0), np.full(8, 4.0), mask, flat)
    assert np.array_equal(flux, [0, 0, 0, 0, 10 / 0.05, 20, 5, 0])
    assert np.array_equal(var, [0, 0, 0, 0, 4 / 0.05**2, 16, 1, 0])
    assert np.array_equal(mask_out, [True, True, True, True, False, True, False, True])
    flux, var, mask_out = _run(np.full(8, 10.0), np.full(8, 4.0), mask, flat, min_flat=0.01)
    assert flux[3] == 10 / 0.036 and var[3] == 4 / 0.036**2 and not mask_out[3]


# --- JAX -------------------------------------------------------------------------


def test_runs_under_jit_and_grad():
    rng = np.random.default_rng(4)
    flux, var = rng.normal(100, 10, (6, 5)), rng.uniform(1, 2, (6, 5))
    flat = rng.uniform(-0.1, 1.2, (6, 5))
    flat[0, :3] = 0.0, 1e-12, np.nan
    mask = rng.random((6, 5)) < 0.1
    plain = flat_field(flux, var, mask, flat)
    jitted = jax.jit(flat_field)(flux, var, mask, flat)
    assert all(np.array_equal(a, b) for a, b in zip(plain, jitted, strict=True))
    assert [a.dtype for a in plain] == [jnp.float64, jnp.float64, jnp.bool_]

    def total(flux, var, flat):
        out_flux, out_var, _ = flat_field(flux, var, mask, flat)
        return out_flux.sum() + out_var.sum()

    d_flux, d_var, d_flat = jax.grad(total, argnums=(0, 1, 2))(flux, var, jnp.asarray(flat))
    usable = flat >= MIN_FLAT
    safe = np.where(usable, flat, 1.0)
    assert np.allclose(d_flux, np.where(usable, 1 / safe, 0.0), rtol=1e-12)
    assert np.allclose(d_var, np.where(usable, 1 / safe**2, 0.0), rtol=1e-12)
    expected = np.where(usable, -flux / safe**2 - 2 * var / safe**3, 0.0)
    assert np.allclose(d_flat, expected, rtol=1e-12)  # finite and zero on masked pixels


# --- step file and plot ----------------------------------------------------------


@pytest.mark.parametrize("case", cases.SCIENCE.values(), ids=list(cases.SCIENCE))
def test_step_file_and_plot(case):
    flat = cases.flat(case)
    worst = 0.0
    for frame, (obj, sky) in enumerate(case.pairs, start=1):
        before, var, mask = _inputs(case, frame)
        flux, var_out, mask_out = _run(before, var, mask, flat)
        write_step(case.outdir, obj, "s4", flux=flux, var=var_out, mask=mask_out)
        for source in SOURCES:
            reference = read_image(case.product("s4", source=source, frame=frame))
            worst = max(worst, _worst(flux, reference, flat >= MIN_FLAT))
        if frame == 1:
            shown = before, flux, f"NO1 ({obj} − {sky})"  # noqa: RUF001
    _plot(case, flat, *shown, worst)


def _plot(case, flat, before, after, frame, worst):
    """Before, flat and after: 200 rows of the He I order (else the middle order)."""
    vp = cases.vplot()
    orders = ApertureSet.load(cases.warp_set(case).apdb_multihole)  # the traced orders
    order = 163 if 163 in case.orders else case.orders[len(case.orders) // 2]
    centre = round(float(orders.apertures[order].trace_x[1023]))
    x0, x1, y0, y1 = max(centre - 42, 0), min(centre + 42, 2048), 924, 1124
    extent = (x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5)
    before, flat, after = (a[y0:y1, x0:x1] for a in (before, flat, after))
    low = ~(flat >= MIN_FLAT)

    fig, (left, middle, right) = vp.figure(ncols=3)
    vp.image(left, before, kind="div", extent=extent, label="counts [ADU]", title="before")
    top = float(np.percentile(flat, 99.5))
    title = f"flat field (red: below {MIN_FLAT})"
    vp.image(middle, flat, extent=extent, vmin=0, vmax=top, label="flat", title=title, ylabel="")
    vp.mask(middle, low, extent=extent)
    lo, hi = vp.limits(after[~low], "div", 99.0)
    after_look = dict(vmin=lo, vmax=hi, label="counts / flat [ADU]", title="after: before ÷ flat")
    vp.image(right, after, kind="div", extent=extent, ylabel="", **after_look)
    what = f"Order m{order}, 200 rows: before ÷ flat; flat below {MIN_FLAT} is masked and set to 0"
    stat = f"largest difference from WARP and v1.1.1: {worst:.0e}"
    vp.header(fig, test=case.name, frame=frame, step="s4", name="flat_field", what=what, stat=stat)
    vp.save(fig, cases.PLOTS, test=case.name, step="s4")
