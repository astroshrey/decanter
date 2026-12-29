"""Shared pieces of the decanter v2 checks."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import median_filter

ORDER = {"pass": 0, "warn": 1, "fail": 2}
C_KMS = 299792.458
HE_LINE = 10833.26  # A, vacuum: the two strong components of the He I triplet


@dataclass
class Result:
    """What a check found. `verdict` is "pass", "warn" (between the two lines) or "fail"."""

    check: str
    verdict: str
    value: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    note: str = ""

    def __bool__(self) -> bool:
        return self.verdict != "fail"

    def __str__(self) -> str:
        nums = "  ".join(f"{k}={_fmt(v)}" for k, v in self.value.items())
        return f"{self.check}: {self.verdict.upper()}  {nums}" + (
            f"  ({self.note})" if self.note else ""
        )

    def as_dict(self) -> dict:
        return {
            "check": self.check,
            "verdict": self.verdict,
            "value": _plain(self.value),
            "lines": _plain(self.lines),
            "note": self.note,
        }


def _fmt(v):
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)


def _plain(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        elif isinstance(v, np.ndarray):
            v = v.tolist()
        elif isinstance(v, (tuple, list)):
            v = [x.item() if isinstance(x, (np.floating, np.integer)) else x for x in v]
        out[k] = v
    return out


def grade(x, passes, fails) -> str:
    """Verdict for one number. `passes` and `fails` are each a limit on abs(x)
    (a float: pass if abs(x) <= passes, fail if abs(x) > fails) or a (low, high)
    range (pass inside `passes`, fail outside `fails`). Not finite is a fail."""
    if x is None or not np.isfinite(x):
        return "fail"
    if isinstance(passes, tuple):
        ok = passes[0] <= x <= passes[1]
    else:
        ok = abs(x) <= passes
    if ok:
        return "pass"
    if isinstance(fails, tuple):
        bad = not (fails[0] <= x <= fails[1])
    else:
        bad = abs(x) > fails
    return "fail" if bad else "warn"


def worst(*verdicts) -> str:
    return max(verdicts, key=lambda v: ORDER[v])


def robust_sd(x) -> float:
    """Standard deviation from the median absolute deviation; NaN ignored."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def highpass(y, width):
    """y divided by its running median over `width` samples (odd)."""
    y = np.asarray(y, float)
    return y / median_filter(y, size=int(width) | 1, mode="nearest")


def fill(y):
    """y with its missing samples interpolated linearly (a running median cannot take NaN)."""
    ok = np.isfinite(y)
    return np.interp(np.arange(y.size), np.flatnonzero(ok), y[ok]) if ok.any() else y


@contextmanager
def quiet():
    """No RuntimeWarning where a whole frame, column or slice is missing: the NaN that comes out is meant."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def nod_pairs(series, nod):
    """A minus B of every two neighbouring frames of opposite nod, [..., n_pairs]: the AB neighbours
    first, then the BA ones. series [..., n_frames], nod [n_frames] "A" or "B"."""
    series, nod = np.asarray(series, float), np.asarray(nod)
    ab, ba = (nod[:-1] == "A") & (nod[1:] == "B"), (nod[:-1] == "B") & (nod[1:] == "A")
    step = series[..., :-1] - series[..., 1:]
    return np.concatenate([step[..., ab], -step[..., ba]], axis=-1)


def bin_mean(y, n):
    """Mean of consecutive groups of n samples along the last axis (the ragged end is dropped)."""
    y = np.asarray(y, float)
    m = (y.shape[-1] // n) * n
    return np.nanmean(y[..., :m].reshape((*y.shape[:-1], m // n, n)), axis=-1)


def subpixel_shift(ref, spec, *, smooth=201, edge=50, iterations=8) -> float:
    """Shift d (in samples) such that spec(x) is closest to ref(x - d): positive when the
    features of `spec` sit at larger x than in `ref`. Both are divided by their own running
    median first, so a flux scale or a slow slope does not matter. Solved by Gauss-Newton on
    a cubic spline of `ref`; a planted shift is returned to better than 0.002 sample."""
    r = highpass(ref, smooth)
    s = highpass(spec, smooth)
    x = np.arange(r.size, dtype=float)
    ok = np.isfinite(r) & np.isfinite(s)
    ok[:edge] = False
    ok[-edge:] = False
    spline = CubicSpline(x[np.isfinite(r)], r[np.isfinite(r)])
    d = 0.0
    for _ in range(iterations):
        model = spline(x[ok] - d)
        slope = -spline(x[ok] - d, 1)  # d model / d d
        step = np.sum(slope * (s[ok] - model)) / np.sum(slope**2)
        d += step
        if abs(step) < 1e-5:
            break
    return float(d)


def shift_spectrum(y, d):
    """y moved by d samples toward larger x (cubic spline; the ends are held)."""
    y = np.asarray(y, float)
    x = np.arange(y.size, dtype=float)
    good = np.isfinite(y)
    return CubicSpline(x[good], y[good])(np.clip(x - d, x[good][0], x[good][-1]))
