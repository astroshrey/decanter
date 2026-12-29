"""Readers for the products the checks are proven on (WARP-layout trees). Read-only."""

from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
from astropy.io import fits


def frame_dirs(tree) -> list[Path]:
    """Frame folders <obj>_NO<i> of a WARP-layout tree, in frame order."""
    dirs = [Path(p) for p in glob.glob(str(Path(tree) / "*_NO*")) if re.search(r"_NO\d+$", p)]
    return sorted(dirs, key=lambda p: int(re.search(r"_NO(\d+)$", p.name).group(1)))


def read_spectrum(path):
    """(wavelength, flux, header) of one 1D WARP-layout spectrum (linear grid, FITS convention).

    The flux comes in WARP's unit, ADU after the flat field. The files of v2 hold photoelectrons with
    the blaze in them, and the blaze beside them; without both, theirs are ADU after the flat as well."""
    with fits.open(path) as hdul:
        h = hdul[0].header
        y = np.asarray(hdul[0].data, dtype=np.float64).ravel()
        if "BLAZE" in hdul:
            y = y / hdul["BLAZE"].data / h["GAIN"]
    w = h["CRVAL1"] + (np.arange(y.size) + 1 - h["CRPIX1"]) * h["CDELT1"]
    return w, y, h


def load_order(tree, order: int, *, cut: str = "fsr1.30", kind: str = "VAC_flux") -> dict:
    """Every frame of one order of a tree: wave [n_pix], flux [n_frames, n_pix], frame numbers,
    raw frame ids and nod letters. The grid is the same for every frame of a night."""
    waves, fluxes, nos, ids, nods, headers = [], [], [], [], [], []
    for d in frame_dirs(tree):
        f = glob.glob(str(d / "onedspec" / kind / cut / f"*_m{order}_*.fits"))
        if not f:
            continue
        w, y, h = read_spectrum(f[0])
        waves.append(w)
        fluxes.append(y)
        headers.append(h)
        nos.append(int(re.search(r"_NO(\d+)$", d.name).group(1)))
        ids.append(str(h.get("FRAMEID", "")))
        nods.append(str(h.get("NODPOS", "?"))[:1])
    n = min(len(w) for w in waves)
    return {
        "wave": waves[0][:n],
        "flux": np.array([y[:n] for y in fluxes]),
        "frame": np.array(nos),
        "frameid": np.array(ids),
        "nod": np.array(nods),
        "headers": headers,
    }


def match_frames(a: dict, b: dict):
    """Indices into a and b of the frames they share, matched by raw frame id."""
    pos = {fid: i for i, fid in enumerate(b["frameid"])}
    ia = [i for i, fid in enumerate(a["frameid"]) if fid in pos]
    return np.array(ia), np.array([pos[a["frameid"][i]] for i in ia])


def warp_shift_log(tree) -> dict:
    """WARP's waveshift_log.npz: measured shift per order and frame, adopted shift per frame (detector pixels)."""
    z = np.load(Path(tree) / "reduction_log" / "waveshift_log.npz", allow_pickle=True)
    return {
        "shift": np.asarray(z["waveShift"], float),
        "adopted": np.asarray(z["waveShiftAdopted"], float),
        "order": np.asarray(z["echelleOrder"]).astype(int),
    }


def warp_centre_log(tree) -> dict:
    """WARP's centersearch_log.npz as plain arrays (keys as WARP wrote them)."""
    z = np.load(Path(tree) / "reduction_log" / "centersearch_log.npz", allow_pickle=True)
    return {k: np.asarray(z[k]) for k in z.files}


def listfile_nods(tree) -> np.ndarray:
    """Nod letter (first character of NODPOS) of the object frame of every listfile line."""
    tree = Path(tree)
    out = []
    for line in open(tree / f"{tree.name}.txt"):
        if line.strip() and not line.startswith("#"):
            p = tree / "rawdata_image" / f"{line.split()[0]}.fits"
            out.append(str(fits.getheader(p).get("NODPOS", "?"))[:1] if p.exists() else "?")
    return np.array(out)
