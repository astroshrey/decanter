"""Reduce every line of a list file from the command line, several at the same time::

    python -m decanter.v2.night LISTFILE RAW_DIR OUTDIR

This is :func:`decanter.reduce` with ``outdir``. A line names an object frame and its sky frame, or
an object frame alone. Line 12 becomes the directory ``OUTDIR/<OBJECT>_NO12``. Every line gets one,
bad frames too, because frames are cut by their place in the list later. Each frame is printed when
it is done, with its Warnings, which are also in ``OUTDIR/warnings.txt``.

The calibration set is the one that the headers of the frames name. It is downloaded from the site of
the WINERED team if it is not on this computer, and one that is not there either is an error.
``LISTFILE RAW_DIR CALIBRATION OUTDIR`` takes the directory of a WARP calibration set, which has to be of
that name too.

The raw frames of the whole night should be in ``RAW_DIR``, also those of other stars and of the lamps,
because the detector's charge traps remember their light. ``--no-persistence`` leaves that correction
out, and ``--no-persistence --no-nonlinearity`` the one for the nonlinear response as well.

A frame that cannot be reduced does not stop the others. It leaves no directory, its traceback is
printed, it is named at the end and in ``warnings.txt``, and the exit status is then 1.

``OUTDIR`` has to be new: the helium analysis takes every frame it finds there, also those of an
earlier run.
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

from decanter.v2.pipeline import reduce


def main():
    parser = argparse.ArgumentParser(prog="python -m decanter.v2.night")
    parser.add_argument("listfile", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("calibration", nargs="?", help="a WARP set (the one the headers name)")
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--workers", type=int, default=4, help="frames reduced at the same time")
    parser.add_argument("--steps", nargs="*", default=["s10"], help="step files to write: s1 ...")
    switch = argparse.BooleanOptionalAction
    parser.add_argument("--nonlinearity", action=switch, help="correct the raw frames for it (yes)")
    parser.add_argument("--persistence", action=switch, help="and for the charge traps (yes)")
    args = parser.parse_args()
    # decanter's own messages only: with the root logger at INFO, JAX prints its own as well
    log = logging.getLogger("decanter")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler(sys.stdout))
    warnings.simplefilter("always", UserWarning)
    warnings.showwarning = _print_warning
    reduce(
        args.listfile,
        args.calibration,
        outdir=args.outdir,
        steps=args.steps,
        raw=args.raw_dir,
        workers=args.workers,
        nonlinearity=args.nonlinearity,
        persistence=args.persistence,
    )


def _print_warning(message, category, *where, **more):
    print(f"  WARNING: {message}", flush=True)


if __name__ == "__main__":
    main()
