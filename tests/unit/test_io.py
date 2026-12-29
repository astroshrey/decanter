"""Unit tests for :mod:`decanter.io.headers`."""

from __future__ import annotations

from astropy.io import fits as astropy_fits

from decanter.io import headers


def test_headers_get_present_and_missing() -> None:
    hdr = astropy_fits.Header()
    hdr["A"] = 1
    assert headers.get(hdr, "A") == 1
    assert headers.get(hdr, "MISSING") == "N/A"
    assert headers.get(hdr, "MISSING", default="custom") == "custom"


def test_headers_get_on_plain_dict() -> None:
    assert headers.get({"X": 7}, "X") == 7
    assert headers.get({"X": 7}, "Y") == "N/A"
