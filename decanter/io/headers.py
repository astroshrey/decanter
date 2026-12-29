"""WINERED FITS header keyword extraction.

WARP equivalent: ``warp/Spec2Dtools.py:header_key_read`` (line 18) — a
trivial try/except wrapper around dict-style lookup that returns the
string ``"N/A"`` when the key is missing. decanter keeps the same default
so downstream string comparisons (``if value == "N/A": ...``) port
verbatim.
"""

from __future__ import annotations

from typing import Any

from astropy.io import fits

def get(header: fits.Header | dict[str, Any], key: str, default: Any = "N/A") -> Any:
    """Read a header key, returning ``default`` if absent or unreadable.

    WARP equivalent: ``warp/Spec2Dtools.py:header_key_read``. Same
    "N/A" default so string-equality checks port unchanged.

    Args:
        header: an astropy ``Header`` or any dict-like with ``__getitem__``.
        key: keyword to look up (case-insensitive for astropy ``Header``).
        default: value returned when the key is missing.

    Returns:
        The header value, or ``default``.
    """
    try:
        return header[key]
    except (KeyError, IndexError):
        return default
