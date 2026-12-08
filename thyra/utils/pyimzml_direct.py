"""Direct .ibd reads against pyimzml's offset tables, m/z array only.

pyimzml's ``getspectrum`` seeks and decodes *both* binary arrays on every
call. Two hot paths -- the processed-mode mass-axis build and the
processed-mode metadata scan -- need only the m/z array, so going through
``getspectrum`` doubles the bytes read and decoded per spectrum for
nothing. The functions here perform the same seek/read/frombuffer sequence
pyimzml itself performs, for the m/z half alone.

The fast path is gated on the parser carrying pyimzml's *actual* data
structures, checked by type rather than by presence: test doubles and
wrappers (including ``unittest.mock.Mock``, which fabricates any attribute
asked of it) fall back to the documented ``getspectrum`` API.
"""

from typing import Any, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from .imzml_compression import decode_zlib_array, encoded_lengths, zlib_group_kinds


def has_direct_tables(parser: Any) -> bool:
    """Whether ``parser`` carries pyimzml's real offset tables.

    Args:
        parser: A (possibly duck-typed) ImzML parser.

    Returns:
        True when the m/z-only read in :func:`read_mzs_direct` is legal.
    """
    return (
        isinstance(getattr(parser, "mzOffsets", None), (list, np.ndarray))
        and isinstance(getattr(parser, "mzLengths", None), (list, np.ndarray))
        and isinstance(getattr(parser, "sizeDict", None), dict)
        and getattr(parser, "m", None) is not None
    )


def _zlib_read(parser: Any, kind: str, idx: int) -> Optional[NDArray[Any]]:
    """One spectrum's array of ``kind`` decoded from zlib, or None if plain.

    Args:
        parser: An initialized pyimzml ImzMLParser.
        kind: ``"m/z"`` or ``"intensity"``.
        idx: Spectrum index.

    Returns:
        The values, or None when that array is stored uncompressed.
    """
    lengths = encoded_lengths(parser, kind)
    if lengths is None:
        return None
    if kind == "m/z":
        offset, count, precision = (
            parser.mzOffsets[idx],
            parser.mzLengths[idx],
            parser.mzPrecision,
        )
    else:
        offset, count, precision = (
            parser.intensityOffsets[idx],
            parser.intensityLengths[idx],
            parser.intensityPrecision,
        )
    return decode_zlib_array(
        parser.m,
        int(offset),
        int(count),
        precision,
        int(lengths[idx]),
        f"spectrum {idx}'s {kind} array",
    )


def read_mzs_direct(parser: Any, idx: int) -> NDArray[Any]:
    """Read one spectrum's m/z array without touching its intensities.

    Callers must have checked :func:`has_direct_tables` first. A
    zlib-compressed array is inflated (D96).

    Args:
        parser: An initialized pyimzml ImzMLParser.
        idx: Spectrum index.

    Returns:
        The m/z array, exactly as ``getspectrum(idx)[0]`` would return it
        for an uncompressed file.
    """
    n = int(parser.mzLengths[idx])
    if n <= 0:
        return np.array([], dtype=np.float64)
    inflated = _zlib_read(parser, "m/z", idx)
    if inflated is not None:
        return inflated
    parser.m.seek(parser.mzOffsets[idx])
    data = parser.m.read(n * parser.sizeDict[parser.mzPrecision])
    return np.frombuffer(data, dtype=parser.mzPrecision)


def read_intensities_direct(parser: Any, idx: int) -> NDArray[Any]:
    """Read one spectrum's intensity array without touching its m/z values.

    Callers must have checked :func:`has_direct_tables` first. A
    zlib-compressed array is inflated (D96).

    Args:
        parser: An initialized pyimzml ImzMLParser.
        idx: Spectrum index.

    Returns:
        The intensity array, exactly as ``getspectrum(idx)[1]`` would
        return it for an uncompressed file.
    """
    inflated = _zlib_read(parser, "intensity", idx)
    if inflated is not None:
        return inflated
    precision = parser.intensityPrecision
    parser.m.seek(parser.intensityOffsets[idx])
    data = parser.m.read(parser.intensityLengths[idx] * parser.sizeDict[precision])
    return np.frombuffer(data, dtype=precision)


def has_compressed_arrays(parser: Any) -> bool:
    """Whether the m/z or the intensity array of this file is zlib-compressed.

    Args:
        parser: A (possibly duck-typed) ImzML parser.

    Returns:
        True when ``getspectrum`` would decode deflate bytes as numbers.
    """
    return has_direct_tables(parser) and bool(zlib_group_kinds(parser))


def read_spectrum(parser: Any, idx: int) -> Tuple[NDArray[Any], NDArray[Any]]:
    """Read one spectrum's m/z and intensity arrays.

    ``getspectrum`` for an uncompressed file, unchanged; both arrays read
    here, inflating what is zlib-compressed, otherwise (D96).

    Args:
        parser: A (possibly duck-typed) ImzML parser.
        idx: Spectrum index.

    Returns:
        The (m/z, intensity) arrays as the file stores them.
    """
    if not has_compressed_arrays(parser):
        mzs, intensities = parser.getspectrum(idx)
        return mzs, intensities
    return read_mzs_direct(parser, idx), read_intensities_direct(parser, idx)


def read_spectrum_mzs_only(parser: Any, idx: int) -> NDArray[Any]:
    """Read one spectrum's m/z values by the cheapest legal route.

    Args:
        parser: A (possibly duck-typed) ImzML parser.
        idx: Spectrum index.

    Returns:
        The m/z array. Falls back to ``getspectrum`` for parsers without
        pyimzml's offset tables.
    """
    if has_direct_tables(parser):
        return read_mzs_direct(parser, idx)
    return parser.getspectrum(idx)[0]
