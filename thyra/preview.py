"""Metadata-only preview of an MSI input.

Used by the Ousia Import Wizard's step 2 to populate the per-sample
preview card (m/z range, grid dimensions, pixel size, instrument
guess, EscDat folder probe) without running any conversion.

Design constraints:

- No spectra are read; no zarr is written.  The function only invokes
  ``BaseMSIReader.get_essential_metadata``,
  ``get_comprehensive_metadata`` and ``get_region_info`` -- the last of
  which is, on every reader that implements it, an aggregate over a
  table the reader already has open.
- The function never raises for "we couldn't read it".  On any
  exception it returns an :class:`MsiPreview` with
  ``readable=False`` and ``error`` set to the exception message,
  so the wizard can render an inline error in the per-sample card.
- Target runtime: <500 ms for inputs up to ~50 GB.  Met by reading each
  format's header: a Bruker ``.d`` answers from ``analysis.tdf``, and an
  imzML from the block before ``<run>`` -- 0.4 ms whether the document is
  29 MB or 2.0 GiB.  One step is bounded by the file rather than by its
  header, and is named here because it is the exception: an imzML's mass
  range is recorded per spectrum, so reading it costs a pass over the
  XML (53 ms for 29 MB, 3.9 s for 2.0 GiB).  That pass never opens the
  ``.ibd``; before it existed the same answer cost 64 s of decoded
  spectra (issue #360).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .core.registry import detect_format, get_reader_class, resolve_run
from .metadata.schema import build_msi_metadata
from .resampling.axis_planner import axis_name, reference_params
from .resampling.decision_tree import ResamplingDecisionTree
from .resampling.types import AxisType, ResamplingConfig, ResamplingMethod

logger = logging.getLogger(__name__)


@dataclass
class MsiPreview:
    """Metadata-only snapshot of an MSI input.

    Attributes:
        mz_range: ``(min_mz, max_mz)`` of the source mass axis, in Da.
            ``(0.0, 0.0)`` when ``readable=False``.  ``None`` when the
            file states no range and finding one would mean decoding
            spectra, which a preview will not do: an imzML written
            without the observed-m/z cvParams (IONTOF SurfaceLab writes
            none) records its extrema only in the ``.ibd``.  Deliberately
            not filled in from the first spectrum -- measured 28 Da
            narrow on a real file, which is a range a reader would
            believe (issue #360).
        n_pixels: Number of spectra (pixels) the dataset actually holds --
            the positions that carry a measurement, not the extent of the
            raster, which is :attr:`grid_dims`.  ``0`` when
            ``readable=False``.  ``None`` when the format cannot report it
            without decoding spectra, which a preview will not do: PHI
            SmartSoft-TOF stores a stream of ion events rather than a list
            of spectra, so counting occupied pixels means reading the whole
            file, and previewing a multi-gigabyte acquisition cost what
            converting it costs (issue #240).  ``None`` is deliberately not
            filled in with ``n_x * n_y``: that number is the raster, already
            in :attr:`grid_dims`, and putting it here would make this field
            mean one thing for PHI and another for every other format.
        grid_dims: Grid dimensions as ``(width, height)`` in pixels --
            i.e. ``(x, y)`` from :attr:`EssentialMetadata.dimensions`.
            ``(0, 0)`` when ``readable=False``.
        instrument_type: The :class:`AxisType` the
            :class:`ResamplingDecisionTree` picks for this input, or
            ``None`` if metadata could not be extracted.  The wizard
            uses this as a default in step 4; the user may always
            override.
        pixel_size_um: Pixel pitch in micrometres.  Thyra stores a
            ``(x_um, y_um)`` tuple internally; preview returns the
            ``x`` component and logs a debug message when ``x != y``
            (real MSI rasters are essentially always isotropic).
            ``None`` when the source metadata does not declare a
            pixel size.
        has_escdat_folder: ``True`` iff ``<path>/EscDat/`` exists and
            is a directory.  Used by step 3 to decide whether the
            EscDat-derived registration is available for this sample.
            For non-Bruker inputs this is virtually always ``False``,
            which is the intended behaviour.
        readable: ``True`` iff format detection succeeded, a reader
            was built, and ``get_essential_metadata`` returned
            without raising.
        error: The exception's ``str()`` when ``readable=False``;
            ``None`` otherwise.
        resampling_method: The :class:`ResamplingMethod` the
            :class:`ResamplingDecisionTree` picks for this input, or
            ``None`` if metadata could not be extracted.  Report this
            rather than re-deriving a method from
            :attr:`instrument_type`: the two are separate answers from
            the detector, and inferring one from the other gets it
            wrong wherever a detector pairs them unconventionally.  A
            caller that assumed ``constant`` implied profile MALDI --
            and so ``tic_preserving`` -- reached exactly that bug on
            PHI ToF-SIMS, which the catch-all default reports as
            ``constant`` while asking for ``nearest_neighbor``.
        regions: One entry per acquisition region for a MULTI-region
            input -- a Bruker ``.d`` holding several tissue sections --
            and ``None`` for everything else, which is the common case.
            Each is ``{"region_number": int, "n_spectra": int}`` plus,
            where the format reports them, ``"bounds"``
            (``(x_min, y_min, x_max, y_max)``, 0-based, in the frame of
            :attr:`grid_dims`) and ``"name"`` (the ``.mis`` Area label).

            Read this before trusting :attr:`grid_dims` or
            :attr:`n_pixels` of a multi-region input: both describe the
            whole acquisition, so the grid is the bounding box of every
            region together and is mostly empty.  A three-section slide
            previews as 1170 x 400 for 26,087 spectra.

            ``None`` means "one region, or the format has no such
            concept", never "could not tell": a reader that raises is
            logged and leaves this ``None``, exactly as an unavailable
            :attr:`instrument_type` does.  Sorted by ``region_number``
            -- readers are not required to be, and the timsTOF one
            answers in frame-count order.
        tof_law: The ``(A, B)`` of the two-term TOF width law
            ``FWHM(m) = sqrt(A m + B m^2)`` (``A`` in mDa^2/Da, ``B``
            dimensionless) that the detected instrument declares, or
            ``None`` when it declares none or metadata could not be
            read.  A conversion with ``axis_type="tof"`` and no
            ``tof_a``/``tof_b`` takes this pair from each source's own
            detector, so a caller putting several sources on one ``tof``
            axis reads it here and passes one pair to every conversion.
            Reported whatever :attr:`instrument_type` is: an instrument
            may declare a law without its detector picking ``tof``.
        spectrum_representation: ``"profile"`` or ``"centroid"``, as a
            conversion records it in
            ``msi_metadata.ms_analysis.spectrum_representation``.  ``None``
            where the conversion leaves it out: the source does not say, or
            Thyra only guessed.  An imzML preview follows the file's first
            spectrum and a conversion every spectrum it converts, so the
            two can differ when the spectra do not all state the same
            (D81).
        analyzer: The mass analyser, as a conversion records it in
            ``ms_analysis.analyzer`` (``"TOF"``, ``"FTICR"``, ...), or
            ``None`` where the conversion leaves it out.  On an imzML it
            follows the first spectrum too, which matters only when the
            spectra name different instrument configurations.
        width_at_mz: ``(width_da, reference_mz)``, the bin width a
            resampling conversion of this source uses when the caller sends
            no setting that shapes the axis (a width, a reference m/z, an
            axis type, a bin count or a TOF law).  It belongs to the axis law
            :attr:`instrument_type` names, and like that field it is a
            default when the instrument is not recognised.  ``None`` when
            metadata could not be read.  A range so narrow that the width
            gives fewer bins than the converter's minimum is laid finer
            than this, whoever chose the width.
    """

    mz_range: Optional[Tuple[float, float]]
    n_pixels: Optional[int]
    grid_dims: Tuple[int, int]
    instrument_type: Optional[AxisType]
    pixel_size_um: Optional[float]
    has_escdat_folder: bool
    readable: bool
    error: Optional[str] = None
    resampling_method: Optional[ResamplingMethod] = None
    regions: Optional[List[Dict[str, Any]]] = None
    tof_law: Optional[Tuple[float, float]] = None
    spectrum_representation: Optional[str] = None
    analyzer: Optional[str] = None
    width_at_mz: Optional[Tuple[float, float]] = None


def _region_summary(reader: Any) -> Optional[List[Dict[str, Any]]]:
    """``reader.get_region_info()``, normalized for the preview contract.

    Three things happen here that callers should not each have to do:

    * **A single region is not a region list.** A reader that knows its
      one region answers a one-entry list (D57), and one without regions
      answers ``None``, so a caller testing ``regions is not None`` would
      get a different answer per format for the same "is this one
      section?" question.  One entry is folded to ``None`` here, and the
      question becomes format-independent.
    * **Order.** ``BrukerReader`` sorts by frame count, so a five-region
      acquisition answers 2, 0, 3, 4, 1.  Rendered in that order the
      sections come out shuffled.  Sorted by ``region_number``.
    * **Failure is not an answer.** A reader that raises leaves this
      ``None`` rather than failing the whole preview, which would trade
      a working card for a field almost no input has.

    No spectra are read; see :meth:`BaseMSIReader.get_region_info`.
    """
    try:
        found = reader.get_region_info()
    except Exception as exc:  # noqa: BLE001 - never fail a preview over this
        logger.debug("Region enumeration unavailable for preview: %s", exc)
        return None
    if not found or len(found) <= 1:
        return None
    return sorted(found, key=lambda region: region.get("region_number", 0))


def _probe_escdat(path: Path) -> bool:
    """Return ``True`` iff ``<path>/EscDat/`` exists as a directory.

    Robust to the path itself being a file (e.g. an ``.imzML``) or
    missing entirely.
    """
    try:
        return (path / "EscDat").is_dir()
    except OSError:
        return False


def _resampling_metadata_dict(essential: Any, comprehensive: Any) -> Dict[str, Any]:
    """Build the dict shape that ``ResamplingDecisionTree`` expects.

    Mirrors :meth:`~thyra.resampling.axis_planner.AxisPlanner.detection_metadata`
    so the preview's auto-detection matches what the conversion would
    actually do. The planner reads the same fields off a reader it holds;
    a preview already has the two metadata objects in hand and must not
    touch the spectra, which is why the shape is built twice rather than
    shared.
    """
    metadata: Dict[str, Any] = {}

    metadata["source_path"] = str(getattr(essential, "source_path", ""))
    metadata["essential_metadata"] = {
        "spectrum_type": getattr(essential, "spectrum_type", None),
        "dimensions": essential.dimensions,
        "mass_range": essential.mass_range,
        "source_path": str(getattr(essential, "source_path", "")),
        "total_peaks": getattr(essential, "total_peaks", None),
        "n_spectra": getattr(essential, "n_spectra", None),
    }

    if comprehensive is None:
        return metadata

    raw_metadata = getattr(comprehensive, "raw_metadata", None) or {}
    if isinstance(raw_metadata, dict) and "global_metadata" in raw_metadata:
        metadata["GlobalMetadata"] = raw_metadata["global_metadata"]

    instrument_info = getattr(comprehensive, "instrument_info", None)
    if instrument_info is not None:
        metadata["instrument_info"] = instrument_info

    format_specific = getattr(comprehensive, "format_specific", None)
    if format_specific is not None:
        metadata["format_specific"] = format_specific

    acquisition_params = getattr(comprehensive, "acquisition_params", None)
    if acquisition_params is not None:
        metadata["acquisition_params"] = acquisition_params

    return metadata


def _pixel_size_um(pixel_size: Optional[Tuple[float, float]]) -> Optional[float]:
    """Collapse ``(x_um, y_um)`` to a single float, preferring ``x``.

    Real MSI rasters are essentially always isotropic.  A debug log
    fires if ``|x - y| > 0.01 um`` so anomalies are visible without
    surfacing a UX-confusing flag in the preview.

    Deliberately unlike the converter, which carries both pitches into
    every block of the store that states one (issue #228). This is a
    one-line summary of a folder someone is deciding whether to convert,
    not a coordinate system; the conversion it precedes reads the pair.
    """
    if pixel_size is None:
        return None
    x_um, y_um = float(pixel_size[0]), float(pixel_size[1])
    if abs(x_um - y_um) > 0.01:
        logger.debug(
            "Anisotropic pixel size detected (%.4f x %.4f um); "
            "preview reports the x component only.",
            x_um,
            y_um,
        )
    return x_um


def _unreadable(path: Path, error: str) -> MsiPreview:
    """Build the ``readable=False`` MsiPreview for a failed probe."""
    return MsiPreview(
        mz_range=(0.0, 0.0),
        n_pixels=0,
        grid_dims=(0, 0),
        instrument_type=None,
        pixel_size_um=None,
        has_escdat_folder=_probe_escdat(path),
        readable=False,
        error=error,
    )


def _build_reader(path: Path) -> tuple[Optional[Any], Optional[str]]:
    """:func:`_open_source` for a caller that has no use for the format."""
    reader, _format_name, error = _open_source(path)
    return reader, error


def _open_source(
    path: Path,
) -> tuple[Optional[Any], Optional[str], Optional[str]]:
    """Detect format + construct a reader.  Returns (reader, format, error).

    Either ``reader`` is a live :class:`BaseMSIReader`, ``format`` the name
    it is registered under and ``error`` ``None``, or ``reader`` and
    ``format`` are ``None`` and ``error`` carries the failure message.  The
    format is handed on because detecting it again costs a Bruker preview a
    third of its time.

    We pass ``metadata_only=True`` as a kwarg so readers that have
    expensive setup (notably :class:`BrukerReader`'s SDK DLL load)
    can short-circuit it.  Readers that don't accept the kwarg
    swallow it via their ``**kwargs`` -- :class:`BaseMSIReader` and
    every concrete reader takes ``**kwargs``.
    """
    try:
        # A folder of several runs is refused, naming them (issue #525).
        path = resolve_run(path)
    except Exception as exc:
        return None, None, str(exc)
    try:
        format_name = detect_format(path)
    except Exception as exc:  # pragma: no cover - defensive
        return None, None, f"Format detection failed: {exc}"
    try:
        reader_class = get_reader_class(format_name)
    except Exception as exc:  # pragma: no cover - defensive
        return None, None, f"No reader for format '{format_name}': {exc}"
    try:
        return reader_class(path, metadata_only=True), format_name, None
    except Exception as exc:
        return None, None, f"Reader construction failed: {exc}"


def _guess_axis_type(essential: Any, comprehensive: Any) -> Optional[AxisType]:
    """Best-effort AxisType pick.  Returns ``None`` on hard failure.

    Option B from the design: when the decision tree completes
    successfully, return whatever it picked (including its
    ``DefaultDetector`` fall-through of ``CONSTANT`` for genuinely
    unknown instruments).  Only return ``None`` if metadata extraction
    raised.
    """
    try:
        metadata_dict = _resampling_metadata_dict(essential, comprehensive)
        return ResamplingDecisionTree().select_axis_type(metadata_dict)
    except Exception as exc:
        logger.debug("AxisType auto-detection failed for preview: %s", exc)
        return None


def _guess_resampling_method(
    essential: Any, comprehensive: Any
) -> Optional[ResamplingMethod]:
    """Best-effort ResamplingMethod pick.  Returns ``None`` on hard failure.

    Same contract as :func:`_guess_axis_type`, and deliberately a separate
    call rather than something a caller derives from the axis type -- the
    detector answers the two questions independently.
    """
    try:
        metadata_dict = _resampling_metadata_dict(essential, comprehensive)
        return ResamplingDecisionTree().select_strategy(metadata_dict)
    except Exception as exc:
        logger.debug("ResamplingMethod auto-detection failed for preview: %s", exc)
        return None


def _guess_tof_law(essential: Any, comprehensive: Any) -> Optional[Tuple[float, float]]:
    """Best-effort TOF width law.  Returns ``None`` on hard failure.

    Same contract as :func:`_guess_axis_type`, asked of the same metadata
    the conversion's planner gives the detectors, so a pair read here is
    the pair a ``tof`` conversion of this source would fill in.
    """
    try:
        metadata_dict = _resampling_metadata_dict(essential, comprehensive)
        law = ResamplingDecisionTree().select_tof_law(metadata_dict)
    except Exception as exc:
        logger.debug("TOF law auto-detection failed for preview: %s", exc)
        return None
    if law is None:
        return None
    return float(law[0]), float(law[1])


def _guess_width_at_mz(
    essential: Any, comprehensive: Any
) -> Optional[Tuple[float, float]]:
    """Best-effort default bin width.  Returns ``None`` on hard failure.

    Same contract as :func:`_guess_axis_type`.  The width is
    :func:`~thyra.resampling.axis_planner.reference_params`'s answer to an
    empty request, which is where a conversion's own default comes from.
    """
    try:
        metadata_dict = _resampling_metadata_dict(essential, comprehensive)
        tree = ResamplingDecisionTree()
        width, reference_mz = reference_params(
            ResamplingConfig(),
            axis_name(tree.select_axis_type(metadata_dict)),
            detected_width=tree.select_reference_width(metadata_dict),
            detected_tof_law=tree.select_tof_law(metadata_dict),
        )
    except Exception as exc:
        logger.debug("Bin width auto-detection failed for preview: %s", exc)
        return None
    return float(width), float(reference_mz)


def _recorded_ms_analysis(
    comprehensive: Any, source_format: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """``(spectrum_representation, analyzer)`` as a conversion records them.

    Read off the block the conversion's own builder makes, so what is left
    out there is left out here.  The pixel size only fills a mandatory
    field; the block is discarded.
    """
    if comprehensive is None:
        return None, None
    try:
        analysis = build_msi_metadata(
            comprehensive,
            pixel_size_um=(1.0, 1.0),
            source_format=source_format,
        ).ms_analysis
    except Exception as exc:
        logger.debug("Acquisition facts unavailable for preview: %s", exc)
        return None, None
    return analysis.spectrum_representation, analysis.analyzer


def _close_quietly(reader: Optional[Any]) -> None:
    """Close a reader, swallowing any errors.  Best-effort cleanup."""
    if reader is None:
        return
    try:
        reader.close()
    except Exception as exc:  # pragma: no cover - best effort
        logger.debug("Reader.close() raised during preview: %s", exc)


def preview_msi(path: Path) -> MsiPreview:
    """Return a metadata-only snapshot of an MSI input.

    This is the entry point used by the Ousia Import Wizard to drive
    the per-sample preview card in step 2.  It detects the format,
    constructs the appropriate reader, and calls
    :meth:`BaseMSIReader.get_essential_metadata` (plus
    :meth:`get_comprehensive_metadata` for the instrument-type guess).
    No spectra are decoded.

    Args:
        path: Filesystem path to an ``.imzML`` file or a Bruker ``.d``
            directory.  May or may not exist; nonexistent paths are
            returned as ``readable=False`` rather than raising.  A folder
            holding one ``.d`` run is previewed as that run; a folder
            holding several is ``readable=False``, its error naming them.

    Returns:
        :class:`MsiPreview` -- always returns; never raises.  Check
        :attr:`MsiPreview.readable` before using the numeric fields.

    Example:
        >>> from thyra import preview_msi
        >>> p = preview_msi(Path("slice_01.imzML"))
        >>> if p.readable:
        ...     print(p.grid_dims, p.mz_range)
    """
    path = Path(path)

    if not path.exists():
        return _unreadable(path, f"Path does not exist: {path}")

    reader, source_format, error = _open_source(path)
    if reader is None:
        return _unreadable(path, error or "Reader unavailable")

    try:
        try:
            essential = reader.get_essential_metadata()
        except Exception as exc:
            return _unreadable(path, f"Could not read essential metadata: {exc}")
        # A metadata-only reader opens a run a conversion refuses (a Waters
        # spot acquisition: one stage position, no raster). Its metadata is
        # real, but the preview answers whether the input can be imported.
        no_raster = getattr(reader, "no_raster_reason", None)
        if isinstance(no_raster, str):
            return _unreadable(path, f"Could not read essential metadata: {no_raster}")

        # Comprehensive metadata is needed only for the resampling defaults
        # and the acquisition facts.  If it fails, the rest is still valid.
        comprehensive = None
        try:
            comprehensive = reader.get_comprehensive_metadata()
        except Exception as exc:
            logger.debug("Comprehensive metadata unavailable for preview: %s", exc)

        dims = essential.dimensions
        representation, analyzer = _recorded_ms_analysis(comprehensive, source_format)
        return MsiPreview(
            mz_range=(
                (float(essential.mass_range[0]), float(essential.mass_range[1]))
                if getattr(essential, "mass_range_known", True)
                else None
            ),
            n_pixels=(
                int(essential.n_spectra)
                if getattr(essential, "n_spectra_counted", True)
                else None
            ),
            grid_dims=(int(dims[0]), int(dims[1])),
            instrument_type=_guess_axis_type(essential, comprehensive),
            pixel_size_um=_pixel_size_um(essential.pixel_size),
            has_escdat_folder=_probe_escdat(path),
            readable=True,
            error=None,
            resampling_method=_guess_resampling_method(essential, comprehensive),
            regions=_region_summary(reader),
            tof_law=_guess_tof_law(essential, comprehensive),
            spectrum_representation=representation,
            analyzer=analyzer,
            width_at_mz=_guess_width_at_mz(essential, comprehensive),
        )
    finally:
        _close_quietly(reader)
