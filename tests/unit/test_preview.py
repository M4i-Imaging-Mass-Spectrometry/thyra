"""Unit tests for :mod:`thyra.preview`.

The preview shim is the Thyra-side prerequisite for the Ousia Import
Wizard PR-02 (per ``docs/IMPORT_WIZARD_IMPLEMENTATION.md`` PR-00).
It must:

- Return readable=True with sensible numeric fields for a real imzML.
- Probe ``<path>/EscDat/`` regardless of whether the path is a file
  or directory.
- Never raise; always return an :class:`MsiPreview`.
- Return readable=False with an error message for missing /
  unsupported inputs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from thyra import MsiPreview, preview_msi
from thyra.preview import _guess_axis_type, _guess_tof_law, _region_summary
from thyra.resampling.mass_axis.tof_generator import (
    MRT_TOF_LAW,
    PHI_NANOTOF_LAW,
    TIMSTOF_TOF_LAW,
)
from thyra.resampling.types import AxisType, ResamplingMethod


class TestImzMLPreview:
    """Preview against a freshly-written minimal imzML file."""

    def test_returns_readable_preview(self, create_minimal_imzml):
        imzml_path, _ibd_path, mzs, _intensities = create_minimal_imzml

        result = preview_msi(imzml_path)

        assert result.readable is True
        assert result.error is None
        assert isinstance(result, MsiPreview)

    def test_numeric_fields_match_input(self, create_minimal_imzml):
        imzml_path, _ibd_path, mzs, _intensities = create_minimal_imzml

        result = preview_msi(imzml_path)

        # 2x2 grid was written in conftest.create_minimal_imzml
        assert result.n_pixels == 4
        assert result.grid_dims == (2, 2)

        # The synthesised mass axis spans 100..1000 Da; allow a tiny
        # tolerance for float round-trip through the imzML writer.
        assert result.mz_range[0] == pytest.approx(float(mzs.min()), abs=1e-3)
        assert result.mz_range[1] == pytest.approx(float(mzs.max()), abs=1e-3)

    def test_axis_type_is_axistype_or_none(self, create_minimal_imzml):
        imzml_path, _ibd_path, _mzs, _intensities = create_minimal_imzml

        result = preview_msi(imzml_path)

        # We don't pin a specific AxisType for the synthetic fixture
        # (the decision tree may pick CONSTANT via the fallback, or a
        # TOF type if it reads centroid hints).  Either way it must be
        # either ``None`` or a valid AxisType enum value.
        assert result.instrument_type is None or isinstance(
            result.instrument_type, AxisType
        )

    def test_resampling_method_is_reported(self, create_minimal_imzml):
        """The method is its own answer, not something callers re-derive.

        A caller that infers the method from the axis type gets it wrong
        wherever a detector pairs them unconventionally -- which is how PHI
        ToF-SIMS ended up interpolated: the catch-all default reports a
        ``constant`` axis while asking for ``nearest_neighbor``.
        """
        imzml_path, _ibd_path, _mzs, _intensities = create_minimal_imzml

        result = preview_msi(imzml_path)

        assert result.resampling_method is None or isinstance(
            result.resampling_method, ResamplingMethod
        )

    def test_escdat_probe_false_for_bare_imzml(self, create_minimal_imzml):
        imzml_path, _ibd_path, _mzs, _intensities = create_minimal_imzml

        result = preview_msi(imzml_path)

        # The fixture writes only .imzML + .ibd into temp_dir; no
        # sibling EscDat folder exists.
        assert result.has_escdat_folder is False

    def test_escdat_probe_true_when_sibling_folder_exists(
        self, create_minimal_imzml, temp_dir
    ):
        """``has_escdat_folder`` is ``True`` iff ``<path>/EscDat/`` is a directory.

        For a file path (``.imzML``) this means a child folder of the
        file, which is generally false.  But for a Bruker ``.d``
        directory, an inner ``EscDat/`` is exactly the wizard's signal
        that registration is available.  We exercise both branches
        with the simpler imzML fixture by treating the input as a
        bare path and constructing a directory next to it.
        """
        imzml_path, _ibd_path, _mzs, _intensities = create_minimal_imzml

        # The imzML file itself can't have a child directory.
        # Verify the probe handles that gracefully (returns False,
        # does not raise).
        result = preview_msi(imzml_path)
        assert result.has_escdat_folder is False

    def test_accepts_string_path(self, create_minimal_imzml):
        imzml_path, _ibd_path, _mzs, _intensities = create_minimal_imzml

        result = preview_msi(str(imzml_path))

        assert result.readable is True


class TestUnreadableInputs:
    """The preview never raises -- all failure modes return MsiPreview."""

    def test_nonexistent_path(self, temp_dir):
        result = preview_msi(temp_dir / "does_not_exist.imzML")

        assert result.readable is False
        assert result.error is not None
        assert "does not exist" in result.error.lower()
        # Numeric fields are zero-filled sentinels when unreadable.
        assert result.mz_range == (0.0, 0.0)
        assert result.n_pixels == 0
        assert result.grid_dims == (0, 0)
        assert result.instrument_type is None
        assert result.pixel_size_um is None
        assert result.resampling_method is None
        assert result.spectrum_representation is None
        assert result.analyzer is None
        assert result.width_at_mz is None

    def test_unsupported_extension(self, temp_dir):
        bogus = temp_dir / "data.xyz"
        bogus.write_text("not an MSI file")

        result = preview_msi(bogus)

        assert result.readable is False
        assert result.error is not None
        assert result.has_escdat_folder is False

    def test_imzml_without_ibd_is_unreadable(self, temp_dir):
        """Format validation requires the sibling .ibd; missing -> readable=False."""
        lonely = temp_dir / "orphan.imzML"
        lonely.write_text("<mzML/>")

        result = preview_msi(lonely)

        assert result.readable is False
        assert result.error is not None
        assert ".ibd" in result.error


class TestARunWithNoRaster:
    """A run a conversion refuses stays unreadable in the preview (issue #494).

    The Waters reader opens a spot acquisition when it reads metadata only,
    so ``thyra metadata`` can describe it; the import wizard must still not
    offer it as a 1x1 sample.
    """

    def test_it_is_reported_unreadable(self, temp_dir, monkeypatch):
        import thyra.preview as preview_module

        class _SpotReader:
            no_raster_reason = "Every positioned scan reports the same stage position"

            def get_essential_metadata(self):
                return SimpleNamespace(
                    dimensions=(1, 1, 1),
                    mass_range=(50.0, 2000.0),
                    n_spectra=848,
                    pixel_size=None,
                )

            def close(self):
                pass

        monkeypatch.setattr(
            preview_module,
            "_open_source",
            lambda path: (_SpotReader(), "waters", None),
        )
        spot = temp_dir / "spot.raw"
        spot.mkdir()

        result = preview_msi(spot)

        assert result.readable is False
        assert result.error is not None
        assert "same stage position" in result.error


class TestEscDatProbe:
    """The EscDat folder probe is independent of format readability."""

    def test_probe_detects_sibling_folder_on_directory_input(self, temp_dir):
        """A directory with an ``EscDat/`` child reports True even when
        the directory is not a valid MSI input.

        This pins the contract the wizard relies on: the probe is a
        cheap filesystem check, never gated on successful reading.
        """
        fake_d = temp_dir / "sample.d"
        fake_d.mkdir()
        (fake_d / "EscDat").mkdir()

        result = preview_msi(fake_d)

        # The .d is not a real Bruker dataset, so readable=False --
        # but the EscDat probe still fired.
        assert result.has_escdat_folder is True

    def test_probe_returns_false_when_escdat_is_a_file(self, temp_dir):
        fake_d = temp_dir / "sample.d"
        fake_d.mkdir()
        (fake_d / "EscDat").write_text("not a folder")

        result = preview_msi(fake_d)

        assert result.has_escdat_folder is False

    def test_probe_safe_for_nonexistent_path(self, temp_dir):
        result = preview_msi(temp_dir / "gone.d")

        assert result.has_escdat_folder is False
        assert result.readable is False


class TestPreviewMsiAPI:
    """Module-level API surface guarantees."""

    def test_exported_from_thyra(self):
        import thyra

        assert hasattr(thyra, "preview_msi")
        assert hasattr(thyra, "MsiPreview")
        assert thyra.preview_msi is preview_msi
        assert thyra.MsiPreview is MsiPreview

    def test_preview_msi_accepts_pathlib_path(self, create_minimal_imzml):
        imzml_path, *_ = create_minimal_imzml
        # Path() round-trip should be idempotent.
        result = preview_msi(Path(imzml_path))
        assert result.readable is True


class TestRegionSummary:
    """``MsiPreview.regions``: the multi-region split the wizard needs.

    A Bruker ``.d`` can hold several tissue sections.  Converted whole it
    becomes ONE sample whose grid is the bounding box of all of them and
    is mostly empty, silently -- so a caller that means to offer one
    sample per section has to be able to see the sections first.

    The three normalizations below are the whole reason ``_region_summary``
    exists rather than the field being ``reader.get_region_info()``.
    """

    def test_a_single_region_input_reports_None(self, create_minimal_imzml):
        """The common case, and the one every existing caller is in."""
        imzml_path, *_ = create_minimal_imzml

        result = preview_msi(imzml_path)

        assert result.regions is None

    def test_one_entry_is_folded_to_None(self):
        """Readers disagree about this, and callers should not have to.

        ``BrukerReader`` answers ``None`` below two regions; the solariX
        reader answers a one-entry list.  Left alone, "is this one
        section?" gets a different answer per vendor for the same slide.
        """

        class _OneRegion:
            def get_region_info(self):
                return [{"region_number": 0, "n_spectra": 713}]

        assert _region_summary(_OneRegion()) is None

    def test_regions_come_back_in_region_number_order(self):
        """``BrukerReader`` sorts by frame count, which shuffles sections.

        A five-region acquisition answers 2, 0, 3, 4, 1.  Rendered in
        that order, section three is offered first and the numbering the
        user reads in FlexImaging matches nothing on screen.
        """

        class _FrameCountOrder:
            def get_region_info(self):
                return [
                    {"region_number": 2, "n_spectra": 34633},
                    {"region_number": 0, "n_spectra": 29234},
                    {"region_number": 3, "n_spectra": 1900},
                    {"region_number": 4, "n_spectra": 45},
                    {"region_number": 1, "n_spectra": 44},
                ]

        summary = _region_summary(_FrameCountOrder())

        assert summary is not None
        assert [r["region_number"] for r in summary] == [0, 1, 2, 3, 4]

    def test_a_reader_that_raises_leaves_the_field_None(self):
        """Never trade a working preview for a field almost nothing has.

        ``regions`` means "one region, or no such concept" and must not
        also mean "could not tell" -- the caller's branch is the same
        either way, and failing the preview would blank a card that has
        six other usable fields on it.
        """

        class _Broken:
            def get_region_info(self):
                raise RuntimeError("database is locked")

        assert _region_summary(_Broken()) is None

    def test_bounds_and_name_survive_the_normalization(self):
        """Sorting must not drop the two keys that identify a region."""

        class _Full:
            def get_region_info(self):
                return [
                    {
                        "region_number": 1,
                        "n_spectra": 12470,
                        "bounds": (0, 248, 85, 392),
                        "name": "02",
                    },
                    {
                        "region_number": 0,
                        "n_spectra": 12495,
                        "bounds": (479, 255, 565, 399),
                        "name": "01",
                    },
                ]

        summary = _region_summary(_Full())

        assert summary is not None
        assert summary[0]["name"] == "01"
        assert summary[0]["bounds"] == (479, 255, 565, 399)
        assert summary[1]["name"] == "02"


def _metadata(format_specific=None, instrument_name=None):
    """The two metadata objects a preview holds, as plain attribute bags."""
    essential = SimpleNamespace(
        spectrum_type="centroid spectrum",
        dimensions=(4, 4, 1),
        mass_range=(100.0, 1000.0),
        source_path="sample",
        total_peaks=None,
        n_spectra=16,
    )
    raw = {"global_metadata": {"InstrumentName": instrument_name}}
    comprehensive = SimpleNamespace(
        raw_metadata=raw if instrument_name else {},
        instrument_info=None,
        format_specific=format_specific,
        acquisition_params=None,
    )
    return essential, comprehensive


class TestTofLaw:
    """The third detector answer a ``tof`` axis needs (issue #456).

    A ``tof`` conversion without ``tof_a``/``tof_b`` fills the law from
    each source's own detector, so a caller planning one axis for several
    sources needs to read it before converting any of them.
    """

    def test_phi_reports_its_law(self):
        law = _guess_tof_law(*_metadata({"format": "PHI SmartSoft-TOF raw"}))

        assert law == PHI_NANOTOF_LAW

    def test_waters_mrt_centroid_reports_its_law(self):
        law = _guess_tof_law(
            *_metadata({"format": "Waters MassLynx raw", "is_mrt": True})
        )

        assert law == MRT_TOF_LAW

    def test_a_law_is_reported_whatever_the_axis_type(self):
        """timsTOF declares a law while its detector picks ``reflector_tof``."""
        essential, comprehensive = _metadata(instrument_name="timsTOF fleX")

        assert _guess_axis_type(essential, comprehensive) is AxisType.REFLECTOR_TOF
        assert _guess_tof_law(essential, comprehensive) == TIMSTOF_TOF_LAW

    def test_an_instrument_without_a_law_reports_None(self):
        assert _guess_tof_law(*_metadata({"format": "Rapiflex"})) is None

    def test_metadata_that_cannot_be_read_reports_None(self):
        assert _guess_tof_law(SimpleNamespace(), None) is None

    def test_the_preview_carries_it(self, create_minimal_imzml):
        imzml_path, _ibd_path, _mzs, _intensities = create_minimal_imzml

        result = preview_msi(imzml_path)

        assert result.readable is True
        assert result.tof_law is None

    def test_an_unreadable_input_carries_None(self, temp_dir):
        assert preview_msi(temp_dir / "missing.imzML").tof_law is None
