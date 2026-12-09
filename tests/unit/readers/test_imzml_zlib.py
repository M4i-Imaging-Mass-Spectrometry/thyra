"""imzML whose binary arrays are zlib-compressed (D96).

TIMSCONVERT compresses every array with zlib by default; pyimzml 1.5.5
reads the deflate bytes as numbers. Thyra inflates each array itself, one
read at a time. A compressed file must read exactly as its uncompressed
twin, and a stream that does not inflate to its declared count must stop
the conversion with the array named. Every other compression stays refused.
"""

import re
import tracemalloc
import zlib
from pathlib import Path

import anndata
import numpy as np
import pytest
from pyimzml.compression import NoCompression, ZlibCompression
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter

from tests.fixtures.imzml_mobility_builder import write_mobility_imzml
from tests.unit.readers.test_imzml_parser_state_validation import (
    poison_cv_param,
    write_imzml,
)
from thyra import convert_msi
from thyra.errors import ConversionRefused
from thyra.preview import preview_msi
from thyra.readers.imzml.imzml_reader import ImzMLReader
from thyra.utils.imzml_compression import (
    ENCODED_LENGTHS_ATTRIBUTE,
    compression_terms,
    decode_zlib_array,
)
from thyra.utils.pyimzml_direct import read_spectrum_mzs_only

ZLIB = {"mz_compression": ZlibCompression(), "intensity_compression": ZlibCompression()}


def _write_pair(directory: Path, mode: str, n_spectra: int = 12):
    """The same spectra twice: uncompressed and with both arrays in zlib."""
    paths = []
    axis = np.linspace(150.0, 850.0, 40)
    for name, comp in (("plain", NoCompression), ("zlib", ZlibCompression)):
        path = directory / f"{mode}_{name}.imzML"
        with ImzMLWriter(
            str(path),
            mode=mode,
            mz_compression=comp(),
            intensity_compression=comp(),
        ) as writer:
            for i in range(n_spectra):
                rng = np.random.default_rng([7, i])
                mzs = (
                    axis
                    if mode == "continuous"
                    else np.sort(rng.uniform(100.0, 900.0, 10 + i))
                )
                ints = rng.exponential(40.0, mzs.size)
                writer.addSpectrum(mzs, ints, (i % 4 + 1, i // 4 + 1, 1))
        paths.append(path)
    return paths


def _read_all(path: Path):
    with ImzMLReader(path) as reader:
        axis = reader.get_common_mass_axis()
        spectra = list(reader.iter_spectra())
        mass_range = reader.get_essential_metadata().mass_range
        shared = reader.has_shared_mass_axis
    return axis, spectra, mass_range, shared


def _tables(store: Path):
    return {
        child.name: anndata.read_zarr(str(child))
        for child in sorted((store / "tables").iterdir())
        if child.is_dir()
    }


def _assert_same_tables(left: Path, right: Path) -> None:
    a, b = _tables(left), _tables(right)
    assert a.keys() == b.keys()
    for name in a:
        x, y = a[name], b[name]
        assert x.shape == y.shape, name
        assert (x.X != y.X).nnz == 0, name
        assert x.var.equals(y.var), name
        assert x.obs.equals(y.obs), name


class TestACompressedFileReadsAsItsTwin:
    @pytest.mark.parametrize("mode", ["processed", "continuous"])
    def test_every_spectrum_axis_and_range_match(self, tmp_path, mode):
        plain, packed = _write_pair(tmp_path, mode)
        axis_a, spectra_a, range_a, shared_a = _read_all(plain)
        axis_b, spectra_b, range_b, shared_b = _read_all(packed)

        np.testing.assert_array_equal(axis_a, axis_b)
        assert range_a == range_b
        assert shared_a == shared_b == (mode == "continuous")
        assert len(spectra_a) == len(spectra_b) == 12
        for (ca, ma, ia), (cb, mb, ib) in zip(spectra_a, spectra_b):
            assert ca == cb
            np.testing.assert_array_equal(ma, mb)
            np.testing.assert_array_equal(ia, ib)

    def test_only_one_array_compressed(self, tmp_path):
        reference = write_imzml(tmp_path, name="plain")
        packed = write_imzml(
            tmp_path, name="half", intensity_compression=ZlibCompression()
        )
        _, spectra_a, range_a, _ = _read_all(reference)
        _, spectra_b, range_b, _ = _read_all(packed)
        assert range_a == range_b
        for (_, ma, ia), (_, mb, ib) in zip(spectra_a, spectra_b):
            np.testing.assert_array_equal(ma, mb)
            np.testing.assert_array_equal(ia, ib)

    @pytest.mark.parametrize("mode", ["processed", "continuous"])
    def test_the_stores_are_the_same(self, tmp_path, mode):
        plain, packed = _write_pair(tmp_path, mode)
        stores = []
        for source in (plain, packed):
            out = tmp_path / f"{source.stem}.zarr"
            assert convert_msi(
                str(source),
                str(out),
                dataset_id="ds",
                pixel_size_um=10,
                resampling_config=None,
            )
            stores.append(out)
        _assert_same_tables(*stores)

    def test_the_preview_does_not_call_it_truncated(self, tmp_path):
        """The last array ends at its encoded length, not count x width."""
        path = write_imzml(tmp_path, **ZLIB)
        preview = preview_msi(path)
        assert "truncat" not in str(preview).lower()


class TestCompressedMobility:
    MZS = [np.array([300.0, 300.0, 450.5, 600.25])] * 6
    MOBILITY = [np.array([0.95, 1.10, 1.02, 1.35])] * 6

    def _pair(self, tmp_path, **kwargs):
        return [
            write_mobility_imzml(
                tmp_path / f"{name}.imzML",
                kwargs.get("mzs", self.MZS),
                kwargs.get("mobility", self.MOBILITY),
                one_mz_block=kwargs.get("one_mz_block", True),
                zlib=zlib_on,
            )
            for name, zlib_on in (("plain", False), ("zlib", True))
        ]

    def test_a_continuous_export_shares_its_features(self, tmp_path):
        plain, packed = self._pair(tmp_path)
        results = []
        for path in (plain, packed):
            with ImzMLReader(path) as reader:
                assert reader.has_ion_mobility
                assert reader.has_shared_mobility_axis
                mzs, mobility = reader.get_shared_mobility_features()
                results.append((mzs, mobility, reader.get_mobility_value_range()))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        assert results[0][2] == results[1][2]

    def test_a_processed_export_gives_the_same_clouds(self, tmp_path):
        mzs = [
            np.sort(np.random.default_rng(i).uniform(200, 800, 3 + i)) for i in range(6)
        ]
        mobility = [np.linspace(0.8, 1.3, m.size) for m in mzs]
        plain, packed = self._pair(
            tmp_path, mzs=mzs, mobility=mobility, one_mz_block=False
        )
        clouds = []
        for path in (plain, packed):
            with ImzMLReader(path) as reader:
                assert reader.has_ion_mobility
                assert not reader.has_shared_mobility_axis
                clouds.append(list(reader.iter_mobility_spectra()))
        assert len(clouds[0]) == len(clouds[1]) == 6
        for a, b in zip(*clouds):
            assert a[0] == b[0]
            for x, y in zip(a[1:], b[1:]):
                np.testing.assert_array_equal(x, y)

    def test_the_mobility_stores_are_the_same(self, tmp_path):
        plain, packed = self._pair(tmp_path)
        stores = []
        for source in (plain, packed):
            out = tmp_path / f"{source.stem}.zarr"
            assert convert_msi(
                str(source),
                str(out),
                dataset_id="ds",
                pixel_size_um=10,
                resampling_config=None,
            )
            stores.append(out)
        assert any(name.endswith("_mobility") for name in _tables(stores[0]))
        _assert_same_tables(*stores)

    def test_a_damaged_mobility_stream_leaves_no_mobility_range(
        self, tmp_path, thyra_logs
    ):
        """A mobility array that cannot be read is said once, by name (D82).

        The survey has no shared axis and no range, so the heatmap and the
        grid each decline; the summed table is still written.
        """
        _, packed = self._pair(tmp_path, one_mz_block=False)
        text = packed.read_text("latin-1")
        offsets = [
            int(m)
            for m in re.findall(
                r'mobilityArray"/>.*?external offset" value="(\d+)"', text
            )
        ]
        ibd = packed.with_suffix(".ibd")
        raw = bytearray(ibd.read_bytes())
        raw[offsets[2] : offsets[2] + 4] = b"\xff\xff\xff\xff"
        ibd.write_bytes(bytes(raw))
        with thyra_logs("thyra.readers.imzml.imzml_reader") as records:
            with ImzMLReader(packed) as reader:
                assert reader.get_mobility_value_range() is None
                assert not reader.has_shared_mobility_axis
        assert any(
            "spectrum 2's ion mobility array is not a readable zlib stream"
            in r.getMessage()
            for r in records
        )
        out = tmp_path / "damaged.zarr"
        assert convert_msi(
            str(packed),
            str(out),
            dataset_id="ds",
            pixel_size_um=10,
            resampling_config=None,
        )
        assert list(_tables(out)) == ["ds_z0"]


class TestAStreamThatDoesNotInflateStops:
    def _damage(self, path: Path, spectrum: int, array: str, edit) -> None:
        text = path.read_text(encoding="utf-8")
        blocks = re.findall(
            rf'ref="{array}"/>.*?external offset" value="(\d+)"', text, re.DOTALL
        )
        offset = int(blocks[spectrum])
        ibd = path.with_suffix(".ibd")
        raw = bytearray(ibd.read_bytes())
        edit(raw, offset)
        ibd.write_bytes(bytes(raw))

    def test_garbage_bytes_name_the_array(self, tmp_path):
        path = write_imzml(tmp_path, **ZLIB)

        def scramble(raw, offset):
            raw[offset : offset + 6] = b"\x00\x01\x02\x03\x04\x05"

        self._damage(path, 3, "intensityArray", scramble)
        with ImzMLReader(path) as reader:
            with pytest.raises(ConversionRefused) as excinfo:
                list(reader.iter_spectra())
        message = str(excinfo.value)
        assert "spectrum 3's intensity array" in message
        assert "zlib" in message

    def test_a_stream_cut_short_by_its_encoded_length(self, tmp_path):
        path = write_imzml(tmp_path, **ZLIB)
        text = path.read_text(encoding="utf-8")
        encoded = re.findall(
            r'ref="mzArray"/>.*?external encoded length" value="(\d+)"',
            text,
            re.DOTALL,
        )
        poison_cv_param(path, 1, "mzArray", "IMS:1000104", str(int(encoded[1]) - 5))
        with ImzMLReader(path) as reader:
            with pytest.raises(ConversionRefused, match="spectrum 1's m/z array"):
                reader.get_common_mass_axis()

    def test_a_count_the_stream_does_not_hold(self, tmp_path):
        path = write_imzml(tmp_path, n_peaks=5, **ZLIB)
        for array in ("mzArray", "intensityArray"):
            poison_cv_param(path, 0, array, "IMS:1000103", "4")
        with ImzMLReader(path) as reader:
            with pytest.raises(ConversionRefused, match="more than the 4 values"):
                list(reader.iter_spectra())


class TestRefusals:
    def test_a_compressed_array_with_no_encoded_length(self, tmp_path):
        path = write_imzml(tmp_path, **ZLIB)
        text = path.read_text(encoding="utf-8")
        edited = re.sub(r'<cvParam accession="IMS:1000104"[^>]*/>', "", text, count=1)
        path.write_text(edited, encoding="utf-8")
        reader = ImzMLReader(path)
        with pytest.raises(ConversionRefused, match=r"no encoded length .*IMS:1000104"):
            reader._ensure_parser_initialized()

    def test_a_truncated_ibd_is_judged_on_the_encoded_length(self, tmp_path):
        path = write_imzml(tmp_path, **ZLIB)
        ibd = path.with_suffix(".ibd")
        ibd.write_bytes(ibd.read_bytes()[:-10])
        reader = ImzMLReader(path)
        with pytest.raises(ConversionRefused, match="truncated"):
            reader._ensure_parser_initialized()

    @pytest.mark.parametrize(
        "accession, name",
        [
            ("MS:1002312", "MS-Numpress linear prediction compression"),
            ("MS:1003780", "zstd compression"),
            ("IMS:1005002", "lz4 compression"),
        ],
    )
    def test_any_other_compression_is_refused_by_name(self, tmp_path, accession, name):
        path = write_imzml(tmp_path)
        text = path.read_text(encoding="utf-8")
        needle = 'accession="MS:1000576" name="no compression"'
        assert needle in text
        path.write_text(
            text.replace(needle, f'accession="{accession}" name="{name}"', 1),
            encoding="utf-8",
        )
        reader = ImzMLReader(path)
        with pytest.raises(ConversionRefused) as excinfo:
            reader._ensure_parser_initialized()
        message = str(excinfo.value)
        assert name in message and "MS:1000574" in message

    def test_zlib_beside_no_compression_is_refused(self, tmp_path):
        path = write_imzml(tmp_path, **ZLIB)
        text = path.read_text(encoding="utf-8")
        needle = '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
        assert needle in text
        path.write_text(
            text.replace(
                needle,
                needle
                + '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>',
                1,
            ),
            encoding="utf-8",
        )
        reader = ImzMLReader(path)
        with pytest.raises(ConversionRefused, match="no compression and zlib"):
            reader._ensure_parser_initialized()

    def test_a_mobility_array_in_numpress_is_refused(self, tmp_path):
        path = write_mobility_imzml(
            tmp_path / "numpress.imzML",
            [np.array([300.0, 450.0])] * 2,
            [np.array([0.9, 1.1])] * 2,
        )
        text = path.read_text("latin-1").replace(
            'accession="MS:1000576" name="no compression"',
            'accession="MS:1002314" name="MS-Numpress short logged float compression"',
        )
        path.write_text(text, "latin-1")
        reader = ImzMLReader(path)
        with pytest.raises(ConversionRefused, match="on its ion mobility array"):
            reader._ensure_parser_initialized()

    def test_an_array_stating_another_compression_than_its_group(self, tmp_path):
        path = write_imzml(tmp_path, **ZLIB)
        text = path.read_text(encoding="utf-8")
        first = text.index('<binaryDataArray encodedLength="0">')
        anchor = text.index("</binaryDataArray>", first)
        text = (
            text[:anchor]
            + '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
            + text[anchor:]
        )
        path.write_text(text, encoding="utf-8")
        reader = ImzMLReader(path)
        with pytest.raises(ConversionRefused, match="states its own compression"):
            reader._ensure_parser_initialized()


class TestDecode:
    VALUES = np.arange(10, dtype="<f8")

    def _decode(self, tmp_path, payload: bytes, count: int = 10):
        blob = tmp_path / "blob.bin"
        blob.write_bytes(b"\x00" * 16 + payload)
        with open(blob, "rb") as handle:
            return decode_zlib_array(
                handle, 16, count, "<f8", len(payload), "spectrum 0's m/z array"
            )

    def test_a_whole_stream(self, tmp_path):
        out = self._decode(tmp_path, zlib.compress(self.VALUES.tobytes()))
        np.testing.assert_array_equal(out, self.VALUES)

    def test_bytes_after_the_stream(self, tmp_path):
        payload = zlib.compress(self.VALUES.tobytes()) + b"\x00\x00"
        with pytest.raises(ConversionRefused, match="ends 2 bytes before"):
            self._decode(tmp_path, payload)

    def test_too_few_values(self, tmp_path):
        payload = zlib.compress(self.VALUES[:9].tobytes())
        with pytest.raises(ConversionRefused, match="holds 72 bytes"):
            self._decode(tmp_path, payload)

    def test_a_large_stream_is_not_inflated_whole(self, tmp_path):
        """A wrong count cannot make the read allocate the whole stream."""
        payload = zlib.compress(b"\x00" * 50_000_000)
        tracemalloc.start()
        try:
            with pytest.raises(ConversionRefused, match="more than the 10 values"):
                self._decode(tmp_path, payload)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # The compressed bytes (about 50 kB) and one array, not 50 MB.
        assert peak < 5_000_000

    def test_no_encoded_length_is_never_read_as_the_rest_of_the_file(self, tmp_path):
        """``read(-1)`` would read to the end of the .ibd."""
        blob = tmp_path / "blob.bin"
        blob.write_bytes(zlib.compress(self.VALUES.tobytes()))
        with open(blob, "rb") as handle:
            with pytest.raises(ConversionRefused, match="states no encoded length"):
                decode_zlib_array(handle, 0, 10, "<f8", -1, "x")

    def test_a_count_no_array_can_hold(self, tmp_path):
        with pytest.raises(ConversionRefused, match="more than any array"):
            self._decode(tmp_path, zlib.compress(b"\x00"), count=2**62)

    def test_a_file_cut_inside_the_stream(self, tmp_path):
        payload = zlib.compress(self.VALUES.tobytes())
        blob = tmp_path / "blob.bin"
        blob.write_bytes(payload[:-3])
        with open(blob, "rb") as handle:
            with pytest.raises(ConversionRefused, match="truncated"):
                decode_zlib_array(handle, 0, 10, "<f8", len(payload), "x")


class TestAParserBuiltWithoutThyrasHook:
    def test_a_compressed_read_is_refused_by_name(self, tmp_path):
        """A bare pyimzml parser has no encoded lengths recorded.

        The hook is installed process-wide once any reader has run, so the
        recorded lengths are removed here to stand for a parser built first.
        """
        path = write_imzml(tmp_path, **ZLIB)
        parser = ImzMLParser(str(path), parse_lib="ElementTree")
        parser.__dict__.pop(ENCODED_LENGTHS_ATTRIBUTE, None)
        try:
            with pytest.raises(ConversionRefused, match="states no encoded length"):
                read_spectrum_mzs_only(parser, 0)
        finally:
            parser.m.close()


class TestCompressionTerms:
    def test_a_user_param_is_not_a_compression_term(self, tmp_path):
        """Only controlled-vocabulary terms state a compression."""
        path = write_imzml(tmp_path)
        text = path.read_text(encoding="utf-8")
        needle = '<referenceableParamGroup id="mzArray">'
        assert needle in text
        path.write_text(
            text.replace(
                needle,
                needle + '<userParam name="lossless compression" value="none"/>',
                1,
            ),
            encoding="utf-8",
        )
        with ImzMLReader(path) as reader:
            assert len(list(reader.iter_spectra())) == 6

    def test_names_come_from_the_accession(self):
        group = type(
            "G",
            (),
            {"cv_params": [(None, "MS:1000574", None, "wrong name", "", None, None)]},
        )()
        assert compression_terms(group) == {"zlib compression"}

    def test_a_group_with_none_states_nothing(self):
        group = type("G", (), {"cv_params": [("64-bit float", "MS:1000523")]})()
        assert compression_terms(group) == frozenset()
