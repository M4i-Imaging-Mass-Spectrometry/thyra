# API Reference

!!! tip "In plain words"
    [Change how Thyra converts](settings.md#convert-from-python) shows the
    common settings from Python. This page documents every function.

Thyra's Python API centres on two functions: `convert_msi`, which does the
work, and `preview_msi`, which tells you what an input is without converting
it. For most use cases those are all you need. The remaining sections document
configuration types, metadata objects, and base classes for advanced users who
want to inspect results or extend Thyra with new formats.

---

## Converting Data

The primary entry point. Detects the input format, reads metadata, and writes
a SpatialData/Zarr directory.

### Basic usage

```python
from thyra import convert_msi

# Minimal -- auto-detects format and pixel size
success = convert_msi("input.imzML", "output.zarr")

# With explicit parameters
success = convert_msi(
    "data/experiment.d",
    "output/experiment.zarr",
    dataset_id="hippocampus",
    pixel_size_um=10.0,
)

# Pixels that are not square: x, then y, in micrometers
success = convert_msi("linescan.imzML", "linescan.zarr", pixel_size_um=(40, 150))
```

!!! warning "The Python API does not resample by default"
    `resampling_config` defaults to `None`, and nothing builds one for you, so
    the call above keeps the original mass axis. The `thyra` command-line tool
    is the opposite -- it resamples unless you pass `--no-resample`, because
    the default is applied in the CLI layer rather than in `convert_msi`. Pass
    a `resampling_config` explicitly to get the CLI's behaviour from Python.

### With resampling configuration

```python
success = convert_msi(
    "input.imzML",
    "output.zarr",
    resampling_config={
        "method": "nearest_neighbor",
        "axis_type": "orbitrap",
        "target_bins": 50000,
    },
)
```

### Multi-region dataset (select one region)

`region` takes either a `.mis` Area Name or a DB RegionNumber. A string is
matched against the area names first and only parsed as a number if no name
matches, so the two forms below are not interchangeable -- area `'03'` need not
be RegionNumber 3. A name that two Areas share is refused; pass the
RegionNumber instead.

```python
# By the name flexImaging gives the area
success = convert_msi(
    "data/slide.d",
    "output/tissue_only.zarr",
    region="03",
)

# By the database's own region number, which starts at 0
success = convert_msi(
    "data/slide.d",
    "output/tissue_only.zarr",
    region=0,
)
```

Any integer type works as a RegionNumber, so a value read from
`obs["region_number"]` selects its region. The store then describes only that
region: its `uns["regions"]` entry and its MS/MS schedule.

Thyra logs the RegionNumber-to-Area-Name mapping at `INFO` when it opens a
multi-region dataset. See [`--region`](cli.md#conversion) for the detail.
The timsTOF reader and the Waters reader can select a region. On Waters the
regions are the ones the run's method file declares, numbered from 1; a run
that declares none accepts only `region=1`. Every other format refuses
`region`, and the call returns `False`.

### Several inputs, one store

A list of inputs converts into one store that holds one dataset per input.
Give one dataset id for each, in the same order:

```python
success = convert_msi(
    ["pos.imzML", "neg.imzML"],
    "brain.zarr",
    dataset_id=["pos", "neg"],
)
```

Every other argument applies to every input. The call is all or nothing: it
returns `True` only when the store holds every dataset. If one input fails,
no store is written and the reason names the input. See
[Output format](output-format.md#several-datasets-in-one-store) for what the
store holds.

### Large datasets

Nothing to switch on: every conversion makes two passes over the source and
writes each table from memory-mapped arrays, so the matrix is never held in
RAM. The `streaming` keyword older code passes is accepted and selects
nothing.

### Arguments it does not know

`convert_msi` refuses a keyword it does not use, before it opens the source.
The error names each one. A reader option passed as a plain keyword is
pointed to `reader_options`. A reader option the file type does not use is
named in a warning, as the command line does.

### Asking why a conversion failed

`convert_msi` returns `False` when a conversion fails, and logs the reason.
A program that has to show the reason to its own user passes
`raise_on_failure=True`. The call then raises instead of returning `False`.

```python
import thyra

try:
    thyra.convert_msi("slide.d", "slide.zarr", raise_on_failure=True)
except thyra.ConversionFailed as e:
    print(f"Not converted: {e}")
```

Two exceptions can come out. `ConversionRefused` means Thyra declined: a bad
argument, a path that is missing or taken, or a source it does not accept.
`ConversionFailed` means the conversion failed for any other reason. The
first is a kind of the second, and also a `ValueError`. The message is the
reason that was logged. A partial store is set aside before the exception
is raised, so the same call can usually be retried at once. When the last
rename failed, the message names the folder that holds the finished store.
An interrupt raises `KeyboardInterrupt`.

### Full signature

::: thyra.convert.convert_msi

---

## Previewing an Input

`preview_msi` answers "what is this file?" without converting it. It detects
the format, builds the reader, and reads metadata only -- no spectra are
decoded and no store is written -- so it is cheap enough to call while a user
waits. It is the entry point behind the Ousia import wizard's per-sample
preview card.

Two properties make it usable directly from UI code:

- **It never raises.** Any failure -- a path that does not exist, an
  unrecognised format, a truncated file -- comes back as an `MsiPreview` with
  `readable=False` and `error` set to the message. Check `readable` before
  reading the numeric fields; they hold zeroes when it is `False`.
- **It is fast.** The design budget is under 500 ms for inputs up to about
  50 GB, because it never touches the spectra. Each format answers from its
  header: a Bruker `.d` from `analysis.tdf`, an imzML from the block before
  `<run>` -- 0.4 ms whether that document is 29 MB or 2.0 GiB. One step is
  bounded by the file rather than by its header, and it is worth knowing
  about: a processed-mode imzML records its mass range per spectrum, so
  reading it costs a pass over the XML (3.9 s on a 2.0 GiB document, 53 ms on
  a 29 MB one). A continuous-mode one shares a single m/z array across every
  spectrum, so its first spectrum states the range and the pass stops there.
  Neither pass opens the `.ibd`.

```python
from pathlib import Path

from thyra import preview_msi

p = preview_msi(Path("example_data/synthetic_brain.imzML"))

if p.readable:
    print(p.grid_dims)        # (48, 36)
    print(p.n_pixels)         # 1728
    print(p.mz_range)         # (250.0, 1200.0)
    print(p.pixel_size_um)    # 25.0
    print(p.instrument_type)  # AxisType.CONSTANT
else:
    print("cannot read:", p.error)
```

Failure looks the same shape, which is the point:

```python
p = preview_msi(Path("no/such/file.imzML"))
print(p.readable, p.error)
# False Path does not exist: no\such\file.imzML
```

Two fields can come back as `None` rather than a number, and both mean "the
file does not say, and a preview will not decode spectra to find out":
`n_pixels` for a PHI acquisition, whose occupied pixels are a property of the
ion-event stream; and `mz_range` for an imzML written without the observed-m/z
cvParams `MS:1000528` / `MS:1000527`, which IONTOF SurfaceLab omits. Neither is
filled in with a plausible substitute -- taking an imzML's range from its first
spectrum was measured 28 Da narrow on a real file.

`instrument_type` is the `AxisType` the resampling decision tree would pick for
this input, so a caller can show the default before the user commits to it.
`tof_law` is the `(A, B)` width-law pair the instrument declares, or `None`.
Pass one pair as `tof_a`/`tof_b` to every conversion that should share a
`tof` axis.
`spectrum_representation` (`"profile"` or `"centroid"`) and `analyzer` are what
a conversion records in `msi_metadata.ms_analysis`. Each is `None` where the
conversion leaves it out, which includes a representation Thyra only guessed.
For an imzML, both follow the first spectrum, while a conversion follows every
spectrum it converts. The two can differ in a file that mixes kinds of spectra.
`width_at_mz` is the `(width_da, reference_mz)` bin width a resampling
conversion uses when you send no axis settings.
`has_escdat_folder` reports whether `<path>/EscDat/` exists, which is how a
downstream tool decides whether EscDat-derived registration is available.

::: thyra.preview.preview_msi
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.preview.MsiPreview
    options:
      show_root_heading: true
      heading_level: 3

---

## Planning One Mass Axis

`plan_mass_axis` reads the header of each source (no spectra) and decides one
mass axis for all of them. The returned `MassAxisPlan` is passed to
`convert_msi` as `resampling_config`, and can be saved to a JSON file for the
`--mass-axis-plan` command-line option. See
[One axis for several data sets](resampling.md#one-axis-for-several-data-sets).

::: thyra.mass_axis_plan.plan_mass_axis
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.resampling.plan.MassAxisPlan
    options:
      show_root_heading: true
      heading_level: 3

---

## Listing Regions

`list_regions` names the regions of an input without converting it: each
region's number, `.mis` Area name, spectrum count and box in the store's pixel
grid. An input with one region lists that region, with the number the source
states. A format without regions gives one entry, numbered 1, for the whole
raster. To write one store per region of a timsTOF slide, one region or many:

```python
import thyra

for region in thyra.list_regions("data/slide.d"):
    number = region["region_number"]
    thyra.convert_msi("data/slide.d", f"output/region_{number}.zarr", region=number)
```

::: thyra.regions.list_regions
    options:
      show_root_heading: true
      heading_level: 3

---

## Listing Datasets

`list_datasets` says which datasets a converted store holds, and what the
store records about each: its pixel size, its coordinate systems and the
names of its elements. It reads a store of one dataset and a store of
several the same way, so a tool does not have to know both layouts. A
store whose root attributes record no dataset id is refused with a
`ValueError`; some stores written by early Thyra versions are of that
kind.

```python
import thyra

for dataset_id, block in thyra.list_datasets("brain.zarr").items():
    print(dataset_id, block["pixel_size_x_um"], block["elements"]["tables"])
```

::: thyra.datasets.list_datasets
    options:
      show_root_heading: true
      heading_level: 3

---

## Resampling Configuration

When you pass `resampling_config` to `convert_msi`, the dictionary keys map
to the fields of `ResamplingConfig`. You can pass a plain dict (as shown in
the examples above) or construct the dataclass directly. Every number must
be finite: a NaN or an infinity is refused, as is one given as
`intensity_threshold`. The values are checked as the command line checks
its options: widths, tolerances and m/z bounds must be positive, and a bin
count a whole number of at least 2.

```python
from thyra.resampling.types import ResamplingConfig, ResamplingMethod, AxisType

config = ResamplingConfig(
    method=ResamplingMethod.NEAREST_NEIGHBOR,
    axis_type=AxisType.ORBITRAP,
    target_bins=50000,
)

success = convert_msi("input.imzML", "output.zarr", resampling_config=config)
```

::: thyra.resampling.types.ResamplingConfig
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.resampling.types.ResamplingMethod
    options:
      show_root_heading: true
      heading_level: 3
      members: true

::: thyra.resampling.types.AxisType
    options:
      show_root_heading: true
      heading_level: 3
      members: true

---

## Metadata Types

Readers expose metadata through two dataclasses. `EssentialMetadata` contains
everything needed for conversion decisions (grid size, mass range, memory
estimate). `ComprehensiveMetadata` wraps essential metadata and adds
vendor-specific details for provenance and QC.

```python
from thyra.readers.imzml import ImzMLReader

with ImzMLReader("sample.imzML") as reader:
    meta = reader.get_essential_metadata()
    print(f"Grid: {meta.dimensions}")
    print(f"m/z range: {meta.mass_range}")
    print(f"Spectra: {meta.n_spectra}")
    print(f"Peaks: {meta.total_peaks}")
```

::: thyra.metadata.types.EssentialMetadata
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.metadata.types.ComprehensiveMetadata
    options:
      show_root_heading: true
      heading_level: 3

---

## Metadata Schema

The versioned, ontology-mapped `uns["msi_metadata"]` block every store
carries. See [Metadata Schema](metadata-schema.md) for the storage
contract, the CLI (`thyra metadata`, `thyra validate`,
`thyra export-metaspace`), and the versioning rules.

`read_metadata_document` builds the block from a *raw* source instead of
reading it back out of a store, so the same document is available before
a conversion and for a source that will never be converted at all.

```python
from thyra import read_metadata_document
from thyra.metadata.schema import (
    read_msi_metadata_blocks,
    to_metaspace,
    validate_document,
)

blocks = read_msi_metadata_blocks("output.zarr")
meta, issues = validate_document(blocks["msi_dataset_z0"])
submission, warnings = to_metaspace(meta)

# The same document, from the raw file rather than the store
document = read_metadata_document("raw_data.d")
```

::: thyra.metadata.schema.models.MSIMetadata
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.metadata.schema.validate.validate_document
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.metadata.schema.store_io.read_msi_metadata_blocks
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.metadata.document.read_metadata_document
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.metadata.schema.metaspace.to_metaspace
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.metadata.schema.builder.build_msi_metadata
    options:
      show_root_heading: true
      heading_level: 3

---

## Reader Base Class

All format readers (ImzML, Bruker, Waters, PHI) inherit from this base class.
If you are writing a custom reader for a new format, subclass `BaseMSIReader`
and implement the abstract methods below. See
[Supported Formats](supported-formats.md) for which optional methods are worth
implementing and what each one buys you.

::: thyra.core.base_reader.BaseMSIReader
    options:
      members:
        - get_essential_metadata
        - get_comprehensive_metadata
        - get_common_mass_axis
        - get_mass_axis_annotations
        - get_optical_image_paths
        - get_primary_optical_image_path
        - iter_spectra
        - has_acquisition_order
        - iter_spectra_with_acquisition_order
        - get_region_map
        - get_region_info
        - has_shared_mass_axis
        - has_ion_mobility
        - get_mobility_axis
        - iter_mobility_spectra
        - get_fragmentation
        - iter_precursor_spectra
        - has_frame_scans
        - iter_frame_scans
        - close

A reader whose summed spectrum, mobility point cloud and precursor spectra
all derive from one raw read per pixel can hand that read over as a record,
so a conversion that writes several tables reads the source once per pass
(design decision D5). The Bruker TDF reader does; the record's contract is:

::: thyra.core.frames.FrameScans

---

## Converter Base Class

All output converters inherit from this base class. Currently only
SpatialData output is supported, but the architecture allows adding new output
formats by subclassing `BaseMSIConverter`.

::: thyra.core.base_converter.BaseMSIConverter
    options:
      members:
        - convert
        - pixel_size_um
        - pixel_size_source
        - dataset_id
        - handle_3d

---

## Format Detection and Plugin Registry

Thyra uses a registry to map file extensions and directory structures to the
correct reader and converter classes. The public functions below let you detect
formats programmatically or register your own reader/converter.

### Detecting a format

```python
from pathlib import Path
from thyra.core.registry import detect_format

fmt = detect_format(Path("experiment.imzML"))  # "imzml"
fmt = detect_format(Path("data.d"))            # "bruker" or "rapiflex"
fmt = detect_format(Path("data.raw"))          # "waters"
```

### Registering a custom reader

```python
from thyra.core.registry import register_reader
from thyra.core.base_reader import BaseMSIReader

@register_reader("my_format")
class MyFormatReader(BaseMSIReader):
    ...
```

The decorator runs when your module is imported, and the format is
available from that point on. Thyra's own readers work the same way, but
nothing imports them up front: the registry holds a table of
`format -> module` and imports a format's module the first time that
format is looked up or detected. So `import thyra` loads no reader, no
converter and no `spatialdata`, and importing the metadata schema on its
own costs a pydantic model rather than the whole imaging stack.

::: thyra.core.registry.detect_format
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.core.registry.register_reader
    options:
      show_root_heading: true
      heading_level: 3

::: thyra.core.registry.register_converter
    options:
      show_root_heading: true
      heading_level: 3
