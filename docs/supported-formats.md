# Supported Formats

!!! tip "In plain words"
    [Which files can I convert?](which-files.md) says what to point Thyra at
    for each instrument, in plain words. This page has every detail.

Thyra reads seven MSI formats and writes all of them into the same
SpatialData/Zarr layout. The input format is detected from the path and no flag
selects it. The `--format` option on the CLI and `format_type` in the Python
API both name the *output* format, not the input; `spatialdata` is its only
value, and `--format` is deprecated and hidden from `--help` while still being
accepted (see the [CLI Reference](cli.md#conversion)).

| Format | Path shape | Detected by | Vendor SDK |
|---|---|---|---|
| **imzML** | `.imzML` file + `.ibd` | extension, `.ibd` must exist | none |
| **Bruker timsTOF** | `.d` directory | `analysis.tsf` or `analysis.tdf` | bundled DLL |
| **Bruker solariX** | `.d` directory | `peaks.sqlite` + `ImagingInfo.xml` | none |
| **Bruker Rapiflex** | directory | `*.dat` + `*_poslog.txt` + `*_info.txt` | none |
| **Waters MassLynx** | `.raw` **directory** | `_FUNC*.DAT` files inside | bundled DLL |
| **PHI SmartSoft-TOF** | `.raw` **file** | `SOFH` magic in first 4 bytes | none |
| **mzPeak** | `.mzpeak` file | ZIP magic + `mzpeak_index.json` member | none |

```bash
thyra sample.imzML       out.zarr   # imzML
thyra sample.d           out.zarr   # Bruker timsTOF or solariX (see below)
thyra rapiflex_folder/   out.zarr   # Bruker Rapiflex
thyra waters_run.raw/    out.zarr   # Waters (a directory)
thyra tofsims_run.raw    out.zarr   # PHI (a file)
thyra sample.mzpeak      out.zarr   # mzPeak (experimental)
```

Two Bruker instrument families share the `.d` extension and are told apart by
what the directory contains: timsTOF writes `analysis.tsf`/`analysis.tdf`,
solariX (FT-ICR / MRMS) writes `peaks.sqlite` alongside `ImagingInfo.xml`.

Shimadzu `.imdx` and `.kbd` files are recognised but not read yet. Thyra stops
and names the workaround: export the dataset as imzML from IMAGEREVEAL MS and
convert that.

---

## The `.raw` collision

Two vendors claim `.raw`, and they are told apart by **shape, not extension**:

- **Waters** `.raw` is a *directory* containing `_FUNC001.DAT`, `_FUNC002.DAT`, …
- **PHI** `.raw` is a *single file* whose header begins with the ASCII magic
  `SOFH`

Detection checks the directory case first, then the file magic. A `.raw` file
that is neither -- a Thermo `.raw`, for instance -- raises an error naming both
possibilities, rather than a confusing Waters-specific complaint (a `.raw`
folder with no `_FUNC` files is reported as an incomplete Waters
acquisition):

```
Unrecognised .raw file: <path>. Expected either a Waters directory containing
_FUNC*.DAT files, or a PHI SmartSoft-TOF file beginning with the SOFH magic.
```

---

## What each format provides

Not every source carries every kind of metadata. This is what Thyra can
actually populate from each.

| | imzML | timsTOF | solariX | Rapiflex | Waters | PHI | mzPeak |
|---|---|---|---|---|---|---|---|
| Pixel size from metadata | when declared | yes | yes (`.mis`) | yes (`_info.txt`) | yes (a line scan's short axis from the method's step) | yes | when declared |
| Optical image | -- | yes | yes | yes | -- | -- | -- |
| Optical alignment | -- | yes (`.mis`) | -- | yes (`.mis`) | -- | -- | -- |
| Multi-region | -- | yes | recorded | recorded | yes, when the method declares regions | mosaic tiles | recorded |
| 3D / multi-slice | yes | -- | -- | -- | -- | -- | -- |
| Native non-m/z axis kept | -- | -- | -- | -- | -- | flight time, with `--no-resample` | -- |

Anything a format does not supply is simply absent from the output rather than
guessed at. That includes the pixel size: when a source cannot report it, the
conversion stops before writing anything and asks for `--pixel-size`.

"Optical image" means TIFF, JPEG, PNG or BMP, matched case-insensitively on the
suffix -- FlexImaging exports more than TIFF, and a Rapiflex `.mis` regularly
names a `.jpg`. Which of a folder's images is the alignment image is decided by
the `.mis`, not by the search: `<ImageFile>` names it, and Thyra resolves that
name against the acquisition folder. (`<OriginalImage>` holds an absolute path
on the machine that acquired the data, drive letter and all. It is never
opened, and a store keeps only its file name, as it does for every path a
vendor recorded -- see [Output Format](output-format.md).)

---

## imzML

The open interchange format, read through
[pyimzML](https://github.com/alexandrovteam/pyimzML). Both storage modes work:

- **continuous** -- every spectrum shares one m/z array, so the common mass
  axis is read once. A file that says continuous but writes an m/z array per
  spectrum is read as processed
- **processed** -- each spectrum carries its own m/z values, so building the
  common axis requires a pass over every spectrum

An `.imzML` without its `.ibd` beside it is rejected up front, because the XML
holds only offsets and the binary holds the data.

**Pixel numbering.** The specification numbers x and y from 1, and Thyra
subtracts that to reach the 0-based indices the store uses. Exports numbered
from **0** exist too, and a fixed subtraction would put their first column at
`x = -1`, so the base is measured: a file whose smallest coordinate is 0 is
rebased on 0, and a file starting at 1 -- or at 5, because it is a crop of a
larger slide -- keeps the base of 1 and does not move. z is separate and rebases on
the smallest plane present, because z has no origin to preserve.
`coordinate_systems.global.coordinate_offsets_px` records the file's own
coordinate of index 0 on each axis, and the `"acquisition"` coordinate system
puts it back (see
[Coordinate Systems](coordinate-systems.md#the-acquisition-system)). A file
that states no z records 0 for z.

**Planes.** An imzML states position z (`IMS:1000052`) on every spectrum or on
none, as an mzPeak archive does. Thyra refuses a file that states it on some
spectra only. It also refuses one that states z through a parameter group,
because the parser does not read it there and would sum the planes. A z term
without a value counts as no z.

**MS levels.** MSn spectra are left out on pixels that hold an MS1 spectrum
too, by the rule the mzPeak reader uses. The level (`MS:1000511`) is read on
the spectrum or in a parameter group it references. Level 0 or no level counts
as MS1. An MSn spectrum on a pixel of its own is kept. A spectrum that is left
out adds nothing to the mass axis, the mass range or the counts.

**Pixel size.** Read from `IMS:1000046` and `IMS:1000047`, and both have to be
there. They may sit in a parameter group the scan settings reference; the name
and unit are then read from the group too. A value with no unit is read as
micrometres. A unit other than millimetre, micrometre or nanometre is not
read: the log names it, and the conversion asks for `--pixel-size`. Until 2017 `IMS:1000046`
was named "pixel size" and gave the *area* of a pixel. Under that name it is
not read: the log says why, and the conversion asks for `--pixel-size`. See
[imzML Parser Notes](imzml-parser-notes.md#ims1000046-was-an-area-until-2017).

**Previewing reads the head, not the document.** An imzML states its raster,
its pitch, its instrument and its spectrum count in the block before `<run>`,
and `preview_msi` answers from there -- 0.4 ms whether the document is 29 MB or
2.0 GiB. The mass range is the one thing it
does not hold, and it is read from the per-spectrum `MS:1000528` / `MS:1000527`
terms in the XML -- the same extrema, to the six decimals the file records,
without opening the binary. On a continuous-mode file every spectrum shares one
m/z array, so the first spectrum states the range and the read stops there
(checked against the file's own first spectra, not taken on trust); a
processed-mode file is read to the end. A writer that omits those terms, as IONTOF
SurfaceLab does, leaves the range genuinely unknown and a preview reports it as
`None` rather than guessing from one spectrum. The head is trusted only when
its declarations fit together. It must declare at least one spectrum, a raster
of at least 1 x 1 that holds them all, and a first spectrum at x and y of 1 or
more. Any other file is read the full way, as a conversion reads it. Most
0-based files show up here: their declared raster is one short per axis.
Known limits: a wrong count that still fits the raster is reported as stated,
and so is a 0-based file whose spectra fit its one-short raster. A conversion
is unaffected -- it reads every coordinate as before.

**Ion mobility.** imzML defines two binary arrays, but TIMSCONVERT and
TIMSImaging add a third for mobility, declared through a param group bound to
`MS:1003006` (mean inverse reduced ion mobility array, unit `MS:1002814`).
Thyra reads it. The MSI table is summed over mobility as always -- a shared
m/z block that repeats a value where mobility splits a feature collapses to
one column -- and, for a continuous export (one shared feature list), the
`(m/z, mobility)` pairs are also written as a mobility-resolved sibling
table; see [Output Format](output-format.md#ion-mobility). The list counts as
shared only when every spectrum has the same m/z block and the same mobility
array; otherwise the file is read as per pixel. A NaN or infinite mobility
value withholds the mobility: only the summed table is written, with a
`WARNING`. A processed export
(per-pixel point cloud, as TIMSCONVERT writes) gets the summed table and the
mass-mobility heatmap, and with `--mobility-grid` the mobility-resolved table
too, binned onto the heatmap's channels as for Bruker TDF. Arrays stored
with zlib compression, as TIMSCONVERT writes by default, are read; any other
compression is refused. TIMSCONVERT writes no pixel size, so pass
`--pixel-size`. It corrects 1/K0 for the tunnel pressure by default, with
one value for the whole run. A conversion of the `.d` corrects each frame, so
the two can differ slightly; see "1/K0 and pressure" under Bruker timsTOF.
Thyra keeps the 1/K0 of an imzML as written. When the array
states 1/K0 in `MS:1002814`, the sibling table also carries each feature's
collision cross section, `var["ccs"]`, for an assumed charge of 1; see
[Output Format](output-format.md#collision-cross-section).

See [imzML Parser Notes](imzml-parser-notes.md) for the hazards Thyra works
around in the underlying library.

## Bruker timsTOF

`.d` directories containing `analysis.tsf` (TOF only) or `analysis.tdf` (TIMS
engaged). When both are there, the one that holds data is read, `analysis.tsf`
if both do: a 0-byte database is what a stray probe leaves behind. Reading
goes through Bruker's `timsdata` library, which is bundled
for Windows and Linux. This is the richest source Thyra handles: it carries
optical microscopy images, FlexImaging `.mis` teaching points for MSI-to-optical
registration, and per-pixel region annotations for multi-region slides.

Bruker's library opens a database in WAL mode (every real
`calibration.sqlite`, some `analysis.tsf`) read-write in place, and puts
`-shm` and `-wal` files beside it inside the `.d` for as long as it runs. A
clean finish removes them; a killed run can leave them, harmlessly, until the
next clean conversion. So a conversion needs to be able to write to the `.d`
folder: when such a database is in WAL mode and the folder cannot be written,
Thyra refuses before the library opens it, in one line naming the database.
Copy the `.d` somewhere writable, or, when only `calibration.sqlite` is named,
pass `--no-recalibrated` (ion mobility is then not corrected for pressure).
`thyra metadata` opens no library and writes nothing.

Not every `.d` is an image. The tables that give a frame a raster position,
`MaldiFrameInfo` and `MaldiFrameLaserInfo`, are absent from a run that imaged
nothing -- an electrospray acquisition on the same instrument family, for
instance -- and Thyra refuses to convert one, by name: there are no pixels to
place and no pixel size would make any. Its metadata is another matter, and
is read in full by `thyra metadata` (see
[CLI Reference](cli.md#thyra-metadata)).

A TDF frame is one pixel whose scans are the ion mobility dimension. Thyra
reads **every scan of the ramp** and collapses them into the one spectrum per
pixel the MSI table holds; `--mobility-grid` writes what was collapsed as a
separate table (below), and `--msms-table` slices the ramp by precursor
instead (below). Two collapses are available through `--tdf-spectrum`:

- `scan_sum` (default): every scan summed per digitizer index. Lossless,
  1.5 to 3 times as many points per frame as the centroid, exactly the
  mobility marginal of the per-scan data, and exactly Bruker's own
  per-frame total (`Frames.SummedIntensities`) and its quasi-profile
  export. This is the instrument's record, which is why it is the default;
  see [Design Decisions](design-decisions.md#d1-which-spectrum-a-reader-takes).
- `vendor_centroid`: Bruker's frame-level peak picker over the full ramp,
  the same one behind the TSF line spectrum and SCiLS Lab's import. It
  reports peak areas, merges neighbouring digitizer bins, and drops every
  index bin its picker assigns to no peak, which on measured imaging
  acquisitions keeps 79 to 99 percent of the raw ion current. Choose it to
  reproduce the vendor software's numbers.

The choice is recorded in the store's processing provenance
(`msi_metadata.processing[0].parameters.tdf_spectrum`), and the acquisition's
mobility range and ramp length are recorded in
`msi_metadata.ms_analysis.ion_mobility`, so a consumer can tell a summed-over-
mobility spectrum from one that never had a mobility dimension.

The mobility dimension itself is not thrown away. The summed table carries
`uns["mobility_axis"]` -- the 1/K0 of every scan of the first frame from the vendor calibration,
the declared range and the `TimsCalibration` row the library applied -- and `uns["mobility_heatmap"]`,
the dataset's mean mass-mobility frame (about 4,000 m/z bins by 256 mobility
channels) accumulated from the raw scan read of every frame. The heatmap is
where to look to see whether mobility separates anything; it is fed from the
same frame read that builds the summed table, so it costs the mapping of
every point onto the mass axis and no extra read, and
`--no-mobility-heatmap` skips it. Under `scan_sum` the heatmap summed over mobility is exactly the
stored mean spectrum; under `vendor_centroid` the two differ by what the
centroid discards. See [Output Format](output-format.md#ion-mobility). A TSF
file has no mobility dimension and gets none of this: `--tdf-spectrum` and
the mobility grid options are ignored on it, and named in the log.

**1/K0 and pressure.** 1/K0 shifts with the gas pressure in the TIMS tunnel.
Thyra gives every frame's 1/K0 corrected for its own pressure. When the folder
holds a `calibration.sqlite` with a state for the run, the correction is
usually in it already. Without one, Bruker's library makes the correction. It
needs a pressure for every frame and the reference pressure of the instrument's
calibration, which older files may lack; 1/K0 then stays uncorrected, and a
`WARNING` says why.
`--no-recalibrated` also leaves it uncorrected. On the runs measured the
correction is up to 3 %, and collision cross sections move with it. m/z does
not. The store says what it holds, in
`uns["mobility_axis"]["calibration"]["pressure_compensation"]`: `"per_frame"`
or `"none"`, or no entry when the file does not settle it. Check it before
comparing 1/K0 between runs.

**`--mobility-grid` writes the mobility-resolved table.** A TDF pixel is its
own point cloud, so there is no feature list shared across pixels to write
directly the way an imzML mobility export has; the flag bins every pixel's
`(m/z, 1/K0, intensity)` points onto one set of mobility channels shared
across the conversion and writes the result as `{table}_mobility` -- the same
element, columns and sort a shared-axis source produces. The default 256
channels over the axis' own value range are the heatmap's, so a box on the
heatmap indexes the table's channels. It is fed from the summed table's own
two passes -- one raw read per frame per pass serves
every table, so the grid adds no read of the source -- and it is a table
typically 1.3 to 4 times the summed table's non-zeros (at most the raw points over the summed entries), built out of core, so a
whole acquisition converts whatever its size. Under the default `--tdf-spectrum scan_sum` the table's
marginal over channels reproduces the summed table exactly; an explicit
`vendor_centroid` is accepted with a `WARNING` and the mismatch recorded. The
table also carries each feature's collision cross section, `var["ccs"]`, for an
assumed charge of 1 (see
[Output Format](output-format.md#collision-cross-section)). See
[Output Format](output-format.md#the-same-table-from-a-common-mobility-grid).

**MS/MS acquisitions convert, and say so.** `Frames.MsMsType` tells a survey
frame from a fragment one. The precursor detail comes from `PasefFrameMsMsInfo`
(PASEF frames, type 8), from `DiaFrameMsMsWindows` (DIA frames, type 9, as
diaPASEF and `iprm-PASEF` write them) or from `FrameMsMsInfo` (single-precursor frames). What is read lands in `uns["msms_schedule"]` and in
`msi_metadata.ms_analysis.fragmentation`: the MS level, each isolation window's
target m/z and offsets, the collision energy, and -- for PASEF and DIA frames
-- the mobility scan range each window occupies. A window whose values are not
usable (a target that is not a finite m/z above 0, a negative or infinite width,
an infinite energy, a scan range that does not ascend from 0) is left out, with
a warning. If such a window still occupies a scan range, the precursors are not
split and no `_msms` table is written.

The MSI table is still the whole frame summed, so on a scheduled PASEF method
that isolates several precursors at every pixel it holds fragments of all of
them at once, and conversion says so at `WARNING`. **`--msms-table` splits them
apart** into a `{table}_msms` sibling of `(precursor, fragment)` features: each
window owns a disjoint slice of the mobility ramp, so a recorded point
belongs to at most one precursor and the split is a filter on the scan number,
not a deconvolution -- a precursor's columns hold exactly what was recorded
inside its window. Where the windows cover every scan that carries ion
current, the per-precursor columns of a pixel add back up to what the summed
table holds there; `uns["demultiplexed_current"]` says how much they hold.
This is the shape a targeted MALDI MS/MS imaging
run has: a scheduled precursor list, fragmented at every pixel. The first
MS/MS images measured store it as PASEF frames, and there the split holds all
of the ion current. The runs measured from Bruker's released `iprm-PASEF`
store type-9 frames of one DIA window group instead, with no survey frames,
and Thyra splits those too. These are the three public `iprm-PASEF` runs of
MassIVE MSV000097837 (timsTOF fleX, 3 to 5 precursors, about 12,000 pixels
each): all three are split, and the split holds 50 to 56% of the ion current. The instrument also
records ions outside the scheduled windows; those stay in the summed table
only. A type-9 run that also keeps
survey frames is refused for now. A spot's survey and fragment frames are
then summed into one pixel, and conversion says so at `WARNING`. Thyra refuses, by name and without writing a
table, when the schedule varies per pixel, when the windows overlap or carry no
scan range, or when there is only one precursor to begin with. TDF is the only
source that reports what the split needs; an imzML export of the same
acquisition does not. See
[Output Format](output-format.md#fragmentation-msms).

## Bruker solariX

`.d` directories from solariX / MRMS (FT-ICR) instruments running ftmsControl,
detected by `peaks.sqlite` together with `ImagingInfo.xml`. Thyra reads the
processed peak store the acquisition software writes into every imaging `.d`:
centroided, calibrated per-pixel peak lists with stage-raster coordinates and
the instrument identity. **No vendor SDK** and no FT processing are involved --
the raw transient block (`ser`) and the `.mcf` containers are never touched.
See [solariX Notes](solarix-notes.md) for the verified layout, what the reader
refuses, and the pixel-size story.

Two things to know up front:

- The pixel size lives **only** in the flexImaging `.mis` file next to the
  `.d` (same stem). Without it, pass `--pixel-size` explicitly -- Thyra never
  guesses.
- A solariX-family `.d` that carries raw transients but no `peaks.sqlite`
  cannot be read natively; the error says so and names the imzML export
  fallback (DataAnalysis, SCiLS Lab, or flexImaging).

## Bruker Rapiflex

A folder of `*.dat` files with `*_poslog.txt` and `*_info.txt` alongside; all
three are needed for the folder to be recognised, and only the first `.dat` is
read. The `.dat` header gives the raster size and its offset table places
each spectrum on it. The position log names each spectrum's region. No SDK
required.

The raster step comes from the `Raster:` line in `*_info.txt`. Without it,
Thyra refuses and asks for `--pixel-size`, the same way the solariX reader
does, rather than guessing a value.

The `.dat` header's raster origin reaches the store as
`coordinate_offsets_px`, with `stage_offset_um` beside it, so a Rapiflex
store can be placed against its optical image the way a solariX or timsTOF
one can. The stored pixel coordinates themselves stay 0-based; the
`"acquisition"` coordinate system carries the origin.

The optical image is whichever file the `.mis` `<ImageFile>` element names,
resolved against the acquisition folder. Rapiflex slides commonly hold several
images -- a slide overview and one or two more beside the alignment scan -- and
they are frequently `.jpg` rather than `.tif`; all of them are carried into the
store, but only the named file gets the teaching points' coordinate space. A
copy of it in another format, or a file of the same name in the folder above,
is carried as another image. A Rapiflex run takes its `.mis` only from its own
folder. A
smaller copy of it is scaled onto it. The slide overview is not placed: it is
the photo FlexImaging turned to make the alignment scan, so it keeps a
coordinate system of its own.

**The alignment image is cropped to the section it aligns.** This applies to
Rapiflex and timsTOF acquisitions alike. The scan the `.mis` names is the whole
slide, and every acquisition cut from that slide names the same one, so
without the crop a project of many sections would hold as many copies of one
photo, each right for its own section and centimetres off for the others. When
a conversion covers exactly one region -- a single-region acquisition, or one
region of a multi-region timsTOF file selected with `--region` -- the store
holds only the box that region's pixels cover plus a 10% margin, pyramided from
the crop's size, and
the element carries a translation by the crop's origin in front of the
transform the whole scan would have had. Nothing on the MSI side changes: the
raster-to-image affine, the pixel polygons and `coordinate_systems` keep
describing the whole scan's pixel grid. The `optical_images` root attr records
the crop's origin and size and the scan's full size under `crop`, so the whole
slide can be found again without re-reading the `.d`. A multi-region file
converted whole is embedded whole, however many Areas the `.mis` maps. What
counts is the regions converted, not the Areas: a region with no Area is
cropped around its own pixels, and placed by the alignment the other regions
share, with a warning that names it.

## Waters MassLynx

A `.raw` **directory** of `_FUNC*.DAT` files, read through the MassLynxRaw and
MLReader native libraries (bundled for Windows and Linux). The pixel grid is
reconstructed from the laser X/Y position recorded on each scan; MRM functions
are classified and skipped, a function acquired with ion mobility on is read
summed over its drift bins and keeps its drift times (below), and which
functions hold the image is decided from those same positions.

The grid is a *lattice* fitted to those positions -- an origin, a pitch and a
count per axis -- not a ranking of the distinct ones. The pitch is the
neighbour interval, so a raster missing an interior row keeps its true pitch
and leaves that row empty, rather than inflating the pitch and shifting every
row past the gap up by one. Positions that do not lie on the fitted raster
are refused, naming the axis and how far off the worst reading sits, instead
of becoming a grid with a pixel per stage wobble. A scan reporting a
non-finite position is unpositioned. A pixel that one function acquired
twice is handled as described under
[A pixel acquired twice](#a-pixel-acquired-twice); scans of two functions on
the same pixel are summed, and the log names it.

**Regions.** A run whose method file (`<run>.xml` inside the `.raw`)
declares a `MultiRegions` table has regions, numbered 1, 2, ... in table
order. Each scan belongs to the declared box that holds it, widened by half
a step. Each region gets its own lattice, so the off-raster refusal above is
tested inside one region only. All regions sit on one grid at their stage
positions, as on timsTOF. A region whose origin falls between pixels is
placed on the nearest one, and `format_specific.regions` records, as
`placement_shift_um`, how far its stage origin lies from that pixel. `obs["region_number"]`, `uns["regions"]` and
`thyra.list_regions` work as for Bruker, and `--region N` converts one region
alone. If a scan lies in no box, or in two, the regions are not used, the
run is read as one raster with a warning, and `--region` is refused. A run with no table is one
region, numbered 1.

**Line scans.** An axis with one stage position has no pitch to measure. Its
pixel size is then the method's `MaldiXStep` or `MaldiYStep`, and
`format_specific.pixel_size_source` says which axis came from where. Without
a declared step the conversion still asks for `--pixel-size`.

**Stage scripts.** A run whose stage was moved by a script reports the same
stage position in every scan. Thyra then looks in the `.raw` folder for the
script's line file, `<date>_<time>_wrensdataMALDI.txt`. The file gives the
first pixel's position, the pixel size, the pixels in a line and the scan
each line starts at. Thyra places the scans from it and records the file and
its header rows in `format_specific.position_source`;
`format_specific.pixel_size_source` then reads `stage script file`. Scans
taken while the stage flew back to the next line get no pixel. This needs a run with one
function and exactly one such file. Without the file, or with one Thyra
cannot use, the run is refused and the message says why.

**Runs without positions.** A run whose every scan reports 0, 0 records no
stage positions. A run whose scans all share any other position is a spot.
If no line file places the scans, Thyra refuses both and says which it is.

The fitted origin, the smallest stage reading on each axis in micrometres,
is where pixel 0 sits. It is stored as `stage_offset_um` and is the
translation of the `"acquisition"` coordinate system, so two runs of one
slide can be placed side by side. It is a stage position, not a raster
index, so a Waters store has no `coordinate_offsets_px`.

A `.raw` directory is refused when the library declares more functions than
it has `_FUNC*.DAT` files. MassLynx keeps reporting a function whose data
file is gone, with 0 scans and no error, so a chunk lost from a split raster
would otherwise drop its rows of the image in silence.

### Which representation is read

MassLynx can hand back either of two things for a profile-acquired pixel: the
**vendor centroid** list, computed on demand by its peak picker, or the
**profile trace** behind it -- the digitiser's samples, zero-suppressed to the
clusters around each peak. Thyra reads `_extern.inf` and `_header.txt` to
decide which one is the default, and logs the field it decided on:

| Instrument | Identified by | Default | Method | Axis | Default width |
|---|---|---|---|---|---|
| SELECT SERIES MRT | `OpticMode = MRT`, or `$$ Instrument: MRT#`, or `Resolution` above 100,000 | **profile trace** | `tic_preserving` | `linear_tof` | 1.3 mDa at m/z 1000 |
| SELECT SERIES MRT, `--waters-spectrum centroid` | as above | vendor centroid | `nearest_neighbor` | `tof` (measured width law, see [Resampling](resampling.md#the-two-term-tof-law)) | 3 bins per peak width |
| every other Waters instrument | none of the above | vendor centroid | `nearest_neighbor` | `reflector_tof` | 2 mDa at m/z 1000 |

`--waters-spectrum centroid|profile` overrides the default in either
direction. A run that is not an MRT but is asked for its profile gets the
profile treatment with a bin width taken from its own digitiser: 1.14 times
the sample spacing predicted from `Lteff`, `Veff` and the ADC clock in
`_extern.inf` (15.8 mDa on a Synapt G2-Si), so the store is not oversampled.

**Why the MRT defaults to the profile.** Its multi-reflecting flight path
gives a measured resolving power of 130,000 at m/z 300 rising to 190,000 at
m/z 1000 (median 168,000), and at that resolution the vendor peak picker, not
the analyser, is what limits the data. On a 13,398-pixel MALDI brain section,
four separate 8-9 mDa doublets between m/z 760 and 830 -- including the
<sup>13</sup>C<sub>2</sub> isotopologue of PC 34:1 [M+K]<sup>+</sup> at
800.5477 against PC 34:0 [M+K]<sup>+</sup> at 800.5566 -- were resolved as two
maxima in the profile in 19,227 pixels between them. The vendor returned
**exactly one** centroid in 96-100% of those pixels, never two, landing 4-8 ppm
from either true mass. No centroid-side setting recovers that: a finer axis
just places the merged centroid more precisely.

**Why the others do not.** The same test on a Synapt G2-Si MALDI imaging run
(7,007 pixels, resolving power about 26,000) found the vendor centroider
merging **none** of the pairs its profile resolves: it reported three or more
peaks in 99.4-99.7% of the pixels where the profile showed two. At that
resolving power the analyser is the limit and the peak picker keeps everything
the trace has, so the profile would cost 2-3x the store for nothing. Both
instruments sample the trace on the same `sqrt(m/z)` grid (measured
`(m/z)^0.494` on the MRT, `(m/z)^0.498` on the Synapt), which is why the
profile route uses `linear_tof` whichever instrument it is asked for on.

**What the profile default costs.** On the reference run (13,398 pixels) the
store is 289 MB against 52 MB for the centroid default, and it converts in
15 s against 96 s, because MassLynx centroids on demand and a profile read
skips that work. Two things make the profile store that size: it holds 4.5x
the non-zeros (31.3M against 6.9M), and interpolated values are not the
integer ADC counts the raw samples are, so they compress about half as well
-- nearest-neighbour binning of the same trace onto the same axis gives
138 MB. The profile is stored on a fixed, generated
axis at about 1.14 times the digitiser's own sample spacing (1.3 mDa at m/z
1000 against 1.14 mDa per sample), so every MRT run with the same acquisition
mass range lands on the same bins -- the axis is built over the acquisition
setting, not the span of stored values, exactly as the timsTOF route does.
The accepted loss is one bin of smoothing: intensity is interpolated between
samples, so a peak apex in the stored mean spectrum sits within about 2 ppm of
the raw apex before any peak picking, and a centroider run on the stored
profile recovers it. The raw digitiser grid itself is still available with
`--no-resample`, where binning is the identity and the apex error is zero,
at the cost of an axis that differs from run to run.

`uns["essential_metadata"]["spectrum_type"]` records what was stored
(`profile spectrum` or `centroid spectrum`), `format_specific.spectrum_source`
says which MassLynx representation it came from, and `format_specific.is_mrt`
with `instrument_decided_by` record the instrument decision.
### Which functions hold the image

A Waters *function* is not necessarily one acquisition function. MassLynx
caps a `_FUNC*.DAT` file at about 1.6 GB and opens a **new function** when a
long imaging run reaches it, so one raster commonly arrives as several
functions that tile the stage. It reports MS level 1 for the first of them,
2 for the middle ones and 0 for the last, and `getLockmassFunction` names
that last one as the file's lockmass function -- none of which is true. Nine
real imaging runs from two instruments and five users were checked and every
multi-function one was a chunked single-function raster; see the
[D7 entry](design-decisions.md#d7-waters-which-functions-hold-the-image).

Thyra therefore decides from the laser positions, the same measurement the
pixel grid is built from:

- A function landing on pixels no earlier function covers **extends the
  raster** and is converted, whatever level MassLynx reports and whether or
  not MassLynx calls it the lockmass function -- provided its positions lie
  on the raster. The tail of a split raster continues it, so it shares the
  fitted lattice; a reference or calibration spot parked off the sample also
  covers pixels nothing else covers but does not, and is excluded and named
  rather than converted as an image pixel.
- The lattice itself is fitted to the MS functions, then re-fitted to
  whatever is finally converted, so a function that contributes no pixel
  never leaves its pitch behind in the grid.
- Functions **competing for the same pixels** were acquired in parallel:
  MSe low and high energy, a data-dependent run, a co-acquired lockmass
  reference. Only one of them can be the pixel's spectrum, and summing an
  intact-ion and a fragment spectrum into one pixel would make a spectrum of
  nothing, so the MS1 ones win where the file has any. The rest are listed,
  with their MS level and precursor m/z, under `excluded_functions` in the
  Waters-specific metadata block.

`format_specific.function_types` keeps MassLynx's own classification next to
`format_specific.ms_functions`, so a rescued chunk is visible in the store.

**One catch.** The library will not centroid the function it names the
lockmass function -- the request is honoured for every other function and
ignored for that one, which returns its profile trace either way. Putting it
into a store of centroids would lay a band of profile rows across the top of
the image at about 3x the neighbouring TIC, so while a run is read as
centroids that chunk stays out, and `excluded_functions` records its scan
count, the pixels it would have added and the reason. `--waters-spectrum
profile` converts every chunk, because then they all come back the same way.
The log names the cost and the flags:

```
Function(s) 2 hold 1274 pixels (16.6% of the image) that no other function
covers, but MassLynx names them the lockmass function and will not centroid
them. They stay out rather than put profile rows in a table of centroids:
pass --waters-spectrum profile to convert the whole image.
```

Budget the disk for it: the profile store for that run is estimated at 74 GB
against 241 MB for the centroid one. Memory is not the constraint, since every
conversion streams.

A file whose converted functions carry a precursor m/z holds fragment
spectra and reports them through `ms_analysis.fragmentation`, exactly as a
Bruker MS/MS acquisition does. A reported MS level with no precursor behind
it does not: that is the chunk artefact above. Nor does a precursor on a
function whose own section of `_extern.inf` declares `MSMSMode` as `MS` or
`SIM`: a Cyclic IMS reports its fixed quadrupole mass (500.0) on every full
scan, and the set mass on a SIM scan, with nothing fragmented. Those store
MS1; `format_specific.function_settings` keeps the mode, a SIM function's
`sim_set_mass_mz` and the declared `ccs_calibration`. No Synapt run declares
`MSMSMode`, so theirs read as before (D72).

### Ion mobility (drift time)

A Synapt run acquired with ion mobility on stores each scan as a set of
**drift bins**: 200 on every run measured, equal steps of drift time from
0 ms, one pusher period apart (0.045 to 0.216 ms; 0.06625 ms on the public
MassIVE MSV000092638 Synapt XS image). Each bin is a spectrum of its own.
Thyra reads them the way it reads a TIMS frame:

- The MSI table holds each scan's spectrum summed over its bins, as MassLynx
  reports it.
- `uns["mobility_axis"]` is the drift-time axis: `type_accession`
  `MS:1002476`, unit `UO:0000028` (millisecond), `values` the drift time of
  each bin, `source` `"waters_raw"`. `uns["mobility_heatmap"]` and, with
  `--mobility-grid`, the `{table}_mobility` sibling are built from the bins
  exactly as for a TDF (see [Output Format](output-format.md#ion-mobility)).
- The bins are read raw (`getRawMobilityScanDataPoints`): their non-zero
  points, whatever representation the MSI table was read in. Summed over the
  bins they reproduce the **profile** spectrum exactly. Under the default
  vendor centroid they do not, since centroiding the sum is not summing
  centroids, and the store's `current_ratio` says by how much;
  `--waters-spectrum profile` makes the two agree.

**SELECT SERIES Cyclic IMS.** A Cyclic run keeps its 200 bins further
along the IMS cycle. Its function section declares `IMS Cycle Start Delay`
and `Pushes Per IMS Increment`, both counts of pusher periods (the delay is
labelled ms but is not), and bin `i` arrives at `(delay + i * pushes)`
periods. The library's `getMobility` ignores both and reports 0 to 13.13 ms
in one-push steps; Thyra places the bins on the declared timing, which
reproduces the drift times MassLynx writes into its own `_dt.raw` export
(309.002 to 348.403 ms in 0.198 ms steps, to float32 precision).
`format_specific.ion_mobility` records `start_delay_pushes` and
`pushes_per_bin`, and `format_specific.cyclic_sequence` the separation
sequence from the run's method file: its name, the IMS cycle time and each
step's vendor function code and time. Two limits:

- After several passes round the ring, an ion outside the targeted mobility
  window can lap the ions inside it. The arrival time is a drift time only
  within that window.
- No CCS is derived. A Cyclic run declares `CCS Calibration: No`, and Thyra
  derives CCS from 1/K0 only.

Two things are not read:

- **The mobility functions of a run that does not declare `Acquisition
  Algorithm: ADC Mode`**, and is not a Cyclic IMS run, in `_extern.inf`. Over 91 Synapt runs with mobility on, the 56 that declare it
  read cleanly; the 35 that do not (older Synapt G1 acquisitions) crashed the
  native library with an access violation (32) or returned drift bins that do
  not add up to the spectrum (3). A crash inside the library ends the process
  with no message, so this is decided from the side file before any spectrum
  is read. A Cyclic IMS run declares no algorithm; it is read when its
  header says `Cyclic-IMS` and `_extern.inf` names `Acquisition Device:
  WatersADC`. Over 25 Cyclic acquisitions the bins summed exactly to the
  profile spectrum; no Synapt G1 run carries either field (D72). Their other functions convert as before; a run with nothing else
  is refused, as it was before drift time was read.
- **A converted mobility function without its `_FUNCnnn.CDT`** drift file:
  the run is refused.

A mobility function recorded in parallel with plain MS functions, on the
same pixels, stays out as it did before, and is listed under
`excluded_functions`.

A raster whose chunks mix functions with and without drift bins converts
every chunk and records no mobility: the bins would not cover the image. The cost is one library call per bin,
about 13 ms per scan for 200 bins on a Synapt G2-Si; there is no single-read
record as there is for TDF, so the heatmap and a grid table each take their
own pass. `--no-mobility-heatmap` skips the heatmap's.

### Lock-mass correction

Many Waters runs measure a reference ion at intervals during the
acquisition, in a separate lock-mass function. MassLynx and HDImaging use
those measurements to correct the m/z of every scan. Without the correction
the m/z drift as the instrument warms: on a three-hour SYNAPT XS MALDI image
(MSV000092638) known lipid ions read 12 ppm high at the start and 21 ppm
high at the end, and 1 to 2 ppm off after correction.

Thyra corrects the m/z when you give the reference ion's m/z:

```bash
# A MALDI run with a red phosphorus lock-mass spot: the P17- cluster anion
thyra run.raw output.zarr --waters-lock-mass 526.5545
```

The Waters library measures the reference in the lock-mass scans, and every
scan is corrected by the measurement nearest to it in time, blended
smoothly between measurements. The library does this on a small temporary
copy of the run, because it saves its correction into the folder it works
on. **Thyra never writes to your run.**

Without the option the store keeps what the run carries. If MassLynx already
saved a correction in the run folder (a file called `lmgt.inf`), the m/z come
back corrected and stay that way. If it did not, and the run has lock-mass
scans, Thyra warns that the m/z are uncorrected. `--waters-lock-mass off`
stores them uncorrected in every case.

The warning says what the lock-mass scans show, so you can decide with facts:

- **How far their strongest peak moved during the run.** This needs no
  knowledge of the reference, so it is always reported. A few ppm or more
  means the uncorrected m/z drift by about that much across the image.
- **What the scans look like**, but only when that leaves no doubt: a ladder
  of red phosphorus ions that all agree, or leucine enkephalin as the
  strongest peak. The warning then names the `--waters-lock-mass` value to
  use.

Thyra never applies a reference it recognised by itself. A wrong reference
would shift every m/z without any sign of it, so the choice stays yours. The
same facts are stored in the metadata of an uncorrected store.

Which reference m/z to give depends on what was measured in the lock-mass
scans. The run itself usually does not say. Common ones are red phosphorus
cluster anions on MALDI (P17- 526.5545, P23- 712.3971) and leucine
enkephalin on electrospray (556.2766 positive, 554.2620 negative).

The store records what was done in its metadata: whether the m/z are
corrected, the reference m/z, and how large the correction was.

### A pixel acquired twice

Sometimes one function records two scans at the same stage position. Thyra
handles the two cases this happens in differently:

- **The first scan was cut short.** The instrument paused the raster to
  measure the lock-mass reference, then measured that pixel again. The
  first scan holds almost nothing (0 to 2% of a normal scan), so it is left
  out and the pixel keeps the complete scan. HDImaging does the same.
- **Both scans are complete.** The pixel stores their average, so it is not
  brighter than its neighbours for having been measured twice.

Both decisions are listed in the store's metadata. Scans from two different
functions on the same pixel, such as two mass ranges of one acquisition, are
added together as before.

## PHI SmartSoft-TOF (ToF-SIMS)

A single `.raw` **file** from PHI (Physical Electronics) nanoTOF instruments.
Unlike Waters and Bruker this needs **no vendor SDK** -- the format is parsed
directly, so it behaves identically on every platform.

It differs from the other formats in one important way: it records **individual
ion arrivals**, not per-pixel spectra. Thyra aggregates those events into sparse
spectra on the detector's time-channel grid. Because flight time is what the
instrument actually measures, a conversion with `--no-resample` also stores it
as `var["tof_us"]`, so the mass calibration stays reversible. A resampled
conversion, the default, has no channel grid left to label.

```bash
thyra tofsims_run.raw out.zarr
```

```python
from thyra.readers.phi import PhiReader

with PhiReader("tofsims_run.raw") as reader:
    print(reader.dimensions)          # (512, 512, 1)
    print(reader.pixel_size_um)       # 1.0
    print(reader.calibration_source)  # 'appended' or 'header'
```

Verified against the instrument software's own exports: the total ion image is
reconstructed bit-exactly, and the exported peak images to 99.7%. Mosaic,
MS/MS and depth-profiling acquisitions are implemented but have only been
tested against synthetic files -- if you have real data in one of those modes,
please [open an issue](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/issues).

**Previewing costs nothing.** Recording events rather than spectra means the
header cannot say which pixels carry one; counting them would mean decoding
the whole stream, as slowly as a conversion. So a preview answers from the
header and the block chain alone, and reports `n_pixels` as `None`: unknown,
rather than quietly filled in with the raster size that `grid_dims` already
carries. A conversion is
unaffected and still counts every pixel exactly.

See [PHI ToF-SIMS Notes](phi-tofsims-notes.md) for the file layout, the
calibration behaviour, and why the time axis is binned the way it is.

---

## mzPeak (experimental)

A single `.mzpeak` **file**: a ZIP of Parquet members plus an
`mzpeak_index.json` that maps each member to a role. mzPeak is the HUPO-PSI
working group's intended successor to mzML/imzML at the raw/archival layer.

Thyra treats it as an **input only** and never writes one. Support is marked
experimental because the container is a v0.9 draft -- column names, the index
vocabulary and the placement of file-level metadata have all moved between
prototype revisions and are expected to move again before v1.0. The reader
validates what it depends on, so a drifted archive raises a named error rather
than converting to something plausible but wrong.

```bash
thyra sample.mzpeak out.zarr
```

Thyra reads both layouts of the signal members. The point layout holds one
point per row. The chunked layout holds a run of points per row, and it is what
`mzpeak-convert` writes unless it is given `--layout point`. Both come out of
the reader as the same spectra, so nothing after the reader differs.

Every spectrum has its own axis. The resampling decision tree therefore treats
these files exactly as it treats processed imzML, and Thyra never reports a
shared mass axis for mzPeak.

**Chunk encodings.** A chunk names how its m/z values are stored. Thyra decodes
four encodings:

| Term | Encoding | m/z against the point layout |
|---|---|---|
| `MS:1000576` | no compression | the same |
| `MS:1003089` | delta encoding | within 7e-15 |
| `MS:1002312` | MS-Numpress linear prediction | within 7e-7, 0.005 ppm (lossy) |
| `MS:1003826` | grid encoding, model `MS:1003824` (linear) or `MS:1003825` (square root) | within 1e-7 (lossy) |
| `MS:1003826` | grid encoding, model `MS:9999002` (timsTOF m/z) | within 7e-16 of the converter's own values |

The last column was measured on archives that `mzpeak-convert` 0.14.0 wrote
from one input in both layouts. Intensities, pixels and point counts were the
same in every case. The timsTOF model is the one `mzpeak-convert` writes for
a timsTOF TDF run by default. Its row was measured against the m/z the
converter states for the ends of each chunk.

**Converter versions read.** Archives written by `mzpeak-convert` 0.12.0 (the
eight public examples), 0.14.0, 0.16.0 and 0.17.2 have been converted. From
0.17.2, archives made from imzML and from Bruker TSF and TDF runs were read.
Its Waters lane was not tried.

The first and last m/z of each chunk are exact in every encoding. The chunk
states them as plain numbers, and Thyra takes them from there. An
MS-Numpress value is stored in steps of one over the chunk's scale. That step
grows with m/z, so each chunk's ends are matched within their own step.

The store names the encodings it was read from, in
`format_specific.chunk_encodings`.

Two things follow from a lossy encoding:

- **Convert with resampling**, which is the default. Without it the mass axis
  holds every distinct m/z. A lossy encoding can return one m/z a little
  differently from pixel to pixel, so that axis can grow far beyond the point
  layout's: 48 million values against 332 thousand, on one centroid image.
  The log warns that it can.
- **A few points land in the neighbouring bin.** On a centroid image of 60
  million points, 6 did, each by one bin. The total ion current of every pixel
  was the same.

MS-Numpress decodes at about 2 million points per second, delta encoding at
about 19 million. See
[design decision D28](design-decisions.md#d28-the-chunked-mzpeak-layout-is-decoded-into-the-same-spectra).

**Which member is read.** mzPeak keeps profile and centroid signal in two
separate members. Thyra reads one of them per archive:

| The archive holds | Member read | Spectrum type reported |
|---|---|---|
| profile data only | `data_arrays` (`spectra_data.parquet`) | as the converted spectra state it |
| centroid data only | `peaks` (`spectra_peaks.parquet`) | centroid |
| both | `data_arrays` | profile |

"As the converted spectra state it" means the `spectrum_representation`
column of the spectra that are converted. A spectrum left out, such as an MS2
spectrum beside MS1, takes no part. A column naming both types gives no type,
with a warning. `file_description.contents` counts only when no converted
spectrum names a type. The imzML route follows the same rule.

The member counts as empty when it has no rows or is not in the archive. The
reference converter writes both members every time and leaves one with no
rows. A centroid member that cannot be opened beside a profile member with
rows is passed over with a warning, since it is not read.

When both hold rows, the two are never added together, and the log says that
the centroid member was left unread. A spectrum stored only in the centroid
member of such an archive is not converted: its pixel is left out of the
store, as an unacquired pixel is. It adds nothing to the mass range either.

Point counts come from the column that belongs to the member:
`number_of_data_points` for `data_arrays`, `number_of_peaks` for `peaks`.
The layout and the padding correction below are those of the same member. The
two members of one archive may differ in layout.

These are refused rather than guessed at, before any spectrum is read:

- **A chunk encoding that is not in the table above.** The message gives the
  CV term. The same holds for a grid model other than the three named there.
- **Intensities stored under a transform**: MS-Numpress short logged float
  (`MS:1002314`) or positive integer (`MS:1002313`). A transform column
  beside `intensity` is refused too, when any row fills it.
- **Chunks cut along another axis than m/z.**
- **A chunk whose m/z and intensity counts differ.** This one is found while
  reading, and so is the next.
- **A delta-encoded chunk with no `mz_chunk_start`** where its first m/z is
  kept there.
- **Non-imaging archives** are rejected. Positions are optional in mzPeak --
  the reference converter only writes them when it happens to see imaging
  input -- and an archive without them has no pixels for Thyra to place.
- **A scan with one position and not the other.** A scan on a pixel has both
  `IMS:1000050` and `IMS:1000051`, and a scan on no pixel has neither.
- **Spectra on more than one plane.** Thyra reads one plane of an mzPeak
  archive. So position z (`IMS:1000052`) may take one value, and is stated
  for every spectrum on a pixel or for none.
- **Unrecognised layouts** fail with the schema they actually carry. So does a
  `point` column without its `spectrum_index`, `mz` or `intensity` field.
- **A damaged member, or a missing column the reader needs.** The message
  names the archive and the member or column. A member cut short, an empty
  one, or a bad checksum are damage.
- **A position that is not a whole number.** Whole numbers stored as text are
  read as positions.
- **An archive whose every spectrum is empty.** It holds no signal.

Two behaviours worth knowing:

- **Pixel size is often absent.** When `IMS:1000046`/`IMS:1000047` are missing
  the CLI falls back to `--pixel-size` exactly as it does for imzML. Terms are
  matched on accession rather than name, because the controlled vocabulary
  spells the two axes inconsistently.
- **One pixel size is tested before it is used.** See the table below.
- **A scan with no position is left out.** The imaging profile gives a scan
  that belongs to no pixel, a calibration scan for instance, a null in both
  position columns. Thyra skips its spectrum, as it skips an unacquired pixel,
  and logs how many it left out. The grid is built from the scans that have a
  position.
- **Null-pair padding is dropped.** mzPeak compresses profile spectra by
  removing interior runs of zero intensity and marking each gap with two rows
  whose m/z *and* intensity are both null; the reference reader regenerates the
  missing m/z from a per-spectrum polynomial. Those regenerated values are
  extrapolations that carry zero intensity, so in a sparse matrix they would
  only add mass-axis channels that can never hold a value. Thyra omits them and
  logs how many it dropped. Recorded point counts include the padding, so peak
  totals are corrected against it. The chunked layout marks padding the same
  way. MS-Numpress has no null, so there a stored m/z of 0 is padding when
  its intensity is missing or 0.
- **A missing m/z with an intensity is not padding.** It is handled as in
  imzML: dropped with a warning on a resampled axis, refused with
  `--no-resample`.

**Pixel size.** Until 2017 `IMS:1000046` was named "pixel size" and gave the
*area* of a pixel. Files of that form are still published, and the reference
converter copies the term into the archive unchanged. So Thyra reads:

| The archive gives | Pixel size taken |
|---|---|
| `IMS:1000046` and `IMS:1000047` | both, as written |
| `IMS:1000046` alone, or named "pixel size", and value x pixel count is the extent | the value, on both axes |
| the same, and sqrt(value) x pixel count is the extent | sqrt(value), on both axes |
| the same, with no pixel count or extent, or fitting neither | none: pass `--pixel-size` |
| `IMS:1000047` alone | none: pass `--pixel-size` |

The pixel count is `IMS:1000042`/`IMS:1000043` and the extent is
`IMS:1000044`/`IMS:1000045`. The two sides may differ by 1%. A count or
extent that is not a finite number above zero tests nothing. The log says at
WARNING when a value was read as an area and when no pixel size was taken.

An archive may hold several scan-settings blocks. Each term is read from the
first block that states it, as on the imzML path. The log warns that the
terms may then describe no single region.

A value with no unit is read as micrometres. Millimetre, micrometre and
nanometre are converted. Any other unit is refused, centimetre included: the
public files that declare centimetre name it "micrometer" beside it. See
[design decision D27](design-decisions.md#d27-one-pixel-size-in-an-mzpeak-archive-is-tested-before-it-is-believed).

Missing pixels are ordinary and are left missing rather than densified.

**Read as its source is read.** Where an archive states what its source file
states, the store comes out as the store of that file. See
[design decision D29](design-decisions.md#d29-an-mzpeak-archive-converts-to-the-store-of-its-source).

- **Where the image sits.** Positions count from the base in
  `imaging.coordinate_base`, 1 when none is given, as imzML positions do. A
  cropped image keeps its place on the grid. When a writer shifted the
  positions and kept the shift in `imaging.position_offset`, as
  `mzpeak-convert` does for a Bruker run, the shift is added back into
  `coordinate_offsets_px`. Position z, which `mzpeak-convert` writes when
  its source states z, is the z offset; an archive without it records 0
  ([D30](design-decisions.md#d30-a-z-the-source-does-not-state-is-recorded-as-0)).
  It is read from a z column (0.16.0) or, failing that, from each scan's
  `parameters` list (0.12.0 and 0.14.0).
- **The instrument.** The instrument configurations are read as in imzML,
  but only the ones the converted spectra use. A scan names its configuration
  in `instrument_configuration_id`; else `run.default_instrument_id` applies.
  An Orbitrap or FT-ICR analyzer or model picks its own mass axis, and a
  timsTOF model is known by its name.
- **Regions.** From 0.17, each scan of a Bruker archive names its region,
  and that name is read. An older archive only lists its regions under
  `bruker_maldi.regions`, each with a box of raster indices and a frame
  count. Then each pixel is given the region whose box holds it, when the
  boxes place every pixel once and the counts match. A count may include
  the MSn spectra left out on its pixels, or not. Otherwise the log says
  why and every pixel is stored as region 1. An archive with one region
  keeps its number and name. `--region` is refused for mzPeak: the
  whole archive is converted, and `obs["region_number"]` tells the regions
  apart.
- **The mass range** of a Bruker archive is the run's acquisition range, as
  for the `.d`. Any other archive uses the range of its spectra. A spectrum
  that states no lowest or highest m/z has it taken from its points.
- **TDF intensities.** A TDF archive holds the raw counts of the run. Bruker's
  library, which reads the `.d`, gives each count times 100 over the frame's
  accumulation time in ms. Thyra applies the same rule, so both routes give
  the same values. See
  [design decision D33](design-decisions.md#d33-an-mzpeak-archive-of-a-bruker-run-converts-to-the-store-of-its-d).
- **MSn spectra are left out** on pixels that hold an MS1 spectrum too, and
  the log counts them. Summed into the MS1 spectrum, they would give a
  spectrum the instrument never measured. Beside MSn, a spectrum of level 0
  or with no stated level counts as MS1. An MSn spectrum on a pixel of its
  own is kept. A spectrum that is left out adds nothing to the mass axis or
  the mass range. Nor does one that the metadata does not list.
- **Several spectra on one pixel** are summed into one row. The log says how
  many spectra sit on how many pixels.
- **Ion mobility is not read.** When scans carry a mobility value or the
  signal member a mobility array, the log says so.
- **Embedded images** are carried into the store as optical images. From
  0.17, an archive of a FlexImaging run fits its image to the spots through
  the teaching points, and marks that affine `teach_points`. The pixels are
  then placed on that image, as for the `.d`. Any other affine stretches the
  image over the whole acquisition, which is not a registration: the affine
  is kept in the raw metadata only. Such an image is scaled onto the
  alignment image when it is a smaller copy of it. Otherwise it is not
  placed: it sits in a coordinate system of its own, not in `"global"`, as
  does every image of an archive with no `teach_points` affine.
  An image is named after
  its member, `<dataset_id>_optical_image_0000` for `images/image_0000.svs`,
  and the store records that member as its source. The media type the
  archive declares picks the decoder, so a slide scanner's TIFF named `.svs`
  is read as a TIFF; a file that starts like a TIFF is read as one anyway.
  A format other than TIFF, JPEG, PNG and BMP, or a member that cannot be
  copied out of the archive, is left out with a warning naming the member.

---

## Adding another format

A reader subclasses `BaseMSIReader` and implements four methods --
`_create_metadata_extractor`, `get_common_mass_axis`, `iter_spectra` and
`close` -- then registers itself with `@register_reader("name")`. The converter
is format-agnostic, so 2D/3D handling, resampling, chunking and the whole
SpatialData output path come for free.

Optional overrides that are worth implementing when the format allows it:

| Method | Buys you |
|---|---|
| `has_shared_mass_axis` | skips a full pass when the axis is fixed |
| `get_mass_axis_annotations` | keeps a native non-m/z axis in `var` |
| `get_region_map` / `get_region_info` | per-pixel region annotation |
| `has_acquisition_order` / `iter_spectra_with_acquisition_order` | `obs["acquisition_order"]`, the order the pixels were acquired in |
| `get_optical_image_paths` | optical images carried into the output |
| `get_primary_optical_image_path` | says which of them the alignment is stated against |
| `get_optical_image_label` | names an image the reader copied out of a container |

See [Contributing](contributing.md).
