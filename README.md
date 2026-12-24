<p align="center">
  <img src="docs/assets/thyra-logotype.svg" alt="Thyra" width="420">
</p>

[![Tests](https://img.shields.io/github/actions/workflow/status/M4i-Imaging-Mass-Spectrometry/thyra/tests.yml?branch=main&logo=github)](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/thyra?logo=pypi&logoColor=white)](https://pypi.org/project/thyra/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/M4i-Imaging-Mass-Spectrometry/thyra/blob/main/notebooks/Thyra_Validation_Workflow.ipynb)
[![European Galaxy server](https://img.shields.io/badge/usegalaxy-.eu-brightgreen?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABgAAAASCAYAAABB7B6eAAAABGdBTUEAALGPC/xhBQAAACBjSFJNAAB6JgAAgIQAAPoAAACA6AAAdTAAAOpgAAA6mAAAF3CculE8AAAACXBIWXMAAAsTAAALEwEAmpwYAAACC2lUWHRYTUw6Y29tLmFkb2JlLnhtcAAAAAAAPHg6eG1wbWV0YSB4bWxuczp4PSJhZG9iZTpuczptZXRhLyIgeDp4bXB0az0iWE1QIENvcmUgNS40LjAiPgogICA8cmRmOlJERiB4bWxuczpyZGY9Imh0dHA6Ly93d3cudzMub3JnLzE5OTkvMDIvMjItcmRmLXN5bnRheC1ucyMiPgogICAgICA8cmRmOkRlc2NyaXB0aW9uIHJkZjphYm91dD0iIgogICAgICAgICAgICB4bWxuczp0aWZmPSJodHRwOi8vbnMuYWRvYmUuY29tL3RpZmYvMS4wLyI+CiAgICAgICAgIDx0aWZmOlJlc29sdXRpb25Vbml0PjI8L3RpZmY6UmVzb2x1dGlvblVuaXQ+CiAgICAgICAgIDx0aWZmOkNvbXByZXNzaW9uPjE8L3RpZmY6Q29tcHJlc3Npb24+CiAgICAgICAgIDx0aWZmOk9yaWVudGF0aW9uPjE8L3RpZmY6T3JpZW50YXRpb24+CiAgICAgICAgIDx0aWZmOlBob3RvbWV0cmljSW50ZXJwcmV0YXRpb24+MjwvdGlmZjpQaG90b21ldHJpY0ludGVycHJldGF0aW9uPgogICAgICA8L3JkZjpEZXNjcmlwdGlvbj4KICAgPC9yZGY6UkRGPgo8L3g6eG1wbWV0YT4KD0UqkwAAAn9JREFUOBGlVEuLE0EQruqZiftwDz4QYT1IYM8eFkHFw/4HYX+GB3/B4l/YP+CP8OBNTwpCwFMQXAQPKtnsg5nJZpKdni6/6kzHvAYDFtRUT71f3UwAEbkLch9ogQxcBwRKMfAnM1/CBwgrbxkgPAYqlBOy1jfovlaPsEiWPROZmqmZKKzOYCJb/AbdYLso9/9B6GppBRqCrjSYYaquZq20EUKAzVpjo1FzWRDVrNay6C/HDxT92wXrAVCH3ASqq5VqEtv1WZ13Mdwf8LFyyKECNbgHHAObWhScf4Wnj9CbQpPzWYU3UFoX3qkhlG8AY2BTQt5/EA7qaEPQsgGLWied0A8VKrHAsCC1eJ6EFoUd1v6GoPOaRAtDPViUr/wPzkIFV9AaAZGtYB568VyJfijV+ZBzlVZJ3W7XHB2RESGe4opXIGzRTdjcAupOK09RA6kzr1NTrTj7V1ugM4VgPGWEw+e39CxO6JUw5XhhKihmaDacU2GiR0Ohcc4cZ+Kq3AjlEnEeRSazLs6/9b/kh4eTC+hngE3QQD7Yyclxsrf3cpxsPXn+cFdenF9aqlBXMXaDiEyfyfawBz2RqC/O9WF1ysacOpytlUSoqNrtfbS642+4D4CS9V3xb4u8P/ACI4O810efRu6KsC0QnjHJGaq4IOGUjWTo/YDZDB3xSIxcGyNlWcTucb4T3in/3IaueNrZyX0lGOrWndstOr+w21UlVFokILjJLFhPukbVY8OmwNQ3nZgNJNmKDccusSb4UIe+gtkI+9/bSLJDjqn763f5CQ5TLApmICkqwR0QnUPKZFIUnoozWcQuRbC0Km02knj0tPYx63furGs3x/iPnz83zJDVNtdP3QAAAABJRU5ErkJggg==)](https://usegalaxy.eu/root?tool_id=thyra)

**Thyra converts imaging mass spectrometry data into one open format: the
spectra, the ion mobility and the MS/MS.** It reads the MSI files your MALDI,
DESI or ToF-SIMS instrument writes (Bruker, Waters, PHI, or imzML from any
vendor) and saves them in [SpatialData](https://spatialdata.scverse.org/), the
open format of the [scverse](https://scverse.org/) tools. Ion mobility (TIMS
1/K0, Waters drift time) and MS/MS (PASEF, iprm-PASEF) are kept beside the
spectra, not dropped. Converting needs no programming.

**What you gain:** your data leaves the vendor format and can sit beside the
microscopy and spatial transcriptomics data of the same tissue, in a format
built to hold them together. In Python it opens as an AnnData table, one row
per pixel, with the optical image next to it.

**[Documentation](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra)** | [Install](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/install/) | [Your first conversion](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/getting-started/) | [Tutorial](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/tutorial/) | [Technical reference](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/technical-reference/)

![The total ion current and two ion images of a sagittal mouse brain section, converted with Thyra](docs/assets/mouse-brain-ion-images.webp)

<sub>A sagittal mouse brain section converted with Thyra: the total ion current
and two ion images. MALDI-MSI data from
[10.5281/zenodo.18326569](https://doi.org/10.5281/zenodo.18326569),
CC-BY-4.0.</sub>

## Quick start

```bash
uv tool install --python 3.13 thyra                     # or: pip install thyra (Python 3.12 to 3.14)
thyra-example-data example_data/synthetic_brain.imzML   # makes a small example dataset
thyra example_data/synthetic_brain.imzML example_data/synthetic_brain.zarr
```

New to the terminal or to uv? The
[Install](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/install/) page
walks you through every step. To try Thyra with nothing installed, open the
[notebook in Google Colab](https://colab.research.google.com/github/M4i-Imaging-Mass-Spectrometry/thyra/blob/main/notebooks/Thyra_Validation_Workflow.ipynb).
The [Tutorial](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/tutorial/)
also converts the published example dataset
([10.5281/zenodo.18326569](https://doi.org/10.5281/zenodo.18326569)).

## What you can convert

| Your instrument | Point Thyra at | Kept beside the spectra |
|---|---|---|
| Bruker timsTOF | the folder ending in `.d` | ion mobility (1/K0), MS/MS (PASEF, iprm-PASEF), optical image and its alignment, regions |
| Bruker solariX | the folder ending in `.d` | optical image |
| Bruker rapifleX | the acquisition folder | optical image and its alignment |
| Waters (MassLynx) | the folder ending in `.raw` | ion mobility (drift time, Synapt and Cyclic IMS), regions |
| PHI nanoTOF (ToF-SIMS) | the file ending in `.raw` | mosaic tiles joined into one image |
| Any instrument that exports imzML | the `.imzML` file, with its `.ibd` file next to it | ion mobility array, 3D data |
| mzPeak (experimental) | the `.mzpeak` file | |

imzML with a mobility array is read too. In continuous mode, as TIMSImaging
writes it, the mobility is kept as its own table. In processed mode, as
TIMSCONVERT writes it, add `--mobility-grid` for that table, and
`--pixel-size`, which TIMSCONVERT does not write.

Thyra reads Waters data and timsTOF data with ion mobility on Windows and
Linux; everything else, including most timsTOF data without ion mobility,
also works on macOS. Shimadzu support is in development: until then, export
imzML from IMAGEREVEAL MS.

PHI mosaic, MS/MS and depth-profiling acquisitions have so far been tested
only on synthetic files. If you have real data in those modes, please get in
touch.

### Not supported yet, and how to change that

Only the formats in the table are read natively. Other vendor formats
(Thermo, Shimadzu, Agilent, SCIEX and others) are not: export imzML from the
vendor software and convert that.

A gap is there because nobody has needed it yet or because time ran out, not
because it cannot be done. If your instrument, format or acquisition mode is
missing,
[tell us in the discussions](https://github.com/M4i-Imaging-Mass-Spectrometry/thyra/discussions).
A small example dataset is the fastest way to a new reader. Collaborations are
welcome: on formats, on tools that read the result, and on the metadata
schema.

## What you get

One folder ending in `.zarr`, holding:

- the spectrum of every pixel, on one shared m/z axis
- an image of the total ion current (TIC)
- the optical image of the slide, when the acquisition has one
- ion mobility and MS/MS data, when the acquisition has them (below)
- a validated description of the acquisition, which Thyra can export as a
  METASPACE submission file

Thyra handles datasets larger than your computer's memory, slides with
several regions, and 3D data. Several files of one experiment, such as one
for each polarity, can go into one result.

## Ion mobility and MS/MS

Thyra keeps the extra dimensions of Bruker timsTOF data instead of dropping
them.

- **By default** each spectrum is added up over mobility, so every tool can
  read the main table. The table also carries a mass-mobility heatmap of the
  whole image, `uns["mobility_heatmap"]`.
- **`{table}_mobility`** has one column for each (m/z, 1/K0) pair. It is
  written by itself from continuous imzML with a mobility array, and from
  Bruker TDF and processed imzML with `--mobility-grid`. `var["ccs"]`
  holds each pair's collision cross section (CCS) in square angstroms, for
  an assumed charge of 1; `uns["ccs"]` records the assumptions.
- **`{table}_msms`** splits PASEF and iprm-PASEF MS/MS by precursor: one
  block of fragment columns per precursor, so every fragment has its own
  image.

Two ions at one m/z, told apart by mobility:

```python
import numpy as np
import spatialdata as sd

sdata = sd.read_zarr("output/sample.zarr")
mob = sdata.tables["msi_dataset_z0_mobility"]
mz, k0 = mob.var["mz"].to_numpy(), mob.var["mobility"].to_numpy()
near = np.abs(mz - 600.25) < 0.01
low = np.asarray(mob.X[:, near & (k0 < 1.3)].sum(axis=1)).ravel()   # one value per pixel
high = np.asarray(mob.X[:, near & (k0 >= 1.3)].sum(axis=1)).ravel()
```

Tools should recognise these tables by their columns (`"mobility" in
var.columns`, `"precursor_mz" in var.columns`), not by their names. The
[Ion mobility and MS/MS guide](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/ion-mobility-and-msms/)
walks through both, and the output format describes the
[mobility](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/output-format/#ion-mobility)
and [MS/MS](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/output-format/#demultiplexed-msms-table)
tables in full.
[For tool developers](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/for-tool-developers/)
lists the rules a tool can rely on, and what may change.

Waters Synapt and Cyclic IMS runs with ion mobility on keep their drift
times; older Synapt G1 mobility runs are refused. CCS is computed from 1/K0
only, never from a drift time.

## From Python

```python
from thyra import convert_msi
import spatialdata as sd

convert_msi("data/sample.imzML", "output/sample.zarr")

sdata = sd.read_zarr("output/sample.zarr")
table = sdata.tables["msi_dataset_z0"]  # one row per pixel, one column per m/z bin
```

Two commands show a converted store without any Python:

```bash
thyra report output.zarr              # one HTML page: TIC image, mean spectrum, ion images
thyra ion-image output.zarr 760.513   # a PNG of one m/z value
```

The acquisition description has its own commands:

```bash
thyra metadata raw_data.d                                # describe a dataset without converting it
thyra validate output.zarr                               # check a result against the schema
thyra export-metaspace output.zarr --merge sample.json   # METASPACE submission file
```

Every option, format and output detail is in the
[Technical reference](https://M4i-Imaging-Mass-Spectrometry.github.io/thyra/technical-reference/).

## Development

```bash
git clone https://github.com/M4i-Imaging-Mass-Spectrometry/thyra.git
cd thyra
uv sync
uv run pre-commit install
uv run pytest
```

CI runs the same hooks on every pull request. Installing them locally shows
you a failure before you push.

## Contributing

See [CONTRIBUTING.md](docs/contributing.md) for guidelines.

## License

MIT -- see [LICENSE](LICENSE).

## Citation

If you use Thyra, please cite:

> Visvikis, T.; Hendriks, T. F. E.; Vierdag, W.-M.; Marconato, L.; Heeren, R. M. A.;
> Cuypers, E. Thyra: bridging mass spectrometry imaging and SpatialData for
> unified multimodal analysis. *Nat. Methods* **2026**.
> [doi:10.1038/s41592-026-03305-5](https://doi.org/10.1038/s41592-026-03305-5)

If your work relies on how Thyra reads vendor files or keeps memory bounded
while converting, please also cite:

> Visvikis, T.; Vierdag, W.-M.; Marconato, L.; Birmpili, A.; Heeren, R. M. A.;
> Cuypers, E. Native, Memory-Bounded Conversion of Mass Spectrometry Imaging
> Data into the SpatialData Ecosystem. *J. Am. Soc. Mass Spectrom.* **2026**,
> *37* (10), 2379-2387.
> [doi:10.1021/jasms.6c00169](https://doi.org/10.1021/jasms.6c00169)

BibTeX for both is in [CITATION.bib](CITATION.bib). GitHub's "Cite this
repository" button reads [CITATION.cff](CITATION.cff), which shows the Nature
Methods paper and lists the JASMS paper under its references.

### Papers

| Paper | Published | DOI |
|---|---|---|
| Thyra: bridging mass spectrometry imaging and SpatialData for unified multimodal analysis (*Nat. Methods*) | 2026-10 | [10.1038/s41592-026-03305-5](https://doi.org/10.1038/s41592-026-03305-5) |
| Native, Memory-Bounded Conversion of Mass Spectrometry Imaging Data into the SpatialData Ecosystem (*J. Am. Soc. Mass Spectrom.*) | 2026-09 | [10.1021/jasms.6c00169](https://doi.org/10.1021/jasms.6c00169) |
| Thyra: Bridging Mass Spectrometry Imaging and SpatialData for Unified Multi-Modal Analysis (bioRxiv preprint) | 2026-01 | [10.64898/2026.01.26.700792](https://doi.org/10.64898/2026.01.26.700792) |

Ion mobility and MS/MS support came after the JASMS paper and the preprint. If you use them,
please also name the Thyra version you used.

## Acknowledgments

- Built with [SpatialData](https://spatialdata.scverse.org/) ecosystem
- Powered by [Zarr](https://zarr.readthedocs.io/) for efficient storage
- Uses [pyimzML](https://github.com/alexandrovteam/pyimzML) for ImzML parsing

### Visual identity

Logomark and logotype designed by **Nepsis Scriptorium**.

[![Instagram @nepsis.scriptorium](https://img.shields.io/badge/Instagram-%40nepsis.scriptorium-E4405F?logo=instagram&logoColor=white)](https://www.instagram.com/nepsis.scriptorium/)
[![Email nepsisscriptorium@gmail.com](https://img.shields.io/badge/Email-nepsisscriptorium%40gmail.com-EA4335?logo=gmail&logoColor=white)](mailto:nepsisscriptorium@gmail.com)
