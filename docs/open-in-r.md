# Open the result in R

A Thyra result opens in R without Python. This page reads the spectra
into R, then hands them to [Cardinal](https://cardinalmsi.org), an R
package for mass spectrometry imaging.

You need R 4.6 or newer and Bioconductor 3.24 or newer.
[Bioconductor](https://bioconductor.org) is a collection of free R
packages for biology. Older versions cannot read a Thyra result.

## Install the packages

Run this once, in R:

```r
install.packages("BiocManager")
BiocManager::install(c("anndataR", "Rarr", "Cardinal"))
```

anndataR reads the table of spectra, with the help of Rarr. Cardinal is
only needed for the last section.

## Read the spectra

Make the example data and convert it, in a terminal:

```bash
thyra-example-data example_data/synthetic_brain.imzML
thyra example_data/synthetic_brain.imzML example_data/synthetic_brain.zarr
```

Then open the table in R:

```r
library(anndataR)

msi_table <- read_zarr("example_data/synthetic_brain.zarr/tables/msi_dataset_z0")

spectra <- msi_table$X      # one row per pixel, one column per m/z bin
mz <- msi_table$var$mz      # the m/z of every column
pixels <- msi_table$obs     # one row per pixel
```

`spectra` is a sparse matrix: it keeps only the values that are not zero.
`pixels` holds the position of every pixel in `x` and `y`, counted from 0.
It also holds `tic`, the total ion current: the sum of the pixel's
intensities.

## Plot a spectrum

The spectrum of the first pixel, and the average of all pixels:

```r
plot(mz, spectra[1, ], type = "h", xlab = "m/z", ylab = "intensity")
plot(mz, msi_table$uns$average_spectrum, type = "l", xlab = "m/z", ylab = "intensity")
```

## Use it in Cardinal

Cardinal wants one column per pixel, and positions counted from 1. This
function turns the table around and shifts the positions:

```r
library(Cardinal)

thyra_to_cardinal <- function(msi_table) {
  MSImagingExperiment(
    spectraData = Matrix::t(msi_table$X),
    featureData = MassDataFrame(mz = msi_table$var$mz),
    pixelData = PositionDataFrame(
      coord = data.frame(x = msi_table$obs$x + 1L, y = msi_table$obs$y + 1L),
      run = factor(msi_table$obs$region_number)
    )
  )
}

msi <- thyra_to_cardinal(msi_table)
msi
```

Each region of the acquisition becomes one Cardinal run. Now Cardinal's
own functions work. An ion image shows the intensity of one m/z in every
pixel:

```r
image(msi, mz = 760.513, tolerance = 0.25, units = "mz")
```

In the example, this m/z covers the whole section.

??? advanced "Advanced: a result too large for memory"
    `read_zarr` loads the whole table. For a large result, leave the
    spectra on disk and read only what you ask for:

    ```r
    on_disk <- read_zarr(
      "example_data/synthetic_brain.zarr/tables/msi_dataset_z0",
      as = "ZarrAnnData", backed = TRUE
    )
    first_pixel <- as.numeric(on_disk$X[1, ])
    ```

    `thyra_to_cardinal` needs the table in memory, so it does not take
    this one.

??? advanced "Advanced: the ion mobility table"
    A result with ion mobility has a second table, whose name ends in
    `_mobility`. It reads the same way. Its `var` has one row per pair of
    m/z and mobility, so `var$mz` repeats. See
    [Ion mobility and MS/MS](ion-mobility-and-msms.md).

??? advanced "Advanced: the whole result with spatialdataR"
    [spatialdataR](https://bioconductor.org/packages/spatialdataR) opens
    the tables, the images and the pixel outlines together:

    ```r
    library(spatialdataR)
    result <- readSpatialData("example_data/synthetic_brain.zarr")
    ```

    In spatialdataR 1.0.0 this drops pixel outlines: one in this example,
    nearly all of them in some results. The tables and the images are
    complete. To get every outline, read them without the tables:

    ```r
    outlines <- readSpatialData("example_data/synthetic_brain.zarr", tables = FALSE)
    ```

??? advanced "Advanced: without these packages"
    The spectra are six plain arrays. Any Zarr reader that handles
    sharding and `zstd` can read them. See
    [For tool developers](for-tool-developers.md#without-python).

## Where to go next

- [Cardinal's documentation](https://cardinalmsi.org): normalisation,
  peak picking and segmentation on `msi`.
- [For tool developers](for-tool-developers.md): what a tool can rely on
  in a result.
- [Output format](output-format.md): every part of the result, in full
  detail.
