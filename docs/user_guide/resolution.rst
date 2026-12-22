Resolution (FSC)
================

The **Resolution** tab estimates the spatial resolution of a reconstructed volume by Fourier shell
correlation (FSC). It works with TomoCuPy and tomograd output alike: TIFF slice folder, HDF5,
Zarr / OME-Zarr, multi-page TIFF and ``.npy``. Only a cube of *Region* voxels is read, so volumes of any
size are fine.

Selected scan
-------------

Select a scan in the Main tab's table, then open the Resolution tab. It fills in:

* **Volume**: the scan's full reconstruction, found like *View Full* does:
  ``<recon folder>/<name>_rec.h5``, the ``<name>_rec/`` TIFF folder, or ``<name>_rec.zarr``.
* **Pixel size**: from the scan's metadata: ``objective/resolution`` (sample-plane pixel), else the
  detector pixel size divided by the objective magnification. This is the same rule as the scale bar.
* **Binning**: raw projection width divided by the reconstructed volume width, rounded down to a power
  of two (TomoCuPy ``--binning 1`` = × 2).

The line under the paths shows what was picked, for example
``scan_001.h5 · reconstruction scan_001_rec.h5 · pixel 0.044 µm from metadata · binning × 4 (2048 → 512 px)``,
or says what is missing: no full reconstruction yet, or no pixel size in the metadata.

The tab refreshes each time it is shown after a different scan is selected. Edits made by hand are kept
while the same scan stays selected. **Use selected scan** refills everything on demand.

One or two volumes
------------------

* **Two volumes** (recommended for a reported resolution): reconstructions from two independent halves
  of the data, e.g. even and odd projections. Put the second one in *Second volume*.
* **One volume**: split by voxel parity (single-image FSC). Optimistic and limited to 0.25 cycles/pixel,
  because neighbouring voxels share noise after filtering or binning. Use it to compare reconstructions.

Region and criteria
-------------------

Place the region inside the sample: air or a cut edge lowers the curve. With a zone-plate microscope,
use the central part, where the depth of field holds. Criteria: ½-bit and 1-bit (van Heel & Schatz 2005),
3σ / 2σ, 0.143 (Rosenthal & Henderson 2003) and 0.5.

The result is the half-pitch in nm or µm, from the pixel size × binning. The plot marks the crossing,
and its x axis is labelled with the detail size. "≤" marks a curve that never crosses, i.e. the
resolution is at or beyond the pixel limit of the analysis. *Save CSV…* writes the curve and the
thresholds.

Scripts::

   from tomogui.fsc import open_volume, read_roi, evaluate
