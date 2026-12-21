# TomoGUI

Qt front end for GPU tomographic reconstruction. Drives
[TomoCuPy](https://tomocupy.readthedocs.io) for Try / Full / Batch / AI
reconstruction and (optionally) [TomoLog](https://tomologcli.readthedocs.io)
for logbook / PDF reports.

## Install

The recommended path is a single conda environment that holds the GUI
stack, CUDA, PyTorch and the external reconstruction backends.

```bash
git clone <repository-url> tomogui
cd tomogui
conda env create -f environment.yml
conda activate tomogui
```

`environment.yml` already does an editable `pip install -e .` of TomoGUI
itself, so edits under `src/` take effect without reinstalling.

### Optional: TomoLog

TomoLog has no PyPI wheel yet. Install from source into the same env:

```bash
pip install git+https://github.com/xray-imaging/tomolog.git
```

See [docs/user_guide/installation.rst](docs/user_guide/installation.rst)
for the full dependency list, CUDA requirements, non-editable-install
cleanup and troubleshooting.

## Run

```bash
conda activate tomogui
tomogui
```

CLI entry point (headless phases: try / ai / full / tomolog):

```bash
tomogui-cli --help
```

## tomograd mode

TomoGUI can also reconstruct with tomograd.
Install TomoGUI **into the tomograd conda env** and pick backend `tomograd` on
the Main tab: the TomoCuPy parameter tabs are replaced by tomograd-native tabs
(Input, Preprocessing, Phase, Geometry, Reconstruction, Output, Run) generated
at runtime from tomograd's schema; Try / Full / View / batch / Recon Folder
work as usual and run `tomogui-tomograd` (tomograd `center_sweep` for Try,
`tomograd recon` for Full, TomoCuPy output layout).

```bash
conda activate tomograd
pip install -e .            # adds PyQt5, pyqtgraph, VisPy, ... to the env
tomogui                     # backend box: tomocupy | tomograd | tomograd-tomocupy
```

`tomocupy` is still available from that GUI (run from its own env:
path field → `$TOMOCUPY_EXE` → `PATH` → `~/miniconda3/envs/tomocupy/bin/tomocupy`).
A TomoGUI installed in the TomoCuPy env is unchanged (no tomograd entry).
Details: [docs/user_guide/tomograd_mode.rst](docs/user_guide/tomograd_mode.rst).

## Resolution tab (FSC)

Fourier shell correlation of a reconstructed volume, for TomoCuPy and tomograd output alike (TIFF slice folder,
HDF5, Zarr / OME-Zarr, multi-page TIFF, `.npy`). Only a cube of *Region* voxels is read, so it works on volumes
of any size; place the region inside the sample.

* **Two volumes** (recommended for a reported resolution): reconstructions from two independent halves of the
  data, e.g. the even and the odd projections.
* **One volume**: split by voxel parity (single-image FSC, Koho et al. 2019). Limited to 0.25 cycles/pixel and
  optimistic, because neighbouring voxels share noise after filtering or binning. Use it to compare reconstructions.
* **Criteria**: ½-bit and 1-bit (van Heel & Schatz 2005), 3σ / 2σ, 0.143 (Rosenthal & Henderson 2003; resolution
  of the full-data map from two half-data maps), 0.5.
* **Pixel size**: sample pixel size of the unbinned projections (filled from the main window) times the
  reconstruction binning. Results: frequency [µm⁻¹], resolution as the period and as the half period [µm], and the
  period in pixels. "≤" marks a curve that never crosses (resolution at or beyond the Nyquist limit of the analysis).
* *Save CSV…* writes the curve and the thresholds. Scripts: `from tomogui.fsc import open_volume, read_roi, evaluate`.

## Dependencies at a glance

GUI: PyQt5, pyqtgraph, VisPy, PyOpenGL
IO / science: numpy ≥ 2.0, scipy, h5py, matplotlib, Pillow, tifffile, numexpr, psutil
AI stack: PyTorch (CUDA 12), einops, timm, CuPy 13.x, CUDA toolkit ≥ 12.4
Optional: anthropic (chatbot tab)
External backends: **TomoCuPy** (required), **TomoLog** (optional)
