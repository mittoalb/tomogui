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

## Dependencies at a glance

GUI: PyQt5, pyqtgraph, VisPy, PyOpenGL
IO / science: numpy ≥ 2.0, scipy, h5py, matplotlib, Pillow, tifffile, numexpr, psutil
AI stack: PyTorch (CUDA 12), einops, timm, CuPy 13.x, CUDA toolkit ≥ 12.4
Optional: anthropic (chatbot tab)
External backends: **TomoCuPy** (required), **TomoLog** (optional)
