tomograd mode
=============

TomoGUI can reconstruct with tomograd
(PyTorch tomography: FBP / gridrec / SIRT / CGLS / MLEM / FISTA-TV, streaming
out-of-core pipeline, multi-GPU) instead of TomoCuPy. The workflow is the same
in both modes — data folder and file list, **Try / View Try / Full / View
Full**, **AI Reco**, the **Recon Folder** bar, **batch** processing, the viewer,
the log and **Save / Load params**. Only the parameter tabs change:

.. list-table::
   :header-rows: 1

   * - Backend (Main tab)
     - Parameter tabs
     - What Try / Full run
   * - ``tomocupy``
     - Reconstruction, Rings, Hardening, Phase, Geometry, Data, Performance,
       Advanced Config (unchanged)
     - ``tomocupy`` (resolved as below)
   * - ``tomograd``
     - **Input, Preprocessing, Phase, Geometry, Reconstruction, Output, Run**,
       generated from tomograd's schema
     - ``tomogui-tomograd`` (this package) in the current env
   * - ``tomograd-tomocupy``
     - the TomoCuPy tabs
     - tomograd's TomoCuPy-flag-compatible CLI ``tomograd-tomocupy``

The ``tomograd`` entry is offered only when ``tomograd`` can be imported in the
environment TomoGUI runs in. A TomoGUI installed in the TomoCuPy environment
keeps working exactly as before (the entry is simply absent).

Setup
-----

**A. TomoGUI inside the tomograd environment (needed for the tomograd mode).**

.. code-block:: bash

   conda activate tomograd                  # tomograd already installed (pip install -e ".[io]")
   cd tomogui && git checkout tomograd-backend
   pip install -e .                         # TomoGUI + its GUI dependencies
   # if pip replaced torchvision with a build that does not match the env's torch
   # ("operator torchvision::nms does not exist"), reinstall the matching CUDA build, e.g.
   pip install --no-deps --force-reinstall "torchvision==0.29.*" --index-url https://download.pytorch.org/whl/cu126
   tomogui

TomoGUI's dependencies that the tomograd env usually lacks: PyQt5, pyqtgraph,
VisPy, PyOpenGL, psutil, einops, timm (``pip install -e .`` installs them).
PyYAML and zarr come with tomograd. To use TomoCuPy from this same GUI, select
backend ``tomocupy``: TomoGUI runs TomoCuPy from its own environment.

**B. TomoGUI inside the TomoCuPy environment (as before).** Nothing changes;
the backend box offers ``tomocupy`` and ``tomograd-tomocupy``.

Executable resolution
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Backend
     - Order
   * - ``tomocupy``
     - path field next to the backend box → ``$TOMOCUPY_EXE`` → ``tomocupy`` on
       ``PATH`` (the command line is then byte-for-byte the one of earlier
       versions) → ``~/miniconda3/envs/tomocupy/bin/tomocupy``
   * - ``tomograd``
     - ``tomogui-tomograd`` next to the running Python → ``PATH``
   * - ``tomograd-tomocupy``
     - path field → ``$TOMOGRAD_TOMOCUPY_EXE`` → ``PATH`` →
       ``~/miniconda3/envs/tomograd/bin/tomograd-tomocupy``

The default backend is ``$TOMOGUI_RECON_BACKEND`` (``tomocupy`` if unset); the
choice is saved with the parameters. For remote batch machines (ssh) the
resolved path must also exist there (shared home) or be on the remote ``PATH``.

The tomograd tabs
-----------------

Every widget is generated at runtime from ``tomograd.agent.tools``
(``config_schema``, ``list_methods``, ``describe``): the type gives the widget
(check box, spin box, choice list, number or YAML field), and units, ranges,
defaults and help text appear in the label and tooltip. Method selectors (ring
removal, deconvolution, phase retrieval, algorithm, denoising) rebuild their
parameter form from ``describe("<kind>:<method>")`` when the method changes, so
methods and options added to tomograd appear without TomoGUI changes. An
empty field means "tomograd default"; only values that differ from the default
are stored. Rarely changed options sit in a collapsed **Advanced** box.
Optional sub-sections (``input.mosaic``, ``output.multiscale``) are boxes with a
tick: unticked = off. Lists of numbers are typed comma-separated (the element
order is in the placeholder, e.g. ``rx ry rz | dx dy dz | ux uy uz | vx vy vz``
for ASTRA vectors) and their length is checked. File fields have a **...**
button and are stored as absolute paths. Every method has an **other params**
field (YAML mapping) for parameters it does not describe, so loaded configs
keep them. Only a few keys have no widget, because the Main tab sets them:
``input.path`` (file list), ``geometry.rotation_center`` / ``reconstruction.center``
(COR), ``output.path`` / ``output.dataset`` (Recon Folder, ``/exchange/data``),
``output.overwrite`` (Output tab check box) and ``version``.

.. figure:: /_static/screenshots/tomograd_main.png
   :alt: TomoGUI in tomograd mode
   :align: center

   Main tab in tomograd mode (synthetic dataset): same controls, tomograd tabs.

Input
   ``inspect_dataset`` of the file selected in the Main-tab list (shape
   ``[view, row, col]``, angles, flats/darks, stored energy / pixel size /
   propagation distance / lamino angle, synthetic flag, hints) and the
   ``input.*`` options: format, datasets, flats/darks/angles, angle unit,
   ``rows`` ROI ``[start, stop)``, binning, staging. **mosaic** (tick to use):
   tiles or pattern + grid, offsets, blending...; **Estimate offsets** runs
   ``find_mosaic_offsets`` and fills the box in, **Load mosaic config...** reads
   ``input.mosaic`` from a YAML file.

   .. image:: /_static/screenshots/tomograd_tab_input.png
      :width: 70%

Preprocessing
   flat/dark, minus-log, outliers (zingers), ring removal (``mean``, ``sort``,
   ``fw``, ``titarenko``, ...), detector deconvolution, defect pixels.

Phase
   phase retrieval (``paganin``, ``generalized_paganin``, ``ctf``, ``bronnikov``,
   ...). Units: distance [m], energy [keV], pixel size [m] (default from
   ``geometry.detector_pixel_size_um`` or the file), δ/β dimensionless. Phase
   retrieval runs in Try as well as in Full. Holotomography (multi-distance
   joint reconstruction) is available from tomograd's Python API only.

Geometry
   **Find centre** with the method chosen next to it: ``cpr`` (conjugate-ray
   prediction, default), ``vo`` or ``pc``; cross-checked by phase correlation and
   repeated on several rows; shows the centre, the confidence (high / medium /
   low, colour-coded), the per-row centres and a tilt warning when they differ.
   **Use as COR** copies it into the Try COR field and the file's COR column.
   **Centre sweep**: a list (``1020, 1022``) or range (``1010:1030:2``) of
   centres, one slice each, shown in the viewer (slider = centre).
   **Preview slice**: one row through the full pipeline at the current COR.
   **Try** settings: search width / step and slice position (``nsino``) of the
   Try button. Then ``geometry.*``: type (parallel / laminography / cone /
   vector), angle override, pixel / voxel size... Changing the type shows its
   group at once, each with a caption saying what goes where: **Laminography**
   (lamino angle = tilt of the axis towards the beam, axis roll about the beam),
   **Cone beam** (distances, offsets), **Vector** (per-view vectors file; no
   angle fields; reconstructs on a lab-aligned grid, so prefer laminography unless
   per-view corrections are needed), and, for every type, **Detector rotation
   (deg)** (skew / tilt / slant). When a file with a stored laminography angle is
   selected and the type is at its default, laminography is preselected and the
   stored angle is shown (it is not saved: each file uses its own). Centre finding
   uses the geometry of these tabs (tomograd switches to a geometry-aware method
   for non-parallel geometries; its notes and warnings appear in the log).

   .. image:: /_static/screenshots/tomograd_tab_geometry.png
      :width: 70%

Reconstruction
   algorithm with its parameters (FBP: filter, pad factor / mode, cutoff,
   filter_mode exact / tomocupy; iterative methods: iterations, projector,
   regularisation ...), dtype, chunking, tiling, denoising, circular mask.

   .. image:: /_static/screenshots/tomograd_tab_reconstruction.png
      :width: 70%

Output
   format (hdf5 default, zarr / ome-zarr, tiff), dtype (float16 default; use
   float32 for quantitative work), compression, orientation (``tomocupy`` flips
   y like TomoCuPy volumes), pyramid levels. **Overwrite existing outputs** is
   on by default, as in TomoCuPy mode (untick it to protect existing volumes;
   re-enabling it asks for confirmation); it is never saved.

Run
   runtime options (devices, memory fraction / limits, threads, log level),
   **Validate** (``validate_config``; errors and warnings are listed and the
   offending fields get a red / orange frame), **Estimate resources** (memory
   per chunk, disk, rough time), **Show / Save / Load YAML**. There is no
   separate run button: use Try / Full / batch on the Main tab.
   **Command line / HPC**: **Save config for CLI...** writes the exact config of
   the tabs for the selected file (input, output and centre filled in) after
   tomograd has validated it, and shows the commands to run it:
   ``tomograd recon <file>.yaml`` and
   ``mpiexec -n N tomograd recon <file>.yaml --set distributed.enabled=true``
   (Aurora / Polaris / clusters; PBS scripts are in tomograd's
   ``docs/guide/hpc_alcf.md``).

   .. image:: /_static/screenshots/tomograd_tab_run.png
      :width: 70%

What Try and Full do in tomograd mode
-------------------------------------

The Main-tab buttons build the usual command line, with the TomoCuPy
parameter flags replaced by ``--tomograd-config <yaml>`` (the non-default
values of the tabs, written to ``<Recon Folder>/tomograd_configs/``):

.. code-block:: text

   tomogui-tomograd recon --reconstruction-type try --file-name scan.h5 \
       --rotation-axis-auto manual --rotation-axis 1012.5 \
       --tomograd-config <Recon Folder>/tomograd_configs/tomogui_<time>.yaml \
       --center-search-width 50 --center-search-step 0.5 --nsino 0.5 \
       --out-path-name <Recon Folder>/try_center/scan

* **Try** reconstructs one slice for every centre ``COR + arange(-w, w, step)``
  with tomograd's ``center_sweep`` (the real pipeline, phase retrieval and ring
  removal included) and writes TomoCuPy-named TIFFs
  ``try_center/<scan>/recon_slice<row>_center<c>.tiff``, so **View Try** works
  as before. *Auto nsino* is honoured. With the COR method ``auto`` the
  centre comes from tomograd ``find_center`` with the Geometry-tab method.
  **Auto COR** (Main tab, next to *Auto nsino*): clicking a file computes its
  centre in the background (a few seconds) at the *Auto nsino* row and fills
  the Try COR and the file's COR column, colour-coded by confidence. A file
  whose COR column already holds a value is not recomputed (clear the cell to
  recompute). **Auto COR selected** does the same for every ticked file with an
  empty COR column, one after the other. With **AI Reco**, tomograd has no AI
  model: the sharpest candidate (lowest histogram entropy) is written to
  ``center_of_rotation.txt`` and Full continues with it.
* **Full** completes the config per file with tomograd's ``default_config``
  (so a lamino angle stored in each file is used), validates it, logs the
  resource estimate, saves it as ``<Recon Folder>/<scan>_rec.tomograd.yaml`` and
  runs ``tomograd recon`` (log streamed into the TomoGUI log; *Abort* / Stop
  kills it). The volume goes to ``<scan>_rec.h5`` (``/exchange/data``),
  ``<scan>_rec.zarr`` or ``<scan>_rec/`` (tiff), where **View Full** finds it
  (the viewer now also reads zarr / OME-Zarr volumes). *Auto rows* and the
  ``input.rows`` field select the slices. An existing output is replaced (as
  TomoCuPy does) unless *Overwrite existing outputs* is unticked.
* **Batch** runs the same configuration for every selected file, sequentially
  per GPU as for TomoCuPy, each with the COR of its row.

Nothing of this blocks the window. Before Try, Full or a batch starts, the
config is validated (``validate_config``); with errors nothing is started, the
errors are listed and the fields framed. Try and Full then run in the
background as separate processes (the button shows *Running...*; the same job
for the same file is not started twice), in their own process group: **Abort**
stops the job and every process it started (SIGTERM, then SIGKILL after 3 s).
Find centre, Auto COR, Preview slice, Centre sweep, Estimate resources and
Estimate offsets run in short-lived helper processes (``python -m
tomogui.tomograd_call``): their button turns into **Cancel** while they run,
TomoGUI itself never reads projections or uses the GPU, and the GPU memory is
returned when the helper ends. Closing TomoGUI with jobs running asks whether
to stop them. *Auto nsino* / *Auto rows* are computed by the runner, not in
the window.

Outputs follow the Recon Folder bar (default ``<data folder>_rec``, beside the
raw data folder, never inside it). The raw data are opened read-only.
TomoCuPy flags without meaning in tomograd mode (e.g. from the AI COR tab) are
listed once in the log and ignored.

From the command line: ``tomogui-cli try|full ... --backend tomograd
--tomograd-config my.yaml``, or run a saved YAML directly with
``tomograd recon my.yaml``.
