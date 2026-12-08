Interface Overview
==================

TomoGUI is split into a left-hand control panel (parameters, tabs, log) and
a right-hand visualisation area (image, contrast, slice controls).

.. figure:: /_static/screenshots/main_window.png
   :alt: TomoGUI main window
   :align: center

   TomoGUI main window.

Main Window Layout
------------------

.. code-block:: text

   ┌─────────────────────────────────────────────────────────┐
   │ TomoGUI                                         🌙 / ☀   │
   ├──────────────────┬──────────────────────────────────────┤
   │                  │                                      │
   │  Control Panel   │     Visualisation Area              │
   │  (Left)          │     (Right)                         │
   │                  │                                      │
   │  Data Folder     │  Matplotlib canvas                  │
   │  Projection File │  Navigation toolbar                 │
   │                  │  Colormap, Contrast, Auto-5/95 %    │
   │  Tabs            │  Slice / COR slider                 │
   │   • Main         │  TomoLog panel                      │
   │   • Reconstruct. │                                      │
   │   • Hardening    │                                      │
   │   • Phase        │                                      │
   │   • Rings        │                                      │
   │   • Geometry     │                                      │
   │   • Data         │                                      │
   │   • Performance  │                                      │
   │   • AI COR       │                                      │
   │   • Advanced Cfg │                                      │
   │   • Batch Proc.  │                                      │
   │                  │                                      │
   │  Log | Claude    │                                      │
   │                  │                                      │
   └──────────────────┴──────────────────────────────────────┘

Top tab bar
-----------

.. figure:: /_static/screenshots/tab_bar.png
   :alt: Top tab bar
   :align: center

The tab bar switches between:

- **Main** — single-file and batch workflow in one view (Try, Full, AI
  Reco, TomoLog controls plus the file/batch table with Fix COR
  Outliers and Delete Selected)
- **Reconstruction / Hardening / Phase / Rings / Geometry / Data /
  Performance** — per-category TomoCuPy parameter tabs
- **AI COR** — model paths and AI search settings
- **Advanced Config** — run from a TomoCuPy config file instead of the
  tabs
- **Batch Processing** — the batch file table

Left Panel
----------

Data Selection
~~~~~~~~~~~~~~

At the top of the left panel:

**Data Folder**
   - Current data directory
   - *Browse Data Folder* button
   - Path is persisted between sessions

**Projection File**
   - Dropdown of ``.h5`` files in the folder, newest first
   - Refresh button reloads the list

**Sync Acquisition**
   - Automatically refreshes the dropdown as new files appear in the
     acquisition folder (useful during a live scan)

.. figure:: /_static/screenshots/main_tab_file_picker.png
   :alt: Data folder and file picker
   :align: center

Tab System
~~~~~~~~~~

Main Tab
^^^^^^^^

.. figure:: /_static/screenshots/main_tab_overview.png
   :alt: Main tab
   :align: center

Single-file workflow:

- **Try / Full** — reconstruction controls (see :doc:`reconstruction`)
- **AI Reco** — DINOv2 automatic COR (see :doc:`ai_reco`)
- **TomoLog** — PDF report generator with per-file auto-contrast
- **View Try / View Full** — quick access to the reconstructed output

Reconstruction Parameters Tabs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Per-category tabs expose the TomoCuPy flags. Each row has an include
checkbox; unticked rows are not sent.

- **Reconstruction** — algorithm (``fourierrec`` / ``linerec``), filter,
  binning, Try grid, classical COR method, dezinger
- **Hardening** — beam hardening correction
- **Phase** — phase retrieval (``recon_steps`` only)
- **Rings** — stripe removal (``fw``, ``ti``, ``vo-all``)
- **Geometry** — blocked views, projection rotation, laminography
- **Data** — flat / dark files, save format, logging
- **Performance** — row / column / projection ranges, chunk sizes, threads
- **AI COR** — model paths and AI search settings

Settings are stored **per dataset** in ``recon_params.json`` in the data
folder, so reloading a file restores its last-used parameters. See
:doc:`/features/reconstruction_params`.

Advanced Config Tab
^^^^^^^^^^^^^^^^^^^

.. figure:: /_static/screenshots/advanced_config_tab.png
   :alt: Advanced Config tab
   :align: center

Try / Full TomoCuPy config-file editors and the *Enable config* switch
(see :doc:`/features/advanced_config`). The batch machine, GPU count and
min VRAM are in the Batch controls on the Main tab; AI model paths are on
the AI COR tab.

Batch table (on the Main tab)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`batch_processing` for the full batch workflow. Key controls:

.. figure:: /_static/screenshots/batch_tab_overview.png
   :alt: Batch file table
   :align: center

- file table with per-row checkbox, COR, status, and series tint
- **Batch Try**, **Batch Full**, **Batch AI Reco** with phase checkboxes
  (Try / Infer / Full / TomoLog)
- **Fix COR Outliers** (also fills missing CORs from series mean),
  with *Max COR delta* (default 50 px)
- **Delete Selected** (with confirmation)
- Shift-click range selection

HDF5 Viewer
^^^^^^^^^^^

.. figure:: /_static/screenshots/hdf5_viewer_overview.png
   :alt: HDF5 Viewer
   :align: center

Click *View Data* in a row to open the HDF5 viewer on that file —
browse the group tree, scrub through projections, check metadata.

Right Panel
-----------

Image display
~~~~~~~~~~~~~

- matplotlib canvas with navigation toolbar (pan, zoom, save)
- colormap selector (gray, viridis, magma, …)
- **Contrast** — Min / Max inputs, *Auto* (5 – 95 % percentile), *Reset*
- **Slice / COR slider** — when viewing a try-center grid, the slider
  scrubs through candidate CORs; when viewing a Full reconstruction, the
  slider scrubs through slices.

The auto-contrast behaviour also applies to TomoLog when Min/Max are
blank.

Log Output
~~~~~~~~~~

Structured log with colour-coded statuses:

- ✓ success (green)
- ✗ failure (red)
- ⚠ warning (amber)
- 🚀 job start

Every TomoCuPy command is logged before it starts (``🚀 [job] start: …``
or ``[cmd/<file>] …`` for batch jobs), so you can check exactly which
flags were sent. TomoCuPy's own output goes to the terminal that launched
TomoGUI.

Claude tab
~~~~~~~~~~

Next to the log, the **Claude** tab runs Claude Code with a snapshot of
the GUI state (folders, highlighted dataset, current Try command, recent
log). It can inspect data and run test reconstructions in a scratch
folder, and hands parameter changes back to the GUI, which applies them
to the tabs and logs each change. The **Ask recon** button opens a
separate chat window for questions about parameters.
