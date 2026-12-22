TomoGUI Documentation
=====================

**TomoGUI** is a comprehensive PyQt5 GUI for tomographic reconstruction at APS
beamline 32-ID. It drives **TomoCuPy** for CPU/GPU reconstruction, integrates
**TomoLog** for automated reporting, and drives TomoCuPy's **DINOv2-based
AI center-of-rotation (COR) search** for single files and batches across
multiple GPUs.

.. figure:: /_static/screenshots/main_window.png
   :alt: TomoGUI main window
   :align: center

   The TomoGUI main window with a dataset loaded and a reconstructed slice on
   the right-hand preview.

.. image:: https://img.shields.io/badge/python-3.8%2B-blue
   :alt: Python Version

.. image:: https://img.shields.io/badge/license-MIT-green
   :alt: License

Overview
--------

TomoGUI provides an intuitive interface for:

- **Interactive reconstruction** (Try / Full) on a single dataset
- **Batch processing** of hundreds of datasets with parallel GPU execution
- **AI Reco** — automatic COR search run inside TomoCuPy, single-file and
  batch (Try + AI COR → Full → optional TomoLog upload)
- **Blocked-view detection** and **camera-rotation (CamRot)** estimates
- **tomogui-cli** — the same reconstructions without a display
- **tomograd mode** — the same workflow with tomograd as the reconstruction
  engine and tomograd-native parameter tabs (see :doc:`user_guide/tomograd_mode`)
- **Fix COR Outliers** — detects and corrects bad CORs within filename-based
  series using median + MAD, capped by a user-configurable max delta
- **Series-aware batch operations** — visual series tinting in the table,
  auto-skip of undersized files, Shift-click range selection
- **TomoLog integration** — automatic PDF reporting with per-file 5–95 %
  percentile auto-contrast
- **Multi-machine support** via SSH to remote reconstruction nodes
- **Claude panel** and **Ask recon** chat for help with parameters
- **Persistent layout & per-dataset reconstruction parameters**
- **Bright / Dark theme** support

.. figure:: /_static/screenshots/tab_bar.png
   :alt: TomoGUI top tab bar
   :align: center

   Top tab bar: Main, the TomoCuPy parameter tabs, AI COR, Advanced
   Config and Batch Processing.

Quick Start
-----------

Installation
~~~~~~~~~~~~

.. code-block:: bash

   cd /path/to/tomogui
   pip install -e . --config-settings editable_mode=compat

Usage
~~~~~

Launch TomoGUI:

.. code-block:: bash

   tomogui

Or as a Python module:

.. code-block:: python

   from tomogui import TomoGUI
   from PyQt5.QtWidgets import QApplication
   import sys

   app = QApplication(sys.argv)
   gui = TomoGUI()
   gui.show()
   sys.exit(app.exec_())

What's new
----------

Recent additions (see the User Guide and Features sections for detail):

- **Parameter tabs in sync with TomoCuPy 1.1** — new ``--save-format``
  choices (``h5`` single file by default, ``h5links``, ``zarr``),
  ``FourierFilter`` / ``farago`` phase retrieval, ``entropy`` COR method,
  AI search binning; a warning when ``recon`` would ignore phase /
  laminography settings.
- **AI COR inside TomoCuPy** — one try + AI call per file; FULL search
  over the whole detector width with relative bins; preprocessed data
  reused across search stages under ``recon_steps``.
- **Blocked Views** detection and **CamRot** camera-tilt estimate.
- **tomogui-cli** headless driver (see :doc:`user_guide/cli`).
- **Batch AI Reco** with per-phase selection and multi-GPU dispatch, one
  file per GPU slot pinned via ``CUDA_VISIBLE_DEVICES``.
- **Fix COR Outliers** groups rows by filename series
  (``^(.*?)[._-]*(\d+)$``) and flags any COR that deviates from the
  series median by more than a user-set threshold (default 50 px).
- **Series color tinting** — rows belonging to the same filename series
  share a background tint so they are visually grouped.
- **Auto-skip small files** — within a series, any file with noticeably
  smaller HDF5 data than its peers is skipped automatically.
- **Shift-click range selection** in the batch table.
- **TomoLog auto-contrast** — leaving Min/Max blank in the TomoLog dialog
  triggers a 5–95 % percentile auto-contrast per file.

Table of Contents
-----------------

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   user_guide/installation
   user_guide/getting_started
   user_guide/interface_overview
   user_guide/reconstruction
   user_guide/ai_reco
   user_guide/batch_processing
   user_guide/cli
   user_guide/tomograd_mode
   user_guide/resolution
   user_guide/themes

.. toctree::
   :maxdepth: 2
   :caption: Features

   features/main_tab
   features/reconstruction_params
   features/batch_tab
   features/hdf5_viewer
   features/advanced_config
   features/tomolog_integration

.. toctree::
   :maxdepth: 2
   :caption: Advanced Topics

   advanced/ssh_setup
   advanced/gpu_management
   advanced/cor_management
   advanced/troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Developer Guide

   developer/architecture
   developer/api_reference
   developer/contributing

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
