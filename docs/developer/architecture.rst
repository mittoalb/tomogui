Architecture
============

High-level view of TomoGUI internals for developers and contributors.

Modules
-------

``tomogui.gui``
   The ``TomoGUI`` ``QWidget``: every tab, the batch queue, command
   building and subprocess dispatch.

``tomogui.headless``
   GUI-free core: path helpers, ``rot_cen.json`` I/O, blocked-view
   detection, TomoCuPy command builders, the subprocess launcher and
   batch orchestration. Used by ``tomogui-cli`` and importable from Python.

``tomogui.cli``
   ``tomogui-cli`` entry point on top of ``headless`` (see
   :doc:`/user_guide/cli`).

``tomogui.claude_panel``
   The *Claude* tab next to the log: runs headless Claude Code with a
   snapshot of the GUI state and applies the parameter changes it returns.

``tomogui.chatbot``
   The *Ask recon* chat dialog (Anthropic API) with a TomoCuPy parameter
   reference in ``chatbot_knowledge.md``.

``tomogui.hdf5_viewer``, ``tomogui.batch_progress_window``, ``tomogui.theme_manager``
   HDF5 viewer dialog, batch progress / queue windows, light and dark
   themes.

There is no inference code in TomoGUI any more: the AI COR model runs
inside TomoCuPy (``tomocupy.ai``).

Layering
--------

::

   ┌──────────────────────────────────────────┐
   │          PyQt5 GUI (gui.py)              │
   │  tabs • batch queue • viewer • Claude    │
   └──────────────────────────────────────────┘
                   │  builds command lines
                   ▼
   ┌──────────────────────────────────────────┐
   │    Subprocess dispatch (local / SSH)     │
   │          tomocupy • tomolog              │
   └──────────────────────────────────────────┘
                   │
                   ▼
   ┌──────────────────────────────────────────┐
   │  TomoCuPy: CuPy recon + torch AI COR     │
   └──────────────────────────────────────────┘

Key subsystems
--------------

Command building
~~~~~~~~~~~~~~~~

Each parameter tab keeps a ``{flag: (kind, widget, include_checkbox,
default)}`` dict (``param_widgets``, ``rings_widgets``, …, ``ai_widgets``)
and a ``_gather_*_args`` method that emits the ticked rows. A command is
assembled as::

   tomocupy <recon|recon_steps> --reconstruction-type <try|full>
            --file-name <f> <COR flags> <tab flags…>

then passed through:

- ``_apply_ai_cor`` — for AI runs, strips stale AI flags and appends
  ``--rotation-axis-method ai``, ``--ai-search-method`` and the AI COR tab
  flags last (argparse keeps the last value). Adds
  ``--bin-infer-cache-preprocessed`` for FULL searches on ``recon_steps``.
- ``_inject_recon_folder`` — sets ``--out-path-name`` from the Recon
  Folder bar.
- ``_inject_blocked_views`` — adds the dataset's detected
  ``--blocked-views``.
- ``_warn_recon_ignored`` — logs a warning when ``recon`` is given
  settings it discards.

TomoCuPy parses with ``parse_known_args``, so unknown flags are dropped
silently. Keep tab flags in sync with ``tomocupy/config.py``.

Unified batch queue
~~~~~~~~~~~~~~~~~~~

``_run_batch_with_queue(files, recon_type, num_gpus, machine)`` is the
single entry point for parallel batch dispatch. ``recon_type`` is
``'try'``, ``'full'`` or ``'infer'``; ``_start_batch_job_async`` builds the
command (``'infer'`` = try + AI COR) and wraps it with SSH via
``_get_batch_machine_command`` for remote machines. Polling uses
``QApplication.processEvents()`` so the GUI stays responsive.

AI Reco pipeline
~~~~~~~~~~~~~~~~

``_batch_run_ai_selected`` runs up to four phases:

- **A** — ``try`` (skipped automatically when B runs).
- **B** — ``infer``: one try + AI COR TomoCuPy call per file. The COR is
  read from ``center_of_rotation.txt`` (mean of the tied candidates).
- **C** — ``full`` on files with a COR.
- **D** *(optional)* — sequential ``_run_tomolog_for_file`` uploads.

Fix COR Outliers
~~~~~~~~~~~~~~~~

Pure-Python routine ``_fix_cor_outliers``. Two passes on one click:

1. Group selected rows by filename series (``^(.*?)[._-]*(\d+)$``).
   Within each series, compute median and MAD; flag deviations greater
   than ``min(max_delta, max(10, 5·MAD))``; replace flagged values with
   the average of the two nearest non-flagged neighbours by index.
2. Fill any still-empty selected rows with the mean of CORs in their
   series across the **whole table** (donor rows can be unchecked).

Persistence
~~~~~~~~~~~

Files in the data folder:

- ``rot_cen.json`` — ``{full_path: cor}``
- ``recon_params.json`` — per-file tab values and include states
- ``blocked_views.json`` — per-file ``--blocked-views`` values

See :doc:`api_reference` for a curated API overview.
