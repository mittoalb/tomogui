Batch Processing Tab
====================

The Batch tab runs reconstructions on many datasets in parallel, with
multi-GPU execution, AI Reco integration, COR outlier / missing-value
correction, and remote-host support.

.. figure:: /_static/screenshots/batch_tab_overview.png
   :alt: Batch tab overview
   :align: center

Features
--------

- file list with per-row checkbox, COR input, status, and series tint
- Shift-click range selection
- **Batch Try**, **Batch Full**, **Batch AI Reco** with per-phase
  selection checkboxes: **Try / Infer / Full / TomoLog**
- **Fix COR Outliers** with series grouping, configurable max delta, and
  automatic series-mean fill for missing CORs
- **Delete Selected** with confirmation
- live per-file status and COR updates
- unified GPU queue: one TomoCuPy process per GPU slot
- remote SSH execution

File table
----------

+-----+--------+---------------------------------------------------+
| Col | Name   | Purpose                                           |
+=====+========+===================================================+
| 0   | ☑      | Select / deselect (Shift-click for a range)       |
+-----+--------+---------------------------------------------------+
| 1   | File   | Filename (relative to the data folder)            |
+-----+--------+---------------------------------------------------+
| 2   | COR    | Per-row COR input                                 |
+-----+--------+---------------------------------------------------+
| 3   | Status | Queued / Running / Done try / Full / Failed /     |
|     |        | Skipped / Uploaded                                |
+-----+--------+---------------------------------------------------+
| 4   | Size   | File size                                         |
+-----+--------+---------------------------------------------------+
| 5   | Pixel  | Projection stack size, nx × ny × nprojs           |
+-----+--------+---------------------------------------------------+
| 6   | View   | *View Data* — open the file in the HDF5 viewer    |
+-----+--------+---------------------------------------------------+

Rows are tinted by their filename series.

.. figure:: /_static/screenshots/batch_tab_series_tint.png
   :alt: Batch table with series tinting
   :align: center

Clicking a row makes it the highlighted dataset: its saved parameters
are loaded into the tabs and *View Try* / *View Full* show its output.

Selection
~~~~~~~~~

- Click a checkbox — toggle a single row
- Shift-click — toggle every row between the previously clicked row
  and this one (no automatic COR filling — use *Fix COR Outliers* for
  that)
- Header checkbox — select / clear all rows

.. figure:: /_static/screenshots/batch_tab_range_select.png
   :alt: Shift-click range selection
   :align: center

Batch Try / Full
----------------

*Batch Try* and *Batch Full* drop every checked row into the GPU queue.
One TomoCuPy subprocess per GPU slot, pinned via
``CUDA_VISIBLE_DEVICES``. The top-bar *Try COR* input is the fallback
for any row whose own COR is empty; if both are missing for a row, the
run is blocked with a clear error.

Batch AI Reco
-------------

All phases use the same shared GPU queue — one file per GPU at a time,
next one dispatched as soon as a slot frees up. Four checkboxes next
to the button let you pick which phases to run:

- **Try** (default on) — Phase A
- **Infer** (default on) — Phase B
- **Full** (default on) — Phase C
- **TomoLog** (default off) — Phase D

**Try** is skipped automatically when **Infer** is on, because Phase B
already includes the try. Skipping **Infer** makes **Full** use whatever
CORs are already in the table.

**Phase A — Try**
   Plain try reconstruction for every checked row (only when **Infer** is
   off).

.. figure:: /_static/screenshots/batch_ai_phase_a.png
   :alt: Phase A
   :align: center

**Phase B — Try + AI COR**
   One TomoCuPy try + AI COR call per file, per GPU slot. When a file
   finishes, TomoGUI reads ``center_of_rotation.txt`` and updates that
   row's COR and status. A hung file only blocks its own GPU slot — the
   rest of the queue keeps flowing. See :doc:`/user_guide/ai_reco` for the
   search settings.

.. figure:: /_static/screenshots/batch_ai_phase_b.png
   :alt: Phase B
   :align: center

**Phase C — Full**
   Full reconstruction for every row that now has a COR.

.. figure:: /_static/screenshots/batch_ai_phase_c.png
   :alt: Phase C
   :align: center

**Phase D — TomoLog upload (optional)**
   Tick the **TomoLog** phase checkbox. After Phase C, every file
   whose Full succeeded is uploaded to TomoLog using the settings in
   the right-hand TomoLog panel. Uploads are sequential.

.. figure:: /_static/screenshots/batch_ai_summary.png
   :alt: Batch AI summary
   :align: center

Fix COR Outliers (also fills missing CORs)
-------------------------------------------

.. figure:: /_static/screenshots/batch_tab_fix_cor_settings.png
   :alt: Max COR delta spinbox
   :align: center

Two passes run on one click, both using the same filename-series
grouping (``^(.*?)[._-]*(\d+)$``):

1. **Outlier replacement** — in each series, flag any COR outside
   ``median ± min(max_delta, max(10, 5·MAD))`` and replace it with the
   average of the two nearest non-flagged neighbours by index.
2. **Missing-COR fill** — any selected row still empty is filled with
   the **mean** of existing CORs in its series across the whole table
   (donors can be checked or unchecked, anywhere in the list). 0
   donors → left empty and reported.

``max_delta`` is the *Max COR delta* spinbox (default **50 px**).

.. figure:: /_static/screenshots/batch_tab_fix_cor_outliers.png
   :alt: Fix COR Outliers confirmation
   :align: center

Auto Crop
---------

Crops the empty volume around the sample in the full reconstructions of
the checked rows, after reviewing each box on the viewer planes. See
:ref:`auto-crop` for the method and the file changes.

Auto-skip undersized files
--------------------------

Within a series, any file with noticeably smaller HDF5
``/exchange/data`` than its peers is marked *skipped* automatically —
typically an aborted acquisition.

Delete Selected
---------------

Removes checked rows from the file list and table after confirmation.
Does **not** touch anything on disk.

.. figure:: /_static/screenshots/batch_tab_delete_confirm.png
   :alt: Delete Selected confirmation
   :align: center

Remote execution
----------------

Pick a remote machine in the Batch controls (hosts are defined with the
⚙ button). The batch queue SSHes to the host, activates its conda env,
runs TomoCuPy there with ``CUDA_VISIBLE_DEVICES`` per job, and streams
the output back.

See :doc:`/advanced/ssh_setup` and :doc:`/advanced/gpu_management`.
