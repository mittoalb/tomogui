Reconstruction Workflow
=======================

This page covers the single-file reconstruction workflow. For multi-file
operations, see :doc:`batch_processing`; for automatic COR discovery, see
:doc:`ai_reco`.

Quick reference
---------------

1. Load the data folder and select a file
2. Set reconstruction parameters on the parameter tabs
3. Run **Try** (or **AI Reco**) to pick a COR
4. Evaluate the try output with **View Try**
5. Adjust parameters if needed
6. Run **Full**

.. figure:: /_static/screenshots/main_tab_overview.png
   :alt: Main tab with reconstruction parameters
   :align: center

Try vs Full
-----------

Try Reconstruction
~~~~~~~~~~~~~~~~~~

- Reconstructs one slice (``--nsino``, default mid-height) at a grid of
  candidate CORs (``--center-search-width`` / ``--center-search-step``)
- Fast (seconds to a minute)
- Output: ``<recon folder>/try_center/<dataset>/`` (one TIFF per candidate)
- Used for: picking the COR, checking data quality, tuning filters

Full Reconstruction
~~~~~~~~~~~~~~~~~~~

- Reconstructs the whole volume with one COR
- Slower (minutes to hours depending on size / binning)
- Output: ``<recon folder>/<dataset>_rec.h5`` with the default
  ``--save-format h5``, or ``<recon folder>/<dataset>_rec/`` for ``tiff``

``recon`` vs ``recon_steps``
----------------------------

Try and Full each have a *recon way* box:

``recon``
   Splits the data into chunks in z. Fastest, and reads only the rows a
   Try needs. Ignores phase retrieval, projection rotation, laminography
   and ``--pre-processing``.

``recon_steps``
   Processes chunks in z and then in angles. Required for phase
   retrieval (Phase tab), ``--rotate-proj-angle`` and laminography; reads
   the whole dataset even for a Try.

When a ``recon`` command carries settings it will ignore, the log shows
an orange *tomocupy recon ignores …* warning. The *Phase* and
*Laminography* presets switch both boxes to ``recon_steps``.

Reconstruction algorithms
-------------------------

``--reconstruction-algorithm`` on the Reconstruction tab:

``fourierrec``
   Fourier-based backprojection (default). Fast and accurate for most
   datasets.

``linerec``
   Line-integral backprojection.

``--fbp-filter`` selects the filter (``parzen`` by default). See
:doc:`/features/reconstruction_params` for every tab.

Centre of Rotation
------------------

COR can be set four ways:

1. **Manual** — type a value in the COR field (method ``manual``).
2. **Auto** — TomoCuPy's classical auto-centre (method ``auto``), using
   ``--rotation-axis-method`` ``sift``, ``vo`` or ``entropy``.
3. **Try + View Try** — run Try, slide through candidate CORs, pick the
   best one.
4. **AI Reco** — DINOv2-based search inside TomoCuPy (see
   :doc:`ai_reco`).

For multi-file operations, see :ref:`cor-management` for how per-row CORs
interact with the top-bar COR input, and how *Fix COR Outliers* works.

Blocked views and camera rotation
---------------------------------

**Blocked Views** scans the checked files (or the highlighted one) and
finds projections where the beam was blocked: a projection is excluded
when its sum falls below the threshold (default 0.20) × the median sum.
Each dataset's ranges are saved in ``blocked_views.json`` in the data
folder and passed as ``--blocked-views`` on every Try / Full / batch run
of that dataset. The highlighted dataset's range is shown, ticked, on the
Geometry tab; a value you type there yourself is used for every dataset.

**CamRot** estimates the camera tilt from AI CORs at two heights (see
:doc:`ai_reco`).

.. _auto-nsino:

Auto nsino
----------

**Auto nsino** (on the Try row, ticked by default) puts the Try slice where
the sample is instead of at mid-height; untick it to use mid-height. Before every try reconstruction — *Try*, *AI Reco*,
*Batch Try* and *Batch AI Reco* — the projections at 0 and 90 degrees are read
with the first flat and dark, the sample is detected in each the same way as
for Auto rows (holders entering from the side and faint material ignored),
the sample signal is summed per row over both views, and the row with the
most sample is passed as ``--nsino``. The AI COR search uses that slice too.

- Takes about a second per file (cached afterwards).
- A ``--nsino`` ticked on the Reconstruction tab is respected, as is the
  one CamRot sets.
- If no isolated sample is found (e.g. it fills the field), the default
  ``--nsino 0.5`` is kept.
- The value used is logged as ``Auto nsino: <file> → --nsino <value>``.

.. _auto-rows:

Auto rows
---------

Tick **Auto rows** (next to *View Full*) to reconstruct only the rows that
contain the sample instead of the whole vertical stack. It applies to every
full reconstruction: *Full*, the Full step of *AI Reco*, *Batch Full* and
Phase C of *Batch AI Reco*.

Before each full reconstruction, the first projection is read with the
first flat and dark (the normalised image View Data shows) and the rows
containing the sample are found: what is constant down each column (holder,
capillary) or along each row (flat-field stripes) is removed, compact objects
above the noise are kept, and each object is grown up and down in its own
columns so faint edges are not cut. The full reconstruction then runs with
``--start-row`` / ``--end-row`` over those rows plus 64 rows of margin.

- Detection takes well under a second per file.
- Anything at a given height counts, so holder bases or glue may be kept;
  the aim is to drop empty rows, never sample. A sample that fills the
  height keeps every row.
- Rows set by hand (``--start-row`` / ``--end-row`` on the Performance tab)
  are respected; if detection fails, every row is reconstructed.
- TomoGUI computes the rows itself before launching the job and logs them
  as ``Auto rows: <file> → rows <start>-<end>``; nothing extra is needed on
  remote batch machines.
- Try and AI COR searches are not affected (see Auto nsino for those).
- For the output file to contain only those rows, TomoCuPy needs the writer
  fix on the ``autorows`` branch of ``mittoalb/tomocupy``; without it the
  reconstruction is faster but the ``.h5`` keeps the full height.

.. _auto-crop:

Auto Crop
---------

Full reconstructions often hold far more air than sample. **Auto Crop**
(next to *Blocked Views*) finds the sample in the full reconstruction of
the checked files (or the highlighted one) and rewrites each volume
cropped to it.

How the box is found
   About 100 evenly spaced slices are read and block-averaged into a
   coarse 3-D copy of the volume. A voxel counts as sample when it is
   denser than ``median + thr × (dense − median)`` (``dense`` = 99.9th
   percentile inside the reconstruction circle). Working in 3-D keeps
   small particles — they are as dense per voxel as large ones — while
   less dense sample holders, capillary walls and glue fall below the
   threshold. Connected objects smaller than 0.5 % of the largest are
   ignored as noise. The box around what remains, plus the margin, is the
   crop. Analysis takes seconds per file, whatever the volume size, and an
   all-zero (failed) reconstruction is reported as empty.

Review in the viewer
   The image viewer switches to crop review, with a green crop bar above
   the image and the crop box drawn in red:

   - **Top / Front / Side** show the y × x, z × x and z × y planes
     (projections of the whole volume, at voxel scale).
   - The file selector steps through the analysed files; **crop this
     file** includes or skips the current one.
   - *thr* (default 0.45; higher leaves out holders and glue, lower keeps
     fainter material) and *margin* (default 32 px) update every box at
     once.
   - To set the box by hand, use **Draw** on the image toolbar and draw it
     on the current plane (VisPy), or drag the red box and its handles
     (pyqtgraph). A drawn box sets the two axes of that plane; changing
     *thr* or *margin* resets it.
   - The bar shows the box, the fraction kept and the total space freed.
     **Cancel** leaves without changing anything.

Cropping
   **Crop N — frees X GB** asks for confirmation, then rewrites each
   included file in place:

   - **h5** — a cropped copy (``<name>.cropping.h5``) is written next to
     the original with every metadata group kept, checked, then moved
     over the original. ``/exchange/data`` gains ``crop_offset_zyx``
     (offset into the uncropped volume, cumulative over repeated crops)
     and ``original_shape_zyx``. Needs free space for the cropped copy.
   - **tiff** — slices outside the z range are deleted, the rest are
     rewritten cropped (file names keep their slice numbers), and
     ``crop.json`` records the offset.

   ``h5links`` / ``h5sino`` (virtual datasets) and ``zarr`` are not
   supported. Auto Crop refuses to run while reconstructions are running.

.. warning::

   Cropped voxels are deleted. Check the preview — material outside the
   red box can only be recovered by reconstructing again.

Output folders
--------------

Reconstructions go to the **Recon Folder** shown in the bar at the top
(default: the data folder with a ``_rec`` suffix). TomoGUI passes the
matching ``--out-path-name`` on every run:

.. code-block:: text

   /data/tomo/scan/                       ← projections
   /data/tomo/scan_rec/                   ← recon folder
       ├── try_center/<dataset>/          ← try TIFFs + center_of_rotation.txt
       ├── <dataset>_rec.h5               ← full reconstruction (h5)
       └── <dataset>_rec/                 ← full reconstruction (tiff)

Using a TomoCuPy config file
----------------------------

Tick *Enable config* on the Advanced Config tab to run from the Try /
Full config text instead of the parameter tabs. Only the reconstruction
type, file name and COR then come from the GUI. See
:doc:`/features/advanced_config`.

Per-dataset parameters
----------------------

Every run stores the tab values and include states for that file in
``recon_params.json`` in the data folder; selecting the file again
restores them. See :doc:`/features/reconstruction_params`.
