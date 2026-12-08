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
