AI Reconstruction
=================

TomoGUI finds the center of rotation (COR) automatically with a
DINOv2-based classifier. The model runs **inside TomoCuPy** (enabled with
``--rotation-axis-method ai``): one ``tomocupy … --reconstruction-type try``
call reconstructs the candidate slices, scores them, and writes the chosen
COR. TomoGUI builds that command, reads the result and launches the Full
reconstruction.

AI Reco is available as a single-file action (**AI Reco** on the Main tab)
and as a batch pipeline (**Batch AI Reco**). Settings live on the
**AI COR** tab.

How it works
------------

1. TomoGUI runs ``tomocupy <recon|recon_steps> --reconstruction-type try
   --rotation-axis-auto auto --rotation-axis-method ai …`` with every
   setting from the parameter tabs. The starting COR (the row's COR, else
   the top-bar COR) is passed as ``--rotation-axis`` and centres the
   search.
2. TomoCuPy reconstructs the candidate slices, runs the model on them and
   appends the best-scoring centre(s) to
   ``<recon folder>/try_center/<dataset>/center_of_rotation.txt``.
   When several candidates tie for the top score it writes one line per
   candidate; TomoGUI uses their mean, as TomoCuPy does.
3. TomoGUI stores the COR in the table and ``rot_cen.json`` and starts the
   Full reconstruction with it.

Search methods
--------------

The ``--ai-search-method`` selector at the top of the AI COR tab picks one
of two searches. Each needs its own checkpoint — the two models have
different architectures and are **not interchangeable**.

**fine**
   One stage: reconstruct candidates around the seed (``--center-search-width``
   / ``--center-search-step`` on the Reconstruction tab) and score each
   with the FINE model (``--infer-model-path``). Fast; needs a seed within
   the search width of the true COR.

**full** (default)
   Hierarchical search over the whole detector, then a fine refinement:

   - *Level 1* — 20 bins, each 5 % of the projection width, scored with
     the FULL model (``--bin-infer-model-path``).
   - *Level 2* — 4 bins of 1.25 % around the best level-1 bin.
   - *Fine stage* — the FINE model at ``--center-search-step`` inside the
     winning bin.

   The GUI always sends ``--use-relative-bin-size`` with
   ``--bin-infer-bin-sizes 0.05,0.0125`` and ``--bin-infer-bin-counts 20,4``,
   so bin sizes are fractions of the width. Both lists must have the same
   length and every count must be even. Needs **both** model paths.

   Because level 1 spans the whole width around the seed, a FULL search is
   always seeded at the **detector centre** (half the projection width),
   whatever COR the row holds: every candidate lies on the detector, and a
   previous wrong COR cannot steer the new search. FINE searches still use
   the row COR as the seed.

Quality gate
------------

TomoGUI passes ``--save-test-results``, reads the final score ("Stage 2")
from ``test_results.json`` in the try folder and prints it in the log. An
optional **min score** (AI COR tab, default 0 = off) rejects results below it
as *AI uncertain (score)*: the COR is not written to the table or
``rot_cen.json`` and the file is not reconstructed. It is off by default
because the score does not reliably separate good from bad results: on test
scans correct CORs scored as low as 0.09, failed searches 0.06–0.14.
Wrong results are better caught with **Fix COR Outliers** (series
comparison). ``tomogui-cli`` has the same option (``--min-score``).

AI COR tab
----------

The tab has two columns, one per model:

- **FINE (``--infer-*``)** — model path, ``--infer-binning``,
  downsample factor, number and size of windows, seed, input data type,
  intermediate-data and batch options.
- **FULL (``--bin-infer-*``)** — model path, relative bin sizes, bin
  sizes and counts, ``--bin-infer-binning``, number of frames, aggregator
  depth and heads, windows, ``--bin-infer-cache-preprocessed``, and the
  same input / output options.

Model paths and the two binning rows are always sent; the other rows are
opt-in via their checkbox. The default FINE checkpoint is
``src/tomogui/AImodels/fine_v2.pt`` in the repo (not tracked by git and not
package data, so a regular install reads it from the shared checkout); see
``src/tomogui/AImodels/README.txt``.

.. note::

   During the AI search TomoCuPy replaces ``--binning`` with
   ``--infer-binning`` / ``--bin-infer-binning``. TomoGUI sends both as
   ``1`` by default (half resolution, faster); set them to ``0`` on the AI
   COR tab for a full-resolution search. The Reconstruction tab's
   ``--binning`` does not change the search.

``recon`` vs ``recon_steps``
----------------------------

The Try *recon way* box decides how each search stage reconstructs its
candidates, and it matters a lot for speed:

- ``recon`` reads only the rows around the try slice. A FULL search takes
  well under a minute per file on a free GPU.
- ``recon_steps`` reads and preprocesses the **whole** dataset before every
  stage (needed for phase retrieval). On a 28 GB scan that is about a
  minute per stage. TomoGUI therefore adds ``--bin-infer-cache-preprocessed``
  automatically to FULL searches under ``recon_steps``, so the data is
  processed once in level 1 and reused for level 2 and the fine stage.

Use ``recon`` unless you need phase retrieval, laminography or projection
rotation (see :doc:`reconstruction`). Avoid running several AI searches
on large datasets at the same time: each ``recon_steps`` job holds the
full dataset in RAM (about 2× its size on disk, as float32).

Single-file AI Reco
-------------------

On the Main tab:

1. Select a dataset and, ideally, type a seed COR in the row or the
   top-bar COR field (otherwise TomoCuPy starts from its default).
2. Check the model paths on the AI COR tab.
3. Click **AI Reco**. The COR is written to the row when the search
   finishes, and Full starts automatically with it.

Batch AI Reco
-------------

**Batch AI Reco** runs on every checked row. Four checkboxes next to the
button select the phases:

- **Try** — Phase A, plain try reconstructions. Skipped automatically
  when **Infer** is on, because Phase B already includes the try.
- **Infer** — Phase B, try + AI COR in one TomoCuPy call per file.
- **Full** — Phase C, full reconstruction for every file that has a COR.
- **TomoLog** — Phase D (default off), upload each successful Full.

Phases A–C use the shared GPU queue (``_run_batch_with_queue``): one file
per GPU slot, the next file dispatched when a slot frees. The number of
slots is the **GPUs** box in the Batch controls. Unticking **Infer** makes
Phase C use whatever CORs are already in the table.

.. figure:: /_static/screenshots/batch_ai_phase_b.png
   :alt: Batch AI Phase B
   :align: center

**Phase D — TomoLog upload (optional)**
   After Phase C, every file whose Full succeeded is uploaded with the
   settings in the TomoLog panel, one at a time. Row status shows
   *Uploading…* → *Uploaded* or *Upload failed*.

.. figure:: /_static/screenshots/batch_ai_summary.png
   :alt: Batch AI Reco summary
   :align: center

CamRot — camera rotation estimate
---------------------------------

**CamRot** on the Main tab runs try + AI COR on the highlighted file twice,
at ``--nsino 0.1`` and ``--nsino 0.9``, and estimates the camera tilt from
the COR shift between the two rows:

.. code-block:: text

   angle = atan((COR_top − COR_bottom) / (0.8 × image height))

The two slices are 0.8 × height apart. Needs a valid seed COR and the AI
model paths.

Fix COR Outliers
----------------

Runs that use AI Reco (or a mix of manual + AI) occasionally produce a
spurious COR for a single file — or leave some files with no COR at
all. The **Fix COR Outliers** button handles both cases.

.. figure:: /_static/screenshots/batch_tab_fix_cor_settings.png
   :alt: Max COR delta spinbox and Fix COR Outliers button
   :align: center

Group rows by **filename series** (``^(.*?)[._-]*(\d+)$`` on the
filename stem — so ``sample_001.h5``, ``sample_002.h5``, … all share
the ``sample`` series). For each series, two passes:

1. **Outlier replacement** — compute the series median and MAD. Flag
   any COR deviating by more than
   ``min(max_delta, max(10, 5·MAD))``. Replace each flagged COR with
   the average of its two nearest non-flagged neighbours by index in
   the same series. ``max_delta`` is the *Max COR delta* spinbox
   (default **50 px**).
2. **Missing-COR fill** — any selected row still empty is filled with
   the **mean** of all CORs in its series across the **whole table**
   (not just the selected rows). If the series has no donors, the row
   is left empty and reported.

.. figure:: /_static/screenshots/batch_tab_fix_cor_outliers.png
   :alt: Fix COR Outliers confirmation dialog
   :align: center

Headless use
------------

The same search is available without the GUI through ``tomogui-cli``
(``ai-cor``, ``ai-full``, ``batch``). A FULL search there needs both
``--model`` (FINE) and ``--bin-model`` (FULL). See :doc:`cli`.
