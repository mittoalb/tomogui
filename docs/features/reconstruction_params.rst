Reconstruction Parameters
=========================

The parameter tabs map one-to-one onto TomoCuPy command-line flags.
Every row has an include checkbox: an unticked row is **not sent**, so
TomoCuPy uses its own default. Tick a row to send its value. This page
lists what each tab holds; see the TomoCuPy documentation
(``tomocupy recon -h`` / ``tomocupy recon_steps -h``, or the *help* button)
for the full meaning of each flag.

.. important::

   TomoCuPy silently ignores flags that the chosen subcommand does not use.
   ``recon`` forces phase retrieval, projection rotation and laminography
   off, and ignores ``--pre-processing``. Use ``recon_steps`` for those —
   TomoGUI logs a warning when a ``recon`` command carries them.

Reconstruction tab
------------------

- ``--binning`` (0–3, 2\ :sup:`n` downsampling), ``--file-type``
  (``standard`` / ``double_fov``)
- ``--reconstruction-algorithm`` — ``fourierrec`` (default) or ``linerec``
- ``--fbp-filter`` — ``none``, ``ramp``, ``shepp``, ``hann``, ``hamming``,
  ``parzen`` (default), ``cosine``, ``cosine2``
- ``--nsino`` — slice position for Try, as a fraction of the height
  (default ``0.5``)
- ``--center-search-width`` / ``--center-search-step`` — Try COR grid
  (also the fine stage of AI COR)
- ``--rotation-axis-method`` — ``sift``, ``vo`` or ``entropy`` for the
  classical *auto* COR (AI COR sets ``ai`` itself), with
  ``--rotation-axis-pairs``, ``--rotation-axis-sift-threshold``,
  ``--rotation-axis-entropy-mask``, ``--find-center-start-row`` /
  ``--find-center-end-row``
- ``--dezinger`` / ``--dezinger-threshold``, ``--bright-ratio``,
  ``--minus-log``, ``--flat-linear``
- ``--pre-processing`` (``recon_steps`` only)
- ``--save-test-results`` — write the AI search scores to
  ``test_results.json``

Hardening tab
-------------

Beam-hardening correction (``--beam-hardening-method standard``) with
source, scintillator, sample and up to three filter definitions. The
*Check all* button ticks every row. The GUI's storage-ring defaults
(6.0 GeV / 0.653 T) differ from TomoCuPy's own (7.0 GeV / 0.599 T).

Phase tab
---------

``recon_steps`` only.

- ``--retrieve-phase-method`` — ``none``, ``paganin``, ``Gpaganin``,
  ``FourierFilter``, ``farago``
- ``--energy`` (keV, default 20), ``--pixel-size`` (µm),
  ``--propagation-distance`` (mm)
- ``--retrieve-phase-alpha``, ``--retrieve-phase-delta-beta``,
  ``--retrieve-phase-W``, ``--retrieve-phase-pad``
- ``--FFratio``, ``--FFdim``, ``--FFlog``, ``--FFpad`` for
  ``FourierFilter``

The *Phase* preset ticks the main rows and switches both Try and Full
to ``recon_steps``.

Rings tab
---------

- ``--remove-stripe-method`` — ``none``, ``fw``, ``ti``, ``vo-all``
- ``fw``: ``--fw-filter``, ``--fw-level``, ``--fw-sigma``. Padding is
  always on in TomoCuPy, so there is no ``--fw-pad`` row.
- ``ti``: ``--ti-beta``, ``--ti-mask``
- ``vo-all``: ``--vo-all-snr``, ``--vo-all-la-size``, ``--vo-all-sm-size``,
  ``--vo-all-dim`` (1 or 2; the GUI omits the flag at 1 so TomoCuPy's
  own default applies)

Geometry tab
------------

- ``--blocked-views`` — angle ranges (radians) to exclude, e.g.
  ``[[0,1.2],[3,3.14]]``. Filled automatically by **Blocked Views**
  detection (see :doc:`main_tab`).
- ``--rotate-proj-angle`` / ``--rotate-proj-order`` (``recon_steps`` only)
- ``--lamino-angle`` and the lamino search rows (``recon_steps`` only).
  The *Laminography* preset switches Try and Full to ``recon_steps``.

Data tab
--------

- ``--dark-file-name`` / ``--flat-file-name``
- ``--out-path-name`` — normally left empty: TomoGUI sets it from the
  Recon Folder bar for every run
- ``--save-format`` — ``h5`` (default, one self-contained
  ``<dataset>_rec.h5``), ``h5links`` (virtual dataset over a ``_parts/``
  folder), ``h5sino``, ``tiff``, ``zarr``. Saved parameters that still say
  ``h5nolinks`` (the old name of ``h5``) load as ``h5``. The viewer
  displays ``h5`` and ``tiff``; ``zarr`` is detected but not shown.
- ``--zarr-compression`` / ``--zarr-chunk`` for ``zarr``
- ``--config-update``, ``--logs-home``, ``--verbose``

Performance tab
---------------

``--clear-folder``, ``--dtype`` (``float32`` / ``float16``),
``--start-row`` / ``--end-row``, ``--start-column`` / ``--end-column``,
``--start-proj`` / ``--end-proj``, ``--nsino-per-chunk``,
``--nproj-per-chunk``, ``--max-read-threads``, ``--max-write-threads``.

AI COR tab
----------

Model paths and the ``--infer-*`` / ``--bin-infer-*`` settings for the AI
COR search. See :doc:`/user_guide/ai_reco`.

Per-dataset persistence
-----------------------

Running Try / Full / AI Reco, switching to another row, or clicking
*Save Params* on the Advanced Config tab stores every tab's values and
include state for that file in ``recon_params.json`` in the data folder
(keyed by full path). Selecting the file later restores them. The Main
tab's *Save params* / *Load params* buttons write and read a standalone
``tomocupy_reconparams_<timestamp>.json`` instead.

See :doc:`/user_guide/reconstruction` for the end-to-end workflow.
