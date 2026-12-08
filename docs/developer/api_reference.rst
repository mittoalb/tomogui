API Reference
=============

Hand-curated summary of the most relevant classes and entry points.
For the full surface, use ``pydoc tomogui``.

Entry points
------------

``tomogui`` (console script)
   Launches the GUI. Equivalent to ``python -m tomogui``.

``tomogui-cli`` (console script)
   Headless driver: ``status``, ``try``, ``full``, ``ai-cor``,
   ``ai-full``, ``batch``, ``cor``, ``view``, ``tomolog``. See
   :doc:`/user_guide/cli`.

Main classes
------------

``tomogui.TomoGUI``
   Main PyQt5 window. Assembles tabs, owns the batch queue, dispatches
   subprocesses, and holds all per-dataset state.

``tomogui.ThemeManager``
   Light / Dark theme engine.

``tomogui.headless.Session``
   Settings for headless runs: ``data_folder``, ``model_path`` (FINE
   model), ``bin_model_path`` (FULL model, needed for
   ``ai_search_method='full'``), ``recon_way``, ``ai_search_method``,
   ``gpu``, ``extra_args``.

Headless functions (``tomogui.headless``)
-----------------------------------------

``build_try_cmd`` / ``build_full_cmd`` / ``build_ai_try_cmd``
   Return the TomoCuPy command as a list. ``build_ai_try_cmd`` adds the AI
   flags, the FULL-search bin defaults and, under ``recon_steps``,
   ``--bin-infer-cache-preprocessed``.

``run_try`` / ``run_full`` / ``run_ai_cor`` / ``run_ai_full`` / ``run_batch``
   Run the commands with the right environment (``CUDA_VISIBLE_DEVICES``,
   ``HDF5_USE_FILE_LOCKING=FALSE``). ``run_ai_cor`` returns
   ``(exit_code, cor)`` and saves the COR to ``rot_cen.json``.

``read_ai_cor(data_folder, proj_file)``
   Mean of the candidates in ``try_center/<dataset>/center_of_rotation.txt``.

``detect_blocked_views(proj_file, threshold=0.2)`` / ``format_blocked_views(ranges)``
   Find noise-only projections and format them as a ``--blocked-views``
   value.

``get_cor`` / ``set_cor`` / ``load_cor_data``
   ``rot_cen.json`` access.

Internal helpers (TomoGUI methods)
----------------------------------

``_try_cmd_from_gui(proj_file, cor)``
   Try command built from the parameter tabs (``cor=None`` → auto).

``_apply_ai_cor(cmd, ai_search_method=None)``
   Append the AI COR flags last, stripping stale copies first.

``_inject_recon_folder(cmd, proj_file)`` / ``_inject_blocked_views(cmd)``
   Per-dataset ``--out-path-name`` and ``--blocked-views``.

``_run_batch_with_queue(files, recon_type, num_gpus, machine)``
   Unified GPU-queue dispatcher. ``recon_type`` ∈
   {``'try'``, ``'full'``, ``'infer'``}.

``_start_batch_job_async(file_info, recon_type, gpu_id, machine)``
   Builds and starts the ``QProcess`` for one job; ``'infer'`` runs try +
   AI COR in one TomoCuPy call.

``_batch_run_ai_selected()``
   Orchestrates Batch AI Reco (A try, B try + AI COR, C full, D optional
   TomoLog upload).

``_read_ai_cor_from_try_dir(proj_file)``
   Mean of the tied candidates in ``center_of_rotation.txt``.

``_run_tomolog_for_file(filepath)``
   Runs ``tomolog`` synchronously for one file using the TomoLog-panel
   settings.

``_fix_cor_outliers(abs_thresh=10.0, mad_k=5.0, max_thresh=None)``
   Fix COR Outliers + missing-value fill (see :doc:`architecture`).

``_resolve_full_recon(data_folder, proj_name)``
   Locate the full reconstruction: ``kind`` is ``'h5'``, ``'tiff'``,
   ``'zarr'`` or ``None``.

``_find_row_by_filename(name)`` / ``_find_row_by_filepath(path)``
   Row lookup, consulting ``self.batch_file_main_list`` first.
