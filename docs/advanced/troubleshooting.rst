Troubleshooting
===============

Common symptoms and fixes. See also :doc:`../user_guide/installation`,
:doc:`../features/batch_tab`, and :doc:`cor_management`.

GUI / launch
------------

``ModuleNotFoundError: No module named 'tomogui'``
   The editable install did not register, or a stale site-packages
   copy is shadowing it. From the repo root:

   .. code-block:: bash

      pip uninstall tomogui -y
      rm -rf $(python -c "import site; print(site.getsitepackages()[0])")/tomogui*
      pip install -e . --config-settings editable_mode=compat

``Qt platform plugin could not be initialized``
   .. code-block:: bash

      export QT_QPA_PLATFORM_PLUGIN_PATH=""
      export QT_QPA_PLATFORM=xcb       # or wayland / offscreen

Changes to source do not take effect
   Check that the running ``tomogui`` is from the tree you edited. On
   shared beamline accounts, multiple clones often exist:

   .. code-block:: bash

      python -c "import tomogui, inspect; print(inspect.getfile(tomogui))"

``pip install .`` says "File 'setup.py' not found"
   An old pip (Python 2.7) runs instead of the conda env's pip, usually because an
   old Python directory is ahead of the env in ``PATH``. TomoGUI builds from
   ``pyproject.toml`` and needs no ``setup.py``. Check and work around:

   .. code-block:: bash

      which python; python -m pip --version
      $CONDA_PREFIX/bin/python -m pip install --no-deps .

   Remove the old Python directory from ``PATH`` in the shell start-up files
   (``~/.cshrc``, ``~/.bashrc``) and log out of the desktop once.

Reconstruction
--------------

Try works, Full OOMs
   Decrease ``--nsino-per-chunk`` on the Performance tab, or increase
   ``--binning`` on the Reconstruction tab.

"Invalid COR" in batch mode
   The row's COR is empty and the top-bar fallback is also empty /
   invalid. Fix the row, set the top-bar, or use Fix COR Outliers to
   fill missing CORs from the series mean.

No COR after AI Reco
   Check:

   - both model paths on the AI COR tab exist on the reconstruction host
     (a FULL search needs FINE **and** FULL; they are different files)
   - the ``[cmd/<file>]`` / ``start:`` line in the log contains
     ``--rotation-axis-method ai``
   - TomoCuPy's output in the launching terminal or in
     ``~/logs/tomocupy*.log``

   If ``center_of_rotation.txt`` exists but the GUI isn't picking it
   up, verify read permissions on the ``try_center/`` folder.

Settings have no effect
   TomoCuPy ignores flags the subcommand does not use, without an error.
   ``recon`` drops phase retrieval, ``--rotate-proj-angle``, laminography
   and ``--pre-processing`` — switch the recon way to ``recon_steps`` (the
   log warns when this happens). Also check that the row's include
   checkbox is ticked: unticked rows are not sent.

AI Reco
-------

FULL AI search takes many minutes
   Look at the per-stage timestamps in ``~/logs/tomocupy*.log``
   (``Level 1``, ``Level 2``, fine stage). Common causes:

   - ``recon_steps``: every stage reads and preprocesses the whole
     dataset. Use ``recon`` unless you need phase retrieval; under
     ``recon_steps`` TomoGUI already adds
     ``--bin-infer-cache-preprocessed`` so this happens once.
   - Several jobs at once: each ``recon_steps`` job holds the dataset in
     RAM as float32 (about twice its size on disk). Overlapping jobs on a
     large dataset can slow each other down by 10× or more. Run fewer at a
     time.
   - Model inference itself takes about 1 s per level-1 bin and 0.1 s per
     fine candidate on a Quadro RTX 8000, i.e. about 30 s per search.

Only one GPU in use during batch
   - **GPUs** in the Batch controls must be > 1
   - all GPUs must be visible to ``nvidia-smi``
   - ``CUDA_VISIBLE_DEVICES`` must not be pre-set in the parent shell

Job skipped with "only N MiB free"
   The GPU had less free memory than **min VRAM** in the Batch controls.
   Wait for other jobs, pick another GPU, or lower the threshold (``0``
   disables the check).

AI search crashes in the coarse stage
   The FINE checkpoint was given as the FULL model, or vice versa. They
   have different architectures; see ``src/tomogui/AImodels/README.txt``.

TomoLog
-------

Flat or saturated PDFs
   Leave Min / Max blank on the TomoLog panel → 5 – 95 % percentile
   auto-contrast per file.

Phase D upload skipped
   Tick the **TomoLog** phase checkbox next to *Batch AI Reco* before
   starting. Files whose Full failed are skipped automatically.
