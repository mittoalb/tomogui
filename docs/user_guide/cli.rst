Command-line interface
======================

``tomogui-cli`` runs the same reconstructions as the GUI without a
display — for scripts, remote shells and automation. It is built on
``tomogui.headless``, which can also be imported from Python.

Every subcommand exits non-zero on failure. ``--json`` on the read-style
commands prints machine-readable output.

.. code-block:: bash

   tomogui-cli --help
   tomogui-cli <command> --help

Commands
--------

``status <data_folder>``
   List the ``.h5`` files with their try / full reconstruction status and
   COR.

``try <file> --cor <value> | --auto``
   Try reconstruction at a fixed COR, or with TomoCuPy's auto-centre.

``full <file> [--cor <value>]``
   Full reconstruction. Without ``--cor`` it uses the file's entry in
   ``rot_cen.json``.

``ai-cor <file> --model <FINE.pt> [--seed <cor>]``
   Try + AI COR search; prints the COR and saves it to ``rot_cen.json``.
   The seed defaults to the ``rot_cen.json`` entry, then to half the
   image width.

``ai-full <file> --model <FINE.pt> [--seed <cor>]``
   AI COR search followed by a Full reconstruction with that COR.

``batch [--data-folder DIR | --file F … | --files-from LIST] --phases ai,full``
   Run phases (``try``, ``ai``, ``full``, ``tomolog``) on many files, one
   after the other. ``--skip-manual-ai`` skips the AI phase for files that
   already have a COR.

``cor get <file>`` / ``cor set <file> <cor>`` / ``cor list --data-folder DIR``
   Read and write ``rot_cen.json``.

``view <target>``
   Show slices of a reconstruction (H5 or TIFF stack): ``--slice`` /
   ``--slices`` with ``--out`` to save PNGs, ``--info`` / ``--stats`` for
   metadata and statistics, ``--interactive`` for the viewer window.

``crop <targets…>``
   Crop the empty volume around the sample in full reconstructions, in
   place (see :ref:`auto-crop`). Targets can be full-recon ``.h5`` files
   or TIFF folders, projection ``.h5`` files (their full reconstruction
   is used) or a data folder. ``--dry-run`` only reports the boxes,
   ``--png DIR`` saves a preview of each, ``--threshold`` / ``--margin``
   tune detection, ``--yes`` crops without asking per file.

``autorows [--margin N] [--dry-run] -- tomocupy recon --reconstruction-type full …``
   Run a full reconstruction on the sample rows only, found from the first
   projection, with ``--start-row`` / ``--end-row`` (see :ref:`auto-rows`).
   ``--dry-run`` only reports the rows.

``tomolog <file>``
   Upload a reconstruction to TomoLog (``--beamline``, ``--cloud``,
   ``--auto-contrast``, …).

Common options
--------------

For ``try``, ``full``, ``ai-cor``, ``ai-full`` and ``batch``:

``--gpu N``
   ``CUDA_VISIBLE_DEVICES`` for the TomoCuPy process.

``--recon-way recon|recon_steps``
   TomoCuPy subcommand (default ``recon``).

``--extra "<flags>"``
   Extra TomoCuPy flags, shell-quoted, e.g.
   ``--extra "--binning 1 --remove-stripe-method fw"``.

``--data-folder DIR``
   Data folder, if it is not the parent of the file.

``--quiet``
   Capture TomoCuPy's output instead of forwarding it.

AI options
----------

``--model PATH``
   FINE model weights, sent as ``--infer-model-path``. Required for AI
   commands.

``--bin-model PATH``
   FULL model weights, sent as ``--bin-infer-model-path``. Required with
   ``--ai-search-method full``. The FINE and FULL checkpoints have
   different architectures; do not pass the same file to both.

``--ai-search-method fine|full``
   Search method (default ``fine``). ``full`` uses the same relative bin
   defaults as the GUI (``0.05,0.0125`` / ``20,4``) unless ``--extra`` sets
   ``--bin-infer-bin-sizes``, and adds ``--bin-infer-cache-preprocessed``
   under ``--recon-way recon_steps``.

Examples
--------

.. code-block:: bash

   # Status of a folder, as JSON
   tomogui-cli status /data/session --json

   # Try at a fixed COR on GPU 1
   tomogui-cli try /data/session/scan0001.h5 --cor 1024.5 --gpu 1

   # Full-range AI COR search, then Full
   tomogui-cli ai-full /data/session/scan0001.h5 --gpu 0 \
       --ai-search-method full --model /path/fine_v2.pt --bin-model /path/epoch_26.pt

   # Preview crop boxes for every full reconstruction of a folder, then crop
   tomogui-cli crop /data/session --dry-run --png /tmp/crop_previews
   tomogui-cli crop /data/session --yes

   # Batch: AI then Full on every file in a folder
   tomogui-cli batch --data-folder /data/session --phases ai,full \
       --model /path/fine_v2.pt --gpu 2

Outputs go to TomoCuPy's default location, ``<data folder>_rec``.
