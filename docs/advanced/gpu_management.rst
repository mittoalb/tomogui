GPU Management
==============

TomoGUI runs every reconstruction and AI COR search as a TomoCuPy
subprocess pinned to a GPU with ``CUDA_VISIBLE_DEVICES``.

Single-file mode
----------------

The Try and Full rows on the Main tab each have a **GPU** box with the
CUDA device index (on the machine selected in the Batch controls). Try and AI Reco use the Try GPU; Full uses the Full
GPU. CamRot does not set ``CUDA_VISIBLE_DEVICES`` and runs on whatever
GPU TomoCuPy picks by default.

Batch mode (unified queue)
--------------------------

The Batch controls on the Main tab set how batch jobs are dispatched:

**Machine**
   ``Local`` or a remote host defined with the ⚙ button (see
   :doc:`ssh_setup`).

**GPUs**
   Number of GPU slots on that machine (GPU indices ``0 … N-1``).
   *Batch Try*, *Batch Full* and Phases A–C of *Batch AI Reco* all share
   one dispatcher (``_run_batch_with_queue``):

   - when a slot is free and the queue is non-empty, one TomoCuPy job is
     started for the next file, pinned to that slot's GPU;
   - when it exits, the slot returns to the pool and the next file starts.

   A stuck file only blocks its own slot.

**min VRAM**
   Free GPU memory (MiB, default 8000) required before a job is started.
   TomoGUI checks once with ``nvidia-smi`` right before launch and skips
   the job, with a log message, if the GPU has less free. ``0`` disables
   the check; if ``nvidia-smi`` cannot be queried, the job runs.

**Terminal**
   For remote machines, open each job in its own ``xterm``.

**Show Queue** opens a window listing queued and running jobs.

Subprocesses
~~~~~~~~~~~~

Every job is a single TomoCuPy call:

- **Try / Full** — ``tomocupy <recon|recon_steps> --reconstruction-type
  try|full --file-name <file> --rotation-axis <cor> …``
- **AI COR** — the same try command plus ``--rotation-axis-method ai``
  and the AI COR tab flags; the result is read from
  ``try_center/<dataset>/center_of_rotation.txt``.

Each command is logged as ``[cmd/<file>] …`` before it starts, and
TomoCuPy's output is mirrored to the terminal that launched TomoGUI.

Memory and concurrency
----------------------

Each ``recon_steps`` job (including every stage of an AI search on
``recon_steps``) holds the whole dataset in host RAM as float32 — about
twice its size on disk. Several such jobs at once can exhaust RAM and
slow every job on the machine by an order of magnitude. On large
datasets, keep **GPUs** at the number of jobs the machine can hold in
memory, and prefer ``recon`` for Try / AI Reco (see
:doc:`/user_guide/ai_reco`).

Monitoring
----------

Use ``nvidia-smi`` on the reconstruction host to confirm the requested
GPUs are busy. If only one GPU shows activity, check:

- **GPUs** in the Batch controls is > 1
- ``nvidia-smi`` lists every GPU (driver issue otherwise)
- no ``CUDA_VISIBLE_DEVICES`` is set in the shell that launched
  TomoGUI — it caps what child processes can see.
