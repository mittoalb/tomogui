SSH Setup for Remote Machines
=============================

TomoGUI can dispatch batch jobs to a remote reconstruction host over
SSH. This page covers **what TomoGUI needs**. For general SSH setup
(key generation, ``authorized_keys``, NFS, firewall) refer to the
standard SSH / system documentation — the items below are specific to
getting TomoGUI's batch queue to work.

Requirements
------------

On the remote host:

- passwordless SSH login from the TomoGUI host (``ssh <host>`` must
  return a shell without prompting)
- a conda env with ``tomocupy`` (and PyTorch, for AI Reco)
- for AI Reco: the FINE / FULL model checkpoints reachable at the same
  absolute paths as on the AI COR tab
- access to the same data folder as the TomoGUI host (typically via
  NFS) so ``--file-name /data/...`` resolves to the same file

A quick sanity check from the TomoGUI host::

   ssh <host> 'bash -l -c "source ~/.bashrc && conda activate <env> && which tomocupy"'

If this fails, TomoGUI batch jobs will not work on that host.

Configuring TomoGUI
-------------------

Click the **⚙** button next to the *Machine* box in the Batch controls.
For each machine set:

- **User** and **Host** — the SSH target (``user@host``)
- **Env** — the conda env to activate on the host (default
  ``tomoguiAI``)

Then pick the machine in the *Machine* box and set **GPUs** to the number
of GPUs to use on it. Each job runs as::

   ssh -tt user@host "bash -l -c 'source ~/.bashrc && conda activate <env> && \
       export HDF5_USE_FILE_LOCKING=FALSE CUDA_VISIBLE_DEVICES=<gpu> && tomocupy …'"

- Each job gets its own GPU slot (``CUDA_VISIBLE_DEVICES=0 … N-1``) and the
  NFS-safe HDF5 setting on the remote host.
- ``-tt`` gives the remote command a terminal, so **Stop** / **Abort** also
  ends tomocupy on the remote host.
- Auto nsino and Auto rows are computed by TomoGUI before the job is sent,
  so the remote env only needs TomoCuPy. Its TomoCuPy version is what runs:
  the default ``tomoguiAI`` env must accept the options TomoGUI sends.
- Every reconstruction goes to the selected machine: batch actions and the
  single-file Try, Full, AI Reco and CamRot (with the Try / Full GPU box as
  the GPU). The log shows ``→ running on <machine>, GPU <n>`` and batch rows
  show ``Running on <machine> GPU <n>``.
- One batch queue runs on one machine. While it runs, batch jobs for another
  machine are refused (wait or Stop first); jobs for the same machine are
  added to the queue.

Tick **Terminal** to open each remote job in its own ``xterm``.

Non-interactive shell env
-------------------------

TomoGUI sources ``~/.bashrc`` and activates the configured env itself,
so ``conda`` must be initialised in the remote ``~/.bashrc`` (``conda
init bash``). If ``tomocupy`` is still not found, make sure nothing in
``~/.bashrc`` returns early for non-interactive shells before the conda
block.

Minimal fix in ``~/.bashrc`` on the remote host::

   # Activate the correct env even for non-interactive ssh commands
   export PATH=/path/to/conda/envs/tomocupy/bin:$PATH

Or more explicitly, with conda::

   source /path/to/conda/etc/profile.d/conda.sh
   conda activate tomocupy

Verify::

   ssh <host> 'echo $PATH; which tomocupy'

Shared storage
--------------

Paths sent by TomoGUI are literal strings. ``/data/foo.h5`` on the
TomoGUI host must refer to the same bytes as ``/data/foo.h5`` on the
remote host. Mismatched mount points are the most common cause of
"file not found" failures in batch runs.

Troubleshooting
---------------

``Command not found`` on remote
   Non-interactive shell misses your conda activation. See the env
   section above.

``File not found`` on remote
   Different mount points; check ``ls <path>`` both locally and on the
   remote host.

Jobs stuck in "Queued"
   The first SSH connection hung. Try ``ssh <host> 'hostname'`` from
   a shell. If that also hangs, the SSH layer itself is broken —
   fix that before touching TomoGUI.

CUDA_VISIBLE_DEVICES ignored
   If you export ``CUDA_VISIBLE_DEVICES`` in the remote's
   ``~/.bashrc``, it will cap what TomoGUI's per-GPU workers can see.
   Remove it.

For additional help: ``man ssh`` / ``man ssh_config``, and check
``/var/log/auth.log`` on the remote host.
