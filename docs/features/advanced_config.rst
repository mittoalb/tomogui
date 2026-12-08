Advanced Configuration
======================

The Advanced Config tab lets you run TomoCuPy from a configuration file
instead of the parameter tabs.

.. figure:: /_static/screenshots/advanced_config_tab.png
   :alt: Advanced Config tab
   :align: center

Controls
--------

**Enable config**
   When ticked, Try, Full, AI Reco and the batch runs pass the text of
   the matching editor to TomoCuPy as ``--config`` (written to a
   temporary ``temp_*.conf`` in the data folder). Only the reconstruction
   type, file name and COR come from the GUI; the parameter tabs are
   ignored. AI Reco still adds its AI COR flags.

**Try / Full config editors**
   Two text editors, one for Try and one for Full, holding TomoCuPy
   config-file text (``[section]`` headers and ``name = value`` lines, as
   written by ``tomocupy init``).

**Load Config / Save Config**
   Load a config file into, or save it from, the editor you last clicked
   (Try by default).

**Save Params**
   Store the current tab values for the highlighted dataset in
   ``recon_params.json`` (see :doc:`reconstruction_params`).

Where the other settings live
-----------------------------

Settings that older versions kept on this tab are now elsewhere:

- **Batch machine, GPUs, min VRAM, Terminal** — the Batch controls on the
  Main tab. Remote hosts (user, host, conda env) are set with the ⚙
  button next to the machine box. See :doc:`/advanced/gpu_management` and
  :doc:`/advanced/ssh_setup`.
- **AI model paths** — the AI COR tab. See :doc:`/user_guide/ai_reco`.

See the TomoCuPy documentation for the full config file reference.
