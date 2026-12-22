"""TomoCuPy command lines adapted for tomograd's ``tomograd-tomocupy``.

TomoGUI builds the same TomoCuPy command line for both backends. This module
holds the (Qt-free) translation for backend ``tomograd-tomocupy`` and the
notes shown in the GUI log when an option is approximated or ignored there:

* :func:`adapt_cmd` - the command line for a backend: tomograd-only flags
  (``--double-fov-mode``, ``--export-config``) are removed for TomoCuPy; for
  tomograd the save format names of current TomoCuPy (``h5`` = one file,
  ``h5links`` = virtual dataset) are mapped to TomoCuPy 1.0.4's, which
  ``tomograd-tomocupy`` implements (``h5nolinks`` / ``h5``), and TomoGUI's
  bookkeeping flags tomograd has no use for are dropped.
* :func:`compat_notes` - one message per option that tomograd maps
  approximately or ignores, using the CLI's own tables
  (``tomograd.compat.tomocupy_cli``) when tomograd is importable here, else a
  copy of them.
* :func:`double_fov_args` / :func:`export_config_cmd` - the arguments of the
  two tomograd-only extensions.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

TOMOGRAD_TOMOCUPY = "tomograd-tomocupy"

#: flags understood only by tomograd-tomocupy: never passed to TomoCuPy
TOMOGRAD_ONLY_FLAGS = ("--double-fov-mode", "--export-config")
#: --double-fov-mode values (auto: fold for a full uniform 360 deg scan, else pad)
DOUBLE_FOV_MODES = ("auto", "fold", "pad")
#: GUI choices of the tomograd double-FOV box ("off" = --file-type standard)
DOUBLE_FOV_CHOICES = ("off",) + DOUBLE_FOV_MODES

DOUBLE_FOV_NOTES = {
    "auto": "double FOV (360 deg, axis near the edge): tomograd folds the opposite views when they cover a full "
            "uniform 360 deg (half the views, faster), else pads like TomoCuPy (pad360)",
    "fold": "double FOV fold: tomograd interpolates the opposite view of each angle (half the views, faster; "
            "matches TomoCuPy's pad360 to ~1.4 %), same output grid and orientation as TomoCuPy",
    "pad": "double FOV pad: TomoCuPy's pad360 (taper + zero padding to twice the width), same output as TomoCuPy",
}

# save formats: TomoGUI uses current TomoCuPy's names, tomograd-tomocupy TomoCuPy 1.0.4's
SAVE_FORMAT_TO_TOMOGRAD = {"h5": "h5nolinks", "h5links": "h5"}
#: TomoCuPy's default when the Data tab's --save-format row is unticked (one HDF5 file)
DEFAULT_SAVE_FORMAT_TOMOGRAD = "h5nolinks"

#: TomoGUI bookkeeping flags of the TomoCuPy fork that tomograd does not use (dropped silently)
DROPPED_FOR_TOMOGRAD = ("--save-test-results", "--bin-infer-cache-preprocessed")
#: flags without a value among those TomoGUI can emit
_STORE_TRUE = {"--save-test-results", "--bin-infer-cache-preprocessed", "--verbose", "--config-update",
               "--read-pixel-size", "--read-scintillator", "--fw-pad"}

# ---- copy of tomograd.compat.tomocupy_cli's tables (used when tomograd is not importable here)
_SUPPORTED = {
    "config", "logs-home", "verbose", "file-name", "flat-file-name", "dark-file-name", "out-path-name", "file-type",
    "binning", "blocked-views", "remove-stripe-method", "vo-all-sm-size", "retrieve-phase-method", "energy",
    "propagation-distance", "retrieve-phase-alpha", "retrieve-phase-delta-beta", "pixel-size",
    "reconstruction-type", "reconstruction-algorithm", "pre-processing", "rotation-axis", "center-search-width",
    "center-search-step", "nsino", "nsino-per-chunk", "start-row", "end-row", "start-column", "end-column",
    "start-proj", "end-proj", "rotation-axis-auto", "rotation-axis-method", "find-center-start-row",
    "find-center-end-row", "dtype", "save-format", "clear-folder", "fbp-filter", "dezinger", "dezinger-threshold",
    "minus-log", "flat-linear", "bright-ratio", "lamino-angle", "rotate-proj-angle",
}
_NO_EFFECT = {
    "config-update", "nproj-per-chunk", "max-read-threads", "max-write-threads", "rotation-axis-pairs",
    "rotation-axis-sift-threshold", "lamino-search-width", "lamino-search-step", "lamino-start-row",
    "lamino-end-row", "fw-filter", "fw-level", "fw-pad", "fw-sigma", "vo-all-snr", "vo-all-la-size", "vo-all-dim",
    "ti-beta", "ti-mask", "retrieve-phase-pad", "rotate-proj-order", "retrieve-phase-W",
    "FFratio", "FFdim", "FFlog", "FFpad",
    "source-distance", "read-scintillator", "read-pixel-size", "scintillator-material", "scintillator-thickness",
    "scintillator-density", "sample-material", "sample-density", "filter-1-auto", "filter-1-material",
    "filter-1-thickness", "filter-1-density", "filter-2-auto", "filter-2-material", "filter-2-thickness",
    "filter-2-density", "filter-3-auto", "filter-3-material", "filter-3-thickness", "filter-3-density",
    "calculate-source", "e-storage-ring", "b-storage-ring", "minimum-E", "maximum-E", "step-E", "maximum-psi-urad",
}
_OTHER_KNOWN = {"beam-hardening-method": "none"}      # TomoCuPy 1.0.4 flags tomograd ignores (warning if set)
_FORK_FLAGS = {"ai-search-method"}
_APPROX = {
    "fw": "Fourier-wavelet stripe removal is not available; using tomograd 'mean' stripe removal",
    "ti": "Titarenko stripe removal is not available; using tomograd 'mean' stripe removal",
    "vo-all": "Vo 'all stripe' removal approximated by tomograd 'sort' (Vo algorithm 3, size = --vo-all-sm-size)",
    "ai": "the TomoCuPy AI centre finder (DINOv2 model) is not available; the centre is chosen from the try "
          "slices with tomograd's sharpness (histogram-entropy) metric",
    "sift": "SIFT/Vo centre search is not available; using tomograd phase correlation of the 0/180 deg projections",
    "none-filter": "--fbp-filter none (unfiltered backprojection) is not available; using the ramp filter",
    "float16": "--dtype float16: written as float16 output (output.dtype); tomograd computes flat/dark, -log and "
               "the reconstruction in fp32 (no power-of-2 cropping)",
    "dezinger": "--dezinger maps to tomograd outlier removal (2D median of size --dezinger over detector rows x "
                "columns, |deviation| > --dezinger-threshold, flats/darks not filtered)",
}
#: phase retrieval methods tomograd-tomocupy implements (others: no phase retrieval)
_PHASE_OK = {"none", "paganin", "Gpaganin"}


def cli_tables() -> dict:
    """The flag tables of ``tomograd.compat.tomocupy_cli`` (the CLI's own semantics) or the copy above."""
    try:
        from tomograd.compat import tomocupy_cli as T
        defaults = {n: d for n, (d, _k) in T.FLAGS.items()}
        return {"supported": set(T.SUPPORTED), "no_effect": set(T.NO_EFFECT), "defaults": defaults,
                "fork": set(getattr(T, "FORK_FLAGS", _FORK_FLAGS)), "approx": dict(T.APPROXIMATIONS),
                "source": "tomograd"}
    except Exception:  # noqa: BLE001 - tomograd not in this env (it may live in its own conda env)
        defaults = {n: None for n in _SUPPORTED | _NO_EFFECT}
        defaults.update(_OTHER_KNOWN)
        return {"supported": set(_SUPPORTED), "no_effect": set(_NO_EFFECT), "defaults": defaults,
                "fork": set(_FORK_FLAGS), "approx": dict(_APPROX), "source": "copy"}


# --------------------------------------------------------------------------- command-line helpers
def _is_recon_exe(tok) -> bool:
    import os
    base = os.path.basename(str(tok))
    if base.lower().endswith(".exe"):
        base = base[:-4]
    return base in ("tomocupy", "tomograd-tomocupy", "tomogui-tomograd")


def _start(cmd: Sequence[str]) -> int:
    """Index of the first flag after ``<exe> <subcommand>`` (0 when there is no recon executable)."""
    for i, t in enumerate(cmd):
        if _is_recon_exe(t):
            return min(i + 2, len(cmd))
    return 0


def parse_flags(cmd: Sequence[str]) -> dict:
    """``{"--flag": value}`` (last occurrence wins, like argparse; ``True`` for flags without a value)."""
    out: dict = {}
    toks = [str(t) for t in cmd[_start(cmd):]]
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("--"):
            if "=" in t:
                k, v = t.split("=", 1)
                out[k] = v
            elif t not in _STORE_TRUE and i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                out[t] = toks[i + 1]
                i += 1
            else:
                out[t] = True
        i += 1
    return out


def strip_flags(cmd: Sequence[str], flags: Sequence[str]) -> List[str]:
    """``cmd`` without every occurrence of ``flags`` (and their values)."""
    flags = set(flags)
    out: List[str] = []
    skip = False
    for t in cmd:
        t = str(t) if not isinstance(t, str) else t
        if skip:
            skip = False
            if not t.startswith("--"):
                continue
        if t.split("=", 1)[0] in flags and t.startswith("--"):
            skip = "=" not in t and t not in _STORE_TRUE
            continue
        out.append(t)
    return out


def set_flag(cmd: Sequence[str], flag: str, value: str) -> List[str]:
    return strip_flags(cmd, [flag]) + [flag, str(value)]


def exe_name(cmd: Sequence[str]) -> Optional[str]:
    import os
    for t in cmd:
        if _is_recon_exe(t):
            b = os.path.basename(str(t))
            return b[:-4] if b.lower().endswith(".exe") else b
    return None


# --------------------------------------------------------------------------- per-backend translation
def double_fov_args(choice: str) -> List[str]:
    """Flags of the tomograd double-FOV choice: ``off`` -> none, else ``--file-type double_fov --double-fov-mode X``."""
    choice = (choice or "off").strip().lower()
    if choice == "off":
        return []
    if choice not in DOUBLE_FOV_MODES:
        raise ValueError(f"double FOV mode {choice!r}: choose {' | '.join(DOUBLE_FOV_CHOICES)}")
    return ["--file-type", "double_fov", "--double-fov-mode", choice]


def adapt_cmd(cmd: Sequence[str], backend: str) -> List[str]:
    """The command line for ``backend`` (see the module docstring). Non-reconstruction commands are unchanged."""
    cmd = [str(t) for t in cmd]
    name = exe_name(cmd)
    if name is None:
        return cmd
    if backend != "tomograd-tomocupy" or name != TOMOGRAD_TOMOCUPY:
        # TomoCuPy (and TomoGUI's own tomograd runner) never get the tomograd-tomocupy extensions
        return strip_flags(cmd, TOMOGRAD_ONLY_FLAGS)
    flags = parse_flags(cmd)
    cmd = strip_flags(cmd, DROPPED_FOR_TOMOGRAD)
    if flags.get("--file-type") != "double_fov":
        cmd = strip_flags(cmd, ["--double-fov-mode"])
    sf = flags.get("--save-format")
    if isinstance(sf, str) and sf in SAVE_FORMAT_TO_TOMOGRAD:
        cmd = set_flag(cmd, "--save-format", SAVE_FORMAT_TO_TOMOGRAD[sf])
    elif sf is None and "--config" not in flags and flags.get("--reconstruction-type", "try") == "full":
        cmd = cmd + ["--save-format", DEFAULT_SAVE_FORMAT_TOMOGRAD]
    return cmd


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def compat_notes(cmd: Sequence[str]) -> List[str]:
    """What ``tomograd-tomocupy`` does differently from TomoCuPy for ``cmd`` (the command line as passed to
    tomograd, i.e. after :func:`adapt_cmd`): one message per approximated or ignored option, with the CLI's
    wording. Errors (laminography) are prefixed with ``"error: "``."""
    T = cli_tables()
    f = parse_flags(cmd)
    notes: List[str] = []
    sub = None
    for i, t in enumerate(cmd):
        if _is_recon_exe(t) and i + 1 < len(cmd):
            sub = str(cmd[i + 1])
            break
    rtype = str(f.get("--reconstruction-type", "try"))
    if rtype not in ("try", "full"):
        notes.append(f"error: --reconstruction-type {rtype} is not supported by tomograd (try | full; "
                     "laminography is not implemented)")
    if _num(f.get("--lamino-angle")) != 0:
        notes.append("error: --lamino-angle != 0: laminography is not supported by tomograd-tomocupy "
                     "(use the tomograd backend: geometry type laminography)")

    # ---- flags without an equivalent / fork flags
    ignored, fork = [], []
    known = set(T["defaults"])
    for k, v in f.items():
        n = k[2:]
        if k in TOMOGRAD_ONLY_FLAGS:
            continue
        if n in known:
            if n in T["supported"] or n in T["no_effect"]:
                continue
            d = T["defaults"].get(n)
            if d is None or str(v) != str(d):
                ignored.append(f"{k}={v}")
        elif n not in T["fork"]:
            fork.append(k)
    if _num(f.get("--rotate-proj-angle")) != 0:
        ignored.append(f"--rotate-proj-angle={f['--rotate-proj-angle']} (projection rotation not supported)")
    if ignored:
        notes.append("ignored (no tomograd equivalent): " + ", ".join(ignored))
    model_flags = [k for k in fork if k.startswith(("--infer-", "--bin-infer-"))]
    other_fork = [k for k in fork if k not in model_flags]
    if other_fork:
        notes.append("accepted but ignored (not TomoCuPy 1.0.4 flags): " + ", ".join(sorted(other_fork)))

    # ---- centre
    method = str(f.get("--rotation-axis-method", "sift"))
    auto = str(f.get("--rotation-axis-auto", "manual")) == "auto"
    if method == "ai":
        notes.append(T["approx"]["ai"] if rtype == "try" else T["approx"]["sift"])
        if model_flags:
            notes.append("the AI model files (" + ", ".join(sorted(model_flags)) + ") are not used by tomograd")
    elif auto:
        notes.append(T["approx"]["sift"] + (f" (--rotation-axis-method {method})" if method != "sift" else ""))

    # ---- filter / dtype / preprocessing
    if str(f.get("--fbp-filter", "parzen")) == "none":
        notes.append(T["approx"]["none-filter"])
    if str(f.get("--dtype", "float32")) == "float16":
        notes.append(T["approx"]["float16"])
    pre = not (sub == "recon_steps" and str(f.get("--pre-processing", "True")) == "False")
    if int(_num(f.get("--dezinger"))) > 0 and pre:
        notes.append(T["approx"]["dezinger"])
    rm = str(f.get("--remove-stripe-method", "none"))
    if rm in T["approx"]:
        notes.append(T["approx"][rm])
    elif rm != "none":
        notes.append(f"error: --remove-stripe-method {rm} unknown to tomograd (none | fw | ti | vo-all)")
    phase = str(f.get("--retrieve-phase-method", "none"))
    if phase != "none" and sub == "recon":
        pass   # TomoGUI's own warning: recon ignores phase retrieval (TomoCuPy semantics, tomograd too)
    elif phase == "FF":
        notes.append("--retrieve-phase-method FF (Fresnel filter) is not available; no phase retrieval applied")
    elif phase not in _PHASE_OK:
        notes.append(f"--retrieve-phase-method {phase} is not implemented by tomograd-tomocupy; "
                     "no phase retrieval is applied (paganin and Gpaganin are)")
    elif phase == "paganin" and _num(f.get("--retrieve-phase-alpha")) <= 0:
        notes.append("--retrieve-phase-alpha is 0: TomoCuPy's 'paganin' would apply an unregularised filter; "
                     "tomograd uses delta/beta = --retrieve-phase-delta-beta "
                     f"= {_num(f.get('--retrieve-phase-delta-beta'), 1500.0):g}")
    if phase in ("paganin", "Gpaganin") and sub != "recon" and int(_num(f.get("--binning"))) > 0:
        notes.append("Paganin with --binning: tomograd scales the pixel size by 2**binning (TomoCuPy does not)")

    # ---- geometry / output
    if f.get("--file-type") == "double_fov":
        mode = str(f.get("--double-fov-mode", "auto"))   # the CLI default
        notes.append(DOUBLE_FOV_NOTES.get(mode, DOUBLE_FOV_NOTES["pad"]))
    if f.get("--save-format") == "h5sino":
        notes.append("--save-format h5sino (preprocessed sinograms) is not supported; writing h5 (virtual) instead")
    if int(_num(f.get("--binning"))) > 0 and f.get("--rotation-axis") is not None:
        notes.append("binned centre: tomograd maps the raw centre c to (c - (f-1)/2) / f (TomoCuPy: c / f)")
    return notes


def export_config_cmd(cmd: Sequence[str], yaml_path: str) -> List[str]:
    """``cmd`` (a full-reconstruction command line for tomograd-tomocupy) with ``--export-config yaml_path``:
    tomograd-tomocupy writes the equivalent standalone tomograd YAML and exits without reconstructing."""
    cmd = strip_flags([str(t) for t in cmd], ["--export-config"])
    return cmd + ["--export-config", str(yaml_path)]


def split_notes(notes: Sequence[str]) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of :func:`compat_notes`."""
    errs = [n[len("error: "):] for n in notes if n.startswith("error: ")]
    return errs, [n for n in notes if not n.startswith("error: ")]
