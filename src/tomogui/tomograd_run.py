"""tomogui-tomograd: what TomoGUI's Try / Full buttons run in tomograd mode.

TomoGUI builds the same command line as for TomoCuPy (subcommand,
``--reconstruction-type try|full``, ``--file-name``, ``--rotation-axis[-auto]``,
``--out-path-name``, ``--nsino``, ``--start-row/--end-row`` ...) but replaces the
TomoCuPy parameter flags by ``--tomograd-config <yaml>`` (the tomograd tabs).
Outputs use TomoCuPy's layout, so View Try / View Full, the Recon Folder bar,
batch processing and the AI COR file work unchanged:

* try:  ``<stem>/recon_slice{row:04d}_center{c:05.2f}.tiff`` for every centre
  ``C + arange(-w, w, s)`` (tomograd ``center_sweep``, the real pipeline);
  default stem ``<data>_rec/try_center/<scan>``.
* full: ``tomograd recon`` of the completed config, written to
  ``<stem>.h5`` (``/exchange/data``), ``<stem>.zarr`` or ``<stem>/`` (tiff);
  default stem ``<data>_rec/<scan>_rec``; the config is kept as
  ``<stem>.tomograd.yaml``.

Exit codes follow tomograd: 0 ok, 2 config/argument, 3 input, 4 resources, 5 runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Optional


# TomoCuPy's console colours (TomoGUI colours its log from them): INFO green, WARNING yellow, ERROR red
_COLORS = {"INFO": "\033[92m", "WARNING": "\033[33m", "ERROR": "\033[91m"}


def _color_on() -> bool:
    v = os.environ.get("TOMOGRAD_LOG_COLOR")
    if v is not None:
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return not os.environ.get("NO_COLOR") and sys.stderr.isatty()


def _log(msg: str, level: str = "INFO") -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {level} - {msg}"
    c = _COLORS.get(level)
    print(f"{c}{line}\033[0m" if c and _color_on() else line, file=sys.stderr, flush=True)


def _fail(err, code=None) -> int:
    if isinstance(err, dict):
        e = err.get("error", err)
        _log(f"{e.get('code', '')}: {e.get('message')}", "ERROR")
        if e.get("hint"):
            _log(f"hint: {e.get('hint')}", "WARNING")
        from .tomograd_backend import error_advice
        if error_advice(e.get("code")):
            _log(error_advice(e.get("code")), "WARNING")
        for line in (e.get("details") or {}).get("log_tail", [])[-10:] if isinstance(e.get("details"), dict) else []:
            _log(f"  {line}", "ERROR")
        return int(code or e.get("exit_code") or 5)
    _log(str(err), "ERROR")
    return int(code or 5)


def _parse_nsino(s: str):
    s = str(s).strip()
    if s.startswith("["):
        return [float(x) for x in json.loads(s)]
    return [float(s)]


def _local_staging(info: dict, rows, scan: str) -> Optional[str]:
    """Fast local place for tomograd's temporary sinogram staging copy (by default it goes next to the output,
    i.e. onto the NFS Recon Folder: 55 GB of extra network writes for a 1800 x 2426 x 3232 scan). Tries
    $TOMOGUI_SCRATCH, /dev/shm (RAM disk), then the local temp dir; needs 1.5x the staged size + 8 GB free.
    The path carries this process id (kept by the exec into tomograd), so copies left by a stopped run are
    removed at the start of the next run."""
    import getpass
    import tempfile
    sh = info.get("shape") or {}
    try:
        nv, nr, nc = int(sh["views"]), int(sh["rows"]), int(sh["cols"])
    except (KeyError, TypeError, ValueError):
        return None
    if rows:
        nr = max(1, int(rows[1]) - int(rows[0]))
    need = 1.5 * nv * nr * nc * 4 + 8e9
    user = getpass.getuser()
    for base in [os.environ.get("TOMOGUI_SCRATCH"), "/dev/shm", tempfile.gettempdir()]:
        if not base or not os.path.isdir(base):
            continue
        root = os.path.join(base, f"tomogui_{user}")
        try:
            os.makedirs(root, exist_ok=True)
            _clean_stale_staging(root)
            if shutil.disk_usage(root).free < need:
                continue
        except OSError:
            continue
        return os.path.join(root, f"{scan}.{os.getpid()}.staging.zarr")
    return None


def _clean_stale_staging(root: str) -> None:
    for name in os.listdir(root):
        parts = name.rsplit(".staging.zarr", 1)[0].rsplit(".", 1)
        if not name.endswith((".staging.zarr", ".staging.zarr.progress")) or len(parts) != 2:
            continue
        try:
            pid = int(parts[1])
            os.kill(pid, 0)             # still running: keep
            continue
        except (ValueError, ProcessLookupError):
            pass
        except PermissionError:
            continue
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)


def _rm(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _allow(path: str) -> None:
    path = os.path.abspath(path)
    cur = [p for p in os.environ.get("TOMOGRAD_AGENT_OUTPUT_ROOTS", "").split(os.pathsep) if p]
    if path not in cur:
        os.environ["TOMOGRAD_AGENT_OUTPUT_ROOTS"] = os.pathsep.join(cur + [path])


def _tomograd_exe() -> str:
    cand = os.path.join(os.path.dirname(sys.executable), "tomograd")
    if os.path.exists(cand):
        return cand
    return shutil.which("tomograd") or "tomograd"


def TB_shared_ok(path: str) -> bool:
    """False when ``path`` is on a local filesystem (other nodes cannot see it); True when shared or unknown."""
    try:
        from tomograd.io.scratch import is_network_fs
        return is_network_fs(os.path.dirname(os.path.abspath(path)) or "/") is not False
    except Exception:  # noqa: BLE001
        return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tomogui-tomograd",
        description="TomoGUI's tomograd runner (TomoCuPy-shaped command line, tomograd config).")
    p.add_argument("command", nargs="?", default="recon", choices=["recon", "recon_steps"],
                   help="accepted for TomoCuPy compatibility; both run the same tomograd pipeline")
    p.add_argument("--reconstruction-type", choices=["try", "full"], default="try")
    p.add_argument("--file-name", required=True)
    p.add_argument("--tomograd-config", default=None, help="tomograd config YAML (partial or complete)")
    p.add_argument("--rotation-axis-auto", default="manual", choices=["manual", "auto"])
    p.add_argument("--rotation-axis", type=float, default=-1.0,
                   help="rotation centre [detector px]; -1 = tomograd default (n_cols-1)/2")
    p.add_argument("--rotation-axis-method", default=None,
                   help="'ai' (try): pick the sharpest candidate (tomograd has no AI model; "
                        "histogram-entropy sharpness) and write center_of_rotation.txt")
    p.add_argument("--center-search-width", type=float, default=50.0)
    p.add_argument("--center-method", default="cpr", choices=["cpr", "vo", "pc", "sweep"],
                   help="tomograd find_center method of the automatic COR (--rotation-axis-auto auto)")
    p.add_argument("--center-search-step", type=float, default=0.5)
    p.add_argument("--nsino", default="0.5")
    p.add_argument("--auto-nsino", action="store_true",
                   help="try: slice at the row with the most sample (0 and 90 degree projections; TomoGUI's "
                        "Auto nsino); --nsino is the fallback")
    p.add_argument("--auto-rows", action="store_true",
                   help="full: rows around the sample from the first projection (TomoGUI's Auto rows), unless "
                        "rows are given or the geometry is not parallel")
    p.add_argument("--start-row", type=int, default=0)
    p.add_argument("--end-row", type=int, default=-1)
    p.add_argument("--out-path-name", default=None, help="output stem (TomoCuPy semantics)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing full output")
    p.add_argument("--dry-run", action="store_true", help="full: validate and plan, write nothing")
    p.add_argument("--device", default=None, help="try: torch device (default: auto)")
    p.add_argument("--gpu-mode", default="single", choices=["single", "multi", "nodes"],
                   help="full: single = one GPU (CUDA_VISIBLE_DEVICES from TomoGUI); multi = every idle GPU of "
                        "this node, one MPI rank per GPU; nodes = MPI over --hosts (one rank per listed GPU)")
    p.add_argument("--hosts", default="",
                   help="full, --gpu-mode nodes: 'host:gpu,gpu host2:gpu' (GPU indices per host; 'host' alone "
                        "= one rank, tomograd picks the GPU); separators: space, '+' or ';'")
    return p


def parse_hosts(spec: str):
    """'tomo2:1 tomo3:1 tomo5:0,1,2,3' -> [("tomo2", [1]), ("tomo3", [1]), ("tomo5", [0, 1, 2, 3])];
    'host' alone -> (host, []) (one rank). Raises ValueError on bad GPU indices."""
    import re
    out = []
    for item in [x for x in re.split(r"[\s+;]+", spec or "") if x]:
        host, _, g = item.partition(":")
        gpus = [int(v) for v in g.split(",") if v.strip()] if g else []
        if not host:
            raise ValueError(f"empty host name in {item!r}")
        out.append((host, gpus))
    return out


def _mpirun_exe() -> Optional[str]:
    for name in ("mpirun", "mpiexec"):
        cand = os.path.join(os.path.dirname(sys.executable), name)
        if os.path.exists(cand):
            return cand
    return shutil.which("mpirun") or shutil.which("mpiexec")


def _mpi_ready() -> Optional[str]:
    """None if mpi4py and mpirun are usable, else the reason."""
    try:
        import mpi4py  # noqa: F401
    except Exception:
        return ("mpi4py is not installed in this environment (conda install -c conda-forge mpi4py openmpi, "
                "or pip install mpi4py)")
    if _mpirun_exe() is None:
        return "no mpirun / mpiexec found next to this Python or on PATH (conda install -c conda-forge openmpi)"
    return None


def _idle_gpus():
    """Indices of the idle GPUs of this node (tomograd's own choice: busy GPUs of other users are skipped)."""
    try:
        import torch
        from tomograd.runtime.device import free_cuda_devices
        n = torch.cuda.device_count()
        if n == 0:
            return [], "no CUDA GPU visible"
        return free_cuda_devices(n)
    except Exception as e:  # noqa: BLE001
        return [], f"GPU query failed: {e}"


def mpi_command(exe, cfg_path, layout, extra=None):
    """mpirun command: one rank per GPU of ``layout`` [(host or None, [gpus])], an MPMD block per host so every
    host gets its own CUDA_VISIBLE_DEVICES. Open MPI over TCP by default (works without InfiniBand setup);
    $TOMOGUI_MPI_ARGS adds/overrides options (e.g. "--mca plm_rsh_args '-i ~/.ssh/key'")."""
    import shlex
    mpirun = _mpirun_exe()
    prefix = os.path.dirname(os.path.dirname(mpirun))
    env_args = []
    for k in ("PATH", "LD_LIBRARY_PATH", "HDF5_USE_FILE_LOCKING", "TOMOGRAD_LOG_COLOR", "TOMOGRAD_AGENT_OUTPUT_ROOTS"):
        if os.environ.get(k) is not None:
            env_args += ["-x", k]
    cmd = [mpirun]
    if "open" in os.path.basename(os.path.realpath(mpirun)).lower() or os.path.exists(os.path.join(prefix, "bin",
                                                                                                    "ompi_info")):
        cmd += ["--prefix", prefix, "--bind-to", "none", "--mca", "pml", "ob1", "--mca", "btl", "self,vader,tcp"]
    cmd += shlex.split(os.environ.get("TOMOGUI_MPI_ARGS", "")) + env_args
    run = [exe, "recon", cfg_path, "--set", "distributed.enabled=true", "--set", "distributed.mode=mpi"] + list(extra or [])
    for i, (host, gpus) in enumerate(layout):
        if i:
            cmd.append(":")
        n = max(1, len(gpus))
        if host:
            cmd += ["-H", f"{host}:{n}"]
        cmd += ["-n", str(n)]
        if gpus:
            cmd += ["-x", "CUDA_VISIBLE_DEVICES=" + ",".join(str(g) for g in gpus)]
        cmd += run
    return cmd


def _load_partial(path):
    if not path:
        return {}
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _config_for(tools, TB, path, out_path, partial):
    r = tools.default_config(path, out_path)
    if not r.get("ok"):
        raise RuntimeError(r)
    base = r["config"]
    # the lamino angle default_config read from the file stays unless the user chose a geometry
    cfg = TB.deep_merge(base, {k: v for k, v in partial.items() if k not in ("input", "output")})
    for sec in ("input", "output"):
        for k, v in (partial.get(sec) or {}).items():
            if k not in ("path",):
                cfg[sec][k] = v
    cfg["input"]["path"] = path
    cfg["output"]["path"] = out_path
    # HDF5 like TomoCuPy: uncompressed unless the user chose a codec on the Output tab. Blosc/zstd HDF5 needs the
    # hdf5plugin filters in every reader (ImageJ, other tools), and float16 volumes compress only ~1.1x
    fmt = str(cfg["output"].get("format", "auto")).lower()
    is_h5 = fmt in ("hdf5", "h5") or (fmt == "auto" and str(out_path).lower().endswith((".h5", ".hdf5")))
    if is_h5 and "compression" not in (partial.get("output") or {}):
        cfg["output"]["compression"] = "none"
    return cfg


def _entropy_sharpness(img):
    import numpy as np
    a = np.asarray(img, dtype=np.float64)
    n = min(a.shape)
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    m = (yy - a.shape[0] / 2) ** 2 + (xx - a.shape[1] / 2) ** 2 < (0.45 * n) ** 2
    v = a[m]
    lo, hi = np.percentile(v, [0.5, 99.5])
    h, _ = np.histogram(np.clip(v, lo, hi), bins=256)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log(p)).sum())


def main(argv=None) -> int:
    args, unknown = build_parser().parse_known_args(argv)
    # TomoGUI reads the runner's output through a pipe: keep TomoCuPy-style colour codes on (here and in the
    # exec'd `tomograd recon`); TOMOGRAD_LOG_COLOR=0 or NO_COLOR turn them off
    if "TOMOGRAD_LOG_COLOR" not in os.environ and not os.environ.get("NO_COLOR"):
        os.environ["TOMOGRAD_LOG_COLOR"] = "1"
    # the Try sweep runs tomograd in this process: its log records and Python warnings go through tomograd's
    # coloured, de-duplicated handler (not as raw two-line "file:line: UserWarning" output)
    try:
        from tomograd.logging_utils import setup_logging
        setup_logging("INFO")
    except Exception:
        pass
    if unknown:
        flags = sorted({u for u in unknown if u.startswith("--") and u != "--tomograd-config-error"})
        if flags:
            _log("ignored (TomoCuPy flags without meaning in tomograd mode; set the tomograd tabs instead): "
                 + " ".join(flags), "WARNING")
    if "--tomograd-config-error" in unknown:
        return _fail("the tomograd tabs contain values that cannot be parsed (see the TomoGUI log)", 2)
    try:
        from tomograd.agent import tools
    except Exception as e:
        return _fail(f"cannot import tomograd ({e}); run TomoGUI in the tomograd conda env", 2)
    from . import tomograd_backend as TB

    path = os.path.abspath(args.file_name)
    if not os.path.exists(path):
        return _fail(f"input not found: {path}", 3)
    scan = os.path.splitext(os.path.basename(path))[0]
    data_dir = os.path.dirname(path)
    partial = _load_partial(args.tomograd_config)

    info = tools.inspect_dataset(path)
    if not info.get("ok"):
        return _fail(info)
    n_rows = int(info["shape"]["rows"])
    if info.get("synthetic"):
        _log("note: SYNTHETIC dataset (synthetic=true)")

    center = None if args.rotation_axis < 0 else float(args.rotation_axis)

    def auto_center(cfg, row=None):
        import copy
        cfg = copy.deepcopy(cfg)        # centre finding without phase retrieval (see tomograd_call._config)
        cfg.setdefault("preprocessing", {})["phase_retrieval"] = {"method": "none", "params": {}}
        kw = dict(method=args.center_method, config=cfg)
        if row is not None:
            kw["row"] = row
        r = tools.find_center(path, **kw)
        if not r.get("ok"):
            raise RuntimeError(r)
        _log("find_center: " + TB.format_find_center(r).replace("\n", " | "))
        return round(float(r["center"]), 2)

    if args.reconstruction_type == "try":
        stem = args.out_path_name or os.path.join(data_dir + "_rec", "try_center", scan)
        os.makedirs(stem, exist_ok=True)
        _allow(stem)
        try:
            cfg = _config_for(tools, TB, path, os.path.join(stem, "unused.h5"), partial)
        except RuntimeError as e:
            return _fail(e.args[0] if e.args and isinstance(e.args[0], dict) else str(e), 2)
        nsino = _parse_nsino(args.nsino)
        if args.auto_nsino:
            try:
                from .headless import nsino_from_projections
                ns = nsino_from_projections(path)
            except Exception as e:
                ns = None
                _log(f"Auto nsino: {e}; using --nsino {args.nsino}", "WARNING")
            if ns is not None:
                nsino = [float(ns)]
                _log(f"Auto nsino: row fraction {ns}")
        rows = sorted({min(n_rows - 1, max(0, int(f * (n_rows - 1)))) for f in nsino})
        try:
            if args.rotation_axis_auto == "auto" and center is None:
                center = auto_center(cfg, rows[0])
        except RuntimeError as e:
            return _fail(e.args[0] if isinstance(e.args[0], dict) else str(e))
        if center is None:
            center = (int(info["shape"]["cols"]) - 1) / 2.0
        import numpy as np
        w, s = float(args.center_search_width), float(args.center_search_step)
        centers = [round(center + d, 4) for d in np.arange(-w, w, s)] if w > 0 else [center]
        rec = cfg.get("reconstruction", {})
        # sweep stacks go to local temp space (not the Recon Folder: on NFS that doubled the I/O of a Try);
        # a marker in the try dir tells View Try that slices are still being produced
        import tempfile
        tmp_root = tempfile.mkdtemp(prefix="tomogui_sweep_")
        _allow(tmp_root)
        tmp = os.path.join(tmp_root, "sweep")
        os.makedirs(tmp, exist_ok=True)
        marker = os.path.join(stem, ".tomograd_try_running")
        open(marker, "w").close()
        import atexit                    # clean up also when the run fails with an exception
        atexit.register(_rm, marker)
        atexit.register(shutil.rmtree, tmp_root, True)
        import signal                    # Stop button sends SIGTERM: exit normally so atexit runs
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        _log(f"try: {len(centers)} centres {centers[0]:.2f} .. {centers[-1]:.2f} (step {s}), rows {rows}, "
             f"{rec.get('algorithm')}/{rec.get('filter')}")
        t0 = time.time()
        r = tools.center_sweep(path, centers=centers, rows=rows, algorithm=rec.get("algorithm", "fbp"),
                               filter=rec.get("filter", "ramp"), iterations=rec.get("iterations"),
                               config=cfg, output_dir=tmp, device=args.device, png=False)
        if not r.get("ok"):
            shutil.rmtree(tmp_root, ignore_errors=True)
            _rm(marker)
            return _fail(r)
        import tifffile
        best = None
        from concurrent.futures import ThreadPoolExecutor

        def _write(item):
            stack, row, i, c = item
            img = np.asarray(stack[i], dtype=np.float32)
            tifffile.imwrite(os.path.join(stem, f"recon_slice{row:04d}_center{c:05.2f}.tiff"), img)
            return _entropy_sharpness(img) if want_ai else None

        want_ai = args.rotation_axis_method == "ai"
        t_w = time.time()
        for st in r["stacks"]:
            stack = np.load(st["npy"], mmap_mode="r")      # memory-mapped: no 8 GB host copy
            items = [(stack, st["row"], i, c) for i, c in enumerate(r["centers"])]
            with ThreadPoolExecutor(max_workers=8) as ex:  # parallel writes (NFS Recon Folders)
                scores = list(ex.map(_write, items))
            if want_ai and st is r["stacks"][0]:
                e, c = min(zip(scores, r["centers"]))
                best = (e, c)
            del stack
        _log(f"try: sweep {r.get('elapsed_s', 0):.1f} s, tiff writing {time.time() - t_w:.1f} s")
        shutil.rmtree(tmp_root, ignore_errors=True)
        _rm(marker)
        for wmsg in r.get("warnings") or []:
            _log(str(wmsg), "WARNING")
        _log(f"try done: {len(r['centers']) * len(r['stacks'])} slice(s) in {stem} ({time.time() - t0:.1f} s)")
        if best is not None:
            with open(os.path.join(stem, "center_of_rotation.txt"), "w") as fh:
                fh.write(f"{best[1]:.2f}\n")
            _log(f"AI COR (tomograd: sharpest candidate by histogram entropy) = {best[1]:.2f}")
        return 0

    # ---------------------------------------------------------------- full
    stem = args.out_path_name or os.path.join(data_dir + "_rec", f"{scan}_rec")
    fmt = ((partial.get("output") or {}).get("format") or "auto")
    if fmt == "auto":
        fmt = "hdf5"
    out_path = {"hdf5": stem + ".h5", "zarr": stem + ".zarr", "ome-zarr": stem + ".zarr"}.get(fmt, stem)
    out_parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_parent, exist_ok=True)
    _allow(out_parent)
    try:
        cfg = _config_for(tools, TB, path, out_path, partial)
    except RuntimeError as e:
        return _fail(e.args[0] if e.args and isinstance(e.args[0], dict) else str(e), 2)
    cfg["output"]["format"] = fmt
    if fmt == "hdf5":
        cfg["output"]["dataset"] = "/exchange/data"
    if args.end_row > args.start_row or (args.end_row < 0 and args.start_row > 0):
        cfg["input"]["rows"] = [max(0, args.start_row), n_rows if args.end_row < 0 else min(n_rows, args.end_row)]
    if (args.auto_rows and not cfg["input"].get("rows")
            and str(cfg["geometry"].get("type", "parallel")) == "parallel"):
        try:
            from .headless import rows_from_projection
            ar = rows_from_projection(path)
        except Exception as e:
            ar = None
            _log(f"Auto rows: {e}; reconstructing all rows", "WARNING")
        if ar is not None:
            cfg["input"]["rows"] = [int(ar[0]), int(ar[1])]
            _log(f"Auto rows: rows {ar[0]}-{ar[1]}")
    if args.gpu_mode == "nodes" and not (partial.get("input") or {}).get("staging_path"):
        pass        # several nodes: a staging copy must be on a shared filesystem (tomograd's default), not /dev/shm
    elif not (partial.get("input") or {}).get("staging_path"):
        sp = _local_staging(info, cfg["input"].get("rows"), scan)
        if sp:
            cfg["input"]["staging_path"] = sp
            _allow(os.path.dirname(sp))
            _log(f"temporary staging copy (if tomograd needs one; deleted when the run completes): {sp}")
    try:
        if args.rotation_axis_auto == "auto" and center is None:
            center = auto_center(cfg)
    except RuntimeError as e:
        return _fail(e.args[0] if isinstance(e.args[0], dict) else str(e))
    cfg["geometry"]["rotation_center"] = center
    if os.path.exists(out_path) and not args.overwrite:
        return _fail(f"output exists: {out_path} - tick 'Overwrite existing outputs' on the tomograd "
                     f"Output tab (asks for confirmation) or choose another Recon Folder", 2)
    cfg["output"]["overwrite"] = bool(args.overwrite)
    v = tools.validate_config(cfg, overwrite=bool(args.overwrite))
    if not v.get("ok"):
        return _fail(v)
    for w in v.get("warnings") or []:
        _log(str(w), "WARNING")
    errs = list(v.get("errors") or []) + list(v.get("safety_errors") or [])
    if errs:
        for e in errs:
            if str(e).startswith("no angles found"):
                _log(f"{os.path.basename(path)} has no rotation angles (no theta dataset in the file): it is "
                     "not a tomography scan (2-D / XANES?) and cannot be reconstructed. Select a tomography "
                     "scan, or set the angles on the Geometry tab.", "ERROR")
            else:
                _log(f"cannot run with the current settings: {e}", "ERROR")
        return 2
    est = tools.estimate_resources(cfg)
    _log("estimate: " + TB.format_estimate(est).replace("\n", " | "))
    import yaml
    cfg_path = stem.rstrip("/") + ".tomograd.yaml"
    with open(cfg_path, "w") as fh:
        fh.write(f"# written by tomogui-tomograd for {os.path.basename(path)}; run: tomograd recon <this file>\n")
        yaml.safe_dump(cfg, fh, sort_keys=False)
    _log(f"full: centre {center}, rows {cfg['input'].get('rows') or 'all'}, output {out_path}, config {cfg_path}")
    exe = _tomograd_exe()
    cmd = [exe, "recon", cfg_path]
    extra = ["--dry-run"] if args.dry_run else []
    cmd += extra
    if args.gpu_mode in ("multi", "nodes"):
        why = _mpi_ready()
        if args.gpu_mode == "nodes":
            try:
                layout = parse_hosts(args.hosts)
            except ValueError as e:
                return _fail(f"Multi node: bad host list {args.hosts!r}: {e} (format: 'host:gpu,gpu host2:gpu')", 2)
            if not layout:
                return _fail("Multi node: no hosts given (format: 'host:gpu,gpu host2:gpu', e.g. 'tomo2:1 tomo3:1')", 2)
            if why:
                return _fail(f"Multi node needs MPI: {why}", 2)
            if not TB_shared_ok(out_path):
                _log(f"Multi node: the output {out_path} must be on a filesystem every node mounts", "WARNING")
            cmd = mpi_command(exe, cfg_path, layout, extra)
            _log(f"Multi node: {sum(max(1, len(g)) for _, g in layout)} rank(s) on "
                 + ", ".join(f"{h}" + (f" GPU {','.join(map(str, g))}" if g else "") for h, g in layout))
        else:
            idx, reason = _idle_gpus()
            if len(idx) <= 1:
                _log(f"Multi GPU: only {len(idx)} usable GPU ({reason}); running on one GPU", "WARNING")
                if idx:
                    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx[0])
            elif why:
                _log(f"Multi GPU without MPI ({why}): one process drives GPUs {idx}, which scales poorly; "
                     "install mpi4py + openmpi for one rank per GPU", "WARNING")
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, idx))
                cmd = [exe, "recon", cfg_path, "--set", f"runtime.devices=[{','.join(str(i) for i in range(len(idx)))}]"] + extra
            else:
                cmd = mpi_command(exe, cfg_path, [(None, idx)], extra)
                _log(f"Multi GPU: {len(idx)} rank(s), GPUs {idx} ({reason})")
    _log("running: " + " ".join(cmd))
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execv(cmd[0], cmd)       # replace this process: TomoGUI's Stop kills tomograd (or mpirun) itself
    except OSError as e:
        return _fail(f"cannot start {exe}: {e}", 5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
