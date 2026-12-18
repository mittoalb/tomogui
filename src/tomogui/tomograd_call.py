"""Child process of TomoGUI's tomograd mode: one agent-tool call, JSON in / JSON out.

    python -m tomogui.tomograd_call request.json result.json

The request is ``{"op": ..., "path": ..., "overrides": {...}, "kwargs": {...}, ...}``.
The config is completed here from the tab overrides (``default_config``), so the
GUI thread never reads the dataset. ``gpu`` (index of the GUI's GPU box) becomes
``cuda:N`` when CUDA has that device; ``TOMOGRAD_AGENT_DEVICE`` wins.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from typing import Any, Dict


def _err(code, message, hint="", exit_code=5):
    return {"ok": False, "error": {"code": code, "message": message, "hint": hint, "exit_code": exit_code}}


def resolve_device(req: Dict[str, Any]):
    if req.get("device"):
        return req["device"]
    env = os.environ.get("TOMOGRAD_AGENT_DEVICE")
    if env:
        return env
    gpu = req.get("gpu")
    if gpu is None:
        return None
    try:
        import torch
        if torch.cuda.is_available() and int(gpu) < torch.cuda.device_count():
            return f"cuda:{int(gpu)}"
    except Exception:
        pass
    return None                              # tomograd's automatic choice (xpu, mps, cpu ...)


def _allow(path):
    path = os.path.abspath(path)
    cur = [p for p in os.environ.get("TOMOGRAD_AGENT_OUTPUT_ROOTS", "").split(os.pathsep) if p]
    if path not in cur:
        os.environ["TOMOGRAD_AGENT_OUTPUT_ROOTS"] = os.pathsep.join(cur + [path])


def _config(tools, req, center_only=False):
    from . import tomograd_backend as TB
    out = req.get("output") or os.path.join(req.get("work_dir") or os.getcwd(), "unused.h5")
    cfg = TB.build_config(req["path"], out, req.get("overrides") or {})
    if req.get("center") is not None:
        cfg.setdefault("geometry", {})["rotation_center"] = req["center"]
    if center_only:
        # no phase retrieval for centre finding: a strong Paganin filter smooths away the detail the
        # centre metrics compare and, with a halo of the whole detector, reads every projection in full
        cfg.setdefault("preprocessing", {})["phase_retrieval"] = {"method": "none", "params": {}}
    return cfg


def _nsino_row(path):
    from .headless import nsino_from_projections
    try:
        ns = nsino_from_projections(path)
    except Exception:
        return None, None
    if ns is None:
        return None, None
    import h5py
    with h5py.File(path, "r", locking=False) as f:
        nr = int(f["/exchange/data"].shape[1])
    return int(round(float(ns) * (nr - 1))), ns


def run(req: Dict[str, Any]) -> Dict[str, Any]:
    from tomograd.agent import tools
    for r in req.get("roots") or []:
        os.makedirs(r, exist_ok=True)
        _allow(r)
    op = req.get("op")
    kw = dict(req.get("kwargs") or {})
    dev = resolve_device(req)

    if op == "find_center":
        try:
            cfg = _config(tools, req, center_only=True)
        except RuntimeError as e:
            return _err("config_invalid", str(e), exit_code=2)
        row, ns = None, None
        if req.get("auto_nsino") and kw.get("row") is None:
            row, ns = _nsino_row(req["path"])
            if row is not None:
                kw["row"] = row
        if dev:
            kw["device"] = dev
        r = tools.find_center(req["path"], config=cfg, **kw)
        r["_row"], r["_nsino"] = row, ns
        return r

    if op in ("preview_slice", "center_sweep"):
        try:
            cfg = _config(tools, req)
        except RuntimeError as e:
            return _err("config_invalid", str(e), exit_code=2)
        rec = cfg.get("reconstruction", {})
        kw.setdefault("algorithm", rec.get("algorithm", "fbp"))
        kw.setdefault("filter", rec.get("filter", "ramp"))
        kw.setdefault("iterations", rec.get("iterations"))
        if dev:
            kw["device"] = dev
        fn = getattr(tools, op)
        r = fn(req["path"], config=cfg, **kw)
        if r.get("ok"):
            r["tiffs"] = _to_tiffs(op, r)          # the GUI only loads TIFFs (no numpy work on its thread)
        return r

    if op == "estimate_resources":
        try:
            cfg = _config(tools, req)
        except RuntimeError as e:
            return _err("config_invalid", str(e), exit_code=2)
        return tools.estimate_resources(cfg)

    if op == "verify_reconstruction":               # `tomograd verify`: read-only check of a finished output
        if dev:
            kw["device"] = dev
        return tools.verify_reconstruction(req["output"], **kw)

    if op == "find_mosaic_offsets":
        return tools.find_mosaic_offsets(**kw)

    if op == "inspect_dataset":
        return tools.inspect_dataset(req["path"], **kw)

    if op == "sleep":                               # tests: a job that runs until cancelled
        import time
        time.sleep(float(kw.get("seconds", 60)))
        return {"ok": True}

    return _err("invalid_argument", f"unknown op {op!r}", exit_code=2)


def _to_tiffs(op, r):
    import numpy as np
    import tifffile
    paths = []
    if op == "preview_slice":
        p = os.path.splitext(r["npy"])[0] + ".tiff"
        tifffile.imwrite(p, np.load(r["npy"]).astype(np.float32))
        return [p]
    for st in r.get("stacks", []):
        stack = np.load(st["npy"], mmap_mode="r")
        d = os.path.dirname(st["npy"])
        for i, c in enumerate(r["centers"]):
            p = os.path.join(d, f"row{st['row']:05d}_center{c:08.2f}.tiff")
            tifffile.imwrite(p, np.asarray(stack[i], dtype=np.float32))
            paths.append(p)
        del stack
    return paths


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m tomogui.tomograd_call request.json result.json", file=sys.stderr)
        return 2
    try:
        from tomograd.logging_utils import setup_logging
        setup_logging("INFO")
    except Exception:
        pass
    with open(argv[0]) as fh:
        req = json.load(fh)
    try:
        r = run(req)
    except Exception as e:                           # tools never raise; the helper code might
        traceback.print_exc()
        r = _err("runtime_error", f"{type(e).__name__}: {e}")
    tmp = argv[1] + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(r, fh, default=str)
    os.replace(tmp, argv[1])
    return 0 if r.get("ok") else int((r.get("error") or {}).get("exit_code") or 5)


if __name__ == "__main__":
    sys.exit(main())
