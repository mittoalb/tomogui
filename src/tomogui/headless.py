"""Headless core for tomogui.

Pure-Python module (no PyQt5) exposing everything the GUI does with the
reconstruction backend — path resolution, COR persistence, AI-COR flag
building, tomocupy subprocess launchers, batch orchestration, tomolog
upload — as reusable functions/classes.

Intended callers:
  * ``tomogui.cli`` (the shipped CLI)
  * external agents scripting reconstructions in Python
  * the GUI itself once we finish porting its logic here

Conventions match the GUI so a session can be driven from either side:
  * per-file params live in ``{data}/recon_params.json``
  * chosen CORs live in ``{data}/rot_cen.json``
  * try output lives in ``{data}_rec/try_center/{proj}/*.tiff`` plus
    ``center_of_rotation.txt`` (tomocupy AI writes this)
  * full output lives in ``{data}_rec/{proj}_rec.h5`` (h5* save formats)
    or ``{data}_rec/{proj}_rec/*.tiff`` (legacy tiff save format)
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Keep this import light — h5py is needed for shape reads and status checks.
import h5py
import numpy as np


# ---------------------------------------------------------------------------
# HDF5 lock env: NFS-hosted data returns EAGAIN on flock, so disable HDF5's
# own file locking process-wide before anything imports h5py through us.
# ---------------------------------------------------------------------------
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Session:
    """Configuration bundle for a tomogui headless session.

    ``data_folder``  — directory containing the source ``.h5`` projection files.
    ``model_path``   — FINE model weights (``--infer-model-path``) for
                       tomocupy's AI COR finder. Optional; AI operations
                       return an error if unset.
    ``bin_model_path`` — FULL model weights (``--bin-infer-model-path``),
                       needed only for ``ai_search_method='full'``. It is a
                       different architecture from the FINE model, so the
                       two paths must not point at the same file.
    ``recon_way``    — ``recon`` (chunked z) or ``recon_steps`` (chunked z+θ).
    ``ai_search_method`` — ``fine`` (default) or ``full`` (multi-stage bin refine).
    ``gpu``          — GPU index for CUDA_VISIBLE_DEVICES on launched subprocesses.
    ``extra_args``   — list of extra ``--flag value`` pairs appended to every
                       tomocupy command (Reconstruction/Rings/Phase/etc. tab
                       overrides). Deduped by the last-wins rule at dispatch.
    """
    data_folder: str
    model_path: str | None = None
    bin_model_path: str | None = None
    recon_way: str = "recon"
    ai_search_method: str = "fine"
    gpu: int | None = None
    extra_args: list[str] = field(default_factory=list)
    min_score: float = 0.0      # optional gate: AI results scoring lower are not saved

    def __post_init__(self):
        self.data_folder = str(self.data_folder)
        if self.model_path:
            self.model_path = str(self.model_path)
        if self.bin_model_path:
            self.bin_model_path = str(self.bin_model_path)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def proj_name_of(proj_file: str) -> str:
    return os.path.splitext(os.path.basename(proj_file))[0]


def try_dir_of(data_folder: str, proj_file: str) -> str:
    return os.path.join(f"{data_folder}_rec", "try_center",
                        proj_name_of(proj_file))


def full_h5_of(data_folder: str, proj_file: str) -> str:
    return os.path.join(f"{data_folder}_rec",
                        f"{proj_name_of(proj_file)}_rec.h5")


def full_tiff_dir_of(data_folder: str, proj_file: str) -> str:
    return os.path.join(f"{data_folder}_rec",
                        f"{proj_name_of(proj_file)}_rec")


def resolve_full_recon(data_folder: str, proj_file: str) -> dict:
    """Return ``{'kind': 'h5'|'tiff'|None, ...}`` for the reconstruction of
    ``proj_file``. Same contract as ``MainWindow._resolve_full_recon``."""
    result: dict = {'kind': None, 'h5_path': None, 'tiff_files': [],
                    'n_slices': 0, 'range': None}
    h5_path = full_h5_of(data_folder, proj_file)
    if os.path.isfile(h5_path):
        try:
            with h5py.File(h5_path, 'r') as fh:
                n = int(fh['/exchange/data'].shape[0])
            result.update(kind='h5', h5_path=h5_path,
                          n_slices=n, range=(0, max(0, n - 1)))
            return result
        except (OSError, KeyError):
            pass
    tiff_dir = full_tiff_dir_of(data_folder, proj_file)
    if os.path.isdir(tiff_dir):
        tiffs = sorted(glob.glob(os.path.join(tiff_dir, "*.tiff")))
        if tiffs:
            try:
                n1 = int(Path(tiffs[0]).stem.split("_")[-1])
                n2 = int(Path(tiffs[-1]).stem.split("_")[-1])
            except (ValueError, IndexError):
                n1, n2 = 0, len(tiffs) - 1
            result.update(kind='tiff', tiff_files=tiffs,
                          n_slices=len(tiffs), range=(n1, n2))
    return result


def list_h5(data_folder: str, pattern: str = "*.h5") -> list[dict]:
    """Enumerate H5 projection files with reconstruction status."""
    if not data_folder or not os.path.isdir(data_folder):
        return []
    out = []
    for path in sorted(glob.glob(os.path.join(data_folder, pattern))):
        info = resolve_full_recon(data_folder, path)
        try_d = try_dir_of(data_folder, path)
        has_try = os.path.isdir(try_d) and bool(
            glob.glob(os.path.join(try_d, "*.tiff")))
        out.append({
            "path": path,
            "name": os.path.basename(path),
            "size": os.path.getsize(path),
            "has_try": has_try,
            "has_full": info['kind'] is not None,
            "full_kind": info['kind'],
            "full_slices": info['n_slices'],
        })
    return out


# ---------------------------------------------------------------------------
# COR I/O (rot_cen.json)
# ---------------------------------------------------------------------------

def cor_json_path(data_folder: str) -> str:
    return os.path.join(data_folder, "rot_cen.json")


def load_cor_data(data_folder: str) -> dict:
    """Read the ``rot_cen.json`` map (proj_file → COR-as-string). Missing or
    unreadable file returns {}."""
    p = cor_json_path(data_folder)
    if not os.path.isfile(p):
        return {}
    try:
        with open(p) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return data
    except (OSError, json.JSONDecodeError):
        return {}


def save_cor_data(data_folder: str, cor_data: dict) -> None:
    p = cor_json_path(data_folder)
    with open(p, "w") as f:
        json.dump(cor_data, f, indent=2)


def set_cor(data_folder: str, proj_file: str, cor: float) -> None:
    """Set the COR for one file in ``rot_cen.json`` (persisted immediately)."""
    data = load_cor_data(data_folder)
    data[proj_file] = f"{float(cor):.2f}"
    save_cor_data(data_folder, data)


def get_cor(data_folder: str, proj_file: str) -> float | None:
    data = load_cor_data(data_folder)
    val = data.get(proj_file)
    if val is None:
        return None
    try:
        if isinstance(val, list):
            val = val[0] if val else None
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Try-dir helpers (AI COR result file)
# ---------------------------------------------------------------------------

def read_ai_cor(data_folder: str, proj_file: str) -> float | None:
    """Read the AI COR from ``try_center/{proj}/center_of_rotation.txt``.

    tomocupy writes one line per candidate centre tied for the top score
    and uses their mean (tomocupy/ai/inference.py), so average every line
    — the last line alone is just one of the tied candidates. Same logic
    as ``MainWindow._read_ai_cor_from_try_dir``. Returns None if
    absent/unparseable."""
    p = os.path.join(try_dir_of(data_folder, proj_file),
                     "center_of_rotation.txt")
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except OSError:
        return None
    vals = []
    for ln in lines:
        try:
            vals.append(float(ln.split()[-1]))
        except ValueError:
            continue
    return sum(vals) / len(vals) if vals else None


def read_ai_score(data_folder: str, proj_file: str) -> float | None:
    """Final AI score ('Stage 2') from ``try_center/{proj}/test_results.json``."""
    p = os.path.join(try_dir_of(data_folder, proj_file), "test_results.json")
    try:
        with open(p) as f:
            return float(json.load(f)["Stage 2"]["score"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def clear_stale_ai_cor(data_folder: str, proj_file: str) -> None:
    """Delete ``center_of_rotation.txt`` for a proj before a new AI run —
    tomocupy appends, so leftover values from a previous run would be
    averaged in by :func:`read_ai_cor`."""
    for name in ("center_of_rotation.txt", "test_results.json"):
        p = os.path.join(try_dir_of(data_folder, proj_file), name)
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Middle-of-width fallback seed
# ---------------------------------------------------------------------------

def middle_of_width(proj_file: str) -> float | None:
    """Return image_width / 2 (i.e. /exchange/data.shape[2] / 2) from
    ``proj_file``. Used as the AI-COR seed when no COR is available in either
    the row or top-bar. Returns None if the file can't be opened."""
    if not proj_file or not os.path.isfile(proj_file):
        return None
    try:
        with h5py.File(proj_file, 'r') as fh:
            shape = fh['/exchange/data'].shape
    except (OSError, KeyError):
        return None
    if len(shape) < 3:
        return None
    return float(shape[2]) / 2.0


def _fold_ranges_mod_pi(ranges: list[tuple[float, float]]) -> list[list[float]]:
    """Express angle ranges (radians) the way tomocupy's --blocked-views
    filter reads them. tomocupy blocks theta when
    ``theta % pi >= st and (theta - st) % pi <= end - st``, so ``st`` must
    lie in [0, pi) and a range crossing pi has to be split in two."""
    folded = []
    for st, end in ranges:
        width = end - st
        st_m = st % np.pi
        if st_m + width <= np.pi:
            folded.append([st_m, st_m + width])
        else:
            folded.append([st_m, np.pi])
            folded.append([0.0, st_m + width - np.pi])
    folded.sort()
    merged: list[list[float]] = []
    for st, end in folded:
        if merged and st <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([st, end])
    return merged


def detect_blocked_views(proj_file: str, threshold: float = 0.2,
                         band_rows: int = 64) -> dict:
    """Find projections where the beam was blocked (noise only).

    Each projection's dark-subtracted sum over a central row band is
    compared to the median sum; projections below ``threshold`` × median
    are blocked. Contiguous blocked projections become angle ranges padded
    by half an angular step, folded into tomocupy's mod-pi convention.

    Returns a dict with ``nproj``, ``blocked`` (projection indices),
    ``ranges`` (tomocupy-ready ``[[st, end], ...]`` in radians, empty if
    nothing is blocked) and ``span`` (scanned angular range, radians).
    """
    with h5py.File(proj_file, 'r', locking=False) as f:
        data = f['/exchange/data']
        nproj, nz, nx = data.shape
        half = max(1, min(band_rows // 2, nz // 4))
        r0, r1 = nz // 2 - half, nz // 2 + half
        dark = 0.0
        if '/exchange/data_dark' in f and f['/exchange/data_dark'].shape[0] > 0:
            dark = float(f['/exchange/data_dark'][:, r0:r1, :]
                         .astype(np.float64).mean())
        sums = np.empty(nproj, dtype=np.float64)
        for i in range(0, nproj, 64):
            sums[i:i + 64] = data[i:i + 64, r0:r1, :].astype(np.float64).sum(axis=(1, 2))
        sums -= dark * (r1 - r0) * nx
        # Same fallback tomocupy uses when the file has no theta.
        if '/exchange/theta' in f:
            theta = f['/exchange/theta'][:].astype(np.float64) / 180 * np.pi
        else:
            theta = np.linspace(0, np.pi, nproj)

    median = float(np.median(sums))
    blocked = np.flatnonzero(sums < threshold * median) if median > 0 else np.array([], int)
    span = float(theta.max() - theta.min()) if nproj > 1 else 0.0
    if blocked.size == 0:
        return {"nproj": nproj, "blocked": [], "ranges": [], "span": span}

    step = float(np.median(np.abs(np.diff(theta)))) if nproj > 1 else 0.0
    runs = np.split(blocked, np.flatnonzero(np.diff(blocked) > 1) + 1)
    raw = []
    for run in runs:
        t = theta[run]
        raw.append((float(t.min()) - step / 2, float(t.max()) + step / 2))
    return {"nproj": nproj, "blocked": blocked.tolist(),
            "ranges": _fold_ranges_mod_pi(raw), "span": span}


def format_blocked_views(ranges: list[list[float]]) -> str:
    """tomocupy --blocked-views value; no spaces so it survives shell joins."""
    return "[" + ",".join(f"[{st:.5f},{end:.5f}]" for st, end in ranges) + "]"


# ---------------------------------------------------------------------------
# Auto-crop of full reconstructions
# ---------------------------------------------------------------------------
#
# A full reconstruction often holds far more air than sample. About 100
# evenly spaced slices are read and block-averaged; dense material is found
# by thresholding that coarse 3-D copy (holders and glue are less dense than
# the sample), small connected specks are ignored, and the box around what
# remains, plus a margin, is the crop. Cropping rewrites the volume and
# replaces the original file; the offset into the original volume is
# recorded. The std projections of the sampled volume are kept for display.

CROP_OFFSET_ATTR = "crop_offset_zyx"
CROP_ORIG_SHAPE_ATTR = "original_shape_zyx"


def _recon_tiffs(path: str) -> list[str]:
    return sorted(glob.glob(os.path.join(path, "*.tiff")) +
                  glob.glob(os.path.join(path, "*.tif")))


def recon_volume_info(path: str) -> dict:
    """Shape, kind ('h5' / 'tiff') and dtype of a full reconstruction.
    Raises ValueError for layouts auto-crop cannot rewrite (virtual H5
    from --save-format h5links / h5sino, zarr)."""
    if os.path.isdir(path):
        if path.rstrip("/").endswith(".zarr"):
            raise ValueError("zarr reconstructions are not supported")
        tiffs = _recon_tiffs(path)
        if not tiffs:
            raise ValueError(f"no TIFF slices in {path}")
        import tifffile
        first = tifffile.imread(tiffs[0])
        return {"kind": "tiff", "shape": (len(tiffs), *first.shape),
                "dtype": first.dtype, "files": tiffs}
    with h5py.File(path, "r", locking=False) as f:
        d = f["/exchange/data"]
        if d.is_virtual:
            raise ValueError("virtual dataset (--save-format h5links / h5sino); "
                             "save as h5 to auto-crop")
        return {"kind": "h5", "shape": tuple(d.shape), "dtype": d.dtype,
                "offset": tuple(d.attrs.get(CROP_OFFSET_ATTR, (0, 0, 0)))}


def sample_recon_volume(path: str, n_slices: int = 96, block: int = 4) -> dict:
    """Read about ``n_slices`` evenly spaced z-slices of a full
    reconstruction, block-averaged ``block`` x ``block``. This is the only
    I/O detection needs (about 100 slices, whatever the volume size). Only
    the three std projections are kept, so re-tuning the box is instant."""
    info = recon_volume_info(path)
    nz, ny, nx = info["shape"]
    stride = max(1, nz // n_slices)
    zs = np.arange(0, nz, stride)
    by, bx = ny // block, nx // block
    small = np.empty((len(zs), by, bx), np.float32)

    def _blk(a):
        return a[:by * block, :bx * block].astype(np.float32).reshape(
            by, block, bx, block).mean(axis=(1, 3))

    if info["kind"] == "h5":
        with h5py.File(path, "r", locking=False) as f:
            d = f["/exchange/data"]
            for i, z in enumerate(zs):
                small[i] = _blk(d[z])
    else:
        import tifffile
        for i, z in enumerate(zs):
            small[i] = _blk(tifffile.imread(info["files"][z]))
    # Coarse 3-D copy for detection (another 2x2 down, float16): ~30 MB for
    # a 100 GB volume, so many files can be reviewed at once.
    det = small[:, :by // 2 * 2, :bx // 2 * 2].reshape(
        len(zs), by // 2, 2, bx // 2, 2).mean(axis=(2, 4)).astype(np.float16)
    return {"path": path, "info": info, "stride": stride, "block": block,
            "shape": info["shape"], "projections": _std_projections(small),
            "det": det, "det_block": block * 2}


def _std_projections(small: np.ndarray) -> dict:
    """Std of the sampled volume along each axis, inside the reconstruction
    circle (outside it the volume is zero or garbage). The full radius is
    used: sample touching the rim must stay inside the box, and rim
    artifacts can only make the box larger, never cut sample."""
    import warnings
    _, by, bx = small.shape
    yy, xx = np.mgrid[:by, :bx]
    cy, cx = (by - 1) / 2, (bx - 1) / 2
    circle = (yy - cy) ** 2 + (xx - cx) ** 2 <= min(cy, cx) ** 2
    s = np.where(circle[None], small, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN lines
        return {"yx": np.nanstd(s, axis=0), "zx": np.nanstd(s, axis=1),
                "zy": np.nanstd(s, axis=2)}


def crop_box_from_sample(sample: dict, threshold: float = 0.45,
                         margin: int = 32, min_rel: float = 0.005,
                         min_density: float = 0.0) -> dict:
    """Bounding box of the sample from :func:`sample_recon_volume` output.

    Works on the coarse 3-D copy, not on projections: in 3-D a small dense
    particle is as bright per voxel as a large one, while sample holders,
    capillary walls and glue are less dense.

    ``threshold`` — a voxel is sample when its value exceeds
    ``bg + threshold * (dense - bg)``, with ``bg`` the median and ``dense``
    the 99.9th percentile inside the reconstruction circle. Raise it to
    drop holders / support material, lower it to keep fainter material.
    ``min_rel`` — connected objects smaller than this fraction of the
    largest object are ignored (noise, specks). ``min_density`` (off by
    default) — objects
    whose mean value is below this fraction of the way from ``bg`` to
    ``dense`` (holder pieces, glue) are ignored, except the largest object,
    which is always kept so a particle touching its holder is never lost.
    ``margin`` — voxels added on every side, plus one sampling step.

    Returns ``{'box': {'z': (z0, z1), 'y': …, 'x': …}, 'shape', 'keep'
    (kept fraction), 'objects' (number kept), 'empty' (volume is all
    constant, e.g. a failed reconstruction), 'projections'}``. Box ends are
    exclusive.
    """
    from scipy import ndimage as ndi
    nz, ny, nx = sample["shape"]
    full = {"z": (0, nz), "y": (0, ny), "x": (0, nx)}
    det = sample["det"].astype(np.float32)
    ns, by, bx = det.shape
    yy, xx = np.mgrid[:by, :bx]
    cy, cx = (by - 1) / 2, (bx - 1) / 2
    circle = (yy - cy) ** 2 + (xx - cx) ** 2 <= min(cy, cx) ** 2
    vals = det[:, circle]
    out = {"box": full, "shape": (nz, ny, nx), "keep": 1.0, "objects": 0,
           "empty": False, "projections": sample["projections"]}
    if vals.size == 0 or float(vals.max()) == float(vals.min()):
        out["empty"] = True
        return out
    bg, dense = np.percentile(vals, 50), np.percentile(vals, 99.9)
    m = (det > bg + threshold * (dense - bg)) & circle[None]
    lab, n = ndi.label(m)
    if n == 0:
        return out
    sizes = ndi.sum(m, lab, np.arange(1, n + 1))
    objs = ndi.find_objects(lab)
    biggest = int(np.argmax(sizes))
    means = (ndi.mean(det, lab, np.arange(1, n + 1)) - bg) / (dense - bg)
    keep = [k for k in np.flatnonzero(sizes >= max(8, min_rel * sizes.max()))
            if k == biggest or means[k] >= min_density]
    lo = np.min([[objs[k][a].start for a in range(3)] for k in keep], axis=0)
    hi = np.max([[objs[k][a].stop for a in range(3)] for k in keep], axis=0)
    scale = (sample["stride"], sample["det_block"], sample["det_block"])
    box = {}
    for i, (ax, size) in enumerate(zip("zyx", (nz, ny, nx))):
        box[ax] = (int(max(0, lo[i] * scale[i] - margin - scale[i])),
                   int(min(size, hi[i] * scale[i] + margin + scale[i])))
    out.update(box=box, objects=int(len(keep)),
               keep=float(np.prod([box[a][1] - box[a][0] for a in "zyx"]) / (nz * ny * nx)))
    return out


def detect_crop(path: str, threshold: float = 0.45, margin: int = 32) -> dict:
    """Sample ``path`` and return :func:`crop_box_from_sample` output."""
    res = crop_box_from_sample(sample_recon_volume(path), threshold, margin)
    res["path"] = path
    return res


def crop_is_noop(box: dict, shape) -> bool:
    return all(box[a] == (0, n) for a, n in zip("zyx", shape))


def apply_crop(path: str, box: dict, progress=None) -> tuple:
    """Crop a full reconstruction in place and return the new shape.

    H5: writes ``<name>.cropping.h5`` next to the original with every group
    and attribute copied and ``/exchange/data`` cropped, records
    ``crop_offset_zyx`` (offset into the uncropped volume, cumulative over
    repeated crops) and ``original_shape_zyx`` on the dataset, checks it, then
    replaces the original. TIFF: deletes slices outside the z range, rewrites
    the rest cropped in y/x (file names keep their original slice numbers)
    and writes ``crop.json``. ``progress(done, total)`` is called as slices
    are written.
    """
    info = recon_volume_info(path)
    nz, ny, nx = info["shape"]
    (z0, z1), (y0, y1), (x0, x1) = box["z"], box["y"], box["x"]
    if not (0 <= z0 < z1 <= nz and 0 <= y0 < y1 <= ny and 0 <= x0 < x1 <= nx):
        raise ValueError(f"crop box {box} outside volume {info['shape']}")
    new_shape = (z1 - z0, y1 - y0, x1 - x0)
    if new_shape == (nz, ny, nx):
        return new_shape
    need = int(np.prod(new_shape)) * np.dtype(info["dtype"]).itemsize
    if info["kind"] == "h5":
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
        if free < need * 1.05:
            raise OSError(f"not enough free space to write the cropped copy "
                          f"({need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free)")
        return _apply_crop_h5(path, info, box, new_shape, progress)
    return _apply_crop_tiff(path, info, box, new_shape, progress)


def _apply_crop_h5(path, info, box, new_shape, progress):
    (z0, z1), (y0, y1), (x0, x1) = box["z"], box["y"], box["x"]
    tmp = path[:-3] + ".cropping.h5" if path.endswith(".h5") else path + ".cropping"
    try:
        with h5py.File(path, "r", locking=False) as src, \
                h5py.File(tmp, "w", locking=False) as dst:
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            for name in src:
                if name != "exchange":
                    src.copy(src[name], dst, name=name)
            sx, dx = src["exchange"], dst.create_group("exchange")
            for k, v in sx.attrs.items():
                dx.attrs[k] = v
            for name in sx:
                if name != "data":
                    sx.copy(sx[name], dx, name=name)
            sd = sx["data"]
            dd = dx.create_dataset("data", shape=new_shape, dtype=sd.dtype)
            for k, v in sd.attrs.items():
                dd.attrs[k] = v
            off = np.asarray(sd.attrs.get(CROP_OFFSET_ATTR, (0, 0, 0)), dtype=np.int64)
            dd.attrs[CROP_OFFSET_ATTR] = off + np.array([z0, y0, x0], dtype=np.int64)
            dd.attrs[CROP_ORIG_SHAPE_ATTR] = np.asarray(
                sd.attrs.get(CROP_ORIG_SHAPE_ATTR, sd.shape), dtype=np.int64)
            # ~256 MB per read keeps memory flat on 100 GB volumes.
            step = max(1, int(256e6 // max(1, sd.shape[1] * sd.shape[2] * sd.dtype.itemsize)))
            total = z1 - z0
            for z in range(z0, z1, step):
                ze = min(z1, z + step)
                dd[z - z0:ze - z0] = sd[z:ze, y0:y1, x0:x1]
                if progress:
                    progress(ze - z0, total)
            mid = (z0 + z1) // 2
            if (dd.shape != new_shape or
                    not np.array_equal(dd[mid - z0], sd[mid, y0:y1, x0:x1])):
                raise IOError("verification of the cropped copy failed")
        mode = os.stat(path).st_mode
        os.replace(tmp, path)
        os.chmod(path, mode)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return new_shape


def _apply_crop_tiff(path, info, box, new_shape, progress):
    import tifffile
    (z0, z1), (y0, y1), (x0, x1) = box["z"], box["y"], box["x"]
    files = info["files"]
    prev = {}
    cj = os.path.join(path, "crop.json")
    if os.path.isfile(cj):
        with open(cj) as f:
            prev = json.load(f)
    off = np.asarray(prev.get(CROP_OFFSET_ATTR, (0, 0, 0))) + np.array([z0, y0, x0])
    orig = prev.get(CROP_ORIG_SHAPE_ATTR, list(info["shape"]))
    total = z1 - z0
    for i, fn in enumerate(files[z0:z1]):
        img = tifffile.imread(fn)[y0:y1, x0:x1]
        tmp = fn + ".cropping"
        tifffile.imwrite(tmp, img)
        os.replace(tmp, fn)
        if progress:
            progress(i + 1, total)
    for fn in files[:z0] + files[z1:]:
        os.remove(fn)
    with open(cj, "w") as f:
        json.dump({CROP_OFFSET_ATTR: [int(v) for v in off],
                   CROP_ORIG_SHAPE_ATTR: [int(v) for v in orig]}, f)
    return new_shape


def save_crop_preview_png(result: dict, sample: dict, out_png: str) -> str:
    """Three std projections with the crop box drawn in red."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_crop_preview(result, sample, plt.figure(figsize=(13, 4.5)))
    fig.savefig(out_png, dpi=70)
    plt.close(fig)
    return out_png


def plot_crop_preview(result: dict, sample: dict, fig):
    """Draw the three std projections and the crop box into ``fig``."""
    from matplotlib.patches import Rectangle
    fig.clear()
    sc = {"z": sample["stride"], "y": sample["block"], "x": sample["block"]}
    box = result["box"]
    titles = {"yx": "top (y × x)", "zx": "front (z × x)", "zy": "side (z × y)"}
    for i, k in enumerate(("yx", "zx", "zy")):
        ax = fig.add_subplot(1, 3, i + 1)
        p = result["projections"][k]
        lo, hi = np.nanpercentile(p, [1, 99]) if np.isfinite(p).any() else (0, 1)
        ax.imshow(np.nan_to_num(p, nan=lo), cmap="gray", vmin=lo, vmax=hi, aspect="auto")
        a0, a1 = k[0], k[1]
        r0, r1 = box[a0][0] / sc[a0], box[a0][1] / sc[a0]
        c0, c1 = box[a1][0] / sc[a1], box[a1][1] / sc[a1]
        ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                               fill=False, ec="red", lw=1.5))
        ax.set_title(titles[k], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Auto rows: reconstruct only the rows that contain the sample
# ---------------------------------------------------------------------------
#
# The sample's vertical extent is the same at every angle, so it is read from
# the first projection (flat / dark normalised, as View Data shows it), and the
# full reconstruction gets --start-row / --end-row. Takes a couple of seconds.
# What is constant down a column (holder, capillary) or along a row
# (flat-field stripes) is removed; objects entering from the side of the
# field (holders) and faint ones (glue, a few % attenuation) are ignored; each
# kept object is grown up and down so faint edges are not cut.


def _cmd_get(cmd: list[str], flag: str):
    for i, tok in enumerate(cmd[:-1]):
        if tok == flag:
            return cmd[i + 1]
    return None


def _projection_objects(proj_file: str, index: int = 0, k: float = 6.0,
                        block: int = 4) -> dict | None:
    """Detect the sample in projection ``index`` (flat / dark normalised with
    the first flat and dark, as View Data shows it). Returns the background-
    removed attenuation ``r`` (block-averaged), the kept objects as
    ``(z0, z1, c0, c1)`` in block units — each grown up and down so faint
    edges are kept — the label image and kept label ids, or ``None``."""
    from scipy import ndimage as ndi
    with h5py.File(proj_file, "r", locking=False) as f:
        d = f["/exchange/data"]
        if "/exchange/data_white" not in f or f["/exchange/data_white"].shape[0] == 0:
            return None
        n_rows = int(d.shape[1])
        flat = f["/exchange/data_white"][0].astype(np.float32)
        if "/exchange/data_dark" in f and f["/exchange/data_dark"].shape[0] > 0:
            dark = f["/exchange/data_dark"][0].astype(np.float32)
        else:
            dark = np.zeros_like(flat)
        proj = d[index].astype(np.float32)
    att = -np.log(np.clip((proj - dark) / np.maximum(flat - dark, 1e-3), 1e-3, None))
    ny, nx = att.shape[0] // block, att.shape[1] // block
    a = att[:ny * block, :nx * block].reshape(ny, block, nx, block).mean(axis=(1, 3))
    a = ndi.gaussian_filter(a, 2.0)
    r = a - np.median(a, axis=0, keepdims=True)    # constant down a column: holder
    r = r - np.median(r, axis=1, keepdims=True)    # constant along a row: stripes
    noise = 1.4826 * np.median(np.abs(r - np.median(r)))
    peak = np.percentile(r, 99.9)
    # Objects need contrast relative to the strongest one, not just above
    # noise: faint support material / glue (a few % attenuation) is left out,
    # small particles of the sample (tens of %) are kept.
    m = ndi.binary_opening(r > max(k * noise, 0.15 * peak), iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return None
    sizes = ndi.sum(m, lab, np.arange(1, n + 1))
    objs = ndi.find_objects(lab)
    biggest = int(np.argmax(sizes))
    # The column median rises where material fills most of a column, which
    # can eat the faint edge of a particle; grow each object up and down in
    # its own columns while the signal stays above a lower threshold.
    low = r > max(k / 2 * noise, 0.08 * peak)
    boxes, ids = [], []
    for i in np.flatnonzero(sizes >= max(100, 0.002 * sizes.max())):
        (z0, z1), (c0, c1) = (objs[i][0].start, objs[i][0].stop), (objs[i][1].start, objs[i][1].stop)
        if z1 - z0 > 0.8 * ny and c1 - c0 < 0.08 * nx:   # tall thin holder residue
            continue
        if i != biggest and (c0 == 0 or c1 >= nx):      # holder entering from the side
            continue
        rows_on = low[:, c0:c1].mean(axis=1) > 0.1
        while z0 > 0 and rows_on[z0 - 1]:
            z0 -= 1
        while z1 < ny and rows_on[z1]:
            z1 += 1
        boxes.append((z0, z1, c0, c1))
        ids.append(i + 1)
    if not boxes:
        return None
    return {"r": r, "lab": lab, "ids": ids, "boxes": boxes, "block": block,
            "n_rows": n_rows}


def rows_from_projection(proj_file: str, margin: int = 64, k: float = 6.0,
                         block: int = 4, full_binning: int = 0) -> tuple | None:
    """Sample rows ``(start, end)`` (end exclusive) from the first projection
    of ``proj_file``. ``None`` means keep every row (nothing found, sample
    spans the height, or no flat field to normalise with)."""
    o = _projection_objects(proj_file, 0, k, block)
    if o is None:
        return None
    n_rows = o["n_rows"]
    step = 2 ** full_binning
    start = max(0, (min(b[0] for b in o["boxes"]) * block - margin) // step * step)
    end = min(n_rows, -(-(max(b[1] for b in o["boxes"]) * block + margin) // step) * step)
    if end - start >= n_rows or end <= start:
        return None
    return int(start), int(end)


def nsino_from_projections(proj_file: str, k: float = 6.0, block: int = 4) -> float | None:
    """Try slice position (tomocupy ``--nsino``, a fraction of the height)
    at the row with the most sample, from the projections at 0 and 90
    degrees: the sample signal inside the detected objects (holders and
    faint material excluded) is summed per row over both views and the
    maximum is taken. ``None`` when no sample is found."""
    from scipy import ndimage as ndi
    with h5py.File(proj_file, "r", locking=False) as f:
        nproj = int(f["/exchange/data"].shape[0])
        if "/exchange/theta" in f and f["/exchange/theta"].shape[0] == nproj:
            theta = f["/exchange/theta"][:].astype(np.float64)
            i90 = int(np.argmin(np.abs((theta - theta[0]) - 90.0)))
        else:
            i90 = nproj // 2      # 0-180 degree scan without theta
    profile, n_rows = None, None
    for idx in sorted({0, i90}):
        o = _projection_objects(proj_file, idx, k, block)
        if o is None:
            continue
        kept = np.isin(o["lab"], o["ids"])
        prof = np.where(kept, np.clip(o["r"], 0, None), 0).sum(axis=1)
        profile = prof if profile is None else profile + prof
        n_rows = o["n_rows"]
    if profile is None or not profile.any():
        return None
    row = (int(np.argmax(ndi.gaussian_filter1d(profile, 3))) + 0.5) * block
    return round(float(min(max(row / max(1, n_rows - 1), 0.0), 1.0)), 4)


def run_autorows(cmd: list[str], margin: int = 64, dry_run: bool = False,
                 env: dict | None = None) -> int:
    """Find the sample rows from the first projection, then run ``cmd`` (a
    full tomocupy reconstruction) with ``--start-row`` / ``--end-row``. A
    command that already sets either flag runs unchanged; if detection
    fails, every row is reconstructed. Returns the reconstruction's exit
    code (0 for ``dry_run``)."""
    say = lambda m: print(f"[autorows] {m}", flush=True)
    rows = None
    if _cmd_get(cmd, "--start-row") or _cmd_get(cmd, "--end-row"):
        say("rows set by hand; running unchanged")
    else:
        fn = _cmd_get(cmd, "--file-name")
        try:
            with h5py.File(fn, "r", locking=False) as f:
                n_rows = int(f["/exchange/data"].shape[1])
            rows = rows_from_projection(fn, margin,
                                        full_binning=int(_cmd_get(cmd, "--binning") or 0))
            say(f"sample rows {rows[0]}-{rows[1]} of {n_rows} "
                f"({(rows[1] - rows[0]) / n_rows * 100:.0f} %)" if rows
                else "sample fills the height; reconstructing all rows")
        except Exception as e:   # never block the reconstruction on detection
            say(f"detection failed ({e}); reconstructing all rows")
    full = list(cmd)
    if rows:
        full += ["--start-row", str(rows[0]), "--end-row", str(rows[1])]
    if dry_run:
        say("would run: " + " ".join(full))
        return 0
    return subprocess.run(full, env=env).returncode


# ---------------------------------------------------------------------------
# Command builders
# ---------------------------------------------------------------------------

def _strip_flag(cmd: list[str], flag: str) -> list[str]:
    out = []
    skip = False
    for a in cmd:
        if skip:
            skip = False
            # store-true flags take no value: keep a following flag
            if not str(a).startswith("--"):
                continue
        if a == flag:
            skip = True
            continue
        out.append(a)
    return out


# Full-range hierarchical search used by the GUI's AI COR tab: bin sizes
# are fractions of the projection width (--use-relative-bin-size), 20 bins
# of 5 % cover the whole detector, then 4 bins of 1.25 % refine.
FULL_SEARCH_DEFAULTS = ["--use-relative-bin-size",
                        "--bin-infer-bin-sizes", "0.05,0.0125",
                        "--bin-infer-bin-counts", "20,4"]


def build_ai_cor_args(model_path: str, ai_search_method: str = "fine",
                      bin_model_path: str | None = None) -> list[str]:
    """CLI flags that enable tomocupy's built-in AI COR finder.

    ``fine`` needs the FINE model (``--infer-model-path``). ``full`` also
    needs the FULL model (``--bin-infer-model-path``) for its coarse bin
    levels; its final fine stage still reads ``--infer-model-path``. The two
    models have different architectures, so they are separate arguments.
    """
    if not model_path or not os.path.exists(model_path):
        raise ValueError(f"AI model path invalid: {model_path!r}")
    args = [
        "--rotation-axis-method", "ai",
        "--ai-search-method", ai_search_method,
        "--infer-model-path", model_path,
    ]
    if ai_search_method == "full":
        if not bin_model_path or not os.path.exists(bin_model_path):
            raise ValueError("ai_search_method 'full' needs the FULL model "
                             f"(bin_model_path), got {bin_model_path!r}")
        args += ["--bin-infer-model-path", bin_model_path]
    return args


def apply_ai_cor(cmd: list[str], model_path: str,
                 ai_search_method: str = "fine",
                 bin_model_path: str | None = None) -> list[str]:
    """Strip stale AI flags from ``cmd`` and re-append them last so argparse's
    last-wins tie-break selects the AI values. For ``full``, the GUI's
    full-range bin settings are added unless ``cmd`` already sets bin sizes
    (e.g. through ``Session.extra_args``)."""
    ai = build_ai_cor_args(model_path, ai_search_method, bin_model_path)
    for f in ("--rotation-axis-method", "--ai-search-method",
              "--infer-model-path", "--bin-infer-model-path"):
        cmd = _strip_flag(cmd, f)
    if ai_search_method == "full" and "--bin-infer-bin-sizes" not in cmd:
        ai += FULL_SEARCH_DEFAULTS
    # AI search at half resolution by default, as in the GUI
    for f in ("--infer-binning", "--bin-infer-binning"):
        if f not in cmd:
            ai += [f, "1"]
    return cmd + ai


def _base_cmd(proj_file: str, kind: str, session: Session) -> list[str]:
    return [
        "tomocupy", session.recon_way,
        "--reconstruction-type", kind,
        "--file-name", proj_file,
    ]


def build_try_cmd(proj_file: str, session: Session, cor: float | None = None,
                  auto: bool = False) -> list[str]:
    cmd = _base_cmd(proj_file, "try", session)
    if auto or cor is None:
        cmd += ["--rotation-axis-auto", "auto"]
    else:
        cmd += ["--rotation-axis-auto", "manual",
                "--rotation-axis", f"{float(cor):.6g}"]
    cmd += list(session.extra_args)
    return cmd


def build_full_cmd(proj_file: str, cor: float, session: Session) -> list[str]:
    cmd = _base_cmd(proj_file, "full", session)
    cmd += ["--rotation-axis-auto", "manual",
            "--rotation-axis", f"{float(cor):.6g}"]
    cmd += list(session.extra_args)
    return cmd


def build_ai_try_cmd(proj_file: str, session: Session,
                     seed: float | None = None) -> list[str]:
    """Build a tomocupy try+AI command.

    ``seed`` (if provided) is passed as ``--rotation-axis`` so tomocupy uses
    it as the centre of the search range. When None, the caller should have
    computed a seed already (row / top-bar / mid-width) — this builder does
    NOT fall back to middle_of_width itself, so callers stay in control.
    """
    if not session.model_path:
        raise ValueError("session.model_path must be set for AI COR")
    cmd = _base_cmd(proj_file, "try", session)
    cmd += ["--rotation-axis-auto", "auto"]
    if session.ai_search_method == "full":
        # whole-width search: seed at the detector centre so every candidate
        # is on the detector and a previous COR cannot steer the search
        centre = middle_of_width(proj_file)
        seed = centre if centre is not None else seed
    if seed is not None:
        cmd += ["--rotation-axis", f"{float(seed):.6g}"]
    cmd += ["--save-test-results"]
    cmd += list(session.extra_args)
    cmd = apply_ai_cor(cmd, session.model_path, session.ai_search_method,
                       session.bin_model_path)
    # Under recon_steps, preprocess once in level 1 and reuse it for level 2
    # and the fine stage instead of re-reading the whole dataset each time.
    if (session.ai_search_method == "full" and session.recon_way == "recon_steps"
            and "--bin-infer-cache-preprocessed" not in cmd):
        cmd.append("--bin-infer-cache-preprocessed")
    return cmd


# ---------------------------------------------------------------------------
# Subprocess launcher
# ---------------------------------------------------------------------------

def _env_for(session: Session) -> dict:
    env = os.environ.copy()
    env["HDF5_USE_FILE_LOCKING"] = "FALSE"
    if session.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(session.gpu)
    return env


def run_cmd(cmd: list[str], session: Session, *,
            capture: bool = False, echo: bool = True) -> subprocess.CompletedProcess:
    """Run a command with the right env for tomocupy.

    ``capture=False`` (default): stdout/stderr forwarded live to the parent's
    terminal — right for interactive CLI use and for agents that read a
    log file.

    ``capture=True``: stdout/stderr captured into the returned object's
    ``stdout`` / ``stderr`` attrs. Right for agents that want to parse
    the reconstruction log programmatically.

    Prepends ``env HDF5_USE_FILE_LOCKING=FALSE`` at the shell level too so
    the setting survives every possible env-inheritance quirk.
    """
    prefixed = list(cmd)
    if prefixed and prefixed[0] != "env":
        prefixed = ["env", "HDF5_USE_FILE_LOCKING=FALSE"] + prefixed
    if echo and not capture:
        print("$", " ".join(prefixed), flush=True)
    return subprocess.run(
        prefixed,
        env=_env_for(session),
        capture_output=capture,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# High-level operations
# ---------------------------------------------------------------------------

def run_try(proj_file: str, session: Session, *,
            cor: float | None = None,
            auto: bool = False,
            capture: bool = False) -> int:
    """Try reconstruction. Returns the tomocupy exit code."""
    cmd = build_try_cmd(proj_file, session, cor=cor, auto=auto)
    return run_cmd(cmd, session, capture=capture).returncode


def run_full(proj_file: str, cor: float, session: Session, *,
             capture: bool = False) -> int:
    cmd = build_full_cmd(proj_file, cor, session)
    return run_cmd(cmd, session, capture=capture).returncode


def run_ai_cor(proj_file: str, session: Session, *,
               seed: float | None = None,
               capture: bool = False,
               min_score: float | None = None) -> tuple[int, float | None]:
    """Try + AI COR search in a single tomocupy call. Returns
    ``(exit_code, ai_cor_or_None)``. On success also persists the COR into
    ``rot_cen.json`` and returns the value read from
    ``center_of_rotation.txt`` (tomocupy's AI writes it). A result whose
    final score is below ``min_score`` is reported as uncertain and returned
    as ``None`` (not saved).
    """
    if seed is None:
        seed = get_cor(session.data_folder, proj_file)
    if seed is None:
        seed = middle_of_width(proj_file)
    clear_stale_ai_cor(session.data_folder, proj_file)
    cmd = build_ai_try_cmd(proj_file, session, seed=seed)
    rc = run_cmd(cmd, session, capture=capture).returncode
    if rc != 0:
        return rc, None
    cor_val = read_ai_cor(session.data_folder, proj_file)
    score = read_ai_score(session.data_folder, proj_file)
    min_score = session.min_score if min_score is None else min_score
    if cor_val is not None and score is not None and score < min_score:
        print(f"AI uncertain for {os.path.basename(proj_file)}: COR {cor_val:.2f} "
              f"score {score:.2f} < {min_score:.2f}; not saved", file=sys.stderr)
        return rc, None
    if cor_val is not None:
        set_cor(session.data_folder, proj_file, cor_val)
    return rc, cor_val


def run_ai_full(proj_file: str, session: Session, *,
                seed: float | None = None,
                capture: bool = False) -> tuple[int, float | None]:
    """AI COR search followed by a full reconstruction using that COR.

    Returns ``(final_exit_code, cor_used_or_None)``. Exit code is the Full
    recon's; if AI failed, returns AI's exit code and Full is skipped.
    """
    rc, cor_val = run_ai_cor(proj_file, session, seed=seed, capture=capture)
    if rc != 0 or cor_val is None:
        return rc, cor_val
    rc_full = run_full(proj_file, cor_val, session, capture=capture)
    return rc_full, cor_val


# ---------------------------------------------------------------------------
# Batch orchestration
# ---------------------------------------------------------------------------

@dataclass
class BatchResult:
    file: str
    phase: str                 # 'try' | 'ai' | 'full' | 'ai-full' | 'tomolog'
    exit_code: int
    cor: float | None = None
    error: str | None = None


def run_batch(files: Iterable[str], session: Session, *,
              phases: Iterable[str] = ("ai", "full"),
              capture: bool = False,
              skip_manual_ai: bool = False,
              tomolog_kwargs: dict | None = None) -> list[BatchResult]:
    """Sequentially run the requested phases on each file.

    ``phases`` — subset of ``{"try", "ai", "full", "tomolog"}`` in the order
    they should run per file.
      * ``try``  — plain try recon (no AI). Needs a per-file COR or ``auto``.
      * ``ai``   — try + tomocupy AI COR. Writes rot_cen.json.
      * ``full`` — full recon using the current COR (from rot_cen.json, or
                   AI just wrote it).
      * ``tomolog`` — tomolog upload; pass ``tomolog_kwargs`` for beamline etc.

    ``skip_manual_ai`` — when True, if a file already has a COR in
    ``rot_cen.json`` at batch start it skips the AI phase for that file
    (matches the "manual override" idea; default is False so AI runs on
    every file and refines around the existing COR).
    """
    phases = list(phases)
    tomolog_kwargs = tomolog_kwargs or {}
    manual_at_start = set()
    if skip_manual_ai:
        preload = load_cor_data(session.data_folder)
        for f in files:
            try:
                if float(preload.get(f, "")):
                    manual_at_start.add(f)
            except (ValueError, TypeError):
                pass
    results: list[BatchResult] = []
    for f in files:
        for phase in phases:
            if phase == "try":
                cor = get_cor(session.data_folder, f)
                rc = run_try(f, session, cor=cor, capture=capture)
                results.append(BatchResult(f, "try", rc, cor=cor))
                if rc != 0:
                    break
            elif phase == "ai":
                if f in manual_at_start:
                    results.append(BatchResult(
                        f, "ai", 0, cor=get_cor(session.data_folder, f),
                        error="skipped (manual COR override)"))
                    continue
                rc, cor_val = run_ai_cor(f, session, capture=capture)
                results.append(BatchResult(f, "ai", rc, cor=cor_val))
                if rc != 0 or cor_val is None:
                    break
            elif phase == "full":
                cor = get_cor(session.data_folder, f)
                if cor is None:
                    results.append(BatchResult(
                        f, "full", -1,
                        error="no COR available for full recon"))
                    break
                rc = run_full(f, cor, session, capture=capture)
                results.append(BatchResult(f, "full", rc, cor=cor))
                if rc != 0:
                    break
            elif phase == "tomolog":
                rc = run_tomolog(f, session, **tomolog_kwargs)
                results.append(BatchResult(f, "tomolog", rc))
                if rc != 0:
                    break
            else:
                results.append(BatchResult(
                    f, phase, -1, error=f"unknown phase: {phase}"))
                break
    return results


# ---------------------------------------------------------------------------
# Tomolog upload
# ---------------------------------------------------------------------------

def auto_contrast(proj_file: str, session: Session,
                  lo_pct: float = 5.0, hi_pct: float = 95.0
                  ) -> tuple[str, str] | tuple[None, None]:
    """Compute (vmin, vmax) as formatted strings from the lo/hi percentile
    of a representative slice. Prefers full H5, falls back to full TIFFs,
    then try TIFFs. Same behaviour as the GUI's ``_auto_contrast_for_file``.
    """
    info = resolve_full_recon(session.data_folder, proj_file)
    try:
        if info['kind'] == 'h5':
            with h5py.File(info['h5_path'], 'r') as fh:
                dset = fh['/exchange/data']
                arr = np.asarray(dset[dset.shape[0] // 2], dtype=np.float32)
        elif info['kind'] == 'tiff':
            from PIL import Image
            mid = info['tiff_files'][len(info['tiff_files']) // 2]
            arr = np.array(Image.open(mid)).astype(np.float32)
        else:
            from PIL import Image
            tdir = try_dir_of(session.data_folder, proj_file)
            tiffs = sorted(glob.glob(os.path.join(tdir, "*.tiff")))
            if not tiffs:
                return (None, None)
            arr = np.array(Image.open(tiffs[len(tiffs) // 2])).astype(np.float32)
        lo = float(np.percentile(arr, lo_pct))
        hi = float(np.percentile(arr, hi_pct))
        if hi <= lo:
            return (None, None)
        return (f"{lo:.6g}", f"{hi:.6g}")
    except Exception:
        return (None, None)


def run_tomolog(proj_file: str, session: Session, *,
                beamline: str = "32-id",
                cloud: str = "imgur",
                url: str = "",
                idx: str = "-1",
                idy: str = "-1",
                idz: str = "-1",
                note: str | None = None,
                vmin: str | None = None,
                vmax: str | None = None,
                auto_contrast_pct: tuple[float, float] | None = None,
                extra_params: str = "",
                capture: bool = False) -> int:
    """Run ``tomolog run`` for one dataset. If ``vmin/vmax`` are None and
    ``auto_contrast_pct`` is set (e.g. ``(5, 95)``), compute per-file
    contrast from the reconstruction; otherwise let tomolog pick defaults.
    """
    if (vmin is None or vmax is None) and auto_contrast_pct is not None:
        avmin, avmax = auto_contrast(proj_file, session, *auto_contrast_pct)
        if vmin is None:
            vmin = avmin
        if vmax is None:
            vmax = avmax
    cmd = [
        "tomolog", "run",
        "--beamline", beamline,
        "--file-name", proj_file,
        "--cloud", cloud,
        "--presentation-url", url,
        "--idx", str(idx),
        "--idy", str(idy),
        "--idz", str(idz),
    ]
    if note:
        cmd += ["--note", f'"{note}"']
    if vmin:
        cmd += ["--min", vmin]
    if vmax:
        cmd += ["--max", vmax]
    if extra_params:
        cmd += extra_params.split()
    return run_cmd(cmd, session, capture=capture).returncode


# ---------------------------------------------------------------------------
# Convenience for external agents
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Volume abstraction — uniform read for H5 and TIFF-stack reconstructions.
# ---------------------------------------------------------------------------

class Volume:
    """Uniform slice-reader over a reconstruction.

    ``Volume`` hides the H5 / TIFF / try-center distinction from callers.
    Use as an iterator (``for arr in vol``) or by index (``vol[k]``); call
    ``vol.close()`` when done (H5 backend holds a file handle). Supports
    ``with`` statements.

    Attributes:
        kind       — 'h5' | 'tiff' | 'try'
        n_slices   — number of frames
        shape      — (n_slices, height, width) tuple
        source     — path of the file/dir the volume was opened from
    """

    def __init__(self, kind: str, source: str, *, n_slices: int,
                 shape: tuple, _h5=None, _tiffs=None):
        self.kind = kind
        self.source = source
        self.n_slices = int(n_slices)
        self.shape = shape
        self._h5 = _h5
        self._tiffs = _tiffs

    @classmethod
    def open(cls, target: str, *, data_folder: str | None = None) -> "Volume":
        """Open a reconstruction volume.

        ``target`` can be:
          * a source projection H5 (``.../scan0001.h5``) — resolves the full
            recon via :func:`resolve_full_recon`; if none exists, falls back
            to the try-center TIFF stack for that scan.
          * a full-recon H5 (``.../scan0001_rec.h5``) — opened directly.
          * a directory of TIFF slices (``.../scan0001_rec``) — opened as
            a stack.
          * an explicit ``center_of_rotation``-style try_center dir.

        ``data_folder`` is only needed when resolving via a source projection
        file whose parent isn't the data folder.
        """
        target = os.path.abspath(target)
        # Direct H5 file
        if os.path.isfile(target) and target.endswith(".h5"):
            # Distinguish "source projection" (has /exchange/data with N proj)
            # from "full recon" (also /exchange/data but interpreted as z,y,x)
            # by looking at siblings: source H5 lives next to the data folder;
            # a *_rec.h5 or *_rec_parts/ pattern → reconstruction file.
            if target.endswith("_rec.h5") or os.path.isdir(target[:-3] + "_parts"):
                return cls._open_h5(target)
            df = data_folder or os.path.dirname(target)
            info = resolve_full_recon(df, target)
            if info["kind"] == "h5":
                return cls._open_h5(info["h5_path"])
            if info["kind"] == "tiff":
                return cls._open_tiff_list(info["tiff_files"],
                                           source=full_tiff_dir_of(df, target))
            # Fall back to try_center for this file
            tdir = try_dir_of(df, target)
            tiffs = sorted(glob.glob(os.path.join(tdir, "*.tiff")))
            if tiffs:
                return cls._open_tiff_list(tiffs, source=tdir, kind="try")
            raise FileNotFoundError(
                f"no reconstruction (h5 or tiff) or try_center TIFFs for "
                f"{target}")
        # Directory of TIFFs
        if os.path.isdir(target):
            tiffs = sorted(glob.glob(os.path.join(target, "*.tiff")))
            if not tiffs:
                raise FileNotFoundError(f"no .tiff files under {target}")
            kind = "try" if os.path.basename(os.path.dirname(target)) == "try_center" else "tiff"
            return cls._open_tiff_list(tiffs, source=target, kind=kind)
        raise FileNotFoundError(target)

    @classmethod
    def _open_h5(cls, path: str) -> "Volume":
        try:
            fh = h5py.File(path, "r", locking=False)
        except (TypeError, ValueError):
            fh = h5py.File(path, "r")
        dset = fh["/exchange/data"]
        return cls("h5", path, n_slices=int(dset.shape[0]),
                   shape=tuple(int(x) for x in dset.shape), _h5=fh)

    @classmethod
    def _open_tiff_list(cls, tiffs: list[str], *, source: str,
                        kind: str = "tiff") -> "Volume":
        from PIL import Image
        with Image.open(tiffs[0]) as im:
            arr = np.array(im)
        h, w = arr.shape[-2:]
        return cls(kind, source, n_slices=len(tiffs),
                   shape=(len(tiffs), h, w), _tiffs=tiffs)

    # ---- slice access -----------------------------------------------------

    def __len__(self) -> int:
        return self.n_slices

    def __getitem__(self, idx: int) -> np.ndarray:
        idx = self._normalize_index(idx)
        if self.kind == "h5":
            return np.asarray(self._h5["/exchange/data"][idx, :, :])
        from PIL import Image
        with Image.open(self._tiffs[idx]) as im:
            arr = np.array(im)
        return arr[..., 0] if arr.ndim == 3 else arr

    def _normalize_index(self, idx: int) -> int:
        if not isinstance(idx, (int, np.integer)):
            raise TypeError(f"slice index must be int, got {type(idx).__name__}")
        n = self.n_slices
        if idx < 0:
            idx += n
        if not (0 <= idx < n):
            raise IndexError(f"slice {idx} out of range 0..{n - 1}")
        return int(idx)

    def __iter__(self):
        for i in range(self.n_slices):
            yield self[i]

    def close(self) -> None:
        if self._h5 is not None:
            try:
                self._h5.close()
            except OSError:
                pass
            self._h5 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- convenience helpers ---------------------------------------------

    def middle_slice(self) -> np.ndarray:
        return self[self.n_slices // 2]

    def stats(self, idx: int | None = None) -> dict:
        """Basic stats for one slice, or a size-limited sample of the volume.
        ``idx=None`` samples up to 32 evenly-spaced slices to keep memory
        bounded even on huge volumes."""
        if idx is not None:
            arr = self[idx].astype(np.float32, copy=False)
        else:
            step = max(1, self.n_slices // 32)
            picks = list(range(0, self.n_slices, step))[:32]
            arr = np.stack([self[i].astype(np.float32, copy=False)
                            for i in picks], axis=0)
        return {
            "shape": tuple(arr.shape),
            "min": float(np.nanmin(arr)),
            "max": float(np.nanmax(arr)),
            "mean": float(np.nanmean(arr)),
            "p1": float(np.percentile(arr, 1)),
            "p5": float(np.percentile(arr, 5)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
        }


# ---------------------------------------------------------------------------
# Slice rendering (headless PNG export)
# ---------------------------------------------------------------------------

def render_slice(arr: np.ndarray, *, vmin: float | None = None,
                 vmax: float | None = None, cmap: str = "gray",
                 pct: tuple[float, float] | None = (5.0, 95.0)) -> np.ndarray:
    """Turn a raw slice into an 8-bit RGB image ready for PNG writing.

    When ``vmin`` / ``vmax`` are None, uses ``pct`` (default 5/95 percentile)
    to autoscale. ``cmap`` is any matplotlib colormap name; falls back to
    grayscale if matplotlib isn't importable.
    """
    arr = arr.astype(np.float32, copy=False)
    lo = float(vmin) if vmin is not None else float(np.percentile(arr, pct[0]))
    hi = float(vmax) if vmax is not None else float(np.percentile(arr, pct[1]))
    if hi <= lo:
        hi = lo + 1.0
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    try:
        import matplotlib.cm as mcm
        table = (mcm.get_cmap(cmap)(norm) * 255.0).astype(np.uint8)
        return table[..., :3]
    except Exception:
        g = (norm * 255.0).astype(np.uint8)
        return np.stack([g, g, g], axis=-1)


def save_slice_png(arr: np.ndarray, out_path: str, **render_kwargs) -> None:
    from PIL import Image
    rgb = render_slice(arr, **render_kwargs)
    Image.fromarray(rgb, mode="RGB").save(out_path, format="PNG")


def status(session: Session, pattern: str = "*.h5") -> list[dict]:
    """Return a JSON-serialisable status list for every H5 in the session's
    data folder — reconstruction state + current COR value if any."""
    cor_data = load_cor_data(session.data_folder)
    rows = list_h5(session.data_folder, pattern=pattern)
    for r in rows:
        val = cor_data.get(r["path"])
        try:
            if isinstance(val, list):
                val = val[0] if val else None
            r["cor"] = float(val) if val is not None else None
        except (ValueError, TypeError):
            r["cor"] = None
    return rows
