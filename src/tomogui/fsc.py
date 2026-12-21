"""Fourier shell correlation (FSC) of reconstructed volumes, with the usual resolution criteria.

No Qt here: the Resolution tab (``fsc_tab.py``) and scripts use the same functions.

Two ways to get two independent volumes:

* **two reconstructions** (recommended): the same sample reconstructed from two independent halves of the data,
  for example the even and the odd projections. ``evaluate(vol_a, vol_b, ...)``.
* **one reconstruction**: ``evaluate(vol, None, ...)`` splits the volume into its 8 voxel-parity sub-volumes and
  correlates the 4 diagonal pairs (single-image FRC/FSC, Koho et al., Nat. Commun. 10, 3103 (2019)). The known
  half-voxel diagonal shift between the members of a pair is removed in Fourier space. This only reaches
  0.25 cycles/pixel of the original grid (the sub-volumes have twice the pixel size). Neighbouring voxels of a
  filtered or binned reconstruction share noise, so the estimate is optimistic: use it to compare
  reconstructions with each other, and two reconstructions for a resolution figure you report.

Criteria (``n`` = number of Fourier voxels in the shell):

* ``half_bit``: (0.2071 + 1.9102/sqrt(n)) / (1.2071 + 0.9102/sqrt(n)) (van Heel & Schatz, J. Struct. Biol. 151, 250 (2005))
* ``one_bit``: (0.5 + 2.4142/sqrt(n)) / (1.5 + 1.4142/sqrt(n)) (van Heel & Schatz 2005)
* ``3sigma`` / ``2sigma``: k / sqrt(n/2) (van Heel 1987; the sigma curves of van Heel & Schatz 2005)
* ``0.143``: fixed threshold for the FSC between two half-data maps when the resolution of the map from all
  the data is wanted (Rosenthal & Henderson, J. Mol. Biol. 333, 721 (2003))
* ``0.5``: fixed threshold (conservative, widely used for comparisons)

Resolution is reported as the period ``d = pixel / f`` (f in cycles/pixel) and as the half period ``d / 2``.
Give the pixel size of the volume being analysed: the detector pixel size times the reconstruction binning.
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["CRITERIA", "threshold", "fsc_curve", "crossing", "evaluate", "open_volume", "read_roi", "to_csv"]

#: criterion key -> label shown in the GUI
CRITERIA: Dict[str, str] = {
    "half_bit": "½-bit",
    "one_bit": "1-bit",
    "3sigma": "3σ",
    "2sigma": "2σ",
    "0.143": "0.143",
    "0.5": "0.5",
}


# ---------------------------------------------------------------------------------------------------- criteria
def threshold(criterion: str, n_vox: np.ndarray) -> np.ndarray:
    """Threshold curve of ``criterion`` for shells holding ``n_vox`` Fourier voxels."""
    n = np.maximum(np.asarray(n_vox, dtype=np.float64), 1.0)
    s = np.sqrt(n)
    if criterion == "half_bit":
        return (0.2071 + 1.9102 / s) / (1.2071 + 0.9102 / s)
    if criterion == "one_bit":
        return (0.5 + 2.4142 / s) / (1.5 + 1.4142 / s)
    if criterion in ("3sigma", "2sigma"):
        return float(criterion[0]) / np.sqrt(n / 2.0)
    if criterion in ("0.143", "0.5"):
        return np.full_like(n, float(criterion))
    raise ValueError(f"unknown FSC criterion {criterion!r}; one of {', '.join(CRITERIA)}")


# ---------------------------------------------------------------------------------------------------- curve
def _window(shape: Sequence[int], kind: str) -> Optional[np.ndarray]:
    """Separable apodisation window (edges of the region go smoothly to the mean; avoids the cross of edge
    artefacts in Fourier space). ``tukey`` keeps the central 75 % flat."""
    if kind in (None, "", "none"):
        return None
    w = None
    for ax, n in enumerate(shape):
        x = np.arange(n, dtype=np.float64)
        if kind == "hann":
            v = 0.5 - 0.5 * np.cos(2 * np.pi * (x + 0.5) / n)
        elif kind == "tukey":
            a = 0.25
            t = (x + 0.5) / n
            v = np.ones(n)
            lo, hi = t < a / 2, t > 1 - a / 2
            v[lo] = 0.5 * (1 + np.cos(2 * np.pi / a * (t[lo] - a / 2)))
            v[hi] = 0.5 * (1 + np.cos(2 * np.pi / a * (t[hi] - 1 + a / 2)))
        else:
            raise ValueError(f"unknown window {kind!r} (tukey | hann | none)")
        sh = [1] * len(shape)
        sh[ax] = n
        w = v.reshape(sh) if w is None else w * v.reshape(sh)
    return w


def _prep(x: np.ndarray, w: Optional[np.ndarray]) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    m = np.nanmean(x)
    x = np.nan_to_num(x - m, nan=0.0)
    return (x * w if w is not None else x).astype(np.float32)


def _shell_index(shape: Sequence[int], n_shells: int) -> Tuple[np.ndarray, np.ndarray]:
    """Shell index of every Fourier voxel (``n_shells`` = shell beyond the Nyquist sphere) and the radius
    in cycles/pixel of every voxel."""
    f = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij", sparse=True)
    r = np.sqrt(sum(fi ** 2 for fi in f))
    idx = np.minimum((r / 0.5 * n_shells).astype(np.int64), n_shells)
    return idx, r


def _accumulate(A: np.ndarray, B: np.ndarray, idx: np.ndarray, n_shells: int):
    k = idx.ravel()
    num = np.bincount(k, (A * np.conj(B)).real.ravel(), n_shells + 1)
    da = np.bincount(k, (np.abs(A) ** 2).ravel(), n_shells + 1)
    db = np.bincount(k, (np.abs(B) ** 2).ravel(), n_shells + 1)
    nv = np.bincount(k, minlength=n_shells + 1).astype(np.float64)
    return num, da, db, nv


def fsc_curve(a: np.ndarray, b: Optional[np.ndarray] = None, n_shells: Optional[int] = None,
              window: str = "tukey") -> Dict[str, np.ndarray]:
    """FSC curve of two volumes (or 2-D images: FRC) of equal shape, or of one volume split by voxel parity.

    Returns ``freq`` (cycles/pixel of the input grid, shell centres), ``fsc``, ``n_vox`` (Fourier voxels per
    shell, summed over the 4 pairs in the split mode), ``nyquist`` (0.5, or 0.25 in the split mode).
    """
    a = np.asarray(a)
    if a.ndim not in (2, 3):
        raise ValueError(f"FSC needs a 2-D image or a 3-D volume, got shape {a.shape}")
    if b is not None:
        b = np.asarray(b)
        if b.shape != a.shape:
            raise ValueError(f"the two volumes differ in shape: {a.shape} vs {b.shape}")
        if min(a.shape) < 8:
            raise ValueError(f"region {a.shape} too small for an FSC (at least 8 pixels per axis)")
        ns = int(n_shells or min(a.shape) // 2)
        w = _window(a.shape, window)
        A, B = np.fft.fftn(_prep(a, w)), np.fft.fftn(_prep(b, w))
        idx, _ = _shell_index(a.shape, ns)
        num, da, db, nv = _accumulate(A, B, idx, ns)
        scale, nyq = 1.0, 0.5
    else:
        sub = tuple((n // 2) for n in a.shape)
        if min(sub) < 8:
            raise ValueError(f"region {a.shape} too small for the single-volume split (at least 16 pixels per axis)")
        ns = int(n_shells or min(sub) // 2)
        w = _window(sub, window)
        idx, _ = _shell_index(sub, ns)
        freqs = np.meshgrid(*[np.fft.fftfreq(n) for n in sub], indexing="ij", sparse=True)
        nd = a.ndim
        num = da = db = nv = 0.0
        # the 2^nd parity sub-volumes in complementary (diagonal) pairs: offsets o and 1 - o
        for code in range(2 ** (nd - 1)):
            o = [(code >> (nd - 1 - i)) & 1 for i in range(nd)]
            p = [1 - v for v in o]
            sa = a[tuple(slice(v, v + 2 * n, 2) for v, n in zip(o, sub))]
            sb = a[tuple(slice(v, v + 2 * n, 2) for v, n in zip(p, sub))]
            A, B = np.fft.fftn(_prep(sa, w)), np.fft.fftn(_prep(sb, w))
            # sb(x) = v(2x + p) samples the volume (p - o)/2 sub-voxels away from sa: undo that shift
            ph = sum(fi * (pi - oi) / 2.0 for fi, pi, oi in zip(freqs, p, o))
            B = B * np.exp(-2j * np.pi * ph)
            n_, a_, b_, v_ = _accumulate(A, B, idx, ns)
            num, da, db, nv = num + n_, da + a_, db + b_, nv + v_
        scale, nyq = 0.5, 0.25
    with np.errstate(invalid="ignore", divide="ignore"):
        c = num[:ns] / np.sqrt(da[:ns] * db[:ns])
    c = np.nan_to_num(c, nan=0.0)
    f = (np.arange(ns) + 0.5) / ns * 0.5 * scale
    n_per_pair = nv[:ns] / (1 if b is not None else 2 ** (a.ndim - 1))
    return {"freq": f, "fsc": c, "n_vox": n_per_pair, "nyquist": nyq}


def crossing(freq: np.ndarray, curve: np.ndarray, thr: np.ndarray, skip: int = 1) -> Optional[float]:
    """First frequency where ``curve`` falls below ``thr`` (linear interpolation of the difference);
    ``None`` when it never does (resolution at or beyond the Nyquist limit of the region). The lowest
    ``skip`` shells (mean removed, few voxels) are ignored."""
    d = np.asarray(curve, dtype=np.float64) - np.asarray(thr, dtype=np.float64)
    # the sigma/bit thresholds exceed 1 in the first shells (few voxels): look for the first fall below the
    # threshold after the curve has been above it
    above = np.nonzero(d[skip:] > 0)[0]
    if len(above) == 0:
        return float(freq[skip]) if len(freq) > skip else float(freq[-1])
    start = int(above[0]) + skip
    below = np.nonzero(d[start:] < 0)[0]
    if len(below) == 0:
        return None
    i = int(below[0]) + start
    if i == 0:
        return float(freq[0])
    f0, f1, d0, d1 = freq[i - 1], freq[i], d[i - 1], d[i]
    return float(f0 + d0 * (f1 - f0) / (d0 - d1)) if d0 != d1 else float(f1)


# ---------------------------------------------------------------------------------------------------- evaluate
def evaluate(a: np.ndarray, b: Optional[np.ndarray] = None, pixel_size_um: Optional[float] = None,
             criteria: Iterable[str] = ("half_bit", "one_bit", "3sigma", "0.143", "0.5"),
             window: str = "tukey", n_shells: Optional[int] = None) -> Dict[str, Any]:
    """FSC of ``a`` against ``b`` (or of ``a`` split by voxel parity) and the resolution at every criterion.

    ``pixel_size_um``: voxel size of ``a`` in micrometres (detector pixel size x binning); without it the
    results are in pixels only. Returns the curve (``freq`` cycles/pixel, ``freq_per_um``, ``fsc``, ``n_vox``,
    ``thresholds``) and ``results``: one dict per criterion with ``freq`` (cycles/pixel), ``freq_per_um``,
    ``period_px``, ``period_um``, ``half_period_um`` and ``limited`` (True when the curve never crosses: the
    resolution is at or finer than the Nyquist limit of the analysis, and the numbers are that limit)."""
    crit = list(criteria)
    for c in crit:
        if c not in CRITERIA:
            raise ValueError(f"unknown FSC criterion {c!r}; one of {', '.join(CRITERIA)}")
    if pixel_size_um is not None and not (pixel_size_um > 0):
        raise ValueError(f"pixel size must be > 0 µm, got {pixel_size_um}")
    cur = fsc_curve(a, b, n_shells=n_shells, window=window)
    f, c, n = cur["freq"], cur["fsc"], cur["n_vox"]
    px = pixel_size_um
    res, thr = [], {}
    for k in crit:
        t = threshold(k, n)
        thr[k] = t
        fx = crossing(f, c, t)
        lim = fx is None
        fx = cur["nyquist"] if lim else max(fx, 1e-12)
        res.append({"criterion": k, "label": CRITERIA[k], "freq": fx, "limited": lim,
                    "period_px": 1.0 / fx,
                    "freq_per_um": (fx / px) if px else None,
                    "period_um": (px / fx) if px else None,
                    "half_period_um": (px / fx / 2.0) if px else None})
    notes = []
    if b is None:
        notes.append("single volume: voxel-parity split (max 0.25 cycles/pixel); neighbouring voxels share noise "
                     "after filtering/binning, so this is optimistic. Use two independent reconstructions "
                     "(e.g. even/odd projections) for a reported resolution.")
    else:
        notes.append("two volumes: the 0.143 criterion gives the resolution of the map from all the data; "
                     "½-bit / 3σ / 0.5 that of each half.")
    return {"mode": "split" if b is None else "pair", "shape": list(np.asarray(a).shape), "window": window,
            "pixel_size_um": px, "nyquist": cur["nyquist"],
            "freq": f, "freq_per_um": (f / px) if px else None, "fsc": c, "n_vox": n, "thresholds": thr,
            "results": res, "notes": notes}


# ---------------------------------------------------------------------------------------------------- volumes
class _Stack:
    """Lazy z-stack of single-slice TIFF files (TomoCuPy / tomograd tiff output)."""

    def __init__(self, files: List[str]):
        import tifffile
        self.files = files
        first = tifffile.imread(files[0])
        self.shape = (len(files),) + tuple(first.shape[-2:])
        self.dtype = first.dtype

    def __getitem__(self, key):
        import tifffile
        zs, rest = key[0], key[1:]
        return np.stack([tifffile.imread(f)[rest] for f in self.files[zs]])


def _first_3d(h5) -> Optional[str]:
    for name in ("exchange/data", "volume", "data"):
        if name in h5 and getattr(h5[name], "ndim", 0) == 3:
            return name
    found = []
    h5.visititems(lambda n, o: found.append(n) if getattr(o, "ndim", 0) == 3 and not found else None)
    return found[0] if found else None


def open_volume(path: str, dataset: Optional[str] = None):
    """Open a reconstructed volume for lazy reading: a folder of TIFF slices, a multi-page TIFF, HDF5
    (``dataset`` or ``/exchange/data`` or the first 3-D dataset), Zarr / OME-Zarr (level 0) or ``.npy``.
    Returns ``(array_like [z, y, x], closer)``; slicing reads only what is asked."""
    p = os.path.expanduser(str(path)).rstrip("/")
    low = p.lower()
    if os.path.isdir(p) and not (low.endswith(".zarr") or os.path.exists(os.path.join(p, ".zgroup"))
                                 or os.path.exists(os.path.join(p, "zarr.json"))
                                 or os.path.exists(os.path.join(p, ".zarray"))):
        files = sorted(glob.glob(os.path.join(p, "*.tif")) + glob.glob(os.path.join(p, "*.tiff")))
        if not files:
            raise ValueError(f"{p}: no .tif/.tiff slices in this folder")
        return _Stack(files), (lambda: None)
    if low.endswith((".tif", ".tiff")):
        import tifffile
        try:
            arr = tifffile.memmap(p, mode="r")     # uncompressed: lazy
        except Exception:  # noqa: BLE001  compressed / tiled: read whole file
            arr = tifffile.imread(p)
        if arr.ndim == 2:
            arr = arr[None]
        return arr, (lambda: None)
    if low.endswith((".h5", ".hdf5", ".hdf", ".nxs")):
        import h5py
        f = h5py.File(p, "r")
        name = dataset or _first_3d(f)
        if name is None or name not in f:
            f.close()
            raise ValueError(f"{p}: no 3-D dataset found (give the dataset name)")
        return f[name], f.close
    if low.endswith(".npy"):
        return np.load(p, mmap_mode="r"), (lambda: None)
    import zarr
    node = zarr.open(p, mode="r")
    if not hasattr(node, "shape"):
        attrs = node.attrs.asdict() if hasattr(node.attrs, "asdict") else dict(node.attrs)
        ms = attrs.get("multiscales") or (attrs.get("ome") or {}).get("multiscales")
        if dataset:
            node = node[dataset]
        elif ms:
            node = node[ms[0]["datasets"][0]["path"]]
        else:
            for name in ("0", "volume", "exchange/data", "data"):
                try:
                    node = node[name]
                    break
                except Exception:  # noqa: BLE001
                    continue
    if not hasattr(node, "shape") or len(node.shape) != 3:
        raise ValueError(f"{p}: not a 3-D volume")
    return node, (lambda: None)


def read_roi(vol, size: int = 256, center: Optional[Sequence[Optional[int]]] = None,
             two_d: bool = False) -> Tuple[np.ndarray, Tuple[slice, ...]]:
    """Cube of edge ``size`` (clipped to the volume) around ``center`` ``(z, y, x)`` (``None`` entries: the
    middle). ``two_d``: only the central slice (FRC). Only this region is read, so volumes of any size work.
    Pick a region inside the sample: air or a cut edge lowers the curve."""
    sh = tuple(int(s) for s in vol.shape)
    c = list(center) if center is not None else [None, None, None]
    sl = []
    for ax, n in enumerate(sh):
        e = 1 if (two_d and ax == 0) else min(int(size), n)
        m = n // 2 if c[ax] is None else int(c[ax])
        lo = int(np.clip(m - e // 2, 0, n - e))
        sl.append(slice(lo, lo + e))
    out = np.asarray(vol[tuple(sl)], dtype=np.float32)
    return (out[0] if two_d else out), tuple(sl)


def to_csv(result: Dict[str, Any], path: str) -> None:
    """Write the curve and the thresholds as CSV (one row per shell)."""
    keys = list(result["thresholds"])
    cols = ["freq_cycles_per_px"] + (["freq_per_um"] if result["freq_per_um"] is not None else []) + \
           ["fsc", "n_vox"] + [f"thr_{k}" for k in keys]
    rows = [result["freq"]] + ([result["freq_per_um"]] if result["freq_per_um"] is not None else []) + \
           [result["fsc"], result["n_vox"]] + [result["thresholds"][k] for k in keys]
    head = [f"# FSC mode={result['mode']} shape={result['shape']} pixel_size_um={result['pixel_size_um']}"]
    for r in result["results"]:
        head.append(f"# {r['criterion']}: freq={r['freq']:.5g} cycles/px period={r['period_px']:.4g} px"
                    + (f" = {r['period_um']:.4g} um" if r["period_um"] else "")
                    + (" (Nyquist-limited)" if r["limited"] else ""))
    np.savetxt(path, np.column_stack(rows), delimiter=",", header="\n".join(head + [",".join(cols)]),
               comments="", fmt="%.6g")
