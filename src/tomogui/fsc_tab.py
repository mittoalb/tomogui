"""Resolution tab: Fourier shell correlation of a reconstructed volume (see ``fsc.py`` for the method).

Works for TomoCuPy and tomograd reconstructions (TIFF folder, HDF5, Zarr / OME-Zarr, multi-page TIFF, .npy).
Only a cube of ``Region`` voxels is read, so it works on volumes of any size.
"""
from __future__ import annotations

import os

import numpy as np
from typing import Any, Dict, Optional

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from . import fsc as F

# TomoGUI palette (styles/themes.py and the light/dark colour pairs of gui._LOG_COLORS); fixed colour per criterion
_THEME = {"bright": {"surf": "#ffffff", "ink": "#000000", "ink2": "#333333", "grid": "#e0e0e0", "accent": "#388E3C"},
          "dark": {"surf": "#000000", "ink": "#ffffff", "ink2": "#c0c0c0", "grid": "#3c3c3c", "accent": "#66BB6A"}}
_COL_LIGHT = {"half_bit": "#388E3C", "one_bit": "#0d47a1", "3sigma": "#e65100", "2sigma": "#004d40",
              "0.143": "#4a148c", "0.5": "#c62828"}
_COL_DARK = {"half_bit": "#66BB6A", "one_bit": "#64b5f6", "3sigma": "#ffb74d", "2sigma": "#4db6ac",
             "0.143": "#ce93d8", "0.5": "#ff6b6b"}
_DEFAULT_ON = ("half_bit", "one_bit", "3sigma", "0.143", "0.5")


class _Worker(QThread):
    done = pyqtSignal(object)

    def __init__(self, req: Dict[str, Any]):
        super().__init__()
        self.req = req

    def run(self):
        r = self.req
        try:
            va, ca = F.open_volume(r["a"], r.get("dataset") or None)
            try:
                A, sl = F.read_roi(va, r["size"], r["center"], r["two_d"])
            finally:
                ca()
            B = None
            if r.get("b"):
                vb, cb = F.open_volume(r["b"], r.get("dataset") or None)
                try:
                    if tuple(vb.shape) != tuple(va.shape):
                        raise ValueError(f"the volumes differ in shape: {tuple(va.shape)} vs {tuple(vb.shape)}")
                    B = F.read_roi(vb, r["size"], r["center"], r["two_d"])[0]
                finally:
                    cb()
            res = F.evaluate(A, B, r["px"], r["criteria"], r["window"])
            res["roi"] = [[s.start, s.stop] for s in sl]
            res["volume_shape"] = [int(s) for s in va.shape]
            self.done.emit(res)
        except Exception as e:  # noqa: BLE001  shown in the tab
            self.done.emit({"error": f"{type(e).__name__}: {e}"})


class FSCTab(QWidget):
    """FSC / resolution estimate of a reconstructed volume. ``host`` (the main window, optional) provides
    the pixel size (``pixel_size_input``) and the reconstruction folder (``recon_folder()``)."""

    def __init__(self, host=None, parent=None):
        super().__init__(parent)
        self.host = host
        self.worker: Optional[_Worker] = None
        self._synced_scan: Optional[str] = None
        self.result: Optional[Dict[str, Any]] = None
        lay = QVBoxLayout(self)

        g = QGroupBox("Volumes")
        fl = QFormLayout(g)
        self.path_a = QLineEdit()
        self.path_a.setPlaceholderText("reconstruction: TIFF folder, .h5, .zarr, .tif or .npy")
        fl.addRow("Volume", self._path_row(self.path_a))
        self.path_b = QLineEdit()
        self.path_b.setPlaceholderText("optional: second, independent reconstruction (e.g. odd projections)")
        self.path_b.setToolTip("Two reconstructions of the same sample from independent halves of the data "
                               "(e.g. even / odd projections) give the reportable FSC. Empty: the single "
                               "volume is split by voxel parity (optimistic, max 0.25 cycles/pixel).")
        fl.addRow("Second volume", self._path_row(self.path_b))
        self.dataset = QLineEdit()
        self.dataset.setPlaceholderText("auto (/exchange/data or the first 3-D dataset)")
        fl.addRow("HDF5/Zarr dataset", self.dataset)
        row = QHBoxLayout()
        self.sync_btn = QPushButton("Use selected scan")
        self.sync_btn.setToolTip("Fill the volume, pixel size and binning from the scan selected in the Main "
                                 "tab: its full reconstruction and the pixel size in its metadata.")
        self.sync_btn.clicked.connect(lambda: self.sync_from_host(force=True))
        self.src = QLabel("")
        self.src.setWordWrap(True)
        row.addWidget(self.sync_btn)
        row.addWidget(self.src, 1)
        fl.addRow("", row)
        lay.addWidget(g)

        g = QGroupBox("Pixel size and region")
        fl = QFormLayout(g)
        row = QHBoxLayout()
        self.px = QDoubleSpinBox()
        self.px.setDecimals(4)
        self.px.setRange(0.0, 1e6)
        self.px.setSingleStep(0.01)
        self.px.setSuffix(" µm")
        self.px.setToolTip("Sample pixel size of the unbinned projections (0: results in pixels only).")
        self.px.setValue(self._host_px())
        self.binning = QComboBox()
        for b in (1, 2, 4, 8, 16):
            self.binning.addItem(f"× {b}", b)
        self.binning.setToolTip("Reconstruction binning (TomoCuPy --binning 1 = × 2, 2 = × 4, ...).")
        self.eff = QLabel()
        row.addWidget(self.px)
        row.addWidget(QLabel("binning"))
        row.addWidget(self.binning)
        row.addWidget(self.eff, 1)
        fl.addRow("Pixel size", row)
        self.px.valueChanged.connect(self._update_eff)
        self.binning.currentIndexChanged.connect(self._update_eff)
        self.size = QSpinBox()
        self.size.setRange(16, 2048)
        self.size.setSingleStep(32)
        self.size.setValue(256)
        self.size.setSuffix(" voxels")
        self.size.setToolTip("Edge of the analysed cube (only this region is read). Choose a region inside "
                             "the sample: air or a cut edge lowers the curve.")
        fl.addRow("Region", self.size)
        row = QHBoxLayout()
        self.center = []
        for ax in ("z", "y", "x"):
            s = QSpinBox()
            s.setRange(-1, 10 ** 7)
            s.setValue(-1)
            s.setSpecialValueText("middle")
            s.setPrefix(f"{ax} ")
            self.center.append(s)
            row.addWidget(s)
        fl.addRow("Region centre", row)
        row = QHBoxLayout()
        self.two_d = QCheckBox("one slice (FRC)")
        self.two_d.setToolTip("Fourier ring correlation of the central slice of the region instead of a 3-D FSC.")
        self.window = QComboBox()
        self.window.addItems(["tukey", "hann", "none"])
        self.window.setToolTip("Apodisation of the region edges (tukey keeps the central 75 % flat).")
        row.addWidget(self.two_d)
        row.addWidget(QLabel("window"))
        row.addWidget(self.window)
        row.addStretch(1)
        fl.addRow("Options", row)
        lay.addWidget(g)

        g = QGroupBox("Criteria")
        row = QHBoxLayout(g)
        self.crit = {}
        tips = {"half_bit": "½-bit information (van Heel & Schatz 2005)",
                "one_bit": "1-bit information (van Heel & Schatz 2005)",
                "3sigma": "3σ above noise correlation (van Heel 1987)", "2sigma": "2σ above noise correlation",
                "0.143": "resolution of the full-data map from two half-data maps (Rosenthal & Henderson 2003)",
                "0.5": "fixed 0.5 (conservative)"}
        for k, lab in F.CRITERIA.items():
            c = QCheckBox(lab)
            c.setChecked(k in _DEFAULT_ON)
            c.setToolTip(tips[k])
            self.crit[k] = c
            row.addWidget(c)
        row.addStretch(1)
        lay.addWidget(g)

        row = QHBoxLayout()
        self.run_btn = QPushButton("Compute FSC")
        self.run_btn.clicked.connect(self.compute)
        self.csv_btn = QPushButton("Save CSV…")
        self.csv_btn.setEnabled(False)
        self.csv_btn.clicked.connect(self.save_csv)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        row.addWidget(self.run_btn)
        row.addWidget(self.csv_btn)
        row.addWidget(self.status, 1)
        lay.addLayout(row)

        self.canvas = None
        try:
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            self.fig = Figure(figsize=(6, 3.4), tight_layout=True)
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.canvas.setMinimumHeight(260)
            lay.addWidget(self.canvas, 3)
        except Exception:  # noqa: BLE001  no matplotlib Qt backend: table only
            self.fig = None
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Criterion", "Resolution", "Half-pitch [px]",
                                              "Full period", "Frequency"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumHeight(7 * self.table.verticalHeader().defaultSectionSize() + 4)
        lay.addWidget(self.table, 1)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        lay.addWidget(self.notes)
        self._update_eff()
        tm = getattr(host, "theme_manager", None)
        if tm is not None and hasattr(tm, "register_callback"):
            tm.register_callback(self._on_theme_changed)

    # ------------------------------------------------------------------------------------------ selected scan
    def selected_scan(self) -> Optional[str]:
        """Raw projection file highlighted in the Main tab's table, if any."""
        p = getattr(self.host, "highlight_scan", None)
        return p if isinstance(p, str) and p and os.path.isfile(p) else None

    def _recon_of(self, scan: str) -> Optional[str]:
        """Full reconstruction of ``scan`` (``<recon folder>/<name>_rec.h5``, ``_rec/`` TIFFs or ``.zarr``)."""
        g = self.host
        data_folder = (g.data_path.text().strip() if hasattr(g, "data_path") else "") or os.path.dirname(scan)
        name = os.path.splitext(os.path.basename(scan))[0]
        try:
            info = g._resolve_full_recon(data_folder, name)
        except Exception:  # noqa: BLE001
            info = {}
        if info.get("kind") in ("h5", "zarr"):
            return info["h5_path"]
        if info.get("kind") == "tiff":
            return os.path.dirname(info["tiff_files"][0])
        try:
            base = os.path.join(g._recon_folder(data_folder), f"{name}_rec")
        except Exception:  # noqa: BLE001
            return None
        for cand in (base + ".h5", base + ".zarr", base + ".ome.zarr", base):
            if os.path.exists(cand):
                return cand
        return None

    @staticmethod
    def _width(path: str, dataset: str = "") -> Optional[int]:
        try:
            vol, close = F.open_volume(path, dataset or None)
            try:
                return int(vol.shape[-1])
            finally:
                close()
        except Exception:  # noqa: BLE001
            return None

    def sync_from_host(self, force: bool = False) -> bool:
        """Fill volume, pixel size (scan metadata) and binning (raw width / volume width) from the scan
        selected in the Main tab. Without ``force`` only when the selection changed since the last fill."""
        scan = self.selected_scan()
        if scan is None:
            if force:
                self.src.setText("No scan selected: click a row in the Main tab's table first.")
            return False
        if not force and scan == self._synced_scan:
            return False
        self._synced_scan = scan
        rec = self._recon_of(scan)
        px, raw_w = (None, None)
        try:
            px, raw_w = self.host._read_pixel_size_from_h5(scan)
        except Exception:  # noqa: BLE001
            pass
        msg = [os.path.basename(scan)]
        if rec:
            self.path_a.setText(rec)
            self.path_b.clear()
            msg.append(f"reconstruction {os.path.basename(rec.rstrip('/'))}")
        else:
            self.path_a.clear()
            msg.append("no full reconstruction found (run Full first, or choose a file)")
        if px:
            self.px.setValue(px)
            msg.append(f"pixel {px:.4g} µm from metadata")
        else:
            msg.append("no pixel size in the metadata: enter it")
        b = 1
        rec_w = self._width(rec, self.dataset.text().strip()) if rec else None
        if raw_w and rec_w and raw_w > rec_w:
            b = 2 ** int(np.floor(np.log2(raw_w / rec_w) + 1e-6))
        i = self.binning.findData(b)
        if i >= 0:
            self.binning.setCurrentIndex(i)
        if rec_w:
            msg.append(f"binning × {b} ({raw_w} → {rec_w} px)" if raw_w else f"binning × {b}")
        self.src.setText(" · ".join(msg))
        self._update_eff()
        return True

    def showEvent(self, ev):  # refresh from the Main tab whenever the tab is shown
        super().showEvent(ev)
        self.sync_from_host()

    # ------------------------------------------------------------------------------------------ helpers
    def _path_row(self, edit: QLineEdit) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        bf = QPushButton("File…")
        bf.clicked.connect(lambda: self._browse(edit, folder=False))
        bd = QPushButton("Folder…")
        bd.setToolTip("TIFF slice folder or .zarr store")
        bd.clicked.connect(lambda: self._browse(edit, folder=True))
        h.addWidget(bf)
        h.addWidget(bd)
        return w

    def _start_dir(self) -> str:
        cur = self.path_a.text().strip()
        if cur:
            return os.path.dirname(cur.rstrip("/"))
        try:
            return self.host.recon_folder() or ""
        except Exception:  # noqa: BLE001
            return ""

    def _browse(self, edit: QLineEdit, folder: bool):
        if folder:
            p = QFileDialog.getExistingDirectory(self, "Reconstruction folder / Zarr store", self._start_dir())
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Reconstruction", self._start_dir(),
                                               "Volumes (*.h5 *.hdf5 *.tif *.tiff *.npy *.zarr);;All files (*)")
        if p:
            edit.setText(p)

    def _host_px(self) -> float:
        try:
            return float(self.host.pixel_size_input.value())
        except Exception:  # noqa: BLE001
            return 0.0

    def pixel_size_um(self) -> Optional[float]:
        v = self.px.value() * int(self.binning.currentData())
        return v if v > 0 else None

    def _update_eff(self, *_):
        p = self.pixel_size_um()
        self.eff.setText(f"volume voxel {p:.4g} µm" if p else "results in pixels")

    def request(self) -> Dict[str, Any]:
        return {"a": self.path_a.text().strip(), "b": self.path_b.text().strip(),
                "dataset": self.dataset.text().strip(), "size": int(self.size.value()),
                "center": [None if s.value() < 0 else int(s.value()) for s in self.center],
                "two_d": self.two_d.isChecked(), "window": self.window.currentText(),
                "criteria": [k for k, c in self.crit.items() if c.isChecked()], "px": self.pixel_size_um()}

    # ------------------------------------------------------------------------------------------ actions
    def compute(self):
        r = self.request()
        if not r["a"]:
            self.status.setText("Choose a reconstructed volume.")
            return
        if not r["criteria"]:
            self.status.setText("Tick at least one criterion.")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        self.run_btn.setEnabled(False)
        self.status.setText("Reading the region and computing…")
        self.worker = _Worker(r)
        self.worker.done.connect(self._done)
        self.worker.start()

    def _done(self, res: Dict[str, Any]):
        self.run_btn.setEnabled(True)
        if "error" in res:
            self.status.setText(f"<span style='color:{self._red()}'>✖ {res['error']}</span>")
            return
        self.result = res
        self.csv_btn.setEnabled(True)
        z = res["roi"]
        self.status.setText(f"{'pair' if res['mode'] == 'pair' else 'single volume (split)'} · region "
                            + " × ".join(f"[{a}, {b})" for a, b in z) + f" of {res['volume_shape']}")
        self.notes.setText(" ".join(res["notes"]))
        self._fill_table(res)
        self._plot(res)
        log = getattr(self.host, "log_output", None)
        if log is not None:
            best = ", ".join(f"{r['label']} {self._res_txt(r)}" for r in res["results"])
            log.append(f"FSC {os.path.basename(self.request()['a'].rstrip('/'))}: {best}")

    @staticmethod
    @staticmethod
    def _len(um: float) -> str:
        """Length in nm below 1 µm, else µm."""
        return f"{um * 1000:.0f} nm" if um < 1 else f"{um:.3g} µm"

    @classmethod
    def _res_txt(cls, r: Dict[str, Any]) -> str:
        lim = "≤ " if r["limited"] else ""
        if r["half_period_um"]:
            return lim + cls._len(r["half_period_um"])
        return f"{lim}{r['period_px'] / 2:.3g} px"

    def _fill_table(self, res: Dict[str, Any]):
        px = res["pixel_size_um"]
        self.table.setRowCount(len(res["results"]))
        for i, r in enumerate(res["results"]):
            lim = "≤ " if r["limited"] else ""
            vals = [r["label"] + (" (pixel limit of the analysis)" if r["limited"] else ""),
                    self._res_txt(r),
                    f"{lim}{r['period_px'] / 2:.3g}",
                    f"{lim}{self._len(r['period_um'])}" if px else f"{lim}{r['period_px']:.3g} px",
                    f"{r['freq_per_um']:.4g} µm⁻¹" if px else f"{r['freq']:.4g} cycles/px"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if j == 1:
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.table.setItem(i, j, it)

    def _dark(self) -> bool:
        tm = getattr(self.host, "theme_manager", None)
        if tm is not None:
            try:
                return tm.get_current_theme() == "dark"
            except Exception:  # noqa: BLE001
                pass
        return self.palette().window().color().lightness() < 128

    def _red(self) -> str:
        return "#ff6b6b" if self._dark() else "#c62828"      # gui._LOG_COLORS["red"]

    def _on_theme_changed(self, *_):
        if self.result is not None:
            self._plot(self.result)

    def _plot(self, res: Dict[str, Any]):
        """FSC curve, the selected thresholds, and the resolution (first criterion) marked where the curve falls
        below its threshold. x axis labelled with the detail size (half-pitch): right = finer."""
        if self.fig is None:
            return
        dark = self._dark()
        th = _THEME["dark" if dark else "bright"]
        surf, ink, ink2, grid = th["surf"], th["ink"], th["ink2"], th["grid"]
        cols = _COL_DARK if dark else _COL_LIGHT
        self.fig.clear()
        self.fig.set_facecolor(surf)
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(surf)
        px = res["pixel_size_um"]
        f = res["freq"]                                    # cycles / pixel
        for k, r in enumerate(res["results"]):
            c = r["criterion"]
            ax.plot(f, res["thresholds"][c], ls="--", lw=1.4 if k == 0 else 1.0, color=cols[c], label=r["label"])
            if not r["limited"]:
                yv = float(F.np.interp(r["freq"], f, res["thresholds"][c]))
                ax.plot([r["freq"]], [yv], "o", ms=7 if k == 0 else 5, color=cols[c], mec=surf, mew=1.5, zorder=5)
        ax.plot(f, res["fsc"], lw=2.2, color=ink, label="FSC" if res["mode"] == "pair" else "FSC (split)", zorder=4)
        r0 = res["results"][0]
        if not r0["limited"]:
            ax.axvline(r0["freq"], color=cols[r0["criterion"]], lw=1, zorder=2)
            ax.text(r0["freq"], 0.62, f" resolution ({r0['label']})\n {self._res_txt(r0)}", color=ink, fontsize=9,
                    fontweight="bold", va="bottom")
        else:
            ax.text(0.98, 0.95, "curve stays above the threshold: resolution at or below the pixel limit "
                    "(or artefacts common to both volumes)", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color=ink, wrap=True)
        nyq = res["nyquist"]
        # ticks: detail size (half-pitch = 1 / (2 f)) in nm, or in pixels without a pixel size
        if px:
            cand = [2000, 1000, 500, 300, 200, 100, 70, 50, 40, 30, 25, 20, 15, 12, 10, 8, 6, 5]
            to_f = lambda h_nm: px * 1000 / (2 * h_nm)        # noqa: E731  cycles/pixel of a half-pitch in nm
            unit = "nm"
        else:
            cand = [64, 32, 16, 8, 6, 4, 3, 2, 1.5, 1]
            to_f = lambda h_px: 1 / (2 * h_px)                 # noqa: E731
            unit = "px"
        ticks, last = [], -1.0
        for h in cand:
            q = to_f(h)
            if 0.05 * nyq <= q <= nyq * 1.0001 and q - last >= 0.07 * nyq:
                ticks.append(h)
                last = q
        ax.set_xticks([to_f(h) for h in ticks])
        ax.set_xticklabels([f"{h:g}" for h in ticks])
        ax.set_xlim(0, nyq * 1.01)
        ax.set_ylim(-0.1, 1.05)
        ax.set_xlabel(f"size of the finest detail (half-pitch) [{unit}]   →  finer", color=ink2)
        ax.set_ylabel("FSC (agreement of the two volumes)", color=ink2, fontsize=8)
        ax.tick_params(colors=ink2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(grid)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color=grid, lw=0.6)
        ax.axhline(0, color=ink2, lw=0.6)
        leg = ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
        for t in leg.get_texts():
            t.set_color(ink)
        self.canvas.setToolTip("Black curve: agreement of the two volumes for details of each size (left coarse, "
                               "right fine). Dashed: thresholds. Resolution = where the curve falls below the "
                               "threshold (dot and vertical line), as half-pitch.")
        self.canvas.draw_idle()

    def save_csv(self):
        if not self.result:
            return
        base = os.path.splitext(os.path.basename(self.path_a.text().strip().rstrip("/")))[0] or "volume"
        p, _ = QFileDialog.getSaveFileName(self, "Save FSC curve", os.path.join(self._start_dir(),
                                                                                f"{base}_fsc.csv"), "CSV (*.csv)")
        if p:
            try:
                F.to_csv(self.result, p)
                self.status.setText(f"saved {p}")
            except Exception as e:  # noqa: BLE001
                self.status.setText(f"<span style='color:{self._red()}'>✖ {e}</span>")
