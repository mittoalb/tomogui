"""tomograd-native parameter tabs (Input, Preprocessing, Phase, Geometry,
Reconstruction, Output, Run).

The widgets are generated at runtime from tomograd's config schema and the
``describe()`` metadata of every method (type, unit, range, default, choices,
help -> tooltip). Only the grouping below (which section goes to which tab,
which keys are "advanced", which geometry keys belong to which geometry type)
is written by hand. TomoGUI's own workflow (file list, Try / Full / View,
Recon Folder, batch, AI COR, viewer, log) is unchanged: in tomograd mode those
buttons run ``tomogui-tomograd`` with the config these tabs produce.
"""
from __future__ import annotations

import html
import json
import os
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import yaml
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from . import tomograd_backend as TB
from . import tomograd_jobs as TJ
from .tomograd_backend import UNSET, FieldSpec

# ---------------------------------------------------------------------------
# Hand-written layout (only grouping; every field comes from the schema)
# ---------------------------------------------------------------------------

TAB_ORDER = ["Input", "Preprocessing", "Phase", "Geometry", "Reconstruction", "Output", "Run"]
SECTION_TAB = {"input": "Input", "preprocessing": "Preprocessing", "geometry": "Geometry",
               "reconstruction": "Reconstruction", "postprocessing": "Reconstruction",
               "output": "Output", "runtime": "Run", "distributed": "Run"}
SKIP_SECTIONS = {"version"}
# schema keys without a widget of their own, and where each one is handled instead
EXCLUDE = {
    "input.path": "the file list on the Main tab (one config per selected scan)",
    "geometry.rotation_center": "the COR field / COR column on the Main tab (Find centre, Auto COR, Try)",
    "reconstruction.center": "legacy alias of geometry.rotation_center: the Main-tab COR",
    "reconstruction.params": "the algorithm's parameter widgets + its 'other params' field (Reconstruction tab)",
    "output.path": "the Recon Folder bar: <Recon Folder>/<scan>_rec.h5 | .zarr | / (what View Full reads)",
    "output.dataset": "set by the runner: /exchange/data for HDF5 (TomoCuPy layout, read by View Full)",
    "output.overwrite": "the 'Overwrite existing outputs' checkbox (Output tab, asks for confirmation)",
    "version": "config format version, written by tomograd's default_config",
}
# keys inside a value edited as one YAML text field (key -> that field)
COVERED_BY = {"geometry.angles.start": "geometry.angles", "geometry.angles.stop": "geometry.angles",
              "geometry.angles.count": "geometry.angles", "geometry.angles.endpoint": "geometry.angles"}
ADVANCED = {
    "input.layout", "input.order", "input.flats_file", "input.darks_file", "input.staging_path",
    "input.keep_staging", "input.staging_store", "input.raw",
    "output.write_threads", "output.hdf5_layout",
    "preprocessing.eps", "preprocessing.fix_invalid", "preprocessing.defects",
    "reconstruction.tile_size", "reconstruction.tiling_scratch_dir", "reconstruction.tiling_scratch",
    "reconstruction.view_batch", "reconstruction.geometry_path",
    "output.restart", "output.parallel_hdf5", "output.compression_level", "output.ome_zarr",
    "output.lossy", "output.multiscale",
    "runtime.backend", "runtime.devices",  # device choice is automatic (best free GPU, else CPU); advanced override only
    "runtime.prefetch", "runtime.reader_threads", "runtime.writer_threads", "runtime.kernel_backend",
    "runtime.profile", "runtime.numa", "runtime.local_scratch", "reconstruction.tiling_groups",
    "output.sharding", "output.qc", "output.fsync", "runtime.profile", "distributed",
    "geometry.translations_file", "geometry.volume_nz", "geometry.volume_shape_yx",
}
# Geometry tab: type-specific groups (title, caption, keys, geometry types it is shown for; None = all).
# Captions follow tomograd's config/schema.py comments and docs/guide/geometry.md ("Where the axis and
# detector angles go").
GEOM_GROUPS = [
    ("Laminography",
     "Tilt of the rotation axis towards the beam (lamino angle, deg; 0 = tomography; sign as stored by the "
     "beamline / TomoCuPy --lamino-angle; empty = read from the file) and its roll about the beam (axis roll, "
     "deg). A fixed axis in any direction needs only these two angles.",
     ["geometry.lamino_angle", "geometry.axis_roll"], {"laminography"}),
    ("Cone beam",
     "Source-to-axis and source-to-detector distances (mm, both required) and the detector / source shifts.",
     ["geometry.sod_mm", "geometry.sdd_mm", "geometry.detector_offset_px", "geometry.source_offset_mm"],
     {"cone"}),
    ("Vector",
     "Per-view geometry from a file (n_views x 12, ASTRA *_vec column order). No angle fields: the axis "
     "direction, detector orientation and source are in the file. Type vector reconstructs on a lab-aligned "
     "grid (a laminography sample appears tilted): prefer laminography unless per-view corrections are needed.",
     ["geometry.vectors_file", "geometry.vectors_unit", "geometry.beam"], {"vector"}),
    ("Detector rotation (deg)",
     "Rotation of the detector, all geometry types: skew = in-plane, tilt = about the column axis, slant = "
     "about the row axis. In parallel beam the axis roll and the skew are indistinguishable: set one of them.",
     ["geometry.det_skew", "geometry.det_tilt", "geometry.det_slant"], None),
]
GEOM_TYPE_KEYS = {k: types for _t, _c, keys, types in GEOM_GROUPS if types for k in keys}
TRY_DEFAULTS = {"center_search_width": 50.0, "center_search_step": 0.5, "nsino": "0.5", "center_method": "cpr"}
# automatic centre methods offered (tomograd find_center); the first is the default
CENTER_METHODS = [("cpr", "conjugate-ray prediction: robust to rings, local tomography, phase contrast, "
                          "off-centre 360 degree axes"),
                  ("vo", "Vo et al. 2014 Fourier double-wedge metric"),
                  ("pc", "phase correlation of the 0 and 180 degree projections")]


def center_methods() -> List[tuple]:
    """(name, tooltip) of tomograd's centre methods (list_methods('center')), cpr first."""
    try:
        summ = TB.method_summaries("center")
    except Exception:
        summ = {}
    if not summ:
        return list(CENTER_METHODS)
    names = sorted(summ, key=lambda n: ([m for m, _ in CENTER_METHODS] + [n]).index(n))
    tips = dict(CENTER_METHODS)
    return [(n, tips.get(n) or summ.get(n, "")) for n in names]


def _scaled(v: Any, f: float) -> Any:
    """Multiply numbers (and lists of numbers) by ``f``; other values unchanged."""
    if f == 1.0 or v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(v * f, 12)
    if isinstance(v, (list, tuple)):
        return [_scaled(x, f) for x in v]
    return v


def _fmt(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return str(v)


# ---------------------------------------------------------------------------
# One value widget
# ---------------------------------------------------------------------------

class FieldWidget:
    """A widget for one FieldSpec (bool/int/float/str/choice/text)."""

    def __init__(self, spec: FieldSpec):
        self.spec = spec
        s = spec
        tip = s.tooltip()
        if s.kind == "bool":
            w = QCheckBox()
        elif s.kind == "int" and not s.nullable and s.default is not None:
            w = QSpinBox()
            lo = int(s.minimum) if s.minimum is not None else -10**9
            hi = int(s.maximum) if s.maximum is not None else 10**9
            w.setRange(lo, hi)
        elif s.kind == "choice":
            w = QComboBox()
            if s.nullable or s.default is None:
                w.addItem("(none)" if s.nullable else "(default)", None)
            for c in s.choices:
                w.addItem(_fmt(c).lower() if isinstance(c, bool) else str(c), c)
            if s.editable:
                w.setEditable(True)
                w.setInsertPolicy(QComboBox.NoInsert)
        else:
            w = QLineEdit()
            if s.required and s.default is None:
                w.setPlaceholderText("required")
            elif s.default is not None:
                w.setPlaceholderText(f"default {_fmt(_scaled(s.default, 1 / s.scale))}")
            else:
                w.setPlaceholderText("default (auto)")
        if s.kind == "numbers":
            w.setPlaceholderText((f"default {_fmt_numbers(s.default)}  -  " if s.default is not None
                                  else "default (auto)  -  ") + s.numbers_hint())
        w.setToolTip(tip)
        self.widget = w
        self.row_widget = w                          # what goes into the form (with a browse button for paths)
        if s.is_path and isinstance(w, QLineEdit):
            self.row_widget = QWidget()
            lay = QHBoxLayout(self.row_widget)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(w, 1)
            b = QPushButton("...")
            b.setFixedWidth(32)
            b.setToolTip("choose the file")
            b.clicked.connect(self._browse)
            lay.addWidget(b)
            self.browse_btn = b
        self._base_style = w.styleSheet()
        self.reset()

    def _browse(self, *_):
        start = self.widget.text().strip() or os.getcwd()
        if self.spec.key.endswith("_dir") or self.spec.key.endswith("staging_path"):
            path = QFileDialog.getExistingDirectory(self.widget, self.spec.label, start)
        else:
            path, _ = QFileDialog.getOpenFileName(self.widget, self.spec.label, start, "All files (*)")
        if path:
            self.widget.setText(path)

    # -- value <-> widget -------------------------------------------------
    def reset(self):
        self.set(self.spec.default)

    def set(self, value: Any):
        s, w = self.spec, self.widget
        if value is UNSET:
            value = s.default
        if isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QSpinBox):
            try:
                w.setValue(int(value if value is not None else 0))
            except (TypeError, ValueError):
                w.setValue(0)
        elif isinstance(w, QComboBox):
            idx = _find_data(w, value)
            if idx < 0 and value is not None:
                w.addItem(_fmt(value), value)      # value outside the declared choices
                idx = w.count() - 1
            w.setCurrentIndex(max(idx, 0))
        else:
            if value is None or value == s.default:
                w.setText("")
            elif s.kind == "numbers" and isinstance(value, (list, tuple)):
                w.setText(_fmt_numbers(value))
            else:
                w.setText(_fmt(_scaled(value, 1 / s.scale)))

    def get(self) -> Any:
        """Current value, or UNSET when the widget is empty (= default)."""
        s, w = self.spec, self.widget
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QSpinBox):
            return int(w.value())
        if isinstance(w, QComboBox):
            if w.isEditable():
                txt = w.currentText().strip()
                idx = w.currentIndex()
                if idx >= 0 and w.itemText(idx) == txt:
                    return w.itemData(idx)
                i = w.findText(txt)
                if i >= 0:
                    return w.itemData(i)
                if txt == "":
                    return UNSET
                return yaml.safe_load(txt)
            return w.currentData()
        txt = w.text().strip()
        if txt == "":
            return UNSET
        if s.unit and s.kind in ("float", "int", "text"):      # tolerate a typed unit: "3500 mm", "0.65um"
            for u in {str(s.unit), "um" if s.unit == "µm" else str(s.unit)}:
                if txt.lower().endswith(u.lower()) and len(txt) > len(u):
                    txt = txt[: -len(u)].strip()
                    break
        if s.kind == "numbers":
            return self._numbers(txt)
        if s.kind == "float":
            return _scaled(float(txt), s.scale) if txt.lower() not in ("null", "none") else None
        if s.kind == "int":
            return int(float(txt)) if txt.lower() not in ("null", "none") else None
        if s.kind == "str":
            if txt.lower() == "null":
                return None
            return TB.normalize_path(txt) if s.is_path else txt
        v = yaml.safe_load(txt)
        if s.is_path:
            v = TB.normalize_path(v)
        if s.scale != 1.0 and not (isinstance(v, (int, float)) and not isinstance(v, bool)
                                   or isinstance(v, list) and all(isinstance(x, (int, float)) for x in v)):
            raise ValueError(f"expected a number or a list of numbers in {s.unit}")
        return _scaled(v, s.scale)

    def _numbers(self, txt: str):
        s = self.spec
        if txt.lower() in ("null", "none"):
            return None
        if txt.startswith("["):
            v = yaml.safe_load(txt)                     # "[1, " -> YAMLError
            if not isinstance(v, list):
                raise ValueError("expected a list of numbers")
        else:
            v = [x for x in txt.replace(";", ",").replace(",", " ").split()]
        try:
            out = [int(float(x)) if s.item_type == "integer" else float(x) for x in v]
        except (TypeError, ValueError):
            raise ValueError(f"expected numbers ({s.numbers_hint()})")
        if s.length is not None and len(out) != s.length:
            raise ValueError(f"expected {s.length} numbers ({s.numbers_hint()}), got {len(out)}")
        return _scaled(out, s.scale)

    def value_or_error(self):
        try:
            v = self.get()
        except (ValueError, yaml.YAMLError) as e:
            w = self.widget
            msg = f"{self.spec.key}: cannot parse {(w.currentText() if isinstance(w, QComboBox) else w.text())!r}"
            self.set_issue(msg + (f" [{self.spec.unit}]" if self.spec.unit else ""))   # red frame on the field
            self._parse_bad = True
            return UNSET, f"{msg} ({e})"
        if getattr(self, "_parse_bad", False):
            self._parse_bad = False
            self.set_issue(None)
        return v, None

    def is_default(self, v: Any) -> bool:
        return v is UNSET or v == self.spec.default

    def set_issue(self, text: Optional[str], level: str = "error"):
        w = self.widget
        if text:
            color = "#d9534f" if level == "error" else "#f0ad4e"
            w.setStyleSheet(f"border: 2px solid {color};")
            w.setToolTip(f"<span style='color:{color}'>{text}</span><br>{self.spec.tooltip()}")
        else:
            w.setStyleSheet(self._base_style)
            w.setToolTip(self.spec.tooltip())


def _fmt_numbers(v: Any) -> str:
    if not isinstance(v, (list, tuple)):
        return _fmt(v)
    return ", ".join(_fmt(x) for x in v)


def _find_data(combo: QComboBox, value: Any) -> int:
    """Index of the item whose data equals ``value`` with the same type (True is not 1, "1" is not 1)."""
    for i in range(combo.count()):
        d = combo.itemData(i)
        if d is value or (type(d) is type(value) and d == value):
            return i
        num = (int, float)
        if (isinstance(d, num) and isinstance(value, num) and not isinstance(d, bool)
                and not isinstance(value, bool) and d == value):
            return i
    return -1


def _label(spec: FieldSpec) -> QLabel:
    txt = spec.label.replace("_", " ")
    if spec.unit and len(str(spec.unit)) <= 28:
        txt += f" [{spec.unit}]"
    lab = QLabel(txt)
    lab.setToolTip(spec.tooltip())
    return lab


class MethodSelector(QWidget):
    """Method combobox + parameter form generated from describe(kind:method)."""

    def __init__(self, spec: FieldSpec, on_change: Optional[Callable] = None,
                 param_key: Optional[Callable[[str, str], str]] = None):
        super().__init__()
        self.spec = spec
        self.kind = spec.method_kind
        self._on_change = on_change
        self._param_key = param_key           # (method, pname) -> config key (algorithm)
        self.params: Dict[str, FieldWidget] = {}
        self.extra: Optional[QLineEdit] = None      # parameters describe() does not list (YAML mapping)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.combo = QComboBox()
        summaries = TB.method_summaries(self.kind)
        for c in spec.choices:
            self.combo.addItem(str(c), c)
            if summaries.get(c):
                self.combo.setItemData(self.combo.count() - 1, summaries[c], Qt.ToolTipRole)
        self.combo.setToolTip(spec.tooltip())
        row.addWidget(self.combo, 1)
        lay.addLayout(row)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("QLabel { color: gray; font-size: 9pt; }")
        lay.addWidget(self.summary)
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(12, 0, 0, 0)
        lay.addWidget(self.form_host)
        self.combo.currentIndexChanged.connect(self._rebuild)
        idx = self.combo.findData(spec.default)
        self.combo.setCurrentIndex(max(idx, 0))
        self._rebuild()

    def method(self) -> Any:
        return self.combo.currentData()

    def _rebuild(self, *_):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.params = {}
        m = self.method()
        d = TB.describe(self.kind, m) if m not in (None, "none") else {}
        self.summary.setText(d.get("summary", "") or TB.method_summaries(self.kind).get(m, ""))
        for p in d.get("params", []) or []:
            default = UNSET
            if self._param_key is not None:
                key = self._param_key(m, p["name"])
                sd = TB.schema_default(key)
                if sd is not None or key.split(".")[-1] in TB.section_props(key.split(".")[0]):
                    default = sd
            else:
                key = p["name"]
            spec = TB.field_from_param(p, key=key, default_override=default)
            fw = FieldWidget(spec)
            self.params[p["name"]] = fw
            self.form.addRow(_label(spec), fw.row_widget)
        self.extra = None
        if m not in (None, "none"):
            self.extra = QLineEdit()
            self.extra.setPlaceholderText("other parameters (YAML mapping), e.g. {name: value}")
            self.extra.setToolTip("parameters of this method that are not listed above (passed through "
                                  "to tomograd unchanged), as a YAML mapping")
            self.form.addRow(QLabel("other params"), self.extra)
        self.form_host.setVisible(bool(self.params) or self.extra is not None)
        if self._on_change:
            self._on_change()

    def set_value(self, method: Any, params: Dict[str, Any]):
        idx = self.combo.findData(method)
        if idx < 0 and method is not None:
            self.combo.addItem(str(method), method)
            idx = self.combo.count() - 1
        if idx != self.combo.currentIndex():
            self.combo.setCurrentIndex(max(idx, 0))     # rebuilds
        for name, fw in self.params.items():
            fw.set(params.get(name, UNSET))
        self.set_extra({k: v for k, v in (params or {}).items() if k not in self.params})

    def set_extra(self, extra: Dict[str, Any]):
        if self.extra is not None:
            self.extra.setText(_fmt(extra) if extra else "")

    def extra_values(self, errors: List[str]) -> Dict[str, Any]:
        if self.extra is None or not self.extra.text().strip():
            return {}
        try:
            v = yaml.safe_load(self.extra.text())
        except yaml.YAMLError as e:
            v, err = None, str(e)
        else:
            err = None if isinstance(v, dict) else "expected a mapping {name: value}"
        if err:
            errors.append(f"{self.spec.key} other params: cannot parse {self.extra.text()!r} ({err})")
            self.extra.setStyleSheet("border: 2px solid #d9534f;")
            return {}
        self.extra.setStyleSheet("")
        return v

    def param_values(self, errors: List[str]) -> Dict[str, Any]:
        out = {}
        for name, fw in self.params.items():
            v, err = fw.value_or_error()
            if err:
                errors.append(err)
                continue
            if not fw.is_default(v):
                out[name] = v
        for k, v in self.extra_values(errors).items():
            out.setdefault(k, v)
        return out


# ---------------------------------------------------------------------------
# Background worker for the in-process tool calls
# ---------------------------------------------------------------------------

class ToolWorker(QThread):
    done = pyqtSignal(object)

    def __init__(self, fn, *a, **kw):
        super().__init__()
        self.fn, self.a, self.kw = fn, a, kw

    def run(self):
        try:
            r = self.fn(*self.a, **self.kw)
        except Exception as e:                      # tools never raise; be safe anyway
            r = {"ok": False, "error": {"code": "runtime_error", "message": str(e), "hint": ""}}
        finally:
            _release_gpu_memory()
        self.done.emit(r)


def _release_gpu_memory():
    """Give the GPU memory cached by PyTorch back to the driver after an in-GUI tomograd call: the
    reconstructions run as separate processes on the same GPU and otherwise find it full (TomoGUI held
    ~32 GB after an Auto COR with Paganin)."""
    try:
        import gc
        import sys as _sys
        torch = _sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return
        gc.collect()
        for i in range(torch.cuda.device_count()):
            if torch.cuda.memory_reserved(i) > 0:      # only GPUs this process used (no new contexts)
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------

class TomogradPanel:
    """Builds the tomograd tabs. ``host`` provides the TomoGUI hooks:

    ``current_file() -> str|None``, ``current_cor() -> float|None``, ``set_cor(float)``,
    ``log(html)``, ``show_images(paths, title)``, ``device() -> str|None``,
    ``recon_folder(file) -> str``, ``config_dir() -> str``.
    """

    def __init__(self, host):
        self.host = host
        self.tabs: Dict[str, QWidget] = {}
        self._forms: Dict[str, QFormLayout] = {}
        self._adv: Dict[str, QFormLayout] = {}
        self.fields: Dict[str, FieldWidget] = {}          # dotted key -> widget
        self.methods: Dict[str, MethodSelector] = {}      # dotted key -> selector
        self.algorithm: Optional[MethodSelector] = None
        self._rows: Dict[str, tuple] = {}                 # key -> (form, label, widget)
        self.groups: Dict[str, QGroupBox] = {}            # optional (checkable) groups
        self.geom_boxes: Dict[str, QGroupBox] = {}        # type-specific Geometry groups
        self._geom_from_file: Optional[str] = None        # geometry.type preselected from the file metadata
        self._file_lamino = None
        self._selected: Optional[str] = None
        self._group_specs: Dict[str, FieldSpec] = {}
        self._group_of: Dict[str, str] = {}               # field key -> optional group it belongs to
        self._workers: List[ToolWorker] = []
        self._jobs: Dict[str, "TJ.ToolJob"] = {}          # running helper processes by name
        self._buttons: Dict[str, QPushButton] = {}        # name -> button that starts / cancels it
        self._on_cancel: Dict[str, Callable[[], None]] = {}
        self.last_center: Optional[float] = None
        self._build()

    # ------------------------------------------------------------ building
    def _tab(self, name: str) -> QVBoxLayout:
        if name not in self.tabs:
            page = QWidget()
            outer = QVBoxLayout(page)
            outer.setContentsMargins(0, 0, 0, 0)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            inner = QWidget()
            v = QVBoxLayout(inner)
            v.setSpacing(6)
            scroll.setWidget(inner)
            outer.addWidget(scroll)
            self.tabs[name] = page
            page._tg_layout = v
        return self.tabs[name]._tg_layout

    def _form(self, tab: str, advanced: bool = False) -> QFormLayout:
        store = self._adv if advanced else self._forms
        if tab not in store:
            box = QGroupBox("Advanced" if advanced else "Parameters")
            if advanced:
                box.setCheckable(True)
                box.setChecked(False)
            f = QFormLayout()
            host = QWidget()
            host.setLayout(f)
            bl = QVBoxLayout(box)
            bl.addWidget(host)
            if advanced:
                box.toggled.connect(host.setVisible)
                host.setVisible(False)
            store[tab] = f
            self._tab(tab).addWidget(box)
        return store[tab]

    def _add_field(self, spec: FieldSpec, tab: str, form: Optional[QFormLayout] = None):
        if spec.key in EXCLUDE:
            return
        adv = any(spec.key == a or spec.key.startswith(a + ".") for a in ADVANCED)
        if form is None:
            form = self._form(tab, advanced=adv)
        if spec.kind == "group":
            box = QGroupBox(spec.label.replace("_", " "))
            box.setToolTip(spec.tooltip())
            if spec.optional:
                # anyOf[object, null|false]: ticked = the object, unticked = null / false
                box.setCheckable(True)
                inner = QWidget()
                f = QFormLayout(inner)
                f.setContentsMargins(0, 0, 0, 0)
                QVBoxLayout(box).addWidget(inner)
                box.toggled.connect(inner.setVisible)
                self.groups[spec.key] = box
                self._group_specs[spec.key] = spec
            else:
                f = QFormLayout(box)
            for c in spec.children:
                self._add_field(c, tab, form=f)
            if spec.optional:
                for k in _descendant_keys(spec):
                    self._group_of.setdefault(k, spec.key)
                box.setChecked(spec.default_on)
                inner.setVisible(spec.default_on)
                if spec.key == "input.mosaic":
                    self._build_mosaic_tools(f)
            form.addRow(box)
            self._rows[spec.key] = (form, None, box)
            return
        if spec.kind == "method":
            sel = MethodSelector(spec)
            self.methods[spec.key] = sel
            lab = _label(spec)
            form.addRow(lab, sel)
            self._rows[spec.key] = (form, lab, sel)
            return
        fw = FieldWidget(spec)
        self.fields[spec.key] = fw
        lab = _label(spec)
        form.addRow(lab, fw.row_widget)
        self._rows[spec.key] = (form, lab, fw.row_widget)

    def _build(self):
        sch = TB.schema().get("properties", {})
        for t in TAB_ORDER:
            self._tab(t)
        self._build_input_extras()
        # algorithm selector first on the Reconstruction tab
        rec = TB.section_props("reconstruction")
        algo_names = list((rec.get("algorithm") or {}).get("enum", []))
        algo_param_keys = set()
        for a in algo_names:
            d = TB.describe("algorithm", a)
            for p in d.get("params", []) or []:
                k = TB.algorithm_param_key(d, p["name"])
                if k.count(".") == 1:
                    algo_param_keys.add(k)
        if algo_names:
            spec = FieldSpec("reconstruction.algorithm", "algorithm", "method",
                             default=rec["algorithm"].get("default", "fbp"), choices=algo_names,
                             description=rec["algorithm"].get("description", ""), method_kind="algorithm")
            self.algorithm = MethodSelector(
                spec, param_key=lambda m, n: TB.algorithm_param_key(TB.describe("algorithm", m), n))
            box = QGroupBox("Algorithm")
            QVBoxLayout(box).addWidget(self.algorithm)
            self._tab("Reconstruction").addWidget(box)
        self._build_geometry_extras()
        for section, sp in sch.items():
            if section in SKIP_SECTIONS:
                continue
            tab = SECTION_TAB.get(section, "Run")
            props = sp.get("properties") or {}
            if not props:
                f = TB.field_from_schema(section, sp)
                if f is not None:
                    self._add_field(f, tab)
                continue
            for k, p in props.items():
                key = f"{section}.{k}"
                if key in ("reconstruction.algorithm",) or key in algo_param_keys:
                    continue
                f = TB.field_from_schema(key, p)
                if f is None:
                    continue
                if key == "preprocessing.phase_retrieval":
                    self._add_field(f, "Phase")
                    continue
                gform = self._geom_group_form(key)
                self._add_field(f, tab, form=gform)
        self._build_phase_note()
        self._build_output_extras()
        self._build_run_extras()
        gt = self.fields.get("geometry.type")
        if gt is not None:
            gt.widget.currentIndexChanged.connect(self._geometry_type_changed)
            self._update_geometry_visibility()
        for t in TAB_ORDER:
            self._tab(t).addStretch(1)

    # -- Input -------------------------------------------------------------
    def _build_input_extras(self):
        v = self._tab("Input")
        box = QGroupBox("Dataset (selected in the file list on the Main tab)")
        bl = QVBoxLayout(box)
        row = QHBoxLayout()
        self.input_file_label = QLabel("(no file selected)")
        self.input_file_label.setWordWrap(True)
        row.addWidget(self.input_file_label, 1)
        self.inspect_btn = QPushButton("Inspect")
        self.inspect_btn.setToolTip("tomograd inspect_dataset: shape, angles, flats/darks, "
                                    "stored energy / pixel size / lamino angle, hints")
        self.inspect_btn.clicked.connect(self.inspect_current)
        row.addWidget(self.inspect_btn)
        bl.addLayout(row)
        self.inspect_text = QPlainTextEdit()
        self.inspect_text.setReadOnly(True)
        self.inspect_text.setMinimumHeight(150)
        bl.addWidget(self.inspect_text)
        v.addWidget(box)

    def inspect_current(self):
        f = self.host.current_file()
        self.input_file_label.setText(f or "(no file selected)")
        if not f:
            self.inspect_text.setPlainText("Select a file in the Main tab first.")
            return
        self.inspect_text.setPlainText("inspecting ...")
        self._run(TB.tools().inspect_dataset, f, done=self._show_inspect, btn=self.inspect_btn)

    def _show_inspect(self, r):
        self.inspect_text.setPlainText(format_inspect(r))
        if r.get("ok") and r.get("path") and os.path.abspath(str(r.get("path"))) == os.path.abspath(
                self.host.current_file() or ""):
            self._apply_file_geometry(r)
        if r.get("ok") and r.get("synthetic"):
            self.host.log('<span style="color:orange;">tomograd: this file is SYNTHETIC '
                          '(attribute synthetic=true), not experimental data.</span>')

    # -- Input > mosaic ----------------------------------------------------
    def _build_mosaic_tools(self, form: QFormLayout):
        row = QHBoxLayout()
        b = QPushButton("Estimate offsets")
        b.setToolTip("tomograd find_mosaic_offsets with the tiles / pattern + grid above: reads a few views of every "
                     "tile, registers the overlaps and fills the offsets in (runs in a helper process; click again "
                     "to cancel)")
        self._bind(b, "find_mosaic_offsets", self.estimate_mosaic_offsets)
        row.addWidget(b)
        lb = QPushButton("Load mosaic config...")
        lb.setToolTip("a YAML file with input.mosaic (e.g. a tomograd config) or the mosaic mapping itself")
        lb.clicked.connect(lambda _=False: self.load_mosaic())
        row.addWidget(lb)
        row.addStretch(1)
        host = QWidget()
        host.setLayout(row)
        form.addRow(host)
        self.mosaic_result = QLabel("")
        self.mosaic_result.setWordWrap(True)
        self.mosaic_result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.mosaic_result)

    def mosaic_value(self, errors: List[str]) -> Dict[str, Any]:
        """The mosaic mapping of the Input tab (as if ticked)."""
        out: Dict[str, Any] = {}
        for key, fw in self.fields.items():
            if key.startswith("input.mosaic."):
                v, err = fw.value_or_error()
                if err:
                    errors.append(err)
                elif not fw.is_default(v):
                    TB.set_path(out, key[len("input.mosaic."):], v)
        return out

    def set_mosaic(self, m: Dict[str, Any]):
        for key, fw in self.fields.items():
            if key.startswith("input.mosaic."):
                fw.set(TB.get_path({"m": m}, "m." + key[len("input.mosaic."):], UNSET))
        if "input.mosaic" in self.groups:
            self.groups["input.mosaic"].setChecked(True)

    def estimate_mosaic_offsets(self):
        errs: List[str] = []
        m = self.mosaic_value(errs)
        if errs:
            self.host.log("<span style='color:red;'>" + "<br>".join(errs) + "</span>")
            return
        if not (m.get("tiles") or m.get("pattern")):
            self.mosaic_result.setText("<span style='color:red;'>give the tiles (list of paths) or a pattern + "
                                       "grid first</span>")
            return
        m.setdefault("offsets", "auto")
        req = {"op": "find_mosaic_offsets", "path": None, "kwargs": {"mosaic": m},
               "roots": [self.host.config_dir()]}
        if self.run_tool("find_mosaic_offsets", req, self._show_mosaic):
            self.mosaic_result.setText("registering the tiles ...")

    def _show_mosaic(self, r):
        if not r.get("ok"):
            e = r.get("error", {})
            self.mosaic_result.setText(f"<span style='color:red;'>find_mosaic_offsets failed: "
                                       f"{html.escape(str(e.get('message')))} - {html.escape(str(e.get('hint')))}</span>")
            self._log_tail(r)
            return
        self.set_mosaic(r.get("mosaic_config") or {})
        fr = r.get("full_coverage_rows")
        lines = [f"offsets {r.get('offsets')} ({r.get('offsets_source')}), mean score {r.get('mean_score')}, "
                 f"stitched {r.get('stitched_shape')}, fully covered rows {fr}"]
        lines += [str(h) for h in r.get("hints") or []][:-1]
        self.mosaic_result.setText(html.escape("\n".join(lines)).replace("\n", "<br>"))
        self.host.log("tomograd find_mosaic_offsets: " + html.escape(lines[0]))

    def load_mosaic(self, path: Optional[str] = None) -> bool:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self.tabs["Input"], "Load mosaic config",
                                                  self.host.params_dir() or os.getcwd(),
                                                  "YAML (*.yaml *.yml);;All files (*)")
        if not path:
            return False
        try:
            with open(path) as fh:
                d = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError) as e:
            self.host.log(f"<span style='color:red;'>cannot load {html.escape(path)}: {html.escape(str(e))}</span>")
            return False
        m = TB.get_path(d, "input.mosaic", None)
        m = m if isinstance(m, dict) else d.get("mosaic", d)
        if not isinstance(m, dict) or not (m.get("tiles") or m.get("pattern")):
            self.host.log(f"<span style='color:red;'>{html.escape(path)}: no input.mosaic with tiles / pattern</span>")
            return False
        self.set_mosaic(m)
        self.host.log(f"tomograd mosaic loaded: {path}")
        return True

    # -- Phase -------------------------------------------------------------
    def _build_phase_note(self):
        lab = QLabel("Units: distance [m], energy [keV], pixel size [m] (default: "
                     "geometry.detector_pixel_size_um or the value stored in the file), "
                     "delta/beta dimensionless. Phase retrieval runs only in the tomograd pipeline "
                     "(both Try and Full). Holotomography (multi-distance joint reconstruction) "
                     "is available from tomograd's Python API only. 'fused' (Paganin family + gridrec): the "
                     "filter is applied inside gridrec, so no phase-retrieved projections are written or "
                     "re-read (for volumes larger than memory; set tiling off, staging never).")
        lab.setWordWrap(True)
        lab.setStyleSheet("QLabel { color: gray; font-size: 9pt; }")
        self._tab("Phase").addWidget(lab)

    # -- Geometry / centre ------------------------------------------------
    def _build_geometry_extras(self):
        v = self._tab("Geometry")
        box = QGroupBox("Rotation centre (the value is the COR field on the Main tab)")
        g = QVBoxLayout(box)
        r1 = QHBoxLayout()
        self.fc_btn = QPushButton("Find centre")
        self.fc_btn.setToolTip("tomograd find_center with the selected method, cross-checked with phase "
                               "correlation and repeated on several rows (tilt check)")
        self._bind(self.fc_btn, "find_center", self.find_center)
        r1.addWidget(self.fc_btn)
        self.fc_method = QComboBox()
        for m, tip in center_methods():
            self.fc_method.addItem(m, m)
            self.fc_method.setItemData(self.fc_method.count() - 1, tip, Qt.ToolTipRole)
        self.fc_method.setToolTip("centre method of Find centre and of the automatic COR (Try / Full with "
                                  "COR 'auto'): cpr = conjugate-ray prediction (default), vo = Vo et al. "
                                  "2014, pc = 0/180 phase correlation")
        r1.addWidget(self.fc_method)
        r1.addWidget(QLabel("row"))
        self.fc_row = QSpinBox()
        self.fc_row.setRange(-1, 100000)
        self.fc_row.setValue(-1)
        self.fc_row.setSpecialValueText("middle")
        r1.addWidget(self.fc_row)
        r1.addWidget(QLabel("range"))
        self.fc_range = QLineEdit()
        self.fc_range.setPlaceholderText("auto, or  start, stop")
        self.fc_range.setToolTip("search range in detector pixels, e.g. 900, 1100 (axis far from the middle)")
        r1.addWidget(self.fc_range, 1)
        g.addLayout(r1)
        self.fc_result = QLabel("")
        self.fc_result.setWordWrap(True)
        self.fc_result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        g.addWidget(self.fc_result)
        r2 = QHBoxLayout()
        self.fc_use = QPushButton("Use as COR")
        self.fc_use.setEnabled(False)
        self.fc_use.clicked.connect(lambda: self.last_center is not None and self.host.set_cor(self.last_center))
        r2.addWidget(self.fc_use)
        r2.addStretch(1)
        g.addLayout(r2)
        # centre sweep + preview
        r3 = QHBoxLayout()
        self.sweep_btn = QPushButton("Centre sweep")
        self.sweep_btn.setToolTip("tomograd center_sweep: one slice for every listed centre, shown in "
                                  "the viewer (slider = centre)")
        self._bind(self.sweep_btn, "center_sweep", self.center_sweep)
        r3.addWidget(self.sweep_btn)
        self.sweep_centers = QLineEdit()
        self.sweep_centers.setPlaceholderText("e.g. 1020, 1022, 1024  or  1010:1030:2  (empty: COR +-5 px)")
        r3.addWidget(self.sweep_centers, 1)
        g.addLayout(r3)
        r4 = QHBoxLayout()
        self.preview_btn = QPushButton("Preview slice")
        self.preview_btn.setToolTip("tomograd preview_slice: one row through the real pipeline at the "
                                    "Main-tab COR, shown in the viewer")
        self._bind(self.preview_btn, "preview_slice", self.preview)
        r4.addWidget(self.preview_btn)
        r4.addWidget(QLabel("row"))
        self.preview_row = QSpinBox()
        self.preview_row.setRange(-1, 100000)
        self.preview_row.setValue(-1)
        self.preview_row.setSpecialValueText("middle")
        r4.addWidget(self.preview_row)
        r4.addStretch(1)
        g.addLayout(r4)
        v.addWidget(box)
        tbox = QGroupBox("Try (centre search of the Try button)")
        tf = QFormLayout(tbox)
        self.try_width = QDoubleSpinBox()
        self.try_width.setRange(0, 10000)
        self.try_width.setDecimals(2)
        self.try_width.setToolTip("half width of the centre search [px]: centres COR-w ... COR+w-step")
        self.try_step = QDoubleSpinBox()
        self.try_step.setRange(0.01, 1000)
        self.try_step.setDecimals(2)
        self.try_step.setToolTip("centre step [px]")
        self.try_nsino = QLineEdit()
        self.try_nsino.setToolTip("slice position as a fraction of the height (0..1), or a list [0.2, 0.8]")
        tf.addRow("search width [px]", self.try_width)
        tf.addRow("search step [px]", self.try_step)
        tf.addRow("slice (nsino, 0..1)", self.try_nsino)
        self._set_try(TRY_DEFAULTS)
        v.addWidget(tbox)
        self.geom_note = QLabel("geometry.type left at its default: a laminography angle stored in "
                                "the file switches to laminography automatically (see Input > Inspect).")
        self.geom_note.setWordWrap(True)
        self.geom_note.setStyleSheet("QLabel { color: gray; font-size: 9pt; }")
        v.addWidget(self.geom_note)

    def _set_try(self, d):
        self.try_width.setValue(float(d.get("center_search_width", TRY_DEFAULTS["center_search_width"])))
        self.try_step.setValue(float(d.get("center_search_step", TRY_DEFAULTS["center_search_step"])))
        self.try_nsino.setText(str(d.get("nsino", TRY_DEFAULTS["nsino"])))
        if hasattr(self, "fc_method"):
            i = self.fc_method.findData(d.get("center_method", TRY_DEFAULTS.get("center_method", "cpr")))
            self.fc_method.setCurrentIndex(max(i, 0))

    def try_settings(self) -> Dict[str, Any]:
        return {"center_search_width": self.try_width.value(),
                "center_search_step": self.try_step.value(),
                "nsino": self.try_nsino.text().strip() or "0.5",
                "center_method": self.fc_method.currentData() or "cpr"}

    def _geom_group_form(self, key: str) -> Optional[QFormLayout]:
        """Form of the type-specific Geometry group of ``key`` (created on first use), or None."""
        for title, caption, keys, types in GEOM_GROUPS:
            if key in keys:
                if title not in self.geom_boxes:
                    box = QGroupBox(title)
                    lay = QVBoxLayout(box)
                    cap = QLabel(caption)
                    cap.setWordWrap(True)
                    cap.setStyleSheet("QLabel { color: gray; font-size: 9pt; }")
                    lay.addWidget(cap)
                    host = QWidget()
                    f = QFormLayout(host)
                    f.setContentsMargins(0, 0, 0, 0)
                    lay.addWidget(host)
                    box._tg_form, box._tg_types = f, types
                    self.geom_boxes[title] = box
                    self._tab("Geometry").addWidget(box)
                return self.geom_boxes[title]._tg_form
        return None

    def _update_geometry_visibility(self, *_):
        gt = self.fields["geometry.type"].get()
        if gt is UNSET or gt is None:
            gt = self.fields["geometry.type"].spec.default
        for box in self.geom_boxes.values():
            box.setVisible(box._tg_types is None or gt in box._tg_types)
        self._update_geom_note()

    def _geometry_type_changed(self, *_):
        self._geom_from_file = None                        # chosen by the user: no automatic switching
        self._update_geometry_visibility()

    def _update_geom_note(self):
        lam = getattr(self, "_file_lamino", None)
        if self._geom_from_file:
            self.geom_note.setText(f"geometry.type: laminography preselected - the selected file stores a "
                                   f"laminography angle of {lam} deg (used while the lamino angle field is empty).")
        elif lam:
            self.geom_note.setText(f"The selected file stores a laminography angle of {lam} deg.")
        else:
            self.geom_note.setText("geometry.type left at its default: a laminography angle stored in the file "
                                   "switches to laminography automatically (see Input > Inspect).")

    def file_selected(self, path: Optional[str]):
        """A file was selected on the Main tab: read its metadata in a worker thread; a stored laminography
        angle preselects geometry.type laminography (while the type is at its default) and is shown."""
        self.input_file_label.setText(path or "(no file selected)")
        if not path or not os.path.exists(path):
            return
        self._selected = path
        self._run(TB.tools().inspect_dataset, path,
                  done=lambda r, p=path: p == self._selected and self._apply_file_geometry(r))

    def _apply_file_geometry(self, r: Dict[str, Any]):
        lam = None
        if r.get("ok"):
            lam = r.get("lamino_angle_deg")
            if lam is None:
                lam = ((r.get("reader") or {}).get("acquisition") or {}).get("lamino_angle_deg")
        self._file_lamino = lam if lam else None
        gt = self.fields.get("geometry.type")
        lam_fw = self.fields.get("geometry.lamino_angle")
        if gt is None:
            return
        cur = gt.get()
        auto_ok = self._geom_from_file or cur in (UNSET, gt.spec.default)
        if lam and auto_ok:
            self._set_type_quietly("laminography")
            self._geom_from_file = "laminography"
            if lam_fw is not None and isinstance(lam_fw.widget, QLineEdit):
                lam_fw.widget.setPlaceholderText(f"from the file: {lam}")
        elif self._geom_from_file and not lam:
            self._set_type_quietly(gt.spec.default)          # back to the default for a file without one
            self._geom_from_file = None
            if lam_fw is not None and isinstance(lam_fw.widget, QLineEdit):
                lam_fw.widget.setPlaceholderText("default (auto)")
        self._update_geometry_visibility()

    def _set_type_quietly(self, value):
        gt = self.fields["geometry.type"]
        gt.widget.blockSignals(True)
        gt.set(value)
        gt.widget.blockSignals(False)

    # -- helper-process jobs (find_center, preview, sweep, estimate, mosaic offsets) --------
    def _device_request(self) -> Dict[str, Any]:
        """``device`` (the host's explicit choice) or ``gpu`` (index; resolved in the helper process,
        so TomoGUI itself never initialises CUDA)."""
        dev = None
        try:
            dev = self.host.device()
        except Exception:
            pass
        if dev:
            return {"device": dev}
        gi = getattr(self.host, "gpu_index", None)
        try:
            return {"gpu": gi() if gi else None}
        except Exception:
            return {"gpu": None}

    def tool_request(self, op: str, f: Optional[str], **extra) -> Optional[Dict[str, Any]]:
        """Request for :mod:`tomogui.tomograd_call` with the tab overrides (None: parse errors, logged)."""
        ov, errs = self.overrides_checked()
        if errs:
            self.host.log("<span style='color:red;'>" + "<br>".join(errs) + "</span>")
            return None
        work = self.host.config_dir()
        req = {"op": op, "path": f, "overrides": ov, "work_dir": work, "roots": [work]}
        req.update(self._device_request())
        req.update(extra)
        return req

    def run_tool(self, name: str, request: Dict[str, Any], done: Callable[[Dict[str, Any]], None]) -> bool:
        """Start the helper process ``name`` (one at a time per name). Its button, if any, turns into
        Cancel until the job ends; ``done`` gets the result (not called when cancelled)."""
        if name in self._jobs:
            self.host.log(f"<span style='color:orange;'>tomograd {name}: already running</span>")
            return False
        job = TJ.ToolJob(request)
        job._t0 = time.monotonic()
        self._jobs[name] = job
        btn = self._buttons.get(name)
        if btn is not None:
            btn.setText("Cancel")
            btn.setStyleSheet("QPushButton { color: #c0392b; }")

        def _line(ln, name=name):
            if any(t in ln for t in ("WARNING", "ERROR", "Traceback", "Error:")):
                color = "red" if ("ERROR" in ln or "Error" in ln) else "orange"
                self.host.log(f"<span style='color:{color};'>[{name}] {html.escape(ln)}</span>")

        def _fin(r, name=name, job=job):
            self._jobs.pop(name, None)
            b = self._buttons.get(name)
            if b is not None:
                b.setText(b.property("tg_text") or b.text())
                b.setStyleSheet("")
                b.setEnabled(True)
            try:
                if (r.get("error") or {}).get("code") == "cancelled":
                    self.host.log(f"<span style='color:orange;'>tomograd {name}: cancelled</span>")
                    cb = self._on_cancel.pop(name, None)
                    if cb:
                        cb()
                else:
                    done(r)
            finally:
                job.deleteLater()
        job.line.connect(_line)
        job.done.connect(_fin)
        job.start()
        return True

    def cancel_tool(self, name: str) -> bool:
        job = self._jobs.get(name)
        if job is None:
            return False
        job.cancel()
        b = self._buttons.get(name)
        if b is not None:
            b.setText("Cancelling ...")
            b.setEnabled(False)
        return True

    def busy(self) -> List[str]:
        """Running helper processes (the short worker threads are not jobs to ask about)."""
        return list(self._jobs)

    def shutdown(self, wait_ms: int = 3000):
        """Window closing: stop every helper process (and its group) and let worker threads finish."""
        for job in list(self._jobs.values()):
            job._cancelled = True
            if job.proc is not None:
                TJ.stop_process_blocking(job.proc)
        for w in list(self._workers):
            w.wait(wait_ms)

    def _bind(self, btn: QPushButton, name: str, start: Callable[[], None]):
        """``btn`` starts ``start()``; while job ``name`` runs, it cancels it."""
        btn.setProperty("tg_text", btn.text())
        self._buttons[name] = btn

        def _clicked(*_):
            job = self._jobs.get(name)
            if job is not None:
                if time.monotonic() - getattr(job, "_t0", 0) > 0.7:     # a double click does not cancel
                    self.cancel_tool(name)
                return
            start()
        btn.clicked.connect(_clicked)

    def find_center(self):
        f = self.host.current_file()
        if not f:
            self.host.log("tomograd: select a file first")
            return
        kw = dict(method=self.fc_method.currentData() or "cpr")
        if self.fc_row.value() >= 0:
            kw["row"] = self.fc_row.value()
        rng = self.fc_range.text().strip()
        if rng:
            try:
                a, b = [float(x) for x in rng.replace(";", ",").split(",")[:2]]
                kw["search_range"] = [a, b]
            except ValueError:
                self.host.log("<span style='color:red;'>range must be 'start, stop'</span>")
                return
        req = self.tool_request("find_center", f, kwargs=kw)
        if req is None:
            return
        if self.run_tool("find_center", req, self._show_center):
            self.fc_result.setText("searching ... (Cancel stops it)")
            self._on_cancel["find_center"] = lambda: self.fc_result.setText("cancelled")

    def _show_center(self, r):
        txt = TB.format_find_center(r)
        if r.get("ok"):
            self.last_center = round(float(r["center"]), 2)
            self.fc_use.setEnabled(True)
            conf = r.get("confidence", "?")
            color = {"high": "green", "medium": "orange"}.get(conf, "red")
            h = txt.replace("\n", "<br>")
            self.fc_result.setText(f"<span style='color:{color}'><b>{h}</b></span>")
            self.host.log(f"tomograd find_center: {h}")
        else:
            self.fc_result.setText(f"<span style='color:red'>{html.escape(txt)}</span>")
            self.host.log(f"<span style='color:red;'>{html.escape(txt)}</span>")
            self._log_tail(r)

    def _log_tail(self, r):
        for ln in ((r.get("error") or {}).get("details") or {}).get("log_tail", [])[-8:]:
            self.host.log(f"<span style='color:gray;'>  {html.escape(str(ln))}</span>")

    def _parse_centers(self, txt: str, cor: Optional[float]) -> Optional[List[float]]:
        import numpy as np
        txt = txt.strip()
        if not txt:
            if cor is None:
                return None
            return [round(cor + d, 2) for d in range(-5, 6)]
        if ":" in txt:
            a, b, *s = [float(x) for x in txt.split(":")]
            step = s[0] if s else 1.0
            return [round(float(c), 3) for c in np.arange(a, b + step / 2, step)]
        return [float(x) for x in txt.replace(";", ",").split(",") if x.strip()]

    def center_sweep(self):
        f = self.host.current_file()
        if not f:
            self.host.log("tomograd: select a file first")
            return
        try:
            centers = self._parse_centers(self.sweep_centers.text(), self.host.current_cor())
        except ValueError:
            centers = None
        if not centers:
            self.host.log("<span style='color:red;'>centre sweep: give centres or set the COR</span>")
            return
        rows = None if self.preview_row.value() < 0 else [self.preview_row.value()]
        outdir = os.path.join(self.host.config_dir(), "sweeps")
        req = self.tool_request("center_sweep", f, kwargs=dict(centers=centers, rows=rows, output_dir=outdir,
                                                                 png=False))
        if req is None:
            return
        if self.run_tool("center_sweep", req, self._show_sweep):
            self.host.log(f"tomograd centre sweep: {len(centers)} centres {centers[0]} .. {centers[-1]}")

    def _show_sweep(self, r):
        if not r.get("ok"):
            e = r.get("error", {})
            self.host.log(f"<span style='color:red;'>centre sweep failed: {html.escape(str(e.get('message')))} - "
                          f"{html.escape(str(e.get('hint')))}</span>")
            self._log_tail(r)
            return
        paths = r.get("tiffs") or []
        self.host.log(f"tomograd centre sweep: {len(paths)} slice(s) in {r.get('elapsed_s')} s; "
                      f"{r.get('hint', '')}")
        self.host.show_images(paths, "centre sweep")

    def preview(self):
        f = self.host.current_file()
        if not f:
            self.host.log("tomograd: select a file first")
            return
        outdir = os.path.join(self.host.config_dir(), "previews")
        req = self.tool_request("preview_slice", f, kwargs=dict(
            row=None if self.preview_row.value() < 0 else self.preview_row.value(),
            center=self.host.current_cor(), output_dir=outdir))
        if req is not None:
            self.run_tool("preview_slice", req, self._show_preview)

    def _show_preview(self, r):
        if not r.get("ok"):
            e = r.get("error", {})
            self.host.log(f"<span style='color:red;'>preview failed: {html.escape(str(e.get('message')))} - "
                          f"{html.escape(str(e.get('hint')))}</span>")
            self._log_tail(r)
            return
        st = r.get("stats", {})
        bad = st.get("nan_or_inf", 0)
        self.host.log(f"tomograd preview: row {r.get('row')}, centre {r.get('center_used')}, "
                      f"{r.get('algorithm')}/{r.get('filter')}, {r.get('elapsed_s')} s"
                      + (f" <span style='color:red;'>{bad} NaN/Inf pixels</span>" if bad else ""))
        for w in r.get("warnings") or []:
            self.host.log(f"<span style='color:orange;'>preview: {html.escape(str(w))}</span>")
        self.host.show_images(r.get("tiffs") or [], "preview")

    # -- Output ------------------------------------------------------------
    def _build_output_extras(self):
        v = self._tab("Output")
        self.overwrite_box = QCheckBox("Overwrite existing outputs (as TomoCuPy does)")
        self.overwrite_box.setToolTip("On (default, as in TomoCuPy mode): Full replaces the existing "
                                      "reconstruction of the scan. Off: Full refuses to replace it. "
                                      "The raw data are never touched. Not saved with the parameters.")
        self.overwrite_box.setChecked(True)
        self.overwrite_box.toggled.connect(self._confirm_overwrite)
        v.addWidget(self.overwrite_box)
        lab = QLabel("Full writes &lt;Recon Folder&gt;/&lt;scan&gt;_rec.h5 (/exchange/data; hdf5), "
                     "&lt;scan&gt;_rec.zarr (zarr / ome-zarr) or &lt;scan&gt;_rec/ (tiff), so View Full "
                     "finds it; the complete tomograd config is saved next to it as "
                     "&lt;scan&gt;_rec.tomograd.yaml.")
        lab.setWordWrap(True)
        lab.setStyleSheet("QLabel { color: gray; font-size: 9pt; }")
        v.addWidget(lab)

    def _confirm_overwrite(self, on):
        if not on:
            return
        ans = QMessageBox.question(
            self.tabs["Output"], "Overwrite outputs?",
            "Existing tomograd output volumes will be replaced by Full reconstructions "
            "(the raw data are never touched). Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            self.overwrite_box.blockSignals(True)
            self.overwrite_box.setChecked(False)
            self.overwrite_box.blockSignals(False)

    # -- Run ---------------------------------------------------------------
    def _build_run_extras(self):
        v = self._tab("Run")
        lab = QLabel("Try / Full / batch on the Main tab run tomograd with these tabs "
                     "(executable tomogui-tomograd). Check the configuration here first.")
        lab.setWordWrap(True)
        v.addWidget(lab)
        r = QHBoxLayout()
        self.run_buttons: Dict[str, QPushButton] = {}
        for text, slot, tip in (
            ("Validate", self.validate, "tomograd validate_config for the selected file"),
            ("Estimate resources", self.estimate, "memory per chunk, disk, rough time (runs in a helper "
                                                  "process; click again to cancel)"),
            ("Verify output", self.verify, "tomograd verify of the finished reconstruction of the selected "
                                           "file: completeness, checksums, NaN/Inf, outlier chunks (pass / fail)"),
            ("Show YAML", self.show_yaml, "the complete config that Full would run"),
            ("Save YAML...", self.save_yaml, "save the complete tomograd config"),
            ("Load YAML...", self.load_yaml, "load a tomograd config into the tabs"),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            if slot == self.estimate:
                self._bind(b, "estimate_resources", self.estimate)
            elif slot == self.verify:
                self._bind(b, "verify_reconstruction", self.verify)
            else:
                b.clicked.connect(lambda _=False, slot=slot: slot())
            self.run_buttons[text] = b
            r.addWidget(b)
        v.addLayout(r)
        # hand-off to the command line (HPC: Aurora, Polaris, clusters run `tomograd recon`, not the GUI)
        cli = QGroupBox("Command line / HPC")
        cl = QVBoxLayout(cli)
        r2 = QHBoxLayout()
        self.cli_btn = QPushButton("Save config for CLI...")
        self.cli_btn.setToolTip("write the exact config of these tabs for the selected file (input, output and "
                                "centre filled in), validated by tomograd, for `tomograd recon` on a "
                                "workstation or an HPC system")
        self.cli_btn.clicked.connect(lambda _=False: self.save_cli_config())
        r2.addWidget(self.cli_btn)
        r2.addWidget(QLabel("MPI ranks"))
        self.cli_ranks = QSpinBox()
        self.cli_ranks.setRange(1, 100000)
        self.cli_ranks.setValue(4)
        self.cli_ranks.setToolTip("ranks of the mpiexec example (typically one per GPU / GPU tile)")
        self.cli_ranks.valueChanged.connect(lambda *_: self._show_cli_commands(self._cli_path))
        r2.addWidget(self.cli_ranks)
        r2.addStretch(1)
        cl.addLayout(r2)
        self.cli_text = QPlainTextEdit()
        self.cli_text.setReadOnly(True)
        self.cli_text.setMaximumHeight(90)
        self._cli_path = None
        self._show_cli_commands(None)
        cl.addWidget(self.cli_text)
        note = QLabel("Batch scheduler scripts (PBS on Aurora / Polaris): see tomograd's docs/guide/hpc_alcf.md.")
        note.setWordWrap(True)
        note.setStyleSheet("QLabel { color: gray; font-size: 9pt; }")
        cl.addWidget(note)
        v.addWidget(cli)
        self.issue_list = QListWidget()
        self.issue_list.setMinimumHeight(110)
        v.addWidget(self.issue_list)
        self.run_text = QPlainTextEdit()
        self.run_text.setReadOnly(True)
        self.run_text.setMinimumHeight(140)
        v.addWidget(self.run_text)

    @staticmethod
    def cli_commands(path: str, ranks: int = 4) -> List[str]:
        import shlex
        q = shlex.quote(path)
        return [f"tomograd recon {q}",
                f"mpiexec -n {int(ranks)} tomograd recon {q} --set distributed.enabled=true"]

    def _show_cli_commands(self, path: Optional[str]):
        self._cli_path = path
        if not path:
            self.cli_text.setPlainText("Save a config first; the commands to run it appear here:\n"
                                       "  tomograd recon <file>.yaml\n"
                                       "  mpiexec -n N tomograd recon <file>.yaml --set distributed.enabled=true")
            return
        c = self.cli_commands(path, self.cli_ranks.value())
        self.cli_text.setPlainText(f"# single process (one GPU, or every GPU of the node with runtime.devices)\n"
                                   f"{c[0]}\n# MPI (one rank per GPU)\n{c[1]}")

    # -- the complete config (built and validated in a worker thread) ---------
    def _config_inputs(self, f: Optional[str] = None):
        """(file, flat overrides, output path, centre) on the GUI thread, or None (issues shown)."""
        f = f or self.host.current_file()
        if not f:
            self.issue_list.clear()
            self.issue_list.addItem("select a file in the Main tab first")
            return None
        ov, errs = self.overrides_checked()
        if errs:
            self._show_issues(errs, [])
            return None
        return f, ov, self.host.output_path(f, self.output_format()), self.host.current_cor()

    @staticmethod
    def make_full_config(f: str, ov: Dict[str, Any], out: str, cor: Optional[float],
                         validate: bool = False, overwrite: bool = False) -> Dict[str, Any]:
        """The config Full runs (worker thread): ``{"ok", "config", "validation"}`` or a tool error."""
        try:
            cfg = TB.build_config(f, out, ov)
        except RuntimeError as e:
            return {"ok": False, "error": {"code": "config_invalid", "message": str(e), "hint": ""}}
        if cor is not None:
            cfg["geometry"]["rotation_center"] = cor
        if cfg["output"].get("format") in ("hdf5",):
            cfg["output"]["dataset"] = "/exchange/data"
        r = {"ok": True, "config": cfg}
        if validate:
            _with_roots(os.path.dirname(os.path.dirname(os.path.abspath(out))))
            r["validation"] = TB.tools().validate_config(cfg, overwrite=overwrite)
        return r

    def full_config_async(self, done: Callable[[Optional[Dict[str, Any]], Dict[str, Any]], None],
                          validate: bool = False, f: Optional[str] = None, btn: Optional[QPushButton] = None):
        """Build (and optionally validate) the complete config off the GUI thread; ``done(cfg, result)``
        on the GUI thread (``cfg`` None on failure, issues already shown)."""
        inp = self._config_inputs(f)
        if inp is None:
            return None
        f, ov, out, cor = inp

        def _fin(r):
            if not r.get("ok"):
                e = r.get("error", {})
                self._show_issues([f"{e.get('message')} {e.get('hint') or ''}".strip()], [])
                done(None, r)
                return
            done(r["config"], r)
        return self._run(self.make_full_config, f, ov, out, cor, validate=validate,
                         overwrite=self.overwrite_box.isChecked(), done=_fin, btn=btn)

    def preflight(self, f: str, kind: str = "full") -> bool:
        """Validate the config of these tabs for ``f`` before Try / Full / batch launch a process (worker thread;
        the event loop keeps running while it waits). Errors are listed on the Run tab, framed on their field,
        logged and shown in a (non-modal) message box; returns False then and nothing is started."""
        from PyQt5.QtCore import QEventLoop
        res: Dict[str, Any] = {}
        loop = QEventLoop()

        def _done(cfg, r):
            res["cfg"], res["r"] = cfg, r
            loop.quit()
        w = self.full_config_async(_done, validate=True, f=f)
        if w is None:                                   # unparsable values (already shown)
            errs = [self.issue_list.item(i).text() for i in range(self.issue_list.count())]
            self._preflight_failed(f, errs or ["the tomograd tabs contain values that cannot be parsed"])
            return False
        if "r" not in res:
            loop.exec_()
        if res.get("cfg") is None:
            e = (res.get("r") or {}).get("error", {})
            self._preflight_failed(f, [f"{e.get('message')} {e.get('hint') or ''}".strip()])
            return False
        errs, warns = self._validation_issues(res["r"])
        if kind == "try":                               # the Try writes slices, not the Full's output volume
            errs = [e for e in errs if not str(e).startswith("output")]
        if errs:
            self._show_issues(errs, warns)
            self._preflight_failed(f, errs)
            return False
        return True

    def _preflight_failed(self, f: str, errs: List[str]):
        name = os.path.basename(f or "")
        self.host.log(f"<span style='color:red;'>tomograd: not started for {html.escape(name)} - the "
                      f"configuration is invalid:<br>" + "<br>".join(html.escape(str(e)) for e in errs)
                      + "<br>(fix the fields framed in red; Run tab lists the issues)</span>")
        box = QMessageBox(QMessageBox.Warning, "tomograd: invalid configuration",
                          f"Not started for {name}:\n\n" + "\n".join(f"- {e}" for e in errs[:8])
                          + "\n\nFix the fields framed in red (the Run tab lists every issue).",
                          QMessageBox.Ok, self.tabs.get("Run"))
        box.setModal(False)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()
        self._last_preflight_box = box

    def full_config(self, f: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Synchronous variant (scripts and tests; reads the file's metadata on the calling thread)."""
        inp = self._config_inputs(f)
        if inp is None:
            return None
        r = self.make_full_config(*inp)
        if not r.get("ok"):
            self._show_issues([r["error"]["message"]], [])
            return None
        return r["config"]

    def output_format(self) -> str:
        fw = self.fields.get("output.format")
        v = fw.get() if fw else "auto"
        return "hdf5" if v in (UNSET, None, "auto") else v

    def _validation_issues(self, r: Dict[str, Any]):
        v = r.get("validation") or {}
        if not v.get("ok"):
            e = v.get("error", {})
            return [f"{e.get('message')} - {e.get('hint')}"], []
        return (list(v.get("errors") or []) + list(v.get("safety_errors") or []),
                list(v.get("warnings") or []))

    def validate(self):
        def _done(cfg, r):
            if cfg is None:
                return
            errs, warns = self._validation_issues(r)
            self._show_issues(errs, warns)
            if not errs:
                self.issue_list.insertItem(0, QListWidgetItem("config valid"))
        self.issue_list.clear()
        self.issue_list.addItem("validating ...")
        return self.full_config_async(_done, validate=True, btn=self.run_buttons.get("Validate"))

    def _show_issues(self, errors: List[str], warnings: List[str]):
        self.issue_list.clear()
        for fw in self.fields.values():
            fw.set_issue(None)
        keys = list(self.fields) + list(self.methods) + ["reconstruction.algorithm"]
        for level, items in (("error", errors), ("warning", warnings)):
            for msg in items:
                it = QListWidgetItem(f"{level}: {msg}")
                it.setForeground(Qt.red if level == "error" else Qt.darkYellow)
                self.issue_list.addItem(it)
                k = TB.match_issue_key(msg, keys)
                # also every other field the message names ("geometry.type vector needs geometry.vectors_file")
                for other in TB.keys_mentioned(msg, list(self.fields)):
                    if other != k and (level == "error" or "border" not in self.fields[other].widget.styleSheet()):
                        self.fields[other].set_issue(msg, level)
                if k and k in self.fields:
                    self.fields[k].set_issue(msg, level)
                elif k and k in self.methods:
                    self.methods[k].combo.setStyleSheet(
                        f"border: 2px solid {'#d9534f' if level == 'error' else '#f0ad4e'};")
                    self.methods[k].combo.setToolTip(msg)

    def estimate(self):
        inp = self._config_inputs()
        if inp is None:
            return
        f, ov, out, cor = inp
        if self.output_format() == "hdf5":
            ov = dict(ov, **{"output.dataset": "/exchange/data"})
        req = self.tool_request("estimate_resources", f, overrides=ov, output=out, center=cor,
                                roots=[os.path.dirname(os.path.abspath(out)), self.host.config_dir()])
        if req is None:
            return
        if self.run_tool("estimate_resources", req, lambda r: self.run_text.setPlainText(TB.format_estimate(r))):
            self.run_text.setPlainText("estimating ... (click Estimate resources again to cancel)")

    def verify(self):
        f = self.host.current_file()
        if not f:
            self.run_text.setPlainText("select a file in the Main tab first")
            return
        out = self.host.output_path(f, self.output_format())
        if not os.path.exists(out):
            self.run_text.setPlainText(f"no reconstruction to verify yet: {out}")
            return
        req = self.tool_request("verify_reconstruction", f, output=out,
                                roots=[os.path.dirname(os.path.abspath(out)), self.host.config_dir()])
        if req is None:
            return
        if self.run_tool("verify_reconstruction", req, lambda r: self.run_text.setPlainText(TB.format_verify(r))):
            self.run_text.setPlainText("verifying ... (click Verify output again to cancel)")

    def show_yaml(self):
        def _done(cfg, r):
            if cfg is not None:
                self.run_text.setPlainText(yaml.safe_dump(cfg, sort_keys=False))
        self.run_text.setPlainText("building the config ...")
        return self.full_config_async(_done, btn=self.run_buttons.get("Show YAML"))

    def _ask_path(self, title: str, stem: str) -> Optional[str]:
        start = self.host.params_dir() or os.getcwd()
        path, _ = QFileDialog.getSaveFileName(
            self.tabs["Run"], title, os.path.join(start, f"{stem}_{datetime.now():%Y%m%d_%H%M%S}.yaml"),
            "YAML (*.yaml *.yml)")
        return path or None

    def _write_yaml(self, path: str, cfg: Dict[str, Any], header: str) -> bool:
        try:
            with open(path, "w") as fh:
                fh.write(header)
                yaml.safe_dump(cfg, fh, sort_keys=False)
        except OSError as e:
            self.host.log(f"<span style='color:red;'>cannot write {html.escape(path)}: {e.strerror}</span>")
            return False
        return True

    def save_yaml(self, path: Optional[str] = None, done: Optional[Callable[[Optional[str]], None]] = None):
        """Save the complete config (built in a worker thread); returns the worker (None: nothing started)."""
        path = path or self._ask_path("Save tomograd config", "tomograd_config")
        if not path:
            return None

        def _done(cfg, r):
            ok = cfg is not None and self._write_yaml(
                path, cfg, "# tomograd config written by TomoGUI (run: tomograd recon <this file>)\n")
            if ok:
                self.host.log(f"tomograd config saved: {path}")
            if done:
                done(path if ok else None)
        return self.full_config_async(_done, btn=self.run_buttons.get("Save YAML..."))

    def save_cli_config(self, path: Optional[str] = None, done: Optional[Callable[[Optional[str]], None]] = None):
        """Write the exact, validated config for ``tomograd recon`` (input, output, centre filled in) and
        show the equivalent single-process and MPI command lines."""
        path = path or self._ask_path("Save tomograd config for the command line", "tomograd_recon")
        if not path:
            return None

        def _done(cfg, r):
            if cfg is None:
                if done:
                    done(None)
                return
            errs, warns = self._validation_issues(r)
            self._show_issues(errs, warns)
            if errs:
                self.host.log("<span style='color:red;'>config for the CLI not saved: fix the errors on the "
                              "Run tab first</span>")
                if done:
                    done(None)
                return
            c = cfg["geometry"].get("rotation_center")
            ok = self._write_yaml(path, cfg, f"# tomograd config written by TomoGUI for "
                                             f"{os.path.basename(cfg['input']['path'])} (validated)\n"
                                             f"# run: tomograd recon {os.path.basename(path)}\n"
                                             f"# MPI: mpiexec -n N tomograd recon {os.path.basename(path)} "
                                             f"--set distributed.enabled=true\n")
            if ok:
                self.issue_list.insertItem(0, QListWidgetItem(f"config valid; saved for the CLI: {path}"))
                self._show_cli_commands(path)
                self.host.log(f"tomograd CLI config saved: {path} (centre {c}); run: "
                              f"{html.escape(self.cli_commands(path, self.cli_ranks.value())[0])}")
                if c is None:
                    self.host.log("<span style='color:orange;'>no COR set on the Main tab: the config uses "
                                  "tomograd's default centre (n_cols-1)/2</span>")
            if done:
                done(path if ok else None)
        return self.full_config_async(_done, validate=True, btn=self.cli_btn)

    def load_yaml(self, path: Optional[str] = None):
        if not path:
            start = self.host.params_dir() or os.getcwd()
            path, _ = QFileDialog.getOpenFileName(self.tabs["Run"], "Load tomograd config", start,
                                                  "YAML (*.yaml *.yml);;All files (*)")
        if not path:
            return False
        try:
            with open(path) as fh:
                cfg = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError) as e:
            self.host.log(f"<span style='color:red;'>cannot load {html.escape(path)}: {html.escape(str(e))}</span>")
            return False
        self.set_from_config(cfg)
        c = TB.get_path(cfg, "geometry.rotation_center", None)
        if isinstance(c, (int, float)):
            self.host.set_cor(float(c))
        self.host.log(f"tomograd config loaded: {path}")
        return True

    # ------------------------------------------------------------ state
    def overrides_checked(self):
        """(flat overrides of the non-default values, parse errors)."""
        errors: List[str] = []
        ov: Dict[str, Any] = {}
        whole: Dict[str, Dict[str, Any]] = {}             # optional groups emitted as one mapping
        for gkey, box in self.groups.items():
            g = self._group_specs[gkey]
            if box.isChecked() and not g.default_on:
                whole[gkey] = {}
                ov[gkey] = whole[gkey]
            elif not box.isChecked() and g.default_on:
                ov[gkey] = g.off_value
        for key, fw in self.fields.items():
            gkey = self._group_of.get(key)
            if gkey is not None and gkey not in whole and (
                    not self.groups[gkey].isChecked() or not self._group_specs[gkey].default_on):
                continue                                    # unticked group: children not used
            v, err = fw.value_or_error()
            if err:
                errors.append(err)
                continue
            if fw.is_default(v):
                continue
            if gkey in whole:
                TB.set_path(whole[gkey], key[len(gkey) + 1:], v)
            else:
                ov[key] = v
        m = ov.get("input.mosaic")
        if isinstance(m, dict) and isinstance(m.get("tiles"), list):     # tile paths: absolute too
            m["tiles"] = [dict(t, path=TB.normalize_path(t["path"])) if isinstance(t, dict) and "path" in t
                          else TB.normalize_path(t) if isinstance(t, str) else t for t in m["tiles"]]
        if self._geom_from_file and ov.get("geometry.type") == self._geom_from_file:
            ov.pop("geometry.type")             # preselected from the file metadata: default_config sets it per file
        for key, sel in self.methods.items():
            m = sel.method()
            params = sel.param_values(errors)
            if m != sel.spec.default or params:
                ov[key] = {"method": m, "params": params}
        if self.algorithm is not None:
            m = self.algorithm.method()
            if m != self.algorithm.spec.default:
                ov["reconstruction.algorithm"] = m
            for name, val in self.algorithm.param_values(errors).items():
                ov[TB.algorithm_param_key(TB.describe("algorithm", m), name)] = val
        return ov, errors

    def overrides(self) -> Dict[str, Any]:
        return self.overrides_checked()[0]

    def set_from_config(self, cfg: Dict[str, Any]):
        """Set every widget from a (partial or complete) config; missing keys -> default."""
        for key, fw in self.fields.items():
            fw.set(TB.get_path(cfg, key, UNSET))
        for key, sel in self.methods.items():
            v = TB.get_path(cfg, key, UNSET)
            v = TB.normalize_method(None if v is UNSET else v)
            sel.set_value(v["method"], v["params"])
        for gkey, box in self.groups.items():
            v = TB.get_path(cfg, gkey, UNSET)
            on = self._group_specs[gkey].default_on if v is UNSET else (isinstance(v, dict) or v is True)
            box.setChecked(on)
        if self.algorithm is not None:
            m = TB.get_path(cfg, "reconstruction.algorithm", self.algorithm.spec.default)
            idx = self.algorithm.combo.findData(m)
            if idx >= 0:
                self.algorithm.combo.setCurrentIndex(idx)
            d = TB.describe("algorithm", self.algorithm.method())
            vals = {}
            for name in self.algorithm.params:
                vals[name] = TB.get_path(cfg, TB.algorithm_param_key(d, name), UNSET)
            for name, fw in self.algorithm.params.items():
                fw.set(vals[name])
            # reconstruction.params entries the algorithm does not describe -> its "other params" field
            rp = TB.get_path(cfg, "reconstruction.params", {}) or {}
            known = {TB.algorithm_param_key(d, n) for n in self.algorithm.params}
            self.algorithm.set_extra({k: v for k, v in (rp.items() if isinstance(rp, dict) else [])
                                      if f"reconstruction.params.{k}" not in known})
        if "geometry.type" in self.fields:
            self._update_geometry_visibility()

    def get_state(self) -> Dict[str, Any]:
        """JSON-serialisable state for TomoGUI's params files."""
        return {"overrides": self.overrides(), "try": self.try_settings()}

    def set_state(self, state: Dict[str, Any]):
        state = state or {}
        self.set_from_config(TB.expand(state.get("overrides") or {}))
        self._set_try(state.get("try") or TRY_DEFAULTS)
        self.mark_loaded()

    def mark_loaded(self):
        """The current values are the reference for :meth:`edited_since_load`."""
        self._loaded_ov = self.overrides_checked()[0]

    def edited_since_load(self) -> bool:
        """True when the user changed a value since the last :meth:`set_state` / :meth:`mark_loaded`."""
        return self.overrides_checked()[0] != getattr(self, "_loaded_ov", {})

    # ------------------------------------------------------------ runner
    def write_runner_config(self) -> Optional[str]:
        """Partial config (non-default values) for tomogui-tomograd; returns the path."""
        ov, errs = self.overrides_checked()
        if errs:
            self.host.log("<span style='color:red;'>tomograd parameters: " + "; ".join(errs) + "</span>")
            return None
        d = self.host.config_dir()
        path = os.path.join(d, f"tomogui_{datetime.now():%Y%m%d_%H%M%S_%f}.yaml")
        try:
            os.makedirs(d, exist_ok=True)
            with open(path, "w") as fh:
                fh.write("# partial tomograd config from TomoGUI (non-default values); "
                         "tomogui-tomograd completes it per file with tomograd's default_config\n")
                yaml.safe_dump(TB.expand(ov), fh, sort_keys=False)
        except OSError as e:
            self.host.log(f"<span style='color:red;'>Cannot write the tomograd config to {d}: {e.strerror}. "
                          "Choose a writable Recon Folder.</span>")
            return None
        return path

    def runner_args(self) -> List[str]:
        """Flags appended to the Try / Full command in tomograd mode."""
        path = self.write_runner_config()
        if path is None:
            return ["--tomograd-config-error"]
        t = self.try_settings()
        args = ["--tomograd-config", path,
                "--center-search-width", str(t["center_search_width"]),
                "--center-search-step", str(t["center_search_step"]),
                "--center-method", str(t.get("center_method", "cpr"))]
        auto = getattr(self.host, "auto_nsino", None)
        if not (auto and auto()):          # Main-tab "Auto nsino" injects --nsino itself
            args += ["--nsino", str(t["nsino"])]
        if self.overwrite_box.isChecked():
            args.append("--overwrite")
        return args

    # ------------------------------------------------------------ worker
    def _run(self, fn, *a, done=None, _roots=None, btn: Optional[QPushButton] = None, **kw):
        """Short in-process call (config building, validation, inspect: metadata only) in a QThread;
        ``btn`` is disabled ("Running ...") until it ends. Data / GPU work goes to :meth:`run_tool`."""
        if _roots:
            _with_roots(_roots)
        if btn is not None:
            if not btn.isEnabled():
                return None                                  # already running: no double launch
            btn.setProperty("tg_idle", btn.text())
            btn.setEnabled(False)
            btn.setText("Running ...")
        w = ToolWorker(fn, *a, **kw)
        self._workers.append(w)

        def _fin(r, w=w):
            if btn is not None:
                btn.setText(btn.property("tg_idle") or btn.text())
                btn.setEnabled(True)
            try:
                if done:
                    done(r)
            except Exception as e:                           # shown, not swallowed
                self.host.log(f"<span style='color:red;'>tomograd: {html.escape(type(e).__name__)}: "
                              f"{html.escape(str(e))}</span>")
            finally:
                if w in self._workers:
                    self._workers.remove(w)
        w.done.connect(_fin)
        w.start()
        return w

    def wait_idle(self, timeout_s: float = 120.0) -> bool:
        """Process events until no worker / helper job is left (tests, scripts)."""
        from PyQt5.QtWidgets import QApplication
        t0 = time.monotonic()
        while self._workers or self._jobs:
            QApplication.processEvents()
            time.sleep(0.01)
            if time.monotonic() - t0 > timeout_s:
                return False
        QApplication.processEvents()
        return True


def _descendant_keys(spec: FieldSpec) -> List[str]:
    out = []
    for c in spec.children:
        out.append(c.key)
        out += _descendant_keys(c)
    return out


def _with_roots(path: str):
    """Allow tomograd's agent tools to write below ``path`` (TOMOGRAD_AGENT_OUTPUT_ROOTS)."""
    path = os.path.abspath(path)
    cur = [p for p in os.environ.get("TOMOGRAD_AGENT_OUTPUT_ROOTS", "").split(os.pathsep) if p]
    if path not in cur:
        os.environ["TOMOGRAD_AGENT_OUTPUT_ROOTS"] = os.pathsep.join(cur + [path])


def format_inspect(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        e = r.get("error", {})
        return f"inspect_dataset failed: {e.get('message')}\nhint: {e.get('hint')}"
    sh = r.get("shape", {})
    rd = r.get("reader", {}) or {}
    acq = rd.get("acquisition", {}) or {}
    ang = r.get("angles", {}) or {}
    lines = [
        f"file: {r.get('path')}  ({r.get('format')}, {r.get('dtype')})",
        f"shape [view, row, col]: {sh.get('views')} x {sh.get('rows')} x {sh.get('cols')}",
        f"angles: {ang.get('count')} ({ang.get('unit_in_file')}), {ang.get('first_deg')} .. "
        f"{ang.get('last_deg')} deg, step {ang.get('step_deg_median')}, range ~{ang.get('likely_range_deg')} deg"
        + ("" if ang.get("uniform", True) else ", NON-UNIFORM"),
        f"flats: {'yes (%s)' % r.get('flats', {}).get('count') if r.get('flats', {}).get('present') else 'no'}   "
        f"darks: {'yes (%s)' % r.get('darks', {}).get('count') if r.get('darks', {}).get('present') else 'no'}",
        f"energy: {acq.get('energy_keV')} keV   pixel size: {acq.get('pixel_size_m')} m   "
        f"propagation distance: {acq.get('propagation_distance_m')} m",
        f"stored rotation axis: {acq.get('rotation_axis_px')} px   lamino angle: {acq.get('lamino_angle_deg')} deg",
        f"storage chunks: {r.get('storage_chunks')}",
    ]
    if r.get("synthetic"):
        lines.append("SYNTHETIC DATA (attribute synthetic=true) - not experimental")
    for h in r.get("hints") or []:
        lines.append(f"hint: {h}")
    for w in r.get("warnings") or []:
        lines.append(f"warning: {w}")
    return "\n".join(lines)
