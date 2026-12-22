import os, sys, glob, json, shutil, shlex, time, html
import importlib.util

# HDF5 file locking on NFS is broken (returns EAGAIN even when nothing holds
# the file). Disable it globally in this process AND its subprocesses BEFORE
# any h5py import can pick up the default. Every subsequent QProcess inherits
# this via os.environ.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np

# Disable vsync for better remote performance
if 'vblank_mode' not in os.environ:
    os.environ['vblank_mode'] = '0'

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QTextEdit, QLineEdit, QLabel, QProgressBar,
    QComboBox, QSlider, QGroupBox, QSizePolicy, QMessageBox,
    QTabWidget, QFormLayout, QCheckBox, QSpinBox, QDoubleSpinBox,
    QScrollArea, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,QFrame,
    QDialog, QSplitter
)
from PyQt5.QtCore import Qt, QEvent, QProcess, QEventLoop, QSize, QProcessEnvironment, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from pathlib import Path

from PIL import Image
import h5py, json
from datetime import datetime

# VisPy for fast GPU-accelerated rendering
try:
    from vispy import scene, app
    from vispy.scene import visuals
    from vispy.color import get_colormaps
    # Use Qt5 backend which is most stable
    try:
        app.use_app('pyqt5')
    except:
        pass
    VISPY_AVAILABLE = True
except ImportError:
    print("Warning: VisPy not available. Install with: pip install vispy")
    print("Falling back to slower rendering...")
    VISPY_AVAILABLE = False

# Auto-detect SSH X11 forwarding: VisPy/OpenGL context creation fails without VirtualGL.
# VirtualGL sets VGL_DISPLAY; absent that, fall back to the pyqtgraph software renderer.
if VISPY_AVAILABLE:
    _is_ssh = bool(os.environ.get('SSH_CONNECTION') or
                    os.environ.get('SSH_CLIENT') or
                    os.environ.get('SSH_TTY'))
    _has_vgl = bool(os.environ.get('VGL_DISPLAY') or os.environ.get('VGL_ISACTIVE'))
    if _is_ssh and not _has_vgl:
        print("SSH X11 forwarding detected: switching to pyqtgraph renderer (VisPy/OpenGL unavailable)")
        VISPY_AVAILABLE = False
    # Qt's vnc / offscreen / webgl platforms give no OpenGL context either.
    elif os.environ.get('QT_QPA_PLATFORM', 'xcb').split(':')[0] in ('vnc', 'offscreen', 'webgl', 'minimal'):
        print("Non-X11 Qt platform: using the pyqtgraph renderer")
        VISPY_AVAILABLE = False

# PyQtGraph: pure-software renderer that works over SSH X11 forwarding
try:
    import pyqtgraph as pg
    import matplotlib as _mpl
    pg.setConfigOptions(useOpenGL=False, imageAxisOrder='row-major')
    PG_AVAILABLE = True
except ImportError:
    PG_AVAILABLE = False

from .theme_manager import ThemeManager
from .chatbot import ChatBotDialog
from .hdf5_viewer import HDF5ImageDividerDialog
from .batch_progress_window import ProgressWindow, JobQueueWindow
from .headless import (detect_blocked_views, format_blocked_views,
                       sample_recon_volume, crop_box_from_sample, crop_is_noop,
                       apply_crop, nsino_from_projections,
                       rows_from_projection, register_projections,
                       aligned_path_of, ALIGN_SUFFIX,
                       recon_exe, is_recon_exe, resolve_backend, RECON_BACKENDS)
from .claude_panel import ClaudePanel
from . import tomograd_compat as TC


class SyncWatcher(QThread):
    """Background thread that monitors a folder for new, fully-written HDF5 files.

    Completeness is determined by opening the HDF5 file and checking that
    /exchange/data has the same number of frames as /exchange/theta.
    This is robust against pauses during acquisition that would fool a
    simple file-size stability check.
    """
    new_file_ready = pyqtSignal(str)   # emits absolute path of the complete file
    file_progress  = pyqtSignal(str, int, int)  # path, n_done, n_total

    def __init__(self, folder, known_files, check_interval=10):
        super().__init__()
        self.folder = folder
        self.known_files = set(known_files)
        self.check_interval = check_interval   # seconds between polls
        self._stop = False

    def stop(self):
        self._stop = True

    @staticmethod
    def _check_complete(filepath):
        """Return (n_projections_written, n_angles_expected) or (0, 0) on error."""
        try:
            with h5py.File(filepath, 'r') as f:
                data = f.get('/exchange/data')
                theta = f.get('/exchange/theta')
                if data is None or theta is None:
                    return 0, 0
                return int(data.shape[0]), int(theta.shape[0])
        except Exception:
            return 0, 0

    def _sleep_interruptible(self, seconds):
        """Sleep in 100 ms chunks so stop() is responsive."""
        for _ in range(int(seconds * 10)):
            if self._stop:
                return
            self.msleep(100)

    def run(self):
        pending = set()   # files seen but not yet complete
        while not self._stop:
            try:
                current = set(glob.glob(os.path.join(self.folder, "*.h5")))
                new_files = (current - self.known_files) | pending
                pending.clear()
                for f in new_files:
                    if self._stop:
                        return
                    n_done, n_total = self._check_complete(f)
                    if n_total > 0 and n_done >= n_total:
                        self.known_files.add(f)
                        self.new_file_ready.emit(f)
                    else:
                        pending.add(f)
                        if n_total > 0:
                            self.file_progress.emit(f, n_done, n_total)
            except Exception:
                pass
            self._sleep_interruptible(self.check_interval)


class MachineSettingsDialog(QDialog):
    """Dialog for configuring remote machine settings"""

    def __init__(self, parent=None, config=None):
        super().__init__(parent)
        self.setWindowTitle("Remote Machine Settings")
        self.setMinimumWidth(500)
        self.config = config or {}
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Info label
        info = QLabel(
            "Configure remote machines for batch reconstruction.\n"
            "Leave username empty to use current system username.\n"
          "Conda environment defaults to 'tomoguiAI' if not specified."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        # Form for each machine
        form = QFormLayout()
        self.machine_inputs = {}

        machines = ["tomo1", "tomo2", "tomo3", "tomo4", "tomo5"]
        for machine in machines:
            # Get existing config or use defaults
            machine_config = self.config.get(machine, {})
            username = machine_config.get("username", "")
            hostname = machine_config.get("hostname", machine)
            conda_env = machine_config.get("conda_env", "tomoguiAI")

            # Create row widget
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)

            user_input = QLineEdit(username)
            user_input.setPlaceholderText("username")
            user_input.setFixedWidth(100)

            host_input = QLineEdit(hostname)
            host_input.setPlaceholderText("hostname or IP")
            host_input.setFixedWidth(150)

            conda_input = QLineEdit(conda_env)
            conda_input.setPlaceholderText("tomoguiAI")
            conda_input.setFixedWidth(100)

            row_layout.addWidget(QLabel("User:"))
            row_layout.addWidget(user_input)
            row_layout.addWidget(QLabel("Host:"))
            row_layout.addWidget(host_input)
            row_layout.addWidget(QLabel("Env:"))
            row_layout.addWidget(conda_input)
            row_layout.addStretch()

            self.machine_inputs[machine] = {
                "username": user_input,
                "hostname": host_input,
                "conda_env": conda_input
            }

            form.addRow(f"{machine}:", row)

        layout.addLayout(form)

        # Buttons
        button_box = QHBoxLayout()
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)

        button_box.addStretch()
        button_box.addWidget(save_btn)
        button_box.addWidget(cancel_btn)
        layout.addLayout(button_box)

    def get_config(self):
        """Return the configuration dictionary"""
        config = {}
        for machine, inputs in self.machine_inputs.items():
            username = inputs["username"].text().strip()
            hostname = inputs["hostname"].text().strip()
            conda_env = inputs["conda_env"].text().strip()
            if hostname:  # Only include if hostname is provided
                config[machine] = {
                    "username": username or os.getenv("USER", ""),
                    "hostname": hostname,
                    "conda_env": conda_env or "tomoguiAI"
                }
        return config


class BlockedViewsWorker(QThread):
    """Runs detect_blocked_views over a list of files off the GUI thread —
    each scan means reading a row band from every projection, which takes
    seconds per file over NFS."""
    file_done = pyqtSignal(str, dict)
    file_failed = pyqtSignal(str, str)

    def __init__(self, files, threshold, parent=None):
        super().__init__(parent)
        self.files = files
        self.threshold = threshold

    def run(self):
        for path in self.files:
            try:
                self.file_done.emit(path, detect_blocked_views(path, self.threshold))
            except Exception as e:
                self.file_failed.emit(path, str(e))


class CropWorker(QThread):
    """Auto-crop off the GUI thread. ``mode='detect'`` samples each volume
    (about 100 slices); ``mode='apply'`` rewrites each volume cropped."""
    detected = pyqtSignal(str, str, dict)      # proj_file, recon_path, sample
    cropped = pyqtSignal(str, str, tuple)      # proj_file, recon_path, new shape
    progress = pyqtSignal(str, int, int)       # recon_path, done, total
    failed = pyqtSignal(str, str)              # recon_path, message
    skipped = pyqtSignal(str, str, str)        # proj_file, recon_path, reason

    def __init__(self, mode, jobs, parent=None, thr=0.45, margin=32):
        super().__init__(parent)
        self.mode = mode
        # detect: [(proj, recon)]; apply: [(proj, recon, box)];
        # auto: [(proj, recon)] — detect, box with thr / margin, crop.
        self.jobs = jobs
        self.thr, self.margin = thr, margin

    def run(self):
        for job in self.jobs:
            proj, recon = job[0], job[1]
            try:
                if self.mode == "detect":
                    self.detected.emit(proj, recon, sample_recon_volume(recon))
                elif self.mode == "auto":
                    smp = sample_recon_volume(recon)
                    res = crop_box_from_sample(smp, self.thr, self.margin)
                    if res.get("empty"):
                        self.skipped.emit(proj, recon, "volume is empty")
                    elif crop_is_noop(res["box"], smp["shape"]):
                        self.skipped.emit(proj, recon, "nothing to crop")
                    else:
                        self.cropped.emit(proj, recon, apply_crop(recon, res["box"], None))
                else:
                    last = [-1]

                    def _prog(done, total, _r=recon):
                        pct = int(100 * done / max(1, total))
                        if pct != last[0]:
                            last[0] = pct
                            self.progress.emit(_r, done, total)
                    self.cropped.emit(proj, recon, apply_crop(recon, job[2], _prog))
            except Exception as e:
                self.failed.emit(recon, str(e))


class RegisterWorker(QThread):
    """Projection registration off the GUI thread, one file after another."""
    progress = pyqtSignal(str, str, int, int)   # proj, stage, done, total
    done = pyqtSignal(str, dict)                # proj, result
    failed = pyqtSignal(str, str)               # proj, message
    message = pyqtSignal(str, str)              # proj, text

    def __init__(self, files, parent=None, force=False, method="fast", cors=None, gpu=0):
        super().__init__(parent)
        self.files, self.force, self._stop = files, force, False
        self.method, self.cors, self.gpu = method, cors or {}, gpu

    def stop(self):
        self._stop = True

    def run(self):
        for proj in self.files:
            if self._stop:
                break
            try:
                r = register_projections(
                    proj, force=self.force, method=self.method,
                    rotation_axis=self.cors.get(proj), gpu=self.gpu,
                    progress=lambda st, a, b, _p=proj: self.progress.emit(_p, st, a, b),
                    stop=lambda: self._stop,
                    log=lambda m, _p=proj: self.message.emit(_p, m))
                self.done.emit(proj, r)
            except Exception as e:
                self.failed.emit(proj, str(e))


class TomoGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TomoGUI")
        self.resize(2048,1080)

        # Initialize theme manager (will apply theme after UI is built)
        self.theme_manager = ThemeManager()
        self.theme_manager.register_callback(self._on_theme_changed)

        self._chatbot_dialog = None

        #initialize progress bar for batch process
        self.progress_window = ProgressWindow(self)
        #stop button in progress window stops the same batch queue
        self.progress_window.stop_requested.connect(self._batch_stop_queue)
        # Job-queue overview is created on first open (see _show_job_queue).
        # It's a read-only observer of batch_job_queue / batch_running_jobs.
        self._job_queue_window = None

        # Load machine configuration
        self.machine_config = self._load_machine_config()

        # State
        self.default_cmap = "gray"
        self.current_cmap = self.default_cmap
        self.vmin = None
        self.vmax = None
        self.preview_files = []
        # self.full_files holds either a list of TIFF paths (legacy tiff
        # output) or a list of integer slice indices into an H5 volume.
        # self.full_h5 is the open h5py handle when we're viewing an H5
        # reconstruction; None for TIFF mode.
        self.full_files = []
        self.full_h5 = None
        self.full_h5_path = None
        self.process = []
        self._current_img = None
        self._current_img_path = None
        self.cor_data = {}
        self.batch_running = False
        self._tg_running = {}            # tomograd mode: (kind, file) -> QProcess of a background Try / Full
        self.batch_file_list = []
        self.highlight_scan = None
        self.highlight_row = None
        self._current_source_file = None
        self._running_full_file = None  # track which file is under local full recon
        self.cor_path = None
        self._recon_params_data = None  # per-dataset params cache; None = needs reload
        self._blocked_views = {}  # normpath(h5) -> tomocupy --blocked-views value
        self._blocked_last_auto = None  # last value auto-filled into the Geometry field
        self._blocked_worker = None
        self._crop_worker = None
        self._register_worker = None
        self._auto_crop_pending = []     # [(proj, recon)] waiting for the auto-crop worker
        self._auto_crop_worker = None
        self._infer_ok = set()   # files whose batch AI job exited 0 this run
        self._crop_entries = []
        self._crop_review = None   # crop review state while the bar is shown
        self._crop_drawing = False
        self._batch_active = False      # while True, per-scan param load/save is suppressed
        self._sync_watcher = None       # SyncWatcher thread
        self._sync_queue = []
        self._sync_processing = False
        self._sync_current_file = None
        self.batch_file_main_list = []

        # Batch selection state for shift-click
        self.batch_last_clicked_row = None

        main_layout = QHBoxLayout()

        # ==== LEFT PANEL ====
        left_layout = QVBoxLayout()

        # Data folder — path LineEdit stretches; the fixed 580 px it used
        # to carry was forcing the Browse / Refresh buttons off the right
        # edge on anything narrower than ~1200 px.
        folder_layout = QHBoxLayout()
        df_label = QLabel("Data Folder:")
        df_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        folder_layout.addWidget(df_label)
        self.data_path = QLineEdit()
        self.data_path.setMinimumWidth(200)
        self.data_path.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.data_path.setStyleSheet("QLineEdit { font-size: 10.5pt; }")
        folder_layout.addWidget(self.data_path, 1)
        browse_btn = QPushButton("Browse")
        browse_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        browse_btn.setToolTip("Find folder, update from files status and rot_cen.json")
        browse_btn.clicked.connect(self.browse_data_folder)
        folder_layout.addWidget(browse_btn)
        refresh_btn2 = QPushButton("Refresh")
        refresh_btn2.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        refresh_btn2.clicked.connect(self.refresh_main_table)
        refresh_btn2.setToolTip("Update from files status and rot_cen.json")
        folder_layout.addWidget(refresh_btn2)
        left_layout.addLayout(folder_layout)

        # Recon folder: autofilled to <data_folder>_rec but editable so
        # the user can point View Try / View Full at recons that live
        # somewhere other than the sibling "_rec" directory (moved to a
        # scratch disk, produced by a colleague on a different host, …).
        recon_layout = QHBoxLayout()
        rf_label = QLabel("Recon Folder:")
        rf_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        recon_layout.addWidget(rf_label)
        self.recon_path = QLineEdit()
        self.recon_path.setMinimumWidth(200)
        self.recon_path.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.recon_path.setStyleSheet("QLineEdit { font-size: 10.5pt; }")
        self.recon_path.setPlaceholderText(
            "autofilled to <data folder>_rec — edit if recons live elsewhere"
        )
        self.recon_path.setToolTip(
            "Where View Try / View Full look for reconstruction output. "
            "Auto-filled from the data folder on Browse; override to view "
            "recons stored on another disk."
        )
        recon_layout.addWidget(self.recon_path, 1)
        recon_browse_btn = QPushButton("Browse")
        recon_browse_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        recon_browse_btn.setToolTip("Pick a recon folder on disk")
        recon_browse_btn.clicked.connect(self.browse_recon_folder)
        recon_layout.addWidget(recon_browse_btn)
        left_layout.addLayout(recon_layout)

        # ==== TABS (Configs + Params) ====
        self.tabs = QTabWidget()
        # Enable the chevron scroll buttons on the tab bar and allow Elide
        # so tabs that can't all fit (e.g. "Advanced Config", "AI COR" on a
        # narrow left panel) remain reachable instead of being clipped off
        # the right edge.
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.ElideRight)
        left_layout.addWidget(self.tabs)
        
        first_tab = QWidget()
        self.tabs.addTab(first_tab, "Main")

        #==========main tab may===================
        main_tab = QVBoxLayout(first_tab)
        main_tab.setSpacing(6)
        # Reconstruction backend: tomocupy (TomoCuPy tabs), tomograd (the
        # tomograd-native tabs, generated from tomograd's schema; offered only
        # when tomograd is importable in this env), or tomograd-tomocupy
        # (tomograd's TomoCuPy-compatible CLI with the TomoCuPy tabs). The
        # Main-tab workflow (Try/Full/View, batch, Recon Folder) is the same.
        backend_ops = QHBoxLayout()
        backend_ops.setSpacing(4)
        backend_label = QLabel("Reconstruction backend:")
        backend_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        backend_ops.addWidget(backend_label)
        self.recon_backend_box = QComboBox()
        self.recon_backend_box.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self._tomograd_native_ok = importlib.util.find_spec("tomograd") is not None
        self.recon_backend_box.addItems(
            [b for b in RECON_BACKENDS if b != "tomograd" or self._tomograd_native_ok])
        try:
            self.recon_backend_box.setCurrentText(resolve_backend())
        except ValueError:
            pass
        self.recon_backend_box.setToolTip(
            "tomocupy: TomoCuPy with the TomoCuPy parameter tabs.\n"
            "tomograd: tomograd with its own tabs (Input ... Run), generated from tomograd's\n"
            "    schema; needs TomoGUI installed in the tomograd conda env.\n"
            "tomograd-tomocupy: tomograd's TomoCuPy-compatible CLI with the TomoCuPy tabs.\n"
            "Default from $TOMOGUI_RECON_BACKEND.")
        backend_ops.addWidget(self.recon_backend_box)
        self.tomocupy_exe_input = QLineEdit()
        self.tomocupy_exe_input.setStyleSheet("QLineEdit { font-size: 10.5pt; }")
        self.tomocupy_exe_input.setPlaceholderText("tomocupy path (auto)")
        self.tomocupy_exe_input.setToolTip(
            "Path of tomocupy (e.g. in its own conda env).\n"
            "Empty: $TOMOCUPY_EXE, then PATH, then ~/miniconda3/envs/tomocupy/bin/tomocupy.")
        backend_ops.addWidget(self.tomocupy_exe_input, 1)
        self.tomograd_exe_input = QLineEdit()
        self.tomograd_exe_input.setStyleSheet("QLineEdit { font-size: 10.5pt; }")
        self.tomograd_exe_input.setPlaceholderText("tomograd-tomocupy path (auto)")
        self.tomograd_exe_input.setToolTip(
            "Path of tomograd-tomocupy (tomograd may run in its own conda env).\n"
            "Empty: $TOMOGRAD_TOMOCUPY_EXE, then PATH, then ~/miniconda3/envs/tomograd/bin.")
        backend_ops.addWidget(self.tomograd_exe_input, 1)
        self.tomograd_mode_label = QLabel("tomograd (this env)")
        self.tomograd_mode_label.setStyleSheet("QLabel { font-size: 10.5pt; color: gray; }")
        backend_ops.addWidget(self.tomograd_mode_label, 1)
        self.export_tg_yaml_btn = QPushButton("Export tomograd YAML")
        self.export_tg_yaml_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        self.export_tg_yaml_btn.setToolTip(
            "Write a standalone tomograd config (YAML) for a full reconstruction of the selected scan with\n"
            "the current parameters and COR (tomograd-tomocupy --export-config; nothing is reconstructed).\n"
            "Run it on a cluster with: tomograd recon FILE.yaml (multi-GPU / MPI: see tomograd's HPC guide).")
        self.export_tg_yaml_btn.clicked.connect(self.export_tomograd_yaml)
        backend_ops.addWidget(self.export_tg_yaml_btn)

        def _exe_fields(b):
            self.tomocupy_exe_input.setVisible(b == "tomocupy")
            self.tomograd_exe_input.setVisible(b == "tomograd-tomocupy")
            self.tomograd_mode_label.setVisible(b == "tomograd")
            self.export_tg_yaml_btn.setVisible(b == "tomograd-tomocupy")
        self.recon_backend_box.currentTextChanged.connect(_exe_fields)
        _exe_fields(self.recon_backend_box.currentText())
        main_tab.addLayout(backend_ops)
        #Row 1 - Try part single file operation.
        # Tightened spacing + narrower combos + no Expanding Try button so
        # the row doesn't push View/Clear off the right edge on a narrow
        # left panel. The 11pt bold Try button stays visually prominent
        # via style, not by eating all the remaining space.
        single_ops = QHBoxLayout()
        single_ops.setSpacing(4)
        label_try = QLabel("Try")
        label_try.setStyleSheet("QLabel { font-size: 10.5pt; font-weight:bold; }")
        single_ops.addWidget(label_try)
        self.recon_way_box = QComboBox()
        self.recon_way_box.setFixedWidth(96)
        self.recon_way_box.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self.recon_way_box.addItems(["recon","recon_steps"])
        self.recon_way_box.setCurrentIndex(0) # make recon as default
        single_ops.addWidget(self.recon_way_box)
        cor_method_label = QLabel("COR")
        cor_method_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        single_ops.addWidget(cor_method_label)
        self.cor_method_box = QComboBox()
        self.cor_method_box.setFixedWidth(70)
        self.cor_method_box.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self.cor_method_box.addItems(["auto","manual"])
        self.cor_method_box.setCurrentIndex(1) # make manual as default
        single_ops.addWidget(self.cor_method_box)
        cor_label = QLabel("val")
        cor_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        single_ops.addWidget(cor_label)
        self.cor_input = QLineEdit()
        self.cor_input.setFixedWidth(60)
        self.cor_input.setStyleSheet("QLineEdit { font-size: 10.5pt; }")
        single_ops.addWidget(self.cor_input)
        cuda_label = QLabel("GPU")
        cuda_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        single_ops.addWidget(cuda_label)
        self.cuda_box_try = QSpinBox()
        self.cuda_box_try.setMinimum(0)
        self.cuda_box_try.setMaximum(1)
        self.cuda_box_try.setValue(0)
        self.cuda_box_try.setFixedWidth(44)
        self.cuda_box_try.setStyleSheet("QSpinBox { font-size: 10.5pt; }")
        single_ops.addWidget(self.cuda_box_try)
        try_btn = QPushButton(" Try ")
        self.try_btn = try_btn
        try_btn.setStyleSheet("QPushButton { font-size: 11pt; font-weight:bold; }")
        try_btn.clicked.connect(self.try_reconstruction)
        single_ops.addWidget(try_btn)
        view_try_btn = QPushButton(" View ")
        view_try_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        view_try_btn.clicked.connect(self.view_try_reconstruction)
        single_ops.addWidget(view_try_btn)
        # AI Reco used to live on its own row below Try with just a stretch
        # — one button per line wasted vertical space. Dropped inline here,
        # right after View, since AI Reco starts with a Try reconstruction.
        # Model paths are configured on the AI COR tab.
        try_ai_btn = QPushButton(" AI Reco ")
        try_ai_btn.setStyleSheet("QPushButton { font-size: 11pt; font-weight:bold; color: #1a8cff; }")
        try_ai_btn.setToolTip("Run Try reconstruction, find best COR via AI, then run Full reconstruction.\n"
                              "Model paths are configured on the AI COR tab.")
        try_ai_btn.clicked.connect(self.try_ai_reconstruction)
        single_ops.addWidget(try_ai_btn)
        self.auto_nsino_box = QCheckBox("Auto nsino")
        self.auto_nsino_box.setStyleSheet("QCheckBox { font-size: 10.5pt; }")
        self.auto_nsino_box.setChecked(True)   # on by default
        self.auto_nsino_box.setToolTip(
            "Put the Try slice where the sample is: before every try "
            "reconstruction (Try, AI Reco, Batch Try, Batch AI) the "
            "projections at 0 and 90 degrees are read (flat/dark "
            "normalised), the row with the most sample is found (holders and "
            "faint material ignored) and passed as --nsino. Takes about a "
            "second. A --nsino ticked on the Reconstruction tab is respected; "
            "if no sample is found the default (0.5) is kept."
        )
        single_ops.addWidget(self.auto_nsino_box)
        self.auto_cor_box = QCheckBox("Auto COR")
        self.auto_cor_box.setStyleSheet("QCheckBox { font-size: 10.5pt; }")
        self.auto_cor_box.setChecked(False)
        self.auto_cor_box.setToolTip(
            "Compute the rotation centre automatically when a file is clicked "
            "(tomograd find_center, method of the Geometry tab, cpr by default), "
            "at the slice Auto nsino points to (middle row otherwise). Runs in the "
            "background (a few seconds) and fills the Try COR and the file's COR "
            "column. Needs tomograd in this environment.")
        self.auto_cor_box.toggled.connect(
            lambda on: on and self.highlight_scan and self._auto_cor(self.highlight_scan))
        single_ops.addWidget(self.auto_cor_box)
        auto_cor_sel_btn = QPushButton(" Auto COR selected ")
        auto_cor_sel_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        auto_cor_sel_btn.setToolTip(
            "Compute the rotation centre (as Auto COR) for every ticked file whose "
            "COR column is empty, one after the other in the background. Files "
            "that already have a COR are kept; clear the cell to recompute.")
        auto_cor_sel_btn.clicked.connect(self._auto_cor_selected)
        single_ops.addWidget(auto_cor_sel_btn)
        single_ops.addStretch(1)
        clear_log_btn = QPushButton(" Clear Log ")
        clear_log_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        clear_log_btn.setEnabled(True)
        clear_log_btn.clicked.connect(self.clear_log)
        single_ops.addWidget(clear_log_btn)
        main_tab.addLayout(single_ops)

        h_line = QFrame()
        h_line.setFrameShape(QFrame.HLine)
        h_line.setFrameShadow(QFrame.Sunken)
        main_tab.addWidget(h_line)

        # Row 2 - Full part single file operation (same compaction).
        single_full_ops = QHBoxLayout()
        single_full_ops.setSpacing(4)
        label_full = QLabel("Full")
        label_full.setStyleSheet("QLabel { font-size: 10.5pt; font-weight:bold; }")
        single_full_ops.addWidget(label_full)
        self.recon_way_box_full = QComboBox()
        self.recon_way_box_full.setFixedWidth(96)
        self.recon_way_box_full.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self.recon_way_box_full.addItems(["recon","recon_steps"])
        self.recon_way_box_full.setCurrentIndex(0) # make recon as default
        single_full_ops.addWidget(self.recon_way_box_full)
        cor_method_full_label = QLabel("COR")
        cor_method_full_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        single_full_ops.addWidget(cor_method_full_label)
        self.cor_full_method = QComboBox()
        self.cor_full_method.setFixedWidth(70)
        self.cor_full_method.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self.cor_full_method.addItems(["auto","manual"])
        self.cor_full_method.setCurrentIndex(1) # make manual as default
        single_full_ops.addWidget(self.cor_full_method)
        rec_cor_btn = QPushButton(" Add COR ")
        rec_cor_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        rec_cor_btn.clicked.connect(self.record_cor_main_tb)
        single_full_ops.addWidget(rec_cor_btn)
        cuda_full_label = QLabel("GPU")
        cuda_full_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        single_full_ops.addWidget(cuda_full_label)
        self.cuda_full_box = QSpinBox()
        self.cuda_full_box.setMinimum(0)
        self.cuda_full_box.setMaximum(1)
        self.cuda_full_box.setValue(0)
        self.cuda_full_box.setFixedWidth(44)
        self.cuda_full_box.setStyleSheet("QSpinBox { font-size: 10.5pt; }")
        single_full_ops.addWidget(self.cuda_full_box)
        # tomograd mode: one GPU (the box above), every idle GPU of the node, or several nodes (MPI)
        self.gpu_mode_box = QComboBox()
        self.gpu_mode_box.addItems(["Single GPU", "Multi GPU", "Multi node"])
        self.gpu_mode_box.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self.gpu_mode_box.setToolTip(
            "tomograd Full reconstructions:\n"
            "Single GPU - the GPU in the box on the left.\n"
            "Multi GPU - every idle GPU of this machine (GPUs busy with other jobs are skipped), one MPI rank "
            "per GPU.\n"
            "Multi node - MPI over the hosts in the field on the right, e.g. 'tomo2:1 tomo3:1 tomo5:0,1,2,3' "
            "(host:GPU indices). Needs passwordless ssh, the same conda env on every host and the data and "
            "Recon Folder on a shared filesystem.")
        single_full_ops.addWidget(self.gpu_mode_box)
        # the layout is stored as a 'host:gpus ...' string (saved with the other parameters), edited in a table
        self.gpu_hosts_input = QLineEdit()
        self.gpu_hosts_input.setVisible(False)
        self.gpu_nodes_btn = QPushButton(" Nodes... ")
        self.gpu_nodes_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        self.gpu_nodes_btn.setToolTip("Edit the hosts and GPUs of Multi node runs")
        self.gpu_nodes_btn.clicked.connect(self._edit_gpu_nodes)
        self.gpu_nodes_btn.setVisible(False)
        single_full_ops.addWidget(self.gpu_nodes_btn)

        def _gpu_mode_changed(t):
            self.gpu_nodes_btn.setVisible(t == "Multi node")
            self.cuda_full_box.setEnabled(t == "Single GPU")
            if t == "Multi node" and not NodeTableDialog.active(self.gpu_hosts_input.text()):
                self._edit_gpu_nodes()
        self.gpu_mode_box.currentTextChanged.connect(_gpu_mode_changed)
        self.full_btn = QPushButton(" Full ")
        self.full_btn.setStyleSheet("QPushButton { font-size: 11pt; font-weight:bold; }")
        self.full_btn.clicked.connect(self.full_reconstruction)
        single_full_ops.addWidget(self.full_btn)
        self.view_btn = QPushButton(" View Full ")
        self.view_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        self.view_btn.setEnabled(True)
        self.view_btn.clicked.connect(self.view_full_reconstruction)
        single_full_ops.addWidget(self.view_btn)
        self.auto_rows_box = QCheckBox("Auto rows")
        self.auto_rows_box.setStyleSheet("QCheckBox { font-size: 10.5pt; }")
        self.auto_rows_box.setToolTip(
            "Reconstruct only the rows that contain the sample. Before every "
            "full reconstruction (Full, AI Reco, Batch Full, Batch AI) the "
            "first projection (flat/dark normalised) is read to find the "
            "sample's top and bottom, and the full reconstruction gets "
            "--start-row / --end-row. Takes a couple of seconds; a sample "
            "that fills the height keeps every row. Rows set by hand on the "
            "Performance tab are respected."
        )
        single_full_ops.addWidget(self.auto_rows_box)
        self.auto_crop_box = QCheckBox("Auto crop")
        self.auto_crop_box.setStyleSheet("QCheckBox { font-size: 10.5pt; }")
        self.auto_crop_box.setToolTip(
            "Crop every full reconstruction to the sample as soon as it "
            "finishes (Full, AI Reco, Batch Full, Batch AI), without the "
            "review step of the Auto Crop button. Uses the thr / margin of the "
            "crop bar (default 0.45 / 32 px). Volumes with nothing to crop "
            "are left as they are. Voxels outside the box are deleted."
        )
        single_full_ops.addWidget(self.auto_crop_box)
        single_full_ops.addStretch(1)
        save_log_btn = QPushButton(" Save Log ")
        save_log_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        save_log_btn.setEnabled(True)
        save_log_btn.clicked.connect(self.save_log)
        single_full_ops.addWidget(save_log_btn)
        main_tab.addLayout(single_full_ops)


        h_line2 = QFrame()
        h_line2.setFrameShape(QFrame.HLine)  # Vertical line
        h_line2.setFrameShadow(QFrame.Sunken)
        main_tab.addWidget(h_line2)

        # Row 3: some helpful functions
        others_ops = QHBoxLayout()
        others_ops.setSpacing(5)
        camrot_btn = QPushButton("CamRot")
        camrot_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #26a69a; font-weight: bold; }")
        camrot_btn.setToolTip(
            "Estimate the camera rotation angle of the currently highlighted "
            "file.\n"
            "Runs Try+AI-infer at nsino=0.1 (top) and nsino=0.9 (bottom), "
            "then computes the angle from the COR difference and image "
            "height."
        )
        camrot_btn.clicked.connect(self._cam_rot_estimate)
        others_ops.addWidget(camrot_btn)
        save_param_btn = QPushButton("Save params")
        save_param_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        save_param_btn.setEnabled(True) #enable
        save_param_btn.clicked.connect(self.save_params_to_file)
        others_ops.addWidget(save_param_btn)
        load_param_btn = QPushButton("Load params")
        load_param_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        load_param_btn.setEnabled(True) #enable
        load_param_btn.clicked.connect(self.load_params_from_file)    
        others_ops.addWidget(load_param_btn)
        abort_btn =QPushButton("Abort")
        abort_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: red; }")
        abort_btn.clicked.connect(self.abort_process)
        others_ops.addWidget(abort_btn)
        help_tomo_btn = QPushButton("help")
        help_tomo_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: green; }")
        help_tomo_btn.clicked.connect(self.help_tomo)
        others_ops.addWidget(help_tomo_btn)
        ask_claude_btn = QPushButton("Ask recon")
        ask_claude_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #FF8C00; font-weight: bold; }")
        ask_claude_btn.setToolTip(
            "Open a chat dialog to ask Claude about tomocupy parameters and tomogui workflow.\n"
            "Requires the 'anthropic' package (pip install anthropic) and an ANTHROPIC_API_KEY."
        )
        ask_claude_btn.clicked.connect(self._open_chatbot)
        others_ops.addWidget(ask_claude_btn)
        main_tab.addLayout(others_ops)

        # Table + batch rows (upper pane) and Log/Claude (lower pane) share a
        # vertical splitter so the chat box can be resized by dragging.
        upper_pane = QWidget()
        upper_box = QVBoxLayout(upper_pane)
        upper_box.setContentsMargins(0, 0, 0, 0)

        # Row 4 - batch process table
        self.batch_file_main_table = QTableWidget()
        self.batch_file_main_table.cellClicked.connect(self.on_table_row_clicked)
        self.batch_file_main_table.setStyleSheet("""
                                            QTableWidget {
                                                font-size: 10.5pt; /* Set font size for the table cells */
                                            }
                                            QHeaderView::section {
                                                font-size: 10.5pt; /* Set font size for the header */
                                                font-weight: bold; /* Make header text bold */
                                                }
                                                """)
        self.batch_file_main_table.setColumnCount(7)
        self.batch_file_main_table.setHorizontalHeaderLabels(["Select","File Name", "COR",
                                                        "Status", "Size", "Pixel", "View Data"])
        self.batch_file_main_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        header = self.batch_file_main_table.horizontalHeader()
        # Every column user-resizable (drag the header dividers). No Stretch
        # anywhere — otherwise one column eats the rest of the row. We seed
        # sensible default widths instead; the user is free to grow or shrink
        # any of them. Select is fixed because resizing a checkbox cell is
        # pointless.
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setSectionResizeMode(0, QHeaderView.Fixed)  # Select
        header.setStretchLastSection(False)
        self.batch_file_main_table.setColumnWidth(0, 50)   # Select
        self.batch_file_main_table.setColumnWidth(1, 350)  # File Name
        self.batch_file_main_table.setColumnWidth(2, 90)   # COR
        self.batch_file_main_table.setColumnWidth(3, 110)  # Status
        self.batch_file_main_table.setColumnWidth(4, 90)   # Size
        self.batch_file_main_table.setColumnWidth(5, 140)  # Pixel
        self.batch_file_main_table.setColumnWidth(6, 100)  # View Data
        upper_box.addWidget(self.batch_file_main_table)
        # Row 5: batch process operations — SPLIT into three rows so the
        # ~27 widgets stop queueing off the right edge of a narrow panel.
        #   Row 5a: machine / resources / queue window
        #   Row 5b: selection + batch run buttons + AI-phase checkboxes
        #   Row 5c: COR maintenance + size filter + delete
        batch_ops = QHBoxLayout()   # Row 5a
        batch_ops.setSpacing(4)

        batch_label = QLabel("Batch")
        batch_label.setStyleSheet("QLabel { font-size: 10.5pt; font-weight:bold; }")
        batch_ops.addWidget(batch_label)

        batch_mach_label = QLabel("Machine")
        batch_mach_label.setStyleSheet("QLabel { font-size: 10.5pt; }")
        batch_ops.addWidget(batch_mach_label)
        self.batch_machine_box = QComboBox()
        self.batch_machine_box.setStyleSheet("QComboBox { font-size: 10.5pt; }")
        self.batch_machine_box.setToolTip("Select machine to run batch reconstructions")
        self.batch_machine_box.setFixedWidth(72)
        self._populate_machine_list()  # Populate dynamically from config
        batch_ops.addWidget(self.batch_machine_box)

        batch_gpus = QLabel("GPUs")
        batch_gpus.setStyleSheet("QLabel { font-size: 10.5pt; }")
        batch_ops.addWidget(batch_gpus)
        self.batch_gpus_per_machine = QSpinBox()
        self.batch_gpus_per_machine.setMinimum(1)
        self.batch_gpus_per_machine.setMaximum(8)
        self.batch_gpus_per_machine.setValue(1)
        self.batch_gpus_per_machine.setToolTip("Number of GPUs to use on the target machine (1 job per GPU)")
        self.batch_gpus_per_machine.setFixedWidth(44)
        self.batch_gpus_per_machine.setStyleSheet("QSpinBox { font-size: 10.5pt; }")
        batch_ops.addWidget(self.batch_gpus_per_machine)

        # Minimum free VRAM (MiB) required to dispatch a job onto a GPU.
        min_vram_lbl = QLabel("min VRAM")
        min_vram_lbl.setStyleSheet("QLabel { font-size: 10.5pt; }")
        min_vram_lbl.setToolTip("Minimum free VRAM (MiB) required on a GPU "
                                "before a job is dispatched to it. Jobs wait "
                                "when no GPU has enough free memory.")
        batch_ops.addWidget(min_vram_lbl)
        self.batch_min_free_vram = QSpinBox()
        self.batch_min_free_vram.setRange(0, 200_000)
        self.batch_min_free_vram.setSingleStep(1000)
        self.batch_min_free_vram.setValue(8000)
        self.batch_min_free_vram.setSuffix(" MiB")
        self.batch_min_free_vram.setFixedWidth(96)
        self.batch_min_free_vram.setStyleSheet("QSpinBox { font-size: 10.5pt; }")
        self.batch_min_free_vram.setToolTip(
            "Minimum free VRAM (MiB) required on a GPU before a job is "
            "dispatched to it. 0 disables the check.")
        batch_ops.addWidget(self.batch_min_free_vram)

        # Checkbox for opening remote jobs in terminal
        self.batch_use_terminal = QCheckBox("Terminal")
        self.batch_use_terminal.setToolTip("Open remote jobs in separate terminal windows")
        self.batch_use_terminal.setChecked(False)
        self.batch_use_terminal.setStyleSheet("QCheckBox { font-size: 10.5pt; }")
        batch_ops.addWidget(self.batch_use_terminal)

        batch_ops.addStretch(1)

        # Overview window for the batch job queue.
        show_queue_btn = QPushButton("Show Queue")
        show_queue_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        show_queue_btn.setToolTip(
            "Open a live overview of every batch job: dataset, machine, "
            "GPU, type, status. Auto-refreshes while open.")
        show_queue_btn.clicked.connect(self._show_job_queue)
        batch_ops.addWidget(show_queue_btn)

        upper_box.addLayout(batch_ops)

        # ---------- Row 5b: selection + batch run buttons + phase cbs ----
        batch_ops = QHBoxLayout()
        batch_ops.setSpacing(4)

        select_all_btn = QPushButton("Select all")
        select_all_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        select_all_btn.clicked.connect(self._batch_select_all)
        batch_ops.addWidget(select_all_btn)
        deselect_all_btn = QPushButton("Unselect all")
        deselect_all_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        deselect_all_btn.clicked.connect(self._batch_deselect_all)
        batch_ops.addWidget(deselect_all_btn)
        # view_selected_btn = QPushButton("View Selected Data")
        # view_selected_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        # view_selected_btn.setToolTip("Open HDF5 viewer for first selected file")
        # view_selected_btn.clicked.connect(self._batch_view_selected_data)
        # view_selected_btn.setFixedWidth(135)
        select_donetry_btn = QPushButton("Select done try")
        select_donetry_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        select_donetry_btn.setToolTip("Select files that has done try reconstruction")
        select_donetry_btn.clicked.connect(self._select_done_try)
        batch_ops.addWidget(select_donetry_btn)
        separator_batch = QLabel(" | ")
        separator_batch.setStyleSheet("QLabel { font-size: 11pt; color:#666; }")
        batch_ops.addWidget(separator_batch)
        batch_recon_btn =QPushButton("Batch Try")
        batch_recon_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        batch_recon_btn.setToolTip("Run batch try reconstruction on selected files,the params are from GUI and COR guess from value put on single operation above")
        batch_recon_btn.clicked.connect(self._batch_run_try_selected)
        #batch_recon_btn.setFixedWidth(100)
        batch_ops.addWidget(batch_recon_btn)
        batch_full_btn =QPushButton("Batch Full")
        batch_full_btn.setStyleSheet("QPushButton { font-size: 10.5pt; }")
        batch_full_btn.setToolTip("Run batch full reconstruction on selected files,the params are from GUI and COR from Table above")
        batch_full_btn.clicked.connect(self._batch_run_full_selected) #TODO: needs to modify to work with table
        #batch_full_btn.setFixedWidth(100)
        batch_ops.addWidget(batch_full_btn)
        batch_ai_btn = QPushButton("Batch AI Reco")
        batch_ai_btn.setStyleSheet("QPushButton { font-size: 10.5pt; font-weight:bold; color: #1a8cff; }")
        batch_ai_btn.setToolTip(
            "Run selected phases of AI Reco on every checked file. "
            "Tick the phase checkboxes to the right to pick which run."
        )
        batch_ai_btn.clicked.connect(self._batch_run_ai_selected)
        batch_ops.addWidget(batch_ai_btn)

        def _mk_phase(label, default, tip):
            cb = QCheckBox(label)
            cb.setStyleSheet("QCheckBox { font-size: 10.5pt; color: #1a8cff; }")
            cb.setChecked(default)
            cb.setToolTip(tip)
            batch_ops.addWidget(cb)
            return cb

        self.batch_ai_phase_try = _mk_phase(
            "Try", True,
            "Phase A — run Try reconstruction for every checked file."
        )
        self.batch_ai_phase_infer = _mk_phase(
            "Infer", True,
          "Phase B — run AI inference on each file's try_center TIFFs and "
            "fill the COR cell."
        )
        self.batch_ai_phase_full = _mk_phase(
            "Full", True,
            "Phase C — run Full reconstruction for every file that now has a COR."
        )
        self.batch_ai_phase_tomolog = _mk_phase(
            "TomoLog", False,
            "Phase D — upload each successfully reconstructed file to "
            "TomoLog using the current TomoLog panel settings."
        )
        # Back-compat alias (still read by older code paths / docs).
        self.batch_ai_upload_tomolog = self.batch_ai_phase_tomolog
        batch_ops.addStretch(1)
        upper_box.addLayout(batch_ops)

        # ---------- Row 5c: COR maintenance + size filter + delete -------
        batch_ops = QHBoxLayout()
        batch_ops.setSpacing(4)
        fix_cor_btn = QPushButton("Fix COR Outliers")
        fix_cor_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #8e44ad; }")
        fix_cor_btn.setToolTip("Detect outlier COR values among selected files and replace "
                              "each outlier with the average of its two neighbours")
        fix_cor_btn.clicked.connect(lambda: self._fix_cor_outliers())
        batch_ops.addWidget(fix_cor_btn)
        clear_cor_btn = QPushButton("Clear CORs")
        clear_cor_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #b26a00; }")
        clear_cor_btn.setToolTip("Clear the COR value for every checked file "
                                "(table and rot_cen.json). Useful before "
                                "re-running AI Reco from scratch.")
        clear_cor_btn.clicked.connect(self._clear_selected_cors)
        batch_ops.addWidget(clear_cor_btn)
        self.blocked_btn = QPushButton("Blocked Views")
        self.blocked_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #00838f; }")
        self.blocked_btn.setToolTip(
            "Scan the projections of the checked files (or the highlighted "
            "one) and exclude noise-only (blocked) views: a projection is "
            "dropped when its sum falls below the threshold × the median "
            "projection sum. The highlighted dataset's range is ticked into "
            "--blocked-views on the Geometry tab; every Try/Full/batch run "
            "uses each dataset's own range. A value typed by hand in that "
            "field overrides detection for all datasets."
        )
        self.blocked_btn.clicked.connect(self._find_blocked_views)
        batch_ops.addWidget(self.blocked_btn)
        self.blocked_thr = QDoubleSpinBox()
        self.blocked_thr.setRange(0.01, 0.99)
        self.blocked_thr.setDecimals(2)
        self.blocked_thr.setSingleStep(0.05)
        self.blocked_thr.setValue(0.20)
        self.blocked_thr.setPrefix("< ")
        self.blocked_thr.setFixedWidth(68)
        self.blocked_thr.setToolTip(
            "Blocked-view threshold: a projection whose dark-subtracted sum "
            "is below this fraction of the median projection sum is excluded."
        )
        batch_ops.addWidget(self.blocked_thr)
        self.crop_btn = QPushButton("Auto Crop")
        self.crop_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #2e7d32; }")
        self.crop_btn.setToolTip(
            "Find the sample in the full reconstruction of the checked files "
            "(or the highlighted one) and crop away the empty volume around "
            "it. The crop box is shown on the viewer (Top / Front / Side "
            "planes) for review; files are rewritten only after you confirm."
        )
        self.crop_btn.clicked.connect(self._auto_crop)
        batch_ops.addWidget(self.crop_btn)
        self.register_btn = QPushButton("Register")
        self.register_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #6a1b9a; }")
        self.register_btn.setToolTip(
            "Correct sample motion in the projections of the checked files (or "
            "the highlighted one). Vertical motion: row profiles matched across "
            "angles; horizontal: centre of mass against its sinusoid. Writes "
            "<name>_aligned.h5 next to the raw file (raw untouched, same size), "
            "which is added to the table for reconstruction. Needs the sample "
            "inside the field of view; otherwise nothing is written. Click "
            "again while running to stop.")
        self.register_btn.clicked.connect(self._register_projections)
        batch_ops.addWidget(self.register_btn)
        self.register_method = QComboBox()
        self.register_method.addItems(["fast", "reprojection"])
        self.register_method.setToolTip(
            "fast: row profiles + centre of mass; seconds to minutes, needs the "
            "sample inside the field of view.\n"
            "reprojection: reconstruct, re-project, match each projection to its "
            "re-projection, repeat (GPU of the Full GPU box). Minutes per scan; "
            "works when the sample fills the field of view. Uses each row's COR.")
        batch_ops.addWidget(self.register_method)
        batch_ops.addWidget(QLabel("max Δ:"))
        self.cor_outlier_max = QDoubleSpinBox()
        self.cor_outlier_max.setRange(1.0, 1000.0)
        self.cor_outlier_max.setDecimals(1)
        self.cor_outlier_max.setSingleStep(5.0)
        self.cor_outlier_max.setValue(50.0)
        self.cor_outlier_max.setFixedWidth(76)
        self.cor_outlier_max.setSuffix(" px")
        self.cor_outlier_max.setToolTip("Maximum allowed |COR − series median| (pixels). "
                                        "Any deviation greater than this is flagged as an outlier. "
                                        "Tight-cluster series may use a smaller effective threshold "
                                        "(max(abs, 5·MAD), capped at this value).")
        batch_ops.addWidget(self.cor_outlier_max)
        batch_ops.addWidget(QLabel("min size:"))
        self.size_min_pct = QDoubleSpinBox()
        self.size_min_pct.setRange(0.0, 100.0)
        self.size_min_pct.setDecimals(0)
        self.size_min_pct.setSingleStep(5.0)
        self.size_min_pct.setValue(50.0)
        self.size_min_pct.setFixedWidth(66)
        self.size_min_pct.setSuffix(" %")
        self.size_min_pct.setToolTip(
            "Minimum file size as a % of the series median. "
            "Files smaller than this are auto-unchecked and marked "
            "'Skipped (small)' — typically aborted scans. "
            "Set to 0 to disable."
        )
        batch_ops.addWidget(self.size_min_pct)
        batch_ops.addStretch(1)
        delete_sel_btn = QPushButton("Delete Selected")
        delete_sel_btn.setStyleSheet("QPushButton { font-size: 10.5pt; color: #c62828; }")
        delete_sel_btn.setToolTip("Delete the selected HDF5 files from disk (with confirmation)")
        delete_sel_btn.clicked.connect(self._delete_selected_files)
        batch_ops.addWidget(delete_sel_btn)
        upper_box.addLayout(batch_ops)
        #Row 6: log + Claude (tabs share the space), Claude input bar below
        lower_pane = QWidget()
        log_box = QVBoxLayout(lower_pane)
        log_box.setContentsMargins(0, 0, 0, 0)
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setStyleSheet("QTextEdit { font-size: 11pt; }")
        # Messages carry fixed colours; swap them for ones readable on the
        # current theme's background as each line is added.
        _raw_append = self.log_output.append
        def _append(text, _a=_raw_append):
            try:
                _a(self._log_colors(text))
            except RuntimeError:      # widget already deleted (window closed while a job was still running)
                pass
        self.log_output.append = _append
        self.log_output.append("Start tomoGUI")
        self.claude = ClaudePanel(
            self._claude_context,
            lambda: self.theme_manager.get_current_theme() == 'dark', self)
        self.claude.params_suggested.connect(self._apply_claude_spec)
        self.log_tabs = QTabWidget()
        self.log_tabs.addTab(self.log_output, "Log")
        self.log_tabs.addTab(self.claude.view, "Claude")
        self.log_all_box = QCheckBox("All output")
        self.log_all_box.setToolTip(
            "Show every line tomocupy prints, including its settings list and "
            "the lines normally filtered out")
        self.log_tabs.setCornerWidget(self.log_all_box, Qt.TopRightCorner)
        # Long batches print a lot: keep the newest lines so the log stays fast.
        self.log_output.document().setMaximumBlockCount(50000)
        self.log_tabs.setMinimumHeight(80)
        self.claude.send_btn.clicked.connect(lambda: self.log_tabs.setCurrentWidget(self.claude.view))
        self.claude.input.returnPressed.connect(lambda: self.log_tabs.setCurrentWidget(self.claude.view))
        log_box.addWidget(self.log_tabs, 1)
        # completion bar of the running reconstruction (tomograd and tomocupy progress lines); hidden when idle
        self.run_progress = QProgressBar()
        self.run_progress.setRange(0, 1000)
        self.run_progress.setTextVisible(True)
        self.run_progress.setFormat("")
        self.run_progress.setVisible(False)
        log_box.addWidget(self.run_progress)
        log_box.addWidget(self.claude.bar)

        self.main_vsplit = QSplitter(Qt.Vertical)
        self.main_vsplit.setChildrenCollapsible(False)
        self.main_vsplit.setHandleWidth(8)
        self.main_vsplit.setStyleSheet(
            "QSplitter::handle { background: #555; }"
            "QSplitter::handle:hover { background: #1a8cff; }"
        )
        self.main_vsplit.addWidget(upper_pane)
        self.main_vsplit.addWidget(lower_pane)
        self.main_vsplit.setStretchFactor(0, 1)
        self.main_vsplit.setStretchFactor(1, 0)
        self.main_vsplit.setSizes([600, 280])
        main_tab.addWidget(self.main_vsplit, 1)

        # Sync Acquisition button (bottom of left panel)
        sync_row = QHBoxLayout()
        self.sync_btn = QPushButton(" Sync Acquisition")
        self.sync_btn.setStyleSheet(
            "QPushButton { font-size: 11pt; font-weight: bold; color: white; "
            "background-color: #2e7d32; padding: 6px 18px; border-radius: 4px; }"
            "QPushButton:checked { background-color: #b71c1c; }"
        )
        self.sync_btn.setCheckable(True)
        self.sync_btn.clicked.connect(self._toggle_sync)
        sync_row.addWidget(self.sync_btn)
        main_tab.addLayout(sync_row)

        # Tab 2: Params (all CLI flags + extra args)
        self._build_params_tab()
        self._build_rings_tab()
        self._build_bhard_tab()
        self._build_phase_tab()
        self._build_Geometry_tab()
        self._build_Data_tab()        
        self._build_Performance_tab()
        self._build_ai_tab()
        self._build_advanced_config_tab()
        self._build_fsc_tab()
        self._build_tomograd_tabs()
        # Progress bar
        # self.progress = QProgressBar()
        # self.progress.setRange(0, 0)
        # self.progress.setVisible(False)
        # left_layout.addWidget(self.progress)

        # Log + COR JSON
        #log_json_layout = QHBoxLayout()
        #log_box_layout = QVBoxLayout()
        #log_box_layout.addWidget(QLabel("Log Output:"))
        #self.log_output = QTextEdit()
        #self.log_output.setReadOnly(True)
        #self.log_output.setStyleSheet("QTextEdit { font-size: 12.5pt; }")
        #self.log_output.append("Start tomoGUI")
        #log_box_layout.addWidget(self.log_output)
        #og_json_layout.addLayout(log_box_layout)
        #left_layout.addLayout(log_json_layout)
        
        # Horizontal splitter between the controls+table panel and the image
        # preview panel. The user can drag the handle between them to make
        # the preview bigger or the table bigger, instead of being locked
        # into our stretch-factor ratio.
        #
        # NOTE on minimum widths: the data-folder row has setFixedWidth(580)
        # on self.data_path plus two buttons, which otherwise pins the left
        # panel's minimum width around ~900 px and leaves the splitter with
        # nowhere to go. Overriding minimumWidth on the container lets the
        # splitter shrink the panel below its children's natural width (the
        # inner widgets just clip off the right edge if you drag that far).
        self._main_splitter = QSplitter(Qt.Horizontal)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setHandleWidth(8)
        self._main_splitter.setStyleSheet(
            "QSplitter::handle { background: #555; }"
            "QSplitter::handle:hover { background: #1a8cff; }"
        )
        _left_container = QWidget()
        _left_container.setLayout(left_layout)
        # 620 keeps the data-folder row (580 px line + Browse buttons) and the
        # tab headers from clipping on the first paint. User can still drag the
        # splitter below this once the window is wider than the handle allows.
        _left_container.setMinimumWidth(620)
        self._main_splitter.addWidget(_left_container)
        main_layout.addWidget(self._main_splitter)

        # ==== RIGHT PANEL ====
        right_layout = QVBoxLayout()
        toolbar_row = QHBoxLayout()
        toolbar_row.setSpacing(8)

        # Neither VisPy nor PyQtGraph available — show a hard error
        if not VISPY_AVAILABLE and not PG_AVAILABLE:
            error_label = QLabel(
                "ERROR: No renderer available!\n\n"
                "Install VisPy for GPU rendering:\n  pip install vispy PyOpenGL\n\n"
                "Or install PyQtGraph for SSH/software rendering:\n  pip install pyqtgraph matplotlib"
            )
            error_label.setStyleSheet("color: red; font-size: 14pt; font-weight: bold; padding: 20px;")
            error_label.setAlignment(Qt.AlignCenter)
            error_label.setWordWrap(True)
            toolbar_row.addWidget(error_label)
            right_layout.addLayout(toolbar_row)
            _right_container = QWidget()
            _right_container.setLayout(right_layout)
            _right_container.setMinimumWidth(400)
            self._main_splitter.addWidget(_right_container)
            self._main_splitter.setStretchFactor(0, 1)
            self._main_splitter.setStretchFactor(1, 1)
            # Start with the controls panel wider than the (empty) preview so
            # buttons and tab headers aren't clipped on first paint.
            self._main_splitter.setSizes([1000, 1050])
            self.setLayout(main_layout)
            return

        # Shared canvas state
        self._last_camera_rect = None
        self._last_image_shape = None
        self.roi_extent = None
        self._drawing_roi = False
        self._roi_visual = None
        self._roi_start = None

        # Scale bar state — rendered as a Qt overlay on top of the canvas
        # widget so it's independent of whichever renderer (VisPy, pyqtgraph)
        # draws the image. The underlying visuals-based approach silently
        # no-ops on several VisPy driver combinations.
        self._scalebar_enabled = True
        self._scalebar_px_size_um = 1.0
        self._scalebar_bar_widget = None
        self._scalebar_text_widget = None

        if VISPY_AVAILABLE:
            # --- VisPy canvas (GPU-accelerated, requires OpenGL) ---
            try:
                self.canvas = scene.SceneCanvas(keys='interactive', show=False)
            except Exception as e:
                print(f"VisPy canvas creation failed: {e}. Falling back to pyqtgraph.")
                globals()['VISPY_AVAILABLE'] = False

        if VISPY_AVAILABLE:
            self.view = self.canvas.central_widget.add_view()
            self.view.camera = scene.PanZoomCamera(aspect=1)
            self.view.camera.flip = (False, True, False)  # row-0 at top
            self.image_visual = visuals.Image(cmap='grays', parent=self.view.scene)
            self.canvas_widget = self.canvas.native
            self.canvas.events.mouse_move.connect(self._on_vispy_mouse_move)
            self.canvas.events.mouse_press.connect(self._on_vispy_mouse_click)
            self.canvas.events.mouse_release.connect(self._on_vispy_mouse_release)
            # Redraw the scale bar when the user zooms or pans. VisPy's
            # camera emits transform_change on every rect update, but the
            # event name is backend-dependent so wrap in try.
            try:
                self.view.camera.events.transform_change.connect(
                    self._update_scalebar)
            except (AttributeError, KeyError):
                # Fall back to a mouse-wheel / draw tick hook.
                self.canvas.events.mouse_wheel.connect(
                    lambda _ev: self._update_scalebar())
        else:
            # --- PyQtGraph canvas (software renderer, works over SSH X11) ---
            self._pg_image_item = pg.ImageItem()
            self._pg_view_box = pg.ViewBox()
            self._pg_view_box.setAspectLocked(True)
            self._pg_view_box.invertY(True)
            self._pg_layout = pg.GraphicsLayoutWidget()
            self._pg_layout.addItem(self._pg_view_box)
            self._pg_view_box.addItem(self._pg_image_item)
            self._pg_roi_item = None
            self.canvas_widget = self._pg_layout
            # Mouse coordinate tracking via SignalProxy (rate-limited)
            self._pg_proxy = pg.SignalProxy(
                self._pg_image_item.scene().sigMouseMoved,
                rateLimit=30, slot=self._pg_mouse_moved
            )
            # Redraw the scale bar when the user zooms or pans.
            self._pg_view_box.sigRangeChanged.connect(self._update_scalebar)

        # Coordinate label
        coord_label = QLabel("(x,y):val ")
        coord_label.setFixedWidth(80)
        coord_label.setStyleSheet("font-size: 11pt;")
        toolbar_row.addWidget(coord_label)
        self.coord_label = QLabel("")
        self.coord_label.setFixedWidth(150)
        self.coord_label.setStyleSheet("font-size: 11pt;")
        toolbar_row.addWidget(self.coord_label)

        # Colormap dropdown
        cmap_label = QLabel(" Cmap ")
        cmap_label.setStyleSheet("font-size: 11pt;")
        cmap_label.setFixedWidth(45)
        toolbar_row.addWidget(cmap_label)
        self.cmap_box = QComboBox()
        self.cmap_box.setFixedWidth(72)
        self.cmap_box.setStyleSheet("font-size: 11pt;")
        self.cmap_box.addItems(["gray", "viridis", "plasma", "inferno", "magma", "cividis"])
        self.cmap_box.setCurrentText(self.default_cmap)
        self.cmap_box.currentIndexChanged.connect(self.update_cmap)
        toolbar_row.addWidget(self.cmap_box)

        # Image control buttons
        draw_box_btn = QPushButton("Draw")
        draw_box_btn.setStyleSheet("font-size: 11pt;")
        draw_box_btn.clicked.connect(self.draw_box)
        draw_box_btn.setFixedWidth(57)
        auto_scale_btn = QPushButton("Auto")
        auto_scale_btn.setStyleSheet("font-size: 11pt;")
        auto_scale_btn.setFixedWidth(57)
        auto_scale_btn.clicked.connect(self.auto_img_contrast)
        reset_scale_btn = QPushButton("Reset")
        reset_scale_btn.setStyleSheet("font-size: 11pt;")
        reset_scale_btn.setFixedWidth(65)
        reset_scale_btn.clicked.connect(self.reset_img_contrast)
        toolbar_row.addWidget(draw_box_btn)
        toolbar_row.addWidget(auto_scale_btn)
        toolbar_row.addWidget(reset_scale_btn)

        # Min/Max inputs
        min_label = QLabel(" Min")
        min_label.setFixedWidth(35)
        min_label.setStyleSheet("font-size: 11pt;")
        toolbar_row.addWidget(min_label)
        self.min_input = QLineEdit()
        self.min_input.setFixedWidth(65)
        self.min_input.setStyleSheet("font-size: 11pt;")
        self.min_input.editingFinished.connect(self.update_vmin_vmax)
        toolbar_row.addWidget(self.min_input)

        max_label = QLabel(" Max")
        max_label.setFixedWidth(35)
        max_label.setStyleSheet("font-size: 11pt;")
        toolbar_row.addWidget(max_label)
        self.max_input = QLineEdit()
        self.max_input.setStyleSheet("font-size: 11pt;")
        self.max_input.setFixedWidth(65)
        self.max_input.editingFinished.connect(self.update_vmin_vmax)
        toolbar_row.addWidget(self.max_input)

        # --- Scale bar controls -----------------------------------------
        # Pixel size (µm) seeds the scale-bar auto-length math; prefilled
        # from the raw HDF5 meta when a file is loaded (see _prefill_pixel_size).
        self.scalebar_toggle = QCheckBox("Bar")
        self.scalebar_toggle.setToolTip("Toggle scale bar overlay")
        self.scalebar_toggle.setChecked(True)
        self.scalebar_toggle.setStyleSheet("font-size: 11pt;")
        self.scalebar_toggle.toggled.connect(self._on_scalebar_toggled)
        toolbar_row.addWidget(self.scalebar_toggle)

        px_label = QLabel(" µm/px")
        px_label.setFixedWidth(55)
        px_label.setStyleSheet("font-size: 11pt;")
        toolbar_row.addWidget(px_label)
        self.pixel_size_input = QDoubleSpinBox()
        self.pixel_size_input.setDecimals(4)
        self.pixel_size_input.setRange(0.0, 1e6)
        self.pixel_size_input.setSingleStep(0.001)
        self.pixel_size_input.setValue(1.0)
        self.pixel_size_input.setFixedWidth(80)
        self.pixel_size_input.setStyleSheet("font-size: 11pt;")
        self.pixel_size_input.setToolTip(
            "Sample pixel size in µm of the unbinned projections. Filled from "
            "the scan's metadata (objective/resolution, converted from its "
            "units — nm at 32-ID) each time a reconstruction is viewed. The "
            "bar also accounts for reconstruction binning, detected from the "
            "image width."
        )
        self.pixel_size_input.valueChanged.connect(self._on_pixel_size_changed)
        toolbar_row.addWidget(self.pixel_size_input)

        self.scalebar_length_label = QLabel("—")
        self.scalebar_length_label.setMinimumWidth(55)
        self.scalebar_length_label.setStyleSheet(
            "font-size: 11pt;"
        )
        self.scalebar_length_label.setToolTip("Current scale-bar length")
        toolbar_row.addWidget(self.scalebar_length_label)

        # Theme toggle button
        self.theme_toggle_btn = QPushButton("" if self.theme_manager.get_current_theme() == 'bright' else "")
        self.theme_toggle_btn.setFixedWidth(35)
        self.theme_toggle_btn.setToolTip("Toggle bright/dark theme")
        self.theme_toggle_btn.clicked.connect(self._toggle_theme)
        toolbar_row.addWidget(self.theme_toggle_btn)

        # Settings button
        settings_btn = QPushButton("⚙")
        settings_btn.setFixedWidth(35)
        settings_btn.setToolTip("Configure remote machine settings")
        settings_btn.clicked.connect(self._open_machine_settings)
        toolbar_row.addWidget(settings_btn)

        toolbar_row.addStretch(1)
        right_layout.addLayout(toolbar_row)
        self._crop_bar = self._build_crop_bar()
        right_layout.addWidget(self._crop_bar)
        self.canvas_widget.installEventFilter(self)

        canvas_slider_frame = QVBoxLayout()
        canvas_slider_frame.setSpacing(2)
        canvas_slider_frame.setContentsMargins(0, 0, 0, 0)
        if not VISPY_AVAILABLE:
            # Histogram LUT widget for manual level adjustment (pyqtgraph only)
            self._pg_hist = pg.HistogramLUTWidget(orientation='vertical')
            self._pg_hist.setImageItem(self._pg_image_item)
            self._pg_hist.setMinimumWidth(100)
            self._pg_hist.setMaximumWidth(130)
            self._pg_hist.item.sigLevelsChanged.connect(self._pg_hist_levels_changed)
            canvas_row = QHBoxLayout()
            canvas_row.addWidget(self.canvas_widget, 1)
            canvas_row.addWidget(self._pg_hist)
            canvas_slider_frame.addLayout(canvas_row)
        else:
            canvas_slider_frame.addWidget(self.canvas_widget)
        # Image Index: slider on its own row (full-width), filename as a
        # small line underneath — frees the slider to span the whole panel
        # and keeps both rows tight so the image gets the vertical back.
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setStyleSheet("""
            QSlider::groove:horizontal { height: 6px; background: #ccc; border-radius: 3px; }
            QSlider::handle:horizontal { background: #4CAF50; border: 1px solid #5c5c5c; width: 12px; height: 12px;
                                            margin: -3px 0; border-radius: 6px; }
        """)
        self.slice_slider.setFixedHeight(14)
        self.slice_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        canvas_slider_frame.addWidget(self.slice_slider)

        self.filename_label = QLabel("")
        self.filename_label.setStyleSheet(
            "font-size: 9pt; padding: 0px;"
        )
        self.filename_label.setFixedHeight(14)
        self.filename_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        canvas_slider_frame.addWidget(self.filename_label)
        right_layout.addLayout(canvas_slider_frame, 8)

        # Tomolog section
        tomolog_group = QGroupBox("Tomolog")
        tomolog_layout = QVBoxLayout()

        # Row 1: Beamline + Scan + Cloud
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Beamline"))
        self.beamline_box = QComboBox()
        self.beamline_box.addItems(["auto", "2-bm", "7-bm", "32-id"])
        self.beamline_box.setToolTip(
            "Slide layout for tomolog. 'auto' reads the beamline from each scan's "
            "metadata (/measurement/instrument/source/beamline).")
        row1.addWidget(self.beamline_box)

        row1.addWidget(QLabel("Scan"))
        self.scan_input = QLineEdit()
        self.scan_input.setPlaceholderText("e.g. 1 or 2-5 or 6,8-15,18")
        row1.addWidget(self.scan_input)

        row1.addWidget(QLabel("Cloud"))
        self.cloud_box = QComboBox()
        self.cloud_box.addItems(["imgur", "globus", "aps"])
        self.cloud_box.setCurrentText("imgur")
        row1.addWidget(self.cloud_box)
        tomolog_layout.addLayout(row1)

        # Row 2: URL
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("URL"))
        self.url_input = QLineEdit()
        row2.addWidget(self.url_input)
        tomolog_layout.addLayout(row2)

        # Row 3: X, Y, Z
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("X"))
        self.x_input = QLineEdit("-1")
        row3.addWidget(self.x_input)
        row3.addWidget(QLabel("Y"))
        self.y_input = QLineEdit("-1")
        row3.addWidget(self.y_input)
        row3.addWidget(QLabel("Z"))
        self.z_input = QLineEdit("-1")
        row3.addWidget(self.z_input)
        tomolog_layout.addLayout(row3)

        # Row 4: Note and Extra params
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Note"))
        self.note_input = QLineEdit()
        row4.addWidget(self.note_input)

        row4.addWidget(QLabel("Extra Params"))
        self.extra_params_input = QLineEdit()
        self.extra_params_input.setPlaceholderText("--public True")
        row4.addWidget(self.extra_params_input)
        tomolog_layout.addLayout(row4)

        # Row 5: Apply button
        row5 = QHBoxLayout()
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self.run_tomolog)
        help_tomolog_btn = QPushButton("help-log")
        help_tomolog_btn.clicked.connect(self.help_tomolog)
        row5.addWidget(apply_btn)
        row5.addWidget(help_tomolog_btn)
        row5.setStretch(0, 3)
        row5.setStretch(1, 1)
        tomolog_layout.addLayout(row5)

        tomolog_group.setLayout(tomolog_layout)
        right_layout.addWidget(tomolog_group, 2)

        # Right panel goes into the splitter created when the left panel was
        # added. Stretch factors mean a resized window grows both sides in
        # proportion; initial sizes seed the ratio before the first resize.
        _right_container = QWidget()
        _right_container.setLayout(right_layout)
        _right_container.setMinimumWidth(400)
        self._main_splitter.addWidget(_right_container)
        # Even stretch so a wider window grows both sides in step, and start
        # with the controls panel slightly wider than the preview so the
        # data-folder row, tab headers and buttons aren't clipped on first
        # paint. User can still drag the handle to any ratio they like.
        self._main_splitter.setStretchFactor(0, 1)
        self._main_splitter.setStretchFactor(1, 1)
        self._main_splitter.setSizes([1050, 1000])
        self.setLayout(main_layout)

        # Apply initial theme after UI is fully built
        self.theme_manager.apply_theme(self.theme_manager.get_current_theme())

    # ===== PARAMS TAB =====
    def _build_params_tab(self):
        params_tab = QWidget()
        outer = QVBoxLayout(params_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.param_widgets = {}
        self._param_row_labels = {}
        #add check box
        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.param_widgets[flag] = (kind, w, include_cb, default)
            self._param_row_labels[flag] = label_widget

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            if flag == "--nsino":
                w.setText("0.5")
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="", include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)

        add_combo("--binning", ["0","1","2","3"], default="0") #opt-in via checkbox


        add_combo("--file-type", ["standard","double_fov"], default="standard") #opt-in via checkbox
        # tomograd-tomocupy: the double-FOV option is a choice (off | auto | fold | pad) shown in place of
        # the --file-type row; it maps to --file-type double_fov --double-fov-mode X (see _apply_double_fov_ui)
        self.double_fov_label = QLabel("double FOV (360\u00b0)")
        self.double_fov_box = QComboBox()
        self.double_fov_box.addItems(list(TC.DOUBLE_FOV_CHOICES))
        self.double_fov_box.setToolTip(
            "360\u00b0 scan with the rotation axis near the detector edge (TomoCuPy --file-type double_fov).\n"
            "off: standard scan.\n"
            "auto: fold when the views cover a full uniform 360\u00b0, else pad (default).\n"
            "fold: tomograd folds the opposite views (half the views, faster; matches pad to ~1.4 %).\n"
            "pad: TomoCuPy's pad360 (taper + zero padding to twice the width).\n"
            "Same output grid and orientation as TomoCuPy in every mode.")
        form.addRow(self.double_fov_label, self.double_fov_box)


        add_dspin("--bright-ratio", 0.0, 1e9, step=0.1, default=1.0) #opt-in via checkbox
        add_dspin("--center-search-step", 0.0, 1e6, step=0.05, default=0.5) #opt-in via checkbox
        add_dspin("--center-search-width", 0.0, 1e6, step=0.5, default=50.0) #opt-in via checkbox
        add_spin("--dezinger", 0, 10000, step=1, default=5) #opt-in via checkbox
        add_spin("--dezinger-threshold", 0, 1000000, step=100, default=5000) 

        add_combo("--fbp-filter", ["none","ramp","shepp","hann","hamming","parzen","cosine","cosine2"], default="parzen") #opt-in via checkbox
        add_spin("--find-center-end-row", -1, 10_000_000, step=1, default=-1) #opt-in via checkbox
        add_spin("--find-center-start-row", 0, 10_000_000, step=1, default=0) #opt-in via checkbox
        add_combo("--flat-linear", ["False","True"], default="False") #opt-in via checkbox

        add_combo("--minus-log", ["True","False"], default="True") #opt-in via checkbox

        add_line("--nsino", "") #opt-in via checkbox
        #add_line("--nsino", "0.5 or [0,0.9]") #opt-in via checkbox
#       add_dspin("--rotation-axis", -1e9, 1e9, step=0.01, default=-1.0)
#       add_combo("--rotation-axis-auto", ["manual","auto"], default="manual")
        add_combo("--rotation-axis-method", ["sift","vo","entropy"], default="sift") #opt-in via checkbox
        add_dspin("--rotation-axis-entropy-mask", 0.0, 1.0, step=0.05, default=0.9,
                  tip="Fraction of the reconstruction used by the entropy "
                      "COR method (--rotation-axis-method entropy).")
        add_line("--rotation-axis-pairs", "[0,1499] or [0,1499,749,2249]")
        add_dspin("--rotation-axis-sift-threshold", 0.0, 1.0, step=0.01, default=0.5)
        add_check("--save-test-results",
                  tip="Write the AI COR search scores to test_results.json "
                      "next to the reconstruction.")


        # Misc / algorithm
        add_combo("--pre-processing", ["True","False"], default="True") #opt-in via checkbox
        add_combo("--reconstruction-algorithm", ["fourierrec","linerec"], default="fourierrec") #opt-in via checkbox

        self.tabs.addTab(params_tab, "Reconstruction")

    def _strip_flag(self, cmd, flag):
        """Remove every ``flag`` (and its value if the flag takes one) from
        ``cmd``. Returns a new list. Used to drop stale flag values that
        would otherwise shadow the AI-COR overrides we append later — argparse
        keeps the *last* occurrence, so any conflicting later value silently
        wins."""
        out = []
        skip = False
        for a in cmd:
            if skip:
                skip = False
                # Store-true flags (e.g. --bin-infer-cache-preprocessed)
                # take no value: don't swallow the next flag with them.
                if not str(a).startswith("--"):
                    continue
            if a == flag:
                skip = True
                continue
            out.append(a)
        return out

    def _recon_exe(self):
        """Executable for reconstruction commands, per the Reconstruction backend box."""
        box = getattr(self, "recon_backend_box", None)
        exe = getattr(self, "tomograd_exe_input", None)
        cexe = getattr(self, "tomocupy_exe_input", None)
        return recon_exe(box.currentText() if box is not None else None,
                         (exe.text().strip() or None) if exe is not None else None,
                         (cexe.text().strip() or None) if cexe is not None else None)

    def _tg_mode(self):
        """True when the tomograd-native tabs drive the reconstruction."""
        box = getattr(self, "recon_backend_box", None)
        return (box is not None and box.currentText() == "tomograd"
                and getattr(self, "tg_panel", None) is not None)

    def _backend(self):
        """Selected reconstruction backend (tomocupy | tomograd | tomograd-tomocupy)."""
        box = getattr(self, "recon_backend_box", None)
        return box.currentText() if box is not None else resolve_backend()

    def _apply_double_fov_ui(self, *_):
        """tomograd-tomocupy: the double-FOV choice (off | auto | fold | pad) replaces the --file-type row
        of the Reconstruction tab; TomoCuPy keeps the --file-type row (checkbox + standard | double_fov).
        The setting is carried over when the backend changes."""
        entry = getattr(self, "param_widgets", {}).get("--file-type")
        box = getattr(self, "double_fov_box", None)
        if entry is None or box is None:
            return
        _kind, w, cb, _default = entry
        tg = self._backend() == "tomograd-tomocupy"
        prev = getattr(self, "_double_fov_ui_tg", None)
        was_tg = False if prev is None else prev      # first call: tomograd syncs from the --file-type row
        if tg and not was_tg:
            on = cb is not None and cb.isChecked() and w.currentText() == "double_fov"
            if on and box.currentText() == "off":
                box.setCurrentText("auto")
            elif not on:
                box.setCurrentText("off")
        elif was_tg and not tg:
            on = box.currentText() != "off"
            if cb is not None:
                cb.setChecked(on)
            w.setCurrentText("double_fov" if on else "standard")
        self._double_fov_ui_tg = tg
        label = getattr(self, "_param_row_labels", {}).get("--file-type")
        if label is not None:
            label.setVisible(not tg)
        w.setVisible(not tg)
        self.double_fov_label.setVisible(tg)
        box.setVisible(tg)

    def _double_fov_choice(self):
        """off | auto | fold | pad for tomograd-tomocupy, from the choice box."""
        box = getattr(self, "double_fov_box", None)
        return box.currentText() if box is not None else "off"

    @staticmethod
    def _cmd_exe(cmd):
        """Executable name of ``cmd``, skipping any "env VAR=…" prefix."""
        for tok in cmd:
            if tok.startswith("-") or "=" in tok or tok == "env":
                continue
            return os.path.basename(tok)
        return None

    def _inject_recon_folder(self, cmd, proj_file=None):
        """Append ``--out-path-name <per-dataset path>`` to every tomocupy
        invocation so new recons land in the Recon Folder bar's location.

        tomocupy treats --out-path-name as a per-dataset path STEM (see
        tomocupy/dataio/writer.py: init_output_files* uses the value
        verbatim as fnameout, then appends '/recon' for try). A bare
        folder like /data2/TEST therefore makes tomocupy write to
        /data2/TEST as if TEST were the recon name — so we must inject
        a per-file path that matches what view_try / view_full expect
        to read back:

            try  -> <recon_folder>/try_center/<basename>
                    (tomocupy appends '/recon' → <P>/recon_NNN.tiff)
            full -> <recon_folder>/<basename>_rec
                    (tomocupy writes files/.h5 at that stem)

        No-op for non-tomocupy commands (tomolog, tomolog-help) so the
        tomolog CLI isn't passed a flag it doesn't understand.
        """
        if not cmd or not isinstance(cmd, list) or not is_recon_exe(self._cmd_exe(cmd)):
            return cmd
        folder = self._recon_folder() if hasattr(self, '_recon_folder') else ""
        if not folder:
            return cmd
        if not proj_file:
            # Without a dataset name we can't build a per-file stem —
            # skip rather than clobber everything into one path.
            return cmd

        # Detect try vs full reconstruction from --reconstruction-type.
        rtype = "full"
        for i, tok in enumerate(cmd):
            if tok == "--reconstruction-type" and i + 1 < len(cmd):
                rtype = cmd[i + 1].strip().lower()
                break
        basename = os.path.splitext(os.path.basename(proj_file))[0]
        if rtype == "try":
            out = os.path.join(folder, "try_center", basename)
        else:
            out = os.path.join(folder, f"{basename}_rec")

        cmd = self._strip_flag(cmd, "--out-path-name")
        return cmd + ["--out-path-name", out]

    def _apply_ai_cor(self, cmd, ai_search_method=None):
        """Return ``cmd`` with the AI-COR flags applied *last*. Any stale
        ``--rotation-axis-*`` / ``--ai-search-method`` / infer flags the
        caller may have already appended are stripped first so argparse
        sees only what we mean.

        The search method (``fine`` or ``full``) defaults to whatever the
        user picked on the AI COR tab. Extra ``--infer-*`` / ``--bin-infer-*``
        parameters the user enabled on that tab are appended too.
        """
        if ai_search_method is None:
            ai_search_method = self._current_ai_search_method()
        ai_flags = self._ai_cor_args(ai_search_method)
        if not ai_flags:
            return cmd

        # Every flag the AI tab (or _ai_cor_args) can emit must be stripped
        # from earlier positions — otherwise an opt-in on the tab could be
        # shadowed by whatever a --config file or another gatherer produced
        # first (argparse keeps the LAST occurrence).
        strip_flags = {"--rotation-axis-method", "--ai-search-method",
                      "--infer-model-path", "--bin-infer-model-path"}
        tab_flags = self._gather_ai_args()
        strip_flags.update(f for f in tab_flags if f.startswith("--"))
        for flag in strip_flags:
            cmd = self._strip_flag(cmd, flag)
        # ai_flags already carries --ai-search-method; don't repeat the tab's
        tab_flags = self._strip_flag(tab_flags, "--ai-search-method")
        cmd = cmd + ai_flags + tab_flags
        # Under recon_steps every stage of a FULL search (level 1, level 2,
        # fine) otherwise re-reads and re-preprocesses the whole dataset —
        # ~1 min per stage on a 28 GB scan, far worse when jobs overlap.
        # With this flag tomocupy preprocesses once in level 1 and reuses the
        # result (the backprojection only reads it). Peak RAM is unchanged;
        # the preprocessed volume is just held until the search finishes.
        cache_flag = "--bin-infer-cache-preprocessed"
        if (ai_search_method == "full" and self._cmd_subcommand(cmd) == "recon_steps"
                and cache_flag not in cmd):
            cmd.append(cache_flag)
        # FULL searches the whole detector width around the seed. Seeding at
        # the detector centre keeps every candidate on the detector, and a
        # previous (possibly wrong) COR can never steer the new search.
        if ai_search_method == "full":
            centre = self._detector_centre(self._cmd_value(cmd, "--file-name"))
            if centre is not None:
                cmd = self._strip_flag(cmd, "--rotation-axis") + ["--rotation-axis", f"{centre:g}"]
        # Scores for the quality gate (test_results.json in the try folder).
        if "--save-test-results" not in cmd:
            cmd.append("--save-test-results")
        return cmd

    @staticmethod
    def _detector_centre(proj_file):
        """Half the projection width of ``proj_file`` (None if unreadable)."""
        try:
            with h5py.File(proj_file, "r", locking=False) as f:
                return float(f["/exchange/data"].shape[2]) / 2.0
        except (OSError, KeyError, TypeError, IndexError):
            return None

    def _read_ai_score_from_try_dir(self, proj_file):
        """Final AI score ('Stage 2') from the try folder's test_results.json,
        or None when the file is missing / unreadable."""
        data_folder = self.data_path.text().strip()
        proj_name = os.path.splitext(os.path.basename(proj_file))[0]
        path = os.path.join(self._recon_folder(data_folder), "try_center", proj_name,
                            "test_results.json")
        try:
            with open(path) as fh:
                return float(json.load(fh)["Stage 2"]["score"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _ai_score_ok(self, proj_file):
        """(ok, score): False when the final AI score is below the AI COR
        tab's minimum. A missing score (older tomocupy) is accepted."""
        score = self._read_ai_score_from_try_dir(proj_file)
        thr = self.ai_min_score.value() if hasattr(self, "ai_min_score") else 0.0
        return (score is None or score >= thr), score

    def _cmd_subcommand(self, cmd):
        """tomocupy subcommand (recon / recon_steps) of ``cmd``, or None."""
        for i, tok in enumerate(cmd[:-1]):
            if is_recon_exe(tok):
                return str(cmd[i + 1])
        return None

    def _ai_cor_args(self, ai_search_method="fine"):
        """Return tomocupy CLI flags that turn on its built-in AI COR finder
        for a `try` reconstruction. Returns [] when the required AI model
        path(s) for the selected search method are not set — callers then
        fall back to whatever COR method they were using.

        Tomocupy runs the try recon and the AI center search in a single
        subprocess and writes ``center_of_rotation.txt`` inside the try
        output directory (``{data}_rec/try_center/{proj}/``).

        The actual ``--infer-model-path`` / ``--bin-infer-model-path`` flags
        are emitted by _gather_ai_args (they live on the AI tab now), so
        this method only returns the mode-switching flags. In ``full`` mode
        both model paths must be set: full runs the two-stage bin refinement
        (reads ``bin_infer_model_path``) and then a final ``run_rec`` that
        internally calls ``_find_center_ai`` (reads ``infer_model_path``).
        """
        if not self._ai_model_paths_ok(ai_search_method):
            return []
        return [
            "--rotation-axis-method", "ai",
            "--ai-search-method", ai_search_method,
        ]

    def _ai_model_paths_ok(self, ai_search_method=None):
        """True when the model path(s) required for the given search method
        exist on disk. Fine needs --infer-model-path. Full needs BOTH
        --bin-infer-model-path and --infer-model-path (the final run_rec
        stage of full still calls _find_center_ai)."""
        if self._backend() == "tomograd-tomocupy":
            return True      # tomograd picks the centre with its sharpness metric: no model files needed
        if ai_search_method is None:
            ai_search_method = self._current_ai_search_method()
        infer = self.ai_infer_model_path.text().strip()
        binfer = self.ai_bin_infer_model_path.text().strip()
        if ai_search_method == "full":
            return (bool(binfer) and os.path.exists(binfer)
                    and bool(infer) and os.path.exists(infer))
        return bool(infer) and os.path.exists(infer)

    def _current_ai_model_path(self):
        """Return the path string of the model that drives the current
        search method (for display / validation messages)."""
        if self._current_ai_search_method() == "full":
            return self.ai_bin_infer_model_path.text().strip()
        return self.ai_infer_model_path.text().strip()

    def _read_ai_cor_from_try_dir(self, proj_file):
        """Read the AI-chosen COR for ``proj_file`` out of
        ``<data>_rec/try_center/<proj>/center_of_rotation.txt``. Returns a
        float on success, or ``None`` if the file is missing/empty/unparseable.

        tomocupy writes this file in ``append`` mode and dumps EVERY candidate
        centre that tied for the maximum score — one per line — then returns
        ``np.mean(tied_centres)`` in memory (see tomocupy/ai/inference.py).
        So the last line is NOT the final answer; it is just the smallest of
        the tied candidates. We must reproduce the mean here, otherwise the
        follow-up full recon runs at the lower bound of the tied range (seen
        on sample 1167: file contains 823.0…801.5, in-memory ``set rotation
        axis 812.25`` = mean of those two bounds)."""
        data_folder = self.data_path.text().strip()
        if not data_folder:
            return None
        proj_name = os.path.splitext(os.path.basename(proj_file))[0]
        cor_txt = os.path.join(self._recon_folder(data_folder), "try_center",
                              proj_name, "center_of_rotation.txt")
        if not os.path.exists(cor_txt):
            return None
        try:
            with open(cor_txt) as fh:
                raw = [ln.strip() for ln in fh if ln.strip()]
            if not raw:
                return None
            vals = []
            for ln in raw:
                try:
                    # Keep .split()[-1] so historical single-line files
                    # ("<label>: <value>") still parse correctly, but iterate
                    # every line and average because tomocupy emits one line
                    # per tied candidate centre.
                    vals.append(float(ln.split()[-1]))
                except ValueError:
                    continue
            if not vals:
                return None
            return sum(vals) / len(vals)
        except OSError:
            return None

    def _gather_params_args(self):
        if self._tg_mode():
            return self.tg_panel.runner_args()
        args = []
        tg_cli = self._backend() == "tomograd-tomocupy"
        for flag, (kind, w, include_cb, _default) in self.param_widgets.items():
            if tg_cli and flag == "--file-type":
                continue             # the double-FOV choice below
            if include_cb is not None and not include_cb.isChecked():
                continue
            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]
        if tg_cli:
            args += TC.double_fov_args(self._double_fov_choice())
        return args


# ===== Beam Hardening TAB =====
    def _build_bhard_tab(self):
        bhard_tab = QWidget()
        outer = QVBoxLayout(bhard_tab)

        #check all button
        ca_layout = QHBoxLayout()
        ca_button = QPushButton("Check all")
        ca_layout.addWidget(ca_button)
        outer.addLayout(ca_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.bhard_widgets = {}
        #add check box before each line
        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.bhard_widgets[flag] = (kind, w, include_cb, default)         

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="",include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)

        def check_all():
            for flag, (kind, w, include_cb, default) in self.bhard_widgets.items():
                if include_cb is not None:
                    include_cb.setChecked(True)
        
        ca_button.clicked.connect(check_all)

        # Beam hardening / source & scintillator
        add_combo("--beam-hardening-method", ["none","standard"], default="none")
        add_combo("--calculate-source", ["none","standard"], default="none")
        add_dspin("--b-storage-ring", 0.0, 10.0, step=0.001, default=0.653)
        add_dspin("--e-storage-ring", 0.0, 50.0, step=0.1, default=6.0)
        add_combo("--filter-1-auto", ["False","True"], default="False")
        add_dspin("--filter-1-density", 0.0, 100.0, step=0.01, default=1.0)
        add_line("--filter-1-material", "none/Al/Cu/...")
        add_dspin("--filter-1-thickness", 0.0, 1e6, step=0.1, default=0.0)
        add_combo("--filter-2-auto", ["False","True"], default="False")
        add_dspin("--filter-2-density", 0.0, 100.0, step=0.01, default=1.0)
        add_line("--filter-2-material", "none/Al/Cu/...")
        add_dspin("--filter-2-thickness", 0.0, 1e6, step=0.1, default=0.0)
        add_combo("--filter-3-auto", ["False","True"], default="False")
        add_dspin("--filter-3-density", 0.0, 100.0, step=0.01, default=1.0)
        add_line("--filter-3-material", "none")
        add_dspin("--filter-3-thickness", 0.0, 1e6, step=0.1, default=0.0)
        add_dspin("--maximum-E", 0.0, 1e9, step=1.0, default=200000.0)
        add_dspin("--maximum-psi-urad", 0.0, 1e9, step=1.0, default=40.0)
        add_dspin("--minimum-E", 0.0, 1e9, step=1.0, default=1000.0)
        add_check("--read-pixel-size")
        add_check("--read-scintillator")
        add_dspin("--sample-density", 0.0, 100.0, step=0.01, default=1.0)
        add_line("--sample-material", "Fe")
        add_dspin("--scintillator-density", 0.0, 100.0, step=0.01, default=6.0)
        add_line("--scintillator-material", "LuAG_Ce")
        add_dspin("--scintillator-thickness", 0.0, 1e6, step=0.1, default=100.0)
        add_dspin("--source-distance", 0.0, 1e9, step=0.1, default=36.0)
        add_dspin("--step-E", 0.0, 1e9, step=1.0, default=500.0)

        self.tabs.addTab(bhard_tab, "Hardening")

    def _gather_bhard_args(self):
        if self._tg_mode():
            return []   # tomograd mode: parameters come from the tomograd tabs
        args = []
        for flag, (kind, w, include_cb, _default) in self.bhard_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue #skip grayed lines                
            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]
        return args
        
        
# ===== Phase TAB =====
    def _build_phase_tab(self):
        phase_tab = QWidget()
        outer = QVBoxLayout(phase_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.phase_widgets = {}

        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.phase_widgets[flag] = (kind, w, include_cb, default)   

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="", include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)

        # Phase retrieval   
        # Phase retrieval only runs under `recon_steps` — tomocupy's `recon`
        # forces --retrieve-phase-method none (see _warn_recon_ignored).
        add_combo("--retrieve-phase-method",
                  ["none","paganin","Gpaganin","FourierFilter","farago"], default="none")
        add_dspin("--pixel-size", 0.0, 1e9, step=0.01, default=0.0)
        # Default matches tomocupy (20 keV): 0 keV makes Paganin divide by zero.
        add_dspin("--energy", 0.0, 1e6, step=0.1, default=20.0)
        add_dspin("--propagation-distance", 0.0, 1e6, step=0.1, default=0.0)        
        add_dspin("--retrieve-phase-W", 0.0, 1.0, step=0.0001,default=0.0002)
        add_dspin("--retrieve-phase-alpha", 0.0, 1e6, step=0.0001,default=0.0)
        add_dspin("--retrieve-phase-delta-beta", 0.0, 1e9, step=0.1,default=1500.0)
        add_spin("--retrieve-phase-pad", 0, 1024, step=1,default=1)
        # FourierFilter method parameters (tomocupy defaults).
        add_dspin("--FFratio", 0.0, 1e9, step=1.0, default=100.0,
                  tip="FourierFilter: filter ratio.")
        add_dspin("--FFdim", 1.0, 2.0, step=1.0, default=2.0,
                  tip="FourierFilter: filter dimensionality (1 or 2).")
        add_spin("--FFlog", 0, 1, step=1, default=0,
                  tip="FourierFilter: 1 = filter the log of the data.")
        add_dspin("--FFpad", 0.0, 1e6, step=1.0, default=150.0,
                  tip="FourierFilter: padding in pixels.")

        self.tabs.addTab(phase_tab, "Phase")

    def _gather_phase_args(self):
        if self._tg_mode():
            return []   # tomograd mode: parameters come from the tomograd tabs
        args = []
        for flag, (kind, w, include_cb, _default) in self.phase_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue #skip grayed lines
            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]
        return args

    # ===== RINGS TAB =====
    def _build_rings_tab(self):
        rings_tab = QWidget()
        outer = QVBoxLayout(rings_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.rings_widgets = {}

        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.rings_widgets[flag] = (kind, w, include_cb, default)   

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="", include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)


        # Stripe/ring filters — default to 'fw' (Fourier-wavelet) so the most
        # commonly-used ring removal is active out of the box.
        add_combo("--remove-stripe-method", ["none","fw","ti","vo-all"], default="fw") #opt-in via checkbox
        add_combo("--fw-filter", ["haar","db5","sym5","sym16"], default="sym16")
        add_spin("--fw-level", 0, 64, step=1, default=7)
        # --fw-pad is not offered: tomocupy declares it store_true with
        # default True, so padding is always on and a checkbox can't disable it.
        add_dspin("--fw-sigma", 0.0, 100.0, step=0.1, default=1.0)
        add_dspin("--ti-beta", 0.0, 1.0, step=0.001, default=0.022)
        add_dspin("--ti-mask", 0.0, 1.0, step=0.01, default=1.0)
        add_spin("--vo-all-dim", 1, 2, step=1, default=1,
                 tip="1 = 1D median filter, 2 = 2D median filter.")
        add_spin("--vo-all-la-size", 1, 4096, step=2, default=61)
        add_spin("--vo-all-sm-size", 1, 4096, step=2, default=21)
        add_dspin("--vo-all-snr", 0.0, 100.0, step=0.1, default=3.0)

        self.tabs.addTab(rings_tab, "Rings")

    def _gather_rings_args(self):
        if self._tg_mode():
            return []   # tomograd mode: parameters come from the tomograd tabs
        args = []
        for flag, (kind, w, include_cb, _default) in self.rings_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue #skip grayed lines

            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                if flag == "--vo-all-dim" and w.value() == 1:
                    # tomocupy declares --vo-all-dim without a type, so a
                    # command-line "1" arrives as a string and fails its
                    # `dim == 1` test, running the 2D filter instead. Its
                    # built-in default is the int 1, so omit the flag.
                    continue
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]

        return args

# ===== Geometry TAB =====
    def _build_Geometry_tab(self):
        Geometry_tab = QWidget()
        outer = QVBoxLayout(Geometry_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.Geometry_widgets = {}

        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.Geometry_widgets[flag] = (kind, w, include_cb, default) 

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="", include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)

        # Geometry & lamino
        add_line("--blocked-views", "[[0,1.2],[3,3.14]]")        
        add_dspin("--rotate-proj-angle", -360.0, 360.0, step=0.1, default=0.0)
        add_spin("--rotate-proj-order", 0, 5, step=1, default=1)        
        add_dspin("--lamino-angle", -90, 90.0, step=0.01, default=0.0)
        add_spin("--lamino-end-row", -1, 10_000_000, step=1, default=-1)
        add_dspin("--lamino-search-step", 0.0, 1e6, step=0.01, default=0.25)
        add_dspin("--lamino-search-width", 0.0, 1e6, step=0.1, default=5.0)
        add_spin("--lamino-start-row", 0, 10_000_000, step=1, default=0)
  
        self.tabs.addTab(Geometry_tab, "Geometry")

    def _gather_Geometry_args(self):
        if self._tg_mode():
            return []   # tomograd mode: parameters come from the tomograd tabs
        args = []
        for flag, (kind, w, include_cb, _default) in self.Geometry_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue #skip grayed lines

            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]

        return args        

# ===== Data TAB =====
    def _build_Data_tab(self):
        Data_tab = QWidget()
        outer = QVBoxLayout(Data_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.data_widgets = {}

        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.data_widgets[flag] = (kind, w, include_cb, default) 

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="", include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)

        add_line("--dark-file-name", "/path/dark.h5")
        add_line("--flat-file-name", "/path/flat.h5")
        add_line("--out-path-name", "/path/out")
        # tomocupy's current formats: h5 = one self-contained file (default;
        # formerly 'h5nolinks'), h5links = virtual dataset over a _parts/ dir
        # (what 'h5' used to mean), h5sino = projection-domain output, zarr.
        add_combo("--save-format", ["h5","h5links","h5sino","tiff","zarr"], default="h5") #opt-in via checkbox
        add_combo("--zarr-compression", ["blosclz","lz4","zstd"], default="blosclz",
                  tip="Compressor for --save-format zarr.")
        add_line("--zarr-chunk", "8,64,64",
                 tip="Chunk shape for --save-format zarr (z,y,x).")
        add_check("--config-update")
        add_line("--logs-home", "/home/user/logs") #opt-in via checkbox
        add_check("--verbose") #opt-in via checkbox
        
        self.tabs.addTab(Data_tab, "Data")

    def _gather_Data_args(self):
        if self._tg_mode():
            return []   # tomograd mode: parameters come from the tomograd tabs
        args = []
        for flag, (kind, w, include_cb, _default) in self.data_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue #skip grayed lines

            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]

        return args        


# ===== Performance TAB =====
    def _build_Performance_tab(self):
        Performance_tab = QWidget()
        outer = QVBoxLayout(Performance_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_host = QWidget()
        form = QFormLayout(form_host)
        scroll.setWidget(form_host)
        outer.addWidget(scroll)

        self.perf_widgets = {}

        def _add_row(flag, kind, w, default=None, label_text=None, include=True):
            #include: show the checkbox, not--> always include in params
            label_text = label_text or flag

            # label cell = [ include_cb | "flag" ]
            label_widget = QWidget()
            h = QHBoxLayout(label_widget)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)

            include_cb = None

            if include:
                include_cb = QCheckBox()
                include_cb.setChecked(False) #default not enable
                h.addWidget(include_cb)
                lbl.setEnabled(False) #defalut not check
                w.setEnabled(False)

                def on_toggle(checked):
                    lbl.setEnabled(checked)
                    w.setEnabled(checked)
                    if not checked:
                        # reset to a sensible "off" state
                        if kind in ("spin", "dspin") and default is not None:
                            w.blockSignals(True)
                            w.setValue(default)
                            w.blockSignals(False)
                        elif kind == "combo":
                            if default is not None:
                                w.setCurrentText(str(default))
                            else:
                                w.setCurrentIndex(0)
                        elif kind == "line":
                            w.clear()
                        elif kind == "check":
                            w.setChecked(False)

                include_cb.toggled.connect(on_toggle)
            else:
                lbl.setEnabled(True)
                w.setEnabled(True)
            h.addWidget(lbl)
            h.addStretch(1)
            form.addRow(label_widget, w)

            self.perf_widgets[flag] = (kind, w, include_cb, default) 

        def add_line(flag, placeholder="", tip="", width=240, include=True):
            w = QLineEdit()
            if placeholder:
                w.setPlaceholderText(placeholder)
            if tip:
                w.setToolTip(tip)
            w.setFixedWidth(width)
            _add_row(flag, "line", w, default="",include=include)

        def add_combo(flag, items, default=None, tip="", include=True):
            w = QComboBox()
            w.addItems(items)
            if default in items:
                w.setCurrentText(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "combo", w, default=default, include=include)

        def add_check(flag, tip="", include=True):
            w = QCheckBox()
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "check", w, default=False, include=include)

        def add_spin(flag, minv, maxv, step=1, default=None, tip="", include=True):
            w = QSpinBox()
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "spin", w, default=default, include=include)

        def add_dspin(flag, minv, maxv, step=0.1, default=None, tip="", include=True):
            w = QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(minv, maxv)
            w.setSingleStep(step)
            if default is not None:
                w.setValue(default)
            if tip:
                w.setToolTip(tip)
            _add_row(flag, "dspin", w, default=default, include=include)

        # Perfomance related settings
        # Clear output folder before each run — opt-in via its checkbox. When
        # ticked the value defaults to True so stale partial reconstructions
        # don't linger; unticked, tomocupy's own default (False) applies.
        add_combo("--clear-folder", ["False","True"], default="True")
        add_combo("--dtype", ["float32","float16"], default="float32") #opt-in via checkbox
        add_spin("--start-column", 0, 10_000_000, step=1, default=0) #opt-in via checkbox
        add_spin("--end-column", -1, 10_000_000, step=1, default=-1) #opt-in via checkbox
        add_spin("--start-proj", 0, 10_000_000, step=1, default=0) #opt-in via checkbox
        add_spin("--end-proj", -1, 10_000_000, step=1, default=-1) #opt-in via checkbox
        add_spin("--start-row", 0, 10_000_000, step=1, default=0) #opt-in via checkbox
        add_spin("--end-row", -1, 10_000_000, step=1, default=-1) #opt-in via checkbox
        add_spin("--nproj-per-chunk", 1, 65535, step=1, default=8) #opt-in via checkbox
        add_spin("--nsino-per-chunk", 1, 65535, step=1, default=8) #opt-in via checkbox
        add_spin("--max-read-threads", 1, 1024, step=1, default=4) #opt-in via checkbox
        add_spin("--max-write-threads", 1, 1024, step=1, default=8) #opt-in via checkbox

  
        self.tabs.addTab(Performance_tab, "Performance")

    def _gather_Performance_args(self):
        if self._tg_mode():
            return []   # tomograd mode: parameters come from the tomograd tabs
        args = []
        for flag, (kind, w, include_cb, _default) in self.perf_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue #skip grayed lines

            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind == "spin":
                args += [flag, str(w.value())]
            elif kind == "dspin":
                args += [flag, str(w.value())]

        return args

# ===== AI COR TAB =====
    def _build_ai_tab(self):
        """AI COR settings tab. Two columns side-by-side:
          - Left  = FINE model  (--infer-*)
          - Right = FULL model  (--bin-infer-*)

        Each column owns its own --*-model-path field (previously a single
        shared field on the Main tab). The --ai-search-method selector at
        the top decides which column drives _apply_ai_cor."""
        ai_tab = QWidget()
        outer = QVBoxLayout(ai_tab)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(6, 6, 6, 6)
        scroll.setWidget(host)
        outer.addWidget(scroll)

        self.ai_widgets = {}

        # Header: search-method selector (always sent).
        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        method_label = QLabel("--ai-search-method")
        method_label.setStyleSheet("QLabel { font-weight: bold; }")
        header_row.addWidget(method_label)
        method_combo = QComboBox()
        method_combo.addItems(["fine", "full"])
        # Default to FULL paired with the single-level bin-infer defaults
        # below. Two-level FULL has a reproducible tomocupy bug on this
        # site's data (Level 2 picks off-center bins, fine sub-stage then
        # saturates in the narrow window); the single-level config
        # [0.05] + [10] catches a wide range at Level 1 and gives the fine
        # sub-stage a ~±40 px window — big enough to escape the model's
        # saturation plateau and pick cleanly. Users can flip to FINE from
        # the combo for one-off runs.
        method_combo.setCurrentText("full")
        method_combo.setToolTip(
            "fine: single-stage inference_pipeline (uses FINE model only).\n"
            "full: coarse search followed by fine refinement — pairs with "
            "the --bin-infer-bin-sizes / --bin-infer-bin-counts settings "
            "below. One-level default avoids the known two-level sub-stage "
            "saturation on battery/NMC-style samples.")
        header_row.addWidget(method_combo)
        min_lbl = QLabel("min score")
        min_lbl.setToolTip("Quality gate for AI results.")
        header_row.addWidget(min_lbl)
        self.ai_min_score = QDoubleSpinBox()
        self.ai_min_score.setRange(0.0, 1.0)
        self.ai_min_score.setDecimals(2)
        self.ai_min_score.setSingleStep(0.05)
        self.ai_min_score.setValue(0.0)
        self.ai_min_score.setToolTip(
            "Optional quality gate: an AI COR whose final score (tomocupy's "
            "'Stage 2' score) is below this is marked 'AI uncertain' — not "
            "written to the table / rot_cen.json, no Full reconstruction. Off "
            "(0) by default: on test scans correct results scored as low as "
            "0.09, so the score does not reliably separate good from bad.")
        header_row.addWidget(self.ai_min_score)
        header_row.addStretch(1)
        host_layout.addLayout(header_row)
        # Register directly (no include checkbox) so _gather_ai_args emits it.
        self.ai_widgets["--ai-search-method"] = ("combo", method_combo, None, "full")

        # Split: two group boxes side-by-side.
        split_row = QHBoxLayout()
        split_row.setSpacing(10)
        fine_group = QGroupBox("FINE model  (--infer-*)")
        full_group = QGroupBox("FULL model  (--bin-infer-*)")
        fine_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        full_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        fine_outer = QVBoxLayout(fine_group)
        full_outer = QVBoxLayout(full_group)
        fine_form_host = QWidget()
        full_form_host = QWidget()
        fine_form = QFormLayout(fine_form_host)
        full_form = QFormLayout(full_form_host)
        fine_form.setLabelAlignment(Qt.AlignLeft)
        full_form.setLabelAlignment(Qt.AlignLeft)
        fine_outer.addWidget(fine_form_host)
        full_outer.addWidget(full_form_host)
        split_row.addWidget(fine_group, 1)
        split_row.addWidget(full_group, 1)
        host_layout.addLayout(split_row)
        host_layout.addStretch(1)

        # Site-default checkpoints. They are DIFFERENT files — the FINE and
        # FULL searches use structurally different model architectures
        # (FULL adds the feature-aggregator layers), so loading one as the
        # other crashes tomocupy out of the coarse stage before the fine
        # stage can run.
        #   FINE  -- fine_v2.pt in the repo's AImodels folder (the models
        #            are not package data, so a regular `pip install .` does
        #            not copy them: fall back to the shared repo checkout,
        #            then to the old tomoguiAI env copy).
        #   FULL  -- epoch_26.pt in TANGS's training checkpoint tree
        #            (world-readable). Point this at a newer checkpoint when
        #            one becomes authoritative.
        _fine_candidates = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "AImodels", "fine_v2.pt"),
            "/home/beams/USERTXM/Software/tomogui/src/tomogui/AImodels/fine_v2.pt",
            "/home/beams/USERTXM/conda/anaconda/envs/tomoguiAI/lib/python3.11/"
            "site-packages/tomogui/AImodels/fine_v2.pt",
        ]
        _default_fine_model = next((c for c in _fine_candidates if os.path.exists(c)),
                                   _fine_candidates[0])
        _default_full_model = ("/home/beams/TANGS/conda/tomocor_models/"
                               "2026_09_24-11_37_44-model_ViT-L-16-lr_2e-05-"
                               "b_2-j_4-p_amp/checkpoints/epoch_26.pt")

        def make_helpers(form):
            """Return (add_line, add_combo, add_check, add_spin, add_path) that
            all target the given QFormLayout. Row structure matches the old
            single-form version: [include_cb] [label] : [widget]."""

            def _add_row(flag, kind, w, default=None, label_text=None,
                         include=True, visual=None):
                label_text = label_text or flag
                label_widget = QWidget()
                h = QHBoxLayout(label_widget)
                h.setContentsMargins(0, 0, 0, 0)
                h.setSpacing(6)
                lbl = QLabel(label_text)
                include_cb = None
                if include:
                    include_cb = QCheckBox()
                    include_cb.setChecked(False)
                    h.addWidget(include_cb)
                    lbl.setEnabled(False)
                    (visual or w).setEnabled(False)

                    def on_toggle(checked, _w=w, _lbl=lbl, _v=visual,
                                  _kind=kind, _default=default):
                        _lbl.setEnabled(checked)
                        (_v or _w).setEnabled(checked)
                        if not checked:
                            if _kind in ("spin", "dspin") and _default is not None:
                                _w.blockSignals(True)
                                _w.setValue(_default)
                                _w.blockSignals(False)
                            elif _kind == "combo":
                                if _default is not None:
                                    _w.setCurrentText(str(_default))
                                else:
                                    _w.setCurrentIndex(0)
                            elif _kind == "line":
                                _w.clear()
                            elif _kind == "check":
                                _w.setChecked(False)

                    include_cb.toggled.connect(on_toggle)
                else:
                    lbl.setEnabled(True)
                    (visual or w).setEnabled(True)
                h.addWidget(lbl)
                h.addStretch(1)
                form.addRow(label_widget, visual or w)
                self.ai_widgets[flag] = (kind, w, include_cb, default)

            def add_line(flag, placeholder="", tip="", width=240, include=True,
                         default_text=""):
                w = QLineEdit()
                if placeholder:
                    w.setPlaceholderText(placeholder)
                if tip:
                    w.setToolTip(tip)
                w.setFixedWidth(width)
                if default_text:
                    w.setText(default_text)
                _add_row(flag, "line", w, default="", include=include)

            def add_combo(flag, items, default=None, tip="", include=True):
                w = QComboBox()
                w.addItems(items)
                if default in items:
                    w.setCurrentText(default)
                if tip:
                    w.setToolTip(tip)
                _add_row(flag, "combo", w, default=default, include=include)

            def add_check(flag, tip="", include=True, default_checked=False):
                w = QCheckBox()
                if default_checked:
                    w.setChecked(True)
                if tip:
                    w.setToolTip(tip)
                _add_row(flag, "check", w, default=False, include=include)

            def add_spin(flag, minv, maxv, step=1, default=None, tip="",
                         include=True):
                w = QSpinBox()
                w.setRange(minv, maxv)
                w.setSingleStep(step)
                if default is not None:
                    w.setValue(default)
                if tip:
                    w.setToolTip(tip)
                _add_row(flag, "spin", w, default=default, include=include)

            def add_path(flag, default_text="", placeholder="", tip=""):
                """Model-path row with a Browse button. Always sent (no include
                checkbox) — the path is essential for the mode."""
                container = QWidget()
                hb = QHBoxLayout(container)
                hb.setContentsMargins(0, 0, 0, 0)
                hb.setSpacing(4)
                le = QLineEdit()
                if placeholder:
                    le.setPlaceholderText(placeholder)
                if tip:
                    le.setToolTip(tip)
                if default_text:
                    le.setText(default_text)
                hb.addWidget(le, 1)
                btn = QPushButton("Browse")
                btn.setFixedWidth(65)

                def _browse():
                    fn, _ = QFileDialog.getOpenFileName(
                        self, "Select model weights", "",
                        "Model files (*.pth *.pt);;All files (*)")
                    if fn:
                        le.setText(fn)

                btn.clicked.connect(_browse)
                hb.addWidget(btn)
                _add_row(flag, "line", le, default="", include=False,
                         visual=container)
                return le

            return add_line, add_combo, add_check, add_spin, add_path

        add_line_f, add_combo_f, add_check_f, add_spin_f, add_path_f = make_helpers(fine_form)
        add_line_b, add_combo_b, add_check_b, add_spin_b, add_path_b = make_helpers(full_form)

        # ---- FINE (--infer-*) column ------------------------------------
        self.ai_infer_model_path = add_path_f(
            "--infer-model-path", default_text=_default_fine_model,
            placeholder="Path to FINE model weights (.pth/.pt)",
            tip="Path to the FINE model checkpoint used by the "
                "single-stage inference_pipeline (fine search mode).")
        # --infer-use-8bits / --bin-infer-use-8bits are not offered: tomocupy
        # declares them store_true with default True, so requantization is
        # always on and an unticked checkbox would not turn it off.
        add_combo_f("--infer-binning", ["0", "1", "2", "3"], default="1",
                    include=False,
                    tip="Binning (2^n) used for the FINE AI search. tomocupy "
                        "swaps --binning for this value during the search, "
                        "so the Reconstruction tab's --binning does not "
                        "apply here. Default 1 (half resolution, faster); "
                        "0 = full resolution.")
        # tomocupy's `list_of_floats` / `list_of_ints` CLI parsers want
        # bare comma-separated values — passing "[1,2,4]" is rejected with
        # `invalid list_of_floats value: '[1,2,4]'`. Placeholders & defaults
        # must therefore be unbracketed.
        add_line_f("--infer-downsample-factor",
                   placeholder="1 or 1,2,4",
                   tip="List of downsample factors applied to try slices "
                       "(comma-separated, no brackets).")
        add_line_f("--infer-num-windows",
                   placeholder="3",
                   tip="Number of aggregation windows per slice "
                       "(comma-separated, no brackets).")
        add_line_f("--infer-window-size",
                   placeholder="518",
                   tip="Square window size (DINOv2 native = 518). "
                       "Comma-separated, no brackets.")
        add_spin_f("--infer-seed-number", 0, 1_000_000, step=1, default=10,
                   tip="RNG seed for reproducibility.")
        add_combo_f("--infer-input-data-type", ["raw", "try"], default="raw",
                    tip="Which cache the AI inference reads from.")
        add_check_f("--infer-save-intermediate-data",
                    tip="Save per-slice model predictions to predicts_all.npz.")
        add_line_f("--infer-input-dir",
                   placeholder="/path/to/tiff/dir or blank",
                   tip="Direct TIFF input dir (bypass try cache).")
        add_line_f("--infer-batch-list",
                   placeholder="/path/to/list.txt or blank",
                   tip="Batch txt file listing input directories.")
        add_line_f("--infer-out-dir-name",
                   placeholder="/path/for/output or blank",
                   tip="Output batches directory.")

        # ---- FULL (--bin-infer-*) column --------------------------------
        self.ai_bin_infer_model_path = add_path_b(
            "--bin-infer-model-path", default_text=_default_full_model,
            placeholder="Path to FULL model weights (.pth/.pt)",
            tip="Path to the FULL model checkpoint used by the two-stage "
                "bin_inference_pipeline (full search mode). Default: "
                "epoch_26.pt in TANGS's training checkpoint tree. "
                "DIFFERENT architecture from the FINE model — do not "
                "cross-wire the two paths.")
        # Full-range hierarchical search, as recommended by the tomocupy AI
        # maintainer since tomocupy main flipped its defaults (2026-11-27):
        # --use-relative-bin-size --bin-infer-bin-sizes 0.05,0.0125
        # --bin-infer-bin-counts 20,4. Without --use-relative-bin-size the
        # sizes are read as PIXELS (0.05 px bins → a half-pixel search that
        # just returns the seed), and newer tomocupy defaults it to off, so
        # it is always sent. 20 x 0.05 = the whole detector width.
        # HARD CONSTRAINT: both lists must have equal length (tomocupy
        # exits on mismatch). If you change one, change the other.
        # NO BRACKETS — tomocupy's list parsers reject "[0.05]" with
        # `invalid list_of_floats value`. Comma-separated bare values only.
        # include=False → shipped on every FULL run without needing a tick.
        add_check_b("--use-relative-bin-size", include=False, default_checked=True,
                    tip="Read --bin-infer-bin-sizes as fractions of the "
                        "projection width. Required for the defaults below; "
                        "untick only to give bin sizes in pixels.")
        add_line_b("--bin-infer-bin-sizes",
                   placeholder="0.05,0.0125",
                   default_text="0.05,0.0125",
                   include=False,
                   tip="Bin width per coarse level, as a FRACTION of the "
                       "detector width (with --use-relative-bin-size). "
                       "Comma-separated, no brackets. Default 0.05,0.0125 → "
                       "80.8 px then 20.2 px bins on a 1616-px detector. Must "
                       "have the same length as --bin-infer-bin-counts.")
        add_line_b("--bin-infer-bin-counts",
                   placeholder="20,4",
                   default_text="20,4",
                   include=False,
                   tip="Number of bins per coarse level. Must be even. "
                       "Comma-separated, no brackets. Default 20,4 → level 1 "
                       "covers the whole detector width (20 × 0.05), level 2 "
                       "refines over 4 bins. Must have the same length as "
                       "--bin-infer-bin-sizes.")
        add_spin_b("--bin-infer-num-frames", 1, 1024, step=1, default=2,
                   tip="Frames aggregated per bin.")
        add_line_b("--bin-infer-num-windows",
                   placeholder="10",
                   tip="Aggregation windows for bin inference "
                       "(comma-separated, no brackets).")
        add_line_b("--bin-infer-window-size",
                   placeholder="518",
                   tip="Square window size for bin inference "
                       "(comma-separated, no brackets).")
        add_spin_b("--bin-infer-aggregator-depth", 1, 64, step=1, default=5,
                   tip="Attention layers in the feature aggregator.")
        add_spin_b("--bin-infer-aggregator-num-heads", 1, 64, step=1, default=12,
                   tip="Attention heads per layer.")
        add_line_b("--bin-infer-downsample-factor",
                   placeholder="1",
                   tip="Downsample factor applied to try slices (bin mode) "
                       "(comma-separated, no brackets).")
        add_combo_b("--bin-infer-input-data-type", ["raw", "try"], default="raw",
                    tip="Which cache the bin AI reads from.")
        add_spin_b("--bin-infer-seed-number", 0, 1_000_000, step=1, default=10,
                   tip="RNG seed for reproducibility (bin mode).")
        add_combo_b("--bin-infer-binning", ["0", "1", "2", "3"], default="1",
                    include=False,
                    tip="Binning (2^n) used for the coarse FULL search levels. "
                        "Like --infer-binning, it replaces --binning during "
                        "the search. Default 1 (half resolution, faster); "
                        "0 = full resolution.")
        add_check_b("--bin-infer-save-intermediate-data",
                    tip="Save per-slice bin predictions to range_predicts_all.npz.")
        # New in stang292/tomocupy@develop: cache the preprocessed stack so
        # a two-stage full search doesn't redo preprocessing between stages.
        # Costs RAM but saves wall-clock on big datasets.
        add_check_b("--bin-infer-cache-preprocessed",
                    tip="Preprocess the projections once and reuse them for "
                        "every stage of a 'full' search instead of re-reading "
                        "the dataset each time. Only affects recon_steps, and "
                        "the GUI turns it on automatically there.")
        add_line_b("--bin-infer-input-dir",
                   placeholder="/path/to/tiff/dir or blank")
        add_line_b("--bin-infer-batch-list",
                   placeholder="/path/to/list.txt or blank")
        add_line_b("--bin-infer-out-dir-name",
                   placeholder="/path/for/output or blank")

        self.tabs.addTab(ai_tab, "AI COR")

    def _gather_ai_args(self):
        """Return the AI-COR CLI flags currently enabled on the AI tab.
        Skipped when the required model path(s) for the selected search
        method are not set (nothing else makes sense without a model)."""
        if not self._ai_model_paths_ok():
            return []
        if self._backend() == "tomograd-tomocupy":
            return []        # the model / inference flags are not used by tomograd
        args = []
        for flag, (kind, w, include_cb, _default) in self.ai_widgets.items():
            if include_cb is not None and not include_cb.isChecked():
                continue
            if kind == "line":
                val = w.text().strip()
                if val != "":
                    args += [flag, val]
            elif kind == "combo":
                args += [flag, w.currentText().strip()]
            elif kind == "check":
                if w.isChecked():
                    args += [flag]
            elif kind in ("spin", "dspin"):
                args += [flag, str(w.value())]
        return args

    def _current_ai_search_method(self):
        """Read the AI search method (fine|full) from the tab widget."""
        entry = getattr(self, 'ai_widgets', {}).get("--ai-search-method")
        if entry is None:
            return "fine"
        _, w, _, _ = entry
        try:
            return w.currentText().strip() or "fine"
        except (AttributeError, RuntimeError):
            return "fine"

        # ===== advanced config tab====
    def _build_fsc_tab(self):
        """Resolution tab: Fourier shell correlation of a reconstructed volume (both backends)."""
        try:
            from .fsc_tab import FSCTab
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            self.fsc_tab = FSCTab(self)
            scroll.setWidget(self.fsc_tab)
            self.tabs.addTab(scroll, "Resolution")
        except Exception as e:  # noqa: BLE001
            self.fsc_tab = None
            self.log_output.append(f'<span style="color:orange;">Resolution (FSC) tab unavailable: {e}</span>')

    def _build_advanced_config_tab(self):
        config_tab = QWidget()
        self.tabs.addTab(config_tab, "Advanced Config")
        config_main = QVBoxLayout(config_tab) #main layout for the tab
        config_txt_main = QHBoxLayout() #layout for left/right
        config_rows = QHBoxLayout()
        config_rows.setSpacing(5)
        # some common functions for both try/full
        func_box = QHBoxLayout()
        self.use_conf_box = QCheckBox("Enable config")
        self.use_conf_box.setChecked(False)
        func_box.addWidget(self.use_conf_box)
        load_config_btn = QPushButton("Load Config")
        save_config_btn = QPushButton("Save Config")
        save_params_btn = QPushButton("Save Params")
        save_params_btn.setToolTip("Save all current GUI reconstruction parameters for the selected dataset")
        load_config_btn.clicked.connect(self.load_config)
        save_config_btn.clicked.connect(self.save_config)
        save_params_btn.clicked.connect(self._save_current_scan_params)
        func_box.addWidget(load_config_btn)
        func_box.addWidget(save_config_btn)
        func_box.addWidget(save_params_btn)
        config_main.addLayout(func_box)
        #left frame for Try
        left_try_box = QGroupBox("Try Recon Config")
        #left - row 1: config txt box
        left_try_layout = QVBoxLayout()
        self.config_editor_try = QTextEdit()
        self.config_editor_try.setFixedHeight(300)
        self.config_editor_try.setStyleSheet("QTextEdit { border: 1px solid gray; font-size: 12.5pt; }")
        self.config_editor_try.focusInEvent = lambda event: self.highlight_editor(self.config_editor_try, event)
        self.config_editor_try.focusOutEvent = lambda event: self.unhighlight_editor(self.config_editor_try, event)
        left_try_layout.addWidget(self.config_editor_try)
        left_try_box.setLayout(left_try_layout)
        #right - row 1: conf full txt box
        right_full_box = QGroupBox("Full Recon Config")
        right_full_layout = QVBoxLayout()
        self.config_editor_full = QTextEdit()
        self.config_editor_full.setFixedHeight(300)
        self.config_editor_full.setStyleSheet("QTextEdit { border: 1px solid gray; font-size: 12.5pt; }")
        self.config_editor_full.focusInEvent = lambda event: self.highlight_editor(self.config_editor_full, event)
        self.config_editor_full.focusOutEvent = lambda event: self.unhighlight_editor(self.config_editor_full, event)
        right_full_layout.addWidget(self.config_editor_full)
        right_full_box.setLayout(right_full_layout)

        self.active_editor = self.config_editor_try
        config_txt_main.addWidget(left_try_box,1)
        config_txt_main.addWidget(right_full_box,1)
        config_main.addLayout(config_txt_main)

    #     # ==== BATCH PROCESSING TAB ====
    #     batch_tab = QWidget()
    #    self.tabs.addTab(batch_tab, "Batch Processing")
    #     self._build_batch_tab(batch_tab)

    # def _build_batch_tab(self, batch_tab):
    #    """Build the batch processing tab for managing multiple datasets"""
    #     main_layout = QVBoxLayout(batch_tab)

    #     # Top controls
    #     controls_layout = QHBoxLayout()

    #    refresh_list_btn = QPushButton("Refresh File List")
    #     refresh_list_btn.clicked.connect(self._refresh_batch_file_list)
    #     controls_layout.addWidget(refresh_list_btn)

    #    save_cor_btn = QPushButton("Save COR to CSV")
    #     save_cor_btn.clicked.connect(self._batch_save_cor_csv)
    #    save_cor_btn.setToolTip("Save COR values to batch_cor_values.csv in data folder")
    #     controls_layout.addWidget(save_cor_btn)

    #    load_cor_btn = QPushButton("Load COR from CSV")
    #     load_cor_btn.clicked.connect(self._batch_load_cor_csv)
    #    load_cor_btn.setToolTip("Load COR values from batch_cor_values.csv in data folder")
    #     controls_layout.addWidget(load_cor_btn)

    #     controls_layout.addStretch()

    #    select_all_btn = QPushButton("Select All")
    #     select_all_btn.clicked.connect(self._batch_select_all)
    #     controls_layout.addWidget(select_all_btn)

    #    deselect_all_btn = QPushButton("Deselect All")
    #     deselect_all_btn.clicked.connect(self._batch_deselect_all)
    #     controls_layout.addWidget(deselect_all_btn)

    #     main_layout.addLayout(controls_layout)

    #     # File list table
    #     self.batch_file_table = QTableWidget()
    #     self.batch_file_table.setColumnCount(9)
    #     self.batch_file_table.setHorizontalHeaderLabels([
    #        "Select", "Filename", "Size", "COR", "Status", "View Data", "View Try", "View Full", "Actions"
    #     ])

    #     # Configure table
    #     self.batch_file_table.setSelectionBehavior(QAbstractItemView.SelectRows)
    #     self.batch_file_table.setSortingEnabled(True)  # Enable column sorting
    #     header = self.batch_file_table.horizontalHeader()
    #     header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # Select checkbox
    #     header.setSectionResizeMode(1, QHeaderView.Interactive)  # Filename - user can resize
    #     header.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # Size
    #     header.setSectionResizeMode(3, QHeaderView.ResizeToContents)  # COR
    #     header.setSectionResizeMode(4, QHeaderView.ResizeToContents)  # Status
    #     header.setSectionResizeMode(5, QHeaderView.ResizeToContents)  # View Data
    #     header.setSectionResizeMode(6, QHeaderView.ResizeToContents)  # View Try
    #     header.setSectionResizeMode(7, QHeaderView.ResizeToContents)  # View Full
    #     header.setSectionResizeMode(8, QHeaderView.ResizeToContents)  # Actions
    #     header.setSectionsClickable(True)  # Make headers clickable for sorting

    #     # Set initial width for filename column to be wider (can be resized by user)
    #     self.batch_file_table.setColumnWidth(1, 400)

    #     main_layout.addWidget(self.batch_file_table)

    #     # Machine and GPU configuration
    #     machine_layout = QHBoxLayout()
    #    machine_layout.addWidget(QLabel("Target Machine:"))

    #     self.batch_machine_box = QComboBox()
    #    self.batch_machine_box.addItems(["Local", "tomo1", "tomo2", "tomo3", "tomo4", "tomo5"])
    #    self.batch_machine_box.setCurrentText("Local")
    #    self.batch_machine_box.setToolTip("Select machine to run batch reconstructions")
    #     machine_layout.addWidget(self.batch_machine_box)

    #     machine_layout.addSpacing(20)
    #    machine_layout.addWidget(QLabel("GPUs per machine:"))

    #     self.batch_gpus_per_machine_batch = QSpinBox()
    #     self.batch_gpus_per_machine_batch.setMinimum(1)
    #     self.batch_gpus_per_machine_batch.setMaximum(8)
    #     self.batch_gpus_per_machine_batch.setValue(1)
    #    self.batch_gpus_per_machine_batch.setToolTip("Number of GPUs available on the target machine (1 job per GPU)")
    #     machine_layout.addWidget(self.batch_gpus_per_machine_batch)

    #     machine_layout.addSpacing(20)
    #    self.batch_queue_label = QLabel("Queue: 0 jobs waiting")
    #     machine_layout.addWidget(self.batch_queue_label)

    #     machine_layout.addStretch()
    #     main_layout.addLayout(machine_layout)

    #     # Batch operations
    #     batch_ops_layout = QHBoxLayout()

    #    batch_ops_layout.addWidget(QLabel("Batch Operations (on selected):"))

    #    batch_try_btn = QPushButton("Run Try on Selected")
    #     batch_try_btn.clicked.connect(self._batch_run_try_selected)
    #     batch_ops_layout.addWidget(batch_try_btn)

    #    batch_full_btn = QPushButton("Run Full on Selected")
    #     batch_full_btn.clicked.connect(self._batch_run_full_selected)
    #     batch_ops_layout.addWidget(batch_full_btn)

    #    self.batch_stop_btn = QPushButton("Stop Queue")
    #     self.batch_stop_btn.clicked.connect(self._batch_stop_queue)
    #     self.batch_stop_btn.setEnabled(False)
    #     batch_ops_layout.addWidget(self.batch_stop_btn)

    #     batch_ops_layout.addStretch()

    #    remove_selected_btn = QPushButton("Remove Selected from List")
    #     remove_selected_btn.clicked.connect(self._batch_remove_selected)
    #     batch_ops_layout.addWidget(remove_selected_btn)

    #     main_layout.addLayout(batch_ops_layout)

    #     # Progress section
    #    progress_group = QGroupBox("Batch Progress")
    #     progress_layout = QVBoxLayout()

    #     self.batch_progress_bar = QProgressBar()
    #     self.batch_progress_bar.setValue(0)
    #     progress_layout.addWidget(self.batch_progress_bar)

    #    self.batch_status_label = QLabel("Ready")
    #     progress_layout.addWidget(self.batch_status_label)

    #     progress_group.setLayout(progress_layout)
    #     main_layout.addWidget(progress_group)

    #     # Initialize batch state
    #     self.batch_file_list = []
    #     self.batch_current_index = 0
    #     self.batch_running = False
    #     self.batch_job_queue = []  # Queue of pending jobs: [(file_info, recon_type, machine), ...]
    #     self.batch_running_jobs = {}  # Dict of currently running jobs: {gpu_id: (process, file_info, recon_type)}
    #     self.batch_available_gpus = []  # List of available GPU IDs
    #     self.batch_total_jobs = 0  # Total number of jobs in current batch
    #     self.batch_completed_jobs = 0  # Number of completed jobs
    #    self.batch_current_machine = "Local"  # Current machine for batch
    #     self.batch_current_num_gpus = 1  # Current number of GPUs


    # ===== HELP METHODS =====
    def help_tomo(self):
        """Run the CLI `tomocupy recon (or recon_steps) -h` and show output in the GUI log."""
        name = "tomocupy-help"
        recon_way = self.recon_way_box.currentText()
        self.log_output.append(f"\U0001f4d6[{name}] tomocupy {recon_way} -h")

        p = QProcess(self)
        p.setProcessChannelMode(QProcess.SeparateChannels)

        p.readyReadStandardOutput.connect(
            lambda: self.log_output.append(
                bytes(p.readAllStandardOutput()).decode(errors="ignore")
            )
        )
        p.readyReadStandardError.connect(
            lambda: self.log_output.append(
                bytes(p.readAllStandardError()).decode(errors="ignore")
            )
        )

        def _done(code, _status):
            try:
                self.process[:] = [(pp, nn) for (pp, nn) in self.process if pp is not p]
            except Exception:
                pass
            self.log_output.append(f"[{name}] done." if code == 0
                                else f"[{name}] failed with code {code}.")

        p.finished.connect(_done)
        p.errorOccurred.connect(
            lambda _err: self.log_output.append(f"[{name}] {p.errorString()}")
        )

        if not isinstance(self.process, list):
            self.process = []
        self.process.append((p, name))

        p.start(self._recon_exe(), [str(recon_way), "-h"])

    def update_cmap(self): #link to cmap dropdown
        self.current_cmap = self.cmap_box.currentText()
        if VISPY_AVAILABLE and self._current_img is not None:
            self.image_visual.cmap = self.current_cmap
            self.canvas.update()
        elif not VISPY_AVAILABLE and self._current_img is not None:
            try:
                lut = (_mpl.colormaps[self.current_cmap](np.linspace(0, 1, 256)) * 255).astype(np.uint8)
                self._pg_image_item.setLookupTable(lut[:, :3])
                self._pg_image_item.update()
                self.canvas_widget.update()
            except Exception as e:
                self.log_output.append(f'cmap error: {type(e).__name__}: {e}')
                pass

    def update_vmin_vmax(self): #link to min/max input
        try:
            vmin = float(self.min_input.text()) if self.min_input.text() else None
        except ValueError:
            vmin = None
        try:
            vmax = float(self.max_input.text()) if self.max_input.text() else None
        except ValueError:
            vmax = None
        self.vmin = vmin
        self.vmax = vmax

        if VISPY_AVAILABLE and self._current_img is not None and self.vmin is not None and self.vmax is not None:
            self.image_visual.clim = (self.vmin, self.vmax)
            self.canvas.update()
        elif not VISPY_AVAILABLE and self._current_img is not None and self.vmin is not None and self.vmax is not None:
            self._pg_apply_levels(self.vmin, self.vmax)

    def refresh_current_image(self):
        idx = self.slice_slider.value()
        if self.full_files and 0 <= idx < len(self.full_files):
            entry = self.full_files[idx]
            if self.full_h5 is not None:
                self.show_image(int(entry), flag="full_h5")
            else:
                self.show_image(entry, flag=None)
        elif self.preview_files and 0 <= idx < len(self.preview_files):
            self.show_image(self.preview_files[idx], flag=None)
        elif 0 <= idx < self.raw_files_num:
            self.show_image(img_path=idx, flag="raw")

    def highlight_editor(self, editor, event):
        editor.setStyleSheet("QTextEdit { border: 2px solid green; font-size: 12.5pt; }")
        self.active_editor = editor
        QTextEdit.focusInEvent(editor, event)

    def unhighlight_editor(self, editor, event):
        editor.setStyleSheet("QTextEdit { border: 1px solid gray; font-size: 12.5pt; }")
        QTextEdit.focusOutEvent(editor, event)

    def eventFilter(self, obj, event):
        if obj == self.canvas_widget and event.type() == QEvent.Wheel:
            step = 1 if event.angleDelta().y() > 0 else -1
            new_val = self.slice_slider.value() + step
            new_val = max(0, min(self.slice_slider.maximum(), new_val))
            self.slice_slider.setValue(new_val)
            return True
        # Keep the scale-bar overlay pinned to the lower-right whenever
        # the canvas is resized (user drags the splitter, maximises, etc.).
        if obj == self.canvas_widget and event.type() == QEvent.Resize:
            self._update_scalebar()
        return super().eventFilter(obj, event)

    def browse_data_folder(self):
        start_dir = self.data_path.text().strip() or os.path.expanduser("/")
        dialog = QFileDialog(self, "Select data folder")
        dialog.setFileMode(QFileDialog.Directory)
        dialog.setOption(QFileDialog.ShowDirsOnly, True)
        dialog.setDirectory(start_dir)
        if dialog.exec():
            picked = dialog.selectedFiles()[0]
            self.data_path.setText(picked)
            # Autofill the recon folder to the sibling "_rec" dir. Only
            # overwrite if the user hasn't typed a custom path already —
            # prevents clobbering a manual override when they rebrowse.
            current_recon = self.recon_path.text().strip()
            if not current_recon or current_recon.endswith("_rec"):
                self.recon_path.setText(f"{picked}_rec")
            self.refresh_main_table()
            # Auto-refresh batch file list when folder is selected
            #self._refresh_batch_file_list() #TODO:Need decide if remove the batch process tab

    def browse_recon_folder(self):
        """Pick a recon folder. Defaults to the current recon path or to
        the sibling "_rec" dir of the data folder."""
        current = self.recon_path.text().strip()
        if not current:
            df = self.data_path.text().strip()
            current = f"{df}_rec" if df else os.path.expanduser("/")
        dialog = QFileDialog(self, "Select recon folder")
        dialog.setFileMode(QFileDialog.Directory)
        dialog.setOption(QFileDialog.ShowDirsOnly, True)
        dialog.setDirectory(current)
        if dialog.exec():
            self.recon_path.setText(dialog.selectedFiles()[0])
            self.refresh_main_table()

    # ===== tomograd-native mode =====
    _TOMOCUPY_TABS = ("Reconstruction", "Hardening", "Phase", "Rings", "Geometry",
                      "Data", "Performance", "Advanced Config", "AI COR")

    def _build_tomograd_tabs(self):
        """Add the tomograd tabs (hidden unless backend = tomograd). They are
        generated from tomograd's schema, so this is skipped (and the
        tomograd entry removed from the backend box) when tomograd cannot be
        imported in this env."""
        self.tg_panel = None
        self._tg_tab_pages = []
        self._tomocupy_tab_pages = [self.tabs.widget(i) for i in range(self.tabs.count())
                                    if self.tabs.tabText(i) in self._TOMOCUPY_TABS]
        if self._tomograd_native_ok:
            try:
                from . import tomograd_backend as TB
                if not TB.available():
                    raise ImportError(TB.import_error())
                from .tomograd_tabs import TomogradPanel, TAB_ORDER
                self.tg_panel = TomogradPanel(_TomogradHost(self))
                insert_at = 1                      # right after Main, pipeline order
                for name in TAB_ORDER:
                    page = self.tg_panel.tabs[name]
                    self.tabs.insertTab(insert_at, page, name)
                    insert_at += 1
                    self._tg_tab_pages.append(page)
            except Exception as e:
                self.tg_panel = None
                self.log_output.append(
                    f'<span style="color:orange;">tomograd mode unavailable: {e}</span>')
                i = self.recon_backend_box.findText("tomograd")
                if i >= 0:
                    self.recon_backend_box.removeItem(i)
        self._tg_saved_use_conf = None
        self.recon_backend_box.currentTextChanged.connect(self._apply_backend_mode)
        self._apply_backend_mode()

    def _apply_backend_mode(self, *_):
        """Show the tomograd tabs in tomograd mode, the TomoCuPy tabs otherwise."""
        tg = self._tg_mode()
        self._apply_double_fov_ui()
        if getattr(self, "gpu_mode_box", None) is not None:   # Single / Multi GPU / Multi node: tomograd only
            self.gpu_mode_box.setVisible(tg)
            self.gpu_nodes_btn.setVisible(tg and self.gpu_mode_box.currentText() == "Multi node")
            self.cuda_full_box.setEnabled(not tg or self.gpu_mode_box.currentText() == "Single GPU")
        for page in self._tomocupy_tab_pages:
            self.tabs.setTabVisible(self.tabs.indexOf(page), not tg)
        for page in self._tg_tab_pages:
            self.tabs.setTabVisible(self.tabs.indexOf(page), tg)
        # the TomoCuPy config-file path (Advanced Config) does not apply to tomograd
        if tg:
            if self._tg_saved_use_conf is None:
                self._tg_saved_use_conf = self.use_conf_box.isChecked()
            self.use_conf_box.setChecked(False)
            self.use_conf_box.setEnabled(False)
        else:
            self.use_conf_box.setEnabled(True)
            if self._tg_saved_use_conf is not None:
                self.use_conf_box.setChecked(self._tg_saved_use_conf)
                self._tg_saved_use_conf = None

    def _tg_show_images(self, paths, title="tomograd"):
        """Show 2-D TIFFs in the viewer with the slider (as View Try does)."""
        if not paths:
            return
        self._close_full_h5()
        self.full_files = []
        self.preview_files = list(paths)
        self._clear_roi()
        self._reset_view_state()
        try:
            self.slice_slider.valueChanged.disconnect()
        except TypeError:
            pass
        self.slice_slider.setMaximum(len(self.preview_files) - 1)
        self.slice_slider.setValue(len(self.preview_files) // 2)
        self.slice_slider.valueChanged.connect(self.update_try_slice)
        self.update_try_slice()
        self.reset_img_contrast()
        self.log_output.append(f"{title}: {len(paths)} image(s) in the viewer")

    def _recon_folder(self, data_folder=None):
        """Return the active recon folder path.

        Prefers the explicit value in the Recon Folder bar; falls back to
        ``<data_folder>_rec`` if the user cleared it. ``data_folder``
        defaults to the current Data Folder bar when None.
        """
        rp = self.recon_path.text().strip() if hasattr(self, 'recon_path') else ""
        if rp:
            return rp
        if data_folder is None:
            data_folder = self.data_path.text().strip()
        return f"{data_folder}_rec" if data_folder else ""

    def _load_cor_data(self, data_folder, h5_files):
        """
        Load COR data from CSV or JSON file.
        CSV format (batch_cor_values.csv): Filename,COR
        JSON format (rot_cen.json): {full_path: cor_value}

        CSV takes priority if both exist.

        Returns:
            tuple: (cor_data_dict, list_of_keys)
                    cor_data_dict uses full file paths as keys
        """
        import csv

        csv_path = os.path.join(data_folder, "batch_cor_values.csv")
        json_path = os.path.join(data_folder, "rot_cen.json")

        cor_data = {}

        # Try CSV first (legacy format, takes priority)
        if os.path.exists(csv_path):
            try:
                with open(csv_path, 'r') as csvfile:
                    reader = csv.DictReader(csvfile)
                    # Build a mapping from filename to full path
                    filename_to_path = {os.path.basename(f): f for f in h5_files}

                    for row in reader:
                        filename = row.get('Filename', '').strip()
                        cor_value = row.get('COR', '').strip()

                        if filename and cor_value:
                            # Convert filename to full path for consistency
                            full_path = filename_to_path.get(filename)
                            if full_path:
                                cor_data[full_path] = cor_value

                                self.log_output.append(f'<span style="color:green;">Loaded {len(cor_data)} COR values from batch_cor_values.csv</span>')
                return cor_data, list(cor_data.keys())

            except Exception as e:
              self.log_output.append(f'<span style="color:red;">Error loading CSV: {e}</span>')

        # Try JSON if CSV doesn't exist or failed
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    raw = json.load(f)
                    # Normalise: values may be lists [cor] or bare numbers/strings
                    cor_data = {
                        k: str(v[0]) if isinstance(v, list) and v else str(v)
                        for k, v in raw.items()
                    }
                    self.log_output.append(f'<span style="color:green;">Loaded {len(cor_data)} COR values from rot_cen.json</span>')
                    return cor_data, list(cor_data.keys())
            except json.JSONDecodeError as e:
              self.log_output.append(f'<span style="color:red;">Error loading rot_cen.json: {e}</span>')
              return {}, []

        # No COR file found
              self.log_output.append('<span style="color:orange;"> No COR file found (checked batch_cor_values.csv and rot_cen.json)</span>')
        return {}, []

    def refresh_main_table(self):
        table_folder = self.data_path.text()
        if not table_folder or not os.path.isdir(table_folder):
            QMessageBox.warning(self, "Warning", "Please select a valid data folder first.")
            return
        # A running queue does NOT block a refresh — the reconstruction
        # subprocesses are independent of the Qt table. After the rebuild we
        # re-bind every queued/running job to its NEW file_info (matched by
        # filename) so completion callbacks land on the correct row and
        # CORs are written by filename rather than by stored row index.
        queue_was_running = self.batch_running
        if queue_was_running:
            self.log_output.append(
                f'<span>🔁 Refreshing table while queue is running '
                f'({len(self.batch_running_jobs)} active, {len(self.batch_job_queue)} queued) '
                f'— jobs continue; their table rows will be re-linked by filename.</span>'
            )
        h5_files = sorted(glob.glob(os.path.join(table_folder, "*.h5")), key=os.path.getmtime, reverse=True)
        self.batch_file_main_table.setSortingEnabled(False)
        self.batch_file_main_table.setRowCount(0)
        self.batch_file_main_list = []
        self.batch_last_clicked_row = None
        self._recon_params_data = None  # force reload for new folder
        self._blocked_views = self._load_blocked_views(table_folder)

        # Load COR data from JSON or CSV (CSV takes priority if both exist)
        self.cor_data, fns = self._load_cor_data(table_folder, h5_files)
        #populate table
        for f in h5_files:
            filename = os.path.basename(f)
            row = self.batch_file_main_table.rowCount()
            self.batch_file_main_table.insertRow(row)
            #check recon status
            proj_name = os.path.splitext(filename)[0]
            try_dir = os.path.join(f"{table_folder}_rec", "try_center", proj_name)
            has_try = os.path.isdir(try_dir) and len(glob.glob(os.path.join(try_dir, "*.tiff"))) > 0
            full_info = self._resolve_full_recon(table_folder, proj_name)
            has_full = full_info['kind'] is not None
            # Determine row color based on reconstruction status
            if has_full:
                row_color = "green"  # Full reconstruction exists
                if full_info['range'] is not None:
                    num_1, num_2 = full_info['range']
                    status_item = QTableWidgetItem(f"Full {num_1}-{num_2}")
                else:
                  status_item = QTableWidgetItem(f"Full ({full_info['kind']})")
            elif has_try:
                row_color = "orange"  # Only try reconstruction exists
                status_item = QTableWidgetItem("Done try")
            else:
                row_color = "red"  # No reconstruction
                status_item = QTableWidgetItem("Ready")
            # Store file info
            file_info = {
                'path': f,
                'filename': filename,
                'status': status_item,
                'row': row,
                'recon_status': row_color
            }
            self.batch_file_main_list.append(file_info)   
            # Checkbox for selection with shift-click support
            checkbox = QCheckBox()
            checkbox.clicked.connect(lambda checked, r=row: self._batch_checkbox_clicked(r, checked))
            checkbox_widget = QWidget()
            checkbox_layout = QHBoxLayout(checkbox_widget)
            checkbox_layout.addWidget(checkbox)
            checkbox_layout.setAlignment(Qt.AlignCenter)
            checkbox_layout.setContentsMargins(0, 0, 0, 0)
            self.batch_file_main_table.setCellWidget(row, 0, checkbox_widget)
            file_info['checkbox'] = checkbox

            # Filename - show full name and set tooltip with full path
            filename_item = QTableWidgetItem(filename)
            filename_item.setToolTip(f"{filename}\n\nFull path:\n{f}")
            self.batch_file_main_table.setItem(row, 1, filename_item)       

            # COR value (editable)
            if f in fns:
                cor_val = self.cor_data[f]
                if isinstance(cor_val, list):
                    cor_val = str(cor_val[0]) if cor_val else ""
                else:
                    cor_val = str(cor_val)
                cor_input = QLineEdit(cor_val)
            else:
                cor_input = QLineEdit()
            cor_input.setPlaceholderText("COR value")
            cor_input.setAlignment(Qt.AlignCenter)
            cor_input.setFixedWidth(80)

            self.batch_file_main_table.setCellWidget(row, 2, cor_input)
            file_info['cor_input'] = cor_input
            #allow modify table directly but also update rot_cen.json
            try:
                cor_input.editingFinished.connect(
                    lambda fp=f, r=row: self._on_main_cor_edited(fp,r)
                )
            except Exception:
                pass

            # Status
            self.batch_file_main_table.setItem(row, 3, status_item)
            file_info['status'] = status_item

            # File size
            try:
                file_size = os.path.getsize(f)
                size_str = self._format_file_size(file_size)
                size_item = QTableWidgetItem(size_str)
                size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                # Store numeric value for proper sorting
                size_item.setData(Qt.UserRole, file_size)
                self.batch_file_main_table.setItem(row, 4, size_item)
            except Exception as e:
                self.batch_file_main_table.setItem(row, 4, QTableWidgetItem("N/A"))

            # Pixel dimensions of the raw projection stack, read from
            # /exchange/data.shape = (nprojs, ny, nx). We show it as
            # "nx × ny × nprojs" so the sensor dimensions come first — that
            # is what the user typically cares about at a glance. h5py only
            # reads the metadata header here, no pixel data.
            pixel_str = "?"
            try:
                with h5py.File(f, 'r') as _fh:
                    dset = _fh.get('exchange/data')
                    if dset is not None and dset.ndim >= 3:
                        nprojs, ny, nx = (int(dset.shape[0]),
                                          int(dset.shape[1]),
                                          int(dset.shape[2]))
                        pixel_str = f"{nx}×{ny}×{nprojs}"
                    elif dset is not None:
                        pixel_str = "×".join(str(int(s)) for s in dset.shape)
            except Exception:
                pixel_str = "?"
            pixel_item = QTableWidgetItem(pixel_str)
            pixel_item.setTextAlignment(Qt.AlignCenter)
            pixel_item.setToolTip("Raw projection stack: nx × ny × nprojs "
                                  "from /exchange/data")
            self.batch_file_main_table.setItem(row, 5, pixel_item)

            # View Data button
            view_data_btn = QPushButton("View Data")
            view_data_btn.setFixedWidth(80)
            view_data_btn.clicked.connect(lambda checked, fp=f: self._batch_view_data(fp))
            self.batch_file_main_table.setCellWidget(row, 6, view_data_btn)

            # Apply colored left border indicator based on reconstruction status
            # Create a colored indicator in the checkbox column
            checkbox_widget.setStyleSheet(f"QWidget {{ border-left: 6px solid {row_color}; }}")
        # Visual grouping by dataset series (adjacent rows with same filename
        # prefix get the same subtle background tint on the filename cell).
        self._apply_series_tint()
        # Auto-uncheck any file whose size is a small fraction of its series
        # median — aborted scans with no useful data.
        self._auto_skip_small_size_in_series()
        # Re-enable sorting after populating the table
        #self.batch_file_main_table.setSortingEnabled(True)
        # Highlight the first row
        if self.batch_file_main_table.rowCount() > 0:
            self.batch_file_main_table.setCurrentCell(0, 0)  # Select the first cell in the first row
            self.highlight_scan = h5_files[0] #always the latest coming in scan
            self.highlight_row = 0
            self.log_output.append(f'Clicked on {self.highlight_scan}')
            self._load_scan_params(self.highlight_scan)

        # Re-link any live batch jobs (queued or running) to the freshly
        # rebuilt file_info dicts, matched by filename. The reconstruction
        # subprocesses keep running through the refresh — we only need to
        # redirect their bookkeeping to the new widgets so results land on
        # the right row (by name, not by index).
        if queue_was_running:
            self._rebind_batch_jobs_after_refresh()

    def _rebind_batch_jobs_after_refresh(self):
        """After the main table is rebuilt, walk every live batch job and
        replace its ``file_info`` reference (which points at the now-deleted
        widgets) with the new dict from ``batch_file_main_list`` whose
        filename matches. Jobs whose file has disappeared from the folder
        are left alone — their completion callbacks already guard against
        stale widget refs and will land as a "widget deleted" log line.

        Filename is the identifier we key on end-to-end: CORs are written
        to the row whose filename matches, not to a stored row index.
        """
        by_name = {fi['filename']: fi for fi in self.batch_file_main_list}
        # Running jobs: batch_running_jobs[gpu_id] = (process, file_info, recon_type)
        for gpu_id, (process, old_fi, recon_type) in list(
                self.batch_running_jobs.items()):
            new_fi = by_name.get(old_fi.get('filename'))
            if new_fi is not None:
                self.batch_running_jobs[gpu_id] = (process, new_fi, recon_type)
        # Queued jobs: entries are (file_info, recon_type, machine)
        for i, entry in enumerate(list(self.batch_job_queue)):
            old_fi, recon_type, machine = entry
            new_fi = by_name.get(old_fi.get('filename'))
            if new_fi is not None:
                self.batch_job_queue[i] = (new_fi, recon_type, machine)

    def _save_cor_data(self, data_folder, cor_data_dict):
        """
        Save COR data to both CSV and JSON formats.
        Saves to the format that already exists, or JSON if neither exists.

        Args:
            data_folder: Path to data folder
            cor_data_dict: Dictionary with full file paths as keys and COR values
        """
        import csv

        csv_path = os.path.join(data_folder, "batch_cor_values.csv")
        json_path = os.path.join(data_folder, "rot_cen.json")

        csv_exists = os.path.exists(csv_path)
        json_exists = os.path.exists(json_path)

        # Save to CSV if it exists or if both don't exist (backward compatibility)
        if csv_exists:
            try:
                with open(csv_path, 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(['Filename', 'COR'])
                    for full_path, cor_value in sorted(cor_data_dict.items()):
                        filename = os.path.basename(full_path)
                        writer.writerow([filename, cor_value])
                        self.log_output.append(f'<span style="color:green;">COR values saved to CSV</span>')
            except Exception as e:
              self.log_output.append(f'<span style="color:red;">Failed to write CSV: {e}</span>')

        # Always save to JSON (current format)
        try:
            with open(json_path, "w") as f:
                json.dump(cor_data_dict, f, indent=2)
            if not csv_exists:
              self.log_output.append(f'<span style="color:green;">COR values saved to JSON</span>')
        except Exception as e:
          self.log_output.append(f'<span style="color:red;">Failed to write JSON: {e}</span>')

    # ===== PER-DATASET RECONSTRUCTION PARAMS =====

    @staticmethod
    def _get_widget_value(kind, w):
        if kind in ("spin", "dspin"):
            return w.value()
        elif kind == "combo":
            return w.currentText()
        elif kind == "line":
            return w.text()
        elif kind == "check":
            return w.isChecked()
        return None

    @staticmethod
    def _set_widget_value(kind, w, val):
        try:
            if kind == "spin":
                w.setValue(int(val))
            elif kind == "dspin":
                w.setValue(float(val))
            elif kind == "combo":
                # tomocupy renamed --save-format h5nolinks to h5; params saved
                # by older tomogui versions still carry the old spelling.
                if str(val) == "h5nolinks" and w.findText("h5") >= 0:
                    val = "h5"
                idx = w.findText(str(val))
                if idx >= 0:
                    w.setCurrentIndex(idx)
            elif kind == "line":
                w.setText(str(val))
            elif kind == "check":
                if isinstance(val, str):
                    val = val.strip().lower() in ("1", "true", "yes", "on")
                w.setChecked(bool(val))
        except Exception:
            pass

    def _gather_all_gui_params(self):
        """Collect all current GUI reconstruction parameters into a dict."""
        params = {
            "recon_way":       self.recon_way_box.currentText(),
            "recon_way_full":  self.recon_way_box_full.currentText(),
            "cor_method":      self.cor_method_box.currentText(),
            "cor_method_full": self.cor_full_method.currentText(),
            "cuda_try":        self.cuda_box_try.value(),
            "cuda_full":       self.cuda_full_box.value(),
            "gpu_mode":        self.gpu_mode_box.currentText(),
            "gpu_hosts":       self.gpu_hosts_input.text(),
            "use_conf":        self.use_conf_box.isChecked(),
            "config_try":      self.config_editor_try.toPlainText(),
            "config_full":     self.config_editor_full.toPlainText(),
            "recon_backend":   self.recon_backend_box.currentText(),
            "tomograd_exe":    self.tomograd_exe_input.text(),
            "tomocupy_exe":    self.tomocupy_exe_input.text(),
            "double_fov_mode": self._double_fov_choice(),
        }
        if getattr(self, "tg_panel", None) is not None:
            params["tomograd"] = self.tg_panel.get_state()
        for tab_key, widget_dict in [
            ("params",      self.param_widgets),
            ("bhard",       self.bhard_widgets),
            ("phase",       self.phase_widgets),
            ("rings",       self.rings_widgets),
            ("geometry",    self.Geometry_widgets),
            ("data",        self.data_widgets),
            ("performance", self.perf_widgets),
        ]:
            tab_data = {}
            for flag, (kind, w, include_cb, _default) in widget_dict.items():
                val = self._get_widget_value(kind, w)
                inc = include_cb.isChecked() if include_cb is not None else None
                tab_data[flag] = {"value": val, "include": inc}
            params[tab_key] = tab_data
        return params

    def _apply_params_to_gui(self, params):
        """Apply a saved params dict to all GUI reconstruction widgets."""
        try:
            self.recon_way_box.setCurrentText(params.get("recon_way", "recon"))
            self.recon_way_box_full.setCurrentText(params.get("recon_way_full", "recon"))
            self.cor_method_box.setCurrentText(params.get("cor_method", "manual"))
            self.cor_full_method.setCurrentText(params.get("cor_method_full", "manual"))
            self.cuda_box_try.setValue(int(params.get("cuda_try", 0)))
            self.cuda_full_box.setValue(int(params.get("cuda_full", 0)))
            if params.get("gpu_mode"):
                self.gpu_mode_box.setCurrentText(str(params["gpu_mode"]))
            self.gpu_hosts_input.setText(str(params.get("gpu_hosts", "") or ""))
            self.use_conf_box.setChecked(bool(params.get("use_conf", False)))
            self.config_editor_try.setPlainText(params.get("config_try", ""))
            self.config_editor_full.setPlainText(params.get("config_full", ""))
            if params.get("recon_backend") in RECON_BACKENDS:
                self.recon_backend_box.setCurrentText(params["recon_backend"])
            if "tomograd_exe" in params:
                self.tomograd_exe_input.setText(params.get("tomograd_exe") or "")
            if "tomocupy_exe" in params:
                self.tomocupy_exe_input.setText(params.get("tomocupy_exe") or "")
            if params.get("double_fov_mode") in TC.DOUBLE_FOV_CHOICES:
                self.double_fov_box.setCurrentText(params["double_fov_mode"])
            if "tomograd" in params and getattr(self, "tg_panel", None) is not None:
                if self._tg_mode() and self.tg_panel.edited_since_load():
                    # values typed since the last file switch apply to the file selected now: restoring the
                    # file's saved values silently dropped them (e.g. a vectors file typed while another scan
                    # was selected -> "geometry.type vector needs geometry.vectors_file")
                    self.log_output.append(
                        '<span style="color:darkorange;">tomograd: kept the settings you edited (the ones saved '
                        f'with {os.path.basename(self.highlight_scan or "")} were not loaded)</span>')
                    self.tg_panel.mark_loaded()
                else:
                    self.tg_panel.set_state(params.get("tomograd") or {})
            for tab_key, widget_dict in [
                ("params",      self.param_widgets),
                ("bhard",       self.bhard_widgets),
                ("phase",       self.phase_widgets),
                ("rings",       self.rings_widgets),
                ("geometry",    self.Geometry_widgets),
                ("data",        self.data_widgets),
                ("performance", self.perf_widgets),
            ]:
                tab_data = params.get(tab_key, {})
                for flag, (kind, w, include_cb, _default) in widget_dict.items():
                    if flag in tab_data:
                        entry = tab_data[flag]
                        self._set_widget_value(kind, w, entry.get("value"))
                        if include_cb is not None and entry.get("include") is not None:
                            include_cb.setChecked(bool(entry["include"]))
        except Exception as e:
          self.log_output.append(f'<span style="color:orange;">Error applying params: {e}</span>')

    def _load_recon_params_file(self, data_folder):
        """Load recon_params.json from data folder. Returns dict keyed by full file path."""
        path = os.path.join(data_folder, "recon_params.json")
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception as e:
              self.log_output.append(f'<span style="color:orange;">Could not load recon_params.json: {e}</span>')
        return {}

    def _save_recon_params_file(self, data_folder, params_dict):
        """Save recon_params.json to data folder."""
        path = os.path.join(data_folder, "recon_params.json")
        try:
            with open(path, "w") as f:
                json.dump(params_dict, f, indent=2)
        except Exception as e:
          self.log_output.append(f'<span style="color:red;">Could not save recon_params.json: {e}</span>')

    def _save_current_scan_params(self):
        """Save current GUI params for the highlighted scan to recon_params.json."""
        if not self.highlight_scan:
            return
        self._persist_params_for_files([self.highlight_scan])

    def _persist_params_for_files(self, files):
        """Snapshot the current GUI parameters and persist them under each
        of the given file paths in recon_params.json. The write happens on
        a background thread so the GUI doesn't block on slow filesystems
        (NFS, networked home, etc.)."""
        if not files:
            return
        data_folder = self.data_path.text().strip()
        if not data_folder or not os.path.isdir(data_folder):
            return
        if self._recon_params_data is None:
            self._recon_params_data = self._load_recon_params_file(data_folder)
        snapshot = self._gather_all_gui_params()
        # Update the in-memory cache immediately so any subsequent load
        # in this session reads the new values.
        targets = [p for p in files if p]
        for path in targets:
            self._recon_params_data[path] = snapshot
        # Take a copy of what to write so the worker thread doesn't race
        # with future updates of self._recon_params_data.
        to_write = dict(self._recon_params_data)
        target_path = os.path.join(data_folder, "recon_params.json")

        def _writer():
            import sys
            import tempfile
            tmp = None
            try:
                # Unique tmp filename per thread avoids races when several
                # writer threads are in flight against the same target.
                fd, tmp = tempfile.mkstemp(prefix="recon_params.",
                                          suffix=".tmp",
                                            dir=data_folder)
                with os.fdopen(fd, "w") as fh:
                    json.dump(to_write, fh, indent=2)
                os.replace(tmp, target_path)
                tmp = None
            except Exception as exc:
                # Background thread — can't touch GUI directly. Print to
                # stderr so it shows up in the launching shell / log file.
                print(f"[tomogui] background param save failed: {exc}",
                      file=sys.stderr)
            finally:
                if tmp and os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass

        import threading
        t = threading.Thread(target=_writer, daemon=True,
                            name="recon-params-saver")
        t.start()

    def _load_scan_params(self, proj_file):
        """Load and apply saved GUI params for proj_file, if they exist."""
        data_folder = self.data_path.text().strip()
        if not data_folder or not os.path.isdir(data_folder):
            return
        if self._recon_params_data is None:
            self._recon_params_data = self._load_recon_params_file(data_folder)
        if proj_file in self._recon_params_data:
            self._apply_params_to_gui(self._recon_params_data[proj_file])
            self.log_output.append(f'Loaded params for {os.path.basename(proj_file)}')
        self._sync_blocked_views_widget(proj_file)

    def _apply_series_tint(self):
        """Shade the filename cell (column 1) and the COR cell (column 2) with
        a rotating colour per dataset series so adjacent rows in the same
        series share a tint and the boundary between series is visually obvious.
        Series is derived from the filename: everything before the final numeric index.
        """
        import re
        idx_re = re.compile(r'^(.*?)[._-]*(\d+)$')

        def series_key(name):
            base = os.path.splitext(name)[0]
            m = idx_re.match(base)
            return m.group(1) if m else base

        # Visible tints that read clearly on both dark and light themes.
        palette = [
            QColor(42,  72, 108),   # blue
            QColor(42, 108,  60),   # green
            QColor(120, 72,  30),   # amber
            QColor( 90, 42, 120),   # purple
            QColor(130, 50,  80),   # magenta
            QColor( 30,  90, 108),  # teal
        ]

        table = self.batch_file_main_table
        prev_series = None
        colour_idx = -1
        n_series = 0
        n_rows = 0
        for row in range(table.rowCount()):
            item = table.item(row, 1)
            if item is None:
                continue
            s = series_key(item.text())
            if s != prev_series:
                colour_idx = (colour_idx + 1) % len(palette)
                prev_series = s
                n_series += 1
            # Tint the filename cell
            item.setBackground(palette[colour_idx])
            # Tint the COR cell too (via its QLineEdit stylesheet — the COR
            # column uses a cell widget, so setBackground on an item doesn't apply).
            cor_w = table.cellWidget(row, 2)
            if cor_w is not None:
                c = palette[colour_idx]
                cor_w.setStyleSheet(
                    f"QLineEdit {{ background: rgb({c.red()},{c.green()},{c.blue()}); "
                    f"color: #ffffff; }}"
                )
            n_rows += 1
        # One summary log line so it's visible if something went wrong
        try:
            self.log_output.append(
              f'<span>series tint applied — '
                f'{n_series} series across {n_rows} rows</span>'
            )
        except Exception:
            pass

    def _resolve_full_recon(self, data_folder, proj_name):
        """Locate the full reconstruction for one dataset.

        Tomocupy's default output is a single ``.h5`` file
        (``{data}_rec/{proj}_rec.h5``, with the volume at ``/exchange/data``).
        Legacy TIFF output lives at ``{data}_rec/{proj}_rec/*.tiff``.

        Returns a dict::

            {'kind': 'h5' | 'tiff' | 'zarr' | None,
            'h5_path': str | None,
            'tiff_files': list[str],
            'n_slices': int,
            'range': (first, last) | None}

        The dict is always populated; missing pieces are None / [] / 0. If
        both TIFF and H5 exist we prefer H5 (that's the new default).
        """
        result = {'kind': None, 'h5_path': None, 'tiff_files': [],
                    'n_slices': 0, 'range': None}
        if not data_folder or not proj_name:
            return result
        base = os.path.join(self._recon_folder(data_folder), f"{proj_name}_rec")
        h5_path = f"{base}.h5"
        if os.path.isfile(h5_path):
            try:
                with h5py.File(h5_path, 'r') as fh:
                    n = int(fh['/exchange/data'].shape[0])
                result.update(kind='h5', h5_path=h5_path,
                              n_slices=n, range=(0, max(0, n - 1)))
                return result
            except (OSError, KeyError):
                pass
        if os.path.isdir(base):
            tiffs = sorted(glob.glob(os.path.join(base, "*.tiff")))
            if tiffs:
                try:
                    n1 = int(Path(tiffs[0]).stem.split("_")[-1])
                    n2 = int(Path(tiffs[-1]).stem.split("_")[-1])
                except (ValueError, IndexError):
                    n1, n2 = 0, len(tiffs) - 1
                result.update(kind='tiff', tiff_files=tiffs,
                              n_slices=len(tiffs), range=(n1, n2))
                return result
        # --save-format zarr writes a multiscale store at <base>.zarr; it
        # is reported so status/messages are right, but not displayed.
        if os.path.isdir(f"{base}.zarr"):
            result.update(kind='zarr', h5_path=f"{base}.zarr")
        return result

    def _auto_contrast_for_file(self, proj_file, lo_pct=5, hi_pct=95):
        """Compute (vmin, vmax) as formatted strings from the 5–95 % percentile
        of a representative slice of the reconstructed volume. Returns
        (None, None) if no reconstruction is available.

        Prefers the full reconstruction (H5 first, then legacy TIFF dir) —
        that's what tomolog uploads. Falls back to the try-center TIFFs
        if full is not available.
        """
        data_folder = self.data_path.text().strip()
        if not data_folder:
            return (None, None)
        proj_name = os.path.splitext(os.path.basename(proj_file))[0]
        try:
            info = self._resolve_full_recon(data_folder, proj_name)
            if info['kind'] == 'h5':
                with h5py.File(info['h5_path'], 'r') as fh:
                    dset = fh['/exchange/data']
                    mid = dset.shape[0] // 2
                    arr = np.asarray(dset[mid], dtype=np.float32)
            elif info['kind'] == 'tiff':
                mid_path = info['tiff_files'][len(info['tiff_files']) // 2]
                arr = np.array(Image.open(mid_path)).astype(np.float32)
            else:
                try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)
                tiffs = sorted(glob.glob(os.path.join(try_dir, "*.tiff")))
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

    def _auto_skip_small_size_in_series(self):
        """For each series group in the table, compute the median file size and
        auto-uncheck + mark 'Skipped (small)' any file whose size is below
        `self.size_min_pct`% of that median. Aborted/partial scans typically
        produce files a tiny fraction of the size of their series peers.
        Set the spinner to 0 to disable."""
        import re
        idx_re = re.compile(r'^(.*?)[._-]*(\d+)$')

        def series_key(name):
            base = os.path.splitext(name)[0]
            m = idx_re.match(base)
            return m.group(1) if m else base

        try:
            pct = float(self.size_min_pct.value())
        except (AttributeError, ValueError, TypeError):
            pct = 50.0
        if pct <= 0.0:
            return   # feature disabled

        # Group files by series and gather (file_info, size_bytes)
        groups = {}
        for fi in self.batch_file_main_list:
            try:
                sz = os.path.getsize(fi['path'])
            except OSError:
                sz = 0
            fi['_size_bytes'] = sz
            groups.setdefault(series_key(fi['filename']), []).append(fi)

        n_skipped = 0
        for sk, entries in groups.items():
            sizes = sorted(e['_size_bytes'] for e in entries if e['_size_bytes'] > 0)
            if len(sizes) < 2:
                continue        # lonely file, no basis for comparison
            median = sizes[len(sizes) // 2] if len(sizes) % 2 else 0.5 * (
                sizes[len(sizes) // 2 - 1] + sizes[len(sizes) // 2])
            cutoff = median * (pct / 100.0)
            for fi in entries:
                too_small = fi['_size_bytes'] < cutoff
                fi['skipped_small'] = too_small
                if too_small:
                    n_skipped += 1
                    row = fi.get('row')
                    # Uncheck
                    try:
                        fi['checkbox'].setChecked(False)
                    except Exception:
                        pass
                    # Mark status
                    if row is not None:
                        item = QTableWidgetItem("Skipped (small)")
                        item.setForeground(QColor("#999"))
                        self.batch_file_main_table.setItem(row, 3, item)
                        fi['status'] = item
                        fi['recon_status'] = 'gray'
                        # Dim the left-border indicator
                        cb_w = self.batch_file_main_table.cellWidget(row, 0)
                        if cb_w is not None:
                            cb_w.setStyleSheet("QWidget { border-left: 6px solid #666; }")

        if n_skipped:
            self.log_output.append(
              f'<span>auto-skipped {n_skipped} file(s) with '
                f'size &lt; {pct:g}% of their series median.</span>'
            )

    def _on_main_cor_edited(self, file_path:str, row:int):
        """
        Called when the COR QLineEdit in the MAIN table is edited.
        Writes/updates COR data to both CSV and JSON if they exist.
        """
        data_folder = self.data_path.text().strip()
        if not data_folder:
            return

        # Get the widget (QLineEdit) from the table
        w = self.batch_file_main_table.cellWidget(row, 2)
        if w is None:
            return
        txt = w.text().strip()
        if txt == "":
            return  # user cleared it

        # Validate numeric
        try:
            float(txt)
        except ValueError:
          self.log_output.append(f'<span style="color:red;">Invalid COR "{txt}" for {os.path.basename(file_path)}</span>')
          return

        # Update in-memory data
        self.cor_data[file_path] = txt

        # Save to file(s)
        self._save_cor_data(data_folder, self.cor_data)

        # Keep your list consistent: store the widget, not a string
        try:
            self.batch_file_main_list[row]["cor_input"] = w
        except Exception:
            pass    

    def on_table_row_clicked(self, row, column):
        # Save current GUI params for the previously selected dataset before switching.
        # During a batch run we intentionally keep whatever the user set in the GUI
        # and apply it to every file, so skip the per-scan save/load in that case.
        if not self._batch_active and self.highlight_scan:
            self._save_current_scan_params()
        # Get the filename from the clicked row
        filename_item = self.batch_file_main_table.item(row, 1)  # Column 1 contains the filename
        filename = filename_item.text()
        # Update self.highlight_scan with the full path of the selected file
        for file_info in self.batch_file_main_list:
            if file_info['filename'] == filename:
                self.highlight_scan = file_info['path']
                self.highlight_row = row #gives index of the self.batch_file_table_list
        self._update_full_btn_state()  # grey out only if this file is running locally
        self.log_output.append(f'Click on {self.highlight_scan} now for other operations')
        # Load saved params for newly selected dataset only when NOT batch-processing
        if not self._batch_active:
            self._load_scan_params(self.highlight_scan)
        if self._tg_mode() and not self._batch_active:
            self.tg_panel.file_selected(self.highlight_scan)   # metadata in a worker thread (lamino angle)
        box = getattr(self, "auto_cor_box", None)
        if box is not None and box.isChecked() and not self._batch_active:
            self._auto_cor(self.highlight_scan)

    def _row_cor_text(self, path):
        row = self._find_row_by_filepath(path)
        if row is None:
            return ""
        w = self.batch_file_main_table.cellWidget(row, 2)
        try:
            return w.text().strip() if w is not None else ""
        except Exception:
            return ""

    def _auto_cor_selected(self):
        """Auto COR for every ticked file with an empty COR cell, sequentially."""
        files = [fi['path'] for fi in self.batch_file_main_list
                 if fi.get('checkbox') is not None and fi['checkbox'].isChecked()]
        todo = [f for f in files if not self._row_cor_text(f)]
        kept = len(files) - len(todo)
        if not files:
            self.log_output.append('<span style="color:orange;">Auto COR selected: no file ticked</span>')
            return
        self.log_output.append(f'Auto COR selected: {len(todo)} file(s) to compute'
                               + (f', {kept} already have a COR (kept)' if kept else ''))
        self._auto_cor_queue = list(todo)
        self._auto_cor_next()

    def _auto_cor_next(self):
        q = getattr(self, "_auto_cor_queue", None)
        while q:
            path = q.pop(0)
            if self._auto_cor(path, chained=True):
                return
        if q is not None and getattr(self, "_auto_cor_queue_active", False):
            self.log_output.append('<span style="color:green;">Auto COR selected: done</span>')
        self._auto_cor_queue_active = False

    def _auto_cor(self, path, chained=False):
        """Auto COR: tomograd find_center in a helper process at the Auto
        nsino row; the result goes into the Try COR and the file's COR cell.
        A file whose COR cell already holds a value is skipped (clear the cell
        to recompute). Returns True when a computation was started."""
        if not chained and self._row_cor_text(path):
            return False
        panel = getattr(self, "tg_panel", None)
        if panel is None:
            self.log_output.append('<span style="color:orange;">Auto COR needs tomograd in this '
                                   'environment (tomograd mode)</span>')
            return False
        if not path or not os.path.exists(path):
            return False
        method = panel.fc_method.currentData() if hasattr(panel, "fc_method") else "cpr"
        use_nsino = bool(getattr(self, "auto_nsino_box", None) and self.auto_nsino_box.isChecked())
        # find_center (and the Auto nsino row) run in a helper process: the GUI never reads the scan, never
        # touches the GPU, and a click on another file cancels the computation for the file left behind
        req = panel.tool_request("find_center", path, kwargs={"method": method}, auto_nsino=use_nsino)
        if req is None:
            return False
        if not chained:
            for name in [n for n in panel._jobs if n.startswith("auto_cor:") and not n.endswith(":chained")]:
                panel.cancel_tool(name)
        name = f"auto_cor:{path}" + (":chained" if chained else "")
        if name in panel._jobs:
            return False
        self._auto_cor_pending = path
        self.log_output.append(f'Auto COR: {os.path.basename(path)} ({method}) ...')
        if chained:
            self._auto_cor_queue_active = True
            panel._on_cancel[name] = self._auto_cor_next
        return panel.run_tool(name, req, lambda r, p=path, ch=chained: self._auto_cor_done(p, r, ch))

    def _auto_cor_done(self, path, r, chained=False):
        try:
            self._auto_cor_apply(path, r)
        finally:
            if chained:
                self._auto_cor_next()

    def _auto_cor_apply(self, path, r):
        base = os.path.basename(path)
        if not r.get("ok"):
            e = r.get("error", {})
            if str(e.get("message", "")).startswith("no angles"):
                self.log_output.append(f'<span style="color:darkorange;">Auto COR {base}: no rotation angles '
                                       f'in the file (not a tomography scan)</span>')
            else:
                self.log_output.append(f'<span style="color:red;">Auto COR {base}: {e.get("message")} '
                                       f'({e.get("hint", "")})</span>')
            return
        c = round(float(r["center"]), 2)
        conf = r.get("confidence", "?")
        where = (f'row {r["_row"]} (Auto nsino {r["_nsino"]})' if r.get("_row") is not None
                 else "middle rows")
        color = {"high": "green", "medium": "darkorange"}.get(conf, "red")
        self.log_output.append(f'<span style="color:{color};">Auto COR {base}: {c:.2f} px at {where}, '
                               f'confidence {conf}</span>')
        # the file's COR cell (whichever row it is now), and the Try bar if it is still selected
        row = self._find_row_by_filepath(path)
        if row is not None:
            w = self.batch_file_main_table.cellWidget(row, 2)
            if w is not None and hasattr(w, "setText"):
                w.setText(f"{c:.2f}")
        if self.highlight_scan == path:
            self.cor_input.setText(f"{c:.2f}")
            try:
                self.cor_method_box.setCurrentText("manual")
                self.cor_full_method.setCurrentText("manual")
            except Exception:
                pass

    def load_config(self):
        dialog = QFileDialog(self)
        dialog.setFileMode(QFileDialog.ExistingFile)
        if dialog.exec():
            fn = dialog.selectedFiles()[0]
            with open(fn, "r") as f:
                target = self.active_editor or self.config_editor_try
                target.setPlainText(f.read())

    def save_config(self):
        dialog = QFileDialog(self)
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        if dialog.exec():
            fn = dialog.selectedFiles()[0]
            text = (self.active_editor or self.config_editor_try).toPlainText()
            with open(fn, "w") as f:
                f.write(text)
    
    def save_params_to_file(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self._tg_mode():
            # tomograd mode: the tomograd config YAML, next to TomoGUI's params files
            fn = os.path.join(self.data_path.text().strip() or os.getcwd(),
                              f"tomograd_reconparams_{timestamp}.yaml")
            if self.highlight_scan:
                self.tg_panel.save_yaml(fn)
            else:
                path = self.tg_panel.write_runner_config()
                if path:
                    shutil.copyfile(path, fn)
                    self.log_output.append(f'Saved tomograd params (non-default values) to {fn}')
            return
        fn = f"{self.data_path.text().strip()}/tomocupy_reconparams_{timestamp}.json"
        params = {} #gather all enabled params
        for widgets in [self.param_widgets, self.phase_widgets, self.Geometry_widgets,
                        self.bhard_widgets, self.rings_widgets, self.perf_widgets, self.data_widgets]:    
            for flag, (kind, w, include_cb, _default) in widgets.items():
                if include_cb is not None and not include_cb.isChecked():
                    continue #skip grayed lines
                if kind == "line":
                    val = w.text().strip()
                    if val != "":
                        params[flag] = val
                elif kind == "combo":
                    params[flag] = w.currentText().strip()
                elif kind == "check":
                    if w.isChecked():
                        params[flag] = "checked"
                elif kind == "spin":
                    params[flag] = str(w.value())
                elif kind == "dspin":
                    params[flag] = str(w.value())
        if params:
            try:
                with open(fn, "a") as f:
                    json.dump(params, f, indent=2)
            except Exception as e:
                self.log_output.append(f'Failed to save params to {fn}: {e}')
        self.log_output.append(f'Saved enabled params to {fn}')

    def load_params_from_file(self):
        start_dir = self.data_path.text().strip()
        if not start_dir or not os.path.isdir(start_dir):
            start_dir = os.path.expanduser("/")
        dialog = QFileDialog(self, "Select params folder")
        dialog.setFileMode(QFileDialog.ExistingFile)
        dialog.setNameFilters(["JSON files (*.json)"]
                              + (["tomograd YAML (*.yaml *.yml)"] if getattr(self, "tg_panel", None) else [])
                              + ["All files (*)"])
        dialog.selectNameFilter("tomograd YAML (*.yaml *.yml)" if self._tg_mode() else "JSON files (*.json)")
        dialog.setDirectory(start_dir)
        load_fn = None
        if dialog.exec():
            load_fn = dialog.selectedFiles()[0]
        if not load_fn or not os.path.isfile(load_fn):
          self.log_output.append(f'<span style="color:red;">Invalid file: {load_fn}</span>')
          return
        if load_fn.lower().endswith((".yaml", ".yml")):
            if getattr(self, "tg_panel", None) is None:
                self.log_output.append('<span style="color:red;">tomograd YAML needs the tomograd mode '
                                       '(TomoGUI installed in the tomograd env)</span>')
                return
            self.recon_backend_box.setCurrentText("tomograd")
            self.tg_panel.load_yaml(load_fn)
            return
        with open(load_fn, "r") as f:
            try:
                params = json.load(f)
            except Exception as e:
              self.log_output.append(f'<span style="color:red;">Failed to load params from {load_fn}: {e}</span>')
              return
        for key, v in params.items():
            for widgets in [self.param_widgets, self.phase_widgets, self.Geometry_widgets,
                            self.bhard_widgets, self.rings_widgets, self.perf_widgets, self.data_widgets]:   
                if key in widgets.keys():
                    kind, w, include_cb, _default = widgets[key]
                    if include_cb is not None and not include_cb.isChecked():
                        include_cb.setChecked(True)
                    if kind == "line":
                        w.setText(v)
                    elif kind == "combo":
                        if v in [w.itemText(i) for i in range(w.count())]:
                            w.setCurrentText(v)
                    elif kind == "check":
                        w.setChecked(True)
                    elif kind == "spin":
                        try:
                            iv = int(v)
                            if w.minimum() <= iv <= w.maximum():
                                w.setValue(iv)
                        except Exception:
                            pass
                    elif kind == "dspin":
                        try:
                            fv = float(v)
                            if w.minimum() <= fv <= w.maximum():
                                w.setValue(fv)
                        except Exception:
                            pass
        self.log_output.append(f'Loaded params from {load_fn}')

    def clear_log(self):
        self.log_output.clear()

    def save_log(self):
        start_dir = self.data_path.text().strip()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_fn = f"{start_dir}/Process_log_{timestamp}.txt"
        if os.path.exists(log_fn):
            return
        # QTextEdit isn't iterable; pull its plain text contents.
        text = self.log_output.toPlainText()
        with open(log_fn, "w", encoding="utf-8") as f:
            f.write(text)
            if not text.endswith("\n"):
                f.write("\n")
        self.log_output.append(f'Saved log to {log_fn}')


    def preset_beamhardening(self):
        enable_flags = ["--beam-hardening-method", "--calculate-source",
                        "--b-storage-ring","--e-storage-ring", 
                        "--filter-1-auto", "--filter-1-density",
                        "--filter-1-material", "--filter-1-thickness", 
                        "--filter-2-auto","--filter-2-density",
                        "--filter-2-material","--filter-2-thickness",
                        "--filter-3-auto", "--filter-3-density", 
                        "--filter-3-material","--filter-3-thickness",
                        "--maximum-E","--maximum-psi-urad",
                        "--minimum-E", "--read-pixel-size", 
                        "--read-scintillator","--sample-density", 
                        "--sample-material", "--scintillator-density", 
                        "--scintillator-material", "--scintillator-thickness", 
                        "--source-distance", "--step-E"]
        for flag in enable_flags:
            if flag in self.bhard_widgets:
                kind, w, include_cb, _default = self.bhard_widgets[flag]
                if include_cb is not None and not include_cb.isChecked():
                    include_cb.setChecked(True)
        self.log_output.append("Enable beamhardening params")

    def preset_phase(self):
        enable_flags = ["--retrieve-phase-method", 
                        "--pixel-size", 
                        "--propagation-distance", 
                        "--energy", 
                        "--retrieve-phase-alpha"]
        for flag in enable_flags:
            if flag in self.phase_widgets:
                kind, w, include_cb, _default = self.phase_widgets[flag]
                if include_cb is not None and not include_cb.isChecked():
                    include_cb.setChecked(True)
        # tomocupy's `recon` forces phase retrieval off, so Try must use
        # recon_steps too or the phase settings never show up in the preview.
        self.recon_way_box.setCurrentText("recon_steps")
        self.recon_way_box_full.setCurrentText("recon_steps")
        self.log_output.append("Enable phase params, set recon way to recon_steps for try and full recon")

    def preset_laminography(self):
        enable_flags = ["--lamino-angle", 
                        "--lamino-end-row", 
                        "--lamino-search-step", 
                        "--lamino-search-width", 
                        "--lamino-start-row"]
        for flag in enable_flags:
            if flag in self.Geometry_widgets:
                kind, w, include_cb, _default = self.Geometry_widgets[flag]
                if include_cb is not None and not include_cb.isChecked():
                    include_cb.setChecked(True)
        # tomocupy's `recon` forces --lamino-angle 0, so Try needs recon_steps too.
        self.recon_way_box.setCurrentText("recon_steps")
        self.recon_way_box_full.setCurrentText("recon_steps")
        self.log_output.append("Enable laminography params, set recon way to recon_steps for try and full recon")

    def abort_process(self):
        """Stop every running reconstruction without blocking the GUI: SIGTERM to the process group
        (tomograd mode: the job and all its children), SIGKILL after a grace period."""
        from .tomograd_jobs import stop_process
        panel = getattr(self, "tg_panel", None)
        tool_jobs = list(panel._jobs) if panel is not None else []
        for name in tool_jobs:
            panel.cancel_tool(name)
        if not self.process:
            if not tool_jobs:
                self.log_output.append('<span style="color:red;">No running process.</span>')
            return

        for p, name in list(self.process):
            try:
                if p.state() != QProcess.NotRunning:
                    p.setProperty("tg_cancelled", True)
                    stop_process(p)
                    self.log_output.append(f'<span style="color:orange;">\u26d4 [{name}] stopping ...</span>')
            except RuntimeError:
                pass

        self.process.clear()
        self.batch_running = False

    def run_command_live(self, cmd, proj_file=None, job_label=None, *, wait=False, cuda_devices=None):
        """
        cmd: list of command and args
        proj_file: projections path
        job_label: label for the job
        wait: whether to wait for the process to finish, if False, return QProcess object immediately, if True, return exit code when finished
        cuda_devices: str, e.g. "0", "1" for GPU tomocupy use
        """
        # Honor the Recon Folder bar for every tomocupy invocation —
        # otherwise tomocupy writes to its own default (<data>_rec) and
        # the custom location the user set in the bar only affects
        # VIEWING, not NEW recons. Needs proj_file to build the per-
        # dataset path tomocupy treats --out-path-name as.
        cmd = self._inject_recon_folder(cmd, proj_file=proj_file)
        cmd = self._inject_blocked_views(cmd)
        cmd = self._adapt_backend_cmd(cmd)
        self._warn_recon_ignored(cmd)
        cmd = self._inject_auto_nsino(cmd)
        cmd = self._inject_auto_rows(cmd)
        cmd, multi = self._inject_gpu_mode(cmd)
        if multi:
            cuda_devices = None      # the runner picks the GPUs (idle ones / the host list)

        # Single-file Try / Full / AI Reco / CamRot go to the machine selected
        # in the Batch controls, set up like a batch job (conda env, GPU,
        # HDF5 setting, ssh -tt so Stop ends the remote process).
        machine = self._selected_machine()
        if machine != "Local" and is_recon_exe(self._cmd_exe(cmd)):
            self.log_output.append(
                f'<span style="color:#1a8cff;">→ running on {machine}'
                + (f', GPU {cuda_devices}' if cuda_devices is not None else '') + '</span>')
            cmd = self._get_batch_machine_command(cmd, machine, gpu_id=cuda_devices)
            cuda_devices = None      # set on the remote side, not for local ssh

        scan_id = None
        if proj_file:
            try:
                base = os.path.splitext(os.path.basename(proj_file))[0]
                scan_id = base[-4:]
            except Exception:
                scan_id = None

        if job_label is None:
            job_label = "job"
        name = f"{job_label}-{scan_id}" if scan_id else job_label

        # Wrap with `env HDF5_USE_FILE_LOCKING=FALSE` so it's set at the shell
        # level too — QProcessEnvironment.systemEnvironment().insert has been
        # observed to be swallowed on some Linux/PyQt combos. Belt-and-braces.
        if cmd and cmd[0] != "env":
            cmd = ["env", "HDF5_USE_FILE_LOCKING=FALSE"] + list(cmd)

        cli_str = " ".join(map(str, cmd))
        self.log_output.append(f'\U0001f680 [{name}] start: {cli_str}')
        QApplication.processEvents()

        p = QProcess(self)
        # Output goes to the GUI log (and is copied to the terminal), so it
        # is visible in VNC / browser sessions without a terminal too.
        p.setProcessChannelMode(QProcess.SeparateChannels)
        p.readyReadStandardOutput.connect(
            lambda proc=p, fn=name: self._on_process_output(proc, fn, is_error=False))
        p.readyReadStandardError.connect(
            lambda proc=p, fn=name: self._on_process_output(proc, fn, is_error=True))

        #define env with CUDA_VISIBLE_DEVICES
        env = QProcessEnvironment.systemEnvironment()
        if cuda_devices is not None:
            env.insert("CUDA_VISIBLE_DEVICES", str(cuda_devices))
        # NFS-hosted data (e.g. /data2, /data3) rejects HDF5's default BSD
        # file locks with EAGAIN, so tomocupy fails to create the output
        # H5 with "Resource temporarily unavailable". Disable HDF5 file
        # locking in the child; single-writer semantics are enforced by
        # tomogui not launching concurrent recons on the same file.
        env.insert("HDF5_USE_FILE_LOCKING", "FALSE")
        p.setProcessEnvironment(env)
        
        loop = QEventLoop() if wait else None
        result = {"code": None}

        def on_finished(code, status):
            try:
                self.process[:] = [(pp, nn) for (pp, nn) in self.process if pp is not p]
            except Exception:
                pass
            try:
                cancelled = bool(p.property("tg_cancelled"))
            except RuntimeError:                 # QProcess already deleted (window closing)
                cancelled = False
            if cancelled:
                self.log_output.append(f'<span style="color:orange;">\u26d4 [{name}] stopped by the user</span>')
            elif code != 0:
                self.log_output.append(f'<span style="color:red;">[{name}] failed (exit code {code}), see the messages above</span>')
            result["code"] = code
            self._hide_run_progress()
            if loop is not None:
                loop.quit()

        def on_error(_err):
            if result["code"] is None:
                result["code"] = -1
            if loop is not None:
                loop.quit()
            # Guard: QProcess may already be destroyed if the event loop
            # reentered and cleaned up before this handler ran.
            try:
                msg = p.errorString()
            except RuntimeError:
                msg = str(_err)
            self.log_output.append(
              f'<span style="color:red;">[{name}] {msg}</span>'
            )

        p.finished.connect(on_finished)
        p.errorOccurred.connect(on_error)

        if not isinstance(self.process, list):
            self.process = []
        self.process.append((p, name))

        if machine == "Local" and self._tg_mode() and is_recon_exe(self._cmd_exe(cmd)):
            # own process group: Abort / closing the window stops the job and every process it started
            from .tomograd_jobs import session_cmd
            cmd = session_cmd(cmd)
        p.start(str(cmd[0]), [str(a) for a in cmd[1:]])

        if wait:
            loop.exec()
            # result["code"] is None if the process never started cleanly
            # (binary missing, permission denied). Return a sentinel int
            # rather than crashing on int(None).
            code = result.get("code")
            return int(code) if code is not None else -1

        return p

    # ===== RECONSTRUCTION METHODS =====
    def _update_row(self, row, color, status):
        # Historically this method stomped on its ``row`` argument with
        # self.highlight_row, which broke anything running asynchronously:
        # if the user clicked a different file while a Try/Full/AI job was
        # in flight, the completion handler wrote its "Done" status onto
        # whichever row happened to be highlighted *now*. Trust the caller.
        if row is None:
            self.log_output.append(
                '<span style="color:red;">_update_row: no row supplied</span>')
            return
        try:
            self.batch_file_main_list[row]['recon_status'] = color
        except (IndexError, KeyError):
            return
        checkbox_widget = self.batch_file_main_table.cellWidget(row, 0)
        if checkbox_widget:
            checkbox_widget.setStyleSheet(f"QWidget {{ border-left: 6px solid {color}; }}")
        status_item = QTableWidgetItem(status)
        status_item.setTextAlignment(Qt.AlignCenter)
        self.batch_file_main_table.setItem(row, 3, status_item)
        self.batch_file_main_list[row]['status'] = status
        
    def _find_row_by_filepath(self, filepath):
        """Row lookup by full path. Scans `batch_file_main_list` (authoritative)
        and falls back to table text/tooltip matching if needed."""
        # 1) Authoritative: the Python-side list
        for fi in self.batch_file_main_list:
            if fi.get('path') == filepath:
                return fi.get('row')
        # 2) Fallback via table contents (filename is in column 1, not 0)
        base = os.path.basename(filepath)
        for row in range(self.batch_file_main_table.rowCount()):
            item = self.batch_file_main_table.item(row, 1)
            if item is None:
                continue
            if item.text() == base:
                return row
            if filepath and filepath in (item.toolTip() or ""):
                return row
        return None

    def _find_row_by_filename(self, filename, filename_col=None):
        """Row lookup by full path or by bare basename."""
        base = os.path.basename(filename)
        # 1) Authoritative Python list first
        for fi in self.batch_file_main_list:
            if fi.get('path') == filename:
                return fi.get('row')
            if fi.get('filename') == base:
                return fi.get('row')
        # 2) Fallback via the filename column (1, not 0 — 0 is the checkbox)
        for row in range(self.batch_file_main_table.rowCount()):
            item = self.batch_file_main_table.item(row, 1)
            if item is None:
                continue
            if item.text() == base:
                return row
            if filename and filename in (item.toolTip() or ""):
                return row
        return None

    def _try_cmd_from_gui(self, proj_file, cor):
        """Try command built from the GUI tabs; ``cor=None`` means auto."""
        cmd = [self._recon_exe(), self.recon_way_box.currentText(),
               "--reconstruction-type", "try", "--file-name", proj_file]
        if cor is None:
            cmd += ["--rotation-axis-auto", "auto"]
        else:
            cmd += ["--rotation-axis-auto", "manual", "--rotation-axis", str(cor)]
        cmd += self._gather_params_args()
        cmd += self._gather_rings_args()
        cmd += self._gather_bhard_args()
        cmd += self._gather_phase_args()
        cmd += self._gather_Geometry_args()
        cmd += self._gather_Data_args()
        cmd += self._gather_Performance_args()
        return cmd

    def try_reconstruction(self):
        proj_file = self.highlight_scan
        if not proj_file:
            self.log_output.append(f"No file")
            return
        # Snapshot current GUI params for this file before running.
        self._persist_params_for_files([proj_file])
        recon_way = self.recon_way_box.currentText()
        cor_method = self.cor_method_box.currentText()
        cor_val = self.cor_input.text().strip()
        if cor_method == "auto":
            if cor_val:
              self.log_output.append(f'<span style="color:orange;">use auto method, ignore input cor</span>')
              pass
        else:
            try:
                cor = float(cor_val)
            except ValueError:
              self.log_output.append(f'<span style="color:red;">wrong rotation axis input</span>')
              return
        # cuda for tomocupy try — user-picked GPU (manual). One-shot VRAM
        # check before we spawn; refuse rather than OOM the reconstruction.
        gpu = str(self.cuda_box_try.value())
        if not self._check_gpu_vram(int(gpu), self._selected_machine(), os.path.basename(proj_file)):
            return
        #add check box for config, seperate from selecting parameters from GUI
        if self.use_conf_box.isChecked():
            self.log_output.append("You are using config file, only recon type, filename, rot axis from GUI")
            config_text = self.config_editor_try.toPlainText()
            if not config_text.strip():
              self.log_output.append(f'<span style="color:red;">no text in conf, stop</span>')
              return
            temp_try = os.path.join(self.data_path.text(), "temp_try.conf")
            with open(temp_try, "w") as f:
                f.write(config_text)
            # Base command
            cmd = [self._recon_exe(), str(recon_way),
                "--reconstruction-type", "try",
                "--config", temp_try,
                "--file-name", proj_file]
            if cor_method == "auto":
                cmd += ["--rotation-axis-auto", "auto"]
            else:
                cmd += ["--rotation-axis-auto", "manual",
                        "--rotation-axis", str(cor)]
        else:
            self.log_output.append('You are using params from GUI')
            cmd = self._try_cmd_from_gui(proj_file, None if cor_method == "auto" else cor)

        use_conf = self.use_conf_box.isChecked()

        def _complete(code):
            try:
                if code == 0:
                    # Resolve by filename so a click on another row during the
                    # run doesn't push "Done try" onto the wrong file.
                    status_row = self._find_row_by_filepath(proj_file)
                    if status_row is None:
                        status_row = self.highlight_row
                    self._update_row(row=status_row, color='orange', status='Done try')
                    self.log_output.append(f'<span style="color:green;">Done try recon {proj_file}</span>')
                    return True
                elif code == -15:
                    self.log_output.append(f'<span style="color:orange;">Try recon {proj_file} stopped</span>')
                    return False
                else:
                  self.log_output.append(f'<span style="color:red;">Try recon {proj_file} failed</span>')
                  return False
            finally:
                if use_conf:
                    try:
                        if os.path.exists(temp_try):
                            os.remove(temp_try)
                            self.log_output.append(f"\U0001f9f9 Removed {temp_try}")
                    except Exception as e:
                      self.log_output.append(f'<span style="color:red;">Could not remove {temp_try}: {e}</span>')

        if self._tg_mode():
            # tomograd mode: preflight validation (nothing starts with an invalid config), then in the
            # background (the button shows "Running..."; Abort stops the process group)
            if not self.tg_panel.preflight(proj_file, "try"):
                return False
            return self._tg_launch("try", proj_file, cmd, gpu, "Try recon", _complete)
        code = self.run_command_live(cmd, proj_file=proj_file, job_label="Try recon", wait=True, cuda_devices=gpu)
        return _complete(code)

    def try_ai_reconstruction(self):
        """Run Try + AI-COR (in a single tomocupy call) then Full recon.

        The AI center-of-rotation search now lives inside tomocupy itself
        (``--rotation-axis-method ai``), so we no longer run a separate
        inference subprocess against the try TIFFs. Tomocupy performs the
        try reconstruction, caches the slices internally, runs the AI
        inference, and writes ``center_of_rotation.txt`` in the try output
        directory. We then read that file and launch the full recon.

        Starting-COR policy: prefer the currently-highlighted row's COR if it
        is a valid number; otherwise fall back to the top-bar Try COR input.
        """
        proj_file = self.highlight_scan
        if not proj_file:
            self.log_output.append("No file")
            return
        # Blank the viewer FIRST so nothing in the GUI keeps an NFS handle
        # on the H5 tomocupy is about to overwrite in the Full stage.
        self._blank_viewer()
        QApplication.processEvents()
        self._release_full_h5_for_write(proj_file)
        QApplication.processEvents()
        self._persist_params_for_files([proj_file])

        if not self._ai_model_paths_ok():
            self.log_output.append(
                '<span style="color:red;">Invalid AI model path — check the '
                'FINE / FULL model fields on the AI COR tab.</span>')
            return

        # Resolve the starting COR seed: row first, then top-bar.
        row_cor = ""
        if self.highlight_row is not None:
            w = self.batch_file_main_table.cellWidget(self.highlight_row, 2)
            if w is not None:
                row_cor = w.text().strip()
        bar_cor = self.cor_input.text().strip()
        seed = row_cor or bar_cor
        if seed:
            try:
                float(seed)
            except ValueError:
                seed = ""
        if seed:
            self.log_output.append(
                f'AI Reco seed COR = <b>{seed}</b> '
              f'(source: {"row" if row_cor else "top-bar"})'
            )

        # Wipe any stale center_of_rotation.txt so we only read this run's
        # result. Tomocupy appends, so leftover values would confuse the
        # last-line parse below.
        data_folder = self.data_path.text().strip()
        proj_name = os.path.splitext(os.path.basename(proj_file))[0]
        try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)
        for stale in (os.path.join(try_dir, "center_of_rotation.txt"),
                      os.path.join(try_dir, "test_results.json")):
            if os.path.exists(stale):
                try:
                    os.remove(stale)
                except OSError:
                    pass

        recon_way = self.recon_way_box.currentText()
        gpu = str(self.cuda_box_try.value())
        # One-shot VRAM guard for the AI Reco (single-file, manual GPU).
        if not self._check_gpu_vram(int(gpu), self._selected_machine(), os.path.basename(proj_file)):
            return
        if self.use_conf_box.isChecked():
            self.log_output.append("You are using config file, only recon type, filename, rot axis from GUI")
            config_text = self.config_editor_try.toPlainText()
            if not config_text.strip():
                self.log_output.append('<span style="color:red;">no text in conf, stop</span>')
                return
            temp_try = os.path.join(self.data_path.text(), "temp_try.conf")
            with open(temp_try, "w") as f:
                f.write(config_text)
            cmd = [self._recon_exe(), str(recon_way),
                  "--reconstruction-type", "try",
                  "--config", temp_try,
                  "--file-name", proj_file,
                  "--rotation-axis-auto", "auto"]
            if seed:
                cmd += ["--rotation-axis", seed]
        else:
            cmd = [self._recon_exe(), str(recon_way),
                  "--reconstruction-type", "try",
                  "--file-name", proj_file,
                  "--rotation-axis-auto", "auto"]
            if seed:
                cmd += ["--rotation-axis", seed]
            cmd += self._gather_params_args()
            cmd += self._gather_rings_args()
            cmd += self._gather_bhard_args()
            cmd += self._gather_phase_args()
            cmd += self._gather_Geometry_args()
            cmd += self._gather_Data_args()
            cmd += self._gather_Performance_args()
            temp_try = None

        # Apply AI-COR flags LAST so they win the argparse last-wins race
        # against any --rotation-axis-method the Reconstruction tab emitted.
        cmd = self._apply_ai_cor(cmd)

        self.log_output.append('Try + AI COR search (single tomocupy call)…')
        QApplication.processEvents()
        try:
            code = self.run_command_live(
                cmd, proj_file=proj_file, job_label="Try+AI recon",
                wait=True, cuda_devices=gpu,
            )
        finally:
            if temp_try and os.path.exists(temp_try):
                try:
                    os.remove(temp_try)
                except OSError:
                    pass

        if code != 0:
            self.log_output.append(
              f'<span style="color:red;">Try+AI failed for {os.path.basename(proj_file)}</span>'
            )
            return

        ai_cor = self._read_ai_cor_from_try_dir(proj_file)
        if ai_cor is None:
            self.log_output.append(
              f'<span style="color:orange;">tomocupy did not produce '
                f'center_of_rotation.txt in {try_dir}</span>'
            )
            return
        ok, score = self._ai_score_ok(proj_file)
        if not ok:
            self.log_output.append(
              f'<span style="color:red;">AI uncertain for {os.path.basename(proj_file)}: '
              f'COR {ai_cor:.2f} has score {score:.2f} (< {self.ai_min_score.value():.2f}); '
              f'not saved, no Full reconstruction.</span>')
            row = self._find_row_by_filepath(proj_file)
            if row is not None:
                self._update_row(row=row, color='red', status=f"AI uncertain ({score:.2f})")
            return

        ai_cor_str = f"{ai_cor:.2f}"
        self.cor_data[proj_file] = ai_cor_str
        if data_folder:
            self._save_cor_data(data_folder, self.cor_data)
        # Write the AI COR into the row for THIS file, not the currently-
        # highlighted one — the user may have clicked another file while
        # the AI inference was running.
        ai_row = self._find_row_by_filepath(proj_file)
        if ai_row is not None:
            cor_widget = self.batch_file_main_table.cellWidget(ai_row, 2)
            if cor_widget:
                cor_widget.setText(ai_cor_str)
        self.log_output.append(
          f'<span style="color:green;">AI COR: {ai_cor_str} — saved for '
            f'{os.path.basename(proj_file)}'
            + (f' (score {score:.2f})' if score is not None else '') + '</span>'
        )

        self.log_output.append('Starting full reconstruction with AI COR…')
        QApplication.processEvents()
        # Pin BOTH the file and the COR so the full-recon stage can't be
        # retargeted by a mid-run click on another row.
        return self.full_reconstruction(explicit_file=proj_file,
                                        explicit_cor=ai_cor)

    # ------------------------------------------------------------------ #
    #  Sync Acquisition                                                    #
    # ------------------------------------------------------------------ #

    def _toggle_sync(self, checked):
        if checked:
            self._start_sync()
        else:
            self._stop_sync()

    def _start_sync(self):
        data_folder = self.data_path.text().strip()
        if not data_folder or not os.path.isdir(data_folder):
          self.log_output.append('<span style="color:red;">Set a valid data folder before starting Sync</span>')
          self.sync_btn.setChecked(False)
          return
        known = set(glob.glob(os.path.join(data_folder, "*.h5")))
        self._sync_queue = []
        self._sync_processing = False
        self._sync_current_file = None
        
        self._sync_watcher = SyncWatcher(data_folder, known)
        self._sync_watcher.new_file_ready.connect(self._on_new_sync_file)
        self._sync_watcher.file_progress.connect(
            lambda f, n, t: self.log_output.append(
                f'⏳ {os.path.basename(f)}: {n}/{t} projections written'
            )
        )
        self._sync_watcher.start()
        
        self.sync_btn.setText("⏹  Stop Sync")
        self.batch_file_main_table.setEnabled(False)
        self.log_output.append(f'<span style="color:green;">🔄 Sync Acquisition started — watching {data_folder}</span>')

    def closeEvent(self, event):
        """Ensure background threads stop cleanly before the window closes. Running jobs: ask, then stop
        them (with their process groups) instead of leaving them orphaned on the GPU."""
        jobs = self._running_jobs()
        if jobs:
            shown = ", ".join(jobs[:6]) + (" ..." if len(jobs) > 6 else "")
            ans = QMessageBox.question(
                self, "Jobs running",
                f"{len(jobs)} job(s) still running: {shown}\n\nStop them and quit?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                event.ignore()
                return
            self._stop_all_jobs_blocking()
        elif getattr(self, "tg_panel", None) is not None:
            self.tg_panel.shutdown()             # lets short worker threads (inspect, validate) finish
        try:
            if self._sync_watcher:
                self._sync_watcher.stop()
                if not self._sync_watcher.wait(5000):
                    self._sync_watcher.terminate()
                    self._sync_watcher.wait(1000)
                self._sync_watcher = None
        except Exception:
            pass
        super().closeEvent(event)

    def _stop_all_jobs_blocking(self):
        """Window closing: stop reconstructions, the batch queue and tomograd helper processes (waits briefly)."""
        from .tomograd_jobs import stop_process_blocking
        self.batch_running = False
        procs = [p for p, _ in list(getattr(self, "process", None) or [])]
        procs += [v[0] for v in list((getattr(self, "batch_running_jobs", None) or {}).values())]
        for p in procs:
            try:
                p.setProperty("tg_cancelled", True)
                stop_process_blocking(p)
            except RuntimeError:
                pass
        panel = getattr(self, "tg_panel", None)
        if panel is not None:
            panel.shutdown()

    def _stop_sync(self):
        if self._sync_watcher:
            self._sync_watcher.stop()
            # give the thread up to 15 s to exit its poll cycle
            if not self._sync_watcher.wait(15000):
              self.log_output.append('<span style="color:orange;">Sync thread did not exit, terminating</span>')
              self._sync_watcher.terminate()
              self._sync_watcher.wait(2000)
            self._sync_watcher = None
        
        self._sync_queue = []
        self._sync_processing = False
        self._sync_current_file = None
        
        self.sync_btn.setText(" Sync Acquisition")
        self.sync_btn.setChecked(False)
        self.batch_file_main_table.setEnabled(True)
        self.log_output.append('🔄 Sync Acquisition stopped.')

    def _on_new_sync_file(self, filepath):
        """Called on the main thread when a new stable HDF5 file is detected."""
        self.log_output.append(f'🆕 New file detected: <b>{os.path.basename(filepath)}</b>')
        QApplication.processEvents()

        # queue, not process data
        if filepath != self._sync_current_file and filepath not in self._sync_queue:
            self._sync_queue.append(filepath)
            self.log_output.append(f'📥 Added to sync queue: {os.path.basename(filepath)} '
            f'(queue={len(self._sync_queue)})')
        if not self._sync_processing:
            self._process_next_sync_file()

        # Select the row so highlight_scan is set correctly
        #for row in range(self.batch_file_main_table.rowCount()):
        #    item = self.batch_file_main_table.item(row, 0)
        #    if item and item.toolTip() == filepath:
        #        self.batch_file_main_table.selectRow(row)
        #        self.on_table_row_clicked(row, 0)
        #        break

        #QApplication.processEvents()

        # Run AI Reco (try + inference + full)
        #self.try_ai_reconstruction()

        # Run tomolog upload
        #self._run_tomolog_for_file(filepath)
        #return 

    def _add_file_to_table(self, filepath):
        """Insert a single file row into the table if it is not already there."""
        # Check if already present
        for row in range(self.batch_file_main_table.rowCount()):
            item = self.batch_file_main_table.item(row, 1)
            if item.text() == os.path.basename(filepath):
                self.log_output.append('file exists in table, leave')
                return
        data_folder = self.data_path.text().strip()
        filename = os.path.basename(filepath)
        proj_name = os.path.splitext(filename)[0]
        try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)
        has_try = os.path.isdir(try_dir) and len(glob.glob(os.path.join(try_dir, "*.tiff"))) > 0
        full_info = self._resolve_full_recon(data_folder, proj_name)
        has_full = full_info['kind'] is not None

        row = 0  # insert at top (newest first)
        self.batch_file_main_table.insertRow(row)

        if has_full:
            row_color, status_text = "green", "Full"
            if full_info['range'] is not None:
                num_1, num_2 = full_info['range']
                status_item = QTableWidgetItem(f"{status_text} {num_1}-{num_2}")
            else:
              status_item = QTableWidgetItem(f"{status_text} ({full_info['kind']})")
        elif has_try:
            row_color, status_text = "orange", "Done try"
            status_item = QTableWidgetItem(status_text)
        else:
            row_color, status_text = "red", "Ready"
            status_item = QTableWidgetItem(status_text)
        
        # checkbox
        checkbox = QCheckBox()
        checkbox.clicked.connect(lambda checked, r=row: self._batch_checkbox_clicked(r, checked))
        checkbox_widget = QWidget()
        checkbox_layout = QHBoxLayout(checkbox_widget)
        checkbox_layout.addWidget(checkbox)
        checkbox_layout.setAlignment(Qt.AlignCenter)
        checkbox_layout.setContentsMargins(0, 0, 0, 0)
        checkbox_widget.setStyleSheet(f"QWidget {{ border-left: 6px solid {row_color}; }}")
        self.batch_file_main_table.setCellWidget(row, 0, checkbox_widget)
        
        # filename
        filename_item = QTableWidgetItem(filename)
        filename_item.setToolTip(f"{filename}\n\nFull path:\n{filepath}")
        self.batch_file_main_table.setItem(row, 1, filename_item)
        
        #cor default
        cor_input = QLineEdit("")
        cor_input.setPlaceholderText("COR value")
        cor_input.setAlignment(Qt.AlignCenter)
        cor_input.setFixedWidth(80)
        self.batch_file_main_table.setCellWidget(row, 2, cor_input)
        
        #status
        self.batch_file_main_table.setItem(row, 3, status_item)
        
        #file size
        file_size = os.path.getsize(filepath)
        size_str = self._format_file_size(file_size)
        size_item = QTableWidgetItem(size_str)
        size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        size_item.setData(Qt.UserRole, file_size)
        self.batch_file_main_table.setItem(row, 4, size_item)
        
        #placehold
        actions_widget = QWidget()
        actions_layout = QHBoxLayout(actions_widget)
        actions_layout.setContentsMargins(2, 2, 2, 2)
        actions_layout.setSpacing(2)
        self.batch_file_main_table.setCellWidget(row, 5, actions_widget)
        
        #view data
        view_data_btn = QPushButton("View Data")
        view_data_btn.setFixedWidth(80)
        view_data_btn.clicked.connect(lambda checked, fp=filepath: self._batch_view_data(fp))
        self.batch_file_main_table.setCellWidget(row, 6, view_data_btn)
        
        file_info = {
        'path': filepath,
        'filename': filename,
        'recon_status': row_color,
        'checkbox': checkbox,
        'checkbox_widget': checkbox_widget,
        'cor_input': cor_input,
        'status': status_item,
        'view_btn': view_data_btn,
        }

        self.batch_file_main_list.insert(row, file_info)
        self.log_output.append(f'this is file info {file_info}')
        '''
        from PyQt5.QtWidgets import QTableWidgetItem as _TWI
        name_item = _TWI(filename)
        name_item.setToolTip(filepath)
        name_item.setForeground(QColor(row_color))
        self.batch_file_main_table.setItem(row, 1, name_item)

        status_item = _TWI(status_text)
        status_item.setForeground(QColor(row_color))
        self.batch_file_main_table.setItem(row, 3, status_item)

        cor_val = self.cor_data.get(filepath, "")
        cor_widget = QLineEdit(str(cor_val))
        cor_widget.setAlignment(Qt.AlignCenter)
        self.batch_file_main_table.setCellWidget(row, 2, cor_widget)
        
        file_size = os.path.getsize(f)
        size_str = self._format_file_size(file_size)
        size_item = QTableWidgetItem(size_str)
        size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # Store numeric value for proper sorting
        size_item.setData(Qt.UserRole, file_size)
        self.batch_file_main_table.setItem(row, 4, size_item)
        '''
        #self.batch_file_main_list.insert(0, {'file': filepath, 'cor_input': cor_widget})
        
    def _process_next_sync_file(self):
        if not self.sync_btn.isChecked():
            return
        if self._sync_processing:
            return
        if not self._sync_queue:
            self._sync_current_file = None
            return
        filepath = self._sync_queue.pop(0)
        self._sync_current_file = filepath
        self._sync_processing = True
        self._add_file_to_table(filepath) #always the first one 
        self.log_output.append(f'Start sync processing: <b>{os.path.basename(filepath)}</b>')
        # Select the row so highlight_scan is set correctly
        for row in reversed(range(self.batch_file_main_table.rowCount())):
            item = self.batch_file_main_table.item(row, 1)
            if item.text() == os.path.basename(filepath):
                self.batch_file_main_table.selectRow(row)
                self.on_table_row_clicked(row, 0)
                break
                
        QApplication.processEvents()
        ok = self.try_ai_reconstruction()
        
        if ok:
            self._run_tomolog_for_file(filepath)
        else:
            self.log_output.append(
              f'<span style="color:red;">Sync reconstruction failed, skipping tomolog: {os.path.basename(filepath)}</span>'
                )

        self._sync_processing = False
        self._sync_current_file = None

        #continue with next file
        self._process_next_sync_file()
        
    def _run_tomolog_for_file(self, filepath):
        """Run tomolog upload for a specific file using current GUI settings.

        If the min/max fields are blank, a per-dataset 5-95 % percentile
        contrast is computed from the reconstruction — that lets mass /
        sync uploads adapt contrast automatically. Any value typed by
        the user overrides the auto-contrast for that bound."""
        cloud = self.cloud_box.currentText()
        url = self.url_input.text().strip()
        x = self.x_input.text().strip()
        y = self.y_input.text().strip()
        z = self.z_input.text().strip()
        vmin = self.min_input.text().strip()
        vmax = self.max_input.text().strip()
        note_value = self.get_note_value()

        if not vmin or not vmax:
            avmin, avmax = self._auto_contrast_for_file(filepath)
            if not vmin and avmin is not None:
                vmin = avmin
            if not vmax and avmax is not None:
                vmax = avmax
            if avmin is not None and avmax is not None:
                self.log_output.append(
                  f'<span> auto contrast '
                    f'{os.path.basename(filepath)}: min={vmin}, max={vmax}</span>'
                )
            else:
                self.log_output.append(
                  f'<span style="color:orange;">no reconstruction TIFFs for '
                    f'{os.path.basename(filepath)} — tomolog will use its own default contrast.</span>'
                )

        cmd = [
            "tomolog", "run",
            "--beamline", self._tomolog_beamline(filepath),
            "--file-name", filepath,
            "--cloud", cloud,
            "--presentation-url", url,
            "--idx", x,
            "--idy", y,
            "--idz", z,
            "--note", note_value,
            "--save-format", self._tomolog_save_format(),
        ]
        if vmin:
            cmd.extend(["--min", vmin])
        if vmax:
            cmd.extend(["--max", vmax])
        extra_params = self.extra_params_input.text().strip()
        if extra_params:
            cmd.extend(extra_params.split())

        self.log_output.append(f'Uploading to tomolog: {os.path.basename(filepath)}')
        QApplication.processEvents()
        code = self.run_command_live(cmd, proj_file=filepath, job_label="tomolog-sync", wait=True, cuda_devices=None)
        if code == 0:
          self.log_output.append(f'<span style="color:green;">Tomolog upload done: {os.path.basename(filepath)}</span>')
        else:
          self.log_output.append(f'<span style="color:red;">Tomolog upload failed: {os.path.basename(filepath)}</span>')

    def _update_full_btn_state(self):
        """Grey out Full (and, in tomograd mode, Try) only while the selected file's job of that kind runs."""
        running = getattr(self, "_tg_running", {})
        cur = os.path.normpath(self.highlight_scan) if self.highlight_scan else None
        full_busy = bool(self._running_full_file and self.highlight_scan == self._running_full_file) \
            or ("full", cur) in running
        self.full_btn.setEnabled(not full_busy)
        self.full_btn.setText(" Running... " if ("full", cur) in running else " Full ")
        tb = getattr(self, "try_btn", None)
        if tb is not None:
            try_busy = ("try", cur) in running
            tb.setEnabled(not try_busy)
            tb.setText(" Running... " if try_busy else " Try ")

    def _tg_launch(self, kind, proj_file, cmd, gpu, job_label, on_code):
        """tomograd mode: run a Try / Full in the background (QProcess in its own process group, log streamed,
        no nested event loop) and call ``on_code(exit_code)`` when it ends. The same job for the same file is
        not started twice. Returns True when started."""
        running = self.__dict__.setdefault("_tg_running", {})
        key = (kind, os.path.normpath(proj_file))
        if key in running:
            self.log_output.append(f'<span style="color:orange;">{job_label} of {os.path.basename(proj_file)} '
                                   f'is already running (Abort stops it)</span>')
            return False
        p = self.run_command_live(cmd, proj_file=proj_file, job_label=job_label, wait=False, cuda_devices=gpu)
        if p is None:
            return False
        running[key] = p
        self._update_full_btn_state()
        done = {"v": False}

        def _end(code, *_):
            if done["v"]:
                return
            done["v"] = True
            running.pop(key, None)
            try:
                try:
                    if p.property("tg_cancelled"):
                        code = -15
                except RuntimeError:
                    pass
                on_code(code)
            except Exception as e:                    # shown, not swallowed
                self.log_output.append(f'<span style="color:red;">{job_label}: {type(e).__name__}: {e}</span>')
            finally:
                self._update_full_btn_state()

        p.finished.connect(_end)
        p.errorOccurred.connect(lambda err: _end(-1) if err == QProcess.FailedToStart else None)
        return True

    def _running_jobs(self):
        """Names of the jobs still running (reconstructions, batch, tomograd helper processes)."""
        names = []
        for p, name in list(getattr(self, "process", None) or []):
            try:
                if p.state() != QProcess.NotRunning:
                    names.append(name)
            except RuntimeError:
                pass
        if getattr(self, "batch_running", False):
            names.append("batch queue")
        panel = getattr(self, "tg_panel", None)
        if panel is not None:
            names += [f"tomograd {n}" for n in panel.busy()]
        return names

    def full_reconstruction(self, explicit_file=None, explicit_cor=None):
        """Run a full reconstruction. Called both from the "Full" button and
        from ``try_ai_reconstruction`` once the AI center search finishes.

        ``explicit_file`` / ``explicit_cor`` let an async caller pin the
        subject file + COR at the moment the job was initiated, so that if
        the user clicks a different row during the (long) run, this method
        still reconstructs the ORIGINAL file with the ORIGINAL COR instead
        of silently re-targeting whatever is highlighted now. The "Full"
        button leaves both None and we fall back to the live highlight.
        """
        # STEP 1 (must be first, before anything else): blank the viewer
        # and flush the paint so the on-screen image is *visibly* gone
        # before we touch the H5 or launch tomocupy. Otherwise the display
        # keeps an NFS handle alive on the file we're about to overwrite.
        proj_file = explicit_file or self.highlight_scan
        if not proj_file:
            self.log_output.append("No file")
            return
        self._blank_viewer()
        QApplication.processEvents()
        self._wait_auto_crop(proj_file)   # never rewrite a volume being cropped
        self._release_full_h5_for_write(proj_file)
        QApplication.processEvents()

        self._update_full_btn_state()
        self._persist_params_for_files([proj_file])
        # Mark this file as running locally and grey out button only for it
        self._running_full_file = proj_file
        self._update_full_btn_state()
        temp_full = None
        handed_off = False
        try:
            pn = os.path.splitext(os.path.basename(proj_file))[0]
            recon_way = self.recon_way_box_full.currentText()
            # Resolve the row for THIS file by filename — not self.highlight_row,
            # which can drift if the user clicks another row mid-run.
            target_row = self._find_row_by_filepath(proj_file)
            cor_method = self.cor_full_method.currentText()
            gpu = str(self.cuda_full_box.value())
            # One-shot VRAM guard (single-file Full, manual GPU pick).
            if self._gpu_mode()[0] == "single" and not self._check_gpu_vram(
                    int(gpu), self._selected_machine(), os.path.basename(proj_file)):
                return
            cor_value = None
            if cor_method == "manual":
                if explicit_cor is not None:
                    # Caller already resolved the COR (typical for AI chain).
                    cor_value = float(explicit_cor)
                else:
                    # Interactive "Full" click: read from the row that OWNS
                    # this file, not whichever row is highlighted now.
                    cor_txt = ""
                    try:
                        cor_src_row = (target_row if target_row is not None
                                       else self.highlight_row)
                        cor_txt = self.batch_file_main_list[cor_src_row]['cor_input'].text().strip()
                    except (TypeError, IndexError, KeyError, AttributeError):
                        pass
                    if not cor_txt and self.cor_input.text().strip():
                        # no COR in the file's row (Add COR not used): fall back to
                        # the Try-bar COR, as the batch path does
                        cor_txt = self.cor_input.text().strip()
                        self.log_output.append(
                            f'<span style="color:orange;">No COR in the row of {os.path.basename(proj_file)}: '
                            f'using the Try-bar COR = {cor_txt}</span>')
                    try:
                        cor_value = float(cor_txt)
                    except ValueError:
                        self.log_output.append(
                            '<span style="color:red;">[ERROR] Invalid Full COR value '
                            f'{cor_txt!r} for {os.path.basename(proj_file)}: set the COR column of the '
                            'file (View Try + Add COR) or the Try-bar COR</span>')
                        return
            if cor_value is None:
                cor_args = ["--rotation-axis-auto", "auto"]
            else:
                cor_args = ["--rotation-axis-auto", "manual",
                            "--rotation-axis", str(cor_value)]
            if self.use_conf_box.isChecked():
                self.log_output.append("You are using config file, only recon type, filename, rot axis from GUI")
                config_text = self.config_editor_full.toPlainText()
                if not config_text.strip():
                    self.log_output.append('<span style="color:red;">No text in conf, stop</span>')
                    return
                temp_full = os.path.join(self.data_path.text(), "temp_full.conf")
                with open(temp_full, "w") as f:
                    f.write(config_text)
                cmd = [self._recon_exe(), str(recon_way),
                      "--reconstruction-type", "full",
                      "--config", temp_full,
                      "--file-name", proj_file] + cor_args
            else:
                self.log_output.append('You are using params from GUI')
                cmd = [self._recon_exe(), str(recon_way),
                      "--reconstruction-type", "full",
                      "--file-name", proj_file] + cor_args
                cmd += self._gather_params_args()
                cmd += self._gather_rings_args()
                cmd += self._gather_bhard_args()
                cmd += self._gather_phase_args()
                cmd += self._gather_Geometry_args()
                cmd += self._gather_Data_args()
                cmd += self._gather_Performance_args()

            def _cleanup():
                if temp_full is not None:
                    try:
                        if os.path.exists(temp_full):
                            os.remove(temp_full)
                            self.log_output.append(f"\U0001f9f9 Removed {temp_full}")
                    except OSError as e:
                        self.log_output.append(f'<span style="color:red;">Could not remove {temp_full}: {e}</span>')
                if self._running_full_file == proj_file:
                    self._running_full_file = None
                self._update_full_btn_state()

            def _complete(code):
                try:
                    if code == 0:
                        info = self._resolve_full_recon(self.data_path.text(), pn)
                        if info['kind'] and info['range'] is not None:
                            n1, n2 = info['range']
                            status = f"Full {n1}-{n2}"
                        elif info['kind']:
                            status = f"Full ({info['kind']})"
                        else:
                            status = "Done full"
                        # Re-resolve the row at completion time — a refresh may
                        # have reshuffled rows while the job was running, and we
                        # must still land the status on THIS file, not on the
                        # one currently highlighted.
                        status_row = self._find_row_by_filepath(proj_file)
                        if status_row is None:
                            status_row = target_row
                        self._update_row(row=status_row, color='green', status=status)
                        self.log_output.append(f'<span style="color:green;">Done full recon {proj_file}</span>')
                        self._queue_auto_crop(proj_file)
                        return True
                    elif code == -15:
                        self.log_output.append(f'<span style="color:orange;">Full recon {proj_file} stopped</span>')
                        return False
                    else:
                        self.log_output.append(f'<span style="color:red;">Full recon {proj_file} failed</span>')
                        if self._tg_mode():
                            from .tomograd_backend import error_advice
                            adv = error_advice(code)
                            if adv:
                                self.log_output.append(f'<span style="color:orange;">tomograd (exit {code}): {adv}</span>')
                        return False
                finally:
                    _cleanup()

            if self._tg_mode() and not self.tg_panel.preflight(proj_file, "full"):
                return False
            if self._tg_mode() and explicit_file is None:
                # tomograd mode, Full button: in the background; completion via _complete
                started = self._tg_launch("full", proj_file, cmd, gpu, "Full recon", _complete)
                handed_off = started
                return started
            code = self.run_command_live(cmd, proj_file=proj_file, job_label="Full recon", wait=True, cuda_devices=gpu)
            return _complete(code)
        finally:
            if not handed_off:
                if temp_full is not None and os.path.exists(temp_full):
                    try:
                        os.remove(temp_full)
                    except OSError:
                        pass
                if self._running_full_file == proj_file:
                    self._running_full_file = None
                self._update_full_btn_state()
		    
    #=============Batch OPERATIONS==================
    def _batch_select_all(self):
        """Select all files in the batch list, except files flagged as
        auto-skipped (small size — typically aborted scans)."""
        skipped_small = 0
        for file_info in self.batch_file_main_list:
            if file_info.get('skipped_small'):
                skipped_small += 1
                continue
            file_info['checkbox'].setChecked(True)
            msg = '<span style="color:green;">Select all files in table</span>'
        if skipped_small:
          msg += (f' <span>'
                    f'({skipped_small} small-file row(s) kept unchecked)</span>')
        self.log_output.append(msg)

    def _batch_deselect_all(self):
        """Deselect all files in the batch list"""
        for file_info in self.batch_file_main_list:
            file_info['checkbox'].setChecked(False)
        # Previously logged ONCE PER FILE inside the loop — a 1000-row
        # table meant 1000 identical log lines on a single click.
        self.log_output.append(
            '<span style="color:green;">Unselect all files in table</span>')

    def _selected_machine(self):
        """Machine chosen in the Batch controls ('Local' if none)."""
        box = getattr(self, "batch_machine_box", None)
        try:
            return (box.currentText() or "Local") if box is not None else "Local"
        except RuntimeError:
            return "Local"

    def _get_batch_machine_command(self, cmd, machine, gpu_id=None):
        """
        Wrap command for remote execution via SSH if needed

        Args:
            cmd: List of command arguments (e.g., ["tomocupy", "recon", ...])
            machine: Machine name ("Local", "tomo1", etc.)

        Returns:
            List of command arguments, potentially wrapped in SSH
        """
        # Batch commands don't go through run_command_live, so the
        # per-dataset flags are injected here.
        cmd = self._inject_recon_folder(cmd, proj_file=self._cmd_value(cmd, "--file-name"))
        cmd = self._inject_blocked_views(cmd)
        cmd = self._adapt_backend_cmd(cmd)
        self._warn_recon_ignored(cmd)
        cmd = self._inject_auto_nsino(cmd)
        cmd = self._inject_auto_rows(cmd)
        if machine == "Local":
            return cmd

        # Get machine configuration
        machine_config = self.machine_config.get(machine, {})
        username = machine_config.get("username", os.getenv("USER", ""))
        hostname = machine_config.get("hostname", machine)
        conda_env = machine_config.get("conda_env", "tomoguiAI")

        # Build SSH target
        if username:
            ssh_target = f"{username}@{hostname}"
        else:
            ssh_target = hostname

        # Build command with conda activation.
        # Properly quote arguments for shell execution.
        # Brackets are quoted too: bash would treat [[...]] (--blocked-views)
        # as a glob pattern.
        remote_cmd = " ".join([f'"{a}"' if (" " in a or "[" in a) else a
                               for a in map(str, cmd)])

        # The job's GPU and the NFS-safe HDF5 setting must be set on the
        # remote side (env vars of the local ssh process do not travel).
        env_vars = "HDF5_USE_FILE_LOCKING=FALSE"
        if gpu_id is not None:
            env_vars += f" CUDA_VISIBLE_DEVICES={int(gpu_id)}"
        # Wrap command with conda activation.
        full_cmd = (f"bash -l -c 'source ~/.bashrc && conda activate {conda_env} && "
                    f"export {env_vars} && {remote_cmd}'")

        # -tt forces a remote terminal even though QProcess has none, so
        # stopping the job (killing ssh) also ends tomocupy on the remote host.
        ssh_cmd = ["ssh", "-tt", ssh_target, full_cmd]

        self.log_output.append(f'<span>SSH: {ssh_target} (env: {conda_env})</span>')

        return ssh_cmd

    # ===== GPU VRAM MONITORING =====

    def _gpu_free_mb(self, gpu_id, machine):
        """Return free VRAM (MiB) on GPU ``gpu_id`` of ``machine``, or None
        when nvidia-smi cannot be queried (missing binary, SSH failure, …).
        None means "unknown" — the dispatcher treats that as OK so the queue
        doesn't stall when the check itself is broken.

        Results are cached for a short window per (machine, gpu_id) so the
        dispatcher's tight polling loop doesn't hammer nvidia-smi (or SSH).
        """
        import subprocess
        import time as _time
        cache = getattr(self, "_vram_cache", None)
        if cache is None:
            self._vram_cache = {}
            cache = self._vram_cache
        now = _time.monotonic()
        cached = cache.get((machine, gpu_id))
        if cached is not None and (now - cached[0]) < 2.0:
            return cached[1]

        smi_args = ["nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                    "-i", str(gpu_id)]
        try:
            if machine == "Local":
                cmd = smi_args
                out = subprocess.check_output(
                    cmd, stderr=subprocess.DEVNULL, timeout=5.0)
            else:
                mc = self.machine_config.get(machine, {})
                username = mc.get("username", os.getenv("USER", ""))
                hostname = mc.get("hostname", machine)
                target = f"{username}@{hostname}" if username else hostname
                # BatchMode + no-tty so ssh fails fast if keys aren't set up
                # instead of hanging for a password prompt.
                ssh_cmd = ["ssh", "-o", "BatchMode=yes",
                           "-o", "StrictHostKeyChecking=no",
                           "-o", "ConnectTimeout=5",
                           target, " ".join(smi_args)]
                out = subprocess.check_output(
                    ssh_cmd, stderr=subprocess.DEVNULL, timeout=10.0)
            free_mb = int(out.decode().strip().splitlines()[0])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired,
                FileNotFoundError, ValueError, IndexError):
            free_mb = None
        cache[(machine, gpu_id)] = (now, free_mb)
        return free_mb

    def _min_free_vram_mb(self):
        """Read the min-VRAM spinbox safely (0 disables the check)."""
        try:
            return int(self.batch_min_free_vram.value())
        except (AttributeError, RuntimeError):
            return 0

    def _check_gpu_vram(self, gpu_id, machine, filename=""):
        """One-shot check: does GPU ``gpu_id`` on ``machine`` have enough
        free VRAM to run a reconstruction? Called by every launch site right
        before spawning the tomocupy subprocess — no polling, no retry.

        Returns True to proceed. Returns False when free VRAM is below the
        threshold; a message naming the file, GPU and current free memory
        is logged so the user knows why the job wasn't submitted. When the
        check itself cannot run (no nvidia-smi, SSH broken, …) we return
        True so a broken probe never blocks a run.
        """
        min_free_mb = self._min_free_vram_mb()
        if min_free_mb <= 0:
            return True
        free_mb = self._gpu_free_mb(gpu_id, machine)
        if free_mb is None:
            return True  # probe failed — trust the user's setup
        if free_mb >= min_free_mb:
            return True
        tag = f" for {filename}" if filename else ""
        self.log_output.append(
            f'<span style="color:red;">⚠ GPU {gpu_id} on {machine} has only '
            f'{free_mb} MiB free (need ≥ {min_free_mb}); skipping job{tag} '
            f'to avoid an OOM crash. Wait for other jobs to finish, lower '
            f'the min-VRAM threshold, or pick a different GPU.</span>'
        )
        return False

    # ===== COR MANAGEMENT =====
    def record_cor_main_tb(self):
        '''
        link to Add COR function: get cor from current viewing image, save to json file and update main table
        '''
        data_folder = self.data_path.text().strip()
        proj_file = self.highlight_scan
        row = self.highlight_row
        idx = self.slice_slider.value()
        if not proj_file or not os.path.exists(proj_file) or row is None:
            self.log_output.append('<span style="color:red;">Add COR: select a file in the table first</span>')
            return
        cor_value = None
        cor_file = (self.preview_files[idx] if self.preview_files and 0 <= idx < len(self.preview_files)
                    else None)
        if cor_file is not None and "center" in os.path.basename(cor_file):
            # COR of the Try slice shown in the viewer (recon_slice####_center####.##.tiff)
            try:
                cor_value = os.path.basename(cor_file).split("center")[1].split(".tif")[0]
                float(cor_value)
            except (IndexError, ValueError):
                cor_value = None
        if cor_value is None:
            # no Try slice in the viewer: take the Try-bar COR
            bar = self.cor_input.text().strip()
            try:
                float(bar)
            except ValueError:
                self.log_output.append('<span style="color:red;">Add COR: no Try slice in the viewer and no '
                                       'COR in the Try bar; run Try + View Try, or type the COR in the Try bar'
                                       '</span>')
                return
            cor_value = bar
            self.log_output.append(f'<span style="color:orange;">Add COR: no Try slice in the viewer, '
                                   f'using the Try-bar COR = {cor_value}</span>')
        json_path = os.path.join(data_folder, "rot_cen.json")
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                try:
                    self.cor_data = json.load(f)
                    fns = list(self.cor_data.keys())
                except json.JSONDecodeError:
                    self.cor_data = {}
        else:
            self.cor_data = {}
            fns = []
        
        if proj_file in fns:
            overfn_msg_box = QMessageBox(self)
            overfn_msg_box.setIcon(QMessageBox.Warning)
            overfn_msg_box.setWindowTitle("Overwrite Existing files in log?")
            overfn_msg_box.setText(f"The scan:\n{os.path.basename(proj_file)}\nalready exists in rot_cen.json.\n\nDo you want to overwrite it?")
            overfn_msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
            overfn_msg_box.setDefaultButton(QMessageBox.No)
            result = overfn_msg_box.exec()
            if result != QMessageBox.Yes:
                self.log_output.append("Not take COR")
                return
        self.cor_data[proj_file] = cor_value

        # Save to file(s) using the helper method
        self._save_cor_data(data_folder, self.cor_data)

        # Update the table widget
        w = self.batch_file_main_table.cellWidget(row, 2)
        if w is None:
            w = QLineEdit()
            w.setAlignment(Qt.AlignCenter)
            w.setFixedWidth(80)
            self.batch_file_main_table.setCellWidget(row, 2, w)
        w.setText(str(cor_value))
        # keep list storing the widget
        self.batch_file_main_list[row]['cor_input'] = w
        self.log_output.append(f"[INFO] COR saved for: {os.path.basename(proj_file)}")

    # ===== IMAGE VIEWING =====
    def _preflight_view(self, kind):
        """Common validation for View Try / View Full. Returns
        ``(data_folder, proj_file, proj_name)`` on success, or ``None`` on
        failure \u2014 in which case the viewer is blanked and a red message is
        printed to the log panel. No modal dialogs."""
        data_folder = self.data_path.text().strip()
        proj_file = self.highlight_scan
        if not data_folder or not os.path.isdir(data_folder):
            self._blank_viewer()
            self.log_output.append(
              f'<span style="color:red;">View {kind}: no data folder '
                f'set \u2014 pick a folder in the Main tab first.</span>'
            )
            return None
        if not proj_file:
            self._blank_viewer()
            self.log_output.append(
              f'<span style="color:red;">View {kind}: no file selected '
                f'\u2014 click a row in the table first.</span>'
            )
            return None
        if not os.path.isfile(proj_file):
            self._blank_viewer()
            self.log_output.append(
              f'<span style="color:red;">View {kind}: source file no '
                f'longer exists: {proj_file}</span>'
            )
            return None
        proj_name = os.path.splitext(os.path.basename(proj_file))[0]
        return data_folder, proj_file, proj_name

    def view_try_reconstruction(self):
        pf = self._preflight_view("Try")
        if pf is None:
            return
        data_folder, proj_file, proj_name = pf
        self._prefill_pixel_size(proj_file)

        try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)
        preview_files = sorted(glob.glob(os.path.join(try_dir, "*.tiff")))
        if not preview_files:
            self._blank_viewer()
            base = os.path.basename(proj_file)
            if not os.path.isdir(try_dir):
                self.log_output.append(
                  f'<span style="color:red;">View Try: no try_center '
                    f'dir for {base} \u2014 expected {try_dir}. Run a Try '
                    f'reconstruction on this file first.</span>'
                )
            elif os.path.exists(os.path.join(try_dir, ".tomograd_try_running")):
                self.log_output.append(
                  f'<span style="color:orange;">View Try: the tomograd Try for {base} is still '
                    f'running (slices are written when the centre sweep finishes); '
                    f'click View Try again when the log says "try done".</span>'
                )
            else:
                self.log_output.append(
                  f'<span style="color:red;">View Try: {try_dir} '
                    f'exists but has no .tiff slices for {base}.</span>'
                )
            return

        self.preview_files = preview_files
        self.log_output.append(
            f"Try recon: {os.path.basename(proj_file)} \u2014 {len(preview_files)} "
            f"slice(s), first {os.path.basename(preview_files[0])}, "
            f"last {os.path.basename(preview_files[-1])}"
        )
        self._clear_roi()
        self._reset_view_state()
        try:
            self.slice_slider.valueChanged.disconnect()
        except TypeError:
            pass
        self.slice_slider.setMaximum(len(self.preview_files) - 1)
        self.slice_slider.valueChanged.connect(self.update_try_slice)
        self._try_proj_name = proj_name
        self.update_try_slice()
        # Full-range contrast on first paint — the percentile-based default
        # in show_image() saturates bright out-of-FOV pixels on recons, which
        # is what the user used to fix by hand with the Reset button.
        self.reset_img_contrast()

    def view_full_reconstruction(self):
        pf = self._preflight_view("Full")
        if pf is None:
            return
        data_folder, proj_file, proj_name = pf
        self._prefill_pixel_size(proj_file)

        info = self._resolve_full_recon(data_folder, proj_name)

        # Close any previously-open H5 handle before switching source.
        self._close_full_h5()

        if info['kind'] == 'h5':
            try:
                # locking=False avoids grabbing an OS lock the writer
                # (tomocupy) would otherwise get EAGAIN on when the user
                # relaunches Full recon on the same file over NFS.
                try:
                    self.full_h5 = h5py.File(info['h5_path'], 'r',
                                                locking=False)
                except (TypeError, ValueError):
                    self.full_h5 = h5py.File(info['h5_path'], 'r')
            except OSError as e:
                self._blank_viewer()
                self.log_output.append(
                  f'<span style="color:red;">View Full: could not open '
                  f'{info["h5_path"]}: {e}</span>'
                )
                return
            self.full_h5_path = info['h5_path']
            n = info['n_slices']
            if n <= 0:
                self._close_full_h5()
                self._blank_viewer()
                self.log_output.append(
                  f'<span style="color:red;">View Full: H5 exists but '
                  f'/exchange/data is empty: {info["h5_path"]}</span>'
                )
                return
            self.full_files = list(range(n))
            self.log_output.append(
              f'\ud83d\udce6 Full recon: {os.path.basename(info["h5_path"])} '
                f'({n} slices)'
            )
        elif info['kind'] == 'tiff':
            self.full_files = info['tiff_files']
            self.log_output.append(
                f"Full recon: {len(self.full_files)} tiff(s), first "
                f"{os.path.basename(self.full_files[0])}, last "
                f"{os.path.basename(self.full_files[-1])}"
            )
        elif info['kind'] == 'zarr' and _open_zarr_volume(info['h5_path']) is not None:
            # OME-Zarr / zarr volume (tomograd's default format, TomoCuPy
            # --save-format zarr): level 0 read slice by slice like the H5.
            self.full_h5 = _open_zarr_volume(info['h5_path'])
            self.full_h5_path = info['h5_path']
            n = int(self.full_h5['/exchange/data'].shape[0])
            self.full_files = list(range(n))
            self.log_output.append(
              f'Full recon: {os.path.basename(info["h5_path"])} (zarr, {n} slices)')
        elif info['kind'] == 'zarr':
            self._blank_viewer()
            self.log_output.append(
              f'<span style="color:orange;">View Full: {info["h5_path"]} is a '
              f'zarr store (--save-format zarr), which this viewer cannot '
              f'display. Use h5 or tiff to view reconstructions here.</span>'
            )
            return
        else:
            self._blank_viewer()
            base = os.path.join(self._recon_folder(data_folder), f"{proj_name}_rec")
            self.log_output.append(
              f'<span style="color:red;">View Full: no reconstruction '
                f'for {os.path.basename(proj_file)} \u2014 checked {base}.h5 and '
                f'{base}/*.tiff. Run a Full reconstruction first.</span>'
            )
            return

        self._clear_roi()
        self._reset_view_state()
        try:
            self.slice_slider.valueChanged.disconnect()
        except TypeError:
            pass
        self.slice_slider.setMaximum(max(0, len(self.full_files) - 1))
        self.slice_slider.valueChanged.connect(self.update_full_slice)
        self._current_source_file = os.path.basename(proj_file)
        self._current_view_mode = "full"
        self.update_full_slice()
        # Full-range contrast on first paint — the percentile-based default
        # in show_image() saturates bright out-of-FOV pixels on recons, which
        # is what the user used to fix by hand with the Reset button.
        self.reset_img_contrast()

    def _close_full_h5(self):
        """Close any open full-recon H5 handle. Safe to call repeatedly."""
        if self.full_h5 is not None:
            try:
                self.full_h5.close()
            except OSError:
                pass
        self.full_h5 = None
        self.full_h5_path = None

    def _blank_viewer(self):
        """Clear the on-screen image and drop every reference to the file
        it was loaded from. Called before a Full recon so the display can't
        keep an NFS handle alive on the file tomocupy is about to overwrite.
        """
        # Drop file-list state so slider handlers can't try to reopen the
        # old paths after we've torn everything down.
        self.full_files = []
        self.preview_files = []
        self._current_img = None
        self._current_img_path = None
        try:
            self.slice_slider.valueChanged.disconnect()
        except TypeError:
            pass
        self.slice_slider.setMaximum(0)
        self.slice_slider.setValue(0)
        try:
            self.filename_label.setText("")
        except (AttributeError, RuntimeError):
            pass
        self._clear_roi()
        self._reset_view_state()

        # Replace the pixels with an empty 1×1 array so the widget shows
        # blank instead of the last frame from the file we're about to
        # overwrite. Guarded because either renderer may be unavailable.
        blank = np.zeros((1, 1), dtype=np.float32)
        if VISPY_AVAILABLE and hasattr(self, 'image_visual'):
            try:
                self.image_visual.set_data(blank)
                self.canvas.update()
            except (ValueError, RuntimeError, AttributeError):
                pass
        elif hasattr(self, '_pg_image_item'):
            try:
                self._pg_image_item.setImage(blank, autoLevels=False)
                self._pg_image_item.update()
            except (ValueError, TypeError, RuntimeError, AttributeError):
                pass

    def _middle_of_width(self, proj_file):
        """Return image_width / 2 read from ``proj_file`` (/exchange/data
        shape is (nproj, nz, nx)). Used as the AI-COR fallback seed when
        neither the row nor the top-bar carries a valid number. Returns
      ``None`` if the file can't be opened or the dataset is missing."""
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

    def _release_full_h5_for_write(self, proj_file):
        """Blank the viewer and drop any H5 handle it holds so tomocupy can
        overwrite the file without colliding with the GUI's reader.

        Tomocupy's own ``--clear-folder`` step handles removing/truncating
        the output on disk — we do NOT touch files here (an earlier version
        deleted them and destroyed valid reconstructions when the new run
        crashed)."""
        was_holding = self.full_h5 is not None or bool(self.full_files) or bool(self.preview_files)
        self._blank_viewer()
        if was_holding:
            self.log_output.append(
                '<span>Cleared viewer before '
                'Full recon.</span>'
            )

    def set_image_scale(self, img_path, flag=None):
        if flag == "raw":
            img = img_path
        else:
            img = np.array(Image.open(img_path))
        self.vmin, self.vmax = round(np.nanmin(img), 5), round(np.nanmax(img), 5)
        self.min_input.setText(str(self.vmin))
        self.max_input.setText(str(self.vmax))

    # ===== ROI AND CONTRAST =====
    def draw_box(self):
        """Enable interactive ROI drawing."""
        if self._current_img is None:
            self.log_output.append("No image loaded to draw box.")
            return

        if not VISPY_AVAILABLE:
            if self._crop_review is not None:
                self.log_output.append("Drag the red crop box or its handles to change it.")
                return
            # PyQtGraph: place a resizable RectROI on the image
            h, w = self._current_img.shape[:2]
            if self._pg_roi_item is not None:
                self._pg_view_box.removeItem(self._pg_roi_item)
            self._pg_roi_item = pg.RectROI([w // 4, h // 4], [w // 2, h // 2],
                                          pen=pg.mkPen('r', width=2))
            self._pg_roi_item.sigRegionChanged.connect(self._pg_roi_changed)
            self._pg_view_box.addItem(self._pg_roi_item)
            self._pg_roi_changed(self._pg_roi_item)
            self.log_output.append("Drag the red ROI handles to resize/move it.")
            return

        self._drawing_roi = True
        self.roi_extent = None
        self._roi_start = None
        self.view.camera.interactive = False
        self.log_output.append("Click and drag to draw ROI. Release to set. Click again to clear.")

    def _on_vispy_mouse_click(self, event):
        """Handle mouse press for ROI drawing"""
        if not self._drawing_roi:
            if self._crop_review is not None:
                return   # the crop box stays; use Draw to redraw it
            if self.roi_extent is not None:
                # Click clears existing ROI
                self._clear_roi()
                self.log_output.append('<span style="color:green;">ROI cleared</span>')
            return

        tr = self.image_visual.get_transform(map_from='canvas', map_to='visual')
        pos = tr.map(event.pos)[:2]
        self._roi_start = pos

    def _on_vispy_mouse_release(self, event):
        """Handle mouse release for ROI drawing"""
        # Refresh the scale bar after every pan/zoom release, even when
        # we're not drawing an ROI — covers the case where the camera
        # events hook couldn't be connected.
        self._update_scalebar()
        if not self._drawing_roi or self._roi_start is None:
            return

        tr = self.image_visual.get_transform(map_from='canvas', map_to='visual')
        pos = tr.map(event.pos)[:2]

        x0, y0 = self._roi_start
        x1, y1 = pos
        self.roi_extent = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
        self._drawing_roi = False

        # Draw ROI rectangle with vispy
        self._draw_roi_visual()
        self.view.camera.interactive = True
        if self._crop_review is not None:
            self._crop_roi_edited()
            return

        self.log_output.append(
            f"ROI set: x[{int(self.roi_extent[0])}:{int(self.roi_extent[1])}], "
            f"y[{int(self.roi_extent[2])}:{int(self.roi_extent[3])}]"
        )

    # ---- PyQtGraph-specific helpers ----

    def _pg_mouse_moved(self, event):
        """Show pixel coordinates under the cursor (pyqtgraph path)."""
        pos = event[0]  # SignalProxy wraps pos in a tuple
        if not self._pg_image_item.sceneBoundingRect().contains(pos):
            if hasattr(self, 'coord_label'):
                self.coord_label.setText("")
            return
        mouse_pt = self._pg_view_box.mapSceneToView(pos)
        x, y = int(mouse_pt.x()), int(mouse_pt.y())
        if self._current_img is not None:
            h, w = self._current_img.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                val = self._current_img[y, x]
                if hasattr(self, 'coord_label'):
                    self.coord_label.setText(f"({x},{y}): {float(val):.5f}")
                return
        if hasattr(self, 'coord_label'):
            self.coord_label.setText("")

    def _pg_roi_changed(self, roi):
        """Update roi_extent when the pyqtgraph RectROI is moved/resized."""
        pos = roi.pos()
        size = roi.size()
        x0, y0 = pos.x(), pos.y()
        x1, y1 = x0 + size.x(), y0 + size.y()
        self.roi_extent = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
        if self._crop_review is not None and not self._crop_drawing:
            self._crop_roi_edited()

    def _pg_apply_levels(self, vmin, vmax):
        """Update display levels on the pyqtgraph ImageItem without reloading the image."""
        self._pg_image_item.setLevels([vmin, vmax])
        # Sync the histogram widget so its level lines match
        if hasattr(self, '_pg_hist'):
            self._pg_hist.item.setLevels(vmin, vmax)
        self.min_input.setText(str(round(vmin, 5)))
        self.max_input.setText(str(round(vmax, 5)))

    def _pg_hist_levels_changed(self):
        """Sync vmin/vmax when the user drags the histogram level lines."""
        vmin, vmax = self._pg_hist.item.getLevels()
        self.vmin, self.vmax = float(vmin), float(vmax)
        self.min_input.setText(str(round(self.vmin, 5)))
        self.max_input.setText(str(round(self.vmax, 5)))

    # ---- VisPy-only helpers ----

    def _draw_roi_visual(self):
        """Draw ROI rectangle using vispy Line visual (VisPy path only)."""
        if not VISPY_AVAILABLE or self.roi_extent is None:
            return

        x0, x1, y0, y1 = self.roi_extent
        w, h = (x1 - x0), (y1 - y0)
        cx, cy = (x0 + w/2, y0 + h/2)
        if self._roi_visual is None:
            self._roi_visual = scene.visuals.Rectangle(
                                center=(cx,cy),
                                width=w,
                                height=h,
                                color=(0, 0, 0, 0),     # transparent fill
                                border_color='red',
                                border_width=2,
                                parent=self.image_visual
                            )
            self._roi_visual.set_gl_state(depth_test=False, blend=True) #force it on top of image
        else:
            if self._roi_visual.parent is None:
                self._roi_visual.parent = self.image_visual
            self._roi_visual.center = (cx,cy)
            self._roi_visual.width = w
            self._roi_visual.height = h
        self._roi_visual.visible = True
        self.canvas.update()

    def _clear_roi(self):
        """Hide/remove any active ROI."""
        if not VISPY_AVAILABLE:
            if self._pg_roi_item is not None:
                self._pg_view_box.removeItem(self._pg_roi_item)
                self._pg_roi_item = None
            self.roi_extent = None
            self._drawing_roi = False
            return
        if self._roi_visual is not None:
            self._roi_visual.parent = None
            self._roi_visual = None
        self.roi_extent = None
        self._drawing_roi = False
        self.canvas.update()

    def _on_vispy_mouse_move(self, event):
        """Show coordinates under the mouse in the coord label."""
        if self._current_img is None:
            if hasattr(self, "coord_label"):
                self.coord_label.setText("")
            return

        tr = self.image_visual.get_transform(map_from='canvas', map_to='visual')
        pos = tr.map(event.pos)[:2]
        x, y = int(pos[0]), int(pos[1])

        h, w = self._current_img.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            val = self._current_img[y, x]
            msg = f"({x},{y}): {float(val):.5f}"
        else:
            msg = ""
        if hasattr(self, "coord_label"):
            self.coord_label.setText(msg)

    def auto_img_contrast(self, saturation=10):
        """Fiji-like Auto: trims tails within current window; uses ROI if present; never edits pixels."""
        if self._current_img is None:
            self.log_output.append("No image loaded to auto contrast.")
            return

        img = self._current_img

        if self.roi_extent is not None:
            x0, x1, y0, y1 = self.roi_extent
            h, w = img.shape[:2]
            x0 = max(0, min(w, int(np.floor(x0))))
            x1 = max(0, min(w, int(np.ceil(x1))))
            y0 = max(0, min(h, int(np.floor(y0))))
            y1 = max(0, min(h, int(np.ceil(y1))))
            if x1 <= x0 or y1 <= y0:
                self.log_output.append("ROI too small.")
                return
            data = img[y0:y1, x0:x1]
        else:
            data = img

        a = np.asarray(data, dtype=float).ravel()
        a = a[np.isfinite(a)]
        if a.size == 0:
            self.log_output.append("No finite pixels for Auto.")
            return

        vmin = self.vmin if self.vmin is not None else float(np.nanmin(a))
        vmax = self.vmax if self.vmax is not None else float(np.nanmax(a))
        vis = a[(a >= vmin) & (a <= vmax)]
        if vis.size < 64:
            vis = a

        lo, hi = np.nanpercentile(vis, [1.5, 99.5])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            lo, hi = float(np.nanmin(vis)), float(np.nanmax(vis))
            if lo >= hi:
                hi = lo + 1.0

        new_vmin, new_vmax = float(round(lo, 5)), float(round(hi, 5))
        if (new_vmin, new_vmax) == (self.vmin, self.vmax):
            self.log_output.append("Auto B&C optimal")
            return

        self.vmin, self.vmax = new_vmin, new_vmax

        self.min_input.setText(str(self.vmin))
        self.max_input.setText(str(self.vmax))

        if VISPY_AVAILABLE and self._current_img is not None:
            self.image_visual.clim = (self.vmin, self.vmax)
            self.canvas.update()
        elif not VISPY_AVAILABLE and self._current_img is not None:
            self._pg_apply_levels(self.vmin, self.vmax)

    def reset_img_contrast(self): #link to Reset button
        if self._current_img is None:
            self.log_output.append("No image loaded to reset contrast.")
            return
        else:
            self.vmin, self.vmax = round(self._current_img.min(), 5), round(self._current_img.max(), 5)
            self.min_input.setText(str(self.vmin))
            self.max_input.setText(str(self.vmax))
            if VISPY_AVAILABLE and self._current_img is not None:
                self.image_visual.clim = (self.vmin, self.vmax)
                h, w = self._current_img.shape
                self.view.camera.rect = (0, 0, w, h)   # reset pan+zoom
                self._last_camera_rect = None
                self._last_image_shape = None
                self.canvas.update()
            elif not VISPY_AVAILABLE and self._current_img is not None:
                self._last_image_shape = None
                self._pg_apply_levels(self.vmin, self.vmax)
                self._pg_view_box.autoRange()

    # ===== SCALE BAR =====

    @staticmethod
    def _nice_round(x):
        """Nearest {1, 2, 5} × 10^n not exceeding x. 500 µm beats 487."""
        import math
        if x <= 0:
            return 1.0
        exp = math.floor(math.log10(x))
        frac = x / (10.0 ** exp)
        for n in (5, 2, 1):
            if frac >= n:
                return n * (10.0 ** exp)
        return 10.0 ** exp

    @staticmethod
    def _h5_scalar(f, key):
        """(value, units) of a metadata dataset, or (None, '')."""
        if key not in f:
            return None, ""
        ds = f[key]
        val = ds[()]
        if np.ndim(val):
            val = val[0]
        if isinstance(val, bytes):
            val = val.decode(errors="ignore")
        units = ds.attrs.get("units", ds.attrs.get("unit", b""))
        if isinstance(units, bytes):
            units = units.decode(errors="ignore")
        return val, str(units).strip()

    _UM_PER_UNIT = {"nm": 1e-3, "um": 1.0, "µm": 1.0, "μm": 1.0, "micron": 1.0,
                    "microns": 1.0, "mm": 1e3}

    def _read_pixel_size_from_h5(self, h5_path):
        """Return (sample pixel size in µm, raw image width) from the scan's
        metadata, or (None, width).

        objective/resolution is the sample-plane pixel size (stored in nm at
        32-ID); converted with its units attribute (nm assumed when absent,
        as tomolog does). Without it, fall back to tomolog's micro-CT rule:
        detector pixel_size (µm) / objective magnification.
        """
        if not (isinstance(h5_path, str) and h5_path.lower().endswith(('.h5', '.hdf', '.hdf5'))):
            return None, None
        try:
            with h5py.File(h5_path, 'r', locking=False) as f:
                width = f['/exchange/data'].shape[-1] if '/exchange/data' in f else None
                base = '/measurement/instrument/'
                res, res_u = self._h5_scalar(f, base + 'detection_system/objective/resolution')
                try:
                    if res is not None and float(res) > 0:
                        return float(res) * self._UM_PER_UNIT.get(res_u or "nm", 1e-3), width
                except (TypeError, ValueError):
                    pass
                px, px_u = self._h5_scalar(f, base + 'detector/pixel_size')
                mag, _ = self._h5_scalar(f, base + 'detection_system/objective/magnification')
                try:
                    mag = float(str(mag).lower().replace('x', '')) if mag is not None else 1.0
                    if px is not None and float(px) > 0 and mag > 0:
                        return float(px) * self._UM_PER_UNIT.get(px_u or "um", 1.0) / mag, width
                except (TypeError, ValueError):
                    pass
                return None, width
        except (OSError, KeyError):
            return None, None

    def _prefill_pixel_size(self, h5_path):
        """Called from the view handlers. Silent on failure — user can
        type a value by hand. Blocks the spinbox signal so this doesn't
        trigger a redraw before the image is actually on-screen."""
        px, width = self._read_pixel_size_from_h5(h5_path)
        self._scalebar_raw_width = width
        if px is None:
            return
        try:
            self.pixel_size_input.blockSignals(True)
            self.pixel_size_input.setValue(px)
        finally:
            self.pixel_size_input.blockSignals(False)
        self._scalebar_px_size_um = px

    def _scalebar_binning(self):
        """Reconstruction binning of the displayed image, from its width vs
        the raw projection width (tomocupy --binning halves it per level).
        floor() keeps the float16 power-of-two crop from reading as binning."""
        raw_w = getattr(self, '_scalebar_raw_width', None)
        img = getattr(self, '_current_img', None)
        if not raw_w or img is None or img.shape[-1] <= 0 or raw_w <= img.shape[-1]:
            return 1
        return 2 ** int(np.floor(np.log2(raw_w / img.shape[-1]) + 1e-6))

    def _on_pixel_size_changed(self, value):
        self._scalebar_px_size_um = float(value or 0)
        self._update_scalebar()

    def _on_scalebar_toggled(self, checked):
        self._scalebar_enabled = bool(checked)
        if not self._scalebar_enabled:
            self._hide_scalebar()
            self.scalebar_length_label.setText("—")
        else:
            self._update_scalebar()

    def _hide_scalebar(self):
        for w in (self._scalebar_bar_widget, self._scalebar_text_widget):
            if w is not None:
                try:
                    w.hide()
                except Exception:
                    pass

    def _ensure_scalebar_widgets(self):
        if self._scalebar_bar_widget is not None:
            return
        parent = getattr(self, 'canvas_widget', None)
        if parent is None:
            return
        self._scalebar_bar_widget = QLabel(parent)
        self._scalebar_bar_widget.setStyleSheet(
            "background-color: white; border: 1px solid black;"
        )
        self._scalebar_bar_widget.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._scalebar_text_widget = QLabel(parent)
        self._scalebar_text_widget.setStyleSheet(
            "color: white; background-color: rgba(0,0,0,170); "
            "padding: 1px 5px; font-size: 10pt; font-weight: bold; "
            "border: 1px solid black;"
        )
        self._scalebar_text_widget.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._scalebar_text_widget.setAlignment(Qt.AlignCenter)
        self._scalebar_bar_widget.raise_()
        self._scalebar_text_widget.raise_()

    def _update_scalebar(self, *_args):
        """Pick a round length that covers ~15% of the visible width in µm
        and draw a Qt-overlay bar at the lower-right of the canvas widget.
        Overlay approach rather than OpenGL visuals because several VisPy
        driver combinations silently drop custom visuals."""
        if not getattr(self, '_scalebar_enabled', True):
            self._hide_scalebar()
            return
        if getattr(self, '_current_img', None) is None:
            self._hide_scalebar()
            return
        binning = self._scalebar_binning()
        px_size = float(getattr(self, '_scalebar_px_size_um', 0) or 0) * binning
        if px_size <= 0:
            self._hide_scalebar()
            self.scalebar_length_label.setText("—")
            return
        parent = getattr(self, 'canvas_widget', None)
        if parent is None:
            return

        # How many screen pixels does one DATA pixel currently occupy?
        # Image fits the view with aspect=1 lock, so computing from height
        # (which actually fills the viewport) is more reliable than width.
        img_h, img_w = self._current_img.shape[:2]
        canvas_w = parent.width()
        canvas_h = parent.height()
        if canvas_w <= 0 or canvas_h <= 0 or img_h <= 0 or img_w <= 0:
            return

        if VISPY_AVAILABLE and hasattr(self, 'view'):
            rect = self.view.camera.rect
            data_w = float(rect.width) if rect.width > 0 else float(img_w)
            data_h = float(rect.height) if rect.height > 0 else float(img_h)
        elif hasattr(self, '_pg_view_box'):
            (xmin, xmax), (ymin, ymax) = self._pg_view_box.viewRange()
            data_w = max(1e-9, xmax - xmin)
            data_h = max(1e-9, ymax - ymin)
        else:
            data_w = float(img_w)
            data_h = float(img_h)

        # aspect=1 → whichever axis is the limiting dimension decides the
        # on-screen scale. Use min so the bar reflects the true px/µm ratio.
        screen_per_data = min(canvas_w / data_w, canvas_h / data_h)
        if screen_per_data <= 0:
            self._hide_scalebar()
            return
        um_per_screen_px = px_size / screen_per_data
        if um_per_screen_px <= 0:
            self._hide_scalebar()
            return

        # Target ~15 % of the canvas width in µm, snap to a nice round value.
        bar_um = self._nice_round(canvas_w * 0.15 * um_per_screen_px)
        bar_screen_w = max(20, int(round(bar_um / um_per_screen_px)))
        bar_screen_h = 6

        self._ensure_scalebar_widgets()
        if self._scalebar_bar_widget is None:
            return

        if bar_um >= 1000:
            text = f"{bar_um / 1000:g} mm"
        elif bar_um >= 1:
            text = f"{bar_um:g} µm"
        else:
            text = f"{bar_um * 1000:g} nm"
        self._scalebar_text_widget.setText(text)
        self._scalebar_text_widget.adjustSize()

        margin = 10
        bar_w = min(bar_screen_w, canvas_w - 2 * margin)
        bar_x = canvas_w - margin - bar_w
        bar_y = canvas_h - margin - bar_screen_h
        self._scalebar_bar_widget.setFixedSize(bar_w, bar_screen_h)
        self._scalebar_bar_widget.move(bar_x, bar_y)

        text_w = self._scalebar_text_widget.width()
        text_h = self._scalebar_text_widget.height()
        text_x = canvas_w - margin - max(text_w, bar_w) + (max(text_w, bar_w) - text_w) // 2
        text_y = bar_y - text_h - 2
        self._scalebar_text_widget.move(max(margin, text_x), max(margin, text_y))

        self._scalebar_bar_widget.show()
        self._scalebar_text_widget.show()
        self._scalebar_bar_widget.raise_()
        self._scalebar_text_widget.raise_()
        self.scalebar_length_label.setText(text + (f" (bin {binning})" if binning > 1 else ""))

    def update_raw_slice(self):
        idx = self.slice_slider.value()
        self._remember_view()
        if 0 <= idx < self.raw_files_num:
            self.show_image(img_path=idx, flag="raw")
        self.filename_label.setText("")
        

    def update_try_slice(self):
        idx = self.slice_slider.value()
        self._remember_view()
        if 0 <= idx < len(self.preview_files):
            path = self.preview_files[idx]
            self.show_image(path, flag=None)
            self.filename_label.setText(os.path.basename(path))

    def update_full_slice(self):
        idx = self.slice_slider.value()
        self._remember_view()
        if not (0 <= idx < len(self.full_files)):
            return
        entry = self.full_files[idx]
        if self.full_h5 is not None:
            # H5 mode: entry is a slice index.
            self.show_image(int(entry), flag="full_h5")
            self.filename_label.setText(
                f"{os.path.basename(self.full_h5_path)} [slice {entry}]"
            )
        else:
            self.show_image(entry, flag=None)
            self.filename_label.setText(os.path.basename(entry))
        

    def _safe_open_image(self, path, flag=None, retries=3):
        # flag values: None → TIFF path, "raw" → projection index into raw H5,
        # "full_h5" → slice index into the open full-recon H5.
        # Returns the array on success, or None if every attempt failed
        # (e.g. H5 volume being actively written by tomocupy, missing part
        # files, corrupt header). Callers must handle None.
        last_exc = None
        for _ in range(retries):
            try:
                if flag == "raw":
                    return self._raw_h5['/exchange/data'][path, :, :]
                if flag == "full_h5":
                    img = self.full_h5['/exchange/data'][int(path), :, :]
                    # float16 volumes (tomograd's default output dtype): compute
                    # contrast in float32
                    return img.astype(np.float32) if img.dtype == np.float16 else img
                with Image.open(path) as im:
                    return np.array(im)
            except (OSError, KeyError, ValueError) as exc:
                last_exc = exc
                QApplication.processEvents()
        self.log_output.append(
            f'<span style="color:orange;">Could not read image '
            f'({flag or "tiff"}, {path!r}): {last_exc}. '
            f'File may still be under reconstruction.</span>'
        )
        return None

    def show_image(self, img_path, flag=None):
        # flag: None → TIFF path; "raw" → raw projection index (dark/flat
        # corrected inline); "full_h5" → slice index into self.full_h5.
        if flag == "raw":
            try:
                img = self._raw_h5['/exchange/data'][img_path, :, :]
                img = (img - self.dark) / (self.flat - self.dark)
            except (OSError, KeyError, ValueError) as exc:
                self._blank_viewer()
                self.log_output.append(
                    f'<span style="color:orange;">Could not read raw '
                    f'projection {img_path}: {exc}</span>'
                )
                return
        elif flag == "full_h5":
            img = self._safe_open_image(img_path, flag="full_h5")
        else:
            img = self._safe_open_image(img_path)
            if img is not None and img.ndim == 3:
                img = img[..., 0]
        if img is None:
            # _safe_open_image already logged; just make sure the viewer
            # isn't left showing a stale frame from another file.
            self._blank_viewer()
            return
        if getattr(self, "_crop_review", None) is not None:
            self._crop_exit(blank=False)   # another image replaces the crop view
        self._display_array(img, img_path)

    def _display_array(self, img, img_path=None):
        """Put a 2-D array on the viewer (contrast, colormap, zoom kept as
        for any other image). Used by show_image and the crop review."""
        h, w = img.shape
        self._current_img = img
        self._current_img_path = img_path
        self._clear_roi()

        if self.vmin is not None:
            vmin = self.vmin
        else:
            vmin = float(round(np.percentile(img, 1), 5))
            self.vmin = vmin
            self.min_input.setText(str(vmin))
        if self.vmax is not None:
            vmax = self.vmax
        else:
            vmax = float(round(np.percentile(img, 99), 5))
            self.vmax = vmax
            self.max_input.setText(str(vmax))
        if not VISPY_AVAILABLE:
            # --- PyQtGraph path ---
            self._pg_image_item.setImage(img, autoLevels=False)
            self._pg_image_item.setLevels([vmin, vmax])
            try:
                lut = (_mpl.colormaps[self.current_cmap](np.linspace(0, 1, 256)) * 255).astype(np.uint8)
                self._pg_image_item.setLookupTable(lut[:, :3])
            except Exception:
                pass
            self._last_image_shape = (h, w)
            self._update_scalebar()
            return

        # --- VisPy path ---
        self.image_visual.set_data(img)
        self.image_visual.clim = (vmin, vmax)
        self.image_visual.cmap = self.current_cmap

        # Adapt canvas background to current theme
        current_theme = self.theme_manager.get_current_theme()
        bg_color = 'black' if current_theme == 'dark' else 'white'
        self.canvas.bgcolor = bg_color

        # Handle zoom with camera rect
        if (self._last_image_shape == (h, w) and
            self._last_camera_rect is not None):
            self.view.camera.rect = self._last_camera_rect
        else:
            self.view.camera.rect = (0, 0, w, h)

        self._last_camera_rect = self.view.camera.rect
        self._last_image_shape = (h, w)

        self.canvas.update()
        # Draw after the camera rect has settled so the bar sits in the
        # right corner for the current zoom level.
        self._update_scalebar()



    def _remember_view(self):
        """Record current view so the next image keeps the same zoom/pan."""
        try:
            if hasattr(self, 'view'):
                self._last_camera_rect = self.view.camera.rect
                if self._current_img is not None:
                    self._last_image_shape = self._current_img.shape
        except Exception:
            pass

    def _reset_view_state(self):
        """Forget any prior zoom/pan and contrast so the next image shows fresh."""
        self._last_camera_rect = None
        self._last_image_shape = None
        self.vmin = None
        self.vmax = None
        self.min_input.clear()
        self.max_input.clear()
        if not VISPY_AVAILABLE and hasattr(self, '_pg_view_box'):
            self._pg_view_box.enableAutoRange()

    # ===== TOMOLOG METHODS =====
    def get_note_value(self):
        note = self.note_input.text().strip()
        return f'"{note}"' if note else None

    def _tomolog_beamline(self, h5_path):
        """tomolog --beamline for one scan: the dropdown value, or with
        'auto' the beamline recorded in the scan's metadata (32-id when it
        can't be read — the beamline this GUI is used at)."""
        choice = self.beamline_box.currentText()
        if choice != "auto":
            return choice
        try:
            with h5py.File(h5_path, "r", locking=False) as f:
                raw = f["/measurement/instrument/source/beamline"][()]
            raw = raw[0] if np.ndim(raw) else raw
            name = (raw.decode(errors="ignore") if isinstance(raw, bytes) else str(raw)).strip().lower()
        except (OSError, KeyError, IndexError, ValueError):
            return "32-id"
        return name if name in ("2-bm", "7-bm", "32-id") else "32-id"

    def _tomolog_save_format(self):
        """Collapse the Data tab's --save-format value (h5 | h5links |
        h5sino | tiff | zarr) into tomolog's {tiff, h5} enum so tomolog reads
        the right recon files. Without this tomolog defaults to tiff and
        can't find h5-mode reconstructions. An unticked row means tomocupy
        used its own default, which is h5."""
        try:
            _kind, w, cb, _default = self.data_widgets['--save-format']
            if cb is not None and not cb.isChecked():
                return 'h5'
            val = w.currentText() if hasattr(w, 'currentText') else str(w.text())
        except (AttributeError, KeyError, TypeError):
            val = 'h5'
        return 'tiff' if val.strip().lower() == 'tiff' else 'h5'

    def help_tomolog(self):
        """Run the CLI `tomolog run -h` and show output in the GUI log."""
        name = "tomolog-help"
        self.log_output.append(f"\U0001f4d6[{name}] tomolog run -h")

        p = QProcess(self)
        p.setProcessChannelMode(QProcess.SeparateChannels)

        p.readyReadStandardOutput.connect(
            lambda: self.log_output.append(
                bytes(p.readAllStandardOutput()).decode(errors="ignore")
            )
        )
        p.readyReadStandardError.connect(
            lambda: self.log_output.append(
                bytes(p.readAllStandardError()).decode(errors="ignore")
            )
        )

        def _done(code, _status):
            try:
                self.process[:] = [(pp, nn) for (pp, nn) in self.process if pp is not p]
            except Exception:
                pass
            self.log_output.append(f"[{name}] done." if code == 0
                                else f"[{name}] failed with code {code}.")

        p.finished.connect(_done)
        p.errorOccurred.connect(
            lambda _err: self.log_output.append(f"[{name}] {p.errorString()}")
        )

        if not isinstance(self.process, list):
            self.process = []
        self.process.append((p, name))

        p.start("tomolog", ["run", "-h"])

    def run_tomolog(self):
        cloud = self.cloud_box.currentText()
        url = self.url_input.text().strip()
        x = self.x_input.text().strip()
        y = self.y_input.text().strip()
        z = self.z_input.text().strip()
        scan_number = self.scan_input.text().strip()
        data_folder = self.data_path.text().strip()
        vmin = self.min_input.text().strip()
        vmax = self.max_input.text().strip()

        if not data_folder:
          self.log_output.append(f'<span style="color:red;">[ERROR] Data folder not set</span>')
          return

        flist = []
        if not scan_number:
            # Use selected (checked) files from the table; fall back to highlighted row
            for file_info in self.batch_file_main_list:
                if file_info['checkbox'].isChecked():
                    fp = (file_info.get('path')
                            or file_info.get('file')
                            or (os.path.join(data_folder, file_info['filename'])
                                if file_info.get('filename') else None))
                    if fp:
                        flist.append(fp)
            if not flist and self.highlight_scan:
                flist.append(self.highlight_scan)
            if not flist:
              self.log_output.append('<span style="color:red;">[ERROR] No files selected in table</span>')
              return
        else:
            numbers = set()
            sns = scan_number.split(",")
            for sn in sns:
                if "-" in sn:
                    try:
                        start, end = map(int, sn.split("-"))
                        numbers.update(range(start, end+1))
                    except ValueError:
                      self.log_output.append(f'<span style="color:red;">[ERROR] Invalid range: {sn}</span>')
                else:
                    try:
                        numbers.add(int(sn))
                    except ValueError:
                      self.log_output.append(f'<span style="color:red;">[ERROR] Invalid scan number: {sn}</span>')
            for n in numbers:
                fn = os.path.join(data_folder, f"*{n:04d}.h5")
                try:
                    filename = glob.glob(fn)[0]
                except IndexError:
                  self.log_output.append(f'<span style="color:red;">Scan {n:04d} not exist, stop</span>')
                  break
                flist.append(filename)
        
        note_value = self.get_note_value()
        auto_contrast = (vmin == "" and vmax == "")
        if auto_contrast:
            self.log_output.append(
              '<span>min/max blank — per-file 5–95% '
                'percentile contrast will be computed from each reconstruction.</span>'
            )
        for input_fn in flist:
            cmd = [
                "tomolog", "run",
                "--beamline", self._tomolog_beamline(input_fn),
                "--file-name", input_fn,
                "--cloud", cloud,
                "--presentation-url", url,
                "--idx", x,
                "--idy", y,
                "--idz", z,
                "--note", note_value,
                "--save-format", self._tomolog_save_format(),
            ]
            if auto_contrast:
                avmin, avmax = self._auto_contrast_for_file(input_fn)
                if avmin is not None and avmax is not None:
                    cmd.extend(["--min", avmin, "--max", avmax])
                    self.log_output.append(
                      f'<span> auto contrast {os.path.basename(input_fn)}: '
                        f'min={avmin}, max={avmax}</span>'
                    )
                else:
                    self.log_output.append(
                      f'<span style="color:orange;">no reconstruction TIFFs for '
                        f'{os.path.basename(input_fn)} — tomolog will use its own default contrast.</span>'
                    )
            else:
                if vmin != "":
                    cmd.extend(["--min", vmin])
                if vmax != "":
                    cmd.extend(["--max", vmax])
            extra_params = self.extra_params_input.text().strip()
            if extra_params:
                cmd.extend(extra_params.split())
            
            QApplication.processEvents()
            code = self.run_command_live(cmd, proj_file=input_fn, job_label="tomolog", wait=True, cuda_devices=None)
            if code == 0:
              self.log_output.append(f'<span style="color:green;">Done tomolog {input_fn}</span>')
            else:
              self.log_output.append(f'<span style="color:red;">Tomolog {input_fn} failed</span>')

    # ===== BATCH PROCESSING METHODS =====
    # def _run_reconstruction_on_machine(self, file_path, recon_type='try'):
    #    """
    #     Run reconstruction on selected machine (local or remote)

    #     Args:
    #         file_path: Path to the .h5 file
    #        recon_type: 'try' or 'full'

    #     Returns:
    #         Exit code (0 for success)
    #    """
    #     machine = self.batch_machine_box.currentText()

    #     # Get reconstruction parameters from Main tab
    #     recon_way = self.recon_way_box.currentText()

    #     # Get COR value EXCLUSIVELY from the batch table for this file
    #     filename = os.path.basename(file_path)
    #     cor_val = None
    #     for file_info in self.batch_file_list:
    #        if file_info['filename'] == filename:
    #            cor_val = file_info['cor_input'].text().strip()
    #             break

    #     # Batch tab ALWAYS uses manual COR with the value from the batch table
    #     # Validate COR input - batch tab requires COR to be set in table
    #     if not cor_val:
    #       self.log_output.append(f'<span style="color:red;">No COR value in batch table for {filename}</span>')
    #         return -1

    #     try:
    #         cor = float(cor_val)
    #        self.log_output.append(f'Using COR value from batch table: {cor_val} for {filename}')
    #     except ValueError:
    #       self.log_output.append(f'<span style="color:red;">Invalid COR value "{cor_val}" for {filename}</span>')
    #         return -1

    #    gpu = self.cuda_box_try.currentText().strip() if recon_type == 'try' else self.cuda_box_full.currentText().strip()

    #     # Build command
    #     # Batch tab ALWAYS uses manual COR with the value from the batch table
    #     if self.use_conf_box.isChecked():
    #        config_editor = self.config_editor_try if recon_type == 'try' else self.config_editor_full
    #         config_text = config_editor.toPlainText()
    #         if not config_text.strip():
    #           self.log_output.append(f'<span style="color:red;">No config text</span>')
    #             return -1

    #        temp_conf = os.path.join(self.data_path.text(), f"temp_{recon_type}.conf")
    #        with open(temp_conf, "w") as f:
    #             f.write(config_text)

    #        cmd = ["tomocupy", str(recon_way),
    #               "--reconstruction-type", recon_type,
    #               "--config", temp_conf,
    #               "--file-name", file_path,
    #               "--rotation-axis-auto", "manual",
    #               "--rotation-axis", str(cor)]
    #     else:
    #        cmd = ["tomocupy", str(recon_way),
    #               "--reconstruction-type", recon_type,
    #               "--file-name", file_path,
    #               "--rotation-axis-auto", "manual",
    #               "--rotation-axis", str(cor)]

    #     # Wrap command for remote execution if needed
    #     cmd = self._get_batch_machine_command(cmd, machine)

    #     # Log the machine being used
    #    if machine != "Local":
    #        self.log_output.append(f'🖥️ Running on {machine}: {os.path.basename(file_path)}')

    #     # Execute command
    #     code = self.run_command_live(cmd, proj_file=file_path,
    #                                 job_label=f"{recon_type}-{machine}",
    #                                 wait=True, cuda_devices=gpu if machine == "Local" else None)

    #     return code

    def _format_file_size(self, size_bytes):
        """Format file size in human-readable format"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} PB"

    def _batch_checkbox_clicked(self, row, checked):
        """
        Handle checkbox clicks with shift-click support for range selection
        If shift is held, select all rows between last click and current click
        """
        from PyQt5.QtWidgets import QApplication

        modifiers = QApplication.keyboardModifiers()
        from PyQt5.QtCore import Qt

        if modifiers == Qt.ShiftModifier and self.batch_last_clicked_row is not None:
            # Shift-click: check every row between the previously-clicked row
            # and this one, EXCEPT files flagged as auto-skipped (small size).
            # Those stay unchecked so a range select doesn't silently re-enable
            # aborted scans.
            start_row = min(self.batch_last_clicked_row, row)
            end_row = max(self.batch_last_clicked_row, row)

            n_skipped_small = 0
            for r in range(start_row, end_row + 1):
                for file_info in self.batch_file_main_list:
                    if file_info['row'] != r:
                        continue
                    if file_info.get('skipped_small'):
                        n_skipped_small += 1
                        break
                    file_info['checkbox'].setChecked(True)
                    break

            n = end_row - start_row + 1
            self.log_output.append(
              f'<span style="color:green;">Selected rows {start_row}–{end_row} '
                f'({n} files)</span>'
            )
            if n_skipped_small:
                self.log_output.append(
                  f'<span> ({n_skipped_small} small-file '
                    f'row(s) kept unchecked)</span>'
                )

        # Update last clicked row
        self.batch_last_clicked_row = row

    def _update_row_color(self, file_info):
        """Update the row color based on current reconstruction status"""
        try:
            # Check reconstruction status
            data_folder = self.data_path.text().strip()
            filename = file_info['filename']
            proj_name = os.path.splitext(filename)[0]
            try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)

            has_try = os.path.isdir(try_dir) and len(glob.glob(os.path.join(try_dir, "*.tiff"))) > 0
            has_full = self._resolve_full_recon(data_folder, proj_name)['kind'] is not None

            # Determine new color
            if has_full:
                row_color = "green"
            elif has_try:
                row_color = "orange"
            else:
                row_color = "red"

            # Update the checkbox widget border color
            if 'checkbox' in file_info:
                checkbox = file_info['checkbox']
                checkbox_widget = checkbox.parentWidget()
                if checkbox_widget:
                    checkbox_widget.setStyleSheet(f"QWidget {{ border-left: 6px solid {row_color}; }}")

            # Update stored status
            file_info['recon_status'] = row_color

        except Exception as e:
            # Silently ignore errors (widget might be deleted)
            pass

    # def _refresh_batch_file_list(self):
    #    """Refresh the file list in the batch processing tab"""
    #     folder = self.data_path.text()
    #     if not folder or not os.path.isdir(folder):
    #        QMessageBox.warning(self, "Warning", "Please select a valid data folder first.")
    #         return

    #     # Warn if queue is running
    #     if self.batch_running:
    #         reply = QMessageBox.question(
    #            self, 'Queue Running',
    #            f'A batch queue is currently running ({len(self.batch_running_jobs)} jobs active, {len(self.batch_job_queue)} queued).\n\n'
    #            f'Refreshing will delete the table widgets but jobs will continue running in the background.\n\n'
    #            f'Continue with refresh?',
    #             QMessageBox.Yes | QMessageBox.No, QMessageBox.No
    #         )
    #         if reply == QMessageBox.No:
    #             return
    #       self.log_output.append(f'<span style="color:orange;"> Refreshed file list while queue was running - status updates may be lost</span>')

    #     # Get all .h5 files
    #    h5_files = sorted(glob.glob(os.path.join(folder, "*.h5")), key=os.path.getmtime, reverse=True)

    #     # Save current COR values before clearing (to preserve user input)
    #     cor_values = {}
    #     for file_info in self.batch_file_list:
    #         try:
    #            filename = file_info['filename']
    #            cor_val = file_info['cor_input'].text().strip()
    #             if cor_val:
    #                 cor_values[filename] = cor_val
    #         except (KeyError, RuntimeError):
    #             # Widget may have been deleted
    #             pass

    #     # Clear existing table - disable sorting first to avoid issues
    #     self.batch_file_table.setSortingEnabled(False)
    #     self.batch_file_table.setRowCount(0)
    #     self.batch_file_list = []
    #     # Reset last clicked row to avoid stale row references
    #     self.batch_last_clicked_row = None

    #     # Populate table
    #     data_folder = self.data_path.text().strip()
    #     for file_path in h5_files:
    #         filename = os.path.basename(file_path)
    #         row = self.batch_file_table.rowCount()
    #         self.batch_file_table.insertRow(row)

    #         # Check reconstruction status
    #         proj_name = os.path.splitext(filename)[0]
    #        try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)
    #        full_dir = os.path.join(self._recon_folder(data_folder), f"{proj_name}_rec")

    #        has_try = os.path.isdir(try_dir) and len(glob.glob(os.path.join(try_dir, "*.tiff"))) > 0
    #        has_full = os.path.isdir(full_dir) and len(glob.glob(os.path.join(full_dir, "*.tiff"))) > 0

    #         # Determine row color based on reconstruction status
    #         if has_full:
    #            row_color = "green"  # Full reconstruction exists
    #         elif has_try:
    #            row_color = "orange"  # Only try reconstruction exists
    #         else:
    #            row_color = "red"  # No reconstruction

    #         # Store file info
    #         file_info = {
    #            'path': file_path,
    #            'filename': filename,
    #            'status': 'Ready',
    #            'row': row,
    #            'recon_status': row_color
    #         }
    #         self.batch_file_list.append(file_info)

    #         # Checkbox for selection with shift-click support
    #         checkbox = QCheckBox()
    #         checkbox.clicked.connect(lambda checked, r=row: self._batch_checkbox_clicked(r, checked))
    #         checkbox_widget = QWidget()
    #         checkbox_layout = QHBoxLayout(checkbox_widget)
    #         checkbox_layout.addWidget(checkbox)
    #         checkbox_layout.setAlignment(Qt.AlignCenter)
    #         checkbox_layout.setContentsMargins(0, 0, 0, 0)
    #         self.batch_file_table.setCellWidget(row, 0, checkbox_widget)
    #        file_info['checkbox'] = checkbox

    #         # Filename - show full name and set tooltip with full path
    #         filename_item = QTableWidgetItem(filename)
    #        filename_item.setToolTip(f"{filename}\n\nFull path:\n{file_path}")
    #         self.batch_file_table.setItem(row, 1, filename_item)

    #         # File size
    #         try:
    #             file_size = os.path.getsize(file_path)
    #             size_str = self._format_file_size(file_size)
    #             size_item = QTableWidgetItem(size_str)
    #             size_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    #             # Store numeric value for proper sorting
    #             size_item.setData(Qt.UserRole, file_size)
    #             self.batch_file_table.setItem(row, 2, size_item)
    #         except Exception as e:
    #            self.batch_file_table.setItem(row, 2, QTableWidgetItem("N/A"))

    #         # COR value (editable)
    #         cor_input = QLineEdit()
    #        cor_input.setPlaceholderText("COR value")
    #         cor_input.setAlignment(Qt.AlignCenter)
    #         cor_input.setFixedWidth(80)
    #         # Restore previous COR value if it exists
    #         if filename in cor_values:
    #             cor_input.setText(cor_values[filename])
    #         self.batch_file_table.setCellWidget(row, 3, cor_input)
    #        file_info['cor_input'] = cor_input

    #         # Status
    #        status_item = QTableWidgetItem('Ready')
    #         self.batch_file_table.setItem(row, 4, status_item)
    #        file_info['status_item'] = status_item

    #         # View Data button (original HDF5 data)
    #        view_data_btn = QPushButton("View Data")
    #         view_data_btn.clicked.connect(lambda checked, fp=file_path: self._batch_view_data(fp))
    #         self.batch_file_table.setCellWidget(row, 5, view_data_btn)

    #         # View Try button
    #        view_try_btn = QPushButton("View Try")
    #         view_try_btn.clicked.connect(lambda checked, fp=file_path: self._batch_view_try(fp))
    #         self.batch_file_table.setCellWidget(row, 6, view_try_btn)

    #         # View Full button
    #        view_full_btn = QPushButton("View Full")
    #         view_full_btn.clicked.connect(lambda checked, fp=file_path: self._batch_view_full(fp))
    #         self.batch_file_table.setCellWidget(row, 7, view_full_btn)

    #         # Actions button
    #         actions_widget = QWidget()
    #         actions_layout = QHBoxLayout(actions_widget)
    #         actions_layout.setContentsMargins(2, 2, 2, 2)
    #         actions_layout.setSpacing(2)

    #        try_btn = QPushButton("Try")
    #         try_btn.setFixedWidth(50)
    #         try_btn.clicked.connect(lambda checked, fp=file_path: self._batch_run_try_single(fp))
    #         actions_layout.addWidget(try_btn)

    #        full_btn = QPushButton("Full")
    #         full_btn.setFixedWidth(50)
    #         full_btn.clicked.connect(lambda checked, fp=file_path: self._batch_run_full_single(fp))
    #         actions_layout.addWidget(full_btn)

    #         self.batch_file_table.setCellWidget(row, 8, actions_widget)

    #         # Apply colored left border indicator based on reconstruction status
    #         # Create a colored indicator in the checkbox column
    #        checkbox_widget.setStyleSheet(f"QWidget {{ border-left: 6px solid {row_color}; }}")

    #     # Re-enable sorting after populating the table
    #     self.batch_file_table.setSortingEnabled(True)

    #    self.batch_status_label.setText(f"Loaded {len(h5_files)} files")

    #     # Try to auto-load COR values from CSV if no values were preserved from previous refresh
    #    # Only auto-load if we don't already have COR values
    #     if not cor_values:
    #         self._batch_load_cor_csv(silent=True)
    #     else:
    #         # Count how many COR values were restored
    #         restored_count = len(cor_values)
    #        self.batch_status_label.setText(f"Loaded {len(h5_files)} files ({restored_count} with COR values)")

    # def _batch_save_cor_csv(self):
    #    """Save COR values to CSV file in the data directory"""
    #     folder = self.data_path.text()
    #     if not folder or not os.path.isdir(folder):
    #        QMessageBox.warning(self, "Warning", "Please select a valid data folder first.")
    #         return

    #     if not self.batch_file_list:
    #        QMessageBox.warning(self, "Warning", "No files in the batch list.")
    #         return

    #    csv_path = os.path.join(folder, "batch_cor_values.csv")

    #     try:
    #         import csv
    #         saved_count = 0
    #         skipped_count = 0

    #         with open(csv_path, 'w', newline='') as csvfile:
    #             writer = csv.writer(csvfile)
    #            writer.writerow(['Filename', 'COR'])

    #             for file_info in self.batch_file_list:
    #                 try:
    #                    filename = file_info['filename']
    #                    cor_value = file_info['cor_input'].text().strip()
    #                     writer.writerow([filename, cor_value])
    #                     saved_count += 1
    #                 except (RuntimeError, KeyError):
    #                     # Widget was deleted (e.g., file was removed)
    #                     skipped_count += 1
    #                     continue

    #         if skipped_count > 0:
    #           self.log_output.append(f'<span style="color:orange;"> Saved {saved_count} COR values to {csv_path} ({skipped_count} skipped - widgets deleted)</span>')
    #            self.batch_status_label.setText(f"COR values saved ({skipped_count} files skipped)")
    #            QMessageBox.information(self, "Success", f"COR values saved to:\n{csv_path}\n\n{saved_count} saved, {skipped_count} skipped (deleted files)")
    #         else:
    #           self.log_output.append(f'<span style="color:green;">Saved {saved_count} COR values to {csv_path}</span>')
    #            self.batch_status_label.setText(f"COR values saved to batch_cor_values.csv")
    #            QMessageBox.information(self, "Success", f"COR values saved to:\n{csv_path}")

    #     except Exception as e:
    #       self.log_output.append(f'<span style="color:red;">Failed to save COR CSV: {e}</span>')
    #        QMessageBox.critical(self, "Error", f"Failed to save COR values:\n{e}")

    # def _batch_load_cor_csv(self, silent=False):
    #    """Load COR values from CSV file in the data directory"""
    #     folder = self.data_path.text()
    #     if not folder or not os.path.isdir(folder):
    #         if not silent:
    #            QMessageBox.warning(self, "Warning", "Please select a valid data folder first.")
    #         return

    #     if not self.batch_file_list:
    #         if not silent:
    #            QMessageBox.warning(self, "Warning", "No files in the batch list. Refresh the file list first.")
    #         return

    #    csv_path = os.path.join(folder, "batch_cor_values.csv")

    #     if not os.path.exists(csv_path):
    #         if not silent:
    #            QMessageBox.warning(self, "Warning", f"COR CSV file not found:\n{csv_path}")
    #         return

    #     try:
    #         import csv
    #         cor_dict = {}
    #        with open(csv_path, 'r') as csvfile:
    #             reader = csv.DictReader(csvfile)
    #             for row in reader:
    #                filename = row.get('Filename', '').strip()
    #                cor_value = row.get('COR', '').strip()
    #                 if filename:
    #                     cor_dict[filename] = cor_value

    #         # Apply COR values to the table
    #         loaded_count = 0
    #         skipped_count = 0
    #         for file_info in self.batch_file_list:
    #             try:
    #                filename = file_info['filename']
    #                 if filename in cor_dict:
    #                    file_info['cor_input'].setText(cor_dict[filename])
    #                     loaded_count += 1
    #             except (RuntimeError, KeyError):
    #                 # Widget was deleted (e.g., file was removed)
    #                 skipped_count += 1
    #                 continue

    #         if not silent:
    #             if skipped_count > 0:
    #               self.log_output.append(f'<span style="color:orange;"> Loaded {loaded_count} COR values from {csv_path} ({skipped_count} skipped - widgets deleted)</span>')
    #                self.batch_status_label.setText(f"Loaded {loaded_count} COR values ({skipped_count} skipped)")
    #                QMessageBox.information(self, "Success", f"Loaded {loaded_count} COR values from:\n{csv_path}\n\n{skipped_count} files skipped (deleted widgets)")
    #             else:
    #               self.log_output.append(f'<span style="color:green;">Loaded COR values from {csv_path}</span>')
    #                self.batch_status_label.setText(f"Loaded {loaded_count} COR values from CSV")
    #                QMessageBox.information(self, "Success", f"Loaded {loaded_count} COR values from:\n{csv_path}")
    #         else:
    #            self.batch_status_label.setText(f"Loaded {len(self.batch_file_list)} files ({loaded_count} with COR values)")

    #     except Exception as e:
    #         if not silent:
    #           self.log_output.append(f'<span style="color:red;">Failed to load COR CSV: {e}</span>')
    #            QMessageBox.critical(self, "Error", f"Failed to load COR values:\n{e}")


    # def _batch_remove_selected(self):
    #    """Physically delete selected files from the filesystem"""
    #    files_to_remove = [f for f in self.batch_file_list if f['checkbox'].isChecked()]

    #     if not files_to_remove:
    #        QMessageBox.warning(self, "Warning", "No files selected.")
    #         return

    #     # Confirm deletion
    #     reply = QMessageBox.question(
    #        self, 'Confirm File Deletion',
    #        f'Are you sure you want to PERMANENTLY DELETE {len(files_to_remove)} file(s) from disk?\n\nThis action cannot be undone!',
    #         QMessageBox.Yes | QMessageBox.No, QMessageBox.No
    #     )

    #     if reply == QMessageBox.No:
    #         return

    #     # Delete files from disk
    #     deleted_count = 0
    #     failed_files = []
    #     rows_to_remove = []

    #     for file_info in files_to_remove:
    #         try:
    #            os.remove(file_info['path'])
    #            rows_to_remove.append(file_info['row'])
    #             deleted_count += 1
    #           self.log_output.append(f'<span style="color:green;">Deleted: {file_info["filename"]}</span>')
    #         except Exception as e:
    #            failed_files.append(file_info['filename'])
    #           self.log_output.append(f'<span style="color:red;">Failed to delete {file_info["filename"]}: {e}</span>')

    #     # Remove rows from table
    #     for row in sorted(rows_to_remove, reverse=True):
    #         self.batch_file_table.removeRow(row)

    #     # Update file list and row indices
    #    self.batch_file_list = [f for f in self.batch_file_list if f['row'] not in rows_to_remove]
    #     for i, file_info in enumerate(self.batch_file_list):
    #        file_info['row'] = i

    #     # Update status
    #     if failed_files:
    #        self.batch_status_label.setText(f"Deleted {deleted_count} files, {len(failed_files)} failed")
    #     else:
    #        self.batch_status_label.setText(f"Successfully deleted {deleted_count} files")

    #     # Refresh the main file dropdown
    #     self.refresh_h5_files()

    def _batch_view_data(self, file_path):
        """Open HDF5 viewer to view original data"""
        if not os.path.exists(file_path):
            QMessageBox.warning(self, "File Not Found", f"File does not exist:\n{file_path}")
            return

        try:
            # Create and show the HDF5 viewer dialog
            viewer = HDF5ImageDividerDialog(file_path=file_path, parent=self)
            viewer.show()
            self.log_output.append(f'<span style="color:green;">Opened HDF5 viewer for: {os.path.basename(file_path)}</span>')
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to open HDF5 viewer:\n{str(e)}")
            self.log_output.append(f'<span style="color:red;">Failed to open HDF5 viewer: {str(e)}</span>')

    def _batch_view_selected_data(self):
        """Open HDF5 viewer for the first selected file"""
        selected_files = []
        for file_info in self.batch_file_main_list:
            if file_info['checkbox'].isChecked():
                selected_files.append(file_info['path'])

        if not selected_files:
            QMessageBox.warning(self, "No Selection", "Please select at least one file to view.")
            self.log_output.append('<span style="color:orange;"> No files selected for viewing</span>')
            return

        # Open viewer for the first selected file
        first_file = selected_files[0]
        self._batch_view_data(first_file)

        if len(selected_files) > 1:
            self.log_output.append(f'<span style="color:blue;"> {len(selected_files)} files selected, opened first: {os.path.basename(first_file)}</span>')

    def _delete_selected_files(self):
        """Delete selected HDF5 files from disk after user confirmation."""
        selected = []
        for file_info in self.batch_file_main_list:
            if file_info['checkbox'].isChecked():
                selected.append(file_info['path'])

        if not selected:
            self.log_output.append('<span style="color:orange;">No files selected for deletion</span>')
            return

        file_list = "\n".join(os.path.basename(f) for f in selected)
        reply = QMessageBox.warning(
            self, "Confirm Deletion",
            f"Are you sure you want to permanently delete {len(selected)} file(s)?\n\n{file_list}",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            self.log_output.append('Deletion cancelled.')
            return

        deleted = 0
        for f in selected:
            try:
                os.remove(f)
                deleted += 1
                self.log_output.append(f'️ Deleted {os.path.basename(f)}')
            except OSError as e:
              self.log_output.append(f'<span style="color:red;">Cannot delete {os.path.basename(f)}: {e}</span>')

        if deleted:
          self.log_output.append(f'<span style="color:green;">Deleted {deleted}/{len(selected)} files. Refreshing table...</span>')
          self.refresh_main_table()

    def _select_done_try(self):
        """Tick every row whose status cell says "Done try".

        file_info['status'] is historically inconsistent — the initial
        populate stored a QTableWidgetItem, but every status-update path
        since then has either a QTableWidgetItem OR a plain string. Read
        from the live table cell instead of trusting the dict, and guard
        against rows whose widgets have gone away (closed table, etc.).
        """
        found = False
        for file_info in self.batch_file_main_list:
            status = self._status_text_of(file_info)
            if status == "Done try":
                try:
                    file_info['checkbox'].setChecked(True)
                except (RuntimeError, KeyError, AttributeError):
                    continue
                found = True
        if not found:
            self.log_output.append("No file is in 'Done try' state")
        else:
            self.log_output.append("Selected all files in 'Done try' state")

    def _status_text_of(self, file_info):
        """Return the current status cell text for ``file_info`` as a str,
        or '' if we can't read it. Looks up the live QTableWidgetItem by
        row (authoritative) and falls back to whatever is cached in
        file_info['status'] (which may be a QTableWidgetItem or a plain
        string depending on which code path last wrote it)."""
        # Prefer the live table cell — it survives dict-side inconsistency.
        try:
            row = file_info.get('row')
            if row is not None:
                item = self.batch_file_main_table.item(int(row), 3)
                if item is not None:
                    return item.text().strip()
        except (RuntimeError, AttributeError, ValueError, TypeError):
            pass
        # Fallback: whatever is in the dict (may be a str or a QTableWidgetItem).
        raw = file_info.get('status')
        if raw is None:
            return ''
        if isinstance(raw, str):
            return raw.strip()
        try:
            return raw.text().strip()
        except (RuntimeError, AttributeError):
            return ''

    # def _batch_view_try(self, file_path):
    #    """View try reconstruction for a specific file"""
    #     # Set the file in the main dropdown
    #     index = self.proj_file_box.findData(file_path)
    #     if index >= 0:
    #         self.proj_file_box.setCurrentIndex(index)
    #     else:
    #         # File not in dropdown, refresh and try again
    #         self.refresh_h5_files()
    #         index = self.proj_file_box.findData(file_path)
    #         if index >= 0:
    #             self.proj_file_box.setCurrentIndex(index)

    #     # Call the existing view try method
    #     self.view_try_reconstruction()

    # def _batch_view_full(self, file_path):
    #    """View full reconstruction for a specific file"""
    #     # Set the file in the main dropdown
    #     index = self.proj_file_box.findData(file_path)
    #     if index >= 0:
    #         self.proj_file_box.setCurrentIndex(index)
    #     else:
    #         # File not in dropdown, refresh and try again
    #         self.refresh_h5_files()
    #         index = self.proj_file_box.findData(file_path)
    #         if index >= 0:
    #             self.proj_file_box.setCurrentIndex(index)

    #     # Call the existing view full method
    #     self.view_full_reconstruction()

    def _batch_run_try_single(self, file_path):
        """Run try reconstruction on a single file using the queue system"""
        # Find the file info in batch list
        file_info = None
        for f in self.batch_file_list:
            if f['path'] == file_path:
                file_info = f
                break

        if not file_info:
          self.log_output.append(f'<span style="color:red;">File not found in batch list</span>')
          return

        # Get COR value from batch table
        batch_cor = file_info['cor_input'].text().strip()
        if not batch_cor:
          self.log_output.append(f'<span style="color:red;">No COR value in batch table for {os.path.basename(file_path)}</span>')
          QMessageBox.warning(self, "Missing COR", f"Please enter a COR value in the batch table for:\n{os.path.basename(file_path)}")
          return

        # Use the queue system with 1 GPU (respects the GPU settings)
        machine = self.batch_machine_box.currentText()
        num_gpus = self.batch_gpus_per_machine.value()

        # Run through the queue system to prevent memory overflow
        self._run_batch_with_queue([file_info], recon_type='try', num_gpus=num_gpus, machine=machine)

    def _batch_run_full_single(self, file_path):
        """Run full reconstruction on a single file using the queue system"""
        # Find the file info in batch list
        file_info = None
        for f in self.batch_file_list:
            if f['path'] == file_path:
                file_info = f
                break

        if not file_info:
          self.log_output.append(f'<span style="color:red;">File not found in batch list</span>')
          return

        # Get COR value from batch table
        batch_cor = file_info['cor_input'].text().strip()
        if not batch_cor:
          self.log_output.append(f'<span style="color:red;">No COR value in batch table for {os.path.basename(file_path)}</span>')
          QMessageBox.warning(self, "Missing COR", f"Please enter a COR value in the batch table for:\n{os.path.basename(file_path)}")
          return

        # Use the queue system with configured GPUs (respects the GPU settings)
        machine = self.batch_machine_box.currentText()
        num_gpus = self.batch_gpus_per_machine.value()

        # Run through the queue system to prevent memory overflow
        self._run_batch_with_queue([file_info], recon_type='full', num_gpus=num_gpus, machine=machine)

    def _batch_run_try_selected(self):
        """Run try reconstruction on all selected files with GPU queue management"""
        selected_files = [f for f in self.batch_file_main_list
                            if f['checkbox'].isChecked() and not f.get('skipped_small')]
        self._persist_params_for_files([f.get('path') for f in selected_files])
        machine = self.batch_machine_box.currentText()

        if not selected_files:
            QMessageBox.warning(self, "Warning", "No files selected.")
            return

        num_gpus = self.batch_gpus_per_machine.value()
        print(f'this is num gpus {num_gpus} before start')
        machine_text = f" on {machine}" if machine != "Local" else ""

        reply = QMessageBox.question(
            self, 'Confirm Batch Try',
            f'Run try reconstruction on {len(selected_files)} selected files{machine_text}?\n'
            f'Using {num_gpus} GPU(s) in parallel.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )

        if reply == QMessageBox.No:
            return

        self._run_batch_with_queue(selected_files, recon_type='try', num_gpus=num_gpus, machine=machine)

    def _clear_selected_cors(self):
        """Clear the COR cell of every checked row, drop the value from
        self.cor_data, and persist the change to rot_cen.json."""
        selected = [f for f in self.batch_file_main_list if f['checkbox'].isChecked()]
        if not selected:
            QMessageBox.warning(self, "Warning", "No files selected.")
            return
        reply = QMessageBox.question(
            self, 'Clear CORs',
            f'Clear the COR value for {len(selected)} selected file(s)?\n'
            f'This updates the table and rot_cen.json.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        cleared = 0
        for fi in selected:
            # Prefer the live cellWidget in column 2 so we survive stale
            # file_info['cor_input'] references.
            row_found = -1
            base = os.path.basename(fi.get('filename', '') or '')
            for r in range(self.batch_file_main_table.rowCount()):
                item = self.batch_file_main_table.item(r, 1)
                if item and item.text() == base:
                    row_found = r
                    break
            w = (self.batch_file_main_table.cellWidget(row_found, 2)
                    if row_found >= 0 else None)
            w = w or fi.get('cor_input')
            if w is None:
                continue
            try:
                w.setText("")
                fi['cor_input'] = w
                cleared += 1
            except RuntimeError:
                continue
            # Drop from the authoritative COR map too.
            path = fi.get('path')
            if path and path in self.cor_data:
                del self.cor_data[path]

        data_folder = self.data_path.text().strip()
        if data_folder:
            self._save_cor_data(data_folder, self.cor_data)
        self.log_output.append(
          f'<span style="color:#b26a00;">🧽 Cleared COR on {cleared} '
            f'selected row(s) and persisted to rot_cen.json.</span>'
        )

    # ===== BLOCKED VIEWS =====

    def _blocked_views_json(self, data_folder):
        return os.path.join(data_folder, "blocked_views.json")

    def _load_blocked_views(self, data_folder):
        path = self._blocked_views_json(data_folder)
        if not os.path.exists(path):
            return {}
        try:
            with open(path) as fh:
                return {os.path.normpath(k): v for k, v in json.load(fh).items()}
        except (OSError, ValueError) as e:
            self.log_output.append(
              f'<span style="color:orange;">Could not load blocked_views.json: {e}</span>')
            return {}

    def _save_blocked_views(self):
        data_folder = self.data_path.text().strip()
        if not data_folder:
            return
        try:
            with open(self._blocked_views_json(data_folder), "w") as fh:
                json.dump(self._blocked_views, fh, indent=2)
        except OSError as e:
            self.log_output.append(
              f'<span style="color:orange;">Could not save blocked_views.json '
              f'({e}) — ranges apply for this session only.</span>')

    def _find_blocked_views(self):
        if self._blocked_worker is not None and self._blocked_worker.isRunning():
            return
        data_folder = self.data_path.text().strip()
        files = []
        for fi in self.batch_file_main_list:
            if fi['checkbox'].isChecked():
                fp = (fi.get('path') or fi.get('file')
                      or (os.path.join(data_folder, fi['filename'])
                          if fi.get('filename') else None))
                if fp:
                    files.append(fp)
        if not files and self.highlight_scan:
            files = [self.highlight_scan]
        if not files:
            QMessageBox.warning(self, "Warning", "No files selected.")
            return

        thr = self.blocked_thr.value()
        self.log_output.append(
          f'<span style="color:#00838f;">Scanning {len(files)} file(s) for blocked '
          f'views (sum &lt; {thr:g} × median)…</span>')
        self.blocked_btn.setEnabled(False)
        self._blocked_worker = BlockedViewsWorker(files, thr, self)
        self._blocked_worker.file_done.connect(self._on_blocked_views_done)
        self._blocked_worker.file_failed.connect(
            lambda p, msg: self.log_output.append(
              f'<span style="color:red;">Blocked views: {os.path.basename(p)} failed: {msg}</span>'))
        self._blocked_worker.finished.connect(self._on_blocked_views_finished)
        self._blocked_worker.start()

    def _on_blocked_views_done(self, path, result):
        key = os.path.normpath(path)
        base = os.path.basename(path)
        ranges = result["ranges"]
        if not ranges:
            self._blocked_views.pop(key, None)
            self.log_output.append(f'Blocked views: {base} — none found.')
            return
        if sum(end - st for st, end in ranges) >= np.pi * 0.999:
            self.log_output.append(
              f'<span style="color:red;">Blocked views: {base} — '
              f'{len(result["blocked"])}/{result["nproj"]} projections look blocked, '
              f'which covers the whole 180°; not applied (check the threshold).</span>')
            return
        value = format_blocked_views(ranges)
        self._blocked_views[key] = value
        self.log_output.append(
          f'<span style="color:#00838f;">Blocked views: {base} — '
          f'{len(result["blocked"])}/{result["nproj"]} projections excluded, '
          f'--blocked-views {value}</span>')
        if result["span"] > np.pi * 1.05:
            self.log_output.append(
              '<span>  note: tomocupy applies blocked ranges '
              'modulo 180°, so the opposite views (θ+180°) are excluded too.</span>')

    def _on_blocked_views_finished(self):
        self.blocked_btn.setEnabled(True)
        self._save_blocked_views()
        self._sync_blocked_views_widget(self.highlight_scan)

    # ----- Auto crop of full reconstructions -----
    def _auto_crop(self):
        if self._crop_worker is not None and self._crop_worker.isRunning():
            return
        if self._auto_crop_busy():
            QMessageBox.warning(self, "Auto Crop",
                                "Automatic crops are still running; try again when they finish.")
            return
        if self.batch_running or self._running_full_file:
            QMessageBox.warning(self, "Auto Crop",
                                "Wait for the running reconstructions to finish.")
            return
        data_folder = self.data_path.text().strip()
        projs = [fi.get('path') for fi in self.batch_file_main_list
                 if fi['checkbox'].isChecked() and fi.get('path')]
        if not projs and self.highlight_scan:
            projs = [self.highlight_scan]
        if not projs:
            QMessageBox.warning(self, "Auto Crop", "No files selected.")
            return
        jobs = []
        for proj in projs:
            info = self._resolve_full_recon(data_folder, os.path.splitext(os.path.basename(proj))[0])
            if info['kind'] == 'h5':
                jobs.append((proj, info['h5_path']))
            elif info['kind'] == 'tiff':
                jobs.append((proj, os.path.dirname(info['tiff_files'][0])))
            else:
                why = ("zarr is not supported" if info['kind'] == 'zarr'
                       else "no full reconstruction")
                self.log_output.append(
                    f'<span>Auto Crop: skipping '
                    f'{os.path.basename(proj)} ({why}).</span>')
        if not jobs:
            return
        self._crop_entries = []
        self.crop_btn.setEnabled(False)
        self.log_output.append(
            f'<span style="color:#2e7d32;">Auto Crop: analysing {len(jobs)} '
            f'reconstruction(s)…</span>')
        w = CropWorker("detect", jobs, self)
        w.detected.connect(lambda p, r, smp: self._crop_entries.append(
            {"proj": p, "recon": r, "sample": smp}))
        w.failed.connect(self._on_crop_failed)
        w.finished.connect(self._on_crop_detect_finished)
        self._crop_worker = w
        w.start()

    # ----- automatic crop after each Full (Auto crop box) -----
    def _auto_crop_busy(self):
        w = self._auto_crop_worker
        return bool(self._auto_crop_pending) or (w is not None and w.isRunning())

    def _queue_auto_crop(self, proj):
        """With *Auto crop* ticked, crop ``proj``'s new full reconstruction
        in the background (one at a time, no review)."""
        box = getattr(self, "auto_crop_box", None)
        if box is None or not box.isChecked() or not proj:
            return
        pn = os.path.splitext(os.path.basename(proj))[0]
        info = self._resolve_full_recon(self.data_path.text().strip(), pn)
        if info['kind'] == 'h5':
            recon = info['h5_path']
        elif info['kind'] == 'tiff':
            recon = os.path.dirname(info['tiff_files'][0])
        else:
            why = "zarr is not supported" if info['kind'] == 'zarr' else "no full reconstruction found"
            self.log_output.append(
                f'<span>Auto crop: {os.path.basename(proj)}: {why}</span>')
            return
        if self._crop_review is not None and any(
                os.path.normpath(e["recon"]) == os.path.normpath(recon)
                for e in self._crop_review["entries"]):
            self.log_output.append(
                f'<span>Auto crop: {os.path.basename(recon)} is in the '
                f'crop review; crop it there</span>')
            return
        self._release_full_h5_for_write(proj)   # the viewer must not hold the file
        self._auto_crop_pending.append((proj, recon))
        self._auto_crop_start()

    def _auto_crop_start(self):
        w = self._auto_crop_worker
        if (w is not None and w.isRunning()) or not self._auto_crop_pending:
            return
        jobs, self._auto_crop_pending = self._auto_crop_pending, []
        thr = self._crop_thr.value() if hasattr(self, "_crop_thr") else 0.45
        margin = self._crop_margin.value() if hasattr(self, "_crop_margin") else 32
        self.log_output.append(
            f'<span style="color:#2e7d32;">Auto crop: {", ".join(os.path.basename(r) for _, r in jobs)} '
            f'(thr {thr:.2f}, margin {margin} px)…</span>')
        w = CropWorker("auto", jobs, self, thr=thr, margin=margin)
        w.cropped.connect(self._on_cropped)
        w.failed.connect(self._on_crop_failed)
        w.skipped.connect(lambda p, r, why: self.log_output.append(
            f'<span>Auto crop: {os.path.basename(r)}: {why}; left as it is</span>'))
        w.finished.connect(self._auto_crop_start)   # next files that finished meanwhile
        self._auto_crop_worker = w
        w.start()

    def _auto_crop_has(self, proj):
        """True while ``proj``'s reconstruction is queued or being cropped."""
        if not proj:
            return False
        n = os.path.normpath(proj)
        w = self._auto_crop_worker
        jobs = list(self._auto_crop_pending) + (list(w.jobs) if w is not None and w.isRunning() else [])
        return any(os.path.normpath(j[0]) == n for j in jobs)

    def _wait_auto_crop(self, proj=None):
        """Block (keeping the GUI responsive) until queued auto crops are done
        — all of them, or only ``proj``'s when given."""
        busy = (lambda: self._auto_crop_has(proj)) if proj else self._auto_crop_busy
        if not busy():
            return
        self.log_output.append(
            '<span>Waiting for the automatic crops to finish…</span>')
        while busy():
            QApplication.processEvents()
            time.sleep(0.1)

    # ----- projection registration (Register button) -----
    def _register_projections(self):
        w = self._register_worker
        if w is not None and w.isRunning():
            w.stop()
            self.log_output.append('<span style="color:orange;">Register: stopping…</span>')
            return
        files = [fi.get('path') for fi in self.batch_file_main_list
                 if fi['checkbox'].isChecked() and fi.get('path')]
        if not files and self.highlight_scan:
            files = [self.highlight_scan]
        files = [f for f in files
                 if not os.path.splitext(os.path.basename(f))[0].endswith(ALIGN_SUFFIX)]
        if not files:
            QMessageBox.warning(self, "Register", "No files selected (already aligned files are skipped).")
            return
        exist = [f for f in files if os.path.exists(aligned_path_of(f))]
        if exist:
            r = QMessageBox.question(
                self, "Register",
                f"{len(exist)} file(s) already have an {ALIGN_SUFFIX}.h5 copy; "
                "replace them?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                files = [f for f in files if f not in exist]
                if not files:
                    return
        self.log_output.append(
            f'<span style="color:#6a1b9a;">Register ({self.register_method.currentText()}): '
            f'{len(files)} file(s); each is read twice (measure, then write '
            f'{ALIGN_SUFFIX}.h5)…</span>')
        self._register_last = {}
        method = self.register_method.currentText()
        cors = {}
        if method == "reprojection":
            for f in files:
                row = self._find_row_by_filepath(f)
                try:
                    cors[f] = float(self.batch_file_main_list[row]['cor_input'].text().strip())
                except (TypeError, ValueError, IndexError, KeyError):
                    self.log_output.append(
                        f'<span style="color:orange;">Register: {os.path.basename(f)} has no COR in '
                        f'the table; using the detector mid-width. Set the COR first for a '
                        f'reliable result.</span>')
        w = RegisterWorker(files, self, method=method, cors=cors,
                           gpu=int(self.cuda_full_box.value()))
        w.message.connect(lambda p, m: self.log_output.append(
            f'<span>Register: {os.path.basename(p)}: {html.escape(m)}</span>'))
        w.progress.connect(self._on_register_progress)
        w.done.connect(self._on_register_done)
        w.failed.connect(lambda p, m: self.log_output.append(
            f'<span style="color:red;">Register: {os.path.basename(p)}: {html.escape(m)}</span>'))
        w.finished.connect(self._on_register_finished)
        self._register_worker = w
        self.register_btn.setText("Stop Register")
        w.start()

    def _on_register_progress(self, proj, stage, done, total):
        pct = int(100 * done / max(1, total)) // 25 * 25
        key = (proj, stage)
        if self._register_last.get(key) != pct:
            self._register_last[key] = pct
            self.log_output.append(
                f'<span>Register: {os.path.basename(proj)} '
                f'{"measuring" if stage == "measure" else "writing"} {pct} %</span>')

    def _on_register_done(self, proj, r):
        name = os.path.basename(proj)
        motion = (f'vertical rms {r["rms_dz"]:.2f} px (max {r["max_dz"]:.1f}), '
                  f'horizontal rms {r["rms_dx"]:.2f} px (max {r["max_dx"]:.1f})')
        if not r["reliable"]:
            self.log_output.append(
                f'<span style="color:orange;">Register: {name}: not reliable — '
                f'{html.escape("; ".join(r["reasons"]))}. Nothing written.</span>')
        elif r["out_file"]:
            self.log_output.append(
                f'<span style="color:#6a1b9a;">Register: {name}: {motion} → '
                f'{os.path.basename(r["out_file"])}</span>')
        else:
            self.log_output.append(
                f'<span>Register: {name}: {motion}; no motion to '
                f'correct, nothing written.</span>')

    def _on_register_finished(self):
        self.register_btn.setText("Register")
        self.log_output.append('<span style="color:#6a1b9a;">Register: done.</span>')
        try:
            self.refresh_main_table()     # show the new _aligned.h5 files
        except Exception as e:
            self.log_output.append(f'<span style="color:orange;">Register: table refresh: {e}</span>')

    def _on_crop_failed(self, recon, msg):
        self.log_output.append(
            f'<span style="color:red;">Auto Crop: {os.path.basename(recon)}: {msg}</span>')

    def _on_crop_detect_finished(self):
        self.crop_btn.setEnabled(True)
        entries, self._crop_entries = self._crop_entries, []
        if entries:
            self._crop_enter_review(entries)

    # ----- crop review in the main viewer -----
    def _build_crop_bar(self):
        bar = QFrame()
        bar.setObjectName("cropBar")
        bar.setStyleSheet("QFrame#cropBar { border: 2px solid #2e7d32; border-radius: 4px; }")
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(6, 2, 6, 2)
        outer.setSpacing(2)
        lay = QHBoxLayout()          # row 1: file, include, planes, cancel
        lay.setSpacing(6)
        row2 = QHBoxLayout()         # row 2: threshold, margin, box, crop
        row2.setSpacing(6)
        outer.addLayout(lay)
        outer.addLayout(row2)
        title = QLabel("Crop")
        title.setStyleSheet("font-weight: bold; color: #2e7d32;")
        lay.addWidget(title)
        self._crop_file_box = QComboBox()
        self._crop_file_box.setMinimumWidth(120)
        self._crop_file_box.currentIndexChanged.connect(self._crop_select_file)
        lay.addWidget(self._crop_file_box, 1)
        self._crop_include = QCheckBox("crop this file")
        self._crop_include.toggled.connect(self._crop_include_toggled)
        lay.addWidget(self._crop_include)
        self._crop_plane_btns = {}
        for key, label, tip in (("yx", "Top", "y × x plane, looking down z"),
                                ("zx", "Front", "z × x plane, looking along y"),
                                ("zy", "Side", "z × y plane, looking along x")):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setMinimumWidth(60)
            b.clicked.connect(lambda _c, k=key: self._crop_set_plane(k))
            lay.addWidget(b)
            self._crop_plane_btns[key] = b
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(lambda: self._crop_exit())
        lay.addWidget(cancel)
        row2.addWidget(QLabel("thr"))
        self._crop_thr = QDoubleSpinBox()
        self._crop_thr.setRange(0.05, 0.95)
        self._crop_thr.setDecimals(2)
        self._crop_thr.setSingleStep(0.05)
        self._crop_thr.setValue(0.45)
        self._crop_thr.setToolTip("Density threshold, as a fraction of the dense "
                                  "material: raise it to leave out holders, "
                                  "capillary walls and glue, lower it to keep "
                                  "fainter material. Resets boxes you drew by hand.")
        self._crop_thr.valueChanged.connect(lambda _v: self._crop_recompute(reset_manual=True))
        row2.addWidget(self._crop_thr)
        row2.addWidget(QLabel("margin"))
        self._crop_margin = QSpinBox()
        self._crop_margin.setRange(0, 2000)
        self._crop_margin.setValue(32)
        self._crop_margin.setSuffix(" px")
        self._crop_margin.setToolTip("Voxels kept around the sample on every side. "
                                     "Resets boxes you drew by hand.")
        self._crop_margin.valueChanged.connect(lambda _v: self._crop_recompute(reset_manual=True))
        row2.addWidget(self._crop_margin)
        self._crop_info = QLabel("")
        row2.addWidget(self._crop_info, 1)
        self._crop_go = QPushButton("Crop")
        self._crop_go.setStyleSheet("QPushButton { color: #2e7d32; font-weight: bold; }")
        self._crop_go.clicked.connect(self._crop_confirm)
        row2.addWidget(self._crop_go)
        bar.setToolTip("The red box is the crop. Switch planes with Top / Front / "
                       "Side; use Draw on the image toolbar to draw a new box on "
                       "the current plane.")
        bar.hide()
        return bar

    def _crop_enter_review(self, entries):
        self._blank_viewer()   # no file handle kept on volumes about to be rewritten
        for e in entries:
            e["manual"] = False
        self._crop_review = {"entries": entries, "idx": 0, "plane": "yx"}
        self._crop_file_box.blockSignals(True)
        self._crop_file_box.clear()
        self._crop_file_box.addItems([os.path.basename(e["recon"].rstrip("/")) for e in entries])
        self._crop_file_box.blockSignals(False)
        self._crop_recompute(reset_manual=True, initial=True)
        self._crop_bar.show()
        self._crop_select_file(0)
        self.log_output.append(
            '<span style="color:#2e7d32;">Auto Crop: the red box on the viewer is '
            'the crop. Check Top / Front / Side, adjust thr / margin or Draw a '
            'box, then click Crop.</span>')

    def _crop_nbytes(self, e):
        return int(np.prod(e["sample"]["shape"])) * np.dtype(e["sample"]["info"]["dtype"]).itemsize

    def _crop_update_keep(self, e):
        b, shape = e["result"]["box"], e["sample"]["shape"]
        e["result"]["keep"] = float(np.prod([b[a][1] - b[a][0] for a in "zyx"]) / np.prod(shape))
        e["noop"] = crop_is_noop(b, shape)
        e["freed"] = 0 if e["noop"] else self._crop_nbytes(e) * (1 - e["result"]["keep"])

    def _crop_recompute(self, reset_manual=False, initial=False):
        st = self._crop_review
        if st is None:
            return
        for e in st["entries"]:
            if reset_manual or not e.get("manual"):
                e["result"] = crop_box_from_sample(e["sample"], self._crop_thr.value(),
                                                   self._crop_margin.value())
                e["manual"] = False
            self._crop_update_keep(e)
            if initial:
                e["include"] = not e["noop"]
            elif e["noop"]:
                e["include"] = False
        self._crop_refresh_labels()
        self._crop_render()

    def _crop_refresh_labels(self):
        st = self._crop_review
        e = st["entries"][st["idx"]]
        b = e["result"]["box"]
        self._crop_include.blockSignals(True)
        self._crop_include.setChecked(bool(e.get("include")))
        self._crop_include.setEnabled(not e["noop"])
        self._crop_include.blockSignals(False)
        self._crop_info.setText(
            "volume is empty (all zeros)" if e["result"].get("empty") else
            "nothing to crop" if e["noop"] else
            f"z {b['z'][0]}–{b['z'][1]}  y {b['y'][0]}–{b['y'][1]}  x {b['x'][0]}–{b['x'][1]}"
            f"  ({e['result']['keep'] * 100:.0f} %{', drawn' if e.get('manual') else ''})")
        sel = [x for x in st["entries"] if x.get("include") and not x["noop"]]
        gb = sum(x["freed"] for x in sel) / 1e9
        self._crop_go.setText(f"Crop {len(sel)} — frees {gb:.1f} GB")
        self._crop_go.setEnabled(bool(sel))

    def _crop_select_file(self, idx):
        st = self._crop_review
        if st is None or not (0 <= idx < len(st["entries"])):
            return
        st["idx"] = idx
        self._crop_refresh_labels()
        self._crop_render(reset_view=True)

    def _crop_set_plane(self, plane):
        if self._crop_review is None:
            return
        self._crop_review["plane"] = plane
        self._crop_render(reset_view=True)

    def _crop_include_toggled(self, on):
        st = self._crop_review
        if st is not None:
            st["entries"][st["idx"]]["include"] = bool(on)
            self._crop_refresh_labels()

    def _crop_render(self, reset_view=False):
        """Show the current plane at voxel scale with the crop box."""
        st = self._crop_review
        if st is None:
            return
        e = st["entries"][st["idx"]]
        plane = st["plane"]
        for k, b in self._crop_plane_btns.items():
            b.setChecked(k == plane)
        smp = e["sample"]
        n = dict(zip("zyx", smp["shape"]))
        sc = {"z": smp["stride"], "y": smp["block"], "x": smp["block"]}
        a0, a1 = plane[0], plane[1]
        p = e["result"]["projections"][plane]
        fill = np.nanmin(p) if np.isfinite(p).any() else 0.0
        img = np.repeat(np.repeat(np.nan_to_num(p, nan=fill), sc[a0], axis=0),
                        sc[a1], axis=1)[:n[a0], :n[a1]].astype(np.float32)
        if reset_view:
            self._reset_view_state()
        self._crop_drawing = True
        try:
            self._display_array(img, None)
            box = e["result"]["box"]
            (r0, r1), (c0, c1) = box[a0], box[a1]
            if VISPY_AVAILABLE:
                self.roi_extent = (c0, c1, r0, r1)
                self._draw_roi_visual()
            else:
                self._pg_roi_item = pg.RectROI([c0, r0], [c1 - c0, r1 - r0],
                                               pen=pg.mkPen('r', width=2))
                self._pg_roi_item.sigRegionChanged.connect(self._pg_roi_changed)
                self._pg_view_box.addItem(self._pg_roi_item)
                self._pg_roi_changed(self._pg_roi_item)
        finally:
            self._crop_drawing = False
        names = {"yx": "top (y × x)", "zx": "front (z × x)", "zy": "side (z × y)"}
        self.filename_label.setText(
            f"{os.path.basename(e['recon'].rstrip('/'))} — {names[plane]} — "
            f"std projection; red box = crop")

    def _crop_roi_edited(self):
        """A box drawn / dragged on the current plane sets that plane's two axes."""
        st = self._crop_review
        if st is None or self.roi_extent is None:
            return
        e = st["entries"][st["idx"]]
        plane = st["plane"]
        n = dict(zip("zyx", e["sample"]["shape"]))
        x0, x1, y0, y1 = self.roi_extent
        a0, a1 = plane[0], plane[1]
        r = (int(max(0, round(y0))), int(min(n[a0], round(y1))))
        c = (int(max(0, round(x0))), int(min(n[a1], round(x1))))
        if r[1] - r[0] < 1 or c[1] - c[0] < 1:
            return
        box = dict(e["result"]["box"])
        box[a0], box[a1] = r, c
        e["result"] = dict(e["result"], box=box)
        e["manual"] = True
        self._crop_update_keep(e)
        e["include"] = not e["noop"]
        self._crop_refresh_labels()

    def _crop_exit(self, blank=True):
        if self._crop_review is None:
            return
        self._crop_review = None
        self._crop_bar.hide()
        if blank:
            self._blank_viewer()
        else:
            self._clear_roi()

    def _crop_confirm(self):
        st = self._crop_review
        if st is None:
            return
        sel = [e for e in st["entries"] if e.get("include") and not e["noop"]]
        if not sel:
            return
        # Checked again here: a reconstruction may have been started while
        # the review was open, and cropping would rewrite a file being written.
        if self.batch_running or self._running_full_file:
            QMessageBox.warning(self, "Auto Crop",
                                "A reconstruction is running. Wait for it to finish, "
                                "then press Crop again.")
            return
        gb = sum(e["freed"] for e in sel) / 1e9
        r = QMessageBox.question(
            self, "Crop reconstructions",
            f"Crop {len(sel)} reconstruction(s) in place and free {gb:.1f} GB?\n\n"
            "The voxels outside each red box are deleted and cannot be "
            "recovered without reconstructing again. The offset into the "
            "original volume is recorded in the file "
            "(crop_offset_zyx, or crop.json for TIFF).",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r != QMessageBox.Yes:
            return
        self._crop_exit()
        jobs = [(e["proj"], e["recon"], e["result"]["box"]) for e in sel]
        self.crop_btn.setEnabled(False)
        self._crop_progress_shown = {}
        w = CropWorker("apply", jobs, self)
        w.progress.connect(self._on_crop_progress)
        w.cropped.connect(self._on_cropped)
        w.failed.connect(self._on_crop_failed)
        w.finished.connect(lambda: (self.crop_btn.setEnabled(True), self.log_output.append(
            '<span style="color:#2e7d32;">Auto Crop: done.</span>')))
        self._crop_worker = w
        w.start()

    def _on_crop_progress(self, recon, done, total):
        pct = int(100 * done / max(1, total)) // 25 * 25
        if self._crop_progress_shown.get(recon) != pct and pct < 100:
            self._crop_progress_shown[recon] = pct
            self.log_output.append(
                f'<span>Auto Crop: {os.path.basename(recon)} {pct} %</span>')

    def _on_cropped(self, proj, recon, shape):
        self.log_output.append(
            f'<span style="color:#2e7d32;">Auto Crop: {os.path.basename(recon)} → '
            f'{shape[0]}×{shape[1]}×{shape[2]}</span>')
        row = self._find_row_by_filepath(proj)
        info = self._resolve_full_recon(self.data_path.text().strip(),
                                        os.path.splitext(os.path.basename(proj))[0])
        if row is not None and info['kind'] and info['range'] is not None:
            n1, n2 = info['range']
            self._update_row(row=row, color='green', status=f"Full {n1}-{n2}")

    def _blocked_auto_values(self):
        """Values that came from detection rather than being typed by the
        user — the Geometry field holding one of these is auto-filled."""
        vals = set(self._blocked_views.values())
        if self._blocked_last_auto:
            vals.add(self._blocked_last_auto)
        return vals

    def _sync_blocked_views_widget(self, path):
        """Mirror the highlighted dataset's detected range into the Geometry
        tab's --blocked-views field (ticked). A value the user typed there is
        left alone."""
        entry = getattr(self, 'Geometry_widgets', {}).get('--blocked-views')
        if not entry or not path:
            return
        _kind, w, cb, _default = entry
        value = self._blocked_views.get(os.path.normpath(path))
        if value:
            if cb is not None:
                cb.setChecked(True)
            w.setText(value)
            self._blocked_last_auto = value
        elif w.text().strip() in self._blocked_auto_values():
            # Field shows another dataset's detected range — clear it.
            if cb is not None:
                cb.setChecked(False)
            w.clear()

    def _cmd_value(self, cmd, flag):
        for i, tok in enumerate(cmd[:-1]):
            if tok == flag:
                return cmd[i + 1]
        return None

    def _uses_config(self, cmd):
        """True when the command reads a tomocupy --config file: rows / nsino
        set there must not be overridden by the automatic ones."""
        if "--config" not in cmd:
            return False
        self.log_output.append(
            '<span>Auto nsino / Auto rows: config file in use; '
            'keeping its values</span>')
        return True

    def _inject_auto_nsino(self, cmd):
        """With *Auto nsino* ticked, give a try reconstruction the --nsino of
        the row with the most sample (from the 0 and 90 degree projections).
        A --nsino already in the command (Reconstruction tab, CamRot) wins."""
        box = getattr(self, "auto_nsino_box", None)
        if (box is None or not box.isChecked() or not cmd
                or not is_recon_exe(self._cmd_exe(cmd))
                or self._cmd_value(cmd, "--reconstruction-type") != "try"
                or "--nsino" in cmd):
            return cmd
        if self._uses_config(cmd):
            return cmd
        if self._cmd_exe(cmd) == "tomogui-tomograd":
            # tomograd mode: the runner finds the row itself (no projection reading on the GUI thread)
            return list(cmd) + ["--auto-nsino"]
        fn = self._cmd_value(cmd, "--file-name")
        if not fn:
            return cmd
        cache = self.__dict__.setdefault("_auto_nsino_cache", {})
        try:
            key = (os.path.normpath(fn), os.path.getmtime(fn))
            if key not in cache:
                cache[key] = nsino_from_projections(fn)
            ns = cache[key]
        except Exception as e:
            self.log_output.append(
                f'<span style="color:orange;">Auto nsino: {os.path.basename(fn)}: {e}; '
                f'keeping the default</span>')
            return cmd
        if ns is None:
            self.log_output.append(
                f'<span>Auto nsino: no isolated sample in '
                f'{os.path.basename(fn)}; keeping the default</span>')
            return cmd
        self.log_output.append(
            f'<span style="color:#2e7d32;">Auto nsino: {os.path.basename(fn)} → '
            f'--nsino {ns}</span>')
        return list(cmd) + ["--nsino", str(ns)]

    def _edit_gpu_nodes(self):
        known = sorted((getattr(self, "machine_config", None) or {}).keys())
        dlg = NodeTableDialog(self, self.gpu_hosts_input.text(), known)
        if dlg.exec_() == QDialog.Accepted:
            self.gpu_hosts_input.setText(dlg.spec())
            act = NodeTableDialog.active(dlg.spec())
            self.gpu_nodes_btn.setToolTip(f"Multi node hosts: {act or '(none ticked)'}")
            self.log_output.append(f"Multi node layout: {act or '(no host ticked)'}")

    def _gpu_mode(self):
        """('single'|'multi'|'nodes', hosts) of the GPU mode selector (tomograd mode only)."""
        box = getattr(self, "gpu_mode_box", None)
        if box is None or not self._tg_mode():
            return "single", ""
        mode = {"Multi GPU": "multi", "Multi node": "nodes"}.get(box.currentText(), "single")
        return mode, NodeTableDialog.active(self.gpu_hosts_input.text())

    def _inject_gpu_mode(self, cmd):
        """tomograd Full: pass --gpu-mode (and --hosts) to tomogui-tomograd. Returns (cmd, multi)."""
        if (not cmd or self._cmd_exe(cmd) != "tomogui-tomograd"
                or self._cmd_value(cmd, "--reconstruction-type") != "full" or "--gpu-mode" in cmd):
            return cmd, False
        mode, hosts = self._gpu_mode()
        if mode == "single":
            return cmd, False
        cmd = list(cmd) + ["--gpu-mode", mode, "--fallback-gpu", str(self.cuda_full_box.value())]
        if mode == "nodes":
            cmd += ["--hosts", hosts]
        return cmd, True

    def _inject_auto_rows(self, cmd):
        """With *Auto rows* ticked, give a full reconstruction --start-row /
        --end-row around the sample, found from the first projection (about
        half a second). Done here rather than on the reconstruction host, so
        remote machines need nothing extra installed. Rows set by hand win."""
        box = getattr(self, "auto_rows_box", None)
        if (box is None or not box.isChecked() or not cmd
                or not is_recon_exe(self._cmd_exe(cmd))
                or self._cmd_value(cmd, "--reconstruction-type") != "full"
                or "--start-row" in cmd or "--end-row" in cmd):
            return cmd
        if self._uses_config(cmd):
            return cmd
        if self._cmd_exe(cmd) == "tomogui-tomograd":
            # tomograd mode: the runner finds the rows itself (no projection reading on the GUI thread)
            return list(cmd) + ["--auto-rows"]
        fn = self._cmd_value(cmd, "--file-name")
        if not fn:
            return cmd
        # The rows come from the 0-degree view; with laminography or a
        # rotated projection the sample covers other rows at other angles.
        for flag in ("--lamino-angle", "--rotate-proj-angle"):
            try:
                tilted = abs(float(self._cmd_value(cmd, flag) or 0)) > 1e-6
            except ValueError:
                tilted = True
            if tilted:
                self.log_output.append(
                    f'<span>Auto rows: {flag} set; '
                    f'reconstructing all rows</span>')
                return cmd
        try:
            binning = int(self._cmd_value(cmd, "--binning") or 0)
            rows = rows_from_projection(fn, full_binning=binning)
        except Exception as e:
            self.log_output.append(
                f'<span style="color:orange;">Auto rows: {os.path.basename(fn)}: {e}; '
                f'reconstructing all rows</span>')
            return cmd
        if rows is None:
            self.log_output.append(
                f'<span>Auto rows: {os.path.basename(fn)}: sample '
                f'fills the height; all rows</span>')
            return cmd
        self.log_output.append(
            f'<span style="color:#2e7d32;">Auto rows: {os.path.basename(fn)} → rows '
            f'{rows[0]}-{rows[1]}</span>')
        return list(cmd) + ["--start-row", str(rows[0]), "--end-row", str(rows[1])]

    def _adapt_backend_cmd(self, cmd, warn=True):
        """The command line for the selected backend (tomograd_compat.adapt_cmd): TomoCuPy never gets the
        tomograd-only flags; for tomograd-tomocupy the save format names are translated and the options
        tomograd approximates or ignores are listed in the log (CLI semantics, once per minute for the same
        list so a batch does not repeat it for every file)."""
        if not cmd or not isinstance(cmd, list) or not is_recon_exe(self._cmd_exe(cmd)):
            return cmd
        backend = self._backend()
        cmd = TC.adapt_cmd(cmd, backend)
        if warn and backend == "tomograd-tomocupy" and TC.exe_name(cmd) == TC.TOMOGRAD_TOMOCUPY:
            self._log_tomograd_notes(TC.compat_notes(cmd))
        return cmd

    def _log_tomograd_notes(self, notes):
        if not notes:
            return
        key = tuple(notes)
        now = time.monotonic()
        last = getattr(self, "_tg_notes_last", (None, 0.0))
        if last[0] == key and now - last[1] < 60.0:
            return
        self._tg_notes_last = (key, now)
        errs, warns = TC.split_notes(notes)
        for e in errs:
            self.log_output.append(f'<span style="color:red;">tomograd-tomocupy: {html.escape(e)}</span>')
        if warns:
            self.log_output.append(
                '<span style="color:darkorange;">tomograd-tomocupy differs from TomoCuPy for these options:</span>')
            for w in warns:
                self.log_output.append(f'<span style="color:darkorange;">&nbsp;&nbsp;- {html.escape(w)}</span>')

    def _export_tomograd_cmd(self, proj_file, cor, yaml_path):
        """tomograd-tomocupy command that writes the tomograd YAML of a full reconstruction of ``proj_file``
        (Full's recon type and parameters, Recon Folder output path, ``cor`` None = auto) to ``yaml_path``."""
        cor_args = (["--rotation-axis-auto", "auto"] if cor is None
                    else ["--rotation-axis-auto", "manual", "--rotation-axis", str(cor)])
        cmd = [self._recon_exe(), self.recon_way_box_full.currentText(),
               "--reconstruction-type", "full", "--file-name", proj_file] + cor_args
        cmd += self._gather_params_args()
        cmd += self._gather_rings_args()
        cmd += self._gather_bhard_args()
        cmd += self._gather_phase_args()
        cmd += self._gather_Geometry_args()
        cmd += self._gather_Data_args()
        cmd += self._gather_Performance_args()
        cmd = self._inject_recon_folder(cmd, proj_file=proj_file)
        cmd = self._inject_blocked_views(cmd)
        cmd = self._adapt_backend_cmd(cmd)
        return TC.export_config_cmd(cmd, yaml_path)

    def _export_cor(self, proj_file):
        """COR for the export: the file's COR cell, else the Try-bar COR; None (auto) when Full uses auto."""
        if self.cor_full_method.currentText() != "manual":
            return None
        for txt in (self._row_cor_text(proj_file), self.cor_input.text().strip()):
            try:
                return float(txt)
            except (TypeError, ValueError):
                continue
        raise ValueError("no COR: set the COR column of the file or the Try-bar COR")

    def export_tomograd_yaml(self, yaml_path=None):
        """Export tomograd config (YAML): tomograd-tomocupy with the current Full flags plus --export-config
        writes a standalone tomograd config (for ``tomograd recon FILE.yaml`` on HPC clusters) and exits
        without reconstructing. Runs locally in the background; returns the QProcess (None if not started)."""
        if self._backend() != "tomograd-tomocupy":
            self.log_output.append('<span style="color:orange;">Export tomograd YAML needs the backend '
                                   'tomograd-tomocupy (tomograd backend: Run tab, Save config for CLI)</span>')
            return None
        proj_file = self.highlight_scan
        if not proj_file:
            self.log_output.append('<span style="color:red;">Export tomograd YAML: select a scan first</span>')
            return None
        try:
            cor = self._export_cor(proj_file)
        except ValueError as e:
            self.log_output.append(f'<span style="color:red;">Export tomograd YAML: {e}</span>')
            return None
        if not yaml_path:
            stem = os.path.splitext(os.path.basename(proj_file))[0]
            start = os.path.join(self._recon_folder() or os.path.dirname(proj_file), f"{stem}.tomograd.yaml")
            yaml_path, _ = QFileDialog.getSaveFileName(self, "Export tomograd config (YAML)", start,
                                                       "tomograd YAML (*.yaml *.yml)")
            if not yaml_path:
                return None
            if not yaml_path.endswith((".yaml", ".yml")):
                yaml_path += ".yaml"
        if self.use_conf_box.isChecked():
            self.log_output.append('<span style="color:orange;">Export tomograd YAML uses the parameter tabs '
                                   '(the Advanced Config text is not exported)</span>')
        cmd = self._export_tomograd_cmd(proj_file, cor, yaml_path)
        self.log_output.append(f'\U0001f4dd export tomograd YAML: {shlex.join(cmd)}')
        p = QProcess(self)
        p.setProcessChannelMode(QProcess.MergedChannels)
        out = []
        p.readyReadStandardOutput.connect(
            lambda: out.append(bytes(p.readAllStandardOutput()).decode(errors="ignore")))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("HDF5_USE_FILE_LOCKING", "FALSE")
        p.setProcessEnvironment(env)

        def _done(code, _status):
            text = "".join(out).strip()
            if code == 0 and os.path.exists(yaml_path):
                self.log_output.append(
                    f'<span style="color:green;">tomograd config written: {html.escape(yaml_path)}</span>')
                self.log_output.append(f'&nbsp;&nbsp;on a cluster: tomograd recon {html.escape(yaml_path)}')
                self._last_tomograd_yaml = yaml_path
            else:
                if "export-config" in text and ("unrecognized" in text or "unknown" in text):
                    text += "\n(this tomograd-tomocupy has no --export-config: update tomograd)"
                self.log_output.append(
                    f'<span style="color:red;">Export tomograd YAML failed (exit {code}): '
                    f'{html.escape(text[-2000:])}</span>')

        def _err(_e):
            self.log_output.append(f'<span style="color:red;">Export tomograd YAML: {html.escape(p.errorString())}</span>')

        p.finished.connect(_done)
        p.errorOccurred.connect(_err)
        self._export_proc = p
        p.start(str(cmd[0]), [str(a) for a in cmd[1:]])
        return p

    def _warn_recon_ignored(self, cmd):
        """Warn when ``tomocupy recon`` is given settings it discards.

        tomocupy parses with parse_known_args and `recon` forces
        --retrieve-phase-method none, --rotate-proj-angle 0 and
        --lamino-angle 0, so these settings silently do nothing unless the
        command uses recon_steps. Rate-limited so a batch doesn't repeat it
        for every file."""
        if not cmd or not is_recon_exe(self._cmd_exe(cmd)):
            return
        try:
            i = next(k for k, t in enumerate(cmd)
                     if is_recon_exe(t))
            sub = str(cmd[i + 1])
        except (StopIteration, IndexError):
            return
        if sub != "recon":
            return

        def _num(flag):
            v = self._cmd_value(cmd, flag)
            try:
                return float(v) if v is not None else 0.0
            except ValueError:
                return 0.0

        ignored = []
        method = self._cmd_value(cmd, "--retrieve-phase-method")
        if method and method != "none":
            ignored.append(f"--retrieve-phase-method {method}")
        if _num("--lamino-angle") != 0:
            ignored.append("--lamino-angle")
        if _num("--rotate-proj-angle") != 0:
            ignored.append("--rotate-proj-angle")
        if self._cmd_value(cmd, "--pre-processing") == "False":
            ignored.append("--pre-processing False")
        if not ignored:
            return
        msg = ", ".join(ignored)
        now = time.monotonic()
        last = getattr(self, "_recon_ignored_last", (None, 0.0))
        if last[0] == msg and now - last[1] < 120:
            return
        self._recon_ignored_last = (msg, now)
        self.log_output.append(
            f'<span style="color:orange;">⚠ tomocupy recon ignores {msg}; '
            f'switch the recon way to recon_steps for these to take effect.</span>')

    def _inject_blocked_views(self, cmd):
        """Give the command its dataset's detected --blocked-views. If the
        Geometry field is ticked with an auto-filled value (the highlighted
        dataset's range), it is swapped for this dataset's own range; a value
        the user typed there is kept for every dataset."""
        if not cmd or not is_recon_exe(self._cmd_exe(cmd)):
            return cmd
        existing = self._cmd_value(cmd, "--blocked-views")
        if existing is not None:
            if existing not in self._blocked_auto_values():
                return cmd
            cmd = self._strip_flag(cmd, "--blocked-views")
        fn = self._cmd_value(cmd, "--file-name")
        value = self._blocked_views.get(os.path.normpath(fn)) if fn else None
        return cmd + ["--blocked-views", value] if value else cmd

    def _cam_rot_estimate(self):
        """Estimate camera rotation angle of the highlighted file.
        Runs Try + AI-infer at nsino=0.1 and nsino=0.9 and computes

            angle_deg = np.degrees(atan((COR1 - COR2) / ((0.9 - 0.1) * H)))

        where H is the number of rows in /exchange/data: the two CORs come
        from rows 0.1*H and 0.9*H, so they are 0.8*H apart.
        """
        import math
        import shutil
        import numpy as np
        import h5py

        proj_file = self.highlight_scan
        if not proj_file:
            QMessageBox.warning(self, "CamRot",
                                "Select a file first (click a row).")
            return
        self._persist_params_for_files([proj_file])

        if not self._ai_model_paths_ok():
            QMessageBox.warning(self, "CamRot",
                                "AI model path is not valid — check the "
                                "FINE / FULL model fields on the AI COR tab.")
            return

        # Read vertical image size from /exchange/data
        try:
            with h5py.File(proj_file, 'r') as fh:
                vertical = int(fh['/exchange/data'].shape[1])
        except Exception as e:
            QMessageBox.warning(self, "CamRot",
                                f"Cannot read /exchange/data shape: {e}")
            return

        data_folder = self.data_path.text().strip()
        proj_name = os.path.splitext(os.path.basename(proj_file))[0]
        try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)

        # Seed COR: per-row (if the highlighted row has one) else top-bar.
        seed = ""
        for fi in self.batch_file_main_list:
            if fi.get('path') == proj_file:
                seed = (fi['cor_input'].text().strip()
                      if fi.get('cor_input') else "")
                break
        seed = seed or self.cor_input.text().strip()
        try:
            float(seed)
        except (ValueError, TypeError):
            QMessageBox.warning(self, "CamRot",
                                "Need a valid starting COR in the row or "
                                "the top-bar for the Try runs.")
            return

        self.log_output.append(
          f'<span style="color:#00796b;">CamRot on '
            f'{os.path.basename(proj_file)} — image height = '
            f'{vertical} px, seed COR = {seed}</span>'
        )
        QApplication.processEvents()

        # Build base tomocupy-try+AI cmd; we'll swap --nsino per call.
        # Use tomocupy's built-in AI center finder so this is one subprocess
        # per nsino instead of "run try, then run inference on the TIFFs".
        base_cmd = [
            self._recon_exe(), self.recon_way_box.currentText(),
            "--reconstruction-type", "try",
            "--file-name", proj_file,
            "--rotation-axis-auto", "auto",
            "--rotation-axis", str(seed),
        ]
        base_cmd += self._gather_params_args()
        base_cmd += self._gather_rings_args()
        base_cmd += self._gather_bhard_args()
        base_cmd += self._gather_phase_args()
        base_cmd += self._gather_Geometry_args()
        base_cmd += self._gather_Data_args()
        base_cmd += self._gather_Performance_args()
        # AI-COR flags win argparse's last-wins tie-break against any
        # --rotation-axis-method emitted by the Reconstruction tab.
        base_cmd = self._apply_ai_cor(base_cmd)

        def _strip_nsino(cmd):
            out = []
            skip = False
            for a in cmd:
                if skip:
                    skip = False
                    continue
                if a == "--nsino":
                    skip = True
                    continue
                out.append(a)
            return out

        def _try_and_infer(nsino):
            # Clean slate for this nsino
            if os.path.isdir(try_dir):
                shutil.rmtree(try_dir, ignore_errors=True)
            cmd = _strip_nsino(base_cmd) + ["--nsino", str(nsino)]
            self.log_output.append(
                f'<span style="color:#00796b;"> → Try + AI COR at nsino={nsino} …</span>'
            )
            QApplication.processEvents()
            code = self.run_command_live(
                cmd, proj_file=proj_file,
                job_label=f"camrot-try-n{nsino}",
                wait=True, cuda_devices=None
            )
            if code != 0:
                raise RuntimeError(f"tomocupy try+AI at nsino={nsino} failed (exit {code})")

            ai_cor = self._read_ai_cor_from_try_dir(proj_file)
            if ai_cor is None:
                raise RuntimeError(
                    f"tomocupy at nsino={nsino} did not produce "
                    f"center_of_rotation.txt")
            ok, score = self._ai_score_ok(proj_file)
            if not ok:
                raise RuntimeError(
                    f"AI result at nsino={nsino} is uncertain (COR {ai_cor:.2f}, "
                    f"score {score:.2f}); camera rotation not estimated")
            return ai_cor

        nsino_top, nsino_bottom = 0.1, 0.9
        try:
            cor1 = _try_and_infer(nsino_top)
            cor2 = _try_and_infer(nsino_bottom)
        except Exception as e:
            self.log_output.append(
                f'<span style="color:red;">CamRot failed: {e}</span>'
            )
            return

        # Camera tilt from the COR shift over the rows between the samples:
        #   tan(angle) = (COR_top - COR_bottom) / row_separation
        row_sep = (nsino_bottom - nsino_top) * vertical
        angle_deg = float(np.degrees(math.atan((cor1 - cor2) / row_sep)))

        msg_short = (
            f"COR @ nsino=0.1 (top):    {cor1:.2f}\n"
            f"COR @ nsino=0.9 (bottom): {cor2:.2f}\n"
            f"Vertical image size:      {vertical} px\n"
            f"Estimated camera rotation: {angle_deg:.6f}°"
        )
        self.log_output.append(
          f'<span style="color:#00796b;">CamRot result: COR(top)={cor1:.2f}, '
            f'COR(bottom)={cor2:.2f}</span>'
        )
        self.log_output.append(
          f'<span style="color:#00796b;font-weight:bold;">Estimated camera '
            f'rotation: {angle_deg:.6f}°</span>'
        )
        QMessageBox.information(self, "CamRot", msg_short)

    def _fix_cor_outliers(self, abs_thresh=10.0, mad_k=5.0, max_thresh=None):
        # Read the cap from the GUI spinner if the caller didn't override it.
        if max_thresh is None:
            try:
                max_thresh = float(self.cor_outlier_max.value())
            except (AttributeError, ValueError, TypeError):
                max_thresh = 50.0
        """For the currently-checked set of files, detect outlier COR values
        within each DATASET SERIES and replace them with the average of the
        two closest non-outlier neighbours in the same series.

        A "series" is derived from the filename: everything before the final
        numeric index is treated as the series key. Examples:
            UPC15_NMC811_SC_b1_Ni_edge_1124.h5   → series 'UPC15_NMC811_SC_b1_Ni_edge'
            UPC15_NMC811_SC_b1_Mn_Elemental_1045 → series 'UPC15_NMC811_SC_b1_Mn_Elemental'

        Files within a series are sorted by their numeric index so 'neighbour'
        always means 'adjacent scan in the same series', regardless of how the
        table happens to be sorted.

        Outlier rule inside a series:
          - thr = min(max_thresh, max(abs_thresh, mad_k * MAD))
              • Small MAD (tight cluster)  → thr stays at abs_thresh (10 px).
              • Growing MAD                → thr grows with 5 × MAD.
              • MAD very large             → thr capped at max_thresh (100 px).
          - Flag v if |v − median| > thr.
          - Missing (empty) CORs also get marked for fill.

        Replacement:
          - Avg of the 2 nearest non-flagged neighbours by index in the series.
          - For MISSING values only fill when those neighbours are close to
            each other (|L − R| ≤ abs_thresh); otherwise skip — ambiguous
            cluster boundary inside the series.

        Defaults: abs_thresh=10 px, mad_k=5, max_thresh=100 px
        (anything > 100 pixels from the series median is always an outlier).
        """
        import re
        _IDX_RE = re.compile(r'^(.*?)[._-]*(\d+)$')

        def _series_key(filename):
            base = os.path.splitext(filename)[0]
            m = _IDX_RE.match(base)
            if m:
                return m.group(1), int(m.group(2))
            return base, 0
        # 1) Collect selected rows in table order
        selected = []         # list of [file_info, cor_value_or_None]
        for file_info in self.batch_file_main_list:
            if not file_info['checkbox'].isChecked():
                continue
            txt = file_info['cor_input'].text().strip()
            try:
                cor = float(txt)
            except (ValueError, TypeError):
                cor = None
            selected.append([file_info, cor])
        if not selected:
            self.log_output.append(
              '<span style="color:orange;">No files selected.</span>'
            )
            return

        def _median(arr):
            s = sorted(arr)
            m = len(s)
            return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])

        # 2) Group files by their filename series key
        series_groups = {}     # prefix -> list of (idx_num, file_info, cor)
        for file_info, cor in selected:
            prefix, idx_num = _series_key(file_info['filename'])
            series_groups.setdefault(prefix, []).append((idx_num, file_info, cor))

        changes = []   # (file_info, old_text, new_value, series, reason)
        skipped = []   # (file_info, series, reason)

        for prefix, entries in series_groups.items():
            # Sort entries by the trailing numeric index so "neighbour" is
            # the adjacent scan in the same series, not the row above/below
            # the current table sort.
            entries.sort(key=lambda t: t[0])
            n = len(entries)
            if n < 2:
                continue                              # lonely file, nothing to compare

            values = [e[2] for e in entries if e[2] is not None]
            if len(values) < 2:
                # Not enough numeric CORs in this series to compute anything
                for _, fi, c in entries:
                    if c is None:
                        skipped.append((fi, prefix, "series has <2 numeric CORs"))
                continue

            med = _median(values)
            mad = _median([abs(x - med) for x in values])
            thr = min(max_thresh, max(abs_thresh, mad_k * mad))

            # Flag: empty cells + numeric outliers against this series' median
            flagged = set()
            for i, (_, fi, c) in enumerate(entries):
                if c is None:
                    flagged.add(i)
                elif abs(c - med) > thr:
                    flagged.add(i)

            if not flagged:
                continue

            # Replace each flagged entry with avg of its 2 nearest non-flagged
            # neighbours within the SAME series.
            for i in sorted(flagged):
                was_missing = entries[i][2] is None
                left = None
                for j in range(i - 1, -1, -1):
                    if j in flagged or entries[j][2] is None:
                        continue
                    left = entries[j][2]
                    break
                right = None
                for j in range(i + 1, n):
                    if j in flagged or entries[j][2] is None:
                        continue
                    right = entries[j][2]
                    break
                fi = entries[i][1]
                if left is not None and right is not None:
                    if was_missing and abs(left - right) > abs_thresh:
                        skipped.append((fi, prefix,
                                        f"neighbours {left:.2f} / {right:.2f} differ by "
                                        f"{abs(left - right):.2f}  (> {abs_thresh})"))
                        continue
                    replacement = 0.5 * (left + right)
                    reason = f"avg({left:.2f}, {right:.2f})"
                elif left is not None:
                    if was_missing:
                        skipped.append((fi, prefix,
                                        f"only left neighbour known ({left:.2f})"))
                        continue
                    replacement = left
                    reason = f"left only = {left:.2f}"
                elif right is not None:
                    if was_missing:
                        skipped.append((fi, prefix,
                                        f"only right neighbour known ({right:.2f})"))
                        continue
                    replacement = right
                    reason = f"right only = {right:.2f}"
                else:
                    continue
                old_txt = fi['cor_input'].text().strip()
                new_txt = f"{replacement:.2f}"
                fi['cor_input'].setText(new_txt)
                changes.append((fi, old_txt, replacement, prefix, reason))

        # 3) Missing-COR fill. Independent of the outlier loop above.
        # For every selected row still without a valid COR, fill it with the
        # MEAN of CORs in the same series across the WHOLE table (donors can
        # be checked or unchecked, anywhere in the list).
        filled_from_series = []   # (fi, series, value, n_donors)

        # Build series_key → list of numeric CORs across the whole table.
        table_series_cors = {}
        for fi_all in self.batch_file_main_list:
            txt_all = (fi_all['cor_input'].text().strip()
                        if fi_all.get('cor_input') else "")
            try:
                v = float(txt_all)
            except (ValueError, TypeError):
                continue
            key_all = _series_key(fi_all['filename'])[0]
            table_series_cors.setdefault(key_all, []).append(v)

      # Drop any skipped-entry whose reason was "no COR" — it'll be replaced
        # by a fresh verdict from this pass (either filled or truly no donor).
        _missing_reasons = ("series has <2 numeric CORs",
                            "only left neighbour known",
                            "only right neighbour known",
                            "neighbours")  # prefix-match for 'neighbours ... differ'
        skipped = [s for s in skipped
                    if not any(s[2].startswith(pfx) for pfx in _missing_reasons)]

        for file_info, _ in selected:
            current_txt = (file_info['cor_input'].text().strip()
                            if file_info.get('cor_input') else "")
            if current_txt:
                continue   # already has a COR (original or freshly filled)
            series = _series_key(file_info['filename'])[0]
            donors = table_series_cors.get(series, [])
            if not donors:
                skipped.append((file_info, series,
                                "no COR donor in series (whole table)"))
                continue
            mean_val = sum(donors) / len(donors)
            file_info['cor_input'].setText(f"{mean_val:.2f}")
            filled_from_series.append((file_info, series, mean_val, len(donors)))
            changes.append(
                (file_info, "", mean_val, series,
                f"series-mean of {len(donors)} donor(s)")
            )

        if not changes and not skipped:
            self.log_output.append(
              '<span style="color:green;">No COR outliers detected and '
                'no missing CORs to fill.</span>'
            )
            return

        # 4) Persist to rot_cen.json
        data_folder = self.data_path.text().strip()
        for fi, _, newv, _, _ in changes:
          self.cor_data[fi['path']] = f"{newv:.2f}"
        if data_folder:
            self._save_cor_data(data_folder, self.cor_data)

        # 5) Log
        n_fill = len(filled_from_series)
        n_outlier = len(changes) - n_fill
        self.log_output.append(
          f'<span style="color:#8e44ad;">Fix COR Outliers (max Δ = {max_thresh:g} px): '
            f'{n_outlier} outlier(s) replaced, {n_fill} missing filled from '
            f'series mean, {len(skipped)} left unchanged across '
            f'{len(series_groups)} series.</span>'
        )
        for fi, old, newv, series, reason in changes:
            self.log_output.append(
                f'  <b>{fi["filename"]}</b> <span>[{series}]</span>'
              f' : {old or "(empty)"} → {newv:.2f}   [{reason}]'
            )
        for fi, series, reason in skipped:
            self.log_output.append(
              f'<span> <b>{fi["filename"]}</b> [{series}] '
                f'skipped — {reason}</span>'
            )

    def _batch_run_ai_selected(self):
        """Run AI Reco (Try → inference → Full) sequentially on all selected files.
        Unlike Try/Full batch, this one does NOT parallelise on GPUs — each file
        goes through the full AI pipeline one after the other so the torch
      inference step doesn't fight the GPU with concurrent tomocupy jobs."""
        selected_files = [f for f in self.batch_file_main_list if f['checkbox'].isChecked()]
        self._persist_params_for_files([f.get('path') for f in selected_files])
        # Drop auto-skipped small files even if they somehow ended up checked
        # (e.g. user re-checked manually). They're marked as aborted scans and
        # have no COR — including them would wrongly block the run.
        dropped_small = [f for f in selected_files if f.get('skipped_small')]
        if dropped_small:
            selected_files = [f for f in selected_files if not f.get('skipped_small')]
            self.log_output.append(
              f'<span>ignoring {len(dropped_small)} '
                f'small-file row(s) flagged as aborted scans.</span>'
            )
            for fi in dropped_small:
                try:
                    fi['checkbox'].setChecked(False)
                except Exception:
                    pass
        if not selected_files:
            QMessageBox.warning(self, "Warning", "No files selected.")
            return

        # Each phase waits for its own queue to finish before reading the
        # results. With a queue already running the jobs would only be
        # appended to it, the phases would read results that do not exist
        # yet, and Phase B would already have removed the previous AI CORs.
        if self.batch_running:
            QMessageBox.warning(
                self, "Batch running",
                "A batch is already running. Wait for it to finish or Stop it "
                "before starting Batch AI Reco.")
            return

        if not self._ai_model_paths_ok():
            self.log_output.append(
                '<span style="color:red;">Invalid AI model path — check the '
                'FINE / FULL model fields on the AI COR tab.</span>')
            return

        # AI Reco seed policy (per file): row COR if set, else top-bar COR.
        # Validate up front that every selected file will have SOMETHING to
        # seed from — either its own row COR, or the top-bar fallback.
        top_bar_txt = self.cor_input.text().strip()
        top_bar_ok = False
        try:
            float(top_bar_txt)
            top_bar_ok = True
        except (ValueError, TypeError):
            top_bar_ok = False

        # Read phase selection up front so we can validate seeds only when
        # the seed-consuming phase (Try) is actually going to run.
        run_try = self.batch_ai_phase_try.isChecked()
        run_infer = self.batch_ai_phase_infer.isChecked()
        run_full = self.batch_ai_phase_full.isChecked()
        run_tomolog = self.batch_ai_phase_tomolog.isChecked()
        if not any((run_try, run_infer, run_full, run_tomolog)):
            QMessageBox.warning(
                self, "No phase selected",
                "Tick at least one of Try / Infer / Full / TomoLog next to "
                "the Batch AI Reco button."
            )
            return

        # Series grouping helper (same rule as Fix COR Outliers).
        import re as _re
        _IDX_RE = _re.compile(r'^(.*?)[._-]*(\d+)$')

        def _sk(name):
            m = _IDX_RE.match(os.path.splitext(os.path.basename(name))[0])
            return m.group(1) if m else os.path.splitext(os.path.basename(name))[0]

        # Build donor map (whole table) up front — PREVIEW only: we need to
        # know which rows would get auto-filled to validate the run, but we
        # won't actually mutate the table until after the user confirms.
        _series_cors = {}
        for fi_all in self.batch_file_main_list:
            try:
                v = float((fi_all['cor_input'].text().strip()
                            if fi_all.get('cor_input') else ""))
            except (ValueError, TypeError):
                continue
            _series_cors.setdefault(_sk(fi_all['filename']), []).append(v)

        will_auto_fill = []    # (file_info, mean_val)
        missing_seed = []
        for fi in selected_files:
            cur = (fi['cor_input'].text().strip()
                    if fi.get('cor_input') else "")
            try:
                float(cur)
                continue  # already has a COR — nothing to do
            except (ValueError, TypeError):
                pass
            donors = _series_cors.get(_sk(fi['filename']), [])
            if donors:
                will_auto_fill.append((fi, sum(donors) / len(donors)))
            elif not top_bar_ok and self.cor_method_box.currentText() != "auto":
                missing_seed.append(fi['filename'])

        # No hard failure on missing_seed anymore — files without row / top-bar
        # / series donor will be seeded with image_width / 2 further down.
        if missing_seed:
            self.log_output.append(
              f'<span>{len(missing_seed)} file(s) have '
                f'no COR anywhere; they will be seeded with mid-width at '
                f'dispatch time.</span>'
            )

        # Count how many will use the row COR vs the top-bar fallback
        row_cor_count = sum(1 for fi in selected_files
                            if fi.get('cor_input') and fi['cor_input'].text().strip()
                            and fi['cor_input'].text().strip()
                                .replace('.', '', 1).replace('-', '', 1).isdigit())
        seed_summary = (
            f"{row_cor_count} file(s) will use their table COR; "
            f"{len(selected_files) - row_cor_count} will fall back to the top-bar "
          f"({top_bar_txt or 'auto'})."
        )
        fill_summary = (
            f"\n{len(will_auto_fill)} file(s) will be auto-filled from series mean."
            if will_auto_fill else ""
        )

        phases_str = " + ".join(
            p for p, on in [("Try", run_try), ("Infer", run_infer),
                            ("Full", run_full), ("TomoLog", run_tomolog)] if on
        )
        reply = QMessageBox.question(
            self, 'Confirm Batch AI Reco',
            f'Run phases: <b>{phases_str}</b> on '
            f'{len(selected_files)} selected files?\n'
            f'Seed policy per file: row COR if present, else top-bar.\n'
            f'{seed_summary}{fill_summary}',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        # Confirmed → now actually apply the auto-fills so the table reflects
        # what the run will use.
        if will_auto_fill:
            for fi, mean_val in will_auto_fill:
                try:
                  fi['cor_input'].setText(f"{mean_val:.2f}")
                except (RuntimeError, AttributeError):
                    pass
            self.log_output.append(
              f'<span style="color:#8e44ad;">Auto-filled {len(will_auto_fill)} '
                f'missing COR(s) from series mean before AI Reco.</span>'
            )

        num_gpus = self.batch_gpus_per_machine.value()
        machine = self.batch_machine_box.currentText()
        self.log_output.append(
          f'<span style="color:#1a8cff;font-weight:bold;">Batch AI Reco on '
            f'{len(selected_files)} files using {num_gpus} GPU(s) — current GUI '
            f'tab settings apply to every file.</span>'
        )

        # Every file needs a seed COR that tomocupy's AI can refine around.
        # Precedence: row COR > top-bar COR > centre of the image width
        # (read from /exchange/data.shape[2] of the source H5).
        # Previously logged one line PER file that fell back to mid-width,
        # which produced hundreds of near-identical lines on a big batch.
        # Collect them and summarise instead.
        midwidth_seeded = []       # [(basename, mid_val), ...]
        for fi in selected_files:
            row_txt = fi['cor_input'].text().strip() if fi.get('cor_input') else ""
            try:
                float(row_txt)
                continue    # already a valid seed
            except (ValueError, TypeError):
                pass
            # No row value — try top-bar, then middle-of-width.
            if top_bar_ok:
                fi['cor_input'].setText(top_bar_txt)
                continue
            mid = self._middle_of_width(fi.get('path'))
            if mid is not None:
                fi['cor_input'].setText(f"{mid:.1f}")
                midwidth_seeded.append((os.path.basename(fi["path"]), mid))
        if midwidth_seeded:
            # Group by the mid-width value so "1061 files at 808.0" is one
            # line, not 1061. Different detector widths get their own lines.
            from collections import Counter
            by_val = Counter(round(v, 1) for _, v in midwidth_seeded)
            parts = ", ".join(f"{n} file(s) at {v:.1f}"
                              for v, n in sorted(by_val.items()))
            self.log_output.append(
                f'<span>AI seed fallback (mid-width): '
                f'{parts}</span>'
            )

        self._batch_active = True
        data_folder = self.data_path.text().strip()
        failed_inf = []      # set by Phase B (or left empty if skipped)
        # Phase B (AI COR) now runs try + AI in a single tomocupy call, so a
        # separate Phase A would just redo the try. Skip Phase A automatically
        # whenever Phase B is on to avoid burning GPU time twice.
        skip_try_for_ai = run_try and run_infer
        try:
            # ── Phase A: multi-GPU try reconstructions ───────────────
            if run_try and not skip_try_for_ai:
                self.log_output.append(
                  '<span style="color:#1a8cff;">── Phase A: TRY reconstructions '
                    '(parallel across GPUs)…</span>'
                )
                QApplication.processEvents()
                self._run_batch_with_queue(selected_files, recon_type='try',
                                            num_gpus=num_gpus, machine=machine)
            elif skip_try_for_ai:
                self.log_output.append(
                  '<span>── Phase A (Try) skipped — '
                    'Phase B (AI COR) will run try + inference in one call.</span>'
                )
            else:
                self.log_output.append(
                  '<span>── Phase A (Try) skipped — '
                    'using existing try_center TIFFs.</span>'
                )

            # ── Phase B: tomocupy try + AI COR (one file per GPU slot) ─
            if run_infer:
                self.log_output.append(
                  f'<span style="color:#1a8cff;">── Phase B: Try + AI COR — '
                    f'{len(selected_files)} file(s), {num_gpus} GPU slot(s). '
                    f'Row COR is used as the AI seed; the AI refines around it.</span>'
                )
                QApplication.processEvents()
                # Remove every selected file's previous AI result up front: a
                # job that is skipped (VRAM check, Stop) or fails must not
                # leave last run's center_of_rotation.txt to be read as new.
                self._infer_ok = set()
                phase_b_start = time.time()
                for fi in selected_files:
                    pf = fi.get('path') or fi.get('file')
                    if not pf:
                        continue
                    tdir = os.path.join(self._recon_folder(data_folder), "try_center",
                                        os.path.splitext(os.path.basename(pf))[0])
                    try:
                        for stale in (os.path.join(tdir, 'center_of_rotation.txt'),
                                      os.path.join(tdir, 'test_results.json')):
                            if os.path.exists(stale):
                                os.remove(stale)
                    except OSError as e:
                        self.log_output.append(
                            f'<span style="color:orange;"> could not remove old '
                            f'{stale}: {e}</span>')
                self._run_batch_with_queue(selected_files, recon_type='infer',
                                            num_gpus=num_gpus, machine=machine)

                # ─── The ONE place that writes AI CORs back to the table ───
                # Scan column 1 (filename) to find the row, then setText on
                # cellWidget(row, 2). No stored widget references, no lambda
                # captures, no cross-thread state.
                inferred = 0
                for fi in selected_files:
                    proj_file = fi.get('path') or fi.get('file')
                    if not proj_file:
                        continue
                    basename = os.path.basename(proj_file)
                    proj_name = os.path.splitext(basename)[0]
                    cor_txt = os.path.join(
                        self._recon_folder(data_folder), "try_center",
                        proj_name, 'center_of_rotation.txt')

                    # Read the AI's answer. Delegating to the shared helper
                    # so there is ONE place that knows the file holds every
                    # tied-max candidate (one per line) and we must return
                    # the MEAN — not the last line. The previous inline
                    # `float(raw[-1].split()[-1])` here silently gave Phase
                    # C the smallest tied candidate (e.g. 807.5 instead of
                    # tomocupy's 818.25 mean on sample 724).
                    if os.path.normpath(proj_file) not in self._infer_ok:
                        failed_inf.append(basename)
                        self.log_output.append(
                            f'<span style="color:red;"> {basename}: AI job did not '
                            f'complete in this run (skipped or failed); COR not '
                            f'updated</span>'
                        )
                        continue
                    if not os.path.exists(cor_txt):
                        failed_inf.append(basename)
                        self.log_output.append(
                            f'<span style="color:red;"> {basename}: '
                            f'no center_of_rotation.txt</span>'
                        )
                        continue
                    if os.path.getmtime(cor_txt) < phase_b_start - 5:
                        failed_inf.append(basename)
                        self.log_output.append(
                            f'<span style="color:red;"> {basename}: '
                            f'center_of_rotation.txt is from an earlier run; '
                            f'COR not updated</span>'
                        )
                        continue
                    ai_cor = self._read_ai_cor_from_try_dir(proj_file)
                    if ai_cor is None:
                        failed_inf.append(basename)
                        self.log_output.append(
                          f'<span style="color:red;"> {basename}: '
                            f'could not parse {cor_txt}</span>'
                        )
                        continue

                    ok, score = self._ai_score_ok(proj_file)
                    if not ok:
                        failed_inf.append(basename)
                        self._set_status_by_filename(
                            basename, f"AI uncertain ({score:.2f})", status_col=3,
                            filename_col=1, color="red")
                        self.log_output.append(
                            f'<span style="color:red;"> {basename}: AI uncertain — COR '
                            f'{ai_cor:.2f} has score {score:.2f} (< '
                            f'{self.ai_min_score.value():.2f}); not written, no Full</span>')
                        continue

                    txt = f"{ai_cor:.2f}"
                    if score is not None:
                        self.log_output.append(
                            f'<span> {basename}: AI score {score:.2f}</span>')

                    # Find the row by scanning column 1 directly. This is the
                    # authoritative lookup — ignores fi['row'] entirely.
                    row_found = -1
                    for r in range(self.batch_file_main_table.rowCount()):
                        item = self.batch_file_main_table.item(r, 1)
                        if item and item.text() == basename:
                            row_found = r
                            break
                    if row_found < 0:
                        self.log_output.append(
                          f'<span style="color:red;"> {basename}: '
                            f'row not found in table</span>'
                        )
                        continue

                    cell_w = self.batch_file_main_table.cellWidget(row_found, 2)
                    if cell_w is None:
                        self.log_output.append(
                          f'<span style="color:red;"> {basename}: '
                            f'no widget at row {row_found} col 2</span>'
                        )
                        continue
                    old_txt = cell_w.text().strip()
                    cell_w.setText(txt)
                    cell_w.setModified(True)
                    # Force the widget AND the table to repaint right now —
                    # over SSH X11 / pyqtgraph fallback, scheduled paints
                    # often don't fire until the queue loop yields enough.
                    cell_w.repaint()
                    self.batch_file_main_table.viewport().update()
                    QApplication.sendPostedEvents()
                    QApplication.processEvents()
                    # Keep the file_info dict and the global cor_data in sync
                    fi['cor_input'] = cell_w   # refresh stale ref, just in case
                    self.cor_data[proj_file] = txt
                    inferred += 1
                    if old_txt == txt:
                        self.log_output.append(
                          f'<span> {basename}: '
                            f'{txt} (unchanged)</span>'
                        )
                    else:
                        self.log_output.append(
                          f'<span style="color:#1a8cff;"> {basename}: '
                          f'{old_txt or "(empty)"} → {txt}</span>'
                        )

                # Final blanket repaint so any deferred paint events flush
                # before the user's eyes see the table.
                self.batch_file_main_table.viewport().update()
                self.batch_file_main_table.repaint()
                QApplication.sendPostedEvents()
                QApplication.processEvents()

                if data_folder:
                    self._save_cor_data(data_folder, self.cor_data)
                self.log_output.append(
                    f'<span style="color:#1a8cff;"> Phase B done: {inferred} succeeded, '
                    f'{len(failed_inf)} failed.</span>'
                )
            else:
                self.log_output.append(
                  '<span>── Phase B (Infer) skipped — '
                    'Full will use CORs already in the table.</span>'
                )

            # ── Phase C: multi-GPU full reconstructions ──────────────
            if run_full:
                self.log_output.append(
                  '<span style="color:#1a8cff;">── Phase C: FULL reconstructions '
                    '(parallel across GPUs)…</span>'
                )
                QApplication.processEvents()
                # Only run full on files where inference actually produced a COR
                # (or all files if Phase B was skipped — trust the existing CORs).
                good_for_full = [fi for fi in selected_files
                                if os.path.basename(fi.get('path') or '')
                                    not in set(failed_inf)]
                self._run_batch_with_queue(good_for_full, recon_type='full',
                                            num_gpus=num_gpus, machine=machine)
            else:
                self.log_output.append(
                  '<span>── Phase C (Full) skipped.</span>'
                )

            # ── Phase D (optional): upload reconstructions to TomoLog ──
            if run_tomolog:
                self._wait_auto_crop()   # upload the cropped volumes, not files being rewritten
                self.log_output.append(
                  '<span style="color:#1a8cff;">── Phase D: TomoLog upload '
                    '(sequential, one file at a time)…</span>'
                )
                QApplication.processEvents()
                uploaded = 0
                upload_failed = []
                for fi in good_for_full:
                    fpath = fi.get('path') or fi.get('file')
                    if not fpath:
                        continue
                    # Only upload files whose Full completed successfully. Check
                    # the table status text we set after Phase C.
                    base = os.path.basename(fpath)
                    try:
                        r = self._find_row_by_filename(base)
                        st = self.batch_file_main_table.item(r, 3) if r is not None else None
                        status_txt = (st.text() if st else "").lower()
                    except Exception:
                        status_txt = ""
                    if "fail" in status_txt or "skip" in status_txt:
                        upload_failed.append(base + " (no full recon)")
                        continue
                    try:
                        self._set_status_by_filename(
                            base, "Uploading…",
                            status_col=3, filename_col=1, color="#8e44ad"
                        )
                    except RuntimeError:
                        pass
                    QApplication.processEvents()
                    try:
                        self._run_tomolog_for_file(fpath)
                        uploaded += 1
                        try:
                            self._set_status_by_filename(
                                base, "Uploaded",
                                status_col=3, filename_col=1, color="#27ae60"
                            )
                        except RuntimeError:
                            pass
                    except Exception as e:
                        upload_failed.append(f"{base} ({e})")
                        try:
                            self._set_status_by_filename(
                                base, "Upload failed",
                                status_col=3, filename_col=1, color="#c0392b"
                            )
                        except RuntimeError:
                            pass
                    QApplication.processEvents()
                self.log_output.append(
                  f'<span style="color:#1a8cff;"> Phase D done: {uploaded} uploaded, '
                    f'{len(upload_failed)} failed.</span>'
                )
        finally:
            self._batch_active = False

        self.log_output.append(
          '<span style="color:green;font-weight:bold;">Batch AI Reco finished.</span>'
        )

    def _batch_run_full_selected(self):
        """Run full reconstruction on all selected files with GPU queue management"""
        selected_files = [f for f in self.batch_file_main_list
                            if f['checkbox'].isChecked() and not f.get('skipped_small')]
        self._persist_params_for_files([f.get('path') for f in selected_files])
        machine = self.batch_machine_box.currentText()

        if not selected_files:
            QMessageBox.warning(self, "Warning", "No files selected.")
            return

        num_gpus = self.batch_gpus_per_machine.value()
        machine_text = f" on {machine}" if machine != "Local" else ""

        reply = QMessageBox.question(
            self, 'Confirm Batch Full Reconstruction',
            f'Run full reconstruction on {len(selected_files)} selected files{machine_text}?\n'
            f'Using {num_gpus} GPU(s) in parallel.\nThis may take a long time.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )

        if reply == QMessageBox.No:
            return

        self._run_batch_with_queue(selected_files, recon_type='full', num_gpus=num_gpus, machine=machine)

  #=========helper to update table based on filename========================
    def _get_full_recon_status(self, file_path):
        """Return (status_text, status_color) for the full reconstruction of
        ``file_path``. Handles the tomocupy default H5 output as well as the
        legacy TIFF directory.
        """
        try:
            table_folder = self.data_path.text()
            if not table_folder:
                return "Done full", "green"
            filename = os.path.basename(file_path)
            proj_name = os.path.splitext(filename)[0]
            info = self._resolve_full_recon(table_folder, proj_name)
            if info['kind'] and info['range'] is not None:
                n1, n2 = info['range']
                return f"Full {n1}-{n2}", "green"
            if info['kind']:
              return f"Full ({info['kind']})", "green"
            return "Done full", "green"
        except Exception:
            return "Done full", "green"

    def _set_status_by_filename(self, filename, text, status_col=3, filename_col=1, color=None):
        table = self.batch_file_main_table
        row = self._find_row_by_filename(filename, filename_col=filename_col)
        if row is None:
            return False  # not found (maybe list refreshed)

        item = table.item(row, status_col)
        if item is None:
            item = QTableWidgetItem()
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)  # optional
            table.setItem(row, status_col, item)
        if color is not None:
            self.batch_file_main_list[row]['recon_status'] = color
            checkbox_widget = self.batch_file_main_table.cellWidget(row, 0)
            if checkbox_widget:
                checkbox_widget.setStyleSheet(f"QWidget {{ border-left: 6px solid {color}; }}")
            status_item = QTableWidgetItem(text)
            self.batch_file_main_table.setItem(row, 3, status_item)
            self.batch_file_main_list[row]['status'] = text
        return True

    def _run_batch_with_queue(self, selected_files, recon_type, num_gpus, machine):
        """
        Run batch reconstructions with GPU queue management.
        Sets _batch_active so row-click events during the queue do NOT
        swap in each row's saved params — the current GUI tab settings
        (ring correction, phase, geometry, performance, ...) are used
        uniformly for every file in this batch.
        """
        self._batch_active = True
        self.log_output.append(
            f'<span style="color:magenta;">DEBUG: Starting {recon_type} batch, '
            f'batch_running={self.batch_running}</span>'
        )
        self.log_output.append(
          '<span>⚙️ Using current GUI tab settings for every file in this batch.</span>'
        )

        # A running queue owns one machine's GPU slots: jobs for another
        # machine cannot share them (they would wait for, and be numbered by,
        # the first machine's GPUs).
        if self.batch_running and machine != getattr(self, "batch_current_machine", machine):
            self.log_output.append(
                f'<span style="color:red;">A batch is running on '
                f'{self.batch_current_machine}; these {len(selected_files)} job(s) for '
                f'{machine} were not added. Wait for it to finish or Stop it, then '
                f'start again.</span>')
            QMessageBox.warning(
                self, "Batch running",
                f"A batch is running on {self.batch_current_machine}.\n"
                f"Wait for it to finish or Stop it before starting jobs on {machine}.")
            return

        if (self._tg_mode() and selected_files and recon_type in ("try", "full")
                and not self.tg_panel.preflight(selected_files[0].get("path") or selected_files[0].get("file"),
                                                recon_type)):
            # tomograd mode: the tabs' config is checked once (same for every file) before anything is queued
            self._batch_active = False
            return
        jobs_to_add = [(f, recon_type, machine) for f in selected_files]

        # Mark all jobs as queued
        for f, _, _ in jobs_to_add:
            try:
                self._set_status_by_filename(
                    os.path.basename(f["filename"]), "Queued", status_col=3, filename_col=1, color="blue"
                )
            except RuntimeError:
                pass

        # If queue is already running, just add to it
        if self.batch_running:
            self.batch_job_queue.extend(jobs_to_add)
            self.batch_total_jobs += len(selected_files)
            self.log_output.append(
              f'<span style="color:blue;">➕ Added {len(selected_files)} job(s) to running queue</span>'
            )
            return

        # Start new queue
        self.batch_running = True
        self.batch_job_queue = jobs_to_add
        self.batch_running_jobs = {}
        self.batch_available_gpus = list(range(num_gpus))
        self.batch_current_machine = machine
        self.batch_current_num_gpus = num_gpus

        self.batch_total_jobs = len(selected_files)
        self.batch_completed_jobs = 0

        self.log_output.append(
          f'<span style="color:blue;">Starting batch queue: {len(self.batch_job_queue)} jobs, {num_gpus} GPU(s)</span>'
        )

        QApplication.processEvents()

        progress_window_opened = False  #gate progress window

        # Keep processing until queue is empty and all jobs are done.
        # Previously this loop logged a "Queue loop: N queued, M running"
        # line on EVERY iteration (every ~200 ms), flooding the log with
        # hundreds of identical heartbeats. Only log when the counters
        # actually change — the queue-overview window is the live view.
        _last_counts = None
        while self.batch_job_queue or self.batch_running_jobs:
            counts = (len(self.batch_job_queue),
                      len(self.batch_running_jobs),
                      len(self.batch_available_gpus))
            if counts != _last_counts:
                self.log_output.append(
                    f'<span>🔄 Queue: '
                    f'{counts[0]} queued, {counts[1]} running, '
                    f'{counts[2]} GPUs free</span>')
                _last_counts = counts
            QApplication.processEvents()

            # Start new jobs if GPUs are available and jobs are queued
            while self.batch_available_gpus and self.batch_job_queue:
                gpu_id = self.batch_available_gpus.pop(0)
                file_info, job_recon_type, job_machine = self.batch_job_queue.pop(0)

                try:
                    self._set_status_by_filename(
                        os.path.basename(file_info["filename"]),
                        f"Running on {job_machine} GPU {gpu_id}",
                        status_col=3,
                        filename_col=1,
                        color="yellow"
                    )
                except RuntimeError:
                    pass

                QApplication.processEvents()

                # capture return value (process) and validate it
                try:
                    process = self._start_batch_job_async(file_info, job_recon_type, gpu_id, job_machine)  
                except Exception as e:
                    self.log_output.append(
                      f'<span style="color:red;">Failed to start job for {file_info.get("filename","?")}: {e}</span>'
                    )
                    # Put GPU back and mark failed
                    self.batch_available_gpus.append(gpu_id)
                    self.batch_available_gpus.sort()
                    try:
                        self._set_status_by_filename(
                            os.path.basename(file_info["filename"]), "Ready", 3, 1, color="red"
                        )
                    except RuntimeError:
                        pass
                    continue  # <<< CHANGED: continue queue

                if process is None or not isinstance(process, QProcess):
                    # Process is None when job is skipped (e.g., missing COR)
                    # The specific reason was already logged in _start_batch_job_async
                    self.batch_available_gpus.append(gpu_id)
                    self.batch_available_gpus.sort()
                    try:
                        self._set_status_by_filename(os.path.basename(file_info["filename"]), "Skipped", 3, 1, color="gray")
                    except RuntimeError:
                        pass
                    # Count as completed to keep progress accurate
                    self.batch_completed_jobs += 1
                    continue

                # open progress window ONLY after first process starts successfully
                if not progress_window_opened:
                    self.progress_window.batch_progress_bar.setValue(0)
                    self.progress_window.batch_queue_label.setText(f"Queue: {len(self.batch_job_queue)} jobs waiting")
                    self.progress_window.batch_status_label.setText("Running batch jobs…")
                    self.progress_window.show()
                    progress_window_opened = True
                    #enable Stop button in the progress window
                    try:
                        self.progress_window.set_running(True)
                    except Exception:
                        pass

                self.batch_running_jobs[gpu_id] = (process, file_info, job_recon_type)

                self.log_output.append(
                  f'<span style="color:blue;">GPU {gpu_id}: Started {job_recon_type} - {file_info["filename"]} '
                    f'(Running: {len(self.batch_running_jobs)}, Queued: {len(self.batch_job_queue)})</span>'
                )

            # Check for completed jobs
            completed_gpus = []
            for gpu_id, (process, file_info, job_recon_type) in list(self.batch_running_jobs.items()):
                if process.state() == QProcess.NotRunning:
                    exit_code = process.exitCode()
                    self.batch_completed_jobs += 1

                    try:
                        if exit_code == 0:
                            # Set status based on reconstruction type
                            if job_recon_type == 'try':
                                status_text = "Done try"
                                status_color = "orange"
                            elif job_recon_type == 'infer':
                                # Only set status here. The actual COR cell
                                # write is done by a single clean pass at the
                                # end of Phase B (see _batch_run_ai_selected)
                                # so there's exactly one update path and no
                                # stale-widget races. Phase B only trusts
                                # center_of_rotation.txt of jobs recorded here.
                                status_text = "Inferred"
                                status_color = "#27ae60"
                                ok_path = file_info.get("path") or file_info.get("file")
                                if ok_path:
                                    self._infer_ok.add(os.path.normpath(ok_path))
                            else:  # full
                                # Check output directory for actual slice numbers
                                status_text, status_color = self._get_full_recon_status(file_info["filename"])
                                self._queue_auto_crop(file_info.get("path") or file_info.get("file"))

                            self._set_status_by_filename(
                                os.path.basename(file_info["filename"]),
                                status_text,
                                status_col=3,
                                filename_col=1,
                                color=status_color
                            )
                            self.log_output.append(f'<span style="color:green;">GPU {gpu_id} finished {job_recon_type}: {file_info["filename"]}</span>')
                        else:
                            self._set_status_by_filename(
                                os.path.basename(file_info["filename"]),
                                f"{job_recon_type.capitalize()} Failed",
                                status_col=3,
                                filename_col=1,
                                color="red"
                            )
                            self.log_output.append(f'<span style="color:red;">GPU {gpu_id} failed {job_recon_type}: {file_info["filename"]}</span>')
                    except RuntimeError:
                        self.log_output.append(
                          f'<span>GPU {gpu_id} finished: {file_info["filename"]} (widget deleted)</span>'
                        )

                    completed_gpus.append(gpu_id)

            # Free up completed GPUs
            for gpu_id in completed_gpus:
                del self.batch_running_jobs[gpu_id]
                self.batch_available_gpus.append(gpu_id)
                self.batch_available_gpus.sort()

            # Update progress
            progress = int((self.batch_completed_jobs / self.batch_total_jobs) * 100) if self.batch_total_jobs else 0

            if progress_window_opened:
                self.progress_window.batch_progress_bar.setValue(progress)
                active_gpus = sorted(self.batch_running_jobs.keys())
                gpu_status = f"GPUs: {active_gpus}" if active_gpus else "GPUs: idle"
                self.progress_window.batch_status_label.setText(
                    f"Completed {self.batch_completed_jobs}/{self.batch_total_jobs} | {gpu_status} | Queue: {len(self.batch_job_queue)}"
                )
                self.progress_window.batch_queue_label.setText(f"Queue: {len(self.batch_job_queue)} jobs waiting")

            if self.batch_running_jobs:
                # wait 0.2 s in an event loop (was time.sleep: the GUI froze 5 times per second)
                self._idle_wait(200)
            else:
                QApplication.processEvents()

        # Finalize
        if progress_window_opened:
            self.progress_window.batch_progress_bar.setValue(100)
            self.progress_window.batch_status_label.setText("Batch completed.")
            self.progress_window.batch_queue_label.setText("Queue: 0 jobs waiting")

            self.log_output.append(f'<span style="color:green;">Batch queue finished: {self.batch_completed_jobs} files completed</span>')

        # Reset batch running flag so new batches can start
        self.batch_running = False
        self._batch_active = False   # re-enable per-scan param load/save on clicks
        self.log_output.append('<span style="color:blue;">batch_running set to False, ready for new batch</span>')


    def _idle_wait(self, ms):
        """Wait ``ms`` while the event loop keeps running (repaints, clicks, process output)."""
        loop = QEventLoop()
        QTimer.singleShot(int(ms), loop.quit)
        loop.exec_()

    def _show_job_queue(self):
        """Open (or bring to front) the batch job-queue overview window.
        Instantiated lazily so the GUI starts fast; the window observes
        self.batch_job_queue / self.batch_running_jobs on a 1 s timer
        and never mutates them."""
        if self._job_queue_window is None:
            self._job_queue_window = JobQueueWindow(self, self)
        w = self._job_queue_window
        w.show()
        w.raise_()
        w.activateWindow()
        # Force an immediate refresh so the user sees state the moment
        # the window paints (rather than waiting for the first timer tick).
        w.refresh()

    def _batch_stop_queue(self):
        """Immediately stop the batch queue and kill all running jobs."""

        # Nothing to stop
        if not getattr(self, "batch_running", False):
            return

        # ===== CRITICAL: stop scheduling FIRST =====
        self.batch_running = False
        self._batch_active = False   # re-enable per-scan param load/save on clicks

        # ===== Kill all running processes =====
        from .tomograd_jobs import stop_process
        for gpu_id, (process, file_info, job_recon_type) in list(self.batch_running_jobs.items()):
            try:
                # terminate (process group in tomograd mode) -> kill after a grace period, without blocking
                process.setProperty("tg_cancelled", True)
                stop_process(process)
            except Exception:
                pass

            # Update table status
            try:
              self._set_status_by_filename(file_info['filename'],text="Cancelled batch",color='red')
            except Exception:
                pass

            self.log_output.append(
              f'<span style="color:orange;">Cancelled job on GPU {gpu_id}: '
              f'{file_info.get("filename", "")}</span>'
            )

        # ===== Cancel queued (not yet started) jobs =====
        for file_info, job_recon_type, job_machine in self.batch_job_queue:
            try:
              self._set_status_by_filename(file_info['filename'],text="Cancelled batch",color='red')
            except Exception:
                pass

        # ===== Clear internal state =====
        self.batch_job_queue.clear()
        self.batch_running_jobs.clear()

        # ===== Reset MAIN GUI =====
        #self.batch_stop_btn.setEnabled(False)
        #self.batch_progress_bar.setValue(0)
        #self.batch_status_label.setText("Batch stopped")
        #self.batch_queue_label.setText("Queue: 0 jobs waiting")

        # ===== Mirror state to PROGRESS WINDOW =====
        try:
            if hasattr(self, "progress_window") and self.progress_window is not None:
                self.progress_window.set_running(False)
                self.progress_window.set_progress(0)
                self.progress_window.set_status("Batch stopped")
                self.progress_window.set_queue(0)
        except Exception:
            pass

        self.log_output.append(
          '<span style="color:orange;">Batch queue stopped by user</span>'
        )
            
    def _start_batch_job_async(self, file_info, recon_type, gpu_id, machine):
        """
        Start a reconstruction job asynchronously
        Returns: QProcess object
        """
        file_path = file_info['path']
        filename = os.path.basename(file_path)

        # One-shot VRAM guard — refuse to submit onto a GPU that would OOM.
        # Runs once per job at dispatch time (no polling loop). When it says
        # no, we return None so the dispatcher marks the job "Skipped" and
        # moves on rather than crashing the reconstruction.
        if not self._check_gpu_vram(gpu_id, machine, filename):
            return None

        # AI COR: launch tomocupy in try mode with the built-in AI center
        # finder. Tomocupy runs the try recon, executes the AI inference on
        # the cached slices, and writes center_of_rotation.txt inside the
        # try output dir. The batch collector reads that file to fill in the
        # table + feed Full.
        if recon_type == 'infer':
            if not self._ai_model_paths_ok():
                self.log_output.append(
                  f'<span style="color:red;">AI model path invalid for {filename} '
                  f'— check the FINE / FULL model fields on the AI COR tab.</span>'
                )
                return None
            data_folder = self.data_path.text().strip()
            proj_name = os.path.splitext(filename)[0]
            try_dir = os.path.join(self._recon_folder(data_folder), "try_center", proj_name)
            for stale in (os.path.join(try_dir, "center_of_rotation.txt"),
                          os.path.join(try_dir, "test_results.json")):
                if os.path.exists(stale):
                    try:
                        os.remove(stale)
                    except OSError:
                        pass

            # Per-file COR seed: row first, top-bar fallback (same policy
            # as the try phase).
            row_cor = ""
            if file_info.get('cor_input') is not None:
                try:
                    row_cor = file_info['cor_input'].text().strip()
                except Exception:
                    row_cor = ""
            seed = row_cor or self.cor_input.text().strip()
            try:
                float(seed)
            except (ValueError, TypeError):
                seed = ""

            recon_way = self.recon_way_box.currentText()
            if self.use_conf_box.isChecked():
                config_text = self.config_editor_try.toPlainText()
                temp_conf = os.path.join(self.data_path.text(),
                                        f"temp_infer_gpu{gpu_id}.conf")
                with open(temp_conf, "w") as f:
                    f.write(config_text)
                cmd = [self._recon_exe(), str(recon_way),
                      "--reconstruction-type", "try",
                      "--config", temp_conf,
                      "--file-name", file_path,
                      "--rotation-axis-auto", "auto"]
                if seed:
                    cmd += ["--rotation-axis", seed]
            else:
                cmd = [self._recon_exe(), str(recon_way),
                      "--reconstruction-type", "try",
                      "--file-name", file_path,
                      "--rotation-axis-auto", "auto"]
                if seed:
                    cmd += ["--rotation-axis", seed]
                cmd += self._gather_params_args()
                cmd += self._gather_rings_args()
                cmd += self._gather_bhard_args()
                cmd += self._gather_phase_args()
                cmd += self._gather_Geometry_args()
                cmd += self._gather_Data_args()
                cmd += self._gather_Performance_args()

            # AI flags must be applied AFTER params so they win argparse's
            # last-value-wins tie-break (otherwise --rotation-axis-method
            # from the Reconstruction tab would silently override "ai").
            cmd = self._apply_ai_cor(cmd)

            cmd = self._get_batch_machine_command(cmd, machine, gpu_id)
            p = QProcess(self)
            p.setProcessChannelMode(QProcess.SeparateChannels)
            p.readyReadStandardOutput.connect(
                lambda proc=p, fn=filename: self._on_process_output(proc, fn, is_error=False)
            )
            p.readyReadStandardError.connect(
                lambda proc=p, fn=filename: self._on_process_output(proc, fn, is_error=True)
            )
            if machine == "Local":
                env = QProcessEnvironment.systemEnvironment()
                env.insert("CUDA_VISIBLE_DEVICES", str(gpu_id))
                env.insert("HDF5_USE_FILE_LOCKING", "FALSE")
                p.setProcessEnvironment(env)
            if cmd and cmd[0] != "env":
                cmd = ["env", "HDF5_USE_FILE_LOCKING=FALSE"] + list(cmd)
            # Log the exact command line we're about to spawn so the user
            # can verify every tab setting reached tomocupy. One line per
            # job, prefixed with the file name so parallel GPU slots stay
            # grep-able in the log.
            self.log_output.append(
                f'<span style="color:#6c3483;">[cmd/{filename}]</span> '
                + " ".join(str(a) for a in cmd)
            )
            p.start(str(cmd[0]), [str(a) for a in cmd[1:]])
            if not p.waitForStarted(5000):
                self.log_output.append(
                    f'<span style="color:red;">AI COR job failed to start for {filename}</span>'
                )
                return None
            self.log_output.append(
              f'<span style="color:blue;">GPU {gpu_id} Try+AI-COR start: {filename} '
                f'(PID {p.processId()})</span>'
            )
            return p

        # properly read method text from combo box
        if recon_type == 'try':
            recon_way = self.recon_way_box.currentText()
            rec_method = self.cor_method_box.currentText()
            # Per-file seed: row COR first, top-bar fallback. This matters for
            # Batch AI Reco where each file gets its own starting guess.
            row_cor = ""
            if file_info.get('cor_input') is not None:
                try:
                    row_cor = file_info['cor_input'].text().strip()
                except Exception:
                    row_cor = ""
            cor_val = row_cor or self.cor_input.text().strip()
            if rec_method == 'manual':
                try:
                    cor = float(cor_val)
                except ValueError:
                    self.log_output.append(
                      f'<span style="color:red;">Invalid COR "{cor_val}" for {filename}, skipping</span>'
                    )
                    return None  #return None to indicate failure

        elif recon_type == 'full':
            # Same file about to be rewritten by tomocupy — release the
            # viewer's H5 handle if it points at this dataset, and let an
            # automatic crop of its previous volume finish first.
            self._wait_auto_crop(file_path)
            self._release_full_h5_for_write(file_path)
            recon_way = self.recon_way_box_full.currentText()
            cor_val = file_info['cor_input'].text().strip()
            rec_method = self.cor_full_method.currentText()

            if not cor_val:
                # Fall back to the top-bar Try COR input so batches don't
                # skip files that never had a per-row COR filled in.
                fallback = self.cor_input.text().strip()
                if fallback:
                    cor_val = fallback
                    file_info['cor_input'].setText(cor_val)   # reflect in the table
                    self.log_output.append(
                      f'<span style="color:orange;">No row COR for {filename}, '
                        f'using Try-bar COR = {cor_val}</span>'
                    )
                else:
                    self.log_output.append(
                      f'<span style="color:orange;">No COR value in batch table '
                        f'for {filename} and Try-bar is empty, skipping</span>'
                    )
                    return None

            try:
                cor = float(cor_val)
            except ValueError:
                self.log_output.append(
                  f'<span style="color:red;">Invalid COR value "{cor_val}" for {filename}, skipping</span>'
                )
                # Return None to skip this job - queue will handle it
                return None
        else:
            self.log_output.append(
              f'<span style="color:red;">Unknown recon_type "{recon_type}"</span>'
            )
            return None  

        # Build command
        if self.use_conf_box.isChecked():
            config_editor = self.config_editor_try if recon_type == 'try' else self.config_editor_full
            config_text = config_editor.toPlainText()

            temp_conf = os.path.join(self.data_path.text(), f"temp_{recon_type}_gpu{gpu_id}.conf")
            with open(temp_conf, "w") as f:
                f.write(config_text)

            #always build cmd deterministically
            if rec_method == "manual":
                cmd = [
                    self._recon_exe(), str(recon_way),
                    "--reconstruction-type", recon_type,
                    "--config", temp_conf,
                    "--file-name", file_path,
                    "--rotation-axis-auto", "manual",
                    "--rotation-axis", str(cor)
                ]
            else:
                cmd = [
                    self._recon_exe(), str(recon_way),
                    "--reconstruction-type", recon_type,
                    "--config", temp_conf,
                    "--file-name", file_path,
                    "--rotation-axis-auto", "auto"
                ]
        else:
            if rec_method == "manual":
                cmd = [
                    self._recon_exe(), str(recon_way),
                    "--reconstruction-type", recon_type,
                    "--file-name", file_path,
                    "--rotation-axis-auto", rec_method,
                    "--rotation-axis", str(cor)
                ]
            else:
                cmd = [
                    self._recon_exe(), str(recon_way),
                    "--reconstruction-type", recon_type,
                    "--file-name", file_path,
                    "--rotation-axis-auto", "auto"
                ]
            # Append tabs selections
            cmd += self._gather_params_args()
            cmd += self._gather_rings_args()
            cmd += self._gather_bhard_args()
            cmd += self._gather_phase_args()
            cmd += self._gather_Geometry_args()        
            cmd += self._gather_Data_args()                
            cmd += self._gather_Performance_args()           
        self.log_output.append(f'{cmd}')    

        # <<< FIX: assign wrapped cmd (previously return value was ignored)
        cmd = self._get_batch_machine_command(cmd, machine, gpu_id)

        # Check if user wants terminal window for remote jobs
        use_terminal = self.batch_use_terminal.isChecked() and machine != "Local"

        if use_terminal:
            # Open in separate terminal window (xterm, gnome-terminal, etc.)
            # Use xterm with -hold to keep window open after completion
            terminal_cmd = ["xterm", "-hold", "-title", f"Reconstruction: {filename}", "-e"] + cmd
            cmd = terminal_cmd

        # Create and configure process
        p = QProcess(self)

        if use_terminal:
            # Terminal handles output display, just need basic channel mode
            p.setProcessChannelMode(QProcess.ForwardedChannels)
        else:
            # Capture output to display in log
            p.setProcessChannelMode(QProcess.SeparateChannels)
            # Connect output signals to display in log
            p.readyReadStandardOutput.connect(
                lambda proc=p, fn=filename: self._on_process_output(proc, fn, is_error=False)
            )
            p.readyReadStandardError.connect(
                lambda proc=p, fn=filename: self._on_process_output(proc, fn, is_error=True)
            )

        # Set CUDA_VISIBLE_DEVICES for GPU assignment (local only)
        if machine == "Local":
            env = QProcessEnvironment.systemEnvironment()
            env.insert("CUDA_VISIBLE_DEVICES", str(gpu_id))
            env.insert("HDF5_USE_FILE_LOCKING", "FALSE")
            p.setProcessEnvironment(env)

        # Also wrap with `env HDF5_USE_FILE_LOCKING=FALSE` at the shell level
        # in case the QProcess environment insert gets dropped somewhere.
        if cmd and cmd[0] != "env":
            cmd = ["env", "HDF5_USE_FILE_LOCKING=FALSE"] + list(cmd)

        # Log the exact command (including every --flag that reached tomocupy)
        # before spawning so the user can audit what the GUI actually sent.
        self.log_output.append(
            f'<span style="color:#6c3483;">[cmd/{filename}]</span> '
            + " ".join(str(a) for a in cmd)
        )

        # Start process (tomograd mode, local: in its own process group so Stop ends all of it)
        if machine == "Local" and not use_terminal and self._tg_mode():
            from .tomograd_jobs import session_cmd
            cmd = session_cmd(cmd)
        p.start(str(cmd[0]), [str(a) for a in cmd[1:]])

        # Wait a moment for process to actually start
        if not p.waitForStarted(5000):  # Wait up to 5 seconds
            self.log_output.append(
              f'<span style="color:red;">Process failed to start for {filename}</span>'
            )
            return None

        self.log_output.append(
          f'<span style="color:blue;">Process started successfully for {filename} (PID: {p.processId()})</span>'
        )
        return p

    # Lines from tomocupy's stdout that we DON'T need to repeat in the GUI
    # log. They still reach the launching terminal (sys.stdout/sys.stderr)
    # for anyone debugging — we just stop them from drowning the log widget.
    # - "key: value" lines are tomocupy's full args dump, ~100 lines per
    #   invocation, and we already print the exact command via [cmd/<file>].
    # - "queue size NNN | |...| X.X%" are the per-chunk progress bars.
    # - "Saving log at …" / "Clearing the output folder" / rm-cannot-remove
    #   are startup noise.
    _ANSI_RE = __import__("re").compile(r"\x1b\[[0-9;?]*[A-Za-z]")
    _TS_RE = __import__("re").compile(
        r"^\d{4}-\d{2}-\d{2} (\d{2}:\d{2}:\d{2})(?:,\d+)? - ")
    _PROGRESS_RE = __import__("re").compile(
        r"queue size\s*\d+\s*\|\s*(.*?)\s*\|.*\|\s*([\d.]+)%")
    # tomograd >= 2026-12: "reconstruction [####----] 50.0% | 1213/2426 slices | 9.8 slices/s | elapsed 2m04s | ETA 2m03s"
    _TG_PROGRESS_RE = __import__("re").compile(
        r"(reconstruction|staging pass) \[[#-]*\]\s*([\d.]+)%\s*\|\s*(\d+)/(\d+) (\w+)"
        r"(?:.*?elapsed ([\dhms?]+))?(?:.*?ETA ([\dhms?]+))?")

    def _show_run_progress(self, name, label, pct, detail=""):
        """Update the completion bar under the log (``pct`` in 0..100)."""
        bar = getattr(self, "run_progress", None)
        if bar is None:
            return
        try:
            bar.setVisible(True)
            bar.setValue(int(round(10 * max(0.0, min(100.0, pct)))))
            bar.setFormat(f"{name}: {label} {pct:.1f} %" + (f" | {detail}" if detail else ""))
        except RuntimeError:          # widget deleted (window closing)
            pass

    def _hide_run_progress(self):
        bar = getattr(self, "run_progress", None)
        if bar is None:
            return
        try:
            if not any(True for _ in (getattr(self, "process", None) or [])):
                bar.setVisible(False)
                bar.setValue(0)
                bar.setFormat("")
        except RuntimeError:
            pass

    _TOMOCUPY_NOISE_PATTERNS = (
        __import__("re").compile(r"^\s*rm: cannot remove "),
        __import__("re").compile(r"^\s*Downsample factor is \d+\. No resizing applied"),
        __import__("re").compile(r"^\s*Requantizing using \d+ bits"),
    )

    def _on_process_output(self, process, filename, is_error=False):
        """Show a reconstruction's stdout / stderr in the GUI log, and copy
        it unchanged to the terminal tomogui was started from.

        tomocupy colours its log lines (and logs to stderr), draws a progress
        bar with carriage returns and starts with a ~100-line settings list.
        In the log: colour codes are removed and the line is coloured by its
        level, the time stamp is shortened, progress is shown every 10 %, and
        the settings list is one line unless *All output* is ticked."""
        import sys
        import html
        if is_error:
            data = bytes(process.readAllStandardError()).decode(errors="ignore")
            sink = sys.stderr
        else:
            data = bytes(process.readAllStandardOutput()).decode(errors="ignore")
            sink = sys.stdout
        if not data:
            return
        try:
            sink.write(data)
            sink.flush()
        except (OSError, ValueError):
            pass

        st = getattr(process, "_tg_out", None)
        if st is None:
            st = {"buf": {False: "", True: ""}, "dump": False, "dump_n": 0, "pct": {}}
            try:
                process._tg_out = st
            except Exception:
                pass
        import re
        text = (st["buf"][is_error] + data).replace("\r\n", "\n")
        parts = re.split(r"[\r\n]", text)
        st["buf"][is_error] = parts.pop()          # unfinished line
        show_all = bool(getattr(self, "log_all_box", None) and self.log_all_box.isChecked())
        base = html.escape(os.path.basename(filename))
        out = []
        for raw in parts:
            if "\x1b[91m" in raw or "\x1b[41m" in raw:
                color = "red"
            elif "\x1b[33m" in raw:
                color = "darkorange"
            else:
                color = None                     # theme text colour
            line = self._ANSI_RE.sub("", raw).rstrip()
            if not line.strip():
                continue
            mg = self._TG_PROGRESS_RE.search(line)
            if mg:
                label, pct = mg.group(1), float(mg.group(2))
                detail = f"{mg.group(3)}/{mg.group(4)} {mg.group(5)}"
                if mg.group(6):
                    detail += f" | elapsed {mg.group(6)}"
                if mg.group(7):
                    detail += f" | ETA {mg.group(7)}"
                self._show_run_progress(base, label, pct, detail)
                step = int(pct // 10)
                if st["pct"].get(label) == step and not show_all:
                    continue
                st["pct"][label] = step
                out.append(("#1a8cff", f"{label} {pct:.0f} % ({detail})"))
                continue
            m = self._PROGRESS_RE.search(line)
            if m:
                label, pct = m.group(1) or "progress", float(m.group(2))
                self._show_run_progress(base, label, pct)
                step = int(pct // 10)
                if st["pct"].get(label) == step:
                    continue
                st["pct"][label] = step
                out.append(("#1a8cff", f"{label} {pct:.0f} %"))
                continue
            line = self._TS_RE.sub(r"\1 ", line)
            low = line.lower()
            if "status start" in low and "tomocupy" in low:
                st["dump"], st["dump_n"] = True, 0
                if not show_all:
                    continue
            elif st["dump"]:
                if "status end" in low and "tomocupy" in low:
                    st["dump"] = False
                    if not show_all:
                        out.append((None, f"(tomocupy settings: {st['dump_n']} lines, "
                                            f"shown with All output)"))
                        continue
                else:
                    st["dump_n"] += 1
                    if not show_all:
                        continue
            elif not show_all and any(pt.search(line) for pt in self._TOMOCUPY_NOISE_PATTERNS):
                continue
            if color is None and re.search(r"Traceback|Error|error:|Killed|No such file", line):
                color = "red"
            out.append((color, line))
        for color, line in out:
            style = f' style="color:{color};"' if color else ""
            self.log_output.append(f'<span{style}>[{base}] {html.escape(line)}</span>')

    def _set_cor_cell(self, file_info, cor_val):
        """Robustly update a batch-table row's COR cell. Returns True iff
        at least one widget was actually updated. Always logs what happened
        so the user can see whether the AI value reached the cell or not."""
        base = os.path.basename(file_info.get('filename', '') or '')
        try:
            txt = f"{float(cor_val):.2f}"
        except (ValueError, TypeError):
            self.log_output.append(
                f'<span style="color:red;"> COR {base}: invalid value '
                f'{cor_val!r} from AI — cell NOT updated</span>'
            )
            return False

        old_txt = ""
        widgets_seen = 0
        widgets_written = 0
        w = file_info.get('cor_input')
        if w is not None:
            widgets_seen += 1
            try:
                old_txt = w.text().strip()
                w.setText(txt)
                widgets_written += 1
            except RuntimeError as e:
                self.log_output.append(
                  f'<span style="color:red;"> COR {base}: stored '
                    f'widget is dead ({e}) — falling through to live '
                    f'cellWidget lookup</span>'
                )
        # Always also try the live cellWidget by row lookup.
        try:
            r = self._find_row_by_filename(base)
        except Exception:
            r = None
        if r is not None:
            live_w = self.batch_file_main_table.cellWidget(r, 2)
            if live_w is not None and live_w is not w:
                widgets_seen += 1
                try:
                    if not old_txt:
                        old_txt = live_w.text().strip()
                    live_w.setText(txt)
                    widgets_written += 1
                except RuntimeError as e:
                    self.log_output.append(
                      f'<span style="color:red;"> COR {base}: live '
                        f'cellWidget setText failed ({e})</span>'
                    )

        if widgets_written == 0:
            self.log_output.append(
              f'<span style="color:red;"> COR {base}: no writable '
                f'widget found (file_info[\'cor_input\']={w!r}, row={r!r}) '
                f'— UI cell NOT updated. AI value was {txt}.</span>'
            )
            return False

        path = file_info.get('path')
        if path:
            self.cor_data[path] = txt

        try:
            unchanged = (old_txt and
                            abs(float(old_txt) - float(txt)) < 1e-6)
        except (ValueError, TypeError):
            unchanged = False
        if unchanged:
            self.log_output.append(
              f'<span> COR {base}: AI returned '
                f'the same value ({txt}) as was already in the cell '
                f'[{widgets_written}/{widgets_seen} widget(s) updated]</span>'
            )
        elif old_txt:
            self.log_output.append(
              f'<span style="color:#1a8cff;"> COR {base}: '
                f'{old_txt} → {txt} '
                f'[{widgets_written}/{widgets_seen} widget(s) updated]</span>'
            )
        else:
            self.log_output.append(
              f'<span style="color:#1a8cff;"> COR {base}: '
                f'(empty) → {txt} '
                f'[{widgets_written}/{widgets_seen} widget(s) updated]</span>'
            )
        QApplication.processEvents()
        return True

    # ===== THEME METHODS =====

    def _toggle_theme(self):
        """Toggle between bright and dark themes"""
        self.theme_manager.toggle_theme()

    _LOG_COLORS = {
        # colour in the code: (light theme, dark theme)
        "red": ("#c62828", "#ff6b6b"),
        "orange": ("#e65100", "#ffb74d"),
        "darkorange": ("#e65100", "#ffb74d"),
        "#b26a00": ("#b26a00", "#ffb74d"),
        "green": ("#1b5e20", "#69f0ae"),
        "#2e7d32": ("#1b5e20", "#69f0ae"),
        "#27ae60": ("#1b5e20", "#69f0ae"),
        "blue": ("#0d47a1", "#64b5f6"),
        "#1a8cff": ("#0d47a1", "#64b5f6"),
        "#00796b": ("#004d40", "#4db6ac"),
        "#00838f": ("#006064", "#4dd0e1"),
        "#6a1b9a": ("#4a148c", "#ce93d8"),
        "#6c3483": ("#4a148c", "#ce93d8"),
        "#8e44ad": ("#4a148c", "#ce93d8"),
        "magenta": ("#880e4f", "#ff80ab"),
        "#c62828": ("#b71c1c", "#ff6b6b"),
        "#26a69a": ("#00695c", "#64ffda"),
        "#ff8c00": ("#e65100", "#ffb74d"),
        "#666": ("#333333", "#c0c0c0"),
    }
    _LOG_COLOR_RE = __import__("re").compile(r'color:\s*([#\w]+)\s*;')

    def _log_colors(self, text):
        if not isinstance(text, str) or "color:" not in text:
            return text
        try:
            dark = self.theme_manager.get_current_theme() == "dark"
        except Exception:
            dark = False
        def sub(m):
            pair = self._LOG_COLORS.get(m.group(1).lower())
            return f"color:{pair[1] if dark else pair[0]};" if pair else m.group(0)
        return self._LOG_COLOR_RE.sub(sub, text)

    def _restyle_accents(self, theme_name):
        """Buttons / check boxes / labels that set their own text colour get
        a version of it readable on the theme's background."""
        dark = theme_name == "dark"
        for w in self.findChildren((QPushButton, QCheckBox, QLabel)):
            css = w.property("_tg_css")
            if css is None:
                css = w.styleSheet()
                if "color:" not in css.replace(" ", ""):
                    continue
                w.setProperty("_tg_css", css)
            def sub(m):
                pair = self._LOG_COLORS.get(m.group(1).lower())
                return f"color:{pair[1] if dark else pair[0]};" if pair else m.group(0)
            # only text colour, not border / background colours
            w.setStyleSheet(self._ACCENT_RE.sub(sub, css))

    _ACCENT_RE = __import__("re").compile(r'(?<![-\w])color:\s*([#\w]+)\s*;')

    def _on_theme_changed(self, theme_name):
        """Callback when theme changes - update UI elements"""
        self._restyle_accents(theme_name)
        if hasattr(self, 'claude'):
            self.claude.apply_theme()
        # Update theme toggle button icon
        if theme_name == 'bright':
            self.theme_toggle_btn.setText("")
        else:
            self.theme_toggle_btn.setText("")

        # Update canvas background
        if VISPY_AVAILABLE and hasattr(self, 'canvas'):
            bg_color = 'black' if theme_name == 'dark' else 'white'
            self.canvas.bgcolor = bg_color
            self.canvas.update()
        elif not VISPY_AVAILABLE and hasattr(self, '_pg_layout'):
            self._pg_layout.setBackground('k' if theme_name == 'dark' else 'w')

        # Refresh current image if available
        if self._current_img is not None:
            self.refresh_current_image()

    # ===== MACHINE CONFIGURATION METHODS =====

    def _get_config_path(self):
        """Get path to machine configuration file"""
        config_dir = os.path.expanduser("~/.tomogui")
        os.makedirs(config_dir, exist_ok=True)
        return os.path.join(config_dir, "machine_config.json")

    def _load_machine_config(self):
        """Load machine configuration from file"""
        config_path = self._get_config_path()
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Could not load machine config: {e}")
        return {}

    def _save_machine_config(self, config):
        """Save machine configuration to file"""
        config_path = self._get_config_path()
        try:
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Could not save machine config: {e}")

    def _populate_machine_list(self):
        """Populate the machine dropdown with Local + configured machines"""
        current = self.batch_machine_box.currentText()
        self.batch_machine_box.clear()

        # Always include Local
        machines = ["Local"]

        # Add configured machines
        if self.machine_config:
            machines.extend(sorted(self.machine_config.keys()))

        self.batch_machine_box.addItems(machines)

        # Restore previous selection if it still exists
        if current and current in machines:
            self.batch_machine_box.setCurrentText(current)
        else:
            self.batch_machine_box.setCurrentText("Local")

    def _open_machine_settings(self):
        """Open the machine settings dialog"""
        dialog = MachineSettingsDialog(self, self.machine_config)
        if dialog.exec_() == QDialog.Accepted:
            self.machine_config = dialog.get_config()
            self._save_machine_config(self.machine_config)
            self._populate_machine_list()  # Refresh the dropdown
            self.log_output.append('<span style="color:green;">Machine settings saved</span>')

    # ===== CLAUDE CODE PANEL =====

    def _claude_scratch_dir(self):
        """Where Claude writes test reconstructions: <recon>/claude_scratch,
        or ~/.tomogui/claude_scratch when the recon folder isn't writable."""
        recon = self._recon_folder()
        for d in ([os.path.join(recon, "claude_scratch")] if recon else []) + \
                 [os.path.expanduser("~/.tomogui/claude_scratch")]:
            try:
                os.makedirs(d, exist_ok=True)
                return d
            except OSError:
                continue
        return os.path.expanduser("~")

    def _save_view_png(self, path):
        """Write the image currently in the viewer (with its contrast) as a
        PNG of at most 512 px (image tokens scale with pixel count)."""
        img = getattr(self, "_current_img", None)
        if img is None:
            return False
        a = np.asarray(img, dtype=np.float32)
        step = max(1, int(np.ceil(max(a.shape) / 512)))
        a = a[::step, ::step]
        lo = self.vmin if self.vmin is not None else float(np.percentile(a, 1))
        hi = self.vmax if self.vmax is not None else float(np.percentile(a, 99))
        a = np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)
        Image.fromarray((a * 255).astype(np.uint8)).save(path)
        return True

    def _claude_context(self, fresh):
        """State block for Claude, the GUI log lines added since the last
        message (the last few for a new conversation), Claude's working
        directory and the directories it may read."""
        import shlex
        data_folder = self.data_path.text().strip()
        recon = self._recon_folder()
        scratch = self._claude_scratch_dir()
        lines = ["[TomoGUI state]",
                 f"data folder: {data_folder or '(none)'}",
                 f"recon folder: {recon or '(none)'}",
                 f"scratch folder (write test output here): {scratch}",
                 f"GPU for Try: CUDA_VISIBLE_DEVICES={self.cuda_box_try.value()}"]

        tomocupy = shutil.which("tomocupy")
        machine = self.batch_machine_box.currentText()
        if tomocupy:
            lines.append(f"tomocupy: {tomocupy}")
        elif machine == "Local":
            lines.append("tomocupy: not found on PATH (the tomogui conda env provides it)")
        else:
            cfg = self.machine_config.get(machine, {})
            lines.append(f"tomocupy: not on PATH here; the GUI's batch machine is {machine} "
                         f"(ssh {cfg.get('username', '')}@{cfg.get('hostname', machine)}, "
                         f"conda env {cfg.get('conda_env', '?')})")
        lines.append(f"reconstruction backend: {self.recon_backend_box.currentText()} "
                     f"(executable {self._recon_exe()})")

        path = self.highlight_scan
        if path:
            row = next((fi for fi in self.batch_file_main_list if fi.get('path') == path), None)
            row_cor = ""
            try:
                row_cor = row['cor_input'].text().strip() if row else ""
            except (KeyError, RuntimeError):
                pass
            lines.append(f"highlighted dataset: {path}")
            lines.append(f"  COR in table: {row_cor or '(none)'}; COR in Try field: "
                         f"{self.cor_input.text().strip() or '(none)'} "
                         f"({self.cor_method_box.currentText()})")
            bv = self._blocked_views.get(os.path.normpath(path))
            if bv:
                lines.append(f"  detected blocked views: {bv}")
            cor = None
            for txt in (self.cor_input.text().strip(), row_cor):
                try:
                    cor = float(txt)
                    break
                except ValueError:
                    continue
            cmd = self._try_cmd_from_gui(path, cor)
            cmd = self._inject_blocked_views(self._inject_recon_folder(cmd, proj_file=path))
            cmd = self._adapt_backend_cmd(cmd, warn=False)
            lines.append("Try command with the current GUI parameters:")
            lines.append("  " + shlex.join(cmd))
        else:
            lines.append("highlighted dataset: (none)")

        checked = [os.path.basename(fi.get('path') or fi.get('filename', ''))
                   for fi in self.batch_file_main_list if fi['checkbox'].isChecked()]
        if checked:
            more = f" … (+{len(checked) - 30})" if len(checked) > 30 else ""
            lines.append(f"checked datasets ({len(checked)}): {', '.join(checked[:30])}{more}")

        view_png = os.path.join(scratch, "current_view.png")
        try:
            if self._save_view_png(view_png):
                lines.append(f"current view: {view_png} ({self.filename_label.text() or 'image'})")
        except (OSError, ValueError):
            pass

        lines.append("[/TomoGUI state]")

        log = self.log_output.toPlainText().splitlines()
        mark = getattr(self, "_claude_log_mark", 0)
        new = log[-8:] if fresh or mark > len(log) else log[mark:][-15:]
        self._claude_log_mark = len(log)
        return "\n".join(lines), "\n".join("  " + l for l in new), scratch, [data_folder, recon]

    def _apply_claude_spec(self, spec):
        """Apply a ``tomogui`` block from Claude: set/untick flags, set the
        COR, optionally start a reconstruction."""
        say = lambda msg, color="#6a1b9a": self.log_output.append(
            f'<span style="color:{color};">Claude: {msg}</span>')
        dicts = [self.param_widgets, self.rings_widgets, self.bhard_widgets,
                 self.phase_widgets, self.Geometry_widgets, self.data_widgets,
                 self.perf_widgets]
        for flag, value in (spec.get("set") or {}).items():
            entry = next((d[flag] for d in dicts if flag in d), None)
            if entry is None:
                say(f"{flag} is not a GUI parameter — ignored", "orange")
                continue
            kind, w, cb, _default = entry
            was = self._get_widget_value(kind, w) if (cb is None or cb.isChecked()) else "(off)"
            if value is None:
                if cb is not None:
                    cb.setChecked(False)
                say(f"{flag}: {was} → (off)")
                continue
            if cb is not None:
                cb.setChecked(True)
            self._set_widget_value(kind, w, value)
            now = self._get_widget_value(kind, w)
            if kind == "combo" and str(now) != str(value):
                say(f"{flag}: '{value}' is not one of the GUI's choices — left at {now}", "orange")
            else:
                say(f"{flag}: {was} → {now}")

        cor = spec.get("cor")
        path = self.highlight_scan
        if cor is not None:
            try:
                cor = float(cor)
            except (TypeError, ValueError):
                say(f"invalid COR {cor!r}", "red")
                cor = None
        if cor is not None and path:
            txt = f"{cor:g}"
            self.cor_input.setText(txt)
            self.cor_method_box.setCurrentText("manual")
            self.cor_full_method.setCurrentText("manual")
            row = next((fi for fi in self.batch_file_main_list if fi.get('path') == path), None)
            if row is not None:
                try:
                    row['cor_input'].setText(txt)
                except (KeyError, RuntimeError):
                    pass
            self.cor_data[path] = txt
            self._save_cor_data(self.data_path.text().strip(), self.cor_data)
            say(f"COR for {os.path.basename(path)} → {txt}")

        run = spec.get("run")
        if run == "try":
            self.try_reconstruction()
        elif run == "full" and path:
            self.full_reconstruction(explicit_file=path, explicit_cor=cor)

    def _open_chatbot(self):
        """Open the Claude-powered chatbot dialog (or raise it if already open)."""
        if self._chatbot_dialog is None:
            self._chatbot_dialog = ChatBotDialog(self, self.theme_manager)
        self._chatbot_dialog.show()
        self._chatbot_dialog.raise_()
        self._chatbot_dialog.activateWindow()


if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    w = TomoGUI()
    w.show()
    sys.exit(app.exec_())



class _TomogradHost:
    """Hooks of the tomograd tabs into TomoGUI (file list, COR field, viewer, log)."""

    def __init__(self, gui):
        self.g = gui

    def current_file(self):
        return self.g.highlight_scan

    def current_cor(self):
        try:
            return float(self.g.cor_input.text().strip())
        except (ValueError, AttributeError):
            return None

    def set_cor(self, c):
        self.g.cor_input.setText(f"{float(c):.2f}")
        try:
            self.g.cor_method_box.setCurrentText("manual")
        except Exception:
            pass
        # the Full button reads the COR column of the file's row
        row = self.g.highlight_row
        w = (self.g.batch_file_main_table.cellWidget(row, 2)
             if row is not None else None)
        if w is not None and hasattr(w, "setText"):
            w.setText(f"{float(c):.2f}")
        self.g.log_output.append(f"COR set to {float(c):.2f} (Try field and the file's COR column)")

    def log(self, html_text):
        self.g.log_output.append(html_text)

    def show_images(self, paths, title):
        self.g._tg_show_images(paths, title)

    def device(self):
        """Explicit device ($TOMOGRAD_AGENT_DEVICE) or None: then :meth:`gpu_index` is resolved in the helper
        process (cuda:N when CUDA has it, else tomograd's automatic choice), so TomoGUI never touches CUDA."""
        return os.environ.get("TOMOGRAD_AGENT_DEVICE") or None

    def gpu_index(self):
        try:
            return int(self.g.cuda_box_try.value())
        except Exception:
            return None

    def recon_folder(self, f=None):
        return self.g._recon_folder(self.g.data_path.text().strip() or None)

    def config_dir(self):
        rf = self.recon_folder()
        if not rf:
            return os.path.join(os.path.expanduser("~"), ".tomogui", "tomograd")
        return os.path.join(rf, "tomograd_configs")

    def params_dir(self):
        return self.g.data_path.text().strip()

    def output_path(self, f, fmt):
        stem = os.path.join(self.recon_folder() or (os.path.dirname(f) + "_rec"),
                            f"{os.path.splitext(os.path.basename(f))[0]}_rec")
        return {"hdf5": stem + ".h5", "zarr": stem + ".zarr", "ome-zarr": stem + ".zarr"}.get(fmt, stem)

    def auto_nsino(self):
        box = getattr(self.g, "auto_nsino_box", None)
        return bool(box is not None and box.isChecked())


class _ZarrVolume:
    """Read-only zarr volume with the small h5py-like surface the viewer uses
    (``vol['/exchange/data'][i]``, ``close()``)."""

    def __init__(self, arr):
        self._arr = arr

    def __getitem__(self, key):
        return self._arr

    def close(self):
        pass


def _open_zarr_volume(path):
    """Level-0 array of a zarr / OME-Zarr store, or None (zarr missing / not 3-D)."""
    try:
        import zarr
    except ImportError:
        return None
    try:
        node = zarr.open(path, mode="r")
        if hasattr(node, "shape"):
            arr = node
        else:
            arr = None
            ms = (node.attrs.asdict() if hasattr(node.attrs, "asdict") else dict(node.attrs))
            ms = ms.get("multiscales") or (ms.get("ome") or {}).get("multiscales")
            if ms:
                arr = node[ms[0]["datasets"][0]["path"]]
            else:
                for name in ("0", "volume", "exchange/data", "data"):
                    try:
                        arr = node[name]
                        break
                    except Exception:
                        continue
        if arr is None or len(arr.shape) != 3:
            return None
        return _ZarrVolume(arr)
    except Exception:
        return None



class NodeTableDialog(QDialog):
    """Editable table of the Multi node layout: one row per host, a Use tick, the host name and its GPU indices
    (comma separated; empty = one rank, tomograd picks the GPU). Read / written as the 'host:gpu,gpu ...' string
    tomogui-tomograd --hosts takes; unticked rows are kept in the string as '#host:gpus' so they come back."""

    def __init__(self, parent=None, spec="", known_hosts=()):
        super().__init__(parent)
        self.setWindowTitle("Multi node: hosts and GPUs")
        self.resize(460, 320)
        lay = QVBoxLayout(self)
        info = QLabel("One MPI rank per GPU; empty GPUs = every idle GPU of the host. Before each run the hosts "
                      "are checked: unreachable hosts and busy GPUs are skipped and the slices are shared by the "
                      "rest. Needs passwordless ssh between the hosts, the same conda env on every host and the "
                      "data and Recon Folder on a shared filesystem.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Use", "Host", "GPUs (e.g. 0,1; empty = idle ones)"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table, 1)
        rows = self.parse(spec)
        if not rows:
            rows = [(False, h, "") for h in known_hosts]
        for use, host, gpus in rows:
            self.add_row(host, gpus, use)
        btns = QHBoxLayout()
        add = QPushButton("Add host")
        add.clicked.connect(lambda: self.add_row("", "", True))
        rm = QPushButton("Remove selected")
        rm.clicked.connect(self.remove_selected)
        btns.addWidget(add)
        btns.addWidget(rm)
        btns.addStretch(1)
        self.total = QLabel("")
        btns.addWidget(self.total)
        lay.addLayout(btns)
        ok_row = QHBoxLayout()
        ok_row.addStretch(1)
        ok = QPushButton("OK")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        ok_row.addWidget(ok)
        ok_row.addWidget(cancel)
        lay.addLayout(ok_row)
        self.table.itemChanged.connect(lambda *_: self._update_total())
        self._update_total()

    @staticmethod
    def parse(spec):
        """'tomo2:1 #tomo4:1 tomo5:0,1' -> [(True, 'tomo2', '1'), (False, 'tomo4', '1'), (True, 'tomo5', '0,1')]"""
        import re
        out = []
        for item in [x for x in re.split(r"[\s+;]+", re.sub(r"[\'\"`]", " ", spec or "")) if x]:
            use = not item.startswith("#")
            host, _, g = item.lstrip("#").partition(":")
            if host:
                out.append((use, host, g))
        return out

    def add_row(self, host, gpus, use=True):
        r = self.table.rowCount()
        self.table.insertRow(r)
        chk = QTableWidgetItem()
        chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        chk.setCheckState(Qt.Checked if use else Qt.Unchecked)
        self.table.setItem(r, 0, chk)
        self.table.setItem(r, 1, QTableWidgetItem(str(host)))
        self.table.setItem(r, 2, QTableWidgetItem(str(gpus)))
        if not host:
            self.table.editItem(self.table.item(r, 1))

    def remove_selected(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self._update_total()

    def rows(self):
        out = []
        for r in range(self.table.rowCount()):
            host = (self.table.item(r, 1).text() if self.table.item(r, 1) else "").strip()
            gpus = (self.table.item(r, 2).text() if self.table.item(r, 2) else "").replace(" ", "").strip(",")
            use = self.table.item(r, 0) is not None and self.table.item(r, 0).checkState() == Qt.Checked
            if host:
                out.append((use, host, gpus))
        return out

    def _update_total(self):
        n = sum(max(1, len([g for g in gp.split(",") if g])) for use, _, gp in self.rows() if use)
        h = sum(1 for use, _, _ in self.rows() if use)
        self.total.setText(f"{n} rank(s) on {h} host(s)")

    def spec(self):
        return " ".join(("" if use else "#") + host + (f":{gpus}" if gpus else "") for use, host, gpus in self.rows())

    @staticmethod
    def active(spec):
        """Only the ticked hosts of a spec (what is passed to --hosts)."""
        return " ".join(h + (f":{g}" if g else "") for use, h, g in NodeTableDialog.parse(spec) if use)
