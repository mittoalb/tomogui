"""Tests of the tomograd-native mode (schema-generated tabs, config round trip,
validation feedback, the tomogui-tomograd runner) and of the backend resolution.

Run in the tomograd conda env:  QT_QPA_PLATFORM=offscreen pytest tests/
Tests that need tomograd / PyQt5 are skipped when those are missing.
"""
import copy
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tomogui import headless as H


# ---------------------------------------------------------------------------
# backend / executable resolution (no tomograd needed)
# ---------------------------------------------------------------------------

def test_recon_exe_tomocupy_on_path_is_bare_name(monkeypatch):
    monkeypatch.delenv("TOMOCUPY_EXE", raising=False)
    monkeypatch.setattr(H.shutil, "which", lambda n: "/opt/x/bin/" + n)
    assert H.recon_exe("tomocupy") == "tomocupy"          # unchanged command line


def test_recon_exe_tomocupy_field_env_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(H.shutil, "which", lambda n: None)
    monkeypatch.setenv("TOMOCUPY_EXE", "/env/tomocupy")
    assert H.recon_exe("tomocupy", tomocupy_exe="/field/tomocupy") == "/field/tomocupy"
    assert H.recon_exe("tomocupy") == "/env/tomocupy"
    monkeypatch.delenv("TOMOCUPY_EXE")
    monkeypatch.setattr(H.Path, "home", staticmethod(lambda: tmp_path))
    assert H.recon_exe("tomocupy") == "tomocupy"
    exe = tmp_path / "miniconda3" / "envs" / "tomocupy" / "bin" / "tomocupy"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert H.recon_exe("tomocupy") == str(exe)


def test_recon_exe_tomograd_modes(monkeypatch):
    monkeypatch.setattr(H.shutil, "which", lambda n: None)
    assert os.path.basename(H.recon_exe("tomograd")) == "tomogui-tomograd"
    monkeypatch.setenv("TOMOGRAD_TOMOCUPY_EXE", "/x/tomograd-tomocupy")
    assert H.recon_exe("tomograd-tomocupy") == "/x/tomograd-tomocupy"
    for n in ("tomocupy", "/a/tomograd-tomocupy", "/b/tomogui-tomograd"):
        assert H.is_recon_exe(n)
    assert not H.is_recon_exe("tomolog")
    with pytest.raises(ValueError):
        H.resolve_backend("bogus")


def test_headless_tomograd_base_cmd(tmp_path):
    s = H.Session(data_folder=str(tmp_path), backend="tomograd", tomograd_config="/c.yaml")
    cmd = H._base_cmd("/d/scan.h5", "try", s)
    assert os.path.basename(cmd[0]) == "tomogui-tomograd"
    assert cmd[-2:] == ["--tomograd-config", "/c.yaml"]


# ---------------------------------------------------------------------------
# tomograd-dependent tests
# ---------------------------------------------------------------------------

tg = pytest.importorskip("tomograd")
pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication  # noqa: E402

from tomogui import tomograd_backend as TB  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    from tomograd.io.synthetic import simulate_dataset
    d = tmp_path_factory.mktemp("data")
    p = str(d / "synth_scan.h5")
    simulate_dataset(p, n_slices=8, n_cols=96, n_angles=121, center=49.0)
    return p


class Host:
    def __init__(self, f=None, out=None):
        self.f, self.out, self.cor, self.logs = f, out, None, []

    def current_file(self):
        return self.f

    def current_cor(self):
        return self.cor

    def set_cor(self, c):
        self.cor = c

    def log(self, t):
        self.logs.append(t)

    def show_images(self, paths, title):
        self.shown = paths

    def device(self):
        return "cpu"

    def config_dir(self):
        return os.path.join(self.out, "tomograd_configs")

    def params_dir(self):
        return self.out

    def output_path(self, f, fmt):
        return os.path.join(self.out, "scan_rec.h5")

    def auto_nsino(self):
        return False


def _panel(host=None):
    from tomogui.tomograd_tabs import TomogradPanel
    return TomogradPanel(host or Host())


def test_tabs_generated_from_schema(app):
    from tomogui.tomograd_tabs import TAB_ORDER
    p = _panel()
    assert list(p.tabs) == TAB_ORDER
    # every schema property of the main sections has a widget (or is handled elsewhere)
    for sec in ("input", "preprocessing", "geometry", "output", "runtime"):
        for k in TB.section_props(sec):
            key = f"{sec}.{k}"
            from tomogui.tomograd_tabs import EXCLUDE
            if key in EXCLUDE:
                continue
            assert key in p.fields or key in p.methods or any(
                f.startswith(key + ".") for f in p.fields), key
    # method selectors list exactly what the schema allows
    rr = p.methods["preprocessing.ring_removal"]
    enum = TB.section_props("preprocessing")["ring_removal"]["anyOf"][0]["properties"]["method"]["enum"]
    assert [rr.combo.itemData(i) for i in range(rr.combo.count())] == enum
    # parameter widgets from describe(): units and required flags
    ph = p.methods["preprocessing.phase_retrieval"]
    ph.combo.setCurrentIndex(ph.combo.findData("paganin"))
    assert {"distance", "energy", "delta_beta"} <= set(ph.params)
    assert ph.params["energy"].spec.unit == "keV"
    assert ph.params["distance"].spec.unit == "mm"         # shown in mm, stored in m
    assert ph.params["delta_beta"].spec.required
    # algorithm: choices from the schema; switching rebuilds the parameters
    algos = TB.section_props("reconstruction")["algorithm"]["enum"]
    assert [p.algorithm.combo.itemData(i) for i in range(p.algorithm.combo.count())] == algos
    p.algorithm.combo.setCurrentIndex(p.algorithm.combo.findData("sirt"))
    assert "projector" in p.algorithm.params and "iterations" in p.algorithm.params
    # nothing is an override at the defaults
    p2 = _panel()
    assert p2.overrides() == {}


def test_new_method_appears_without_gui_changes(app, monkeypatch):
    sch = copy.deepcopy(TB.schema())
    rr = sch["properties"]["preprocessing"]["properties"]["ring_removal"]["anyOf"][0]
    rr["properties"]["method"]["enum"].append("brand_new")
    monkeypatch.setitem(TB._cache, "schema", sch)
    monkeypatch.setitem(TB._cache, "describe:ring_removal:brand_new", {
        "summary": "a method tomograd added later",
        "params": [{"name": "strength", "type": "number", "default": 0.5, "unit": "px",
                    "description": "how strong", "min": 0.0}]})
    p = _panel()
    sel = p.methods["preprocessing.ring_removal"]
    sel.combo.setCurrentIndex(sel.combo.findData("brand_new"))
    assert "strength" in sel.params and sel.params["strength"].spec.unit == "px"
    sel.params["strength"].widget.setText("0.9")
    assert p.overrides()["preprocessing.ring_removal"] == {"method": "brand_new", "params": {"strength": 0.9}}


def _set_some(p):
    p.methods["preprocessing.ring_removal"].combo.setCurrentIndex(
        p.methods["preprocessing.ring_removal"].combo.findData("sort"))
    p.methods["preprocessing.ring_removal"].params["size"].widget.setValue(31) \
        if hasattr(p.methods["preprocessing.ring_removal"].params["size"].widget, "setValue") \
        else p.methods["preprocessing.ring_removal"].params["size"].widget.setText("31")
    ph = p.methods["preprocessing.phase_retrieval"]
    ph.combo.setCurrentIndex(ph.combo.findData("paganin"))
    ph.params["energy"].widget.setText("25")
    ph.params["distance"].widget.setText("150")            # mm
    ph.params["delta_beta"].widget.setText("200")
    p.algorithm.params["filter"].set("hann")
    p.algorithm.params["cutoff"].widget.setText("0.8")
    p.fields["input.rows"].widget.setText("[2, 6]")
    p.fields["output.dtype"].set("float32")
    p.fields["preprocessing.minus_log"].set(False)


def test_state_round_trip(app):
    p = _panel()
    _set_some(p)
    ov = p.overrides()
    assert ov["reconstruction.filter"] == "hann"
    assert ov["reconstruction.params.cutoff"] == 0.8
    assert ov["input.rows"] == [2, 6]
    assert ov["preprocessing.phase_retrieval"]["params"] == {"energy": 25.0, "distance": 0.15, "delta_beta": 200.0}
    st = p.get_state()
    import json
    st = json.loads(json.dumps(st))              # what recon_params.json stores
    q = _panel()
    q.set_state(st)
    assert q.overrides() == ov


def test_yaml_round_trip(app, synth, tmp_path):
    host = Host(synth, str(tmp_path))
    p = _panel(host)
    _set_some(p)
    host.cor = 49.0
    got = []
    assert p.save_yaml(str(tmp_path / "cfg.yaml"), done=got.append) is not None   # worker thread
    assert p.wait_idle(120) and got and got[0]
    path = got[0]
    import yaml
    cfg = yaml.safe_load(open(path))
    assert cfg["input"]["path"] == synth and cfg["geometry"]["rotation_center"] == 49.0
    assert cfg["preprocessing"]["ring_removal"]["method"] == "sort"
    q = _panel(Host(synth, str(tmp_path)))
    q.load_yaml(path)
    assert q.overrides() == p.overrides()
    assert q.host.cor == 49.0


def test_validate_errors_surface(app, synth, tmp_path):
    p = _panel(Host(synth, str(tmp_path)))
    p.fields["reconstruction.pad_factor"].widget.setText("0.5") if "reconstruction.pad_factor" in p.fields \
        else p.algorithm.params["pad_factor"].widget.setText("0.5")
    ph = p.methods["preprocessing.phase_retrieval"]
    ph.combo.setCurrentIndex(ph.combo.findData("paganin"))
    ph.params["energy"].widget.setText("20000")       # eV instead of keV -> warning
    p.validate()
    assert p.wait_idle(120)
    items = [p.issue_list.item(i).text() for i in range(p.issue_list.count())]
    assert any(i.startswith("error:") and "pad_factor" in i for i in items)
    assert any(i.startswith("error:") and "delta_beta" in i for i in items)
    assert any(i.startswith("warning:") and "keV" in i for i in items)
    assert "border" in ph.combo.styleSheet()
    # unparsable value -> reported, not sent
    p.fields["input.rows"].widget.setText("[1, ")
    ov, errs = p.overrides_checked()
    assert errs and "input.rows" in errs[0]


def test_runner_try_and_full(synth, tmp_path, monkeypatch):
    import numpy as np
    import yaml
    from tomogui import tomograd_run as R
    monkeypatch.setenv("TOMOGRAD_AGENT_DEVICE", "cpu")
    cfgp = tmp_path / "partial.yaml"
    cfgp.write_text(yaml.safe_dump({"reconstruction": {"filter": "hann"},
                                    "runtime": {"backend": "cpu"}, "output": {"dtype": "float32"}}))
    stem = tmp_path / "rec" / "try_center" / "synth_scan"
    rc = R.main(["recon", "--reconstruction-type", "try", "--file-name", synth,
                 "--tomograd-config", str(cfgp), "--rotation-axis", "49", "--center-search-width", "2",
                 "--center-search-step", "1", "--out-path-name", str(stem), "--rotation-axis-method", "ai",
                 "--device", "cpu", "--some-tomocupy-flag", "1"])
    assert rc == 0
    tiffs = sorted(stem.glob("recon_slice*_center*.tiff"))
    assert [t.name.split("center")[1] for t in tiffs] == ["47.00.tiff", "48.00.tiff", "49.00.tiff", "50.00.tiff"]
    assert (stem / "center_of_rotation.txt").exists()
    # full: replaced by `tomograd recon` (exec) -> run in a child process
    import subprocess
    full = [sys.executable, "-m", "tomogui.tomograd_run", "recon", "--reconstruction-type", "full",
            "--file-name", synth, "--tomograd-config", str(cfgp), "--rotation-axis", "49",
            "--start-row", "2", "--end-row", "6", "--out-path-name", str(tmp_path / "rec" / "synth_scan_rec")]
    r = subprocess.run(full, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    import h5py
    with h5py.File(tmp_path / "rec" / "synth_scan_rec.h5", "r") as fh:
        d = fh["/exchange/data"]
        assert d.shape[1:] == (96, 96) and d.shape[0] >= 4
        assert np.isfinite(d[d.shape[0] // 2]).all()
    cfg = yaml.safe_load(open(tmp_path / "rec" / "synth_scan_rec.tomograd.yaml"))
    assert cfg["reconstruction"]["filter"] == "hann" and cfg["input"]["rows"] == [2, 6]
    # existing output: refused without --overwrite, replaced with it
    r = subprocess.run(full, capture_output=True, text=True, timeout=600)
    assert r.returncode == 2 and "output exists" in r.stderr
    r = subprocess.run(full + ["--overwrite"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]


def test_gui_mode_switch_keeps_tomocupy_commands(app, synth, tmp_path):
    from tomogui.gui import TomoGUI
    g = TomoGUI()
    vis = lambda: [g.tabs.tabText(i) for i in range(g.tabs.count()) if g.tabs.isTabVisible(i)]  # noqa: E731
    g.recon_backend_box.setCurrentText("tomocupy")
    tomocupy_tabs = vis()
    assert "Rings" in tomocupy_tabs and "Input" not in tomocupy_tabs
    cmd_tc = g._try_cmd_from_gui(synth, 49.0)
    assert H.is_recon_exe(cmd_tc[0]) and os.path.basename(cmd_tc[0]) == "tomocupy"
    assert "--tomograd-config" not in cmd_tc
    g.recon_backend_box.setCurrentText("tomograd")
    assert vis()[:8] == ["Main", "Input", "Preprocessing", "Phase", "Geometry", "Reconstruction",
                         "Output", "Run"]
    assert "Rings" not in vis()
    g.data_path.setText(str(tmp_path))
    cmd = g._try_cmd_from_gui(synth, 49.0)
    assert os.path.basename(cmd[0]) == "tomogui-tomograd" and "--tomograd-config" in cmd
    st = g._gather_all_gui_params()
    assert "tomograd" in st
    g.recon_backend_box.setCurrentText("tomocupy")
    assert vis() == tomocupy_tabs
    assert g._try_cmd_from_gui(synth, 49.0) == cmd_tc


def test_phase_units_shown_in_mm_and_um(app):
    """Paganin distance is typed in mm and pixel size in µm (beamline units), stored in metres."""
    from tomogui import tomograd_backend as TB
    from tomogui.tomograd_tabs import FieldWidget
    d = TB.describe("phase_retrieval", "paganin")
    ps = {p["name"]: p for p in d["params"]}
    dist = FieldWidget(TB.field_from_param(ps["distance"]))
    pix = FieldWidget(TB.field_from_param(ps["pixel_size"]))
    assert dist.spec.unit == "mm" and pix.spec.unit == "µm"
    dist.widget.setText("3500")
    pix.widget.setText("0.65")
    assert abs(dist.get() - 3.5) < 1e-12 and abs(pix.get() - 0.65e-6) < 1e-18
    dist.set(0.2)
    assert dist.widget.text() in ("200", "200.0")


def test_unparsable_field_is_framed_and_units_tolerated(app):
    from tomogui import tomograd_backend as TB
    from tomogui.tomograd_tabs import FieldWidget
    ps = {p["name"]: p for p in TB.describe("phase_retrieval", "paganin")["params"]}
    dist = FieldWidget(TB.field_from_param(ps["distance"]))
    dist.widget.setText("3500 mm")
    assert abs(dist.get() - 3.5) < 1e-12
    dist.widget.setText("3,5")
    v, err = dist.value_or_error()
    assert err and "distance" in err and "border" in dist.widget.styleSheet()
    dist.widget.setText("3500")
    assert dist.value_or_error()[1] is None and "border" not in dist.widget.styleSheet()


# ---------------------------------------------------------------------------
# nothing blocks the Qt main thread (helper processes, background Try / Full,
# process-group Stop, close with running jobs)
# ---------------------------------------------------------------------------

def _pump(app, seconds, until=None):
    """Run the event loop for ``seconds`` (or until ``until()``) and return the largest gap between
    the ticks of a 20 ms QTimer: what a user sees as a frozen window."""
    import time
    from PyQt5.QtCore import QTimer, QElapsedTimer
    et = QElapsedTimer()
    et.start()
    last, gaps = [0], [0]

    def tick():
        t = et.elapsed()
        gaps.append(t - last[0])
        last[0] = t
    tm = QTimer()
    tm.timeout.connect(tick)
    tm.start(20)
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents()
        time.sleep(0.005)
        if until is not None and until():
            break
    tm.stop()
    return max(gaps)


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_group_gone(app, pgid, seconds=10):
    _pump(app, seconds, until=lambda: not _group_alive(pgid))
    return not _group_alive(pgid)


def test_tool_job_runs_outside_the_gui_and_cancel_kills_it(app, tmp_path):
    """A helper-process job keeps the event loop running; Cancel ends its whole process group."""
    p = _panel(Host(None, str(tmp_path)))
    got, cancelled = [], []
    req = {"op": "sleep", "path": None, "kwargs": {"seconds": 120}}
    assert p.run_tool("probe", req, got.append)
    assert not p.run_tool("probe", req, got.append)          # no double launch
    p._on_cancel["probe"] = lambda: cancelled.append(True)
    job = p._jobs["probe"]
    gap = _pump(app, 1.5)
    assert gap < 400, f"event loop blocked for {gap} ms"
    assert job.is_running()
    pgid = int(job.proc.processId())
    assert os.getpgid(pgid) == pgid != os.getpgid(0)          # own process group, not TomoGUI's
    p.cancel_tool("probe")
    assert _wait_group_gone(app, pgid)
    _pump(app, 5, until=lambda: "probe" not in p._jobs)
    assert "probe" not in p._jobs and cancelled == [True] and got == []
    assert any("cancelled" in m for m in p.host.logs)


def test_find_center_preview_sweep_in_helper_process(app, synth, tmp_path, monkeypatch):
    monkeypatch.setenv("TOMOGRAD_AGENT_DEVICE", "cpu")
    host = Host(synth, str(tmp_path))
    p = _panel(host)
    torch = sys.modules.get("torch")
    cuda_before = torch is not None and torch.cuda.is_initialized()   # the synthetic data may have used it
    p.find_center()
    assert p.fc_btn.text() == "Cancel"                       # busy state, click again = cancel
    gap = _pump(app, 180, until=lambda: "find_center" not in p._jobs)
    assert "find_center" not in p._jobs and p.fc_btn.text() == "Find centre"
    assert gap < 1000, f"event loop blocked for {gap} ms"
    assert p.last_center is not None and abs(p.last_center - 49.0) < 2, p.fc_result.text()
    host.cor = p.last_center
    shown = {}
    host.show_images = lambda paths, title: shown.__setitem__(title, paths)
    p.preview()
    p.sweep_centers.setText("48, 49, 50")
    p.center_sweep()                                         # runs alongside the preview
    _pump(app, 240, until=lambda: not p._jobs)
    assert not p._jobs
    assert len(shown["preview"]) == 1 and len(shown["centre sweep"]) == 3
    assert all(s.endswith(".tiff") and os.path.exists(s) for v in shown.values() for s in v)
    # the GUI process itself did not initialise CUDA (the helper processes did the work)
    if torch is not None and not cuda_before:
        assert not torch.cuda.is_initialized()


def test_tool_job_failure_is_reported(app, tmp_path):
    host = Host(str(tmp_path / "missing.h5"), str(tmp_path))
    p = _panel(host)
    p.find_center()
    _pump(app, 120, until=lambda: not p._jobs)
    assert "failed" in p.fc_result.text() and any("color:red" in m for m in host.logs)


def _fake_runner(tmp_path):
    """A stand-in for tomogui-tomograd that runs until stopped and starts a child process of its own."""
    d = tmp_path / "fakebin"
    d.mkdir(exist_ok=True)
    exe = d / "tomogui-tomograd"
    exe.write_text("#!/bin/bash\necho fake runner $$\nsleep 300 &\nwait\n")
    exe.chmod(0o755)
    return str(exe)


def _gui_tomograd(synth, tmp_path, monkeypatch):
    from tomogui.gui import TomoGUI
    g = TomoGUI()
    g.recon_backend_box.setCurrentText("tomograd")
    g.data_path.setText(str(tmp_path))
    g.highlight_scan = synth
    g.cor_input.setText("49")
    g.cor_method_box.setCurrentText("manual")
    g.cor_full_method.setCurrentText("manual")
    exe = _fake_runner(tmp_path)
    monkeypatch.setattr(g, "_recon_exe", lambda: exe)
    monkeypatch.setattr(g, "_check_gpu_vram", lambda *a, **k: True)
    return g


def test_gui_try_full_in_background_and_abort_kills_group(app, synth, tmp_path, monkeypatch):
    import time
    g = _gui_tomograd(synth, tmp_path, monkeypatch)
    t0 = time.monotonic()
    assert g.try_reconstruction() is True                    # returns at once: no nested event loop
    assert time.monotonic() - t0 < 10
    key = ("try", os.path.normpath(synth))
    p = g._tg_running[key]
    assert not g.try_btn.isEnabled() and "Running" in g.try_btn.text()
    assert g.try_reconstruction() is False                   # same job, same file: not started twice
    assert "already running" in g.log_output.toPlainText()
    _pump(app, 1.0, until=lambda: "fake runner" in g.log_output.toPlainText())
    pgid = int(p.processId())
    assert os.getpgid(pgid) == pgid                          # own process group (the fake's child too)
    g.cor_input.setText("49")
    for fi in g.batch_file_main_list:
        fi["cor_input"].setText("49")
    assert g.full_reconstruction() is True                   # Full runs alongside, also in the background
    assert not g.full_btn.isEnabled() and "Running" in g.full_btn.text()
    gap = _pump(app, 1.5)
    assert gap < 400, f"event loop blocked for {gap} ms"
    pfull = g._tg_running[("full", os.path.normpath(synth))]
    pg2 = int(pfull.processId())
    g.abort_process()                                        # returns at once, kills both groups
    assert _wait_group_gone(app, pgid) and _wait_group_gone(app, pg2)
    _pump(app, 5, until=lambda: not g._tg_running)
    assert not g._tg_running
    assert g.try_btn.isEnabled() and g.try_btn.text().strip() == "Try"
    assert g.full_btn.isEnabled() and g.full_btn.text().strip() == "Full"
    log = g.log_output.toPlainText()
    assert "stopped by the user" in log and "Try recon" in log and "stopped" in log


def test_gui_close_with_running_job_asks_and_cleans_up(app, synth, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QMessageBox
    g = _gui_tomograd(synth, tmp_path, monkeypatch)
    assert g.try_reconstruction() is True
    p = g._tg_running[("try", os.path.normpath(synth))]
    _pump(app, 0.5)
    pgid = int(p.processId())
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: (asked.append(a[2]), QMessageBox.No)[1])
    g.show()
    g.close()
    assert asked and "running" in asked[0] and g.isVisible() and _group_alive(pgid)   # "No": keeps running
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    g.close()
    assert not g.isVisible()
    assert _wait_group_gone(app, pgid)


# ---------------------------------------------------------------------------
# every schema key and method parameter has a widget, and every widget round-trips
# ---------------------------------------------------------------------------

def _schema_leaves(node, key):
    props = node.get("properties")
    if props is None:
        for v in node.get("anyOf", []):
            if v.get("type") == "object" and v.get("properties"):
                props = v["properties"]
    if not props or set(props) == {"method", "params"}:
        yield key
        return
    for k, v in props.items():
        yield from _schema_leaves(v, f"{key}.{k}")


def test_every_schema_key_has_a_widget(app):
    from tomogui.tomograd_tabs import EXCLUDE, COVERED_BY
    p = _panel()
    algo_keys = set()
    for a in TB.section_props("reconstruction")["algorithm"]["enum"]:
        d = TB.describe("algorithm", a)
        algo_keys |= {TB.algorithm_param_key(d, q["name"]) for q in d.get("params", [])}
    have = set(p.fields) | set(p.methods) | set(p.groups) | {"reconstruction.algorithm"} | algo_keys
    missing = []
    for sec, node in TB.schema()["properties"].items():
        for k in _schema_leaves(node, sec):
            if k in have or k in EXCLUDE:
                continue
            if k in COVERED_BY and COVERED_BY[k] in p.fields:
                continue
            missing.append(k)
    assert not missing, f"schema keys without a widget (add one, or an EXCLUDE entry saying where " \
                        f"they are handled): {missing}"
    assert len(EXCLUDE) <= 8                                   # keep the exclusion list short
    # recent features
    for k in ("output.fsync", "reconstruction.tiling", "runtime.devices", "distributed.device_comm",
              "input.mosaic.tiles", "input.mosaic.grid", "input.mosaic.offsets"):
        assert k in p.fields, k
    assert "input.mosaic" in p.groups
    assert p.fields["output.fsync"].spec.kind == "choice"     # auto | true | false (Union[bool, str])
    assert "xccl" in p.fields["distributed.device_comm"].spec.choices
    assert {"auto", "on", "off"} <= set(p.fields["reconstruction.tiling"].spec.choices)


def test_every_method_param_has_a_widget(app):
    p = _panel()
    kinds = TB.tools().list_methods()["kinds"]
    sel_of = {"ring_removal": "preprocessing.ring_removal", "phase_retrieval": "preprocessing.phase_retrieval",
              "deconvolution": "preprocessing.deconvolution", "denoise": "postprocessing.denoise"}
    for kind, key in sel_of.items():
        sel = p.methods[key]
        for m in kinds[kind]:
            sel.combo.setCurrentIndex(sel.combo.findData(m["name"]))
            names = [q["name"] for q in TB.describe(kind, m["name"]).get("params", [])]
            assert sel.method() == m["name"] and set(names) == set(sel.params), (kind, m["name"])
    for a in TB.section_props("reconstruction")["algorithm"]["enum"]:
        p.algorithm.combo.setCurrentIndex(p.algorithm.combo.findData(a))
        names = [q["name"] for q in TB.describe("algorithm", a).get("params", [])]
        assert set(names) == set(p.algorithm.params), a
    # FBP's method / filter_mode / cutoff / pad_mode and the iterative parameters are reachable
    p.algorithm.combo.setCurrentIndex(p.algorithm.combo.findData("fbp"))
    assert {"method", "filter_mode", "cutoff", "pad_mode", "filter", "pad_factor"} <= set(p.algorithm.params)
    assert {"auto", "gridrec"} <= set(p.algorithm.params["method"].spec.choices)
    p.algorithm.combo.setCurrentIndex(p.algorithm.combo.findData("pdhg_tv"))
    assert {"iterations", "lam"} <= set(p.algorithm.params)
    # kinds whose parameters are plain schema keys (config map of describe())
    for kind in ("lossy", "compression"):
        for m in kinds[kind]:
            d = TB.describe(kind, m["name"])
            for q in d.get("params", []):
                tgt = (d.get("config") or {}).get("params", "")
                key = tgt[:-1] + q["name"] if tgt.endswith(".*") else (d.get("config") or {}).get("level")
                assert key in p.fields, (kind, m["name"], q["name"], key)
    for kind, field in (("filter", None), ("output_format", "output.format"), ("input_format", "input.format")):
        names = {m["name"] for m in kinds[kind]}
        if field is None:
            p.algorithm.combo.setCurrentIndex(p.algorithm.combo.findData("fbp"))
            assert names <= set(p.algorithm.params["filter"].spec.choices)
        else:
            assert names <= set(p.fields[field].spec.choices)
    centre = {p.fc_method.itemData(i) for i in range(p.fc_method.count())}
    assert {m["name"] for m in kinds["center"]} <= centre and p.fc_method.currentData() == "cpr"


def _other_value(fw):
    """A valid non-default value for a widget, from its spec."""
    s = fw.spec
    if s.kind == "bool":
        return not bool(s.default)
    if s.kind == "choice":
        for c in s.choices:
            if c != s.default and c is not None:
                return c
        return UNSET_
    if s.kind == "int":
        lo = s.minimum if s.minimum is not None else -10**6
        v = (s.default if isinstance(s.default, int) else 0) + 1
        return v if v >= lo else int(lo) + 1
    if s.kind == "float":
        v = s.default * 2 if isinstance(s.default, (int, float)) and s.default else 0.5
        if s.maximum is not None and v > s.maximum:
            v = (s.maximum + (s.minimum or 0)) / 2
        return float(v)
    if s.kind == "str":
        return "tomogui_test"
    if s.kind == "numbers" and s.length:
        return [float(i + 1) for i in range(s.length)]
    return [1, 2]                                    # YAML text: any YAML value


UNSET_ = object()


def _set_all(p):
    for key, fw in p.fields.items():
        v = _other_value(fw)
        if v is not UNSET_:
            fw.set(v)
    for g in p.groups.values():
        g.setChecked(not g.isChecked())


def test_every_widget_round_trips(app):
    p = _panel()
    _set_all(p)
    ov, errs = p.overrides_checked()
    assert not errs, errs
    q = _panel()
    q.set_from_config(TB.expand(ov))
    assert q.overrides() == ov
    # method parameters: every method of every selector and every algorithm
    for key, sel in list(p.methods.items()) + [("algorithm", p.algorithm)]:
        for i in range(sel.combo.count()):
            sel.combo.setCurrentIndex(i)
            for fw in sel.params.values():
                v = _other_value(fw)
                if v is not UNSET_:
                    fw.set(v)
            sel.set_extra({"tomogui_extra_param": 7})
            ov, errs = p.overrides_checked()
            assert not errs, errs
            q = _panel()
            q.set_from_config(TB.expand(ov))
            assert q.overrides() == ov, (key, sel.method())


def test_new_features_validate_and_round_trip(app, synth, tmp_path):
    """GUI -> config dict -> validate_config ok -> back into the GUI: same values."""
    import yaml
    from tomograd.io.synthetic import simulate_dataset
    tile = str(tmp_path / "tile1.h5")
    simulate_dataset(tile, n_slices=8, n_cols=96, n_angles=121, center=49.0)
    host = Host(synth, str(tmp_path))
    p = _panel(host)
    F = p.fields
    F["output.fsync"].set(False)
    F["runtime.devices"].widget.setText("xpu:0,xpu:1")
    F["distributed.device_comm"].set("xccl")
    F["reconstruction.tiling"].set("on")
    F["output.dtype"].set("float32")
    p.groups["output.multiscale"].setChecked(False)
    rr = p.methods["preprocessing.ring_removal"]
    rr.combo.setCurrentIndex(rr.combo.findData("autocal"))
    rr.params["source"].set("conjugate")
    rr.params["huber_k"].widget.setText("3")
    p.groups["input.mosaic"].setChecked(True)
    F["input.mosaic.tiles"].widget.setText(yaml.safe_dump(
        [{"path": synth, "row_offset": 0, "col_offset": 0}, {"path": tile, "row_offset": 0, "col_offset": 80}],
        default_flow_style=True).strip())
    F["input.mosaic.grid"].widget.setText("[1, 2]")
    F["input.mosaic.refine"].set(False)
    p.algorithm.combo.setCurrentIndex(p.algorithm.combo.findData("fbp"))
    p.algorithm.params["method"].set("direct")
    p.algorithm.params["filter_mode"].set("tomocupy")
    ov, errs = p.overrides_checked()
    assert not errs
    host.cor = 49.0
    cfg = p.full_config()
    assert cfg["output"]["fsync"] is False and cfg["runtime"]["devices"] == "xpu:0,xpu:1"
    assert cfg["distributed"]["device_comm"] == "xccl" and cfg["reconstruction"]["tiling"] == "on"
    assert cfg["input"]["mosaic"]["grid"] == [1, 2] and cfg["output"]["multiscale"] is False
    assert cfg["preprocessing"]["ring_removal"]["method"] == "autocal"
    os.environ["TOMOGRAD_AGENT_OUTPUT_ROOTS"] = str(tmp_path)
    v = TB.tools().validate_config(cfg)
    assert v["ok"] and not v["errors"], v
    q = _panel(Host(synth, str(tmp_path)))
    q.set_from_config(cfg)
    assert q.overrides() == ov


def test_cli_export_dry_run(app, synth, tmp_path):
    """Save config for CLI writes the validated config (input, output, centre filled in) and shows the commands;
    `tomograd recon --dry-run` accepts the file."""
    import subprocess
    import yaml
    host = Host(synth, str(tmp_path))
    host.cor = 49.0
    p = _panel(host)
    p.fields["output.dtype"].set("float32")
    got = []
    path = str(tmp_path / "for_cli.yaml")
    assert p.save_cli_config(path, done=got.append) is not None
    assert p.wait_idle(120) and got == [path]
    cfg = yaml.safe_load(open(path))
    assert cfg["input"]["path"] == synth and cfg["geometry"]["rotation_center"] == 49.0
    assert cfg["output"]["path"] == host.output_path(synth, "hdf5")
    txt = p.cli_text.toPlainText()
    assert f"tomograd recon {path}" in txt
    assert f"mpiexec -n 4 tomograd recon {path} --set distributed.enabled=true" in txt
    exe = os.path.join(os.path.dirname(sys.executable), "tomograd")
    r = subprocess.run([exe if os.path.exists(exe) else "tomograd", "recon", path, "--dry-run"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    # an invalid config is not exported
    p.fields["reconstruction.pad_factor"].widget.setText("0.5") if "reconstruction.pad_factor" in p.fields \
        else p.algorithm.params["pad_factor"].widget.setText("0.5")
    got.clear()
    p.save_cli_config(str(tmp_path / "bad.yaml"), done=got.append)
    assert p.wait_idle(120) and got == [None] and not os.path.exists(tmp_path / "bad.yaml")


def test_geometry_groups_follow_the_type_and_file(app):
    from tomogui.tomograd_tabs import ADVANCED
    p = _panel()
    gt = p.fields["geometry.type"]
    boxes = p.geom_boxes
    assert set(boxes) == {"Laminography", "Cone beam", "Vector", "Detector rotation (deg)"}
    shown = lambda: {t for t, b in boxes.items() if not b.isHidden()}   # noqa: E731
    assert shown() == {"Detector rotation (deg)"}                       # parallel
    for typ, box in (("laminography", "Laminography"), ("cone", "Cone beam"), ("vector", "Vector")):
        gt.set(typ)                                                     # immediately, via the combo signal
        assert shown() == {box, "Detector rotation (deg)"}, typ
    for k in ("geometry.det_skew", "geometry.det_tilt", "geometry.det_slant"):
        assert k not in ADVANCED and k in p.fields
    # a laminography angle stored in the file preselects laminography (not saved as an override)
    gt.set("parallel")
    p._apply_file_geometry({"ok": True, "lamino_angle_deg": 19.8})
    assert gt.get() == "laminography" and shown() == {"Laminography", "Detector rotation (deg)"}
    assert "19.8" in p.fields["geometry.lamino_angle"].widget.placeholderText()
    assert "19.8" in p.geom_note.text() and "geometry.type" not in p.overrides()
    p._apply_file_geometry({"ok": True})                                # next file: no lamino angle
    assert gt.get() == "parallel"
    gt.set("vector")                                                    # the user's choice is kept
    p._apply_file_geometry({"ok": True, "lamino_angle_deg": 19.8})
    assert gt.get() == "vector" and p.overrides()["geometry.type"] == "vector"


# ---------------------------------------------------------------------------
# preflight, file paths, number lists
# ---------------------------------------------------------------------------

def test_preflight_blocks_vector_without_file(app, synth, tmp_path, monkeypatch):
    """geometry.type vector without a vectors file: Try / Full / batch do not start a process."""
    g = _gui_tomograd(synth, tmp_path, monkeypatch)
    started = []
    monkeypatch.setattr(g, "run_command_live", lambda *a, **k: started.append(a) or None)
    P = g.tg_panel
    P.fields["geometry.type"].set("vector")
    assert g.try_reconstruction() is False
    assert g.full_reconstruction() is False
    g._run_batch_with_queue([{"path": synth, "filename": os.path.basename(synth)}], "full", 1, "Local")
    assert started == [] and not g._tg_running and not g.batch_running
    log = g.log_output.toPlainText()
    assert "not started" in log and "vectors_file" in log
    assert "border" in P.fields["geometry.vectors_file"].widget.styleSheet()      # the field is framed
    items = [P.issue_list.item(i).text() for i in range(P.issue_list.count())]
    assert any("vectors_file" in i for i in items)


def test_path_fields_reach_the_runner_absolute(app, synth, tmp_path, monkeypatch):
    """A vectors file picked / typed in the widget (relative, ~, quoted, file://) arrives in the config of the
    subprocess as an absolute path, and the run succeeds."""
    import subprocess
    import h5py
    import numpy as np
    import yaml
    from tomograd.geometry.vector import VectorGeometry
    with h5py.File(synth, "r") as fh:
        th = fh["/exchange/theta"][:]
    vg = VectorGeometry.laminography(np.deg2rad(th), 8, 96, lamino_angle=0.0, axis_roll=0.0,
                                     rotation_center=49.0, align_volume=False)
    work = tmp_path / "work"
    work.mkdir()
    np.save(work / "vec.npy", vg.to_astra()[1])
    monkeypatch.chdir(work)
    p = _panel(Host(synth, str(tmp_path)))
    p.fields["geometry.type"].set("vector")
    vf = p.fields["geometry.vectors_file"]
    assert vf.row_widget is not vf.widget and vf.browse_btn is not None       # file picker next to the field
    for typed in ("vec.npy", f"'{work / 'vec.npy'}'", f"file://{work / 'vec.npy'}"):
        vf.widget.setText(typed)
        assert p.overrides()["geometry.vectors_file"] == str(work / "vec.npy"), typed
    vf.widget.setText("vec.npy")
    cfgp = p.write_runner_config()
    part = yaml.safe_load(open(cfgp))
    assert part["geometry"] == {"type": "vector", "vectors_file": str(work / "vec.npy")}
    out = tmp_path / "rec" / "synth_scan_rec"
    r = subprocess.run([sys.executable, "-m", "tomogui.tomograd_run", "recon", "--reconstruction-type", "full",
                        "--file-name", synth, "--tomograd-config", cfgp, "--out-path-name", str(out)],
                       capture_output=True, text=True, timeout=600, cwd=str(tmp_path))   # another cwd
    assert r.returncode == 0, r.stderr[-2000:]
    full = yaml.safe_load(open(str(out) + ".tomograd.yaml"))
    assert full["geometry"]["vectors_file"] == str(work / "vec.npy")
    # every other path-valued field is a path field (browse button, made absolute)
    keys = [k for k in ("geometry.translations_file", "input.flats_file", "input.darks_file", "geometry.angles",
                        "input.staging_path", "reconstruction.tiling_scratch_dir", "input.mosaic.pattern")]
    for k in keys:
        assert p.fields[k].spec.is_path, k
    p.fields["geometry.translations_file"].widget.setText("tr.npy")
    p.fields["geometry.angles"].widget.setText("~/angles.npy")
    ov = p.overrides()
    assert ov["geometry.translations_file"] == str(work / "tr.npy")
    assert ov["geometry.angles"] == os.path.expanduser("~/angles.npy")
    assert not p.fields["input.flats"].spec.is_path            # a dataset name inside the HDF5 file, not a path
    rr = p.methods["preprocessing.ring_removal"]
    rr.combo.setCurrentIndex(rr.combo.findData("autocal"))
    assert rr.params["offsets_file"].spec.is_path
    rr.params["offsets_file"].widget.setText("off.npy")
    assert p.overrides()["preprocessing.ring_removal"]["params"]["offsets_file"] == str(work / "off.npy")
    p.groups["input.mosaic"].setChecked(True)
    p.fields["input.mosaic.tiles"].widget.setText("[{path: t0.h5}, t1.h5]")
    assert p.overrides()["input.mosaic"]["tiles"] == [{"path": str(work / "t0.h5")}, str(work / "t1.h5")]


def test_number_lists_get_a_validated_line_edit(app, monkeypatch):
    """3- and 12-element number lists (geometry.axis, geometry.vector once tomograd has them): comma-separated
    numbers, count checked, ASTRA order in the placeholder."""
    sch = copy.deepcopy(TB.schema())
    g = sch["properties"]["geometry"]["properties"]
    g["vector"] = {"anyOf": [{"type": "array", "items": {"type": "number"}, "minItems": 12, "maxItems": 12},
                             {"type": "null"}], "default": None, "description": "reference view, ASTRA order"}
    g["axis"] = {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}], "default": None}
    monkeypatch.setitem(TB._cache, "schema", sch)
    p = _panel()
    v, a = p.fields["geometry.vector"], p.fields["geometry.axis"]
    assert v.spec.kind == a.spec.kind == "numbers" and v.spec.length == 12 and a.spec.length == 3
    assert "rx ry rz | dx dy dz | ux uy uz | vx vy vz" in v.widget.placeholderText()
    v.widget.setText("0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1")
    a.widget.setText("0 0.34 0.94")
    ov = p.overrides()
    assert ov["geometry.vector"] == [0.0, -1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] and ov["geometry.axis"] == [0, 0.34, 0.94]
    q = _panel()
    q.set_from_config(TB.expand(ov))
    assert q.overrides() == ov
    v.widget.setText("1, 2, 3")
    _, errs = p.overrides_checked()
    assert errs and "geometry.vector" in errs[0] and "12" in errs[0]
    assert p.fields["geometry.detector_offset_px"].spec.kind == "numbers"
    assert p.fields["input.rows"].spec.item_type == "integer"


def test_vectors_file_survives_selecting_the_scan(app, synth, tmp_path, monkeypatch):
    """Root cause of 'geometry.type vector needs geometry.vectors_file' with a file given: selecting a scan
    restored the tomograd values saved with that scan (from an earlier attempt without the file) over what the
    user had just typed. Edited values now apply to the scan selected next, and reach the runner config."""
    import shutil
    import h5py
    import numpy as np
    import yaml
    from PyQt5.QtWidgets import QMessageBox
    from tomograd.geometry.vector import VectorGeometry
    from tomogui.gui import TomoGUI
    data = tmp_path / "data"
    data.mkdir()
    for n in ("scanA.h5", "scanB.h5"):
        shutil.copy(synth, data / n)
    with h5py.File(synth, "r") as fh:
        th = fh["/exchange/theta"][:]
    vec = tmp_path / "vec.npy"
    np.save(vec, VectorGeometry.laminography(np.deg2rad(th), 8, 96, lamino_angle=0.0, axis_roll=0.0,
                                             rotation_center=49.0, align_volume=False).to_astra()[1])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    g = TomoGUI()
    g.recon_backend_box.setCurrentText("tomograd")
    g.data_path.setText(str(data))
    g.refresh_main_table()
    cmds = []
    monkeypatch.setattr(g, "run_command_live", lambda cmd, **kw: cmds.append(cmd) or None)
    monkeypatch.setattr(g, "_check_gpu_vram", lambda *a, **k: True)
    names = [g.batch_file_main_table.item(r, 1).text() for r in range(g.batch_file_main_table.rowCount())]
    rA, rB = names.index("scanA.h5"), names.index("scanB.h5")
    P = g.tg_panel
    g.on_table_row_clicked(rB, 1)
    P.fields["geometry.type"].set("vector")                  # first attempt on B: no vectors file
    for fi in g.batch_file_main_list:
        fi["cor_input"].setText("49")
    assert g.full_reconstruction() is False and not cmds     # preflight: not started
    g.on_table_row_clicked(rA, 1)
    P.fields["geometry.vectors_file"].widget.setText(str(vec))
    g.on_table_row_clicked(rB, 1)                            # select B to run it
    assert P.fields["geometry.vectors_file"].widget.text() == str(vec)
    g.full_reconstruction()                                  # preflight passes; the launch goes to `cmds`
    assert cmds, g.log_output.toPlainText()[-1500:]
    c = cmds[-1]
    part = yaml.safe_load(open(c[c.index("--tomograd-config") + 1]))
    assert part["geometry"] == {"type": "vector", "vectors_file": str(vec)}
    # browsing without edits still restores each scan's own values
    g.on_table_row_clicked(rA, 1)
    P.fields["geometry.type"].set("parallel")
    g.on_table_row_clicked(rB, 1)                            # edit carried to B ...
    g.on_table_row_clicked(rA, 1)
    g.on_table_row_clicked(rB, 1)                            # ... and no edit since: B's saved values
    assert P.fields["geometry.type"].get() == "parallel"
    P.shutdown()


def test_error_advice_and_verify_format():
    from tomogui import tomograd_backend as TB
    assert "Overwrite" in TB.error_advice("output_exists")
    assert "disk" in TB.error_advice(4)
    assert TB.error_advice("nope") == ""
    assert "PASS" in TB.format_verify({"ok": True, "status": "pass", "checks": {"complete": {"status": "pass"}}})
