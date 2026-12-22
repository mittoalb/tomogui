"""TomoGUI driving tomograd's TomoCuPy-compatible CLI (backend ``tomograd-tomocupy``):
flag mapping (double FOV fold / pad / off, save formats, export-config), the GUI notes for options
tomograd approximates or ignores, the double-FOV choice replacing the --file-type row, and the
Export tomograd YAML action (fake tomograd-tomocupy, no GPU, headless).

Run:  QT_QPA_PLATFORM=offscreen PYTHONPATH=src pytest tests/test_tomograd_cli_backend.py
"""
import os
import stat
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tomogui import tomograd_compat as TC

TG = "/opt/tg/bin/tomograd-tomocupy"
TCU = "tomocupy"


def _cmd(exe, *flags, rtype="full", sub="recon_steps"):
    return [exe, sub, "--reconstruction-type", rtype, "--file-name", "/d/scan.h5",
            "--rotation-axis-auto", "manual", "--rotation-axis", "900.0", *flags]


# --------------------------------------------------------------------------- pure mapping
@pytest.mark.parametrize("choice, expected", [
    ("off", []),
    ("auto", ["--file-type", "double_fov", "--double-fov-mode", "auto"]),
    ("fold", ["--file-type", "double_fov", "--double-fov-mode", "fold"]),
    ("pad", ["--file-type", "double_fov", "--double-fov-mode", "pad"]),
])
def test_double_fov_args(choice, expected):
    assert TC.double_fov_args(choice) == expected


def test_double_fov_args_rejects_unknown():
    with pytest.raises(ValueError):
        TC.double_fov_args("mirror")


def test_tomocupy_never_gets_tomograd_only_flags():
    cmd = _cmd(TCU, "--file-type", "double_fov", "--double-fov-mode", "fold", "--export-config", "/x/a.yaml",
               "--save-format", "h5")
    out = TC.adapt_cmd(cmd, "tomocupy")
    assert "--double-fov-mode" not in out and "--export-config" not in out
    assert "fold" not in out and "/x/a.yaml" not in out
    assert out[-4:] == ["--file-type", "double_fov", "--save-format", "h5"]   # TomoCuPy names untouched
    # even a tomograd-tomocupy command line is stripped when the selected backend is tomocupy
    assert "--double-fov-mode" not in TC.adapt_cmd(_cmd(TG, "--double-fov-mode", "pad"), "tomocupy")
    # and so is TomoGUI's own tomograd runner (native mode)
    assert "--export-config" not in TC.adapt_cmd(
        _cmd("/e/tomogui-tomograd", "--export-config", "a.yaml"), "tomograd")


def test_tomograd_keeps_double_fov_mode_only_with_double_fov():
    on = TC.adapt_cmd(_cmd(TG, "--file-type", "double_fov", "--double-fov-mode", "fold"), "tomograd-tomocupy")
    assert on[on.index("--double-fov-mode") + 1] == "fold"
    off = TC.adapt_cmd(_cmd(TG, "--file-type", "standard", "--double-fov-mode", "fold"), "tomograd-tomocupy")
    assert "--double-fov-mode" not in off


@pytest.mark.parametrize("gui, cli", [("h5", "h5nolinks"), ("h5links", "h5"), ("tiff", "tiff"),
                                      ("zarr", "zarr"), ("h5sino", "h5sino")])
def test_save_format_names_translated(gui, cli):
    out = TC.adapt_cmd(_cmd(TG, "--save-format", gui), "tomograd-tomocupy")
    assert TC.parse_flags(out)["--save-format"] == cli
    assert out.count("--save-format") == 1


def test_default_save_format_is_one_h5_file_for_full_only():
    full = TC.adapt_cmd(_cmd(TG), "tomograd-tomocupy")
    assert TC.parse_flags(full)["--save-format"] == "h5nolinks"
    trial = TC.adapt_cmd(_cmd(TG, rtype="try"), "tomograd-tomocupy")
    assert "--save-format" not in trial
    with_conf = TC.adapt_cmd(_cmd(TG, "--config", "/t/full.conf"), "tomograd-tomocupy")
    assert "--save-format" not in with_conf          # the config file decides


def test_bookkeeping_flags_dropped_for_tomograd():
    cmd = _cmd(TG, "--save-test-results", "--bin-infer-cache-preprocessed", "--nsino", "0.5", rtype="try")
    out = TC.adapt_cmd(cmd, "tomograd-tomocupy")
    assert "--save-test-results" not in out and "--bin-infer-cache-preprocessed" not in out
    assert out[-2:] == ["--nsino", "0.5"]


def test_export_config_argument_list():
    base = TC.adapt_cmd(_cmd(TG, "--binning", "1", "--file-type", "double_fov", "--double-fov-mode", "pad"),
                        "tomograd-tomocupy")
    out = TC.export_config_cmd(base + ["--export-config", "/old.yaml"], "/hpc/scan.tomograd.yaml")
    assert out[:2] == [TG, "recon_steps"]
    assert out[-2:] == ["--export-config", "/hpc/scan.tomograd.yaml"]
    assert out.count("--export-config") == 1
    f = TC.parse_flags(out)
    assert f["--reconstruction-type"] == "full" and f["--double-fov-mode"] == "pad" and f["--binning"] == "1"


def test_parse_and_strip_store_true_flags():
    cmd = _cmd(TG, "--verbose", "--save-format", "tiff", rtype="try")
    f = TC.parse_flags(cmd)
    assert f["--verbose"] is True and f["--save-format"] == "tiff"
    assert TC.strip_flags(cmd, ["--verbose"])[-2:] == ["--save-format", "tiff"]


# --------------------------------------------------------------------------- notes (CLI semantics)
def _notes(*flags, rtype="full", sub="recon_steps"):
    return TC.compat_notes(TC.adapt_cmd(_cmd(TG, *flags, rtype=rtype, sub=sub), "tomograd-tomocupy"))


def test_plain_command_has_no_notes():
    assert _notes() == []


@pytest.mark.parametrize("flags, needle", [
    (("--remove-stripe-method", "fw"), "Fourier-wavelet"),
    (("--remove-stripe-method", "ti"), "Titarenko"),
    (("--remove-stripe-method", "vo-all"), "'sort'"),
    (("--fbp-filter", "none"), "ramp filter"),
    (("--dtype", "float16"), "float16"),
    (("--dezinger", "5"), "outlier removal"),
    (("--retrieve-phase-method", "FourierFilter"), "not implemented"),
    (("--retrieve-phase-method", "farago"), "not implemented"),
    (("--retrieve-phase-method", "paganin", "--retrieve-phase-alpha", "0"), "delta/beta"),
    (("--beam-hardening-method", "standard"), "ignored (no tomograd equivalent)"),
    (("--rotate-proj-angle", "1.5"), "projection rotation not supported"),
    (("--zarr-chunk", "8,64,64"), "accepted but ignored"),
    (("--file-type", "double_fov", "--double-fov-mode", "fold"), "1.4 %"),
    (("--file-type", "double_fov", "--double-fov-mode", "pad"), "pad360"),
    (("--save-format", "h5sino"), "h5sino"),
    (("--binning", "1"), "binned centre"),
])
def test_notes_for_approximated_or_ignored_options(flags, needle):
    notes = _notes(*flags)
    assert any(needle in n for n in notes), notes


def test_centre_notes():
    ai = TC.compat_notes(TC.adapt_cmd(
        [TG, "recon", "--reconstruction-type", "try", "--file-name", "/d/s.h5", "--rotation-axis-auto", "auto",
         "--rotation-axis-method", "ai", "--ai-search-method", "fine", "--infer-model-path", "/m.pth"],
        "tomograd-tomocupy"))
    assert any("sharpness" in n for n in ai) and any("not used by tomograd" in n for n in ai)
    assert not any("accepted but ignored" in n for n in ai)        # model flags reported once, clearly
    auto = TC.compat_notes([TG, "recon", "--reconstruction-type", "full", "--file-name", "/d/s.h5",
                            "--rotation-axis-auto", "auto", "--rotation-axis-method", "vo"])
    assert any("phase correlation" in n and "vo" in n for n in auto)


def test_errors_flagged():
    errs, _ = TC.split_notes(_notes("--lamino-angle", "20"))
    assert errs and "laminography" in errs[0]


def test_copied_tables_match_the_cli():
    """The copy used when tomograd is not importable must follow tomograd-tomocupy's tables."""
    T = pytest.importorskip("tomograd.compat.tomocupy_cli")
    assert TC._SUPPORTED == set(T.SUPPORTED)
    assert TC._NO_EFFECT == set(T.NO_EFFECT)
    assert set(T.FLAGS) == TC._SUPPORTED | TC._NO_EFFECT | set(TC._OTHER_KNOWN)
    for k, v in TC._APPROX.items():
        assert T.APPROXIMATIONS[k] == v


def test_notes_without_tomograd(monkeypatch):
    real = TC.cli_tables

    def no_tomograd():
        import builtins
        imp = builtins.__import__

        def fake(name, *a, **k):
            if name.startswith("tomograd"):
                raise ImportError(name)
            return imp(name, *a, **k)
        monkeypatch.setattr(builtins, "__import__", fake)
        try:
            return real()
        finally:
            monkeypatch.setattr(builtins, "__import__", imp)

    monkeypatch.setattr(TC, "cli_tables", no_tomograd)
    assert TC.cli_tables()["source"] == "copy"
    assert any("ignored (no tomograd" in n for n in _notes("--beam-hardening-method", "standard"))
    assert any("Titarenko" in n for n in _notes("--remove-stripe-method", "ti"))
    assert _notes() == []


# --------------------------------------------------------------------------- headless / tomogui-cli
def test_headless_run_cmd_adapts_per_backend(monkeypatch, tmp_path):
    from tomogui import headless as H
    seen = []
    monkeypatch.setattr(H.subprocess, "run", lambda c, **k: seen.append(c) or H.subprocess.CompletedProcess(c, 0))
    s = H.Session(data_folder=str(tmp_path), backend="tomograd-tomocupy", tomograd_exe=TG,
                  extra_args=["--save-format", "h5"])
    H.run_cmd(H.build_full_cmd("/d/scan.h5", 900.0, s), s, echo=False)
    assert TC.parse_flags(seen[-1])["--save-format"] == "h5nolinks"
    s = H.Session(data_folder=str(tmp_path), backend="tomocupy", extra_args=["--double-fov-mode", "pad"])
    H.run_cmd(H.build_full_cmd("/d/scan.h5", 900.0, s), s, echo=False)
    assert "--double-fov-mode" not in seen[-1]


def test_headless_ai_cor_without_model_for_tomograd(tmp_path):
    from tomogui import headless as H
    s = H.Session(data_folder=str(tmp_path), backend="tomograd-tomocupy", tomograd_exe=TG)
    f = TC.parse_flags(H.build_ai_try_cmd("/d/scan.h5", s, seed=900.0))
    assert f["--rotation-axis-method"] == "ai" and "--infer-model-path" not in f
    with pytest.raises(ValueError):
        H.build_ai_try_cmd("/d/scan.h5", H.Session(data_folder=str(tmp_path), backend="tomocupy"), seed=900.0)


# --------------------------------------------------------------------------- GUI
pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture(scope="module")
def gui(app):
    from tomogui.gui import TomoGUI
    g = TomoGUI()
    yield g
    g.deleteLater()


def _file_type(g):
    _k, w, cb, _d = g.param_widgets["--file-type"]
    return w, cb


def test_double_fov_ui_switches_between_checkbox_and_choice(gui):
    g = gui
    w, cb = _file_type(g)
    g.recon_backend_box.setCurrentText("tomocupy")
    assert not w.isHidden() and not g._param_row_labels["--file-type"].isHidden()
    assert g.double_fov_box.isHidden() and g.double_fov_label.isHidden()
    cb.setChecked(True)
    w.setCurrentText("double_fov")
    tc = g._try_cmd_from_gui("/d/scan.h5", 900.0)
    assert tc[tc.index("--file-type") + 1] == "double_fov" and "--double-fov-mode" not in tc

    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    assert w.isHidden() and g._param_row_labels["--file-type"].isHidden()
    assert not g.double_fov_box.isHidden()
    assert [g.double_fov_box.itemText(i) for i in range(g.double_fov_box.count())] == \
        ["off", "auto", "fold", "pad"]
    assert g.double_fov_box.currentText() == "auto"        # carried over from the ticked double_fov row
    for choice in ("auto", "fold", "pad"):
        g.double_fov_box.setCurrentText(choice)
        args = g._gather_params_args()
        assert args.count("--file-type") == 1
        assert args[args.index("--file-type"):args.index("--file-type") + 4] == \
            ["--file-type", "double_fov", "--double-fov-mode", choice]
    g.double_fov_box.setCurrentText("off")
    args = g._gather_params_args()
    assert "--file-type" not in args and "--double-fov-mode" not in args

    g.double_fov_box.setCurrentText("pad")
    g.recon_backend_box.setCurrentText("tomocupy")           # back: the checkbox row reflects the choice
    assert cb.isChecked() and w.currentText() == "double_fov"
    tc = g._try_cmd_from_gui("/d/scan.h5", 900.0)
    assert "--double-fov-mode" not in tc and "pad" not in tc
    assert "--double-fov-mode" not in g._adapt_backend_cmd(tc + ["--double-fov-mode", "pad"])
    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    g.double_fov_box.setCurrentText("off")
    g.recon_backend_box.setCurrentText("tomocupy")
    assert not cb.isChecked() and w.currentText() == "standard"


def test_double_fov_choice_saved_with_params(gui):
    g = gui
    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    g.double_fov_box.setCurrentText("fold")
    st = g._gather_all_gui_params()
    assert st["double_fov_mode"] == "fold"
    g.double_fov_box.setCurrentText("off")
    g._apply_params_to_gui(st)
    assert g.double_fov_box.currentText() == "fold"
    g.double_fov_box.setCurrentText("off")


def test_gui_adapts_and_warns_for_tomograd(gui):
    g = gui
    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    g.tomograd_exe_input.setText(TG)
    g._tg_notes_last = (None, 0.0)
    cmd = g._try_cmd_from_gui("/d/scan.h5", 900.0) + ["--remove-stripe-method", "ti", "--save-test-results"]
    out = g._adapt_backend_cmd(cmd)
    assert "--save-test-results" not in out
    log = g.log_output.toPlainText()
    assert "differs from TomoCuPy" in log and "Titarenko" in log
    n = log.count("Titarenko")
    g._adapt_backend_cmd(cmd)                                 # same list again: not repeated
    assert g.log_output.toPlainText().count("Titarenko") == n


def test_ai_cor_needs_no_model_with_tomograd(gui):
    g = gui
    g.ai_infer_model_path.setText("")
    g.ai_bin_infer_model_path.setText("")
    g.recon_backend_box.setCurrentText("tomocupy")
    assert not g._ai_model_paths_ok()
    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    assert g._ai_model_paths_ok()
    flags = g._apply_ai_cor(g._try_cmd_from_gui("/d/scan.h5", 900.0))
    f = TC.parse_flags(flags)
    assert f["--rotation-axis-method"] == "ai" and "--infer-model-path" not in f


def test_export_button_only_for_tomograd_cli(gui):
    g = gui
    for b, vis in (("tomocupy", False), ("tomograd-tomocupy", True)):
        g.recon_backend_box.setCurrentText(b)
        assert g.export_tg_yaml_btn.isHidden() == (not vis)


def test_export_tomograd_cmd(gui, tmp_path):
    g = gui
    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    g.tomograd_exe_input.setText(TG)
    g.recon_path.setText(str(tmp_path / "rec"))
    g.double_fov_box.setCurrentText("fold")
    cmd = g._export_tomograd_cmd("/d/scan.h5", 812.5, str(tmp_path / "scan.yaml"))
    f = TC.parse_flags(cmd)
    assert cmd[0] == TG and f["--reconstruction-type"] == "full"
    assert f["--rotation-axis"] == "812.5" and f["--rotation-axis-auto"] == "manual"
    assert f["--double-fov-mode"] == "fold" and f["--file-type"] == "double_fov"
    assert f["--out-path-name"] == os.path.join(str(tmp_path / "rec"), "scan_rec")
    assert f["--save-format"] == "h5nolinks"
    assert cmd[-2:] == ["--export-config", str(tmp_path / "scan.yaml")]
    g.double_fov_box.setCurrentText("off")


def test_export_tomograd_yaml_runs_cli_and_reports(gui, tmp_path):
    """End to end with a fake tomograd-tomocupy that writes the file given to --export-config."""
    g = gui
    fake = tmp_path / "tomograd-tomocupy"
    fake.write_text("#!/bin/sh\n"
                    "echo \"$@\" > \"$(dirname \"$0\")/args.txt\"\n"
                    "while [ $# -gt 0 ]; do\n"
                    "  if [ \"$1\" = --export-config ]; then printf 'input: {}\\n' > \"$2\"; fi\n"
                    "  shift\n"
                    "done\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    g.recon_backend_box.setCurrentText("tomograd-tomocupy")
    g.tomograd_exe_input.setText(str(fake))
    g.recon_path.setText(str(tmp_path / "rec"))
    g.cor_full_method.setCurrentText("manual")
    g.cor_input.setText("901")
    g.highlight_scan = str(tmp_path / "scan_042.h5")
    out = tmp_path / "hpc" / "scan_042.tomograd.yaml"
    out.parent.mkdir()
    p = g.export_tomograd_yaml(str(out))
    assert p is not None and p.waitForFinished(20000)
    QApplication.processEvents()
    assert out.exists()
    args = (tmp_path / "args.txt").read_text().split()
    assert args[0] == g.recon_way_box_full.currentText()
    assert "--export-config" in args and "--rotation-axis" in args and "901.0" in args
    assert "tomograd config written" in g.log_output.toPlainText()
    # tomocupy backend: refused, nothing run
    g.recon_backend_box.setCurrentText("tomocupy")
    assert g.export_tomograd_yaml(str(out)) is None
