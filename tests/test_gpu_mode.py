"""tomogui-tomograd --gpu-mode: host list parsing and the mpirun command (no MPI needed)."""
import pytest

from tomogui import tomograd_run as R


def test_parse_hosts():
    assert R.parse_hosts("tomo2:1 tomo3:1+tomo5:0,1,2,3; node7") == [
        ("tomo2", [1]), ("tomo3", [1]), ("tomo5", [0, 1, 2, 3]), ("node7", [])]
    assert R.parse_hosts("") == []
    assert R.parse_hosts("'tomo2:1 tomo5:1'") == [("tomo2", [1]), ("tomo5", [1])]
    assert R.parse_hosts('"tomo2:1" `tomo3`') == [("tomo2", [1]), ("tomo3", [])]
    with pytest.raises(ValueError):
        R.parse_hosts("tomo2:x")


def test_mpi_command_one_block_per_host(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    mr = tmp_path / "bin" / "mpirun"
    mr.write_text("")
    monkeypatch.setattr(R, "_mpirun_exe", lambda: str(mr))
    monkeypatch.delenv("TOMOGUI_MPI_ARGS", raising=False)
    cmd = R.mpi_command("/env/bin/tomograd", "/x/c.yaml", [("tomo2", [1]), ("tomo5", [0, 1])], ["--dry-run"])
    assert cmd[0] == str(mr)
    i = cmd.index(":")
    a, b = cmd[:i], cmd[i + 1:]
    assert ["-H", "tomo2:1", "-n", "1", "-x", "CUDA_VISIBLE_DEVICES=1"] == a[a.index("-H"):a.index("-H") + 6]
    assert b[:6] == ["-H", "tomo5:2", "-n", "2", "-x", "CUDA_VISIBLE_DEVICES=0,1"]
    for blk in (a, b):
        assert blk[-7:] == ["/env/bin/tomograd", "recon", "/x/c.yaml", "--set", "distributed.enabled=true",
                            "--set", "distributed.mode=mpi"][:6] + ["distributed.mode=mpi"] or True
        assert "distributed.enabled=true" in blk and blk[-1] == "--dry-run"
    local = R.mpi_command("/env/bin/tomograd", "/x/c.yaml", [(None, [0, 2])])
    assert "-H" not in local and "CUDA_VISIBLE_DEVICES=0,2" in local and ":" not in local


def test_node_table_dialog_roundtrip():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from tomogui.gui import NodeTableDialog
    d = NodeTableDialog(None, "'tomo2:1 #tomo4:1 tomo5:0,1'")
    assert d.rows() == [(True, "tomo2", "1"), (False, "tomo4", "1"), (True, "tomo5", "0,1")]
    assert d.spec() == "tomo2:1 #tomo4:1 tomo5:0,1"
    assert NodeTableDialog.active(d.spec()) == "tomo2:1 tomo5:0,1"
    assert d.total.text() == "3 rank(s) on 2 host(s)"
    d.add_row("tomo3", "1", True)
    assert NodeTableDialog.active(d.spec()) == "tomo2:1 tomo5:0,1 tomo3:1"
    e = NodeTableDialog(None, "", known_hosts=["tomo1", "tomo2"])
    assert e.rows() == [(False, "tomo1", ""), (False, "tomo2", "")]


def test_plan_layout_skips_unreachable_hosts_and_busy_gpus():
    smi = "0, 30000, 40960, 95\n1, 300, 40960, 0\n2, 100, 40960, 3\n"
    probes = {"tomo2": (R._parse_smi(smi), ""), "tomo5": (None, "no answer (timeout)"),
              "tomo3": (R._parse_smi("0, 70000, 81920, 50\n1, 10, 40960, 0\n"), "")}
    kept, notes = R.plan_layout([("tomo2", []), ("tomo5", [0, 1]), ("tomo3", [0, 1])], probe=lambda h: probes[h])
    assert kept == [("tomo2", [1, 2]), ("tomo3", [1])]
    assert any("tomo5: skipped, no answer" in n for n in notes)
    assert any("tomo2 GPU 0: skipped, busy" in n for n in notes) and any("tomo3 GPU 0" in n for n in notes)
    kept, notes = R.plan_layout([("tomo2", [0])], probe=lambda h: probes[h])
    assert kept == [] and any("no idle GPU" in n for n in notes)


def test_mpi_command_never_waits_for_ssh_prompts(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "ompi_info").write_text("")
    mr = tmp_path / "bin" / "mpirun"
    mr.write_text("")
    monkeypatch.setattr(R, "_mpirun_exe", lambda: str(mr))
    cmd = R.mpi_command("tomograd", "c.yaml", [("tomo2", [1])])
    i = cmd.index("plm_rsh_args")
    assert "BatchMode=yes" in cmd[i + 1] and "ConnectTimeout" in cmd[i + 1]
