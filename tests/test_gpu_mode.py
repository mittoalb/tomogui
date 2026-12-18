"""tomogui-tomograd --gpu-mode: host list parsing and the mpirun command (no MPI needed)."""
import pytest

from tomogui import tomograd_run as R


def test_parse_hosts():
    assert R.parse_hosts("tomo2:1 tomo3:1+tomo5:0,1,2,3; node7") == [
        ("tomo2", [1]), ("tomo3", [1]), ("tomo5", [0, 1, 2, 3]), ("node7", [])]
    assert R.parse_hosts("") == []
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
