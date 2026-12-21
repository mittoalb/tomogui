"""Tests of the FSC / resolution module and the Resolution tab (synthetic volumes only)."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from tomogui import fsc as F


def _field(shape, sigma=2.0, seed=0):
    from scipy.ndimage import gaussian_filter
    s = gaussian_filter(np.random.default_rng(seed).normal(size=shape), sigma)
    return s / s.std()


def test_thresholds_known_values():
    n = np.array([1e12])
    assert F.threshold("half_bit", n)[0] == pytest.approx(0.2071 / 1.2071, rel=1e-4)    # 0.1716
    assert F.threshold("one_bit", n)[0] == pytest.approx(0.5 / 1.5, rel=1e-4)
    assert F.threshold("3sigma", np.array([200.0]))[0] == pytest.approx(0.3)
    assert F.threshold("0.143", n)[0] == 0.143
    with pytest.raises(ValueError):
        F.threshold("bogus", n)


def test_identical_volumes_reach_nyquist_and_noise_lowers_resolution():
    s = _field((64, 64, 64))
    r0 = F.evaluate(s, s.copy(), pixel_size_um=0.65)
    assert all(r["limited"] and r["freq"] == 0.5 for r in r0["results"])
    rng = np.random.default_rng(1)
    lo = F.evaluate(s + 0.05 * rng.normal(size=s.shape), s + 0.05 * rng.normal(size=s.shape), 0.65)
    hi = F.evaluate(s + 0.3 * rng.normal(size=s.shape), s + 0.3 * rng.normal(size=s.shape), 0.65)
    f_lo = {r["criterion"]: r["freq"] for r in lo["results"]}
    f_hi = {r["criterion"]: r["freq"] for r in hi["results"]}
    for k in f_lo:
        assert f_hi[k] < f_lo[k] < 0.5
    r = hi["results"][0]
    assert r["period_um"] == pytest.approx(0.65 / r["freq"])
    assert r["half_period_um"] == pytest.approx(r["period_um"] / 2)
    assert r["freq_per_um"] == pytest.approx(r["freq"] / 0.65)


def test_noise_level_matches_the_known_snr_crossing():
    """Gaussian-filtered noise has signal power ~ exp(-(2 pi f sigma)^2): the 0.5 criterion (SNR = 1)
    must sit where the signal power equals the noise power per shell."""
    s = _field((96, 96, 96), sigma=2.0, seed=3)
    rng = np.random.default_rng(4)
    a, b = s + 0.3 * rng.normal(size=s.shape), s + 0.3 * rng.normal(size=s.shape)
    res = F.evaluate(a, b, criteria=["0.5"], window="none")
    S = np.abs(np.fft.fftn(s)) ** 2
    N = 0.09 * s.size
    idx, _ = F._shell_index(s.shape, 48)
    ps = np.bincount(idx.ravel(), S.ravel(), 49)[:48] / np.bincount(idx.ravel(), minlength=49)[:48]
    f = (np.arange(48) + 0.5) / 96
    f_snr1 = f[np.nonzero(ps < N)[0][0]]
    assert res["results"][0]["freq"] == pytest.approx(f_snr1, abs=0.02)


def test_split_mode_white_noise_is_uncorrelated_and_shift_is_compensated():
    w = np.random.default_rng(5).normal(size=(64, 64, 64))
    r = F.evaluate(w, None)
    assert abs(r["fsc"][1:].mean()) < 0.05 and r["mode"] == "split" and r["nyquist"] == 0.25
    s = _field((96, 96, 96), sigma=1.5)            # noiseless smooth field: the halves must agree
    r = F.evaluate(s, None, criteria=["0.5"])
    assert r["fsc"][: len(r["fsc"]) * 3 // 4].min() > 0.9
    assert r["results"][0]["limited"] and r["results"][0]["freq"] == 0.25


def test_frc_2d_and_sigma_criteria_skip_the_first_shells():
    s = _field((128, 128), sigma=2.0)
    rng = np.random.default_rng(6)
    r = F.evaluate(s + 0.05 * rng.normal(size=s.shape), s + 0.05 * rng.normal(size=s.shape),
                   criteria=["3sigma", "half_bit"])
    f = {x["criterion"]: x["freq"] for x in r["results"]}
    assert f["3sigma"] > 0.15 and f["half_bit"] > 0.15     # not a spurious crossing at the first shells


def test_shape_mismatch_and_bad_pixel_size():
    with pytest.raises(ValueError):
        F.evaluate(np.zeros((16, 16, 16)), np.zeros((16, 16, 17)))
    with pytest.raises(ValueError):
        F.evaluate(np.zeros((16, 16, 16)), None, pixel_size_um=-1)


@pytest.mark.parametrize("fmt", ["tiffdir", "h5", "zarr", "npy", "tif"])
def test_volume_formats_and_roi(tmp_path, fmt):
    v = np.arange(20 * 30 * 40, dtype=np.float32).reshape(20, 30, 40)
    if fmt == "tiffdir":
        import tifffile
        p = tmp_path / "rec"
        p.mkdir()
        for i, s in enumerate(v):
            tifffile.imwrite(p / f"recon_{i:05d}.tiff", s)
    elif fmt == "h5":
        import h5py
        p = tmp_path / "rec.h5"
        with h5py.File(p, "w") as f:
            f["exchange/data"] = v
    elif fmt == "zarr":
        zarr = pytest.importorskip("zarr")
        p = tmp_path / "rec.zarr"
        g = zarr.open_group(str(p), mode="w")
        g.create_array("0", shape=v.shape, dtype=v.dtype)[...] = v
        g.attrs["multiscales"] = [{"datasets": [{"path": "0"}]}]
    elif fmt == "npy":
        p = tmp_path / "rec.npy"
        np.save(p, v)
    else:
        import tifffile
        p = tmp_path / "rec.tif"
        tifffile.imwrite(p, v)
    vol, close = F.open_volume(str(p))
    try:
        assert tuple(vol.shape) == v.shape
        roi, _ = F.read_roi(vol, 16, (None, 5, None))
        assert roi.shape == (16, 16, 16)
        np.testing.assert_array_equal(roi, v[2:18, 0:16, 12:28])
        sl2 = F.read_roi(vol, 16, None, two_d=True)[0]
        np.testing.assert_array_equal(sl2, v[10, 7:23, 12:28])
    finally:
        close()


def test_csv(tmp_path):
    s = _field((32, 32, 32))
    r = F.evaluate(s, s + 0.1, pixel_size_um=1.0)
    F.to_csv(r, str(tmp_path / "c.csv"))
    lines = [ln for ln in (tmp_path / "c.csv").read_text().splitlines() if not ln.startswith("#")]
    assert lines[0].startswith("freq_cycles_per_px,freq_per_um,fsc")
    d = np.loadtxt(lines[1:], delimiter=",")
    assert d.shape == (len(r["freq"]), 4 + len(r["thresholds"]))


def test_resolution_tab_computes_and_plots(tmp_path):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication

    from tomogui.fsc_tab import FSCTab, _Worker
    app = QApplication.instance() or QApplication([])  # noqa: F841  keep a reference
    rng = np.random.default_rng(7)
    s = _field((48, 48, 48))
    np.save(tmp_path / "a.npy", (s + 0.2 * rng.normal(size=s.shape)).astype(np.float32))
    np.save(tmp_path / "b.npy", (s + 0.2 * rng.normal(size=s.shape)).astype(np.float32))
    t = FSCTab()
    t.path_a.setText(str(tmp_path / "a.npy"))
    t.path_b.setText(str(tmp_path / "b.npy"))
    t.px.setValue(0.65)
    t.binning.setCurrentIndex(1)                       # x 2 -> 1.3 um voxels
    t.size.setValue(32)
    req = t.request()
    assert req["px"] == pytest.approx(1.3) and req["criteria"]
    out = []
    w = _Worker(req)
    w.done.connect(out.append)
    w.run()                                            # synchronously
    res = out[0]
    assert "error" not in res and res["mode"] == "pair" and res["roi"][0] == [8, 40]
    t._done(res)
    assert t.table.rowCount() == len(req["criteria"]) and t.csv_btn.isEnabled()
    assert t.table.item(0, 1).text().endswith(("nm", "µm"))
    t.path_b.setText(str(tmp_path / "missing.npy"))
    out.clear()
    w = _Worker(t.request())
    w.done.connect(out.append)
    w.run()
    assert "error" in out[0]


def test_resolution_tab_uses_the_selected_scan(tmp_path):
    """Volume = the selected scan's full reconstruction, pixel size from its metadata, binning from widths."""
    pytest.importorskip("PyQt5")
    import h5py
    from PyQt5.QtWidgets import QApplication, QLineEdit

    from tomogui.fsc_tab import FSCTab
    app = QApplication.instance() or QApplication([])  # noqa: F841
    data = tmp_path / "scans"
    data.mkdir()
    scan = data / "s_001.h5"
    with h5py.File(scan, "w") as f:
        f["/exchange/data"] = np.zeros((2, 4, 256), np.uint16)
        d = f.create_dataset("/measurement/instrument/detection_system/objective/resolution", data=[44.0])
        d.attrs["units"] = "nm"
    rec_dir = tmp_path / "scans_rec"
    rec_dir.mkdir()
    with h5py.File(rec_dir / "s_001_rec.h5", "w") as f:
        f["/exchange/data"] = np.zeros((64, 64, 64), np.float32)

    class Host:                                       # the parts of the main window the tab uses
        highlight_scan = str(scan)
        data_path = QLineEdit(str(data))

        def _recon_folder(self, df):
            return f"{df}_rec"

        def _resolve_full_recon(self, df, name):
            p = os.path.join(self._recon_folder(df), f"{name}_rec.h5")
            return {"kind": "h5", "h5_path": p} if os.path.isfile(p) else {"kind": None}

        def _read_pixel_size_from_h5(self, path):
            with h5py.File(path, "r") as f:
                return float(f["/measurement/instrument/detection_system/objective/resolution"][0]) * 1e-3, \
                    f["/exchange/data"].shape[-1]

    t = FSCTab(Host())
    assert t.sync_from_host()
    assert t.path_a.text() == str(rec_dir / "s_001_rec.h5")
    assert t.px.value() == pytest.approx(0.044) and int(t.binning.currentData()) == 4
    assert t.pixel_size_um() == pytest.approx(0.176)
    assert not t.sync_from_host()                     # same scan: no refill (keeps manual edits)
    t.path_a.setText("manual.npy")
    assert t.sync_from_host(force=True) and t.path_a.text().endswith("s_001_rec.h5")
    Host.highlight_scan = None
    assert not t.sync_from_host(force=True) and "No scan selected" in t.src.text()
