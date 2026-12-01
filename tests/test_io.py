import numpy as np

from conftest import make_data, need
from stenvi_toolkit.sei_io import read_sei, write_sei, AXES


def test_roundtrip_synthetic_odd_edges(tmp_path):
    d = make_data(n_az=144, n_el=7, dia=(3.16228e-6, 1e-5, 3.16228e-5), isotropic=False)
    d.note("unit test history line")
    p = write_sei(d, tmp_path / "x.sei")
    e = read_sei(p)
    for a in AXES:
        np.testing.assert_allclose(e.edges[a], d.edges[a], rtol=1e-6)
    np.testing.assert_allclose(e.flux, d.flux, rtol=5e-5)       # 0.ddddd: 5 significant digits
    assert "unit test history line" in p.read_text()


def test_roundtrip_real_file(tmp_path):
    d = read_sei(need("sun_stenvi_2025-1T_2025-2T.sei"))
    e = read_sei(write_sei(d, tmp_path / "y.sei"))
    np.testing.assert_allclose(e.flux, d.flux, rtol=6e-6, atol=0)
    assert e.header["MODNAME"] == "IMEM2 v1.0"


def test_missing_rows_are_zero_and_format_quirks():
    # ecliptic_nozeroes.sei: model name without MODNAME card, zero rows removed
    d = read_sei(need("ecliptic_nozeroes.sei"))
    assert d.header["MODNAME"] == "IMEM2 v1.0"
    assert (d.flux == 0).sum() > 0
    # sun_stenvi file has an uncommented '-----' separator line
    s = read_sei(need("sun_stenvi_2025-1T_2025-2T.sei"))
    assert s.flux.shape == (18, 9, 20, 12, 1, 3)


def test_totals_consistent_between_runs(f5, f10):
    assert abs(f5.total() - f10.total()) / f10.total() < 1e-6


def test_formatfix_is_noop_on_write_sei(tmp_path):
    import subprocess, sys
    from conftest import ROOT
    d = make_data(n_az=144, n_el=72, isotropic=False)
    d.note("history line")
    p = write_sei(d, tmp_path / "w.sei")
    q = tmp_path / "w_fmt.sei"
    subprocess.run([sys.executable, str(ROOT / "stenvi_toolkit" / "sei_formatfix.py"), "--sei", str(p), "-o", str(q)],
                   check=True, capture_output=True)
    assert p.read_bytes() == q.read_bytes()


def test_border_precision_survives_zero_mass(tmp_path):
    import subprocess, sys
    from conftest import ROOT
    d = make_data(n_az=144, n_el=72, isotropic=False)      # 2.5 deg borders, e.g. -177.5
    p = write_sei(d, tmp_path / "w.sei")
    q = tmp_path / "w_m.sei"
    subprocess.run([sys.executable, str(ROOT / "stenvi_toolkit" / "zero_mass.py"), "--sei", str(p), "-o", str(q),
                    "-m", "0"], check=True, capture_output=True)
    np.testing.assert_allclose(read_sei(q).edges["azi"], d.edges["azi"], rtol=1e-7)


def test_history_switch(tmp_path):
    d = make_data(isotropic=False)
    d.note("NOTE-XYZ")
    a = write_sei(d, tmp_path / "a.sei", history=False)
    b = write_sei(d, tmp_path / "b.sei", history="sidecar")
    assert "NOTE-XYZ" not in a.read_text() and "NOTE-XYZ" not in b.read_text()
    assert "NOTE-XYZ" in (tmp_path / "b.sei.history.txt").read_text()


def test_classic_borders_unchanged():
    from stenvi_toolkit.sei_formatfix import normalize_line
    assert normalize_line("DISTAZI 1 -1.8000e+02 -1.7000e+02") == "DISTAZI       1     -0.180E+03     -0.170E+03"
    assert normalize_line("DISTDIA 5 7.0800e-05 1.5820e-04").endswith("0.1582000E-03")
