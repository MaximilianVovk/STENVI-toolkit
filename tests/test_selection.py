import numpy as np
import pytest

from conftest import make_data
from stenvi_toolkit.grids import RectGrid
from stenvi_toolkit.selection import box_fraction, cone_fraction, select


@pytest.mark.parametrize("center", [(0, 0), (180, 10), (-180, -30), (37, 90), (0, -90), (95, 47.5)])
@pytest.mark.parametrize("alpha", [5, 30, 90, 150])
def test_cone_isotropic(center, alpha):
    d = make_data(36, 18)
    s = select(d, cone=(center, alpha), n_sub=64)
    expect = (1 - np.cos(np.deg2rad(alpha))) / 2 * d.total()
    assert abs(s.total() - expect) < 2e-3 * d.total()


def test_cone_full_sphere_and_error():
    g = RectGrid.regular(36, 18)
    assert np.all(cone_fraction(g, (0, 0), 180) == 1)
    f, err = cone_fraction(g, (10, 20), 25, n_sub=64, return_error=True)
    assert err < 0.05 and np.all((f >= 0) & (f <= 1))
    # partial bins exist (not a centre-in/out decision)
    assert np.any((f > 0) & (f < 1))


def test_box_wraparound_exact():
    d = make_data(36, 18)
    g = RectGrid.from_sei(d)
    w = box_fraction(g, (170, -170), (-90, 90))          # 20 deg band across +-180
    assert np.isclose((w.reshape(36, 18)[..., None] * d.flux.sum(axis=(2, 3, 4, 5))[..., None]).sum(),
                      20 / 360 * d.total())
    w2 = box_fraction(g, (-5, 5), (0, 90))               # cuts bins in half
    tot = (w2.reshape(36, 18) * d.flux.sum(axis=(2, 3, 4, 5))).sum()
    assert np.isclose(tot, 10 / 360 * 0.5 * d.total())
    assert np.isclose(select(d, box=((-180, 180), (-90, 90))).total(), d.total())


def test_combined_selection(f20):
    s = select(f20, cone=((0, 0), 45), vel=(11.0, 40.0), mass=(1e-6, None))
    a = select(f20, cone=((0, 0), 45)).total()
    assert 0 < s.total() < a
    assert any("cone" in h for h in s.history) and any("mass" in h for h in s.history)
