import numpy as np
import pytest

from conftest import make_data
from stenvi_toolkit.flux import (integrate, select_range, rebin_axis, differential, bin_measure,
                                 mass_fraction, particle_mass, select_mass, integrate_with_error)


@pytest.mark.parametrize("method", ["uniform", "pchip"])
def test_whole_bins_exact_and_additive(f20, method):
    e = f20.edges["vel"]
    for j in (0, 3, 7):
        sel = integrate(f20, method, vel=(e[j, 0], e[j, 1]))
        assert np.isclose(sel, f20.marginal("vel")[j], rtol=1e-10, atol=1e-14)
    a = integrate(f20, method, vel=(5.0, 13.7))
    b = integrate(f20, method, vel=(13.7, 33.3))
    c = integrate(f20, method, vel=(5.0, 33.3))
    assert np.isclose(a + b, c, rtol=1e-10)
    assert np.isclose(integrate(f20, method, dia=(None, None)), f20.total(), rtol=1e-12)


def test_outside_range_policy(f20):
    with pytest.raises(ValueError):
        integrate(f20, vel=(0, 200))
    s = select_range(f20, outside="clip", vel=(0, 200))
    assert np.isclose(s.total(), f20.total())
    assert any("clipped" in h for h in s.history)


def test_uniform_partial_bin():
    d = make_data(4, 2, vel=(0, 10), isotropic=True)
    assert np.isclose(integrate(d, "uniform", vel=(2.5, 5.0)), 0.25 * d.total())
    # diameter is log-uniform inside the bin: half a decade = half the flux of a decade bin
    d2 = make_data(4, 2, dia=(1e-5, 1e-4))
    assert np.isclose(integrate(d2, "uniform", dia=(1e-5, 10 ** -4.5)), 0.5 * d2.total())


def test_refinement_comparison(f5):
    """Coarsen by 2 and refine: PCHIP better than uniform for velocity."""
    e = f5.contiguous_edges("vel")
    co = rebin_axis(f5, "vel", e[::2], method="uniform")
    err = {m: np.abs(rebin_axis(co, "vel", e, method=m).marginal("vel") - f5.marginal("vel")).sum() / f5.total()
           for m in ("uniform", "pchip")}
    assert err["pchip"] < err["uniform"]
    assert np.isclose(rebin_axis(co, "vel", e, method="pchip").total(), f5.total(), rtol=1e-12)


def test_joint_distribution_preserved(f20):
    """Selecting in speed must not change the diameter distribution of a given speed bin."""
    e = f20.edges["vel"]
    s = select_range(f20, "uniform", vel=(e[5, 0], e[5, 1]))
    np.testing.assert_allclose(s.flux[:, :, 5], f20.flux[:, :, 5])
    assert s.flux[:, :, :5].sum() == 0


def test_differential_times_measure(f20):
    dens, units = differential(f20)
    om = np.deg2rad(np.diff(f20.edges["azi"], axis=1))[:, 0][:, None] * \
        np.diff(np.sin(np.deg2rad(f20.edges["ele"])), axis=1)[:, 0][None]
    back = dens * om[(...,) + (None,) * 4] * bin_measure(f20, "vel")[None, None, :, None, None, None] \
        * bin_measure(f20, "dia")[None, None, None, :, None, None] * bin_measure(f20, "den")[(None,) * 5]
    np.testing.assert_allclose(back, f20.flux, rtol=1e-12)
    assert "sr" in units


def test_mass_fraction():
    d = make_data(4, 2, dia=(1e-5, 1e-4, 1e-3), den=(1.0, 3.0))
    m_mid = particle_mass(1e-4, 2.0)
    f = mass_fraction(d, m_lo=m_mid)
    assert 0 < f[0, 0] < 0.05 and 0.95 < f[1, 0] <= 1
    f_all = mass_fraction(d, m_lo=0)
    np.testing.assert_allclose(f_all, 1)
    lo, hi = mass_fraction(d, None, m_mid), mass_fraction(d, m_mid, None)
    np.testing.assert_allclose(lo + hi, 1, atol=1e-12)
    assert np.isclose(select_mass(d, m_mid).total() + select_mass(d, None, m_mid).total(), d.total())


def test_integrate_with_error(f20):
    best, uni, err = integrate_with_error(f20, vel=(11.0, 30.0))
    assert err == abs(best - uni) and best > 0
