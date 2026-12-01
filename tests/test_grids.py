import numpy as np
import pytest

from conftest import make_data
from stenvi_toolkit.grids import (RectGrid, IglooGrid, HealpixGrid, rebin_angular, overlap_matrix,
                                  solid_angle, CellFlux)
from stenvi_toolkit.frames import transfer_matrix


def test_solid_angles():
    g = RectGrid.regular(72, 36)
    assert np.isclose(g.solid_angles().sum(), 4 * np.pi, rtol=1e-12)
    assert np.isclose(solid_angle(0, 360, 0, 90), 2 * np.pi)
    ig = IglooGrid.equal_area(10)
    assert ig.covers_sphere()
    om = ig.solid_angles()
    assert om.max() / om.min() < 2.5          # roughly equal area (pole caps are single cells)


def test_coarsen_reproduces_10deg_file(f5, f10):
    c = rebin_angular(f5, RectGrid.from_sei(f10))
    assert abs(c.total() - f5.total()) < 1e-10 * f5.total()
    # agreement limited by the 5 printed digits of the IMEM2 files
    assert np.abs(c.flux - f10.flux).max() / f10.flux.max() < 5e-5


def test_refine_pchip_beats_uniform(f5, f10):
    def l1(pred):
        a, b = pred.flux.sum(axis=(2, 3, 4, 5)), f5.flux.sum(axis=(2, 3, 4, 5))
        return np.abs(a - b).sum() / b.sum()
    g5 = RectGrid.from_sei(f5)
    e_u = l1(rebin_angular(f10, g5, method="exact"))
    e_p = l1(rebin_angular(f10, g5, method="pchip"))
    assert e_p < e_u
    print(f"10->5 deg refinement L1 error: uniform {e_u:.4f}, pchip {e_p:.4f}")


def test_igloo_rebin_conserves(f10):
    out = rebin_angular(f10, IglooGrid.equal_area(15))
    assert isinstance(out, CellFlux)
    assert abs(out.total() - f10.total()) < 1e-10 * f10.total()


def test_healpix_rebin_conserves():
    pytest.importorskip("astropy_healpix")
    d = make_data(36, 18, isotropic=True)
    hp = HealpixGrid(nside=4)
    assert np.isclose(hp.solid_angles().sum(), 4 * np.pi)
    out = rebin_angular(d, hp, n_sub=16)
    assert abs(out.total() - d.total()) < 1e-12 * d.total()
    # isotropic input -> every equal-area pixel gets ~ the same flux
    per = out.flux.sum(axis=(1, 2, 3, 4))
    assert np.abs(per / per.mean() - 1).max() < 0.03


def test_integration_vs_sampling_against_exact():
    """Exact overlap vs deterministic quadrature vs Monte Carlo for rect -> igloo."""
    src, dst = RectGrid.regular(36, 18), IglooGrid.equal_area(15)
    W, err = overlap_matrix(src, dst)
    assert err == 0.0
    ident = lambda v: v
    errs_q = [np.abs(transfer_matrix(src, dst, ident, n) - W).max() for n in (4, 8, 16)]
    errs_mc = [np.abs(transfer_matrix(src, dst, ident, method="montecarlo", n_mc=n, rng=1) - W).max()
               for n in (16, 256, 4096)]
    assert errs_q[-1] < errs_q[0] and errs_mc[-1] < errs_mc[0]
    assert errs_q[-1] < errs_mc[1]       # quadrature with 256 pts/cell beats MC with 256 pts/cell
    np.testing.assert_allclose(W.sum(1), 1, rtol=1e-12)
