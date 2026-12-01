import numpy as np
import pytest

from conftest import make_data
from stenvi_toolkit.frames import (rotate, rot_x, rot_z, R_EQJ2000_TO_ECLJ2000, frame_matrix, check_rotation,
                                   AngularConvention, convert_convention, frame_from_vectors, lvlh_matrix)
from stenvi_toolkit.grids import RectGrid, vec_to_azel


def test_identity_exact(f20):
    out = rotate(f20, np.eye(3))
    np.testing.assert_allclose(out.flux, f20.flux, rtol=1e-12, atol=1e-15)


def test_z_rotation_one_bin_is_roll(f20):
    w = 360 / f20.flux.shape[0]
    # passive rotation by -w about z: azimuth increases by w -> roll by +1 bin
    out = rotate(f20, rot_z(-w))
    np.testing.assert_allclose(out.flux, np.roll(f20.flux, 1, axis=0), rtol=1e-12, atol=1e-15)


def test_total_conserved_and_inverse(f10):
    R = frame_matrix("EQJ2000", "ECLJ2000")
    fwd = rotate(f10, R, n_sub=8)
    assert abs(fwd.total() - f10.total()) < 1e-12 * f10.total()
    back = rotate(fwd, R.T, n_sub=8)
    err = np.abs(back.flux.sum(axis=(2, 3, 4, 5)) - f10.flux.sum(axis=(2, 3, 4, 5))).sum() / f10.total()
    assert err < 0.1                  # two rotations = two re-binnings (smoothing), stated tolerance
    assert any("redistribution error" in h for h in fwd.history)


def test_obliquity_matrix():
    ncp = R_EQJ2000_TO_ECLJ2000 @ np.array([0, 0, 1.0])
    az, el = vec_to_azel(ncp)
    assert np.isclose(az, 90) and np.isclose(el, 90 - 23.4392911, atol=1e-6)


def test_spice_matrix_matches():
    sp = pytest.importorskip("spiceypy")
    from stenvi_toolkit.spice import frame_matrix as spice_frame
    np.testing.assert_allclose(spice_frame("J2000", "ECLIPJ2000", et=0.0), R_EQJ2000_TO_ECLJ2000, atol=1e-12)


def test_spice_with_kernels():
    """Kernel-based path: set STENVI_SPICE_KERNELS to a folder with naif0012.tls and
    pck00011.tpc (NAIF generic kernels)."""
    import os
    pytest.importorskip("spiceypy")
    folder = os.environ.get("STENVI_SPICE_KERNELS")
    if not folder or not os.path.exists(os.path.join(folder, "naif0012.tls")):
        pytest.skip("STENVI_SPICE_KERNELS not set")
    from stenvi_toolkit import spice
    spice.load_kernels([os.path.join(folder, k) for k in ("naif0012.tls", "pck00011.tpc")])
    et = spice.epoch(utc="2027-01-01T12:00:00")
    assert abs(et - (27 * 365.25 * 86400)) < 86400 * 2           # ~27 yr after J2000
    R = spice.frame_matrix("J2000", "IAU_EARTH", utc="2027-01-01T12:00:00")
    check_rotation(R)
    pole_tilt = np.degrees(np.arccos((R @ [0, 0, 1.0])[2]))
    assert pole_tilt < 1.0                                         # precession since J2000 ~0.15 deg
    R2 = spice.frame_matrix("J2000", "IAU_EARTH", et=et + 86164.0905)   # one sidereal day later
    assert np.allclose(R, R2, atol=1e-4)


def test_improper_refused():
    with pytest.raises(ValueError):
        check_rotation(np.diag([1, -1, 1]))
    with pytest.raises(ValueError):
        frame_matrix("EQJ2000", "LVLH")


def test_convention_azimuth_sense_mirror(f20):
    """Clockwise azimuth = mirror image: bins reverse order (grid symmetric about 0)."""
    out = convert_convention(f20, AngularConvention(), AngularConvention(az_sense=-1))
    np.testing.assert_allclose(out.flux, f20.flux[::-1], rtol=1e-12, atol=1e-15)


def test_convention_travel_is_antipode():
    d = make_data(36, 18, isotropic=False)
    out = convert_convention(d, AngularConvention(), AngularConvention(direction="travel"))
    # antipode of (az, el) is (az+180, -el): roll by half the azimuth bins and flip elevation
    np.testing.assert_allclose(out.flux, np.roll(d.flux, 18, axis=0)[:, ::-1], rtol=1e-12, atol=1e-15)


def test_two_vector_and_lvlh():
    R = frame_from_vectors([1, 1, 0], [0, 0, 1])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R @ (np.array([1, 1, 0]) / np.sqrt(2)), [1, 0, 0])
    L = lvlh_matrix([7000, 0, 0], [0, 7.5, 0])
    assert np.allclose(L @ np.array([-1, 0, 0]), [0, 0, 1])      # nadir -> +z
    assert np.allclose(L @ np.array([0, 1, 0]), [1, 0, 0])       # velocity -> +x
