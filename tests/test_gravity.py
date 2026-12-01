import numpy as np
import pytest

from conftest import make_data
from stenvi_toolkit.gravity_focus import (focus, escape_speed, bin_focus_factor, opik_factor,
                                          geometric_shielding_factor, apply_isotropic_focusing,
                                          galilean_shift, incoming_asymptote, GM_EARTH)

R0 = np.array([6778.0, 0, 0])


def iso_one_bin(lo, hi, n_az=36, n_el=18):
    edges = np.arange(0, 81, 4.0)
    d = make_data(n_az, n_el, vel=edges)
    j = int(np.searchsorted(edges, lo))
    mask = np.zeros(len(edges) - 1)
    mask[j] = 1
    d.flux *= mask[None, None, :, None, None, None]
    return d


def test_opik_total_factor_no_shielding():
    d = iso_one_bin(20, 24)
    out = focus(d, R0, R_block=0.0, n_sub=4, n_v=6)
    ve = escape_speed(6778.0)
    expect = bin_focus_factor(20, 24, ve)
    assert abs(out.total() / d.total() - expect) < 2e-3
    # narrow bin -> Opik's 1 + ve^2/v^2
    assert abs(expect - opik_factor(22, 6778.0)) < 0.01


def test_hyperbolic_shielding_closed_form():
    """At local speed v the blocked solid angle is (1-cos psi_c)/2 with
    sin psi_c = (R/r) sqrt(v_inf^2 + 2GM/R) / v (isotropic source -> flux fraction)."""
    d = iso_one_bin(20, 24, 72, 36)
    R = 6471.0
    free = focus(d, R0, R_block=0.0, n_sub=4, n_v=6)
    shld = focus(d, R0, R_block=R, n_sub=4, n_v=6)
    ve2 = 2 * GM_EARTH / 6778.0
    w = np.linspace(20, 24, 2001)[:-1] + 0.001                    # v_inf grid
    v = np.sqrt(w ** 2 + ve2)
    s = np.clip((R / 6778.0) * np.sqrt(w ** 2 + 2 * GM_EARTH / R) / v, 0, 1)
    blocked = (1 - np.sqrt(1 - s ** 2)) / 2
    weight = w * v ** 2                                           # phi dv ~ w (w^2 + ve^2) dw (constant f)
    expect = 1 - (blocked * weight).sum() / weight.sum()
    assert abs(shld.total() / free.total() - expect) < 3e-3


def test_geometric_limit():
    d = iso_one_bin(20, 24, 72, 36)
    out = focus(d, R0, gm=0.0, R_block=6471.0, n_sub=4, n_v=4)
    assert abs(out.total() / d.total() - geometric_shielding_factor(6778.0, 6471.0)) < 3e-3
    # gm = 0, no blocking -> identity
    same = focus(d, R0, gm=0.0, R_block=0.0, n_sub=2, n_v=2)
    np.testing.assert_allclose(same.flux[:, :, :20], d.flux, rtol=1e-9, atol=1e-15)


def test_asymptote_deflection_direction():
    """At perigee (+x, moving -y) of a hyperbola the arms lie behind the planet (-x):
    the particle came from -x travelling with a +x component, then was bent to -y.
    Analytically t_inf = (p + sqrt(e^2-1) q)/e with p = +x, q = h x p = -y."""
    r = np.array([[7000.0, 0, 0]])
    v = np.array([[0, -15.0, 0]])                     # moving tangentially = at perigee
    vinf, t, ok = incoming_asymptote(r, v, GM_EARTH, 0.0)
    assert ok[0] and np.isclose(vinf[0] ** 2, 225 - 2 * GM_EARTH / 7000)
    e = 7000 * 225 / GM_EARTH - 1                      # e = r_p v_p^2 / GM - 1
    np.testing.assert_allclose(t[0], [1 / e, -np.sqrt(e ** 2 - 1) / e, 0], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1)


def test_isotropic_helper():
    d = iso_one_bin(20, 24)
    out = apply_isotropic_focusing(d, 6778.0)
    ve = escape_speed(6778.0)
    assert np.isclose(out.total() / d.total(), bin_focus_factor(20, 24, ve), rtol=1e-9)
    sh = apply_isotropic_focusing(d, 6778.0, R_block=6471.0)
    assert np.isclose(sh.total() / out.total(), geometric_shielding_factor(6778.0, 6471.0))
    with pytest.raises(ValueError):
        apply_isotropic_focusing(make_data(4, 2, vel=(0, 10)), 6778.0, within="uniform_flux")


def test_galilean_zero_shift_is_identity():
    d = make_data(18, 9, vel=np.arange(0, 41, 4.0), isotropic=False)
    out = galilean_shift(d, (0, 0, 0), n_sub=2, n_v=4)
    np.testing.assert_allclose(out.flux, d.flux, rtol=1e-9)


def test_shielding_blocks_nadir_radiants_only():
    """gm=0, R=6471 at r=(6778,0,0): radiants within eta=asin(R/r) of nadir (-x,
    az=+-180, el=0) are removed; radiants near zenith (+x) are untouched."""
    d = make_data(36, 18, vel=np.arange(0, 81, 4.0), isotropic=False)
    out = focus(d, R0, gm=0.0, R_block=6471.0, n_sub=4, n_v=2)
    eta = np.degrees(np.arcsin(6471.0 / 6778.0))           # 72.7 deg
    az_c = d.centers("azi")
    el_c = d.centers("ele")
    u = np.stack(np.meshgrid(az_c, el_c, indexing="ij"), -1)
    cosang = np.cos(np.radians(u[..., 1])) * np.cos(np.radians(u[..., 0]))   # u . (+x)
    ang_nadir = np.degrees(np.arccos(-cosang))
    inner = ang_nadir < eta - 10                            # well inside the blocked cone
    outer = ang_nadir > eta + 10                            # well outside
    assert out.flux[:, :, :20][inner].sum() == 0
    np.testing.assert_allclose(out.flux[:, :, :20][outer], d.flux[outer], rtol=1e-9)


def test_zenith_attraction_two_paths():
    """A beam with radiant +y (az 90), v_inf 12-16 km/s, seen at r = +x. Solving the
    hyperbola for local radiants whose asymptote is +y gives two images in the x-y
    plane: the short path shifted ~9-13 deg towards the zenith (az ~ 77-81 deg) and the
    long path that swings round the planet (az ~ -167..-170 deg). With the planet as
    a blocker (R = 6471 km) the long path is shielded."""
    d = make_data(72, 36, vel=np.arange(0, 81, 4.0), isotropic=False)
    d.flux[:] = 0
    ia = int(np.searchsorted(d.edges["azi"][:, 0], 87.5))   # cell 87.5-92.5 az
    d.flux[ia, 17:19, 3] = 1.0                              # el -5..5, 12-16 km/s
    out = focus(d, R0, R_block=0.0, n_sub=4, n_v=4)
    w = out.flux.sum(axis=(1, 2, 3, 4, 5))                  # per azimuth bin
    az_c = out.centers("azi")
    short = (az_c > 70) & (az_c < 90)
    long_ = (az_c < -160) | (az_c > 175)
    assert az_c[np.argmax(w)] == pytest.approx(77.5, abs=5)  # peak moved from 90 towards +x
    assert w[short].sum() + w[long_].sum() > 0.97 * w.sum()  # both images, nothing elsewhere
    assert w[long_].sum() > 0
    shielded = focus(d, R0, R_block=6471.0, n_sub=4, n_v=4).flux.sum(axis=(1, 2, 3, 4, 5))
    assert shielded[long_].sum() < 1e-3 * w[long_].sum()
    np.testing.assert_allclose(shielded[short], w[short], rtol=1e-9)


def test_galilean_isotropic_closed_form():
    """Isotropic shell [v1, v2] seen by an observer moving with V < v1:
    total flux factor 1 + 2 V^2 / (3 (v1^2 + v2^2))."""
    edges = np.arange(0, 81, 4.0)
    d = make_data(36, 18, vel=edges)
    m = np.zeros(20)
    m[5] = 1                                                # 20-24 km/s
    d.flux *= m[None, None, :, None, None, None]
    V = 8.0
    out = galilean_shift(d, (V, 0, 0), n_sub=8, n_v=16)
    expect = 1 + 2 * V ** 2 / (3 * (20 ** 2 + 24 ** 2))
    assert abs(out.total() / d.total() - expect) < 3e-3
    # flux comes preferentially from the direction of motion (+x radiants)
    w = out.flux.sum(axis=(1, 2, 3, 4, 5))
    assert w[np.abs(out.centers("azi")) < 30].sum() > w[np.abs(out.centers("azi")) > 150].sum()
