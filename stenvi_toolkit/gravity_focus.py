"""Gravitational focusing and planetary shielding of a STENVI flux distribution.

Physics (see docs/stenvi_toolkit_methods.tex):

* Liouville: along a trajectory the phase-space density f is conserved. The
  cross-sectional flux per speed and solid angle is phi = f v^3, so a particle seen
  locally with speed v came from infinity with v_inf^2 = v^2 - v_esc^2(r) and
  phi_local(v, Omega) = phi_inf(v_inf, Omega_inf) (v / v_inf)^3.
* Integrating an isotropic source over all local directions gives Opik's total-flux
  factor  1 + v_esc^2 / v_inf^2  (the "Opik test" used for NASA MEM 3).
* Shielding: a locally observed particle whose past (hyperbolic) path passed
  below the blocking radius R (perigee q < R, already past perigee) cannot exist.
  For v_esc -> 0 this is the geometric cone sin(eta) = R/r, i.e. the isotropic
  factor (1 + cos eta)/2.

Within a source speed bin the phase-space density is assumed constant
(phi proportional to v^3), which keeps the focusing of the lowest bin (v_lo = 0)
finite: the bin-averaged isotropic factor is 1 + 2 v_esc^2 / (v_lo^2 + v_hi^2).

IMPORTANT: the input must be the *unfocused* distribution in a non-rotating,
planet-centred frame with velocities relative to the planet, defined "at infinity"
(outside the planet's sphere of influence). A .sei file written for a spacecraft
gives velocities relative to the spacecraft and may already include focusing and
shielding (NASA MEM 3 output does); applying this module to such a file would
double-count. Use galilean_shift() to move between planet- and spacecraft-relative
velocities.

    from stenvi_toolkit.gravity_focus import focus, apply_isotropic_focusing
    near = focus(data_inf, r_vec_km=(6778, 0, 0))                  # directional
    iso = apply_isotropic_focusing(data_inf, r_km=6778)            # speed-only
"""
import numpy as np
from scipy import sparse

try:
    from .grids import RectGrid, azel_to_vec
    from .flux import rebin_axis
except ImportError:
    from grids import RectGrid, azel_to_vec
    from flux import rebin_axis

GM_EARTH = 398600.4418           # km^3/s^2
R_EARTH = 6378.137               # km (equatorial)
R_EARTH_BLOCK = 6471.0           # km, NASA MEM 3 blocking radius (R + 100 km atmosphere)


def escape_speed(r_km, gm=GM_EARTH):
    return np.sqrt(2 * gm / np.asarray(r_km, float))


def opik_factor(v_inf, r_km, gm=GM_EARTH):
    """Total-flux focusing factor for an isotropic source at speed v_inf [km/s]."""
    return 1 + escape_speed(r_km, gm) ** 2 / np.asarray(v_inf, float) ** 2


def geometric_shielding_factor(r_km, R_block=R_EARTH_BLOCK):
    """Fraction of an isotropic flux not blocked by a sphere of radius R_block seen
    from distance r (straight lines): (1 + cos eta)/2, sin eta = R/r."""
    s = np.clip(R_block / np.asarray(r_km, float), 0, 1)
    return 0.5 * (1 + np.sqrt(1 - s ** 2))


def bin_focus_factor(v_lo, v_hi, v_esc, within="constant_f"):
    """Bin-averaged isotropic focusing factor for a speed bin [v_lo, v_hi] at infinity.
    within="constant_f": 1 + 2 ve^2/(v_lo^2 + v_hi^2)  (finite for v_lo = 0)
    within="uniform_flux": 1 + ve^2/(v_lo v_hi)         (infinite for v_lo = 0)"""
    v_lo, v_hi = np.asarray(v_lo, float), np.asarray(v_hi, float)
    if within == "constant_f":
        return 1 + 2 * v_esc ** 2 / (v_lo ** 2 + v_hi ** 2)
    if within == "uniform_flux":
        with np.errstate(divide="ignore"):
            return 1 + v_esc ** 2 / (v_lo * v_hi)
    raise ValueError(within)


def apply_isotropic_focusing(data, r_km, gm=GM_EARTH, R_block=None, within="constant_f", shift_speeds=True):
    """Speed-only (direction-independent) focusing: every speed bin is multiplied by
    its bin-averaged Opik factor, speeds are shifted to v = sqrt(v_inf^2 + ve^2) and
    re-binned onto the original edges (top edge extended to hold the shifted flux),
    and an optional geometric shielding factor is applied. Directions are unchanged,
    so this is only appropriate for orbit/direction-averaged use."""
    ve = float(escape_speed(r_km, gm))
    e = data.edges["vel"]
    fac = bin_focus_factor(e[:, 0], e[:, 1], ve, within)
    if not np.all(np.isfinite(fac)):
        raise ValueError("infinite focusing factor for a bin starting at 0 km/s; use within='constant_f'")
    out = data.copy(data.flux * fac[None, None, :, None, None, None])
    note = f"isotropic focusing r={r_km} km, v_esc={ve:.4g} km/s, within-bin={within}"
    if shift_speeds:
        shifted = np.sqrt(e ** 2 + ve ** 2)
        tmp = out.copy(out.flux, vel=shifted)
        edges = data.contiguous_edges("vel").copy()
        edges[-1] = max(edges[-1], shifted[-1, 1])
        out = rebin_axis(tmp, "vel", edges, method="uniform", outside="clip")
        note += f"; speeds shifted and re-binned (top edge {edges[-1]:.4g} km/s)"
    if R_block:
        g = float(geometric_shielding_factor(r_km, R_block))
        out.flux *= g
        note += f"; geometric shielding R={R_block} km factor {g:.5f}"
    return out.note(note)


# -- phase-space mapping engine ---------------------------------------------
def incoming_asymptote(r_vec, v_vec, gm, R_block=0.0):
    """For local states (position r_vec [km], travel velocity v_vec [km/s], arrays
    (M,3)) return (v_inf [km/s], travel direction at infinity (M,3), valid mask).
    invalid = bound orbit (v < v_esc) or shielded (past perigee with q < R_block)."""
    r_vec = np.broadcast_to(np.asarray(r_vec, float), v_vec.shape)
    r = np.linalg.norm(r_vec, axis=1)
    v2 = np.einsum("ij,ij->i", v_vec, v_vec)
    v = np.sqrt(v2)
    vinf2 = v2 - 2 * gm / r
    valid = vinf2 > 0
    vinf = np.sqrt(np.clip(vinf2, 0, None))
    outward = np.einsum("ij,ij->i", r_vec, v_vec) > 0
    h = np.cross(r_vec, v_vec)
    hn = np.linalg.norm(h, axis=1)
    vhat = v_vec / np.where(v > 0, v, 1)[:, None]
    if gm == 0:
        q = hn / np.where(v > 0, v, 1)                # impact parameter
        tdir = vhat.copy()
    else:
        ev = np.cross(v_vec, h) / gm - r_vec / r[:, None]
        e = np.linalg.norm(ev, axis=1)
        radial = hn < 1e-9 * r * np.maximum(v, 1e-30)
        p = ev / np.where(e > 0, e, 1)[:, None]
        qhat = np.cross(h / np.where(hn > 0, hn, 1)[:, None], p)
        se = np.sqrt(np.clip(e ** 2 - 1, 0, None))
        tdir = (p + se[:, None] * qhat) / np.where(e > 0, e, 1)[:, None]
        tdir = np.where(radial[:, None], vhat, tdir)
        q = np.where(radial, 0.0, hn ** 2 / (gm * (1 + e)))
    shielded = outward & (q < R_block)
    return vinf, tdir, valid & ~shielded


def _speed_nodes(dst_v, n_v, breaks=None):
    """Gauss-Legendre nodes/weights on every destination speed bin, split at the
    given break points (local speeds where the source bin changes)."""
    x, w = np.polynomial.legendre.leggauss(n_v)
    vq, wv, ib = [], [], []
    br = np.asarray([] if breaks is None else breaks, float)
    for j, (lo, hi) in enumerate(dst_v):
        pts = np.unique(np.r_[lo, br[(br > lo) & (br < hi)], hi])
        for a, b in zip(pts[:-1], pts[1:]):
            vq.append(0.5 * (a + b) + 0.5 * (b - a) * x)
            wv.append(0.5 * (b - a) * w)
            ib.append(np.full(n_v, j))
    return np.concatenate(vq), np.concatenate(wv), np.concatenate(ib)


def phase_space_operator(data, mapping, n_sub=4, n_v=6, vel_edges=None, v_breaks=None, chunk_points=2_000_000):
    """Sparse matrix M (dst (az,el,vel) x src (az,el,vel)) such that
    flux_dst = M @ flux_src, for a velocity-space mapping that conserves phase-space
    density. `mapping(radiant u (M,3), speed v (M,)) -> (src speed, src radiant (M,3),
    valid)` gives, for a local (destination) particle, the source state it came from.
    Within source bins f is taken constant (phi ~ v^3 dv dOmega). v_breaks: local
    speeds at which the integrand jumps (split points for the speed quadrature)."""
    grid = RectGrid.from_sei(data)
    src_v = data.edges["vel"]
    dst_v = src_v if vel_edges is None else np.c_[vel_edges[:-1], vel_edges[1:]]
    nv_s, nv_d = len(src_v), len(dst_v)
    cell, u, wq = grid.quadrature(n_sub)                       # (P,)
    omega = grid.solid_angles()
    vq, wv, ibin = _speed_nodes(dst_v, n_v, v_breaks)
    P, Q = len(cell), len(vq)
    s_edges = np.r_[src_v[:, 0], src_v[-1, 1]]
    chunk = max(1, int(chunk_points // Q))          # bound memory: process angular points in chunks
    R, C, W = [], [], []
    for a in range(0, P, chunk):
        sl = slice(a, a + chunk)
        n = len(cell[sl])
        vs, us, ok = mapping(np.repeat(u[sl], Q, axis=0), np.tile(vq, n))
        iv_s = np.searchsorted(s_edges, vs, side="right") - 1
        ok &= (iv_s >= 0) & (iv_s < nv_s)
        c_s = grid.locate(us)
        ok &= c_s >= 0
        weight = np.repeat(wq[sl] * omega[cell[sl]], Q) * np.tile(wv * vq ** 3, n)
        ok = np.nonzero(ok)[0]
        iv_s, c_s = iv_s[ok], c_s[ok]
        norm = omega[c_s] * (src_v[iv_s, 1] ** 4 - src_v[iv_s, 0] ** 4) / 4.0
        R.append(np.repeat(cell[sl], Q)[ok] * nv_d + np.tile(ibin, n)[ok])
        C.append(c_s * nv_s + iv_s)
        W.append(weight[ok] / norm)
    return sparse.csr_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))),
                             shape=(grid.n * nv_d, grid.n * nv_s))


def _apply_operator(data, M, vel_edges=None):
    sh = data.flux.shape
    src = data.flux.reshape(sh[0] * sh[1] * sh[2], -1)
    nv_d = sh[2] if vel_edges is None else len(vel_edges) - 1
    out = (M @ src).reshape((sh[0], sh[1], nv_d) + sh[3:])
    kw = {} if vel_edges is None else {"vel": np.c_[vel_edges[:-1], vel_edges[1:]]}
    return data.copy(out, **kw)


def focus(data, r_vec_km, gm=GM_EARTH, R_block=R_EARTH_BLOCK, n_sub=4, n_v=6, vel_edges=None,
          error_estimate=True):
    """Direction-dependent gravitational focusing + shielding at position r_vec_km
    (planet-centred, in the frame of the file's directions; directions = radiants).
    Returns SeiData of the local flux. vel_edges defaults to the source edges with the
    top edge raised to sqrt(v_max^2 + v_esc^2) so no focused flux is lost."""
    r_vec = np.asarray(r_vec_km, float)
    r = np.linalg.norm(r_vec)
    if R_block and r <= R_block:
        raise ValueError("position inside the blocking radius")
    ve = float(escape_speed(r, gm))
    if vel_edges is None:
        vel_edges = data.contiguous_edges("vel").copy()
        vel_edges[-1] = np.sqrt(vel_edges[-1] ** 2 + ve ** 2)

    def mapping(u, v):
        vinf, tdir, ok = incoming_asymptote(r_vec, -v[:, None] * u, gm, R_block)
        return vinf, -tdir, ok

    # source speed edges seen locally (direction independent): exact split points
    breaks = np.sqrt(data.contiguous_edges("vel") ** 2 + ve ** 2)
    M = phase_space_operator(data, mapping, n_sub, n_v, vel_edges, breaks)
    out = _apply_operator(data, M, vel_edges)
    note = (f"gravitational focusing (Liouville, hyperbolic back-tracing) at r={tuple(np.round(r_vec, 3))} km, "
            f"GM={gm}, v_esc={ve:.4g} km/s, R_block={R_block} km; quadrature n_sub={n_sub}, n_v={n_v}")
    if error_estimate:
        Mh = phase_space_operator(data, mapping, max(1, n_sub // 2), max(2, n_v // 2), vel_edges, breaks)
        diff = np.abs(_apply_operator(data, Mh, vel_edges).flux - out.flux).sum()
        note += f"; est. quadrature error (L1/total) {diff / max(out.total(), 1e-300):.2e}"
    note += f"; total factor {out.total() / data.total() if data.total() else float('nan'):.5f}"
    return out.note(note)


def galilean_shift(data, V_km_s, n_sub=4, n_v=6, vel_edges=None):
    """Change the velocity reference: a particle with travel velocity w relative to an
    observer moving with V (frame of the file) has velocity w + V in the source frame.
    E.g. planet-relative -> spacecraft-relative with V = spacecraft velocity.
    Phase-space density is conserved; the cross-sectional flux is f |w|^3 dw dOmega."""
    V = np.asarray(V_km_s, float)

    def mapping(u, v):
        s = -v[:, None] * u + V                      # source travel velocity
        sv = np.linalg.norm(s, axis=1)
        return sv, -s / np.where(sv > 0, sv, 1)[:, None], sv > 0

    if vel_edges is None:
        vel_edges = data.contiguous_edges("vel").copy()
        vel_edges[-1] += np.linalg.norm(V)
    M = phase_space_operator(data, mapping, n_sub, n_v, vel_edges)
    return _apply_operator(data, M, vel_edges).note(
        f"Galilean velocity shift by V={tuple(V)} km/s (Liouville), n_sub={n_sub}, n_v={n_v}")


def main(argv=None):
    import argparse
    import os
    try:
        from .sei_io import read_sei, write_sei
    except ImportError:
        from sei_io import read_sei, write_sei
    ap = argparse.ArgumentParser(description="Apply gravitational focusing/shielding to an UNFOCUSED, "
                                             "planet-centred .sei distribution (see module docstring).")
    ap.add_argument("--sei", required=True)
    ap.add_argument("--r", nargs="+", type=float, required=True, metavar="KM",
                    help="position: |r| (isotropic mode) or x y z [km] in the direction frame of the file")
    ap.add_argument("--isotropic", action="store_true", help="speed-only focusing (no direction change)")
    ap.add_argument("--gm", type=float, default=GM_EARTH, help="GM [km^3/s^2] (default Earth)")
    ap.add_argument("--r-block", type=float, default=R_EARTH_BLOCK,
                    help="blocking radius [km]; 0 = no shielding (default 6471 = Earth + 100 km)")
    ap.add_argument("--n-sub", type=int, default=4)
    ap.add_argument("--n-v", type=int, default=6)
    ap.add_argument("-o", "--output")
    a = ap.parse_args(argv)
    data = read_sei(a.sei)
    if a.isotropic:
        out = apply_isotropic_focusing(data, float(np.linalg.norm(a.r)), a.gm, a.r_block or None)
    else:
        if len(a.r) != 3:
            ap.error("directional focusing needs --r x y z")
        out = focus(data, a.r, a.gm, a.r_block, a.n_sub, a.n_v)
    print(out.history[-1])
    path = a.output or f"{os.path.splitext(a.sei)[0]}_focused.sei"
    write_sei(out, path)
    print(f"total flux {data.total():.6g} -> {out.total():.6g}; wrote {path}")


if __name__ == "__main__":
    main()
