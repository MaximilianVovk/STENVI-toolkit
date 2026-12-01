"""Direction conventions, reference-frame matrices, and flux-conserving rotated
rebinning of STENVI direction distributions.

Internal convention (see docs/conventions.md): a direction (az, el) is the unit
vector  u = (cos el cos az, cos el sin az, sin el)  in a right-handed frame;
az is measured from +x towards +y, el from the x-y plane towards +z.
Whether u points to the *radiant* (where particles come from) or along the
particle *travel* direction is a property of the file, stated explicitly with
AngularConvention, never assumed by the rotation code.

    from stenvi_toolkit.frames import rotate, R_EQJ2000_TO_ECLJ2000, rot_z
    ecl = rotate(data_eq, R_EQJ2000_TO_ECLJ2000)          # SeiData, same grid
    ecl = rotate(data_eq, frame_matrix("EQJ2000", "ECLJ2000"), dst_grid=RectGrid.regular(72, 36))

A rotation matrix R maps vector *components*: u_dst = R @ u_src (passive frame
change). Total flux is conserved for any proper rotation (no masking, no clipping);
only the split between destination bins carries a quadrature error, which is
estimated and stored in data.history.
"""
from dataclasses import dataclass

import numpy as np

try:
    from .grids import RectGrid, CellGrid, azel_to_vec, vec_to_azel, CellFlux, DEG
    from .sei_io import AXES
except ImportError:
    from grids import RectGrid, CellGrid, azel_to_vec, vec_to_azel, CellFlux, DEG
    from sei_io import AXES

# IAU 1976 obliquity of the ecliptic at J2000, 84381.448 arcsec, the value SPICE uses
# for its built-in ECLIPJ2000 frame.
OBLIQUITY_J2000_DEG = 84381.448 / 3600.0


def rot_x(angle_deg):
    """Passive rotation of the frame about +x by angle (components transform)."""
    c, s = np.cos(angle_deg * DEG), np.sin(angle_deg * DEG)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def rot_y(angle_deg):
    c, s = np.cos(angle_deg * DEG), np.sin(angle_deg * DEG)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def rot_z(angle_deg):
    c, s = np.cos(angle_deg * DEG), np.sin(angle_deg * DEG)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


R_EQJ2000_TO_ECLJ2000 = rot_x(OBLIQUITY_J2000_DEG)
FRAMES = {"EQJ2000": np.eye(3), "J2000": np.eye(3), "ECLJ2000": R_EQJ2000_TO_ECLJ2000,
          "ECLIPJ2000": R_EQJ2000_TO_ECLJ2000}   # matrix from EQJ2000 to the frame


def frame_matrix(src, dst):
    """Matrix from inertial frame `src` to `dst` (names in FRAMES). Local/orbital frames
    need state information: use frame_from_vectors / lvlh_matrix / spice.frame_matrix."""
    try:
        return FRAMES[dst.upper()] @ FRAMES[src.upper()].T
    except KeyError as exc:
        raise ValueError(f"unknown inertial frame {exc}; known: {sorted(FRAMES)}. "
                         "Local or orbital frames need orbit/attitude data "
                         "(frame_from_vectors, lvlh_matrix, or spice.frame_matrix).") from None


def frame_from_vectors(primary, secondary, primary_axis="x", secondary_axis="z"):
    """Two-vector frame (like SPICE TWOVEC): primary_axis along `primary`,
    secondary_axis in the plane of primary and secondary. Vectors in the source
    frame; returns R with u_new = R @ u_src."""
    p = np.asarray(primary, float)
    s = np.asarray(secondary, float)
    if np.linalg.norm(np.cross(p, s)) < 1e-12 * np.linalg.norm(p) * np.linalg.norm(s):
        raise ValueError("primary and secondary vectors are parallel")
    ax = {"x": 0, "y": 1, "z": 2}
    i, j = ax[primary_axis], ax[secondary_axis]
    if i == j:
        raise ValueError("axes must differ")
    k = 3 - i - j
    e = [None] * 3
    e[i] = p / np.linalg.norm(p)
    t = s - (s @ e[i]) * e[i]
    e[j] = t / np.linalg.norm(t)
    # right-handed: e[k] = e[k+1] x e[k+2]
    e[k] = np.cross(e[(k + 1) % 3], e[(k + 2) % 3])
    return np.array(e)


def lvlh_matrix(r, v):
    """Local-vertical/local-horizontal frame from position r and velocity v (any
    inertial frame): x = along-track (completes the triad), y = -orbit normal,
    z = nadir. Returns R with u_lvlh = R @ u_inertial."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    z = -r / np.linalg.norm(r)
    h = np.cross(r, v)
    y = -h / np.linalg.norm(h)
    x = np.cross(y, z)
    return np.array([x, y, z])


def check_rotation(R, allow_improper=False, tol=1e-9):
    """Validate a 3x3 direction matrix. An improper matrix (det = -1) changes the
    handedness; it is refused unless allow_improper=True, because a convention change
    (e.g. azimuth measured clockwise) must be stated explicitly."""
    R = np.asarray(R, float)
    if R.shape != (3, 3):
        raise ValueError("rotation matrix must be 3x3")
    if not np.allclose(R @ R.T, np.eye(3), atol=tol):
        raise ValueError("matrix is not orthonormal")
    det = np.linalg.det(R)
    if det < 0 and not allow_improper:
        raise ValueError("improper matrix (det = -1): handedness change; pass allow_improper=True "
                         "only if this is intended, or use AngularConvention for convention changes")
    return R


@dataclass(frozen=True)
class AngularConvention:
    """How a file's (az, el) relate to the internal right-handed unit vector.

    az_offset_deg: internal azimuth of the file's az = 0 direction.
    az_sense: +1 if file azimuth increases from +x towards +y (counter-clockwise seen
              from +z), -1 if clockwise (a reflection: changes handedness).
    elevation: "elevation" (from the x-y plane) or "colatitude" (from +z).
    direction: "radiant" (vector points to where particles come from) or "travel".
    """
    az_offset_deg: float = 0.0
    az_sense: int = 1
    elevation: str = "elevation"
    direction: str = "radiant"

    def to_vector(self, az, el):
        """File (az, el) -> internal radiant unit vector."""
        a = self.az_offset_deg + self.az_sense * np.asarray(az, float)
        e = 90.0 - np.asarray(el, float) if self.elevation == "colatitude" else np.asarray(el, float)
        u = azel_to_vec(a, e)
        return -u if self.direction == "travel" else u

    def from_vector(self, u, az_min=-180.0):
        """Internal radiant unit vector -> file (az, el)."""
        u = -np.asarray(u) if self.direction == "travel" else np.asarray(u)
        a, e = vec_to_azel(u)
        az = self.az_sense * (a - self.az_offset_deg)
        az = az_min + (az - az_min) % 360.0
        el = 90.0 - e if self.elevation == "colatitude" else e
        return az, el


INTERNAL = AngularConvention()


def transfer_matrix(src, dst, func, n_sub=8, method="quadrature", n_mc=None, rng=None):
    """T[s, d]: fraction of source cell s mapped by direction function `func`
    (unit vectors (M,3) -> (M,3)) into destination cell d.

    method="quadrature": n_sub x n_sub equal-area sub-cells per source cell
    (deterministic, integration-based). method="montecarlo": n_mc uniform random
    directions per source cell (sampling-based). Both conserve the total exactly
    when dst covers the sphere (rows sum to 1)."""
    if method == "quadrature":
        cell, vec, w = src.quadrature(n_sub)
    elif method == "montecarlo":
        rng = np.random.default_rng(rng)
        n_mc = n_mc or n_sub * n_sub
        cell = np.repeat(np.arange(src.n), n_mc)
        if not src.rectangular:
            raise ValueError("montecarlo needs a rectangular/igloo source grid")
        u1, u2 = rng.random(cell.size), rng.random(cell.size)
        az = src.az_lo[cell] + (src.az_hi - src.az_lo)[cell] * u1
        s0, s1 = np.sin(src.el_lo[cell] * DEG), np.sin(src.el_hi[cell] * DEG)
        el = np.arcsin(s0 + (s1 - s0) * u2) / DEG
        vec, w = azel_to_vec(az, el), np.full(cell.size, 1.0 / n_mc)
    else:
        raise ValueError(f"unknown method {method!r}")
    d = dst.locate(func(vec))
    ok = d >= 0
    T = np.zeros((src.n, dst.n))
    np.add.at(T, (cell[ok], d[ok]), w[ok])
    return T


def remap_directions(data, func, dst_grid=None, n_sub=8, method="quadrature", label="remap", **kw):
    """Apply a direction mapping to every azimuth/elevation cell of SeiData and
    redistribute the flux onto dst_grid (default: the source grid). `func` may be a
    list with one function per LAT bin (orientation varying along the orbit).
    Returns SeiData (RectGrid) or CellFlux; history records the quadrature error
    estimate = flux-weighted L1 difference between n_sub and n_sub/2."""
    src = RectGrid.from_sei(data)
    dst = dst_grid or src
    sh = data.flux.shape
    cells = data.flux.reshape((sh[0] * sh[1],) + sh[2:])           # (cell, vel, dia, lat, den)
    funcs = func if isinstance(func, (list, tuple)) else [func] * sh[4]
    if len(funcs) != sh[4]:
        raise ValueError("need one direction function per LAT bin")
    out = np.zeros((dst.n,) + sh[2:])
    err = 0.0
    cache = {}
    for l, f in enumerate(funcs):
        if id(f) not in cache:
            T = transfer_matrix(src, dst, f, n_sub, method, **kw)
            Th = transfer_matrix(src, dst, f, max(1, n_sub // 2), method, **kw) if method == "quadrature" else None
            cache[id(f)] = (T, Th)
        T, Th = cache[id(f)]
        block = cells[:, :, :, l, :].reshape(src.n, -1)
        res = T.T @ block
        out[:, :, :, l, :] = res.reshape((dst.n,) + sh[2:4] + sh[5:])
        if Th is not None:
            err += np.abs(res - Th.T @ block).sum()
    tot = data.total()
    rel_err = err / tot if tot else 0.0
    lost = 1 - out.sum() / tot if tot else 0.0
    note = (f"{label}: direction remap ({method}, n_sub={n_sub}) onto {type(dst).__name__} "
            f"{getattr(dst, 'shape', dst.n)}; est. redistribution error (L1/total) = {rel_err:.2e}; "
            f"flux not covered by dst = {lost:.2e}")
    if isinstance(dst, RectGrid):
        new = data.copy(out.reshape(dst.shape + sh[2:]), azi=np.c_[dst.az_edges[:-1], dst.az_edges[1:]],
                        ele=np.c_[dst.el_edges[:-1], dst.el_edges[1:]])
        return new.note(note)
    return CellFlux(dst, out, {a: data.edges[a] for a in AXES[2:]}, list(data.history) + [note])


def rotate(data, R, dst_grid=None, n_sub=8, allow_improper=False, method="quadrature", label="rotation", **kw):
    """Rotate the direction distribution into a new frame (u_dst = R @ u_src) and
    re-bin onto dst_grid. R may be (3,3) or (n_lat,3,3). SeiData carries no frame tag
    (STENVI has no frame card): the caller is responsible for the source frame; pass
    label="EQJ2000->ECLJ2000" etc. so the history records the assumed frames."""
    R = np.asarray(R, float)
    Rs = [R] if R.ndim == 2 else list(R)
    for M in Rs:
        check_rotation(M, allow_improper)
    funcs = [(lambda M: (lambda v: v @ M.T))(M) for M in Rs]
    return remap_directions(data, funcs[0] if len(funcs) == 1 else funcs, dst_grid, n_sub, method,
                            label=label, **kw)


def convert_convention(data, src_conv, dst_conv, dst_grid=None, n_sub=8):
    """Re-express a file's directions in another AngularConvention (azimuth origin or
    sense, elevation vs colatitude, radiant vs travel). Handedness changes are
    explicit here, not hidden in a matrix."""
    def f(v):
        az, el = vec_to_azel(v)
        u = src_conv.to_vector(az, el)              # internal radiant vector
        a2, e2 = dst_conv.from_vector(u)
        return azel_to_vec(a2, e2)
    return remap_directions(data, f, dst_grid, n_sub, label=f"convention {src_conv} -> {dst_conv}")


def main(argv=None):
    import argparse
    import os
    try:
        from .sei_io import read_sei, write_sei
    except ImportError:
        from sei_io import read_sei, write_sei
    ap = argparse.ArgumentParser(description="Rotate the directions of a .sei file into another frame.")
    ap.add_argument("--sei", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frames", nargs=2, metavar=("FROM", "TO"), help=f"inertial frames: {sorted(FRAMES)}")
    g.add_argument("--matrix", help="text file with a 3x3 matrix (u_dst = R u_src)")
    g.add_argument("--rotz", type=float, help="passive rotation about +z [deg]")
    ap.add_argument("--naz", type=int, help="destination azimuth bins (default: source grid)")
    ap.add_argument("--nel", type=int, help="destination elevation bins")
    ap.add_argument("--n-sub", type=int, default=8, help="quadrature sub-cells per side (default 8)")
    ap.add_argument("--allow-improper", action="store_true")
    ap.add_argument("-o", "--output")
    a = ap.parse_args(argv)
    data = read_sei(a.sei)
    R = frame_matrix(*a.frames) if a.frames else np.loadtxt(a.matrix) if a.matrix else rot_z(a.rotz)
    dst = RectGrid.regular(a.naz, a.nel) if a.naz and a.nel else None
    label = (f"rotation {a.frames[0]}->{a.frames[1]} (source frame assumed by the user)" if a.frames
             else f"rotation matrix {a.matrix}" if a.matrix else f"rotation about z by {a.rotz} deg")
    out = rotate(data, R, dst, a.n_sub, a.allow_improper, label=label)
    print(out.history[-1])
    path = a.output or f"{os.path.splitext(a.sei)[0]}_rot.sei"
    write_sei(out, path)
    print(f"total flux {data.total():.6g} -> {out.total():.6g}; wrote {path}")


if __name__ == "__main__":
    main()
