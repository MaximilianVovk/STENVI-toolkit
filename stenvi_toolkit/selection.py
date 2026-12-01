"""Directional selection (azimuth/elevation boxes and cones) combined with particle
property limits.

Bins partly cut by the selection boundary contribute the fraction of their solid
angle inside the region (flux assumed uniform per steradian inside a bin), not an
all-or-nothing decision from the bin centre.

    from stenvi_toolkit.selection import box_fraction, cone_fraction, select
    w = cone_fraction(grid, center=(az0, el0), half_angle=30)       # per cell, [0, 1]
    sub = select(data, cone=((0, 90), 30), vel=(11, 40), mass=(1e-6, None))
    sub.total()

Box: exact (separable: azimuth overlap modulo 360 x overlap in sin(el)), with
az_range=(170, -170) meaning the 20-deg band across +-180.
Cone: n_sub x n_sub equal-area quadrature per cell, refined adaptively only for
cells crossing the cone boundary; the error estimate (difference with half the
resolution) is returned/recorded.
"""
import numpy as np

try:
    from .grids import RectGrid, azel_to_vec, interval_overlap, DEG
    from .flux import select_range, select_mass
except ImportError:
    from grids import RectGrid, azel_to_vec, interval_overlap, DEG
    from flux import select_range, select_mass


def box_fraction(grid, az_range=(-180, 180), el_range=(-90, 90)):
    """Exact fraction of each cell inside the box. az_range=(a0, a1) goes
    counter-clockwise from a0 to a1 (so (170, -170) crosses +-180)."""
    a0, a1 = az_range
    width = 360.0 if a1 - a0 >= 360 else (a1 - a0) % 360.0
    daz = interval_overlap(grid.az_lo, grid.az_hi, a0, a0 + width, 360.0)
    e0, e1 = np.clip(el_range, -90, 90)
    ds = interval_overlap(np.sin(grid.el_lo * DEG), np.sin(grid.el_hi * DEG), np.sin(e0 * DEG), np.sin(e1 * DEG))
    return daz * DEG * ds / grid.solid_angles()


def _cone_frac(grid, cvec, cosa, n_sub, cells=None):
    cells = np.arange(grid.n) if cells is None else cells
    u = (np.arange(n_sub) + 0.5) / n_sub
    azl, azh = grid.az_lo[cells], grid.az_hi[cells]
    s0, s1 = np.sin(grid.el_lo[cells] * DEG), np.sin(grid.el_hi[cells] * DEG)
    az = azl[:, None, None] + (azh - azl)[:, None, None] * u[None, :, None]
    el = np.arcsin(s0[:, None, None] + (s1 - s0)[:, None, None] * u[None, None, :]) / DEG
    v = azel_to_vec(np.broadcast_to(az, (len(cells), n_sub, n_sub)), np.broadcast_to(el, (len(cells), n_sub, n_sub)))
    return (v @ cvec >= cosa).mean(axis=(1, 2))


def cone_fraction(grid, center, half_angle, n_sub=64, return_error=False):
    """Fraction of each cell within `half_angle` [deg] of `center` ((az, el) in deg,
    or a 3-vector). Cells fully inside/outside are found with a coarse pass; boundary
    cells are refined with n_sub^2 equal-area points. Works across the poles and the
    azimuth wrap because the test is done on unit vectors."""
    cvec = np.asarray(center, float)
    cvec = azel_to_vec(*cvec) if cvec.shape == (2,) else cvec / np.linalg.norm(cvec)
    if half_angle >= 180:
        f = np.ones(grid.n)
        return (f, 0.0) if return_error else f
    cosa = np.cos(half_angle * DEG)
    coarse = _cone_frac(grid, cvec, cosa, 8)
    # be conservative: refine everything not clearly 0 or 1 plus its neighbours in angle
    az_c, el_c = grid.centers()
    cen = azel_to_vec(az_c, el_c)
    radius = np.maximum.reduce([np.arccos(np.clip(np.sum(cen * azel_to_vec(a, e), -1), -1, 1))
                                for a, e in ((grid.az_lo, grid.el_lo), (grid.az_lo, grid.el_hi),
                                             (grid.az_hi, grid.el_lo), (grid.az_hi, grid.el_hi),
                                             (0.5 * (grid.az_lo + grid.az_hi), grid.el_lo),
                                             (0.5 * (grid.az_lo + grid.az_hi), grid.el_hi))]) / DEG
    dist = np.arccos(np.clip(cen @ cvec, -1, 1)) / DEG
    boundary = (np.abs(dist - half_angle) <= radius + 1e-9) | ((coarse > 0) & (coarse < 1))
    f = np.where(dist < half_angle, 1.0, 0.0)
    idx = np.nonzero(boundary)[0]
    f[idx] = _cone_frac(grid, cvec, cosa, n_sub, idx)
    if not return_error:
        return f
    half = _cone_frac(grid, cvec, cosa, max(2, n_sub // 2), idx)
    err = float(np.abs(f[idx] - half).max()) if idx.size else 0.0
    return f, err


def apply_direction_weights(data, w):
    """Multiply each az/el cell of SeiData by weight w (cells in RectGrid order)."""
    sh = data.flux.shape
    return data.copy(data.flux * np.asarray(w).reshape(sh[:2])[(...,) + (None,) * 4])


def select(data, box=None, cone=None, n_sub=64, method=None, outside="error", mass=None, **limits):
    """Combined selection.

    box=((az0, az1), (el0, el1)); cone=((az, el) or vector, half_angle_deg);
    mass=(m_lo, m_hi) in g; other keywords are axis limits (vel=(lo, hi), dia=...,
    den=..., lat=...) handled by flux.select_range with interpolation `method`."""
    grid = RectGrid.from_sei(data)
    out = data.copy()
    if box is not None:
        out = apply_direction_weights(out, box_fraction(grid, *box))
        out.note(f"direction box az={box[0]}, el={box[1]} (exact partial-bin solid-angle fractions)")
    if cone is not None:
        w, err = cone_fraction(grid, cone[0], cone[1], n_sub, return_error=True)
        out = apply_direction_weights(out, w)
        out.note(f"direction cone centre={tuple(np.round(np.atleast_1d(cone[0]), 6))}, half-angle={cone[1]} deg; "
                 f"boundary quadrature n_sub={n_sub}, max cell-fraction error est. {err:.1e}")
    if limits:
        out = select_range(out, method, outside, **limits)
    if mass is not None:
        out = select_mass(out, *mass)
    return out


def _pair(text):
    lo, hi = (None if t.strip().lower() in ("", "none") else float(t) for t in text.split(","))
    return lo, hi


def main(argv=None):
    import argparse
    try:
        from .sei_io import read_sei, write_sei
    except ImportError:
        from sei_io import read_sei, write_sei
    ap = argparse.ArgumentParser(description="Flux query: direction box/cone plus property limits.")
    ap.add_argument("--sei", required=True)
    ap.add_argument("--cone", nargs=3, type=float, metavar=("AZ", "EL", "HALF_ANGLE"))
    ap.add_argument("--box", nargs=4, type=float, metavar=("AZ0", "AZ1", "EL0", "EL1"),
                    help="azimuth from AZ0 counter-clockwise to AZ1 (may cross +-180), elevation EL0..EL1")
    for ax, unit in (("vel", "km/s"), ("dia", "m"), ("den", "g/cm^3"), ("lat", "deg")):
        ap.add_argument(f"--{ax}", type=_pair, metavar="LO,HI", help=f"limits [{unit}]; empty = open")
    ap.add_argument("--mass", type=_pair, metavar="LO,HI", help="mass limits [g]")
    ap.add_argument("--method", choices=("uniform", "pchip"), help="within-bin model (default: per axis)")
    ap.add_argument("--outside", choices=("error", "clip"), default="error")
    ap.add_argument("-o", "--output", help="write the selected flux as a .sei file")
    a = ap.parse_args(argv)
    data = read_sei(a.sei)
    limits = {ax: getattr(a, ax) for ax in ("vel", "dia", "den", "lat") if getattr(a, ax)}
    out = select(data, box=((a.box[0], a.box[1]), (a.box[2], a.box[3])) if a.box else None,
                 cone=((a.cone[0], a.cone[1]), a.cone[2]) if a.cone else None,
                 method=a.method, outside=a.outside, mass=a.mass, **limits)
    for h in out.history:
        print("  " + h)
    print(f"selected flux {out.total():.6g} of {data.total():.6g} [file units, 1/(m^2 yr)]")
    if a.output:
        write_sei(out, a.output)
        print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
