"""Angular geometry: solid angles, cell grids (rectangular, igloo, HEALPix) and
flux-conserving angular rebinning.

Every grid is a list of *cells*. Rectangular and igloo grids have cells that are
azimuth/elevation rectangles [az_lo, az_hi] x [el_lo, el_hi] (degrees), for which
the solid angle and the overlap of two cells are exact:

    Omega = (az_hi - az_lo)[rad] * (sin el_hi - sin el_lo)

A HEALPix grid has curvilinear cells; overlaps with it are computed by
equal-area quadrature (see ``quadrature``), with an error estimate.

    from stenvi_toolkit.grids import RectGrid, IglooGrid, rebin_angular
    src = RectGrid.from_sei(data)
    dst = RectGrid.regular(36, 18)                    # 10 deg x 10 deg
    new = rebin_angular(data, dst)                    # SeiData on the new grid
    ig = IglooGrid.equal_area(10.0)                   # ~10 deg igloo grid
    cell_flux = rebin_angular(data, ig)               # CellFlux (not writable as .sei)
"""
from dataclasses import dataclass, field

import numpy as np

try:
    from .sei_io import SeiData, AXES
except ImportError:
    from sei_io import SeiData, AXES

DEG = np.pi / 180.0


# -- elementary geometry ---------------------------------------------------
def solid_angle(az_lo, az_hi, el_lo, el_hi):
    """Exact solid angle [sr] of azimuth/elevation rectangles (degrees)."""
    return (np.asarray(az_hi) - az_lo) * DEG * (np.sin(np.asarray(el_hi) * DEG) - np.sin(np.asarray(el_lo) * DEG))


def azel_to_vec(az, el):
    """Unit vectors (..., 3): x = cos el cos az, y = cos el sin az, z = sin el."""
    az, el = np.asarray(az, float) * DEG, np.asarray(el, float) * DEG
    c = np.cos(el)
    return np.stack([c * np.cos(az), c * np.sin(az), np.sin(el)], axis=-1)


def vec_to_azel(v, az_min=-180.0):
    """Inverse of azel_to_vec; azimuth in [az_min, az_min + 360)."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1)
    az = np.arctan2(v[..., 1], v[..., 0]) / DEG
    el = np.arcsin(np.clip(v[..., 2] / n, -1, 1)) / DEG
    return az_min + (az - az_min) % 360.0, el


def interval_overlap(a_lo, a_hi, b_lo, b_hi, period=None):
    """Length of [a_lo,a_hi] ∩ [b_lo,b_hi] (broadcasting); with a period the
    intervals are taken modulo period (handles azimuth wraparound)."""
    a_lo, a_hi, b_lo, b_hi = map(np.asarray, (a_lo, a_hi, b_lo, b_hi))
    if period is None:
        return np.clip(np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo), 0, None)
    shift = np.floor((b_lo - a_lo) / period) * period   # bring b near a
    tot = 0
    for k in (-1, 0, 1):
        s = shift + k * period
        tot = tot + np.clip(np.minimum(a_hi, b_hi - s) - np.maximum(a_lo, b_lo - s), 0, None)
    return tot


# -- grids -----------------------------------------------------------------
class CellGrid:
    """Base class; subclasses define az_lo, az_hi, el_lo, el_hi (or HEALPix)."""
    rectangular = True

    @property
    def n(self):
        return len(self.az_lo)

    def solid_angles(self):
        return solid_angle(self.az_lo, self.az_hi, self.el_lo, self.el_hi)

    def centers(self):
        """Cell centres (az, el) [deg]; elevation centre is the equal-area mid point."""
        s = 0.5 * (np.sin(self.el_lo * DEG) + np.sin(self.el_hi * DEG))
        return 0.5 * (self.az_lo + self.az_hi), np.arcsin(s) / DEG

    def quadrature(self, n_sub=8):
        """n_sub x n_sub equal-area sub-cells per cell: returns cell index (M,),
        unit vectors (M, 3) and weights = sub-cell fraction of the cell (M,)."""
        u = (np.arange(n_sub) + 0.5) / n_sub
        az = self.az_lo[:, None] + (self.az_hi - self.az_lo)[:, None] * u[None, :]
        s_lo, s_hi = np.sin(self.el_lo * DEG), np.sin(self.el_hi * DEG)
        el = np.arcsin(s_lo[:, None] + (s_hi - s_lo)[:, None] * u[None, :]) / DEG
        AZ = np.repeat(az, n_sub, axis=1)            # (n, n_sub^2)
        EL = np.tile(el, (1, n_sub))
        cell = np.repeat(np.arange(self.n), n_sub * n_sub)
        return cell, azel_to_vec(AZ.ravel(), EL.ravel()), np.full(cell.size, 1.0 / n_sub ** 2)

    def locate(self, vec):
        """Index of the cell containing each unit vector (-1 if none)."""
        raise NotImplementedError

    def covers_sphere(self):
        return np.isclose(self.solid_angles().sum(), 4 * np.pi, rtol=1e-9)


class RectGrid(CellGrid):
    """Regular product grid az_edges x el_edges. Cell order: azimuth-major
    (cell = i_az * n_el + i_el), matching SeiData.flux[i_az, i_el]."""

    def __init__(self, az_edges, el_edges):
        self.az_edges = np.asarray(az_edges, float)
        self.el_edges = np.asarray(el_edges, float)
        if np.any(np.diff(self.az_edges) <= 0) or np.any(np.diff(self.el_edges) <= 0):
            raise ValueError("edges must be strictly increasing")
        if self.az_edges[-1] - self.az_edges[0] > 360 + 1e-9:
            raise ValueError("azimuth span exceeds 360 deg")
        if self.el_edges[0] < -90 - 1e-9 or self.el_edges[-1] > 90 + 1e-9:
            raise ValueError("elevation must lie within [-90, 90]")
        A, E = np.meshgrid(np.arange(len(self.az_edges) - 1), np.arange(len(self.el_edges) - 1), indexing="ij")
        A, E = A.ravel(), E.ravel()
        self.az_lo, self.az_hi = self.az_edges[A], self.az_edges[A + 1]
        self.el_lo, self.el_hi = self.el_edges[E], self.el_edges[E + 1]
        self.shape = (len(self.az_edges) - 1, len(self.el_edges) - 1)

    @classmethod
    def regular(cls, n_az, n_el, az_min=-180.0):
        return cls(np.linspace(az_min, az_min + 360, n_az + 1), np.linspace(-90, 90, n_el + 1))

    @classmethod
    def from_sei(cls, data):
        return cls(data.contiguous_edges("azi"), data.contiguous_edges("ele"))

    def locate(self, vec):
        az, el = vec_to_azel(vec, self.az_edges[0])
        ia = np.searchsorted(self.az_edges, az, side="right") - 1
        ie = np.searchsorted(self.el_edges, el, side="right") - 1
        ie = np.where(el >= self.el_edges[-1], len(self.el_edges) - 2, ie)  # the pole itself
        ok = (ia >= 0) & (ia < self.shape[0]) & (ie >= 0) & (ie < self.shape[1])
        return np.where(ok, ia * self.shape[1] + ie, -1)


class IglooGrid(CellGrid):
    """Igloo grid: elevation rings, each split into its own number of equal azimuth
    cells (fewer near the poles). Cells are az/el rectangles, so geometry is exact."""

    def __init__(self, el_edges, n_az, az_min=-180.0):
        self.el_edges = np.asarray(el_edges, float)
        self.n_az = np.asarray(n_az, int)
        if len(self.n_az) != len(self.el_edges) - 1 or np.any(self.n_az < 1):
            raise ValueError("need one positive azimuth count per elevation ring")
        self.az_min = float(az_min)
        lo, hi, elo, ehi, ring = [], [], [], [], []
        for r, k in enumerate(self.n_az):
            e = np.linspace(az_min, az_min + 360, k + 1)
            lo += list(e[:-1]); hi += list(e[1:])
            elo += [self.el_edges[r]] * k; ehi += [self.el_edges[r + 1]] * k
            ring += [r] * k
        self.az_lo, self.az_hi = np.array(lo), np.array(hi)
        self.el_lo, self.el_hi = np.array(elo), np.array(ehi)
        self.ring = np.array(ring)
        self.offset = np.r_[0, np.cumsum(self.n_az)]

    @classmethod
    def equal_area(cls, step_deg=10.0, az_min=-180.0):
        """Rings of height step_deg; each ring gets round(360 cos(el_c)/step) cells
        (>= 1), so cells have roughly the area of a step x step equatorial cell."""
        n_el = int(round(180 / step_deg))
        el = np.linspace(-90, 90, n_el + 1)
        s = 0.5 * (np.sin(el[:-1] * DEG) + np.sin(el[1:] * DEG))
        target = (step_deg * DEG) * (step_deg * DEG)
        ring_area = 2 * np.pi * (np.sin(el[1:] * DEG) - np.sin(el[:-1] * DEG))
        n_az = np.maximum(1, np.rint(ring_area / target)).astype(int)
        return cls(el, n_az, az_min)

    def locate(self, vec):
        az, el = vec_to_azel(vec, self.az_min)
        r = np.clip(np.searchsorted(self.el_edges, el, side="right") - 1, 0, len(self.n_az) - 1)
        k = np.minimum(((az - self.az_min) / 360.0 * self.n_az[r]).astype(int), self.n_az[r] - 1)
        return self.offset[r] + k


class HealpixGrid(CellGrid):
    """HEALPix grid (equal-area, curvilinear cells) via the optional package
    astropy-healpix. Longitude = azimuth, latitude = elevation of this toolkit."""
    rectangular = False

    def __init__(self, nside, order="ring"):
        try:
            from astropy_healpix import HEALPix
            import astropy.units as u
        except ImportError as exc:  # pragma: no cover
            raise ImportError("HealpixGrid needs: python -m pip install astropy-healpix") from exc
        self._hp, self._u = HEALPix(nside=nside, order=order), u
        self.nside, self.order = nside, order

    @property
    def n(self):
        return int(self._hp.npix)

    def solid_angles(self):
        return np.full(self.n, 4 * np.pi / self.n)

    def centers(self):
        lon, lat = self._hp.healpix_to_lonlat(np.arange(self.n))
        return (lon.to_value(self._u.deg) + 180) % 360 - 180, lat.to_value(self._u.deg)

    def locate(self, vec):
        az, el = vec_to_azel(vec)
        return np.asarray(self._hp.lonlat_to_healpix(az * self._u.deg, el * self._u.deg))

    def quadrature(self, n_sub=8):
        """Sub-pixels of a finer HEALPix grid (nside * n_sub) are exact equal-area
        children of each pixel in the nested scheme."""
        from astropy_healpix import HEALPix
        fine = HEALPix(nside=self.nside * n_sub, order="nested")
        lon, lat = fine.healpix_to_lonlat(np.arange(fine.npix))
        vec = azel_to_vec(lon.to_value(self._u.deg), lat.to_value(self._u.deg))
        cell = self.locate(vec)
        return cell, vec, np.full(cell.size, 1.0 / n_sub ** 2)


# -- angular rebinning -----------------------------------------------------
@dataclass
class CellFlux:
    """Flux on an arbitrary cell grid: flux[cell, vel, dia, lat, den] (bin totals)."""
    grid: CellGrid
    flux: np.ndarray
    edges: dict          # vel, dia, lat, den edges (copied from the source)
    history: list = field(default_factory=list)

    def total(self):
        return float(self.flux.sum())

    def per_steradian(self):
        """Bin-average flux per unit solid angle [file units / sr]."""
        return self.flux / self.grid.solid_angles()[:, None, None, None, None]


def overlap_matrix(src, dst, n_sub=16):
    """W[s, d] = fraction of source cell s's solid angle lying in destination cell d.

    Exact for rectangular/igloo grids (separable az x sin(el) overlap, periodic in
    azimuth); quadrature with n_sub^2 equal-area points per cell otherwise.
    Returns (W, error_estimate) where error_estimate is 0 for the exact case or the
    max |W(n_sub) - W(n_sub/2)| for quadrature."""
    if src.rectangular and dst.rectangular:
        daz = interval_overlap(src.az_lo[:, None], src.az_hi[:, None], dst.az_lo[None], dst.az_hi[None], 360.0)
        ds = interval_overlap(np.sin(src.el_lo * DEG)[:, None], np.sin(src.el_hi * DEG)[:, None],
                              np.sin(dst.el_lo * DEG)[None], np.sin(dst.el_hi * DEG)[None])
        W = daz * DEG * ds / src.solid_angles()[:, None]
        return W, 0.0

    def build(n):
        cell, vec, w = src.quadrature(n)
        d = dst.locate(vec)
        ok = d >= 0
        W = np.zeros((src.n, dst.n))
        np.add.at(W, (cell[ok], d[ok]), w[ok])
        return W
    W = build(n_sub)
    return W, float(np.abs(W - build(max(1, n_sub // 2))).max())


def _apply(W, flux_cells):
    """flux_cells (n_src, ...) -> (n_dst, ...)."""
    sh = flux_cells.shape
    return (W.T @ flux_cells.reshape(sh[0], -1)).reshape((W.shape[1],) + sh[1:])


def rebin_angular(data, dst, method="exact", n_sub=16):
    """Re-bin the direction distribution of SeiData onto grid `dst`.

    method="exact" (default): flux assumed uniform per solid angle inside each source
    cell; source cells are split by exact solid-angle overlap. Integrated flux is
    conserved to round-off where dst covers the source sky.
    method="pchip": rect -> rect only; separable monotone PCHIP of the cumulative
    flux along azimuth and along sin(elevation) (see flux.rebin_axis); also conserves
    the total exactly, and reproduces the source bin totals when dst == src.

    Returns SeiData for a RectGrid destination, else CellFlux."""
    src = RectGrid.from_sei(data)
    if method == "pchip":
        if not isinstance(dst, RectGrid):
            raise ValueError("method='pchip' needs a RectGrid destination")
        try:
            from .flux import rebin_axis
        except ImportError:
            from flux import rebin_axis
        if not np.isclose(dst.az_edges[0], src.az_edges[0]) or not np.isclose(dst.az_edges[-1], src.az_edges[-1]):
            raise ValueError("pchip rebinning needs the same azimuth start/end as the source")
        out = rebin_axis(data, "azi", dst.az_edges, method="pchip")
        out = rebin_axis(out, "ele", dst.el_edges, method="pchip", coordinate="sin")
        out.history = list(data.history) + [f"angular rebin: separable PCHIP-CDF onto {dst.shape} grid"]
        return out
    W, err = overlap_matrix(src, dst, n_sub)
    sh = data.flux.shape
    cells = _apply(W, data.flux.reshape((sh[0] * sh[1],) + sh[2:]))
    lost = 1 - cells.sum() / data.total() if data.total() else 0.0
    note = (f"angular rebin ({method}, {'exact overlap' if not err else f'quadrature n_sub={n_sub}, max dW={err:.2e}'}) "
            f"onto {type(dst).__name__} with {dst.n} cells; fraction of flux outside dst = {lost:.3e}")
    if isinstance(dst, RectGrid):
        new = data.copy(cells.reshape(dst.shape + sh[2:]),
                        azi=np.c_[dst.az_edges[:-1], dst.az_edges[1:]],
                        ele=np.c_[dst.el_edges[:-1], dst.el_edges[1:]])
        return new.note(note)
    return CellFlux(dst, cells, {a: data.edges[a] for a in AXES[2:]}, list(data.history) + [note])


def main(argv=None):
    import argparse
    import os
    try:
        from .sei_io import read_sei, write_sei
    except ImportError:
        from sei_io import read_sei, write_sei
    ap = argparse.ArgumentParser(description="Re-bin the azimuth/elevation grid of a .sei file, conserving flux.")
    ap.add_argument("--sei", required=True, help="input .sei file")
    ap.add_argument("--naz", type=int, required=True, help="number of azimuth bins (over 360 deg)")
    ap.add_argument("--nel", type=int, required=True, help="number of elevation bins (over 180 deg)")
    ap.add_argument("--az-min", type=float, default=-180.0, help="first azimuth edge (default -180)")
    ap.add_argument("--method", choices=("exact", "pchip"), default="exact",
                    help="exact solid-angle overlap (uniform per sr) or separable PCHIP-CDF")
    ap.add_argument("-o", "--output", help="output .sei (default: <input>_<naz>x<nel>.sei)")
    a = ap.parse_args(argv)
    data = read_sei(a.sei)
    out = rebin_angular(data, RectGrid.regular(a.naz, a.nel, a.az_min), method=a.method)
    dst = a.output or f"{os.path.splitext(a.sei)[0]}_{a.naz}x{a.nel}.sei"
    write_sei(out, dst)
    print(f"total flux {data.total():.6g} -> {out.total():.6g}; wrote {dst}")


if __name__ == "__main__":
    main()
