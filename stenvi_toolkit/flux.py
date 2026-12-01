"""Differential representation, interpolation and integration of STENVI flux.

A .sei file stores *bin-integrated* flux F_b (file units, 1/(m^2 yr)). Inside a
bin the distribution is unknown; two documented models are offered for every
1-D axis (applied cell by cell, so the joint distribution of all other axes is kept):

* ``"uniform"`` (baseline): flux uniform in the axis coordinate inside each bin,
  i.e. a piecewise-linear cumulative distribution C(x).
* ``"pchip"``: monotone cubic Hermite (Fritsch-Carlson, scipy PchipInterpolator)
  interpolation of the cumulative distribution C at the bin edges. C is monotone, so
  the implied density is >= 0, and C passes through every edge value, so bin totals
  are reproduced exactly when integrating over whole source bins.

Coordinates: azimuth, velocity, density and latitude are interpolated linearly;
diameter in log10(d); elevation in sin(el) (equal solid angle). Zero-width bins
(e.g. DISTDEN 2.8 2.8) are point masses and force the uniform model.

method=None uses DEFAULT_METHOD (pchip for azi/ele/vel, uniform otherwise).

Outside the source range: ``outside="error"`` (default) raises, ``"clip"`` silently
restricts the limits to the source range and records it in data.history, so there is
never silent extrapolation.

    from stenvi_toolkit.flux import integrate, select_range, rebin_axis, differential
    integrate(data, vel=(11.2, 30))                 # total flux, 11.2-30 km/s
    sel = select_range(data, dia=(1e-4, None))      # SeiData keeping only d >= 100 um
    fine = rebin_axis(data, "vel", np.arange(0, 81, 2.0), method="pchip")
    dens, units = differential(data)                # flux per (sr km/s log10(m) g/cm^3)
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

try:
    from .sei_io import AXES, axis_index, UNITS
except ImportError:
    from sei_io import AXES, axis_index, UNITS

DEFAULT_COORD = {"azi": "linear", "ele": "sin", "vel": "linear", "dia": "log", "lat": "linear", "den": "linear"}
# Default within-bin model per axis (method=None). Chosen from the refinement test in
# tests/test_flux.py (coarsen the 5-deg IMEM2 file by 2, refine back, compare with the
# truth): PCHIP halves the error for azimuth/elevation and velocity, but is slightly
# worse than uniform for the irregular log-diameter bins; latitude/density have too few
# bins for a cubic to be meaningful.
DEFAULT_METHOD = {"azi": "pchip", "ele": "pchip", "vel": "pchip", "dia": "uniform", "lat": "uniform", "den": "uniform"}


def _transform(x, coordinate):
    x = np.asarray(x, float)
    if coordinate == "log":
        with np.errstate(divide="ignore"):
            return np.log10(np.where(x > 0, x, np.nan))
    if coordinate == "sin":
        return np.sin(np.deg2rad(x))
    return x


def bin_measure(data, axis, coordinate=None):
    """Width of each bin in the interpolation coordinate (sr-like for 'sin')."""
    a = AXES[axis_index(axis)]
    c = coordinate or DEFAULT_COORD[a]
    lo, hi = _transform(data.edges[a][:, 0], c), _transform(data.edges[a][:, 1], c)
    return hi - lo


def differential(data, axes=("azi", "ele", "vel", "dia", "den"), per_log_diameter=True):
    """Bin-average differential flux: F / prod(measure). Angular measure is the exact
    solid angle (sr) of the az/el cell; diameter per log10(d) (or per m).
    Returns (array with the shape of data.flux, unit string). Zero-width bins -> nan."""
    f = data.flux.copy()
    units = ["1/(m^2 yr)"]
    axes = list(axes)
    if "azi" in axes and "ele" in axes:
        daz = np.deg2rad(np.diff(data.edges["azi"], axis=1)[:, 0])
        dsin = bin_measure(data, "ele", "sin")
        f /= (daz[:, None] * dsin[None, :])[(...,) + (None,) * 4]
        units.append("sr")
        axes = [a for a in axes if a not in ("azi", "ele")]
    for a in axes:
        k = axis_index(a)
        c = ("log" if per_log_diameter else "linear") if a == "dia" else DEFAULT_COORD[a]
        m = bin_measure(data, a, c)
        shape = [1] * 6
        shape[k] = -1
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(m.reshape(shape) > 0, f / m.reshape(shape), np.nan)
        units.append({"log": "log10(m)", "sin": "sin(el)"}.get(c, UNITS[a]))
    return f, " per ".join(units[:1]) + (" per " + " ".join(units[1:]) if len(units) > 1 else "")


def _limits(edges, lo, hi, outside, name, notes):
    emin, emax = edges.min(), edges.max()
    lo = emin if lo is None else lo
    hi = emax if hi is None else hi
    if lo > hi:
        raise ValueError(f"{name}: lower limit {lo} > upper limit {hi}")
    if lo < emin - 1e-12 * abs(emin) or hi > emax + 1e-12 * abs(emax):
        if outside == "error":
            raise ValueError(f"{name}: limits ({lo:g}, {hi:g}) outside data range ({emin:g}, {emax:g}); "
                             "pass outside='clip' to restrict to the available range")
        notes.append(f"{name}: limits ({lo:g}, {hi:g}) clipped to data range ({emin:g}, {emax:g})")
        lo, hi = max(lo, emin), min(hi, emax)
    return lo, hi


def cumulative(data_flux, edges, axis_pos, x, method="uniform", coordinate="linear"):
    """Cumulative flux C(x) along one axis of an array (x: 1-D query points, inside
    the edge range). Returns array with that axis replaced by len(x)."""
    edges = np.asarray(edges, float)
    lo, hi = edges[:, 0], edges[:, 1]
    zero_width = np.any(hi <= lo)
    contiguous = len(lo) < 2 or np.allclose(hi[:-1], lo[1:], rtol=1e-9, atol=1e-15)
    F = np.moveaxis(data_flux, axis_pos, 0)
    xq = _transform(x, coordinate)
    if method == "pchip" and not zero_width and contiguous and len(lo) >= 2:
        e = _transform(np.r_[lo, hi[-1]], coordinate)
        C = np.concatenate([np.zeros((1,) + F.shape[1:]), np.cumsum(F, axis=0)])
        out = PchipInterpolator(e, C, axis=0, extrapolate=False)(xq)
        out = np.where(xq[(...,) + (None,) * (F.ndim - 1)] <= e[0], 0.0, out)
        out = np.where(xq[(...,) + (None,) * (F.ndim - 1)] >= e[-1], C[-1][None], out)
        return np.moveaxis(out, 0, axis_pos)
    if method not in ("uniform", "pchip"):
        raise ValueError(f"unknown method {method!r}")
    # uniform model (also handles gaps/overlaps and point-mass bins)
    tlo, thi = _transform(lo, coordinate), _transform(hi, coordinate)
    width = thi - tlo
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(width[None] > 0, np.clip((xq[:, None] - tlo[None]) / width[None], 0, 1),
                        (xq[:, None] >= tlo[None]).astype(float))     # (nq, nbins)
    out = np.tensordot(frac, F, axes=(1, 0))
    return np.moveaxis(out, 0, axis_pos)


def axis_fractions(data, axis, lo=None, hi=None, method=None, outside="error", notes=None):
    """Selected flux per cell for lo <= axis < hi, as an array like data.flux:
    flux of every bin restricted to the limits (bins partly inside are split)."""
    a = AXES[axis_index(axis)]
    method = method or DEFAULT_METHOD[a]
    notes = [] if notes is None else notes
    lo, hi = _limits(data.edges[a], lo, hi, outside, a, notes)
    k = axis_index(a)
    c = DEFAULT_COORD[a]
    e = data.edges[a]
    # evaluate C at clamp(lo/hi into each bin) -> per-bin selected amount
    pts = np.unique(np.r_[e.ravel(), lo, hi])
    pts = pts[(pts >= lo) & (pts <= hi)]
    C = cumulative(data.flux, e, k, pts, method, c)
    Cm = np.moveaxis(C, k, 0)
    out = np.zeros_like(np.moveaxis(data.flux, k, 0))
    idx = {p: i for i, p in enumerate(pts)}
    for b, (blo, bhi) in enumerate(e):
        a0, a1 = max(blo, lo), min(bhi, hi)
        if blo == bhi:  # point mass
            if lo <= blo < hi or (blo == hi == e.max()):
                out[b] = np.moveaxis(data.flux, k, 0)[b]
            continue
        if a1 > a0:
            out[b] = Cm[idx[a1]] - Cm[idx[a0]]
    if method == "pchip":
        # PCHIP moves flux between neighbouring bins; distribute the selected total of
        # each [edge, edge] sub-interval back to the bin it lies in (already done).
        out = np.clip(out, 0, None)
    return np.moveaxis(out, 0, k), notes


def select_range(data, method=None, outside="error", **limits):
    """SeiData with flux restricted to the given ranges, e.g. vel=(11, 30),
    dia=(1e-4, None), den=(None, 3.0). Bins partly inside keep the fraction given by
    the interpolation model. Limits on several axes are applied one after the other,
    so the joint distribution of the remaining axes is preserved cell by cell."""
    out = data.copy()
    notes = []
    for a, (lo, hi) in limits.items():
        if a not in AXES:
            raise ValueError(f"unknown axis {a!r}; use one of {AXES}")
        out.flux, notes = axis_fractions(out, a, lo, hi, method, outside, notes)
    desc = ", ".join(f"{a}=[{lo}, {hi}) ({method or DEFAULT_METHOD[a]})" for a, (lo, hi) in limits.items())
    out.note(f"selection {desc}; outside={outside}")
    for n in notes:
        out.note(n)
    return out


def integrate(data, method=None, outside="error", **limits):
    """Total flux inside the limits (see select_range)."""
    return select_range(data, method, outside, **limits).total()


def integrate_with_error(data, outside="error", **limits):
    """Uniform and PCHIP estimates and their difference as an interpolation
    uncertainty indicator: (best=pchip, uniform, abs difference)."""
    u = integrate(data, "uniform", outside, **limits)
    p = integrate(data, "pchip", outside, **limits)
    return p, u, abs(p - u)


def rebin_axis(data, axis, new_edges, method=None, coordinate=None, outside="error"):
    """Re-bin one axis onto contiguous new_edges (n+1,) conserving flux:
    F_new[j] = C(e_j+1) - C(e_j). PCHIP or uniform within-bin model."""
    a = AXES[axis_index(axis)]
    k = axis_index(a)
    method = method or DEFAULT_METHOD[a]
    new_edges = np.asarray(new_edges, float)
    if np.any(np.diff(new_edges) <= 0):
        raise ValueError("new edges must be strictly increasing")
    notes = []
    lo, hi = _limits(data.edges[a], new_edges[0], new_edges[-1], outside, a, notes)
    q = np.clip(new_edges, lo, hi)
    C = cumulative(data.flux, data.edges[a], k, q, method, coordinate or DEFAULT_COORD[a])
    F = np.clip(np.diff(C, axis=k), 0, None)
    out = data.copy(F, **{a: np.c_[new_edges[:-1], new_edges[1:]]})
    out.note(f"rebin {a}: {len(data.edges[a])} -> {len(new_edges) - 1} bins, method={method}, "
             f"coordinate={coordinate or DEFAULT_COORD[a]}; total change {F.sum() - data.flux.sum():.3e}")
    for n in notes:
        out.note(n)
    return out


# -- mass -------------------------------------------------------------------
def particle_mass(d_m, rho_gcc):
    """Spherical mass [g] for diameter [m] and density [g/cm^3]."""
    return np.asarray(rho_gcc) * np.pi / 6.0 * (np.asarray(d_m) * 100.0) ** 3


def mass_fraction(data, m_lo=None, m_hi=None, n_quad=64):
    """Fraction of each (diameter, density) bin with m_lo <= m < m_hi [g], assuming
    log-uniform diameter and uniform density inside the bin (Gauss-Legendre in
    density, exact in log d). Returns (n_dia, n_den) array."""
    d = data.edges["dia"]
    r = data.edges["den"]
    m_lo = None if m_lo is not None and m_lo <= 0 else m_lo
    x, w = np.polynomial.legendre.leggauss(n_quad)
    out = np.zeros((len(d), len(r)))
    for j, (rlo, rhi) in enumerate(r):
        rho = np.array([rlo]) if rhi <= rlo else 0.5 * (rlo + rhi) + 0.5 * (rhi - rlo) * x
        wt = np.array([1.0]) if rhi <= rlo else w / 2
        for i, (dlo, dhi) in enumerate(d):
            ld0, ld1 = np.log10(dlo), np.log10(dhi)
            def dthr(m):  # threshold diameter [m] for mass m at each rho
                return (6 * m / (np.pi * rho)) ** (1 / 3) / 100.0
            lo = np.full_like(rho, ld0) if m_lo is None else np.clip(np.log10(dthr(m_lo)), ld0, ld1)
            hi = np.full_like(rho, ld1) if m_hi is None else np.clip(np.log10(dthr(m_hi)), ld0, ld1)
            out[i, j] = np.sum(wt * np.clip(hi - lo, 0, None)) / (ld1 - ld0)
    return out


def select_mass(data, m_lo=None, m_hi=None, n_quad=64):
    """SeiData keeping only particles with m_lo <= m < m_hi [g] (fractional bins)."""
    f = mass_fraction(data, m_lo, m_hi, n_quad)
    out = data.copy(data.flux * f[None, None, None, :, None, :])
    return out.note(f"mass selection [{m_lo}, {m_hi}) g: log-uniform d, uniform rho in bin, "
                    f"{n_quad}-point Gauss-Legendre in rho")
