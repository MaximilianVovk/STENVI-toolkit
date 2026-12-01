"""Weighted particle sampling, aperture (collecting-geometry) sampling and expected
impact counts.

Flux convention: DISTSET values are cross-sectional fluxes F_b [1/(m^2 yr)]: the
number of particles crossing a unit area held *perpendicular to their direction*.
For a direction u (unit vector to the radiant, internal convention) a surface element
dA with outward normal n therefore collects  F_b * dA * max(0, n.u)  (projected area);
a sphere of radius R collects  F_b * pi R^2  from every direction.

    from stenvi_toolkit.sampling import FlatPlate, Sphere, expected_counts, sample_particles, sample_impacts
    plate = FlatPlate(normal=(1, 0, 0), area=1.0)              # one-sided, 1 m^2
    expected_counts(data, plate, years=1.0)                    # mean number of impacts
    p = sample_particles(data, 10000, rng=1)                   # dict of arrays
    hits = sample_impacts(data, plate, 5000, rng=1)            # direction + position on plate

Within a bin, samples are uniform in azimuth, uniform in sin(elevation) (uniform
per solid angle), uniform in speed, log-uniform in diameter, uniform in density and
latitude: the same within-bin model as the 'uniform' option of flux.py.
"""
from dataclasses import dataclass
from datetime import datetime

import numpy as np

try:
    from .grids import RectGrid, azel_to_vec, DEG
except ImportError:
    from grids import RectGrid, azel_to_vec, DEG


def mission_years(data):
    """Exposure time [yr] from MISSBEGIN/MISSEND (365.25-day years)."""
    def t(card):
        v = [int(x) for x in data.header[card] if x.isdigit()] + [0, 0, 0]
        return datetime(v[0], v[1], v[2], v[3], v[4], v[5])
    return (t("MISSEND") - t("MISSBEGIN")).total_seconds() / (365.25 * 86400)


@dataclass
class FlatPlate:
    """Flat collecting surface. normal: outward unit normal (frame of the .sei
    directions); area [m^2]; one_sided=False also counts impacts on the back face.
    For impact positions give size=(a, b) [m] for a rectangle or radius [m] for a disk."""
    normal: tuple = (0, 0, 1)
    area: float = 1.0
    one_sided: bool = True
    size: tuple = None
    radius: float = None

    def __post_init__(self):
        n = np.asarray(self.normal, float)
        self.n = n / np.linalg.norm(n)
        if self.size is not None:
            self.area = float(self.size[0] * self.size[1])
        elif self.radius is not None:
            self.area = float(np.pi * self.radius ** 2)

    def projected_area(self, u):
        c = u @ self.n
        return self.area * (np.abs(c) if not self.one_sided else np.clip(c, 0, None))

    def max_projected_area(self):
        return self.area

    def basis(self):
        t = np.cross(self.n, [1, 0, 0] if abs(self.n[0]) < 0.9 else [0, 1, 0])
        t /= np.linalg.norm(t)
        return t, np.cross(self.n, t)

    def positions(self, u, rng):
        """Impact points on the plate (3-D, plate centred at the origin)."""
        m = len(u)
        t1, t2 = self.basis()
        if self.radius is not None:
            r = self.radius * np.sqrt(rng.random(m))
            ph = 2 * np.pi * rng.random(m)
            a, b = r * np.cos(ph), r * np.sin(ph)
        else:
            sx, sy = self.size if self.size is not None else (np.sqrt(self.area),) * 2
            a, b = (rng.random(m) - 0.5) * sx, (rng.random(m) - 0.5) * sy
        return a[:, None] * t1 + b[:, None] * t2


@dataclass
class Sphere:
    """Sphere of radius [m]; projected area pi R^2 for every direction."""
    radius: float = 1.0

    def projected_area(self, u):
        return np.full(len(u), np.pi * self.radius ** 2)

    def max_projected_area(self):
        return np.pi * self.radius ** 2

    def positions(self, u, rng):
        """Impact points: uniform on the disk facing the radiant, projected onto the sphere."""
        m = len(u)
        t = np.cross(u, np.where(np.abs(u[:, :1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]]))
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        s = np.cross(u, t)
        r = self.radius * np.sqrt(rng.random(m))
        ph = 2 * np.pi * rng.random(m)
        a, b = r * np.cos(ph), r * np.sin(ph)
        h = np.sqrt(np.clip(self.radius ** 2 - a ** 2 - b ** 2, 0, None))
        return a[:, None] * t + b[:, None] * s + h[:, None] * u


def cell_projected_area(data, aperture, n_sub=16):
    """Mean projected area of the aperture over each az/el cell [m^2] (cells in
    RectGrid order), by equal-area quadrature."""
    grid = RectGrid.from_sei(data)
    cell, vec, w = grid.quadrature(n_sub)
    return np.bincount(cell, weights=w * aperture.projected_area(vec), minlength=grid.n)


def expected_counts(data, aperture, years=None, n_sub=16, per_bin=False):
    """Expected number of impacts N = sum_b F_b <A_proj>_b T (T in years; default:
    1 yr, i.e. the impact rate per year in the file's time unit). Use
    years=mission_years(data) for the whole mission. per_bin=True returns the 6-D array."""
    T = 1.0 if years is None else float(years)
    A = cell_projected_area(data, aperture, n_sub).reshape(data.flux.shape[:2])
    N = data.flux * A[(...,) + (None,) * 4] * T
    return N if per_bin else float(N.sum())


def _within_bin(data, b, rng):
    """Uniform within-bin draws for flat bin indices b (into data.flux)."""
    ia, ie, iv, idd, il, ir = np.unravel_index(b, data.flux.shape)
    E = data.edges
    m = len(b)
    u = rng.random((6, m))
    az = E["azi"][ia, 0] + (E["azi"][ia, 1] - E["azi"][ia, 0]) * u[0]
    s0, s1 = np.sin(E["ele"][ie, 0] * DEG), np.sin(E["ele"][ie, 1] * DEG)
    el = np.arcsin(s0 + (s1 - s0) * u[1]) / DEG
    vel = E["vel"][iv, 0] + (E["vel"][iv, 1] - E["vel"][iv, 0]) * u[2]
    l0, l1 = np.log10(E["dia"][idd, 0]), np.log10(E["dia"][idd, 1])
    dia = 10 ** (l0 + (l1 - l0) * u[3])
    lat = E["lat"][il, 0] + (E["lat"][il, 1] - E["lat"][il, 0]) * u[4]
    den = E["den"][ir, 0] + (E["den"][ir, 1] - E["den"][ir, 0]) * u[5]
    return dict(az=az, el=el, vel=vel, dia=dia, lat=lat, den=den,
                mass=den * np.pi / 6 * (dia * 100) ** 3, bin=np.stack([ia, ie, iv, idd, il, ir], 1))


def sample_particles(data, n, rng=None, weights=None):
    """Draw n particles with probability proportional to flux (or to `weights`, an
    array like data.flux). Each sample carries weight = total/n so that sums of
    sample weights estimate fluxes. Returns a dict of arrays (az, el [deg], vel
    [km/s], dia [m], den [g/cm^3], lat [deg], mass [g], radiant unit vector 'u',
    travel velocity vector 'v' [km/s], 'weight', 'bin')."""
    rng = np.random.default_rng(rng)
    w = data.flux if weights is None else np.asarray(weights, float)
    p = w.ravel()
    tot = p.sum()
    if tot <= 0:
        raise ValueError("no positive flux to sample")
    b = rng.choice(p.size, size=n, p=p / tot)
    s = _within_bin(data, b, rng)
    s["u"] = azel_to_vec(s["az"], s["el"])
    s["v"] = -s["vel"][:, None] * s["u"]
    s["weight"] = np.full(n, tot / n)
    return s


def sample_impacts(data, aperture, n, rng=None, n_sub=16):
    """Sample n impacts on an aperture: candidate bins drawn with probability
    proportional to F_b (bins the aperture can see), a uniform direction inside the
    bin accepted with probability A_proj(u)/A_max (exact rejection, so the accepted
    density is F_b A_proj(u) / Omega_b), impact positions on the aperture surface.
    weight = expected impacts per year represented by each sample."""
    rng = np.random.default_rng(rng)
    A = cell_projected_area(data, aperture, n_sub).reshape(data.flux.shape[:2])
    tot = float((data.flux * A[(...,) + (None,) * 4]).sum())
    if tot <= 0:
        raise ValueError("aperture sees no flux")
    p = (data.flux * (A > 0)[(...,) + (None,) * 4]).ravel()
    keep = {}
    got = 0
    amax = aperture.max_projected_area()
    while got < n:
        m = int(1.5 * (n - got)) + 16
        b = rng.choice(p.size, size=m, p=p / p.sum())
        s = _within_bin(data, b, rng)
        u = azel_to_vec(s["az"], s["el"])
        acc = rng.random(m) * amax < aperture.projected_area(u)
        s["u"] = u
        for k, v in s.items():
            keep.setdefault(k, []).append(v[acc])
        got += int(acc.sum())
    s = {k: np.concatenate(v)[:n] for k, v in keep.items()}
    s["v"] = -s["vel"][:, None] * s["u"]
    s["position"] = aperture.positions(s["u"], rng)
    s["weight"] = np.full(n, tot / n)
    return s


def poisson_realisation(data, aperture, years=None, rng=None, n_sub=16):
    """One random mission: number of impacts ~ Poisson(expected_counts), then that
    many sampled impacts."""
    rng = np.random.default_rng(rng)
    k = rng.poisson(expected_counts(data, aperture, years, n_sub))
    return sample_impacts(data, aperture, k, rng, n_sub) if k else {}


def main(argv=None):
    import argparse
    try:
        from .sei_io import read_sei
    except ImportError:
        from sei_io import read_sei
    ap = argparse.ArgumentParser(description="Expected impact counts on a plate/sphere, optional particle samples.")
    ap.add_argument("--sei", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plate", nargs=4, type=float, metavar=("NX", "NY", "NZ", "AREA"),
                   help="flat plate outward normal (direction frame of the file) and area [m^2]")
    g.add_argument("--sphere", type=float, metavar="RADIUS", help="sphere radius [m]")
    ap.add_argument("--two-sided", action="store_true", help="plate collects on both faces")
    ap.add_argument("--years", type=float, help="exposure [yr] (default: MISSBEGIN..MISSEND)")
    ap.add_argument("--sample", type=int, metavar="N", help="also write N sampled impacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--output", default="impacts.csv", help="CSV for --sample (default impacts.csv)")
    a = ap.parse_args(argv)
    data = read_sei(a.sei)
    aperture = (Sphere(a.sphere) if a.sphere else
                FlatPlate(tuple(a.plate[:3]), a.plate[3], one_sided=not a.two_sided))
    years = a.years if a.years is not None else mission_years(data)
    n = expected_counts(data, aperture, years)
    print(f"exposure {years:.6g} yr: expected impacts {n:.6g} (rate {n / years:.6g} per yr)")
    if a.sample:
        s = sample_impacts(data, aperture, a.sample, a.seed)
        cols = ["az", "el", "vel", "dia", "den", "mass", "weight"]
        table = np.column_stack([s[c] for c in cols] + [s["position"]])
        np.savetxt(a.output, table, delimiter=",", header=",".join(cols + ["x", "y", "z"]), comments="")
        print(f"wrote {a.sample} sampled impacts to {a.output} (weight = impacts/yr per sample)")


if __name__ == "__main__":
    main()
