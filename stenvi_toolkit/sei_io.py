"""Dense in-memory representation of a STENVI (.sei) file.

    from stenvi_toolkit.sei_io import read_sei, write_sei
    data = read_sei("sunoriented.sei")
    data.flux.shape        # (n_azi, n_ele, n_vel, n_dia, n_lat, n_den)
    data.edges["vel"]      # (n, 2) lower/upper bin borders, physical order
    write_sei(data, "copy.sei")

Conventions (see docs/conventions.md):
* ``flux[i_azi, i_ele, i_vel, i_dia, i_lat, i_den]`` is the *bin-integrated*
  (total) cross-sectional flux of the bin, in the file units (IADC-23-03:
  1/(m^2 yr)). It is not a density per degree, per km/s or per sr.
* Bins are stored in physical order (sorted by their borders), never in the order
  of the DIST* lines; ``data.ids[axis]`` keeps the original 1-based bin numbers.
* Missing DISTSET rows are zero flux (the standard only writes rows with flux > 0).
* ``data.history`` collects processing notes (interpolation method, sampling settings,
  error estimates); write_sei() stores them as '#' comment lines in the header.
"""
from dataclasses import dataclass, field
import copy
from pathlib import Path

import numpy as np

try:
    from . import sei_formatfix as fmt
except ImportError:  # run from inside stenvi_toolkit/
    import sei_formatfix as fmt

AXES = ("azi", "ele", "vel", "dia", "lat", "den")
CARDS = ("DISTAZI", "DISTELE", "DISTVEL", "DISTDIA", "DISTLAT", "DISTDEN")
HEADERS = ("AZIMUTH", "ELEVATION", "VELOCITY", "DIAMETER", "LATITUDE", "DENSITY")
UNITS = {"azi": "deg", "ele": "deg", "vel": "km/s", "dia": "m", "lat": "deg", "den": "g/cm^3"}
SECTION_TITLES = {
    "DISTAZI": "# Impact Azimuth [deg]: Intervals",
    "DISTELE": "# Impact Elevation [deg]: Intervals",
    "DISTVEL": "# Relative Velocity [km/s]: Intervals",
    "DISTDIA": "# Particle Diameter [m]: Intervals",
    "DISTLAT": "# Argument of True Latitude [deg]: Intervals",
    "DISTDEN": "# Density [g/cm^3]: Intervals",
}


def axis_index(axis):
    """Axis name ('vel') or position (2) -> position."""
    return AXES.index(axis) if isinstance(axis, str) else int(axis)


@dataclass
class SeiData:
    edges: dict                     # axis -> (n, 2) float array, physical order
    flux: np.ndarray                # 6-D bin-integrated flux
    ids: dict = field(default_factory=dict)        # axis -> original 1-based bin numbers
    header: dict = field(default_factory=dict)     # card -> raw value tokens (mission, orbit, ...)
    history: list = field(default_factory=list)    # processing notes, written as comments
    path: Path = None

    def __post_init__(self):
        self.flux = np.asarray(self.flux, float)
        self.edges = {a: np.asarray(self.edges[a], float).reshape(-1, 2) for a in AXES}
        shape = tuple(len(self.edges[a]) for a in AXES)
        if self.flux.shape != shape:
            raise ValueError(f"flux shape {self.flux.shape} does not match bin counts {shape}")
        for a in AXES:
            self.ids.setdefault(a, np.arange(1, len(self.edges[a]) + 1))

    # -- convenience -------------------------------------------------------
    def copy(self, flux=None, **edges):
        """Deep copy, optionally with new flux / new edges for some axes."""
        new = copy.deepcopy(self) if flux is None else SeiData(
            {a: edges.get(a, self.edges[a]) for a in AXES}, flux,
            {a: self.ids[a] for a in AXES if a not in edges},
            copy.deepcopy(self.header), list(self.history), self.path)
        return new

    def total(self):
        return float(self.flux.sum())

    def marginal(self, axis):
        """Total flux per bin of one axis (all others summed)."""
        k = axis_index(axis)
        return self.flux.sum(axis=tuple(i for i in range(6) if i != k))

    def centers(self, axis, geometric=None):
        lo, hi = self.edges[AXES[axis_index(axis)]].T
        if geometric is None:
            geometric = AXES[axis_index(axis)] == "dia"
        return np.sqrt(lo * hi) if geometric else 0.5 * (lo + hi)

    def contiguous_edges(self, axis):
        """(n+1,) edge vector; raises if bins have gaps or overlaps."""
        e = self.edges[AXES[axis_index(axis)]]
        if len(e) > 1 and not np.allclose(e[:-1, 1], e[1:, 0], rtol=1e-9, atol=1e-12):
            raise ValueError(f"{AXES[axis_index(axis)]} bins are not contiguous")
        return np.r_[e[:, 0], e[-1, 1]]

    def note(self, text):
        self.history.append(str(text))
        return self


# -- reading ---------------------------------------------------------------
def _number(tok):
    return float(tok.replace("D", "E").replace("d", "e"))


def read_sei(path):
    """Read a .sei file into a dense SeiData (missing DISTSET rows = 0)."""
    path = Path(path)
    bins = {c: {} for c in CARDS}
    header = {}
    rows = []
    prev = ""
    with path.open(encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s[:7].upper() == "DISTSET":
                rows.append(s)
                continue
            if s.startswith("#") or s.startswith("-"):
                prev = s
                continue
            tok = s.split()
            key = tok[0].upper()
            if key in bins:
                idx = int(tok[1])
                if idx in bins[key]:
                    raise ValueError(f"{path.name}: duplicate {key} bin {idx}")
                bins[key][idx] = (_number(tok[2]), _number(tok[3]))
            elif key in ("COMMENT",):
                header.setdefault("COMMENT", []).append(s.split(None, 1)[1] if len(tok) > 1 else "")
            elif key in ("MODNAME", "STENVI"):
                header[key] = s.split(None, 1)[1] if len(tok) > 1 else ""
            elif key in fmt.MISSION or key in fmt.ORBIT or key in fmt.SPECTRUM:
                header[key] = tok[1:]
            elif prev.startswith("# Environment Model"):
                header["MODNAME"] = s  # model name written without its MODNAME card
            prev = s
    for c in CARDS:
        if not bins[c]:
            raise ValueError(f"{path.name}: missing {c} definitions")
    ids, edges, maps = {}, {}, {}
    for a, c in zip(AXES, CARDS):
        order = sorted(bins[c], key=lambda i: (*bins[c][i], i))
        ids[a] = np.array(order)
        edges[a] = np.array([bins[c][i] for i in order], float)
        lut = np.full(max(order) + 1, -1)
        lut[order] = np.arange(len(order))
        maps[a] = lut
    shape = tuple(len(edges[a]) for a in AXES)
    flux = np.zeros(shape)
    if rows:
        tok = np.array("\n".join(rows).replace("D", "E").replace("d", "e").split(), dtype=object)
        if tok.size % 8:
            raise ValueError(f"{path.name}: malformed DISTSET rows")
        tok = tok.reshape(-1, 8)
        raw = tok[:, 1:7].astype(int)
        val = tok[:, 7].astype(float)
        if np.any(val < 0) or not np.all(np.isfinite(val)):
            raise ValueError(f"{path.name}: negative or non-finite flux in DISTSET rows")
        pos = np.empty_like(raw)
        for k, a in enumerate(AXES):
            col = raw[:, k]
            if col.min() < 1 or col.max() >= len(maps[a]) or np.any(maps[a][col] < 0):
                raise ValueError(f"{path.name}: DISTSET refers to an undefined {CARDS[k]} bin")
            pos[:, k] = maps[a][col]
        np.add.at(flux, tuple(pos.T), val)
    return SeiData(edges, flux, ids, header, [], path)


# -- writing ---------------------------------------------------------------
def _header_lines(data, digits, history=True):
    h = data.header
    out = ["#" + "-" * 79,
           "#                       STANDARD ENVIRONMENT INTERFACE",
           "#" + "-" * 79,
           "# Interface Version",
           f"STENVI      {h.get('STENVI', '1.0')}",
           "#", "# Environment Model",
           f"MODNAME   {h.get('MODNAME', 'unknown')}",
           "#", "# Run Comment (2 lines)"]
    comments = (list(h.get("COMMENT", [])) + ["", ""])[:2]
    out += [f"COMMENT   {c}" for c in comments]
    if data.history and history:
        out.append("#")
        out.append("# STENVI-toolkit processing history:")
        for note in data.history:
            for i in range(0, len(note), 76):
                out.append("# " + note[i:i + 76])
    out += ["#", "#---------------------------< Mission Parameters >------------------------------",
            "# Begin and end of analysis time interval"]
    for card in fmt.MISSION:
        if card in h:
            out.append(fmt.mission_line(card, [int(t) for t in h[card] if t.isdigit()]))
    out.append("# Target orbit")
    for card in fmt.ORBIT:
        if card in h:
            out.append(fmt.orbit_line(card, _number(h[card][0])))
    out += ["#", "#--------------------< Definition of the output spectrum >----------------------",
            fmt.COLUMN_COMMENTS["# Bin Min Max"]]
    for a, head in zip(AXES, HEADERS):
        e = data.edges[a]
        out.append(fmt.spectrum_line(head, len(e), e[:, 0].min(), e[:, 1].max()))
    out.append("#")
    for a, card in zip(AXES, CARDS):
        out += ["#-------------------------------------------", SECTION_TITLES[card],
                fmt.COLUMN_COMMENTS["# No Lower Border Upper Border"]]
        out += [fmt.interval_line(card, i + 1, lo, hi, fmt.border_digits(lo, hi, digits))
                for i, (lo, hi) in enumerate(data.edges[a])]
    out += ["#", "#-----------------------------< Flux Contribution >-----------------------------",
            fmt.COLUMN_COMMENTS["# Azi Ele Vel Dia Lat Den Flux"]]
    return out


def write_sei(data, path, digits=7, history=True):
    """Write SeiData in the sei_formatfix layout (bins renumbered 1..n in physical
    order, only rows with flux > 0, CRLF).

    digits: maximum significant digits of DIST* borders; borders that are exact with
    the classic 3 digits keep the classic layout.
    history: True -> processing notes as '#' comment lines in the header;
    "sidecar" -> notes in <path>.history.txt (header untouched); False -> not written."""
    flux = data.flux
    if np.any(flux < 0) or not np.all(np.isfinite(flux)):
        raise ValueError("flux must be finite and non-negative")
    if history == "sidecar" and data.history:
        Path(str(path) + ".history.txt").write_text("\n".join(data.history) + "\n", encoding="utf-8")
    with open(path, "w", newline=fmt.NEWLINE) as fh:
        fh.write("\n".join(_header_lines(data, digits, history is True)) + "\n")
        nz = np.nonzero(flux)
        fmt.write_distset(fh, np.column_stack(nz) + 1, flux[nz])
        fh.write("#-<EOF>" + "-" * 73 + "\n")
    return Path(path)
