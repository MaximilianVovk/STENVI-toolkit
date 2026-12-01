"""Optional SPICE support (spiceypy) for frame transformations.

    from stenvi_toolkit.spice import frame_matrix, load_kernels
    R = frame_matrix("J2000", "ECLIPJ2000", et=0.0)        # built-in frames: no kernel needed
    load_kernels(["naif0012.tls", "de440s.bsp", "pck00011.tpc"])
    R = frame_matrix("J2000", "IAU_EARTH", utc="2027-01-01T12:00:00")
    sun = sun_direction("EARTH", "ECLIPJ2000", utc="2027-01-01T12:00:00")

Only the J2000 <-> ECLIPJ2000 transformation works without kernels. Body-fixed,
dynamic or spacecraft frames need the corresponding text/binary kernels (LSK for UTC
strings, PCK for body orientation, SPK for positions, FK/CK for spacecraft frames);
SPICE raises an error if they are missing. Local orbital frames additionally need
the orbit state (see frames.lvlh_matrix) and an attitude definition.
The returned matrix follows the toolkit convention u_dst = R @ u_src, which is the
convention of spiceypy.pxform.
"""
import numpy as np


def _sp():
    try:
        import spiceypy
    except ImportError as exc:  # pragma: no cover
        raise ImportError("SPICE support needs: python -m pip install spiceypy") from exc
    return spiceypy


def load_kernels(paths):
    sp = _sp()
    for p in paths:
        sp.furnsh(str(p))


def epoch(et=None, utc=None):
    """Ephemeris time [s past J2000 TDB] from et or a UTC string (needs an LSK)."""
    if et is not None:
        return float(et)
    if utc is None:
        raise ValueError("give et or utc")
    return _sp().str2et(utc)


def frame_matrix(src, dst, et=None, utc=None):
    """3x3 matrix with u_dst = R @ u_src, from spiceypy.pxform."""
    return np.array(_sp().pxform(src, dst, epoch(et, utc)))


def sun_direction(observer, frame, et=None, utc=None, abcorr="NONE"):
    """Unit vector from `observer` to the Sun in `frame` (needs SPK + LSK)."""
    pos, _ = _sp().spkpos("SUN", epoch(et, utc), frame, abcorr, observer)
    pos = np.asarray(pos)
    return pos / np.linalg.norm(pos)
