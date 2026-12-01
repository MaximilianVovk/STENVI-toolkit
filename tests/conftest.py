"""Shared fixtures: small synthetic SeiData objects and the IMEM2 example files."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "test"            # example .sei files shipped with the repository

from stenvi_toolkit.sei_io import SeiData, AXES, read_sei  # noqa: E402


def make_data(n_az=36, n_el=18, vel=(0, 20, 40), dia=(1e-5, 1e-4, 1e-3), den=(1.0, 3.0),
              lat=(0, 360), flux=None, isotropic=True):
    """Synthetic SeiData; isotropic=True puts flux proportional to solid angle
    (uniform per steradian), total 1 per (vel, dia, lat, den) bin."""
    az = np.linspace(-180, 180, n_az + 1)
    el = np.linspace(-90, 90, n_el + 1)
    edges = {"azi": np.c_[az[:-1], az[1:]], "ele": np.c_[el[:-1], el[1:]]}
    for a, e in zip(("vel", "dia", "lat", "den"), (vel, dia, lat, den)):
        e = np.asarray(e, float)
        edges[a] = np.c_[e[:-1], e[1:]]
    shape = tuple(len(edges[a]) for a in AXES)
    if flux is None:
        if isotropic:
            om = np.deg2rad(np.diff(az))[:, None] * np.diff(np.sin(np.deg2rad(el)))[None, :]
            flux = np.broadcast_to((om / om.sum())[(...,) + (None,) * 4], shape).copy()
        else:
            flux = np.random.default_rng(0).random(shape)
    hdr = {"MODNAME": "synthetic", "MISSBEGIN": ["2027", "01", "01", "00"],
           "MISSEND": ["2028", "01", "01", "00"], "SEMIAXIS": ["6778.0"]}
    return SeiData(edges, flux, header=hdr)


def need(name):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"example file {name} not available")
    return p


@pytest.fixture(scope="session")
def f5():
    return read_sei(need("sunoriented.sei"))


@pytest.fixture(scope="session")
def f10():
    return read_sei(need("sunoriented_nozeroes.sei"))


@pytest.fixture(scope="session")
def f20():
    return read_sei(need("sun_stenvi_2025-1T_2025-2T.sei"))
