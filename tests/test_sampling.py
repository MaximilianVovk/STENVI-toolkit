import numpy as np

from conftest import make_data
from stenvi_toolkit.sampling import (FlatPlate, Sphere, expected_counts, sample_particles, sample_impacts,
                                     mission_years, poisson_realisation)


def test_isotropic_counts():
    d = make_data(72, 36)
    F = d.total()
    assert np.isclose(expected_counts(d, FlatPlate((0, 0, 1), 2.0)), F * 2.0 / 4, rtol=2e-3)
    assert np.isclose(expected_counts(d, FlatPlate((1, 1, 0), 2.0, one_sided=False)), F * 2.0 / 2, rtol=2e-3)
    assert np.isclose(expected_counts(d, Sphere(0.5), years=3), F * np.pi * 0.25 * 3, rtol=1e-12)


def test_mission_years():
    d = make_data()
    assert np.isclose(mission_years(d), 365 / 365.25)


def test_sample_particles_converge(f20):
    rng = np.random.default_rng(42)
    errs = []
    for n in (2000, 200000):
        s = sample_particles(f20, n, rng)
        h = np.bincount(s["bin"][:, 2], weights=s["weight"], minlength=20)
        errs.append(np.abs(h - f20.marginal("vel")).sum() / f20.total())
    assert errs[1] < errs[0] / 3            # ~ 1/sqrt(N): factor 10 expected
    assert np.all((s["el"] >= -90) & (s["el"] <= 90))
    np.testing.assert_allclose(np.linalg.norm(s["u"], axis=1), 1)


def test_sample_impacts_cosine_law():
    d = make_data(72, 36)
    plate = FlatPlate((0, 0, 1), size=(2.0, 1.0))
    s = sample_impacts(d, plate, 50000, rng=3)
    cos = s["u"] @ plate.n
    assert np.all(cos >= 0)
    assert abs(cos.mean() - 2 / 3) < 0.01               # <cos> weighted by cos over a hemisphere
    assert np.all(np.abs(s["position"][:, 2]) < 1e-12)  # positions on the plate plane
    assert np.isclose(s["weight"].sum(), expected_counts(d, plate))
    sp = sample_impacts(d, Sphere(1.0), 1000, rng=4)
    np.testing.assert_allclose(np.linalg.norm(sp["position"], axis=1), 1.0)
    assert np.all(np.einsum("ij,ij->i", sp["position"], sp["u"]) >= -1e-12)   # hit the radiant side


def test_poisson():
    d = make_data(18, 9)
    hits = poisson_realisation(d, Sphere(1.0), years=10, rng=0)
    assert len(hits["vel"]) > 0
