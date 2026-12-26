"""Independent axis, angular-product and rotation checks."""
import numpy as np
import pytest

from pyabacus.ModuleBase import real_rotation, real_spherical_harmonics
from pyabacus.ModuleNAO import real_gaunt


def test_axis_and_gaunt():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(50, 3))
    z = real_spherical_harmonics(8, x)
    unit = x / np.linalg.norm(x, axis=1)[:, None]
    np.testing.assert_allclose(z[:, 1:4], unit[:, [2, 0, 1]] * [1, -1, -1] * np.sqrt(3/(4*np.pi)))
    first = real_gaunt(0, 1, 1)
    for l, j in [(0, 0), (2, 1), (4, 4)]:
        product = sum(np.einsum('ijk,pk->pij', real_gaunt(l, j, k), z[:, k*k:(k+1)**2])
                      for k in range(l+j+1))
        np.testing.assert_allclose(product, z[:, l*l:(l+1)**2, None]*z[:, None, j*j:(j+1)**2],
                                   atol=1e-13)
    np.testing.assert_allclose(first[0], np.eye(3)/np.sqrt(4*np.pi))
    assert not real_gaunt(0, 1, 2).any()


@pytest.mark.parametrize("l", [0, 1, 2, 3, 4, 6, 8])
def test_rotations(l):
    rng = np.random.default_rng(71)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    x = rng.normal(size=(21, 3))
    z = real_spherical_harmonics(l, x)[:, l*l:]
    mirror = np.diag([1., 1., -1.])
    for op in (np.eye(3), -np.eye(3), mirror, q, -q, q @ mirror):
        d = real_rotation(l, op)
        np.testing.assert_allclose(d, real_rotation(l, op, method="wigner"), atol=4e-14, rtol=0)
        np.testing.assert_allclose(d.T @ d, np.eye(2*l+1), atol=5e-14, rtol=0)
        np.testing.assert_allclose(z @ d, real_spherical_harmonics(l, x @ op)[:, l*l:], atol=6.e-14)
    np.testing.assert_allclose(real_rotation(l, q @ mirror), real_rotation(l, q) @ real_rotation(l, mirror),
                               atol=3.e-14)
    np.testing.assert_allclose(real_rotation(l, -np.eye(3)), (-1)**l*np.eye(2*l+1), atol=2.e-14)


def test_invalid_inputs():
    for call in (lambda: real_gaunt(-1, 0, 0), lambda: real_rotation(2, np.ones((3, 3))),
                 lambda: real_rotation(0, np.eye(3), 'invalid'),
                 lambda: real_spherical_harmonics(1, [[0, 0, 0]])):
        with pytest.raises(ValueError):
            call()
