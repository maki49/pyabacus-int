"""Native finite-transfer integrals against explicit Bloch sums on a local grid."""
from pathlib import Path

import numpy as np
import pytest

from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleNAO import RadialCollection


@pytest.fixture(scope="module")
def grid():
    files = Path(__file__).parent/"PP_ORB"
    basis = RadialCollection()
    basis.build(2, [str(files/"H_gga_6au_60Ry_1s.orb"), str(files/"Si_dojo_6au_sz.orb")], "o")
    lattice = np.array([[7., .2, .1], [.3, 7., 0.], [0., .3, 8.]])
    return GridIntegrator(lattice, [[8.1, -.72, 2.7], [1., 3., 4.]], [1, 0], basis,
                          (12, 12, 16), grid_slice=(slice(2, 10), slice(None), slice(None)))


def phase(p, r):
    return np.exp(2j*np.pi*np.dot(p, r))


def samples(grid, k):
    chi = np.zeros((4, 8*12*16, grid.nao), complex)
    for sl, images in grid.tiles(121, gradients=True):
        for image in images:
            chi[:, sl, image.orbitals] += phase(k, image.translation)*np.concatenate(
                [image.values[None], image.gradients])
    return chi[0], chi[1:]


def blocks(grid):
    offset = [0, grid.nao-1, grid.nao]
    for i, j, r, start, n, m in grid.block_layout:
        yield (slice(offset[i], offset[i+1]), slice(offset[j], offset[j+1])), r, slice(start, start+n*m)


def pack(grid, dm, k):
    result = np.empty(sum(n*m for *_, n, m in grid.block_layout), complex)
    for pair, r, sl in blocks(grid):
        result[sl] = dm[pair].ravel()*phase(k, r).conjugate()
    return result


def fold(grid, data, k):
    result = np.zeros((grid.nao, grid.nao), complex)
    for pair, r, sl in blocks(grid):
        result[pair] += data[sl].reshape(result[pair].shape)*phase(k, r)
    return result


@pytest.mark.parametrize('q', [[0, 0, 0], [.25, -.3, np.sqrt(2)/7], [0., .5, 0.]])
def test_bloch_operators(grid, q):
    k = np.array([.17, -.25, .07])
    a, da = samples(grid, k+q)
    b, db = samples(grid, k)
    rng = np.random.default_rng(123)
    shape = (8, 12, 16)
    dm = rng.normal(size=(grid.nao,)*2)+1j*rng.normal(size=(grid.nao,)*2)
    f = rng.normal(size=(*shape, 3))+1j*rng.normal(size=(*shape, 3))
    v = f[..., 0]
    rho = grid.cal_gint_rho_q(pack(grid, dm, k), q)
    np.testing.assert_allclose(rho.ravel(), ((a @ dm)*b.conj()).sum(axis=1), atol=2e-12, rtol=0)
    h = fold(grid, grid.cal_gint_vl_q(v, q), k)
    np.testing.assert_allclose(h, grid.grid_weight*a.conj().T @ (v.reshape(-1, 1)*b), atol=2e-12, rtol=0)
    np.testing.assert_allclose(grid.grid_weight*np.vdot(rho, v), np.vdot(dm, h), atol=2e-12)
    j = fold(grid, grid.cal_gint_momentum_q(f, q), k)
    ref = sum(a.conj().T @ (field[:, None]*db[i]) - da[i].conj().T @ (field[:, None]*b)
              for i, field in enumerate(f.reshape(-1, 3).T))
    np.testing.assert_allclose(j, grid.grid_weight*ref/(2j), atol=2e-12, rtol=0)


def test_bloch_shapes(grid):
    for call in (lambda: grid.cal_gint_rho_q([], [0, 0, 0]),
                 lambda: grid.cal_gint_vl_q(np.zeros((8, 12, 16)), [np.inf, 0, 0]),
                 lambda: grid.cal_gint_momentum_q(np.zeros((8, 12, 16)), [0, 0, 0])):
        with pytest.raises(ValueError):
            call()


def test_moving_density(grid):
    rng = np.random.default_rng(31)
    k = np.array([.12, -.07, .27])
    dm = rng.normal(size=(grid.nao,)*2)+1j*rng.normal(size=(grid.nao,)*2)
    dm = dm+dm.conj().T
    d = pack(grid, dm, k).real
    waves = np.array([[0, 0, 0], [.25, -.24, .1], [-.5, 0., 0.]])
    out = grid.cal_gint_basis_density_q([d, -.4*d], waves, atoms=[1, 0])
    assert out.shape == (3, 2, 2, 3, 8, 12, 16)
    b = samples(grid, k)[0]
    for iq, q in enumerate(waves):
        plus = samples(grid, k+q)[1]
        minus = samples(grid, k-q)[1]
        for i, axis in enumerate((slice(-1, None), slice(0, -1))):
            ref = -np.einsum("dri,ri->dr", plus[:, :, axis], b.conj() @ dm[axis].T)
            ref -= np.einsum("dri,ri->dr", minus[:, :, axis].conj(), b @ dm[:, axis])
            np.testing.assert_allclose(out[iq, 0, i].reshape(3, -1), ref, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(out[:, 1], -.4*out[:, 0], atol=2.e-12)
    np.testing.assert_allclose(grid.cal_gint_basis_density_q(d, waves[1], atoms=[0]), out[1, 0, 1:])
    for atoms in ([0, 0], [2], [-1]):
        with pytest.raises(ValueError):
            grid.cal_gint_basis_density_q(d, waves, atoms=atoms)


def test_selected_points_and_bands(grid):
    k = np.array([[0., 0., 0.], [.27, -.3, .11]])
    rng = np.random.default_rng(138)
    points = np.array([100, 1, 125, 42, 0, 991, 100])
    c = rng.normal(size=(len(k), grid.nao, 70))+1j*rng.normal(size=(len(k), grid.nao, 70))
    a, da = grid.sample_bloch(k, c, points, gradients=True, block_size=3)
    for i, wave in enumerate(k):
        phi, dphi = samples(grid, wave)
        np.testing.assert_allclose(a[i], phi[points] @ c[i], atol=1e-14)
        np.testing.assert_allclose(da[i], dphi[:, points] @ c[i], atol=1e-14)
    assert grid.sample_bloch(k, c, []).shape == (2, 0, 70)
    for bad in ([-1], [0.2], [8*12*16], [[0]]):
        with pytest.raises(ValueError):
            list(grid.tiles(points=bad))


def test_multiblock_selection(grid):
    k = np.array([[.19, -.07, .31]])
    c = np.arange(grid.nao*6).reshape(1, grid.nao, 6)[..., ::2]
    phi, dphi = samples(grid, k[0])
    points = np.random.default_rng(42).integers(len(phi), size=2401, dtype=np.int32)[::-2]
    expected = phi @ c[0]
    actual, grad = grid.sample_bloch(k, c, points, gradients=True, block_size=97)
    np.testing.assert_allclose(actual[0], expected[points], atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(grad[0], dphi[:, points] @ c[0], atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(grid.sample_bloch(k, c, None)[0], expected, atol=2.e-12, rtol=0.)
    assert grid.sample_bloch(k, c[..., :0], points).shape == (1, len(points), 0)
    for invalid in ([-1], [len(phi)], [0.4], [[0]]):
        with pytest.raises(ValueError):
            grid.sample_bloch(k, c, invalid)
    with pytest.raises(ValueError):
        grid.sample_bloch(k, c, points, block_size=0)
