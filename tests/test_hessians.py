"""Independent differentiation of the previously available integral interfaces."""
from pathlib import Path

import numpy as np
import pytest

from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleNAO import RadialCollection, TwoCenterIntegrator


DATA = Path(__file__).parent / "PP_ORB"


def orbitals():
    basis = RadialCollection()
    basis.build(1, [str(DATA / "Si_gga_6au_100Ry_2s2p1d.orb")], "o")
    return basis


@pytest.mark.parametrize("op", ["S", "T", "beta"])
def test_two_center(op):
    a = orbitals()
    if op == "beta":
        b = RadialCollection()
        b.build_projectors([str(DATA / "Si_ONCV_PBE-1.0.upf")])
        b.set_uniform_grid(True, 1201, 12., "i", True)
    else:
        b = a
    a.set_uniform_grid(True, 1201, 12., "i", True)
    table = TwoCenterIntegrator()
    table.tabulate(a, b, "T" if op == "T" else "S", 1201, 12.)
    bra, ket = a.orbital_indices(0), b.orbital_indices(0)
    r = np.array([[0., 0., 0.], [.721, .821, .531], [1.2, -.71, .31], [20., 1., 0.]])
    val, grad, h = table.calculate_batch(bra, ket, r, cal_hess=True)

    def first(x):
        return table.calculate_batch(bra, ket, x, cal_grad=True)

    for current, previous in zip((val, grad), first(r)):
        np.testing.assert_allclose(current, previous, atol=5e-14)
    np.testing.assert_array_equal(h, h.swapaxes(-1, -2))
    np.testing.assert_array_equal(h[-1], 0.)
    step = 1e-6
    ref = np.stack([(first(r+e)[1]-first(r-e)[1])/(2*step) for e in step*np.eye(3)], axis=-1)
    np.testing.assert_allclose(h[1:], ref[1:], atol=3e-9, rtol=0)
    # The even extension of the radial spline can contain a |r|^3 term.
    np.testing.assert_allclose(h[0], ref[0], atol=3e-6, rtol=0)
    np.testing.assert_allclose(h[0, 0, 0], np.eye(3)*h[0, 0, 0, 0, 0], atol=1e-13)
    pair = table.calculate_batch(bra[:4], ket[:4], r, cal_hess=True, pairwise=True)
    indices = np.arange(len(r))
    np.testing.assert_allclose(pair[2], h[indices, indices, indices])
    assert table.calculate_batch(bra[:0], ket, r, cal_hess=True)[2].shape == (4, 0, len(ket), 3, 3)


def test_local_derivatives():
    basis = orbitals()
    lattice = 20.*np.eye(3)
    pos = np.array([[4.13421, 4.50293, 4.20211], [5.18224, 4.282013, 3.539192]])
    mesh = (16, 16, 16)
    # Keep the differentiated samples strictly inside both radial cutoffs.
    field = np.zeros(mesh)
    field[3:5, 3:5, 3:5] = np.arange(8).reshape(2, 2, 2)

    def grid(x):
        return GridIntegrator(lattice, x, [0, 0], basis, mesh)

    def block(g):
        _, _, _, offset, rows, cols = next(b for b in g.block_layout
                                            if b[0] == 0 and b[1] == 1 and tuple(b[2]) == (0, 0, 0))
        return slice(offset, offset+rows*cols)

    def value(x):
        g = grid(x)
        return g.cal_gint_vl(field)[block(g)]

    def gradient(x):
        g = grid(x)
        return g.cal_gint_dvlocal(field, hermite=True)[:, block(g)]

    def spatial(f, atom, step=1e-6):
        dr = np.zeros_like(pos)
        result = []
        for e in np.eye(3)*step:
            dr[atom] = e
            result.append((f(pos-dr)-f(pos+dr))/(2*step))
        return np.stack(result)

    g = grid(pos)
    ket, mixed = g.cal_gint_ddvlocal(field)
    # Reconstruct one ordered image block independently from the tile API.
    sampled = np.zeros_like(ket[:, block(g)])
    for part, images in g.tiles(137, hessians=True):
        pair = {im.atom: im for im in images if tuple(im.translation) == (0, 0, 0)}
        if 0 in pair and 1 in pair:
            w = g.grid_weight * field.ravel()[part]
            sampled += ((pair[0].values.T*w) @ pair[1].hessians).reshape(6, -1)
    np.testing.assert_allclose(sampled, ket[:, block(g)], atol=1.e-12)
    full = ket[:, block(g)][np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]
    np.testing.assert_allclose(gradient(pos), spatial(value, 1), atol=5e-9, rtol=0)
    np.testing.assert_allclose(full, spatial(gradient, 1), atol=5e-9, rtol=0)
    np.testing.assert_allclose(mixed[:, :, block(g)], spatial(gradient, 0), atol=5e-9, rtol=0)
    with pytest.raises(ValueError):
        g.cal_gint_ddvlocal(field[:-1])


def test_grid_centre_limit():
    basis = orbitals()
    field = np.zeros((16, 16, 16))
    field[0, 0, 0] = 1.
    grid = GridIntegrator(20.*np.eye(3), np.zeros((1, 3)), [0], basis, field.shape)
    ket, mixed = grid.cal_gint_ddvlocal(field)
    assert np.isfinite(ket).all() and np.isfinite(mixed).all()
    assert abs(ket[0, 0]) > 1.e-8
    np.testing.assert_allclose(ket[:, 0], ket[0, 0]*np.array([1, 0, 0, 1, 0, 1]), atol=1e-12)
    assert np.max(abs(mixed)) > 1.e-8
