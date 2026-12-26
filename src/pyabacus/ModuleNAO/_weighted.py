"""Real radial products for first moments and angularly expanded operators."""
import numpy as np

from pyabacus.ModuleBase import SphericalBesselTransformer
from ._nao_pack import real_gaunt


def weighted_bra(basis, orders, weight):
    """Construct each (source shell, multiplier order, target l) channel once."""
    data, maps = [], []
    reference = None
    for it in range(basis.ntype):
        shells = []
        labels = basis.orbital_indices(it)
        if not len(labels):
            raise ValueError("weighted integrals need nonempty AO bra shells")
        for row, (_, l, zeta, m) in enumerate(labels):
            if m:
                continue
            radial = basis(it, l, zeta)
            if reference is None:
                reference = radial
                r = radial.rgrid
                if len(r) < 3 or not radial.nk or not np.allclose(r, np.linspace(0, r[-1], len(r))):
                    raise ValueError("prepare the uniform AO grid and its momentum grid before tabulation")
            if radial.pr != 0 or not np.array_equal(radial.rgrid, r):
                raise ValueError("weighted bra requires ordinary orbitals on one uniform grid")
            for order in orders:
                # The internal projector builder consumes r times the radial function.
                values = r*radial.rvalue*weight(order, r)
                for target in range(abs(l-order), l+order+1, 2):
                    shells.append((target, row, l, order, values))
        shells.sort(key=lambda item: item[0])
        maps.append((labels, [s[:4] for s in shells]))
        pad = 1-len(r)%2
        grid = np.append(r, 2*r[-1]-r[-2]) if pad else r
        data.append((basis.symbol(it), grid, np.gradient(grid),
                     [(target, np.pad(values, (0, pad))) for target, *_, values in shells]))
    weighted = type(basis)()
    weighted._build_projector_radials(data)
    weighted.set_transformer(SphericalBesselTransformer())
    weighted.set_uniform_grid(True, len(r), r[-1], "i", reference.is_fft_compliant)
    if not reference.is_fft_compliant:
        weighted.set_grid(False, reference.nk, reference.kgrid, "t")
    return weighted, maps


def moment_basis(basis):
    weighted, maps = weighted_bra(basis, [1], lambda order, r: r)
    transforms = []
    for it, (labels, shells) in enumerate(maps):
        channels = weighted.orbital_indices(it)
        angular = np.zeros((3, len(labels), len(channels)))
        col = 0
        for target, row, l, _ in shells:
            g = real_gaunt(l, 1, target).transpose(1, 0, 2)
            # Cartesian x,y,z correspond to -Z(1,+1), -Z(1,-1), Z(1,0).
            angular[:, row:row+2*l+1, col:col+2*target+1] = np.sqrt(4*np.pi/3)*np.stack((-g[1], -g[2], g[0]))
            col += 2*target+1
        transforms.append((channels, {tuple(key): angular[:, i] for i, key in enumerate(labels)}))
    return weighted, transforms


def moments(table, transforms, bra, ket, displacements, shape):
    out = np.empty((*shape, 3))
    bra = np.asarray(bra)
    for it in np.unique(bra[:, 0]):
        rows = np.flatnonzero(bra[:, 0] == it)
        channels, transform = transforms[it]
        angular = np.stack([transform[tuple(bra[i])] for i in rows], axis=1)
        local, _ = table.calculate_batch(channels, ket, displacements)
        out[:, rows] = np.moveaxis(angular @ local[:, None], 1, -1)
    return out
