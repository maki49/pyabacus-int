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
    transformer = SphericalBesselTransformer(cache_enabled=True)
    weighted.set_transformer(transformer)
    try:
        weighted.set_uniform_grid(True, len(r), r[-1], "i", reference.is_fft_compliant)
        if not reference.is_fft_compliant:
            weighted.set_grid(False, reference.nk, reference.kgrid, "t")
    finally:
        transformer.clear()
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


def wave_basis(basis, magnitude, lmax):
    """For fixed |kappa|, reuse real j_l(|kappa|r) radials across all directions."""
    from pyabacus.ModuleBase import Sphbes

    bessel = Sphbes()
    factors = {}

    def weight(order, r):
        if order not in factors:
            factors[order] = np.empty_like(r)
            bessel.sphbesj(len(r), r, magnitude, order, factors[order])
        return factors[order]

    return weighted_bra(basis, range(lmax+1), weight)


def wave_transform(labels, shells, width, z):
    """Expand a plane wave times a real AO in the tabulated weighted channels."""
    angular = np.zeros((len(labels), width), complex)
    col = 0
    for target, row, l, order in shells:
        coeff = 4*np.pi*1j**order*z[order*order:(order+1)**2]
        block = np.einsum("m,imj->ij", coeff, real_gaunt(l, order, target))
        angular[row:row+2*l+1, col:col+2*target+1] = block
        col += 2*target+1
    return {tuple(key): angular[i] for i, key in enumerate(labels)}


def wave_integrals(table, channels, maps, lmax, bra, ket, dr, wave, cal_grad):
    from pyabacus.ModuleBase import real_spherical_harmonics

    z = real_spherical_harmonics(lmax, wave[None])[0]
    values = np.empty((len(dr), len(bra), len(ket)), complex)
    grad = np.empty((*values.shape, 3), complex) if cal_grad else None
    for it in np.unique(bra[:, 0]):
        if not 0 <= it < len(channels):
            raise ValueError("unknown bra species")
        rows = np.flatnonzero(bra[:, 0] == it)
        transform = wave_transform(*maps[it], len(channels[it]), z)
        try:
            angular = np.stack([transform[tuple(bra[i])] for i in rows])
        except KeyError as err:
            raise ValueError("unknown bra orbital") from err
        # Bound temporary storage for shells created by the Rayleigh expansion.
        width = max(1, (16 << 20)//max(1, 32*len(ket)*len(channels[it])))
        for start in range(0, len(dr), width):
            part = slice(start, start+width)
            local, derivative = table.calculate_batch(channels[it], ket, dr[part], cal_grad=cal_grad)
            values[part, rows] = angular @ local
            if cal_grad:
                grad[part, rows] = np.einsum("ai,rijd->rajd", angular, derivative)
    return values, grad
