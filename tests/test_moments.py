"""Cartesian moments between AOs and nonlocal projectors."""
from pathlib import Path

import numpy as np
import pytest
from pyabacus.ModuleNAO import RadialCollection, TwoCenterIntegrator

DATA = Path(__file__).parent / 'PP_ORB'


def test_relative_moments():
    a = RadialCollection()
    a.build(1, [str(DATA / "H_gga_6au_60Ry_1s.orb")], "o")
    a.set_uniform_grid(True, 601, 12., "i", True)
    labels = a.orbital_indices(0)
    d = np.array([[0., 0., 0.], [.4, -.8, .6], [0., 0., 1.6]])
    table = TwoCenterIntegrator()
    table.tabulate(a, a, "S", 601, 12., with_first_moment=True)
    s, x = table.first_moment_batch(labels, labels, d)
    center = np.array([2., -3., .5])
    _, absolute = table.first_moment_batch(labels, labels, d, bra_center=center)
    np.testing.assert_allclose(absolute, x + center*s[..., None], atol=2e-14, rtol=0)
    # The product of identical s orbitals is even about their midpoint.
    np.testing.assert_allclose(x, s[..., None]*d[:, None, None, :]/2, atol=1e-8)
    np.testing.assert_array_equal(s, table.calculate_batch(labels, labels, d)[0])
    assert table.first_moment_batch(labels[:0], labels, d)[1].shape == (3, 0, 1, 3)
    table.tabulate(a, a, "T", 601, 12.)
    with pytest.raises(ValueError):
        table.first_moment_batch(labels, labels, d)
    with pytest.raises(ValueError):
        table.tabulate(a, a, "T", 601, 12., with_first_moment=True)


def test_projector_moments():
    a = RadialCollection()
    b = RadialCollection()
    a.build(1, [str(DATA / "Si_gga_6au_100Ry_2s2p1d.orb")], "o")
    b.build_projectors([DATA / "Si_ONCV_PBE-1.0.upf"])
    for basis in (a, b):
        basis.set_uniform_grid(True, 601, 12., "i", True)
    table = TwoCenterIntegrator()
    table.tabulate(a, b, "S", 601, 12., with_first_moment=True)
    left, right = a.orbital_indices(0), b.orbital_indices(0)
    d = np.array([[0., 0., 0.], [.4, .5, .6]])
    s, x = table.first_moment_batch(left, right, d)
    np.testing.assert_allclose(x[0, 0, 0], 0., atol=1e-13)
    assert np.linalg.norm(x[0]) > 1e-3
    np.testing.assert_allclose(table.first_moment_batch(left[::-2], right, d)[1], x[:, ::-2])


def test_plane_wave_two_centres():
    a = RadialCollection()
    a.build(1, [str(DATA / "H_gga_6au_60Ry_1s.orb")], "o")
    a.set_uniform_grid(True, 601, 12., "i", True)
    a.set_uniform_grid(False, 3201, 32., "t", False)
    labels = a.orbital_indices(0)
    d = np.array([[0., 0., 1.6]])
    wave = np.array([.43, -.36, .48])*2*np.pi/14
    table = TwoCenterIntegrator()
    table.tabulate(a, a, 'S', 1201, 12., plane_wave=(np.linalg.norm(wave), 6))
    value, grad = table.plane_wave_batch(labels, labels, d, wave, cal_grad=True)
    # Independent cylindrical quadrature of the two 1s orbitals. Integrate
    # azimuth with J0(k_perp r sin(theta)), then use 240 Gauss polar nodes.
    np.testing.assert_allclose(value.item(), .6018012005672709+.10475283031731214j, atol=1.e-8, rtol=0)
    np.testing.assert_allclose(table.plane_wave_batch(labels, labels, d, -wave)[0], value.conj())
    for axis, step in enumerate(np.eye(3)*1.e-5):
        plus = table.plane_wave_batch(labels, labels, d+step, wave)[0]
        minus = table.plane_wave_batch(labels, labels, d-step, wave)[0]
        np.testing.assert_allclose(grad[..., axis], (plus-minus)/(2.e-5), atol=2.e-7)
    with pytest.raises(ValueError):
        table.plane_wave_batch(labels, labels, d, 2*wave)
    table.tabulate(a, a, "S", 601, 12., plane_wave=(0., 0))
    for f, g in zip(table.calculate_batch(labels, labels, d, cal_grad=True),
                    table.plane_wave_batch(labels, labels, d, np.zeros(3), cal_grad=True)):
        np.testing.assert_array_equal(f, g)


def test_wavevector_derivative_is_relative_position():
    a = RadialCollection()
    a.build(1, [str(DATA / 'Si_dojo_6au_sz.orb')], 'o')
    a.set_uniform_grid(True, 601, 12., 'i', True)
    labels = a.orbital_indices(0)
    d = np.array([[0., 0., 0.], [.14, -.72, .33]])
    h = 1.e-5
    table = TwoCenterIntegrator()
    table.tabulate(a, a, 'S', 601, 12., with_first_moment=True, plane_wave=(h, 1))
    _, x = table.first_moment_batch(labels, labels, d)
    for axis, wave in enumerate(np.eye(3)*h):
        value, _ = table.plane_wave_batch(labels, labels, d, wave)
        np.testing.assert_allclose(value.imag/h, x[..., axis], atol=2e-9, rtol=0)


def test_direct_transform_cache():
    from pyabacus.ModuleBase import SphericalBesselTransformer

    results = []
    for cached in (False, True):
        transform = SphericalBesselTransformer(cache_enabled=cached)
        a = RadialCollection()
        a.build(1, [str(DATA / "Si_dojo_6au_sz.orb")], "o")
        a.set_transformer(transform)
        a.set_uniform_grid(True, 401, 12., "i", False)
        a.set_uniform_grid(False, 501, 17., "t", False)
        assert (transform.heap_usage() > 0) == cached
        transform.clear()
        assert transform.heap_usage() == 0
        table = TwoCenterIntegrator()
        table.tabulate(a, a, "S", 401, 12., with_first_moment=True)
        assert transform.heap_usage() == 0
        labels = a.orbital_indices(0)
        results.append(table.first_moment_batch(labels, labels, np.array([[.4, .5, .6]])))
    for a, b in zip(*results):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("wave", [np.zeros(3), np.array([.31, -.29, .17])])
def test_momentum_and_bloch_pairs(wave):
    a = RadialCollection()
    a.build(2, [str(DATA / "Si_dojo_6au_sz.orb"), str(DATA / "H_gga_6au_60Ry_1s.orb")], "o")
    a.set_uniform_grid(True, 400, 12., "i", True)
    labels = np.vstack([a.orbital_indices(i) for i in range(2)])
    left, right = labels[[3, 1, 2, 3, -1]], labels[::2]
    center, other = np.array([.3, 1.2, -.2]), np.array([-.8, .2, .4])
    shifts = np.array([[0., 0., 0.], [3., -.4, -.1], [-.3, 2., .2]])
    d = other - center + shifts
    k = np.array([[.15, -.28, .41], [-.23, .38, -.05]])
    pol = np.array([1. + .3j, -.4j, .2])
    table = TwoCenterIntegrator()
    table.tabulate(a, a, "S", 400, 12., plane_wave=(np.linalg.norm(wave), 3))

    value, grad = table.plane_wave_batch(left, right, d, wave, cal_grad=True)
    phase = np.exp(1j * (center @ wave))
    absolute = table.plane_wave_batch(left, right, d, wave, bra_center=center, cal_grad=True)
    for actual, expected in zip(absolute, [value, grad]):
        np.testing.assert_allclose(actual, phase * expected, atol=2e-13, rtol=0)
    p = phase * (1j * grad + .5 * wave * value[..., None])
    for e, ref in [(None, p), (pol, p @ pol)]:
        actual = table.plane_wave_momentum_batch(left, right, d, wave, bra_center=center, polarization=e)
        np.testing.assert_allclose(actual, ref, atol=2e-13, rtol=0)
        f, g = table.plane_wave_bloch_batch(left, right, shifts, k, wave, bra_center=center,
                                             ket_center=other, polarization=e)
        matrix = phase * value if e is None else p @ e
        backward = (1 if e is None else -1) * np.exp(-1j * ((k + wave) @ shifts.T))
        np.testing.assert_allclose(f, .5 * np.einsum("kr,rij->kij", np.exp(1j * (k @ shifts.T)), matrix),
                                   atol=2e-13, rtol=0)
        np.testing.assert_allclose(g, .5 * np.einsum("kr,rij->kji", backward, matrix), atol=2e-13, rtol=0)

    f, g = table.plane_wave_bloch_batch(left, right, shifts[:0], k, wave, bra_center=center, ket_center=other)
    assert f.shape == (len(k), len(left), len(right)) and not f.any() and not g.any()
    assert table.plane_wave_momentum_batch(left[:0], right, d, wave).shape == (3, 0, len(right), 3)
    for bad in ([1., 2.], [1., np.inf, 2.], [1., np.nan * 1j, 3.]):
        with pytest.raises(ValueError, match="polarization"):
            table.plane_wave_momentum_batch(left, right, d, wave, polarization=bad)
    with pytest.raises(ValueError, match="bra_center"):
        table.plane_wave_batch(left, right, d, wave, bra_center=[1j, 0., 0.])
    with pytest.raises(ValueError, match="orbital label"):
        table.plane_wave_momentum_batch([[1, 3, 0, 0]], right, d, wave)
    table.close()
    with pytest.raises(ValueError):
        table.plane_wave_batch(left, right, d, wave)
