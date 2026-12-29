from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

# The base wheel deliberately has no LibRI dependency. An enabled but broken
# extension must fail to import during collection.
if find_spec("pyabacus.ModuleRI") is None:
    pytest.skip("RI module was not installed", allow_module_level=True)
try:
    from pyabacus.ModuleRI import RIIntegrator, generate_ri_integrals
except ModuleNotFoundError as error:
    if error.name != "pyabacus.ModuleRI._ri":
        raise
    pytest.skip("wheel built without PYABACUS_RI", allow_module_level=True)

ORBITAL = Path(__file__).resolve().parent / "PP_ORB/H_gga_6au_60Ry_1s.orb"


def hydrogen_pair(positions, kernel, derivatives):
    weights = dict(fock_weight=1., erfc_weight=-.5, omega=.4) if kernel == "rsh" else {}
    return generate_ri_integrals(
        20 * np.eye(3), positions, [0, 0], [ORBITAL], kernel=kernel, lcao_ecut=10,
        lcao_dk=0.03, kmesh_times=2, rmesh_times=1, derivatives=derivatives, **weights,
    )


@pytest.mark.parametrize("kernel", ["hf", "hse", "rsh"])
def test_relative_cartesian_derivative(kernel):
    positions = np.array([[0.0, 0.0, 0.0], [2.0, 0.3, 0.0]])
    key = (0, 1, (0, 0, 0))
    c, v, dc, dv = hydrogen_pair(positions, kernel, True)
    assert c[key].shape == (1, 1, 1) and v[key].shape == (1, 1)
    step = 0.0005
    delta = np.array([[0., 0., 0.], [step, 0., 0.]])
    plus = hydrogen_pair(positions + delta, kernel, False)
    minus = hydrogen_pair(positions - delta, kernel, False)
    assert plus[2] == plus[3] == ({}, {}, {})
    for i, (value, derivative) in enumerate(((c, dc), (v, dv))):
        assert not value[key].flags.writeable
        assert np.max(np.abs(derivative[0][key])) > 0.01
        diff = (plus[i][key] - minus[i][key]) / (2 * step)
        np.testing.assert_allclose(derivative[0][key], diff, rtol=1e-5, atol=2e-7)

    translated = positions.copy()
    translated[1, 0] += 20.0
    shifted = hydrogen_pair(translated, kernel, False)
    for original, moved in zip((c, v), shifted[:2]):
        np.testing.assert_allclose(original[key], moved[0, 1, (-1, 0, 0)], atol=1e-11)


def test_same_center_pca_with_p_orbitals():
    # The Si s and p orbitals generate auxiliary s, p and d shells.
    c, v, _, _ = generate_ri_integrals(
        20 * np.eye(3), [[0., 0., 0.], [2., .3, .2]], [0, 1],
        [ORBITAL.with_name("Si_dojo_6au_sz.orb"), ORBITAL], kernel="hse",
        lcao_ecut=10, lcao_dk=.03, kmesh_times=2, rmesh_times=1, derivatives=False,
    )
    # Compare fitted (Si H | Si H) integrals with the general overlap path
    # at ABACUS 09b6f95e2. Contracting both centers cancels PCA eigenvector signs.
    origin = (0, 0, 0)
    coeff = np.vstack([c[0, 1, origin][:, :, 0], c[1, 0, origin][:, 0, :]])
    metric = np.block([[v[i, j, origin] for j in range(2)] for i in range(2)])
    expected = [
        [ .14915446304672,  .01490515708236, -.14905157082363, -.02235773562354],
        [ .01490515708236,  .02237443102738, -.01442381430170, -.00216357214525],
        [-.14905157082363, -.01442381430170,  .16517019261417,  .02163572145254],
        [-.02235773562354, -.00216357214525,  .02163572145254,  .02417740781510],
    ]
    np.testing.assert_allclose(coeff.T @ metric @ coeff, expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("kernel, correction, keep_diagonal", [
    ("hf", None, False), ("hf", "limits", True), ("hse", None, True),
])
def test_spencer_support_for_coulomb_blocks(kernel, correction, keep_diagonal):
    # The radial table reaches 30 bohr. The HF Spencer support including
    # both 6-bohr auxiliary orbitals is about 24.4 bohr, between 20 and 20 sqrt(2).
    _, v, _, dv = generate_ri_integrals(
        20 * np.eye(3), [[0., 0., 0.]], [0], [ORBITAL], kernel=kernel,
        singularity_correction=correction, lcao_ecut=10, lcao_dk=0.03,
        kmesh_times=2, rmesh_times=4, derivatives=True,
    )
    for blocks in (v, *dv):
        assert (0, 0, (1, 0, 0)) in blocks
        assert ((0, 0, (1, 1, 0)) in blocks) == keep_diagonal


def test_shared_storage_capsule_survives_fit():
    import ctypes

    # A downstream extension identifies this payload with PyCapsule_IsValid.
    # The suffix is specific to the producer's C++/pybind11 ABI.
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ctypes.py_object]
    get_name.restype = ctypes.c_char_p
    positions = np.array([[0., 0., 0.], [2., .3, 0.]])
    c, v, dc, dv = hydrogen_pair(positions, "hf", True)
    key = (0, 1, (0, 0, 0))
    arrays = [groups[key] for groups in (c, v, *dc, *dv)]
    del c, v, dc, dv
    for array in arrays:
        assert get_name(array.base).startswith(b"pyabacus.ri.valarray.f64.v1.")
        assert not array.flags.writeable
        assert np.isfinite(array).all()


def test_missing_species_rejected_before_native_code():
    with pytest.raises(ValueError, match="species"):
        generate_ri_integrals(np.eye(3), [[0., 0., 0.]], [1], [ORBITAL],
                              kernel="hf", lcao_ecut=10)


def test_tabulation_spacing_matches_native_interpolator():
    with pytest.raises(ValueError, match="lcao_dr=0.01"):
        generate_ri_integrals(np.eye(3), [[0., 0., 0.]], [0], [ORBITAL],
                              kernel="hf", lcao_ecut=10, lcao_dr=0.005)


def test_disjoint_partitions():
    positions = [[0., 0., 0.], [2., .3, 0.]]
    settings = dict(kernel="hse", lcao_ecut=10, lcao_dk=.03, kmesh_times=2, rmesh_times=1)

    fit = RIIntegrator(20*np.eye(3), [0, 0], [ORBITAL], **settings)

    def blocks(partition):
        cs, vs, dc, dv = fit.compute(positions, partition=partition)
        return (cs, vs, *dc, *dv)

    full = blocks((0, 1))
    pieces = [blocks((rank, 3)) for rank in range(3)]
    for ref, *shards in zip(full, *pieces):
        assert not shards[2]
        assert set(shards[0]).isdisjoint(shards[1])
        assert ref.keys() == shards[0].keys() | shards[1].keys()
        for shard in shards:
            for key, value in shard.items():
                np.testing.assert_allclose(value, ref[key], atol=1e-11)


def _tensor_groups(result):
    c, v, dc, dv = result
    return (c, v, *dc, *dv)


def _assert_blocks_close(result, reference):
    for actual, expected in zip(result, reference):
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-11, rtol=1e-11)


def test_reuse_across_ionic_steps():
    lattice = 20*np.eye(3)
    sites = np.array([[0., 0., 0.], [2., .3, 0.]])
    moved = sites.copy()
    moved[1] += [10., .5, -.7]  # Changes both block membership and the input image.
    fit = RIIntegrator(lattice, [0, 0], [ORBITAL], kernel="hf", lcao_ecut=10,
                       lcao_dk=.03, kmesh_times=2, rmesh_times=1)
    lattice[:] = 0.  # The integrator owns its fixed lattice.

    original = _tensor_groups(fit.compute(sites))
    snapshot = [{k: v.copy() for k, v in group.items()} for group in original]
    # Other instances may rebuild the shared Bessel workspace with different meshes.
    other = RIIntegrator(20*np.eye(3), [0, 0], [ORBITAL], kernel="hse", lcao_ecut=12,
                         lcao_dk=.04, kmesh_times=2, rmesh_times=1)
    alternate = other.compute(sites)
    assert not np.allclose(alternate[1][0, 1, (0, 0, 0)], original[1][0, 1, (0, 0, 0)])
    for derivatives in (False, True):
        expected = _tensor_groups(hydrogen_pair(moved, "hf", derivatives))
        assert expected[0].keys() != original[0].keys()
        _assert_blocks_close(_tensor_groups(fit.compute(moved, derivatives=derivatives)), expected)
    with pytest.raises(ValueError, match="positions"):
        fit.compute(sites[:1])
    with pytest.raises(ValueError, match="partition"):
        fit.compute(moved, partition=(2, 2))
    with pytest.raises(ValueError, match="translation"):
        fit.compute([[1., 2., 3.], [1e14, 0., 0.]])
    _assert_blocks_close(_tensor_groups(fit.compute(sites)), snapshot)
    del fit
    _assert_blocks_close(original, snapshot)


@pytest.mark.parametrize("threshold", [1.e-4, 0.1])
def test_auxiliary_indices_match_filtered_axes(threshold):
    files = [ORBITAL, ORBITAL.parent / "Si_dojo_6au_sz.orb"]
    fit = RIIntegrator(20*np.eye(3), [1, 0], files, kernel="hse", lcao_ecut=10,
                       lcao_dk=0.03, kmesh_times=2, rmesh_times=1, pca_threshold=threshold)
    labels = [fit.auxiliary_indices(i) for i in (1, 0)]
    c, v, _, _ = fit.compute([[0., 0., 0.], [2., 0.2, 0.]], derivatives=False)
    for atom, rows in enumerate(labels):
        assert not rows.flags.writeable
        assert rows.shape == (len(rows), 4)
        assert np.all(rows[:, 0] == 1-atom)
        assert len(rows) == c[atom, atom, (0, 0, 0)].shape[0]
        for _, l, n, m in rows:
            if m == 0:
                shell = rows[(rows[:, 1] == l) & (rows[:, 2] == n), 3]
                np.testing.assert_array_equal(shell, [0]+[i for a in range(1, l+1) for i in (a, -a)])
    assert max(labels[0][:, 1]) >= 1
    for (i, j, _), block in v.items():
        assert block.shape == (len(labels[i]), len(labels[j]))
    for invalid in (-1, 2):
        with pytest.raises(ValueError, match="species index"):
            fit.auxiliary_indices(invalid)


def test_singleton_and_private_tables():
    MPI = pytest.importorskip("mpi4py.MPI")
    args = (20*np.eye(3), [0, 0], [ORBITAL])
    settings = dict(kernel="hf", lcao_ecut=10, lcao_dk=.03, kmesh_times=2, rmesh_times=1)
    sites = [[0., 0., 0.], [2., .3, 0.]]
    with RIIntegrator(*args, **settings) as private:
        assert private.shared_table_bytes == 0
        expected = _tensor_groups(private.compute(sites))
    with RIIntegrator(*args, **settings, comm=MPI.COMM_SELF) as local:
        assert local.shared_table_bytes == 0
        _assert_blocks_close(_tensor_groups(local.compute(sites)), expected)
    with pytest.raises(ValueError, match="intracommunicator"):
        RIIntegrator(*args, **settings, comm=MPI.COMM_NULL)
    with pytest.raises(TypeError, match="mpi4py"):
        RIIntegrator(*args, **settings, comm=0)


@pytest.mark.parametrize("split", [False, True])
def test_shared_radial_tables(split):
    MPI = pytest.importorskip("mpi4py.MPI")
    world = MPI.COMM_WORLD
    if world.size < (4 if split else 2):
        pytest.skip("requires multiple MPI ranks per group")
    # Different kernels in simultaneous subgroups expose accidental use of COMM_WORLD.
    color = world.rank % 2 if split else 0
    comm = world.Split(color, -world.rank)
    node = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        args = (20*np.eye(3), [0, 1], [ORBITAL.with_name("Si_dojo_6au_sz.orb"), ORBITAL])
        settings = dict(kernel="hf" if color else "hse", lcao_ecut=10,
                        lcao_dk=.03, kmesh_times=2, rmesh_times=1)
        sites = np.array([[0., 0., 0.], [2., .3, .2]])
        moved = sites + [[0., 0., 0.], [.1, -.2, 0.]]
        part = (comm.rank, comm.size)
        with RIIntegrator(*args, **settings) as private:
            labels = [private.auxiliary_indices(i) for i in (0, 1)]
            full = _tensor_groups(private.compute(sites))
            local = _tensor_groups(private.compute(moved, partition=part))
        with RIIntegrator(*args, **settings, comm=comm) as fit:
            sizes = node.allgather(fit.shared_table_bytes)
            assert len(set(sizes)) == 1
            assert (sizes[0] > 0) == (node.size > 1)
            for itype, expected in enumerate(labels):
                np.testing.assert_array_equal(fit.auxiliary_indices(itype), expected)
            # Sharing does not select a partition or make compute collective.
            if comm.rank == 0:
                retained = _tensor_groups(fit.compute(sites))
            _assert_blocks_close(_tensor_groups(fit.compute(moved, partition=part)), local)
        assert fit.shared_table_bytes == 0
        fit.close()
        with pytest.raises(RuntimeError, match="closed"):
            fit.compute(sites)
        if comm.rank == 0:
            _assert_blocks_close(retained, full)
    finally:
        node.Free()
        comm.Free()


def test_collective_validation_before_sharing():
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("requires multiple MPI ranks")
    settings = dict(kernel="hse", lcao_ecut=10, comm=comm)
    # Different screening lengths produce identical table layouts.
    with pytest.raises(ValueError, match="must agree"):
        RIIntegrator(20*np.eye(3), [0], [ORBITAL], omega=.11 + .01*comm.rank, **settings)
    with pytest.raises(ValueError, match="rank 0"):
        RIIntegrator(20*np.eye(3), [0], [] if comm.rank == 0 else [ORBITAL], **settings)


@pytest.mark.parametrize("threshold", [-1., .2])
def test_pair_hessians(threshold):
    # Unequal orbital counts and s/p/d auxiliaries exercise both directed
    # fits. The cutoff in the second case discards part of the metric.
    positions = np.array([[0., 0., 0.], [2., .3, .2]])
    origin = (0, 0, 0)
    with RIIntegrator(20*np.eye(3), [0, 1], [ORBITAL.with_name("Si_dojo_6au_sz.orb"), ORBITAL],
                      kernel="hse", lcao_ecut=10, lcao_dk=.03, kmesh_times=2, rmesh_times=1,
                      cs_inv_thr=threshold) as ri:
        c, v, dc, dv, ddc, ddv = ri.compute(positions, hessians=True)
        metric = np.block([[v[i, j, origin] for j in range(2)] for i in range(2)])
        if threshold > 0:
            e = np.linalg.eigvalsh(metric)
            assert e.min() < threshold * e.max() < e.max()
        assert len(ddc) == len(ddv) == 6
        for h in ddc:
            assert not h[0, 1, origin].flags.writeable
            assert not h[0, 0, origin].any()
        # A rigid pair has zero relative displacement. The independent
        # cross-centre metric still has a finite, isotropic 1s curvature.
        assert ddv[0][1, 1, origin].item() < 0.
        np.testing.assert_allclose(ddv[0][1, 1, origin], ddv[5][1, 1, origin])
        p = 0
        for x in range(3):
            h = 1.e-5
            step = np.zeros_like(positions)
            step[1, x] = h
            plus, minus = ri.compute(positions + step), ri.compute(positions - step)
            for y in range(x, 3):
                for k, second in enumerate((ddc, ddv), 2):
                    for i in range(2):
                        key = i, 1-i, origin
                        diff = (plus[k][y][key] - minus[k][y][key]) / (2*h)
                        np.testing.assert_allclose(second[p][key], (-1)**i * diff, atol=2e-7, rtol=2e-7)
                p += 1
        part = ri.compute(positions, derivatives=False, hessians=True, partition=(1, 2))
        assert part[2] == part[3] == ({}, {}, {})
        for h, ref in zip((*part[4], *part[5]), (*ddc, *ddv)):
            assert set(h) == {key for key in ref if key[0] == 1}
            for key in h:
                np.testing.assert_allclose(h[key], ref[key], atol=1e-10)
