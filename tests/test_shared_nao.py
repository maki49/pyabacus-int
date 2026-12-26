"""Use mpiexec -n 4 to exercise both node windows and independent subgroups."""
from pathlib import Path

import numpy as np
import pytest
from pyabacus.ModuleNAO import RadialCollection, TwoCenterIntegrator, shared_tables_available

DATA = Path(__file__).parent/"PP_ORB"


def basis(cutoff=12.):
    a = RadialCollection()
    a.build(1, [str(DATA/"Si_dojo_6au_sz.orb")], "o")
    a.set_uniform_grid(True, 301, cutoff, "i", True)
    return a


def test_private_fallback():
    MPI = pytest.importorskip("mpi4py.MPI")
    a = basis()
    with TwoCenterIntegrator() as table:
        table.tabulate(a, a, "T", 301, 12., comm=MPI.COMM_SELF)
        assert table.shared_table_bytes == 0
        with pytest.raises(ValueError, match="intracommunicator"):
            table.tabulate(a, a, "T", 301, 12., comm=MPI.COMM_NULL)
    with pytest.raises(RuntimeError, match="Tabulate"):
        table.calculate(0, 0, 0, 0, 0, 0, 0, 0, np.zeros(3))


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_shared_tables(split, direct):
    MPI = pytest.importorskip("mpi4py.MPI")
    world = MPI.COMM_WORLD
    if world.size < (4 if split else 2):
        pytest.skip("requires multiple MPI ranks per group")
    color = world.rank % 2 if split else 0
    comm = world.Split(color, -world.rank)
    node = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        a = basis()
        if direct:
            a.set_uniform_grid(False, 401, 17., "t", False)
        labels = a.orbital_indices(0)
        delta = np.array([[.13, -.24, .65], [.52, .66, .19]]) + comm.rank*.07
        wave = np.array([.1+color*.02, -.27, .3])
        options = dict(with_first_moment=True, plane_wave=(np.linalg.norm(wave), 2))
        with TwoCenterIntegrator() as local, TwoCenterIntegrator() as shared:
            if not shared_tables_available:
                with pytest.raises(RuntimeError, match="PYABACUS_MPI"):
                    shared.tabulate(a, a, "S", 301, 12., comm=comm)
                return
            local.tabulate(a, a, "S", 301, 12., **options)
            shared.tabulate(a, a, "S", 301, 12., comm=comm, **options)
            sizes = node.allgather(shared.shared_table_bytes)
            assert len(set(sizes)) == 1 and (sizes[0] > 0) == (node.size > 1)
            def results(table):
                return (*table.first_moment_batch(labels, labels, delta),
                        *table.plane_wave_batch(labels, labels, delta, wave, cal_grad=True),
                        *table.plane_wave_bloch_batch(labels, labels, delta, delta, wave,
                                                      bra_center=delta[0], ket_center=delta[1],
                                                      polarization=[1j, .5, .1]))
            for actual, reference in zip(results(shared), results(local)):
                np.testing.assert_allclose(actual, reference, atol=2.e-13, rtol=0.)
            for table, group in ((local, None), (shared, comm)):
                table.tabulate(a, a, "T", 301, 12., comm=group)
            for table in (local, shared):
                assert table.shared_table_bytes < sizes[0] or node.size == 1
            for x, y in zip(*(t.calculate_batch(labels, labels, delta, cal_grad=True) for t in (local, shared))):
                np.testing.assert_allclose(x, y, atol=2.e-13, rtol=0.)
        assert shared.shared_table_bytes == 0
        shared.close()
    finally:
        node.Free()
        comm.Free()


def test_collective_validation():
    MPI = pytest.importorskip("mpi4py.MPI")
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("requires multiple ranks")
    a = basis(12.+comm.rank)
    with TwoCenterIntegrator() as table:
        with pytest.raises(ValueError, match="must agree"):
            table.tabulate(a, a, "S", 301, 12., comm=comm)
        with pytest.raises(ValueError, match="rank 0"):
            table.tabulate(a, a, "S", 301 if comm.rank else 1, 12., comm=comm)
