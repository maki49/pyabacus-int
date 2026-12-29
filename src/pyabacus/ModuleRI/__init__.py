"""ABACUS localized resolution-of-the-identity integrals."""
from operator import index
from pathlib import Path
from weakref import finalize

import numpy as np

from pyabacus._geometry import cell_lattice, cell_positions, cell_species
from pyabacus._sharing import shared_inputs
from ._ri import _RIIntegrator


def _partition_indices(partition):
    rank, size = map(index, partition)
    if not 0 <= rank < size:
        raise ValueError("RI partition requires 0 <= rank < size")
    return rank, size


def _signature(args):
    from hashlib import sha256

    # Different nodes can use different paths for identical files.
    lattice, species, files, aux, settings = args
    basis = tuple(sha256(Path(f).read_bytes()).digest() for f in files + aux)
    atoms = sha256(np.ascontiguousarray(species, dtype=np.int64)).digest()
    return tuple(lattice.flat), atoms, len(files), basis, settings


class RIIntegrator:
    """Tabulate native RI for a fixed row lattice, atom order, basis and Coulomb kernel.

    Lattice rows are in bohr. The zero-based species indices refer to orbital_files.
    By default each process owns private tables and construction requires no MPI.
    With an mpi4py intracommunicator, all ranks construct the integrator with
    identical inputs. Ranks on each node build and share the radial tables
    and their derivatives. A lone rank on a node uses private storage.

    Use a with statement or call close() in the same order on all participating
    ranks before MPI finalization. The comm argument only controls tabulation.
    Use partition in compute() to distribute the resulting tensor blocks.
    """

    def __init__(self, lattice, species, orbital_files, *, kernel, lcao_ecut,
                 omega=0.11, singularity_correction=None, lcao_dk=0.01,
                 lcao_dr=0.01, lcao_rmax=30.0, kmesh_times=4.0, rmesh_times=None,
                 pca_threshold=1e-4, cs_inv_thr=-1.0, auxiliary_files=(), comm=None,
                 fock_weight=None, erfc_weight=None):
        def prepare():
            files = [str(Path(f).resolve(strict=True)) for f in orbital_files]
            aux = [str(Path(f).resolve(strict=True)) for f in auxiliary_files]
            if not files or (aux and len(aux) != len(files)):
                raise ValueError("provide one orbital file and optionally one auxiliary file per species")
            if any(not Path(f).is_file() for f in files + aux):
                raise ValueError("orbital and auxiliary paths must be files")
            cell, _ = cell_lattice(lattice)
            types = cell_species(species, len(files))
            if kernel not in ("hf", "hse", "rsh"):
                raise ValueError("kernel must be hf, hse or rsh")
            if kernel == "rsh":
                if fock_weight is None or erfc_weight is None:
                    raise ValueError("rsh requires fock_weight and erfc_weight")
                full, short = float(fock_weight), float(erfc_weight)
                if not np.isfinite([full, short]).all() or min(full, full + short) < 0 or not (full or short):
                    raise ValueError("Require a nonzero kernel with nonnegative short and long range limits")
            else:
                if fock_weight is not None or erfc_weight is not None:
                    raise ValueError("Only rsh accepts explicit weights")
                full, short = (1., 0.) if kernel == "hf" else (0., 1.)
            correction = singularity_correction
            if correction is None:
                correction = "spencer" if full else "limits"
            if correction not in ("spencer", "limits"):
                raise ValueError("supported two-center singularity corrections are spencer and limits")
            if lcao_dr != 0.01:
                raise ValueError("native Center2_Orb RI interpolation requires lcao_dr=0.01 bohr")
            extension = rmesh_times
            if extension is None:
                extension = 5.0 if full else 1.5
            meshes = [lcao_ecut, lcao_dk, lcao_dr, lcao_rmax, kmesh_times, extension]
            if not all(np.isfinite(x) and x > 0 for x in meshes) or min(kmesh_times, extension) < 1:
                raise ValueError("mesh settings must be positive and mesh multipliers at least one")
            if not np.isfinite([cs_inv_thr, pca_threshold, omega]).all() or not 0 <= pca_threshold < 1:
                raise ValueError("provide finite RI kernel parameters and 0 <= pca_threshold < 1")
            if short and omega <= 0:
                raise ValueError("Screened exchange requires positive omega in inverse bohr")
            settings = (full, short, omega, correction, *meshes, pca_threshold, cs_inv_thr)
            return cell, types, files, aux, settings

        args = prepare() if comm is None else shared_inputs(comm, "RI", prepare, _signature)
        cell, types, files, aux, settings = args
        self._lattice = cell.copy()
        self._natoms = len(types)
        self._ntypes = len(files)
        self._native = _RIIntegrator(self._lattice.ravel(), types, files, aux, *settings, comm)
        # Release even module-level instances before mpi4py finalizes MPI.
        self._close = finalize(self, self._native.close)

    @property
    def shared_table_bytes(self):
        """Bytes of radial tables shared on this node, zero for private or closed tables."""
        return self._native.shared_table_bytes

    def close(self):
        """Release the tables collectively when shared. Previously returned arrays remain valid."""
        self._close()

    def __enter__(self):
        if not self._close.alive:
            raise RuntimeError("RIIntegrator is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def auxiliary_indices(self, itype):
        """Read-only (type, l, radial copy, m) rows in native C and V axis order.

        Rows refer to one atom of the zero-based species after PCA, merging
        auxiliary files and filtering. Magnetic order is 0, +1, -1, +2, -2, ...
        """
        itype = index(itype)
        if not 0 <= itype < self._ntypes:
            raise ValueError("species index outside the RI basis")
        labels = self._native.auxiliary_indices(itype)
        result = np.empty((len(labels), 4), dtype=np.intc)
        result[:, 0] = itype
        result[:, 1:] = np.asarray(labels, dtype=np.intc).reshape(-1, 3)
        result.flags.writeable = False
        return result

    def compute(self, positions, *, derivatives=True, partition=(0, 1), hessians=False):
        """Fit C, V and optional dC, dV at new Cartesian positions in bohr.

        partition=(rank, size) selects the first atoms owned by this process.
        Output layout and units match generate_ri_integrals. Earlier results
        retain their storage when this integrator is reused or destroyed.

        hessians=True appends d2C and d2V, each a tuple of six dictionaries
        in xx, xy, xz, yy, yz, zz order, per bohr squared. The derivatives
        act on the relative displacement. The on-site metric includes
        single-end curvature for cross-geometry projections.
        """
        sites = cell_positions(positions, self._natoms)
        return self._fit(sites, derivatives, _partition_indices(partition), hessians)

    def _fit(self, positions, derivatives, partition, hessians=False):
        fractional = np.linalg.solve(self._lattice.T, positions.T).T
        return self._native.compute(positions, fractional, derivatives, *partition, hessians)


def generate_ri_integrals(lattice, positions, species, orbital_files, *, kernel,
                          lcao_ecut, omega=0.11, singularity_correction=None,
                          lcao_dk=0.01, lcao_dr=0.01, lcao_rmax=30.0,
                          kmesh_times=4.0, rmesh_times=None, pca_threshold=1e-4,
                          cs_inv_thr=-1.0, auxiliary_files=(), derivatives=True, partition=(0, 1),
                          hessians=False, fock_weight=None, erfc_weight=None):
    """Compute real Gamma-point C, V, dC, dV on one process with ABACUS two-center RI.

    For successive fixed-cell ionic steps, construct one RIIntegrator and call
    its compute method for each set of positions.

    Lattice rows and Cartesian positions are in bohr. Species are zero-based
    indices into orbital_files. Optional auxiliary files supplement the native
    on-site product PCA basis, one file per species. Use the same lcao_ecut
    (Ry) and EXX parameters as in the SCF that supplied the KS orbitals.

    Keys (i, j, (Rx, Ry, Rz)) use zero-based input atom indices and the image
    of j relative to i. C has axes (aux_i, orbital_i, orbital_j), V has axes
    (aux_i, aux_j). Each derivative is a tuple of three dictionaries, ordered
    x, y, z, for the relative Cartesian displacement at fixed cell, per bohr.
    HF with Spencer truncation omits V and dV blocks outside the interaction
    range of the two auxiliary orbitals. With derivatives=False the three
    derivative dictionaries are empty.
    hessians=True appends the six components of d2C and d2V as in RIIntegrator.compute.
    partition=(rank, size) returns disjoint blocks by first atom index, including empty partitions.
    Arrays are read-only views owning shared native tensor storage.
    HF and short-range HSE both return unit-weight interactions; multiply the
    signed exchange action by the hybrid fraction once in the LR operator.
    For kernel="rsh" the kernel is (fock_weight + erfc_weight*erfc(omega*r))/r.
    Both coefficients are applied before fitting, including signed erfc weights.
    """
    # Reject an invalid ionic step before paying for the one-shot tabulation.
    sites = cell_positions(positions, np.size(species))
    partition = _partition_indices(partition)
    integrator = RIIntegrator(
        lattice, species, orbital_files, kernel=kernel, lcao_ecut=lcao_ecut,
        omega=omega, singularity_correction=singularity_correction, lcao_dk=lcao_dk,
        lcao_dr=lcao_dr, lcao_rmax=lcao_rmax, kmesh_times=kmesh_times,
        rmesh_times=rmesh_times, pca_threshold=pca_threshold, cs_inv_thr=cs_inv_thr,
        auxiliary_files=auxiliary_files, fock_weight=fock_weight, erfc_weight=erfc_weight,
    )
    return integrator._fit(sites, derivatives, partition, hessians)
