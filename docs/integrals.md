# NAO integral examples

Run the snippets from the repository root after following the
[build instructions](../CONTRIBUTING.md). The two-center, periodic grid
and localized RI sections each start with a standalone calculation.
The rotation example in `examples/ex_s_rotate.py` also uses SymPy and
Matplotlib. The orbital plot in `examples/vis_nao.py` uses SciPy,
Matplotlib and Plotly.

## Two-center projector integrals

Use `RadialCollection.build_projectors` to load the nonlocal projectors of scalar norm-conserving UPF 2 XML files. The file order sets the species indices. The following example uses files in the repository's `tests/PP_ORB` directory.

```python
from pyabacus.ModuleNAO import RadialCollection, TwoCenterIntegrator

ao = RadialCollection()
ao.build(1, ["tests/PP_ORB/Si_gga_6au_100Ry_2s2p1d.orb"], "o")
beta = RadialCollection()
si, = beta.build_projectors(["tests/PP_ORB/Si_ONCV_PBE-1.0.upf"])
cutoff = 2 * max(ao.rcut_max(), beta.rcut_max())
nr = int(cutoff / 0.02) + 1
for basis in (ao, beta):
    basis.set_uniform_grid(True, nr, cutoff, "i", True)

table = TwoCenterIntegrator()
table.tabulate(ao, beta, "S", nr, cutoff)
# First Si s orbital, followed by ket species and R_beta - R_AO in Bohr.
overlap, dx, dy, dz = table.snap(0, 0, 0, 0, 0, [0.4, 0.0, 0.0], True)
```

The three derivatives are with respect to the ket centre at fixed bra. For one projector centre, stacking the overlap rows gives a matrix `X`. Its contribution to the nonlocal potential is `X @ si.coupling @ X.T` in Ry. `si.dij` follows radial projector order in the UPF. `si.snap_channels` identifies the original zero-based projector index and magnetic quantum number of each column. For orbital overlap or kinetic energy, tabulate `(ao, ao, "S", ...)` or `(ao, ao, "T", ...)` using the same two-center interface.

## Periodic grid integrals

`GridIntegrator` accepts an orbital collection built from ABACUS `.orb` files, lattice vectors as rows in Bohr, Cartesian atomic positions in Bohr, and one zero-based species index per atom. The mesh is uniform and unshifted in fractional coordinates. Arrays use C order with the last grid index varying fastest.

```python
import numpy as np
from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleNAO import RadialCollection

ao = RadialCollection()
ao.build(1, ["tests/PP_ORB/Si_dojo_6au_sz.orb"], "o")
lattice = 15.3 * np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
positions = np.array([[0, 0, 0], [.25, .25, .25]]) @ lattice
mesh = (48, 48, 48)
grid = GridIntegrator(lattice, positions, [0, 0], ao, mesh)
s_blocks = grid.local_blocks(np.ones(mesh))
s_gamma = grid.local_matrix(np.ones(mesh))
```

For repeated calculations on a fixed geometry, reuse the same `grid`. The packed interfaces use the native Gint kernels and reuse the integrator’s geometry, neighbors and real-space AO block layout. A contiguous one-dimensional `float64` density matrix in `grid.block_layout` order can be read-only. The CPU double-precision kernel reads it directly during the call, and the CUDA kernel uploads it from that host buffer. The force kernel accepts the same read-only packed layout for each spin. Potential and gradient projections write directly into their returned NumPy arrays. Each call owns its result. The following projects a constant field and constructs a test density from one occupied AO.

```python
packed_overlap = grid.cal_gint_vl(np.ones(mesh))
dm = np.zeros_like(packed_overlap)
for i, j, r, start, rows, cols in grid.block_layout:
    if i == j == 0 and r == (0, 0, 0):
        dm[start] = 1.0
rho, kinetic = grid.cal_gint_rho_tau(dm)
tau_libxc = 0.5 * kinetic
assert np.isclose(grid.grid_weight * rho.sum(), dm @ packed_overlap)
grad = grid.cal_gint_dvlocal(np.ones(mesh))  # (3, packed_size), spatial gradient of ket
force = grid.cal_gint_fvl(np.ones(mesh), dm)  # (natoms, 3), fixed-potential AO force
```

Use `cal_gint_tau(dm)` for kinetic density alone. The kinetic field uses the native ABACUS convention $\sum_n f_n|\nabla\psi_n|^2$. LibXC takes half that value for a meta-GGA. Packed inputs of shape `(nspin, packed_size)` return one mesh per spin. The combined call borrows the same density matrix for both contractions and shares its upload on double-precision CUDA.

Each `packed[start:start + rows*cols].reshape(rows, cols)` uses row-major AO order. Blocks are oriented and include geometrical neighbors even if a coarse mesh samples zero overlap. Supply both orientations of the density matrix. The default contraction accepts nonsymmetric real blocks. For a symmetric density satisfying $P_{ij}(\mathbf R)=P_{ji}(-\mathbf R)^\mathsf{T}$, `symmetric=True` selects the native symmetry optimization.

`local_blocks(V)` projects a real periodic field onto oriented atom pairs. A dictionary key `(i, j, R)` selects the block $\langle i,0|V|j,\mathbf R\rangle$, with the translation of the ket relative to the bra in lattice coordinates. `density_from_blocks(dm_blocks)` contracts real density blocks in the same orientation onto the grid. Include the occupations and any k-point weights in the input density blocks. For a real Γ-point density matrix, use `density(dm)`; its adjoint under the grid volume weight is `local_matrix(V)`.

`dvlocal` retains both orientations of every AO pair. Its three rows hold $\langle i,0|V|\nabla_\alpha j,\mathbf R\rangle$. The derivative with respect to the ket centre has the opposite sign. `fvl` consumes a real density matrix and assigns twice the ket-side contraction to each ket atom. A symmetric real DM gives the two-sided AO force. For collinear spin, pass arrays of shape `(2, nx, ny, nz)` and `(2, packed_size)` to sum the two spin-resolved contributions. Rows of the result follow the input atom order.

`vl`, `rho`, `tau`, `rho_tau` and `fvl` use the native CPU big-grid loops by default. For the CUDA backend, build the wheel with `pip install . -Ccmake.define.PYABACUS_GINT_CUDA=ON` from the repository root with a CUDA toolkit available. Select the target architecture through `CMAKE_CUDA_ARCHITECTURES` if needed. Check `pyabacus.ModuleGint.cuda_available()` and pass `device="cuda"` to `GridIntegrator`. `dvlocal` uses the CPU gradient kernel on both kinds of integrator. Each rank passes real scalar NumPy arrays on the host. ABACUS handles device transfers, batches, streams and contractions internally.

`tiles(gradients=True)` provides CPU samples for inspecting AO values and spatial gradients. It uses the same grid context's atom images and orbital interpolants as the native integration kernels. Its `block_size` controls how many consecutive points appear in a Python tile. Each image carries its input-order atom index, physical lattice translation and AO slice. Its Cartesian centre is `positions[atom] + translation @ lattice`.

### Distributed real-space and AO layouts

`GridIntegrator(..., grid_slice=(sx, sy, sz))` integrates a rectangular part of the global mesh. Its fields have the shape of that box. Its packed matrix entries and forces are local contributions. For a block-cyclic AO solver, construct a `DistributedGridIntegrator` once. It caches the redistribution schedule, runs the native Gint kernels, and returns values in the requested AO layout. All members of the communicator call the methods in the same order.

```python
from mpi4py import MPI
from pyabacus.ModuleGint import DistributedGridIntegrator

comm = MPI.COMM_WORLD
grid = DistributedGridIntegrator(lattice, positions, species, ao, mesh,
                                 comm=comm, process_grid=MPI.Compute_dims(comm.size, 2),
                                 block_size=32)
rho_local, kinetic_local = grid.density_and_kinetic_density(dm_local)  # one AO-to-grid exchange
h_local = grid.local_matrix(v_local)
hr_local = grid.local_blocks(v_local)
rho_from_r = grid.density_from_blocks(dmr_local)
```

`dm_local` and `h_local` are real Γ matrices of shape `grid.shape`. The block-cyclic layout uses square blocks, rank-major process rows, and source process (0,0). `grid.rows` and `grid.cols` give global AO indices. `dmr_local` and `hr_local` map (atom i, atom j, R) to this rank's fragment of each real-space matrix block. `grid.block_shapes` gives the local shapes. The real-space arrays `rho_local` and `v_local` use `grid.grid_slice`; the default partitions x across the communicator. To couple an external FFT, pass its real-space slices at construction. Only the distributed interface requires mpi4py.

For a real symmetric Gamma DM, pass `symmetric=True` to `density`. For
`density_from_blocks`, supply both orientations and set this option only
when the global blocks satisfy `D(i,j,R) = D(j,i,-R).T`. A rank-local AO
fragment can be rectangular. The default evaluates directed response matrices.

A tabulated `TwoCenterIntegrator` evaluates a rank's AO pairs or entire
AO–projector blocks in a native OpenMP loop. Labels follow ABACUS orbital
order, and Cartesian displacements in bohr point from the bra to the ket.

```python
bra = orbitals.orbital_indices(i_species)
ket = projectors.orbital_indices(j_species)
values, gradients = integrator.calculate_batch(bra, ket, displacements, cal_grad=True)
# shapes (nR, nbra, nket) and (nR, nbra, nket, 3)
values, _ = integrator.calculate_batch(local_bras, local_kets, local_vectors, pairwise=True)
# one value per row, for an arbitrary rank-local selection
```

For RI fitting pass `partition=(comm.rank, comm.size)` to `RIIntegrator.compute` or `generate_ri_integrals`. Each first atom and its coefficient, metric and derivative blocks belong to one rank. Empty partitions return empty dictionaries. Each process still tabulates its radial basis.

## Localized RI integrals for exact exchange

The optional CPU module builds the ABACUS two-center tables, constructs the
on-site auxiliary basis by PCA, and calls the native localized RI fitting
routines. Enable it with `pip install . -Ccmake.define.PYABACUS_RI=ON`.
For an existing LibRI and LibComm installation, pass their roots with
`-Ccmake.define.LIBRI_DIR=...` and `-Ccmake.define.LIBCOMM_DIR=...`.
Use one process for the complete set of real-space blocks.

```python
import numpy as np
from pyabacus.ModuleRI import generate_ri_integrals

lattice = 20.0 * np.eye(3)
positions_bohr = np.array([[0., 0., 0.], [2., 0.3, 0.]])
species = [0, 0]
orbital_files = ["tests/PP_ORB/H_gga_6au_60Ry_1s.orb"]
C, V, dC, dV = generate_ri_integrals(
    lattice, positions_bohr, species, orbital_files, kernel="hse",
    omega=0.11, lcao_ecut=10, rmesh_times=1, derivatives=True,
)
key = (0, 1, (0, 0, 0))
coefficient = C[key]        # (aux_i, orbital_i, orbital_j)
metric = V[key]             # (aux_i, aux_j)
dv_djx = dV[0][key]         # relative displacement of center j along x in bohr
```

Lattice vectors are rows in bohr. Files and zero-based species indices follow
the SCF orbital ordering. Match the basis, radial meshes and thresholds to the
SCF calculation. The native Center2_Orb interpolator uses a radial spacing of
0.01 bohr. The default radial mesh extension is 5 for HF and 1.5 for HSE.
HF uses Spencer truncation at Gamma by default, HSE uses the
unit-weight erfc kernel. Apply the exchange fraction once in the consuming
operator. The optional auxiliary files extend the on-site PCA basis. NumPy
arrays share the native RI tensor storage and outlive the integral calculation.
Pass `derivatives=False` for TDA energies to omit the gradient blocks.

For successive ionic steps at fixed lattice, tabulate the radial integrals once
per process. Each call fits the current geometry and returns independent tensor
views. Construct a new integrator when the lattice, atom species or ordering,
basis files, kernel or tabulation settings change. The lattice volume also
enters the Spencer cutoff for HF.

```python
from pyabacus.ModuleRI import RIIntegrator

fit = RIIntegrator(lattice, species, orbital_files, kernel="hse", lcao_ecut=10)
for positions in trajectory_bohr:
    C, V, dC, dV = fit.compute(positions, partition=(comm.rank, comm.size))
```

Use `fit.auxiliary_indices(itype)` for the final per-species auxiliary basis.
Each read-only row gives the zero-based species, angular momentum, radial
copy within that shell and signed magnetic number. The row index is the local
auxiliary index of the first atom in `C` or either atom in `V`. The labels
include any additional files and reflect the actual PCA threshold. They are
independent of the partition passed to `compute`.


## Local ionic pseudopotential

```python
from pyabacus.ModuleGint import LocalIonicPotential

ions = LocalIonicPotential(lattice, positions, species, mesh, upf_files, ecutrho,
                           pseudo_rcut=15.0)
rho = grid.density(dm, symmetric=True)  # symmetric Gamma AO matrix, with occupations
f_local = ions.force(rho) + grid.cal_gint_fvl(ions.field, packed_dm)
# For an AO derivative matrix at Gamma, first integrate the explicit ionic term.
dv_ionic_ao = grid.local_matrix(ions.derivative_field(atom=0, axis=2))
```

Use the unshifted SCF charge mesh, its effective cutoff in Ry, and the
`pseudo_rcut` (bohr) used by ABACUS. The interface uses exact structure
factors, numeric norm-conserving UPF2 local potentials in Ry, and periodic
boundary conditions. The native radial transform treats the long-range
Coulomb tail and the zero shell. NumPy FFTs assemble the total local field
and contract the derivative of each atom's phase against the signed density.
The zero shell contributes to the field and has zero phase derivative.
The AO force uses Gint on the selected device. Both force terms are in
Ry/bohr and can be evaluated without forming per-atom AO derivative matrices.
