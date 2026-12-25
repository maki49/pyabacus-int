# Advanced integral examples

Run the [README example](../README.md#integral-api) for the relevant module
first, from the repository root. Each section below continues that example.
See the [API reference](https://maki49.github.io/pyabacus-int/) for signatures
and the [build instructions](../CONTRIBUTING.md) for dependencies.

The rotation example in `examples/ex_s_rotate.py` also uses SymPy and
Matplotlib. The orbital plot in `examples/vis_nao.py` uses SciPy,
Matplotlib and Plotly.

## Two-center projector integrals

Start with the [Si projector example](../README.md#two-center-integrals).
`build_projectors` accepts scalar norm-conserving UPF 2 XML files in species
order. The first four indices of `snap` identify the bra orbital. The next
arguments select the ket species and the vector from the bra to the ket.

The three derivatives are with respect to the ket centre at fixed bra. For one projector centre, stacking the overlap rows gives a matrix `X`. Its contribution to the nonlocal potential is `X @ si.coupling @ X.T` in Ry. `si.dij` follows radial projector order in the UPF. `si.snap_channels` identifies the original zero-based projector index and magnetic quantum number of each column. For orbital overlap or kinetic energy, tabulate `(ao, ao, "S", ...)` or `(ao, ao, "T", ...)` using the same two-center interface.

A tabulated `TwoCenterIntegrator` evaluates a rank's AO pairs or entire
AO–projector blocks in a native OpenMP loop. Use `orbital_indices` for ABACUS
orbital order. Displacements point from the bra to the ket in bohr.

```python
bra = ao.orbital_indices(0)
ket = beta.orbital_indices(0)
displacements = [[0.4, 0., 0.], [0.5, 0., 0.]]
values, gradients = table.calculate_batch(bra, ket, displacements, cal_grad=True)
# Shapes (nR, nbra, nket) and (nR, nbra, nket, 3)
nonlocal_matrix = values[0] @ si.coupling @ values[0].T
# One selected pair per displacement
pairs, _ = table.calculate_batch(bra[:2], ket[:2], displacements, pairwise=True)
```

## Periodic grid integrals

Start with the [Si grid example](../README.md#grid-integrals).
The mesh is uniform and unshifted in fractional coordinates. Arrays use
C order with the last grid index varying fastest.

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
dist = DistributedGridIntegrator(
    lattice, positions, species, ao, mesh, comm=comm,
    process_grid=MPI.Compute_dims(comm.size, 2), block_size=2,
)
v_local = np.ones(mesh)[dist.grid_slice]
dm_local = np.eye(dist.nao)[np.ix_(dist.rows, dist.cols)]
rho_local, kinetic_local = dist.density_and_kinetic_density(dm_local)
h_local = dist.local_matrix(v_local)
hr_local = dist.local_blocks(v_local)
dmr_local = {key: np.zeros(shape) for key, shape in dist.block_shapes.items()}
rho_from_r = dist.density_from_blocks(dmr_local)
```

`dm_local` and `h_local` are real Γ matrices of shape `dist.shape`. The block-cyclic layout uses square blocks, rank-major process rows, and source process (0,0). `dist.rows` and `dist.cols` give global AO indices. `dmr_local` and `hr_local` map (atom i, atom j, R) to this rank's fragment of each real-space matrix block. `dist.block_shapes` gives the local shapes. The real-space arrays `rho_local` and `v_local` use `dist.grid_slice`; the default partitions x across the communicator. To couple an external FFT, pass its real-space slices at construction. Only the distributed interface requires mpi4py.

For a real symmetric Gamma DM, pass `symmetric=True` to `density`. For
`density_from_blocks`, supply both orientations and set this option only
when the global blocks satisfy `D(i,j,R) = D(j,i,-R).T`. A rank-local AO
fragment can be rectangular. The default evaluates directed response matrices.

### Local ionic pseudopotential

Use the [Si grid example](../README.md#grid-integrals) and its packed
one-orbital density matrix `dm` from the first block above.

```python
from pyabacus.ModuleGint import LocalIonicPotential

upf_files = ["tests/PP_ORB/Si_ONCV_PBE-1.0.upf"]
ions = LocalIonicPotential(lattice, positions, species, mesh, upf_files, ecutrho=20.0)
rho = grid.cal_gint_rho(dm, symmetric=True)
f_local = ions.force(rho) + grid.cal_gint_fvl(ions.field, dm)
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

## Localized RI integrals for exact exchange

Start with the [H₂ example](../README.md#localized-ri-integrals).
The optional CPU module builds ABACUS two-center tables, constructs the
on-site auxiliary basis by PCA and fits the localized RI coefficients.
Select the same atom pair and cell translation in each output.

```python
key = (0, 1, (0, 0, 0))
coefficient = C[key]  # (aux_i, orbital_i, orbital_j)
dv_djx = dV[0][key]   # x derivative of the (aux_i, aux_j) block per bohr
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

For successive ionic steps at fixed lattice, tabulate the radial integrals once.
Each call fits the current geometry and returns independent tensor
views. Construct a new integrator when the lattice, atom species or ordering,
basis files, kernel or tabulation settings change. The lattice volume also
enters the Spencer cutoff for HF.

```python
from pyabacus.ModuleRI import RIIntegrator

fit = RIIntegrator(lattice, species, orbital_files, kernel="hse", lcao_ecut=10)
for sites in (positions, positions + [[0., 0., 0.], [0.01, 0., 0.]]):
    C, V, dC, dV = fit.compute(sites)
```

Use `fit.auxiliary_indices(itype)` for the final per-species auxiliary basis.
Each read-only row gives the zero-based species, angular momentum, radial
copy within that shell and signed magnetic number. The row index is the local
auxiliary index of the first atom in `C` or either atom in `V`. The labels
include any additional files and reflect the actual PCA threshold. They are
independent of the partition passed to `compute`.

### Sharing RI tables with MPI

Pass an mpi4py intracommunicator to `RIIntegrator` to build one copy of the
radial tables and their derivatives per shared-memory node. All members enter
and leave the context in the same order with identical lattice, species,
orbital and auxiliary file contents, kernel and settings. Use the same MPI
runtime for mpi4py and the installed wheel.

```python
from mpi4py.MPI import COMM_WORLD as comm
from pyabacus.ModuleRI import RIIntegrator

with RIIntegrator(lattice, species, orbital_files, kernel="hse", lcao_ecut=10, comm=comm) as fit:
    C, V, dC, dV = fit.compute(positions, partition=(comm.rank, comm.size))
```

`fit.shared_table_bytes` reports the shared allocation on the local node.
Omitting `comm` or running alone on a node gives private tables and zero
shared bytes. Outside a `with` block, call `fit.close()` on all participating
ranks before MPI finalization. Returned arrays remain valid after closing.

Each `compute` is local. By default it returns all blocks on the calling
rank. The optional `partition=(rank, size)` on `compute` or
`generate_ri_integrals` distributes the blocks by first atom, including their
derivatives. Empty partitions return empty dictionaries.
