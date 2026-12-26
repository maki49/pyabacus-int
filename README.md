# pyabacus-int

Python bindings to the native C++ kernels of [ABACUS](https://github.com/deepmodeling/abacus-develop) for two-center, real-space grid and localized RI integrals with numerical atomic orbitals (NAOs).

Install in a fresh environment with `python -m pip install .`. Add `-Ccmake.define.PYABACUS_RI=ON` for RI and `-Ccmake.define.PYABACUS_GINT_CUDA=ON` for CUDA grid kernels. The import name remains `pyabacus`.

[Build requirements](CONTRIBUTING.md) · [API reference](https://maki49.github.io/pyabacus-int/) · [Advanced examples](docs/integrals.md) · [ABACUS revision and credits](UPSTREAM.md)

Based on pyabacus by Jie Li, Chenxu Bai and other ABACUS contributors. Distributed under [LGPLv3](LICENSE) with [third-party notices](THIRD_PARTY_NOTICES.md).

## Integral API

Run each example independently from the repository root using the [bundled orbitals and pseudopotentials](tests/PP_ORB/). Lengths are in bohr. Lattice vectors are rows, positions are Cartesian, and indices start at zero.

### Two-center integrals

| [`pyabacus.ModuleNAO`](https://maki49.github.io/pyabacus-int/two_center.html) | Use |
| --- | --- |
| `RadialCollection.build`, `build_projectors` | Load NAOs from `.orb` files or nonlocal projectors from UPF 2 files |
| `TwoCenterIntegrator.tabulate` | Prepare overlap (`"S"`) or kinetic energy (`"T"`) tables |
| `calculate`, `snap`, `calculate_batch` | Evaluate one pair, one row or a batch, with optional gradients |

With `PYABACUS_RI=ON` or `PYABACUS_MPI=ON`, pass `comm` to `tabulate` to build and share radial tables per node. Use the same inputs on all ranks, then call `close()` collectively or use the integrator as a context manager. Omit `comm` for private tables.

Compute overlaps and their derivatives between the first Si s orbital and all projectors on a displaced Si atom.

```python
from pyabacus.ModuleNAO import RadialCollection, TwoCenterIntegrator

ao, beta = RadialCollection(), RadialCollection()
ao.build(1, ["tests/PP_ORB/Si_gga_6au_100Ry_2s2p1d.orb"], "o")
si, = beta.build_projectors(["tests/PP_ORB/Si_ONCV_PBE-1.0.upf"])
cutoff = 2 * max(ao.rcut_max(), beta.rcut_max())
nr = int(cutoff / 0.02) + 1
for basis in (ao, beta):
    basis.set_uniform_grid(True, nr, cutoff, "i", True)
table = TwoCenterIntegrator()
table.tabulate(ao, beta, "S", nr, cutoff)
overlap, dx, dy, dz = table.snap(0, 0, 0, 0, 0, [0.4, 0.0, 0.0], True)
```

### Grid integrals

| [`pyabacus.ModuleGint`](https://maki49.github.io/pyabacus-int/grid.html) | Use |
| --- | --- |
| `GridIntegrator.local_blocks`, `local_matrix` | Project a field onto translated AO blocks or a dense Γ matrix |
| `cal_gint_vl`, `cal_gint_rho`, `cal_gint_tau`, `cal_gint_rho_tau` | Project a field or contract a packed density matrix to obtain charge and kinetic densities |
| `cal_gint_dvlocal`, `cal_gint_fvl`, `LocalIonicPotential` | Compute ket gradients, AO forces and the local ionic potential |
| `DistributedGridIntegrator`, `cuda_available` | Use MPI-distributed matrices or check CUDA availability |

Project a constant field of one to obtain the Si overlap matrix on a periodic grid.

```python
from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleNAO import RadialCollection
import numpy as np

ao = RadialCollection()
ao.build(1, ["tests/PP_ORB/Si_dojo_6au_sz.orb"], "o")
lattice = 15.3 * np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
positions = np.array([[0, 0, 0], [.25, .25, .25]]) @ lattice
species, mesh = [0, 0], (48, 48, 48)
grid = GridIntegrator(lattice, positions, species, ao, mesh)
s_blocks = grid.local_blocks(np.ones(mesh))
s_gamma = grid.local_matrix(np.ones(mesh))
```

### Localized RI integrals

| [`pyabacus.ModuleRI`](https://maki49.github.io/pyabacus-int/ri.html) | Use |
| --- | --- |
| `generate_ri_integrals` | Compute fitting coefficients `C`, Coulomb matrices `V` and their Cartesian derivatives for HF or HSE |
| `RIIntegrator`, `RIIntegrator.compute` | Reuse radial tables across ionic steps and pass `comm` to share them within each node |

With RI enabled, compute the screened interaction for H₂ and select the interatomic Coulomb block in the home cell.

```python
from pyabacus.ModuleRI import generate_ri_integrals
import numpy as np

lattice = 20.0 * np.eye(3)
positions = np.array([[0., 0., 0.], [2., 0.3, 0.]])
species = [0, 0]
orbital_files = ["tests/PP_ORB/H_gga_6au_60Ry_1s.orb"]
C, V, dC, dV = generate_ri_integrals(
    lattice, positions, species, orbital_files, kernel="hse", lcao_ecut=10
)
metric = V[0, 1, (0, 0, 0)]
```
