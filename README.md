# pyabacus-int

An independent Python integral library built from the native C++ kernels of [ABACUS](https://github.com/deepmodeling/abacus-develop) for numerical atomic orbitals (NAOs).

| Python module | Integrals |
| --- | --- |
| `pyabacus.ModuleNAO` | Two-center overlap, kinetic energy and nonlocal pseudopotential projectors |
| `pyabacus.ModuleGint` | Real-space grid integrals, densities and derivatives, with optional CUDA acceleration |
| `pyabacus.ModuleRI` | Localized resolution of the identity (RI) coefficients, Coulomb matrices and their derivatives |

Install in a fresh environment with `python -m pip install .`. Add `-Ccmake.define.PYABACUS_RI=ON` for RI and `-Ccmake.define.PYABACUS_GINT_CUDA=ON` for CUDA grid kernels. The import name remains `pyabacus`.

[Build requirements](CONTRIBUTING.md) · [Integral examples](docs/integrals.md) · [ABACUS revision and credits](UPSTREAM.md)

Based on pyabacus by Jie Li, Chenxu Bai and other ABACUS contributors. Distributed under [LGPLv3](LICENSE) with [third-party notices](THIRD_PARTY_NOTICES.md).
