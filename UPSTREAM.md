# ABACUS source and attribution

pyabacus-int is an independent distribution maintained by maki49. The original
[pyabacus authors](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/python/pyabacus/pyproject.toml#L11-L14)
are Jie Li and Chenxu Bai. We thank the other
[pyabacus contributors](https://github.com/deepmodeling/abacus-develop/commits/09b6f95e2959bac057b56d43041ad04c9c43ed04/python/pyabacus)
and the developers of ABACUS. The original copyright notices and author
credits in the imported sources remain in effect.

## Initial import on 2026-12-13

| Source | Revision | Local reference |
| --- | --- | --- |
| [ABACUS develop](https://github.com/deepmodeling/abacus-develop/tree/09b6f95e2959bac057b56d43041ad04c9c43ed04) | `09b6f95e2959bac057b56d43041ad04c9c43ed04` | `abacus-09b6f95e2` |
| Local ABACUS branch `feat/pyabacus-integrals` | `c63e324a3ead602d2495b4b504385afd52d41e3e` | `integrals-c63e324a3` |

The first 71 commits preserve the directory history of `python/pyabacus` with
that directory moved to the repository root. The first tag adds the matching
native snapshot, license and test data. The next 35 commits replay the
integration branch on these paths. Commit IDs change when paths and parents
change. The [commit map](docs/commit-map.tsv) records the original IDs.
A documentation-only change outside the selected paths retains its message
and authorship in an empty commit.

On 2026-12-13 maki49 adapted these sources for standalone packaging. Changes
relative to ABACUS include batched two-center integrals and UPF projectors,
reusable Gint contexts and packed matrix access, CPU and CUDA grid operators,
local ionic potentials, distributed layouts, reusable RI tables and derivatives.
The build uses selected ABACUS files from `vendor/abacus`. Test data lives under
`tests`. The current native base is recorded in [abacus.lock](abacus.lock).
See [AGENTS.md](AGENTS.md) for updates and [CONTRIBUTING.md](CONTRIBUTING.md)
for build instructions.

## Standalone scope

On 2026-12-13 maki49 removed the external driver, SCF workflow, standalone
eigensolvers and their private dependencies. The original interfaces remain
in the import history. The integral library retains the Cell and STRU/XYZ
helpers and the UPF reader. ModuleBase shares the native NAO library with
the integral modules. The [standalone base target](cmake/IntegralBase.cmake)
omits SCF mixing, optimizers, solver parallel setup and output utilities.
The snapshot keeps the upstream base build file for comparison during syncs.

## Upstream license records

The [root license](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/LICENSE)
is GNU LGPL version 3. This project distributes the library and its
modifications under LGPLv3. The full [LGPL](LICENSE) and the [GPL version 3
that it incorporates](COPYING) accompany the source and wheels. The software
comes without warranty to the extent permitted by applicable law.

The original [package metadata](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/python/pyabacus/pyproject.toml#L19)
contains an MIT classifier. The binding subdirectory at that revision has no
separate license file. Its [README license paragraph](https://github.com/deepmodeling/abacus-develop/blob/09b6f95e2959bac057b56d43041ad04c9c43ed04/python/pyabacus/README.md#license)
describes pybind11. We record the original classifier and include the
[standard MIT text](LICENSES/MIT.txt) for reference. This record preserves
any separate grants by the original rightsholders. It does not grant MIT
terms for ABACUS as a whole.

[Third-party notices](THIRD_PARTY_NOTICES.md) identify separately licensed
code, dependencies and data. All rights in those components remain with
their respective holders.
