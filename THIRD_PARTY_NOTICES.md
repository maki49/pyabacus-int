# Third-party notices

The ABACUS and pyabacus sources are credited in [UPSTREAM.md](UPSTREAM.md).
The following notices apply to their respective components.

## Native sources and headers

- `source/source_base/module_external/blacs_connector.h` in the ABACUS
  snapshot carries a [BSD-style notice](LICENSES/blacs_connector.txt).
  Copyright (c) 2016, Yu Shen. All rights reserved.
- The snapshot includes the header and attribution from
  `source/source_base/libm`. ABACUS acknowledges glibc 2.36 and supplies
  [LGPL version 2.1](LICENSES/LGPL-2.1.txt) in that directory.
- The batched GPU kernels in `source/source_hamilt/module_gint/kernel`
  acknowledge [MAGMA](https://icl.utk.edu/magma/). See the comments in
  `gemm_tn_vbatch.cuh` and the [MAGMA notice](LICENSES/MAGMA.txt).
- `source/source_base/opt_dcsrch.cpp` credits the translation of
  [SciPy's MINPACK-2 line search](https://github.com/scipy/scipy/tree/v1.9.0/scipy/optimize/minpack2).
  See the [SciPy notice](LICENSES/SciPy.txt) and the original authors
  credited in the source.

## Build dependencies

- [pybind11](https://github.com/pybind/pybind11) is copyright (c) 2016
  Wenzel Jakob. See the [full license](LICENSES/pybind11.txt).
- The optional RI module uses [LibRI](https://github.com/abacusmodeling/LibRI)
  and [LibComm](https://github.com/abacusmodeling/LibComm), both distributed
  under [LGPLv3](LICENSE) with [GPLv3](COPYING). Their header implementations
  may be compiled into the extensions. It also uses
  [cereal](https://github.com/USCiLab/cereal), copyright (c) 2013–2022,
  Randolph Voorhies and Shane Grant, under its [BSD license](LICENSES/cereal.txt).
- Python, NumPy, the MPI implementation, OpenMP runtime, numerical libraries
  and CUDA toolkit are supplied by the build or execution environment.
  Their terms apply independently. Check the actual linked and bundled
  libraries before redistributing a binary, especially after wheel repair.

## Examples and tests

Source fixtures come from [ABACUS tests](https://github.com/deepmodeling/abacus-develop/tree/09b6f95e2959bac057b56d43041ad04c9c43ed04/tests).
Their original notices are preserved. The following SG15 pseudopotentials
are included unchanged under [Creative Commons Attribution-ShareAlike 4.0
International](https://creativecommons.org/licenses/by-sa/4.0/)
([license text](LICENSES/CC-BY-SA-4.0.txt)).

- `H_ONCV_PBE-1.0.upf`, `O_ONCV_PBE-1.0.upf`, `Si_ONCV_PBE-1.0.upf`
  and `Si_ONCV_PBE_FR-1.1.upf` are copyright 2015 The Regents of the
  University of California. Further modifications to the fully relativistic
  Si file are copyright 2016 Peter Scherpelz.
- The files credit [D. R. Hamann](https://doi.org/10.1103/PhysRevB.88.085117),
  [M. Schlipf and F. Gygi](https://doi.org/10.1016/j.cpc.2015.05.011)
  and, for the relativistic data,
  [P. Scherpelz and colleagues](https://doi.org/10.1021/acs.jctc.6b00114).

The `Si.pz-n-nc.UPF` header credits TM and the atomic code by A. Dal Corso.
The numerical orbitals and STRU fixture retain their original ABACUS
contents. The example and test matrices
[PARSEC/Si2](https://sparse.tamu.edu/PARSEC/Si2) and
[PARSEC/Na5](https://sparse.tamu.edu/PARSEC/Na5) in pyabacus credit
Y. Zhou, Y. Saad, M. Tiago and J. Chelikowsky (2005), edited by T. Davis
for the SuiteSparse Matrix Collection. These data are used for tests and examples
and are excluded from the Python wheel. Their presence in the source tree
does not assign them the SG15 license.
