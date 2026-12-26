# Building pyabacus-int

Use a fresh Python environment. This distribution installs the `pyabacus`
import package and shares that name with the upstream distribution. Keep the
two distributions in separate environments. No ABACUS executable or source
checkout is needed for the three integral modules.

## CPU build

Use CMake 3.18 or newer, a C++ compiler, OpenMP and a numerical backend.
The tested Linux configuration uses GCC, Intel MPI and oneMKL. Source the
oneAPI environment before configuring so that `MKLROOT` is defined. Without
MKL the build searches for FFTW3, LAPACK and ScaLAPACK. Python build
isolation installs scikit-build-core and pybind11.

```sh
python -m pip install '.[test]'
OMP_NUM_THREADS=1 python -m pytest -q -rs
```

## Localized RI and CUDA

For all three integral modules, add MPI 3 or later, cereal with its CMake config and the
LibRI and LibComm headers. Pass the roots containing `include/RI` and
`include/Comm`. The ABACUS find modules can fetch these two libraries when
their paths are omitted. Set `CMAKE_PREFIX_PATH` for a nonstandard cereal
installation. The RI configuration needs a C++14-capable compiler.
For shared two-center or RI tables, use mpi4py with the same MPI implementation
as the wheel. The RI build enables sharing for both modules. Use
`-Ccmake.define.PYABACUS_MPI=ON` to enable two-center sharing alone. Private
fits and tables need no MPI initialization.

```sh
python -m pip install '.[test,mpi]' \
  -Ccmake.define.PYABACUS_RI=ON \
  -Ccmake.define.LIBRI_DIR="$HOME/LibRI" \
  -Ccmake.define.LIBCOMM_DIR="$HOME/LibComm"
```

Add `-Ccmake.define.PYABACUS_GINT_CUDA=ON` and
`-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86` to the same command for an
RTX 3090. Choose the architecture for the target device and use an NVCC
compatible host compiler. The CUDA and RI options are independent and both
default to off. CUDA accelerates Gint potential, density, kinetic density,
combined density and kinetic density, and local force calls. AO gradient
projection (`dvlocal`), two-center tabulation and RI fitting run on the CPU.

On systems with multiple MKL installations, use one consistent runtime for
NumPy and the extension. If import fails with an undefined MKL symbol, check
the loaded libraries in `/proc/self/maps` after importing NumPy. On Fisherd
the Anaconda environment loads a different MKL build before the extension.
For that environment we preloaded the matching oneAPI core, GNU threading and
GNU LP64 libraries before starting Python. The exact filenames depend on
the installed oneAPI release.

## Verification

Run from the repository root with the installed wheel. Set
`MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` for these tests. LibXC with
r2SCAN enables the optional external meta-GGA checks. The plotting
examples have additional dependencies listed in [the examples](docs/integrals.md).

```sh
python -c 'from pyabacus.ModuleRI import RIIntegrator'
OMP_NUM_THREADS=1 python -m pytest -q -rs
OMP_NUM_THREADS=2 mpiexec -n 4 python -m mpi4py -m pytest -q -rs \
  tests/test_distributed_gint.py tests/test_shared_nao.py tests/test_ri_integrals.py
```

For a CUDA build, run these commands on a GPU allocation. The serial suite
tests CPU and CUDA kernels when a device is visible. Also repeat the MPI test
with `PYABACUS_TEST_GRID_DEVICE=cuda`.

```sh
python -c 'from pyabacus.ModuleGint import cuda_available; assert cuda_available()'
PYABACUS_TEST_GRID_DEVICE=cuda OMP_NUM_THREADS=2 mpiexec -n 4 \
  python -m mpi4py -m pytest -q -rs tests/test_distributed_gint.py tests/test_shared_nao.py tests/test_ri_integrals.py
```

## API documentation

Build the [API reference](https://maki49.github.io/pyabacus-int/) with Python
3.13 and the CPU dependencies for localized RI. Sphinx imports the installed
package. Reinstall it after changing bindings or docstrings.

```sh
python -m pip install -r docs/requirements.txt . -Ccmake.define.PYABACUS_RI=ON
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q --markdown-docs README.md
python -m sphinx -n -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html
```

Open `docs/_build/html/index.html`. Keep each introductory example in
`README.md`. The three API pages include the corresponding code blocks
directly. If the first import changes, update the `:start-at:` marker in
the matching `.rst` file. The [workflow](.github/workflows/docs.yml)
checks pull requests and deploys successful builds of `main` to GitHub Pages.

## Distribution

Use `python -m build --sdist` and build the wheel from that source archive
with the same CMake options. Supply the matching source archive, build
instructions, dependency versions and any required corresponding sources
alongside each published wheel. Include the exact headers of the LibRI and
LibComm revisions compiled into RI binaries in the release sources. Retain
license texts and notices when repackaging. Review bundled dependencies,
data permissions and license compatibility for each build. See
[UPSTREAM.md](UPSTREAM.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
