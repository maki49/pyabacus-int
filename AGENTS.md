# Maintaining pyabacus-int

This repository builds NAO integral bindings from a selected ABACUS snapshot.
The distribution is `pyabacus-int` and the Python import is `pyabacus`.
Keep CPU two-center, CPU and CUDA Gint, and CPU localized RI working without
an ABACUS source checkout.
Avoid importing solver workflows to satisfy an integral dependency.

## Source layout and provenance

- `src/`, `cmake/` and the top-level build files are maintained here. The
  `upstream-bindings` branch preserves the original filtered history.
- `vendor/abacus/{source,cmake}` contains the selected native files. Entries
  in `tools/abacus-files.txt` use ABACUS paths. `LICENSE` and selected
  `tests/` data retain their original paths.
- `abacus.lock` pins the full commit of **deepmodeling/abacus-develop**.
  [UPSTREAM.md](UPSTREAM.md) records provenance and the original license
  declarations. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) covers
  component and data terms. Preserve authorship, file headers and all
  notices. See [docs/commit-map.tsv](docs/commit-map.tsv) for the initial
  history. Keep the original map and both import tags immutable.
- The original native changes can be exported for inspection or replay on
  the initial base with the following command. Subsequent updates derive
  local changes from the working files and the pinned upstream blobs.

```sh
git diff --binary abacus-09b6f95e2 integrals-c63e324a3 -- vendor/abacus > /tmp/pyabacus-native.patch
```

## Syncing a snapshot

1. Work on a clean branch. Use a local ABACUS Git checkout with both the
   pinned revision and the new target. Verify which remote points to
   `https://github.com/deepmodeling/abacus-develop`. The example uses
   `origin`. The script reads Git objects and leaves that checkout alone.

   ```sh
   ab="$HOME/abacus/abacus-develop"
   git -C "$ab" remote get-url origin
   git -C "$ab" fetch --no-tags origin develop
   old=$(cat abacus.lock)
   new=$(git -C "$ab" rev-parse 'origin/develop^{commit}')
   git -C "$ab" diff --stat "$old" "$new" -- python/pyabacus LICENSE
   python3 tools/sync_abacus.py "$ab" "$new"
   ```

2. Inspect the preview. Review upstream binding changes separately and port
   applicable changes into `src/` or the top-level build. Keep the package
   name, local paths and public API. Check for changed defaults and new
   overloads even when old calls compile. For example, the original
   `LRI_CV` overload still compiled after the Spencer optimization but
   needed an explicit kernel support radius to enable it.

3. Apply the same resolved SHA. The tool copies new upstream content
   into unmodified files, performs a three-way merge for locally modified
   files, preserves local additions and updates `abacus.lock` last. It
   reports conflicts, missing paths and upstream deletions before writing
   any updates.

   ```sh
   python3 tools/sync_abacus.py "$ab" "$new" --apply
   git diff --stat
   git diff --check
   ```

   For a conflict, save the local file, compare `git -C "$ab" show "$old:$path"`
   and `git -C "$ab" show "$new:$path"`, then use the new upstream file
   at the destination for the sync. Restore the required local changes
   from the saved copy and test them. Handle renames and removals explicitly.
   For added dependencies copy the exact file from the pinned commit and add
   its upstream path to the sorted manifest. Check CMake source lists, quoted
   headers and CUDA-only includes. Keep test data and its notices together.
   A CPU dependency list alone misses the CUDA kernels.

   Compare upstream changes to `source/source_base/CMakeLists.txt` with
   [cmake/IntegralBase.cmake](cmake/IntegralBase.cmake). The standalone
   build uses the latter for its base sources. Keep the vendored list
   unchanged for reference. Add or remove native dependencies in the local
   list and `tools/abacus-files.txt` together.

4. Review licenses on every update, including changed third-party headers,
   data and header-only dependencies. Record the date, upstream SHA, local
   adaptations and verified configurations in `UPSTREAM.md`. Keep the
   original import history. Update the notices, bundled texts and project
   metadata together if licensing changes. Review upstream release workflows
   separately before enabling them here.

## Verification and commits

- Follow [CONTRIBUTING.md](CONTRIBUTING.md). Use a fresh build directory for
  each configuration and install the wheel in an isolated environment. Run
  the serial tests with one OpenMP thread, then the four-rank MPI tests
  with two threads per rank. Verify a default build and an RI-enabled build.
- Build with RI and CUDA together on a GPU allocation, assert
  `cuda_available()`, run the full suite, and repeat the distributed test
  with `PYABACUS_TEST_GRID_DEVICE=cuda`. Report any unavailable checks or
  unexpected skips. Keep numerical reference values unless a demonstrated
  behavior change justifies updating them.
- Run `python3 -m unittest discover -s tools` for the sync helper. Build a
  source distribution and a wheel from it. Confirm that the archive
  includes the manifest, native files and licenses, and the wheel includes
  the matching notices and both GNU license texts.
- Commit the snapshot, pin and provenance together. Keep any substantial
  binding work in focused, tested commits. No full ABACUS import or history
  rewrite is needed for routine updates.
