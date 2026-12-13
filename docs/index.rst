pyabacus-int API reference
==========================

Use the ``pyabacus`` package to evaluate integrals over numerical atomic
orbitals with the native ABACUS kernels. The examples run from the
`repository root <https://github.com/maki49/pyabacus-int>`_ with the
orbitals and pseudopotentials in ``tests/PP_ORB``.

.. toctree::
   :hidden:

   two_center
   grid
   ri
   helpers

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Calculation
     - Where to start
   * - :doc:`two_center`
     - Load orbitals or projectors into :class:`~pyabacus.ModuleNAO.RadialCollection`.
       Tabulate overlaps and kinetic energies with :class:`~pyabacus.ModuleNAO.TwoCenterIntegrator`.
   * - :doc:`grid`
     - Project a field or contract a density matrix with
       :class:`~pyabacus.ModuleGint.GridIntegrator`. Use
       :class:`~pyabacus.ModuleGint.DistributedGridIntegrator` with MPI.
   * - :doc:`ri`
     - Fit HF or HSE blocks with :func:`~pyabacus.ModuleRI.generate_ri_integrals`.
       Reuse radial tables with :class:`~pyabacus.ModuleRI.RIIntegrator`.
   * - :doc:`helpers`
     - Read structures with :class:`pyabacus.Cell` and use the radial math helpers.

Conventions
-----------

Integral methods take Cartesian positions and row lattice vectors in bohr.
Atom and species indices start at zero. A real-space block keyed by
``(i, j, R)`` connects atom ``i`` in the home cell to atom ``j`` translated
by the integer lattice vector ``R``.

The default build provides two-center and CPU grid integrals. Enable
``PYABACUS_RI`` for localized RI or ``PYABACUS_GINT_CUDA`` for CUDA grid kernels.
See the `build instructions <https://github.com/maki49/pyabacus-int/blob/main/CONTRIBUTING.md>`_
and `advanced examples <https://github.com/maki49/pyabacus-int/blob/main/docs/integrals.md>`_.

:ref:`genindex` · :ref:`modindex` · `Source and credits <https://github.com/maki49/pyabacus-int/blob/main/UPSTREAM.md>`_
