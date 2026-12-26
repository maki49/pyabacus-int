Grid integrals
==============

.. py:module:: pyabacus.ModuleGint

``pyabacus.ModuleGint`` supports three matrix layouts. Use
:meth:`GridIntegrator.local_matrix` for a dense Γ matrix,
:meth:`GridIntegrator.local_blocks` for translated atom pairs or
:meth:`GridIntegrator.cal_gint_vl` for a flat array in
:attr:`GridIntegrator.block_layout` order.

Si overlap from a unit field
----------------------------

.. literalinclude:: ../README.md
   :language: python
   :start-at: from pyabacus.ModuleGint import GridIntegrator
   :end-before: ```

Grid and device selection
-------------------------

.. autofunction:: cuda_available

   Return whether this build can use CUDA on a visible device.
   Pass ``device="cuda"`` to the integrator to select it.

.. autoclass:: GridIntegrator
   :members:

Distributed matrices
--------------------

.. autoclass:: DistributedGridIntegrator
   :members:

Ionic potentials
----------------

.. autoclass:: LocalIonicPotential
   :members:

Orbital samples
---------------

:meth:`GridIntegrator.tiles` yields grid slices with one entry per
overlapping periodic image.

.. autoclass:: GridTile
   :members:

.. autoclass:: OrbitalImage
   :members:

Use the keyword `points` to select flat indices in the local mesh box.
Each tile slice indexes that selection in the supplied order. Image labels
are relative to the input coordinates, even outside the primitive cell.
:meth:`GridIntegrator.sample_bloch` contracts these samples with band
coefficients without keeping a dense AO grid.

Finite momentum transfer
------------------------

:meth:`GridIntegrator.cal_gint_rho_q` contracts oriented complex blocks.
:meth:`GridIntegrator.cal_gint_vl_q` and
:meth:`GridIntegrator.cal_gint_momentum_q` return the corresponding packed
operators. Supply the full Bloch field including the phase on the mesh.
Only the lattice-image phase is inserted by the kernels. These operations
run on CPU and return rank-local results.

:meth:`GridIntegrator.cal_gint_basis_density_q` differentiates both AO
centres at fixed ground-state density matrix. Each matrix contraction is
shared across selected atoms, Cartesian directions and transfers. Pass
a single transfer or a batch sized for the available output memory.
