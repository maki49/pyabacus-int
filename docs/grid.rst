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
