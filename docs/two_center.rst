Two-center integrals
====================

.. py:module:: pyabacus.ModuleNAO

Use ``pyabacus.ModuleNAO`` to tabulate a pair of radial collections once
and evaluate integrals at many displacements. ``"S"`` computes overlap and
``"T"`` computes kinetic energy in Ry. Displacements point from bra to ket.
Gradients differentiate with respect to the ket centre at fixed bra.

Si orbital and UPF projectors
-----------------------------

.. literalinclude:: ../README.md
   :language: python
   :start-at: from pyabacus.ModuleNAO import RadialCollection, TwoCenterIntegrator
   :end-before: ```

The first four zeros select the first Si s orbital by species, angular
momentum, radial index and magnetic quantum number. The fifth zero selects
the ket species. Each result follows :attr:`ProjectorInfo.snap_channels`.

Radial collections
------------------

.. autoclass:: RadialCollection
   :members:
   :undoc-members:
   :special-members: __call__

.. autoclass:: ProjectorInfo
   :members:
   :undoc-members:

Tabulation and evaluation
-------------------------

.. autoclass:: TwoCenterIntegrator
   :members:

Individual radial functions
---------------------------

.. autoclass:: NumericalRadial
   :members:
   :undoc-members:

Angular products
----------------

.. autofunction:: real_gaunt
