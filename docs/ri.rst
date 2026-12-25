Localized RI integrals
======================

.. py:module:: pyabacus.ModuleRI

Enable ``PYABACUS_RI`` to use ``pyabacus.ModuleRI``. The localized
resolution of the identity (RI) fit runs on the CPU with either the HF
Coulomb kernel or the HSE short-range kernel.

HSE interaction for a hydrogen pair
-----------------------------------

.. literalinclude:: ../README.md
   :language: python
   :start-at: from pyabacus.ModuleRI import generate_ri_integrals
   :end-before: ```

For the same pair, ``dV[0][0, 1, (0, 0, 0)]`` gives the derivative
of ``metric`` along the x direction with respect to the second centre.

One geometry
------------

.. autofunction:: generate_ri_integrals

Repeated ionic steps
--------------------

.. autoclass:: RIIntegrator
   :members:

Sharing tables with MPI
-----------------------

Using the hydrogen inputs above, build one set of radial tables per node
and distribute the output blocks by their first atom.

.. literalinclude:: integrals.md
   :language: python
   :start-at: from mpi4py.MPI import COMM_WORLD as comm
   :end-before: ```
