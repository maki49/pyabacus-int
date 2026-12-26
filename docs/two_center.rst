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

Position and plane waves
------------------------

Use an overlap table with a uniform real-space bra grid and its momentum
grid. Pass ``with_first_moment=True`` to :meth:`TwoCenterIntegrator.tabulate`
to prepare the radial products with the distance from the bra centre.
:meth:`TwoCenterIntegrator.first_moment_batch` returns overlap and the
relative moment. Add the bra position times the overlap to obtain the
moment in a common coordinate system.

For a plane wave, pass ``plane_wave=(magnitude, lmax)``. The radial
products use spherical Bessel functions up to the specified order.
:meth:`TwoCenterIntegrator.plane_wave_batch` combines them with real
spherical harmonics and Gaunt coefficients for the requested direction.
One table covers all directions of a given magnitude in inverse Bohr.
Use the full wavevector, including reciprocal lattice translations.
The sum of the bra, ket and plane-wave angular cutoffs must be at most
19 for a nonzero magnitude. Converge both radial grids and the angular
cutoff for the largest wavevector of interest.

The returned integral uses the bra centre as origin. To restore an
absolute origin, multiply the integral and its ket-centre derivative
by the plane wave at the bra centre. At finite cutoff the answer
depends on the expansion centre. A caller summing ordered pairs can
average each scalar block with the transpose of its reversed block in
the same coordinate system. For symmetrized momentum use the negative
transpose instead.
