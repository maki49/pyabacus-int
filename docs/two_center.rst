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
relative moment. Set :math:`\boldsymbol\tau_a` with ``bra_center``
to include the origin correction :math:`\boldsymbol\tau_a S` directly
in the output.

For a plane wave, pass ``plane_wave=(magnitude, lmax)``. The radial
products use spherical Bessel functions up to the specified order.
:meth:`TwoCenterIntegrator.plane_wave_batch` combines them with real
spherical harmonics and Gaunt coefficients for the requested direction.
One table covers all directions of a given magnitude in inverse Bohr.
Use the full wavevector, including reciprocal lattice translations.
The sum of the bra, ket and plane-wave angular cutoffs must be at most
19 for a nonzero magnitude. Converge both radial grids and the angular
cutoff for the largest wavevector of interest.

The default origin is the bra centre. Set ``bra_center`` to include
the phase :math:`e^{i\boldsymbol\kappa\cdot\boldsymbol\tau_a}` in the
integral :math:`I` and its ket-centre derivative.
:meth:`TwoCenterIntegrator.plane_wave_momentum_batch` returns

.. math::

   \mathbf P = i\nabla_{\boldsymbol\tau_b} I + \tfrac12\boldsymbol\kappa I.

Supply ``polarization`` to compute :math:`\mathbf e\cdot\mathbf P`
directly. The kernel uses the supplied vector without conjugation.

For periodic systems, :meth:`TwoCenterIntegrator.plane_wave_bloch_batch`
takes Cartesian lattice translations :math:`\mathbf T` for one ordered
atom pair and Cartesian wavevectors in inverse Bohr. For each image,
let :math:`V_{\mathbf T}` be the scalar integral or projected momentum
including the phase at the bra centre. Add the returned blocks at the
two indicated positions in the cell-phase Bloch matrix.

.. math::

   F_{ab}(\mathbf k) &= \tfrac12\sum_{\mathbf T}
                 e^{i\mathbf k\cdot\mathbf T} V_{\mathbf T}, \\
   B_{ba}(\mathbf k) &= \tfrac{\eta}{2}\sum_{\mathbf T}
                 e^{-i(\mathbf k+\boldsymbol\kappa)\cdot\mathbf T} V_{\mathbf T}^{\mathsf T}.

The transpose has sign :math:`\eta=+1` for density and :math:`\eta=-1`
for momentum. Loop over all ordered pairs. Both blocks contribute even
when the two atom indices coincide. This averages the two expansion
centres at finite cutoff. The caller selects images, assigns pairs to
MPI ranks and sums the resulting partial matrices once.

Tabulation with ``comm`` distributes Bessel factors, weighted radial
transforms, real Gaunt coefficients and radial table rows across ranks
on each node. FFT workspaces are private to OpenMP workers. Direct
transforms use one Bessel cache per rank and parallelize over output
points. The weighted channels are temporary. Only the final radial,
spline and angular tables count towards ``shared_table_bytes``.
