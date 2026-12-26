"""
pyabacus.ModuleNAO
==================
Module for Numerical Atomic Orbitals (NAO) in ABACUS
"""

from operator import index

import numpy as np
from numpy.typing import NDArray
from pyabacus._geometry import real_array
from pyabacus._sharing import shared_inputs
from . import _weighted
from ._projectors import read_projectors, ProjectorInfo
from pyabacus.ModuleBase import SphericalBesselTransformer
from typing import overload, List, Tuple

from ._nao_pack import RadialCollection as _RadialCollection, TwoCenterIntegrator as _TwoCenterIntegrator, NumericalRadial as _NumericalRadial

class RadialCollection(_RadialCollection):
    """Radial functions for all species in one orbital or projector basis.

    Load orbitals with ``build`` or Kleinman–Bylander projectors with
    ``build_projectors``. Use separate collections for the two bases.
    """

    def __init__(self) -> None:
        super().__init__()
    
    def build(
        self, 
        nfile: int, 
        file_list: List[str], 
        ftype: str = '\0'
    ) -> None:
        """
        Load one file per species in ``file_list`` order.
        Use ``ftype="o"`` for ABACUS orbital files.
        """
        self._moment_basis = None
        super().build(nfile, file_list, ftype)

    def orbital_indices(self, itype):
        """Return (type, l, zeta, m) rows in native AO or projector snap order."""
        itype = index(itype)
        if not 0 <= itype < self.ntype:
            raise ValueError("species index outside the radial collection")
        labels = [(itype, l, zeta, (mm+1)//2 if mm % 2 else -(mm//2))
                  for l in range(self.lmax(itype)+1)
                  for zeta in range(self.nzeta(itype, l))
                  for mm in range(2*l+1)]
        return np.asarray(labels, dtype=np.intc).reshape(-1, 4)

    def build_projectors(self, paths):
        """Build beta radials from scalar norm-conserving UPF 2 XML files.

        File order sets the species index. Returns one ProjectorInfo per
        species. The radials keep ABACUS's r*beta convention (pr=1); use
        this collection as the ket in tabulate(orbitals, projectors, 'S', ...).
        """
        decoded = [read_projectors(path) for path in paths]
        if not decoded:
            raise ValueError("at least one projector file is required")
        radial_data, metadata = zip(*decoded)
        self._moment_basis = None
        self._build_projector_radials(radial_data)
        return list(metadata)
    
    def set_transformer(
        self, 
        sbt: SphericalBesselTransformer, 
        update: int = 0
    ) -> None:
        """
        Share a spherical Bessel transformer across the collection.
        """
        self._moment_basis = None
        super().set_transformer(sbt, update)
    
    def set_uniform_grid(
        self, 
        for_r_space: bool, 
        ngrid: int, 
        cutoff: float, 
        mode: str = 'i', 
        enable_fft: bool = False
    ) -> None:
        """
        Set a uniform grid from zero to ``cutoff`` for the whole collection.

        Use ``for_r_space=True`` for a real-space grid. Mode ``"i"``
        interpolates existing samples. Set ``enable_fft=True`` to also
        prepare the matching grid and values in the other space.
        """
        self._moment_basis = None
        super().set_uniform_grid(for_r_space, ngrid, cutoff, mode, enable_fft)
    
    def set_grid(
        self, 
        for_r_space: bool, 
        ngrid: int, 
        grid: NDArray[np.float64], 
        mode: str = 'i'
    ) -> None:
        """
        Sets a common grid for all RadialSet objects
        """
        self._moment_basis = None
        super().set_grid(for_r_space, ngrid, grid, mode)
    
    def __call__(
        self, 
        itype: int, 
        l: int, 
        izeta: int
    ) -> 'NumericalRadial': 
        """Select one radial function by species, angular momentum and radial index."""
        return super().__call__(itype, l, izeta)
        
    def symbol(self, itype: int) -> str: 
        return super().symbol(itype)
    
    @property
    def ntype(self) -> int: 
        return super().ntype
    
    @overload
    def lmax(self) -> int: ...
    @overload
    def lmax(self, itype: int) -> int: ...

    def lmax(self, *args, **kwargs): 
        return super().lmax(*args, **kwargs)

    @overload
    def rcut_max(self) -> float: ...
    @overload
    def rcut_max(self, itype: int) -> float: ...

    def rcut_max(self, *args, **kwargs): 
        return super().rcut_max(*args, **kwargs)
    
    def nzeta(self, itype: int, l: int) -> int: 
        return super().nzeta(itype, l)
    
    @overload
    def nzeta_max(self, itype: int) -> int: ...
    @overload
    def nzeta_max(self) -> int: ...
    
    def nzeta_max(self, *args, **kwargs): 
        return super().nzeta_max(*args, **kwargs)
    
    @overload
    def nchi(self, itype: int) -> int: ...
    @overload
    def nchi(self) -> int: ...
    
    def nchi(self, *args, **kwargs):
        return super().nchi(*args, **kwargs)
    

def _radial_signature(basis):
    """Include values as well as labels. Equal table shapes do not imply equal integrals."""
    from hashlib import sha256

    digest = sha256()
    for it in range(basis.ntype):
        for l in range(basis.lmax(it)+1):
            for zeta in range(basis.nzeta(it, l)):
                f = basis(it, l, zeta)
                if f.nk < 2:
                    raise ValueError("radial functions need a reciprocal grid")
                digest.update(np.array([it, l, zeta, f.nr, f.nk, f.pr, f.pk, f.is_fft_compliant], np.int64))
                for data in (f.rgrid, f.rvalue, f.kgrid, f.kvalue):
                    digest.update(data)
    return basis.ntype, digest.digest()


class TwoCenterIntegrator(_TwoCenterIntegrator):
    """Tabulate two-center integrals between two radial collections.

    The native kernel combines radial tables with real Gaunt coefficients.
    Each call evaluates an overlap or kinetic integral between a bra at the
    origin and a ket displaced by the supplied vector.
    """

    def __init__(self) -> None:
        super().__init__()
    
    @property
    def shared_table_bytes(self):
        """Node-shared radial values and spline derivatives, including weighted tables."""
        return self._shared_bytes + sum(t.shared_table_bytes for t in self._weighted_tables())

    def _weighted_tables(self):
        if getattr(self, "_moment", None) is not None:
            yield self._moment[0]
        if getattr(self, "_wave", None) and self._wave[0]:
            yield self._wave[1]

    def close(self):
        """Release radial tables. Shared tables must be closed collectively."""
        for table in self._weighted_tables():
            table.close()
        self._moment = self._wave = None
        self._close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def tabulate(
        self, 
        bra: 'RadialCollection', 
        ket: 'RadialCollection', 
        op: str, 
        nr: int, 
        cutoff: float,
        *,
        with_first_moment: bool = False,
        plane_wave=None,
        comm=None,
    ) -> None:
        """
        Prepare radial tables for the bra and ket collections.

        Use ``op="S"`` for overlap or ``op="T"`` for kinetic energy in Ry.
        The table spans ``nr`` points from zero to ``cutoff`` in bohr.
        For overlap, set with_first_moment=True to also tabulate Cartesian
        first moments relative to the bra centre on the same grids.
        For Rayleigh integrals supply plane_wave=(magnitude, lmax) with
        magnitude in inverse Bohr and a nonnegative angular cutoff.

        With an mpi4py intracommunicator, tabulation and close() are collective.
        Use identical bases and options on all participating ranks. Each node
        builds one copy of the radial values and derivatives. Lookups stay local.
        Omit comm for private storage. Use a context manager or close all
        shared tables in the same order before finalizing MPI.
        """
        if comm is not None:
            def prepare():
                if op not in ("S", "T", "I", "U") or index(nr) < 3 or not np.isfinite(cutoff) or cutoff <= 0:
                    raise ValueError("invalid two-center operator or mesh")
                wave = None if plane_wave is None else (float(plane_wave[0]), index(plane_wave[1]))
                return op, index(nr), float(cutoff), bool(with_first_moment), wave

            def fingerprint(settings):
                left = _radial_signature(bra)
                return settings, left, left if ket is bra else _radial_signature(ket)

            _, nr, cutoff, with_first_moment, plane_wave = shared_inputs(comm, "two-center", prepare, fingerprint)
            if comm.size == 1:
                comm = None
        self.close()
        if plane_wave is not None:
            magnitude, lmax = plane_wave
            magnitude, lmax = float(magnitude), index(lmax)
            if op != "S" or not np.isfinite(magnitude) or magnitude < 0 or lmax < 0:
                raise ValueError("plane waves require overlap, nonnegative magnitude and cutoff")
            if magnitude == 0.:
                self._wave = (0.,)
            else:
                if lmax+bra.lmax()+ket.lmax() > 19:
                    raise ValueError("combined angular momentum exceeds the native two-center range")
                weighted, maps = _weighted.wave_basis(bra, magnitude, lmax)
                channels = [weighted.orbital_indices(it) for it in range(bra.ntype)]
                table = TwoCenterIntegrator()
                table.tabulate(weighted, ket, "S", nr, cutoff, comm=comm)
                self._wave = (magnitude, table, channels, maps, lmax)
        if with_first_moment:
            if op != "S":
                raise ValueError("first moments require overlap tables")
            if getattr(bra, "_moment_basis", None) is None:
                bra._moment_basis = _weighted.moment_basis(bra)
            weighted, transforms = bra._moment_basis
            table = TwoCenterIntegrator()
            table.tabulate(weighted, ket, "S", nr, cutoff, comm=comm)
            self._moment = table, transforms
        super().tabulate(bra, ket, op, nr, cutoff, comm)

    def first_moment_batch(self, bra, ket, displacements):
        """Return overlap and <bra|r - bra centre|ket> in Bohr.

        As for calculate_batch, displacements are ket minus bra. The moment
        has shape (nR, nbra, nket, 3). The ket may be a KB projector.
        """
        if getattr(self, "_moment", None) is None:
            raise ValueError("tabulate with with_first_moment=True first")
        overlap, _ = self.calculate_batch(bra, ket, displacements)
        return overlap, _weighted.moments(*self._moment, bra, ket, displacements, overlap.shape)
    
    def plane_wave_batch(self, bra, ket, displacements, wavevector, *, cal_grad=False):
        """Return <bra|exp(i kappa.r)|ket> and optionally its ket-centre derivative.

        The bra centre is the origin. Use the full Cartesian wavevector in
        inverse Bohr with the magnitude used in tabulate. Multiplying both
        results by exp(i kappa.tau_bra) restores the cell origin. The
        symmetrized momentum is i times the derivative plus kappa/2 times
        the scalar integral. Output axes match calculate_batch.
        """
        if getattr(self, "_wave", None) is None:
            raise ValueError("tabulate with plane_wave=(magnitude, lmax) first")
        wave = real_array(wavevector, "wavevector")
        if wave.shape != (3,) or not np.isclose(np.linalg.norm(wave), self._wave[0], atol=0., rtol=1.e-12):
            raise ValueError("wavevector must have the tabulated magnitude")
        if self._wave[0] == 0:
            s, g = self.calculate_batch(bra, ket, displacements, cal_grad=cal_grad)
            return s.astype(complex), None if g is None else g.astype(complex)
        bra, ket = np.asarray(bra), np.asarray(ket)
        dr = real_array(displacements, "displacements")
        if any(x.ndim != 2 or x.shape[1] != 4 or x.dtype.kind not in "iu" for x in (bra, ket)):
            raise ValueError("expected integer orbital labels with four columns")
        if dr.ndim != 2 or dr.shape[1] != 3:
            raise ValueError("expected (nR, 3) displacements")
        return _weighted.wave_integrals(*self._wave[1:], bra, ket, dr, wave, cal_grad)

    def calculate_batch(self, bra, ket, displacements, *, cal_grad=False, pairwise=False):
        """Evaluate tabulated integrals for a rank-local batch in native OpenMP.

        bra and ket hold integer (type, l, zeta, m) rows. Displacements are
        R_ket - R_bra in bohr, shape (nR, 3). By default the returned values
        have shape (nR, nbra, nket). With pairwise=True, row i in each input
        describes one integral and values have shape (nR,). The second return
        value is None or the Cartesian gradients with a trailing axis of 3.
        Pass ket_collection.orbital_indices(type) to compute all projectors
        in their native snap order. Empty local selections are supported.
        """
        def labels(rows):
            rows = np.asarray(rows)
            if rows.dtype.kind not in "iu":
                raise ValueError("orbital labels must be integers")
            if not np.can_cast(rows.dtype, np.intc, casting="safe") and rows.size:
                limits = np.iinfo(np.intc)
                if rows.min() < limits.min or rows.max() > limits.max:
                    raise ValueError("orbital label outside native integer range")
            return np.ascontiguousarray(rows, dtype=np.intc)

        return self._calculate_batch(labels(bra), labels(ket), displacements, cal_grad, pairwise)

    def calculate(
        self, 
        itype1: int, 
        l1: int, 
        izeta1: int, 
        m1: int, 
        itype2: int, 
        l2: int, 
        izeta2: int, 
        m2: int, 
        pvR: NDArray[np.float64], 
        cal_grad: bool = False
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Evaluate a single orbital pair using the tabulated operator.

        The integral is over the bra at the origin and the ket translated
        by ``pvR``. Its gradient acts on the ket centre.

        Parameters
        ----------
        itype1 : int
            Element index of orbital 1.
        l1 : int
            Angular momentum of orbital 1.
        izeta1 : int
            Zeta number of orbital 1.
        m1 : int
            Magnetic quantum number of orbital 1.
        itype2 : int
            Element index of orbital 2.
        l2 : int
            Angular momentum of orbital 2.
        izeta2 : int
            Zeta number of orbital 2.
        m2 : int
            Magnetic quantum number of orbital 2.
        pvR : array_like
            Cartesian ket position minus bra position in bohr, shape ``(3,)``.
        cal_grad : bool
            Set to true to compute the gradient.
        
        Returns
        -------
        out_array : numpy.ndarray
            A one-element array containing the integral.
        grad_out_array : numpy.ndarray
            Three Cartesian derivatives, or an empty array if ``cal_grad=False``.
        """
        return super().calculate(itype1, l1, izeta1, m1, itype2, l2, izeta2, m2, pvR, cal_grad)
    
    def snap(
        self, 
        itype1: int, 
        l1: int, 
        izeta1: int, 
        m1: int, 
        itype2: int, 
        pvR: NDArray[np.float64], 
        deriv: bool
    ) -> List[List[float]]:
        """
        Evaluate one bra orbital against all ket orbitals of species ``itype2``.

        The first row contains the integrals in ``orbital_indices`` order.
        With ``deriv=True`` the next three rows contain the Cartesian
        derivatives with respect to the displacement ``pvR`` in bohr.
        """
        return super().snap(itype1, l1, izeta1, m1, itype2, pvR, deriv)

class NumericalRadial(_NumericalRadial):
    """One radial function with angular momentum ``l``.

    Initialize either real-space or reciprocal-space samples with ``build``.
    Use ``set_grid`` or ``set_uniform_grid`` to represent the same function
    in the other space via a spherical Bessel transform.
    """

    def __init__(self) -> None:
        super().__init__()
    
    def build(
        self, 
        l: int, 
        for_r_space: bool, 
        ngrid: int, 
        grid: NDArray[np.float64], 
        value: NDArray[np.float64], 
        p: int = 0, 
        izeta: int = 0, 
        symbol: str = "", 
        itype: int = 0, 
        init_sbt: bool = True
    ) -> None:
        """
        Initializes the object by providing the grid & values in one space.

        Parameters
        ----------
        l : int
            Angular momentum.
        for_r_space : bool
            Specifies whether the input corresponds to r or k space.
        ngrid : int
            Number of grid points.
        grid : array_like
            Nonnegative, strictly increasing grid points.
        value : array_like
            Values on the grid.
        p : int
            Input samples represent ``x**p * f(x)`` for ``x = r`` or ``x = k``.
        izeta : int
            Multiplicity index of radial functions of the same itype and l.
        symbol : str
            Chemical symbol.
        itype : int
            Index for the element in calculation.
        init_sbt : bool
            Kept for compatibility. The current native implementation
            leaves the transformer unchanged.
        """
        super().build(l, for_r_space, ngrid, grid, value, p, izeta, symbol, itype, init_sbt)
    
    def set_transformer(
        self, 
        sbt: SphericalBesselTransformer, 
        update: int = 0
    ) -> None:
        """
        Sets a SphericalBesselTransformer.

        By default, the class uses an internal SphericalBesselTransformer, but one can optionally use a shared one. This could be beneficial when there are a lot of NumericalRadial objects whose grids have the same size.

        Parameters
        ----------
        sbt : SphericalBesselTransformer
            An external transformer.
        update : int
            Use 0 to keep existing values, 1 for a forward transform
            (r to k), or -1 for a backward transform (k to r).
        """
        super().set_transformer(sbt, update)
    
    def set_grid(
        self, 
        for_r_space: bool, 
        ngrid: int, 
        grid: NDArray[np.float64], 
        mode: str = 'i'
    ) -> None:
        """
        Sets up a grid.

        This function can be used to set up the grid which is absent in "build" (in which case values on the new grid are automatically computed by a spherical Bessel transform) or interpolate on an existing grid to a new grid.

        Parameters
        ----------
        for_r_space : bool
            Specifies whether to set grid for the r or k space.
        ngrid : int
            Number of grid points.
        grid : array_like
            Nonnegative, strictly increasing grid points.
        mode : str
            Mode ``'i'`` interpolates and zero-pads the existing grid in
            this space. Mode ``'t'`` transforms values from the other space.
            The chosen source grid must already exist.
        """
        super().set_grid(for_r_space, ngrid, grid, mode)
    
    def set_uniform_grid(
        self, 
        for_r_space: bool, 
        ngrid: int, 
        cutoff: float, 
        mode: str = 'i', 
        enable_fft: bool = False
    ) -> None:
        """
        Sets up a uniform grid.

        The point at index ``i`` is ``i * cutoff / (ngrid - 1)``.

        Parameters
        ----------
        for_r_space : bool
            Specifies whether to set grid for the r or k space.
        ngrid : int
            Number of grid points.
        cutoff : float
            The maximum value of the grid, which determines the grid spacing.
        enable_fft : bool
            If true, this function will not only set up the grid & values in the designated space, but also sets the grid in the other space such that the r & k grids are FFT-compliant (and updates values via a FFT-based spherical Bessel transform).
        mode : str
            Specifies how values are updated, could be 'i' or 't'.
        """
        super().set_uniform_grid(for_r_space, ngrid, cutoff, mode, enable_fft)
    
    def set_value(
        self, 
        for_r_space: bool, 
        value: NDArray[np.float64], 
        p: int
    ) -> None:
        """
        Updates values on an existing grid.

        The other space is updated automatically if its grid exists.

        Warning
        -------
        Supply a contiguous array with exactly ``nr`` real-space or ``nk``
        reciprocal-space samples. The native method reads that many values
        without checking the input length.
        """
        super().set_value(for_r_space, value, p)
    
    def wipe(
        self, 
        r_space: bool = True, 
        k_space: bool = True
    ) -> None: 
        super().wipe(r_space, k_space)
        
    def normalize(self, for_r_space: bool = True) -> None: 
        """
        Normalizes the radial function.

        Simpson quadrature normalizes the integral of ``x**2 * f(x)**2`` to
        one, where ``x`` is r or k. A spherical Bessel transform updates the
        other space if its grid exists.
        """
        super().normalize(for_r_space)
    
    @property
    def symbol(self) -> str: 
        return super().symbol
    @property
    def itype(self) -> int: 
        return super().itype
    @property
    def izeta(self) -> int: 
        return super().izeta
    @property
    def l(self) -> int: 
        return super().l
    @property
    def nr(self) -> int: 
        return super().nr
    @property
    def nk(self) -> int: 
        return super().nk
    @property
    def rcut(self) -> float: 
        return super().rcut
    @property
    def kcut(self) -> float: 
        return super().kcut
    @property
    def rmax(self) -> float: 
        return super().rmax
    @property
    def kmax(self) -> float: 
        return super().kmax
    @property
    def pr(self) -> float: 
        return super().pr
    @property
    def pk(self) -> float: 
        return super().pk
    @property
    def sbt(self) -> SphericalBesselTransformer: 
        return super().sbt
    @property
    def rgrid(self) -> NDArray[np.float64]: 
        return super().rgrid
    @property
    def kgrid(self) -> NDArray[np.float64]: 
        return super().kgrid
    @property
    def rvalue(self) -> NDArray[np.float64]: 
        return super().rvalue
    @property
    def kvalue(self) -> NDArray[np.float64]: 
        return super().kvalue
    @property
    def is_fft_compliant(self) -> bool: 
        return super().is_fft_compliant


    
    
        
    
        
    