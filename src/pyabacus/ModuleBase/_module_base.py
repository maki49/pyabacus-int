"""
pyabacus.ModuleBase
===================
Basic math functions and integrals.
"""

import numpy as np
from typing import overload
from numpy.typing import NDArray

from ._base_pack import Sphbes as _Sphbes, Integral as _Integral, SphericalBesselTransformer as _SphericalBesselTransformer

class Sphbes(_Sphbes):
    def __init__(self) -> None: 
        super().__init__()
        
    @overload
    def sphbesj(self, l: int, x: float) -> float: ...
    @overload
    def sphbesj(
        self,
        n: int, 
        r: NDArray[np.float64], 
        q: float,
        l: int, 
        jl: NDArray[np.float64]
    ) -> None: ...
    
    def sphbesj(self, *args, **kwargs): 
        return super().sphbesj(*args, **kwargs)
        
    @overload
    def dsphbesj(self, l: int, x: float) -> float: ...
    @overload
    def dsphbesj(
        self,
        n: int, 
        r: NDArray[np.float64], 
        q: float,
        l: int, 
        djl: NDArray[np.float64]
    ) -> None: ...
    
    def dsphbesj(self, *args, **kwargs):
        return super().dsphbesj(*args, **kwargs)
        
    @staticmethod
    def sphbes_zeros(l: int, n: int, zeros: NDArray[np.float64]) -> None: 
        _Sphbes.sphbes_zeros(l, n, zeros)

class Integral(_Integral):
    def __init__(self) -> None: 
        super().__init__()
        
    @overload
    def Simpson_Integral(
        self,
        mesh: int, 
        func: NDArray[np.float64], 
        rab: NDArray[np.float64], 
        asum: float
    ) -> float: ...
    @overload
    def Simpson_Integral(
        self,
        mesh: int, 
        func: NDArray[np.float64], 
        dr: float,
        asum: float
    ) -> float: ...
    
    def Simpson_Integral(self, *args, **kwargs): 
        return super().Simpson_Integral(*args, **kwargs)
    
    @staticmethod
    def Simpson_Integral_0toall(
        mesh: int, 
        func: NDArray[np.float64], 
        rab: NDArray[np.float64], 
        asum: NDArray[np.float64]
    ) -> None: 
        _Integral.Simpson_Integral_0toall(mesh, func, rab, asum)
        
    @staticmethod
    def Simpson_Integral_alltoinf(
        mesh: int, 
        func: NDArray[np.float64], 
        rab: NDArray[np.float64], 
        asum: NDArray[np.float64]
    ) -> None: 
        _Integral.Simpson_Integral_alltoinf(mesh, func, rab, asum)
        
    @overload
    def simpson(
        self,
        n: int,
        f: NDArray[np.float64],
        dx: float
    ) -> float: ...
    @overload
    def simpson(
        self,
        n: int,
        f: NDArray[np.float64],
        h: NDArray[np.float64],
    ) -> float: ...
    
    def simpson(self, *args, **kwargs):
        return super().simpson(*args, **kwargs)
    
    @overload
    def Gauss_Legendre_grid_and_weight(
        self,
        n: int,
        x: NDArray[np.float64],
        w: NDArray[np.float64],
    ) -> None: ...
    @overload
    def Gauss_Legendre_grid_and_weight(
        self,
        xmin: float,
        xmax: float,
        n: int,
        x: NDArray[np.float64],
        w: NDArray[np.float64],
    ) -> None: ...
    
    def Gauss_Legendre_grid_and_weight(self, *args, **kwargs):
        return super().Gauss_Legendre_grid_and_weight(*args, **kwargs)

class SphericalBesselTransformer(_SphericalBesselTransformer):
    """Optionally reuse the last spherical Bessel grid until clear() is called."""

    def __init__(self, cache_enabled: bool = False) -> None:
        super().__init__(cache_enabled)
