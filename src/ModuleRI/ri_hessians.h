#pragma once

#include "source_lcao/module_ri/lri_cv.h"

// Directed (ket minus bra) derivatives. V includes the on-site curvature
// for cross-geometry metrics. The same-centre fit C moves rigidly.
class RIHessians
{
  public:
    using Tensor = RI::Tensor<double>;
    using Site = std::pair<int, std::array<int, 3>>;
    using Hessian = std::array<Tensor, 6>;
    template <typename T> using Blocks = std::map<int, std::map<Site, T>>;

    explicit RIHessians(LRI_CV<double>& cv) : cv(cv) {}
    Blocks<Hessian> compute(const UnitCell& cell, const Blocks<Tensor>& blocks, bool coefficients) const;

  private:
    using Point = Abfs::Vector3_Order<double>;
    LRI_CV<double>& cv;
    Hessian metric(int a, int b, const Point& d) const;
    Hessian rhs(int a, int b, const Point& d, bool reverse) const;
    Hessian fit(int a, int b, const Point& d) const;
};
