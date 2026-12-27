#pragma once

#include "source_basis/module_nao/two_center_integrator.h"

#include <array>
#include <complex>
#include <cstddef>
#include <memory>

namespace pyabacus
{
using Vec3 = std::array<double, 3>;
using Complex = std::complex<double>;
using Polarization = std::array<Complex, 3>;

struct PairBatch
{
    std::size_t na, nb, nr;
    const int *bra, *ket; // (type, l, zeta, m) rows
    const double* xyz;    // ket minus bra, or lattice translations for bloch()
};

struct WeightedTable;

// Keep the lifetime and collective order of all radial tables in one place.
class TwoCenterTables
{
  public:
    TwoCenterTables();
    ~TwoCenterTables();
    void tabulate(const RadialCollection& bra, const RadialCollection& ket, char op, int nr, double cutoff,
                  bool first_moment, bool plane_wave, double magnitude, int order,
                  const Parallel_Common::SharedMemoryContext& sharing);
    void close();
    std::size_t shared_bytes() const;

    void calculate(const PairBatch& batch, bool pairwise, double* values, double* gradients,
                   double* hessians = nullptr) const;
    void moments(const PairBatch& batch, const Vec3& center, double* overlap, double* moment) const;
    void plane_wave(const PairBatch& batch, const Vec3& wave, const Vec3& center, bool momentum,
                    const Polarization* pol, Complex* values, Complex* gradients) const;
    void bloch(const PairBatch& batch, const Vec3& wave, const Vec3& bra_center, const Vec3& ket_center,
               const Polarization* pol, std::size_t nk, const double* kpoints,
               Complex* forward, Complex* reverse) const;

    TwoCenterIntegrator bare;

  private:
    std::unique_ptr<WeightedTable> moment_, wave_;
    double magnitude_ = -1.;
};
} // namespace pyabacus
