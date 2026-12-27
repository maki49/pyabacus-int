#include "two_center.h"
#include "../utils/solid_harmonics.h"

#include "source_base/constants.h"
#include "source_base/math_sphbes.h"
#include "source_base/sph_bessel_tf.h"
#include "source_base/vector3.h"
#include "source_base/ylm.h"
#include "source_basis/module_nao/real_gaunt_table.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace pyabacus
{
using Shell = std::array<int, 3>; // species, l, zeta
struct Product
{
    int l, zeta, order;
};

struct WeightedTable
{
    TwoCenterIntegrator radial;
    std::map<Shell, std::vector<Product>> products;
    int lmax;

    WeightedTable(const RadialCollection& bra, const RadialCollection& ket, int nr, double cutoff,
                  bool moment, double magnitude, int order, const Parallel_Common::SharedMemoryContext& sharing,
                  const std::shared_ptr<const RealGauntTable>& angular);
};

namespace
{
// Transient k-space inputs for the existing two-centre tabulator. The real-space
// product never needs a legacy projector, resampling or odd-length padding.
class ProductRadials final : public RadialSet
{
  public:
    ProductRadials(const RadialSet& source, const std::vector<std::vector<std::size_t>>& rows,
                   const NumericalRadial& ref, const double* transformed)
    {
        itype_ = source.itype();
        symbol_ = source.symbol();
        rcut_max_ = source.rcut_max();
        lmax_ = static_cast<int>(rows.size()) - 1;
        nzeta_ = new int[lmax_ + 1];
        for (int l = 0; l <= lmax_; ++l)
        {
            nzeta_[l] = rows[l].size();
            nzeta_max_ = std::max(nzeta_max_, nzeta_[l]);
            nchi_ += nzeta_[l];
        }
        chi_ = new NumericalRadial[nchi_];
        int i = 0;
        for (int l = 0; l <= lmax_; ++l)
            for (int z = 0; z < nzeta_[l]; ++z)
                chi_[i++].build(l, false, ref.nk(), ref.kgrid(), transformed + rows[l][z] * ref.nk(),
                                0, z, symbol_, itype_);
        indexing();
    }

    RadialSet* clone() const override { return new ProductRadials(*this); }
};

struct TransformRow
{
    const NumericalRadial* source;
    int order, target;
};

// Shared only during tabulation. The public byte counter describes live integration tables.
struct Scratch
{
    std::vector<double> local;
    std::shared_ptr<const Parallel_Common::SharedDoubleBuffer> shared;

    template <class Fill>
    Scratch(const Parallel_Common::SharedMemoryContext& sharing, std::size_t count, int width, Fill fill)
    {
        if (!count)
            return;
        shared = sharing.build_parallel(count, width, [&](double* ptr, int rank, int size) {
            if (!ptr)
            {
                local.resize(count);
                ptr = local.data();
            }
            fill(ptr, rank, size);
        });
    }

    const double* data() const { return shared ? shared->data() : local.data(); }
};
} // namespace

WeightedTable::WeightedTable(const RadialCollection& bra, const RadialCollection& ket, int nr, double cutoff,
                             bool moment, double magnitude, int order,
                             const Parallel_Common::SharedMemoryContext& sharing,
                             const std::shared_ptr<const RealGauntTable>& angular) : lmax(order)
{
    if (!bra.nchi())
        throw std::invalid_argument("weighted integrals need nonempty AO bra shells");
    const auto& ref = **bra.cbegin();
    const int n = ref.nr();
    if (n < 3 || !ref.nk())
        throw std::invalid_argument("prepare the uniform AO grid and its momentum grid before tabulation");
    const double* r = ref.rgrid();
    for (int i = 0; i < n; ++i)
        if (std::abs(r[i] - i * ref.rmax() / (n - 1)) > 1.e-8 + 1.e-5 * r[i])
            throw std::invalid_argument("weighted bra requires a uniform radial grid");

    std::vector<TransformRow> jobs;
    std::vector<std::vector<std::vector<std::size_t>>> rows(bra.ntype());
    for (int it = 0; it < bra.ntype(); ++it)
    {
        if (!bra.nchi(it))
            throw std::invalid_argument("weighted integrals need nonempty AO bra shells");
        rows[it].resize(bra.lmax(it) + order + 1);
        for (int l = 0; l <= bra.lmax(it); ++l)
            for (int z = 0; z < bra.nzeta(it, l); ++z)
            {
                const auto& f = bra(it, l, z);
                if (f.pr() || f.nr() != n || !std::equal(r, r + n, f.rgrid()))
                    throw std::invalid_argument("weighted bra requires ordinary orbitals on one uniform grid");
                auto& channels = products[{it, l, z}];
                for (int j = moment ? 1 : 0; j <= order; ++j)
                    for (int L = std::abs(l - j); L <= l + j; L += 2)
                    {
                        auto& indices = rows[it][L];
                        channels.push_back({L, static_cast<int>(indices.size()), j});
                        indices.push_back(jobs.size());
                        jobs.push_back({&f, j, L});
                    }
            }
    }

    RadialCollection weighted;
    {
        Scratch factors(sharing, moment ? 0 : std::size_t(order + 1) * n, n,
                        [&](double* out, int rank, int size) {
#pragma omp parallel for schedule(static) if((order + 1) * n > 1024)
            for (int j = rank; j <= order; j += size)
                ModuleBase::Sphbes::sphbesj(n, r, magnitude, j, out + j * n);
        });
        const int nk = ref.nk();
        const bool fft = ref.is_fft_compliant();
        Scratch transformed(sharing, jobs.size() * nk, nk, [&](double* out, int rank, int size) {
            // Cache direct j_L transforms in order. Independent FFT rows can be split evenly.
            std::vector<std::size_t> local;
            for (std::size_t i = 0; i < jobs.size(); ++i)
                if ((fft ? i : jobs[i].target) % size == std::size_t(rank))
                    local.push_back(i);
            std::stable_sort(local.begin(), local.end(),
                    [&](std::size_t a, std::size_t b) { return jobs[a].target < jobs[b].target; });
            ModuleBase::SphericalBesselTransformer::transform_rows(local.size(), fft ? n : 0,
                [&](std::size_t i, const ModuleBase::SphericalBesselTransformer& transform) {
                const std::size_t index = local[i];
                const auto& job = jobs[index];
                const double* factor = moment ? r : factors.data() + job.order * n;
                std::vector<double> values(n);
                for (int p = 0; p < n; ++p)
                    values[p] = r[p] * job.source->rvalue(p) * factor[p];
                if (fft)
                    transform.radrfft(job.target, n, ref.rmax(), values.data(), out + index * nk, 1);
                else
                    transform.direct(job.target, n, r, values.data(), nk, ref.kgrid(), out + index * nk, 1);
            });
        });
        std::vector<std::unique_ptr<RadialSet>> sets;
        for (int it = 0; it < bra.ntype(); ++it)
            sets.emplace_back(new ProductRadials(bra(it), rows[it], ref, transformed.data()));
        weighted.build(std::move(sets));
    }
    radial.tabulate(weighted, ket, 'S', nr, cutoff, sharing, angular);
}

TwoCenterTables::TwoCenterTables() = default;
TwoCenterTables::~TwoCenterTables() = default;

void TwoCenterTables::close()
{
    moment_.reset();
    wave_.reset();
    magnitude_ = -1.;
    bare.close();
}

std::size_t TwoCenterTables::shared_bytes() const
{
    return bare.shared_bytes() + bare.gaunt().shared_bytes()
           + (moment_ ? moment_->radial.shared_bytes() : 0)
           + (wave_ ? wave_->radial.shared_bytes() : 0);
}

void TwoCenterTables::tabulate(const RadialCollection& bra, const RadialCollection& ket, char op, int nr,
                               double cutoff, bool first_moment, bool plane_wave, double magnitude, int order,
                               const Parallel_Common::SharedMemoryContext& sharing)
{
    if (plane_wave && (op != 'S' || !std::isfinite(magnitude) || magnitude < 0 || order < 0))
        throw std::invalid_argument("plane waves require overlap, nonnegative magnitude and cutoff");
    if (first_moment && op != 'S')
        throw std::invalid_argument("first moments require overlap tables");
    const bool weighted = plane_wave && magnitude > 0;
    const int extra = std::max(first_moment ? 1 : 0, weighted ? order : 0);
    if (extra > 19 - bra.lmax() - ket.lmax())
        throw std::invalid_argument("combined angular momentum exceeds the native two-center range");
    if (!bra.nchi() || !ket.ntype())
        throw std::invalid_argument("two-center integrals need prepared radial collections");
    const auto& ref = **bra.cbegin();
    for (auto basis : {&bra, &ket})
        for (auto f = basis->cbegin(); f != basis->cend(); ++f)
            if (ref.nk() < 2 || (*f)->nk() != ref.nk()
                || !std::equal(ref.kgrid(), ref.kgrid() + ref.nk(), (*f)->kgrid()))
                throw std::invalid_argument("two-center integrals require matching reciprocal grids");
    close();
    // G(L, l_ket, l') for integration and G(order, l_bra, L) for the angular transform.
    const int right = (first_moment || weighted) ? std::max(ket.lmax(), bra.lmax()) : ket.lmax();
    const auto angular = RealGauntTable::for_pair(bra.lmax() + extra, right, sharing);
    if (weighted)
        wave_.reset(new WeightedTable(bra, ket, nr, cutoff, false, magnitude, order, sharing, angular));
    if (first_moment)
        moment_.reset(new WeightedTable(bra, ket, nr, cutoff, true, 0., 1, sharing, angular));
    bare.tabulate(bra, ket, op, nr, cutoff, sharing, angular);
    magnitude_ = plane_wave ? magnitude : -1.;
}

namespace
{
using Point = ModuleBase::Vector3<double>;
using Label = std::array<int, 4>;

void validate_pair(const TwoCenterIntegrator& table, const int* a, const int* b)
{
    if (!table.has_pair(a, b))
        throw std::invalid_argument("orbital label outside the tabulated bra or ket basis");
}

void validate_product(const TwoCenterIntegrator& table, const PairBatch& batch)
{
    if (!batch.na || !batch.nb)
        return;
    // Tabulation covers the Cartesian product, so validate each row only once.
    for (std::size_t a = 0; a < batch.na; ++a)
        validate_pair(table, batch.bra + 4 * a, batch.ket);
    for (std::size_t b = 0; b < batch.nb; ++b)
        validate_pair(table, batch.bra, batch.ket + 4 * b);
}

inline void integral(const TwoCenterIntegrator& table, const int* a, const int* b,
                     const Point& r, double* value, double* derivative, double* hessian = nullptr)
{
    if (!hessian)
    {
        table.calculate(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], r, value, derivative);
        return;
    }
    // Reuse the very same radial spline. The upstream Hessian hard-codes
    // angular channels and uses a directional limit at coincident centres.
    solid::Derivatives sum;
    const double radius = r.norm();
    if (radius <= table.radial_table().rmax())
    {
        const Vec3 xyz{r.x, r.y, r.z};
        std::vector<solid::Derivatives> y;
        solid::harmonics(a[1]+b[1], xyz, y);
        for (int l = std::abs(a[1]-b[1]); l <= a[1]+b[1]; l += 2)
        {
            double f, df, ddf;
            table.radial_table().lookup(a[0], a[1], a[2], b[0], b[1], b[2], l, radius, &f, &df, &ddf);
            const double sign = (a[1]-b[1]-l)%4 == 0 ? 1. : -1.;
            solid::Derivatives angular;
            for (int m = -l; m <= l; ++m)
            {
                const double g = table.gaunt()(a[1], b[1], l, a[3], b[3], m);
                if (g != 0.)
                    angular = angular+(sign*g)*y[solid::index(l, m)];
            }
            sum = sum+solid::radial(xyz, radius, f, df, ddf)*angular;
        }
    }
    *value = sum.value;
    if (derivative)
        std::copy(sum.grad.begin(), sum.grad.end(), derivative);
    int p = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j)
            hessian[3*i+j] = hessian[3*j+i] = sum.hess[p++];
}

inline Point position(const double* xyz)
{
    return {xyz[0], xyz[1], xyz[2]};
}
} // namespace

void TwoCenterTables::calculate(const PairBatch& batch, bool pairwise, double* values, double* gradients,
                                double* hessians) const
{
    const std::size_t nr = batch.nr, na = batch.na, nb = batch.nb;
    if (pairwise)
    {
        if (na != nr || nb != nr)
            throw std::invalid_argument("pairwise batches require the same number of bra, ket and displacement rows");
        for (std::size_t i = 0; i < nr; ++i)
            validate_pair(bare, batch.bra + 4 * i, batch.ket + 4 * i);
#pragma omp parallel for schedule(static) if(nr > 1)
        for (std::size_t i = 0; i < nr; ++i)
            integral(bare, batch.bra + 4 * i, batch.ket + 4 * i, position(batch.xyz + 3 * i),
                     values + i, gradients ? gradients + 3 * i : nullptr, hessians ? hessians + 9 * i : nullptr);
    }
    else if (nr && na && nb)
    {
        validate_product(bare, batch);
#pragma omp parallel for collapse(3) schedule(static) if(nr * na * nb > 1)
        for (std::size_t ir = 0; ir < nr; ++ir)
            for (std::size_t a = 0; a < na; ++a)
                for (std::size_t b = 0; b < nb; ++b)
                {
                    const std::size_t i = (ir * na + a) * nb + b;
                    integral(bare, batch.bra + 4 * a, batch.ket + 4 * b, position(batch.xyz + 3 * ir),
                             values + i, gradients ? gradients + 3 * i : nullptr, hessians ? hessians + 9 * i : nullptr);
                }
    }
}

namespace
{
// One weighted (type,L,zeta,M) integral contributes to several original m rows.
// Group them by source shell so a worker owns all of these rows without atomics.
template <class Weight>
struct Column
{
    Label label;
    std::vector<std::pair<std::size_t, Weight>> rows;
};

template <class Weight>
using Groups = std::vector<std::vector<Column<Weight>>>;

template <class Weight, class Coefficient>
Groups<Weight> group_channels(const PairBatch& batch, const WeightedTable& table, Coefficient coefficient)
{
    std::map<Shell, std::vector<std::size_t>> shells;
    for (std::size_t a = 0; a < batch.na; ++a)
    {
        const int* p = batch.bra + 4 * a;
        shells[{p[0], p[1], p[2]}].push_back(a);
    }
    Groups<Weight> groups;
    for (const auto& shell : shells)
    {
        groups.emplace_back();
        const auto& key = shell.first;
        for (const auto& product : table.products.at(key))
            for (int M = -product.l; M <= product.l; ++M)
            {
                Column<Weight> column{{key[0], product.l, product.zeta, M}, {}};
                for (auto a : shell.second)
                {
                    Weight w = coefficient(key[1], batch.bra[4 * a + 3], product.order, product.l, M);
                    if (w != Weight{})
                        column.rows.emplace_back(a, w);
                }
                if (!column.rows.empty())
                    groups.back().push_back(std::move(column));
            }
    }
    return groups;
}

template <class Weight, class Accumulate>
void contract(const TwoCenterIntegrator& table, const PairBatch& batch, const Groups<Weight>& groups,
              bool derivative, Accumulate add)
{
    const std::size_t nr = batch.nr, ng = groups.size(), nb = batch.nb;
#pragma omp parallel for collapse(3) schedule(dynamic, 4) if(nr * ng * nb > 4)
    for (std::size_t ir = 0; ir < nr; ++ir)
        for (std::size_t s = 0; s < ng; ++s)
            for (std::size_t b = 0; b < nb; ++b)
            {
                const Point r = position(batch.xyz + 3 * ir);
                for (const auto& column : groups[s])
                {
                    double v, g[3];
                    integral(table, column.label.data(), batch.ket + 4 * b, r, &v, derivative ? g : nullptr);
                    for (const auto& row : column.rows)
                        add((ir * batch.na + row.first) * nb + b, row.second, v, g);
                }
            }
}

double dot(const double* a, const double* b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Groups<Complex> rayleigh(const PairBatch& batch, const WeightedTable* table, double magnitude,
                         const Vec3& wave, const Vec3& center)
{
    if (magnitude < 0.)
        throw std::invalid_argument("tabulate with plane_wave=(magnitude, lmax) first");
    const double k = std::hypot(std::hypot(wave[0], wave[1]), wave[2]);
    if (!std::isfinite(k) || std::abs(k - magnitude) > 1.e-12 * magnitude)
        throw std::invalid_argument("wavevector must have the tabulated magnitude");
    if (!batch.na || !batch.nb || !batch.nr)
        return {};
    if (!table)
    {
        // At zero transfer the bare table already supplies the exact overlap.
        Groups<Complex> identity(batch.na);
        for (std::size_t a = 0; a < batch.na; ++a)
        {
            const int* p = batch.bra + 4 * a;
            identity[a].push_back({{p[0], p[1], p[2], p[3]}, {{a, 1.}}});
        }
        return identity;
    }
    std::vector<double> z;
    ModuleBase::Ylm::sph_harm(table->lmax, wave[0] / k, wave[1] / k, wave[2] / k, z);
    const Complex phase = std::polar(ModuleBase::FOUR_PI, dot(wave.data(), center.data()));
    const Complex powers[] = {1., {0., 1.}, -1., {0., -1.}};
    const auto& gaunt = table->radial.gaunt();
    return group_channels<Complex>(batch, *table, [&](int l, int m, int j, int L, int M) {
        double sum = 0.;
        for (int i = 0; i <= 2 * j; ++i)
        {
            const int u = i % 2 ? (i + 1) / 2 : -i / 2;
            sum += z[j * j + i] * gaunt(j, l, L, u, m, M);
        }
        return phase * powers[j % 4] * sum;
    });
}

void apply_wave(const TwoCenterIntegrator& table, const PairBatch& batch, const Groups<Complex>& groups,
                const Vec3& wave, bool momentum, const Polarization* pol, Complex* values, Complex* gradients)
{
    const std::size_t n = batch.nr * batch.na * batch.nb;
    std::fill_n(values, momentum && !pol ? 3 * n : n, Complex{});
    if (gradients)
        std::fill_n(gradients, 3 * n, Complex{});
    contract(table, batch, groups, momentum || gradients,
             [&](std::size_t i, Complex w, double v, const double* g) {
        if (momentum)
        {
            // p_sym = i d/d(R_ket) + kappa/2. Polarization is supplied in contraction convention.
            for (int c = 0; c < 3; ++c)
            {
                const Complex p = w * Complex(.5 * wave[c] * v, g[c]);
                if (pol)
                    values[i] += (*pol)[c] * p;
                else
                    values[3 * i + c] += p;
            }
        }
        else
        {
            values[i] += w * v;
            if (gradients)
                for (int c = 0; c < 3; ++c)
                    gradients[3 * i + c] += w * g[c];
        }
    });
}
} // namespace

void TwoCenterTables::moments(const PairBatch& batch, const Vec3& center, double* overlap, double* moment) const
{
    if (!moment_)
        throw std::invalid_argument("tabulate with with_first_moment=True first");
    calculate(batch, false, overlap, nullptr);
    const std::size_t n = batch.na * batch.nb * batch.nr;
    if (!n)
        return;
    const double c = std::sqrt(ModuleBase::FOUR_PI / 3.);
    const auto& gaunt = moment_->radial.gaunt();
    auto groups = group_channels<Vec3>(batch, *moment_, [&](int l, int m, int j, int L, int M) {
        return Vec3{-c * gaunt(j, l, L, 1, m, M), -c * gaunt(j, l, L, -1, m, M), c * gaunt(j, l, L, 0, m, M)};
    });
#pragma omp parallel for schedule(static) if(n > 1024)
    for (std::size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c)
            moment[3 * i + c] = center[c] * overlap[i];
    contract(moment_->radial, batch, groups, false,
             [&](std::size_t i, const Vec3& w, double v, const double*) {
        for (int c = 0; c < 3; ++c)
            moment[3 * i + c] += w[c] * v;
    });
}

void TwoCenterTables::plane_wave(const PairBatch& batch, const Vec3& wave, const Vec3& center, bool momentum,
                                 const Polarization* pol, Complex* values, Complex* gradients) const
{
    validate_product(bare, batch);
    const auto groups = rayleigh(batch, wave_.get(), magnitude_, wave, center);
    apply_wave(wave_ ? wave_->radial : bare, batch, groups, wave, momentum, pol, values, gradients);
}

void TwoCenterTables::bloch(const PairBatch& batch, const Vec3& wave, const Vec3& bra_center,
                            const Vec3& ket_center, const Polarization* pol, std::size_t nk,
                            const double* kpoints, Complex* forward, Complex* reverse) const
{
    validate_product(bare, batch);
    const auto groups = rayleigh(batch, wave_.get(), magnitude_, wave, bra_center);
    const std::size_t na = batch.na, nb = batch.nb, width = na * nb;
    std::fill_n(forward, nk * width, Complex{});
    std::fill_n(reverse, nk * width, Complex{});
    if (!width || !nk || !batch.nr)
        return;

    // Limit the workspace for image blocks and phases, independent of the number of images.
    const std::size_t per_image = sizeof(Complex) * (width + 2 * nk) + 3 * sizeof(double);
    const std::size_t tile = std::min(batch.nr, std::max<std::size_t>(1, (16 << 20) / per_image));
    std::vector<Complex> values(tile * width), plus(tile * nk), minus(tile * nk);
    std::vector<double> dr(3 * tile);
    for (std::size_t start = 0; start < batch.nr; start += tile)
    {
        const std::size_t nr = std::min(tile, batch.nr - start);
#pragma omp parallel for schedule(static) if(nr * nk > 1024)
        for (std::size_t r = 0; r < nr; ++r)
        {
            const double* t = batch.xyz + 3 * (start + r);
            for (int c = 0; c < 3; ++c)
                dr[3 * r + c] = ket_center[c] - bra_center[c] + t[c];
            // Reverse the pair by transposition, with odd parity for symmetrized momentum.
            const Complex parity = (pol ? -1. : 1.) * std::polar(1., -dot(wave.data(), t));
            for (std::size_t k = 0; k < nk; ++k)
            {
                plus[k * nr + r] = std::polar(.5, dot(kpoints + 3 * k, t));
                minus[k * nr + r] = parity * std::conj(plus[k * nr + r]);
            }
        }
        PairBatch part{na, nb, nr, batch.bra, batch.ket, dr.data()};
        apply_wave(wave_ ? wave_->radial : bare, part, groups, wave, pol != nullptr, pol, values.data(), nullptr);
#pragma omp parallel for collapse(3) schedule(static) if(nk * width * nr > 1024)
        for (std::size_t k = 0; k < nk; ++k)
            for (std::size_t a = 0; a < na; ++a)
                for (std::size_t b = 0; b < nb; ++b)
                {
                    Complex f{}, g{};
                    for (std::size_t r = 0; r < nr; ++r)
                    {
                        const Complex value = values[(r * na + a) * nb + b];
                        f += plus[k * nr + r] * value;
                        g += minus[k * nr + r] * value;
                    }
                    forward[(k * na + a) * nb + b] += f;
                    reverse[(k * nb + b) * na + a] += g;
                }
    }
}
} // namespace pyabacus
