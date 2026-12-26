#include "native_grid.h"
#include "source_base/constants.h"
#include "source_base/module_external/blas_connector.h"
#include "source_hamilt/module_gint/phi_operator.h"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace pyabacus
{
namespace
{
using ModuleGint::Vec3i;
using ModuleGint::PhiOperator;
using Complex = NativeGrid::Complex;

Complex phase(const NativeGrid::Wave &q, const Vec3i &r)
{
    return std::polar(1., 2*ModuleBase::PI*(q[0]*r.x + q[1]*r.y + q[2]*r.z));
}

struct Image
{
    int atom;
    Vec3i cell;
    int first, last;
};

// Keep the image label until after weighting, even when several pairs have
// identical relative translations. One scratch space per OpenMP worker.
struct Tile
{
    PhiOperator op;
    std::vector<double> phi;
    std::array<std::vector<double>, 3> grad;
    std::vector<int> points;
    std::vector<Image> images;
    int width;

    void sample(const std::shared_ptr<ModuleGint::BigGrid> &grid, const std::vector<int> &original,
                const std::vector<Vec3i> &shifts, bool gradients)
    {
        op.set_bgrid(grid);
        width = op.get_cols();
        grid->set_mgrids_local_idx(points);
        images.clear();
        int first = 0;
        for (const auto *atom : grid->get_atoms())
        {
            const int i = original[atom->get_iat()];
            images.push_back({i, atom->get_R()-shifts[i], first, first+atom->get_nw()});
            first += atom->get_nw();
        }
        phi.resize(points.size()*width);
        op.set_phi(phi.data());
        if (gradients)
        {
            // Keep the scalar interpolation of set_phi, as in sampled AO tiles.
            for (auto &g : grad)
                g.resize(phi.size());
            op.set_phi_dphi(nullptr, grad[0].data(), grad[1].data(), grad[2].data());
        }
    }
};
} // namespace

void NativeGrid::density_q(const Complex *dm, const Wave &q, Complex *rho) const
{
    std::fill_n(rho, info_->get_local_mgrid_num(), Complex{});
    if (!size())
        return;
    const ModuleGint::GridDmLayout layout(matrix_, pair_offsets_);
    // phi_mul_dm leaves the ket image T+R open. Compensate R once per
    // packed block, so only two real density contractions are required.
    std::vector<double> re(size()), im(size());
    for (const auto &b : blocks_)
    {
        const Complex factor = std::conj(phase(q, b.translation));
        for (int j = 0; j < b.rows*b.cols; ++j)
        {
            const Complex z = factor*dm[b.offset+j];
            re[b.offset+j] = z.real();
            im[b.offset+j] = z.imag();
        }
    }
#pragma omp parallel
    {
        Tile tile;
        std::vector<double> a, b;
#pragma omp for schedule(dynamic)
        for (int ig = 0; ig < info_->get_bgrids_num(); ++ig)
        {
            const auto &grid = info_->get_biggrids()[ig];
            if (grid->get_atoms().empty())
                continue;
            tile.sample(grid, original_atoms_, shifts_, false);
            a.resize(tile.phi.size());
            b.resize(tile.phi.size());
            tile.op.phi_mul_dm(tile.phi.data(), layout, re.data(), false, a.data());
            tile.op.phi_mul_dm(tile.phi.data(), layout, im.data(), false, b.data());
            for (const auto &image : tile.images)
            {
                const Complex factor = phase(q, image.cell);
                for (std::size_t p = 0; p < tile.points.size(); ++p)
                {
                    Complex value = 0.;
                    for (int j = image.first; j < image.last; ++j)
                    {
                        const auto pos = p*tile.width+j;
                        value += tile.phi[pos]*Complex(a[pos], b[pos]);
                    }
                    rho[tile.points[p]] += factor*value;
                }
            }
        }
    }
}

void NativeGrid::project_q(const Complex *field, const Wave &q, bool momentum, Complex *out)
{
    if (!size())
        return;
    auto &layout = matrix_workspace();
    std::vector<double> re(size()), im(size());
    const double dv = info_->get_mgrid_volume();
#pragma omp parallel
    {
        Tile tile;
        std::vector<double> a, b;
#pragma omp for schedule(dynamic)
        for (int ig = 0; ig < info_->get_bgrids_num(); ++ig)
        {
            const auto &grid = info_->get_biggrids()[ig];
            if (grid->get_atoms().empty())
                continue;
            tile.sample(grid, original_atoms_, shifts_, momentum);
            a.resize(tile.phi.size());
            b.resize(tile.phi.size());
            for (const auto &image : tile.images)
            {
                const Complex factor = dv*std::conj(phase(q, image.cell));
                for (std::size_t p = 0; p < tile.points.size(); ++p)
                {
                    const auto *f = field + tile.points[p]*(momentum ? 3 : 1);
                    for (int i = image.first; i < image.last; ++i)
                    {
                        const auto pos = p*tile.width+i;
                        const Complex z = factor*(momentum ? f[0]*tile.grad[0][pos] + f[1]*tile.grad[1][pos]
                                                            + f[2]*tile.grad[2][pos] : f[0]*tile.phi[pos]);
                        a[pos] = z.real();
                        b[pos] = z.imag();
                    }
                }
            }
            tile.op.phi_mul_phi(a.data(), tile.phi.data(), layout, re.data(), PhiOperator::TriPart::Full);
            tile.op.phi_mul_phi(b.data(), tile.phi.data(), layout, im.data(), PhiOperator::TriPart::Full);
        }
    }
    if (!momentum)
    {
        for (std::size_t i = 0; i < size(); ++i)
            out[i] = Complex(re[i], im[i]);
        return;
    }
    // We integrated the left gradient L. The right gradient is
    // exp(+iq.R) L(-R)^T, with the same complex vector field.
    std::map<std::tuple<int, int, Vec3i>, std::size_t> offsets;
    for (const auto &b : blocks_)
        offsets.emplace(std::make_tuple(b.i, b.j, b.translation), b.offset);
    for (const auto &b : blocks_)
    {
        const auto reverse = offsets.at(std::make_tuple(b.j, b.i, -b.translation));
        const Complex factor = phase(q, b.translation);
        for (int i = 0; i < b.rows; ++i)
            for (int j = 0; j < b.cols; ++j)
            {
                const auto u = b.offset+i*b.cols+j, v = reverse+j*b.rows+i;
                out[u] = Complex(0., -.5)*(factor*Complex(re[v], im[v])-Complex(re[u], im[u]));
            }
    }
}

void NativeGrid::basis_density_q(const double *dm, int channels, const std::vector<Wave> &waves,
                                 const std::vector<int> &atoms, Complex *out) const
{
    const std::size_t n = info_->get_local_mgrid_num();
    std::vector<int> selected(nat(), -1);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        const int atom = atoms[i];
        if (atom < 0 || atom >= nat() || selected[atom] != -1)
            throw std::invalid_argument("atoms must contain distinct indices in input order numbering");
        selected[atom] = i;
    }
    std::fill_n(out, waves.size()*channels*atoms.size()*3*n, Complex{});
    if (size() == 0 || atoms.empty())
        return;
    const ModuleGint::GridDmLayout layout(matrix_, pair_offsets_);
#pragma omp parallel
    {
        Tile tile;
        std::vector<double> w;
        std::vector<Complex> factors(waves.size());
#pragma omp for schedule(dynamic)
        for (int ig = 0; ig < info_->get_bgrids_num(); ++ig)
        {
            const auto &grid = info_->get_biggrids()[ig];
            if (grid->get_atoms().empty())
                continue;
            tile.sample(grid, original_atoms_, shifts_, true);
            w.resize(tile.phi.size());
            for (int c = 0; c < channels; ++c)
            {
                // Re D^0(i,j,R) = Re D^0(j,i,-R)^T. Keep every direction
                // because the final contraction resolves individual centres.
                tile.op.phi_mul_dm(tile.phi.data(), layout, dm+c*size(), false, w.data());
                for (const auto &image : tile.images)
                {
                    const int slot = selected[image.atom];
                    if (slot < 0)
                        continue;
                    for (std::size_t iq = 0; iq < waves.size(); ++iq)
                        factors[iq] = -2.*phase(waves[iq], image.cell);
                    for (std::size_t p = 0; p < tile.points.size(); ++p)
                    {
                        double value[3] = {};
                        for (int j = image.first; j < image.last; ++j)
                        {
                            const auto pos = p*tile.width+j;
                            for (int a = 0; a < 3; ++a)
                                value[a] += w[pos]*tile.grad[a][pos];
                        }
                        for (std::size_t iq = 0; iq < waves.size(); ++iq)
                        {
                            const auto offset = ((iq*channels+c)*atoms.size()+slot)*3*n + tile.points[p];
                            for (int a = 0; a < 3; ++a)
                                out[offset+a*n] += factors[iq]*value[a];
                        }
                    }
                }
            }
        }
    }
}

void NativeGrid::sample_bloch(const std::vector<Wave> &kpoints, const Complex *coeff, std::size_t bands,
                              const std::ptrdiff_t *points, std::size_t count, int block_size,
                              Complex *out, Complex *grad) const
{
    using ModuleGint::Vec3d;
    if (!count || !bands || kpoints.empty())
        return;
    struct Centre
    {
        const ModuleGint::GintAtom *atom;
        Vec3d position;
        int offset;
        std::vector<Complex> phases;
    };
    std::vector<Centre> centres;
    for (const auto &entry : sampling_images())
    {
        const auto *atom = entry.second;
        const Vec3i &r = atom->get_R();
        const auto position = atom->get_atom()->tau[atom->get_ia()] + Vec3d(r.x, r.y, r.z)*cell_.latvec;
        Centre image{atom, position, ao_offsets_[entry.first.first], {}};
        // Recover the supplied atom's cell convention for unwrapped sites.
        for (const auto &k : kpoints)
            image.phases.push_back(phase(k, entry.first.second));
        centres.push_back(std::move(image));
    }

    const std::size_t plane = count*bands;
    const int components = grad ? 4 : 1;
    const std::ptrdiff_t blocks = (count-1)/block_size + 1;
#pragma omp parallel if(blocks > 1 && count >= 128)
    {
        std::vector<Vec3d> cartesian, delta;
        std::vector<int> rows;
        std::vector<double> phi, packed, product;
#pragma omp for schedule(dynamic)
        for (std::ptrdiff_t block = 0; block < blocks; ++block)
        {
            const std::size_t first = block*block_size;
            const int n = std::min<std::size_t>(block_size, count-first);
            cartesian.resize(n);
            for (int row = 0; row < n; ++row)
            {
                const auto index = points ? points[first+row] : first+row;
                const auto xy = index / extent_[2];
                const Vec3d frac((origin_[0]+xy/extent_[1])/double(mesh_[0]),
                                 (origin_[1]+xy%extent_[1])/double(mesh_[1]),
                                 (origin_[2]+index%extent_[2])/double(mesh_[2]));
                cartesian[row] = frac*cell_.latvec;
            }
            for (std::size_t k = 0; k < kpoints.size(); ++k)
            {
                std::fill_n(out + k*plane + first*bands, n*bands, Complex{});
                if (grad)
                    for (int axis = 0; axis < 3; ++axis)
                        std::fill_n(grad + (3*k+axis)*plane + first*bands, n*bands, Complex{});
            }
            for (const auto &image : centres)
            {
                const int nw = image.atom->get_nw();
                const double cutoff = image.atom->get_rcut();
                rows.clear();
                delta.clear();
                for (int row = 0; row < n; ++row)
                {
                    const Vec3d dr = cartesian[row]-image.position;
                    if (dr.norm2() <= cutoff*cutoff)
                    {
                        rows.push_back(row);
                        delta.push_back(dr);
                    }
                }
                const int m = rows.size();
                if (!m)
                    continue;
                // set_phi and set_phi_dphi use different radial interpolants.
                const std::size_t stride = delta.size()*nw;
                phi.resize(components*stride);
                image.atom->set_phi(delta, nw, phi.data());
                if (grad)
                    image.atom->set_phi_dphi<double>(delta, nw, nullptr, phi.data()+stride,
                                                     phi.data()+2*stride, phi.data()+3*stride);

                // A single real GEMM covers the occupied points, all requested
                // components and both parts of each complex band coefficient.
                for (std::size_t k = 0; k < kpoints.size(); ++k)
                    for (std::size_t start = 0; start < bands; start += 64)
                    {
                        const int width = std::min<std::size_t>(bands-start, 64);
                        packed.resize(nw*2*width);
                        product.resize(components*m*2*width);
                        const Complex *c = coeff + (k*nao()+image.offset)*bands + start;
                        for (int j = 0; j < nw; ++j)
                            for (int b = 0; b < width; ++b)
                            {
                                const Complex z = image.phases[k]*c[j*bands+b];
                                packed[2*(j*width+b)] = z.real();
                                packed[2*(j*width+b)+1] = z.imag();
                            }
                        BlasConnector::gemm('N', 'N', components*m, 2*width, nw, 1., phi.data(), nw,
                                            packed.data(), 2*width, 0., product.data(), 2*width);
                        for (int a = 0; a < components; ++a)
                        {
                            Complex *field = a ? grad+(3*k+a-1)*plane : out+k*plane;
                            for (int row = 0; row < m; ++row)
                            {
                                Complex *dest = field + (first+rows[row])*bands + start;
                                const double *src = product.data() + (a*m+row)*2*width;
                                for (int b = 0; b < width; ++b)
                                    dest[b] += Complex(src[2*b], src[2*b+1]);
                            }
                        }
                    }
            }
        }
    }
}
} // namespace pyabacus
