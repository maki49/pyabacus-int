#include "native_grid.h"
#include "../utils/solid_harmonics.h"
#include "source_hamilt/module_gint/phi_operator.h"

#include <algorithm>
#include <cmath>

namespace pyabacus
{
namespace
{
using ModuleGint::PhiOperator;
using solid::Derivatives;

// Differentiate the cubic Hermite polynomial used by GintAtom::set_phi.
// The radial factor multiplying a regular solid harmonic is chi(r)/r^l.
Derivatives radial_ao(const Numerical_Orbital_Lm &orb, int l, const std::array<double, 3> &x, double r)
{
    const double h = orb.dr_uniform;
    const int i = static_cast<int>(r/h);
    const double t = r-i*h;
    const double *y = orb.psi_uniform.data()+i;
    const double *m = orb.dpsi_uniform.data()+i;
    const double slope = (y[1]-y[0])/h;
    const double a = (3*slope-2*m[0]-m[1])/h;
    const double b = (m[0]+m[1]-2*slope)/(h*h);
    const double v = y[0]+t*(m[0]+t*(a+t*b));
    const double dv = m[0]+t*(2*a+3*t*b);
    double ddv = 2*a+6*t*b;
    // The Hermite table is C1. Use the symmetric second derivative at a knot.
    if (i > 0 && t < 1.e-12*h)
        ddv = .5*ddv+(m[-1]+2*m[0]-3*(y[0]-y[-1])/h)/h;
    else if (h-t < 1.e-12*h)
        ddv = .5*ddv+(3*(y[2]-y[1])/h-2*m[1]-m[2])/h;
    if (r < 1.e-10)
    {
        // At the origin only l=0,1,2 can survive through second order.
        const double leading = l == 0 ? y[0] : l == 1 ? m[0] : l == 2 ? a : 0.;
        return solid::radial(x, 0., leading, 0., l == 0 ? 2*a : 0.);
    }
    const double scale = std::pow(r, -l);
    return solid::radial(x, r, v*scale, (dv-l*v/r)*scale,
                         (ddv-2*l*dv/r+l*(l+1)*v/(r*r))*scale);
}

// Grid-sized AO derivatives are never stored. Scratch space is bounded by
// one native big grid per thread, including periodic images of each atom.
struct LocalTile
{
    PhiOperator op;
    std::vector<ModuleGint::Vec3d> coords;
    std::vector<int> points;
    std::vector<double> phi, weighted;
    std::array<std::vector<double>, 3> grad;
    std::array<std::vector<double>, 6> hess;

    void evaluate(const std::shared_ptr<ModuleGint::BigGrid> &grid, bool second)
    {
        op.set_bgrid(grid);
        const int width = op.get_cols();
        grid->set_mgrids_local_idx(points);
        const std::size_t count = width*points.size();
        phi.resize(count);
        op.set_phi(phi.data());
        for (auto &a : grad)
            a.assign(count, 0.);
        if (second)
            for (auto &a : hess)
                a.assign(count, 0.);
        int first = 0;
        for (const auto *centre : grid->get_atoms())
        {
            grid->set_atom_relative_coords(centre, coords);
            std::array<double *, 3> g;
            std::array<double *, 6> h{};
            for (int i = 0; i < 3; ++i)
                g[i] = grad[i].data()+first;
            if (second)
                for (int i = 0; i < 6; ++i)
                    h[i] = hess[i].data()+first;
            image_derivatives(*centre, coords, width, g, h);
            first += centre->get_nw();
        }
    }

    void weight(const std::vector<double> &bra, const double *field, double dv)
    {
        weighted.resize(bra.size());
        const int width = op.get_cols();
        for (std::size_t p = 0; p < points.size(); ++p)
        {
            const double f = dv*field[points[p]];
            for (int j = 0; j < width; ++j)
                weighted[p*width+j] = f*bra[p*width+j];
        }
    }
};
} // namespace

void image_derivatives(const ModuleGint::GintAtom &centre, const std::vector<ModuleGint::Vec3d> &coords,
                       int width, std::array<double *, 3> grad, std::array<double *, 6> hess)
{
    std::vector<Derivatives> angular;
    const bool second = hess[0] != nullptr;
    const auto *atom = centre.get_atom();
    for (std::size_t p = 0; p < coords.size(); ++p)
    {
        const auto &v = coords[p];
        const double r = v.norm();
        if (r > centre.get_rcut())
            continue;
        const std::array<double, 3> x{v.x, v.y, v.z};
        solid::harmonics(atom->nwl, x, angular);
        Derivatives radial;
        for (int j = 0; j < atom->nw; ++j)
        {
            if (atom->iw2_new[j])
            {
                const int l = atom->iw2l[j];
                radial = radial_ao(centre.get_orb()->PhiLN(l, atom->iw2n[j]), l, x, r);
            }
            const auto d = radial*angular[atom->iw2_ylm[j]];
            const std::size_t k = p*width+j;
            for (int i = 0; i < 3; ++i)
                grad[i][k] = d.grad[i];
            if (second)
                for (int i = 0; i < 6; ++i)
                    hess[i][k] = d.hess[i];
        }
    }
}

void NativeGrid::local_derivatives(const double *potential, double *gradient, double *ket, double *mixed)
{
    const std::size_t n = size();
    if (!n)
        return;
    if (gradient)
        std::fill_n(gradient, 3*n, 0.);
    if (ket)
    {
        std::fill_n(ket, 6*n, 0.);
        std::fill_n(mixed, 9*n, 0.);
    }
    auto &layout = matrix_workspace();
    const double dv = info_->get_mgrid_volume();
#pragma omp parallel
    {
        LocalTile tile;
#pragma omp for schedule(dynamic)
        for (int ig = 0; ig < info_->get_bgrids_num(); ++ig)
        {
            const auto &grid = info_->get_biggrids()[ig];
            if (grid->get_atoms().empty())
                continue;
            tile.evaluate(grid, ket != nullptr);
            auto contract = [&](const std::vector<double> &right, double *out) {
                tile.op.phi_mul_phi(tile.weighted.data(), right.data(), layout, out, PhiOperator::TriPart::Full);
            };
            tile.weight(tile.phi, potential, dv);
            if (gradient)
                for (int i = 0; i < 3; ++i)
                    contract(tile.grad[i], gradient+i*n);
            if (ket)
            {
                for (int i = 0; i < 6; ++i)
                    contract(tile.hess[i], ket+i*n);
                for (int i = 0; i < 3; ++i)
                {
                    tile.weight(tile.grad[i], potential, dv);
                    for (int j = 0; j < 3; ++j)
                        contract(tile.grad[j], mixed+(3*i+j)*n);
                }
            }
        }
    }
}
} // namespace pyabacus
