#include "source_base/constants.h"
#include "source_base/math_integral.h"
#include "source_base/ylm.h"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace py = pybind11;

namespace
{
using Real = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Complex = std::complex<double>;
using Matrix = std::vector<Complex>;

void check_l(int l)
{
    if (l < 0 || l > 19)
        throw py::value_error("expected angular momentum in [0, 19]");
}

Real harmonics(int l, const Real &directions)
{
    check_l(l);
    if (directions.ndim() != 2 || directions.shape(1) != 3)
        throw py::value_error("directions must have shape (n, 3)");
    const py::ssize_t width = (l + 1) * (l + 1);
    Real result({directions.shape(0), width});
    std::vector<double> z;
    for (py::ssize_t i = 0; i < directions.shape(0); ++i)
    {
        const double *v = directions.data(i);
        const double norm = std::hypot(v[0], std::hypot(v[1], v[2]));
        if (!std::isfinite(norm) || norm == 0)
            throw py::value_error("directions must be finite and nonzero");
        ModuleBase::Ylm::sph_harm(l, v[0]/norm, v[1]/norm, v[2]/norm, z);
        std::copy(z.begin(), z.end(), result.mutable_data(i));
    }
    return result;
}

void quadrature(int l, const double *q, double *out)
{
    // A product of two l harmonics contains no azimuthal modes above 2l.
    const int n = 2*l+1;
    const double step = 2*ModuleBase::PI/n;
    std::vector<double> points(l+1), weights(l+1), a, b;
    ModuleBase::Integral::Gauss_Legendre_grid_and_weight(l+1, points.data(), weights.data());
    std::fill_n(out, n*n, 0.);
    for (int t = 0; t <= l; ++t)
    {
        const double z = points[t], r = std::sqrt(1-z*z);
        for (int p = 0; p < n; ++p)
        {
            const double x = r*std::cos(step*p), y = r*std::sin(step*p);
            ModuleBase::Ylm::sph_harm(l, x, y, z, a);
            ModuleBase::Ylm::sph_harm(l, x*q[0]+y*q[3]+z*q[6], x*q[1]+y*q[4]+z*q[7],
                                      x*q[2]+y*q[5]+z*q[8], b);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    out[i*n+j] += step*weights[t]*a[l*l+i]*b[l*l+j];
        }
    }
}

// Columns of the real harmonics in complex m=-l,...,l order.
Matrix real_basis(int l)
{
    const int n = 2*l+1;
    Matrix c(n*n);
    c[l*n] = 1.;
    for (int m = 1; m <= l; ++m)
    {
        const double a = std::sqrt(.5), b = m%2 ? -a : a;
        c[(l+m)*n+2*m-1] = a;
        c[(l-m)*n+2*m-1] = b;
        c[(l+m)*n+2*m] = Complex(0, -a);
        c[(l-m)*n+2*m] = Complex(0, b);
    }
    return c;
}

// <l-1,m-s;1,s | l,m>, with forbidden terms equal to zero.
double coupling(int l, int m, int s)
{
    if (std::abs(m-s) >= l)
        return 0.;
    const double num = s == 0 ? 2*(l-m)*(l+m) : (l+s*m)*(l+s*m-1);
    return std::sqrt(num / (2*l*(2*l-1)));
}

void wigner(int l, const double *q, double *out)
{
    // Seed with (z,-x,-y). Coupling two complex representations also works
    // for inversion times a rotation: the parity factors multiply to (-1)^l.
    const int axis[] = {2, 0, 1};
    const int sign[] = {1, -1, -1};
    const auto c1 = real_basis(1);
    Matrix d1(9);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    d1[3*i+j] += c1[3*i+a] * (sign[a]*sign[b]*q[3*axis[a]+axis[b]]) * std::conj(c1[3*j+b]);

    Matrix d(1, 1.);
    for (int h = 1; h <= l; ++h)
    {
        const int n = 2*h+1;
        Matrix next(n*n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b)
                    {
                        const double w = coupling(h, i-h, a-1)*coupling(h, j-h, b-1);
                        if (w != 0.)
                            next[i*n+j] += w*d[(i-a)*(n-2)+j-b]*d1[3*a+b];
                    }
        d.swap(next);
    }

    const int n = 2*l+1;
    const auto c = real_basis(l);
    Matrix temp(n*n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                temp[i*n+j] += d[i*n+k]*c[k*n+j];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            Complex value = 0.;
            for (int k = 0; k < n; ++k)
                value += std::conj(c[k*n+i])*temp[k*n+j];
            if (std::abs(value.imag()) > 1.e-12)
                throw std::runtime_error("complex residual in real Wigner matrix");
            out[i*n+j] = value.real();
        }
}

Real rotation(int l, const Real &q, const std::string &method)
{
    check_l(l);
    if (q.ndim() != 2 || q.shape(0) != 3 || q.shape(1) != 3)
        throw py::value_error("Q must have shape (3, 3)");
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j)
        {
            double dot = 0.;
            for (int k = 0; k < 3; ++k)
                dot += q.at(i,k)*q.at(j,k);
            if (!std::isfinite(dot) || std::abs(dot-(i==j)) > 1.e-9)
                throw py::value_error("Q must be orthogonal");
        }
    Real result({2*l+1, 2*l+1});
    if (method == "quadrature")
        quadrature(l, q.data(), result.mutable_data());
    else if (method == "wigner")
        wigner(l, q.data(), result.mutable_data());
    else
        throw py::value_error("method must be 'quadrature' or 'wigner'");
    return result;
}
} // namespace

void bind_angular(py::module_ &m)
{
    m.def("real_spherical_harmonics", &harmonics, py::arg("lmax"), py::arg("directions"),
          "Real harmonics at (n,3) directions. Each l starts at l*l in 0,+1,-1,... order.");
    m.def("real_rotation", &rotation, py::arg("l"), py::arg("Q"), py::arg("method")="quadrature",
          "Columns expand Z_lm(Q^-1 r), for proper and improper rotations. Use quadrature or wigner.");
}
