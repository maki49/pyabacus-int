#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace pyabacus
{
namespace solid
{
// Value, Cartesian gradient and xx,xy,xz,yy,yz,zz Hessian at a single point.
// A product of radial interpolation and a regular solid harmonic occurs in
// both Gint and two-centre tables. Differentiate the polynomial recurrence
// directly so that no angles or inverse powers of r enter the angular part.
struct Derivatives
{
    double value = 0.;
    std::array<double, 3> grad{};
    std::array<double, 6> hess{};
};

inline Derivatives operator*(double c, Derivatives a)
{
    a.value *= c;
    for (auto &x : a.grad)
        x *= c;
    for (auto &x : a.hess)
        x *= c;
    return a;
}

inline Derivatives operator+(Derivatives a, const Derivatives &b)
{
    a.value += b.value;
    for (int i = 0; i < 3; ++i)
        a.grad[i] += b.grad[i];
    for (int i = 0; i < 6; ++i)
        a.hess[i] += b.hess[i];
    return a;
}

inline Derivatives operator*(const Derivatives &a, const Derivatives &b)
{
    Derivatives result;
    result.value = a.value*b.value;
    int p = 0;
    for (int i = 0; i < 3; ++i)
    {
        result.grad[i] = a.grad[i]*b.value+a.value*b.grad[i];
        for (int j = i; j < 3; ++j, ++p)
            result.hess[p] = a.hess[p]*b.value+a.value*b.hess[p]
                           + a.grad[i]*b.grad[j]+a.grad[j]*b.grad[i];
    }
    return result;
}

inline int index(int l, int m)
{
    return l*l+(m < 0 ? -2*m : (m > 0 ? 2*m-1 : 0));
}

inline void harmonics(int lmax, const std::array<double, 3> &r, std::vector<Derivatives> &y)
{
    y.resize((lmax+1)*(lmax+1));
    y[0] = Derivatives{};
    y[0].value = 1./std::sqrt(4.*std::acos(-1.));
    if (!lmax)
        return;
    Derivatives x, v, z;
    x.value = r[0];
    v.value = r[1];
    z.value = r[2];
    x.grad[0] = v.grad[1] = z.grad[2] = 1.;
    const auto r2 = x*x+v*v+z*z;
    // m>0 and m<0 store sqrt(2) times the real and imaginary parts in
    // the Condon-Shortley convention. The m=1 seed supplies sqrt(2).
    for (int m = 0; m <= lmax; ++m)
    {
        if (m)
        {
            const double c = m == 1 ? -std::sqrt(3.) : -std::sqrt((2.*m+1)/(2.*m));
            const auto &a = y[index(m-1, m-1)];
            const auto b = m == 1 ? Derivatives{} : y[index(m-1, 1-m)];
            y[index(m, m)] = c*(x*a+(-1.)*(v*b));
            y[index(m, -m)] = c*(v*a+x*b);
        }
        for (int k : {m, -m})
        {
            for (int l = m+1; l <= lmax; ++l)
            {
                const double a = std::sqrt((4.*l*l-1)/(l*l-m*m));
                auto &p = y[index(l, k)];
                p = a*(z*y[index(l-1, k)]);
                if (l > m+1)
                {
                    const double b = std::sqrt((2.*l+1)*((l-1)*(l-1)-m*m)/((2.*l-3)*(l*l-m*m)));
                    p = p+(-b)*(r2*y[index(l-2, k)]);
                }
            }
            if (!m)
                break;
        }
    }
}

inline Derivatives radial(const std::array<double, 3> &x, double r, double f, double df, double ddf)
{
    Derivatives a;
    a.value = f;
    // A smooth radial function has df(0)=0 and df(r)/r -> ddf(0).
    const double tangential = r > 0. ? df/r : ddf;
    const double anisotropy = r > 0. ? (ddf-tangential)/(r*r) : 0.;
    int p = 0;
    for (int i = 0; i < 3; ++i)
    {
        a.grad[i] = tangential*x[i];
        for (int j = i; j < 3; ++j)
            a.hess[p++] = (i == j ? tangential : 0.)+anisotropy*x[i]*x[j];
    }
    return a;
}
} // namespace solid
} // namespace pyabacus
