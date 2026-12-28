#include "ri_hessians.h"

#include "source_lcao/module_ri/lri_cv_tools.h"
#include "source_lcao/module_ri/ri_util.h"

#include <algorithm>
#include <exception>

namespace
{
using Tensor = RIHessians::Tensor;
using Hessian = RIHessians::Hessian;

Hessian zeros(const RI::Shape_Vector& shape)
{
    Hessian result;
    for (auto& h : result)
        h = Tensor(shape);
    return result;
}

// Join both fit centres, flattening only the two AO indices.
Tensor stack(const Tensor& left, const Tensor& right)
{
    const size_t width = left.shape[1] * left.shape[2];
    Tensor result({left.shape[0] + right.shape[0], width});
    std::copy_n(left.ptr(), left.shape[0] * width, result.ptr());
    std::copy_n(right.ptr(), right.shape[0] * width, result.ptr() + left.shape[0] * width);
    return result;
}

Tensor off_diagonal(const Tensor& block)
{
    const size_t n = block.shape[0], m = block.shape[1];
    Tensor result({n + m, n + m});
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < m; ++j)
            result(i, n + j) = result(n + j, i) = block(i, j);
    return result;
}
}

// Evaluate each magnetic shell as a batch. The auxiliary index order must
// agree with Matrix_Orbs11 and Matrix_Orbs21, including the reversed AO pair.
RIHessians::Hessian RIHessians::metric(int a, int b, const Point& d) const
{
    const auto& u = cv.index_abfs[a];
    const auto& v = cv.index_abfs[b];
    auto result = zeros({u.count_size, v.count_size});
    for (const auto& l : cv.m_abfs_abfs.center2_orb11_s.at(a).at(b))
        for (const auto& n : l.second)
            for (const auto& r : n.second)
                for (const auto& s : r.second)
                {
                    const auto vals = s.second.cal_hess_overlap({0, 0, 0}, d);
                    size_t index = 0;
                    for (int m = 0; m <= 2 * l.first; ++m)
                        for (int k = 0; k <= 2 * r.first; ++k, ++index)
                            for (size_t p = 0; p < result.size(); ++p)
                                result[p](u[l.first][n.first][m], v[r.first][s.first][k]) = vals[index].values[p];
                }
    return result;
}

RIHessians::Hessian RIHessians::rhs(int a, int b, const Point& d, bool reverse) const
{
    const auto& u = cv.index_abfs[a];
    const auto& v = cv.index_lcaos[a];
    const auto& w = cv.index_lcaos[b];
    auto result = zeros({u.count_size, reverse ? w.count_size : v.count_size,
                         reverse ? v.count_size : w.count_size});
    for (const auto& l : cv.m_abfslcaos_lcaos.center2_orb21_s.at(a).at(b))
        for (const auto& n : l.second)
            for (const auto& r : n.second)
                for (const auto& s : r.second)
                    for (const auto& t : s.second)
                        for (const auto& z : t.second)
                        {
                            const auto vals = z.second.cal_hess_overlap({0, 0, 0}, d);
                            size_t index = 0;
                            for (int m = 0; m <= 2 * l.first; ++m)
                                for (int k = 0; k <= 2 * r.first; ++k)
                                    for (int h = 0; h <= 2 * t.first; ++h, ++index)
                                    {
                                        const auto aux = u[l.first][n.first][m];
                                        const auto i = v[r.first][s.first][k];
                                        const auto j = w[t.first][z.first][h];
                                        for (size_t p = 0; p < result.size(); ++p)
                                            result[p](aux, reverse ? j : i, reverse ? i : j) = vals[index].values[p];
                                    }
                        }
    return result;
}

RIHessians::Hessian RIHessians::fit(int a, int b, const Point& d) const
{
    const size_t na = cv.index_abfs[a].count_size;
    const size_t i = cv.index_lcaos[a].count_size, j = cv.index_lcaos[b].count_size;
    auto result = zeros({na, i, j});
    if (a == b && d.norm() == 0.)
        return result;

    const std::map<std::string, bool> flags = {{"writable_Vws", false}, {"writable_dVws", false}};
    const auto v = cv.DPcal_V(a, b, d, flags);
    Inverse_Matrix<double> inv;
    inv.input({{cv.DPcal_V(a, a, {0, 0, 0}, flags), v},
               {v.transpose(), cv.DPcal_V(b, b, {0, 0, 0}, flags)}});
    auto dv = cv.DPcal_dV(a, b, d, flags);
    auto ddv = metric(a, b, d);
    for (auto& t : dv)
        t = off_diagonal(t);
    for (auto& t : ddv)
        t = off_diagonal(t);

    const auto& aux = cv.index_abfs;
    const auto& ao = cv.index_lcaos;
    const auto& table = cv.m_abfslcaos_lcaos;
    using Order = Matrix_Orbs21::Matrix_Order;
    const Point origin(0, 0, 0);
    const auto A = stack(table.cal_overlap_matrix<double>(a, b, origin, d, aux, ao, ao, Order::A1A2B),
                         table.cal_overlap_matrix<double>(b, a, origin, -d, aux, ao, ao, Order::A1BA2));
    auto da = table.cal_grad_overlap_matrix<double>(a, b, origin, d, aux, ao, ao, Order::A1A2B);
    const auto rev = table.cal_grad_overlap_matrix<double>(b, a, origin, -d, aux, ao, ao, Order::A1BA2);
    for (size_t x = 0; x < 3; ++x)
        da[x] = stack(da[x], -rev[x]);
    const auto left = rhs(a, b, d, false), right = rhs(b, a, -d, true);

    const double cutoff = cv.p_info_ri ? cv.p_info_ri->Cs_inv_thr : 0.;
    std::array<Tensor, 3> di, dc;
    Tensor c;
    if (cutoff > 0.)
        di = inv.cal_inverse_with_derivatives(dv, cutoff, &ddv); // ddv now holds the inverse Hessian
    else
    {
        inv.cal_inverse(Inverse_Matrix<double>::Method::potrf);
        c = inv.output() * A;
        for (size_t x = 0; x < 3; ++x)
            dc[x] = inv.output() * (da[x] - dv[x] * c);
    }
    const auto inverse = inv.output();
    size_t p = 0;
    for (size_t x = 0; x < 3; ++x)
        for (size_t y = x; y < 3; ++y, ++p)
        {
            const auto dda = stack(left[p], right[p]);
            const auto h = cutoff > 0.
                ? inverse * dda + di[x] * da[y] + di[y] * da[x] + ddv[p] * A
                : inverse * (dda - ddv[p] * c - dv[x] * dc[y] - dv[y] * dc[x]);
            std::copy_n(h.ptr(), na * i * j, result[p].ptr());
        }
    return result;
}

RIHessians::Blocks<RIHessians::Hessian> RIHessians::compute(
    const UnitCell& cell, const Blocks<Tensor>& blocks, bool coefficients) const
{
    // Reuse the exact image list and cutoffs of the native first derivative.
    std::vector<std::pair<int, Site>> jobs;
    for (const auto& row : blocks)
        for (const auto& item : row.second)
            jobs.emplace_back(row.first, item.first);
    Blocks<Hessian> out;
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic)
    for (size_t index = 0; index < jobs.size(); ++index)
    {
        try
        {
            const int i = jobs[index].first;
            const auto& site = jobs[index].second;
            const int j = site.first;
            const int a = cell.iat2it[i], b = cell.iat2it[j];
            const Point d = cell.atoms[b].tau[cell.iat2ia[j]] - cell.atoms[a].tau[cell.iat2ia[i]]
                          + RI_Util::array3_to_Vector3(site.second) * cell.latvec;
            auto value = coefficients ? fit(a, b, d) : metric(a, b, d);
#pragma omp critical(ri_hessian_output)
            out[i][site] = std::move(value);
        }
        catch (...)
        {
#pragma omp critical(ri_hessian_error)
            error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
    return out;
}
