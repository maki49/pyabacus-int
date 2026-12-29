#include "../utils/integral_cell.h"
#include "ri_hessians.h"

#include "../utils/table_sharing.h"
#include "source_base/sph_bessel_recursive.h"
#include "source_basis/module_ao/elem_basis_idx_orb.h"
#include "source_basis/module_nao/two_center_bundle.h"
#include "source_lcao/module_ri/conv_coulomb_pot_k.h"
#include "source_lcao/module_ri/exx_abfs_ctor_orbs.h"
#include "source_lcao/module_ri/exx_abfs_io.h"
#include "source_lcao/module_ri/lri_cv.h"
#include "source_lcao/module_ri/lri_cv_tools.h"
#include "source_lcao/module_ri/ri_util.h"

#include <RI/distribute/Divide_Atoms.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <iomanip>
#include <map>
#include <sstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>

namespace py = pybind11;

namespace
{
using Point = std::array<double, 3>;
using Image = std::array<int, 3>;
using CellImage = ModuleBase::Vector3<int>;
using Site = std::pair<int, Image>;
using Tensor = RI::Tensor<double>;
template <class Block>
using Blocks = std::map<int, std::map<Site, Block>>;
using TensorBlocks = Blocks<Tensor>;
using GradientBlocks = Blocks<std::array<Tensor, 3>>;

// The fit indexes atoms in the input order and auxiliary bases in orbital-file order.
void init_ri_sites(UnitCell &cell, const std::vector<int> &species)
{
    cell.iat2it = species;
    for (const int it : species)
    {
        if (it < 0 || it >= cell.ntype)
        {
            throw std::invalid_argument("species index outside the orbital files");
        }
        cell.iat2ia.push_back(cell.atoms[it].na++);
    }
    for (int it = 0; it < cell.ntype; ++it)
    {
        cell.atoms[it].tau.resize(cell.atoms[it].na);
    }
}

std::vector<CellImage> set_positions(
    UnitCell &cell, const std::vector<Point> &positions, const std::vector<Point> &fractional)
{
    if (positions.size() != cell.iat2it.size() || fractional.size() != positions.size())
    {
        throw std::invalid_argument("expected a position for each RI site");
    }
    std::vector<CellImage> images(positions.size());
    for (std::size_t i = 0; i < positions.size(); ++i)
    {
        const ModuleBase::Vector3<double> direct = RI_Util::array3_to_Vector3(fractional[i]);
        images[i] = pyabacus::lattice_image(direct);
        const ModuleBase::Vector3<double> cartesian = RI_Util::array3_to_Vector3(positions[i]);
        // Subtract the actual lattice translation in Bohr to retain in-cell precision.
        cell.atoms[cell.iat2it[i]].tau[cell.iat2ia[i]] = cartesian - images[i] * cell.latvec;
    }
    return images;
}

py::array tensor_view(const Tensor &tensor)
{
    // The capsule's payload is the storage owner only, independent of LibRI's tensor shape ABI.
    // pylri recognizes this versioned name only for a compatible pybind11/C++ runtime.
    using Storage = std::shared_ptr<std::valarray<double>>;
    static const char name[] = "pyabacus.ri.valarray.f64.v1." PYBIND11_INTERNALS_ID;
    std::unique_ptr<Storage> owner(new Storage(tensor.data));
    py::capsule base(owner.get(), name, [](void *p) { delete static_cast<Storage *>(p); });
    owner.release();
    std::vector<py::ssize_t> shape(tensor.shape.begin(), tensor.shape.end());
    py::array_t<double> view(shape, tensor.ptr(), base);
    view.attr("setflags")(false);
    return view;
}

py::tuple block_key(int i, const Site &site, const std::vector<CellImage> &images)
{
    const CellImage native_translation = RI_Util::array3_to_Vector3(site.second);
    const CellImage key = pyabacus::input_translation(native_translation, images.at(i), images.at(site.first));
    return py::make_tuple(i, site.first, py::make_tuple(key.x, key.y, key.z));
}

py::dict views(const TensorBlocks &blocks, const std::vector<CellImage> &images)
{
    py::dict result;
    for (const TensorBlocks::value_type &atom : blocks)
    {
        for (const TensorBlocks::mapped_type::value_type &site : atom.second)
        {
            result[block_key(atom.first, site.first, images)] = tensor_view(site.second);
        }
    }
    return result;
}

template <size_t N>
py::tuple components(const Blocks<std::array<Tensor, N>> &blocks, const std::vector<CellImage> &images)
{
    std::array<py::dict, N> result;
    for (const auto &atom : blocks)
    {
        for (const auto &site : atom.second)
        {
            const py::tuple key = block_key(atom.first, site.first, images);
            for (size_t axis = 0; axis < N; ++axis)
            {
                result[axis][key] = tensor_view(site.second[axis]);
            }
        }
    }
    return py::tuple(py::cast(result));
}

// LRI_CV memoizes tensors by relative displacement during one fit. NumPy views
// own their storage independently when the per-geometry maps are released.
struct FitCacheScope
{
    LRI_CV<double> &cv;
    ~FitCacheScope() { cv.clear_cache(); }
};

class RIIntegrator
{
  public:
    RIIntegrator(const std::array<double, 9> &lattice,
                 const std::vector<int> &species,
                 const std::vector<std::string> &orbitals,
                 const std::vector<std::string> &extra_aux,
                 double fock_weight,
                 double erfc_weight,
                 double omega,
                 const std::string &correction,
                 double ecut,
                 double dk,
                 double dr,
                 double rmax,
                 double kmesh_times,
                 double rmesh_times,
                 double pca_threshold,
                 double cs_inv_thr,
                 const py::object &comm)
    {
        using Ctor = Exx_Abfs::Construct_Orbs;
        const auto sharing = pyabacus::table_sharing(comm);
        atoms_.resize(orbitals.size());
        const std::size_t nat = species.size();
        pyabacus::init_integral_cell(cell_, atoms_, nat, lattice);
        init_ri_sites(cell_, species);
        TwoCenterBundle bundle;
        bundle.build_orb(cell_.ntype, orbitals.data(), "");
        LCAO_Orbitals orb;
        // The RI interpolator tabulates its own radial derivatives.
        bundle.to_LCAO_Orbitals(orb, ecut, dk, dr, rmax, false, false);
        using OrbitalSet = std::vector<std::vector<std::vector<Numerical_Orbital_Lm>>>;
        OrbitalSet lcaos = Ctor::change_orbs(orb, kmesh_times);
        Ctor::filter_empty_orbs(lcaos);
        OrbitalSet abfs = Ctor::abfs_same_atom(cell_, orb, lcaos, kmesh_times, pca_threshold);
        if (!extra_aux.empty())
        {
            abfs = Exx_Abfs::IO::construct_abfs(abfs, orb, extra_aux, kmesh_times);
        }
        Ctor::filter_empty_orbs(abfs);
        // Use the same native L,N,M -> tensor-axis index as LRI_CV::set_orbitals.
        // Extra functions and PCA filtering can change every radial multiplicity.
        namespace Basis = ModuleBase::Element_Basis_Index;
        const auto axes = Basis::construct_index(Basis::construct_range(abfs));
        for (const auto &axis : axes)
        {
            indices_.emplace_back(axis.count_size);
            for (std::size_t l = 0; l < axis.size(); ++l)
            {
                for (std::size_t n = 0; n < axis[l].N; ++n)
                {
                    for (std::size_t slot = 0; slot < axis[l].M; ++slot)
                    {
                        const int m = static_cast<int>((slot + 1) / 2) * (slot % 2 ? 1 : -1);
                        indices_.back()[axis[l][n][slot]] = {static_cast<int>(l), static_cast<int>(n), m};
                    }
                }
            }
        }
        using Type = Conv_Coulomb_Pot_K::Coulomb_Type;
        // Fit the three-center integrals and metric with the same mixed interaction.
        CoulombParam params;
        auto add = [&](Type type, double weight) {
            if (weight == 0.0)
                return;
            std::ostringstream coefficient;
            coefficient << std::setprecision(17) << weight;
            params[type].emplace_back();
            auto &term = params[type].back();
            term["alpha"] = coefficient.str();
            term["singularity_correction"] = correction;
            term["omega"] = ModuleBase::GlobalFunc::TO_STRING(omega);
            if (correction == "spencer")
            {
                const double cutoff = RI_Util::spencer_cutoff(cell_.omega, 1);
                term["Rcut"] = ModuleBase::GlobalFunc::TO_STRING(cutoff);
            }
        };
        add(Type::Fock, fock_weight);
        add(Type::Erfc, erfc_weight);
        OrbitalSet convolved = Conv_Coulomb_Pot_K::cal_orbs_ccp(abfs, params, rmesh_times);
        info_.Cs_inv_thr = cs_inv_thr;
        cv_->set_info_ri(&info_);
        std::shared_ptr<ORB_gaunt_table> gaunt = std::make_shared<ORB_gaunt_table>();
        const double kernel_support = Conv_Coulomb_Pot_K::spencer_support_radius(params);
        cv_->set_orbitals(cell_, orb, lcaos, abfs, convolved, kmesh_times, gaunt, true, false,
                          sharing, kernel_support);
        shared_table_bytes_ = sharing.shared_bytes();
        // The radial tables now contain all values needed by the fit.
        for (ModuleBase::Sph_Bessel_Recursive::D2 &table : ModuleBase::Sph_Bessel_Recursive_Pool::D2::sb_pool)
        {
            table.release_workspace();
        }
        const double v_range = 1 + rmesh_times;
        const std::vector<double> cutoffs = orb.cutoffs();
        v_period_ = LRI_CV_Tools::cal_latvec_range<int>(v_range, cell_, cutoffs);
        c_period_ = LRI_CV_Tools::cal_latvec_range<int>(2, cell_, cutoffs);
    }

    RIIntegrator(const RIIntegrator &) = delete;
    RIIntegrator &operator=(const RIIntegrator &) = delete;

    std::size_t shared_table_bytes() const { return shared_table_bytes_; }

    void close()
    {
        // Destroy the orbital tables and release their MPI windows together.
        cv_.reset();
        shared_table_bytes_ = 0;
    }

    const std::vector<std::array<int, 3>> &auxiliary_indices(std::size_t type) const
    {
        return indices_.at(type);
    }

    py::tuple compute(const std::vector<Point> &positions, const std::vector<Point> &fractional,
                      bool derivatives, int rank, int size, bool hessians)
    {
        if (!cv_)
        {
            throw std::runtime_error("RIIntegrator is closed");
        }
        if (rank < 0 || rank >= size)
        {
            throw std::invalid_argument("RI partition requires 0 <= rank < size");
        }
        const std::vector<CellImage> images = set_positions(cell_, positions, fractional);
        const FitCacheScope cache_scope{*cv_};
        std::vector<int> centers(cell_.nat);
        std::iota(centers.begin(), centers.end(), 0);
        const std::vector<int> local_centers = RI::Divide_Atoms::divide_atoms(rank, size, centers);
        const std::vector<Site> v_sites = RI::Divide_Atoms::divide_atoms(0, 1, centers, v_period_);
        const TensorBlocks vs = cv_->cal_Vs(cell_, local_centers, v_sites, {{"writable_Vws", true}});
        GradientBlocks dvs;
        if (derivatives)
        {
            dvs = cv_->cal_dVs(cell_, local_centers, v_sites, {{"writable_dVws", true}});
        }
        const std::vector<Site> c_sites = RI::Divide_Atoms::divide_atoms(0, 1, centers, c_period_);
        const std::map<std::string, bool> flags = {{"cal_dC", derivatives}, {"writable_Cws", true},
            {"writable_dCws", true}, {"writable_Vws", false}, {"writable_dVws", false}};
        const std::pair<TensorBlocks, GradientBlocks> cs = cv_->cal_Cs_dCs(cell_, local_centers, c_sites, flags);
        auto result = py::make_tuple(views(cs.first, images), views(vs, images),
                                     components(cs.second, images), components(dvs, images));
        if (!hessians)
            return result;
        RIHessians second(*cv_);
        const auto ddc = second.compute(cell_, cs.first, true);
        const auto ddv = second.compute(cell_, vs, false);
        return py::make_tuple(result[0], result[1], result[2], result[3],
                              components(ddc, images), components(ddv, images));
    }

  private:
    std::vector<std::vector<std::array<int, 3>>> indices_;
    // The cell borrows atoms_. The native interpolators borrow cell_.lat0 and info_.
    std::vector<Atom> atoms_;
    UnitCell cell_;
    Exx_Info_RI info_;
    std::unique_ptr<LRI_CV<double>> cv_ = std::make_unique<LRI_CV<double>>();
    std::size_t shared_table_bytes_ = 0;
    Image c_period_;
    Image v_period_;
};
} // namespace

PYBIND11_MODULE(_ri, module)
{
    py::class_<RIIntegrator>(module, "_RIIntegrator")
        .def(py::init<const std::array<double, 9> &, const std::vector<int> &, const std::vector<std::string> &,
                      const std::vector<std::string> &, double, double, double, const std::string &, double, double, double,
                      double, double, double, double, double, const py::object &>())
        .def_property_readonly("shared_table_bytes", &RIIntegrator::shared_table_bytes)
        .def("close", &RIIntegrator::close)
        .def("auxiliary_indices", &RIIntegrator::auxiliary_indices)
        .def("compute", &RIIntegrator::compute);
}
