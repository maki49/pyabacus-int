#pragma once

#include "source_base/parallel_shared_memory.h"
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace pyabacus
{
inline Parallel_Common::SharedMemoryContext table_sharing(const pybind11::object& comm)
{
    if (comm.is_none())
        return {};
#ifdef ABACUS_MPI_SHARED_MEMORY
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (!initialized || finalized)
        throw std::runtime_error("Table sharing requires mpi4py and pyabacus to use the same active MPI runtime");
    // The Fortran handle works with both integer and pointer-valued MPI_Comm.
    return Parallel_Common::SharedMemoryContext(MPI_Comm_f2c(comm.attr("py2f")().cast<MPI_Fint>()));
#else
    throw std::runtime_error("Shared tables require a build with PYABACUS_MPI or PYABACUS_RI");
#endif
}
} // namespace pyabacus
