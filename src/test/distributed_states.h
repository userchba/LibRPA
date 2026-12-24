#pragma once

// Complete state matrices for tests of StateLayout functions: distribute the
// input, call the function, and collect the result on every rank.

#include <mpi.h>

#include <functional>
#include <utility>

#include "../core/dielecmodel.h"
#include "../core/state_layout.h"
#include "../io/global_io.h"
#include "../mpi/global_mpi.h"
#include "test_backend.h"

namespace librpa_test
{

using namespace librpa_int;

class DistributedStates
{
    StateGrids grids_;

public:
    const StateLayout layout;

    explicit DistributedStates(const MeanField &mf, const MPI_Comm comm = MPI_COMM_WORLD)
        : DistributedStates(mf.get_n_kpoints(), mf.get_n_aos(), mf.get_n_states(), comm)
    {
    }
    DistributedStates(const int n_kpoints, const int n_aos, const int n_states,
                      const MPI_Comm comm = MPI_COMM_WORLD)
        : grids_(comm, n_kpoints, n_aos, n_states),
          layout((init_test_backend(grids_.world), grids_.layout()))
    {
    }

    Matz cut(const Matz &full, const ArrayDesc &desc) const
    {
        Matz local(desc.m_loc(), desc.n_loc(), MAJOR::COL);
        for (int j = 0; j < local.nc(); ++j)
            for (int i = 0; i < local.nr(); ++i)
                local(i, j) = full(desc.indx_l2g_r(i), desc.indx_l2g_c(j));
        return local;
    }
    SpinKMatrixMap distribute(const SpinKMatrixMap &full) const
    {
        SpinKMatrixMap local;
        for (const auto &[spin, by_k] : full)
        {
            local[spin];
            for (const int k : layout.grid.kpoints_local())
                if (by_k.count(k)) local[spin][k] = cut(by_k.at(k), layout.states);
        }
        return local;
    }
    MeanField distribute(const MeanField &full) const
    {
        MeanField local = full;
        local.get_eigenvectors().clear();
        for (int spin = 0; spin < full.get_n_spins(); ++spin)
            for (int spinor = 0; spinor < full.get_n_spinor(); ++spinor)
                for (const int k : layout.grid.kpoints_local())
                {
                    const auto *source = full.find_wfc(spin, spinor, k);
                    if (source == nullptr) continue;
                    ComplexMatrix block(layout.wfc.n_loc(), layout.wfc.m_loc());
                    for (int band = 0; band < block.nr; ++band)
                        for (int ao = 0; ao < block.nc; ++ao)
                            block(band, ao) = (*source)(layout.wfc.indx_l2g_c(band),
                                                        layout.wfc.indx_l2g_r(ao));
                    local.get_eigenvectors()[spin][spinor][k] = std::move(block);
                }
        return local;
    }
    DistributedVelocity distribute(const velocity_matrix_t &full) const
    {
        DistributedVelocity local;
        local.pairs = layout.states;
        local.n_lower = layout.n_states();
        local.kpoints = layout.grid.kpoints_local();
        local.blocks.resize(full.size());
        for (std::size_t spin = 0; spin < full.size(); ++spin)
        {
            local.blocks[spin].resize(full[spin].size());
            for (const int k : local.kpoints)
                for (const auto &matrix : full[spin][k])
                {
                    ComplexMatrix block(local.pairs.n_loc(), local.pairs.m_loc());
                    for (int upper = 0; upper < block.nr; ++upper)
                        for (int lower = 0; lower < block.nc; ++lower)
                            block(upper, lower) = matrix(local.pairs.indx_l2g_c(upper),
                                                         local.pairs.indx_l2g_r(lower));
                    local.blocks[spin][k].push_back(std::move(block));
                }
        }
        return local;
    }

    //! Copy the matrix of rank 0 to every rank, in column-major storage.
    Matz share(const Matz &gathered) const
    {
        Matz root = gathered.copy();
        root.swap_to_col_major();
        int size[2]{root.nr(), root.nc()};
        layout.comm().bcast(size, 2, 0);
        if (!layout.comm().is_root()) root = Matz(size[0], size[1], MAJOR::COL);
        layout.comm().bcast(root.ptr(), static_cast<int>(root.size()), 0);
        return root;
    }
    SpinKMatrixMap collect(const SpinKMatrixMap &local) const
    {
        SpinKMatrixMap full;
        for (const auto &[spin, by_k] : local)
            for (int k = 0; k < layout.n_kpoints(); ++k)
                full[spin][k] = share(layout.gather(local, spin, k));
        return full;
    }
    MeanField collect(const MeanField &local) const
    {
        MeanField full = local;
        full.get_eigenvectors().clear();
        for (int spin = 0; spin < local.get_n_spins(); ++spin)
            for (int spinor = 0; spinor < local.get_n_spinor(); ++spinor)
                for (int k = 0; k < layout.n_kpoints(); ++k)
                {
                    const Matz states = share(layout.gather(local, spin, spinor, k));
                    ComplexMatrix block(states.nc(), states.nr());
                    for (int band = 0; band < block.nr; ++band)
                        for (int ao = 0; ao < block.nc; ++ao) block(band, ao) = states(ao, band);
                    full.get_eigenvectors()[spin][spinor][k] = std::move(block);
                }
        return full;
    }
    velocity_matrix_t collect(const DistributedVelocity &local) const
    {
        velocity_matrix_t full(local.blocks.size());
        for (std::size_t spin = 0; spin < full.size(); ++spin)
            for (int k = 0; k < layout.n_kpoints(); ++k)
            {
                full[spin].emplace_back();
                for (int axis = 0; axis < 3; ++axis)
                {
                    const Matz pairs = share(layout.gather(
                        layout.grid.owns_kpoint(k) ? local.blocks[spin][k][axis].c : nullptr,
                        local.pairs, k));
                    ComplexMatrix v(pairs.nc(), pairs.nr());
                    for (int upper = 0; upper < v.nr; ++upper)
                        for (int lower = 0; lower < v.nc; ++lower)
                            v(upper, lower) = pairs(lower, upper);
                    full[spin][k].push_back(std::move(v));
                }
            }
        return full;
    }
};

inline int run_mpi_test(int argc, char **argv, const std::function<void()> &test)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io();
    int failed = 0;
    try
    {
        read_test_backend(argc, argv);
        test();
    }
    catch (const std::exception &error)
    {
        failed = 1;
        std::cerr << "rank " << global::myid_global << ": " << error.what() << std::endl;
        // Other ranks can wait in a collective call.
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return failed;
}

}  // namespace librpa_test
