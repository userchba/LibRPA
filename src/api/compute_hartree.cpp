#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

#include "../core/hartree.h"
#include "../core/meanfield_mpi.h"
#include "../mpi/collective_stage.h"
#include "dataset_helper.h"
#include "instance_manager.h"
#include "librpa_compute.h"
#include "options.h"

namespace
{
using namespace librpa_int;

//! The Gamma blocks of the bare Coulomb input as pairs I <= J. A pair can come as (I, J) or
//! (J, I) and on several ranks. The lowest rank keeps it.
std::map<std::pair<int, int>, matrix> hartree_coulomb_q0(Dataset& dataset,
                                                         const AtomicBasis& basis)
{
    dataset.redistribute_coulomb_blacs2ap();
    const auto& comm = dataset.comm_h;
    const int n_atoms = static_cast<int>(basis.n_atoms);
    std::vector<int> owners(static_cast<std::size_t>(n_atoms) * n_atoms, comm.nprocs);
    std::map<std::pair<int, int>, matrix> result;
    collective_all_stage(
        comm, "Hartree q=0 metric input",
        [&]
        {
            for (const auto& [i, by_j] : dataset.vq)
                for (const auto& [j, by_q] : by_j)
                    for (const auto& [q, block] : by_q)
                    {
                        if (q.norm() > 1.0e-10) continue;
                        const int row = static_cast<int>(i), column = static_cast<int>(j);
                        if (row >= n_atoms || column >= n_atoms || !block)
                            throw std::invalid_argument(
                                "Hartree q=0 block does not match the selected auxiliary basis");
                        const bool upper = row <= column;
                        matrix v(upper ? block->nr : block->nc, upper ? block->nc : block->nr);
                        for (int a = 0; a != block->nr; ++a)
                            for (int b = 0; b != block->nc; ++b)
                            {
                                const cplxdb value = (*block)(a, b);
                                // Real localized AOs and auxiliary functions have a real metric.
                                if (std::abs(value.imag()) >
                                    1.0e-10 * std::max(1.0, std::abs(value)))
                                    throw std::invalid_argument(
                                        "Hartree q=0 metric must be real in the real auxiliary "
                                        "basis");
                                (upper ? v(a, b) : v(b, a)) = value.real();
                            }
                        const auto pair = std::minmax(row, column);
                        result.insert_or_assign({pair.first, pair.second}, std::move(v));
                        owners[static_cast<std::size_t>(pair.first) * n_atoms + pair.second] =
                            comm.myid;
                    }
        });
    comm.allreduce(MPI_IN_PLACE, owners.data(), static_cast<int>(owners.size()), MPI_MIN);
    for (auto entry = result.begin(); entry != result.end();)
    {
        const auto [i, j] = entry->first;
        entry = owners[static_cast<std::size_t>(i) * n_atoms + j] == comm.myid
                    ? std::next(entry)
                    : result.erase(entry);
    }
    return result;
}
}  // namespace

void librpa_compute_hartree_ao(LibrpaHandler* handler, const LibrpaOptions* options,
                               const int n_kpoints, const int* kpoints, const int n_aos,
                               double* values_re, double* values_im)
{
    auto dataset = api::get_dataset_instance(handler);
    const auto& comm = dataset->comm_h;
    collective_all_stage(
        comm, "Hartree API input",
        [&]()
        {
            if (!options || n_kpoints < 0 ||
                (n_kpoints && (!kpoints || !values_re || !values_im)) || n_aos <= 0 ||
                n_aos != static_cast<int>(dataset->basis_wfc.nb_total))
                throw std::invalid_argument("Invalid Hartree AO output dimensions or buffers");
            if (options->use_2d_dielectric == LIBRPA_SWITCH_ON)
                throw std::invalid_argument(
                    "Periodic Hartree currently requires a bare three-dimensional Coulomb metric");
            if (dataset->basis_convention.bloch_ratom != 0)
                throw std::invalid_argument(
                    "Periodic Hartree requires the native RI translation convention and "
                    "atom-position phase 0");
            const bool has_gamma = std::any_of(dataset->pbc.klist.begin(), dataset->pbc.klist.end(),
                                               [](const auto& k) { return k.norm() < 1.0e-10; });
            if (!has_gamma)
                throw std::invalid_argument(
                    "The current Hartree Coulomb input API requires a Gamma-centred SCF grid");
            for (int i = 0; i < n_kpoints; ++i)
                if (kpoints[i] < 0 || kpoints[i] >= dataset->mf.get_n_kpoints())
                    throw std::invalid_argument(
                        "Hartree output k-point index is outside the loaded full grid");
        });
    const auto opts = resolve_linear_algebra_options(*options);
    initialize_ds_global_ddla(*dataset, opts);
    const bool shrink = opts.use_shrink_abfs == LIBRPA_SWITCH_ON;
    const auto& basis_aux = shrink ? dataset->basis_aux_shrink : dataset->basis_aux;
    HartreeInput input{hartree_coulomb_q0(*dataset, basis_aux),
                       shrink ? dataset->cs_data_shrink : dataset->cs_data};
    check_hartree_input(input, dataset->basis_wfc, basis_aux, comm);

    const StateLayout layout(dataset->blacs_h, dataset->scfk_blacs_ctxt, dataset->desc_wfc_kb);
    // Without k-point-parallel wave functions, the other tasks of this handler need them as
    // they were.
    std::optional<MeanField> original;
    if (!dataset->eigvecs_kpara_ready())
    {
        if (opts.use_kpara_scf_eigvec != LIBRPA_SWITCH_ON) original = dataset->mf;
        drop_duplicate_eigenvectors(dataset->mf, comm);
    }
    dataset->redistribute_eigvecs_kpara_2d();
    const auto density = hartree_density(layout, dataset->mf);
    if (original)
    {
        dataset->mf = std::move(*original);
        dataset->reset_scf_eigvecs_kpara_state();
    }
    const auto hartree =
        compute_hartree_ao(dataset->basis_wfc, basis_aux, input, dataset->pbc, layout, density, {},
                           {{layout, dataset->pbc.kfrac_list}})
            .front();

    // 1 for a matrix that only rank 0 needs, 2 if another rank asks for it too.
    std::vector<int> requested(layout.n_kpoints(), 0);
    for (int i = 0; i < n_kpoints; ++i) requested[kpoints[i]] = comm.is_root() ? 1 : 2;
    comm.allreduce(MPI_IN_PLACE, requested.data(), layout.n_kpoints(), MPI_MAX);
    const ArrayDesc aos = layout.aos();
    for (int k = 0; k < layout.n_kpoints(); ++k)
    {
        if (requested[k] == 0) continue;
        const cplxdb* local = layout.grid.owns_kpoint(k) ? hartree.at(k).ptr() : nullptr;
        Matz full = layout.gather(local, aos, k);
        if (requested[k] == 2)
        {
            if (!comm.is_root()) full = Matz(n_aos, n_aos, MAJOR::COL);
            comm.bcast_large(full.ptr(), full.size(), 0);
        }
        for (int item = 0; item < n_kpoints; ++item)
        {
            if (kpoints[item] != k) continue;
            for (int i = 0; i < n_aos; ++i)
                for (int j = 0; j < n_aos; ++j)
                {
                    const std::size_t index =
                        (static_cast<std::size_t>(item) * n_aos + i) * n_aos + j;
                    values_re[index] = full(i, j).real();
                    values_im[index] = full(i, j).imag();
                }
        }
    }
}
