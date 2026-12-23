#include "compute_helper.h"

#include <librpa_enums.h>
#include "librpa_compute.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <set>
#include <string>

#include "../core/dielecmodel.h"
#include "../core/epsilon.h"
#include "../core/meanfield_mpi.h"
#include "../math/utils_matrix_mpi.h"
#include "../core/native_velocity.h"
#include "../mpi/collective_stage.h"
#include "dataset_helper.h"
#include "../io/global_io.h"
#include "instance_manager.h"
#include "../io/stl_io_helper.h"
#include "../utils/error.h"
#include "../utils/profiler.h"

namespace librpa_int::api
{

// Build a deduplicated list of requested k-points across ranks. This lets
// extraction APIs exchange only the k-resolved quantities callers asked for.
std::vector<int> collect_requested_iks(const MpiCommHandler &comm_h, const int n_kpts_this,
                                       const int *iks_this, const int n_kpoints)
{
    std::vector<int> nks_all(comm_h.nprocs, 0);
    nks_all[comm_h.myid] = n_kpts_this;
    comm_h.allreduce(MPI_IN_PLACE, nks_all.data(), comm_h.nprocs, MPI_SUM);

    const int nk_max = *std::max_element(nks_all.cbegin(), nks_all.cend());
    if (nk_max == 0) return {};

    std::vector<int> iks_all(comm_h.nprocs * nk_max, -1);
    int bad_ik_local = 0;
    int bad_ik_value_local = -1;
    for (int i = 0; i != n_kpts_this; ++i)
    {
        const int ik = iks_this[i];
        if (ik < 0 || ik >= n_kpoints)
        {
            bad_ik_local = 1;
            bad_ik_value_local = ik;
            continue;
        }
        iks_all[comm_h.myid * nk_max + i] = ik;
    }

    int bad_ik = 0;
    int bad_ik_value = -1;
    comm_h.allreduce(&bad_ik_local, &bad_ik, 1, MPI_MAX);
    comm_h.allreduce(&bad_ik_value_local, &bad_ik_value, 1, MPI_MAX);
    if (bad_ik)
        throw LIBRPA_RUNTIME_ERROR("requested k-point index out of range: " +
                                  std::to_string(bad_ik_value));

    comm_h.allreduce(MPI_IN_PLACE, iks_all.data(), static_cast<int>(iks_all.size()), MPI_MAX);

    std::set<int> unique_iks;
    for (int pid = 0; pid != comm_h.nprocs; ++pid)
    {
        for (int i = 0; i != nks_all[pid]; ++i)
        {
            unique_iks.insert(iks_all[pid * nk_max + i]);
        }
    }
    return {unique_iks.cbegin(), unique_iks.cend()};
}

AtomPairBvKRemap<atom_t> build_band_bvk_remap(const Atoms &atoms,
                                              const PeriodicBoundaryData &pbc,
                                              const int remap_convention)
{
    using global::ofs_myid;

    if (remap_convention != 0 && remap_convention != 1)
        throw LIBRPA_RUNTIME_ERROR("Invalid BvK remap convention: " + std::to_string(remap_convention));

    const bool is_ready = pbc.is_latt_set() && atoms.is_set() && atoms.is_frac_set() && !pbc.Rlist.empty();
    AtomPairBvKRemap<atom_t> remap;
    if (is_ready)
    {
        remap.build(atoms.coords_frac, pbc.Rlist, pbc.period, pbc.latvec, remap_convention);
    }

    ofs_myid << "Final BvK remapping for band interpolation:\n";
    ofs_myid << "| remap convention  : " << remap_convention << "\n";
    ofs_myid << "| input ready       : " << (is_ready ? "true" : "false") << "\n";
    ofs_myid << "| lattice set       : " << (pbc.is_latt_set() ? "true" : "false") << "\n";
    ofs_myid << "| atoms set         : " << (atoms.is_set() ? "true" : "false") << "\n";
    ofs_myid << "| atom frac set     : " << (atoms.is_frac_set() ? "true" : "false") << "\n";
    ofs_myid << "| period            : " << pbc.period << "\n";
    ofs_myid << "| Rlist size        : " << pbc.Rlist.size() << "\n";
    ofs_myid << "| atom-pair entries : " << remap.size() << "\n";
    for (const auto &[atom_pair, R_map]: remap.data())
    {
        for (const auto &[R, R_bvks]: R_map)
        {
            // Only print 1-to-1 remapping with debug
            if (R_bvks.size() < 2 && !global::should_output(LIBRPA_VERBOSE_DEBUG)) continue;
            ofs_myid << "| " << atom_pair << " " << R << " -> " << R_bvks << "\n";
        }
    }
    ofs_myid << std::flush;
    return remap;
}

}

namespace
{
using namespace librpa_int;

void append_matrix(std::vector<double> &values, const Matz &matrix)
{
    for (int row = 0; row < matrix.nr(); ++row)
        for (int column = 0; column < matrix.nc(); ++column)
        {
            const auto value = matrix(row, column);
            values.push_back(value.real());
            values.push_back(value.imag());
        }
}

const double *copy_optical_buffer(const std::vector<double> &values)
{
    if (values.empty()) return nullptr;
    auto buffer = std::make_unique<double[]>(values.size());
    std::copy(values.begin(), values.end(), buffer.get());
    return buffer.release();
}
}  // namespace

LibrpaOpticalResult *librpa_get_optical_result(const LibrpaHandler *h)
{
    const auto ds = librpa_int::api::get_dataset_instance(h);
    if (!ds->p_headwing) throw LIBRPA_RUNTIME_ERROR("Analytic head/wing is not initialized");
    std::unique_ptr<LibrpaOpticalResult, decltype(&librpa_delete_optical_result)> result(
        new LibrpaOpticalResult{}, librpa_delete_optical_result);
    auto &view = *result;
    std::vector<double> velocity, head, wing;
    view.n_spins = ds->mf.get_n_spins();
    view.n_kpoints = ds->mf.get_n_kpoints();
    view.n_states = ds->mf.get_n_states();
    for (const auto &spin : ds->velocity_matrix)
        for (const auto &k : spin)
            for (const auto &axis : k)
                for (int row = 0; row < axis.nr; ++row)
                    for (int column = 0; column < axis.nc; ++column)
                    {
                        velocity.push_back(axis(row, column).real());
                        velocity.push_back(axis(row, column).imag());
                    }
    const auto &frequencies = ds->p_headwing->get_frequency_nodes();
    view.n_frequencies = frequencies.size();
    const auto &heads = ds->p_headwing->get_head_tensors();
    const auto &wings = ds->p_headwing->get_wing_auxiliary();
    if (!heads.empty())
    {
        view.head_rows = heads.front().nr();
        view.head_columns = heads.front().nc();
        for (const auto &matrix : heads) append_matrix(head, matrix);
    }
    if (!wings.empty())
    {
        view.wing_rows = wings.front().nr();
        view.wing_columns = wings.front().nc();
        for (const auto &matrix : wings) append_matrix(wing, matrix);
    }
    view.velocity_ri = copy_optical_buffer(velocity);
    view.frequencies_ha = copy_optical_buffer(frequencies);
    view.head_ri = copy_optical_buffer(head);
    view.wing_ri = copy_optical_buffer(wing);
    return result.release();
}

LibrpaOpticalView librpa_get_optical_view(const LibrpaOpticalResult *result)
{
    if (!result) throw LIBRPA_INVALID_ARGUMENT("Optical result must not be null");
    return *result;
}

void librpa_delete_optical_result(LibrpaOpticalResult *result)
{
    if (!result) return;
    delete[] result->velocity_ri;
    delete[] result->frequencies_ha;
    delete[] result->head_ri;
    delete[] result->wing_ri;
    delete result;
}

namespace
{
// Nonzeros of one dense root operator.
std::vector<LibrpaLocalizedEntry> collect_entries(const LibrpaLocalizedOperator &input,
                                                  const int dimension)
{
    if (input.dimension != dimension || input.n_blocks <= 0 || !input.blocks)
        throw LIBRPA_INVALID_ARGUMENT("Native operator dimensions or blocks are incomplete");
    std::vector<LibrpaLocalizedEntry> entries;
    std::set<std::array<int, 3>> translations;
    for (int block = 0; block < input.n_blocks; ++block)
    {
        const auto &source = input.blocks[block];
        if (!source.values_ri || (source.row_major != 0 && source.row_major != 1))
            throw LIBRPA_INVALID_ARGUMENT("Native operator storage is invalid");
        const auto &r = source.translation;
        if (!translations.insert({r[0], r[1], r[2]}).second)
            throw LIBRPA_INVALID_ARGUMENT("Native operator repeats a lattice translation");
        const double *value = source.values_ri;
        for (int i = 0; i < dimension; ++i)
            for (int j = 0; j < dimension; ++j, value += 2)
                if (value[0] != 0.0 || value[1] != 0.0)
                    entries.push_back({source.row_major ? i : j, source.row_major ? j : i,
                                       {r[0], r[1], r[2]}, {value[0], value[1]}});
    }
    return entries;
}
}  // namespace

void librpa_prepare_native_velocity(LibrpaHandler *h, const LibrpaOptions *p_opts,
                                    const LibrpaNativeVelocityInput *root_input,
                                    int prepare_optical)
{
    using namespace librpa_int;
    const auto ds = api::get_dataset_instance(h);
    const int n = ds->mf.get_n_states(), n_spins = ds->mf.get_n_spins();
    std::array<std::vector<LibrpaLocalizedEntry>, 4> storage;
    std::vector<std::vector<LibrpaLocalizedEntry>> hamiltonian_storage(n_spins);
    std::vector<LibrpaLocalizedEntries> hamiltonian(n_spins);
    LibrpaDistributedVelocityInput input{};
    collective_all_stage(
        ds->comm_h, "Native velocity root input",
        [&]
        {
            input.dimension = n;
            input.n_spins = n_spins;
            input.hamiltonian = hamiltonian.data();
            if (!ds->comm_h.is_root()) return;
            if (!root_input || root_input->n_spins != n_spins || !root_input->hamiltonian)
                throw LIBRPA_INVALID_ARGUMENT(
                    "Native operators do not match the complete SCF frame");
            const auto collect = [n](const LibrpaLocalizedOperator &source,
                                     std::vector<LibrpaLocalizedEntry> &entries)
            {
                entries = collect_entries(source, n);
                return LibrpaLocalizedEntries{entries.size(), entries.data()};
            };
            input.overlap = collect(root_input->overlap, storage[3]);
            for (int axis = 0; axis < 3; ++axis)
                input.position[axis] = collect(root_input->position[axis], storage[axis]);
            for (int spin = 0; spin < n_spins; ++spin)
                hamiltonian[spin] =
                    collect(root_input->hamiltonian[spin], hamiltonian_storage[spin]);
            input.inplane_area_bohr2 = root_input->inplane_area_bohr2;
            input.auxiliary_monopole_norm_squared = root_input->auxiliary_monopole_norm_squared;
        });
    librpa_prepare_native_velocity_distributed(h, p_opts, &input, prepare_optical);
}

void librpa_prepare_native_velocity_distributed(LibrpaHandler *h, const LibrpaOptions *p_opts,
                                                const LibrpaDistributedVelocityInput *local_input,
                                                int prepare_optical)
{
    using namespace librpa_int;
    const auto ds = api::get_dataset_instance(h);
    const auto &comm = ds->comm_h;
    collective_all_stage(
        comm, "Native velocity options",
        [&]
        {
            if (!p_opts || !local_input)
                throw LIBRPA_INVALID_ARGUMENT(
                    "Native velocity requires numerical options and operator input");
            if (p_opts->option_dielect_func != 3 && p_opts->option_dielect_func != 4 &&
                p_opts->option_dielect_func != 53)
                throw LIBRPA_INVALID_ARGUMENT(
                    "Native velocity API options must use numerical values 3/4/53");
            if (prepare_optical && p_opts->replace_w_head != LIBRPA_SWITCH_ON)
                throw LIBRPA_INVALID_ARGUMENT(
                    "Native optical preparation requires replace_w_head enabled");
        });
    const auto &opts = *p_opts;
    // Velocity, frame and optical object belong to the inputs that built them.
    ds->invalidate_native_headwing_frame();
    ds->velocity_matrix.clear();

    const SymmetryContext *symmetry = nullptr;
    collective_all_stage(
        comm, "Native magnetic velocity frame",
        [&]
        {
            if (ds->mf.get_n_kpoints() == ds->pbc.get_n_cells_bvk()) return;
            // A symmetry-reduced SCF grid is accepted whenever the k-stars can
            // restore the full mesh; the expansion below supplies the frame that
            // the per-k differentiation needs.
            initialize_symmetry_context(*ds, true);
            require_symmetry_shell_layouts(*ds, "native IBZ head/wing");
            symmetry = &ds->symmetry_context;
        });
    // A symmetry-reduced SCF grid cannot feed the head/wing velocity directly: the
    // per-k blocks only exist on the IBZ representatives. Expand the loaded
    // eigenframe to the full mesh first, exactly as QSGW does for its reference
    // state, then differentiate H/S/r in that full frame. No eigenproblem is
    // solved, and the caller keeps its own IBZ mean field for P0 and W.
    // TODO(memory): the expanded full-grid wavefunctions are still replicated on
    // every rank. Expand them on the k-group grids to remove that copy.
    MeanField headwing_meanfield;
    PeriodicBoundaryData headwing_pbc;
    bool use_full_bz_frame = false;
    if (symmetry != nullptr)
    {
        MeanField replicated = ds->mf;
        // The expansion needs complete AO x band blocks; a k-point-parallel
        // layout can split them across the ranks of a k group.
        if (ds->eigvecs_kpara_2d_ready())
        {
            int failed = 0;
            try
            {
                redistribute_meanfield_eigvecs_kblacs(replicated, ds->scfk_blacs_ctxt,
                                                      ds->desc_wfc_kb, ds->desc_wfc_kb_full,
                                                      "native head/wing");
            }
            catch (const std::exception &)
            {
                failed = 1;
            }
            // Each k-group reports on its own communicator; agree on the whole
            // handler before any rank enters the next collective.
            int any_failed = 0;
            comm.allreduce(&failed, &any_failed, 1, MPI_MAX);
            if (any_failed)
                throw LIBRPA_RUNTIME_ERROR(
                    "Native head/wing cannot replicate the split k-point-parallel "
                    "wave-function blocks");
        }
        for (int ispin = 0; ispin < replicated.get_n_spins(); ++ispin)
            for (int ispinor = 0; ispinor < replicated.get_n_spinor(); ++ispinor)
                for (int ik = 0; ik < replicated.get_n_kpoints(); ++ik)
                {
                    auto *local = replicated.find_wfc(ispin, ispinor, ik);
                    const bool complete = local != nullptr &&
                                          local->nr == replicated.get_n_states() &&
                                          local->nc == replicated.get_n_aos();
                    const int owner = find_mpi_owner_rank(complete, comm.comm);
                    if (owner < 0)
                        throw LIBRPA_RUNTIME_ERROR(
                            "Native IBZ expansion is missing a complete source WFC block");
                    auto &block = replicated.get_eigenvectors()[ispin][ispinor][ik];
                    broadcast_ComplexMatrix(block, owner, comm.comm);
                }
        const auto expanded =
            expand_symmetry_meanfield(replicated, ds->basis_wfc, ds->pbc, *symmetry);
        headwing_meanfield = expanded.meanfield;
        headwing_pbc = ds->pbc;
        headwing_pbc.klist = headwing_pbc.klist_full;
        headwing_pbc.kfrac_list = headwing_pbc.kfrac_list_full;
        headwing_pbc.weight_k.assign(
            static_cast<std::size_t>(headwing_meanfield.get_n_kpoints()),
            1.0 / static_cast<double>(headwing_meanfield.get_n_kpoints()));
        headwing_pbc.k_to_kfull.resize(static_cast<std::size_t>(headwing_meanfield.get_n_kpoints()));
        std::iota(headwing_pbc.k_to_kfull.begin(), headwing_pbc.k_to_kfull.end(), 0);
        headwing_pbc.kfull_to_k = headwing_pbc.k_to_kfull;
        headwing_pbc.kfull_to_k_relation.assign(
            static_cast<std::size_t>(headwing_meanfield.get_n_kpoints()), KFullToKRelation::DIRECT);
        use_full_bz_frame = true;
        if (comm.is_root())
            global::lib_printf(
                "G0W0 native velocity: expanded %d IBZ states to %d full-grid states; "
                "no eigenproblem solved\n",
                ds->mf.get_n_kpoints(), headwing_meanfield.get_n_kpoints());
    }
    // Head and wing use the k-group grids only with k-point-parallel wave functions.
    const bool kpoint_groups =
        !use_full_bz_frame &&
        (opts.use_kpara_scf_eigvec == LIBRPA_SWITCH_ON || ds->eigvecs_kpara_2d_ready());
    global::profiler.start("native_velocity", "Native velocity matrix");
    if (kpoint_groups) ds->redistribute_eigvecs_kpara_2d();
    auto result = build_native_velocity(
        use_full_bz_frame ? headwing_meanfield : ds->mf,
        use_full_bz_frame ? headwing_pbc : ds->pbc, comm, ds->blacs_h,
        kpoint_groups ? &ds->scfk_blacs_ctxt : nullptr,
        kpoint_groups ? &ds->desc_wfc_kb : nullptr, *local_input,
        global::should_output(LIBRPA_VERBOSE_DEBUG));
    ds->native_velocity = std::move(result.velocity);
    global::profiler.stop("native_velocity");
    if (use_full_bz_frame)
    {
        ds->headwing_full_bz_mf = std::move(headwing_meanfield);
        ds->headwing_full_bz_pbc = std::move(headwing_pbc);
        ds->headwing_full_bz_ready = true;
    }
    if (comm.is_root())
        global::lib_printf(
            "G0W0 native velocity: metric %.8e frame_Ha %.8e hermiticity_Ha %.8e "
            "diagonal_imag_HaBohr %.8e; SCF E/C/occupations retained\n",
            result.residuals[0], result.residuals[1], result.residuals[2], result.residuals[3]);
    std::array<double, 2> coulomb_normalization{local_input->inplane_area_bohr2,
                                                local_input->auxiliary_monopole_norm_squared};

    if (!prepare_optical) return;

    // Preserve the numerical grid/head/wing lifecycle behind the public API.
    initialize_ds_global_ddla(*ds, opts);
    initialize_ds_tfgrids(*ds, opts);
    initialize_ds_headwing(*ds, opts,
                           opts.option_dielect_func == 3 || opts.option_dielect_func == 53);
    comm.bcast(coulomb_normalization.data(), 2, 0);
    collective_all_stage(
        comm, "Native head/wing Coulomb normalization",
        [&]
        {
            if (opts.use_2d_dielectric == LIBRPA_SWITCH_ON)
            {
                const auto normalization =
                    strict_2d_coulomb_head_normalization(ds->pbc, coulomb_normalization[1]);
                const double area = coulomb_normalization[0];
                if (!std::isfinite(area) || area <= 0.0 ||
                    std::abs(normalization.inplane_area_bohr2 - area) >
                        1.0e-10 * std::max(normalization.inplane_area_bohr2, area))
                    throw LIBRPA_INVALID_ARGUMENT(
                        "Coulomb normalization area disagrees with the lattice");
                ds->p_headwing->configure_strict_2d_coulomb_head(true, coulomb_normalization[1]);
            }
            else
                ds->p_headwing->configure_strict_2d_coulomb_head(false);
        });
}
