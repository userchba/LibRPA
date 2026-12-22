#include "native_velocity.h"
#include "gamma_optics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

#include "../io/global_io.h"
#include "../math/la_connector.h"
#include "../math/scalapack_connector.h"
#include "../mpi/collective_stage.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/profiler.h"
#include "headwing_velocity.h"

#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP))
#include <ddla/ddla_vector.h>
#endif

namespace librpa_int
{
namespace { thread_local GammaOptics *current_optics = nullptr; }

GammaOptics *GammaOptics::active() { return current_optics; }

GammaOptics::Scope::Scope(GammaOptics &data)
{
    if (current_optics) throw std::logic_error("Nested Gamma optical preparation");
    current_optics = &data;
}
GammaOptics::Scope::~Scope() { current_optics = nullptr; }
}

namespace
{
using namespace librpa_int;

LocalizedMatrix decode_operator(const LibrpaLocalizedOperator &input, int dimension)
{
    if (dimension <= 0 || input.dimension != dimension || input.n_blocks <= 0 || !input.blocks)
        throw LIBRPA_INVALID_ARGUMENT("Native operator dimensions or blocks are incomplete");
    LocalizedMatrix result;
    for (int block = 0; block < input.n_blocks; ++block)
    {
        const auto &source = input.blocks[block];
        if (!source.values_ri || (source.row_major != 0 && source.row_major != 1))
            throw LIBRPA_INVALID_ARGUMENT("Native operator storage is invalid");
        Matz matrix(dimension, dimension, source.row_major ? MAJOR::ROW : MAJOR::COL);
        cplxdb *target = matrix.ptr();
        const double *values = source.values_ri;
        const std::size_t size = matrix.size();
#pragma omp parallel for schedule(static)
        for (std::size_t i = 0; i < size; ++i) target[i] = {values[2 * i], values[2 * i + 1]};
        const Vector3_Order<int> translation{source.translation[0], source.translation[1],
                                             source.translation[2]};
        if (!result.emplace(translation, std::move(matrix)).second)
            throw LIBRPA_INVALID_ARGUMENT("Native operator repeats a lattice translation");
    }
    return result;
}

// Largest |A(i, j) - conj(A(j, i))| of a square matrix.
double hermiticity_residual(const Matz &a)
{
    const int n = a.nr();
    double residual = 0.0;
#pragma omp parallel for schedule(dynamic) reduction(max : residual)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j)
            residual = std::max(residual, std::abs(a(i, j) - std::conj(a(j, i))));
    return residual;
}

// Column-major copy of a row-major square matrix, by cache tiles.
Matz column_major_copy(const Matz &a)
{
    constexpr int tile = 64;
    const int n = a.nr();
    Matz out(n, n, MAJOR::COL);
    const cplxdb *source = a.ptr();
    cplxdb *target = out.ptr();
#pragma omp parallel for schedule(static)
    for (int jb = 0; jb < n; jb += tile)
        for (int ib = 0; ib < n; ib += tile)
            for (int i = ib; i < std::min(ib + tile, n); ++i)
                for (int j = jb; j < std::min(jb + tile, n); ++j)
                    target[static_cast<std::size_t>(j) * n + i] =
                        source[static_cast<std::size_t>(i) * n + j];
    return out;
}

// Whether two grids place every rank of one communicator group identically.
bool same_grid(const BlacsCtxtHandler &a, const BlacsCtxtHandler &b)
{
    if (a.nprows != b.nprows || a.npcols != b.npcols || a.layout != b.layout ||
        a.myprow != b.myprow || a.mypcol != b.mypcol)
        return false;
    int relation = MPI_UNEQUAL;
    MPI_Comm_compare(a.comm(), b.comm(), &relation);
    return relation == MPI_IDENT || relation == MPI_CONGRUENT;
}

struct NativeInputs
{
    HeadwingAoOperators operators;
    std::vector<LocalizedMatrix> hamiltonians;
    std::array<double, 2> coulomb_normalization{};
};

// Collective: validates the frame and k weights on every rank, sizes the packed
// velocity everywhere and decodes the AO operators on the root only.
void load_native_inputs(const MeanField &mf, const PeriodicBoundaryData &pbc,
                        const MpiCommHandler &comm, const LibrpaNativeVelocityInput *root_input,
                        const SymmetryContext *symmetry, NativeInputs &inputs,
                        std::vector<cplxdb> &velocity)
{
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    const int nao = mf.get_n_aos(), nspinor = mf.get_n_spinor();
    const std::size_t count = static_cast<std::size_t>(ns) * nk * 3 * n * n;
    auto &operators = inputs.operators;
    auto &hamiltonians = inputs.hamiltonians;
    auto &coulomb_normalization = inputs.coulomb_normalization;
    collective_all_stage(
        comm, "G0W0 native velocity input",
        [&]
        {
            const auto period = pbc.period;
            const long long nk_full = static_cast<long long>(period.x) * period.y * period.z;
            const bool collinear = nspinor == 1 && (ns == 1 || ns == 2);
            const bool spinor = nspinor == 2 && ns == 1;
            if ((!collinear && !spinor) || n <= 0 || nao * nspinor != n)
                throw LIBRPA_RUNTIME_ERROR(
                    "G0W0 native velocity requires one/two collinear spins or one two-component "
                    "spinor channel and complete AO-spinor/band frames");
            if (nk <= 0 || static_cast<int>(pbc.kfrac_list.size()) != nk ||
                static_cast<int>(pbc.weight_k.size()) != nk)
                throw LIBRPA_RUNTIME_ERROR(
                    "G0W0 native velocity requires matching SCF k points and weights");
            const bool reduced_grid = nk != nk_full;
            if (reduced_grid &&
                (!spinor || !symmetry || symmetry->kstars.size() != static_cast<std::size_t>(nk) ||
                 symmetry->count_kstar_members() != static_cast<std::size_t>(nk_full) ||
                 symmetry->spin_operations.empty()))
                throw LIBRPA_RUNTIME_ERROR(
                    "IBZ native SOC velocity requires magnetic k-stars covering the full mesh");
            for (int ik = 0; ik != nk; ++ik)
            {
                const auto weight = pbc.weight_k[ik];
                const double expected =
                    reduced_grid
                        ? static_cast<double>(find_symmetry_kstar_for_ibz_kpoint(
                                                  *symmetry, pbc.kfrac_list[ik]).members.size()) /
                              nk_full
                        : 1.0 / nk;
                if (!std::isfinite(weight) || std::abs(weight - expected) > 1e-8)
                    throw LIBRPA_RUNTIME_ERROR(
                        "G0W0 native velocity k weights disagree with the full-mesh star counts");
            }
            // The broadcast is chunked, so the packed buffer is not limited to
            // the MPI int count.
            if (auto *opt = GammaOptics::active())
            {
                if (ns != 1 || nk != 1 || nspinor != 1 || opt->layout.m() != n ||
                    opt->layout.n() != n || (comm.is_root() && !root_input))
                    throw LIBRPA_INVALID_ARGUMENT("Unexpected distributed Gamma optical frame");
                if (comm.is_root())
                    coulomb_normalization = {root_input->inplane_area_bohr2,
                                              root_input->auxiliary_monopole_norm_squared};
                return;
            }
            velocity.resize(count);
            if (!comm.is_root()) return;
            if (!root_input || root_input->n_spins != ns || !root_input->hamiltonian ||
                root_input->overlap.dimension != n)
                throw LIBRPA_INVALID_ARGUMENT(
                    "Native operators do not match the complete SCF frame");
            operators.dimension = n;
            operators.overlap = decode_operator(root_input->overlap, n);
            for (int axis = 0; axis < 3; ++axis)
                operators.position[axis] = decode_operator(root_input->position[axis], n);
            for (int spin = 0; spin < ns; ++spin)
                hamiltonians.push_back(decode_operator(root_input->hamiltonian[spin], n));
            coulomb_normalization = {root_input->inplane_area_bohr2,
                                     root_input->auxiliary_monopole_norm_squared};
        });
}

}  // namespace

librpa_int::NativeVelocityResult librpa_int::build_native_velocity(
    const MeanField &mf, const PeriodicBoundaryData &pbc, const MpiCommHandler &comm,
    const LibrpaNativeVelocityInput *root_input, const SymmetryContext *symmetry)
{
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    const int nao = mf.get_n_aos(), nspinor = mf.get_n_spinor();
    NativeVelocityResult result;
    auto &velocity = result.velocity;
    NativeInputs inputs;
    load_native_inputs(mf, pbc, comm, root_input, symmetry, inputs, velocity);
    const auto &operators = inputs.operators;
    const auto &hamiltonians = inputs.hamiltonians;
    const auto &coulomb_normalization = inputs.coulomb_normalization;

    auto &residuals = result.residuals;
    for (int spin = 0; spin < ns; ++spin)
        for (int ik = 0; ik < nk; ++ik)
        {
            Matz ket, component;
            collective_all_stage(comm, "G0W0 native eigenframe shape",
                                 [&]
                                 {
                                     ket = Matz(n, n, MAJOR::ROW);
                                     component = Matz(nao, n, MAJOR::ROW);
                                 });
            for (int spinor = 0; spinor < nspinor; ++spinor)
            {
                const auto *wfc = mf.find_wfc(spin, spinor, ik);
                collective_all_stage(
                    comm, "G0W0 native eigenframe component shape",
                    [&]
                    {
                        if (wfc != nullptr && wfc->size != 0 && (wfc->nr != n || wfc->nc != nao))
                            throw LIBRPA_RUNTIME_ERROR(
                                "G0W0 native velocity found a partial SCF spinor block");
                    });
                const int owner = find_mpi_owner_rank(wfc != nullptr && wfc->size != 0, comm.comm);
                if (owner < 0)
                    throw LIBRPA_RUNTIME_ERROR(
                        "G0W0 native velocity is missing a SCF spinor block");
                collective_all_stage(comm, "G0W0 native eigenframe transfer",
                                     [&]
                                     {
                                         if (comm.myid != owner) return;
                                         // MeanField has band rows, spatial AO columns. Native
                                         // H/S/r use AO-major, spinor-minor ket rows.
                                         for (int ao = 0; ao < nao; ++ao)
                                             for (int band = 0; band < n; ++band)
                                                 component(ao, band) = (*wfc)(band, ao);
                                     });
                comm.bcast(component.ptr(), nao * n, owner);
                for (int ao = 0; ao < nao; ++ao)
                    for (int band = 0; band < n; ++band)
                        ket(ao * nspinor + spinor, band) = component(ao, band);
            }
            collective_all_stage(
                comm, "G0W0 native velocity frame",
                [&]
                {
                    if (!comm.is_root()) return;
                    std::vector<double> eigenvalues(n);
                    for (int band = 0; band < n; ++band)
                        eigenvalues[band] = mf.get_eigenvals().at(spin)(ik, band);
                    const auto result = compute_localized_velocity_in_frame(
                        hamiltonians.at(spin), operators, pbc.kfrac_list.at(ik), pbc.latvec,
                        eigenvalues, ket);
                    residuals[0] = std::max(residuals[0], result.metric_residual);
                    residuals[1] = std::max(residuals[1], result.hamiltonian_frame_residual_ha);
                    residuals[2] =
                        std::max(residuals[2], result.hamiltonian_hermiticity_residual_ha);
                    residuals[3] =
                        std::max(residuals[3], result.velocity_upper_diagonal_imaginary_ha_bohr);
                    if (result.metric_residual > 1e-6 ||
                        result.hamiltonian_frame_residual_ha > 1e-4 / HA2EV ||
                        result.hamiltonian_hermiticity_residual_ha > 1e-4 / HA2EV ||
                        result.velocity_upper_diagonal_imaginary_ha_bohr > 1e-8)
                    {
                        std::ostringstream message;
                        message << std::scientific << "spin=" << spin << " k=" << ik
                                << " metric=" << result.metric_residual
                                << " frame_Ha=" << result.hamiltonian_frame_residual_ha
                                << " hermiticity_Ha=" << result.hamiltonian_hermiticity_residual_ha
                                << " diagonal_imag_HaBohr="
                                << result.velocity_upper_diagonal_imaginary_ha_bohr;
                        throw LIBRPA_RUNTIME_ERROR(message.str());
                    }
                    for (int alpha = 0; alpha < 3; ++alpha)
                        for (int i = 0; i < n; ++i)
                            for (int j = 0; j < n; ++j)
                            {
                                const std::size_t offset =
                                    ((((static_cast<std::size_t>(spin) * nk + ik) * 3 + alpha) * n +
                                      i) *
                                         n +
                                     j);
                                velocity[offset] = result.velocity_ha_bohr[alpha](i, j);
                            }
                });
        }
    // The full-grid buffer can exceed the MPI int count limit on a large
    // symmetry-reduced case, so split the transfer.
    comm.bcast_large(velocity.data(), velocity.size(), 0);
    result.coulomb_normalization = coulomb_normalization;
    return result;
}

librpa_int::NativeVelocityResult librpa_int::build_native_velocity_kblacs(
    const MeanField &mf, const PeriodicBoundaryData &pbc, const MpiCommHandler &comm,
    KPointBlacsParallelContext &kblacs, const ArrayDesc &desc_wfc,
    const LibrpaNativeVelocityInput *root_input, const NativeVelocityBackend &backend)
{
    const double t_start = MPI_Wtime();
    const int n = mf.get_n_states(), nk = mf.get_n_kpoints(), ns = mf.get_n_spins();
    NativeVelocityResult result;
    auto &velocity = result.velocity;
    using global::profiler;
    NativeInputs inputs;
    profiler.start("native_velocity_input", "Decode operators");
    load_native_inputs(mf, pbc, comm, root_input, nullptr, inputs, velocity);
    profiler.stop("native_velocity_input");
    auto &grid = kblacs.blacs_h;
    collective_all_stage(
        comm, "G0W0 native distributed velocity frame",
        [&]
        {
            if (mf.get_n_spinor() != 1 || !kblacs.is_initialized() || !desc_wfc.is_initialized() ||
                desc_wfc.m() != n || desc_wfc.n() != n || desc_wfc.ictxt() != grid.ictxt)
                throw LIBRPA_RUNTIME_ERROR(
                    "Distributed native velocity requires one spinor channel and square AO x "
                    "band blocks on the SCF k-point BLACS grids");
            if (static_cast<long long>(n) * n > std::numeric_limits<int>::max())
                throw LIBRPA_RUNTIME_ERROR(
                    "Distributed native velocity sends one AO operator in a single message");
            if (backend.use_gpu && backend.use_ddla_cpu)
                throw LIBRPA_INVALID_ARGUMENT("Native velocity backend selects both CPU and GPU");
#if !defined(LIBRPA_USE_DDLA)
            if (backend.use_gpu || backend.use_ddla_cpu)
                throw LIBRPA_RUNTIME_ERROR("Native velocity DDLA backend requires a DDLA build");
#elif !defined(LIBRPA_USE_CUDA) && !defined(LIBRPA_USE_HIP)
            if (backend.use_gpu)
                throw LIBRPA_RUNTIME_ERROR("Native velocity GPU backend requires a GPU build");
#endif
        });

    // Every rank of every k group selects the same backend for the projection
    // descriptor; the eigenvector and AO blocks stay on the host descriptor.
    ArrayDesc desc(grid);
    desc.init(n, n, desc_wfc.mb(), desc_wfc.nb(), desc_wfc.irsrc(), desc_wfc.icsrc());
    ArrayDesc desc_full(grid);
    desc_full.init(n, n, n, n, 0, 0);
    const std::size_t local = static_cast<std::size_t>(desc.lld()) * desc.n_loc();
    const std::size_t local_used = static_cast<std::size_t>(desc.m_loc()) * desc.n_loc();
    profiler.start("native_velocity_setup", "Backend handle and buffers");
    // Every rank must agree before borrowing, since the handle is collective.
    int borrow = 0;
#ifdef LIBRPA_USE_DDLA
    if (backend.use_gpu && backend.shared_grid != nullptr)
        borrow = backend.shared_grid->ddla_handle != nullptr &&
                 same_grid(grid, *backend.shared_grid);
#endif
    MPI_Allreduce(MPI_IN_PLACE, &borrow, 1, MPI_INT, MPI_MIN, comm.comm);
#ifdef LIBRPA_USE_DDLA
    bool created_handle = false;
    ddla::DdlaHandle_t *handle_slot = nullptr;
    if (backend.use_gpu || backend.use_ddla_cpu)
    {
        ddla::DdlaHandle_t handle = nullptr;
        if (borrow)
            handle = backend.shared_grid->ddla_handle;
        else
        {
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
            handle_slot = backend.use_gpu ? &grid.ddla_handle : &grid.ddla_cpu_handle;
#else
            handle_slot = &grid.ddla_cpu_handle;
#endif
            created_handle = *handle_slot == nullptr;
            grid.init_ddla_handle(backend.use_gpu ? ddla::DdlaBackend::GPU
                                                  : ddla::DdlaBackend::CPU);
            handle = *handle_slot;
        }
        desc.set_linear_algorithm("ddla");
        desc.set_ddla_handle(handle);
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle));
    }
#endif
    const bool device = backend.use_gpu;

    // Host staging: one AO operator block and the three projections one axis needs.
    std::vector<cplxdb> x_host(std::max<std::size_t>(1, local));
    std::array<std::vector<cplxdb>, 3> y_host;
    for (auto &y : y_host) y.assign(std::max<std::size_t>(1, local), cplxdb{});
    std::vector<cplxdb> t_host, u_host;
    if (!device)
    {
        t_host.assign(std::max<std::size_t>(1, local), cplxdb{});
        u_host.assign(std::max<std::size_t>(1, local), cplxdb{});
    }
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP))
    std::optional<ddla::vector<cplxdb>> u_dev, x_dev, t_dev, y_dev;
    if (device)
    {
        const auto capacity = std::max<std::size_t>(1, local);
        u_dev.emplace(desc.ddla_handle(), capacity);
        x_dev.emplace(desc.ddla_handle(), capacity);
        t_dev.emplace(desc.ddla_handle(), capacity);
        y_dev.emplace(desc.ddla_handle(), capacity);
    }
#endif
    profiler.stop("native_velocity_setup");
    cplxdb *u_ptr = u_host.data(), *x_ptr = x_host.data(), *t_ptr = t_host.data();
    cplxdb *y_ptr = nullptr;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP))
    if (device)
    {
        u_ptr = u_dev->data();
        x_ptr = x_dev->data();
        t_ptr = t_dev->data();
        y_ptr = y_dev->data();
    }
#endif

    // Y = U^H X U on the k group; the result lands in the host block `out`.
    const auto project = [&](std::vector<cplxdb> &out)
    {
        profiler.start("native_velocity_gemm", "Band projections U^H X U");
        if (device) LaConnector::copy_local(x_ptr, x_host.data(), local, desc);
        LaConnector::pgemm('N', 'N', n, n, n, cplxdb(1.0), x_ptr, 1, 1, desc, u_ptr, 1, 1, desc,
                           cplxdb(0.0), t_ptr, 1, 1, desc);
        cplxdb *y = device ? y_ptr : out.data();
        LaConnector::pgemm('C', 'N', n, n, n, cplxdb(1.0), u_ptr, 1, 1, desc, t_ptr, 1, 1, desc,
                           cplxdb(0.0), y, 1, 1, desc);
        if (device)
        {
            LaConnector::copy_local(out.data(), y_ptr, local, desc);
            LaConnector::synchronize(desc);
        }
        profiler.stop("native_velocity_gemm");
    };

    collective_all_stage(
        comm, "G0W0 native distributed velocity layout",
        [&]
        {
            const std::size_t local_used =
                static_cast<std::size_t>(desc.m_loc()) * desc.n_loc();
            if (kblacs.blacs_rank() == 0 &&
                (desc_full.myprow() != 0 || desc_full.mypcol() != 0))
                throw LIBRPA_RUNTIME_ERROR("k-group head is not the BLACS grid origin");
            for (int ik = 0; ik < nk; ++ik)
            {
                if (kblacs.owns_kpoint(ik) && kblacs.blacs_rank() == 0 &&
                    kblacs.kpoint_blacs_root_global_rank(ik) != comm.myid)
                    throw LIBRPA_RUNTIME_ERROR("k-group head rank disagrees with its context");
                if (!kblacs.owns_kpoint(ik) || local_used == 0) continue;
                for (int spin = 0; spin < ns; ++spin)
                {
                    const auto *wfc = mf.find_wfc(spin, 0, ik);
                    if (wfc == nullptr || static_cast<std::size_t>(wfc->size) != local_used ||
                        desc_wfc.lld() != desc.lld())
                        throw LIBRPA_RUNTIME_ERROR(
                            "Distributed native velocity found an inconsistent SCF eigenvector "
                            "block");
                }
            }
            if (!comm.is_root()) return;
            const auto check = [&](const LocalizedMatrix &blocks)
            {
                for (const auto &entry : blocks)
                    if (entry.second.nr() != n || entry.second.nc() != n)
                        throw LIBRPA_INVALID_ARGUMENT(
                            "Localized operator basis dimensions differ");
            };
            check(inputs.operators.overlap);
            for (const auto &position : inputs.operators.position) check(position);
            for (const auto &hamiltonian : inputs.hamiltonians) check(hamiltonian);
        });

    constexpr int n_ops = 11;  // H, S, then (dH, dS, r) per axis
    auto *opt = GammaOptics::active();
    if (opt)
        collective_all_stage(comm, "Gamma optical projection layout", [&] {
            if (&desc_wfc != &opt->layout || !kblacs.owns_kpoint(0) ||
                local != opt->size() || grid.nprocs != comm.nprocs)
                throw LIBRPA_RUNTIME_ERROR("Gamma projection grid mismatch");
            for (auto &tile : opt->model)
                if (tile.size() != local) throw LIBRPA_RUNTIME_ERROR("Gamma AO block mismatch");
            for (auto &tile : opt->upper) tile.resize(local);
        });
    const int world_root = 0;
    const auto residual_at = [&](int spin, int ik)
    { return static_cast<std::size_t>(spin * nk + ik) * 4; };
    std::vector<double> residuals(static_cast<std::size_t>(ns) * nk * 4, 0.0);
    std::vector<Matz> model;
    cplxdb dummy{};
    for (int spin = 0; spin < ns; ++spin)
        for (int ik = 0; ik < nk; ++ik)
        {
            const int head = kblacs.kpoint_blacs_root_global_rank(ik);
            const bool mine = kblacs.owns_kpoint(ik);
            const bool is_head = mine && kblacs.blacs_rank() == 0;
            // The root forms the Bloch sums and hands them to the k group's head.
            // No world collective here, so k groups run their projections
            // concurrently; the operator shapes were checked before the loop.
            model.clear();
            if (!opt && (comm.myid == world_root || is_head)) model.resize(n_ops);
            if (opt)
                residuals[2] = opt->hermiticity;
            else if (comm.myid == world_root)
            {
                profiler.start("native_velocity_bloch", "Bloch sums on the root");
                auto bloch = build_localized_velocity_model(inputs.hamiltonians.at(spin),
                                                            inputs.operators,
                                                            pbc.kfrac_list.at(ik), pbc.latvec);
                residuals[residual_at(spin, ik) + 2] = hermiticity_residual(bloch.hamiltonian);
                model[0] = std::move(bloch.hamiltonian);
                model[1] = std::move(bloch.overlap);
                for (int a = 0; a < 3; ++a)
                {
                    model[2 + 3 * a] = std::move(bloch.hamiltonian_derivative[a]);
                    model[3 + 3 * a] = std::move(bloch.overlap_derivative[a]);
                    model[4 + 3 * a] = std::move(bloch.position[a]);
                }
                for (auto &matrix : model)
                    if (matrix.is_row_major()) matrix = column_major_copy(matrix);
                profiler.stop("native_velocity_bloch");
            }
            else if (is_head)
                for (auto &matrix : model) matrix = Matz(n, n, MAJOR::COL);
            if (!opt && head != world_root && (comm.myid == world_root || comm.myid == head))
            {
                profiler.start("native_velocity_send", "Operators to the k-group head");
                for (int op = 0; op < n_ops; ++op)
                {
                    if (comm.myid == world_root)
                        MPI_Send(model[op].ptr(), n * n, mpi_datatype<cplxdb>::value, head, op,
                                 comm.comm);
                    else
                        MPI_Recv(model[op].ptr(), n * n, mpi_datatype<cplxdb>::value, world_root,
                                 op, comm.comm, MPI_STATUS_IGNORE);
                }
                if (comm.myid == world_root) model.clear();
                profiler.stop("native_velocity_send");
            }
            if (!mine) continue;

            const auto *wfc = mf.find_wfc(spin, 0, ik);
            if (device)
            {
                if (local_used > 0) LaConnector::copy_local(u_ptr, wfc->c, local_used, desc);
            }
            else if (local_used > 0)
                std::copy(wfc->c, wfc->c + local_used, u_host.begin());

            const auto scatter = [&](int op)
            {
                if (opt)
                {
                    x_host.swap(opt->model[op]);
                    std::vector<cplxdb>().swap(opt->model[op]);
                    return;
                }
                profiler.start("native_velocity_scatter", "Operators onto the k-group grid");
                const cplxdb *source = is_head ? model[op].ptr() : &dummy;
                ScalapackConnector::pgemr2d_f(n, n, source, 1, 1, desc_full.desc, x_host.data(),
                                              1, 1, desc.desc, grid.ictxt);
                if (is_head) model[op] = Matz{};
                profiler.stop("native_velocity_scatter");
            };
            std::vector<double> energy(n);
            for (int band = 0; band < n; ++band)
                energy[band] = mf.get_eigenvals().at(spin)(ik, band);
            double *res = residuals.data() + residual_at(spin, ik);
            const auto for_local = [&](auto &&visit)
            {
                for (int jl = 0; jl < desc.n_loc(); ++jl)
                {
                    const int j = desc.indx_l2g_c(jl);
                    for (int il = 0; il < desc.m_loc(); ++il)
                        visit(desc.indx_l2g_r(il), j,
                              static_cast<std::size_t>(jl) * desc.lld() + il);
                }
            };
            // Hamiltonian frame and overlap metric.
            scatter(0);
            project(y_host[0]);
            scatter(1);
            project(y_host[1]);
            profiler.start("native_velocity_assemble", "Residuals and packed entries");
            for_local(
                [&](int i, int j, std::size_t at)
                {
                    const double delta = i == j ? 1.0 : 0.0;
                    res[0] = std::max(res[0], std::abs(y_host[1][at] - delta));
                    res[1] = std::max(res[1], std::abs(y_host[0][at] - delta * energy[i]));
                });
            profiler.stop("native_velocity_assemble");
            for (int a = 0; a < 3; ++a)
            {
                for (int part = 0; part < 3; ++part)
                {
                    scatter(2 + 3 * a + part);
                    project(y_host[part]);
                }
                const std::size_t base =
                    ((static_cast<std::size_t>(spin) * nk + ik) * 3 + a) * n * n;
                profiler.start("native_velocity_assemble", "Residuals and packed entries");
                for_local(
                    [&](int i, int j, std::size_t at)
                    {
                        if (i > j) return;
                        const cplxdb value = localized_velocity_entry(
                            y_host[0][at], y_host[1][at], y_host[2][at], energy[i], energy[j]);
                        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                        {
                            res[3] = std::numeric_limits<double>::infinity();
                            return;
                        }
                        if (i == j)
                        {
                            res[3] = std::max(res[3], std::abs(value.imag()));
                            if (opt) opt->upper[a][at] = value.real();
                            else velocity[base + static_cast<std::size_t>(i) * n + i] = value.real();
                            return;
                        }
                        if (opt)
                        {
                            opt->upper[a][at] = value;
                            return;
                        }
                        velocity[base + static_cast<std::size_t>(i) * n + j] = value;
                        velocity[base + static_cast<std::size_t>(j) * n + i] = std::conj(value);
                    });
                profiler.stop("native_velocity_assemble");
            }
        }
    model.clear();
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP))
    u_dev.reset();
    x_dev.reset();
    t_dev.reset();
    y_dev.reset();
#endif
    profiler.start("native_velocity_release", "Free backend handle and buffers");
#ifdef LIBRPA_USE_DDLA
    // Release a handle this routine created, so its communicator and device
    // workspace do not outlive the projection.
    if (created_handle && handle_slot != nullptr && *handle_slot != nullptr)
    {
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(*handle_slot));
        ddla::DDLA_CHECK(ddla::ddlaDestroy(*handle_slot));
        *handle_slot = nullptr;
    }
#endif
    profiler.stop("native_velocity_release");

    profiler.start("native_velocity_reduce", "Sum the packed velocity");
    // In distributed Gamma mode the packed array is empty. Only the four
    // residuals are reduced. The upper triangle stays on its original owners.
    // Each entry has one writer, so the sum is exact.
    constexpr std::size_t chunk = static_cast<std::size_t>(1) << 27;
    for (std::size_t offset = 0; offset < velocity.size(); offset += chunk)
    {
        const int slice = static_cast<int>(std::min(chunk, velocity.size() - offset));
        MPI_Allreduce(MPI_IN_PLACE, velocity.data() + offset, slice, mpi_datatype<cplxdb>::value,
                      MPI_SUM, comm.comm);
    }
    MPI_Allreduce(MPI_IN_PLACE, residuals.data(), static_cast<int>(residuals.size()), MPI_DOUBLE,
                  MPI_MAX, comm.comm);
    profiler.stop("native_velocity_reduce");
    for (int spin = 0; spin < ns; ++spin)
        for (int ik = 0; ik < nk; ++ik)
        {
            const double *res = residuals.data() + residual_at(spin, ik);
            for (int c = 0; c < 4; ++c) result.residuals[c] = std::max(result.residuals[c], res[c]);
            if (res[0] > 1e-6 || res[1] > 1e-4 / HA2EV || res[2] > 1e-4 / HA2EV ||
                !(res[3] <= 1e-8))
            {
                std::ostringstream message;
                message << std::scientific << "spin=" << spin << " k=" << ik
                        << " metric=" << res[0] << " frame_Ha=" << res[1]
                        << " hermiticity_Ha=" << res[2] << " diagonal_imag_HaBohr=" << res[3];
                throw LIBRPA_RUNTIME_ERROR(message.str());
            }
        }
    result.coulomb_normalization = inputs.coulomb_normalization;
    if (comm.is_root())
        global::lib_printf("G0W0 native velocity: distributed on %dx%d k-group grids, %s "
                           "backend%s, %.2f s\n",
                           kblacs.blacs_nprows(), kblacs.blacs_npcols(), device ? "DDLA GPU"
                                                     : backend.use_ddla_cpu ? "DDLA CPU"
                                                                            : "ScaLAPACK",
                           borrow ? " (shared handle)" : "", MPI_Wtime() - t_start);
    return result;
}
