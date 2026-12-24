// Distributed native velocity against the dense formula for one eigenframe.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/dielecmodel.h"
#include "../core/native_velocity.h"
#include "../io/global_io.h"
#include "../math/lapack_connector.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "dense_velocity.h"
#include "mpi_test_config.h"
#include "test_backend.h"

namespace
{
using namespace librpa_int;

void require(const bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

struct Mesh
{
    int x, y, z;
};

// Random localized operators and their eigenstates on a full k mesh. Only H is
// Hermitian; the lower triangles of S and r are noise that must be ignored.
struct Model
{
    Model(const int n_spins, const int n_spinor, const int n_aos, const Mesh &mesh)
        : n(n_aos * n_spinor),
          nk(mesh.x * mesh.y * mesh.z),
          mf(n_spins, nk, n, n_aos, n_spinor),
          hamiltonian(n_spins)
    {
        pbc.set_latvec({4.1, 0.3, 0.0, -0.7, 5.2, 0.4, 0.2, 0.1, 6.3});
        pbc.set_kgrids_kvec(mesh.x, mesh.y, mesh.z, kvectors(mesh));
        const std::vector<Vector3_Order<int>> cells{{0, 0, 0}, {1, 0, 0}, {-1, 1, 0}, {0, 0, 2}};
        operators.dimension = n;
        for (const auto &cell : cells)
        {
            const Vector3_Order<int> opposite{-cell.x, -cell.y, -cell.z};
            const bool home = cell == opposite;
            for (auto &h : hamiltonian)
            {
                const auto block = random_matrix(0.3);
                const auto adjoint = transpose(block, true);
                h[cell] = home ? block + adjoint : block;
                if (!home) h[opposite] = adjoint;
            }
            for (auto &position : operators.position) position[cell] = random_matrix(1.0);
            operators.overlap[cell] = random_matrix(0.2 / n);
            if (home)
                for (int i = 0; i < n; ++i) operators.overlap[cell](i, i) += 1.0;
        }
        solve();
    }

    std::array<Matz, 3> reference(const int spin, const int ik) const
    {
        std::vector<double> energies;
        Matz frame(n, n, MAJOR::ROW);
        for (int band = 0; band < n; ++band)
        {
            energies.push_back(mf.get_eigenvals()[spin](ik, band));
            for (int ao = 0; ao < n; ++ao)
                frame(ao, band) = (*mf.find_wfc(spin, ao % mf.get_n_spinor(), ik))(
                    band, ao / mf.get_n_spinor());
        }
        return librpa_test::dense_velocity(hamiltonian[spin], operators, pbc.kfrac_list[ik],
                                           pbc.latvec, energies, frame);
    }

    int n, nk;
    MeanField mf;
    PeriodicBoundaryData pbc;
    std::vector<LocalizedMatrix> hamiltonian;
    librpa_test::LocalizedAoOperators operators;

private:
    std::vector<double> kvectors(const Mesh &mesh) const
    {
        std::vector<double> result;
        for (int i = 0; i < mesh.x; ++i)
            for (int j = 0; j < mesh.y; ++j)
                for (int k = 0; k < mesh.z; ++k)
                {
                    const auto kvec = Vector3_Order<double>(1.0 * i / mesh.x, 1.0 * j / mesh.y,
                                                            1.0 * k / mesh.z) *
                                      pbc.G * TWO_PI;
                    result.insert(result.end(), {kvec.x, kvec.y, kvec.z});
                }
        return result;
    }

    Matz random_matrix(const double scale)
    {
        Matz result(n, n, MAJOR::ROW);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                result(i, j) = {scale * uniform_(random_), scale * uniform_(random_)};
        return result;
    }

    void solve()
    {
        for (int spin = 0; spin < mf.get_n_spins(); ++spin)
            for (int ik = 0; ik < nk; ++ik)
            {
                const auto &k = pbc.kfrac_list[ik];
                const auto h = librpa_test::fourier(hamiltonian[spin], k, n, pbc.latvec);
                const auto s = librpa_test::complete_hermitian_upper(
                    librpa_test::fourier(operators.overlap, k, n, pbc.latvec));
                ComplexMatrix vectors(n, n), metric(n, n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                    {
                        vectors(i, j) = h(i, j);
                        metric(i, j) = s(i, j);
                    }
                std::vector<double> energies(n), rwork(3 * n);
                std::vector<std::complex<double>> work(66 * n);
                LapackConnector::zhegv(1, 'V', 'U', n, vectors, n, metric, n, energies.data(),
                                       work.data(), static_cast<int>(work.size()), rwork.data(),
                                       0);
                for (int band = 0; band < n; ++band)
                {
                    mf.get_eigenvals()[spin](ik, band) = energies[band];
                    // A metal: the number of occupied bands depends on spin and k.
                    const int n_occupied = std::max(1, n / 4 + (ik + spin) % 3 - 1);
                    const double full = 2.0 / (mf.get_n_spins() * mf.get_n_spinor() * nk);
                    mf.get_weight()[spin](ik, band) = band < n_occupied    ? full
                                                      : band == n_occupied ? 0.4 * full
                                                                           : 0.0;
                }
                for (int spinor = 0; spinor < mf.get_n_spinor(); ++spinor)
                {
                    auto &wfc = mf.get_eigenvectors()[spin][spinor][ik];
                    wfc.create(n, mf.get_n_aos());
                    for (int band = 0; band < n; ++band)
                        for (int ao = 0; ao < mf.get_n_aos(); ++ao)
                            wfc(band, ao) = vectors(ao * mf.get_n_spinor() + spinor, band);
                }
            }
    }

    std::mt19937 random_{20261223};
    std::uniform_real_distribution<double> uniform_{-1.0, 1.0};
};

// Nonzeros of the model, given to the ranks without regard to their owners.
struct DistributedInput
{
    DistributedInput(const Model &model, const MpiCommHandler &comm, const bool root_only)
    {
        const auto collect = [&](const LocalizedMatrix &matrix)
        {
            std::vector<LibrpaLocalizedEntry> entries;
            int number = 0;
            for (const auto &[cell, block] : matrix)
                for (int i = 0; i < model.n; ++i)
                    for (int j = 0; j < model.n; ++j)
                        if ((root_only ? 0 : number++ * 7 % 11 % comm.nprocs) == comm.myid)
                            entries.push_back({i, j, {cell.x, cell.y, cell.z},
                                               {block(i, j).real(), block(i, j).imag()}});
            return entries;
        };
        const auto view = [](const std::vector<LibrpaLocalizedEntry> &entries)
        { return LibrpaLocalizedEntries{entries.size(), entries.data()}; };
        for (const auto &h : model.hamiltonian) storage.push_back(collect(h));
        storage.push_back(collect(model.operators.overlap));
        for (const auto &position : model.operators.position) storage.push_back(collect(position));
        const std::size_t n_spins = model.hamiltonian.size();
        for (std::size_t spin = 0; spin < n_spins; ++spin)
            hamiltonian.push_back(view(storage[spin]));
        input.dimension = model.n;
        input.n_spins = static_cast<int>(n_spins);
        input.hamiltonian = hamiltonian.data();
        input.overlap = view(storage[n_spins]);
        for (int axis = 0; axis < 3; ++axis)
            input.position[axis] = view(storage[n_spins + 1 + axis]);
    }
    DistributedInput(const DistributedInput &) = delete;

    // Repeated entries add up, so this changes one element of an operator.
    void add(std::vector<LibrpaLocalizedEntry> &entries, LibrpaLocalizedEntries &view,
             const LibrpaLocalizedEntry &entry)
    {
        entries.push_back(entry);
        view = {entries.size(), entries.data()};
    }

    std::vector<std::vector<LibrpaLocalizedEntry>> storage;
    std::vector<LibrpaLocalizedEntries> hamiltonian;
    LibrpaDistributedVelocityInput input{};
};

// Wave functions as the two production layouts keep them.
MeanField distribute_states(const Model &model, const MpiCommHandler &comm,
                            const KPointBlacsParallelContext *groups, const ArrayDesc *desc)
{
    MeanField result = model.mf;
    for (int spin = 0; spin < model.mf.get_n_spins(); ++spin)
        for (int spinor = 0; spinor < model.mf.get_n_spinor(); ++spinor)
        {
            auto &states = result.get_eigenvectors()[spin][spinor];
            for (int ik = 0; ik < model.nk; ++ik)
            {
                if (groups ? groups->kpoint_owner(ik) != groups->kpoint_group_id()
                           : (3 * ik + 1) % comm.nprocs != comm.myid)
                {
                    states.erase(ik);
                    continue;
                }
                if (!groups) continue;
                const auto complete = states.at(ik);
                ComplexMatrix local(desc->n_loc(), desc->m_loc());
                for (int band = 0; band < local.nr; ++band)
                    for (int ao = 0; ao < local.nc; ++ao)
                        local(band, ao) = complete(desc->indx_l2g_c(band), desc->indx_l2g_r(ao));
                states.at(ik) = local;
            }
        }
    return result;
}

double check_velocity(const Model &model, const DistributedVelocity &velocity,
                      const MpiCommHandler &comm)
{
    const int ns = model.mf.get_n_spins();
    require(velocity.n_lower == headwing_lower_band_count(model.mf) && velocity.n_lower < model.n,
            "wrong number of lower bands");
    double error = 0.0;
    long long n_elements = 0;
    for (int spin = 0; spin < ns; ++spin)
        for (int ik = 0; ik < model.nk; ++ik)
        {
            const bool local = std::count(velocity.kpoints.begin(), velocity.kpoints.end(), ik);
            const auto reference = local ? model.reference(spin, ik) : std::array<Matz, 3>{};
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto &block = velocity.blocks.at(spin).at(ik).at(axis);
                require(local || block.size == 0, "velocity stored for a remote k point");
                n_elements += block.size;
                for (int row = 0; row < block.nr; ++row)
                    for (int column = 0; column < block.nc; ++column)
                    {
                        const int upper = velocity.pairs.indx_l2g_c(row);
                        const int lower = velocity.pairs.indx_l2g_r(column);
                        // The dense formula defines the pairs lower <= upper.
                        if (upper < lower) continue;
                        const double difference =
                            std::abs(block(row, column) - reference[axis](upper, lower));
                        error = std::max(error, std::isfinite(difference)
                                                    ? difference
                                                    : std::numeric_limits<double>::max());
                    }
            }
        }
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm.comm);
    MPI_Allreduce(MPI_IN_PLACE, &n_elements, 1, MPI_LONG_LONG, MPI_SUM, comm.comm);
    require(n_elements == 3LL * ns * model.nk * model.n * velocity.n_lower,
            "velocity elements are missing or repeated");
    return error;
}

double check_gathered(const Model &model, const DistributedVelocity &velocity,
                      const MpiCommHandler &comm)
{
    double error = 0.0;
    for (int spin = 0; spin < model.mf.get_n_spins(); ++spin)
        for (int ik = 0; ik < model.nk; ++ik)
        {
            const auto reference = model.reference(spin, ik);
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto matrix = gather_velocity(velocity, spin, ik, axis, comm);
                require(matrix.size == (comm.is_root() ? model.n * model.n : 0),
                        "gathered velocity has a wrong size");
                for (int i = 0; i < matrix.nr; ++i)
                    for (int j = 0; j < matrix.nc; ++j)
                        error = std::max(error, std::abs(matrix(i, j) - reference[axis](i, j)));
            }
        }
    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, comm.comm);
    return error;
}

// Optical head from the distributed blocks and from replicated matrices.
double check_head(const Model &model, const DistributedVelocity &velocity,
                  const MpiCommHandler &comm, const BlacsCtxtHandler &grid,
                  const KPointBlacsParallelContext *groups, const ArrayDesc *desc)
{
    const velocity_matrix_t none;
    velocity_matrix_t replicated;
    initialize_velocity_matrix(replicated, model.mf.get_n_spins(), model.nk, model.n);
    for (int spin = 0; spin < model.mf.get_n_spins(); ++spin)
        for (int ik = 0; ik < model.nk; ++ik)
        {
            const auto reference = model.reference(spin, ik);
            for (int axis = 0; axis < 3; ++axis)
                for (int i = 0; i < model.n; ++i)
                    for (int j = 0; j < model.n; ++j)
                        replicated[spin][ik][axis](i, j) = reference[axis](i, j);
        }
    const AtomicBasis basis_wfc({static_cast<std::size_t>(model.mf.get_n_aos())});
    const AtomicBasis basis_aux({1});
    const std::vector<double> frequencies{0.1, 2.0};
    std::vector<std::vector<matrix_m<std::complex<double>>>> heads;
    for (const bool distributed : {false, true})
    {
        diele_func optical(model.mf, distributed ? none : replicated,
                           model.pbc.kfrac_list, basis_wfc, basis_aux, frequencies,
                           model.mf.get_n_aos(), model.n, model.mf.get_n_spins(), 1, model.pbc,
                           comm, grid, groups != nullptr, groups, desc);
        optical.use_soc = model.mf.get_n_spinor() > 1;
        if (distributed) optical.set_distributed_velocity(velocity);
        optical.init(0.0, {});
        optical.cal_head();
        heads.push_back(optical.get_head_tensors());
    }
    double error = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < frequencies.size(); ++i)
        for (int alpha = 0; alpha < 3; ++alpha)
            for (int beta = 0; beta < 3; ++beta)
            {
                scale = std::max(scale, std::abs(heads[0][i](alpha, beta)));
                error = std::max(error,
                                 std::abs(heads[1][i](alpha, beta) - heads[0][i](alpha, beta)));
            }
    require(scale > 1.5, "the head test has no transitions");
    return error / scale;
}

void test_model(const Model &model, const MpiCommHandler &comm, const std::string &label)
{
    BlacsCtxtHandler world_grid(comm.comm);
    world_grid.init();
    world_grid.set_square_grid();
    librpa_test::init_test_backend(world_grid);
    for (int n_groups = 0; n_groups <= std::min(comm.nprocs, model.nk); ++n_groups)
    {
        // Zero is the world grid.
        if (n_groups > 0 && comm.nprocs % n_groups != 0) continue;
        std::unique_ptr<KPointBlacsParallelContext> groups;
        ArrayDesc desc;
        if (n_groups > 0)
        {
            groups = std::make_unique<KPointBlacsParallelContext>(
                KPointBlacsProcessShape{n_groups, comm.nprocs / n_groups}, comm.comm, model.nk);
            // Blocks that differ from the working layout of the projection.
            desc = groups->create_array_desc(model.mf.get_n_aos(), model.n, 3, 5);
        }
        const auto states = distribute_states(model, comm, groups.get(), &desc);
        const DistributedInput input(model, comm, n_groups == 1);
        const auto result =
            build_native_velocity(states, model.pbc, comm, world_grid, groups.get(),
                                  groups ? &desc : nullptr, input.input);
        for (const double residual : result.residuals)
            require(residual < 1e-10, "large residual of an exact eigenframe");
        const double velocity_error = check_velocity(model, result.velocity, comm);
        if (model.n < 20)
        {
            const auto complete = build_native_velocity(states, model.pbc, comm, world_grid,
                                                        groups.get(), groups ? &desc : nullptr,
                                                        input.input, true);
            require(check_gathered(model, complete.velocity, comm) < 1e-10,
                    "gathered velocity differs from the dense formula");
        }
        const double head_error = check_head(model, result.velocity, comm, world_grid,
                                             groups.get(), groups ? &desc : nullptr);
        if (comm.is_root())
            std::cout << label << " groups=" << n_groups << " velocity error " << velocity_error
                      << " head error " << head_error << std::endl;
        require(velocity_error < 1e-10, "velocity differs from the dense formula");
        require(head_error < 1e-11, "head differs from the replicated velocity");
    }
}

void test_rejected_input(const MpiCommHandler &comm)
{
    const Model model(1, 1, 7, {2, 1, 1});
    BlacsCtxtHandler grid(comm.comm);
    grid.init();
    grid.set_square_grid();
    const auto rejected = [&](const std::string &label, const Model &changed, const MeanField &mf,
                              const LibrpaDistributedVelocityInput &input, const std::string &text)
    {
        int count = 0;
        std::string message;
        try
        {
            build_native_velocity(mf, changed.pbc, comm, grid, nullptr, nullptr, input);
        }
        catch (const std::exception &error)
        {
            count = 1;
            message = error.what();
        }
        int found = message.find(text) != std::string::npos;
        MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, comm.comm);
        MPI_Allreduce(MPI_IN_PLACE, &found, 1, MPI_INT, MPI_MAX, comm.comm);
        require(count == comm.nprocs, "not rejected on every rank: " + label);
        require(found, "wrong message for " + label + ": " + message);
    };
    const auto states = distribute_states(model, comm, nullptr, nullptr);
    {
        DistributedInput input(model, comm, false);
        if (comm.is_root())
            input.add(input.storage[0], input.hamiltonian[0], {2, 3, {1, 0, 0}, {0.01, 0.0}});
        rejected("non-Hermitian H", model, states, input.input, "hermiticity_Ha=1");
    }
    {
        DistributedInput input(model, comm, false);
        if (comm.is_root())
            input.add(input.storage[1], input.input.overlap, {4, 4, {0, 0, 0}, {0.01, 0.0}});
        rejected("wrong metric", model, states, input.input, "metric=");
    }
    {
        auto changed = states;
        changed.get_eigenvals()[0](1, 2) += 0.01;
        const DistributedInput input(model, comm, false);
        rejected("wrong energy", model, changed, input.input, "frame_Ha=");
        changed.get_eigenvals()[0](1, 2) = std::numeric_limits<double>::quiet_NaN();
        rejected("NaN energy", model, changed, input.input, comm.is_root() ? "eigenvalue" : "");
    }
    {
        auto changed = states;
        changed.get_eigenvectors()[0][0].erase(1);
        const DistributedInput input(model, comm, false);
        rejected("missing state", model, changed, input.input, "missing a SCF spinor block");
    }
    {
        auto changed = states;
        for (auto &[ik, wfc] : changed.get_eigenvectors()[0][0]) wfc.create(model.n - 1, model.n);
        const DistributedInput input(model, comm, false);
        rejected("partial state", model, changed, input.input, "partial SCF spinor block");
    }
    {
        DistributedInput input(model, comm, false);
        // Only one rank sees the invalid entry.
        auto &entries = input.storage.back();
        if (comm.myid == comm.nprocs - 1 && !entries.empty()) entries.back().row = model.n;
        rejected("row index", model, states, input.input, "invalid index");
        if (comm.myid == comm.nprocs - 1 && !entries.empty())
        {
            entries.back().row = 0;
            entries.back().value_ri[1] = std::numeric_limits<double>::infinity();
        }
        rejected("infinite value", model, states, input.input, "non-finite value");
    }
    {
        DistributedInput input(model, comm, false);
        input.input.dimension = model.n + 1;
        rejected("dimension", model, states, input.input, "do not match");
    }
}
}  // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, LIBRPA_MPI_THREAD_LEVEL, &provided);
    global::init_global_mpi(MPI_COMM_WORLD);
    global::init_global_io(false, "stdout", false);
    try
    {
        const auto &comm = global::mpi_comm_global_h;
        librpa_test::read_test_backend(argc, argv);
        test_model(Model(1, 1, 13, {2, 2, 1}), comm, "one spin");
        test_model(Model(2, 1, 11, {3, 1, 1}), comm, "two spins");
        test_model(Model(1, 2, 8, {1, 2, 2}), comm, "spinor");
        test_model(Model(1, 1, 5, {1, 1, 1}), comm, "one k point");
        // More than one wave-function block on each rank.
        test_model(Model(1, 1, 270, {1, 1, 1}), comm, "many blocks");
        test_rejected_input(comm);
        if (comm.is_root()) std::cout << "native velocity tests passed" << std::endl;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    global::finalize_global_io();
    global::finalize_global_mpi();
    MPI_Finalize();
    return 0;
}
